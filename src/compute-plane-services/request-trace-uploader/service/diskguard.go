// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package service

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/config"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/diskguard"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/journalfs"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/segment"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/telemetry"
)

// Eviction keys name either a journal segment or a closed spool file the
// journal has not seen yet, such as one intake skipped while preparing was
// paused.
const (
	evictSegment = "segment:"
	evictFile    = "file:"
	// evictGiveUp gives up the held destinations of a segment every other
	// destination confirmed, then cleans it up.
	evictGiveUp = "give-up:"
)

// errPreparePaused stops intake for this pass: the spool has no room to
// prepare another segment.
var errPreparePaused = errors.New("preparing paused to protect the spool")

// enforceDiskBounds applies the spool bounds: quarantine by age and share
// of the spool, then, above the high watermark, deletes quarantine and then
// the oldest closed segments down to the low watermark. Every deletion is
// counted as loss. Nothing in a batch that may have been sent is ever
// deleted. It runs at the start of every pass and, when the spool check asks,
// at intake's next segment boundary; the caller holds the intake and submit
// locks, so no segment is being prepared or batched. The segments it gives
// up share one cleanup round, as a cleanup pass does, so the spool is read
// once for its highest index while intake and submits wait.
func (u *Uploader) enforceDiskBounds() {
	u.evictDue.Store(false)
	u.guardRound = u.cleaner.Round()
	defer func() { u.guardRound = nil }()
	if _, err := u.guard.Enforce(u.now()); err != nil {
		slog.Warn("enforce spool bounds", "error", safeError(err))
	}
}

// checkSpool runs on the spool check interval, apart from passes, so a long
// prepare or submit never delays it. It bounds quarantine and refreshes the
// spool gauges, but never deletes a segment: when the spool is still above
// the high watermark, it marks an eviction due for intake's next segment
// boundary.
func (u *Uploader) checkSpool(context.Context) error {
	report, err := u.guard.Check(u.now())
	if err != nil {
		slog.Warn("check spool bounds", "error", safeError(err))
	}
	if report.AboveWatermark {
		u.evictDue.Store(true)
	}
	u.updateSpoolGauges(pendingCandidates(u.store.Segments()))
	return nil
}

// evictIfDue runs the spool bounds when the spool check asked for an
// eviction. Intake calls it between segments and at its end, holding the
// intake lock. It first waits for every prepare still running and records
// it, so nothing is deleted while a segment is being prepared.
func (u *Uploader) evictIfDue(pool *preparePool) {
	if !u.evictDue.Load() {
		return
	}
	pool.makeRoom(0)
	_ = u.locked(&u.submitMu, func() error { u.enforceDiskBounds(); return nil })
}

// allowPrepare decides whether preparing one more segment of size bytes
// fits the spool. The caller logs a pause.
func (u *Uploader) allowPrepare(size int64) (diskguard.Decision, error) {
	waiting := 0
	for _, seg := range u.store.Segments() {
		if seg.State == journal.StatePrepared && unbatched(seg) {
			waiting++
		}
	}
	decision, err := u.guard.AllowPrepare(size, waiting)
	if err != nil {
		return diskguard.Decision{}, fmt.Errorf("check spool space: %w", err)
	}
	return decision, nil
}

// updateSpoolGauges reports spool use and the pending segments.
func (u *Uploader) updateSpoolGauges(pending []diskguard.Candidate) {
	if err := u.updateOpenFileAge(); err != nil {
		slog.Warn("read open file metadata", "error", safeError(err))
	}
	if err := u.guard.UpdateGauges(u.now(), pending); err != nil {
		slog.Warn("read spool usage", "error", safeError(err))
	}
}

type openFileObservation struct {
	info  os.FileInfo
	since time.Time
}

// updateOpenFileAge only stats active files. A latched mtime cannot move
// forward on appends, unlike the file's current mtime. After restart it is
// only a lower estimate of record age because earlier writes are unknown.
func (u *Uploader) updateOpenFileAge() error {
	u.openFilesMu.Lock()
	defer u.openFilesMu.Unlock()
	paths, err := segment.ActivePaths(u.cfg.SourceDir, u.cfg.Prefixes())
	if err != nil {
		return err
	}
	next := make(map[string]openFileObservation, len(paths))
	for _, path := range paths {
		info, err := os.Lstat(path)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return err
		}
		if !info.Mode().IsRegular() || info.Size() == 0 {
			continue
		}
		since := info.ModTime()
		if previous, ok := u.openFiles[path]; ok && os.SameFile(previous.info, info) && info.Size() >= previous.info.Size() && !info.ModTime().Before(previous.info.ModTime()) {
			since = previous.since
		}
		next[path] = openFileObservation{info: info, since: since}
	}
	now := u.now()
	age := 0.0
	for _, observation := range next {
		age = max(age, now.Sub(observation.since).Seconds())
	}
	u.openFiles = next
	u.metrics.Set(telemetry.OpenFileAge, age, nil)
	return nil
}

// spoolGuardConfig is the disk guard configuration for the spool settings. A
// zero policy, as in a Config built by hand, keeps the defaults; one that is
// only partly set is passed on as is, so the guard rejects it at startup.
func spoolGuardConfig(spool config.SpoolPolicy) diskguard.Config {
	cfg := diskguard.DefaultConfig()
	if spool == (config.SpoolPolicy{}) {
		return cfg
	}
	cfg.HighWatermark = spool.HighWatermark
	cfg.LowWatermark = spool.LowWatermark
	cfg.Policy = diskguard.Policy(spool.Eviction)
	cfg.MinFreeBytes = spool.MinFreeBytes
	cfg.QuarantineMaxAge = spool.QuarantineMaxAge
	cfg.QuarantineMaxFraction = spool.QuarantineMaxFraction
	return cfg
}

func unbatched(seg journal.Segment) bool {
	for _, dest := range seg.Destinations {
		if dest.BatchID != "" {
			return false
		}
	}
	return true
}

// spoolSegments is what the disk guard may evict: closed segments and side
// files that are not in any batch, oldest first by the guard. The active
// (highest index) segment of each segment prefix is never listed.
type spoolSegments struct{ u *Uploader }

func (s spoolSegments) Evictable() ([]diskguard.Candidate, error) {
	scan, err := segment.ScanFamilies(s.u.cfg.SourceDir, s.u.families())
	if err != nil {
		return nil, fmt.Errorf("scan the spool: %w", err)
	}
	byName := map[string][]journal.Segment{}
	for _, seg := range s.u.store.Segments() {
		byName[seg.Name] = append(byName[seg.Name], seg)
	}
	var out []diskguard.Candidate
	// Lane holds run on the wall clock, as submits read them.
	now := time.Now()
	for _, item := range scan.Closed {
		name := filepath.Base(item.Path)
		if seg, ok := s.u.givingUp(byName[name], item, now); ok {
			bytes := diskguard.DiskBytes(item.Path, item.Size)
			for _, dest := range seg.Destinations {
				if dest.Transport.Path != "" {
					bytes += diskguard.DiskBytes(dest.Transport.Path, dest.Transport.Bytes)
				}
			}
			out = append(out, diskguard.Candidate{Key: evictGiveUp + seg.ID, Bytes: bytes, ModTime: item.ModTime, Partial: true})
			continue
		}
		key, ok := evictionKey(byName[name], item)
		if !ok {
			continue
		}
		// Sized as the files take disk, the unit the spool budget measures,
		// so what relief counts as freed is freed.
		bytes := diskguard.DiskBytes(item.Path, item.Size)
		if id, isSegment := strings.CutPrefix(key, evictSegment); isSegment {
			seg, _ := s.u.store.Segment(id)
			for _, dest := range seg.Destinations {
				if dest.Transport.Path != "" {
					bytes += diskguard.DiskBytes(dest.Transport.Path, dest.Transport.Bytes)
				}
			}
		}
		out = append(out, diskguard.Candidate{Key: key, Bytes: bytes, ModTime: item.ModTime})
	}
	return out, nil
}

// evictionKey decides whether the spool file item may be evicted, given every
// journal entry under its name; a writer can reuse a name, so there may be
// several. The file is evictable as its journal entry when the entry that
// matches its size and modification time is unbatched and not yet sent, or as
// a bare file when no entry is still at work. Any entry under the name that
// is in a batch, confirmed or being cleaned keeps the file.
func evictionKey(entries []journal.Segment, item segment.Segment) (string, bool) {
	var match *journal.Segment
	waiting := 0
	for i, seg := range entries {
		switch seg.State {
		case journal.StateDone, journal.StateQuarantined:
			continue
		case journal.StateDiscovered, journal.StatePrepared:
			if !unbatched(seg) {
				return "", false
			}
			waiting++
			if seg.Size == item.Size && seg.ModTime.Equal(item.ModTime) {
				match = &entries[i]
			}
		default:
			return "", false
		}
	}
	switch {
	case match != nil:
		return evictSegment + match.ID, true
	case waiting == 0:
		return evictFile + filepath.Base(item.Path), true
	}
	// Entries wait under the name, but none is this file's content.
	return "", false
}

// Evict records the loss in the journal first and then deletes the files,
// syncing the directory, so a crash in between leaves a file whose entry is
// already done: intake skips it and a later pass evicts it as a bare file.
// The journal removes the transports such a crash or a failed delete left,
// at the next start or with the tombstone.
// A segment is never prepared or sent from files that are gone.
func (s spoolSegments) Evict(key string) error {
	if name, ok := strings.CutPrefix(key, evictFile); ok {
		return removeDurably(filepath.Join(s.u.cfg.SourceDir, name))
	}
	if id, ok := strings.CutPrefix(key, evictGiveUp); ok {
		return s.u.giveUp(id)
	}
	id, ok := strings.CutPrefix(key, evictSegment)
	if !ok {
		return fmt.Errorf("unknown eviction key %q", key)
	}
	seg, ok := s.u.store.Segment(id)
	if !ok {
		return nil
	}
	if (seg.State != journal.StateDiscovered && seg.State != journal.StatePrepared) || !unbatched(seg) {
		return errors.New("segment entered a batch after it was listed for eviction")
	}
	if err := s.u.store.Evict(id); err != nil {
		return err
	}
	s.u.point(PointEvicted)
	var errs []error
	for _, dest := range seg.Destinations {
		errs = append(errs, removeDurably(dest.Transport.Path))
	}
	errs = append(errs, removeDurably(filepath.Join(s.u.cfg.SourceDir, seg.Name)))
	return errors.Join(errs...)
}

// removeDurably deletes path and syncs its directory, so the delete survives
// a power loss. A file already gone is not an error. A failure after the
// delete wraps diskguard.ErrDeletedNotSynced, so the deletion is counted.
func removeDurably(path string) error {
	if err := os.Remove(path); err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return nil
		}
		return err
	}
	dir, err := os.Open(filepath.Dir(path))
	if err == nil {
		err = errors.Join(dir.Sync(), dir.Close())
	}
	if err != nil {
		return fmt.Errorf("%w: %w", diskguard.ErrDeletedNotSynced, err)
	}
	return nil
}

// gaugesFor maps the disk guard's gauges to telemetry instruments.
func gaugesFor(m telemetry.Metrics) spoolGauges { return spoolGauges{m: m} }

type spoolGauges struct{ m telemetry.Metrics }

func (g spoolGauges) Set(name string, value float64) {
	switch name {
	case diskguard.GaugeSpoolUsedBytes:
		g.m.Set(telemetry.SpoolUsedBytes, value, nil)
	case diskguard.GaugeSpoolFreeBytes:
		g.m.Set(telemetry.SpoolFreeBytes, value, nil)
	case diskguard.GaugePendingSegments:
		g.m.Set(telemetry.PendingSegments, value, nil)
	case diskguard.GaugePendingBytes:
		g.m.Set(telemetry.PendingBytes, value, nil)
	case diskguard.GaugeOldestPendingAge:
		g.m.Set(telemetry.OldestPendingAge, value, nil)
	}
}

// pendingCandidates lists every segment not yet done or quarantined, for the
// pending gauges.
func pendingCandidates(segments []journal.Segment) []diskguard.Candidate {
	var out []diskguard.Candidate
	for _, seg := range segments {
		switch seg.State {
		case journal.StateDone, journal.StateQuarantined:
			continue
		}
		out = append(out, diskguard.Candidate{Key: seg.ID, Bytes: seg.Size, ModTime: seg.ModTime})
	}
	return out
}

// givingUp returns the journal entry of the spool file item when its held
// destinations can be given up to free the spool: every destination is
// either confirmed or down, at least one is confirmed, and no down one can
// still land.
func (u *Uploader) givingUp(entries []journal.Segment, item segment.Segment, now time.Time) (journal.Segment, bool) {
	for _, seg := range entries {
		if seg.Size != item.Size || !seg.ModTime.Equal(item.ModTime) {
			continue
		}
		if _, _, ok := u.giveUpPlan(seg, now); ok {
			return seg, true
		}
	}
	return journal.Segment{}, false
}

// giveUpPlan names the down destinations of seg to give up and the batches
// to release first: a waiting batch with no job id that no submit recorded
// as possibly landed. A destination is down while it is held and after its
// hold ends until a job in it is confirmed, so a guard pass that runs
// between the end of a hold and the probe still gives up the segments the
// other destinations have instead of evicting newer ones none has. It
// reports false when seg cannot be given up.
func (u *Uploader) giveUpPlan(seg journal.Segment, now time.Time) (lanes, release []string, ok bool) {
	// A segment with one destination has nothing that already got it.
	if len(seg.Destinations) < 2 || (seg.State != journal.StatePrepared && seg.State != journal.StateSubmitting) {
		return nil, nil, false
	}
	confirmed := 0
	for lane, dest := range seg.Destinations {
		switch {
		case dest.State == journal.StateConfirmed:
			confirmed++
			continue
		case !u.policy.LaneDown(now, lane):
			return nil, nil, false
		case dest.State == journal.StatePrepared && dest.BatchID == "":
		case dest.State == journal.StateSubmitting && u.neverLanded(dest.BatchID):
			release = append(release, dest.BatchID)
		default:
			return nil, nil, false
		}
		lanes = append(lanes, lane)
	}
	if confirmed == 0 || len(lanes) == 0 {
		return nil, nil, false
	}
	slices.Sort(lanes)
	return lanes, release, true
}

// neverLanded reports whether batch id waits to be sent again and no call
// of it is in flight: it has no job id and no submit of it was recorded as
// one that may have landed. On a backend that is resubmit safe an
// uncertain submit is not recorded that way, so such a batch may in fact
// have landed; giving it up then only stops sending it again.
func (u *Uploader) neverLanded(id string) bool {
	b, ok := u.store.Batch(id)
	return ok && b.State == journal.StateRetryWait && b.Receipt == nil && !b.MayHaveLanded
}

// giveUp gives up the down destinations of segment id to free the spool and
// deletes its files, in the guard pass's cleanup round. Each destination's loss is counted and logged. The
// journal records it first, so a crash before the files are gone leaves a
// confirmed segment that cleanup finishes. It holds the cleanup lock
// throughout, so a cleanup round never finishes the segment in between.
func (u *Uploader) giveUp(id string) error {
	return u.locked(&u.cleanupMu, func() error {
		seg, ok := u.store.Segment(id)
		if !ok {
			return nil
		}
		lanes, release, ok := u.giveUpPlan(seg, time.Now())
		if !ok {
			return errors.New("segment can no longer be given up")
		}
		for _, batchID := range release {
			if err := u.store.ReleaseBatch(batchID); err != nil {
				return err
			}
		}
		// A record in place whose directory sync failed is made, as the
		// journal defines it: it is counted and cleaned up like any other.
		syncErr := u.store.GiveUpDestinations(id, lanes)
		if syncErr != nil && !errors.Is(syncErr, journalfs.ErrNotSynced) {
			return syncErr
		}
		u.stateMu.Lock()
		delete(u.solo, id)
		u.stateMu.Unlock()
		for _, lane := range lanes {
			u.metrics.Add(telemetry.SegmentsGivenUp, 1, telemetry.Labels{"destination": lane})
			slog.Warn("held destination gave up a segment to free the spool", "segment", seg.Index, "destination", lane)
		}
		u.point(PointGivenUp)
		seg, _ = u.store.Segment(id)
		round := u.guardRound
		if round == nil {
			round = u.cleaner.Round()
		}
		if err := u.clean(context.Background(), round, seg); err != nil {
			return errors.Join(syncErr, err)
		}
		if syncErr != nil {
			return fmt.Errorf("%w: %w", diskguard.ErrDeletedNotSynced, syncErr)
		}
		return nil
	})
}
