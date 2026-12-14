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
	"strings"
	"sync"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/segment"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/telemetry"
)

const (
	// defaultLane names the journal destination of a backend that declares
	// none. The journal needs a non-empty name; the backend sees "".
	defaultLane = "default"
	// strandedPollInterval paces polls of a job past its max age.
	strandedPollInterval = 30 * time.Minute
	// Bounded reason codes recorded in the journal and on counters.
	reasonTooLarge      = "too_large"
	reasonRejected      = "rejected"
	reasonRetained      = "retained"
	reasonSourceMissing = "source_missing"
)

func laneOf(destination backend.Destination) string {
	if destination == "" {
		return defaultLane
	}
	return string(destination)
}

func (u *Uploader) destinationOf(lane string) backend.Destination {
	if lane == defaultLane && len(u.caps.Destinations) == 0 {
		return ""
	}
	return backend.Destination(lane)
}

// Pass runs one full round: it reads and prepares every new closed segment,
// batches and submits what is prepared, sends again what is due, polls every
// open job, and cleans up what is confirmed. The first call also runs the
// startup steps Run runs, so a test can drive the pipeline one pass at a
// time.
func (u *Uploader) Pass(ctx context.Context) error {
	return u.pass(ctx, true)
}

// scan is the pass Run repeats on the scan interval. It does not poll: Run
// polls on the status interval, so a short scan interval never shortens it.
func (u *Uploader) scan(ctx context.Context) error {
	return u.pass(ctx, false)
}

func (u *Uploader) pass(ctx context.Context, poll bool) error {
	if err := u.start(ctx); err != nil {
		return err
	}
	var errs []error
	errs = append(errs, u.locked(&u.intakeMu, func() error {
		return u.locked(&u.submitMu, func() error { u.enforceDiskBounds(); return u.reprepareStale(ctx) })
	}))
	if !u.draining.Load() {
		errs = append(errs, u.locked(&u.intakeMu, func() error { return u.intakeSubmitting(ctx) }))
	}
	errs = append(errs, u.locked(&u.submitMu, func() error { return errors.Join(u.submitPrepared(ctx), u.resend(ctx)) }))
	if poll {
		errs = append(errs, u.locked(&u.pollMu, func() error { return u.pollRound(ctx) }))
	}
	errs = append(errs, u.locked(&u.cleanupMu, func() error { return u.cleanupRound(ctx) }))
	u.housekeeping()
	return errors.Join(errs...)
}

func (u *Uploader) locked(mu *sync.Mutex, run func() error) error {
	mu.Lock()
	defer mu.Unlock()
	return run()
}

// Poll polls every open job once and cleans up what is confirmed. Run calls
// it on the status interval, apart from passes. Polling and quarantine do
// not wait for uploads, which read only their own destination's transports.
func (u *Uploader) Poll(ctx context.Context) error {
	if err := u.start(ctx); err != nil {
		return err
	}
	return errors.Join(
		u.locked(&u.pollMu, func() error { return u.pollRound(ctx) }),
		u.locked(&u.cleanupMu, func() error { return u.cleanupRound(ctx) }),
	)
}

// takeClosed reads every closed segment, draining or not, submits what is
// prepared, and sends again what is due. The scan loop that resends has
// stopped by the drain, so a create that failed transiently during the
// drain is retried here once its delay has passed.
func (u *Uploader) takeClosed(ctx context.Context) error {
	return errors.Join(
		u.locked(&u.intakeMu, func() error {
			return errors.Join(
				u.locked(&u.submitMu, func() error { return u.reprepareStale(ctx) }),
				u.intake(ctx, true),
			)
		}),
		u.locked(&u.submitMu, func() error { return errors.Join(u.submitPrepared(ctx), u.resend(ctx)) }),
	)
}

// drainTick paces delivery rounds during shutdown.
const drainTick = time.Second

// drain keeps taking closed work until the writer is quiet, the extension
// has flushed, and no work can progress within the remaining budget, or
// ctx ends. stopPoll joins the background poll loop when the quiet wait
// ends. Calls while waiting for quiet keep the old cutoff, leaving the remaining
// budget for delivery even if one of those calls stalls.
func (u *Uploader) drain(ctx context.Context, began time.Time, extDone <-chan struct{}, stopPoll func()) error {
	deadline := began.Add(u.cfg.DrainTimeout)
	if at, ok := ctx.Deadline(); ok && at.Before(deadline) {
		deadline = at
	}
	// Leave a short window for the last status call and cleanup, still
	// bounded by the original drain context.
	finalPollAt := deadline.Add(-min(100*time.Millisecond, max(0, deadline.Sub(began)/10)))
	var nextPoll time.Time
	finalPolled := false
	lastFault := make(map[string]string)
	warnChanged := func(message string, err error) {
		if err == nil {
			delete(lastFault, message)
			return
		}
		fault := safeError(err)
		if lastFault[message] != fault {
			slog.Warn(message, "error", fault)
			lastFault[message] = fault
		}
	}
	quiet := u.cfg.DrainQuiet
	cutoff := began.Add(u.cfg.DrainTimeout - quiet)
	earliest := began.Add(u.cfg.DrainMinWait)
	wait, cancel := context.WithCancel(ctx)
	defer cancel()
	stop := time.AfterFunc(time.Until(cutoff), cancel)
	defer stop.Stop()
	waiting := quiet > 0
	var still stillness
	if waiting {
		still.observe(u.activeState())
	}
	intakeNow := false
	endWait := func(until string) {
		waiting = false
		intakeNow = until == "deadline"
		cancel()
		stopPoll()
		slog.Info("drain stopped waiting for the spool to go quiet", "until", until, "waited_seconds", time.Since(began).Seconds())
	}
	if !waiting {
		stopPoll()
	}
	for ctx.Err() == nil {
		roundBegan := drainRoundStart{wall: time.Now(), policy: u.now()}
		if waiting && (!time.Now().Before(cutoff) || wait.Err() != nil) {
			endWait("deadline")
		}
		// Observe completion before intake: a flush that finishes during
		// this round must get another intake before we may return.
		select {
		case <-extDone:
			extDone = nil
		default:
		}
		round := ctx
		if waiting {
			round = wait
		}
		if err := u.takeClosed(round); round.Err() == nil {
			warnChanged("take segments closed during the drain", err)
		}
		if ctx.Err() != nil {
			break
		}
		if waiting {
			still.observe(u.activeState())
			now := time.Now()
			switch {
			case !now.Before(cutoff) || wait.Err() != nil:
				endWait("deadline")
			case still.stillFor(now) >= quiet && !now.Before(earliest):
				endWait("quiet")
			}
		}
		polled := false
		if !waiting {
			now := time.Now()
			if !now.Before(nextPoll) || (!finalPolled && !now.Before(finalPollAt)) {
				if err := u.Poll(ctx); ctx.Err() == nil {
					warnChanged("drain request trace uploads", err)
				}
				nextPoll = time.Now().Add(u.pollInterval())
				finalPolled = finalPolled || !now.Before(finalPollAt)
				polled = true
			} else if err := u.locked(&u.cleanupMu, func() error { return u.cleanupRound(ctx) }); ctx.Err() == nil {
				warnChanged("clean up drained request traces", err)
			}
			pending, err := u.drainPending(deadline)
			if ctx.Err() == nil {
				warnChanged("check pending drain work", err)
			}
			if extDone == nil && err == nil && !pending {
				return nil
			}
		}
		delay := u.drainDelay(deadline, roundBegan, polled)
		if intakeNow {
			delay = 0
			intakeNow = false
		}
		if waiting {
			now := time.Now()
			delay = min(delay, quiet/2, cutoff.Sub(now), max(quiet-still.stillFor(now), earliest.Sub(now)))
		}
		if !waiting {
			delay = min(delay, time.Until(nextPoll))
			if !finalPolled {
				delay = min(delay, time.Until(finalPollAt))
			}
		}
		timer := time.NewTimer(max(0, delay))
		select {
		case <-ctx.Done():
		case <-extDone:
		case <-timer.C:
		}
		timer.Stop()
	}
	if waiting {
		endWait("cut_short")
	}
	return ctx.Err()
}

// Delivery retries and holds use wall time; the breaker uses the policy
// clock. Keep both round starts so elapsed wakes compare within one clock.
type drainRoundStart struct {
	wall, policy time.Time
}

// Wake for a retry, lane or breaker resume between regular rounds. A wake
// that elapsed during this round gets one immediate round; older times do
// not cause a spin. Polling may also release work after delivery finished.
func (u *Uploader) drainDelay(deadline time.Time, roundBegan drainRoundStart, afterPoll bool) time.Duration {
	now := time.Now()
	remaining := deadline.Sub(now)
	delay := drainTick
	wakeAt := func(at, began, clockNow time.Time) {
		until := at.Sub(clockNow)
		if at.IsZero() || until >= remaining {
			return
		}
		if until > 0 {
			delay = min(delay, until)
		} else if at.After(began) {
			delay = 0
		}
	}
	wakeAt(u.policy.Breaker().ResumeAt(), roundBegan.policy, u.now())
	// Held(now) hides a hold that expired during this round. Query at the
	// round's start to retain its wake, including one that delayed a retry.
	for _, b := range u.store.Batches() {
		if b.State == journal.StateRetryWait {
			at := b.NextRetryAt
			if hold := u.policy.Held(roundBegan.wall, b.Destination); hold.Until.After(at) {
				at = hold.Until
			}
			wakeAt(at, roundBegan.wall, now)
		}
	}
	for _, seg := range u.store.Segments() {
		repreparable := seg.State == journal.StatePrepared && seg.Backend == u.name && !reprepareBlocked(seg)
		for lane, dest := range seg.Destinations {
			if dest.State == journal.StatePrepared {
				hold := u.policy.Held(roundBegan.wall, lane).Until
				if afterPoll && dest.BatchID == "" && (dest.Transport.Policy == u.prepPolicy || repreparable) && !hold.After(now) {
					return 0
				}
				wakeAt(hold, roundBegan.wall, now)
			}
		}
	}
	return delay
}

// drainPending counts only work that can progress before the deadline.
// Terminal and parked entries may retain their source, so a closed file
// alone does not mean it needs delivery. Timestamps compare by instant:
// journal JSON does not preserve a time.Time's location or monotonic data.
func (u *Uploader) drainPending(deadline time.Time) (bool, error) {
	type identity struct {
		name          string
		size, modTime int64
	}
	known := make(map[identity]journal.State)
	for _, seg := range u.store.Segments() {
		known[identity{seg.Name, seg.Size, seg.ModTime.UnixNano()}] = seg.State
		switch seg.State {
		case journal.StateDone, journal.StateQuarantined, journal.StateDiscovered, journal.StatePreparing:
			continue
		case journal.StatePrepared, journal.StateSubmitting:
			// Reprepare operates on the whole segment and waits for every
			// unfinished destination to leave its batch. Count those batches
			// below, but not stale work that cannot bypass them.
			blocked := reprepareBlocked(seg)
			for lane, dest := range seg.Destinations {
				if dest.State == journal.StateConfirmed {
					continue
				}
				if dest.BatchID == "" && dest.Transport.Policy != u.prepPolicy && blocked {
					continue
				}
				if b, ok := u.store.Batch(dest.BatchID); ok {
					if b.State == journal.StateStranded || (b.State == journal.StateRetryWait && !b.NextRetryAt.Before(deadline)) {
						continue
					}
					// Holds block submission, not confirmation of a saved job.
					if b.Receipt != nil {
						if b.Receipt.Backend == u.name {
							return true, nil
						}
						continue
					}
				}
				if !u.policy.Held(time.Now(), lane).Until.Before(deadline) {
					continue
				}
				return true, nil
			}
		default:
			return true, nil
		}
	}
	scan, err := segment.ScanFamilies(u.cfg.SourceDir, u.families())
	if err != nil {
		return true, err
	}
	for _, item := range scan.Closed {
		switch known[identity{filepath.Base(item.Path), item.Size, item.ModTime.UnixNano()}] {
		case "", journal.StateDiscovered, journal.StatePreparing:
			// Intake stops at the first file it cannot prepare. A breaker
			// may resume within the budget; a disk pause has no timer. Work
			// that can free space was counted above, so check current room.
			if u.policy.Breaker().ResumeAt().Sub(u.now()) >= time.Until(deadline) {
				return false, nil
			}
			decision, err := u.allowPrepare(item.Size)
			return decision.Allowed || err != nil, err
		}
	}
	return false, nil
}

// stillness tracks how long the active segments have stayed unchanged
// across the drain's scans.
type stillness struct {
	state string
	// valid says the last scan succeeded. An empty state is also what a
	// spool with no active segment gives, so it cannot mark a failure.
	valid bool
	since time.Time
	// now is the clock; nil uses time.Now. Tests set it.
	now func() time.Time
}

// observe records one scan of the active segments. A scan that failed says
// nothing about the writer, so it stops the window; the next successful
// scan starts a new one, as a change does.
func (s *stillness) observe(state string, err error) {
	if err != nil {
		s.valid = false
		return
	}
	if !s.valid || state != s.state {
		s.state, s.valid, s.since = state, true, s.clock()
	}
}

// stillFor is how long successful scans have shown the active segments
// unchanged at now, or zero when the last scan failed.
func (s *stillness) stillFor(now time.Time) time.Duration {
	if !s.valid {
		return 0
	}
	return now.Sub(s.since)
}

func (s *stillness) clock() time.Time {
	if s.now != nil {
		return s.now()
	}
	return time.Now()
}

// activeState names the active segments with their sizes and modification
// times. It changes when the frontend writes to its active segment or rolls
// to a new one, which also closes a segment. It reads only the active
// segments, so a large closed backlog costs the drain no extra stats. As in
// a full scan, a segment that vanished or is no longer a regular file is
// left out, and any other read failure fails the observation.
func (u *Uploader) activeState() (string, error) {
	paths, err := segment.ActivePaths(u.cfg.SourceDir, u.cfg.Prefixes())
	if err != nil {
		return "", err
	}
	var state strings.Builder
	for _, path := range paths {
		info, err := os.Lstat(path)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return "", fmt.Errorf("stat active request trace segment: %w", err)
		}
		if !info.Mode().IsRegular() {
			continue
		}
		fmt.Fprintf(&state, "%s|%d|%d\n", path, info.Size(), info.ModTime().UnixNano())
	}
	return state.String(), nil
}

// housekeeping drops old tombstones and refreshes the spool gauges.
func (u *Uploader) housekeeping() {
	if _, err := u.store.Sweep(); err != nil {
		slog.Warn("sweep the journal", "error", safeError(err))
	}
	segments := u.store.Segments()
	quarantined := 0
	for _, seg := range segments {
		if seg.State == journal.StateQuarantined {
			quarantined++
		}
	}
	u.updateSpoolGauges(pendingCandidates(segments))
	u.metrics.Set(telemetry.QuarantinedSegments, float64(quarantined), nil)
}

func (u *Uploader) countAuth(fault backend.Fault) {
	if fault.Reason == backend.ReasonAuth {
		u.metrics.Add(telemetry.AuthFailures, 1, telemetry.Labels{"stage": "api"})
	}
}

// errorClass is the bounded code the journal records for a fault.
func errorClass(fault backend.Fault) string {
	if fault.Reason != "" {
		return string(fault.Reason)
	}
	return reasonRejected
}

// faultText describes a fault without its cause, which can carry remote
// text, ids or paths.
func faultText(fault backend.Fault) string {
	return fmt.Sprintf("class=%s scope=%s reason=%s", fault.Class, fault.Scope, fault.Reason)
}

// withTimeout bounds one backend call, so a call that stalls does not hold
// the pass. Zero leaves the call bounded only by ctx.
func withTimeout(ctx context.Context, d time.Duration) (context.Context, context.CancelFunc) {
	if d <= 0 {
		return context.WithCancel(ctx)
	}
	return context.WithTimeout(ctx, d)
}

// removeFile deletes path and syncs its directory, so the delete survives a
// power loss before the caller records it. A file already gone is not an
// error; its directory is still synced, since an earlier delete may not be
// durable yet.
func removeFile(path string) error {
	if err := os.Remove(path); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	dir, err := os.Open(filepath.Dir(path))
	if err != nil {
		return fmt.Errorf("open directory for sync: %w", err)
	}
	syncErr := dir.Sync()
	if err := errors.Join(syncErr, dir.Close()); err != nil {
		return fmt.Errorf("sync directory: %w", err)
	}
	return nil
}

// safeError describes err for a log line without the paths that file
// system errors carry.
func safeError(err error) string {
	if err == nil {
		return ""
	}
	if joined, ok := err.(interface{ Unwrap() []error }); ok {
		var parts []string
		for _, e := range joined.Unwrap() {
			if e != nil {
				parts = append(parts, safeError(e))
			}
		}
		return strings.Join(parts, "; ")
	}
	var pathErr *fs.PathError
	if errors.As(err, &pathErr) {
		return pathErr.Op + ": " + pathErr.Err.Error()
	}
	var linkErr *os.LinkError
	if errors.As(err, &linkErr) {
		return linkErr.Op + ": " + linkErr.Err.Error()
	}
	return err.Error()
}
