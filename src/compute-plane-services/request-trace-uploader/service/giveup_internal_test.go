// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package service

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/config"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/cleanup"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/diskguard"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/journalfs"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/retry"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/segment"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/telemetry"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/uploadertest"
)

// giveUpFixture is an uploader on a full spool of closed segments with two
// destinations, primary and secondary, and the disk guard, cleaner and fault
// policy it runs with.
type giveUpFixture struct {
	u        *Uploader
	metrics  *telemetry.Memory
	closed   []segment.Segment
	segments []journal.Segment
	// spoolReads counts the spool reads cleanup makes for the highest index.
	spoolReads *atomic.Int64
}

// countingIndex counts the reads of the highest segment index.
type countingIndex struct {
	spoolIndex
	reads *atomic.Int64
}

func (c countingIndex) HighestIndex(prefix string) (int, bool, error) {
	c.reads.Add(1)
	return c.spoolIndex.HighestIndex(prefix)
}

// fullVolume reports the spool's segment files as used space on a volume
// that was full, plus extra used space nothing can free, at setup.
type fullVolume struct {
	dir          string
	total, extra uint64
}

func (v *fullVolume) segmentBytes() uint64 {
	entries, _ := os.ReadDir(v.dir)
	var used uint64
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".jsonl.gz") {
			continue
		}
		if info, err := e.Info(); err == nil {
			used += uint64(diskguard.DiskBytes(filepath.Join(v.dir, e.Name()), info.Size()))
		}
	}
	return used
}

func (v *fullVolume) Usage() (diskguard.Usage, error) {
	used := v.segmentBytes() + v.extra
	return diskguard.Usage{Total: v.total, Free: v.total - min(used, v.total)}, nil
}

// newGiveUpFixture writes closed segments, oldest first, and the active
// one, and fills the volume. extra is used space nothing can free.
func newGiveUpFixture(t *testing.T, closed int, extra uint64) giveUpFixture {
	t.Helper()
	spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
	start := time.Now().Add(-time.Hour)
	for i := range closed + 1 {
		path := spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd(fmt.Sprintf("r%d", i), uint64(i+1))).Bytes())
		at := start.Add(time.Duration(i) * time.Minute)
		if err := os.Chtimes(path, at, at); err != nil {
			t.Fatal(err)
		}
	}
	scan, err := segment.ScanDir(spool.Dir, []string{config.DefaultSegmentPrefix})
	if err != nil {
		t.Fatal(err)
	}
	if len(scan.Closed) != closed {
		t.Fatalf("spool has %d closed segments, want %d", len(scan.Closed), closed)
	}
	state := filepath.Join(spool.Dir, "request-trace-uploader-state")
	store, err := journalfs.Open(context.Background(), journalfs.Config{SpoolDir: spool.Dir, StateDir: state, Holder: "test", LockWait: time.Second}, journalfs.Options{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = store.Close() })
	metrics, err := telemetry.NewMemory("fake")
	if err != nil {
		t.Fatal(err)
	}
	faults := retry.DefaultConfig()
	faults.Transient = retry.Backoff{Base: time.Minute, Max: time.Minute}
	faults.ResumeJitter = 0
	policy, err := retry.NewPolicy(faults, nil)
	if err != nil {
		t.Fatal(err)
	}
	policy.IsolateLanes([]string{"primary", "secondary"})
	point := func(string) {}
	reads := &atomic.Int64{}
	u := &Uploader{
		cfg:        config.Config{SourceDir: spool.Dir, SegmentPrefix: config.DefaultSegmentPrefix},
		store:      store,
		point:      point,
		now:        time.Now,
		metrics:    metrics,
		policy:     policy,
		quarantine: diskguard.NewQuarantine(t.TempDir()),
	}
	u.cleaner = cleanup.New(cleanupJournal{store: store, point: point}, countingIndex{spoolIndex: spoolIndex{dir: spool.Dir}, reads: reads}, cleanup.Options{Counter: counterFor(metrics)})

	f := giveUpFixture{u: u, metrics: metrics, closed: scan.Closed, spoolReads: reads}
	for i, item := range scan.Closed {
		seg, _, err := store.Discover(journal.SegmentInfo{
			Name: filepath.Base(item.Path), Prefix: config.DefaultSegmentPrefix, Index: item.Index,
			Size: item.Size, ModTime: item.ModTime, SHA256: fmt.Sprintf("%064d", i+1),
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := store.BeginPrepare(seg.ID); err != nil {
			t.Fatal(err)
		}
		transports := map[string]journal.Transport{}
		for _, lane := range []string{"primary", "secondary"} {
			path := journalfs.TransportPath(store.TransportDir(), seg.ID, lane, ".jsonl.gz")
			if err := os.WriteFile(path, []byte("x"), 0o600); err != nil {
				t.Fatal(err)
			}
			transports[lane] = journal.Transport{Path: path, Bytes: 1, Rows: 1}
		}
		if err := store.MarkPrepared(seg.ID, "fake", transports); err != nil {
			t.Fatal(err)
		}
		f.segments = append(f.segments, seg)
	}
	volume := &fullVolume{dir: spool.Dir, extra: extra}
	volume.total = volume.segmentBytes() + extra
	guardConfig, _ := spoolGuardConfig(config.SpoolPolicy{}).Resolve(1)
	u.guard, err = diskguard.New(guardConfig, volume, u.quarantine, spoolSegments{u: u}, diskguard.Options{Counter: counterFor(metrics), Gauges: gaugesFor(metrics)})
	if err != nil {
		t.Fatal(err)
	}
	return f
}

// confirmIn records that destination lane confirmed segment i.
func (f giveUpFixture) confirmIn(t *testing.T, i int, lane string) {
	t.Helper()
	seg, _ := f.u.store.Segment(f.segments[i].ID)
	dest := seg.Destinations[lane]
	b := journal.Batch{ID: fmt.Sprintf("b%d-%s", i, lane), Backend: "fake", Destination: lane, Members: []journal.Member{{SegmentID: seg.ID, Path: dest.Transport.Path, Rows: 1}}}
	if err := f.u.store.CreateBatch(b); err != nil {
		t.Fatal(err)
	}
	if err := f.u.store.SetReceipt(b.ID, journal.Receipt{Backend: "fake", ID: "job-" + b.ID, Exported: true}); err != nil {
		t.Fatal(err)
	}
	if err := f.u.store.ConfirmBatch(b.ID); err != nil {
		t.Fatal(err)
	}
}

// holdPrimary fails three items alike in primary at at, which holds primary
// for a minute.
func (f giveUpFixture) holdPrimary(t *testing.T, at time.Time) {
	t.Helper()
	unknown := backend.Fault{Class: backend.ClassRetryable, Scope: backend.ScopeUnknown, Reason: backend.ReasonProcessingFailed}
	for _, key := range []string{"a", "b", "c"} {
		f.u.policy.Failed(at, backend.Capabilities{MaxBatchFiles: 16}, retry.Failure{Key: key, Lane: "primary", Stage: retry.StageJob, JobID: true, Fault: unknown, Attempts: 1})
	}
	if !f.u.policy.LaneHold(at, "primary").Active(at) {
		t.Fatal("primary is not held after three items failed alike in it")
	}
}

func (f giveUpFixture) gone(i int) bool {
	_, err := os.Stat(f.closed[i].Path)
	return os.IsNotExist(err)
}

func (f giveUpFixture) givenUp() float64 {
	n, _ := f.metrics.Value(telemetry.SegmentsGivenUp, telemetry.Labels{"destination": "primary"})
	return n
}

// When primary's hold ends between guard passes, no probe has shown it
// works again yet. The older segment secondary already has stays the one to
// give up, so the guard does not evict a newer segment no destination has.
func TestAFullSpoolGivesUpAPartlyDeliveredSegmentAfterItsHoldEndsBeforeAProbe(t *testing.T) {
	f := newGiveUpFixture(t, 2, 0)
	f.confirmIn(t, 0, "secondary")
	f.holdPrimary(t, time.Now().Add(-time.Hour))

	f.u.enforceDiskBounds()

	if evicted, _ := f.metrics.Value(telemetry.SegmentsEvicted, nil); evicted != 0 || !f.gone(0) || f.gone(1) {
		t.Fatalf("segments_evicted = %v, older gone %v, newer gone %v; want the older segment given up and the newer one, which no destination has, kept", evicted, f.gone(0), f.gone(1))
	}
	if f.givenUp() != 1 {
		t.Fatalf("segments_given_up for primary = %v, want 1", f.givenUp())
	}
}

func TestGiveUpClearsOnlyItsSegmentsSoloState(t *testing.T) {
	f := newGiveUpFixture(t, 2, 0)
	f.confirmIn(t, 0, "secondary")
	f.holdPrimary(t, time.Now())
	f.u.solo = map[string]bool{f.segments[0].ID: true, f.segments[1].ID: true}
	if err := f.u.giveUp(f.segments[0].ID); err != nil {
		t.Fatal(err)
	}
	if !f.gone(0) {
		t.Fatal("given-up segment was not cleaned up")
	}
	if f.u.isSolo(f.segments[0].ID) {
		t.Fatal("given-up segment leaked solo state")
	}
	if !f.u.isSolo(f.segments[1].ID) {
		t.Fatal("give-up cleared an unfinished segment's solo state")
	}
}

// Once primary has worked again after its hold, the segment it still owes
// is sent soon, so it is no longer given up.
func TestAFullSpoolKeepsAPartlyDeliveredSegmentOnceItsDestinationWorksAgain(t *testing.T) {
	f := newGiveUpFixture(t, 2, 0)
	f.confirmIn(t, 0, "secondary")
	f.holdPrimary(t, time.Now().Add(-time.Hour))
	f.u.policy.Succeeded(time.Now(), "primary", "d")

	f.u.enforceDiskBounds()

	if f.givenUp() != 0 || f.gone(0) {
		t.Fatalf("segments_given_up for primary = %v, older gone %v; want nothing given up once primary works again", f.givenUp(), f.gone(0))
	}
}

// Every give-up in one guard pass shares one cleanup round, as a cleanup
// pass does, so the spool is read for its highest index once, not once per
// segment given up, while intake and submits wait.
func TestGiveUpsInOneGuardPassReadTheSpoolOnce(t *testing.T) {
	// Used space nothing can free keeps the spool above its watermark, so
	// the pass gives up every segment it can.
	f := newGiveUpFixture(t, 3, 1<<30)
	for i := range 3 {
		f.confirmIn(t, i, "secondary")
	}
	f.holdPrimary(t, time.Now())

	f.u.enforceDiskBounds()

	if f.givenUp() != 3 || !f.gone(0) || !f.gone(1) || !f.gone(2) {
		t.Fatalf("segments_given_up for primary = %v, gone %v %v %v; want all three given up and deleted", f.givenUp(), f.gone(0), f.gone(1), f.gone(2))
	}
	if reads := f.spoolReads.Load(); reads != 1 {
		t.Fatalf("the guard pass read the spool's highest index %d times, want once", reads)
	}
}
