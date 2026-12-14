// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package service

import (
	"context"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend/backendtest"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/journalfs"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/telemetry"
)

// A reported batch remains reported when a later eligible status cannot
// release it because its destination is held.
func TestAutoReleaseGaugeKeepsReportedBatchWhenStatusTurnsEligible(t *testing.T) {
	f := newAutoFixture(t, 1)
	f.u.faults.RetryAfterMax = 3 * time.Hour
	f.restart()
	pending := backendtest.StatusStep{Status: backend.StatusPending}
	failed := backendtest.StatusStep{Status: backend.StatusFailed}
	b := f.seed(1, backendtest.SubmitStep{Statuses: []backendtest.StatusStep{pending, pending, pending, failed}})
	wait := f.u.cfg.StrandedAutoReleaseWait
	f.poll()
	f.at(b.UpdatedAt.Add(wait))
	f.poll()
	f.at(b.UpdatedAt.Add(wait + time.Hour + time.Nanosecond))
	f.poll()
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
	x := b.UpdatedAt.Add(2 * time.Hour)
	f.at(x)
	holdAutoReleaseDestination(f, true)
	f.poll()
	f.batch(b.ID, journal.StateStranded)
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
	f.at(x.Add(time.Hour + time.Nanosecond))
	f.poll()
	f.batch(b.ID, journal.StateStranded)
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
}

// After a restart, a pending batch past the cutoff is counted after the
// first round (the read revokes the unread grace).
func TestAutoReleaseGaugeRevokesGraceForPendingAfterRestart(t *testing.T) {
	f := newAutoFixture(t, 1)
	b := f.seed(1, backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusPending}}})
	f.restart()
	f.at(b.UpdatedAt.Add(24 * time.Hour))
	f.poll()
	f.batch(b.ID, journal.StateStranded)
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
	f.at(f.now().Add(30 * time.Second))
	f.poll()
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
}

// A legacy batch whose release write fails stays counted in later rounds.
func TestAutoReleaseGaugeKeepsLegacyWriteFailureCounted(t *testing.T) {
	f := newAutoFixture(t, 1)
	b := f.seed(1, autoUnconfirmed())
	f.restart()
	blockAutoRecord(t, filepath.Join(f.u.cfg.StateDir, "batches", b.ID+".json"))
	f.at(b.UpdatedAt.Add(24 * time.Hour))
	f.poll()
	f.batch(b.ID, journal.StateStranded)
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
	f.at(f.now().Add(30 * time.Second))
	f.poll()
	f.batch(b.ID, journal.StateStranded)
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
}

// An unblock refreshes a pre-deadline failure and discovers a late success.
func TestAutoReleaseUnblockConfirmsLaterSuccess(t *testing.T) {
	f := newAutoFixture(t, 1)
	b := f.seed(1, backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusFailed}, {Status: backend.StatusSucceeded}}})
	f.at(b.UpdatedAt.Add(time.Second))
	f.poll()
	deadline := b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait)
	f.at(deadline)
	f.u.autoReleases = []autoReleaseAdmission{{at: deadline, segments: f.u.faults.CreatesPerMinute}}
	f.poll()
	f.at(deadline.Add(time.Minute))
	f.poll()
	f.batch(b.ID, journal.StateConfirmed)
	assertAutoReleaseStatusCalls(t, f, 2)
}

// Unblocking a short wait does not defer its first eligible read to 30 minutes.
func TestAutoReleaseUnblockReadsStatusBeforeNormalCadence(t *testing.T) {
	f := newAutoFixture(t, 1)
	b := f.seed(1, autoUnconfirmed())
	f.poll()
	deadline := b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait)
	f.at(deadline)
	f.u.autoReleases = []autoReleaseAdmission{{at: deadline, segments: f.u.faults.CreatesPerMinute}}
	f.poll()
	f.at(deadline.Add(time.Minute))
	f.poll()
	f.batch(b.ID, journal.StateReleased)
	assertAutoReleaseStatusCalls(t, f, 2)
}

// An ineligible unblock read resumes the normal cadence instead of polling every round.
func TestAutoReleaseUnblockReadsPendingOnlyOnce(t *testing.T) {
	f := newAutoFixture(t, 1)
	b := f.seed(1, backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusPending}}})
	f.at(b.UpdatedAt.Add(time.Second))
	f.poll()
	deadline := b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait)
	f.at(deadline)
	f.u.autoReleases = []autoReleaseAdmission{{at: deadline, segments: f.u.faults.CreatesPerMinute}}
	f.poll()
	unblocked := deadline.Add(time.Minute)
	for i := 0; i < 60; i++ {
		f.at(unblocked.Add(time.Duration(i) * 30 * time.Second))
		f.poll()
		assertAutoReleaseStatusCalls(t, f, 2)
	}
	assertAutoReleaseStatusCalls(t, f, 2)
	f.batch(b.ID, journal.StateStranded)
	f.at(unblocked.Add(30 * time.Minute))
	f.poll()
	assertAutoReleaseStatusCalls(t, f, 3)
}

// A failed write backs off from the fresh unblock read and retries after 30 minutes.
func TestAutoReleaseDeferredWriteFailureBacksOff(t *testing.T) {
	f := newAutoFixture(t, 1)
	b := f.seed(1, autoUnconfirmed())
	deadline := b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait)
	f.at(deadline)
	f.u.autoReleases = []autoReleaseAdmission{{at: deadline, segments: f.u.faults.CreatesPerMinute}}
	f.poll() // An eligible read at the deadline is cached while pacing blocks.
	restore := blockAutoRecord(t, filepath.Join(f.u.cfg.StateDir, "batches", b.ID+".json"))
	attempted := deadline.Add(time.Minute)
	f.at(attempted)
	f.poll()
	f.batch(b.ID, journal.StateStranded)
	restore()
	for _, elapsed := range []time.Duration{30 * time.Second, 30*time.Minute - time.Nanosecond} {
		f.at(attempted.Add(elapsed))
		f.poll()
		f.batch(b.ID, journal.StateStranded)
		assertAutoReleaseStatusCalls(t, f, 2)
	}
	f.at(attempted.Add(30 * time.Minute))
	f.poll()
	f.batch(b.ID, journal.StateReleased)
	assertAutoReleaseStatusCalls(t, f, 3)
}

// Checking all members reads only resend counts, without allocating segment copies.
func TestAutoReleaseAllowanceDoesNotCopySegments(t *testing.T) {
	f := newAutoFixture(t, 4)
	b := f.seed(1, autoUnconfirmed())
	if allocations := testing.AllocsPerRun(100, func() {
		count, allowed := f.u.autoReleaseAllowance(b)
		if count != 1 || !allowed {
			t.Fatal("lost resend allowance")
		}
	}); allocations != 0 {
		t.Errorf("allowance allocated %v times, want no segment copies", allocations)
	}
}

// The gauge snapshots exemptions before a journal wait without holding uploader state.
func TestJobAgeObservationDoesNotBlockStateBehindJournalWrite(t *testing.T) {
	f := newAutoFixture(t, 1)
	b := f.seed(1, autoUnconfirmed())
	if err := f.u.store.Close(); err != nil {
		t.Fatal(err)
	}
	entered, resume := make(chan struct{}), make(chan struct{})
	var armed atomic.Bool
	var once sync.Once
	store, err := journalfs.Open(context.Background(), journalfs.Config{SpoolDir: f.u.cfg.SourceDir, StateDir: f.u.cfg.StateDir, Holder: "age-test", LockWait: time.Second}, journalfs.Options{Now: func() time.Time {
		if armed.Load() {
			once.Do(func() { close(entered); <-resume })
		}
		return f.now()
	}})
	if err != nil {
		t.Fatal(err)
	}
	f.u.store = store
	f.u.releaseGaugeReady = true
	f.at(b.UpdatedAt.Add(24 * time.Hour))
	f.u.releaseExemptUntil[b.ID] = f.now().Add(time.Hour)
	armed.Store(true)
	writer := make(chan error, 1)
	go func() { writer <- store.CountFaults([]string{b.Members[0].SegmentID}) }()
	<-entered // The journal holds its mutex across the blocked write clock.
	snapshotTaken := make(chan struct{})
	var snapshotOnce sync.Once
	f.u.point = func(name string) {
		if name == pointJobAgeSnapshot {
			snapshotOnce.Do(func() { close(snapshotTaken) })
		}
	}
	observed := make(chan struct{})
	go func() { f.u.observeJobAges(f.now()); close(observed) }()
	<-snapshotTaken // Deletion must follow the snapshot, regardless of scheduling.
	select {
	case <-observed:
		t.Error("observation bypassed the blocked journal")
	default:
	}
	stateRead := make(chan struct{})
	go func() {
		f.u.polledAt(b.ID)
		f.u.stateMu.Lock()
		delete(f.u.releaseExemptUntil, b.ID)
		f.u.stateMu.Unlock()
		close(stateRead)
	}()
	select {
	case <-stateRead:
	case <-time.After(time.Second):
		// A deadlock watchdog only; the snapshot ordering comes from the signal.
		t.Error("journal wait blocked unrelated uploader state")
	}
	close(resume)
	if err := <-writer; err != nil {
		t.Fatal(err)
	}
	<-observed
	<-stateRead
	// This scan uses the exemption snapshot taken before the journal wait.
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 0)
	f.u.observeJobAges(f.now())
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
}

// Once an ineligible read exposes old work, later eligible reads cannot hide it again.
func TestAutoReleaseGaugeRevokesGraceOnLaterIneligibleRead(t *testing.T) {
	f := newAutoFixture(t, 1)
	f.u.faults.RetryAfterMax = 3 * time.Hour
	f.restart()
	b := f.seed(1, backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusFailed}, {Status: backend.StatusPending}, {Status: backend.StatusFailed}}})
	start := b.UpdatedAt.Add(24 * time.Hour)
	f.at(start)
	holdAutoReleaseDestination(f, true)
	f.poll()
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 0)
	f.at(start.Add(30 * time.Minute))
	f.poll()
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
	f.at(start.Add(time.Hour))
	f.poll()
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
	f.at(start.Add(time.Hour + time.Nanosecond))
	f.poll()
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
}

// An old backlog stays visible after an ineligible read, even if a later
// eligible read is held within the initial process-local grace hour.
func TestAutoReleaseGaugeKeepsReportedBacklogVisibleAfterRestart(t *testing.T) {
	f := newAutoFixture(t, 1)
	f.u.faults.RetryAfterMax = 3 * time.Hour
	f.restart()
	b := f.seed(1, backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusPending}, {Status: backend.StatusFailed}}})
	start := b.UpdatedAt.Add(24 * time.Hour)
	f.at(start)
	f.poll()
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
	for _, d := range []time.Duration{15 * time.Minute, 29 * time.Minute} {
		f.at(start.Add(d))
		f.poll()
		f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
	}
	f.at(start.Add(30 * time.Minute))
	holdAutoReleaseDestination(f, true)
	f.poll()
	f.batch(b.ID, journal.StateStranded)
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
	f.at(start.Add(59 * time.Minute))
	f.poll()
	f.batch(b.ID, journal.StateStranded)
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
	f.at(start.Add(time.Hour + time.Second))
	f.poll()
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
}

// Every unblock reads status again, even when the previous eligible read
// was taken at the deadline. A late success must not cause another send.
func TestAutoReleaseUnblockRefreshesDeadlineReadAndConfirmsSuccess(t *testing.T) {
	f := newAutoFixture(t, 1)
	b := f.seed(1, backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusFailed}, {Status: backend.StatusSucceeded}}})
	deadline := b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait)
	f.at(deadline)
	f.u.autoReleases = []autoReleaseAdmission{{at: deadline, segments: f.u.faults.CreatesPerMinute}}
	f.poll()
	assertAutoReleaseStatusCalls(t, f, 1)
	f.batch(b.ID, journal.StateStranded)
	for i := 1; i <= 50; i++ {
		at := deadline.Add(time.Duration(i) * 30 * time.Second)
		f.at(at)
		f.u.autoReleases = []autoReleaseAdmission{{at: at, segments: f.u.faults.CreatesPerMinute}}
		f.poll()
	}
	assertAutoReleaseStatusCalls(t, f, 1)
	f.batch(b.ID, journal.StateStranded)
	f.at(deadline.Add(26*time.Minute + 30*time.Second))
	f.poll()
	f.batch(b.ID, journal.StateConfirmed)
	assertAutoReleaseStatusCalls(t, f, 2)
	f.metric(telemetry.JobsAutoReleased, telemetry.Labels{"status": "failed"}, 0)
	f.metric(telemetry.SubmitsAmbiguous, nil, 0)
}

// A normal cadence read that becomes pending consumes the old deferral,
// so removing a hold does not cause an extra status call.
func TestAutoReleaseCadenceReadClearsPendingDeferral(t *testing.T) {
	f := newAutoFixture(t, 1)
	f.u.faults.RetryAfterMax = 31 * time.Minute
	f.restart()
	b := f.seed(1, backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusFailed}, {Status: backend.StatusPending}}})
	start := b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait)
	f.at(start)
	holdAutoReleaseDestination(f, true)
	f.poll()
	assertAutoReleaseStatusCalls(t, f, 1)
	f.at(start.Add(30 * time.Minute))
	f.poll()
	assertAutoReleaseStatusCalls(t, f, 2)
	f.at(start.Add(31 * time.Minute))
	if f.u.policy.Held(f.now(), b.Destination).Active(f.now()) {
		t.Fatal("fixture hold has not expired")
	}
	f.poll()
	f.batch(b.ID, journal.StateStranded)
	assertAutoReleaseStatusCalls(t, f, 2)
}

// A delayed spool observation must publish before the newer observation that
// sees a revoked exemption, so the operator gauge ends at the newer value.
func TestJobAgeObservationPublishesSnapshotsInOrder(t *testing.T) {
	f := newAutoFixture(t, 1)
	b := f.seed(1, autoUnconfirmed())
	f.at(b.UpdatedAt.Add(24 * time.Hour))
	f.u.releaseGaugeReady = true
	f.u.releaseExemptUntil[b.ID] = f.now().Add(time.Hour)
	snapshot, resume := make(chan struct{}), make(chan struct{})
	var observations atomic.Int32
	f.u.point = func(name string) {
		if name == pointJobAgeSnapshot && observations.Add(1) == 1 {
			close(snapshot)
			<-resume
		}
	}
	olderDone := make(chan struct{})
	go func() { f.u.observeJobAges(f.now()); close(olderDone) }()
	<-snapshot
	// Polling can revoke an exemption while the spool observer is paused.
	f.u.stateMu.Lock()
	delete(f.u.releaseExemptUntil, b.ID)
	f.u.stateMu.Unlock()
	newerDone := make(chan struct{})
	go func() { f.u.observeJobAges(f.now()); close(newerDone) }()
	select {
	case <-newerDone:
		t.Error("newer observation published before the older snapshot completed")
	case <-time.After(100 * time.Millisecond):
	}
	close(resume)
	for _, done := range []chan struct{}{olderDone, newerDone} {
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			t.Fatal("age observation stuck")
		}
	}
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
}
