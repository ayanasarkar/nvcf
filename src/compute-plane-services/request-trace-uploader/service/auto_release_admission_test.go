// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package service

import (
	"bytes"
	"context"
	"fmt"
	"log/slog"
	"strings"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend/backendtest"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/retry"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/telemetry"
)

func holdAutoReleaseDestination(f *autoFixture, global bool) {
	if !global {
		f.u.policy.IsolateLanes([]string{defaultLane, "other"})
	}
	scope := backend.ScopeUnknown
	if global {
		scope = backend.ScopeBackend
	}
	for _, key := range []string{"a", "b", "c"} {
		f.u.policy.Failed(f.now(), f.u.caps, retry.Failure{Key: key, Lane: defaultLane, Stage: retry.StageSubmit, Fault: backend.Fault{Class: backend.ClassRetryable, Scope: scope, Reason: backend.ReasonUnavailable, RetryAfter: 3 * time.Hour}})
	}
	if !f.u.policy.Held(f.now(), defaultLane).Active(f.now()) {
		f.t.Fatal("fixture did not hold destination")
	}
}

func assertAutoReleaseStatusCalls(t *testing.T, f *autoFixture, want int) {
	t.Helper()
	if got := f.fake.Jobs()[0].StatusCalls; got != want {
		t.Errorf("status calls = %d, want %d", got, want)
	}
}

// An oversized batch must make progress,
// and a held lane must decide independently of pacing.
func TestAutoReleaseAdmitsOversizedBatchIntoEmptyWindow(t *testing.T) {
	f := newAutoFixture(t, 4)
	f.u.faults.CreatesPerMinute = 3
	b := f.seed(1, autoUnconfirmed())
	f.at(b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait))
	f.poll()
	f.batch(b.ID, journal.StateReleased)
	for _, m := range b.Members {
		s, _ := f.u.store.Segment(m.SegmentID)
		if s.ResendsTo(defaultLane) != 2 {
			t.Errorf("member %s resends = %d", m.SegmentID, s.ResendsTo(defaultLane))
		}
	}
}

func TestAutoReleaseHeldBatchReadsOncePerHalfHour(t *testing.T) {
	for _, global := range []bool{false, true} {
		t.Run(fmt.Sprint(global), func(t *testing.T) {
			f := newAutoFixture(t, 1)
			b := f.seed(1, autoUnconfirmed())
			start := b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait)
			f.at(start)
			holdAutoReleaseDestination(f, global)
			for i := 0; i < 60; i++ {
				f.at(start.Add(time.Duration(i) * 30 * time.Second))
				f.poll()
			}
			assertAutoReleaseStatusCalls(t, f, 1)
			f.batch(b.ID, journal.StateStranded)
			f.at(start.Add(30 * time.Minute))
			f.poll()
			assertAutoReleaseStatusCalls(t, f, 2)
		})
	}
}

func TestAutoReleaseDefersStatusWhileAdmissionBlocked(t *testing.T) {
	for _, reason := range []string{"pace", "lane", "global", "drain"} {
		t.Run(reason, func(t *testing.T) {
			f := newAutoFixture(t, 1)
			b := f.seed(1, autoUnconfirmed())
			// Read after strand time, but before the release deadline.
			f.at(b.UpdatedAt.Add(time.Second))
			f.poll()
			deadline := b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait)
			f.at(deadline)
			switch reason {
			case "pace":
				f.u.autoReleases = []autoReleaseAdmission{{at: deadline, segments: f.u.faults.CreatesPerMinute}}
			case "lane":
				holdAutoReleaseDestination(f, false)
			case "global":
				holdAutoReleaseDestination(f, true)
			case "drain":
				f.u.beginDrain()
			}
			f.poll()
			f.at(deadline.Add(30 * time.Second))
			f.poll()
			assertAutoReleaseStatusCalls(t, f, 1)
			f.batch(b.ID, journal.StateStranded)
			if reason == "pace" {
				f.at(deadline.Add(time.Minute))
				f.poll()
				f.batch(b.ID, journal.StateReleased)
				assertAutoReleaseStatusCalls(t, f, 2)
			}
		})
	}
}

func TestAutoReleaseRefreshesPreStrandStatusOnUnblock(t *testing.T) {
	for _, status := range []backend.Status{backend.StatusPending, backend.StatusFailed, backend.StatusNotFound, "", "unknown"} {
		t.Run(string(status), func(t *testing.T) {
			f := newAutoFixture(t, 1)
			b := f.seed(1, backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: status}}})
			// A read at the strand time is not a read after it, even if failed.
			f.poll()
			deadline := b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait)
			f.at(deadline)
			f.u.autoReleases = []autoReleaseAdmission{{at: deadline, segments: f.u.faults.CreatesPerMinute}}
			f.poll()
			f.at(deadline.Add(time.Minute))
			f.poll()
			want := journal.StateStranded
			if status == backend.StatusFailed || status == backend.StatusNotFound {
				want = journal.StateReleased
			}
			f.batch(b.ID, want)
			assertAutoReleaseStatusCalls(t, f, 2)
			f.at(b.UpdatedAt.Add(30 * time.Minute))
			f.poll()
			assertAutoReleaseStatusCalls(t, f, 2)
		})
	}
}

func TestAutoReleaseCountsOnlyReleaseTransition(t *testing.T) {
	f := newAutoFixture(t, 1)
	b := f.seed(1, autoUnconfirmed())
	f.at(b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait))
	if err := f.u.autoRelease(b, backend.StatusFailed, f.now()); err != nil {
		t.Fatal(err)
	}
	_ = f.u.autoRelease(b, backend.StatusFailed, f.now())
	f.metric(telemetry.SubmitsAmbiguous, nil, 1)
	f.metric(telemetry.JobsAutoReleased, telemetry.Labels{"status": "failed"}, 1)
	if len(f.u.autoReleases) != 1 {
		t.Errorf("admissions = %d, want 1", len(f.u.autoReleases))
	}
}

func TestAutoReleaseDrainSerializesRelease(t *testing.T) {
	for _, operation := range []string{"drain", "release"} {
		t.Run(operation, func(t *testing.T) {
			f := newAutoFixture(t, 1)
			b := f.seed(1, autoUnconfirmed())
			f.at(b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait))
			entered := make(chan struct{})
			f.u.point = func(name string) {
				if name == pointDrainLockAttempt {
					close(entered)
				}
			}
			f.u.drainMu.Lock()
			done := make(chan struct{})
			go func() {
				defer close(done)
				if operation == "drain" {
					f.u.beginDrain()
				} else {
					_ = f.u.autoRelease(b, backend.StatusFailed, f.now())
				}
			}()
			select {
			case <-entered:
			case <-time.After(5 * time.Second):
				t.Error("operation did not reach the shared drain lock")
			}
			// Entry is observed above. This bounded window checks non-completion,
			// rather than assuming the goroutine has started after a delay.
			select {
			case <-done:
				t.Error("operation bypassed the shared drain lock")
			case <-time.After(50 * time.Millisecond):
			}
			// Simulate Run winning the same lock before the release can write.
			f.u.draining.Store(true)
			f.u.drainMu.Unlock()
			select {
			case <-done:
			case <-time.After(5 * time.Second):
				t.Fatal("operation stuck")
			}
			f.batch(b.ID, journal.StateStranded)
		})
	}
}

// Each segment has independent durable history. The last member, not the
// first one, exhausts the allowance.
func TestAutoReleaseChecksEveryMemberAllowance(t *testing.T) {
	f := newAutoFixture(t, 2)
	b := f.seed(1, autoUnconfirmed())
	if err := f.u.store.ReleaseStranded(b.ID); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 2; i++ {
		history := journal.Batch{ID: fmt.Sprintf("extra-%d", i), Backend: f.u.name, Destination: defaultLane, Members: b.Members[1:]}
		if err := f.u.store.CreateBatch(history); err != nil {
			t.Fatal(err)
		}
		if err := f.u.store.ReleaseForResend(history.ID); err != nil {
			t.Fatal(err)
		}
	}
	b.ID = "mixed"
	if err := f.u.store.CreateBatch(b); err != nil {
		t.Fatal(err)
	}
	if err := f.u.store.SetReceipt(b.ID, *b.Receipt); err != nil {
		t.Fatal(err)
	}
	if err := f.u.store.MarkBatchStranded(b.ID); err != nil {
		t.Fatal(err)
	}
	b = f.batch(b.ID, journal.StateStranded)
	f.at(b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait))
	f.poll()
	f.batch(b.ID, journal.StateStranded)
	f.metric(telemetry.SubmitsAmbiguous, nil, 0)
}

func TestAutoReleaseStrandLogSaysWhetherReleaseRemains(t *testing.T) {
	for _, count := range []int{1, 4} {
		t.Run(fmt.Sprint(count), func(t *testing.T) {
			f := newAutoFixture(t, 1)
			b := f.seed(count, autoUnconfirmed())
			b = replacementAutoReleaseBatch(f, b)
			var logs bytes.Buffer
			old := slog.Default()
			slog.SetDefault(slog.New(slog.NewJSONHandler(&logs, nil)))
			defer slog.SetDefault(old)
			if err := f.u.resendOnce(b); err != nil {
				t.Fatal(err)
			}
			want := "automatic release after the wait if its status is failed or not_found"
			if count == 4 {
				want = "no automatic release left; kept for an operator"
			}
			if count == 1 && strings.Contains(logs.String(), "it is kept for an operator") {
				t.Errorf("strand message contradicts automatic release: %s", logs.String())
			}
			if !strings.Contains(logs.String(), want) {
				t.Errorf("guidance missing: %s", logs.String())
			}
			if strings.Contains(logs.String(), `"job"`) {
				t.Fatal("strand logged job id")
			}
		})
	}
}

// A separate exhausted batch checks the
// gauge so SubmittedAt and UpdatedAt cannot accidentally be interchanged.
func TestAutoReleaseUsesStrandTimeForWaitAndGauge(t *testing.T) {
	for _, exhausted := range []bool{false, true} {
		t.Run(fmt.Sprint(exhausted), func(t *testing.T) {
			f := newAutoFixture(t, 1)
			count := 1
			if exhausted {
				count = 4
			}
			b := f.seed(count, autoUnconfirmed())
			b = replacementAutoReleaseBatch(f, b)
			f.at(f.now().Add(5 * time.Hour))
			if err := f.u.store.MarkBatchStranded(b.ID); err != nil {
				t.Fatal(err)
			}
			b = f.batch(b.ID, journal.StateStranded)
			f.at(b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait - time.Nanosecond))
			f.poll()
			f.batch(b.ID, journal.StateStranded)
			f.metric(telemetry.JobsStrandedNeedsOperator, nil, 0)
			f.at(b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait))
			f.poll()
			if !exhausted {
				f.batch(b.ID, journal.StateReleased)
				return
			}
			cutoff := b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait + time.Hour)
			f.at(cutoff)
			f.poll()
			f.metric(telemetry.JobsStrandedNeedsOperator, nil, 0)
			f.at(cutoff.Add(time.Nanosecond))
			f.poll()
			f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
		})
	}
}

func replacementAutoReleaseBatch(f *autoFixture, previous journal.Batch) journal.Batch {
	f.t.Helper()
	if err := f.u.store.ReleaseStranded(previous.ID); err != nil {
		f.t.Fatal(err)
	}
	b := journal.Batch{ID: "replacement", Backend: f.u.name, Destination: previous.Destination, Members: previous.Members}
	if err := f.u.store.CreateBatch(b); err != nil {
		f.t.Fatal(err)
	}
	if err := f.u.store.SetReceipt(b.ID, *previous.Receipt); err != nil {
		f.t.Fatal(err)
	}
	return f.batch(b.ID, journal.StateSubmitted)
}

func TestAutoReleaseRoomCheckDoesNotMutate(t *testing.T) {
	f := newAutoFixture(t, 0)
	now := f.now()
	f.u.autoReleases = []autoReleaseAdmission{{at: now.Add(-time.Minute), segments: 3}}
	if !f.u.autoReleaseRoom(now, 1) {
		t.Fatal("expired admission blocked work")
	}
	if len(f.u.autoReleases) != 1 {
		t.Fatal("room probe mutated admission history")
	}
}

func TestAutoReleaseUpgradeBacklogDoesNotRaiseGaugeWhileDraining(t *testing.T) {
	f := newAutoFixture(t, 4)
	if err := f.u.intake(context.Background(), true); err != nil {
		t.Fatal(err)
	}
	for i, s := range f.u.store.Segments() {
		tr := s.Destinations[defaultLane].Transport
		b := journal.Batch{ID: fmt.Sprintf("legacy-%d", i), Backend: f.u.name, Destination: defaultLane, Members: []journal.Member{{SegmentID: s.ID, Path: tr.Path, SHA256: tr.SHA256, Bytes: tr.Bytes, Rows: tr.Rows}}}
		if err := f.u.store.CreateBatch(b); err != nil {
			t.Fatal(err)
		}
		if err := f.u.store.SetReceipt(b.ID, journal.Receipt{Backend: f.u.name, ID: "expired-receipt", At: f.now(), Exported: true}); err != nil {
			t.Fatal(err)
		}
		if err := f.u.store.MarkBatchStranded(b.ID); err != nil {
			t.Fatal(err)
		}
	}
	f.restart()
	f.u.faults.CreatesPerMinute = 1
	f.at(f.now().Add(24 * time.Hour))
	start := f.now()
	for i := 0; i < 4; i++ {
		f.at(start.Add(time.Duration(i) * time.Minute))
		f.poll()
		f.metric(telemetry.JobsStrandedNeedsOperator, nil, 0)
		f.batch(fmt.Sprintf("legacy-%d", i), journal.StateReleased)
	}
}

func TestAutoReleaseGaugeAdmissionGraceExpires(t *testing.T) {
	f := newAutoFixture(t, 1)
	f.u.faults.RetryAfterMax = 3 * time.Hour
	f.restart()
	b := f.seed(1, autoUnconfirmed())
	f.at(b.UpdatedAt.Add(24 * time.Hour))
	holdAutoReleaseDestination(f, false)
	start := f.now()
	f.poll()
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 0)
	f.at(start.Add(30 * time.Minute))
	holdAutoReleaseDestination(f, false)
	f.poll()
	f.at(start.Add(time.Hour))
	f.poll()
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 0)
	f.at(start.Add(time.Hour + time.Nanosecond))
	f.poll()
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
	// The spool observer must also age the exemption while polling is slow.
	f.u.observeJobAges(f.now().Add(time.Minute))
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
}

func TestAutoReleaseRefreshesPreDeadlineStatusOnUnblock(t *testing.T) {
	for _, status := range []backend.Status{backend.StatusFailed, backend.StatusNotFound, backend.StatusPending, "", "unknown"} {
		t.Run(string(status), func(t *testing.T) {
			f := newAutoFixture(t, 1)
			b := f.seed(1, backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: status}}})
			f.at(b.UpdatedAt.Add(time.Second))
			f.poll()
			deadline := b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait)
			f.at(deadline)
			f.u.autoReleases = []autoReleaseAdmission{{at: deadline, segments: f.u.faults.CreatesPerMinute}}
			f.poll()
			f.at(deadline.Add(time.Minute))
			f.poll()
			want := journal.StateStranded
			if status == backend.StatusFailed || status == backend.StatusNotFound {
				want = journal.StateReleased
			}
			f.batch(b.ID, want)
			assertAutoReleaseStatusCalls(t, f, 2)
		})
	}
}

func TestAutoReleaseCanceledRoundDoesNotRelease(t *testing.T) {
	f := newAutoFixture(t, 1)
	b := f.seed(1, autoUnconfirmed())
	f.at(b.UpdatedAt.Add(time.Second))
	f.poll()
	deadline := b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait)
	f.at(deadline)
	f.u.autoReleases = []autoReleaseAdmission{{at: deadline, segments: f.u.faults.CreatesPerMinute}}
	f.poll()
	f.at(deadline.Add(time.Minute))
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := f.u.Poll(ctx); err == nil {
		t.Error("canceled poll returned no error")
	}
	f.batch(b.ID, journal.StateStranded)
}
