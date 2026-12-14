// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package service

import (
	"context"
	"errors"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"testing/synctest"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend/backendtest"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/config"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/retry"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/uploadertest"
)

// newInternalUploader builds an uploader on spool, with fast fault waits,
// that the test closes when it ends.
func newInternalUploader(t *testing.T, spool *uploadertest.Spool, client backend.Client) *Uploader {
	t.Helper()
	secrets := filepath.Join(t.TempDir(), "secrets.json")
	if err := os.WriteFile(secrets, []byte("{}"), 0o600); err != nil {
		t.Fatal(err)
	}
	env := map[string]string{config.EnvSourceDir: spool.Dir, config.EnvBackend: string(config.BackendDebug), config.EnvSecretsFile: secrets}
	if value := os.Getenv("RTU_TEST_LANE_CONCURRENCY"); value != "" {
		env[config.EnvLaneConcurrency] = value
	}
	cfg, err := config.LoadStrict(func(name string) (string, bool) {
		value, ok := env[name]
		return value, ok
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	faults := retry.DefaultConfig()
	faults.Transient = retry.Backoff{Base: 10 * time.Millisecond, Max: 50 * time.Millisecond}
	faults.ResumeJitter = 0
	// These fixtures test pipeline state, not the production create budget.
	faults.CreatesPerMinute = 60000
	faults.CreateBurst = 1000
	u, err := NewUploader(cfg, client, Options{Faults: &faults})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = u.Close() })
	return u
}

type drainContextBackend struct {
	*backendtest.Fake
	submitting chan context.Context
}

func (b *drainContextBackend) Submit(ctx context.Context, _ backend.SubmitRequest) (string, error) {
	b.submitting <- ctx
	<-ctx.Done()
	return "", ctx.Err()
}

type drainContextTask struct {
	hookTask
	flushing chan context.Context
}

func (s *drainContextTask) Flush(ctx context.Context) error {
	s.flushing <- ctx
	<-ctx.Done()
	return ctx.Err()
}

func TestRunArmsDrainDeadlinesBeforeWaitingForRelease(t *testing.T) {
	spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
	spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("closed", 1)).Bytes())
	spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("active", 2)).Bytes())
	fake := &drainContextBackend{Fake: backendtest.NewFake(), submitting: make(chan context.Context, 1)}
	task := &drainContextTask{flushing: make(chan context.Context, 1)}
	u := newInternalUploader(t, spool, fake)
	u.cfg.HealthAddr = "127.0.0.1:0"
	u.cfg.DrainTimeout = 200 * time.Millisecond
	u.cfg.DrainQuiet = 100 * time.Millisecond
	u.ext.Spool = task
	attempted := make(chan struct{}, 1)
	u.point = func(name string) {
		if name == pointDrainLockAttempt {
			attempted <- struct{}{}
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan error, 1)
	go func() { done <- u.Run(ctx) }()
	// Join Run before the fixture closes its journal, including on failure.
	defer func() {
		cancel()
		select {
		case err := <-done:
			if err != nil {
				t.Errorf("Run: %v", err)
			}
		case <-time.After(5 * time.Second):
			t.Error("Run did not finish after releasing the drain lock")
		}
	}()
	waitContext := func(ch <-chan context.Context) context.Context {
		t.Helper()
		select {
		case ctx := <-ch:
			return ctx
		case <-time.After(5 * time.Second):
			t.Fatal("background work did not start")
			return nil
		}
	}
	scanning := waitContext(fake.submitting)
	periodic := waitContext(task.flushing)
	// Model ReleaseStranded holding the boundary across a journal write.
	u.drainMu.Lock()
	defer u.drainMu.Unlock()
	cancel()
	select {
	case <-attempted:
	case <-time.After(5 * time.Second):
		t.Fatal("shutdown did not attempt the drain lock")
	}
	for _, work := range []struct {
		name string
		ctx  context.Context
	}{{"scan cutoff", scanning}, {"drain timeout", periodic}} {
		select {
		case <-work.ctx.Done():
		case <-time.After(5 * time.Second):
			t.Errorf("%s was not armed while shutdown waited for the drain lock", work.name)
		}
	}
}

func TestRunCutsOffExtensionBeforeWaitingForRelease(t *testing.T) {
	for _, mode := range []struct {
		name    string
		ungated []string
	}{{"gated only", nil}, {"with ungated paths", []string{"/callback"}}} {
		t.Run(mode.name, func(t *testing.T) {
			spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
			task := &drainContextTask{flushing: make(chan context.Context, 1)}
			u := newInternalUploader(t, spool, backendtest.NewFake())
			u.cfg.HealthAddr = "127.0.0.1:0"
			u.cfg.DrainTimeout = 200 * time.Millisecond
			u.cfg.DrainQuiet = 100 * time.Millisecond
			listener, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = listener.Close() })
			requestStarted := make(chan context.Context, 1)
			u.extraLn = listener
			u.ext = Extension{Addr: listener.Addr().String(), Spool: task, UngatedPaths: mode.ungated, Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/callback" {
					w.WriteHeader(http.StatusNoContent)
					return
				}
				requestStarted <- r.Context()
				<-r.Context().Done()
			})}
			attempted := make(chan struct{}, 1)
			u.point = func(name string) {
				if name == pointDrainLockAttempt {
					attempted <- struct{}{}
				}
			}
			ctx, cancel := context.WithCancel(context.Background())
			done := make(chan error, 1)
			go func() { done <- u.Run(ctx) }()
			defer func() {
				cancel()
				select {
				case err := <-done:
					if err != nil {
						t.Errorf("Run: %v", err)
					}
				case <-time.After(5 * time.Second):
					t.Error("Run did not finish after releasing the drain lock")
				}
			}()
			// The periodic flush starts after readiness and admission are set.
			select {
			case <-task.flushing:
			case <-time.After(5 * time.Second):
				t.Fatal("periodic flush did not start")
			}
			requestCtx, cancelRequest := context.WithCancel(context.Background())
			request, err := http.NewRequestWithContext(requestCtx, http.MethodPost, "http://"+listener.Addr().String()+"/hook", nil)
			if err != nil {
				cancelRequest()
				t.Fatal(err)
			}
			client := &http.Client{Transport: &http.Transport{DisableKeepAlives: true}}
			posted := make(chan struct{})
			go func() {
				defer close(posted)
				if resp, err := client.Do(request); err == nil {
					_ = resp.Body.Close()
				}
			}()
			defer func() {
				cancelRequest()
				select {
				case <-posted:
				case <-time.After(5 * time.Second):
					t.Error("extension client did not finish")
				}
			}()
			var handlerCtx context.Context
			select {
			case handlerCtx = <-requestStarted:
			case <-time.After(5 * time.Second):
				t.Fatal("gated request did not start")
			}
			u.drainMu.Lock()
			defer u.drainMu.Unlock()
			cancel()
			select {
			case <-attempted:
			case <-time.After(5 * time.Second):
				t.Fatal("shutdown did not attempt the drain lock")
			}
			// No client timeout or cancellation can satisfy this assertion.
			// The watchdog allows scheduling slack around the 100 ms listener
			// deadline, but the release lock remains held throughout the wait.
			select {
			case <-handlerCtx.Done():
			case <-time.After(5 * time.Second):
				t.Error("gated request was not cut off while shutdown waited for the drain lock")
			}
			if len(mode.ungated) > 0 {
				callbackClient := &http.Client{Timeout: 5 * time.Second}
				resp, err := callbackClient.Get("http://" + listener.Addr().String() + "/callback")
				if err != nil {
					t.Fatalf("ungated request: %v", err)
				}
				_ = resp.Body.Close()
				callbackClient.CloseIdleConnections()
				if resp.StatusCode != http.StatusNoContent {
					t.Errorf("ungated status = %d, want 204 while Run holds the spool", resp.StatusCode)
				}
			}
		})
	}
}

func TestDrainTakesClosedWorkBeyondThePrepareAheadBound(t *testing.T) {
	spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
	for range 21 {
		spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("backlog", 1)).Bytes())
	}
	fake := backendtest.NewFake()
	fake.SetCapabilities(backend.Capabilities{ConcurrentDestinations: true, AcceptedFormats: []backend.Format{backend.FormatGzipJSONL}, Exports: true, MaxBatchFiles: 16})
	u := newInternalUploader(t, spool, fake)
	u.cfg.DrainQuiet = 0
	u.cfg.StatusInterval = 100 * time.Millisecond
	if err := u.start(context.Background()); err != nil {
		t.Fatal(err)
	}
	u.draining.Store(true)
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	if err := u.drain(ctx, time.Now(), nil, func() {}); err != nil {
		t.Fatal(err)
	}
	files := 0
	for _, job := range fake.Jobs() {
		files += len(job.Files)
	}
	if files != 20 {
		t.Fatalf("exported files = %d, want all 20 closed segments", files)
	}
}

func TestDrainWaitsForAPreparedLaneHold(t *testing.T) {
	spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
	spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("held", 1)).Bytes())
	spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("active", 2)).Bytes())
	fake := backendtest.NewFake()
	u := newInternalUploader(t, spool, fake)
	u.cfg.DrainQuiet = 0
	u.cfg.StatusInterval = 100 * time.Millisecond
	if err := u.start(context.Background()); err != nil {
		t.Fatal(err)
	}
	u.policy.IsolateLanes([]string{defaultLane, "other"})
	for _, key := range []string{"one", "two", "three"} {
		u.policy.Failed(time.Now(), u.caps, retry.Failure{Key: key, Lane: defaultLane, Stage: retry.StageSubmit, Fault: backend.Fault{Class: backend.ClassRetryable, Scope: backend.ScopeUnknown, Reason: backend.ReasonUnavailable, RetryAfter: 300 * time.Millisecond}})
	}
	if !u.laneHeld(time.Now(), defaultLane) || u.laneHeld(time.Now(), "other") {
		t.Fatal("fixture did not hold only the default lane")
	}
	u.draining.Store(true)
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	if err := u.drain(ctx, time.Now(), nil, func() {}); err != nil {
		t.Fatal(err)
	}
	if got := len(fake.Jobs()); got != 1 {
		t.Fatalf("jobs = %d, want the held destination", got)
	}
}

// A batch that was recorded but never sent, and whose release the journal
// refused, is released on a later submit round once the journal takes
// writes again. Its segment is then sent without waiting for a restart,
// which would read the batch as a submit that may have landed.
func TestAnUnsentBatchWhoseReleaseFailedIsReleasedOnALaterRound(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root ignores directory permissions")
	}
	spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
	closed := spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("a", 1)).Bytes())
	spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("active", 2)).Bytes())
	fake := backendtest.NewFake()
	u := newInternalUploader(t, spool, fake)
	ctx := context.Background()
	if err := u.start(ctx); err != nil {
		t.Fatal(err)
	}
	if err := u.intake(ctx, false); err != nil {
		t.Fatal(err)
	}
	segments := u.store.Segments()
	if len(segments) != 1 || segments[0].State != journal.StatePrepared {
		t.Fatalf("segments = %+v, want one prepared", segments)
	}
	seg := segments[0]
	var lane string
	var member journal.Member
	for name, dest := range seg.Destinations {
		lane, member = name, journal.Member{SegmentID: seg.ID, Path: dest.Transport.Path}
	}
	if err := u.store.CreateBatch(journal.Batch{ID: "unsent", Backend: u.name, Destination: lane, Members: []journal.Member{member}}); err != nil {
		t.Fatal(err)
	}

	batches := filepath.Join(u.store.StateDir(), "batches")
	if err := os.Chmod(batches, 0o500); err != nil {
		t.Fatal(err)
	}
	releaseErr := u.releaseUnsent("unsent")
	if err := os.Chmod(batches, 0o700); err != nil {
		t.Fatal(err)
	}
	if releaseErr == nil {
		t.Fatal("releaseUnsent() error = nil with the batch directory read-only, want the failed release reported")
	}

	for range 2 {
		_ = u.Pass(ctx)
	}
	if b, _ := u.store.Batch("unsent"); b.State != journal.StateReleased {
		t.Fatalf("unsent batch state = %s, want released", b.State)
	}
	if got := fake.SubmitCalls(); got != 1 {
		t.Fatalf("submits = %d, want the segment sent once in a new batch", got)
	}
	if _, err := os.Stat(closed); !os.IsNotExist(err) {
		t.Fatalf("source after its upload: %v, want removed", err)
	}
}

// Only a stranded batch's last poll is read, so an entry is dropped once its
// batch is no longer polled. A failed job leaves none behind.
func TestLastPollTimesAreDroppedOnceTheBatchIsNoLongerPolled(t *testing.T) {
	spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
	closed := spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("a", 1)).Bytes())
	spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("active", 2)).Bytes())
	fake := backendtest.NewFake()
	fake.Script(backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{
		Status: backend.StatusFailed,
		Err:    &backend.Fault{Class: backend.ClassRetryable, Scope: backend.ScopeSegment, Reason: backend.ReasonRejected},
	}}})
	u := newInternalUploader(t, spool, fake)
	ctx := context.Background()
	deadline := time.Now().Add(10 * time.Second)
	for {
		_ = u.Pass(ctx)
		if _, err := os.Stat(closed); os.IsNotExist(err) {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the segment was never exported")
		}
		time.Sleep(10 * time.Millisecond)
	}
	_ = u.Pass(ctx)

	if got := fake.SubmitCalls(); got != 2 {
		t.Fatalf("submits = %d, want the failed job and its resend", got)
	}
	u.stateMu.Lock()
	defer u.stateMu.Unlock()
	if len(u.lastPolled) != 0 {
		t.Fatalf("last poll times kept for %d batches no longer polled, want none", len(u.lastPolled))
	}
}

// The drain ends on quiet only after successful scans show the active
// segments unchanged for the whole window. A failed scan, and an empty
// spool right after one, never count toward it.
func TestStillnessCountsOnlyUnchangedSuccessfulScans(t *testing.T) {
	scanFailed := errors.New("spool cannot be listed")
	type scan struct {
		at    time.Duration
		state string
		err   error
	}
	tests := []struct {
		name  string
		scans []scan
		at    time.Duration
		want  time.Duration
	}{
		{name: "unchanged since the first scan", scans: []scan{{0, "a", nil}, {time.Second, "a", nil}}, at: 2 * time.Second, want: 2 * time.Second},
		{name: "a change starts a new window", scans: []scan{{0, "a", nil}, {time.Second, "b", nil}}, at: 2 * time.Second, want: time.Second},
		{name: "scans that keep failing", scans: []scan{{0, "", scanFailed}, {time.Second, "", scanFailed}}, at: 2 * time.Second, want: 0},
		{name: "recovery to the state before the failure", scans: []scan{{0, "a", nil}, {time.Second, "", scanFailed}, {2 * time.Second, "a", nil}}, at: 3 * time.Second, want: time.Second},
		{name: "recovery to an empty spool", scans: []scan{{0, "", scanFailed}, {time.Second, "", nil}, {1500 * time.Millisecond, "", nil}}, at: 1500 * time.Millisecond, want: 500 * time.Millisecond},
		{name: "first scan failed, then an empty spool", scans: []scan{{0, "", scanFailed}, {time.Second, "", nil}}, at: 2 * time.Second, want: time.Second},
		{name: "empty spool from the start", scans: []scan{{0, "", nil}, {time.Second, "", nil}}, at: 2 * time.Second, want: 2 * time.Second},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			start := time.Unix(1000, 0)
			var clock time.Time
			still := stillness{now: func() time.Time { return clock }}
			for _, s := range tc.scans {
				clock = start.Add(s.at)
				still.observe(s.state, s.err)
			}
			if got := still.stillFor(start.Add(tc.at)); got != tc.want {
				t.Fatalf("stillFor = %v, want %v", got, tc.want)
			}
		})
	}
}

// The drain's view of the writer follows the active segment only: a write
// to it or a roll changes it, a change to a closed segment does not.
func TestActiveStateFollowsOnlyTheActiveSegment(t *testing.T) {
	spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
	closed := spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("a", 1)).Bytes())
	active := spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("b", 2)).Bytes())
	u := newInternalUploader(t, spool, backendtest.NewFake())
	state := func() string {
		t.Helper()
		got, err := u.activeState()
		if err != nil {
			t.Fatalf("activeState() error = %v", err)
		}
		return got
	}

	first := state()
	later := time.Now().Add(time.Minute)
	if err := os.WriteFile(closed, []byte("changed"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(closed, later, later); err != nil {
		t.Fatal(err)
	}
	if got := state(); got != first {
		t.Fatalf("state changed with a closed segment: %q, then %q", first, got)
	}
	file, err := os.OpenFile(active, os.O_APPEND|os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = file.Write([]byte("more"))
	_ = file.Close()
	written := state()
	if written == first {
		t.Fatal("state did not change when the active segment grew")
	}
	spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("c", 3)).Bytes())
	if state() == written {
		t.Fatal("state did not change when the writer rolled")
	}
}

// A create the uploader itself stopped, as the drain does, says nothing
// about the segment, so it does not count toward the segment's quarantine.
// A create that failed at the destination still counts. The segment has
// one failure left before quarantine, and another item succeeded, so a
// counted failure quarantines it.
func TestOnlyADestinationFailureCountsTowardQuarantineNotAStoppedCreate(t *testing.T) {
	tests := []struct {
		name string
		// stopped cancels the create; otherwise the destination times out.
		stopped        bool
		wantFaults     int
		wantQuarantine bool
	}{
		{name: "create stopped by the uploader", stopped: true, wantFaults: 4},
		{name: "create timed out at the destination", wantFaults: 5, wantQuarantine: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
			spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("a", 1)).Bytes())
			spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("active", 2)).Bytes())
			fake := backendtest.NewFake()
			caps := fake.Capabilities()
			caps.ResubmitSafe = true
			fake.SetCapabilities(caps)
			u := newInternalUploader(t, spool, fake)
			ctx := context.Background()
			if err := u.start(ctx); err != nil {
				t.Fatal(err)
			}
			if err := u.intake(ctx, true); err != nil {
				t.Fatal(err)
			}
			segments := u.store.Segments()
			if len(segments) != 1 {
				t.Fatalf("journal has %d segments, want 1", len(segments))
			}
			id := segments[0].ID
			for range 4 {
				if err := u.store.CountFaults([]string{id}); err != nil {
					t.Fatal(err)
				}
			}
			u.policy.Succeeded(time.Now(), defaultLane, "another-item")

			submitCtx, cancel := context.WithCancel(ctx)
			defer cancel()
			// stopper cancels the create once it reaches the backend, and
			// ends when submitPrepared returns without one.
			stopper := make(chan struct{})
			if tc.stopped {
				fake.Script(backendtest.SubmitStep{Delay: time.Hour})
				go func() {
					defer close(stopper)
					for fake.SubmitCalls() == 0 {
						select {
						case <-submitCtx.Done():
							return
						case <-time.After(5 * time.Millisecond):
						}
					}
					cancel()
				}()
			} else {
				close(stopper)
				fake.Script(backendtest.SubmitStep{Outcome: backendtest.Refuse, Err: &backend.Fault{Class: backend.ClassUncertain, Scope: backend.ScopeUnknown, Reason: backend.ReasonTimeout}})
			}
			_ = u.submitPrepared(submitCtx)
			cancel()
			<-stopper
			if fake.SubmitCalls() == 0 {
				t.Fatal("no create reached the backend, so the test shows nothing about how one counts")
			}

			seg, _ := u.store.Segment(id)
			if seg.Faults != tc.wantFaults || (seg.State == journal.StateQuarantined) != tc.wantQuarantine {
				t.Fatalf("segment faults = %d, state %s; want %d faults, quarantined %v", seg.Faults, seg.State, tc.wantFaults, tc.wantQuarantine)
			}
		})
	}
}

// A drain whose context has ended must not start another intake.
func TestDrainDoesNotScanAfterItsDeadline(t *testing.T) {
	spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
	u := newInternalUploader(t, spool, backendtest.NewFake())
	if err := u.start(context.Background()); err != nil {
		t.Fatal(err)
	}
	gone := fileIdentity{name: "not-on-the-spool"}
	u.fingerprints[gone] = "planted"
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if err := u.drain(ctx, time.Now(), nil, func() {}); !errors.Is(err, context.Canceled) {
		t.Fatalf("drain error = %v", err)
	}
	if _, ok := u.fingerprints[gone]; !ok {
		t.Fatal("drain scanned after cancellation")
	}
}

func TestDrainRecognizesATerminalFileWithAReloadedTimestamp(t *testing.T) {
	f := newEvictionFixture(t)
	size, mtime := f.fileIdentity(t)
	reloaded := mtime.In(time.FixedZone("journal", 3600))
	if mtime == reloaded || !mtime.Equal(reloaded) {
		t.Fatal("fixture must represent the same instant with a different location")
	}
	seg := f.discover(t, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", size, reloaded)
	if err := f.u.store.BeginPrepare(seg.ID); err != nil {
		t.Fatal(err)
	}
	if err := f.u.store.MarkEmpty(seg.ID); err != nil {
		t.Fatal(err)
	}
	if err := f.u.store.FinishNotExported(seg.ID); err != nil {
		t.Fatal(err)
	}
	pending, err := f.u.drainPending(time.Now().Add(time.Second))
	if err != nil || pending {
		t.Fatalf("pending = %v, error = %v; terminal file is already known", pending, err)
	}
}

func TestDrainPollsAtTheStatusIntervalAndBeforeTheDeadline(t *testing.T) {
	// Keep filesystem latency out of the drain timer assertions.
	synctest.Test(t, func(t *testing.T) {
		spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
		spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("pending", 1)).Bytes())
		spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("active", 2)).Bytes())
		fake := backendtest.NewFake()
		fake.Script(backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusPending}}})
		u := newInternalUploader(t, spool, fake)
		u.cfg.DrainQuiet = 0
		u.cfg.DrainTimeout = 1200 * time.Millisecond
		u.cfg.StatusInterval = 700 * time.Millisecond
		if err := u.start(context.Background()); err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), u.cfg.DrainTimeout)
		defer cancel()
		_ = u.drain(ctx, time.Now(), nil, func() {})
		jobs := fake.Jobs()
		if len(jobs) != 1 {
			t.Fatalf("jobs = %d, want one pending job to poll", len(jobs))
		}
		if got := jobs[0].StatusCalls; got != 3 {
			t.Fatalf("status calls = %d, want initial, interval and final polls", got)
		}
	})
}

func TestDrainIgnoresReceiptsForAnotherBackend(t *testing.T) {
	spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
	spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("pending", 1)).Bytes())
	spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("active", 2)).Bytes())
	fake := backendtest.NewFake()
	fake.Script(backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusPending}}})
	u := newInternalUploader(t, spool, fake)
	u.cfg.DrainQuiet = 0
	ctx := context.Background()
	if err := u.start(ctx); err != nil {
		t.Fatal(err)
	}
	if err := u.takeClosed(ctx); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(3 * time.Second)
	if pending, err := u.drainPending(deadline); err != nil || !pending {
		t.Fatalf("current backend pending = %v, error = %v", pending, err)
	}
	u.name = "replacement"
	if err := u.Poll(ctx); err != nil {
		t.Fatal(err)
	}
	if got := fake.Jobs()[0].StatusCalls; got != 0 {
		t.Fatalf("status calls for another backend = %d, want 0", got)
	}
	if pending, err := u.drainPending(deadline); err != nil || pending {
		t.Errorf("foreign backend pending = %v, error = %v, want false", pending, err)
	}
	began := time.Now()
	drainCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	if err := u.drain(drainCtx, began, nil, func() {}); err != nil {
		t.Errorf("drain: %v", err)
	}
	if elapsed := time.Since(began); elapsed > time.Second {
		t.Errorf("drain took %v, want prompt exit for a foreign receipt", elapsed)
	}
}

func TestDrainCountsBlockedIntakeOnlyWhenItCanProgress(t *testing.T) {
	for _, tc := range []struct {
		name        string
		resumeAfter time.Duration
		diskFull    bool
		inFlight    bool
		wantPending bool
	}{
		{name: "breaker beyond deadline", resumeAfter: time.Hour},
		{name: "breaker before deadline", resumeAfter: time.Second, wantPending: true},
		{name: "disk pause", diskFull: true},
		{name: "disk pause with delivery pending", diskFull: true, inFlight: true, wantPending: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
			for range 3 {
				spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("record", 1)).Bytes())
			}
			fake := backendtest.NewFake()
			fake.Script(backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusPending}}})
			u := newInternalUploader(t, spool, fake)
			u.cfg.DrainQuiet = 0
			u.cfg.Spool.Eviction = "none"
			volume := &fullVolume{dir: spool.Dir, total: 1 << 40}
			u.volume = volume
			ctx := context.Background()
			if err := u.start(ctx); err != nil {
				t.Fatal(err)
			}
			if tc.inFlight {
				if err := u.takeClosed(ctx); err != nil {
					t.Fatal(err)
				}
				spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("later", 2)).Bytes())
			}
			if tc.diskFull {
				volume.extra = volume.total
			} else {
				tripAt := time.Now().Add(-u.faults.QuarantineResume + tc.resumeAfter)
				for range u.faults.QuarantineTrip {
					u.policy.Breaker().QuarantinedAt(tripAt)
				}
			}
			if pending, err := u.drainPending(time.Now().Add(3 * time.Second)); err != nil || pending != tc.wantPending {
				t.Errorf("before intake pending = %v, error = %v, want %v", pending, err, tc.wantPending)
			}
			if err := u.intake(ctx, true); err != nil {
				t.Fatal(err)
			}
			if !tc.inFlight {
				wantRecorded := 0
				if tc.diskFull {
					wantRecorded = 1 // take discovers the first file before checking space.
				}
				if got := len(u.store.Segments()); got != wantRecorded {
					t.Fatalf("recorded segments = %d, want %d with an unrecorded file left", got, wantRecorded)
				}
			}
			pending, err := u.drainPending(time.Now().Add(3 * time.Second))
			if err != nil || pending != tc.wantPending {
				t.Errorf("pending = %v, error = %v, want %v", pending, err, tc.wantPending)
			}
			if !tc.diskFull && !u.policy.Breaker().TrippedAt(time.Now()) {
				t.Fatal("checking future progress resumed the breaker early")
			}
			if !tc.wantPending {
				began := time.Now()
				drainCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
				defer cancel()
				if err := u.drain(drainCtx, began, nil, func() {}); err != nil {
					t.Errorf("drain: %v", err)
				}
				if elapsed := time.Since(began); elapsed > time.Second {
					t.Errorf("blocked drain took %v, want prompt exit", elapsed)
				}
			}
			volume.extra = 0
			u.policy.Breaker().Reset()
			if pending, err := u.drainPending(time.Now().Add(3 * time.Second)); err != nil || !pending {
				t.Fatalf("resumed intake pending = %v, error = %v, want true", pending, err)
			}
		})
	}
}

func TestDrainResubmitsWorkReleasedByTheFinalPoll(t *testing.T) {
	// Keep filesystem latency out of the drain timer assertions.
	synctest.Test(t, func(t *testing.T) {
		spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
		closed := spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("retry", 1)).Bytes())
		spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("active", 2)).Bytes())
		fake := backendtest.NewFake()
		fake.Script(backendtest.SubmitStep{Statuses: []backendtest.StatusStep{
			{Status: backend.StatusPending},
			{Status: backend.StatusFailed, Err: &backend.Fault{Class: backend.ClassRetryable, Scope: backend.ScopeSegment, Reason: backend.ReasonRejected}},
		}})
		u := newInternalUploader(t, spool, fake)
		u.cfg.DrainQuiet = 0
		u.cfg.DrainTimeout = time.Second
		u.cfg.StatusInterval = time.Hour
		if err := u.start(context.Background()); err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), u.cfg.DrainTimeout)
		defer cancel()
		_ = u.drain(ctx, time.Now(), nil, func() {})
		if got := fake.SubmitCalls(); got != 2 {
			t.Fatalf("submits = %d, want initial submit and immediate resend after final poll", got)
		}
		jobs := fake.Jobs()
		if len(jobs) != 2 {
			t.Fatalf("jobs = %d, want initial job and accepted resend after final poll", len(jobs))
		}
		if jobs[0].StatusCalls != 2 || jobs[1].StatusCalls != 0 {
			t.Fatalf("status calls = %d, %d; want 2, 0 without accelerating the status interval", jobs[0].StatusCalls, jobs[1].StatusCalls)
		}
		if _, err := os.Stat(closed); err != nil {
			t.Fatalf("unconfirmed source must remain: %v", err)
		}
	})
}

func TestDrainWakesForBreakerResume(t *testing.T) {
	spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
	u := newInternalUploader(t, spool, backendtest.NewFake())
	if err := u.start(context.Background()); err != nil {
		t.Fatal(err)
	}
	// The policy clock need not share the wall clock's epoch.
	policyNow := time.Unix(1000, 0)
	u.now = func() time.Time { return policyNow }
	for _, tc := range []struct {
		name   string
		resume time.Duration
		budget time.Duration
		want   time.Duration
	}{
		{name: "closed", want: drainTick},
		{name: "resumes between rounds", resume: 250 * time.Millisecond, want: 250 * time.Millisecond},
		{name: "resumes beyond deadline", resume: 250 * time.Millisecond, budget: 100 * time.Millisecond, want: drainTick},
		{name: "already resumed", resume: -time.Millisecond, want: drainTick},
		{name: "resumes after next round", resume: time.Hour, want: drainTick},
	} {
		t.Run(tc.name, func(t *testing.T) {
			u.policy.Breaker().Reset()
			if tc.resume != 0 {
				tripAt := policyNow.Add(-u.faults.QuarantineResume + tc.resume)
				for range u.faults.QuarantineTrip {
					u.policy.Breaker().QuarantinedAt(tripAt)
				}
			}
			budget := tc.budget
			if budget == 0 {
				budget = 2 * time.Second
			}
			if got := u.drainDelay(time.Now().Add(budget), drainRoundStart{wall: time.Now(), policy: policyNow}, false); got != tc.want {
				t.Fatalf("drain delay = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestDrainIgnoresStaleWorkBlockedByAnUnfinishedBatch(t *testing.T) {
	for _, state := range []string{"stranded", "future retry", "foreign receipt", "pending receipt", "confirmed", "released", "due retry", "current policy"} {
		t.Run(state, func(t *testing.T) {
			spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
			spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("stale", 1)).Bytes())
			spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("active", 2)).Bytes())
			u := newInternalUploader(t, spool, backendtest.NewFake())
			ctx := context.Background()
			if err := u.start(ctx); err != nil {
				t.Fatal(err)
			}
			if err := u.intake(ctx, true); err != nil {
				t.Fatal(err)
			}
			seg := u.store.Segments()[0]
			transport := seg.Destinations[defaultLane].Transport
			if err := u.store.Reprepare(seg.ID); err != nil {
				t.Fatal(err)
			}
			if err := u.store.BeginPrepare(seg.ID); err != nil {
				t.Fatal(err)
			}
			sibling := transport
			if state != "current policy" {
				sibling.Policy = "previous-policy"
			}
			if err := u.store.MarkPrepared(seg.ID, u.name, map[string]journal.Transport{defaultLane: transport, "sibling": sibling}); err != nil {
				t.Fatal(err)
			}
			b := journal.Batch{ID: "blocking-batch", Backend: u.name, Destination: defaultLane, Members: []journal.Member{{SegmentID: seg.ID, Path: transport.Path}}}
			if err := u.store.CreateBatch(b); err != nil {
				t.Fatal(err)
			}
			deadline := time.Now().Add(time.Second)
			var err error
			switch state {
			case "future retry":
				err = u.store.RetryBatch(b.ID, deadline.Add(time.Hour), "retryable")
			case "due retry":
				err = u.store.RetryBatch(b.ID, deadline.Add(-time.Millisecond), "retryable")
			case "released":
				err = u.store.ReleaseBatch(b.ID)
			default:
				err = u.store.SetReceipt(b.ID, journal.Receipt{Backend: u.name, ID: "job", Exported: true})
				if err == nil && (state == "stranded" || state == "current policy") {
					err = u.store.MarkBatchStranded(b.ID)
				}
				if err == nil && state == "confirmed" {
					err = u.store.ConfirmBatch(b.ID)
				}
			}
			if err != nil {
				t.Fatal(err)
			}
			if state == "foreign receipt" {
				u.name = "replacement"
			}
			want := state == "pending receipt" || state == "confirmed" || state == "released" || state == "due retry" || state == "current policy"
			if pending, err := u.drainPending(deadline); err != nil || pending != want {
				t.Fatalf("pending = %v, error = %v; want %v for stale work with %s sibling", pending, err, want, state)
			}
		})
	}
}

// pollHookBackend changes fixture state at the status call without making
// wall-clock sleeps part of the scenario.
type pollHookBackend struct {
	*backendtest.Fake
	status func(context.Context, string) (backend.Status, error)
}

func (b *pollHookBackend) Status(ctx context.Context, id string) (backend.Status, error) {
	return b.status(ctx, id)
}

func TestDrainRepreparesStaleWorkAfterItsSiblingConfirms(t *testing.T) {
	for _, finalPoll := range []bool{false, true} {
		name := "initial poll"
		if finalPoll {
			name = "final poll"
		}
		t.Run(name, func(t *testing.T) {
			// Keep filesystem latency out of the final poll's delivery budget.
			// The fake clock advances only while the drain waits on timers.
			synctest.Test(t, func(t *testing.T) {
				spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
				closed := spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("stale", 1)).Bytes())
				spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("active", 2)).Bytes())
				fake := &pollHookBackend{Fake: backendtest.NewFake()}
				u := newInternalUploader(t, spool, fake)
				u.cfg.DrainQuiet = 0
				u.cfg.DrainTimeout = time.Second
				u.cfg.StatusInterval = time.Hour
				ctx := context.Background()
				if err := u.start(ctx); err != nil {
					t.Fatal(err)
				}
				if err := u.intake(ctx, true); err != nil {
					t.Fatal(err)
				}
				seg := u.store.Segments()[0]
				transport := seg.Destinations[defaultLane].Transport
				if err := u.store.Reprepare(seg.ID); err != nil {
					t.Fatal(err)
				}
				if err := u.store.BeginPrepare(seg.ID); err != nil {
					t.Fatal(err)
				}
				stale := transport
				stale.Policy = "previous-policy"
				if err := u.store.MarkPrepared(seg.ID, u.name, map[string]journal.Transport{defaultLane: stale, "sibling": transport}); err != nil {
					t.Fatal(err)
				}
				b := journal.Batch{ID: "saved-sibling", Backend: u.name, Destination: "sibling", Members: []journal.Member{{SegmentID: seg.ID, Path: transport.Path}}}
				if err := u.store.CreateBatch(b); err != nil {
					t.Fatal(err)
				}
				if err := u.store.SetReceipt(b.ID, journal.Receipt{Backend: u.name, ID: "saved-job", Exported: true}); err != nil {
					t.Fatal(err)
				}
				polls := 0
				fake.status = func(ctx context.Context, id string) (backend.Status, error) {
					if id != "saved-job" {
						return fake.Fake.Status(ctx, id)
					}
					polls++
					current, _ := u.store.Segment(seg.ID)
					if current.Destinations[defaultLane].Transport.Policy != stale.Policy || current.Destinations["sibling"].BatchID != b.ID || fake.SubmitCalls() != 0 {
						t.Fatal("stale segment was reprepared or submitted while its sibling was still batched")
					}
					if finalPoll && polls == 1 {
						return backend.StatusPending, nil
					}
					return backend.StatusSucceeded, nil
				}
				drainCtx, cancel := context.WithTimeout(ctx, u.cfg.DrainTimeout)
				defer cancel()
				err := u.drain(drainCtx, time.Now(), nil, func() {})
				if got := fake.SubmitCalls(); got != 1 {
					t.Fatalf("submits = %d, want the stale record prepared and delivered after sibling confirmation", got)
				}
				current, _ := u.store.Segment(seg.ID)
				if current.Destinations[defaultLane].Transport.Policy != u.prepPolicy {
					t.Fatal("submitted transport did not use the current policy")
				}
				if finalPoll {
					if !errors.Is(err, context.DeadlineExceeded) {
						t.Fatalf("drain error = %v, want deadline with the new job awaiting confirmation", err)
					}
					if _, err := os.Stat(closed); err != nil {
						t.Fatalf("unconfirmed source must remain: %v", err)
					}
				} else {
					if err != nil {
						t.Fatal(err)
					}
					if _, err := os.Stat(closed); !os.IsNotExist(err) {
						t.Fatalf("confirmed source still exists: %v", err)
					}
				}
			})
		})
	}
}

func TestDrainTakesWorkWhenTheBreakerExpiresDuringTheFinalPoll(t *testing.T) {
	// Keep filesystem latency out of the drain timer assertions.
	synctest.Test(t, func(t *testing.T) {
		spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
		spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("pending", 1)).Bytes())
		spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("blocked", 2)).Bytes())
		fake := &pollHookBackend{Fake: backendtest.NewFake()}
		fake.Script(backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusPending}}})
		u := newInternalUploader(t, spool, fake)
		u.cfg.DrainQuiet = 0
		u.cfg.DrainTimeout = time.Second
		u.cfg.StatusInterval = time.Hour
		ctx := context.Background()
		if err := u.start(ctx); err != nil {
			t.Fatal(err)
		}
		if err := u.takeClosed(ctx); err != nil {
			t.Fatal(err)
		}
		spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("active", 3)).Bytes())
		policyNow := time.Now()
		u.now = func() time.Time { return policyNow }
		// Keep intake blocked through the final poll, then advance just the
		// policy clock during that call. The drain still has its final margin.
		for range u.faults.QuarantineTrip {
			u.policy.Breaker().QuarantinedAt(policyNow.Add(-u.faults.QuarantineResume + time.Second))
		}
		polls := 0
		fake.status = func(ctx context.Context, id string) (backend.Status, error) {
			polls++
			if polls == 2 {
				policyNow = policyNow.Add(2 * time.Second)
			}
			return fake.Fake.Status(ctx, id)
		}
		drainCtx, cancel := context.WithTimeout(ctx, u.cfg.DrainTimeout)
		defer cancel()
		_ = u.drain(drainCtx, time.Now(), nil, func() {})
		if got := fake.SubmitCalls(); got != 2 {
			t.Fatalf("submits = %d, want the file blocked until the final poll to be delivered", got)
		}
		if polls != 2 {
			t.Fatalf("polls = %d, want unchanged initial and final polls", polls)
		}
		if !u.policy.Breaker().ResumeAt().IsZero() {
			t.Fatal("intake did not consume the breaker resume")
		}
	})
}

func TestDrainConsumesAnElapsedBreakerWakeOnlyOnce(t *testing.T) {
	spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
	u := newInternalUploader(t, spool, backendtest.NewFake())
	if err := u.start(context.Background()); err != nil {
		t.Fatal(err)
	}
	policyNow := time.Unix(1000, 0)
	u.now = func() time.Time { return policyNow }
	deadline := time.Now().Add(time.Second)
	if got := u.drainDelay(deadline, drainRoundStart{wall: time.Now(), policy: policyNow}, true); got != drainTick {
		t.Fatalf("closed breaker delay = %v, want normal pacing", got)
	}
	for range u.faults.QuarantineTrip {
		u.policy.Breaker().QuarantinedAt(policyNow.Add(-u.faults.QuarantineResume + time.Millisecond))
	}
	roundBegan := policyNow
	policyNow = policyNow.Add(2 * time.Millisecond)
	if got := u.drainDelay(deadline, drainRoundStart{wall: time.Now(), policy: roundBegan}, true); got != 0 {
		t.Fatalf("delay after the breaker expired during the round = %v, want immediate intake", got)
	}
	// With no closed file, intake does not touch the breaker. The next
	// round must still use normal pacing, even if its policy clock is frozen.
	if err := u.takeClosed(context.Background()); err != nil {
		t.Fatal(err)
	}
	if u.policy.Breaker().ResumeAt().IsZero() {
		t.Fatal("fixture must retain an expired breaker without closed work")
	}
	if got := u.drainDelay(deadline, drainRoundStart{wall: time.Now(), policy: policyNow}, true); got != drainTick {
		t.Fatalf("delay in the next round = %v, want normal pacing without a busy loop", got)
	}
}

func TestCanceledDrainValidationPreservesStaleSegments(t *testing.T) {
	for _, replaced := range []bool{false, true} {
		name := "same content"
		if replaced {
			name = "replaced content"
		}
		t.Run(name, func(t *testing.T) {
			spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
			closed := spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("stale", 1)).Bytes())
			spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("active", 2)).Bytes())
			u := newInternalUploader(t, spool, backendtest.NewFake())
			if err := u.start(context.Background()); err != nil {
				t.Fatal(err)
			}
			if err := u.intake(context.Background(), true); err != nil {
				t.Fatal(err)
			}
			seg := u.store.Segments()[0]
			transport := seg.Destinations[defaultLane].Transport
			u.prepPolicy = "changed-policy"
			if replaced {
				data, err := os.ReadFile(closed)
				if err != nil {
					t.Fatal(err)
				}
				data[len(data)-1] ^= 1
				if err := os.WriteFile(closed, data, 0o600); err != nil {
					t.Fatal(err)
				}
			}
			// Same size, different timestamp forces source validation to hash.
			mtime := seg.ModTime.Add(time.Minute)
			if err := os.Chtimes(closed, mtime, mtime); err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			if err := u.takeClosed(ctx); !errors.Is(err, context.Canceled) {
				t.Fatalf("takeClosed error = %v, want cancellation", err)
			}
			current, _ := u.store.Segment(seg.ID)
			if current.State != seg.State || !current.UpdatedAt.Equal(seg.UpdatedAt) {
				t.Fatalf("canceled validation changed segment from %s to %s or rewrote its journal entry", seg.State, current.State)
			}
			if dest := current.Destinations[defaultLane]; dest == nil || dest.Transport != transport {
				t.Fatal("canceled validation changed the saved transport")
			}
			if _, err := os.Stat(transport.Path); err != nil {
				t.Fatalf("canceled validation removed the transport: %v", err)
			}
			if _, err := os.Stat(closed); err != nil {
				t.Fatalf("canceled validation removed the source: %v", err)
			}
			if same, err := sameSource(context.Background(), closed, seg); err != nil || same == replaced {
				t.Fatalf("uncanceled validation = %v, %v; want same content %v", same, err, !replaced)
			}
		})
	}
}

func TestSourceValidationHonorsTheDeadlineWhileHashing(t *testing.T) {
	path := filepath.Join(t.TempDir(), "source")
	if err := os.WriteFile(path, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	// A sparse file makes a full hash substantial without writing a large
	// fixture. The canceled hash should read only a few chunks.
	if err := os.Truncate(path, 128<<20); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	seg := journal.Segment{Size: info.Size(), ModTime: info.ModTime()}
	// No hash is stored: matching metadata must still take the fast path.
	if same, err := sameSource(context.Background(), path, seg); err != nil || !same {
		t.Fatalf("unchanged metadata = %v, %v; want the metadata fast path", same, err)
	}
	seg.ModTime = seg.ModTime.Add(-time.Minute)
	ctx, cancel := context.WithTimeout(context.Background(), time.Millisecond)
	defer cancel()
	if same, err := sameSource(ctx, path, seg); same || !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("deadline during hashing = %v, %v; want no match and deadline exceeded", same, err)
	}
}

func TestDrainWakesOnceForTimersThatElapsedDuringTheRound(t *testing.T) {
	for _, source := range []string{"retry", "retry lane hold", "prepared lane hold"} {
		t.Run(source, func(t *testing.T) {
			spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
			spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("ready", 1)).Bytes())
			spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("active", 2)).Bytes())
			u := newInternalUploader(t, spool, backendtest.NewFake())
			if err := u.start(context.Background()); err != nil {
				t.Fatal(err)
			}
			if err := u.intake(context.Background(), true); err != nil {
				t.Fatal(err)
			}
			seg := u.store.Segments()[0]
			now := time.Now()
			roundBegan := now.Add(-time.Second)
			due := now.Add(-500 * time.Millisecond)
			if source != "prepared lane hold" {
				b := journal.Batch{ID: "retry", Backend: u.name, Destination: defaultLane, Members: []journal.Member{{SegmentID: seg.ID, Path: seg.Destinations[defaultLane].Transport.Path}}}
				if err := u.store.CreateBatch(b); err != nil {
					t.Fatal(err)
				}
				retryAt := due
				if source == "retry lane hold" {
					retryAt = roundBegan.Add(-time.Second)
				}
				if err := u.store.RetryBatch(b.ID, retryAt, "retryable"); err != nil {
					t.Fatal(err)
				}
			}
			if source != "retry" {
				u.policy.IsolateLanes([]string{defaultLane, "other"})
				for _, key := range []string{"one", "two", "three"} {
					u.policy.Failed(due.Add(-time.Second), u.caps, retry.Failure{Key: key, Lane: defaultLane, Stage: retry.StageSubmit, Fault: backend.Fault{Class: backend.ClassRetryable, Scope: backend.ScopeUnknown, Reason: backend.ReasonUnavailable, RetryAfter: time.Second}})
				}
				if hold := u.policy.Held(roundBegan, defaultLane); !hold.Until.Equal(due) {
					t.Fatalf("hold ended at %v, want %v", hold.Until, due)
				}
			}
			if got := u.drainDelay(now.Add(time.Second), drainRoundStart{wall: roundBegan, policy: roundBegan}, false); got != 0 {
				t.Errorf("elapsed %s delay = %v, want an immediate round", source, got)
			}
			if got := u.drainDelay(now.Add(time.Second), drainRoundStart{wall: now, policy: now}, false); got != drainTick {
				t.Errorf("old %s delay = %v, want normal pacing", source, got)
			}
			if got := u.drainDelay(due, drainRoundStart{wall: roundBegan, policy: roundBegan}, false); got != drainTick {
				t.Errorf("%s at the deadline delay = %v, want normal pacing", source, got)
			}
		})
	}
}

func TestDrainResendsARetryThatBecomesDueDuringTheFinalPoll(t *testing.T) {
	// Keep filesystem latency out of the drain timer assertions.
	synctest.Test(t, func(t *testing.T) {
		spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
		spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("pending", 1)).Bytes())
		spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("retry", 2)).Bytes())
		fake := &pollHookBackend{Fake: backendtest.NewFake()}
		fake.Script(backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusPending}}})
		u := newInternalUploader(t, spool, fake)
		u.cfg.DrainQuiet = 0
		u.cfg.DrainTimeout = time.Second
		u.cfg.StatusInterval = time.Hour
		ctx := context.Background()
		if err := u.start(ctx); err != nil {
			t.Fatal(err)
		}
		if err := u.takeClosed(ctx); err != nil {
			t.Fatal(err)
		}
		spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("active", 3)).Bytes())
		if err := u.intake(ctx, true); err != nil {
			t.Fatal(err)
		}
		for _, seg := range u.store.Segments() {
			if seg.Index != 1 {
				continue
			}
			b := journal.Batch{ID: "retry", Backend: u.name, Destination: defaultLane, Members: []journal.Member{{SegmentID: seg.ID, Path: seg.Destinations[defaultLane].Transport.Path}}}
			if err := u.store.CreateBatch(b); err != nil {
				t.Fatal(err)
			}
			if err := u.store.RetryBatch(b.ID, time.Now().Add(time.Hour), "retryable"); err != nil {
				t.Fatal(err)
			}
		}
		polls := 0
		fake.status = func(ctx context.Context, id string) (backend.Status, error) {
			polls++
			if polls == 2 {
				// Advance fake time so the retry becomes due strictly after
				// this round began, as the drain wake-up check requires.
				time.Sleep(time.Nanosecond)
				if err := u.store.ResumeBatch("retry"); err != nil {
					t.Fatal(err)
				}
				if err := u.store.RetryBatch("retry", time.Now(), "retryable"); err != nil {
					t.Fatal(err)
				}
			}
			return fake.Fake.Status(ctx, id)
		}
		drainCtx, cancel := context.WithTimeout(ctx, u.cfg.DrainTimeout)
		defer cancel()
		_ = u.drain(drainCtx, time.Now(), nil, func() {})
		if got := fake.SubmitCalls(); got != 2 {
			t.Fatalf("submits = %d, want the retry delivered after the final poll", got)
		}
		if polls != 2 {
			t.Fatalf("polls = %d, want unchanged initial and final status polls", polls)
		}
		if b, _ := u.store.Batch("retry"); b.Receipt == nil {
			t.Fatal("retry did not persist its new receipt")
		}
	})
}

func TestDrainTakesClosedWorkImmediatelyAfterTheQuietWaitCutoff(t *testing.T) {
	// Keep filesystem latency out of the drain timer assertions.
	synctest.Test(t, func(t *testing.T) {
		spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
		spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("initial", 1)).Bytes())
		late := spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("late", 2)).Bytes())
		fake := backendtest.NewFake()
		u := newInternalUploader(t, spool, fake)
		u.cfg.DrainTimeout = time.Second
		u.cfg.DrainQuiet = 700 * time.Millisecond
		u.cfg.StatusInterval = time.Hour
		ctx := context.Background()
		if err := u.start(ctx); err != nil {
			t.Fatal(err)
		}
		began := time.Now()
		cutoff := began.Add(u.cfg.DrainTimeout - u.cfg.DrainQuiet)
		closed := false
		u.point = func(name string) {
			if name == PointReceiptSaved && !closed {
				// Intake already scanned. Close the next segment, then keep
				// this round running until its quiet-wait context expires.
				spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("active", 3)).Bytes())
				closed = true
				time.Sleep(time.Until(cutoff) + 20*time.Millisecond)
			}
			if name == PointPrepared && closed {
				// Prepare completion takes longer than the final poll's
				// 100 ms margin, but fits easily after the quiet-wait cutoff.
				time.Sleep(200 * time.Millisecond)
			}
		}
		drainCtx, cancel := context.WithDeadline(ctx, began.Add(u.cfg.DrainTimeout))
		defer cancel()
		err := u.drain(drainCtx, began, nil, func() {})
		if got := fake.SubmitCalls(); got != 2 {
			t.Fatalf("submits = %d, want the segment closed after the scan delivered before the drain deadline", got)
		}
		if err != nil {
			t.Fatalf("drain = %v, want delivery and confirmation before the deadline", err)
		}
		if _, err := os.Stat(late); !os.IsNotExist(err) {
			t.Fatalf("late source after drain: %v, want removed after confirmation", err)
		}
	})
}
