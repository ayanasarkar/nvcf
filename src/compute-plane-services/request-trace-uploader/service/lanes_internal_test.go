// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package service

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend/backendtest"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/batch"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/config"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/diskguard"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/journalfs"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/retry"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/telemetry"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/uploadertest"
)

type laneCall struct {
	lane    backend.Destination
	release chan struct{}
	files   int
}

type gatedLanes struct {
	*backendtest.Fake
	calls           chan laneCall
	mu              sync.Mutex
	inFlight        map[backend.Destination]int
	maxInFlight     map[backend.Destination]int
	total, maxTotal int
}

func (b *gatedLanes) Submit(ctx context.Context, request backend.SubmitRequest) (string, error) {
	b.mu.Lock()
	if b.inFlight == nil {
		b.inFlight = map[backend.Destination]int{}
		b.maxInFlight = map[backend.Destination]int{}
	}
	b.inFlight[request.Destination]++
	b.maxInFlight[request.Destination] = max(b.maxInFlight[request.Destination], b.inFlight[request.Destination])
	b.total++
	b.maxTotal = max(b.maxTotal, b.total)
	b.mu.Unlock()
	defer func() { b.mu.Lock(); b.inFlight[request.Destination]--; b.total--; b.mu.Unlock() }()
	call := laneCall{lane: request.Destination, release: make(chan struct{}), files: len(request.Transports())}
	b.calls <- call
	select {
	case <-call.release:
		return b.Fake.Submit(ctx, request)
	case <-ctx.Done():
		return "", ctx.Err()
	}
}

// Prepare real transports once, then give each destination its own copy.
// This keeps the fixture independent of any multi-destination format plugin.
func laneFixture(t *testing.T, concurrency, lanes, segments int) (*Uploader, *gatedLanes) {
	t.Helper()
	spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
	for i := range segments + 1 {
		spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd(fmt.Sprint(i), uint64(i+1))).Bytes())
	}
	b := &gatedLanes{Fake: backendtest.NewFake(), calls: make(chan laneCall, 32)}
	u := newInternalUploader(t, spool, b)
	env := map[string]string{
		config.EnvSourceDir: u.cfg.SourceDir, config.EnvBackend: string(u.cfg.Backend), config.EnvSecretsFile: u.cfg.SecretsFile,
		"REQUEST_TRACE_UPLOADER_LANE_CONCURRENCY": fmt.Sprint(concurrency),
	}
	cfg, err := config.LoadStrict(func(k string) (string, bool) { v, ok := env[k]; return v, ok }, nil)
	if err != nil {
		t.Fatal(err)
	}
	u.cfg = cfg
	ctx := context.Background()
	if err := u.start(ctx); err != nil {
		t.Fatal(err)
	}
	if err := u.intake(ctx, true); err != nil {
		t.Fatal(err)
	}
	caps := b.Capabilities()
	for i := range lanes {
		caps.Destinations = append(caps.Destinations, backend.Destination(fmt.Sprintf("lane%d", i)))
	}
	b.SetCapabilities(caps)
	u.caps = caps
	var names []string
	for _, lane := range caps.Destinations {
		names = append(names, string(lane))
	}
	u.policy.IsolateLanes(names)
	for _, seg := range u.store.Segments() {
		transport := seg.Destinations[defaultLane].Transport
		data, err := os.ReadFile(transport.Path)
		if err != nil {
			t.Fatal(err)
		}
		if err := u.store.Reprepare(seg.ID); err != nil {
			t.Fatal(err)
		}
		destinations := map[string]journal.Transport{}
		for _, lane := range caps.Destinations {
			copy := transport
			copy.Path = journalfs.TransportPath(u.store.TransportDir(), seg.ID, string(lane), ".jsonl.gz")
			if err := os.WriteFile(copy.Path, data, 0o600); err != nil {
				t.Fatal(err)
			}
			destinations[string(lane)] = copy
		}
		if err := u.store.BeginPrepare(seg.ID); err != nil {
			t.Fatal(err)
		}
		if err := u.store.MarkPrepared(seg.ID, u.name, destinations); err != nil {
			t.Fatal(err)
		}
	}
	return u, b
}

func TestDestinationRoundExcludesMaintenance(t *testing.T) {
	for _, operation := range []string{"eviction", "give-up", "reprepare", "close"} {
		t.Run(operation, func(t *testing.T) {
			lanes := 2
			if operation == "give-up" {
				lanes = 3
			}
			u, b := laneFixture(t, 2, lanes, 1)
			seg := u.store.Segments()[0]
			volume := &fullVolume{dir: u.cfg.SourceDir}
			volume.total = volume.segmentBytes()
			guardConfig, _ := spoolGuardConfig(u.cfg.Spool).Resolve(1)
			var err error
			u.guard, err = diskguard.New(guardConfig, volume, u.quarantine, spoolSegments{u: u}, diskguard.Options{})
			if err != nil {
				t.Fatal(err)
			}
			if operation == "give-up" {
				for lane, dest := range seg.Destinations {
					id := "resume-" + lane
					if err := u.store.CreateBatch(journal.Batch{ID: id, Backend: u.name, Destination: lane, Members: []journal.Member{{SegmentID: seg.ID, Path: dest.Transport.Path}}}); err != nil {
						t.Fatal(err)
					}
					if lane == "lane2" {
						if err := u.store.SetReceipt(id, journal.Receipt{Backend: u.name, ID: "confirmed", Exported: true}); err != nil {
							t.Fatal(err)
						}
						if err := u.store.ConfirmBatch(id); err != nil {
							t.Fatal(err)
						}
						continue
					}
					if err := u.store.RetryBatch(id, time.Now().Add(-time.Second), "retryable"); err != nil {
						t.Fatal(err)
					}
					for _, key := range []string{"a", "b", "c"} {
						u.policy.Failed(time.Now().Add(-time.Hour), u.caps, retry.Failure{Key: key, Lane: lane, Stage: retry.StageSubmit, Fault: backend.Fault{Class: backend.ClassRetryable, Scope: backend.ScopeUnknown, Reason: backend.ReasonUnavailable}})
					}
				}
				current, _ := u.store.Segment(seg.ID)
				if _, _, eligible := u.giveUpPlan(current, time.Now()); !eligible {
					t.Fatal("fixture is not eligible for give-up before the retry resumes")
				}
			}
			ctx, cancel := context.WithCancel(context.Background())
			done := make(chan error, 1)
			go func() {
				done <- u.locked(&u.submitMu, func() error {
					if operation == "give-up" {
						return u.resend(ctx)
					}
					return u.submitPrepared(ctx)
				})
			}()
			t.Cleanup(func() { cancel(); <-done })
			first, second := nextLaneCall(t, b), nextLaneCall(t, b)
			maintenance := make(chan error, 1)
			started := make(chan struct{})
			go func() {
				close(started)
				if operation == "close" {
					maintenance <- u.Close()
					return
				}
				maintenance <- u.locked(&u.intakeMu, func() error {
					return u.locked(&u.submitMu, func() error {
						if operation == "reprepare" {
							return u.reprepareStale(ctx)
						}
						u.enforceDiskBounds()
						return nil
					})
				})
			}()
			<-started
			for _, release := range []chan struct{}{first.release, second.release} {
				select {
				case err := <-maintenance:
					t.Fatalf("maintenance returned during an upload: %v", err)
				case <-time.After(30 * time.Millisecond):
				}
				for _, dest := range seg.Destinations {
					if _, err := os.Stat(dest.Transport.Path); err != nil {
						t.Fatal(err)
					}
				}
				close(release)
			}
			select {
			case err := <-maintenance:
				if err != nil {
					t.Fatal(err)
				}
			case <-time.After(time.Second):
				t.Fatal("maintenance did not finish after uploads")
			}
			for _, batch := range u.store.Batches() {
				if batch.Receipt == nil {
					t.Fatal("maintenance lost a receipt")
				}
			}
		})
	}
}

func TestDestinationBudgetAndCancellation(t *testing.T) {
	u, b := laneFixture(t, 2, 3, 1)
	faults := u.faults
	faults.CreatesPerMinute, faults.CreateBurst = 1, 1
	var err error
	u.policy, err = retry.NewPolicy(faults, nil)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- u.locked(&u.submitMu, func() error { return u.submitPrepared(ctx) }) }()
	defer cancel()
	first := nextLaneCall(t, b)
	close(first.release)
	select {
	case <-b.calls:
		t.Error("destinations did not share the one-create budget")
	case <-time.After(40 * time.Millisecond):
	}
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("round error = %v, want canceled budget wait", err)
		}
	case <-time.After(time.Second):
		t.Fatal("cancellation did not join the lanes")
	}
	if got := len(u.store.Batches()); got != 1 {
		t.Fatalf("recorded batches = %d, want only the create that acquired budget", got)
	}
}

func TestDestinationFaultDecisionsCountEveryFailure(t *testing.T) {
	u, _ := laneFixture(t, 2, 2, 1)
	seg := u.store.Segments()[0]
	start := make(chan struct{})
	decisions := make(chan retry.Decision, 12)
	var workers sync.WaitGroup
	for i := range 12 {
		workers.Add(1)
		go func() {
			defer workers.Done()
			<-start
			d, err := u.decideFailure(journal.Batch{Members: []journal.Member{{SegmentID: seg.ID}}}, retry.Failure{Key: seg.ID, Lane: fmt.Sprintf("lane%d", i%2), Stage: retry.StageSubmit, Fault: backend.Fault{Scope: backend.ScopeSegment, Class: backend.ClassRetryable}}, time.Now())
			if err != nil {
				t.Error(err)
			}
			decisions <- d
		}()
	}
	close(start)
	workers.Wait()
	close(decisions)
	quarantined := 0
	for d := range decisions {
		if d.Action == retry.ActionQuarantine {
			quarantined++
		}
	}
	if want := 12 - u.faults.SegmentScopeFailures + 1; quarantined != want {
		t.Fatalf("quarantine decisions = %d, want %d", quarantined, want)
	}
	current, _ := u.store.Segment(seg.ID)
	if current.Faults != 12 {
		t.Fatalf("fault count = %d, want 12", current.Faults)
	}
}

func TestDestinationQuarantineLeavesSiblingTransportReadable(t *testing.T) {
	u, b := laneFixture(t, 2, 2, 1)
	seg := u.store.Segments()[0]
	b.Script(backendtest.SubmitStep{Outcome: backendtest.Refuse, Err: &backend.Fault{Class: backend.ClassPermanent, Scope: backend.ScopeSegment}})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- u.locked(&u.submitMu, func() error { return u.submitPrepared(ctx) }) }()
	t.Cleanup(func() { cancel(); <-done })
	first, second := nextLaneCall(t, b), nextLaneCall(t, b)
	close(first.release)
	// Quarantine must finish while the sibling is still uploading. It moves
	// only the source and the failed destination's transport.
	deadline := time.Now().Add(time.Second)
	for {
		current, _ := u.store.Segment(seg.ID)
		if current.State == journal.StateQuarantined {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("quarantine waited for the sibling upload")
		}
		time.Sleep(time.Millisecond)
	}
	if _, err := os.ReadFile(seg.Destinations[string(second.lane)].Transport.Path); err != nil {
		t.Fatal(err)
	}
	close(second.release)
	deadline = time.Now().Add(time.Second)
	for {
		for _, batch := range u.store.Batches() {
			if batch.Destination == string(second.lane) && batch.Receipt != nil {
				return
			}
		}
		if time.Now().After(deadline) {
			t.Fatal("sibling did not save its receipt after quarantine")
		}
		time.Sleep(time.Millisecond)
	}
}

func TestDestinationConfirmationRetainsSiblingSoloState(t *testing.T) {
	u, client := laneFixture(t, 2, 2, 2)
	caps := client.Capabilities()
	caps.MaxBatchFiles = 2
	client.SetCapabilities(caps)
	u.caps = caps
	u.batchConfig.MaxSegments = 2
	u.batchLimits.MaxFiles = 2
	u.batchLimits.Batching = true
	var err error
	u.batcher, err = batch.New(u.batchConfig, u.batchLimits, batch.Options{})
	if err != nil {
		t.Fatal(err)
	}
	for _, lane := range []string{"lane0", "lane1"} {
		b := journal.Batch{ID: lane, Backend: u.name, Destination: lane}
		for _, seg := range u.store.Segments() {
			b.Members = append(b.Members, journal.Member{SegmentID: seg.ID, Path: seg.Destinations[lane].Transport.Path})
		}
		if err := u.store.CreateBatch(b); err != nil {
			t.Fatal(err)
		}
		if lane == "lane0" {
			if err := u.split(b, reasonRejected); err != nil {
				t.Fatal(err)
			}
		} else {
			if err := u.store.SetReceipt(b.ID, journal.Receipt{Backend: u.name, ID: "confirmed", Exported: true}); err != nil {
				t.Fatal(err)
			}
			if err := u.store.ConfirmBatch(b.ID); err != nil {
				t.Fatal(err)
			}
			u.confirmed(b, time.Now())
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	var roundErr error
	go func() {
		defer close(done)
		roundErr = u.locked(&u.submitMu, func() error { return u.submitPrepared(ctx) })
	}()
	t.Cleanup(func() { cancel(); <-done })
	for range 2 {
		call := nextLaneCall(t, client)
		if call.files != 1 || call.lane != "lane0" {
			t.Errorf("submit has %d files in %s, want split members sent alone to lane0", call.files, call.lane)
		}
		close(call.release)
	}
	<-done
	if roundErr != nil {
		t.Fatal(roundErr)
	}
	if client.SubmitCalls() != 2 {
		t.Fatal("split members did not finish both submits")
	}
}

func nextLaneCall(t *testing.T, b *gatedLanes) laneCall {
	t.Helper()
	select {
	case call := <-b.calls:
		return call
	case <-time.After(time.Second):
		t.Fatal("destination did not start while another destination was uploading")
		return laneCall{}
	}
}

func TestDestinationRoundsOverlap(t *testing.T) {
	for _, mode := range []string{"prepared", "backlog", "drain", "retry"} {
		t.Run(mode, func(t *testing.T) {
			u, b := laneFixture(t, 2, 2, 1)
			if mode == "retry" {
				for lane, dest := range u.store.Segments()[0].Destinations {
					seg := u.store.Segments()[0]
					id := "retry-" + lane
					if err := u.store.CreateBatch(journal.Batch{ID: id, Backend: u.name, Destination: lane, Members: []journal.Member{{SegmentID: seg.ID, Path: dest.Transport.Path}}}); err != nil {
						t.Fatal(err)
					}
					if err := u.store.RetryBatch(id, time.Now().Add(-time.Second), "retryable"); err != nil {
						t.Fatal(err)
					}
				}
			}
			ctx, cancel := context.WithCancel(context.Background())
			done := make(chan error, 1)
			go func() {
				if mode == "drain" {
					done <- u.takeClosed(ctx)
					return
				}
				done <- u.locked(&u.submitMu, func() error {
					switch mode {
					case "backlog":
						return u.submitFull(ctx)
					case "retry":
						return u.resend(ctx)
					default:
						return u.submitPrepared(ctx)
					}
				})
			}()
			var once sync.Once
			finish := func() { once.Do(func() { cancel(); <-done }) }
			t.Cleanup(finish)
			first, second := nextLaneCall(t, b), nextLaneCall(t, b)
			if first.lane == second.lane {
				t.Fatal("two calls in the same destination")
			}
			close(first.release)
			close(second.release)
			once.Do(func() {
				if err := <-done; err != nil {
					t.Error(err)
				}
				cancel()
			})
			for _, batch := range u.store.Batches() {
				if batch.Receipt == nil {
					t.Fatal("missing durable receipt")
				}
			}
			if err := u.Poll(context.Background()); err != nil {
				t.Fatal(err)
			}
			if b.SubmitCalls() != 2 {
				t.Fatalf("creates = %d, want 2", b.SubmitCalls())
			}
		})
	}
}

func TestDestinationConcurrencyLimitAndSerialLanes(t *testing.T) {
	for _, limit := range []int{1, 2} {
		t.Run(fmt.Sprint(limit), func(t *testing.T) {
			u, b := laneFixture(t, limit, 3, 2)
			ctx, cancel := context.WithCancel(context.Background())
			done := make(chan error, 1)
			go func() { done <- u.Pass(ctx) }()
			var once sync.Once
			t.Cleanup(func() { once.Do(func() { cancel(); <-done }) })
			active := map[backend.Destination]bool{}
			var calls []laneCall
			for range limit {
				call := nextLaneCall(t, b)
				if active[call.lane] {
					t.Fatal("same destination uploaded twice concurrently")
				}
				active[call.lane] = true
				calls = append(calls, call)
			}
			select {
			case <-b.calls:
				t.Fatal("exceeded configured concurrency")
			case <-time.After(30 * time.Millisecond):
			}
			for _, call := range calls {
				close(call.release)
			}
			for range 6 - limit {
				close(nextLaneCall(t, b).release)
			}
			once.Do(func() {
				if err := <-done; err != nil {
					t.Error(err)
				}
				cancel()
			})
			if b.SubmitCalls() != 6 || b.Duplicates() != 0 {
				t.Fatal("expected six creates with no duplicate uploads")
			}
			b.mu.Lock()
			defer b.mu.Unlock()
			if b.maxTotal != limit || b.total != 0 {
				t.Errorf("max/current in-flight = %d/%d, want %d/0", b.maxTotal, b.total, limit)
			}
			for lane, peak := range b.maxInFlight {
				if peak != 1 {
					t.Errorf("destination %s had %d concurrent calls", lane, peak)
				}
			}
		})
	}
}

func TestConcurrentDestinationsRequiresBackendCapability(t *testing.T) {
	cfg := loadTuning(t, nil)
	cfg.LaneConcurrency = 2
	client := backendtest.NewFake()
	client.SetCapabilities(backend.Capabilities{AcceptedFormats: []backend.Format{backend.FormatGzipJSONL}})
	if _, err := NewUploader(cfg, client, Options{}); err == nil {
		t.Fatal("concurrent uploads accepted without backend capability")
	}
	cfg.LaneConcurrency = 0
	u, err := NewUploader(cfg, client, Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer u.Close()
	if u.cfg.LaneConcurrency != 1 {
		t.Fatalf("zero concurrency normalized to %d, want 1", u.cfg.LaneConcurrency)
	}
	caps := client.Capabilities()
	caps.ConcurrentDestinations = true
	client.SetCapabilities(caps)
	cfg.LaneConcurrency = 2
	concurrent, err := NewUploader(cfg, client, Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer concurrent.Close()
	if concurrent.cfg.LaneConcurrency != 2 {
		t.Fatal("advertised concurrency was not retained")
	}
}

func TestDestinationInFlightGauge(t *testing.T) {
	for _, outcome := range []string{"success", "error", "cancel"} {
		t.Run(outcome, func(t *testing.T) {
			u, b := laneFixture(t, 2, 2, 1)
			m, err := telemetry.NewMemory("fake")
			if err != nil {
				t.Fatal(err)
			}
			u.metrics = m
			check := func(want float64) {
				t.Helper()
				got, ok := m.Value(telemetry.UploadsInFlight, nil)
				if !ok || got != want {
					t.Fatalf("in-flight gauge = %v (%v), want %v", got, ok, want)
				}
			}
			check(0)
			if outcome == "error" {
				b.Script(backendtest.SubmitStep{Outcome: backendtest.Refuse, Err: errors.New("failed")}, backendtest.SubmitStep{Outcome: backendtest.Refuse, Err: errors.New("failed")})
			}
			ctx, cancel := context.WithCancel(context.Background())
			done := make(chan struct{})
			go func() { defer close(done); _ = u.locked(&u.submitMu, func() error { return u.submitPrepared(ctx) }) }()
			t.Cleanup(func() { cancel(); <-done })
			first, second := nextLaneCall(t, b), nextLaneCall(t, b)
			check(2)
			close(first.release)
			deadline := time.Now().Add(5 * time.Second)
			for {
				got, _ := m.Value(telemetry.UploadsInFlight, nil)
				if got == 1 {
					break
				}
				if time.Now().After(deadline) {
					t.Fatal("first upload did not finish")
				}
				time.Sleep(time.Millisecond)
			}
			check(1)
			if outcome == "cancel" {
				cancel()
			} else {
				close(second.release)
			}
			<-done
			if outcome == "error" {
				for _, batch := range u.store.Batches() {
					if batch.Receipt != nil {
						t.Error("refused upload saved a successful receipt")
					}
				}
			}
			check(0)
		})
	}
}
