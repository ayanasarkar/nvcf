// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package service

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend/backendtest"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/config"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/diskguard"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/retry"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/telemetry"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/uploadertest"
)

type autoFixture struct {
	t       *testing.T
	u       *Uploader
	fake    *backendtest.Fake
	spool   *uploadertest.Spool
	metrics *telemetry.Memory
	clock   atomic.Int64
}

func newAutoFixture(t *testing.T, members int) *autoFixture {
	t.Helper()
	f := &autoFixture{t: t, fake: backendtest.NewFake(), spool: uploadertest.NewSpool(t, config.DefaultSegmentPrefix)}
	f.clock.Store(time.Now().UnixNano())
	for i := 0; i <= members; i++ {
		f.spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd(fmt.Sprint(i), uint64(i))).Bytes())
	}
	caps := f.fake.Capabilities()
	caps.MaxBatchFiles = 16
	f.fake.SetCapabilities(caps)
	f.metrics, _ = telemetry.NewMemory("fake")
	base := newInternalUploader(t, f.spool, f.fake)
	cfg := base.cfg
	n := 3
	cfg.StrandedAutoReleases = &n
	cfg.StrandedAutoReleaseWait = 7 * time.Minute
	f.open(cfg, base.faults, f.fake)
	return f
}

func (f *autoFixture) now() time.Time  { return time.Unix(0, f.clock.Load()).UTC() }
func (f *autoFixture) at(at time.Time) { f.clock.Store(at.UnixNano()) }
func (f *autoFixture) open(cfg config.Config, faults retry.Config, client backend.Client) {
	f.t.Helper()
	var err error
	f.u, err = NewUploader(cfg, client, Options{Now: f.now, Metrics: f.metrics, Faults: &faults})
	if err != nil {
		f.t.Fatal(err)
	}
	f.t.Cleanup(func() { _ = f.u.Close() })
	if err = f.u.start(context.Background()); err != nil {
		f.t.Fatal(err)
	}
}
func (f *autoFixture) restart() {
	f.t.Helper()
	cfg, faults, client := f.u.cfg, f.u.faults, f.u.client
	if err := f.u.Close(); err != nil {
		f.t.Fatal(err)
	}
	f.open(cfg, faults, client)
}
func (f *autoFixture) poll() {
	f.t.Helper()
	if err := f.u.Poll(context.Background()); err != nil {
		f.t.Fatal(err)
	}
}
func (f *autoFixture) pass() {
	f.t.Helper()
	if err := f.u.Pass(context.Background()); err != nil {
		f.t.Fatal(err)
	}
}
func (f *autoFixture) metric(name string, labels telemetry.Labels, want float64) {
	f.t.Helper()
	got, ok := f.metrics.Value(name, labels)
	if !ok || got != want {
		f.t.Errorf("%s %v = %v (present %v), want %v", name, labels, got, ok, want)
	}
}
func (f *autoFixture) batch(id string, state journal.State) journal.Batch {
	f.t.Helper()
	b, ok := f.u.store.Batch(id)
	if !ok || b.State != state {
		f.t.Fatalf("batch %s = %s (present %v), want %s", id, b.State, ok, state)
	}
	return b
}
func (f *autoFixture) stranded() journal.Batch {
	f.t.Helper()
	var found []journal.Batch
	for _, b := range f.u.store.Batches() {
		if b.State == journal.StateStranded {
			found = append(found, b)
		}
	}
	if len(found) != 1 {
		f.t.Fatalf("stranded batches = %d, want 1", len(found))
	}
	return found[0]
}
func autoUnconfirmed() backendtest.SubmitStep {
	return backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusFailed, Err: &backend.Fault{Class: backend.ClassUncertain, Scope: backend.ScopeSegment, Reason: backend.ReasonUploadUnconfirmed}}}}
}

// seed writes the same schema as an older uploader: a stranded batch with
// existing resend history and a real fake-backend receipt.
func (f *autoFixture) seed(count int, step backendtest.SubmitStep) journal.Batch {
	f.t.Helper()
	if err := f.u.intake(context.Background(), true); err != nil {
		f.t.Fatal(err)
	}
	b := journal.Batch{Backend: f.u.name, Destination: defaultLane}
	var files []backend.File
	for _, s := range f.u.store.Segments() {
		tr := s.Destinations[defaultLane].Transport
		b.Members = append(b.Members, journal.Member{SegmentID: s.ID, Path: tr.Path, SHA256: tr.SHA256, Bytes: tr.Bytes, Rows: tr.Rows})
		files = append(files, backend.File{Path: tr.Path, Bytes: tr.Bytes, Rows: tr.Rows})
	}
	for i := 0; i < count; i++ {
		b.ID = fmt.Sprintf("history-%d", i)
		if err := f.u.store.CreateBatch(b); err != nil {
			f.t.Fatal(err)
		}
		if err := f.u.store.ReleaseForResend(b.ID); err != nil {
			f.t.Fatal(err)
		}
	}
	b.ID = "seed"
	if err := f.u.store.CreateBatch(b); err != nil {
		f.t.Fatal(err)
	}
	f.fake.Script(step)
	id, err := f.fake.Submit(context.Background(), backend.SubmitRequest{Files: files})
	if err != nil {
		f.t.Fatal(err)
	}
	if err = f.u.store.SetReceipt(b.ID, journal.Receipt{Backend: f.u.name, ID: id, At: f.now(), Exported: true}); err != nil {
		f.t.Fatal(err)
	}
	if err = f.u.store.MarkBatchStranded(b.ID); err != nil {
		f.t.Fatal(err)
	}
	return f.batch(b.ID, journal.StateStranded)
}

func (f *autoFixture) deadline(b journal.Batch, wantReleased bool) {
	f.t.Helper()
	deadline := b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait)
	f.at(deadline.Add(-time.Nanosecond))
	f.poll()
	if got := f.batch(b.ID, journal.StateStranded).UpdatedAt; !got.Equal(b.UpdatedAt) {
		f.t.Fatal("poll reset the strand deadline")
	}
	f.at(deadline)
	f.poll()
	want := journal.StateStranded
	if wantReleased {
		want = journal.StateReleased
	}
	f.batch(b.ID, want)
	before, _ := f.metrics.Value(telemetry.SubmitsAmbiguous, nil)
	f.at(deadline.Add(time.Nanosecond))
	f.poll()
	f.batch(b.ID, want)
	f.metric(telemetry.SubmitsAmbiguous, nil, before)
}

func TestAutoRelease01WaitThenSuccess(t *testing.T) {
	f := newAutoFixture(t, 1)
	f.fake.Script(autoUnconfirmed(), autoUnconfirmed())
	f.pass()
	f.pass()
	b := f.stranded()
	if !b.UpdatedAt.Equal(f.now()) {
		t.Errorf("journal strand time %v differs from Options.Now %v", b.UpdatedAt, f.now())
	}
	f.deadline(b, true)
	f.metric(telemetry.JobsAutoReleased, telemetry.Labels{"status": "failed"}, 1)
	f.metric(telemetry.SubmitsAmbiguous, nil, 2)
	f.pass()
	if got := f.fake.SubmitCalls(); got != 3 {
		t.Fatalf("submits = %d, want 3", got)
	}
	for _, s := range f.u.store.Segments() {
		if s.State != journal.StateDone {
			t.Errorf("source state = %s, want done", s.State)
		}
	}
}

func TestAutoRelease02Allowance(t *testing.T) {
	for _, start := range []int{1, 2, 4, 5} {
		t.Run(fmt.Sprint(start), func(t *testing.T) {
			f := newAutoFixture(t, 1)
			b := f.seed(start, autoUnconfirmed())
			want := max(0, 4-start)
			for i := 0; i < want; i++ {
				f.deadline(b, true)
				f.fake.Script(autoUnconfirmed())
				f.pass()
				b = f.stranded()
				for _, m := range b.Members {
					s, _ := f.u.store.Segment(m.SegmentID)
					if s.ResendsTo(b.Destination) != start+i+1 {
						t.Fatal("resend history lost")
					}
				}
			}
			f.deadline(b, false)
			f.at(b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait + time.Hour + time.Nanosecond))
			f.poll()
			f.metric(telemetry.JobsAutoReleased, telemetry.Labels{"status": "failed"}, float64(want))
			f.metric(telemetry.SubmitsAmbiguous, nil, float64(want))
			f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
		})
	}
}

func TestAutoReleaseDirectStrandAllowsFourResends(t *testing.T) {
	f := newAutoFixture(t, 1)
	notFound := backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusNotFound}}}
	b := f.seed(0, notFound)
	for count := 1; count <= 4; count++ {
		f.deadline(b, true)
		f.fake.Script(notFound)
		f.pass()
		b = f.stranded()
		for _, m := range b.Members {
			s, ok := f.u.store.Segment(m.SegmentID)
			if !ok || s.ResendsTo(b.Destination) != count {
				t.Fatalf("resend count = %d (present %v), want %d", s.ResendsTo(b.Destination), ok, count)
			}
		}
	}
	f.restart()
	f.deadline(b, false)
	for _, m := range b.Members {
		s, _ := f.u.store.Segment(m.SegmentID)
		if got := s.ResendsTo(b.Destination); got != 4 {
			t.Fatalf("final durable resend count = %d, want 4", got)
		}
	}
	f.metric(telemetry.JobsAutoReleased, telemetry.Labels{"status": "not_found"}, 4)
	f.metric(telemetry.SubmitsAmbiguous, nil, 4)
}

func TestAutoRelease03RestartKeepsEachWaitAndCount(t *testing.T) {
	f := newAutoFixture(t, 1)
	b := f.seed(1, autoUnconfirmed())
	for attempt := 0; attempt < 3; attempt++ {
		f.at(b.UpdatedAt.Add(time.Minute))
		f.poll()
		f.restart()
		if got := f.batch(b.ID, journal.StateStranded).UpdatedAt; !got.Equal(b.UpdatedAt) {
			t.Fatal("restart reset strand time")
		}
		f.deadline(b, true)
		f.fake.Script(autoUnconfirmed())
		f.pass()
		b = f.stranded()
	}
	f.restart()
	f.deadline(b, false)
	f.metric(telemetry.JobsAutoReleased, telemetry.Labels{"status": "failed"}, 3)
}

func TestAutoRelease04Disabled(t *testing.T) {
	f := newAutoFixture(t, 1)
	zero := 0
	f.u.cfg.StrandedAutoReleases = &zero
	b := f.seed(1, autoUnconfirmed())
	f.deadline(b, false)
	f.at(b.UpdatedAt.Add(48 * time.Hour))
	f.poll()
	f.batch(b.ID, journal.StateStranded)
	f.metric(telemetry.JobsAutoReleased, telemetry.Labels{"status": "failed"}, 0)
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
}

func TestAutoRelease05FreshStatus(t *testing.T) {
	for _, status := range []backend.Status{backend.StatusPending, "", "future_status", backend.StatusNotFound} {
		t.Run(string(status), func(t *testing.T) {
			f := newAutoFixture(t, 1)
			step := backendtest.StatusStep{Status: status}
			if status == "" {
				step.Err = errors.New("private backend detail")
			}
			b := f.seed(1, backendtest.SubmitStep{Statuses: []backendtest.StatusStep{step}})
			f.deadline(b, status == backend.StatusNotFound)
			f.at(b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait + time.Hour + time.Nanosecond))
			f.poll()
			want := float64(1)
			if status == backend.StatusNotFound {
				want = 0
				f.metric(telemetry.JobsAutoReleased, telemetry.Labels{"status": "not_found"}, 1)
			}
			f.metric(telemetry.JobsStrandedNeedsOperator, nil, want)
		})
	}
}

type blockedAutoStatus struct {
	backend.Client
	entered chan struct{}
	resume  chan struct{}
}

func (b blockedAutoStatus) Status(ctx context.Context, id string) (backend.Status, error) {
	close(b.entered)
	select {
	case <-b.resume:
	case <-ctx.Done():
		return "", ctx.Err()
	}
	return b.Client.Status(ctx, id)
}
func TestAutoRelease06Drain(t *testing.T) {
	for _, during := range []bool{false, true} {
		t.Run(fmt.Sprint(during), func(t *testing.T) {
			f := newAutoFixture(t, 1)
			b := f.seed(1, autoUnconfirmed())
			f.at(b.UpdatedAt.Add(time.Hour))
			if during {
				blocked := blockedAutoStatus{Client: f.fake, entered: make(chan struct{}), resume: make(chan struct{})}
				f.u.client = blocked
				done := make(chan error, 1)
				go func() { done <- f.u.Poll(context.Background()) }()
				select {
				case <-blocked.entered:
				case <-time.After(5 * time.Second):
					t.Fatal("status not called")
				}
				f.u.draining.Store(true)
				close(blocked.resume)
				if err := <-done; err != nil {
					t.Fatal(err)
				}
				f.u.client = f.fake
			} else {
				f.u.draining.Store(true)
				f.poll()
			}
			f.batch(b.ID, journal.StateStranded)
			f.metric(telemetry.SubmitsAmbiguous, nil, 0)
			f.restart()
			f.poll()
			f.batch(b.ID, journal.StateReleased)
		})
	}
}

func TestAutoRelease07OperatorInterleaving(t *testing.T) {
	for _, when := range []string{"before", "capped", "same_round", "already_released"} {
		t.Run(when, func(t *testing.T) {
			f := newAutoFixture(t, 1)
			count := 1
			if when == "capped" {
				count = 4
			}
			b := f.seed(count, autoUnconfirmed())
			if when == "already_released" {
				f.deadline(b, true)
			}
			if when == "same_round" || when == "capped" {
				f.at(b.UpdatedAt.Add(time.Hour))
			}
			if _, err := RequestRelease(f.u.cfg.StateDir, false, []string{b.ID}); err != nil {
				t.Fatal(err)
			}
			f.poll()
			f.batch(b.ID, journal.StateReleased)
			f.metric(telemetry.SubmitsAmbiguous, nil, 1)
			automatic := float64(0)
			if when == "already_released" {
				automatic = 1
			}
			f.metric(telemetry.JobsAutoReleased, telemetry.Labels{"status": "failed"}, automatic)
			s, _ := f.u.store.Segment(b.Members[0].SegmentID)
			if s.ResendsTo(defaultLane) != count+1 {
				t.Fatal("release counted more than once")
			}
		})
	}
}

func TestAutoRelease08LateSuccess(t *testing.T) {
	f := newAutoFixture(t, 1)
	b := f.seed(1, backendtest.SubmitStep{})
	f.at(b.UpdatedAt.Add(time.Hour))
	f.poll()
	f.batch(b.ID, journal.StateConfirmed)
	f.metric(telemetry.JobsAutoReleased, telemetry.Labels{"status": "failed"}, 0)
	f.metric(telemetry.SubmitsAmbiguous, nil, 0)
}

// Replacing a record's pathname by a directory makes its atomic rename
// fail on every platform, without relying on root honoring chmod.
func blockAutoRecord(t *testing.T, path string) func() {
	t.Helper()
	backup := path + ".saved"
	if err := os.Rename(path, backup); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(path, 0700); err != nil {
		t.Fatal(err)
	}
	restored := false
	restore := func() {
		if restored {
			return
		}
		restored = true
		if err := os.Remove(path); err != nil {
			t.Fatal(err)
		}
		if err := os.Rename(backup, path); err != nil {
			t.Fatal(err)
		}
	}
	t.Cleanup(restore)
	return restore
}
func TestAutoRelease09WriteFailures(t *testing.T) {
	for _, kind := range []string{"batch", "all_members", "partial_members"} {
		for _, recover := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/recover=%v", kind, recover), func(t *testing.T) {
				f := newAutoFixture(t, 2)
				b := f.seed(1, autoUnconfirmed())
				var restores []func()
				if kind == "batch" {
					restores = append(restores, blockAutoRecord(t, filepath.Join(f.u.cfg.StateDir, "batches", b.ID+".json")))
				} else {
					for i, m := range b.Members {
						if kind == "partial_members" && i == 1 {
							continue
						}
						s, _ := f.u.store.Segment(m.SegmentID)
						restores = append(restores, blockAutoRecord(t, filepath.Join(f.u.cfg.StateDir, "segments", s.Name+"."+s.ID+".json")))
					}
				}
				f.at(b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait))
				f.poll()
				f.at(b.UpdatedAt.Add(f.u.cfg.StrandedAutoReleaseWait + time.Hour + time.Second))
				f.poll()
				want := journal.StateReleased
				ambiguous := float64(1)
				gauge := float64(0)
				if kind == "batch" {
					want = journal.StateStranded
					ambiguous = 0
					gauge = 1
				}
				f.batch(b.ID, want)
				f.metric(telemetry.SubmitsAmbiguous, nil, ambiguous)
				f.metric(telemetry.JobsAutoReleased, telemetry.Labels{"status": "failed"}, 0)
				f.metric(telemetry.JobsStrandedNeedsOperator, nil, gauge)
				for _, restore := range restores {
					restore()
				}
				if recover {
					f.restart()
				}
				f.at(f.now().Add(30 * time.Minute))
				f.poll()
				f.batch(b.ID, journal.StateReleased)
				for _, m := range b.Members {
					s, _ := f.u.store.Segment(m.SegmentID)
					if s.ResendsTo(defaultLane) != 2 || s.Destinations[defaultLane].BatchID != "" {
						t.Errorf("member not settled exactly once: %+v", s)
					}
				}
				f.poll()
				f.metric(telemetry.SubmitsAmbiguous, nil, 1)
				released := float64(0)
				if kind == "batch" {
					released = 1
				}
				f.metric(telemetry.JobsAutoReleased, telemetry.Labels{"status": "failed"}, released)
				f.metric(telemetry.JobsStrandedNeedsOperator, nil, 0)
			})
		}
	}
}

func TestAutoRelease10EarlierPendingJobCanAlsoLand(t *testing.T) {
	f := newAutoFixture(t, 1)
	f.u.cfg.PendingJobLimit = time.Minute
	f.fake.Script(backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusPending}, {Status: backend.StatusPending}, {Status: backend.StatusSucceeded}}}, autoUnconfirmed())
	f.pass()
	f.at(f.now().Add(2 * time.Minute))
	f.poll()
	f.pass()
	b := f.stranded()
	f.deadline(b, true)
	f.pass()
	// The abandoned receipt can land later; the uploader no longer polls it.
	jobs := f.fake.Jobs()
	if len(jobs) != 3 {
		t.Fatalf("jobs = %d, want J1,J2,J3", len(jobs))
	}
	calls := jobs[0].StatusCalls
	if _, err := f.fake.Status(context.Background(), jobs[0].ID); err != nil {
		t.Fatal(err)
	}
	f.poll()
	if f.fake.Jobs()[0].StatusCalls != calls+1 {
		t.Fatal("uploader repolled released J1")
	}
	if f.fake.Duplicates() != 1 {
		t.Fatalf("duplicates = %d, want 1", f.fake.Duplicates())
	}
	f.metric(telemetry.SubmitsAmbiguous, nil, 2)
	f.metric(telemetry.JobsAutoReleased, telemetry.Labels{"status": "failed"}, 1)
	assertAutoTraceable(t, f)
}

func assertAutoTraceable(t *testing.T, f *autoFixture) {
	t.Helper()
	for _, job := range f.fake.Jobs() {
		matches := 0
		for _, b := range f.u.store.Batches() {
			if b.Receipt != nil && b.Receipt.ID == job.ID {
				matches++
				if len(b.Members) != len(job.Files) {
					t.Fatal("receipt lost member identities")
				}
				for i, m := range b.Members {
					if m.SegmentID == "" || m.Path != job.Files[i].Path {
						t.Fatal("receipt cannot be joined to segment")
					}
				}
			}
		}
		if matches != 1 {
			t.Fatalf("job %s has %d journal receipts", job.ID, matches)
		}
	}
}

func TestAutoRelease12LandedVersusNeverLanded(t *testing.T) {
	for _, landed := range []bool{false, true} {
		t.Run(fmt.Sprint(landed), func(t *testing.T) {
			f := newAutoFixture(t, 1)
			step := autoUnconfirmed()
			step.Landing = backendtest.NeverLands
			if landed {
				step.Landing = backendtest.Lands
			}
			b := f.seed(1, step)
			f.deadline(b, true)
			f.pass()
			copies := 0
			for _, j := range f.fake.Jobs() {
				if j.Landed {
					copies++
				}
			}
			want := 1
			if landed {
				want = 2
			}
			if copies != want || f.fake.Duplicates() != want-1 {
				t.Fatalf("copies=%d duplicates=%d, want %d and %d", copies, f.fake.Duplicates(), want, want-1)
			}
			assertAutoTraceable(t, f)
		})
	}
}

// autoVolume makes one oldest source eviction enough to reach low water.
type autoVolume struct {
	path     string
	pressure bool
}

func (v *autoVolume) Usage() (diskguard.Usage, error) {
	if !v.pressure {
		return diskguard.Usage{Total: 1 << 40, Free: 1 << 39}, nil
	}
	free := uint64(16384)
	if _, err := os.Stat(v.path); err == nil {
		free = 2048
	}
	return diskguard.Usage{Total: 32768, Free: free}, nil
}

func TestAutoRelease11UpgradePacesSegmentsAndPreservesHeldWork(t *testing.T) {
	f := newAutoFixture(t, 6)
	if err := f.u.intake(context.Background(), true); err != nil {
		t.Fatal(err)
	}
	segments := f.u.store.Segments()
	// Seed three two-member batches in the old schema. Resend history is
	// zero, as for jobs stranded on not_found before an automatic resend.
	for i := 0; i < 3; i++ {
		b := journal.Batch{ID: fmt.Sprintf("old-%d", i), Backend: f.u.name, Destination: defaultLane}
		for _, s := range segments[i*2 : i*2+2] {
			tr := s.Destinations[defaultLane].Transport
			b.Members = append(b.Members, journal.Member{SegmentID: s.ID, Path: tr.Path, SHA256: tr.SHA256, Bytes: tr.Bytes, Rows: tr.Rows})
		}
		if err := f.u.store.CreateBatch(b); err != nil {
			t.Fatal(err)
		}
		if err := f.u.store.SetReceipt(b.ID, journal.Receipt{Backend: f.u.name, ID: "old-receipt", At: f.now(), Exported: true}); err != nil {
			t.Fatal(err)
		}
		if err := f.u.store.MarkBatchStranded(b.ID); err != nil {
			t.Fatal(err)
		}
	}
	// Move one complete batch and its destination records to a held lane,
	// as a legacy journal from a backend with isolated lanes would contain.
	if err := f.u.Close(); err != nil {
		t.Fatal(err)
	}
	rewrite := func(path string, change func(map[string]any)) {
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var record map[string]any
		if err = json.Unmarshal(data, &record); err != nil {
			t.Fatal(err)
		}
		change(record)
		data, err = json.Marshal(record)
		if err != nil {
			t.Fatal(err)
		}
		if err = os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	rewrite(filepath.Join(f.u.cfg.StateDir, "batches", "old-2.json"), func(r map[string]any) { r["destination"] = "held" })
	for _, s := range segments[4:] {
		rewrite(filepath.Join(f.u.cfg.StateDir, "segments", s.Name+"."+s.ID+".json"), func(r map[string]any) {
			d := r["destinations"].(map[string]any)
			d["held"] = d[defaultLane]
			delete(d, defaultLane)
		})
	}
	cfg, faults := f.u.cfg, f.u.faults
	faults.CreatesPerMinute = 3
	f.open(cfg, faults, f.fake)
	f.at(f.now().Add(2 * time.Hour))
	f.u.policy.IsolateLanes([]string{defaultLane, "held"})
	for _, key := range []string{"a", "b", "c"} {
		f.u.policy.Failed(f.now(), f.u.caps, retry.Failure{Key: key, Lane: "held", Stage: retry.StageSubmit, Fault: backend.Fault{Class: backend.ClassRetryable, Scope: backend.ScopeUnknown, Reason: backend.ReasonUnavailable, RetryAfter: time.Hour}})
	}
	if !f.u.laneHeld(f.now(), "held") {
		t.Fatal("fixture did not hold lane")
	}
	f.poll()
	released := 0
	for _, b := range f.u.store.Batches() {
		if b.State == journal.StateReleased {
			released += len(b.Members)
		}
	}
	if released != 2 {
		t.Fatalf("released segments = %d, want 2 within budget 3", released)
	}
	f.batch("old-2", journal.StateStranded)
	f.at(f.now().Add(time.Minute - time.Nanosecond))
	f.poll()
	f.batch("old-1", journal.StateStranded)
	// Fresh work arrives while the released batch is still unbatched.
	f.spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("fresh", 9)).Bytes())
	oldest := segments[0]
	for _, s := range segments[:2] {
		if s.Index < oldest.Index {
			oldest = s
		}
	}
	volume := &autoVolume{path: filepath.Join(f.spool.Dir, oldest.Name), pressure: true}
	guard, err := diskguard.New(diskguard.DefaultConfig(), volume, f.u.quarantine, spoolSegments{u: f.u}, diskguard.Options{Counter: counterFor(f.u.metrics)})
	if err != nil {
		t.Fatal(err)
	}
	f.u.guard = guard
	f.u.enforceDiskBounds()
	f.metric(telemetry.SegmentsEvicted, nil, 1)
	if _, err = os.Stat(volume.path); !os.IsNotExist(err) {
		t.Fatal("oldest released source not evicted")
	}
	volume.pressure = false
	f.at(f.now().Add(time.Nanosecond))
	f.poll()
	f.batch("old-1", journal.StateReleased)
	f.batch("old-2", journal.StateStranded)
	f.pass()
	f.metric(telemetry.JobsAutoReleased, telemetry.Labels{"status": "not_found"}, 2)
	for _, s := range segments[:4] {
		got, _ := f.u.store.Segment(s.ID)
		if got.State != journal.StateDone {
			t.Errorf("surviving segment %s state = %s, want done", s.ID, got.State)
		}
		wantResends := 1
		if got.ResendsTo(defaultLane) != wantResends {
			t.Errorf("upgrade resend count = %d, want %d", got.ResendsTo(defaultLane), wantResends)
		}
	}
	files := 0
	for _, job := range f.fake.Jobs() {
		files += len(job.Files)
	}
	if files != 4 {
		t.Errorf("exported files = %d, want 3 survivors and 1 fresh segment", files)
	}
	for _, s := range segments[4:] {
		got, _ := f.u.store.Segment(s.ID)
		if got.Destinations["held"].BatchID == "" {
			t.Fatal("held work unpinned")
		}
	}
}

func TestAutoReleasePollCadence(t *testing.T) {
	f := newAutoFixture(t, 1)
	// A fresh status still pending cannot release, even with allowance.
	b := f.seed(1, backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusPending}}})
	f.poll()
	calls := func(want int) {
		t.Helper()
		if got := f.fake.Jobs()[0].StatusCalls; got != want {
			t.Fatalf("status calls = %d, want %d", got, want)
		}
	}
	calls(1)
	f.at(b.UpdatedAt.Add(7*time.Minute - time.Nanosecond))
	f.poll()
	calls(1)
	f.at(b.UpdatedAt.Add(7 * time.Minute))
	f.poll()
	calls(2)
	f.at(b.UpdatedAt.Add(37*time.Minute - time.Nanosecond))
	f.poll()
	calls(2)
	f.at(b.UpdatedAt.Add(37 * time.Minute))
	f.poll()
	calls(3)
	f.at(b.UpdatedAt.Add(67 * time.Minute))
	f.poll()
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 0)
	f.at(f.now().Add(time.Nanosecond))
	f.poll()
	f.metric(telemetry.JobsStrandedNeedsOperator, nil, 1)
	if got := f.batch(b.ID, journal.StateStranded).UpdatedAt; !got.Equal(b.UpdatedAt) {
		t.Fatal("poll rewrote stranded batch")
	}
}

func TestAutoReleaseDirectConfig(t *testing.T) {
	f := newAutoFixture(t, 0)
	cfg := f.u.cfg
	cfg.StrandedAutoReleases = nil
	cfg.StrandedAutoReleaseWait = 0
	u, err := NewUploader(cfg, f.fake, Options{})
	if err != nil {
		t.Fatal(err)
	}
	if u.cfg.StrandedAutoReleases == nil || *u.cfg.StrandedAutoReleases != 3 || u.cfg.StrandedAutoReleaseWait != time.Hour {
		t.Fatal("direct config lost defaults")
	}
	for _, bad := range []int{-1, 11} {
		cfg.StrandedAutoReleases = &bad
		if _, err := NewUploader(cfg, f.fake, Options{}); err == nil {
			t.Errorf("accepted count %d", bad)
		}
	}
	cfg.StrandedAutoReleases = nil
	for _, bad := range []time.Duration{-time.Second, time.Second, 25 * time.Hour} {
		cfg.StrandedAutoReleaseWait = bad
		if _, err := NewUploader(cfg, f.fake, Options{}); err == nil {
			t.Errorf("accepted wait %v", bad)
		}
	}
}
