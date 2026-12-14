// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package service_test

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend/backendtest"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/config"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/service"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/telemetry"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/uploadertest"
)

const pendingPastLimit = "job pending past the pending job limit; it may have landed"

// stuckPendingJob is a job from a backend slowdown: the create call
// returned a job id and an error, its files never landed, and its status
// stays pending.
func stuckPendingJob() backendtest.SubmitStep {
	return backendtest.SubmitStep{
		Outcome:  backendtest.AcceptWithError,
		Landing:  backendtest.NeverLands,
		Statuses: []backendtest.StatusStep{{Status: backend.StatusPending}},
	}
}

// offsetClock is a clock an atomic offset moves forward.
func offsetClock() (func() time.Time, *atomic.Int64) {
	var offset atomic.Int64
	return func() time.Time { return time.Now().Add(time.Duration(offset.Load())) }, &offset
}

// loggedBatches returns the batch attribute of every log line with msg.
func loggedBatches(t *testing.T, logs, msg string) []string {
	t.Helper()
	var out []string
	for _, line := range strings.Split(strings.TrimSpace(logs), "\n") {
		var entry map[string]any
		if err := json.Unmarshal([]byte(line), &entry); err != nil || entry["msg"] != msg {
			continue
		}
		if id, ok := entry["batch"].(string); ok {
			out = append(out, id)
		}
	}
	return out
}

// Batch ids start with a timestamp to the second, so a prefix names every
// batch of a minute alike. Logs carry the whole id, which is also the
// journal file name an operator looks for.
func TestLogLinesCarryTheWholeBatchID(t *testing.T) {
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	logs := captureLogs(t)
	uploader := newUploader(t, spool, backendtest.NewFake(), service.Options{}, nil)
	passUntil(t, uploader, func() bool { return gone(closed[0]) })
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}
	batches := journalBatches(t, spool)
	if len(batches) != 1 {
		t.Fatalf("batches = %d, want 1", len(batches))
	}
	for _, msg := range []string{"submitted request trace batch", "request trace batch confirmed"} {
		got := loggedBatches(t, logs.String(), msg)
		if len(got) != 1 || got[0] != batches[0].ID {
			t.Fatalf("%q logged batch %v, want the whole id %q", msg, got, batches[0].ID)
		}
	}
}

// A backend slowdown: a create returned a job id and an error, and the job
// stayed pending for good. Past the pending job limit its work is sent again
// once, counted as a possible duplicate, instead of waiting for the max job
// age and then for an operator.
func TestAJobPendingPastTheLimitIsSentAgainOnce(t *testing.T) {
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	logs := captureLogs(t)
	fake := backendtest.NewFake()
	fake.Script(stuckPendingJob(), backendtest.SubmitStep{})
	clock, offset := offsetClock()
	metrics := newMetrics(t)
	uploader := newUploader(t, spool, fake, service.Options{Metrics: metrics, Now: clock}, nil)

	for range 3 {
		_ = uploader.Pass(context.Background())
	}
	if got := fake.SubmitCalls(); got != 1 {
		t.Fatalf("submits = %d before the limit, want the pending job only polled", got)
	}
	created := loggedBatches(t, logs.String(), "create returned a job id and an error; the job is polled")
	if len(created) != 1 {
		t.Fatalf("job id plus error logged for %v, want one batch", created)
	}
	stuck := created[0]
	offset.Store(int64(config.DefaultPendingJobLimit + time.Minute))
	passUntil(t, uploader, func() bool { return gone(closed[0]) })
	for range 3 {
		_ = uploader.Pass(context.Background())
	}
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}

	if got := fake.SubmitCalls(); got != 2 {
		t.Fatalf("submits = %d, want the stuck job and one resend", got)
	}
	if got, _ := metrics.Value(telemetry.SubmitsAmbiguous, nil); got != 1 {
		t.Fatalf("submits_ambiguous = %v, want the resend counted as a possible duplicate", got)
	}
	if got := loggedBatches(t, logs.String(), pendingPastLimit); len(got) != 1 || got[0] != stuck {
		t.Fatalf("pending past the limit logged for %v, want once for %q\n%s", got, stuck, logs.String())
	}
	if got := batchesIn(t, spool, journal.StateStranded); got != 0 {
		t.Fatalf("stranded batches = %d, want none", got)
	}
}

// A resend whose release could not be written is not counted, so the
// uploader that starts next still sends the work again once instead of
// keeping the job for an operator as one already sent again.
func TestAResendWhoseReleaseWasNotWrittenIsStillSent(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root writes into a directory with no write permission")
	}
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	fake := backendtest.NewFake()
	fake.Script(stuckPendingJob(), backendtest.SubmitStep{})
	clock, offset := offsetClock()
	uploader := newUploader(t, spool, fake, service.Options{Now: clock}, nil)
	for range 3 {
		_ = uploader.Pass(context.Background())
	}
	if got := fake.SubmitCalls(); got != 1 {
		t.Fatalf("submits = %d before the limit, want the pending job only polled", got)
	}

	// The batch record cannot be written while the job is sent again, as
	// if the process stopped before that write.
	batches := filepath.Join(stateDir(spool), "batches")
	if err := os.Chmod(batches, 0o500); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(batches, 0o700) })
	offset.Store(int64(config.DefaultPendingJobLimit + time.Minute))
	_ = uploader.Pass(context.Background())
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(batches, 0o700); err != nil {
		t.Fatal(err)
	}
	if got := fake.SubmitCalls(); got != 1 {
		t.Fatalf("submits = %d while the release could not be written, want none sent again yet", got)
	}

	metrics := newMetrics(t)
	restarted := newUploader(t, spool, fake, service.Options{Metrics: metrics, Now: clock}, nil)
	for range 5 {
		_ = restarted.Pass(context.Background())
	}
	if err := restarted.Close(); err != nil {
		t.Fatal(err)
	}
	if got := batchesIn(t, spool, journal.StateStranded); got != 0 {
		t.Fatalf("stranded batches = %d, want the job sent again, not kept as already sent again", got)
	}
	if got := fake.SubmitCalls(); got != 2 {
		t.Fatalf("submits = %d, want the stuck job and one resend", got)
	}
	if got, _ := metrics.Value(telemetry.SubmitsAmbiguous, nil); got != 1 {
		t.Fatalf("submits_ambiguous = %v, want the resend counted once", got)
	}
	if !gone(closed[0]) {
		t.Fatal("source kept, want it deleted after the resend landed")
	}
}

// With the limit off, a pending job keeps the max job age behavior: polled,
// never sent again.
func TestAPendingJobIsOnlyPolledWithTheLimitOff(t *testing.T) {
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	fake := backendtest.NewFake()
	fake.Script(stuckPendingJob(), backendtest.SubmitStep{})
	clock, offset := offsetClock()
	uploader := newUploader(t, spool, fake, service.Options{Now: clock}, map[string]string{config.EnvPendingJobLimit: "0s"})

	_ = uploader.Pass(context.Background())
	offset.Store(int64(2 * time.Hour))
	for range 3 {
		_ = uploader.Pass(context.Background())
	}
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}
	if got := fake.SubmitCalls(); got != 1 {
		t.Fatalf("submits = %d, want the pending job only polled", got)
	}
	if got := batchesIn(t, spool, journal.StateSubmitted); got != 1 {
		t.Fatalf("submitted batches = %d, want the job still polled", got)
	}
	if gone(closed[0]) {
		t.Fatal("the source was deleted although no job confirmed it")
	}
}

// A resend that is itself stuck pending is not sent a third time: past the
// limit it is stranded for an operator.
func TestAResendPendingPastTheLimitIsStranded(t *testing.T) {
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	fake := backendtest.NewFake()
	fake.Script(unconfirmedJob(), stuckPendingJob(), backendtest.SubmitStep{})
	clock, offset := offsetClock()
	metrics := newMetrics(t)
	uploader := newUploader(t, spool, fake, service.Options{Metrics: metrics, Now: clock}, nil)

	passUntil(t, uploader, func() bool { return fake.SubmitCalls() == 2 })
	offset.Store(int64(config.DefaultPendingJobLimit + time.Minute))
	passUntil(t, uploader, func() bool { stranded, _ := metrics.Value(telemetry.JobsStranded, nil); return stranded > 0 })
	for range 3 {
		_ = uploader.Pass(context.Background())
	}
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}
	if got := fake.SubmitCalls(); got != 2 {
		t.Fatalf("submits = %d, want the job and one resend", got)
	}
	if got := batchesIn(t, spool, journal.StateStranded); got != 1 {
		t.Fatalf("stranded batches = %d, want the stuck resend kept for an operator", got)
	}
	if gone(closed[0]) {
		t.Fatal("the source was deleted although no job confirmed it")
	}
}

// A Config built by hand takes zero as the pending job limit turned off, but
// a negative one is a mistake and stops construction.
func TestNewUploaderRefusesANegativePendingJobLimit(t *testing.T) {
	spool, _ := spoolWith(t)
	cfg := loadEnv(t, spoolEnv(t, spool.Dir, nil))
	cfg.PendingJobLimit = -time.Minute
	if _, err := service.NewUploader(cfg, backendtest.NewFake(), service.Options{Faults: fastFaults()}); err == nil {
		t.Fatal("NewUploader() with a negative pending job limit error = nil, want it refused")
	}
}

// A mixed resend batch: two segments sent again after a job that may have
// landed were batched with a new segment, the job failed the same way, and
// all three were stranded, the new one included. Work already sent again
// once now goes alone, so a second such failure strands only that work and
// the new segment is sent in its own job.
func TestWorkSentAgainOnceGoesAloneSoNewSegmentsAreNotStrandedWithIt(t *testing.T) {
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)}, []string{uploadertest.RequestEnd("b", 1)})
	fake := backendtest.NewFake()
	fake.SetCapabilities(backend.Capabilities{
		ConcurrentDestinations: true,
		AcceptedFormats:        []backend.Format{backend.FormatGzipJSONL},
		Exports:                true,
		MaxBatchFiles:          16,
	})
	fake.Script(unconfirmedJob(), unconfirmedJob(), unconfirmedJob(), backendtest.SubmitStep{})
	metrics := newMetrics(t)
	uploader := newUploader(t, spool, fake, service.Options{Metrics: metrics}, nil)

	_ = uploader.Pass(context.Background())
	if got := fake.SubmitCalls(); got != 1 {
		t.Fatalf("submits = %d after the first pass, want a and b in one job", got)
	}
	// The active segment closes: c is new work that was never sent.
	fresh := spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("next-active", 1)).Bytes())
	passUntil(t, uploader, func() bool {
		stranded, _ := metrics.Value(telemetry.JobsStranded, nil)
		return stranded >= 2 && fake.SubmitCalls() >= 4
	})
	for range 3 {
		_ = uploader.Pass(context.Background())
	}
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}

	if got := fake.SubmitCalls(); got != 4 {
		t.Fatalf("submits = %d, want the first job, a and b again alone, and c", got)
	}
	for _, b := range journalBatches(t, spool) {
		if b.State == journal.StateStranded && len(b.Members) != 1 {
			t.Fatalf("stranded batch %s has %d members, want each resent segment stranded alone", b.ID, len(b.Members))
		}
	}
	if got := batchesIn(t, spool, journal.StateStranded); got != 2 {
		t.Fatalf("stranded batches = %d, want a and b", got)
	}
	if gone(closed[0]) || gone(closed[1]) {
		t.Fatal("a resent source was deleted although no job confirmed it")
	}
	states := journalStates(t, spool)
	for name, state := range states {
		if strings.HasSuffix(fresh, name) {
			t.Fatalf("the new active segment %s is in the journal as %s", name, state)
		}
	}
	confirmed := 0
	for _, state := range states {
		if state == journal.StateDone {
			confirmed++
		}
	}
	if confirmed != 1 {
		t.Fatalf("done segments = %d, want c confirmed by its own job; states %v", confirmed, states)
	}
}

// Two segments go to two destinations, each destination in one job shared
// by both. Both jobs fail in a way that may have landed. Each destination's
// work is sent again once: the resend for one destination is not counted
// against the other, so neither job is stranded with its fresh work.
func TestAResendForOneDestinationDoesNotStrandAnother(t *testing.T) {
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)}, []string{uploadertest.RequestEnd("b", 1)})
	dual := newDualBackend(false, "")
	caps := dual.Capabilities()
	caps.MaxBatchFiles = 16
	dual.SetCapabilities(caps)
	dual.Script(unconfirmedJob(), unconfirmedJob())
	metrics := newMetrics(t)
	uploader := newUploader(t, spool, dual, service.Options{Metrics: metrics}, nil)

	_ = uploader.Pass(context.Background())
	if got := dual.SubmitCalls(); got != 2 {
		t.Fatalf("submits = %d after the first pass, want one job per destination with a and b", got)
	}
	passUntil(t, uploader, func() bool {
		stranded, _ := metrics.Value(telemetry.JobsStranded, nil)
		return stranded > 0 || (gone(closed[0]) && gone(closed[1]))
	})
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}

	if got := batchesIn(t, spool, journal.StateStranded); got != 0 {
		t.Fatalf("stranded batches = %d, want none: each destination's job was sent again only once", got)
	}
	if got := dual.SubmitCalls(); got != 6 {
		t.Fatalf("submits = %d, want each destination's shared job, then a and b sent again alone to each", got)
	}
	if got, _ := metrics.Value(telemetry.SubmitsAmbiguous, nil); got != 2 {
		t.Fatalf("submits_ambiguous = %v, want one resend per destination", got)
	}
}

// oldest_job_age names a stuck job directly: the age of the oldest job
// still waiting for an outcome, and apart from it the oldest job kept for
// an operator. Both read zero when there is none.
func TestOldestJobAgeTracksWaitingAndStrandedJobs(t *testing.T) {
	spool, _ := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	fake := backendtest.NewFake()
	fake.Script(stuckPendingJob(), stuckPendingJob(), backendtest.SubmitStep{})
	clock, offset := offsetClock()
	metrics := newMetrics(t)
	uploader := newUploader(t, spool, fake, service.Options{Metrics: metrics, Now: clock}, nil)
	age := func(state string) float64 {
		t.Helper()
		got, ok := metrics.Value(telemetry.OldestJobAge, telemetry.Labels{"status": state})
		if !ok {
			t.Fatalf("oldest_job_age{status=%s} not set", state)
		}
		return got
	}

	_ = uploader.Pass(context.Background())
	if got := age("stranded"); got != 0 {
		t.Fatalf("stranded age = %v with no stranded job, want 0", got)
	}
	offset.Store(int64(10 * time.Minute))
	_ = uploader.Pass(context.Background())
	if got := age("submitted"); got < 9*60 {
		t.Fatalf("submitted age = %v, want the pending job's 10 minutes", got)
	}
	offset.Store(int64(config.DefaultPendingJobLimit + time.Minute))
	_ = uploader.Pass(context.Background())
	// Submit the replacement before aging it: the journal now shares the
	// test clock, so each new job starts with its own fresh submitted time.
	passUntil(t, uploader, func() bool { return fake.SubmitCalls() == 2 })
	offset.Store(int64(2*config.DefaultPendingJobLimit + 3*time.Minute))
	passUntil(t, uploader, func() bool { stranded, _ := metrics.Value(telemetry.JobsStranded, nil); return stranded > 0 })
	if got := age("stranded"); got < float64(config.DefaultPendingJobLimit/time.Second) {
		t.Fatalf("stranded age = %v, want the stranded resend's age past the limit", got)
	}
	if got := age("submitted"); got != 0 {
		t.Fatalf("submitted age = %v with only a stranded job left, want 0", got)
	}
}

// A stranded job whose status reads failed is not a new upload failure on
// every poll: it was counted when it failed.
func TestPollingAStrandedFailedJobDoesNotCountNewFailures(t *testing.T) {
	spool, _ := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	fake := backendtest.NewFake()
	fake.Script(unconfirmedJob(), unconfirmedJob(), unconfirmedJob())
	clock, offset := offsetClock()
	metrics := newMetrics(t)
	// This checks repeated status reads of the same stranded job, without
	// creating replacement jobs after the clock passes their release wait.
	uploader := newUploader(t, spool, fake, service.Options{Metrics: metrics, Now: clock},
		map[string]string{config.EnvStrandedAutoReleases: "0"})

	passUntil(t, uploader, func() bool { stranded, _ := metrics.Value(telemetry.JobsStranded, nil); return stranded > 0 })
	before, _ := metrics.Value(telemetry.Uploads, telemetry.Labels{"status": "failure"})
	for i := range 4 {
		offset.Store(int64(time.Duration(i+1) * 2 * time.Hour))
		_ = uploader.Pass(context.Background())
	}
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}
	if after, _ := metrics.Value(telemetry.Uploads, telemetry.Labels{"status": "failure"}); after != before {
		t.Fatalf("uploads{status=failure} = %v after polling the stranded job, want it to stay %v", after, before)
	}
}

// Only the submitted and confirmed lines carry a job id, even for a backend
// that declares its ids safe to log.
func TestThePendingLimitLineCarriesNoJobID(t *testing.T) {
	spool, _ := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	logs := captureLogs(t)
	fake := backendtest.NewFake()
	fake.Script(stuckPendingJob(), backendtest.SubmitStep{})
	clock, offset := offsetClock()
	uploader := newUploader(t, spool, logSafeFake{fake}, service.Options{Now: clock}, nil)

	_ = uploader.Pass(context.Background())
	offset.Store(int64(config.DefaultPendingJobLimit + time.Minute))
	_ = uploader.Pass(context.Background())
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}
	for _, line := range strings.Split(strings.TrimSpace(logs.String()), "\n") {
		var entry map[string]any
		if err := json.Unmarshal([]byte(line), &entry); err != nil || entry["msg"] != pendingPastLimit {
			continue
		}
		if _, ok := entry["job"]; ok {
			t.Fatalf("pending limit line carries a job id: %s", line)
		}
		return
	}
	t.Fatalf("no pending limit line\n%s", logs.String())
}

// oldest_job_age comes from the journal, so a slow status call never holds
// it back: it is set at the start of each poll round.
func TestOldestJobAgeIsSetBeforeSlowStatusCallsReturn(t *testing.T) {
	spool, _ := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	fake := backendtest.NewFake()
	fake.Script(backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusPending, Delay: 3 * time.Second}}})
	metrics := newMetrics(t)
	uploader := newUploader(t, spool, fake, service.Options{Metrics: metrics}, nil)

	// One pass submits the job and then polls it; the poll is slow.
	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = uploader.Pass(context.Background())
	}()
	deadline := time.Now().Add(2 * time.Second)
	for {
		if _, ok := metrics.Value(telemetry.OldestJobAge, telemetry.Labels{"status": "submitted"}); ok {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("oldest_job_age not set while a status call was still running")
		}
		time.Sleep(10 * time.Millisecond)
	}
	select {
	case <-done:
		t.Fatal("the pass finished first; the test did not catch a slow status call")
	default:
	}
	<-done
}

// oldest_job_age keeps moving while a poll round is held up by slow status
// calls: the spool check refreshes it on its own interval.
func TestOldestJobAgeAdvancesDuringALongPollRound(t *testing.T) {
	spool, _ := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	fake := backendtest.NewFake()
	fake.Script(backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusPending, Delay: 8 * time.Second}}})
	clock, offset := offsetClock()
	metrics := newMetrics(t)
	listener, _ := listen(t)
	uploader := newUploader(t, spool, fake, service.Options{Listener: listener, Metrics: metrics, Now: clock},
		map[string]string{config.EnvSpoolCheckInterval: "1s", config.EnvDrainTimeout: "250ms"})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- uploader.Run(ctx) }()
	t.Cleanup(func() {
		cancel()
		<-done
	})
	age := func() float64 {
		got, _ := metrics.Value(telemetry.OldestJobAge, telemetry.Labels{"status": "submitted"})
		return got
	}
	waitFor(t, "a slow status call to start", func() bool {
		jobs := fake.Jobs()
		return len(jobs) == 1 && jobs[0].StatusCalls > 0
	})
	offset.Store(int64(10 * time.Minute))
	deadline := time.Now().Add(5 * time.Second)
	for age() < 9*60 {
		if time.Now().After(deadline) {
			t.Fatalf("oldest_job_age = %v while the poll round waits on a slow status call, want about 600", age())
		}
		time.Sleep(20 * time.Millisecond)
	}
}
