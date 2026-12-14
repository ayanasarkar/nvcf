// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package service_test

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend/backendtest"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/service"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/telemetry"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/uploadertest"
)

const strandedAgain = "job failed again in a way that may have landed; it is stranded"

func stateDir(spool *uploadertest.Spool) string {
	return filepath.Join(spool.Dir, "request-trace-uploader-state")
}

// releaseRequests lists the release requests still waiting in the state
// directory.
func releaseRequests(t *testing.T, spool *uploadertest.Spool) []string {
	t.Helper()
	files, err := filepath.Glob(filepath.Join(stateDir(spool), "release-requests", "*.json"))
	if err != nil {
		t.Fatal(err)
	}
	return files
}

// strandOne runs an uploader until a batch of one segment is stranded after
// its one resend, and returns the uploader, the fake and the batch id. The
// fake's next job succeeds.
func strandOne(t *testing.T, spool *uploadertest.Spool, metrics *telemetry.Memory) (*service.Uploader, *backendtest.Fake, string) {
	t.Helper()
	logs := captureLogs(t)
	fake := backendtest.NewFake()
	fake.Script(unconfirmedJob(), unconfirmedJob(), backendtest.SubmitStep{})
	uploader := newUploader(t, spool, fake, service.Options{Metrics: metrics}, nil)
	passUntil(t, uploader, func() bool { return len(loggedBatches(t, logs.String(), strandedAgain)) > 0 })
	return uploader, fake, loggedBatches(t, logs.String(), strandedAgain)[0]
}

// An operator releases a stranded batch by id. The running uploader applies
// the request at its next poll: the work is sent once more, counted as a
// possible duplicate, and the request is removed.
func TestAnOperatorReleaseSendsAStrandedBatchOnceMore(t *testing.T) {
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	metrics := newMetrics(t)
	uploader, fake, stranded := strandOne(t, spool, metrics)
	if got := fake.SubmitCalls(); got != 2 {
		t.Fatalf("submits = %d before the release, want the job and its one resend", got)
	}

	if _, err := service.RequestRelease(stateDir(spool), false, []string{stranded}); err != nil {
		t.Fatalf("RequestRelease() error = %v", err)
	}
	passUntil(t, uploader, func() bool { return gone(closed[0]) })
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}

	if got := fake.SubmitCalls(); got != 3 {
		t.Fatalf("submits = %d, want one more send after the release", got)
	}
	if got, _ := metrics.Value(telemetry.SubmitsAmbiguous, nil); got != 2 {
		t.Fatalf("submits_ambiguous = %v, want the automatic resend and the release counted", got)
	}
	if got := batchesIn(t, spool, journal.StateStranded); got != 0 {
		t.Fatalf("stranded batches = %d after the release, want none", got)
	}
	if left := releaseRequests(t, spool); len(left) != 0 {
		t.Fatalf("release requests left = %v, want the applied request removed", left)
	}
}

// A request for every stranded batch releases each of them. A request that
// names a batch that is not stranded changes nothing and is removed.
func TestAReleaseOfAllStrandedBatchesAndOfAnUnknownBatch(t *testing.T) {
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	uploader, fake, _ := strandOne(t, spool, newMetrics(t))

	if _, err := service.RequestRelease(stateDir(spool), false, []string{"20261202T230056Z-0000000000000000"}); err != nil {
		t.Fatalf("RequestRelease() error = %v", err)
	}
	for range 3 {
		_ = uploader.Pass(context.Background())
	}
	if got := fake.SubmitCalls(); got != 2 {
		t.Fatalf("submits = %d after a request for an unknown batch, want nothing sent", got)
	}
	if left := releaseRequests(t, spool); len(left) != 0 {
		t.Fatalf("release requests left = %v, want the request for an unknown batch removed", left)
	}

	if _, err := service.RequestRelease(stateDir(spool), true, nil); err != nil {
		t.Fatalf("RequestRelease(all) error = %v", err)
	}
	passUntil(t, uploader, func() bool { return gone(closed[0]) })
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}
	if got := fake.SubmitCalls(); got != 3 {
		t.Fatalf("submits = %d, want the stranded batch sent once more", got)
	}
}

// A request the uploader cannot read for now, such as after an I/O or
// permission error, is kept and applied once it can be read: only a request
// whose contents are invalid is removed.
func TestAReleaseRequestThatCannotBeReadIsKept(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root reads a file with no permissions")
	}
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	uploader, fake, stranded := strandOne(t, spool, newMetrics(t))
	if _, err := service.RequestRelease(stateDir(spool), false, []string{stranded}); err != nil {
		t.Fatal(err)
	}
	requests := releaseRequests(t, spool)
	if len(requests) != 1 {
		t.Fatalf("release requests = %v, want one", requests)
	}
	if err := os.Chmod(requests[0], 0); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(requests[0], 0o600) })
	for range 3 {
		_ = uploader.Pass(context.Background())
	}
	if left := releaseRequests(t, spool); len(left) != 1 {
		t.Fatalf("release requests left = %v after a read failure, want the request kept", left)
	}
	if got := fake.SubmitCalls(); got != 2 {
		t.Fatalf("submits = %d while the request cannot be read, want nothing sent", got)
	}

	if err := os.Chmod(requests[0], 0o600); err != nil {
		t.Fatal(err)
	}
	passUntil(t, uploader, func() bool { return gone(closed[0]) })
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}
	if got := fake.SubmitCalls(); got != 3 {
		t.Fatalf("submits = %d, want the batch sent once more once the request is read", got)
	}
}

// A request names batches by their whole id, or asks for all of them, never
// both and never neither. A bad request writes nothing.
func TestRequestReleaseRefusesABadRequest(t *testing.T) {
	dir := t.TempDir()
	for name, tt := range map[string]struct {
		all bool
		ids []string
	}{
		"nothing":     {},
		"all and ids": {all: true, ids: []string{"b1"}},
		"bad id":      {ids: []string{"../batches/b1"}},
		"empty id":    {ids: []string{""}},
	} {
		if _, err := service.RequestRelease(dir, tt.all, tt.ids); err == nil {
			t.Errorf("%s: RequestRelease() error = nil, want it refused", name)
		}
	}
	if entries, _ := os.ReadDir(filepath.Join(dir, "release-requests")); len(entries) != 0 {
		t.Fatalf("files written for refused requests: %d", len(entries))
	}
}

// Two requests written at once both wait for the uploader: neither replaces
// the other.
func TestTwoReleaseRequestsAtOnceAreBothKept(t *testing.T) {
	dir := t.TempDir()
	first, err := service.RequestRelease(dir, false, []string{"b1"})
	if err != nil {
		t.Fatal(err)
	}
	second, err := service.RequestRelease(dir, false, []string{"b2"})
	if err != nil {
		t.Fatal(err)
	}
	files, err := filepath.Glob(filepath.Join(dir, "release-requests", "*.json"))
	if err != nil {
		t.Fatal(err)
	}
	if first == second || len(files) != 2 {
		t.Fatalf("requests %q and %q left %d files, want two", first, second, len(files))
	}
}

// A repeated request for a batch already released changes nothing and
// counts nothing.
func TestARepeatedReleaseRequestCountsNothing(t *testing.T) {
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	metrics := newMetrics(t)
	uploader, fake, stranded := strandOne(t, spool, metrics)
	if _, err := service.RequestRelease(stateDir(spool), false, []string{stranded}); err != nil {
		t.Fatal(err)
	}
	passUntil(t, uploader, func() bool { return gone(closed[0]) })
	before, _ := metrics.Value(telemetry.SubmitsAmbiguous, nil)

	if _, err := service.RequestRelease(stateDir(spool), false, []string{stranded}); err != nil {
		t.Fatal(err)
	}
	passUntil(t, uploader, func() bool { return len(releaseRequests(t, spool)) == 0 })
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}
	if after, _ := metrics.Value(telemetry.SubmitsAmbiguous, nil); after != before {
		t.Fatalf("submits_ambiguous = %v after a repeated request, want it to stay %v", after, before)
	}
	if got := fake.SubmitCalls(); got != 3 {
		t.Fatalf("submits = %d, want nothing sent for the repeated request", got)
	}
}
