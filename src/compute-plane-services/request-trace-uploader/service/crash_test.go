// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package service_test

import (
	"cmp"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/config"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/format"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/retry"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/service"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/telemetry"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/uploadertest"
)

const (
	envCrashSpool   = "RTU_TEST_CRASH_SPOOL"
	envCrashLanding = "RTU_TEST_CRASH_LANDING"
)

// dirBackend lands each job in a directory, so jobs outlive the process
// that created them, as they do on a real destination. A job's files land
// before Submit returns, the way an upload commits before its response
// reaches the caller. batchFiles bounds the files per job; zero means 16.
type dirBackend struct {
	root       string
	batchFiles int
}

func (d dirBackend) Submit(_ context.Context, request backend.SubmitRequest) (string, error) {
	var raw [8]byte
	if _, err := rand.Read(raw[:]); err != nil {
		return "", err
	}
	id := hex.EncodeToString(raw[:])
	dir := filepath.Join(d.root, id)
	if err := os.MkdirAll(dir, 0o750); err != nil {
		return "", err
	}
	for i, file := range request.Transports() {
		if err := copyFile(file.Path, filepath.Join(dir, strings.Repeat("f", i+1)+".jsonl.gz")); err != nil {
			return "", err
		}
	}
	return id, os.WriteFile(filepath.Join(dir, "landed"), nil, 0o600)
}

func (d dirBackend) Status(_ context.Context, id string) (backend.Status, error) {
	if _, err := os.Stat(filepath.Join(d.root, id, "landed")); err == nil {
		return backend.StatusSucceeded, nil
	}
	return backend.StatusNotFound, nil
}

func (d dirBackend) Capabilities() backend.Capabilities {
	return backend.Capabilities{
		ConcurrentDestinations: true,
		AcceptedFormats:        []backend.Format{backend.FormatGzipJSONL},
		Exports:                true,
		MaxBatchFiles:          cmp.Or(d.batchFiles, 16),
	}
}

// dryRunDirBackend is dirBackend reporting that it does not export, as a dry
// run does.
type dryRunDirBackend struct{ dirBackend }

func (d dryRunDirBackend) Capabilities() backend.Capabilities {
	caps := d.dirBackend.Capabilities()
	caps.Exports = false
	return caps
}

func copyFile(from, to string) error {
	in, err := os.Open(from)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.Create(to)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		return errors.Join(err, out.Close())
	}
	return out.Close()
}

// landedRequests counts, per request id, how often a record landed.
func landedRequests(t *testing.T, root string) map[string]int {
	t.Helper()
	return committedRequests(t, root, nil)
}

func committedRequests(t *testing.T, root string, skipJobs map[string]bool) map[string]int {
	t.Helper()
	counts := map[string]int{}
	files, err := filepath.Glob(filepath.Join(root, "*", "*.jsonl.gz"))
	if err != nil {
		t.Fatal(err)
	}
	for _, file := range files {
		if skipJobs[filepath.Base(filepath.Dir(file))] {
			continue
		}
		if _, err := os.Stat(filepath.Join(filepath.Dir(file), "landed")); errors.Is(err, os.ErrNotExist) {
			continue
		} else if err != nil {
			t.Fatal(err)
		}
		for _, line := range readGzipLines(t, file) {
			var record struct {
				Request struct {
					RequestID string `json:"request_id"`
				} `json:"request"`
			}
			if err := json.Unmarshal([]byte(line), &record); err != nil {
				t.Fatalf("landed line %q: %v", line, err)
			}
			counts[record.Request.RequestID]++
		}
	}
	return counts
}

func TestLandedRequestsIgnoresUncommittedJobs(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "partial")
	if err := os.Mkdir(dir, 0o750); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "f.jsonl.gz"), []byte("unfinished gzip"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := landedRequests(t, root); len(got) != 0 {
		t.Fatalf("uncommitted records: %v", got)
	}
}

// A crash right after a run that exports reopened a segment a dry run had
// finished loses nothing: the restart prepares and exports it once.
func TestACrashAfterReopeningADryRunSegmentLosesNothing(t *testing.T) {
	if uploadertest.CrashChild() {
		t.Skip("runs only in the parent")
	}
	landing := t.TempDir()
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	dry := newUploader(t, spool, dryRunDirBackend{dirBackend{root: t.TempDir()}}, service.Options{}, nil)
	for range 2 {
		if err := dry.Pass(context.Background()); err != nil {
			t.Fatalf("dry-run Pass() error = %v", err)
		}
	}
	if err := dry.Close(); err != nil {
		t.Fatal(err)
	}
	if state := journalStates(t, spool)[filepath.Base(closed[0])]; state != journal.StateDone || gone(closed[0]) {
		t.Fatalf("after the dry run: state %q, source gone %v; want done and kept", state, gone(closed[0]))
	}

	result := uploadertest.RunCrash(t, "TestCrashChildRunsThePipeline", service.PointReopened,
		envCrashSpool+"="+spool.Dir, envCrashLanding+"="+landing)
	if !result.Killed || result.Point != service.PointReopened {
		t.Fatalf("child was not killed at %s:\n%s", service.PointReopened, result.Output)
	}

	restarted := newUploader(t, spool, dirBackend{root: landing}, service.Options{}, nil)
	for range 2 {
		if err := restarted.Pass(context.Background()); err != nil {
			t.Fatalf("Pass() after restart error = %v", err)
		}
	}
	if err := restarted.Close(); err != nil {
		t.Fatal(err)
	}
	if n := landedRequests(t, landing)["a"]; n != 1 {
		t.Errorf("request a landed %d times, want once", n)
	}
	if !gone(closed[0]) {
		t.Error("source kept after its upload")
	}
	if state := journalStates(t, spool)[filepath.Base(closed[0])]; state != journal.StateDone {
		t.Errorf("journal state = %q, want done", state)
	}
}

// TestCrashChildRunsThePipeline is the child of the crash tests: it runs one
// pass and is killed at the point the parent named.
func TestCrashChildRunsThePipeline(t *testing.T) {
	if !uploadertest.CrashChild() {
		t.Skip("runs only as a crash child")
	}
	spool := &uploadertest.Spool{Dir: os.Getenv(envCrashSpool), Prefix: config.DefaultSegmentPrefix}
	uploader := newUploader(t, spool, dirBackend{root: os.Getenv(envCrashLanding)}, service.Options{Point: uploadertest.CrashPoint}, nil)
	if err := uploader.Pass(context.Background()); err != nil {
		t.Fatalf("Pass() error = %v", err)
	}
}

// TestCrashChildEvictsAboveTheHighWatermark is the child of the eviction
// crash test: the spool reads as 90% full, so its pass evicts the oldest
// closed segment. It is killed at the point the parent named.
func TestCrashChildEvictsAboveTheHighWatermark(t *testing.T) {
	if !uploadertest.CrashChild() {
		t.Skip("runs only as a crash child")
	}
	spool := &uploadertest.Spool{Dir: os.Getenv(envCrashSpool), Prefix: config.DefaultSegmentPrefix}
	volume := &segmentVolume{dir: spool.Dir}
	volume.total.Store(volume.segmentBytes() * 10 / 9)
	uploader := newUploader(t, spool, dirBackend{root: os.Getenv(envCrashLanding)}, service.Options{Point: uploadertest.CrashPoint, Volume: volume}, nil)
	_ = uploader.Pass(context.Background())
}

// transportFiles lists the files in the journal's transport directory.
func transportFiles(t *testing.T, spool *uploadertest.Spool) []string {
	t.Helper()
	entries, err := os.ReadDir(filepath.Join(spool.Dir, "request-trace-uploader-state", "transport"))
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, e := range entries {
		names = append(names, e.Name())
	}
	return names
}

// A crash after an eviction is recorded and before its files are deleted
// leaves nothing behind: the restart removes the segment's transports, and
// the evicted records are never sent.
func TestACrashAfterAnEvictionIsRecordedLeavesNoTransports(t *testing.T) {
	if uploadertest.CrashChild() {
		t.Skip("runs only in the parent")
	}
	landing := t.TempDir()
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	env := []string{envCrashSpool + "=" + spool.Dir, envCrashLanding + "=" + landing}
	// The first child prepares the segment and is killed before it batches it.
	result := uploadertest.RunCrash(t, "TestCrashChildRunsThePipeline", service.PointPrepared, env...)
	if !result.Killed || result.Point != service.PointPrepared {
		t.Fatalf("child was not killed at %s:\n%s", service.PointPrepared, result.Output)
	}
	if len(transportFiles(t, spool)) == 0 {
		t.Fatal("no transport after the segment was prepared")
	}
	// The second finds the spool above the high watermark and is killed
	// after it recorded the eviction.
	result = uploadertest.RunCrash(t, "TestCrashChildEvictsAboveTheHighWatermark", service.PointEvicted, env...)
	if !result.Killed || result.Point != service.PointEvicted {
		t.Fatalf("child was not killed at %s:\n%s", service.PointEvicted, result.Output)
	}

	restarted := newUploader(t, spool, dirBackend{root: landing}, service.Options{Volume: roomyVolume(spool.Dir)}, nil)
	if err := restarted.Pass(context.Background()); err != nil {
		t.Fatalf("Pass() after restart error = %v", err)
	}
	if err := restarted.Close(); err != nil {
		t.Fatal(err)
	}
	if left := transportFiles(t, spool); len(left) != 0 {
		t.Errorf("transports left after the restart: %d", len(left))
	}
	if n := landedRequests(t, landing)["a"]; n != 0 {
		t.Errorf("evicted request a landed %d times", n)
	}
	if state := journalStates(t, spool)[filepath.Base(closed[0])]; state != journal.StateDone {
		t.Errorf("journal state = %q, want done", state)
	}
}

// crashPoint is a named point a crash test stops the child at.
type crashPoint struct {
	name string
	// Single-lane fixtures may replay a commit at the submitted point.
	mayRepeat bool
}

var pipelinePoints = []crashPoint{
	{name: service.PointPrepared},
	{name: service.PointBatchRecorded},
	{name: service.PointSubmitted, mayRepeat: true},
	{name: service.PointReceiptSaved},
	{name: service.PointConfirmed},
	{name: service.PointCleaning},
	{name: service.PointSourceDeleted},
}

func TestACrashAtAnyPointLosesAndDoubleDeletesNothing(t *testing.T) {
	if uploadertest.CrashChild() {
		t.Skip("runs only in the parent")
	}
	crashAtEveryPoint(t, "TestCrashChildRunsThePipeline", pipelinePoints, nil, nil,
		[]string{uploadertest.RequestEnd("a", 1), uploadertest.RequestEnd("b", 2)},
		[]string{uploadertest.RequestEnd("c", 3)},
	)
}

// TestCrashChildRunsThePipelineInParallel is the crash child for an
// uploader that prepares two segments at once and sends jobs of two, so a
// full batch is submitted while later segments are still being prepared.
func TestCrashChildRunsThePipelineInParallel(t *testing.T) {
	if !uploadertest.CrashChild() {
		t.Skip("runs only as a crash child")
	}
	spool := &uploadertest.Spool{Dir: os.Getenv(envCrashSpool), Prefix: config.DefaultSegmentPrefix}
	client := dirBackend{root: os.Getenv(envCrashLanding), batchFiles: 2}
	uploader := newUploader(t, spool, client, service.Options{Point: uploadertest.CrashPoint}, workersEnv("2"))
	if err := uploader.Pass(context.Background()); err != nil {
		t.Fatalf("Pass() error = %v", err)
	}
}

// With two workers a crash can leave several segments mid-prepare, some
// with a finished transport the journal never recorded, or stop a submit
// that ran beside intake. A restart prepares them again from their sources
// and resumes the batch from the journal.
func TestACrashWhilePreparingInParallelLosesAndDoubleDeletesNothing(t *testing.T) {
	if uploadertest.CrashChild() {
		t.Skip("runs only in the parent")
	}
	points := append([]crashPoint{{name: service.PointPreparingAlongside}}, pipelinePoints...)
	crashAtEveryPoint(t, "TestCrashChildRunsThePipelineInParallel", points, workersEnv("2"), nil,
		[]string{uploadertest.RequestEnd("a", 1), uploadertest.RequestEnd("b", 2)},
		[]string{uploadertest.RequestEnd("c", 3)},
		[]string{uploadertest.RequestEnd("d", 4)},
		[]string{uploadertest.RequestEnd("e", 5)},
	)
}

// crashAtEveryPoint kills child at each point, restarts an uploader with env
// on the same spool. Every request must land, every closed source must be
// deleted, and only commits without saved receipts may replay. It also checks
// that the segment the writer still owns was left alone. With lanes, the
// uploader writes to each of them through dualDirBackend, and every request
// must land in each.
func crashAtEveryPoint(t *testing.T, child string, points []crashPoint, env map[string]string, lanes []backend.Destination, segments ...[]string) {
	t.Helper()
	requests := []string{"active"}
	for _, lines := range segments {
		for _, line := range lines {
			requests = append(requests, requestIDOf(t, line))
		}
	}
	for _, point := range points {
		t.Run(point.name, func(t *testing.T) {
			landing := t.TempDir()
			spool, closed := spoolWith(t, segments...)
			childEnv := []string{envCrashSpool + "=" + spool.Dir, envCrashLanding + "=" + landing}
			for key, value := range env {
				childEnv = append(childEnv, key+"="+value)
			}
			result := uploadertest.RunCrash(t, child, point.name, childEnv...)
			if !result.Killed || result.Point != point.name {
				t.Fatalf("child was not killed at %s:\n%s", point.name, result.Output)
			}

			// The writer moved on while the uploader was down: the old
			// active segment is closed now and must be uploaded too.
			oldActive := filepath.Join(spool.Dir, fmt.Sprintf("%s.%06d.jsonl.gz", config.DefaultSegmentPrefix, len(segments)))
			newActive := spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("still-open", 9)).Bytes())

			var client backend.Client = dirBackend{root: landing}
			roots := []string{landing}
			if lanes != nil {
				client = dualDirBackend{dirBackend{root: landing}}
				roots = roots[:0]
				for _, lane := range lanes {
					roots = append(roots, filepath.Join(landing, string(lane)))
				}
			}
			// A sibling may commit without saving its receipt at any crash
			// point. Only those exact jobs can legitimately replay; jobs with
			// durable receipts must never be sent again.
			saved := map[string]bool{}
			for _, b := range journalBatches(t, spool) {
				if b.Receipt != nil {
					saved[b.Receipt.ID] = true
				}
			}
			replayable := map[string]map[string]int{}
			for _, root := range roots {
				for id, count := range committedRequests(t, root, nil) {
					if count > 1 {
						t.Fatalf("request %s landed %d times in %s before restart", id, count, filepath.Base(root))
					}
				}
				replayable[root] = committedRequests(t, root, saved)
			}
			restarted := newUploader(t, spool, client, service.Options{}, env)
			for range 2 {
				if err := restarted.Pass(context.Background()); err != nil {
					t.Fatalf("Pass() after restart error = %v", err)
				}
			}
			if err := restarted.Close(); err != nil {
				t.Fatal(err)
			}

			for _, root := range roots {
				landed := landedRequests(t, root)
				for _, id := range requests {
					switch n := landed[id]; {
					case n == 0:
						t.Errorf("request %s was lost in %s", id, filepath.Base(root))
					case n > 1+replayable[root][id]:
						t.Errorf("request %s landed %d times in %s", id, n, filepath.Base(root))
					}
				}
				if landed["still-open"] != 0 {
					t.Error("the segment the writer still owns was uploaded")
				}
			}
			for _, path := range append(closed, oldActive) {
				if !gone(path) {
					t.Errorf("source %s kept after its upload", filepath.Base(path))
				}
			}
			if gone(newActive) {
				t.Error("the segment the writer still owns was deleted")
			}
			states := journalStates(t, spool)
			for _, path := range append(closed, oldActive) {
				if state := states[filepath.Base(path)]; state != journal.StateDone {
					t.Errorf("journal state of %s = %q, want done", filepath.Base(path), state)
				}
			}
		})
	}
}

// dualDirBackend is dirBackend writing every segment to two destinations,
// each landing in a directory of its own under root.
type dualDirBackend struct{ dirBackend }

var dualLanes = []backend.Destination{"primary", "secondary"}

func (d dualDirBackend) lane(destination backend.Destination) dirBackend {
	return dirBackend{root: filepath.Join(d.root, string(destination)), batchFiles: d.batchFiles}
}

func (d dualDirBackend) Submit(ctx context.Context, request backend.SubmitRequest) (string, error) {
	return d.lane(request.Destination).Submit(ctx, request)
}

func (d dualDirBackend) Status(ctx context.Context, id string) (backend.Status, error) {
	for _, destination := range dualLanes {
		if status, err := d.lane(destination).Status(ctx, id); status != backend.StatusNotFound || err != nil {
			return status, err
		}
	}
	return backend.StatusNotFound, nil
}

func (d dualDirBackend) Capabilities() backend.Capabilities {
	caps := d.dirBackend.Capabilities()
	caps.Destinations = slices.Clone(dualLanes)
	return caps
}

func (dualDirBackend) Format() backend.Format { return dualBackend{}.Format() }

func (dualDirBackend) NewWriter(target format.Target) (format.Writer, error) {
	return dualBackend{}.NewWriter(target)
}

// TestCrashChildRunsTheDualPipeline is the crash child for an uploader
// that writes every segment to two destinations.
func TestCrashChildRunsTheDualPipeline(t *testing.T) {
	if !uploadertest.CrashChild() {
		t.Skip("runs only as a crash child")
	}
	spool := &uploadertest.Spool{Dir: os.Getenv(envCrashSpool), Prefix: config.DefaultSegmentPrefix}
	client := dualDirBackend{dirBackend{root: os.Getenv(envCrashLanding)}}
	uploader := newUploader(t, spool, client, service.Options{Point: uploadertest.CrashPoint}, map[string]string{config.EnvLaneConcurrency: os.Getenv(config.EnvLaneConcurrency)})
	if err := uploader.Pass(context.Background()); err != nil {
		t.Fatalf("Pass() error = %v", err)
	}
}

// A crash at any point while a segment goes to two destinations, such as
// after one destination's job and before the other's, loses nothing: the
// restart resumes from the journal and every request reaches each
// destination; only commits without a saved receipt may replay.
func TestACrashWhileWritingTwoDestinationsLosesAndDoubleDeletesNothing(t *testing.T) {
	if uploadertest.CrashChild() {
		t.Skip("runs only in the parent")
	}
	for _, concurrency := range []string{"1", "2"} {
		t.Run("lanes-"+concurrency, func(t *testing.T) {
			crashAtEveryPoint(t, "TestCrashChildRunsTheDualPipeline", pipelinePoints, map[string]string{config.EnvLaneConcurrency: concurrency}, dualLanes,
				[]string{uploadertest.RequestEnd("a", 1), uploadertest.RequestEnd("b", 2)},
				[]string{uploadertest.RequestEnd("c", 3)},
			)
		})
	}
}

// refusingPrimaryDirBackend is dualDirBackend whose primary destination
// refuses every submit.
type refusingPrimaryDirBackend struct{ dualDirBackend }

func (d refusingPrimaryDirBackend) Submit(ctx context.Context, request backend.SubmitRequest) (string, error) {
	if request.Destination == "primary" {
		return refusingBackend{}.Submit(ctx, request)
	}
	return d.dualDirBackend.Submit(ctx, request)
}

// TestCrashChildGivesUpAHeldDestination is the crash child for giving up a
// held destination: its primary refuses every submit until it is held and
// the secondary has every segment, then the spool reads as full, so the
// next pass gives up the primary of the oldest segment. It is killed at
// the point the parent named.
func TestCrashChildGivesUpAHeldDestination(t *testing.T) {
	if !uploadertest.CrashChild() {
		t.Skip("runs only as a crash child")
	}
	spool := &uploadertest.Spool{Dir: os.Getenv(envCrashSpool), Prefix: config.DefaultSegmentPrefix}
	volume := roomyVolume(spool.Dir)
	// One segment per job, so the refusals are of distinct items and hold
	// the primary.
	client := refusingPrimaryDirBackend{dualDirBackend{dirBackend{root: os.Getenv(envCrashLanding), batchFiles: 1}}}
	faults := fastFaults()
	faults.Transient = retry.Backoff{Base: time.Hour, Max: time.Hour}
	uploader := newUploader(t, spool, client, service.Options{Point: uploadertest.CrashPoint, Volume: volume, Faults: faults}, nil)
	for range 3 {
		_ = uploader.Pass(context.Background())
	}
	volume.total.Store(volume.segmentBytes())
	for range 3 {
		_ = uploader.Pass(context.Background())
	}
	t.Fatal("no segment was given up")
}

// A crash after a held destination's give-up is recorded and before the
// segment's files are deleted loses nothing the other destination has and
// sends nothing twice: the restart finishes the cleanup, and the segment
// never reaches the destination that gave it up.
func TestACrashAfterAGiveUpIsRecordedFinishesTheCleanup(t *testing.T) {
	if uploadertest.CrashChild() {
		t.Skip("runs only in the parent")
	}
	landing := t.TempDir()
	requests := []string{"a", "b", "c", "d"}
	var segments [][]string
	for i, id := range requests {
		segments = append(segments, []string{uploadertest.RequestEnd(id, uint64(i+1))})
	}
	spool, closed := spoolWith(t, segments...)
	result := uploadertest.RunCrash(t, "TestCrashChildGivesUpAHeldDestination", service.PointGivenUp,
		envCrashSpool+"="+spool.Dir, envCrashLanding+"="+landing)
	if !result.Killed || result.Point != service.PointGivenUp {
		t.Fatalf("child was not killed at %s:\n%s", service.PointGivenUp, result.Output)
	}

	restarted := newUploader(t, spool, dualDirBackend{dirBackend{root: landing}}, service.Options{Volume: roomyVolume(spool.Dir)}, nil)
	for range 3 {
		if err := restarted.Pass(context.Background()); err != nil {
			t.Fatalf("Pass() after restart error = %v", err)
		}
	}
	if err := restarted.Close(); err != nil {
		t.Fatal(err)
	}
	// The other segments wait for the retry time their refused submits
	// recorded, so only the given-up ones are finished here.
	secondary := landedRequests(t, filepath.Join(landing, "secondary"))
	primary := landedRequests(t, filepath.Join(landing, "primary"))
	states := journalStates(t, spool)
	givenUp := 0
	for i, id := range requests {
		if n := secondary[id]; n != 1 {
			t.Errorf("request %s landed %d times in secondary, want once", id, n)
		}
		if primary[id] > 1 {
			t.Errorf("request %s landed %d times in primary", id, primary[id])
		}
		if primary[id] != 0 || states[filepath.Base(closed[i])] != journal.StateDone {
			continue
		}
		givenUp++
		if !gone(closed[i]) {
			t.Errorf("source of given-up request %s kept after the restart", id)
		}
	}
	if givenUp == 0 {
		t.Errorf("no segment finished without reaching primary; journal states %v", states)
	}
}

func requestIDOf(t *testing.T, line string) string {
	t.Helper()
	var r struct {
		Request struct {
			RequestID string `json:"request_id"`
		} `json:"request"`
	}
	if err := json.Unmarshal([]byte(line), &r); err != nil || r.Request.RequestID == "" {
		t.Fatalf("no request id in %s", line)
	}
	return r.Request.RequestID
}

func retainFaults() *retry.Config {
	faults := fastFaults()
	faults.AmbiguousWithoutID = retry.AmbiguousRetain
	return faults
}

// TestCrashChildRunsThePipelineRetaining is the crash child for an uploader
// configured to retain ambiguous submits.
func TestCrashChildRunsThePipelineRetaining(t *testing.T) {
	if !uploadertest.CrashChild() {
		t.Skip("runs only as a crash child")
	}
	spool := &uploadertest.Spool{Dir: os.Getenv(envCrashSpool), Prefix: config.DefaultSegmentPrefix}
	uploader := newUploader(t, spool, dirBackend{root: os.Getenv(envCrashLanding)}, service.Options{Point: uploadertest.CrashPoint, Faults: retainFaults()}, nil)
	if err := uploader.Pass(context.Background()); err != nil {
		t.Fatalf("Pass() error = %v", err)
	}
}

func TestACrashAfterSubmitIsNotResubmittedWhenAmbiguousSubmitsAreRetained(t *testing.T) {
	if uploadertest.CrashChild() {
		t.Skip("runs only in the parent")
	}
	landing := t.TempDir()
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	result := uploadertest.RunCrash(t, "TestCrashChildRunsThePipelineRetaining", service.PointSubmitted,
		envCrashSpool+"="+spool.Dir, envCrashLanding+"="+landing)
	if !result.Killed || result.Point != service.PointSubmitted {
		t.Fatalf("child was not killed at %s:\n%s", service.PointSubmitted, result.Output)
	}

	metrics, err := telemetry.NewMemory("fake")
	if err != nil {
		t.Fatal(err)
	}
	restarted := newUploader(t, spool, dirBackend{root: landing}, service.Options{Faults: retainFaults(), Metrics: metrics}, nil)
	for range 3 {
		_ = restarted.Pass(context.Background())
	}
	if err := restarted.Close(); err != nil {
		t.Fatal(err)
	}
	if n := landedRequests(t, landing)["a"]; n != 1 {
		t.Fatalf("request a landed %d times, want the retained batch not submitted again", n)
	}
	if gone(closed[0]) {
		t.Fatal("source deleted, want it kept for an operator")
	}
	if got, _ := metrics.Value(telemetry.SubmitsAmbiguous, nil); got != 1 {
		t.Errorf("submits_ambiguous = %v, want the retained batch counted once", got)
	}
	for _, b := range journalBatches(t, spool) {
		if b.NextRetryAt.Before(time.Now().Add(365 * 24 * time.Hour)) {
			t.Fatalf("retained batch state %s retries at %v, want it parked for an operator", b.State, b.NextRetryAt)
		}
	}
}

// A crash after a release is recorded and before its request is removed
// sends the work once: the restart finds the batch released, leaves it, and
// removes the request.
func TestACrashAfterAReleaseIsRecordedSendsTheWorkOnce(t *testing.T) {
	if uploadertest.CrashChild() {
		t.Skip("runs only in the parent")
	}
	landing := t.TempDir()
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	uploader, _, stranded := strandOne(t, spool, newMetrics(t))
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := service.RequestRelease(stateDir(spool), false, []string{stranded}); err != nil {
		t.Fatalf("RequestRelease() error = %v", err)
	}

	result := uploadertest.RunCrash(t, "TestCrashChildRunsThePipeline", service.PointStrandedReleased,
		envCrashSpool+"="+spool.Dir, envCrashLanding+"="+landing)
	if !result.Killed || result.Point != service.PointStrandedReleased {
		t.Fatalf("child was not killed at %s:\n%s", service.PointStrandedReleased, result.Output)
	}
	if left := releaseRequests(t, spool); len(left) != 1 {
		t.Fatalf("release requests after the crash = %d, want the request kept", len(left))
	}

	restarted := newUploader(t, spool, dirBackend{root: landing}, service.Options{}, nil)
	for range 3 {
		if err := restarted.Pass(context.Background()); err != nil {
			t.Fatalf("Pass() after restart error = %v", err)
		}
	}
	if err := restarted.Close(); err != nil {
		t.Fatal(err)
	}
	if n := landedRequests(t, landing)["a"]; n != 1 {
		t.Errorf("request a landed %d times after the release, want once", n)
	}
	if !gone(closed[0]) {
		t.Error("source kept after its upload")
	}
	if left := releaseRequests(t, spool); len(left) != 0 {
		t.Errorf("release requests left = %d, want the request removed", len(left))
	}
}

// A request for every stranded batch is fixed to the batches stranded when
// it is first applied, before any is released. Applied again after a crash
// or a failed release, it never reaches a batch stranded later, such as a
// replacement of one it released.
func TestARequestForAllStrandedBatchesIsFixedBeforeAnyRelease(t *testing.T) {
	if uploadertest.CrashChild() {
		t.Skip("runs only in the parent")
	}
	landing := t.TempDir()
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	uploader, _, stranded := strandOne(t, spool, newMetrics(t))
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := service.RequestRelease(stateDir(spool), true, nil); err != nil {
		t.Fatalf("RequestRelease(all) error = %v", err)
	}

	result := uploadertest.RunCrash(t, "TestCrashChildRunsThePipeline", service.PointReleaseResolved,
		envCrashSpool+"="+spool.Dir, envCrashLanding+"="+landing)
	if !result.Killed || result.Point != service.PointReleaseResolved {
		t.Fatalf("child was not killed at %s:\n%s", service.PointReleaseResolved, result.Output)
	}
	left := releaseRequests(t, spool)
	if len(left) != 1 {
		t.Fatalf("release requests after the crash = %d, want 1", len(left))
	}
	data, err := os.ReadFile(left[0])
	if err != nil {
		t.Fatal(err)
	}
	var req struct {
		All     bool     `json:"all"`
		Batches []string `json:"batches"`
	}
	if err := json.Unmarshal(data, &req); err != nil {
		t.Fatal(err)
	}
	if req.All || !slices.Equal(req.Batches, []string{stranded}) {
		t.Fatalf("request after the crash = %s, want it fixed to %q", data, stranded)
	}
	if got := batchesIn(t, spool, journal.StateStranded); got != 1 {
		t.Fatalf("stranded batches = %d after the crash, want none released yet", got)
	}

	restarted := newUploader(t, spool, dirBackend{root: landing}, service.Options{}, nil)
	for range 3 {
		if err := restarted.Pass(context.Background()); err != nil {
			t.Fatalf("Pass() after restart error = %v", err)
		}
	}
	if err := restarted.Close(); err != nil {
		t.Fatal(err)
	}
	if n := landedRequests(t, landing)["a"]; n != 1 {
		t.Errorf("request a landed %d times, want once", n)
	}
	if !gone(closed[0]) {
		t.Error("source kept after its upload")
	}
	if left := releaseRequests(t, spool); len(left) != 0 {
		t.Errorf("release requests left = %d, want the request removed", len(left))
	}
}

// A request for all stranded batches is fixed even when none is stranded,
// so a later strand is never released by it.
func TestARequestForAllIsFixedWhenNothingIsStranded(t *testing.T) {
	if uploadertest.CrashChild() {
		t.Skip("runs only in the parent")
	}
	spool, _ := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	if _, err := service.RequestRelease(stateDir(spool), true, nil); err != nil {
		t.Fatalf("RequestRelease(all) error = %v", err)
	}
	result := uploadertest.RunCrash(t, "TestCrashChildRunsThePipeline", service.PointReleaseResolved,
		envCrashSpool+"="+spool.Dir, envCrashLanding+"="+t.TempDir())
	if !result.Killed || result.Point != service.PointReleaseResolved {
		t.Fatalf("child was not killed at %s:\n%s", service.PointReleaseResolved, result.Output)
	}
	left := releaseRequests(t, spool)
	if len(left) != 1 {
		t.Fatalf("release requests after the crash = %d, want 1", len(left))
	}
	data, err := os.ReadFile(left[0])
	if err != nil {
		t.Fatal(err)
	}
	var req map[string]any
	if err := json.Unmarshal(data, &req); err != nil {
		t.Fatal(err)
	}
	if req["all"] == true || len(asAny(req["batches"])) != 0 {
		t.Fatalf("request after the crash = %s, want it fixed to no batches", data)
	}
}

func asAny(v any) []any {
	s, _ := v.([]any)
	return s
}

func TestCrashChildAutomaticallyReleases(t *testing.T) {
	if !uploadertest.CrashChild() {
		t.Skip("runs only as a crash child")
	}
	spool := &uploadertest.Spool{Dir: os.Getenv(envCrashSpool), Prefix: config.DefaultSegmentPrefix}
	uploader := newUploader(t, spool, dirBackend{root: os.Getenv(envCrashLanding)}, service.Options{
		Now: func() time.Time { return time.Now().Add(2 * time.Hour) }, Point: uploadertest.CrashPoint,
	}, nil, func(c *config.Config) { n := 3; c.StrandedAutoReleases = &n; c.StrandedAutoReleaseWait = time.Hour })
	if err := uploader.Poll(context.Background()); err != nil {
		t.Fatal(err)
	}
}

func TestAutoReleaseCrashAfterRecordedRelease(t *testing.T) {
	if uploadertest.CrashChild() {
		t.Skip("runs only in parent")
	}
	landing := t.TempDir()
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	uploader, _, stranded := strandOne(t, spool, newMetrics(t))
	if err := uploader.Close(); err != nil {
		t.Fatal(err)
	}
	result := uploadertest.RunCrash(t, "TestCrashChildAutomaticallyReleases", service.PointAutoReleased,
		envCrashSpool+"="+spool.Dir, envCrashLanding+"="+landing)
	if !result.Killed || result.Point != service.PointAutoReleased {
		t.Fatalf("automatic release crash point not reached:\n%s", result.Output)
	}
	restarted := newUploader(t, spool, dirBackend{root: landing}, service.Options{}, nil)
	for range 3 {
		if err := restarted.Pass(context.Background()); err != nil {
			t.Fatal(err)
		}
	}
	if err := restarted.Close(); err != nil {
		t.Fatal(err)
	}
	if landedRequests(t, landing)["a"] != 1 || !gone(closed[0]) {
		t.Fatal("released work did not land exactly once after restart")
	}
	for _, b := range journalBatches(t, spool) {
		if b.ID == stranded && b.State != journal.StateReleased {
			t.Fatal("released state lost")
		}
	}
}
