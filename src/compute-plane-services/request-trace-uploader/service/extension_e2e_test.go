// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package service_test

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend/backendtest"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/config"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/journalfs"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/segment"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/service"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/telemetry"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/uploadertest"
)

// eventLog records what happened, in order, from several goroutines.
type eventLog struct {
	mu     sync.Mutex
	events []string
}

func (l *eventLog) add(event string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.events = append(l.events, event)
}

func (l *eventLog) all() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return slices.Clone(l.events)
}

func (l *eventLog) count(event string) int {
	n := 0
	for _, e := range l.all() {
		if e == event {
			n++
		}
	}
	return n
}

// spoolTask records its calls and whether two Flush calls ever overlapped.
type spoolTask struct {
	log      *eventLog
	flushing atomic.Int32
	overlap  atomic.Bool
}

func (s *spoolTask) Sweep(context.Context) error {
	s.log.add("sweep")
	return nil
}

func (s *spoolTask) Flush(context.Context) error {
	if s.flushing.Add(1) > 1 {
		s.overlap.Store(true)
	}
	defer s.flushing.Add(-1)
	s.log.add("flush")
	time.Sleep(time.Millisecond)
	return nil
}

func (s *spoolTask) FlushInterval() time.Duration { return 5 * time.Millisecond }

type publishingFinalTask struct {
	spoolTask
	spool *uploadertest.Spool
}

func (s *publishingFinalTask) FinalFlush(ctx context.Context) error {
	if err := s.Flush(ctx); err != nil {
		return err
	}
	s.spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("final-successor", 4)).Bytes())
	return nil
}

func lastIndex(events []string, event string) int {
	for i := len(events) - 1; i >= 0; i-- {
		if events[i] == event {
			return i
		}
	}
	return -1
}

// The extension's listener serves from the start of Run. Its spool task
// sweeps once the spool is held, flushes on its interval without overlap,
// and flushes once more after the listener's requests finish and before the
// final intake. Nothing runs once Run returns.
func TestTheExtensionRunsForTheLifeOfRunInOrder(t *testing.T) {
	spool, _ := spoolWith(t)
	log := &eventLog{}
	task := &publishingFinalTask{spoolTask: spoolTask{log: log}, spool: spool}
	release := make(chan struct{})
	var releaseOnce sync.Once
	releaseHandler := func() { releaseOnce.Do(func() { close(release) }) }
	mux := http.NewServeMux()
	mux.HandleFunc("POST /hook", func(w http.ResponseWriter, r *http.Request) {
		log.add("post-start")
		<-release
		log.add("post-done")
	})
	health, _ := listen(t)
	extra, extraURL := listen(t)
	uploader := newUploader(t, spool, backendtest.NewFake(), service.Options{
		Listener:      health,
		ExtraListener: extra,
		Point: func(name string) {
			if name == service.PointPrepared {
				log.add("prepared")
			}
		},
		Extension: service.Extension{Addr: "127.0.0.1:0", Handler: mux, Spool: task},
	}, map[string]string{
		config.EnvScanInterval:   "1h",
		config.EnvStatusInterval: "1s",
		config.EnvDrainTimeout:   "10s",
	})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	exited := make(chan struct{})
	go func() { defer close(exited); done <- uploader.Run(ctx) }()
	// Stop Run and wait for it even when the test fails before it does.
	t.Cleanup(func() { cancel(); <-exited })
	// Runs first: a handler still blocked when the test fails is released,
	// and stopping Run then waits for it to return.
	t.Cleanup(releaseHandler)
	waitFor(t, "two flushes", func() bool { return log.count("flush") >= 2 })
	posted := make(chan error, 1)
	go func() {
		resp, err := http.Post(extraURL+"/hook", "application/json", strings.NewReader("{}"))
		if err == nil {
			resp.Body.Close()
		}
		posted <- err
	}()
	waitFor(t, "the post to reach the handler", func() bool { return log.count("post-start") == 1 })

	// The drain can take this segment while the handler finishes. The final
	// flush closes another one, which must be prepared after that flush.
	spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd("next-active", 3)).Bytes())
	cancel()
	time.AfterFunc(100*time.Millisecond, releaseHandler)
	if err := <-done; err != nil && !errors.Is(err, context.Canceled) {
		t.Fatalf("Run() error = %v", err)
	}
	if err := <-posted; err != nil {
		t.Fatalf("post in flight at shutdown failed: %v", err)
	}

	events := log.all()
	if events[0] != "sweep" || log.count("sweep") != 1 {
		t.Fatalf("events = %v, want one sweep before anything else", events)
	}
	if task.overlap.Load() {
		t.Fatal("two Flush calls overlapped")
	}
	postDone, final, prepared := lastIndex(events, "post-done"), lastIndex(events, "flush"), lastIndex(events, "prepared")
	if !(postDone < final && final < prepared) {
		t.Fatalf("events = %v, want the post to finish, then the final flush, then the final intake", events)
	}
	flushes := log.count("flush")
	time.Sleep(30 * time.Millisecond)
	if got := log.count("flush"); got != flushes {
		t.Fatalf("%d flushes after Run returned", got-flushes)
	}
}

// A listener that cannot bind is logged and counted, and the uploader runs
// without it.
func TestAnExtraListenerThatCannotBindIsCountedAndTheUploaderRuns(t *testing.T) {
	taken, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = taken.Close() })
	spool, closed := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	metrics := newMetrics(t)
	health, _ := listen(t)
	uploader := newUploader(t, spool, backendtest.NewFake(), service.Options{
		Listener:  health,
		Metrics:   metrics,
		Extension: service.Extension{Addr: taken.Addr().String(), Handler: http.NewServeMux()},
	}, map[string]string{config.EnvScanInterval: "1h", config.EnvStatusInterval: "1s"})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	exited := make(chan struct{})
	go func() { defer close(exited); done <- uploader.Run(ctx) }()
	// Stop Run and wait for it even when the test fails before it does.
	t.Cleanup(func() { cancel(); <-exited })
	waitFor(t, "the segment to export", func() bool { return gone(closed[0]) })
	cancel()
	if err := <-done; err != nil && !errors.Is(err, context.Canceled) {
		t.Fatalf("Run() error = %v", err)
	}
	if got, _ := metrics.Value(telemetry.ExtraListenerFailures, nil); got != 1 {
		t.Fatalf("extra_listener_failures = %v, want 1", got)
	}
}

type zeroIntervalTask struct{ spoolTask }

func (*zeroIntervalTask) FlushInterval() time.Duration { return 0 }

func TestNewUploaderRejectsAnExtensionItCannotRun(t *testing.T) {
	handler := http.NewServeMux()
	cases := []struct {
		name string
		ext  service.Extension
	}{
		{"a handler without an address", service.Extension{Handler: handler}},
		{"an address without a handler", service.Extension{Addr: "127.0.0.1:0"}},
		{"the health address", service.Extension{Addr: config.DefaultHealthAddr, Handler: handler}},
		{"a spool task with no interval", service.Extension{Spool: &zeroIntervalTask{}}},
		{"the segment prefix as a side prefix", service.Extension{SidePrefixes: []string{config.DefaultSegmentPrefix}}},
		{"a side prefix that extends the segment prefix", service.Extension{SidePrefixes: []string{config.DefaultSegmentPrefix + ".side"}}},
		{"a side prefix with a path", service.Extension{SidePrefixes: []string{"a/b"}}},
		{"the same side prefix twice", service.Extension{SidePrefixes: []string{"side", "side"}}},
		{"ungated paths without a handler", service.Extension{UngatedPaths: []string{"/callback"}}},
		{"an ungated path not starting with a slash", service.Extension{Addr: "127.0.0.1:0", Handler: handler, UngatedPaths: []string{"callback"}}},
		{"an empty ungated path", service.Extension{Addr: "127.0.0.1:0", Handler: handler, UngatedPaths: []string{""}}},
		{"the same ungated path twice", service.Extension{Addr: "127.0.0.1:0", Handler: handler, UngatedPaths: []string{"/callback", "/callback"}}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			spool, _ := spoolWith(t)
			cfg := loadEnv(t, spoolEnv(t, spool.Dir, nil))
			if _, err := service.NewUploader(cfg, backendtest.NewFake(), service.Options{Extension: tc.ext}); err == nil {
				t.Fatal("NewUploader() accepted the extension")
			}
		})
	}
}

// blockedPost sends a POST to a handler that never answers on its own and
// reports how it ended. The probe has its own deadline, ended with the
// test, so a server that never closes the connection fails the test
// instead of hanging it; reaching that deadline is reported apart from the
// server closing the connection, which callers may expect.
func blockedPost(t *testing.T, url string) <-chan error {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	t.Cleanup(cancel)
	result := make(chan error, 1)
	go func() {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, strings.NewReader("{}"))
		if err == nil {
			req.Header.Set("Content-Type", "application/json")
			var resp *http.Response
			if resp, err = http.DefaultClient.Do(req); err == nil {
				resp.Body.Close()
			}
		}
		if errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("POST %s reached the probe's own deadline: the server neither answered nor closed it", url)
		}
		result <- err
	}()
	return result
}

// forEachGateMode runs a test of the gated paths' stop as it is, and again
// beside an ungated path, which keeps the listener serving past the gated
// requests' deadline, so they are stopped apart from it.
func forEachGateMode(t *testing.T, run func(t *testing.T, ungated []string)) {
	forEachGateModeNamed(t, "", run)
}

func forEachGateModeNamed(t *testing.T, name string, run func(t *testing.T, ungated []string)) {
	for _, mode := range []struct {
		name    string
		ungated []string
	}{
		{"all paths gated", nil},
		{"beside an ungated path", []string{"/elsewhere"}},
	} {
		t.Run(strings.TrimPrefix(name+"/"+mode.name, "/"), func(t *testing.T) { run(t, mode.ungated) })
	}
}

func stuckHandler(started *atomic.Bool, release <-chan struct{}) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /hook", func(w http.ResponseWriter, r *http.Request) {
		started.Store(true)
		<-release
	})
	return mux
}

// A request still running when the drain runs out is cut off: Run returns
// within the drain and the request does not outlive it.
func TestAnExtensionRequestStuckPastTheDrainIsCutOff(t *testing.T) {
	forEachGateMode(t, func(t *testing.T, ungated []string) {
		spool, _ := spoolWith(t)
		var started atomic.Bool
		release := make(chan struct{})
		t.Cleanup(func() { close(release) })
		health, base := listen(t)
		extra, extraURL := listen(t)
		uploader := newUploader(t, spool, backendtest.NewFake(), service.Options{
			Listener: health, ExtraListener: extra,
			Extension: service.Extension{Addr: "127.0.0.1:0", UngatedPaths: ungated, Handler: stuckHandler(&started, release)},
		}, map[string]string{config.EnvScanInterval: "1h", config.EnvStatusInterval: "1h", config.EnvDrainTimeout: "1s"})
		ctx, cancel := context.WithCancel(context.Background())
		done := make(chan error, 1)
		exited := make(chan struct{})
		go func() { defer close(exited); done <- uploader.Run(ctx) }()
		// Stop Run and wait for it even when the test fails before it does.
		t.Cleanup(func() { cancel(); <-exited })
		waitFor(t, "readiness", func() bool { return statusOf(base+"/readyz") == http.StatusOK })
		posted := blockedPost(t, extraURL+"/hook")
		waitFor(t, "the request to start", started.Load)
		cancel()
		select {
		case <-done:
		case <-time.After(10 * time.Second):
			t.Fatal("Run did not return after the drain timeout")
		}
		select {
		case err := <-posted:
			if err == nil {
				t.Fatal("the stuck request got a response, want its connection closed")
			}
		case <-time.After(3 * time.Second):
			t.Fatal("the stuck request is still open after Run returned")
		}
	})
}

// While another uploader holds the spool, nothing would flush what the
// extension takes, so a request gets a 503 and never reaches the handler,
// and a stop during the lock wait ends Run promptly with nothing taken.
func TestAnExtensionRefusesRequestsWhileAnotherUploaderHoldsTheSpool(t *testing.T) {
	spool, _ := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	holder, err := journalfs.Open(context.Background(), journalfs.Config{
		SpoolDir: spool.Dir,
		StateDir: filepath.Join(spool.Dir, "request-trace-uploader-state"),
		Holder:   "old-uploader",
		LockWait: time.Second,
	}, journalfs.Options{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = holder.Close() })
	var started atomic.Bool
	release := make(chan struct{})
	t.Cleanup(func() { close(release) })
	health, base := listen(t)
	extra, extraURL := listen(t)
	uploader := newUploader(t, spool, backendtest.NewFake(), service.Options{
		Listener: health, ExtraListener: extra,
		Extension: service.Extension{Addr: "127.0.0.1:0", Handler: stuckHandler(&started, release)},
	}, map[string]string{config.EnvDrainTimeout: "1s"})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	exited := make(chan struct{})
	go func() { defer close(exited); done <- uploader.Run(ctx) }()
	// Stop Run and wait for it even when the test fails before it does.
	t.Cleanup(func() { cancel(); <-exited })
	waitFor(t, "liveness", func() bool { return statusOf(base+"/livez") == http.StatusOK })
	resp, err := (&http.Client{Timeout: 5 * time.Second}).Post(extraURL+"/hook", "application/json", strings.NewReader("{}"))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable || started.Load() {
		t.Fatalf("status %d, reached the handler %v; want 503 before the spool is held", resp.StatusCode, started.Load())
	}
	cancel()
	select {
	case err := <-done:
		if err != nil && !errors.Is(err, context.Canceled) {
			t.Fatalf("Run() error = %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Run did not stop during the spool lock wait")
	}
}

// A record the extension queued is written to a side file at shutdown even
// while a backend call holds the pipeline: the final flush does not wait
// for it.
func TestAQueuedRecordIsWrittenWhileABackendCallHoldsTheDrain(t *testing.T) {
	spool, _ := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	task := &queueTask{dir: spool.Dir}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /hook", func(w http.ResponseWriter, r *http.Request) {
		task.add(uploadertest.RequestEnd("queued", 2))
		w.WriteHeader(http.StatusNoContent)
	})
	fake := backendtest.NewFake()
	fake.Script(backendtest.SubmitStep{Delay: time.Hour})
	health, base := listen(t)
	extra, extraURL := listen(t)
	uploader := newUploader(t, spool, fake, service.Options{
		Listener: health, ExtraListener: extra,
		Extension: service.Extension{Addr: "127.0.0.1:0", Handler: mux, Spool: task, SidePrefixes: []string{testSidePrefix}},
	}, map[string]string{config.EnvStatusInterval: "1h", config.EnvDrainTimeout: "2s"})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	exited := make(chan struct{})
	go func() { defer close(exited); done <- uploader.Run(ctx) }()
	// Stop Run and wait for it even when the test fails before it does.
	t.Cleanup(func() { cancel(); <-exited })
	waitFor(t, "readiness", func() bool { return statusOf(base+"/readyz") == http.StatusOK })
	waitFor(t, "the submit to hang", func() bool { return fake.SubmitCalls() == 1 })
	// The flush loop's first flush has run, so only the final flush can
	// write what the request queues.
	waitFor(t, "the first flush", func() bool { return task.flushes.Load() == 1 })
	resp, err := http.Post(extraURL+"/hook", "application/json", strings.NewReader("{}"))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusNoContent {
		t.Fatalf("status %d, want 204 while running", resp.StatusCode)
	}
	cancel()
	if err := <-done; err != nil && !errors.Is(err, context.Canceled) {
		t.Fatalf("Run() error = %v", err)
	}
	if n := task.skipped.Load(); n > 0 {
		t.Errorf("the final flush ran %d times on an ended context", n)
	}
	sides, _ := filepath.Glob(filepath.Join(spool.Dir, testSidePrefix+".*"))
	if len(sides) == 0 {
		t.Fatal("no side file holds the queued record after Run returned")
	}
}

// Health binds first, so an extension address that overlaps it, such as
// the wildcard on the same port, fails as an extension listener does and
// never keeps health from serving.
func TestAnExtensionOverlappingHealthNeverKeepsHealthFromServing(t *testing.T) {
	port := freeAddr(t)
	_, portOnly, _ := net.SplitHostPort(port)
	spool, _ := spoolWith(t)
	uploader := newUploader(t, spool, backendtest.NewFake(), service.Options{
		Extension: service.Extension{Addr: ":" + portOnly, Handler: http.NewServeMux()},
	}, map[string]string{config.EnvHealthAddr: port, config.EnvScanInterval: "1h", config.EnvStatusInterval: "1h"})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	exited := make(chan struct{})
	go func() { defer close(exited); done <- uploader.Run(ctx) }()
	// Stop Run and wait for it even when the test fails before it does.
	t.Cleanup(func() { cancel(); <-exited })
	waitFor(t, "health", func() bool { return statusOf("http://"+port+"/livez") == http.StatusOK })
	cancel()
	if err := <-done; err != nil && !errors.Is(err, context.Canceled) {
		t.Fatalf("Run() error = %v", err)
	}
}

func freeAddr(t *testing.T) string {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := listener.Addr().String()
	_ = listener.Close()
	return addr
}

// statusAfterHalfClose sends a GET, closes the client's sending side, and
// returns the status the server still sends back.
func statusAfterHalfClose(t *testing.T, baseURL, path string) int {
	t.Helper()
	conn, err := net.Dial("tcp", strings.TrimPrefix(baseURL, "http://"))
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	if _, err := fmt.Fprintf(conn, "GET %s HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n", path); err != nil {
		t.Fatal(err)
	}
	if err := conn.(*net.TCPConn).CloseWrite(); err != nil {
		t.Fatal(err)
	}
	_ = conn.SetReadDeadline(time.Now().Add(10 * time.Second))
	resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
	if err != nil {
		t.Fatalf("read the response after a half-close: %v", err)
	}
	resp.Body.Close()
	return resp.StatusCode
}

// A handler cut off at the drain timeout gets a short grace to return once
// its request's context ends, so what it adds lands before the final flush.
func TestACutOffHandlerFinishesBeforeTheFinalFlush(t *testing.T) {
	forEachGateMode(t, func(t *testing.T, ungated []string) {
		spool, _ := spoolWith(t)
		log := &eventLog{}
		task := &spoolTask{log: log}
		mux := http.NewServeMux()
		mux.HandleFunc("POST /hook", func(w http.ResponseWriter, r *http.Request) {
			log.add("post-start")
			<-r.Context().Done()
			time.Sleep(300 * time.Millisecond)
			log.add("handler-done")
		})
		metrics := newMetrics(t)
		health, base := listen(t)
		extra, extraURL := listen(t)
		uploader := newUploader(t, spool, backendtest.NewFake(), service.Options{
			Metrics: metrics, Listener: health, ExtraListener: extra,
			Extension: service.Extension{Addr: "127.0.0.1:0", UngatedPaths: ungated, Handler: mux, Spool: task},
		}, map[string]string{config.EnvScanInterval: "1h", config.EnvStatusInterval: "1h", config.EnvDrainTimeout: "4s"})
		ctx, cancel := context.WithCancel(context.Background())
		done := make(chan error, 1)
		exited := make(chan struct{})
		go func() { defer close(exited); done <- uploader.Run(ctx) }()
		// Stop Run and wait for it even when the test fails before it does.
		t.Cleanup(func() { cancel(); <-exited })
		waitFor(t, "readiness", func() bool { return statusOf(base+"/readyz") == http.StatusOK })
		posted := blockedPost(t, extraURL+"/hook")
		waitFor(t, "the request to start", func() bool { return log.count("post-start") == 1 })
		cancel()
		if err := <-done; err != nil && !errors.Is(err, context.Canceled) {
			t.Fatalf("Run() error = %v", err)
		}
		// Its connection was closed at the cutoff, so the implicit 200 of a
		// handler that wrote nothing never reaches the client.
		if err := <-posted; err == nil {
			t.Error("the cut-off request got a response, want its connection closed")
		}
		events := log.all()
		if handler, final := lastIndex(events, "handler-done"), lastIndex(events, "flush"); handler < 0 || handler > final {
			t.Fatalf("events = %v, want the cut-off handler to finish before the final flush", events)
		}
		// Its connection was closed before it wrote anything: no response.
		waitFor(t, "the cut-off request to be counted", func() bool {
			got, _ := metrics.Value(telemetry.ExtraListenerRequests, telemetry.Labels{"status": "error"})
			return got == 1
		})
	})
}

// Each request on the extension's listener is counted and timed by status
// class, so a failing handler shows in the uploader's metrics.
func TestExtensionRequestsAreCountedAndTimedByStatus(t *testing.T) {
	spool, _ := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	metrics, err := telemetry.NewMemory("fake")
	if err != nil {
		t.Fatal(err)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /ok", func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusNoContent) })
	mux.HandleFunc("GET /fail", func(w http.ResponseWriter, r *http.Request) { http.Error(w, "no", http.StatusInternalServerError) })
	mux.HandleFunc("GET /plain", func(w http.ResponseWriter, r *http.Request) { _, _ = w.Write([]byte("ok")) })
	// A flush commits an implicit 200; the later 500 is never sent.
	mux.HandleFunc("GET /flushed", func(w http.ResponseWriter, r *http.Request) {
		_ = http.NewResponseController(w).Flush()
		w.WriteHeader(http.StatusInternalServerError)
	})
	mux.HandleFunc("GET /flusher", func(w http.ResponseWriter, r *http.Request) {
		if _, ok := w.(http.Flusher); !ok {
			http.Error(w, "no flusher", http.StatusInternalServerError)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	// An aborted handler sends no response.
	mux.HandleFunc("GET /abort", func(w http.ResponseWriter, r *http.Request) { panic(http.ErrAbortHandler) })
	// A hijacked connection is the handler's; its response is not seen.
	mux.HandleFunc("GET /hijacked", func(w http.ResponseWriter, r *http.Request) {
		conn, buf, err := http.NewResponseController(w).Hijack()
		if err != nil {
			http.Error(w, "no hijack", http.StatusInternalServerError)
			return
		}
		defer conn.Close()
		_, _ = buf.WriteString("HTTP/1.1 204 No Content\r\n\r\n")
		_ = buf.Flush()
	})
	// A client that stops sending ends the request's context, but the
	// server still sends the implicit 200.
	mux.HandleFunc("GET /waits", func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-r.Context().Done():
		case <-time.After(5 * time.Second):
		}
	})
	health, base := listen(t)
	extra, extraURL := listen(t)
	uploader := newUploader(t, spool, backendtest.NewFake(), service.Options{
		Metrics:       metrics,
		Listener:      health,
		ExtraListener: extra,
		Extension:     service.Extension{Addr: "127.0.0.1:0", Handler: mux},
	}, map[string]string{config.EnvScanInterval: "1h", config.EnvStatusInterval: "1h"})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	exited := make(chan struct{})
	go func() { defer close(exited); done <- uploader.Run(ctx) }()
	// Stop Run and wait for it even when the test fails before it does.
	t.Cleanup(func() { cancel(); <-exited })
	waitFor(t, "readiness", func() bool { return statusOf(base+"/readyz") == http.StatusOK })
	// One connection per request, so the client never retries one the
	// handler aborted. Each status the client gets is checked, so a class
	// counted for a status the server never sent fails here.
	client := &http.Client{Transport: &http.Transport{DisableKeepAlives: true}, Timeout: 10 * time.Second}
	for _, tc := range []struct {
		path string
		want int
	}{
		{"/ok", http.StatusNoContent},
		{"/fail", http.StatusInternalServerError},
		{"/plain", http.StatusOK},
		{"/flushed", http.StatusOK},
		{"/flusher", http.StatusNoContent},
		{"/hijacked", http.StatusNoContent},
	} {
		resp, err := client.Get(extraURL + tc.path)
		if err != nil {
			t.Errorf("GET %s: %v", tc.path, err)
			continue
		}
		resp.Body.Close()
		if resp.StatusCode != tc.want {
			t.Errorf("GET %s status = %d, want %d", tc.path, resp.StatusCode, tc.want)
		}
	}
	// An aborted handler sends no response at all.
	if resp, err := client.Get(extraURL + "/abort"); err == nil {
		resp.Body.Close()
		t.Errorf("GET /abort got status %d, want the connection closed with no response", resp.StatusCode)
	}
	if got := statusAfterHalfClose(t, extraURL, "/waits"); got != http.StatusOK {
		t.Errorf("half-closed request got status %d, want 200", got)
	}
	for status, want := range map[string]float64{"1xx": 0, "2xx": 5, "5xx": 1, "error": 1} {
		labels := telemetry.Labels{"status": status}
		if got, _ := metrics.Value(telemetry.ExtraListenerRequests, labels); got != want {
			t.Errorf("extra_listener_requests{status=%s} = %v, want %v", status, got, want)
		}
		if count, _, _ := metrics.Histogram(telemetry.ExtraListenerRequestDuration, labels); float64(count) != want {
			t.Errorf("extra_listener_request.duration{status=%s} count = %d, want %v", status, count, want)
		}
	}
	cancel()
	if err := <-done; err != nil && !errors.Is(err, context.Canceled) {
		t.Fatalf("Run() error = %v", err)
	}
}

// An uploader whose journal cannot be read never takes an extension
// request, since nothing it took would be flushed: a request sent while
// startup still waits gets a 503 without reaching the handler, and so does
// one after startup failed. A stop then ends Run promptly.
func TestAnExtensionRefusesRequestsWhileTheUploaderCannotStart(t *testing.T) {
	logs := captureLiveLogs(t)
	spool, _ := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	state := filepath.Join(spool.Dir, "request-trace-uploader-state")
	// Another holder keeps startup waiting before it reads the journal, so
	// the first request is sent before startup fails. The journal is made
	// unreadable once that holder has read it.
	holder, err := journalfs.Open(context.Background(), journalfs.Config{
		SpoolDir: spool.Dir, StateDir: state, Holder: "old-uploader", LockWait: time.Second,
	}, journalfs.Options{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = holder.Close() })
	if err := os.WriteFile(filepath.Join(state, "segments", "no-segment-name.json"), []byte("{"), 0o600); err != nil {
		t.Fatal(err)
	}
	var started atomic.Bool
	release := make(chan struct{})
	t.Cleanup(func() { close(release) })
	health, base := listen(t)
	extra, extraURL := listen(t)
	uploader := newUploader(t, spool, backendtest.NewFake(), service.Options{
		Listener: health, ExtraListener: extra,
		Holder:    "new-uploader",
		Extension: service.Extension{Addr: "127.0.0.1:0", Handler: stuckHandler(&started, release)},
	}, map[string]string{config.EnvScanInterval: "1h", config.EnvStatusInterval: "1h", config.EnvDrainTimeout: "1s"})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	exited := make(chan struct{})
	go func() { defer close(exited); done <- uploader.Run(ctx) }()
	// Stop Run and wait for it even when the test fails before it does.
	t.Cleanup(func() { cancel(); <-exited })
	waitFor(t, "liveness", func() bool { return statusOf(base+"/livez") == http.StatusOK })
	post := func(when string) {
		t.Helper()
		resp, err := (&http.Client{Timeout: 5 * time.Second}).Post(extraURL+"/hook", "application/json", strings.NewReader("{}"))
		if err != nil {
			t.Fatalf("%s: %v", when, err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusServiceUnavailable || started.Load() {
			t.Fatalf("%s: status %d, reached the handler %v; want 503", when, resp.StatusCode, started.Load())
		}
	}
	post("while startup waits")
	if err := holder.Close(); err != nil {
		t.Fatal(err)
	}
	// The uploader logs why it is not ready as it stops startup on the
	// unreadable journal, so the admission step never runs after that.
	waitFor(t, "startup to fail on the journal", func() bool {
		return strings.Contains(logs.String(), `"reason":"`+journal.NotReadyUnreadableState+`"`)
	})
	post("after startup failed")
	cancel()
	select {
	case err := <-done:
		if err != nil && !errors.Is(err, context.Canceled) {
			t.Fatalf("Run() error = %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Run did not stop promptly")
	}
}

// queueTask is a spool task that writes the records its handler queued as
// a side file, and writes nothing once its context has ended, as a task
// that honours cancellation does.
type queueTask struct {
	dir     string
	mu      sync.Mutex
	pending []string
	flushes atomic.Int32
	skipped atomic.Int32
}

func (q *queueTask) add(line string) {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.pending = append(q.pending, line)
}

func (q *queueTask) Sweep(context.Context) error { return nil }

func (q *queueTask) Flush(ctx context.Context) error {
	q.mu.Lock()
	defer q.mu.Unlock()
	defer q.flushes.Add(1)
	if len(q.pending) == 0 {
		return nil
	}
	if err := ctx.Err(); err != nil {
		q.skipped.Add(1)
		return err
	}
	w, err := segment.NewSideWriter(q.dir, testSidePrefix)
	if err != nil {
		return err
	}
	raw := make([][]byte, 0, len(q.pending))
	for _, line := range q.pending {
		raw = append(raw, []byte(line))
	}
	if _, err := w.Write(raw); err != nil {
		return err
	}
	q.pending = nil
	return nil
}

func (q *queueTask) FlushInterval() time.Duration { return time.Hour }

type delayedFinalTask struct{ queueTask }

func (q *delayedFinalTask) FinalFlush(ctx context.Context) error {
	timer := time.NewTimer(500 * time.Millisecond)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return q.Flush(ctx)
	}
}

func TestDrainRetriesARecordPublishedByTheLateFinalFlush(t *testing.T) {
	spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
	task := &delayedFinalTask{queueTask: queueTask{dir: spool.Dir}}
	fake := backendtest.NewFake()
	fake.Script(backendtest.SubmitStep{Outcome: backendtest.Refuse})
	listener, _ := listen(t)
	uploader := newUploader(t, spool, fake, service.Options{
		Listener:  listener,
		Extension: service.Extension{Spool: task, SidePrefixes: []string{testSidePrefix}},
	}, map[string]string{
		config.EnvScanInterval: "1h", config.EnvStatusInterval: "1s",
		config.EnvDrainTimeout: "1500ms", config.EnvDrainQuiet: "1250ms",
	}, func(cfg *config.Config) { cfg.StatusInterval = 100 * time.Millisecond })
	cancel, done := startRun(t, uploader)
	waitFor(t, "the initial flush", func() bool { return task.flushes.Load() > 0 })
	task.add(uploadertest.RequestEnd("late-final-flush", 1))
	cancel()
	waitRun(t, done, 5*time.Second)
	if fake.SubmitCalls() != 2 || len(fake.Jobs()) != 1 || fake.Jobs()[0].StatusCalls == 0 {
		t.Fatalf("late record: submits = %d, jobs = %v; want rejection, retry and confirmation", fake.SubmitCalls(), fake.Jobs())
	}
	paths, err := filepath.Glob(filepath.Join(spool.Dir, testSidePrefix+".*.jsonl.gz"))
	if err != nil || len(paths) != 0 {
		t.Fatalf("late side files remain: %v, error = %v", paths, err)
	}
}

// A handler still running at shutdown leaves time for the final flush and
// the drain: what it queued once cut off is written and submitted.
func TestARecordQueuedByACutOffHandlerIsFlushedAndSubmitted(t *testing.T) {
	spool, _ := spoolWith(t)
	task := &queueTask{dir: spool.Dir}
	started := make(chan struct{})
	mux := http.NewServeMux()
	mux.HandleFunc("POST /hook", func(w http.ResponseWriter, r *http.Request) {
		close(started)
		<-r.Context().Done()
		task.add(uploadertest.RequestEnd("late", 1))
	})
	fake := backendtest.NewFake()
	fake.SetCapabilities(backend.Capabilities{
		ConcurrentDestinations: true,
		AcceptedFormats:        []backend.Format{backend.FormatGzipJSONL},
		Exports:                true,
		MaxBatchFiles:          16,
	})
	exporter := newCapture(t, fake)
	health, base := listen(t)
	extra, extraURL := listen(t)
	uploader := newUploader(t, spool, exporter, service.Options{
		Listener: health, ExtraListener: extra,
		Extension: service.Extension{Addr: "127.0.0.1:0", Handler: mux, Spool: task, SidePrefixes: []string{testSidePrefix}},
	}, map[string]string{config.EnvScanInterval: "1h", config.EnvStatusInterval: "1s", config.EnvDrainTimeout: "4s"})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	exited := make(chan struct{})
	go func() { defer close(exited); done <- uploader.Run(ctx) }()
	// Stop Run and wait for it even when the test fails before it does.
	t.Cleanup(func() { cancel(); <-exited })
	waitFor(t, "readiness", func() bool { return statusOf(base+"/readyz") == http.StatusOK })
	posted := blockedPost(t, extraURL+"/hook")
	select {
	case <-started:
	case <-time.After(10 * time.Second):
		t.Fatal("the request did not start")
	}
	cancel()
	if err := <-done; err != nil && !errors.Is(err, context.Canceled) {
		t.Fatalf("Run() error = %v", err)
	}
	<-posted
	if n := task.skipped.Load(); n > 0 {
		t.Errorf("the final flush ran %d times on an ended context", n)
	}
	if !slices.ContainsFunc(exporter.exported(), func(line string) bool { return strings.Contains(line, `"late"`) }) {
		t.Errorf("exported %v, want the record the cut-off handler queued", exporter.exported())
	}
}

// The final flush keeps its part of a short drain even when a cut-off
// handler overstays its grace: what it queued in time is submitted.
func TestAFinalFlushKeepsItsTimeWhenAHandlerOverstays(t *testing.T) {
	spool, _ := spoolWith(t)
	task := &queueTask{dir: spool.Dir}
	started := make(chan struct{})
	mux := http.NewServeMux()
	mux.HandleFunc("POST /hook", func(w http.ResponseWriter, r *http.Request) {
		close(started)
		<-r.Context().Done()
		task.add(uploadertest.RequestEnd("early", 1))
		time.Sleep(1500 * time.Millisecond)
		task.add(uploadertest.RequestEnd("overstayed", 2))
	})
	fake := backendtest.NewFake()
	fake.SetCapabilities(backend.Capabilities{
		ConcurrentDestinations: true,
		AcceptedFormats:        []backend.Format{backend.FormatGzipJSONL},
		Exports:                true,
		MaxBatchFiles:          16,
	})
	exporter := newCapture(t, fake)
	health, base := listen(t)
	extra, extraURL := listen(t)
	uploader := newUploader(t, spool, exporter, service.Options{
		Listener: health, ExtraListener: extra,
		Extension: service.Extension{Addr: "127.0.0.1:0", Handler: mux, Spool: task, SidePrefixes: []string{testSidePrefix}},
	}, map[string]string{config.EnvScanInterval: "1h", config.EnvStatusInterval: "1h", config.EnvDrainTimeout: "2s"})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	exited := make(chan struct{})
	go func() { defer close(exited); done <- uploader.Run(ctx) }()
	// Stop Run and wait for it even when the test fails before it does.
	t.Cleanup(func() { cancel(); <-exited })
	waitFor(t, "readiness", func() bool { return statusOf(base+"/readyz") == http.StatusOK })
	posted := blockedPost(t, extraURL+"/hook")
	select {
	case <-started:
	case <-time.After(10 * time.Second):
		t.Fatal("the request did not start")
	}
	cancel()
	if err := <-done; err != nil && !errors.Is(err, context.Canceled) {
		t.Fatalf("Run() error = %v", err)
	}
	<-posted
	if n := task.skipped.Load(); n > 0 {
		t.Errorf("the final flush ran %d times on an ended context", n)
	}
	if !slices.ContainsFunc(exporter.exported(), func(line string) bool { return strings.Contains(line, `"early"`) }) {
		t.Errorf("exported %v, want the record queued within the grace", exporter.exported())
	}
}

// selfPointer is a pointer type whose element is itself.
type selfPointer *selfPointer

// A handler that panics is logged as one bounded line naming the panic's
// type, or only its kind for a type with no name, which can be built at
// run time; neither that line nor the HTTP server's own log carries the
// panic value or a stack trace, which could hold request data.
func TestAPanickingExtensionHandlerLogsNoPanicValue(t *testing.T) {
	logs := captureLogs(t)
	spool, _ := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	const marker = "private-request-marker"
	mux := http.NewServeMux()
	mux.HandleFunc("POST /panic", func(w http.ResponseWriter, r *http.Request) {
		panic(fmt.Errorf("%s", marker))
	})
	// A pointer type that points to itself has no end to walk.
	mux.HandleFunc("POST /loop", func(w http.ResponseWriter, r *http.Request) {
		panic(selfPointer(nil))
	})
	// A type built at run time spells its struct tags in its name.
	mux.HandleFunc("POST /built", func(w http.ResponseWriter, r *http.Request) {
		built := reflect.StructOf([]reflect.StructField{{Name: "X", Type: reflect.TypeOf(""), Tag: reflect.StructTag(`json:"` + marker + `"`)}})
		panic(reflect.New(built).Elem().Interface())
	})
	health, base := listen(t)
	extra, extraURL := listen(t)
	uploader := newUploader(t, spool, backendtest.NewFake(), service.Options{
		Listener: health, ExtraListener: extra,
		Extension: service.Extension{Addr: "127.0.0.1:0", Handler: mux},
	}, map[string]string{config.EnvScanInterval: "1h", config.EnvStatusInterval: "1h"})
	ctx, cancel := context.WithCancel(context.Background())
	exited := make(chan struct{})
	go func() { defer close(exited); _ = uploader.Run(ctx) }()
	// Stop Run and wait for it even when the test fails before it does.
	t.Cleanup(func() { cancel(); <-exited })
	waitFor(t, "readiness", func() bool { return statusOf(base+"/readyz") == http.StatusOK })
	client := &http.Client{Timeout: 5 * time.Second, Transport: &http.Transport{DisableKeepAlives: true}}
	for _, path := range []string{"/panic", "/built", "/loop"} {
		if resp, err := client.Post(extraURL+path, "application/json", strings.NewReader("{}")); err == nil {
			resp.Body.Close()
			t.Fatalf("%s: a panicking handler got status %d, want its connection closed", path, resp.StatusCode)
		}
	}
	cancel()
	<-exited
	out := logs.String()
	if strings.Contains(out, marker) {
		t.Errorf("logs carry the panic value:\n%s", out)
	}
	if strings.Contains(out, "goroutine ") {
		t.Errorf("logs carry a stack trace:\n%s", out)
	}
	if !strings.Contains(out, `"panic_type":"*errors.errorString"`) || !strings.Contains(out, `"panic_type":"struct"`) ||
		!strings.Contains(out, `"panic_type":"service_test.selfPointer"`) {
		t.Errorf("no bounded panic line naming the panic's type:\n%s", out)
	}
}

// snapshotTask takes its pending records at the start of a flush and
// writes them as a side file. Its first flush with records then waits for
// its context to end, as one stuck on slow I/O does, and puts them back.
type snapshotTask struct {
	dir         string
	mu          sync.Mutex
	pending     []string
	blocked     atomic.Bool
	snapshotted chan struct{}
}

func (q *snapshotTask) add(line string) {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.pending = append(q.pending, line)
}

func (q *snapshotTask) putBack(batch []string) {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.pending = append(batch, q.pending...)
}

func (q *snapshotTask) Sweep(context.Context) error { return nil }

func (q *snapshotTask) Flush(ctx context.Context) error {
	q.mu.Lock()
	batch := q.pending
	q.pending = nil
	q.mu.Unlock()
	if len(batch) == 0 {
		return nil
	}
	if q.blocked.CompareAndSwap(false, true) {
		close(q.snapshotted)
		<-ctx.Done()
		q.putBack(batch)
		return ctx.Err()
	}
	if err := ctx.Err(); err != nil {
		q.putBack(batch)
		return err
	}
	w, err := segment.NewSideWriter(q.dir, testSidePrefix)
	if err != nil {
		return err
	}
	raw := make([][]byte, 0, len(batch))
	for _, line := range batch {
		raw = append(raw, []byte(line))
	}
	_, err = w.Write(raw)
	return err
}

func (q *snapshotTask) FlushInterval() time.Duration { return 20 * time.Millisecond }

// A periodic flush stuck on slow I/O is cut off once the listener has
// stopped, so the final flush keeps its time: a record acknowledged after
// that flush took its batch still reaches a side file and is exported in
// the drain, and so is the batch it put back.
func TestAStuckPeriodicFlushLeavesTheFinalFlushItsTime(t *testing.T) {
	spool, _ := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	task := &snapshotTask{dir: spool.Dir, snapshotted: make(chan struct{})}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /hook/{id}", func(w http.ResponseWriter, r *http.Request) {
		task.add(uploadertest.RequestEnd(r.PathValue("id"), 2))
		w.WriteHeader(http.StatusNoContent)
	})
	fake := backendtest.NewFake()
	fake.SetCapabilities(backend.Capabilities{
		ConcurrentDestinations: true,
		AcceptedFormats:        []backend.Format{backend.FormatGzipJSONL},
		Exports:                true,
		MaxBatchFiles:          16,
	})
	exporter := newCapture(t, fake)
	health, base := listen(t)
	extra, extraURL := listen(t)
	uploader := newUploader(t, spool, exporter, service.Options{
		Listener: health, ExtraListener: extra,
		Extension: service.Extension{Addr: "127.0.0.1:0", Handler: mux, Spool: task, SidePrefixes: []string{testSidePrefix}},
	}, map[string]string{config.EnvScanInterval: "1h", config.EnvStatusInterval: "1h", config.EnvDrainTimeout: "4s"})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	exited := make(chan struct{})
	go func() { defer close(exited); done <- uploader.Run(ctx) }()
	// Stop Run and wait for it even when the test fails before it does.
	t.Cleanup(func() { cancel(); <-exited })
	waitFor(t, "readiness", func() bool { return statusOf(base+"/readyz") == http.StatusOK })
	post := func(id string) {
		t.Helper()
		resp, err := http.Post(extraURL+"/hook/"+id, "application/json", strings.NewReader("{}"))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		if resp.StatusCode != http.StatusNoContent {
			t.Fatalf("%s: status %d, want 204", id, resp.StatusCode)
		}
	}
	post("first-record")
	select {
	case <-task.snapshotted:
	case <-time.After(5 * time.Second):
		t.Fatal("no periodic flush took the first record")
	}
	post("second-record")
	cancel()
	if err := <-done; err != nil && !errors.Is(err, context.Canceled) {
		t.Fatalf("Run() error = %v", err)
	}
	for _, id := range []string{"first-record", "second-record"} {
		if !slices.ContainsFunc(exporter.exported(), func(line string) bool { return strings.Contains(line, `"`+id+`"`) }) {
			t.Errorf("%s was not exported in the drain", id)
		}
	}
}

// The server's shutdown does not wait for a handler that took its
// connection over, so the listener waits for it, within its part of the
// drain: what that handler queues once its context ends is still flushed
// and exported in the drain.
func TestAHijackedHandlerFinishesBeforeTheFinalFlush(t *testing.T) {
	forEachGateMode(t, func(t *testing.T, ungated []string) {
		spool, _ := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
		task := &queueTask{dir: spool.Dir}
		var hijacked atomic.Bool
		mux := http.NewServeMux()
		mux.HandleFunc("POST /hook", func(w http.ResponseWriter, r *http.Request) {
			conn, _, err := http.NewResponseController(w).Hijack()
			if err != nil {
				http.Error(w, "no hijack", http.StatusInternalServerError)
				return
			}
			defer conn.Close()
			hijacked.Store(true)
			<-r.Context().Done()
			time.Sleep(200 * time.Millisecond)
			task.add(uploadertest.RequestEnd("hijacked-record", 2))
		})
		fake := backendtest.NewFake()
		fake.SetCapabilities(backend.Capabilities{
			ConcurrentDestinations: true,
			AcceptedFormats:        []backend.Format{backend.FormatGzipJSONL},
			Exports:                true,
			MaxBatchFiles:          16,
		})
		exporter := newCapture(t, fake)
		health, base := listen(t)
		extra, extraURL := listen(t)
		uploader := newUploader(t, spool, exporter, service.Options{
			Listener: health, ExtraListener: extra,
			Extension: service.Extension{Addr: "127.0.0.1:0", UngatedPaths: ungated, Handler: mux, Spool: task, SidePrefixes: []string{testSidePrefix}},
		}, map[string]string{config.EnvScanInterval: "1h", config.EnvStatusInterval: "1s", config.EnvDrainTimeout: "4s"})
		ctx, cancel := context.WithCancel(context.Background())
		done := make(chan error, 1)
		exited := make(chan struct{})
		go func() { defer close(exited); done <- uploader.Run(ctx) }()
		// Stop Run and wait for it even when the test fails before it does.
		t.Cleanup(func() { cancel(); <-exited })
		waitFor(t, "readiness", func() bool { return statusOf(base+"/readyz") == http.StatusOK })
		posted := blockedPost(t, extraURL+"/hook")
		waitFor(t, "the handler to take its connection over", hijacked.Load)
		cancel()
		if err := <-done; err != nil && !errors.Is(err, context.Canceled) {
			t.Fatalf("Run() error = %v", err)
		}
		<-posted
		if !slices.ContainsFunc(exporter.exported(), func(line string) bool { return strings.Contains(line, `"hijacked-record"`) }) {
			t.Error("what the hijacked handler queued on cancellation was not exported in the drain")
		}
	})
}

// failingTask fails every Sweep with an error whose text is request data,
// and every Flush with request data around a disk error.
type failingTask struct{ flushes atomic.Int32 }

func (f *failingTask) Sweep(context.Context) error {
	return errors.New("tidy the side file of private-request-marker")
}

func (f *failingTask) Flush(context.Context) error {
	f.flushes.Add(1)
	return fmt.Errorf("spool a record for private-request-marker: %w",
		&os.PathError{Op: "write", Path: "/spool/private-path-marker", Err: syscall.ENOSPC})
}

func (f *failingTask) FlushInterval() time.Duration { return 20 * time.Millisecond }

// A spool task is the linked module's code, so its error text can hold
// anything, request ids included: a failed sweep or flush is logged by the
// error's type and system error only.
func TestAFailedSpoolTaskLogsNoErrorText(t *testing.T) {
	logs := captureLogs(t)
	spool, _ := spoolWith(t, []string{uploadertest.RequestEnd("a", 1)})
	task := &failingTask{}
	exporter := newCapture(t, backendtest.NewFake())
	health, _ := listen(t)
	uploader := newUploader(t, spool, exporter, service.Options{
		Listener:  health,
		Extension: service.Extension{Spool: task, SidePrefixes: []string{testSidePrefix}},
	}, map[string]string{config.EnvScanInterval: "1h", config.EnvStatusInterval: "1h"})
	ctx, cancel := context.WithCancel(context.Background())
	exited := make(chan struct{})
	go func() { defer close(exited); _ = uploader.Run(ctx) }()
	t.Cleanup(func() { cancel(); <-exited })
	waitFor(t, "two periodic flushes", func() bool { return task.flushes.Load() >= 2 })
	cancel()
	<-exited
	out := logs.String()
	for _, marker := range []string{"private-request-marker", "private-path-marker"} {
		if strings.Contains(out, marker) {
			t.Errorf("logs hold %q from a spool task's error text", marker)
		}
	}
	for msg, want := range map[string][]string{
		"sweep extension spool files": {`"error_type":"*errors.errorString"`},
		"flush extension spool files": {`"error_type":`, `"errno":"no space left on device"`},
	} {
		line := ""
		for _, l := range strings.Split(out, "\n") {
			if strings.Contains(l, `"msg":"`+msg+`"`) {
				line = l
				break
			}
		}
		for _, field := range want {
			if !strings.Contains(line, field) {
				t.Errorf("%q line = %q, want %s", msg, line, field)
			}
		}
	}
}

// With the drain's quiet wait on, the extension's listener stops beside the
// wait, not after it: a handler still running at SIGTERM is cut off by half
// the drain timeout, or by the wait's cutoff when that is sooner, and what
// it queued then is flushed and submitted before Run returns.
func TestTheExtensionStopsBesideTheDrainWait(t *testing.T) {
	cases := map[string]struct {
		env        map[string]string
		wantCutBy  time.Duration
		wantRunFor time.Duration
	}{
		// The minimum wait keeps the idle drain waiting for 6 s; the
		// listener stops by half the drain timeout, 5 s, and cuts the
		// handler off a grace of 1 s before that.
		"half the drain timeout, inside a longer wait": {
			env:        map[string]string{config.EnvDrainTimeout: "10s", config.EnvDrainQuiet: "3s", config.EnvDrainMinWait: "6s"},
			wantCutBy:  5 * time.Second,
			wantRunFor: 6 * time.Second,
		},
		// The wait's cutoff, one quiet window before the drain timeout,
		// is at 2 s, before half the drain timeout at 4 s, so the
		// listener stops by 2 s and cuts the handler off at about 1 s.
		"the wait's cutoff, before half the drain timeout": {
			env:       map[string]string{config.EnvDrainTimeout: "8s", config.EnvDrainQuiet: "6s"},
			wantCutBy: 2 * time.Second,
		},
	}
	for name, tc := range cases {
		forEachGateModeNamed(t, name, func(t *testing.T, ungated []string) {
			spool, _ := spoolWith(t)
			task := &queueTask{dir: spool.Dir}
			started := make(chan struct{})
			cutOff := make(chan time.Time, 1)
			mux := http.NewServeMux()
			mux.HandleFunc("POST /hook", func(w http.ResponseWriter, r *http.Request) {
				close(started)
				<-r.Context().Done()
				cutOff <- time.Now()
				task.add(uploadertest.RequestEnd("late", 1))
			})
			fake := backendtest.NewFake()
			fake.SetCapabilities(backend.Capabilities{
				ConcurrentDestinations: true,
				AcceptedFormats:        []backend.Format{backend.FormatGzipJSONL},
				Exports:                true,
				MaxBatchFiles:          16,
			})
			exporter := newCapture(t, fake)
			health, base := listen(t)
			extra, extraURL := listen(t)
			env := map[string]string{config.EnvScanInterval: "1h", config.EnvStatusInterval: "1h"}
			for k, v := range tc.env {
				env[k] = v
			}
			uploader := newUploader(t, spool, exporter, service.Options{
				Listener: health, ExtraListener: extra,
				Extension: service.Extension{Addr: "127.0.0.1:0", UngatedPaths: ungated, Handler: mux, Spool: task, SidePrefixes: []string{testSidePrefix}},
			}, env)
			ctx, cancel := context.WithCancel(context.Background())
			done := make(chan error, 1)
			exited := make(chan struct{})
			go func() { defer close(exited); done <- uploader.Run(ctx) }()
			// Stop Run and wait for it even when the test fails before it does.
			t.Cleanup(func() { cancel(); <-exited })
			waitFor(t, "readiness", func() bool { return statusOf(base+"/readyz") == http.StatusOK })
			posted := blockedPost(t, extraURL+"/hook")
			select {
			case <-started:
			case <-time.After(10 * time.Second):
				t.Fatal("the request did not start")
			}
			stopped := time.Now()
			cancel()
			if err := <-done; err != nil && !errors.Is(err, context.Canceled) {
				t.Fatalf("Run() error = %v", err)
			}
			ran := time.Since(stopped)
			<-posted
			if cut := (<-cutOff).Sub(stopped); cut > tc.wantCutBy {
				t.Errorf("handler cut off %v after SIGTERM, want by %v", cut, tc.wantCutBy)
			}
			if ran < tc.wantRunFor {
				t.Errorf("Run returned %v after SIGTERM, want the drain wait to last at least %v", ran, tc.wantRunFor)
			}
			if n := task.skipped.Load(); n > 0 {
				t.Errorf("the final flush ran %d times on an ended context", n)
			}
			if !slices.ContainsFunc(exporter.exported(), func(line string) bool { return strings.Contains(line, `"late"`) }) {
				t.Errorf("exported %v, want the record the cut-off handler queued", exporter.exported())
			}
		})
	}
}

// finalTask is a queueTask that learns which flush is its last. From the
// final flush on it takes nothing more: a record a handler adds then, and
// any it still holds after that flush, it counts as lost, once each.
type finalTask struct {
	queueTask
	failFinal    bool
	closed       bool
	lost         atomic.Int32
	finals       atomic.Int32
	afterFinal   atomic.Int32
	finalBeforeD atomic.Bool
	returned     atomic.Bool
}

var _ service.FinalFlusher = (*finalTask)(nil)

func (f *finalTask) add(line string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		f.lost.Add(1)
		return
	}
	f.pending = append(f.pending, line)
}

func (f *finalTask) Flush(ctx context.Context) error {
	f.mu.Lock()
	if f.closed {
		f.afterFinal.Add(1)
	}
	f.mu.Unlock()
	return f.queueTask.Flush(ctx)
}

func (f *finalTask) FinalFlush(ctx context.Context) error {
	f.finals.Add(1)
	f.finalBeforeD.Store(!f.returned.Load())
	f.mu.Lock()
	f.closed = true
	f.mu.Unlock()
	var err error
	if f.failFinal {
		err = errors.New("final write failed")
	} else {
		err = f.queueTask.Flush(ctx)
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.lost.Add(int32(len(f.pending)))
	f.pending = nil
	return err
}

// A spool task that implements the final-flush hook gets it once, in place
// of the last flush, while Run still holds the spool, and no flush after
// it. Each record a handler queued is then either exported or counted lost
// by the task, never both and never neither: one queued after the final
// flush began, by a handler that overstayed its grace, and every record a
// failed final flush still held.
func TestTheFinalFlushHookAccountsForEveryQueuedRecord(t *testing.T) {
	cases := map[string]struct {
		failFinal    bool
		wantExported []string
		wantLost     int32
	}{
		"a handler that overstays its grace": {wantExported: []string{"early"}, wantLost: 1},
		"a final flush that fails":           {failFinal: true, wantLost: 2},
	}
	for name, tc := range cases {
		forEachGateModeNamed(t, name, func(t *testing.T, ungated []string) {
			spool, _ := spoolWith(t)
			task := &finalTask{queueTask: queueTask{dir: spool.Dir}, failFinal: tc.failFinal}
			started := make(chan struct{})
			handled := make(chan struct{})
			mux := http.NewServeMux()
			mux.HandleFunc("POST /hook", func(w http.ResponseWriter, r *http.Request) {
				defer close(handled)
				close(started)
				<-r.Context().Done()
				task.add(uploadertest.RequestEnd("early", 1))
				time.Sleep(1500 * time.Millisecond)
				task.add(uploadertest.RequestEnd("overstayed", 2))
			})
			fake := backendtest.NewFake()
			fake.SetCapabilities(backend.Capabilities{
				ConcurrentDestinations: true,
				AcceptedFormats:        []backend.Format{backend.FormatGzipJSONL},
				Exports:                true,
				MaxBatchFiles:          16,
			})
			exporter := newCapture(t, fake)
			health, base := listen(t)
			extra, extraURL := listen(t)
			uploader := newUploader(t, spool, exporter, service.Options{
				Listener: health, ExtraListener: extra,
				Extension: service.Extension{Addr: "127.0.0.1:0", UngatedPaths: ungated, Handler: mux, Spool: task, SidePrefixes: []string{testSidePrefix}},
			}, map[string]string{config.EnvScanInterval: "1h", config.EnvStatusInterval: "1h", config.EnvDrainTimeout: "2s"})
			ctx, cancel := context.WithCancel(context.Background())
			done := make(chan error, 1)
			exited := make(chan struct{})
			go func() { defer close(exited); done <- uploader.Run(ctx) }()
			// Stop Run and wait for it even when the test fails before it does.
			t.Cleanup(func() { cancel(); <-exited })
			waitFor(t, "readiness", func() bool { return statusOf(base+"/readyz") == http.StatusOK })
			posted := blockedPost(t, extraURL+"/hook")
			select {
			case <-started:
			case <-time.After(10 * time.Second):
				t.Fatal("the request did not start")
			}
			cancel()
			if err := <-done; err != nil && !errors.Is(err, context.Canceled) {
				t.Fatalf("Run() error = %v", err)
			}
			task.returned.Store(true)
			<-posted
			select {
			case <-handled:
			case <-time.After(10 * time.Second):
				t.Fatal("the handler did not return")
			}
			if n := task.finals.Load(); n != 1 {
				t.Fatalf("final flush ran %d times, want 1", n)
			}
			if !task.finalBeforeD.Load() {
				t.Error("the final flush ran after Run returned, want it while the spool is held")
			}
			if n := task.afterFinal.Load(); n > 0 {
				t.Errorf("%d flushes ran after the final flush, want none", n)
			}
			// Every export of each record counts, so one exported twice
			// fails here as well as one never exported.
			var exported []string
			for _, line := range exporter.exported() {
				for _, id := range []string{"early", "overstayed"} {
					if strings.Contains(line, `"`+id+`"`) {
						exported = append(exported, id)
					}
				}
			}
			slices.Sort(exported)
			if !slices.Equal(exported, tc.wantExported) {
				t.Errorf("exported %v, want %v, each once", exported, tc.wantExported)
			}
			if got := task.lost.Load(); got != tc.wantLost {
				t.Errorf("task counted %d records lost, want %d", got, tc.wantLost)
			}
			if total := int32(len(exported)) + task.lost.Load(); total != 2 {
				t.Errorf("exported %d and lost %d of 2 queued records, want each counted once", len(exported), task.lost.Load())
			}
		})
	}
}
