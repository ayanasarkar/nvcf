// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package service

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"sync"
	"sync/atomic"
	"time"

	"go.opentelemetry.io/otel/trace"
	"go.opentelemetry.io/otel/trace/noop"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/batch"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/config"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/format"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/atomicfile"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/cleanup"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/diskguard"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/health"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/journalfs"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/linebudget"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/internal/retry"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/record"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/telemetry"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/transform"
)

// DefaultHeaderCheckRecords is how many payload records the uploader reads,
// with suppression on, before it warns that none carried a rule's header.
const DefaultHeaderCheckRecords = 100

// lockMargin is added to the drain timeout to bound the wait for the spool
// lock: an earlier uploader gets its whole drain to let go.
const lockMargin = 10 * time.Second

// Named points in the pipeline. Options.Point is called at each one, so a
// test can stop the process there and check that a restart loses and
// double-deletes nothing.
const (
	// PointPrepared follows the record of a prepared segment.
	PointPrepared = "prepared"
	// PointPreparingAlongside follows the record that a segment's prepare
	// started while an earlier segment's prepare is still running. Only
	// more than one prepare worker reaches it.
	PointPreparingAlongside = "preparing-alongside"
	// PointPrepareAheadWait comes when intake is at the prepare-ahead bound
	// during a backlog, before it looks whether the submitter will record
	// another batch.
	PointPrepareAheadWait = "prepare-ahead-wait"
	// PointBacklogRoundEnded follows each round of full-batch submits that
	// runs beside intake during a backlog.
	PointBacklogRoundEnded = "backlog-round-ended"
	// PointBatchRecorded follows the record of a batch, before the backend
	// is called.
	PointBatchRecorded = "batch-recorded"
	// PointSubmitted follows a create that returned, before its job id is
	// saved.
	PointSubmitted = "submitted"
	// PointReceiptSaved follows the save of a job id.
	PointReceiptSaved = "receipt-saved"
	// PointConfirmed follows the record of a confirmed batch, before
	// cleanup.
	PointConfirmed = "confirmed"
	// PointCleaning follows the record that cleanup started, before any
	// file is deleted.
	PointCleaning = "cleaning"
	// PointSourceDeleted follows the deletion of a source, before Done is
	// recorded.
	PointSourceDeleted = "source-deleted"
	// PointReopened follows the reopening of a segment that a run that did
	// not export finished, before it is prepared again.
	PointReopened = "reopened"
	// PointEvicted follows the record of an evicted segment, before its
	// files are deleted.
	PointEvicted = "evicted"
	// PointGivenUp follows the record that a held destination gave up a
	// segment every other destination confirmed, before its files are
	// deleted.
	PointGivenUp = "given-up"
	// PointReleaseResolved is after a release request for every stranded
	// batch is rewritten to the batches it names, before any is released.
	PointReleaseResolved = "release-resolved"
	// PointStrandedReleased is after an operator release of stranded
	// batches is recorded and before its request is removed.
	PointStrandedReleased = "stranded-released"
	// PointAutoReleased follows a visible automatic release record, before
	// the next pass can batch its members, including after member failures.
	PointAutoReleased = "auto-released"
)

// Options tunes an Uploader beyond its configuration.
type Options struct {
	// Metrics receives the pipeline's observations. Nil records nothing.
	Metrics telemetry.Metrics
	// Tracer starts the pipeline's spans. Nil starts none.
	Tracer trace.Tracer
	// HeaderCheckRecords overrides DefaultHeaderCheckRecords.
	HeaderCheckRecords int
	// Faults replaces the whole fault handling config, including the
	// fault settings from config.Config. Nil uses retry.DefaultConfig with
	// those settings. Tests shorten its waits.
	Faults *retry.Config
	// Listener serves health instead of a listener on the configured
	// address. Tests pass one bound to a free port.
	Listener net.Listener
	// Holder names this uploader in the spool lock. Empty uses the host
	// name.
	Holder string
	// Point, when set, is called at each named point. Only tests set it.
	// It may be called from intake, polling and multiple destination submits
	// at the same time.
	Point func(name string)
	// Now, when set, replaces the journal and job-aging clock. Only tests set it.
	Now func() time.Time
	// Volume, when set, reports the spool's size instead of the file system.
	// Only tests set it.
	Volume diskguard.Volume
	// Extension adds a linked module's parts to the pipeline.
	Extension Extension
	// ExtraListener serves Extension.Handler instead of a listener on
	// Extension.Addr. Tests pass one bound to a free port.
	ExtraListener net.Listener
}

// Uploader runs the export pipeline against a durable journal. Each pass
// reads every new closed segment, applies suppression and then redaction,
// writes the records in the backend's transport format, batches prepared
// segments by destination, submits each batch once its record is saved,
// polls every open job, and deletes a source only after its job reported
// success. Every step is recorded first, so a restart resumes from the
// journal: a saved job id is polled, never submitted again.
type Uploader struct {
	cfg      config.Config
	tracer   trace.Tracer
	client   backend.Client
	caps     backend.Capabilities
	name     string
	preparer *transform.Preparer
	factory  format.Factory
	// prepPolicy fingerprints how records are handled; see recordPolicy.
	prepPolicy string
	faults     retry.Config
	policy     *retry.Policy
	metrics    telemetry.Metrics
	rules      suppressionRules
	watch      *headerWatch
	health     *health.Handler
	quarantine *diskguard.Quarantine
	volume     diskguard.Volume
	listener   net.Listener
	ext        Extension
	extraLn    net.Listener
	holder     string
	point      func(string)
	now        func() time.Time

	// batchConfig is the batch config after the backend's limits, and
	// batchLimits those limits.
	batchConfig batch.Config
	batchLimits batch.Limits

	startOnce sync.Once
	startErr  error
	store     *journalfs.Store
	cleaner   *cleanup.Cleaner
	batcher   *batch.Batcher
	guard     *diskguard.Guard
	// guardRound is the cleanup round every give-up of one guard pass
	// shares. Only enforceDiskBounds sets it, under the submit lock.
	guardRound *cleanup.Cleaner

	// Each stage has its own lock, so polling does not wait
	// behind a slow submit or a long intake. Close takes them in this order.
	intakeMu  sync.Mutex
	submitMu  sync.Mutex
	pollMu    sync.Mutex
	cleanupMu sync.Mutex
	// faultMu makes the segment fault read, decision and increment atomic
	// across destination submits and polling.
	faultMu sync.Mutex
	// openFilesMu serializes metadata scans and their gauge observations.
	openFilesMu sync.Mutex
	openFiles   map[string]openFileObservation
	// fingerprints is used by intake only.
	fingerprints map[fileIdentity]string
	// backlog runs full-batch submits beside intake. Intake sets it before
	// it starts them and clears it after they end; nil outside a scan.
	// Submits read it under the submit lock, which intake does not hold, so
	// it is atomic and each use loads it once.
	backlog atomic.Pointer[backlogSubmits]
	// uploadsMu keeps the in-flight count and gauge observations ordered.
	uploadsMu       sync.Mutex
	uploadsInFlight int
	// jobAgesMu serializes each age snapshot through gauge publication.
	jobAgesMu sync.Mutex
	// stateMu guards the maps below, which several stages share.
	stateMu    sync.Mutex
	solo       map[string]bool
	lastPolled map[string]time.Time
	// releaseGrace records the first opportunity to admit a stranded batch.
	// A zero entry means a release write failed and cannot suppress the gauge.
	releaseGrace       map[string]time.Time
	releaseExemptUntil map[string]time.Time
	// The first poll initializes legacy admission grace before the gauge runs.
	releaseGaugeReady bool
	// unsaved holds job ids the journal could not record yet, by batch.
	unsaved map[string]string
	// unsent holds batches that were recorded but never sent and whose
	// release the journal refused.
	unsent   map[string]bool
	draining atomic.Bool
	drainMu  sync.Mutex
	// Release admission history and status decisions are protected by pollMu.
	autoReleases        []autoReleaseAdmission
	lastStatus          map[string]autoReleaseStatus
	autoReleaseDeferred map[string]bool
	// evictDue is set by the spool check when segments must be evicted.
	// Intake evicts at its next segment boundary, never mid-prepare.
	evictDue atomic.Bool
}

// NewUploader builds the pipeline around an already-built backend. It
// checks everything that does not touch the spool, so a wiring mistake
// fails at startup.
func NewUploader(cfg config.Config, client backend.Client, opts Options) (*Uploader, error) {
	if cfg.LaneConcurrency < 0 || cfg.LaneConcurrency > config.MaxLaneConcurrency {
		return nil, fmt.Errorf("%s must be from 1 to %d (zero uses the default for a hand-built Config)", config.EnvLaneConcurrency, config.MaxLaneConcurrency)
	}
	if cfg.LaneConcurrency == 0 {
		cfg.LaneConcurrency = config.DefaultLaneConcurrency
	}
	if client == nil {
		return nil, errors.New("request trace uploader needs a backend")
	}
	if cfg.Backend == "" {
		return nil, errors.New("request trace uploader needs a backend name")
	}
	rules, err := newSuppressionRules(cfg.Suppression)
	if err != nil {
		return nil, err
	}
	metrics := opts.Metrics
	if metrics == nil {
		metrics = discardMetrics{}
	}
	metrics = telemetry.Safe(metrics)
	metrics.Set(telemetry.UploadsInFlight, 0, nil)
	if cfg.Prepare.Workers < 0 || cfg.Prepare.MemoryBytes < 0 {
		return nil, fmt.Errorf("prepare workers %d and memory bytes %d must not be negative", cfg.Prepare.Workers, cfg.Prepare.MemoryBytes)
	}
	// Zero, as in a Config built by hand, takes the default.
	memory := cfg.Prepare.MemoryBytes
	if memory == 0 {
		memory = config.DefaultPrepareMemoryBytes
	}
	budget, err := linebudget.New(memory, linebudget.Options{OnWait: func() {
		metrics.Add(telemetry.PrepareMemoryWaits, 1, nil)
	}})
	if err != nil {
		return nil, err
	}
	if err := checkExtension(cfg, opts.Extension); err != nil {
		return nil, err
	}
	prepareConfig := transform.DefaultConfig()
	prepareConfig.Suppression = cfg.Suppression
	prepareConfig.Redact = !cfg.SkipRedaction
	// A longer record is drained to the reject file without being held or
	// parsed, so one huge line cannot exhaust the pod's memory.
	prepareConfig.RawLineMax = cmp.Or(cfg.RecordMaxBytes, config.DefaultRecordMaxBytes)
	prepareConfig.Media = opts.Extension.Media
	preparer, err := transform.NewWithOptions(prepareConfig, transform.Options{
		LineMemory: func(ctx context.Context) record.LineMemory { return budget.Lease(ctx) },
	})
	if err != nil {
		return nil, err
	}
	factory, err := format.For(client)
	if err != nil {
		return nil, err
	}
	prepPolicy, err := recordPolicy(prepareConfig, factory)
	if err != nil {
		return nil, err
	}
	// A Config built by hand leaves durations zero; they get the defaults
	// Load gives, so a job is not stranded on its first poll and Run's scan
	// loop gets a positive interval.
	if cfg.ScanInterval == 0 {
		cfg.ScanInterval = config.DefaultScanInterval
	}
	if cfg.MaxJobAge == 0 {
		cfg.MaxJobAge = config.DefaultMaxJobAge
	}
	if cfg.ScanInterval < 0 || cfg.MaxJobAge < 0 || cfg.PendingJobLimit < 0 {
		return nil, errors.New("scan interval, max job age and pending job limit must not be negative")
	}
	if cfg.StrandedAutoReleases == nil {
		n := config.DefaultStrandedAutoReleases
		cfg.StrandedAutoReleases = &n
	}
	if cfg.StrandedAutoReleaseWait == 0 {
		cfg.StrandedAutoReleaseWait = config.DefaultStrandedAutoReleaseWait
	}
	if *cfg.StrandedAutoReleases < 0 || *cfg.StrandedAutoReleases > 10 {
		return nil, fmt.Errorf("%s must be from 0 to 10", config.EnvStrandedAutoReleases)
	}
	if cfg.StrandedAutoReleaseWait < time.Minute || cfg.StrandedAutoReleaseWait > 24*time.Hour {
		return nil, fmt.Errorf("%s must be from 1m to 24h", config.EnvStrandedAutoReleaseWait)
	}
	caps := client.Capabilities()
	if cfg.LaneConcurrency > 1 && !caps.ConcurrentDestinations {
		return nil, fmt.Errorf("%s greater than 1 requires backend ConcurrentDestinations capability", config.EnvLaneConcurrency)
	}
	batchConfig, batchLimits, err := batchSettings(cfg, caps)
	if err != nil {
		return nil, err
	}
	faults := faultConfig(cfg)
	if opts.Faults != nil {
		faults = *opts.Faults
	}
	policy, err := retry.NewPolicy(faults, nil)
	if err != nil {
		return nil, err
	}
	// Each destination of a backend that writes to several holds apart, so
	// one that fails every job does not stop the others.
	lanes := make([]string, 0, len(caps.Destinations))
	for _, destination := range caps.Destinations {
		lanes = append(lanes, string(destination))
	}
	policy.IsolateLanes(lanes)
	if len(lanes) > 1 {
		for _, lane := range lanes {
			metrics.Add(telemetry.SegmentsGivenUp, 0, telemetry.Labels{"destination": lane})
		}
	}
	telemetry.Preset(metrics)
	rules.preset(metrics)
	metrics.Add(telemetry.RecordsDropped, 0, unsupportedVersionLabels())
	for _, r := range unreadableReasons {
		metrics.Add(telemetry.RecordsUnreadable, 0, telemetry.Labels{"reason": r.reason})
	}
	if receiver, ok := client.(telemetry.Receiver); ok {
		receiver.UseMetrics(metrics)
	}
	threshold := opts.HeaderCheckRecords
	if threshold <= 0 {
		threshold = DefaultHeaderCheckRecords
	}
	holder := opts.Holder
	if holder == "" {
		if holder, err = os.Hostname(); err != nil || holder == "" {
			holder = "request-trace-uploader"
		}
	}
	point := opts.Point
	if point == nil {
		point = func(string) {}
	}
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	tracer := opts.Tracer
	if tracer == nil {
		tracer = noop.NewTracerProvider().Tracer("")
	}
	u := &Uploader{
		cfg:                 cfg,
		tracer:              tracer,
		client:              client,
		caps:                caps,
		batchConfig:         batchConfig,
		batchLimits:         batchLimits,
		name:                string(cfg.Backend),
		preparer:            preparer,
		factory:             factory,
		prepPolicy:          prepPolicy,
		faults:              faults,
		policy:              policy,
		metrics:             metrics,
		rules:               rules,
		watch:               newHeaderWatch(preparer.SuppressionActive(), threshold, rules.names()),
		health:              health.New(),
		quarantine:          diskguard.NewQuarantine(cfg.QuarantineDir),
		volume:              opts.Volume,
		listener:            opts.Listener,
		ext:                 opts.Extension,
		extraLn:             opts.ExtraListener,
		holder:              holder,
		point:               point,
		now:                 now,
		fingerprints:        map[fileIdentity]string{},
		solo:                map[string]bool{},
		lastPolled:          map[string]time.Time{},
		releaseGrace:        map[string]time.Time{},
		releaseExemptUntil:  map[string]time.Time{},
		lastStatus:          map[string]autoReleaseStatus{},
		autoReleaseDeferred: map[string]bool{},
		unsaved:             map[string]string{},
		unsent:              map[string]bool{},
	}
	if receiver, ok := client.(telemetry.TransportReceiver); ok {
		receiver.UseTransport(u.wrapTransport)
	}
	return u, nil
}

// Handler returns the health endpoints.
func (u *Uploader) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /livez", u.health.Live)
	mux.HandleFunc("GET /readyz", u.health.Ready)
	return mux
}

// syncDir syncs a directory startup creates. Tests replace it.
var syncDir = atomicfile.SyncDir

// errNotReady stops startup without stopping the process: the uploader stays
// live and not ready until it is told to stop.
var errNotReady = errors.New("request trace uploader cannot start safely")

// Run serves health at once, runs the startup steps, reports ready, and then
// runs scan passes on the scan interval and poll rounds on the status
// interval until ctx ends. Then it drains: it lets work in progress
// finish, keeps taking segments that close until the spool has been quiet
// for the quiet window, then scans the spool one last time, submits what is
// prepared and polls once more, all within the drain timeout, and releases
// the spool. A backend or spool fault never stops the process; a journal it
// cannot read keeps it live and not ready.
func (u *Uploader) Run(ctx context.Context) error {
	listener := u.listener
	if listener == nil {
		var err error
		if listener, err = net.Listen("tcp", u.cfg.HealthAddr); err != nil {
			return fmt.Errorf("listen for uploader health checks: %w", err)
		}
	}
	// Health binds first, so an extension address that overlaps it fails
	// as an extension listener does, never health.
	admitExtra, stopGated, stopExtra := u.serveExtra(ctx)
	server := newHTTPServer(u.cfg.HealthAddr, u.Handler())
	serveErr := make(chan error, 1)
	go func() {
		if err := server.Serve(listener); err != nil && !errors.Is(err, http.ErrServerClosed) {
			serveErr <- err
		}
	}()
	defer func() {
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := server.Shutdown(shutdownCtx); err != nil {
			slog.Warn("shut down uploader health server", "error", err)
		}
	}()
	defer func() {
		if err := u.Close(); err != nil {
			slog.Warn("release the spool", "error", safeError(err))
		}
	}()
	// Deferred after the release, so it runs before it: on every return
	// the extension's requests end, within a bound, while the spool is held.
	// Its ungated paths are served until then. After a drain the bound is
	// what is left of the drain timeout, so the pod's grace period still
	// covers Run.
	var stopBy time.Time
	defer func() {
		deadline := time.Now().Add(5 * time.Second)
		if !stopBy.IsZero() && stopBy.Before(deadline) {
			deadline = stopBy
		}
		stopCtx, cancel := context.WithDeadline(context.Background(), deadline)
		defer cancel()
		stopExtra(stopCtx)
	}()

	// The extension takes requests only once the spool is held, since
	// nothing it takes is flushed before then, and before the uploader
	// reports ready.
	err := u.health.Start(ctx,
		health.Step{Name: "open the spool", Run: u.start},
		health.Step{Name: "admit extension requests", Run: func(context.Context) error {
			admitExtra()
			return nil
		}})
	switch {
	case errors.Is(err, errNotReady):
		select {
		case <-ctx.Done():
			return nil
		case err := <-serveErr:
			return fmt.Errorf("serve uploader health checks: %w", err)
		}
	case err != nil:
		return err
	}
	u.sweepSpool(ctx)
	slog.Info("request trace uploader ready", "backend", u.name, "lane_concurrency", u.cfg.LaneConcurrency)
	readyAt := u.now()
	u.reportUptime(readyAt)

	// Work runs on its own context, so a create in flight at SIGTERM can
	// finish and save its job id; the drain timeout bounds it.
	work, stopWork := context.WithCancel(context.WithoutCancel(ctx))
	defer stopWork()
	// The scan loop stops when the drain starts. Background polling ends
	// with the quiet wait; the drain then polls on the status interval.
	// The spool check keeps running throughout delivery. A scan in flight
	// is canceled at the quiet cutoff so stalled calls leave delivery time.
	stopScan, stopPoll := make(chan struct{}), make(chan struct{})
	scanning, stopScanWork := context.WithCancel(work)
	defer stopScanWork()
	polling, stopPollWork := context.WithCancel(work)
	defer stopPollWork()
	// Polling runs on the status interval, apart from scans, so a slow
	// submit never holds back the confirmation of jobs already created.
	// It also runs once when the first scan has submitted what it found.
	scanned := make(chan struct{})
	// The flush loop is joined apart from the pipeline, so the final flush
	// waits for it alone. It stops ticking at SIGTERM, with the scan loop,
	// and has its own context, which ends once the listener has stopped, so
	// a periodic flush stuck on slow I/O does not take the final flush's
	// time.
	var flushLoop, scanLoop, pollLoop, spoolLoop sync.WaitGroup
	periodic, stopPeriodic := context.WithCancel(work)
	defer stopPeriodic()
	endFlushLoop := func() {
		stopPeriodic()
		flushLoop.Wait()
	}
	if u.ext.Spool != nil {
		flushLoop.Add(1)
		go func() {
			defer flushLoop.Done()
			u.loop(periodic, stopScan, u.ext.Spool.FlushInterval(), u.flushSpool, nil, nil)
		}()
	}
	scanLoop.Add(1)
	pollLoop.Add(1)
	spoolLoop.Add(1)
	go func() {
		defer scanLoop.Done()
		u.loop(scanning, stopScan, u.cfg.ScanInterval, u.scan, nil, func() { close(scanned) })
	}()
	go func() {
		defer pollLoop.Done()
		u.loop(polling, stopPoll, u.pollInterval(), u.Poll, scanned, nil)
	}()
	// The spool check runs on its own interval, so a long prepare or submit
	// never delays it.
	go func() {
		defer spoolLoop.Done()
		u.loop(work, nil, u.spoolCheckInterval(), func(ctx context.Context) error {
			u.reportUptime(readyAt)
			// Job ages come from the journal, so they keep moving while a
			// poll round waits on slow status calls.
			u.observeJobAges(u.now())
			return u.checkSpool(ctx)
		}, nil, nil)
	}()

	select {
	case <-ctx.Done():
	case err := <-serveErr:
		close(stopScan)
		close(stopPoll)
		stopWork()
		flushCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		listenerCtx, stopListener := context.WithTimeout(flushCtx, 5*time.Second/2)
		defer stopListener()
		extDone := u.stopExtension(listenerCtx, flushCtx, stopGated, endFlushLoop)
		scanLoop.Wait()
		pollLoop.Wait()
		spoolLoop.Wait()
		<-extDone
		return fmt.Errorf("serve uploader health checks: %w", err)
	}

	u.health.SetReady(false)
	// Arm the shutdown budgets before waiting for an automatic release's
	// journal writes to leave the locked drain boundary.
	drainBegan := time.Now()
	stopBy = drainBegan.Add(u.cfg.DrainTimeout)
	drainTimer := time.AfterFunc(u.cfg.DrainTimeout, stopWork)
	defer drainTimer.Stop()
	// A cancel, as in the quiet wait, so a cut-off create is interrupted.
	scanCutoff := time.AfterFunc(u.cfg.DrainTimeout-u.cfg.DrainQuiet, stopScanWork)
	defer scanCutoff.Stop()
	listenerCtx, stopListener := context.WithTimeout(work, min(u.cfg.DrainTimeout/2, u.cfg.DrainTimeout-u.cfg.DrainQuiet))
	defer stopListener()
	close(stopScan)
	// The extension stops taking requests now. It stops beside the quiet
	// wait, not after it, so the wait does not hold it back. Its requests
	// finish and its last flush lands before the drain may finish, so what
	// they wrote is read. The listener stops by half the drain timeout, and no
	// later than the wait's cutoff, so the flush and delivery keep
	// the rest. Its ungated paths stay served until Run returns.
	// Start the cutoff before waiting on the release lock: the listener
	// context alone does not cancel in-flight extension request contexts.
	extDone := u.stopExtension(listenerCtx, work, stopGated, endFlushLoop)
	u.beginDrain()
	scanLoop.Wait()
	stopPollLoop := func() {
		stopPollWork()
		close(stopPoll)
		pollLoop.Wait()
	}
	if err := u.drain(work, drainBegan, extDone, stopPollLoop); err != nil && work.Err() == nil {
		slog.Warn("drain request trace uploads", "error", safeError(err))
	}
	cutShort := work.Err() != nil
	stopWork()
	spoolLoop.Wait()
	<-extDone
	stopListener()
	slog.Info("request trace uploader stopped", "drain_cut_short", cutShort)
	return nil
}

// reportUptime sets the uptime gauge to the time since the uploader became
// ready. It is set only from then on, so an uploader that never starts has
// no uptime series, which is what the missing-telemetry alert looks for.
func (u *Uploader) reportUptime(readyAt time.Time) {
	u.metrics.Set(telemetry.Uptime, u.now().Sub(readyAt).Seconds(), nil)
}

// loop runs run now and then on every tick until stop or ctx ends. It also
// runs once more as soon as early closes. afterFirst, when set, is called
// once the first run returns.
func (u *Uploader) loop(ctx context.Context, stop <-chan struct{}, every time.Duration, run func(context.Context) error, early <-chan struct{}, afterFirst func()) {
	ticker := time.NewTicker(every)
	defer ticker.Stop()
	for {
		if err := run(ctx); err != nil && ctx.Err() == nil {
			slog.Error("request trace pipeline step failed", "error", safeError(err))
		}
		if afterFirst != nil {
			afterFirst()
			afterFirst = nil
		}
		select {
		case <-stop:
			return
		case <-ctx.Done():
			return
		case <-early:
			early = nil
		case <-ticker.C:
		}
	}
}

func (u *Uploader) spoolCheckInterval() time.Duration {
	if u.cfg.Spool.CheckInterval > 0 {
		return u.cfg.Spool.CheckInterval
	}
	return config.DefaultSpoolCheckInterval
}

func (u *Uploader) pollInterval() time.Duration {
	if u.cfg.StatusInterval > 0 {
		return u.cfg.StatusInterval
	}
	return config.DefaultPollInterval
}

// start runs once: create directories, check the secrets file, take the
// spool lock and load the journal, and repair what a crash left in the
// journal.
func (u *Uploader) start(ctx context.Context) error {
	u.startOnce.Do(func() { u.startErr = u.open(ctx) })
	return u.startErr
}

// startupFailure tags a startup error with the reason StartupFailureReason
// reports for it.
type startupFailure struct {
	reason string
	err    error
}

func (f startupFailure) Error() string { return f.err.Error() }
func (f startupFailure) Unwrap() error { return f.err }

// StartupFailureReason names why Run stopped before it was ready, as a
// telemetry.StartupFailureReasons value: "spool" for the spool
// directories, lock and journal, and "other" for anything else.
func StartupFailureReason(err error) string {
	var failure startupFailure
	if errors.As(err, &failure) {
		return failure.reason
	}
	return "other"
}

// open runs the startup steps; every failure is a spool failure.
func (u *Uploader) open(ctx context.Context) error {
	if err := u.openSpool(ctx); err != nil && !errors.Is(err, errNotReady) {
		return startupFailure{reason: "spool", err: err}
	} else if err != nil {
		return err
	}
	return nil
}

func (u *Uploader) openSpool(ctx context.Context) error {
	for _, dir := range []struct{ path, setting string }{
		{u.cfg.StateDir, config.EnvStateDir},
		{u.cfg.QuarantineDir, config.EnvQuarantineDir},
	} {
		if err := atomicfile.MkdirDurable(dir.path, syncDir); err != nil {
			return fmt.Errorf("create the %s directory: %w", dir.setting, err)
		}
	}
	// A secrets file that is missing or unreadable is the backend's to
	// handle, as it is when the file goes away at runtime. Starting anyway
	// keeps intake and the spool bounds running while the frontend keeps
	// writing segments. A backend that needs the file to be built has
	// already failed before this point.
	if secret, err := os.Open(u.cfg.SecretsFile); err != nil {
		slog.Warn("uploader secrets file is not readable; uploads wait until it is", "error", atomicfile.Pathless(err))
	} else {
		_ = secret.Close()
	}

	store, err := journalfs.Open(ctx, journalfs.Config{
		SpoolDir: u.cfg.SourceDir,
		StateDir: u.cfg.StateDir,
		Holder:   u.holder,
		LockWait: u.cfg.DrainTimeout + lockMargin,
	}, journalfs.Options{Counter: counterFor(u.metrics), Now: u.now})
	if reason := journal.NotReadyReason(err); reason != "" {
		slog.Error("request trace uploader not ready: an operator must look at the journal", "reason", reason, "error", safeError(err))
		return errNotReady
	}
	if err != nil {
		return fmt.Errorf("open the journal: %w", err)
	}
	u.store = store
	plan, err := store.Recover(journalfs.RecoverOptions{Backend: u.name})
	if err != nil {
		return fmt.Errorf("recover the journal: %w", err)
	}
	if plan.PreparesReset > 0 || plan.BackendResets > 0 {
		slog.Info("recovered the journal", "prepares_reset", plan.PreparesReset, "backend_resets", plan.BackendResets)
	}
	if err := u.reprepareStale(ctx); err != nil {
		return fmt.Errorf("discard transports prepared under another policy: %w", err)
	}
	u.cleaner = cleanup.New(cleanupJournal{store: store, point: u.point}, spoolIndex{dir: u.cfg.SourceDir, sides: u.ext.SidePrefixes}, cleanup.Options{Counter: counterFor(u.metrics)})
	u.batcher, err = batch.New(u.batchConfig, u.batchLimits, batch.Options{Metrics: batchMetrics{u.metrics}})
	if err != nil {
		return err
	}
	// Zero uses the default; a negative interval is a bad setting, never a
	// fallback.
	if u.cfg.Spool.CheckInterval < 0 {
		return fmt.Errorf("spool check interval must not be negative, got %v", u.cfg.Spool.CheckInterval)
	}
	// Prepare-ahead must let a full batch form. It is raised to a batch
	// size set above the default, which is expected and not worth a
	// warning.
	guardConfig, _ := spoolGuardConfig(u.cfg.Spool).Resolve(u.batchConfig.MaxSegments)
	volume := u.volume
	if volume == nil {
		volume = diskguard.StatVolume(u.cfg.SourceDir)
	}
	guardOptions := diskguard.Options{Counter: counterFor(u.metrics), Gauges: gaugesFor(u.metrics)}
	if u.cfg.SpoolBudgetBytes > 0 {
		guardOptions.Budget = diskguard.SpoolBudget(u.cfg.SpoolBudgetBytes, u.cfg.SourceDir, u.cfg.StateDir, u.cfg.QuarantineDir)
	}
	u.guard, err = diskguard.New(guardConfig, volume, u.quarantine, spoolSegments{u: u}, guardOptions)
	return err
}

// Close releases the spool lock. The uploader does no more work after it.
func (u *Uploader) Close() error {
	for _, mu := range []*sync.Mutex{&u.intakeMu, &u.submitMu, &u.pollMu, &u.cleanupMu} {
		mu.Lock()
		defer mu.Unlock()
	}
	if u.store == nil {
		return nil
	}
	return u.store.Close()
}

type discardMetrics struct{}

func (discardMetrics) Add(string, float64, telemetry.Labels)     {}
func (discardMetrics) Set(string, float64, telemetry.Labels)     {}
func (discardMetrics) Observe(string, float64, telemetry.Labels) {}

// pointDrainLockAttempt lets tests observe entry before the shared drain lock.
const pointDrainLockAttempt = "drain-lock-attempt"

// beginDrain marks the shutdown boundary.
func (u *Uploader) beginDrain() {
	u.point(pointDrainLockAttempt)
	u.drainMu.Lock()
	defer u.drainMu.Unlock()
	u.draining.Store(true)
}
