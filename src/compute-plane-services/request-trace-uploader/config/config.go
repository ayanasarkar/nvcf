// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Package config loads the request-trace uploader's bounded runtime settings.
package config

import (
	"fmt"
	"math"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/transform/suppress"
)

const (
	EnvSourceDir            = "REQUEST_TRACE_UPLOADER_SOURCE_DIR"
	EnvSegmentPrefix        = "REQUEST_TRACE_UPLOADER_SEGMENT_PREFIX"
	EnvBackend              = "REQUEST_TRACE_UPLOADER_BACKEND"
	EnvSecretsFile          = "REQUEST_TRACE_UPLOADER_SECRETS_FILE"
	EnvStateDir             = "REQUEST_TRACE_UPLOADER_STATE_DIR"
	EnvQuarantineDir        = "REQUEST_TRACE_UPLOADER_QUARANTINE_DIR"
	EnvHealthAddr           = "HEALTH_ADDR"
	EnvScanInterval         = "REQUEST_TRACE_UPLOADER_SCAN_INTERVAL"
	EnvAttemptTimeout       = "REQUEST_TRACE_UPLOADER_ATTEMPT_TIMEOUT"
	EnvOperationTimeout     = "REQUEST_TRACE_UPLOADER_OPERATION_TIMEOUT"
	EnvMaxRetries           = "REQUEST_TRACE_UPLOADER_MAX_RETRIES"
	EnvRetryInitialBackoff  = "REQUEST_TRACE_UPLOADER_RETRY_INITIAL_BACKOFF"
	EnvRetryMaximumBackoff  = "REQUEST_TRACE_UPLOADER_RETRY_MAX_BACKOFF"
	EnvRetryMultiplier      = "REQUEST_TRACE_UPLOADER_RETRY_MULTIPLIER"
	EnvObjectStoreBucket    = "REQUEST_TRACE_UPLOADER_OBJECTSTORE_BUCKET"
	EnvObjectStoreRegion    = "REQUEST_TRACE_UPLOADER_OBJECTSTORE_REGION"
	EnvObjectStoreEndpoint  = "REQUEST_TRACE_UPLOADER_OBJECTSTORE_ENDPOINT"
	EnvObjectStoreKeyPrefix = "REQUEST_TRACE_UPLOADER_OBJECTSTORE_KEY_PREFIX"
	EnvObjectStorePathStyle = "REQUEST_TRACE_UPLOADER_OBJECTSTORE_PATH_STYLE"
	EnvObjectStoreDryRun    = "REQUEST_TRACE_UPLOADER_OBJECTSTORE_DRY_RUN"
	EnvDebugVerbosity       = "REQUEST_TRACE_UPLOADER_DEBUG_VERBOSITY"
	DefaultSecretsFile      = "/var/secrets/secrets.json"
	DefaultHealthAddr       = ":8011"
	DefaultSegmentPrefix    = "request-trace"
	DefaultScanInterval     = 30 * time.Second
	DefaultAttemptTimeout   = 30 * time.Second
	DefaultOperationTimeout = 90 * time.Second
	DefaultMaxRetries       = 2
	DefaultInitialBackoff   = 100 * time.Millisecond
	DefaultMaximumBackoff   = 15 * time.Second
	DefaultRetryMultiplier  = 2.0
)

// Backend selects the export destination. Core behavior derives from the
// backend's declared capabilities rather than from this value. Load checks
// only its shape; the backend registry decides which names exist, so a new
// backend needs no change here.
type Backend string

const (
	BackendObjectStore Backend = "objectstore"
	// BackendDebug reads and reports segments without exporting them. It
	// exists so the read path can be exercised against a real Dynamo without
	// credentials or a destination.
	BackendDebug Backend = "debug"
)

// DebugVerbosity controls how much the debug backend logs per segment.
type DebugVerbosity string

const (
	// DebugVerbosityBasic logs one summary line per segment: counts and
	// shapes only. This is the default, and matches the containment rule
	// every uploader backend follows: no request identifiers, session
	// identifiers, header values, or record bodies in a log line.
	DebugVerbosityBasic DebugVerbosity = "basic"
	// DebugVerbosityDetailed adds one line per record with its index, event
	// type, and byte size, plus the non-identifying metrics and metadata
	// each record type carries (tokens, timing, model, tool class and
	// status). It still never logs a request identifier, a session
	// identifier, a header value, or a request or response body: verbosity
	// changes resolution, not the containment rule.
	DebugVerbosityDetailed DebugVerbosity = "detailed"
)

// LookupFunc obtains one environment setting.
type LookupFunc func(string) (string, bool)

// Config is the request-trace uploader runtime configuration.
//
// Dynamo v1.4.0 writes every record type to one rolling segment family, so the
// uploader scans a single prefix. Record classification comes from event_type
// on each record, which the parsing increment adds.
type Config struct {
	SourceDir      string
	SegmentPrefix  string
	Backend        Backend
	SecretsFile    string
	StateDir       string
	QuarantineDir  string
	HealthAddr     string
	ScanInterval   time.Duration
	RetryPolicy    RetryPolicy
	ObjectStore    ObjectStorePolicy
	DebugVerbosity DebugVerbosity
	// Suppression is the validated suppression rule list. No rules turns
	// suppression off.
	Suppression suppress.Config
	// AuditPrefix names a second segment family to upload, or is empty.
	AuditPrefix string
	// SkipRedaction turns redaction of inline media off. The zero value
	// redacts, so a Config built by hand never exports media by accident.
	SkipRedaction bool
	// DrainTimeout bounds the shutdown drain after SIGTERM.
	DrainTimeout time.Duration
	// DrainQuiet is how long the spool must stay still during the drain
	// before it may finish. Zero skips waiting for quiet; pending delivery
	// still uses the remaining drain budget.
	DrainQuiet time.Duration
	// DrainMinWait is how long after SIGTERM the drain keeps taking
	// segments before a quiet spool may end it.
	DrainMinWait time.Duration
	// MaxJobAge is how long a submitted job may stay unfinished before it
	// is reported stranded.
	MaxJobAge time.Duration
	// StrandedAutoReleases allows automatic release while the per-destination
	// resend count is at most this value. Each release increments the count,
	// permitting up to N+1 resends. Nil uses the default; zero disables releases.
	StrandedAutoReleases *int
	// StrandedAutoReleaseWait runs from the batch's durable strand time.
	// Zero in a Config built by hand uses the default.
	StrandedAutoReleaseWait time.Duration
	// PendingJobLimit is how long a job may stay pending before its work is
	// sent again once, as for a job that may have landed. Zero turns it off,
	// and a pending job is then stranded at MaxJobAge.
	PendingJobLimit time.Duration
	// StatusInterval is how often every open job is polled.
	StatusInterval time.Duration
	// QuarantineTrip is how many segments quarantined in a row stop intake.
	// Zero, as in a Config built by hand, uses the fault handling default.
	QuarantineTrip int
	// QuarantineResume is how long intake stays stopped after a trip before
	// it reads new segments again. Zero uses the fault handling default.
	QuarantineResume time.Duration
	// Batch bounds each upload batch.
	Batch BatchPolicy
	// LaneConcurrency bounds concurrent destination uploads. Zero uses one.
	LaneConcurrency int
	// Faults tunes fault handling.
	Faults FaultPolicy
	// Spool bounds spool use: when data is deleted to keep the spool from
	// filling, and how much free space preparing leaves.
	Spool SpoolPolicy
	// SpoolBudgetBytes is the spool's own size, such as its emptyDir size
	// limit. Zero, also the value when its setting is unset, measures
	// fullness on the spool's filesystem only.
	SpoolBudgetBytes int64
	// RecordMaxBytes is the most bytes one source record may have. Zero, as
	// in a Config built by hand, uses DefaultRecordMaxBytes.
	RecordMaxBytes int64
	// Prepare bounds preparing segments in parallel. The zero value, as in a
	// Config built by hand, prepares one segment at a time.
	Prepare PreparePolicy
}

// ObjectStorePolicy configures the generic S3-compatible backend. Bucket and
// Region are validated by that backend's constructor, not here, because they
// only matter when Backend is objectstore.
type ObjectStorePolicy struct {
	Bucket string
	Region string
	// Endpoint overrides the AWS endpoint resolution for an S3-compatible
	// store that is not AWS. Empty uses the SDK default for Region. When set,
	// it must satisfy ValidObjectStoreEndpoint: an absolute https:// URL with
	// a host. A non-https or hostless endpoint would send credentials and
	// segment data in cleartext, or to nowhere.
	Endpoint string
	// KeyPrefix is joined with each segment's file name to form its object
	// key. Empty uploads to the bucket root.
	KeyPrefix string
	// PathStyle selects path-style bucket addressing, which most non-AWS
	// S3-compatible stores require.
	PathStyle bool
	// DryRun computes and logs the bucket, key, and size the backend would
	// upload, but never calls the store and never requires credentials. It
	// exists to exercise config, key computation, and hostname namespacing
	// without a destination, the same role debug plays for the read path.
	DryRun bool
	// ResponseTimeout bounds the wait for a store's answer once a request,
	// body included, is sent. Zero, as in a Config built by hand, uses
	// DefaultObjectStoreResponseTimeout; it never means no bound.
	ResponseTimeout time.Duration
}

// RetryPolicy bounds each remote operation. AttemptTimeout bounds each backend
// job status call. A submit has no core deadline; an upload deadline belongs
// to the backend. OperationTimeout, MaxRetries and the backoff fields are
// validated but not read by the pipeline, whose retries follow its fault
// policy.
type RetryPolicy struct {
	AttemptTimeout   time.Duration
	OperationTimeout time.Duration
	MaxRetries       int
	InitialBackoff   time.Duration
	MaximumBackoff   time.Duration
	Multiplier       float64
}

// LoadFromEnv reads Config from the process environment.
func LoadFromEnv() (Config, []string, error) {
	return Load(os.LookupEnv)
}

// Load reads Config with lookup. Invalid optional policy values fall back to a
// default and add the setting name to warnings.
func Load(lookup LookupFunc) (Config, []string, error) {
	if lookup == nil {
		return Config{}, nil, fmt.Errorf("environment lookup is required")
	}

	sourceDir, err := requiredAbsolute(lookup, EnvSourceDir)
	if err != nil {
		return Config{}, nil, err
	}
	segmentPrefix, err := optionalName(lookup, EnvSegmentPrefix, DefaultSegmentPrefix)
	if err != nil {
		return Config{}, nil, err
	}
	backend, err := backendValue(lookup, EnvBackend)
	if err != nil {
		return Config{}, nil, err
	}

	warnings := make([]string, 0)
	stateDir, err := optionalAbsolute(lookup, EnvStateDir, filepath.Join(sourceDir, "request-trace-uploader-state"))
	if err != nil {
		return Config{}, nil, err
	}
	quarantineDir, err := optionalAbsolute(lookup, EnvQuarantineDir, filepath.Join(sourceDir, "request-trace-uploader-quarantine"))
	if err != nil {
		return Config{}, nil, err
	}
	secretsFile := valueOrDefault(lookup, EnvSecretsFile, DefaultSecretsFile)
	healthAddr := valueOrDefault(lookup, EnvHealthAddr, DefaultHealthAddr)
	if strings.TrimSpace(healthAddr) == "" {
		return Config{}, nil, fmt.Errorf("%s must not be empty", EnvHealthAddr)
	}

	scanInterval := duration(lookup, EnvScanInterval, DefaultScanInterval, time.Second, 24*time.Hour, &warnings)
	attemptTimeout := duration(lookup, EnvAttemptTimeout, DefaultAttemptTimeout, time.Second, 90*time.Second, &warnings)
	operationTimeout := duration(lookup, EnvOperationTimeout, DefaultOperationTimeout, time.Second, 5*time.Minute, &warnings)
	if operationTimeout < attemptTimeout {
		operationTimeout = attemptTimeout
		warnings = append(warnings, EnvOperationTimeout)
	}
	maxRetries := integer(lookup, EnvMaxRetries, DefaultMaxRetries, 0, 10, &warnings)
	initialBackoff := duration(lookup, EnvRetryInitialBackoff, DefaultInitialBackoff, 10*time.Millisecond, 10*time.Second, &warnings)
	maximumBackoff := duration(lookup, EnvRetryMaximumBackoff, DefaultMaximumBackoff, 10*time.Millisecond, time.Minute, &warnings)
	if maximumBackoff < initialBackoff {
		maximumBackoff = initialBackoff
		warnings = append(warnings, EnvRetryMaximumBackoff)
	}
	multiplier := floatValue(lookup, EnvRetryMultiplier, DefaultRetryMultiplier, 1.1, 10.0, &warnings)

	objectStoreEndpoint := strings.TrimSpace(valueOrDefault(lookup, EnvObjectStoreEndpoint, ""))
	if !ValidObjectStoreEndpoint(objectStoreEndpoint) {
		return Config{}, nil, fmt.Errorf("%s must be an absolute https:// URL with a host; a non-https or hostless endpoint is invalid", EnvObjectStoreEndpoint)
	}
	objectStore := ObjectStorePolicy{
		Bucket:    strings.TrimSpace(valueOrDefault(lookup, EnvObjectStoreBucket, "")),
		Region:    strings.TrimSpace(valueOrDefault(lookup, EnvObjectStoreRegion, "")),
		Endpoint:  objectStoreEndpoint,
		KeyPrefix: strings.Trim(strings.TrimSpace(valueOrDefault(lookup, EnvObjectStoreKeyPrefix, "")), "/"),
		PathStyle: boolValue(lookup, EnvObjectStorePathStyle, false, &warnings),
		DryRun:    boolValue(lookup, EnvObjectStoreDryRun, false, &warnings),
	}
	objectStore.ResponseTimeout, err = strictDuration(lookup, EnvObjectStoreResponseTimeout, DefaultObjectStoreResponseTimeout, 10*time.Second, time.Hour)
	if err != nil {
		return Config{}, nil, err
	}
	debugVerbosity := debugVerbosityValue(lookup, EnvDebugVerbosity, &warnings)
	suppression, err := suppressionValue(lookup)
	if err != nil {
		return Config{}, nil, err
	}
	auditPrefix, err := auditPrefixValue(lookup, segmentPrefix)
	if err != nil {
		return Config{}, nil, err
	}
	redactMultimodal, err := strictBool(lookup, EnvRedactMultimodal, true)
	if err != nil {
		return Config{}, nil, err
	}
	drainTimeout, err := strictDuration(lookup, EnvDrainTimeout, DefaultDrainTimeout, 0, time.Hour)
	if err != nil {
		return Config{}, nil, err
	}
	drainQuiet, err := drainQuietValue(lookup, drainTimeout)
	if err != nil {
		return Config{}, nil, err
	}
	drainMinWait, err := drainMinWaitValue(lookup, drainTimeout, drainQuiet)
	if err != nil {
		return Config{}, nil, err
	}
	maxJobAge, err := strictDuration(lookup, EnvMaxJobAge, DefaultMaxJobAge, time.Minute, 7*24*time.Hour)
	if err != nil {
		return Config{}, nil, err
	}
	strandedAutoReleases, err := strictInt(lookup, EnvStrandedAutoReleases, DefaultStrandedAutoReleases, 0, 10)
	if err != nil {
		return Config{}, nil, err
	}
	strandedAutoReleaseWait, err := strictDuration(lookup, EnvStrandedAutoReleaseWait, DefaultStrandedAutoReleaseWait, time.Minute, 24*time.Hour)
	if err != nil {
		return Config{}, nil, err
	}
	pendingJobLimit, err := pendingLimit(lookup, maxJobAge)
	if err != nil {
		return Config{}, nil, err
	}
	pollInterval, err := strictDuration(lookup, EnvStatusInterval, DefaultPollInterval, time.Second, time.Hour)
	if err != nil {
		return Config{}, nil, err
	}
	quarantineTrip, err := strictInt(lookup, EnvQuarantineTrip, DefaultQuarantineTrip, 1, maxQuarantineTrip)
	if err != nil {
		return Config{}, nil, err
	}
	quarantineResume, err := strictDuration(lookup, EnvQuarantineResume, DefaultQuarantineResume, time.Minute, 24*time.Hour)
	if err != nil {
		return Config{}, nil, err
	}
	batchPolicy, err := batchPolicyValue(lookup)
	if err != nil {
		return Config{}, nil, err
	}
	laneConcurrency, err := strictInt(lookup, EnvLaneConcurrency, DefaultLaneConcurrency, 1, MaxLaneConcurrency)
	if err != nil {
		return Config{}, nil, err
	}
	faultPolicy, err := faultPolicyValue(lookup)
	if err != nil {
		return Config{}, nil, err
	}
	spool, err := spoolPolicyValue(lookup)
	if err != nil {
		return Config{}, nil, err
	}
	spoolBudget, err := spoolBudgetValue(lookup)
	if err != nil {
		return Config{}, nil, err
	}
	recordMaxBytes, err := strictBytes(lookup, EnvRecordMaxBytes, DefaultRecordMaxBytes, minRecordMaxBytes, maxRecordMaxBytes)
	if err != nil {
		return Config{}, nil, err
	}
	prepare, err := preparePolicyValue(lookup)
	if err != nil {
		return Config{}, nil, err
	}

	return Config{
		SourceDir:     sourceDir,
		SegmentPrefix: segmentPrefix,
		Backend:       backend,
		SecretsFile:   strings.TrimSpace(secretsFile),
		StateDir:      stateDir,
		QuarantineDir: quarantineDir,
		HealthAddr:    strings.TrimSpace(healthAddr),
		ScanInterval:  scanInterval,
		RetryPolicy: RetryPolicy{
			AttemptTimeout:   attemptTimeout,
			OperationTimeout: operationTimeout,
			MaxRetries:       maxRetries,
			InitialBackoff:   initialBackoff,
			MaximumBackoff:   maximumBackoff,
			Multiplier:       multiplier,
		},
		LaneConcurrency:         laneConcurrency,
		ObjectStore:             objectStore,
		DebugVerbosity:          debugVerbosity,
		Suppression:             suppression,
		AuditPrefix:             auditPrefix,
		SkipRedaction:           !redactMultimodal,
		DrainTimeout:            drainTimeout,
		DrainQuiet:              drainQuiet,
		DrainMinWait:            drainMinWait,
		MaxJobAge:               maxJobAge,
		StrandedAutoReleases:    &strandedAutoReleases,
		StrandedAutoReleaseWait: strandedAutoReleaseWait,
		PendingJobLimit:         pendingJobLimit,
		StatusInterval:          pollInterval,

		QuarantineTrip:   quarantineTrip,
		QuarantineResume: quarantineResume,
		Batch:            batchPolicy,
		Faults:           faultPolicy,
		Spool:            spool,
		SpoolBudgetBytes: spoolBudget,
		RecordMaxBytes:   recordMaxBytes,
		Prepare:          prepare,
	}, warnings, nil
}

func requiredAbsolute(lookup LookupFunc, name string) (string, error) {
	value, ok := lookup(name)
	if !ok || strings.TrimSpace(value) == "" {
		return "", fmt.Errorf("%s is required", name)
	}
	return validateAbsolute(name, value)
}

func optionalAbsolute(lookup LookupFunc, name, fallback string) (string, error) {
	value, ok := lookup(name)
	if !ok || strings.TrimSpace(value) == "" {
		value = fallback
	}
	return validateAbsolute(name, value)
}

func validateAbsolute(name, value string) (string, error) {
	value = strings.TrimSpace(value)
	if !filepath.IsAbs(value) {
		return "", fmt.Errorf("%s must be an absolute path", name)
	}
	return filepath.Clean(value), nil
}

func optionalName(lookup LookupFunc, name, fallback string) (string, error) {
	value, ok := lookup(name)
	value = strings.TrimSpace(value)
	if !ok || value == "" {
		value = fallback
	}
	if strings.ContainsAny(value, `/\\`) {
		return "", fmt.Errorf("%s must not contain a path separator", name)
	}
	return value, nil
}

// ValidObjectStoreEndpoint reports whether endpoint is a safe value for
// ObjectStorePolicy.Endpoint: empty, meaning use the SDK default for Region,
// or an absolute https:// URL with a nonempty host. A bare scheme such as
// "https://" parses without error but has no host, so a prefix check alone
// would accept it; both Load and the objectstore backend's own constructor
// call this so the rule cannot be bypassed by constructing a Config directly.
func ValidObjectStoreEndpoint(endpoint string) bool {
	if endpoint == "" {
		return true
	}
	parsed, err := url.Parse(endpoint)
	if err != nil {
		return false
	}
	return parsed.Scheme == "https" && parsed.Host != ""
}

func backendValue(lookup LookupFunc, name string) (Backend, error) {
	value, ok := lookup(name)
	value = strings.TrimSpace(value)
	if !ok || value == "" {
		return "", fmt.Errorf("%s is required", name)
	}
	if !backendNamePattern.MatchString(value) {
		return "", fmt.Errorf("%s must be a lowercase backend name", name)
	}
	return Backend(value), nil
}

// backendNamePattern is the shape of a backend name, which is also a metrics
// label value.
var backendNamePattern = regexp.MustCompile(`^[a-z0-9][a-z0-9_.-]{0,63}$`)

// debugVerbosityValue reads the debug backend's log verbosity. An unknown
// value falls back to DebugVerbosityBasic with a warning rather than a hard
// error: this only changes logging, not correctness, so it does not belong
// with the required-value checks that fail Load outright.
func debugVerbosityValue(lookup LookupFunc, name string, warnings *[]string) DebugVerbosity {
	value, ok := lookup(name)
	value = strings.TrimSpace(value)
	if !ok || value == "" {
		return DebugVerbosityBasic
	}
	switch DebugVerbosity(value) {
	case DebugVerbosityBasic, DebugVerbosityDetailed:
		return DebugVerbosity(value)
	default:
		*warnings = append(*warnings, name)
		return DebugVerbosityBasic
	}
}

func valueOrDefault(lookup LookupFunc, name, fallback string) string {
	value, ok := lookup(name)
	if !ok || strings.TrimSpace(value) == "" {
		return fallback
	}
	return value
}

func duration(lookup LookupFunc, name string, fallback, minimum, maximum time.Duration, warnings *[]string) time.Duration {
	value, ok := lookup(name)
	if !ok || strings.TrimSpace(value) == "" {
		return fallback
	}
	parsed, err := time.ParseDuration(strings.TrimSpace(value))
	if err != nil || parsed < minimum || parsed > maximum {
		*warnings = append(*warnings, name)
		return fallback
	}
	return parsed
}

func integer(lookup LookupFunc, name string, fallback, minimum, maximum int, warnings *[]string) int {
	value, ok := lookup(name)
	if !ok || strings.TrimSpace(value) == "" {
		return fallback
	}
	parsed, err := strconv.Atoi(strings.TrimSpace(value))
	if err != nil || parsed < minimum || parsed > maximum {
		*warnings = append(*warnings, name)
		return fallback
	}
	return parsed
}

func boolValue(lookup LookupFunc, name string, fallback bool, warnings *[]string) bool {
	value, ok := lookup(name)
	if !ok || strings.TrimSpace(value) == "" {
		return fallback
	}
	parsed, err := strconv.ParseBool(strings.TrimSpace(value))
	if err != nil {
		*warnings = append(*warnings, name)
		return fallback
	}
	return parsed
}

func floatValue(lookup LookupFunc, name string, fallback, minimum, maximum float64, warnings *[]string) float64 {
	value, ok := lookup(name)
	if !ok || strings.TrimSpace(value) == "" {
		return fallback
	}
	parsed, err := strconv.ParseFloat(strings.TrimSpace(value), 64)
	if err != nil || math.IsNaN(parsed) || math.IsInf(parsed, 0) || parsed < minimum || parsed > maximum {
		*warnings = append(*warnings, name)
		return fallback
	}
	return parsed
}
