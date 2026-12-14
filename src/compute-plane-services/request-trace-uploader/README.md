# request-trace-uploader

`request-trace-uploader` is the NVCF sidecar for Dynamo request tracing.
Dynamo calls the captured objects `RequestTraceRecord` values. The records that
contain input and output payloads have event type `request_payload`.

The minimum supported Dynamo version is v1.4.0. That version writes every
record type to one rolling `.jsonl.gz` segment family, so records are
classified by their `event_type` field rather than by filename. Dynamo v1.3.x
emitted a separate `AuditRecord` type to its own file family and is not
supported.

This service discovers only closed segments. The highest indexed segment
remains owned by the Dynamo writer.

## How it works

`service.Uploader` runs the pipeline against a journal kept on the spool
volume, so every step survives a restart.

1. Startup: once the settings load and the backend is built, health
   answers at once and reports not ready; before that nothing listens on
   the health port. Run as a sidecar, the uploader container should have no
   probe: its pod is ready only when every container is. The uploader
   takes the spool lock, waiting up to the drain timeout plus 10 seconds for
   an earlier uploader. It loads the journal, repairs what a crash left, and
   reports ready. Files another uploader left on the spool stay where they
   are. A journal entry whose source it cannot identify keeps the process
   live and not ready until an operator acts. A missing or unreadable
   secrets file is not a startup error: the uploader starts, logs a
   warning, and the backend waits for the file at each call, as it does
   when the file goes away at runtime, so intake and the spool bounds keep
   running. That holds for a backend that reads the file at each call; the
   bundled `objectstore` backend reads its credentials once when it is
   built, so it still needs the file at startup and counts a missing one
   under `startup_failures` reason `backend`. Any other startup error, such as an invalid setting or a
   directory it cannot create, does not end the process either: the uploader logs it, uploads
   nothing, and tries again after 10 seconds, doubling up to 5 minutes. As a
   sidecar, an exiting container would make the whole pod unready. Each
   failed attempt adds one to `startup_failures`, so an alert on its
   increase finds a stuck uploader; the metrics export starts before the
   uploader settings load, so a refused setting is counted too.
2. Intake: each closed segment is fingerprinted (SHA-256) and recorded
   before it is read. The highest indexed segment is never read or deleted.
   Up to `REQUEST_TRACE_UPLOADER_PREPARE_WORKERS` segments are prepared at
   once (default one). Results are recorded in spool order whatever order
   they finish in, and a crash mid-prepare leaves each unfinished segment to
   be prepared again from its source. Lines longer than 16 MiB share
   `REQUEST_TRACE_UPLOADER_PREPARE_MEMORY_BYTES` at five times their size:
   a prepare whose line does not fit waits, counted in
   `prepare_memory_waits`, and the line that started first never waits, so
   one line larger than the budget is still read. Each prepare also uses a
   fixed amount for buffers and shorter lines, which depends on the format
   writer.
3. Record handling: suppression, then redaction, then the backend's format
   writer. A backend chooses its transport format by implementing
   `format.Factory` on its client; a backend that takes gzip JSON lines on
   one destination gets the default writer. An unsent transport prepared
   under other record settings, or under an earlier redaction version, is
   prepared again from its source.
4. Batching: prepared segments are grouped per destination within the
   backend's file and byte limits, and lanes are flushed every pass. While
   intake is preparing a backlog, each batch that fills up is submitted at
   once, beside intake, so uploads overlap preparing; a batch that is not
   full waits for the end of the pass. A batch is recorded before the
   backend is called, and a returned job id is saved before the error is
   looked at. `REQUEST_TRACE_UPLOADER_LANE_CONCURRENCY` allows different
   destinations to upload concurrently, including retries and drain rounds.
   Each destination still sends one batch at a time. Eviction, give-up,
   reprepare and Close wait for all uploads in the round to finish.
5. Polling: one loop polls every open job on the status interval. A job is
   pending, succeeded, failed or not found. A job with a saved id is polled,
   never submitted again under that id. A job whose status cannot be read or
   is not one the core knows, or that is still pending while the pending job
   limit is off, past the max job age, is kept as stranded and polled less
   often; a job the backend has no record of is kept as stranded
   at once. A job that failed in a way that may still have landed (class
   `uncertain`, such as an upload the destination could not confirm), or
   that stayed pending past the pending job limit, has its work sent again
   once as a new job, counted in `submits_ambiguous` as a possible
   duplicate. Work sent again this way goes in a job of its own, so a second
   such failure strands only that work, never a segment sent for the first
   time with it. Resends are counted per destination, so a resend to one
   destination never counts against the segment's other destinations. A
   resend that an older version counted, which kept one count per segment,
   names no destination and counts against every destination: after an
   upgrade, a segment sent again to one destination is stranded, not sent
   again, when a job for another destination fails this way, and an
   operator can release it. Stranded jobs also get bounded automatic
   releases after a wait when a fresh status is failed or not found; see
   [Stranded jobs](#stranded-jobs). A status the core does not know is counted
   in `job_status_unknown` and polled again until the max job age.
6. Cleanup: after success, transports are deleted, the source is re-hashed
   if its size or modification time changed, and only then deleted. A source
   name that no longer holds a regular file is kept. A backend that does not
   export, such as `debug` or a dry run, never deletes a source; after a
   restart under a backend that exports, that source is prepared and sent
   again. A cleanup round reads the spool's highest index once per segment
   family, not once per deletion.
7. Shutdown: on SIGTERM the uploader turns not ready and lets work in
   progress finish. The frontend keeps serving, and writing segments, for a
   while after the pod starts to stop, so the uploader keeps reading and
   submitting each segment that closes, and sending again what is due,
   every second, until the minimum wait has passed since SIGTERM and the
   active segments have not changed for the quiet window. A pause in
   traffic during the minimum wait does not end it. Polling and the spool
   check keep their intervals meanwhile. It stops waiting one quiet window
   before the drain timeout, stops any submit or poll still running then,
   leaving the remaining budget for delivery. The same drain loop keeps
   taking closed segments, submitting prepared work, retrying when due,
   polling and cleaning up until no work can progress before the full drain
   timeout, or that timeout expires. Polling keeps its status interval, with
   one last poll just before the deadline. The spool check keeps running
   throughout delivery. Prepared work, retries and holds that end before
   the deadline, unconfirmed jobs and closed files not yet prepared keep
   the drain running. Retained batches, stranded jobs and retries or holds
   beyond the deadline do not delay shutdown. Retry and
   ambiguous-submit policies remain unchanged. Active files are never read.
   An extension's listener stops taking requests at SIGTERM. Its last spool
   flush runs beside the drain. The drain takes another intake after that
   flush completes, so its records can be submitted and retried too. An
   idle spool exits once the quiet and minimum waits and extension flush
   finish. Work left at the deadline stays in the journal for the next
   start. The log line `drain stopped waiting for the spool to go quiet`
   says why the wait ended: `quiet`, `deadline`, or `cut_short` when a step
   in progress used up the drain timeout.
8. Spool bounds: every 10 seconds, apart from scan passes so a long prepare
   or upload never delays it, the uploader measures the spool, updates the
   spool gauges, and deletes quarantine entries older than 7 days, then the
   oldest entries until quarantine is under 20% of the spool. A reject
   artifact still being written is left alone, but counts toward that share.
   If the spool is still above the high watermark (85% by default), segments
   are not deleted then: intake deletes them at its next segment boundary or
   when it ends, once every running prepare is recorded, or at the start of
   the next pass, so no segment is deleted while one is being prepared. The
   eviction policy deletes data until the spool is down to the low watermark
   (75% by default): by default quarantine first, then the oldest closed
   segments that are in no batch. A segment that every other destination
   confirmed while one destination is held, or since its hold ended with
   no job in it confirmed, is a candidate too: that destination stops
   retrying it without a confirmation, and only that destination can miss it.
   On a backend that is safe to resubmit to, a submit whose outcome was
   uncertain is only retried, so that destination may already have the
   segment. Between the two watermarks nothing is
   deleted, so deletion is a backstop for a nearly full spool. A segment in
   a batch that may have been sent, and the active segment, are never
   deleted. Preparing pauses while the spool is above the high watermark,
   while free space is under 512 MiB or twice the next segment's size, or
   while 16 prepared segments, or the batch segment setting if larger, wait
   for a batch; prepared work is still sent. Segments being prepared count
   toward free space. While full batches are sent during a backlog, intake
   waits at that bound for the next batch instead of stopping. Every
   deletion is counted in `segments_evicted`, `quarantine_evicted` or
   `segments_given_up`.
   On a small spool the free-space floor is lower: at most half of what
   the high watermark leaves free, 7.5% of the spool at the default 85%, so
   a spool that relief brings back down can prepare again. Below about
   3.3 GiB, 15% is under 512 MiB (154 MiB on a 1 GiB spool), and at the
   high watermark it is all the room left for Dynamo's active segment and
   the transport being written: if they outgrow it, an emptyDir goes over
   its size limit and the kubelet evicts the pod. Fullness is measured on
   the whole filesystem that holds the spool. On a disk shared with other
   data, such as an emptyDir on the node's disk, that data counts too and
   the emptyDir's size limit is not seen, so the pod can be evicted for
   going over the limit before the spool looks full. Set
   `REQUEST_TRACE_UPLOADER_SPOOL_BUDGET_BYTES` to the spool's emptyDir
   `sizeLimit` or its PVC size: the space the files and directories under
   the source, state and quarantine directories take on disk, counted in
   blocks as the kubelet counts an emptyDir, is then measured against that
   budget as well.
   Deletion starts when either the budget or the filesystem is above its
   high watermark and frees each of those down to its own low watermark;
   one only between its watermarks sets nothing. Free space is the least
   of the two, and quarantine's share and the floor are of the smaller.
   The spool and quarantine settings below change these bounds.

Faults follow `internal/retry`: auth failures and outages hold every submit
without moving a segment; a segment fault quarantines that segment after a
batch is split to find it. A call the uploader stopped itself, such as a
create the shutdown drain cut off, follows the configured retry or
retention policy but never counts toward a segment's quarantine. With several destinations, each one correlates
its own faults: when only one destination fails alike on several segments,
only that destination is held, the others keep sending, and its backlog is
sent once it recovers; a source is deleted when every destination has
confirmed it. If the spool fills before then, the held destination gives
up its oldest segments that the others confirmed, so the others keep
sending for the whole outage. When every destination is held, or the fault is auth or names
the whole backend, every submit is held. After `REQUEST_TRACE_UPLOADER_QUARANTINE_TRIP`
segments are quarantined in a row, a breaker stops intake and counts
`quarantine_tripped`. Segments already prepared are still submitted,
polled and cleaned up. After
`REQUEST_TRACE_UPLOADER_QUARANTINE_RESUME` intake reads new
segments again, counts `quarantine_resumed`, and starts a fresh run, so a
fault that is still there trips the breaker again. A success ends a run
but does not close a tripped breaker. A backend that records its own metrics implements
`telemetry.Receiver` and gets the shared recorder. This binary exports
metrics, logs and traces over OTLP, each when its endpoint is set (see
Metrics, Logs and Traces below); a distribution can pass its own recorder
in `service.Options.Metrics` and its own tracer in `service.Options.Tracer`.

## Metrics

Metrics are pushed over OTLP to the workload's collector. There is no scrape
endpoint. Two settings configure the export, and no other
`OTEL_EXPORTER_OTLP_*` variable changes it:

- `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT`: the collector URL, `http` or
  `https`, used as given. For `http/protobuf` include the path, usually
  `/v1/metrics`. Unset turns the export off.
- `OTEL_EXPORTER_OTLP_METRICS_PROTOCOL`: `grpc`, `http`, or `http/protobuf`.
  Required when the endpoint is set.

`OTEL_EXPORTER_OTLP_ENDPOINT` is never used as a fallback.

The exported resource reads the standard `OTEL_RESOURCE_ATTRIBUTES` and
`OTEL_SERVICE_NAME`. The chart sets the function and pod identity through
them, so the collector can tell producers apart; `service.name` defaults to
`request-trace-uploader`.

Every instrument is named `dynamo.request_trace.<name>`, carries a `backend`
attribute, and uses only bounded attributes; counters start at zero.

Every datapoint also carries a `pod` attribute, so series from the pods of
one function stay apart even when the collector does not copy resource
attributes onto datapoints. Its value is the `k8s.pod.name` resource
attribute when set, else `HOSTNAME`, read once at startup. With neither,
there is no `pod` attribute. A set value that is not a short lowercase
token is left out rather than changed, and a warning that does not quote
it is logged.

Rate, errors and duration of the export path:

- `uploads` (`status`): jobs that finished, `success` or `failure`.
- `records_uploaded` (`dynamo_request_trace_records_uploaded_total`): records counted once per segment when all its destinations have confirmed; includes suppressed stubs and excludes dropped or unreadable lines. Diagnostic or dry-run backends count confirmations just as `uploads_total` does.
- `segments_given_up` (`destination`): segments a held destination stopped retrying without a confirmation, to free the spool, after every other destination confirmed them; that destination may or may not have them, and their records are not counted in `records_uploaded`. Set to zero per destination at startup for a backend with several destinations.
- `upload.duration` (`status`), seconds: one backend submit call, `success`
  when it returned a job id and no error.
- `prepare_duration`, seconds: preparing one segment, from opening the
  format writer through reading, suppression, redaction and writing the
  transport.
- `confirm_latency`, seconds: from a job's submit to its confirmation.
- `export_latency`, seconds: from a segment's discovery to the confirmation
  of its export, once per segment.
- `records_received` (`record_type`): every line read from a segment, by
  Dynamo v1.4.0 event type, or `unknown` for an unparseable line, an older
  release's record, or an event type this build does not know.

- `uploads_in_flight` (`dynamo.request_trace.uploads_in_flight`): active backend Submit
  calls, excluding budget and hold waits. Preinitialized to zero. The ready
  log includes `lane_concurrency` to show the configured limit.
- `open_file_age`, seconds: estimated oldest wait across nonempty active
  files, including each configured prefix and tied highest indices. The
  first observed modification time is retained across appends. Empty,
  removed, replaced, truncated, or rolled files reset their observation;
  no qualifying files reports zero. Only file metadata is inspected.
  The gauge starts at zero and refreshes with the spool gauges, including
  the independent 10-second spool check. Failed metadata scans preserve
  the last value and log a warning. The existing `oldest_pending_age`
  continues to cover closed segments only, measuring age from each file's
  last modification time recorded at discovery, not its oldest record.

  This is an estimate: on restart, an existing file's last-write time can
  understate the age of its oldest record. Nonzero size can include gzip
  headers or a partial record. Truncation followed by regrowth between
  checks can be missed. No record timestamp is read.

  Add an `Oldest open-file age (estimate)` seconds panel beside closed
  pending age. With conventional Prometheus translation, use
  `max by (backend, pod) (dynamo_request_trace_open_file_age_seconds)`
  with the dashboard's workload filters. Use max across pods, never sum.
  An example alert for a segment that stays open too long is greater than
  900 seconds for 5 minutes; tune it to the expected rollover interval.
  On rollover, `open_file_age` moves to the new active file, while
  `oldest_pending_age` measures the closed file from its last modification
  time. A final append before rollover can make both gauges fall while old
  records still wait, so this alert does not bound record delivery time.
  OTLP names the gauge
  `dynamo.request_trace.open_file_age` with unit `s`; collector naming can
  vary. Missing telemetry needs a separate alert. This signal observes
  waiting data and does not upload the active file.

- `jobs_auto_released` (`status`): counts only successful automatic release
  calls, once per batch. A release with failed member writes is not counted,
  even when settlement or recovery later finishes it. `failed` and `not_found`
  both start at zero. The OTLP name is `dynamo.request_trace.jobs_auto_released`.
- `jobs_stranded_needs_operator`: batches still stranded more than the
  automatic-release wait plus one hour from their strand time. It starts
  at zero and is recomputed from the journal. Eligible batches waiting for
  admission get a further one-hour grace period; see below. The OTLP name is
  `dynamo.request_trace.jobs_stranded_needs_operator`. Alert above zero
  for 15 minutes; see [Stranded jobs](#stranded-jobs).
- `oldest_job_age` (`status`), seconds: the age, from its submit, of the
  oldest job with an id: `submitted` for a job still waiting for an
  outcome, `stranded` for a job awaiting release or a late success. Each is
  zero when there is none, and both are set from the first poll at startup. A
  `submitted` age well past the pending job limit, or any `stranded` age,
  names a stuck job that `oldest_pending_age` shows only as rising. A
  stranded job's failed status is not counted again in `uploads` on each
  poll.
- `uptime`, seconds: time since the uploader became ready, refreshed on the
  spool check interval. It is absent while startup has not succeeded.
- `startup_failures` (`reason`): startup attempts that failed and will be
  retried: `config` (a refused setting), `backend`, `spool` (directories,
  lock, journal), or `other`. Until the
  uploader settings load, the `backend` attribute is the named backend if
  this build links it, else `unknown`.
  It is counted only once the metrics exporter is running, so an invalid
  metrics setting, or no metrics endpoint, counts nothing; the error is
  still logged on every attempt.
- `backend_calls` (`operation`, `status`) and `backend_call.duration`
  (`operation`, `status`), seconds: each HTTP call a backend makes through
  the transport the core hands it (see Traces), by the operation the
  backend names and the status class (`2xx` to `5xx`, or `error` when no
  response came back).
- `segments_held`: prepares stopped because a linked module's media
  decision was not ready. The segment stays unread and is prepared again on
  a later pass; the drain decides without holding. Always zero without an
  extension.
- `extra_listener_failures`: times an extension's second HTTP listener
  could not serve. The uploader keeps running without it.
- `extra_listener_requests` (`status`) and
  `extra_listener_request.duration` (`status`), seconds: each request on an
  extension's second listener by status class (`1xx` to `5xx`, or `error`
  when the handler panicked, or returned without writing anything once the
  listener's part of the drain timeout ran out and it began closing its
  connections), including the `503` a request gets until the uploader
  holds the spool, while it cannot start, and after SIGTERM until the
  listener closes. A request whose handler takes over the connection
  before sending a status, and then returns without a panic, is not
  counted.

`prepare_duration`, `backend_call.duration` and
`extra_listener_request.duration` buckets run from 5 ms to 1 hour; the
other durations run from 50 ms to 24 hours. Metrics are pushed
every 60 seconds and once more after the shutdown drain. A failed export
never blocks an upload or changes readiness.

## Logs

Every log line is one JSON object on stderr. When they are known, each line
carries the workload's identity: `function_id` and `function_version_id`
from `NVCF_FUNCTION_ID` and `NVCF_FUNCTION_VERSION_ID`, or from
`nvcf.function.id` and `nvcf.function.version.id` in
`OTEL_RESOURCE_ATTRIBUTES`, and `pod` and `cluster` from `k8s.pod.name` and
`k8s.cluster.name` there. Lines name segments and batches by their local
number or short id. When the backend declares its ids safe to log
(`backend.LogSafeReceipts`), the submit and confirm lines also carry `job`,
the id the backend returned for the batch's job, so a batch can be
followed into the backend. `objectstore` does not: its ids are object
keys built from configuration. Lines never carry credentials, record payloads, NCA ids,
request ids or local file paths; a backend fault is logged by its class,
scope and reason.

The same records also go to the collector over OTLP when its endpoint is
set, with the shared resource instead of the identity fields. The resource
carries the same identity: `nvcf.function.id` and
`nvcf.function.version.id` from the NVCF function variables when they are
set, as on the local lines, and the rest of `OTEL_RESOURCE_ATTRIBUTES`:

- `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT` and `OTEL_EXPORTER_OTLP_LOGS_PROTOCOL`:
  as for metrics. Unset turns OTLP logs off; the JSON lines stay.

## Traces

Spans go to the collector over OTLP when its endpoint is set:

- `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` and
  `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL`: as for metrics. Unset turns traces
  off.

The pipeline makes one span per step: `request-trace-uploader.prepare` for
one segment, `request-trace-uploader.submit` for one backend submit, and
`request-trace-uploader.poll` for one job status read. With more than one
prepare worker, a prepare span ends when its result is recorded, in spool
order, so it can include time spent waiting for an earlier segment. Spans
carry only `backend`, an outcome `status`, and a fault's `class`, `scope`
and `reason`; a failure sets the error status with the reason as its
description and never records error text. Every span is sampled.

A backend that calls its destination over HTTP implements
`telemetry.TransportReceiver` and wraps each HTTP client's transport with
the function it receives, naming the operation, such as `submit` or
`status`. Each call is then a `request-trace-uploader.backend_call` client
span, a child of the step that made it, carries the W3C trace context, and
is counted in `backend_calls` and `backend_call.duration`. The `objectstore`
backend routes every store call through it, as operation `upload`, keeping
its redirect check and TLS settings. Each request on an extension's
listener is a `request-trace-uploader.extension_request` server span, a
child of the sender's W3C trace context, which the handler's request
context carries; its `status` is the class `extra_listener_requests` uses,
with the error status for `5xx` and `error`. It keeps only the sender's
trace and parent ids, not its `tracestate`, and records no panic text. Batch and queue sizes are
fixed, so an `OTEL_BSP_*` or `OTEL_BLRP_*` variable cannot change them.

## Stranded jobs

A stranded job stays pinned with its segments. It is polled every 30
minutes. It also gets a status read when its automatic-release wait ends,
unless drain, a hold or pacing blocks admission. By default, after one hour
from the durable strand time, a fresh `failed` or `not_found` status can
release it for another send. Pending, unreadable and unknown statuses do
not release it. A late success still confirms it.

Automatic release uses the existing per-destination resend count. Every
member must have a count at most `STRANDED_AUTO_RELEASES` (default 3).
For a nonzero setting N, this allows up to N + 1 resends per segment and
destination in total. With N = 3, a job resent once automatically before
its first strand gets three automatic releases. A job stranded directly
with resend count zero gets four. Direct strands include immediate
`not_found`, unreadable or unknown status past `MAX_JOB_AGE`, and pending
past `MAX_JOB_AGE` when the pending job limit is off.

Operator releases and legacy resends use the same allowance and can leave
fewer automatic tries. Operator releases can exceed the automatic limit.
Each release increments every member's count, and each member is then sent
as a solo job. The count and the wait survive restart without a journal
schema change. Set
`REQUEST_TRACE_UPLOADER_STRANDED_AUTO_RELEASES=0` for the earlier behavior.

This bounds automatic releases, not total jobs or duplicates. An uncertain
create with no receipt can still resubmit without consuming this allowance.
Earlier receipts are no longer polled after release. An earlier pending
job may land later, and a failed upload may already have landed. Use batch
and segment identities to join receipts and identify duplicates.

Release transitions are limited per uploader to
`REQUEST_TRACE_UPLOADER_CREATES_PER_MINUTE` member segments in a rolling
minute. A batch of M members uses M slots. An empty window admits one whole
batch even if M exceeds the budget; other batches wait for room. A deferred
batch stays stranded and is tried on the next poll. Both backend-wide and
destination holds block release. Every unblock makes one fresh status read,
and releases only if that read is eligible. Reads taken before the block are
not reused. A pending, unreadable or unknown result returns to the normal
30-minute status cadence; blocked work does not cause a status call every
round. A failed release write waits 30 minutes before another attempt. This
does not reserve create capacity. Released segments compete with fresh work
and may be evicted by the disk guard or given up on a held destination
before submission, counted by the existing loss counters. Batches already
past the wait on upgrade are eligible at the first poll, subject to this
pace. No automatic release occurs during drain; the next start can release
it.

A WARN strand line reports whether automatic release remains possible.
Release lines carry the whole batch id, segment count and resend count,
with no job id. Each visible release counts once in `submits_ambiguous`,
even if member writes need settlement. `jobs_auto_released` counts once
per batch only when the release call succeeds.

Alert on `jobs_stranded_needs_operator > 0` for 15 minutes. The gauge counts
batches still stranded more than the configured wait plus one hour after
their strand time, including exhausted allowance, pending or unreadable
status, and release-write failures. Eligible batches waiting for admission
get one hour from when the batch is first seen past its wait, regardless of
its status at that time. This lets an old backlog drain at the configured
pace after upgrade without immediately alerting. Any ineligible status read
revokes the exemption. Once the batch is past the gauge cutoff, an
ineligible read ends the exemption for good; later eligible reads cannot
hide it again. Subsequent polls do not extend the grace period. The grace
period is local to the process and starts again after restart. The gauge
clears when those batches leave Stranded. `oldest_job_age` still measures
time since submission; it is not the automatic-release alert clock.

To send a stranded batch's work once more, run the `release-stranded`
command of the uploader binary in the uploader container. It reads the
container's configuration, writes a request into the state directory, and
returns; the running uploader applies it at its next poll, logs each batch
it releases, and removes the request:

```sh
kubectl exec <pod> -c <uploader container> -- /usr/bin/request-trace-uploader release-stranded <batch-id>...
kubectl exec <pod> -c <uploader container> -- /usr/bin/request-trace-uploader release-stranded --all
```

Use the entrypoint of the image you run. The image built from `cmd/` in
this module places the binary at `/request-trace-uploader`. Each released
batch is counted in `submits_ambiguous`, and its segments are sent alone.
Release only a batch whose records are known not to have landed, or accept
the duplicates: a stranded job may have landed, and a job that was still
pending may land later. A batch that is not stranded, such as one already
released, is left as it is, so repeating a request is safe. A request for
all stranded batches is fixed to the batches stranded when the uploader
first applies it, so a batch stranded later is never released by it.

## Shutdown

After the shutdown drain, spans, metrics and logs are exported once more,
together within 5 seconds, so the pod's grace period must cover the drain
timeout plus 5 seconds. Each OTLP signal is configured on its own: an
endpoint without its protocol stops startup, and each signal's export runs
in the background, so a collector that is down costs telemetry, never an
upload or readiness.

The `backend` package defines the export destination contract and a registry.
Submit and status are separate operations so a slow confirmation cannot block
other segments. Backends register themselves from an init function, so a build
links only the backends it imports. This binary links `debug` and
`objectstore`. A distribution that needs another backend imports it in its own
`main`, starts through `runner`, and reuses the `config`, `backend`, `format`,
`telemetry`, `telemetry/otlp`, and `service` packages from this module.

A distribution can also add a `service.Extension` with
`runner.WithExtension`, built on every startup attempt with a context that
ends when that attempt returns, after its drain. A stop request does not
end that context, so the build must return promptly and not wait on it,
as a backend's construction does. This binary adds none. An extension can
set any of:

- `Media`: a `transform.MediaConfig` whose decider decides each record that
  suppression leaves whole. Media whose exact digest the decision covers,
  in an allowed modality, stays inline; audio and video never do. The rest
  is redacted with a reason. A record with kept media has its own size
  limit, and a longer one is written with all media redacted, as is one
  that an extension's attachment takes past the row limit. A decision
  that is not ready holds its segment (see `segments_held`). A decision's
  `Done` runs after the journal records the segment as prepared or empty,
  once per recorded preparation. A segment whose source is still there can
  be prepared again later, as after a settings or backend change before it
  was sent, and `Done` runs again then; an effect that must happen once
  keys on an id from the record, such as the request id.
- `Addr` and `Handler`: a second HTTP listener. Its handler is reached
  only while the uploader holds the spool and is not stopping: a request
  that arrives before the spool is open, while it cannot be opened, or
  after SIGTERM gets `503`, and the listener closes soon after SIGTERM. So
  with `Spool` set, a flush follows every request the handler takes. On a
  normal start that wait is milliseconds; it is longer while another
  uploader holds the spool lock. At SIGTERM, requests in flight get
  the first half of the drain timeout, or up to the drain wait's cutoff
  one quiet window before the drain timeout when that is sooner, while
  work in progress finishes and the drain waits for the spool to go quiet
  apart from them; one still running then is cut off and must return
  promptly: it gets up to a second, less when little of the listener's
  half is left, and what it adds after that is not flushed. A handler
  that took its connection over is waited for too, within that half. The
  final spool flush follows without waiting for a backend call in progress
  or for the spool to go quiet. The drain takes another intake after the
  flush completes before it may finish. A
  handler that panics has its connection closed, unless it took the connection over; the uploader logs only the
  panic's type (its kind for a type with no name), never its value or a
  stack trace, and logs nothing for `http.ErrAbortHandler`. A `2xx` means a flush will run, not that the
  data is on disk: a crash before the next flush, or a flush that fails,
  can lose it.
- `UngatedPaths`: request paths on that listener, matched exactly, served
  apart from the rules above, for a callback that must stay reachable
  while the uploader starts and drains. A request on one reaches the
  handler from the start of the run until it returns, whether or not the
  spool is held or SIGTERM has come, and is not waited for before the
  final flush. One still running at the end is cut off within what is
  left of the drain timeout, so the pod's grace period still covers the
  drain timeout plus 5 seconds. Nothing flushes what such a handler takes,
  so it must not write to the spool. Its requests are counted and traced
  as the others are. With ungated paths, a request on another path that
  is still running at the listener's deadline has its connection closed,
  as when the listener closes. Each path starts with `/` and appears once.
- `Spool` and `SidePrefixes`: side files written to the spool, swept once
  after the spool lock is held and flushed on their own interval and once
  at shutdown. A periodic flush still running when the listener stops is
  cut off, so the last flush keeps its time; a task should keep what a
  cut-off flush did not write. A task that implements
  `service.FinalFlusher` gets `FinalFlush` in place of that last flush,
  and nothing after it, so it knows no flush follows. What it still holds
  then, such as after a failed final write, or takes later from a handler
  that outlived the listener, is not written, and the task should count
  it in its own metric. A count the task makes before `FinalFlush`
  returns comes before the final metrics export. A count for a record that arrives
  later is best effort: that handler can outlive `Run`, so its count can
  miss the final export, or never be made if the process exits first. A
  failed sweep or flush is logged by the
  error's type and any system error it wraps, never its text. Each side
  prefix is a family of complete files, shipped and evicted like closed
  segments.

`runner.WithSettings` declares the setting names an extension reads, so
strict loading accepts them, and `telemetry.Register` adds its metric
instruments before the catalog is first read, within the same label rules
and 64 series per instrument.

## Configuration

Required:

- `REQUEST_TRACE_UPLOADER_SOURCE_DIR`: absolute directory containing segments
- `REQUEST_TRACE_UPLOADER_BACKEND`: a backend linked into the build, such as
  `objectstore` or `debug` in this binary

Optional, with defaults:

- `REQUEST_TRACE_UPLOADER_SEGMENT_PREFIX`: default `request-trace`
- `REQUEST_TRACE_UPLOADER_SECRETS_FILE`: default `/var/secrets/secrets.json`
- `REQUEST_TRACE_UPLOADER_STATE_DIR`: default under the source directory
- `REQUEST_TRACE_UPLOADER_QUARANTINE_DIR`: default under the source directory
- `HEALTH_ADDR`: default `:8011`
- `REQUEST_TRACE_UPLOADER_SCAN_INTERVAL`: default `30s`
- `REQUEST_TRACE_UPLOADER_ATTEMPT_TIMEOUT`: default `30s`; bounds each backend
  job status call
- `REQUEST_TRACE_UPLOADER_OPERATION_TIMEOUT`: default `90s`; validated, not
  applied: a submit has no core deadline, and an upload deadline belongs to
  the backend. The objectstore backend bounds the wait for the response
  headers once the object is sent, not the upload itself; debug reads locally
- `REQUEST_TRACE_UPLOADER_MAX_RETRIES`: default `2`
- `REQUEST_TRACE_UPLOADER_RETRY_INITIAL_BACKOFF`: default `100ms`
- `REQUEST_TRACE_UPLOADER_RETRY_MAX_BACKOFF`: default `15s`
- `REQUEST_TRACE_UPLOADER_RETRY_MULTIPLIER`: default `2.0`
- `REQUEST_TRACE_UPLOADER_AUDIT_PREFIX`: a second segment family on the same
  spool; default none
- `REQUEST_TRACE_UPLOADER_REDACT_MULTIMODAL`: default `true`
- `REQUEST_TRACE_UPLOADER_DRAIN_TIMEOUT`: shutdown drain after SIGTERM;
  default `60s`, `0s` for none, at most `1h`. Set it to fit the pod's grace
  period.
- `REQUEST_TRACE_UPLOADER_DRAIN_QUIET`: how long the active segments must
  stay unchanged before the shutdown drain may finish; default
  `10s`, or half the drain timeout when that is shorter. A value that is set
  must be `0s`, which skips waiting for quiet, or shorter than the drain
  timeout. Pending delivery still uses the remaining drain budget.
- `REQUEST_TRACE_UPLOADER_DRAIN_MIN_WAIT`: how long after SIGTERM the
  shutdown drain keeps taking segments before a quiet spool may end it;
  default `0s`. Set it to how long the frontend keeps writing after the pod
  starts to stop, such as its preStop delay plus its graceful shutdown
  window. A value above `0s` needs the quiet window above `0s`, and the
  minimum wait plus the quiet window must fit within the drain timeout, or
  startup fails.
- `REQUEST_TRACE_UPLOADER_MAX_JOB_AGE`: how long a job that has an id may
  stay unresolved, with a status that cannot be read or is unknown, before
  it is reported stranded; default `6h`, from `1m` to `168h`. A stranded job
  is kept and polled less often. A job still pending reaches the pending job
  limit first and is handled there; only with that limit off is a pending
  job stranded at the max job age.
- `REQUEST_TRACE_UPLOADER_STRANDED_AUTO_RELEASES`: default `3`, from `0`
  to `10`; `0` disables automatic releases. A nonzero N allows automatic
  release while the per-destination resend count is at most N, for up to
  N + 1 resends in total. At the default, a job with one earlier resend gets
  three automatic releases; a direct strand with count zero gets four.
  Existing resend history consumes the allowance; see
  [Stranded jobs](#stranded-jobs).
- `REQUEST_TRACE_UPLOADER_STRANDED_AUTO_RELEASE_WAIT`: default `1h`, from
  `1m` to `24h`, measured from the batch's strand time. A duration needs
  a unit. Invalid values for either setting stop startup. Both names need
  uploader 0.1.7 or later; older images reject unknown settings. Charts with
  a fixed environment list use the defaults until they forward these names.
- `REQUEST_TRACE_UPLOADER_PENDING_JOB_LIMIT`: how long a job may stay pending
  before it is treated as a job that may have landed: its work is sent again
  once as a new job, counted in `submits_ambiguous`, and a job whose work was
  already sent again once is stranded instead. Default `30m`; `0s` turns it
  off; otherwise from `1m` to `168h` and below the max job age, or startup
  fails. Unset with a max job age of `30m` or less, it is off. With the limit
  on, the max job age strands only jobs whose status cannot be read or is
  unknown. A job that was only slow and lands after the limit is a duplicate.
- `REQUEST_TRACE_UPLOADER_QUARANTINE_TRIP`: how many segments quarantined
  in a row stop intake; default `5`, from `1` to `1000`
- `REQUEST_TRACE_UPLOADER_QUARANTINE_RESUME`: how long intake stays stopped
  after a trip before it reads new segments again; default `1h`, from `1m`
  to `24h`
- `REQUEST_TRACE_UPLOADER_QUARANTINE_MAX_AGE`: how long a quarantined entry
  is kept; default `168h` (7 days), from `1m` to `720h` (30 days)
- `REQUEST_TRACE_UPLOADER_QUARANTINE_MAX_FRACTION`: the largest share of the
  spool quarantine may hold; default `0.2`, above `0` and at most `1`
- `REQUEST_TRACE_UPLOADER_SPOOL_CHECK_INTERVAL`: how often the spool is
  measured and quarantine bounded, apart from scans; default `10s`, from `1s`
  to `1h`
- `REQUEST_TRACE_UPLOADER_SPOOL_HIGH_WATERMARK`: the used share of the spool
  above which preparing pauses and the eviction policy deletes data; default
  `0.85`, above `0` and below `1`
- `REQUEST_TRACE_UPLOADER_SPOOL_LOW_WATERMARK`: the used share the eviction
  policy frees the spool down to; default `0.75`, above `0` and below the
  high watermark. Set it too when lowering the high watermark to `0.75` or
  below.
- `REQUEST_TRACE_UPLOADER_SPOOL_EVICTION_POLICY`: what is deleted above the
  high watermark: `quarantine-then-oldest` (default), `oldest` (closed
  segments only, quarantine kept), or `none` (nothing deleted; preparing
  pauses until space frees up)
- `REQUEST_TRACE_UPLOADER_SPOOL_MIN_FREE_BYTES`: free space preparing leaves
  for the writer; default `536870912` (512 MiB), from `0` to
  `1099511627776` (1 TiB)
- `REQUEST_TRACE_UPLOADER_STATUS_INTERVAL`: how often every open job is
  polled, whatever the backend; default `30s`, from `1s` to `1h`
- `REQUEST_TRACE_UPLOADER_BATCH_MAX_SEGMENTS`: the most segments in one
  upload batch; default `16` or the backend's file limit per job if lower,
  from `1` to `500`. A value above the backend's limit stops startup.
  `objectstore` and `debug` take one file per job, so they accept only `1`,
  which changes nothing; leave it unset for them.
- `REQUEST_TRACE_UPLOADER_BATCH_MAX_BYTES`: the most transport bytes in one
  upload batch, as whole bytes with no unit; default `1073741824` (1 GiB)
  or the backend's batch limit if lower, from `1048576` (1 MiB) to
  `17179869184` (16 GiB). A value above the backend's batch limit stops
  startup. A segment whose transport alone is larger is quarantined. On a
  backend that sends one segment per job, such as `objectstore` and
  `debug`, this is only the largest transport accepted; `objectstore` also
  takes no object over 5 GiB.
- `REQUEST_TRACE_UPLOADER_CREATES_PER_MINUTE`: how many backend jobs one
  pod may create per minute; default `30`, from `1` to `600`
- `REQUEST_TRACE_UPLOADER_LANE_CONCURRENCY`: how many destinations may upload
  concurrently in one pod; default `1`, from `1` to `16`. Set `2` to overlap
  uploads to two tables. All destinations share the same create budget and
  burst. Values above `1` require the backend capability
  `ConcurrentDestinations`; startup fails if it is absent. Backend authors
  must validate concurrent Submit calls for different destinations. More lanes
  can increase network and memory use.
- `REQUEST_TRACE_UPLOADER_CREATE_BURST`: how many creates may start back to
  back after the budget was idle; default `1`, from `1` to `100`
- `REQUEST_TRACE_UPLOADER_SEGMENT_SCOPE_FAILURES`: how many failures of one
  segment, while other segments succeed, quarantine it; default `5`, from
  `2` to `100`. At `1` a fault of the whole destination would quarantine
  healthy segments instead of holding.
- `REQUEST_TRACE_UPLOADER_UNCONFIRMED_RESENDS`: on a backend that cannot
  take a resend safely, how many times a submit that got no job id and that
  the destination could not confirm is sent again before the work is
  quarantined, a batch being split first; default `2`, from `0` to `10`.
  Each resend may land a duplicate and is counted in `submits_ambiguous`.
  The count is kept in memory, so a restart or a split starts it again.
  Other uncertain submits, such as timeouts during an outage, are retried
  with no limit. `objectstore` and `debug` take a resend safely, so it has
  no effect on them.
- `REQUEST_TRACE_UPLOADER_AUTH_MAX_BACKOFF`: the longest hold after the
  destination refuses the credentials; holds double from `1m` up to it;
  default `30m`, from `1m` to `24h`
- `REQUEST_TRACE_UPLOADER_RETRY_AFTER_MAX`: the longest a destination's
  Retry-After may hold uploads; default `30m`, from `1m` to `24h`
- `REQUEST_TRACE_UPLOADER_SPOOL_BUDGET_BYTES`: the spool's own size, as
  whole bytes with no unit, from `1073741824` (1 GiB) to
  `1125899906842624` (1 PiB); default none, and `0` is none too. Set it
  from the spool's emptyDir `sizeLimit` or its PVC size. The spool bounds
  then count the space the spool takes on disk, in blocks as the kubelet
  counts an emptyDir, against it as well as the filesystem; see step 8 of
  How it works. Without it only the filesystem counts.
- `REQUEST_TRACE_UPLOADER_RECORD_MAX_BYTES`: the most bytes one source
  record (one line) may have, as whole bytes with no unit; default
  `268435456` (256 MiB), from `1048576` (1 MiB) to `536870912` (512 MiB). A
  longer record is not parsed: its raw bytes go to the local reject file and
  it is counted as `records_unreadable` with reason `line_too_long`.
- `REQUEST_TRACE_UPLOADER_PREPARE_WORKERS`: how many segments are prepared
  at once; default `1`, from `1` to `16`. Each worker can use one core.
- `REQUEST_TRACE_UPLOADER_PREPARE_MEMORY_BYTES`: memory that lines longer
  than 16 MiB share across workers, in bytes; default `1073741824`
  (1 GiB), from `67108864` (64 MiB) to `68719476736` (64 GiB)

Time settings are Go durations with a unit, such as `30s`, `5m` or `1h`. A
bare number, a negative value, zero where zero is not allowed, or a value
out of range stops startup.

Used only by one backend:

- `REQUEST_TRACE_UPLOADER_OBJECTSTORE_BUCKET` and
  `REQUEST_TRACE_UPLOADER_OBJECTSTORE_REGION`: required by `objectstore`
- `REQUEST_TRACE_UPLOADER_OBJECTSTORE_ENDPOINT`: an `https://` URL for an
  S3-compatible store other than AWS; default the SDK endpoint for the region
- `REQUEST_TRACE_UPLOADER_OBJECTSTORE_KEY_PREFIX`: prefix for object keys;
  default the bucket root
- `REQUEST_TRACE_UPLOADER_OBJECTSTORE_PATH_STYLE`: path-style bucket
  addressing, which most stores other than AWS need; default `false`
- `REQUEST_TRACE_UPLOADER_OBJECTSTORE_DRY_RUN`: log what would be uploaded,
  send nothing and need no credentials; default `false`
- `REQUEST_TRACE_UPLOADER_OBJECTSTORE_RESPONSE_TIMEOUT`: how long to wait
  for the store's answer once a request, body included, is sent; default
  `5m`, from `10s` to `1h`. It applies to each request, never cuts an upload
  on a slow link, and ends a wait on a store that took the object and never
  answers.
- `REQUEST_TRACE_UPLOADER_DEBUG_VERBOSITY`: `basic` (default) or `detailed`
  logging for `debug`

Object-store submission is synchronous, so its first status poll reports the
final outcome.

The binary loads configuration strictly. An invalid or incompatible value,
or an unknown name that starts with `REQUEST_TRACE_UPLOADER_`, stops startup:
the process logs the error, uploads nothing and retries, counting each
attempt in `startup_failures` when metrics are exported. Errors name the
setting, never its value.
`config.Load` on its own still falls back to defaults with a warning, for
callers that want that.

The uploader reads only the names listed in this README. It has no aliases,
so a deployment sets these names directly.

Missing paths prevent readiness. A missing or unreadable secrets file does
not, for a backend that reads it at each call (see How it works).

## Record suppression

Suppression runs before redaction on every record of a closed segment. A
rule has an operator-assigned name, a header group, match values, and an
action. The strictest matching rule wins: `dropRecord` beats
`stripPayload`, and among rules with the same action the first one wins.
Rules are checked on `request_payload` records and on any record that has a
request header field (`headers` or `payload.http_request_headers`). In
Dynamo v1.4.0 only `request_payload` carries headers; the field check means
a newer record type that carries them is checked too.

- `REQUEST_TRACE_UPLOADER_SUPPRESS_NCA_IDS`: comma-separated NCA ids. Each id
  is trimmed, and an `nca-<id>-nca` form is reduced to `<id>`. The list
  builds one `stripPayload` rule named `nca_id` on the headers in
  `REQUEST_TRACE_UPLOADER_SUPPRESS_NCA_HEADERS`. Unset or blank turns it off.
  An id that is empty once reduced, such as `nca--nca`, stops startup.
- `REQUEST_TRACE_UPLOADER_SUPPRESS_NCA_HEADERS`: comma-separated header names
  that carry the NCA id, read in the order given; the first one with a value
  decides. Names are trimmed and lower-cased. The uploader has no built-in
  list, so this is required while `REQUEST_TRACE_UPLOADER_SUPPRESS_NCA_IDS`
  has an id; the deployment supplies the default, for example
  `nvcf-ncaid,nvcf-nca-id`. A blank, repeated or invalid header name stops
  startup, even while no NCA id is set.
- `REQUEST_TRACE_UPLOADER_SUPPRESSION_RULES`: further rules as a JSON list,
  evaluated after the NCA id rule, for example
  `[{"name":"tenants","headers":["x-tenant"],"values":["t1"],"action":"dropRecord"}]`.
  A name is a short lowercase token. The action is `stripPayload` or
  `dropRecord`.
- `REQUEST_TRACE_UPLOADER_SUPPRESS_HEADERLESS`: `export` (default) or `drop`
  for records that rules are not checked on, and for records of a type
  other than `request_payload` on which no rule's header resolved. It
  applies only while a rule exists.
- `REQUEST_TRACE_UPLOADER_SUPPRESSION_STRICT`: a boolean, default `false`.
  When true, a checked record on which some rule's header has no value,
  because the header was not captured or the headers are not an object, is
  replaced by a stub with the reason `header_unresolved` and no NCA id or
  header values; so is a record of another type that has a `payload` field
  of any kind but no request header field. A body outside a `payload`
  field, or under a wrapper the uploader does not read as one, is not
  covered: use the `drop` headerless policy to keep such records out. A
  matching `dropRecord` rule, or the `drop` headerless policy, still drops
  it. When false, such a record is exported unless another rule matches. A
  value that is not a boolean stops startup.

`stripPayload` replaces the record with a stub that has the same structure
and values as the one the earlier shell exporter wrote; its JSON formatting
can differ. `dropRecord` removes the record.

An unparseable rule list, an unknown action or policy, a missing or repeated
name, a rule with no value, or NCA ids without NCA id headers stops startup:
nothing uploads, and the process retries and counts each attempt.

Counters: `records_suppressed` (`rule`, `action`: `strip_payload`,
`drop_record`, or `strip_unresolved` for a record strict suppression
stripped because that rule's header had no value; a record that misses
several rules' headers counts once for each, so do not sum
`strip_unresolved` across rules to count records), `records_evaluated`
(`record_type`, every checked record by its type),
`suppression_header_present` (`rule`), and `records_incomplete`
(`record_type`) for payload records whose `payload_complete` is false.
Header names and values never become attributes. When suppression is on
and the first 100 payload records carry no rule header, the uploader logs
one warning. With strict suppression on, it also logs one warning per rule
the first time it strips a record for that rule. Without strict
suppression, it never holds or drops records for a missing header.

When a restart brings new suppression or redaction settings, a segment not
yet sent everywhere is prepared again from its source under the new
settings. With two destinations, one that already confirmed the segment gets
it again, which can duplicate its rows and is counted in
`submits_ambiguous`. A submit that may have landed is retried as it was, so
its destination can still get the segment under the old settings. The
segment's other destinations wait until that submit is done and are then
prepared again. A segment whose source is gone is quarantined instead of
sent under the old settings.
