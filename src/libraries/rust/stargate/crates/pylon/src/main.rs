// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::num::NonZeroU64;

use anyhow::Result;
use pylon_lib::{
    EngineStatsStreamMode, ModelDiscoveryProvider, TunnelTransportProtocol, UpstreamBackend,
};
use stargate_protocol::BackendConnectivity;

const DEFAULT_PYLON_RETRYABLE_UPSTREAM_STATUS_CODES: &str = "529,503";
const DEFAULT_OTEL_SERVICE_NAME: &str = "pylon";

mod startup;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, clap::ValueEnum)]
enum OutputTokenCalibrationMode {
    #[default]
    Off,
    SinglePylon,
}

#[derive(clap::Parser, Debug)]
#[command(name = "pylon")]
struct Args {
    /// Base URL of the upstream HTTP inference server (for example http://127.0.0.1:8090)
    #[arg(long, value_name = "URL")]
    upstream_http_base_url: String,
    /// QUIC tunnel listen address (advertised to stargate in forward mode)
    #[arg(long, default_value = "127.0.0.1:0", value_name = "ADDR")]
    quic_listen_addr: String,
    /// Model IDs to register (repeatable, e.g. --model-name a --model-name b)
    #[arg(long, value_name = "MODEL")]
    model_name: Vec<String>,
    /// Runtime API used to discover model IDs when --model-name is omitted
    #[arg(long, default_value_t = ModelDiscoveryProvider::Dynamo, value_name = "PROVIDER")]
    model_discovery_provider: ModelDiscoveryProvider,
    /// Interval between model-discovery polls in milliseconds
    #[arg(long, default_value_t = 5000, value_name = "MS")]
    model_discovery_poll_interval_ms: u64,
    /// Timeout for one model-discovery request in milliseconds
    #[arg(long, default_value_t = 5000, value_name = "MS")]
    model_discovery_request_timeout_ms: u64,
    /// Stargate gRPC address for registration
    #[arg(long, default_value = "127.0.0.1:50071", value_name = "ADDR")]
    stargate_address: String,
    /// Inference server id for registration
    #[arg(long, default_value = "pylon", value_name = "ID")]
    inference_server_id: String,
    /// Logical cluster id for registration. Defaults to inference-server-id.
    #[arg(long, value_name = "ID")]
    cluster_id: Option<String>,
    /// Path to the QUIC server identity in direct mode or trust anchor in reverse mode
    #[arg(long, env = "STARGATE_TLS_CERT_PATH", value_name = "PATH")]
    tls_cert_path: Option<String>,
    /// Optional PEM CA bundle override used to verify Stargate gRPC HTTPS endpoints
    #[arg(long, env = "STARGATE_GRPC_TLS_CA_CERT_PATH", value_name = "PATH")]
    grpc_tls_ca_cert_path: Option<String>,
    /// Path to the QUIC server private key in direct mode
    #[arg(long, env = "STARGATE_TLS_KEY_PATH", value_name = "PATH")]
    tls_key_path: Option<String>,
    /// Skip QUIC TLS certificate verification for reverse tunnel connections
    #[arg(long, default_value_t = false, env = "STARGATE_QUIC_INSECURE")]
    quic_insecure: bool,
    /// Tunnel connection direction: direct listens for Stargate; reverse connects to Stargate.
    #[arg(long, default_value_t = BackendConnectivity::Direct, value_name = "MODE")]
    backend_connectivity: BackendConnectivity,
    /// Tunnel protocol used for proxied request streams
    #[arg(long, default_value_t = TunnelTransportProtocol::RawQuic, value_name = "PROTOCOL")]
    tunnel_protocol: TunnelTransportProtocol,
    /// Disable ongoing upstream health monitoring and active canaries
    #[arg(long, default_value_t = false)]
    disable_bringup: bool,
    /// Upstream health path probed ahead of the built-in defaults; repeat to try several in order
    #[arg(long = "upstream-health-path", value_name = "PATH")]
    upstream_health_paths: Vec<String>,
    /// Hold startup and `GET /ready` on the metrics port until the function's declared HTTP health check returns its expected status. A 401, 403, 404, or 405 from a check equal to the NVCF default (`/v2/health/ready` on the upstream port) falls back to the upstream health paths
    #[arg(long, default_value_t = false, env = "PYLON_READINESS_GATE")]
    readiness_gate: bool,
    /// Path of the declared health check used by --readiness-gate
    #[arg(long, env = "INFERENCE_HEALTH_ENDPOINT", value_name = "PATH")]
    readiness_health_path: Option<String>,
    /// Port of the declared health check. Defaults to the upstream port
    #[arg(long, env = "INFERENCE_HEALTH_PORT", value_name = "PORT")]
    readiness_health_port: Option<String>,
    /// Protocol of the declared health check. --readiness-gate checks only HTTP
    #[arg(long, env = "INFERENCE_HEALTH_PROTOCOL", value_name = "PROTOCOL")]
    readiness_health_protocol: Option<String>,
    /// Status the declared health check must return. Defaults to 200
    #[arg(
        long,
        env = "INFERENCE_HEALTH_EXPECTED_RESPONSE_CODE",
        value_name = "STATUS"
    )]
    readiness_health_expected_status: Option<String>,
    /// Timeout of each declared health check probe, as an ISO-8601 duration such as `PT10S`. Defaults to the bringup canary timeout
    #[arg(long, env = "INFERENCE_HEALTH_TIMEOUT", value_name = "DURATION")]
    readiness_health_timeout: Option<String>,
    /// How long startup retries the upstream health probe before exiting. `0` probes once.
    /// Defaults to INFERENCE_READY_TIMEOUT when set, otherwise 60000
    #[arg(long, value_name = "MS")]
    upstream_health_wait_ms: Option<u64>,
    /// Run local input-TPS calibration before contacting Stargate. Use only when this is the cluster's sole Pylon. With --initial-input-tps, a 529 ends a model's ramp, and a model whose calibration fails starts at that rate
    #[arg(long, default_value_t = false, env = "PYLON_DO_CALIBRATION")]
    do_calibration: bool,
    /// Bootstrap input TPS for every configured model. With --do-calibration, used only for a model whose calibration fails or measures nothing
    #[arg(long, value_name = "TPS")]
    initial_input_tps: Option<f64>,
    /// Force exact usage in streaming Chat Completions requests sent upstream
    #[arg(long, default_value_t = false)]
    force_chat_completions_include_usage: bool,
    /// Output-token estimate calibration. single-pylon asserts one active Pylon per cluster ID
    #[arg(long, value_enum, default_value = "off", value_name = "MODE")]
    output_token_calibration: OutputTokenCalibrationMode,
    /// Interval between active canary requests in milliseconds. Models with request progress within the interval skip the canary. `0` disables active canaries
    #[arg(long, default_value_t = 5000, value_name = "MS")]
    active_canary_interval_ms: u64,
    /// Canary `max_tokens`. Generating more tokens than this is runaway generation; exact usage overrides the output estimate
    #[arg(long, default_value_t = 16, value_name = "TOKENS")]
    canary_max_generation_threshold: u32,
    /// Initial calibration request count; doubles after each completed load step
    #[arg(long, default_value_t = 5, value_name = "N")]
    calibration_requests: usize,
    /// Maximum approximate prompt units used by the calibration load ramp
    #[arg(long, default_value_t = 4096, value_name = "N")]
    calibration_prompt_units: usize,
    /// Maximum concurrent requests used during calibration, and the number of warm-up requests sent at once in each warm-up round
    #[arg(long, default_value_t = 4, value_name = "N")]
    calibration_max_concurrency: usize,
    /// Timeout for canary requests in milliseconds. A canary that times out or gets an overload reply while requests for any model name on this Pylon make progress does not mark the model unavailable; this assumes the names share workers, as aliases do
    #[arg(long, default_value_t = 5000, value_name = "MS")]
    bringup_canary_timeout_ms: u64,
    /// Time limit in milliseconds for each calibration load step. A step that takes longer ends the model's ramp. Defaults to 5000 with --initial-input-tps and 30000 without it
    #[arg(
        long,
        env = "PYLON_BRINGUP_CALIBRATION_TIMEOUT_MS",
        value_parser = clap::value_parser!(u64).range(1..),
        value_name = "MS"
    )]
    bringup_calibration_timeout_ms: Option<u64>,
    /// Total time in milliseconds for the unmeasured warm-up rounds sent before a model's calibration ramp. Slow rounds repeat, at most 4, until one completes within one request's share of the first calibration step's limit, so a slow first request on a new engine does not end the first measured step. A warm-up that gets an error or does not finish in time is logged and the ramp runs
    #[arg(
        long,
        env = "PYLON_BRINGUP_WARMUP_TIMEOUT_MS",
        default_value_t = 60_000,
        value_parser = clap::value_parser!(u64).range(1..),
        value_name = "MS"
    )]
    bringup_warmup_timeout_ms: u64,
    /// Upstream HTTP path to poll for KV-cache stats. Omit to disable KV metric polling
    #[arg(long, value_name = "PATH")]
    kv_cache_stats_path: Option<String>,
    /// Engine stats stream source selection mode
    #[arg(long, default_value_t = EngineStatsStreamMode::Auto, value_name = "MODE")]
    engine_stats_stream: EngineStatsStreamMode,
    /// Upstream HTTP path for the engine stats stream
    #[arg(long, default_value = "/pylon/v1/stats/stream", value_name = "PATH")]
    engine_stats_stream_path: String,
    /// Fallback maximum engine concurrency for every model until the engine reports a limit
    #[arg(long, value_name = "N")]
    max_engine_concurrency: Option<NonZeroU64>,
    /// Heartbeat interval: the longest gap between registration updates to stargate
    #[arg(long, default_value_t = 1000, value_name = "MS")]
    min_update_interval_ms: u64,
    /// Minimum interval between stat updates triggered by request state changes
    #[arg(long, default_value_t = 10, value_name = "MS")]
    stats_update_coalesce_ms: u64,
    /// Longest wait to open a stargate discovery watch or to receive its next
    /// snapshot before reconnecting it. Keep it at least 3x the router's
    /// --watch-heartbeat-ms; 0 disables the bound
    #[arg(
        long,
        default_value_t = pylon_lib::DEFAULT_WATCH_IDLE_TIMEOUT.as_millis() as u64,
        env = "PYLON_WATCH_IDLE_TIMEOUT_MS",
        value_name = "MS"
    )]
    watch_idle_timeout_ms: u64,
    /// Static auth token for registration and reverse tunnel handshake
    #[arg(long, env = "STARGATE_AUTH_TOKEN", value_name = "TOKEN")]
    auth_token: Option<String>,
    /// Path to file containing the auth token (re-read on each use for rotation)
    #[arg(long, env = "STARGATE_AUTH_TOKEN_FILE", value_name = "PATH")]
    auth_token_file: Option<String>,
    /// Address for Prometheus metrics HTTP server
    #[arg(long, default_value = "0.0.0.0", value_name = "HOST")]
    metrics_host: String,
    /// Port for Prometheus metrics HTTP server
    #[arg(long, default_value_t = 9089, value_name = "PORT")]
    metrics_port: u16,
    /// OTLP/gRPC endpoint for trace export.
    #[arg(long, env = "OTEL_EXPORTER_OTLP_ENDPOINT", value_name = "URL")]
    otel_endpoint: Option<String>,
    /// OpenTelemetry service.name resource attribute
    #[arg(
        long,
        default_value = DEFAULT_OTEL_SERVICE_NAME,
        env = "OTEL_SERVICE_NAME",
        value_name = "NAME"
    )]
    otel_service_name: String,
    /// Comma-separated upstream HTTP statuses that Pylon marks retryable, for
    /// every response with that status. An empty value turns these retries
    /// off. The dynamo backend mode also marks a 404 with content-length 0;
    /// this list does not control that rule.
    #[arg(
        long,
        default_value = DEFAULT_PYLON_RETRYABLE_UPSTREAM_STATUS_CODES,
        env = "PYLON_RETRYABLE_UPSTREAM_STATUS_CODES",
        value_name = "CODES"
    )]
    pylon_retryable_upstream_status_codes: String,
    /// Deprecated and ignored. Released launch specifications may still pass
    /// it; Pylon now marks the listed statuses retryable without an upstream
    /// header.
    #[arg(
        long,
        hide = true,
        action = clap::ArgAction::Set,
        env = "PYLON_REQUIRE_UPSTREAM_RETRY_HEADER",
        value_name = "BOOL"
    )]
    pylon_require_upstream_retry_header: Option<bool>,
    /// Deprecated and ignored, like --pylon-require-upstream-retry-header.
    #[arg(
        long,
        hide = true,
        env = "PYLON_UPSTREAM_RETRY_HEADER",
        value_name = "HEADER"
    )]
    pylon_upstream_retry_header: Option<String>,
    /// Convert upstream Retry-After responses into x-stargate-retry-after-ms
    #[arg(
        long,
        action = clap::ArgAction::Set,
        default_value_t = true,
        env = "PYLON_PROPAGATE_RETRY_AFTER"
    )]
    pylon_propagate_retry_after: bool,
    /// Mark local upstream connection failures as retryable
    #[arg(
        long,
        action = clap::ArgAction::Set,
        default_value_t = false,
        env = "PYLON_LOCAL_CONNECT_FAILURES_RETRYABLE"
    )]
    pylon_local_connect_failures_retryable: bool,
    /// Retry locally when Pylon's queue estimate exceeds Stargate's routing-time estimate
    #[arg(
        long,
        action = clap::ArgAction::Set,
        default_value_t = true,
        env = "PYLON_QUEUE_MISMATCH_RETRY_ENABLED"
    )]
    pylon_queue_mismatch_retry_enabled: bool,
    /// Minimum additive delta above Stargate's queue estimate before local retry
    #[arg(
        long,
        default_value_t = pylon_lib::DEFAULT_QUEUE_MISMATCH_MIN_DELTA_MS,
        env = "PYLON_QUEUE_MISMATCH_MIN_DELTA_MS",
        value_name = "MS"
    )]
    pylon_queue_mismatch_min_delta_ms: u64,
    /// Multiplicative tolerance above Stargate's queue estimate before local retry
    #[arg(
        long,
        default_value_t = pylon_lib::DEFAULT_QUEUE_MISMATCH_TOLERANCE_FACTOR,
        env = "PYLON_QUEUE_MISMATCH_TOLERANCE_FACTOR",
        value_name = "FACTOR"
    )]
    pylon_queue_mismatch_tolerance_factor: f64,
    /// Optional retry-after hint in milliseconds for local queue-mismatch retries
    #[arg(long, env = "PYLON_QUEUE_MISMATCH_RETRY_AFTER_MS", value_name = "MS")]
    pylon_queue_mismatch_retry_after_ms: Option<u64>,
    /// Engine dialect spoken to the local upstream: "dynamo" derives the
    /// engine priority headers from x-priority and marks a 404 with
    /// content-length 0 retryable, "passthrough" does neither
    #[arg(
        long,
        default_value = "dynamo",
        env = "PYLON_UPSTREAM_BACKEND",
        value_name = "BACKEND"
    )]
    pylon_upstream_backend: UpstreamBackend,
    /// Priority band ceiling: x-priority rank 0 maps to this engine value and
    /// ranks at or beyond it map to the lowest. Dynamo reads the derived
    /// value as seconds of queue head start.
    #[arg(
        long,
        default_value_t = pylon_lib::DEFAULT_PRIORITY_CEILING,
        env = "PYLON_PRIORITY_CEILING",
        value_name = "RANK"
    )]
    pylon_priority_ceiling: u32,
    /// Longest wait for the first streamed output after upstream response
    /// headers. Engines queue requests here, so set it above the longest
    /// queue wait callers should tolerate
    #[arg(
        long,
        default_value_t = pylon_lib::DEFAULT_FIRST_OUTPUT_TIMEOUT.as_millis() as u64,
        value_parser = clap::value_parser!(u64).range(1..),
        env = "PYLON_FIRST_OUTPUT_TIMEOUT_MS",
        value_name = "MS"
    )]
    pylon_first_output_timeout_ms: u64,
    /// Longest gap between streamed outputs once generation has started
    #[arg(
        long,
        default_value_t = pylon_lib::DEFAULT_OUTPUT_CHUNK_TIMEOUT.as_millis() as u64,
        value_parser = clap::value_parser!(u64).range(1..),
        env = "PYLON_OUTPUT_CHUNK_TIMEOUT_MS",
        value_name = "MS"
    )]
    pylon_output_chunk_timeout_ms: u64,
    /// Longest wait for in-flight requests after SIGTERM, counted from the
    /// signal. It also bounds the window of up to 2 s that still accepts tunnel
    /// streams and the final tunnel wait, and the same drain of a router that
    /// leaves the discovery topology, counted from when it left. Pylon needs up
    /// to 5 s more to stop, so set it at least 5 s below the worker pod
    /// termination grace period
    #[arg(
        long,
        default_value_t = pylon_lib::DEFAULT_SHUTDOWN_DRAIN_TIMEOUT.as_millis() as u64,
        value_parser = clap::value_parser!(u64).range(1..),
        env = "PYLON_SHUTDOWN_DRAIN_TIMEOUT_MS",
        value_name = "MS"
    )]
    pylon_shutdown_drain_timeout_ms: u64,
    /// Collect post-stream output quality metrics (gibberish checks)
    #[arg(long, default_value_t = false)]
    collect_quality_metrics: bool,
    /// Minimum output tokens required before quality metrics and threshold checks run
    #[arg(long, default_value_t = 20, value_name = "TOKENS")]
    collect_quality_metrics_min_tokens: u32,
    /// Trigger quality event when observed output tokens exceed this threshold
    #[arg(long, value_name = "TOKENS")]
    quality_output_tokens_threshold_min: Option<u32>,
    /// Trigger quality event when compression ratio is below this threshold
    #[arg(long, value_name = "RATIO")]
    quality_output_compression_threshold_max: Option<f64>,
    /// Trigger quality event when degeneracy score exceeds this threshold
    #[arg(long, value_name = "SCORE")]
    quality_output_degeneracy_threshold_min: Option<f64>,
    /// Trigger quality event when repetition 1-gram score exceeds this threshold
    #[arg(long, value_name = "SCORE")]
    quality_output_repetition_1gram_threshold_min: Option<f64>,
    /// Trigger quality event when repetition 2-gram score exceeds this threshold
    #[arg(long, value_name = "SCORE")]
    quality_output_repetition_2gram_threshold_min: Option<f64>,
    /// Trigger quality event when repetition 3-gram score exceeds this threshold
    #[arg(long, value_name = "SCORE")]
    quality_output_repetition_3gram_threshold_min: Option<f64>,
    /// Trigger quality event when median logprob is below this threshold
    #[arg(long, value_name = "LOGPROB")]
    quality_median_logprob_threshold_max: Option<f32>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = <Args as clap::Parser>::parse();
    startup::run(args).await
}

#[cfg(test)]
mod tests {
    use pylon_lib::{
        EngineStatsStreamMode, ModelDiscoveryProvider, PylonQueueMismatchRetryConfig,
        PylonRetryConfig, TunnelForwardingConfig, TunnelTransportProtocol,
    };

    use super::startup::{
        effective_cluster_id, normalize_base_url, pylon_queue_mismatch_retry_config_from_args,
        pylon_retry_config_from_args, request_quality_monitor_config_from_args,
        stats_collector_config_from_args,
    };
    use super::*;

    fn parse_args(extra: &str) -> Args {
        try_parse_argv(&extra.split_whitespace().collect::<Vec<_>>()).expect("args should parse")
    }

    fn parse_argv(extra: &[&str]) -> Args {
        try_parse_argv(extra).expect("args should parse")
    }

    fn try_parse_argv(extra: &[&str]) -> std::result::Result<Args, clap::Error> {
        let mut args = vec![
            "pylon",
            "--upstream-http-base-url",
            "http://127.0.0.1:8090/",
        ];
        args.extend_from_slice(extra);
        <Args as clap::Parser>::try_parse_from(args)
    }

    // Long options and environment variables listed by `pylon --help` in
    // v0.19.2 (d12dd96dfbefb63c7c405baa0d1feba4e14f397b), the oldest supported
    // release. Released launch specifications may pass any of them. Do not
    // regenerate from the candidate; retire entries only after the release
    // leaves the support window and no retained release needs them.
    const V0_19_2_LONG_OPTIONS: &[&str] = &[
        "active-canary-interval-ms",
        "auth-token",
        "auth-token-file",
        "backend-connectivity",
        "bringup-calibration-timeout-ms",
        "bringup-canary-timeout-ms",
        "calibration-max-concurrency",
        "calibration-prompt-units",
        "calibration-requests",
        "canary-max-generation-threshold",
        "cluster-id",
        "collect-quality-metrics",
        "collect-quality-metrics-min-tokens",
        "disable-bringup",
        "do-calibration",
        "engine-stats-stream",
        "engine-stats-stream-path",
        "force-chat-completions-include-usage",
        "grpc-tls-ca-cert-path",
        "inference-server-id",
        "initial-input-tps",
        "kv-cache-stats-path",
        "max-engine-concurrency",
        "metrics-host",
        "metrics-port",
        "min-update-interval-ms",
        "model-discovery-poll-interval-ms",
        "model-discovery-provider",
        "model-discovery-request-timeout-ms",
        "model-name",
        "otel-endpoint",
        "otel-service-name",
        "output-token-calibration",
        "pylon-local-connect-failures-retryable",
        "pylon-priority-ceiling",
        "pylon-propagate-retry-after",
        "pylon-queue-mismatch-min-delta-ms",
        "pylon-queue-mismatch-retry-after-ms",
        "pylon-queue-mismatch-retry-enabled",
        "pylon-queue-mismatch-tolerance-factor",
        "pylon-require-upstream-retry-header",
        "pylon-retryable-upstream-status-codes",
        "pylon-upstream-backend",
        "pylon-upstream-retry-header",
        "quality-median-logprob-threshold-max",
        "quality-output-compression-threshold-max",
        "quality-output-degeneracy-threshold-min",
        "quality-output-repetition-1gram-threshold-min",
        "quality-output-repetition-2gram-threshold-min",
        "quality-output-repetition-3gram-threshold-min",
        "quality-output-tokens-threshold-min",
        "quic-insecure",
        "quic-listen-addr",
        "stargate-address",
        "tls-cert-path",
        "tls-key-path",
        "tunnel-protocol",
        "upstream-health-path",
        "upstream-health-wait-ms",
        "upstream-http-base-url",
    ];
    const V0_19_2_ENV_VARS: &[&str] = &[
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_SERVICE_NAME",
        "PYLON_LOCAL_CONNECT_FAILURES_RETRYABLE",
        "PYLON_PRIORITY_CEILING",
        "PYLON_PROPAGATE_RETRY_AFTER",
        "PYLON_QUEUE_MISMATCH_MIN_DELTA_MS",
        "PYLON_QUEUE_MISMATCH_RETRY_AFTER_MS",
        "PYLON_QUEUE_MISMATCH_RETRY_ENABLED",
        "PYLON_QUEUE_MISMATCH_TOLERANCE_FACTOR",
        "PYLON_REQUIRE_UPSTREAM_RETRY_HEADER",
        "PYLON_RETRYABLE_UPSTREAM_STATUS_CODES",
        "PYLON_UPSTREAM_BACKEND",
        "PYLON_UPSTREAM_RETRY_HEADER",
        "STARGATE_AUTH_TOKEN",
        "STARGATE_AUTH_TOKEN_FILE",
        "STARGATE_GRPC_TLS_CA_CERT_PATH",
        "STARGATE_QUIC_INSECURE",
        "STARGATE_TLS_CERT_PATH",
        "STARGATE_TLS_KEY_PATH",
    ];

    #[test]
    fn released_cli_options_remain_accepted() {
        let mut command = <Args as clap::CommandFactory>::command();
        // Building adds the generated --help and --version options.
        command.build();
        let mut options = std::collections::BTreeSet::new();
        let mut env_vars = std::collections::BTreeSet::new();
        for arg in command.get_arguments() {
            options.extend(arg.get_long());
            options.extend(arg.get_all_aliases().into_iter().flatten());
            if let Some(name) = arg.get_env() {
                env_vars.insert(name.to_string_lossy().into_owned());
            }
        }
        let missing_options: Vec<_> = V0_19_2_LONG_OPTIONS
            .iter()
            .filter(|option| !options.contains(**option))
            .collect();
        assert!(
            missing_options.is_empty(),
            "released pylon options are no longer accepted: {missing_options:?}; \
             keep them as hidden deprecated options"
        );
        let missing_env_vars: Vec<_> = V0_19_2_ENV_VARS
            .iter()
            .filter(|name| !env_vars.contains(**name))
            .collect();
        assert!(
            missing_env_vars.is_empty(),
            "released pylon environment variables are no longer read: {missing_env_vars:?}"
        );
    }

    #[test]
    fn deprecated_retry_header_options_parse_and_are_reported() {
        assert!(super::startup::deprecated_options(&parse_args("")).is_empty());
        let args = parse_argv(&[
            "--pylon-require-upstream-retry-header",
            "false",
            "--pylon-upstream-retry-header",
            "x-retry",
        ]);
        assert_eq!(
            super::startup::deprecated_options(&args),
            [
                "--pylon-require-upstream-retry-header",
                "--pylon-upstream-retry-header"
            ]
        );
    }

    #[test]
    fn cli_command_is_named_pylon() {
        assert_eq!(
            <Args as clap::CommandFactory>::command().get_name(),
            "pylon"
        );
    }

    #[test]
    fn inference_server_id_defaults_to_pylon() {
        let args = parse_args("");

        assert_eq!(args.inference_server_id, "pylon");
    }

    #[test]
    fn grpc_and_quic_tls_paths_are_independent_cli_inputs() {
        let args = parse_argv(&[
            "--tls-cert-path",
            "/trust/quic.pem",
            "--grpc-tls-ca-cert-path",
            "/trust/grpc.pem",
        ]);

        assert_eq!(args.tls_cert_path.as_deref(), Some("/trust/quic.pem"));
        assert_eq!(
            args.grpc_tls_ca_cert_path.as_deref(),
            Some("/trust/grpc.pem")
        );
    }

    #[test]
    fn grpc_tls_ca_path_declares_environment_binding() {
        let command = <Args as clap::CommandFactory>::command();
        let argument = command
            .get_arguments()
            .find(|argument| argument.get_id() == "grpc_tls_ca_cert_path")
            .expect("gRPC TLS CA argument should exist");

        assert_eq!(
            argument.get_env(),
            Some(std::ffi::OsStr::new("STARGATE_GRPC_TLS_CA_CERT_PATH"))
        );
    }

    #[test]
    fn watch_idle_timeout_declares_environment_binding() {
        let command = <Args as clap::CommandFactory>::command();
        let argument = command
            .get_arguments()
            .find(|argument| argument.get_id() == "watch_idle_timeout_ms")
            .expect("watch idle timeout argument should exist");

        assert_eq!(
            argument.get_env(),
            Some(std::ffi::OsStr::new("PYLON_WATCH_IDLE_TIMEOUT_MS"))
        );
    }

    #[test]
    fn calibration_flags_declare_environment_bindings() {
        let command = <Args as clap::CommandFactory>::command();
        for (id, env) in [
            ("do_calibration", "PYLON_DO_CALIBRATION"),
            (
                "bringup_calibration_timeout_ms",
                "PYLON_BRINGUP_CALIBRATION_TIMEOUT_MS",
            ),
            (
                "bringup_warmup_timeout_ms",
                "PYLON_BRINGUP_WARMUP_TIMEOUT_MS",
            ),
        ] {
            let argument = command
                .get_arguments()
                .find(|argument| argument.get_id() == id)
                .unwrap_or_else(|| panic!("{id} argument should exist"));

            assert_eq!(argument.get_env(), Some(std::ffi::OsStr::new(env)), "{id}");
        }
    }

    #[test]
    fn readiness_gate_flags_declare_environment_bindings() {
        let command = <Args as clap::CommandFactory>::command();
        for (id, env) in [
            ("readiness_gate", "PYLON_READINESS_GATE"),
            ("readiness_health_path", "INFERENCE_HEALTH_ENDPOINT"),
            ("readiness_health_port", "INFERENCE_HEALTH_PORT"),
            ("readiness_health_protocol", "INFERENCE_HEALTH_PROTOCOL"),
            (
                "readiness_health_expected_status",
                "INFERENCE_HEALTH_EXPECTED_RESPONSE_CODE",
            ),
            ("readiness_health_timeout", "INFERENCE_HEALTH_TIMEOUT"),
        ] {
            let argument = command
                .get_arguments()
                .find(|argument| argument.get_id() == id)
                .unwrap_or_else(|| panic!("{id} argument should exist"));

            assert_eq!(argument.get_env(), Some(std::ffi::OsStr::new(env)), "{id}");
        }
        assert!(!parse_args("").readiness_gate);
    }

    #[test]
    fn calibration_defaults_to_off_and_rejects_a_zero_step_limit() {
        let args = parse_args("");

        assert!(!args.do_calibration);
        assert_eq!(args.bringup_calibration_timeout_ms, None);
        assert!(try_parse_argv(&["--bringup-calibration-timeout-ms", "0"]).is_err());
        assert!(try_parse_argv(&["--bringup-warmup-timeout-ms", "0"]).is_err());
    }

    #[test]
    fn model_names_default_to_discovery_mode() {
        let args = parse_args("");

        assert!(args.model_name.is_empty());
    }

    #[test]
    fn model_discovery_defaults_to_dynamo_with_five_second_intervals() {
        let args = parse_args("");

        assert_eq!(
            args.model_discovery_provider,
            ModelDiscoveryProvider::Dynamo
        );
        assert_eq!(args.model_discovery_poll_interval_ms, 5_000);
        assert_eq!(args.model_discovery_request_timeout_ms, 5_000);
    }

    #[test]
    fn invalid_model_discovery_provider_is_rejected_by_cli() {
        let error = try_parse_argv(&["--model-discovery-provider", "unknown"])
            .expect_err("unknown provider must be rejected");

        assert!(error.to_string().contains("dynamo"));
    }

    #[test]
    fn startup_model_source_is_either_static_or_discovered() {
        let static_plan = startup::PylonStartupPlan::from_args(&parse_args(
            "--initial-input-tps 100 --model-name model-b --model-name model-a --model-name model-b",
        ))
        .expect("static startup plan should build");
        let discovered_plan = startup::PylonStartupPlan::from_args(&parse_args(
            "--initial-input-tps 100 --model-discovery-provider dynamo",
        ))
        .expect("discovered startup plan should build");

        assert_eq!(
            static_plan.static_model_ids(),
            Some(&std::collections::BTreeSet::from([
                "model-a".to_string(),
                "model-b".to_string(),
            ]))
        );
        assert!(discovered_plan.static_model_ids().is_none());
    }

    #[test]
    fn empty_static_model_id_is_rejected() {
        let args = parse_argv(&["--initial-input-tps", "100", "--model-name", "   "]);

        assert!(startup::PylonStartupPlan::from_args(&args).is_err());
    }

    #[test]
    fn zero_model_discovery_intervals_are_rejected() {
        for option in [
            "--model-discovery-poll-interval-ms 0",
            "--model-discovery-request-timeout-ms 0",
        ] {
            let args = parse_args(&format!("--initial-input-tps 100 {option}"));
            assert!(startup::PylonStartupPlan::from_args(&args).is_err());
        }
    }

    #[test]
    fn pylon_retry_cli_defaults_match_runtime_defaults() {
        let args = parse_args("");
        let retry = pylon_retry_config_from_args(&args).expect("retry config should parse");
        let defaults = PylonRetryConfig::default();

        assert_eq!(
            retry.retryable_upstream_status_codes,
            defaults.retryable_upstream_status_codes
        );
        assert_eq!(retry.propagate_retry_after, defaults.propagate_retry_after);
        assert_eq!(
            retry.local_connect_failures_retryable,
            defaults.local_connect_failures_retryable
        );
    }

    #[test]
    fn pylon_retry_cli_overrides_are_applied() {
        let args = parse_argv(&[
            "--pylon-retryable-upstream-status-codes",
            "418, 429,503",
            "--pylon-propagate-retry-after=false",
            "--pylon-local-connect-failures-retryable=true",
        ]);
        let retry = pylon_retry_config_from_args(&args).expect("retry config should parse");

        assert_eq!(
            retry.retryable_upstream_status_codes,
            vec![
                reqwest::StatusCode::IM_A_TEAPOT,
                reqwest::StatusCode::TOO_MANY_REQUESTS,
                reqwest::StatusCode::SERVICE_UNAVAILABLE,
            ]
        );
        assert!(!retry.propagate_retry_after);
        assert!(retry.local_connect_failures_retryable);
    }

    #[test]
    fn empty_pylon_retryable_status_codes_disable_status_retries() {
        let args = parse_argv(&["--pylon-retryable-upstream-status-codes", ""]);
        let retry = pylon_retry_config_from_args(&args).expect("retry config should parse");

        assert!(retry.retryable_upstream_status_codes.is_empty());
    }

    #[test]
    fn pylon_upstream_backend_cli_defaults_match_runtime_defaults() {
        let args = parse_args("");
        let defaults = TunnelForwardingConfig::default();

        assert_eq!(args.pylon_upstream_backend, defaults.upstream_backend);
        assert_eq!(args.pylon_priority_ceiling, defaults.priority_ceiling);
        assert_eq!(
            std::time::Duration::from_millis(args.pylon_first_output_timeout_ms),
            defaults.first_output_timeout
        );
        assert_eq!(
            std::time::Duration::from_millis(args.pylon_output_chunk_timeout_ms),
            defaults.output_chunk_timeout
        );
    }

    #[test]
    fn pylon_stream_timeouts_reject_zero() {
        assert!(try_parse_argv(&["--pylon-first-output-timeout-ms", "0"]).is_err());
        assert!(try_parse_argv(&["--pylon-output-chunk-timeout-ms", "0"]).is_err());
        assert!(try_parse_argv(&["--pylon-shutdown-drain-timeout-ms", "0"]).is_err());
    }

    #[test]
    fn pylon_upstream_backend_cli_overrides_are_applied() {
        let args = parse_argv(&[
            "--pylon-upstream-backend",
            "passthrough",
            "--pylon-priority-ceiling",
            "600",
        ]);

        assert_eq!(args.pylon_upstream_backend, UpstreamBackend::Passthrough);
        assert_eq!(args.pylon_priority_ceiling, 600);
    }

    #[test]
    fn pylon_upstream_backend_cli_rejects_unknown_backend() {
        assert!(try_parse_argv(&["--pylon-upstream-backend", "sglang"]).is_err());
    }

    #[test]
    fn pylon_queue_mismatch_retry_cli_defaults_match_runtime_defaults() {
        let args = parse_args("");
        let config = pylon_queue_mismatch_retry_config_from_args(&args)
            .expect("queue mismatch config should parse");
        let defaults = PylonQueueMismatchRetryConfig::default();

        assert_eq!(config.enabled, defaults.enabled);
        assert_eq!(config.min_delta_ms, defaults.min_delta_ms);
        assert_eq!(config.tolerance_factor, defaults.tolerance_factor);
        assert_eq!(config.retry_after_ms, defaults.retry_after_ms);
    }

    #[test]
    fn pylon_queue_mismatch_retry_cli_overrides_are_applied() {
        let args = parse_args(
            "--pylon-queue-mismatch-retry-enabled=false \
             --pylon-queue-mismatch-min-delta-ms 50 \
             --pylon-queue-mismatch-tolerance-factor 1.5 \
             --pylon-queue-mismatch-retry-after-ms 250",
        );
        let config = pylon_queue_mismatch_retry_config_from_args(&args)
            .expect("queue mismatch config should parse");

        assert!(!config.enabled);
        assert_eq!(config.min_delta_ms, 50);
        assert_eq!(config.tolerance_factor, 1.5);
        assert_eq!(config.retry_after_ms, Some(250));
    }

    #[test]
    fn invalid_pylon_queue_mismatch_tolerance_factor_is_rejected() {
        let args = parse_args("--pylon-queue-mismatch-tolerance-factor 0");

        assert!(pylon_queue_mismatch_retry_config_from_args(&args).is_err());
    }

    #[test]
    fn startup_accepts_every_input_tps_bootstrap_combination() {
        for args in [
            "",
            "--do-calibration",
            "--initial-input-tps 2200",
            "--do-calibration --initial-input-tps 2200",
        ] {
            assert!(
                startup::PylonStartupPlan::from_args(&parse_args(args)).is_ok(),
                "{args:?} must be accepted"
            );
        }
    }

    #[test]
    fn invalid_initial_input_tps_is_rejected() {
        for value in ["0", "-1", "NaN", "inf", "-inf"] {
            let args = parse_args(&format!("--initial-input-tps={value}"));
            assert!(
                startup::PylonStartupPlan::from_args(&args).is_err(),
                "{value} must be rejected"
            );
        }
    }

    #[test]
    fn calibration_ramp_requires_a_positive_request_increment() {
        let args = parse_args("--do-calibration --calibration-requests 0");

        assert!(startup::PylonStartupPlan::from_args(&args).is_err());
    }

    #[test]
    fn engine_stats_stream_defaults_to_auto_mode_and_v1_path() {
        let args = parse_args("");
        let upstream = normalize_base_url(&args.upstream_http_base_url);
        let metrics_config = stats_collector_config_from_args(&args, &upstream);

        assert_eq!(args.engine_stats_stream, EngineStatsStreamMode::Auto);
        assert_eq!(args.engine_stats_stream_path, "/pylon/v1/stats/stream");
        assert!(metrics_config.fallback_max_engine_concurrency.is_none());
        assert!(metrics_config.kv_cache_stats_url.is_none());
        assert!(
            !metrics_config.openai_fallback_stats_enabled,
            "auto mode should wait for a permanent unsupported stream response before fallback stats"
        );
    }

    #[test]
    fn engine_stats_stream_can_be_disabled() {
        let args = parse_args("--engine-stats-stream off");
        let upstream = normalize_base_url(&args.upstream_http_base_url);
        let metrics_config = stats_collector_config_from_args(&args, &upstream);

        assert_eq!(args.engine_stats_stream, EngineStatsStreamMode::Off);
        assert!(metrics_config.kv_cache_stats_url.is_none());
        assert!(metrics_config.openai_fallback_stats_enabled);
    }

    #[test]
    fn max_engine_concurrency_fallback_is_configured_in_every_stats_mode() {
        for mode in ["auto", "off", "required"] {
            let args = parse_argv(&[
                "--engine-stats-stream",
                mode,
                "--max-engine-concurrency",
                "25",
            ]);
            let config = stats_collector_config_from_args(&args, &args.upstream_http_base_url);

            assert_eq!(config.fallback_max_engine_concurrency, NonZeroU64::new(25));
        }
    }

    #[test]
    fn invalid_max_engine_concurrency_is_rejected() {
        for value in ["0", "-1", "1.5", "18446744073709551616"] {
            assert!(
                try_parse_argv(&[&format!("--max-engine-concurrency={value}")]).is_err(),
                "{value} must be rejected"
            );
        }
    }

    #[test]
    fn kv_cache_stats_path_enables_explicit_kv_cache_polling() {
        let args = parse_args("--kv-cache-stats-path /kv-cache/stats");
        let upstream = normalize_base_url(&args.upstream_http_base_url);
        let metrics_config = stats_collector_config_from_args(&args, &upstream);

        assert_eq!(
            metrics_config.kv_cache_stats_url,
            Some("http://127.0.0.1:8090/kv-cache/stats".to_string())
        );
    }

    #[test]
    fn required_engine_stats_stream_disables_openai_fallback_stats() {
        let args = parse_args("--engine-stats-stream required");
        let upstream = normalize_base_url(&args.upstream_http_base_url);
        let metrics_config = stats_collector_config_from_args(&args, &upstream);

        assert_eq!(args.engine_stats_stream, EngineStatsStreamMode::Required);
        assert!(!metrics_config.openai_fallback_stats_enabled);
    }

    #[test]
    fn cluster_id_defaults_to_inference_server_id() {
        let args = parse_args("--inference-server-id client-a");

        assert_eq!(effective_cluster_id(&args), "client-a");
    }

    #[test]
    fn cluster_id_can_be_set_independently() {
        let args = parse_args("--inference-server-id client-a --cluster-id cluster-shared");

        assert_eq!(effective_cluster_id(&args), "cluster-shared");
    }

    #[test]
    fn invalid_pylon_retryable_status_code_is_rejected() {
        let args = parse_args("--pylon-retryable-upstream-status-codes 429,nope");

        assert!(pylon_retry_config_from_args(&args).is_err());
    }

    #[test]
    fn tunnel_protocol_cli_defaults_to_raw_quic() {
        let args = parse_args("");

        assert_eq!(args.tunnel_protocol, TunnelTransportProtocol::RawQuic);
    }

    #[test]
    fn backend_connectivity_cli_is_explicit_and_defaults_to_direct() {
        assert_eq!(
            parse_args("").backend_connectivity,
            stargate_protocol::BackendConnectivity::Direct
        );
        assert_eq!(
            parse_args("--backend-connectivity reverse").backend_connectivity,
            stargate_protocol::BackendConnectivity::Reverse
        );
        assert!(try_parse_argv(&["--backend-connectivity", "edge"]).is_err());
    }

    #[test]
    fn startup_plan_preserves_direct_and_reverse_registration_inputs() {
        let direct = startup::PylonStartupPlan::from_args(&parse_args("--initial-input-tps 100"))
            .expect("direct startup plan should build");
        assert_eq!(
            direct.direct_tunnel_listen_addr(),
            Some("127.0.0.1:0".parse().unwrap())
        );
        let reverse = startup::PylonStartupPlan::from_args(&parse_args(
            "--backend-connectivity reverse --initial-input-tps 100",
        ))
        .expect("reverse startup plan should build");
        assert_eq!(reverse.direct_tunnel_listen_addr(), None);
    }

    #[test]
    fn quality_monitor_cli_overrides_are_applied() {
        let args = parse_args(
            "--collect-quality-metrics \
             --collect-quality-metrics-min-tokens 5 \
             --quality-output-tokens-threshold-min 99 \
             --quality-output-compression-threshold-max 0.3 \
             --quality-output-degeneracy-threshold-min 0.5 \
             --quality-output-repetition-1gram-threshold-min 0.7 \
             --quality-output-repetition-2gram-threshold-min 0.8 \
             --quality-output-repetition-3gram-threshold-min 0.9 \
             --quality-median-logprob-threshold-max=-6.5",
        );
        let config = request_quality_monitor_config_from_args(&args);

        assert!(config.collect_quality_metrics);
        assert_eq!(config.collect_quality_metrics_min_tokens, 5);
        assert_eq!(config.output_tokens_threshold_min, Some(99));
        assert_eq!(config.output_compression_threshold_max, Some(0.3));
        assert_eq!(config.output_degeneracy_threshold_min, Some(0.5));
        assert_eq!(config.output_repetition_1gram_threshold_min, Some(0.7));
        assert_eq!(config.output_repetition_2gram_threshold_min, Some(0.8));
        assert_eq!(config.output_repetition_3gram_threshold_min, Some(0.9));
        assert_eq!(config.median_logprob_threshold_max, Some(-6.5));
    }
}
