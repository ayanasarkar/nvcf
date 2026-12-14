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

use std::collections::HashSet;
use std::io::Write;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::common::sse::{
    assert_sse_done, chat_completion_contents, json_events, parse_sse_events,
};
use crate::common::{
    bind_ephemeral_udp, init_crypto, make_stargate_runtime_with_reverse_and_lb,
    make_stargate_runtime_with_reverse_and_registration_idle_timeout,
    make_stargate_runtime_with_reverse_registration_relay,
    make_stargate_runtime_with_shared_discovery_and_reverse, reverse_registration_config,
    start_dummy_backend, wait_for_inference_server_ids, wait_for_routing, wait_for_unroutable,
    wait_until, with_proxy_headers,
};
use axum::Router;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::response::Response;
use axum::response::sse::{Event, Sse};
use axum::routing::{get, post};
use prometheus::{Encoder, TextEncoder};
use pylon_lib::{
    InferenceServerRegistrationClient, InferenceServerRegistrationConfig, PylonMetrics,
    PylonRuntimeState, ReverseQuicTunnelConfig, ReverseQuicTunnelHandle, TunnelError,
    TunnelTransportProtocol, start_reverse_quic_tunnel,
};
use stargate::runtime::{StargateHandle, StargateRuntime};
use stargate_proto::pb::InferenceServerStatus;
use stargate_proto::pb::StargateInfo;
use stargate_proto::pb::stargate_control_plane_client::StargateControlPlaneClient;
use stargate_proto::pb::{
    InferenceServerAck, InferenceServerModelRegistration, InferenceServerRegistration, ModelStats,
};
use stargate_runtime::TASK_SHUTDOWN_TIMEOUT;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tonic::transport::Channel;

const ROUTING_TIMEOUT: Duration = Duration::from_secs(10);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

struct ReverseStargate {
    reverse_addr: SocketAddr,
    grpc_addr: SocketAddr,
    http_addr: SocketAddr,
    handle: StargateHandle,
}

impl ReverseStargate {
    async fn start(id: &str) -> Self {
        Self::start_with_lb(id, None).await
    }

    async fn start_with_lb(id: &str, lb_config_path: Option<String>) -> Self {
        init_crypto();
        let (reverse_addr, reverse_socket) = bind_ephemeral_udp();
        let runtime = make_stargate_runtime_with_reverse_and_lb(
            id,
            reverse_addr,
            Some(reverse_socket),
            lb_config_path,
        );
        Self::run(reverse_addr, runtime).await
    }

    async fn start_with_registration_idle_timeout(id: &str, idle_timeout: Duration) -> Self {
        init_crypto();
        let (reverse_addr, reverse_socket) = bind_ephemeral_udp();
        let runtime = make_stargate_runtime_with_reverse_and_registration_idle_timeout(
            id,
            reverse_addr,
            Some(reverse_socket),
            idle_timeout,
        );
        Self::run(reverse_addr, runtime).await
    }

    async fn run(
        reverse_addr: SocketAddr,
        (grpc_addr, http_addr, runtime): (SocketAddr, SocketAddr, StargateRuntime),
    ) -> Self {
        let handle = runtime.start().await.expect("stargate failed to start");
        Self {
            reverse_addr,
            grpc_addr,
            http_addr,
            handle,
        }
    }

    /// Starts a router whose WatchStargates snapshots list every router in
    /// `peers`, so a test can drop a router from a Pylon's topology.
    async fn start_shared(id: &str, peers: Arc<Mutex<Vec<StargateInfo>>>) -> Self {
        Self::start_shared_with_protocol(id, peers, TunnelTransportProtocol::RawQuic).await
    }

    async fn start_shared_with_protocol(
        id: &str,
        peers: Arc<Mutex<Vec<StargateInfo>>>,
        tunnel_protocol: TunnelTransportProtocol,
    ) -> Self {
        init_crypto();
        let (reverse_addr, reverse_socket) = bind_ephemeral_udp();
        let (grpc_addr, http_addr, runtime) =
            make_stargate_runtime_with_shared_discovery_and_reverse(
                id,
                peers,
                reverse_addr,
                Some(reverse_socket),
                tunnel_protocol,
            );
        let handle = runtime.start().await.expect("stargate failed to start");
        Self {
            reverse_addr,
            grpc_addr,
            http_addr,
            handle,
        }
    }

    /// Starts a router that tells Pylons to register through a relay the test
    /// can stall, and drops a registration idle for `registration_idle_timeout`.
    async fn start_with_registration_relay(
        id: &str,
        registration_idle_timeout: Duration,
    ) -> (Self, StallableTcpRelay) {
        init_crypto();
        let relay_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let relay_addr = relay_listener.local_addr().unwrap();
        let (reverse_addr, reverse_socket) = bind_ephemeral_udp();
        let (grpc_addr, http_addr, runtime) = make_stargate_runtime_with_reverse_registration_relay(
            id,
            reverse_addr,
            Some(reverse_socket),
            format!("http://{relay_addr}"),
            registration_idle_timeout,
        );
        let relay = StallableTcpRelay::start(relay_listener, grpc_addr);
        let handle = runtime.start().await.expect("stargate failed to start");
        let stargate = Self {
            reverse_addr,
            grpc_addr,
            http_addr,
            handle,
        };
        (stargate, relay)
    }

    fn register_backend(
        &self,
        inference_server_id: &str,
        backend_addr: SocketAddr,
        model: &str,
    ) -> InferenceServerRegistrationClient {
        self.register_backend_with_drain_timeout(
            inference_server_id,
            backend_addr,
            model,
            pylon_lib::DEFAULT_SHUTDOWN_DRAIN_TIMEOUT,
        )
    }

    fn register_backend_with_drain_timeout(
        &self,
        inference_server_id: &str,
        backend_addr: SocketAddr,
        model: &str,
        shutdown_drain_timeout: Duration,
    ) -> InferenceServerRegistrationClient {
        let mut client = InferenceServerRegistrationClient::default();
        client
            .start(InferenceServerRegistrationConfig {
                shutdown_drain_timeout,
                ..reverse_backend_registration(
                    self.grpc_addr,
                    inference_server_id,
                    backend_addr,
                    model,
                )
            })
            .unwrap_or_else(|error| {
                panic!("failed to register reverse backend {inference_server_id}: {error}")
            });
        client
    }

    async fn wait_for_routing(&self, model: &str) {
        wait_for_routing(self.http_addr, model, ROUTING_TIMEOUT).await;
    }

    async fn post_json(
        &self,
        path: &str,
        model: &str,
        request_id: &str,
        body: &serde_json::Value,
    ) -> reqwest::Response {
        with_proxy_headers(
            reqwest::Client::new().post(format!("http://{}{path}", self.http_addr)),
            model,
            request_id,
        )
        .header("content-type", "application/json")
        .json(body)
        .send()
        .await
        .unwrap_or_else(|error| panic!("reverse tunnel request {request_id} failed: {error}"))
    }

    async fn post_streaming_chat(&self, model: &str, request_id: &str) -> reqwest::Response {
        self.post_json(
            "/v1/chat/completions",
            model,
            request_id,
            &serde_json::json!({
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true,
            }),
        )
        .await
    }

    async fn shutdown(self) {
        self.handle.begin_shutdown();
        assert!(
            self.handle.wait_for_shutdown(SHUTDOWN_TIMEOUT).await,
            "stargate should shut down within {SHUTDOWN_TIMEOUT:?}"
        );
    }
}

fn assert_backend_headers(response: &reqwest::Response, inference_server_id: &str, url: &str) {
    let headers = response.headers();
    for (name, expected) in [
        ("x-inference-server-id", inference_server_id),
        ("x-inference-server-url", url),
        ("x-stargate-cluster-id", inference_server_id),
    ] {
        let actual = headers
            .get(name)
            .unwrap_or_else(|| panic!("missing {name}"))
            .to_str()
            .unwrap_or_else(|error| panic!("invalid {name}: {error}"));
        assert_eq!(actual, expected, "unexpected {name}");
    }
}

async fn connect_reverse_tunnel(
    target: &str,
    inference_server_id: &str,
    upstream_http_base_url: &str,
    retry_interval: Duration,
    failure_context: &str,
) -> ReverseQuicTunnelHandle {
    let deadline = tokio::time::Instant::now() + SHUTDOWN_TIMEOUT;
    let mut poll = tokio::time::interval(retry_interval);
    loop {
        let mut config = ReverseQuicTunnelConfig::new(
            target.to_string(),
            inference_server_id.to_string(),
            upstream_http_base_url.to_string(),
        );
        config.quic_insecure = true;
        match start_reverse_quic_tunnel(config).await {
            Ok(handle) => return handle,
            Err(_) if tokio::time::Instant::now() < deadline => {
                poll.tick().await;
            }
            Err(error) => panic!("{failure_context}: {error}"),
        }
    }
}

fn reverse_backend_registration(
    grpc_addr: SocketAddr,
    inference_server_id: &str,
    backend_addr: SocketAddr,
    model: &str,
) -> InferenceServerRegistrationConfig {
    reverse_registration_config(
        vec![grpc_addr.to_string()],
        inference_server_id,
        format!("http://{backend_addr}"),
        PylonRuntimeState::new(InferenceServerStatus::Active, &[model.to_string()]),
    )
}

async fn start_dummy_backend_with_responses(model: &str) -> std::net::SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Router::new()
        .route("/v1/chat/completions", post(endpoint_contract_response))
        .route("/v1/responses", post(endpoint_contract_response))
        .route("/health", get(|| async { "ok" }))
        .with_state(model.to_string());
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

async fn endpoint_contract_response(State(model): State<String>, req: Request) -> Response {
    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|value| value.as_str().to_string())
        .unwrap_or_else(|| req.uri().path().to_string());
    if path_and_query.contains("fail=1") {
        let error = if path_and_query.starts_with("/v1/chat/completions") {
            "chat completions unavailable"
        } else {
            "responses unavailable"
        };
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(serde_json::json!({
                "error": error,
            })),
        )
            .into_response();
    }
    let body = axum::body::to_bytes(req.into_body(), 1024 * 1024)
        .await
        .expect("request body should be readable");
    let request_json: serde_json::Value =
        serde_json::from_slice(&body).expect("request body should be json");
    let is_chat_completion = path_and_query.starts_with("/v1/chat/completions");
    if is_chat_completion
        && request_json.get("stream").and_then(|value| value.as_bool()) != Some(true)
    {
        return axum::Json(serde_json::json!({
            "id": "chatcmpl-reverse-test", "object": "chat.completion", "model": model,
            "path_and_query": path_and_query,
            "choices": [{"index": 0, "message": {
                "role": "assistant", "content": "reverse contract echo"
            }, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 3, "total_tokens": 4},
        }))
        .into_response();
    }
    let stream_body = if is_chat_completion {
        format!(
            "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
            serde_json::json!({
                "id": "chatcmpl-reverse-test", "object": "chat.completion.chunk",
                "model": model.clone(), "path_and_query": path_and_query.clone(),
                "choices": [{"index": 0, "delta": {"role": "assistant"},
                    "finish_reason": null}],
            }),
            serde_json::json!({
                "id": "chatcmpl-reverse-test", "object": "chat.completion.chunk",
                "model": model, "path_and_query": path_and_query, "request": request_json,
                "choices": [{"index": 0, "delta": {"content": "reverse contract echo"},
                    "finish_reason": null}],
            })
        )
    } else {
        format!(
            "event: response.completed\ndata: {}\n\n",
            serde_json::json!({
                "type": "response.completed",
                "response": {"object": "response", "model": model,
                    "path_and_query": path_and_query, "request": request_json},
            })
        )
    };
    ([("content-type", "text/event-stream")], stream_body).into_response()
}

fn assert_json_string_fields(actual: &serde_json::Value, expected: &[(&str, &str)]) {
    for (pointer, value) in expected {
        assert_eq!(
            actual.pointer(pointer).and_then(serde_json::Value::as_str),
            Some(*value),
            "unexpected {pointer}"
        );
    }
}

#[tokio::test]
async fn reverse_tunnel_proxies_chat_endpoint_contract() {
    let stargate = ReverseStargate::start("test-sg-rt-chat-contract").await;
    let backend_addr = start_dummy_backend_with_responses("rt-chat-contract-model").await;
    let mut reg_client = stargate.register_backend(
        "rt-chat-contract-inst",
        backend_addr,
        "rt-chat-contract-model",
    );
    stargate.wait_for_routing("rt-chat-contract-model").await;
    let body = serde_json::json!({
        "model": "rt-chat-contract-model",
        "messages": [{"role": "user", "content": "reverse contract"}],
        "stream": true,
    });
    let resp = stargate
        .post_json(
            "/v1/chat/completions?trace=reverse-chat",
            "rt-chat-contract-model",
            "req-rt-chat-contract",
            &body,
        )
        .await;
    assert_eq!(resp.status(), 200);
    assert_backend_headers(
        &resp,
        "rt-chat-contract-inst",
        &format!("http://{backend_addr}"),
    );
    let response_text = resp.text().await.expect("response should be text");
    let events = parse_sse_events(&response_text).expect("response should be valid SSE");
    assert_sse_done(&events);
    let payloads = json_events(&events);
    let payload = payloads
        .iter()
        .find(|payload| {
            payload.pointer("/choices/0/delta/content")
                == Some(&serde_json::json!("reverse contract echo"))
        })
        .unwrap_or_else(|| {
            panic!("reverse chat SSE payload did not preserve the endpoint contract: {payloads:#?}")
        });
    assert_json_string_fields(
        payload,
        &[
            ("/object", "chat.completion.chunk"),
            ("/model", "rt-chat-contract-model"),
            ("/path_and_query", "/v1/chat/completions?trace=reverse-chat"),
            ("/request/messages/0/content", "reverse contract"),
        ],
    );
    reg_client.stop();
    stargate.shutdown().await;
}

#[tokio::test]
async fn reverse_tunnel_proxies_streaming_response() {
    let stargate = ReverseStargate::start("test-sg-rt-stream").await;
    let backend_addr = start_dummy_backend("rt-stream-model").await;
    let mut reg_client =
        stargate.register_backend("rt-stream-inst", backend_addr, "rt-stream-model");
    stargate.wait_for_routing("rt-stream-model").await;
    let resp = stargate
        .post_streaming_chat("rt-stream-model", "req-rt-stream")
        .await;
    assert_eq!(resp.status(), 200);
    let sse_text = resp.text().await.expect("failed to read streaming body");
    let events = parse_sse_events(&sse_text).expect("streaming body should be valid SSE");
    assert_sse_done(&events);
    assert_eq!(
        chat_completion_contents(&events),
        vec!["Hello", " world", "!"]
    );
    reg_client.stop();
    stargate.shutdown().await;
}

#[tokio::test]
async fn reverse_tunnel_proxies_responses_response() {
    let stargate = ReverseStargate::start("test-sg-rt-responses").await;
    let backend_addr = start_dummy_backend_with_responses("rt-responses-model").await;
    let mut reg_client =
        stargate.register_backend("rt-responses-inst", backend_addr, "rt-responses-model");
    stargate.wait_for_routing("rt-responses-model").await;
    let body = serde_json::json!({
        "model": "rt-responses-model",
        "input": "hi",
        "max_output_tokens": 2,
        "stream": true,
    });
    let resp = stargate
        .post_json(
            "/v1/responses?trace=reverse-responses",
            "rt-responses-model",
            "req-rt-responses",
            &body,
        )
        .await;
    assert_eq!(resp.status(), 200);
    assert_backend_headers(
        &resp,
        "rt-responses-inst",
        &format!("http://{backend_addr}"),
    );
    let response_text = resp.text().await.expect("response should be text");
    let events = parse_sse_events(&response_text).expect("response should be valid SSE");
    assert_eq!(
        events
            .iter()
            .filter_map(|event| event.event_name.as_deref())
            .collect::<Vec<_>>(),
        vec!["response.completed"]
    );
    let payloads = json_events(&events);
    let completed = payloads
        .iter()
        .find(|payload| payload["type"] == "response.completed")
        .expect("responses stream should include response.completed");
    assert_json_string_fields(
        completed,
        &[
            ("/response/object", "response"),
            ("/response/model", "rt-responses-model"),
            (
                "/response/path_and_query",
                "/v1/responses?trace=reverse-responses",
            ),
            ("/response/request/input", "hi"),
        ],
    );
    assert_eq!(completed["response"]["request"]["stream"], true);
    reg_client.stop();
    stargate.shutdown().await;
}

#[tokio::test]
async fn reverse_tunnel_forwards_endpoint_upstream_errors() {
    let stargate = ReverseStargate::start("test-sg-rt-endpoint-errors").await;
    let backend_addr = start_dummy_backend_with_responses("rt-error-model").await;
    let mut reg_client = stargate.register_backend("rt-error-inst", backend_addr, "rt-error-model");
    stargate.wait_for_routing("rt-error-model").await;
    let expected_url = format!("http://{backend_addr}");
    let cases = [
        (
            "/v1/chat/completions?fail=1",
            "chat completions unavailable",
            serde_json::json!({"model": "rt-error-model", "messages": [{"role": "user",
                "content": "hi"}], "stream": true}),
        ),
        (
            "/v1/responses?fail=1",
            "responses unavailable",
            serde_json::json!({"model": "rt-error-model", "input": "hi", "stream": true}),
        ),
    ];
    for (path, expected_error, body) in cases {
        let resp = stargate
            .post_json(
                path,
                "rt-error-model",
                &format!("req-rt-error-{path}"),
                &body,
            )
            .await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_backend_headers(&resp, "rt-error-inst", &expected_url);
        let response_json: serde_json::Value = resp.json().await.expect("response should be json");
        assert_eq!(response_json["error"], expected_error);
    }
    reg_client.stop();
    stargate.shutdown().await;
}

/// Reverse-tunnel chat completions must reject non-streaming requests with 400.
#[tokio::test]
async fn reverse_tunnel_rejects_non_streaming_chat_completions() {
    let stargate = ReverseStargate::start("test-sg-rt-nonstream").await;
    let backend_addr = start_dummy_backend("rt-ns-model").await;
    let mut reg_client = stargate.register_backend("rt-ns-inst", backend_addr, "rt-ns-model");
    stargate.wait_for_routing("rt-ns-model").await;
    let body = serde_json::json!({
        "model": "rt-ns-model",
        "messages": [{"role": "user", "content": "hi"}],
    });
    let resp = stargate
        .post_json(
            "/v1/chat/completions",
            "rt-ns-model",
            "req-rt-nonstream",
            &body,
        )
        .await;
    assert_eq!(
        resp.status(),
        400,
        "non-streaming chat completions should be rejected by reverse tunnel"
    );
    reg_client.stop();
    stargate.shutdown().await;
}

#[tokio::test]
async fn reverse_tunnel_disconnection_removes_from_routing() {
    let stargate = ReverseStargate::start("test-sg-rt-disconnect").await;
    let backend_addr = start_dummy_backend("rt-disc-model").await;
    let mut reg_client = stargate.register_backend("rt-disc-inst", backend_addr, "rt-disc-model");
    stargate.wait_for_routing("rt-disc-model").await;
    reg_client.stop();
    wait_for_unroutable(stargate.http_addr, "rt-disc-model", ROUTING_TIMEOUT).await;
    stargate.shutdown().await;
}

#[tokio::test]
async fn reverse_tunnel_reconnection_restores_routing() {
    let stargate = ReverseStargate::start("test-sg-rt-reconnect").await;
    let backend_addr = start_dummy_backend("rt-recon-model").await;
    let mut reg_client = stargate.register_backend("rt-recon-inst", backend_addr, "rt-recon-model");
    stargate.wait_for_routing("rt-recon-model").await;
    reg_client.stop();
    wait_for_unroutable(stargate.http_addr, "rt-recon-model", ROUTING_TIMEOUT).await;

    // The same backend identity must become routable again.
    let mut reg_client2 =
        stargate.register_backend("rt-recon-inst", backend_addr, "rt-recon-model");
    stargate.wait_for_routing("rt-recon-model").await;
    let resp = stargate
        .post_streaming_chat("rt-recon-model", "req-rt-recon-verify")
        .await;
    assert_eq!(resp.status(), 200);
    let text = resp.text().await.unwrap();
    assert_sse_done(&parse_sse_events(&text).expect("reconnected stream should be valid SSE"));
    reg_client2.stop();
    stargate.shutdown().await;
}

/// A reverse instance whose registration stream and tunnel the test drives
/// separately, so the tunnel can close while the registration stays open.
struct SplitReverseInstance {
    inference_server_id: String,
    update: InferenceServerRegistration,
    updates: flume::Sender<InferenceServerRegistration>,
    acks: tonic::Streaming<InferenceServerAck>,
    tunnel_target: String,
    tunnel: Option<ReverseQuicTunnelHandle>,
}

impl SplitReverseInstance {
    /// Registers without heartbeat metadata, so only an update or the
    /// registration idle timeout can change routing from the stream side.
    async fn connect(
        stargate: &ReverseStargate,
        inference_server_id: &str,
        backend_addr: SocketAddr,
        model: &str,
    ) -> Self {
        let channel = Channel::from_shared(format!("http://{}", stargate.grpc_addr))
            .unwrap()
            .connect()
            .await
            .expect("grpc connect failed");
        let update = InferenceServerRegistration {
            inference_server_id: inference_server_id.to_string(),
            cluster_id: inference_server_id.to_string(),
            inference_server_url: format!("http://{backend_addr}"),
            models: [(
                model.to_string(),
                InferenceServerModelRegistration {
                    stats: Some(ModelStats {
                        last_mean_input_tps: 100.0,
                        max_output_tps: 100.0,
                        ..ModelStats::default()
                    }),
                    status: InferenceServerStatus::Active.into(),
                },
            )]
            .into(),
            reverse_tunnel: true,
        };
        let (updates, rx) = flume::bounded(8);
        updates.send_async(update.clone()).await.unwrap();
        let acks = StargateControlPlaneClient::new(channel)
            .register_inference_server(rx.into_stream())
            .await
            .expect("registration rpc failed")
            .into_inner();
        let mut instance = Self {
            inference_server_id: inference_server_id.to_string(),
            update,
            updates,
            acks,
            tunnel_target: format!("localhost:{}", stargate.reverse_addr.port()),
            tunnel: None,
        };
        instance.next_ack().await;
        instance.connect_tunnel().await;
        instance
    }

    /// Connects the tunnel, then reports it the way Pylon does after a tunnel change.
    async fn connect_tunnel(&mut self) {
        self.tunnel = Some(
            connect_reverse_tunnel(
                &self.tunnel_target,
                &self.inference_server_id,
                &self.update.inference_server_url,
                Duration::from_millis(50),
                "split reverse instance tunnel failed",
            )
            .await,
        );
        self.queue_update().await;
        self.next_ack().await;
    }

    async fn close_tunnel(&mut self) {
        self.tunnel
            .take()
            .expect("tunnel must be connected before it closes")
            .shutdown()
            .await;
    }

    async fn queue_update(&self) {
        self.updates.send_async(self.update.clone()).await.unwrap();
    }

    async fn next_ack(&mut self) {
        tokio::time::timeout(ROUTING_TIMEOUT, self.acks.message())
            .await
            .expect("registration ack timed out")
            .expect("registration ack stream failed")
            .expect("registration ack stream ended");
    }
}

fn gathered_metrics(handle: &StargateHandle) -> String {
    let mut buffer = Vec::new();
    TextEncoder::new()
        .encode(&handle.metrics().registry().gather(), &mut buffer)
        .expect("encode metrics");
    String::from_utf8(buffer).expect("metrics must be utf8")
}

async fn wait_for_metric_line(
    label: &str,
    handle: &StargateHandle,
    expected: &str,
    timeout: Duration,
) {
    wait_until(
        &format!("{label}: metrics containing {expected:?}"),
        timeout,
        Duration::from_millis(20),
        || async {
            let metrics = gathered_metrics(handle);
            metrics
                .lines()
                .any(|line| line == expected)
                .then_some(())
                .ok_or(metrics)
        },
    )
    .await;
}

fn active_count_line(model: &str, count: usize) -> String {
    format!(r#"stargate_active_inference_servers{{model="{model}",routing_key=""}} {count}"#)
}

/// The instance must leave routing when its tunnel closes, even while its
/// registration stream stays open, and come back when the tunnel reconnects.
#[tokio::test]
async fn reverse_tunnel_close_removes_instance_until_tunnel_reconnects() {
    // Removal must not wait for the next update or the registration idle timeout;
    // without the removal at close, the route stays for the reverse connect
    // timeout (10 s here) or longer.
    const REMOVAL_TIMEOUT: Duration = Duration::from_secs(5);
    // (label, update queued right after the close)
    for (label, update_at_close) in [("silent registration", false), ("update at close", true)] {
        let model = "rt-close-model";
        let mut lb_config = tempfile::NamedTempFile::new().expect("failed to create temp file");
        write!(lb_config, r#"{{"default": "round-robin", "models": {{}}}}"#)
            .expect("failed to write config");
        let stargate = ReverseStargate::start_with_lb(
            "test-sg-rt-close",
            Some(lb_config.path().to_str().unwrap().to_string()),
        )
        .await;
        let mut kept =
            stargate.register_backend("rt-close-kept", start_dummy_backend(model).await, model);
        let mut closing = SplitReverseInstance::connect(
            &stargate,
            "rt-close-closing",
            start_dummy_backend(model).await,
            model,
        )
        .await;
        wait_for_metric_line(
            label,
            &stargate.handle,
            &active_count_line(model, 2),
            ROUTING_TIMEOUT,
        )
        .await;

        closing.close_tunnel().await;
        if update_at_close {
            closing.queue_update().await;
        }
        wait_for_metric_line(
            label,
            &stargate.handle,
            &active_count_line(model, 1),
            REMOVAL_TIMEOUT,
        )
        .await;
        wait_for_metric_line(
            label,
            &stargate.handle,
            "stargate_reverse_tunnel_closes_total 1",
            REMOVAL_TIMEOUT,
        )
        .await;
        for request in 0..4 {
            let response = stargate
                .post_streaming_chat(model, &format!("req-rt-close-{request}"))
                .await;
            assert_eq!(response.status(), 200, "{label}: request {request}");
            assert_eq!(
                response.headers()["x-inference-server-id"],
                "rt-close-kept",
                "{label}: request {request} must avoid the closed instance"
            );
        }
        // A request that picked the closed instance would also end as 200 after a failover.
        let metrics = gathered_metrics(&stargate.handle);
        assert!(
            !metrics.contains(r#"reason="connect_failover""#),
            "{label}: no request may try the closed instance:\n{metrics}"
        );

        closing.connect_tunnel().await;
        let seen = wait_for_inference_server_ids(
            stargate.http_addr,
            model,
            "req-rt-close-restored",
            2,
            ROUTING_TIMEOUT,
            Duration::from_millis(50),
        )
        .await;
        assert!(
            seen.contains("rt-close-closing"),
            "{label}: the reconnected instance must serve again, saw: {seen:?}"
        );

        closing.close_tunnel().await;
        drop(closing);
        kept.stop();
        stargate.shutdown().await;
    }
}

/// A tunnel close must not restart the registration idle timeout.
#[tokio::test]
async fn reverse_tunnel_close_keeps_registration_idle_deadline() {
    const IDLE_TIMEOUT: Duration = Duration::from_secs(3);
    let stargate = ReverseStargate::start_with_registration_idle_timeout(
        "test-sg-rt-close-idle",
        IDLE_TIMEOUT,
    )
    .await;
    let model = "rt-close-idle-model";
    let mut instance = SplitReverseInstance::connect(
        &stargate,
        "rt-close-idle",
        start_dummy_backend(model).await,
        model,
    )
    .await;
    // The idle deadline runs from the receipt of the last update, just before its ack.
    let last_ack = tokio::time::Instant::now();
    tokio::time::sleep(Duration::from_secs(2)).await;
    instance.close_tunnel().await;

    let ended = tokio::time::timeout(Duration::from_secs(10), instance.acks.message())
        .await
        .expect("registration must end by its idle timeout");
    let elapsed = last_ack.elapsed();
    assert!(
        !matches!(ended, Ok(Some(_))),
        "a silent registration must not be acknowledged again: {ended:?}"
    );
    assert!(
        elapsed >= IDLE_TIMEOUT - Duration::from_millis(500)
            && elapsed < IDLE_TIMEOUT + Duration::from_secs(1),
        "registration ended {elapsed:?} after its last update; idle timeout is {IDLE_TIMEOUT:?}"
    );
    drop(instance);
    stargate.shutdown().await;
}

#[tokio::test]
async fn reverse_tunnel_unregistered_id_rejected() {
    let stargate = ReverseStargate::start("test-sg-rt-unreg").await;
    let deadline = tokio::time::Instant::now() + SHUTDOWN_TIMEOUT;
    let mut poll = tokio::time::interval(Duration::from_millis(50));

    let result = loop {
        let mut cfg = ReverseQuicTunnelConfig::new(
            format!("localhost:{}", stargate.reverse_addr.port()),
            "totally-unknown-inst".to_string(),
            "http://127.0.0.1:9999".to_string(),
        );
        cfg.quic_insecure = true;
        let r = start_reverse_quic_tunnel(cfg).await;
        match &r {
            Err(TunnelError::HandshakeRejected { .. }) | Ok(_) => break r,
            Err(_) if tokio::time::Instant::now() < deadline => {
                poll.tick().await;
            }
            Err(_) => break r,
        }
    };

    match result {
        Err(TunnelError::HandshakeRejected { reason }) => {
            assert!(
                reason.contains("unauthorized"),
                "NACK reason should reach the client with the server's rejection message, \
                 but got: {reason}"
            );
        }
        Err(other) => panic!("expected handshake rejection, got: {other}"),
        Ok(handle) => {
            handle.shutdown().await;
            panic!("expected reverse handshake rejection for unregistered id");
        }
    }
    stargate.shutdown().await;
}

#[tokio::test]
async fn reverse_tunnel_multiple_instances() {
    let mut tmp_file = tempfile::NamedTempFile::new().expect("failed to create temp file");
    write!(tmp_file, r#"{{"default": "round-robin", "models": {{}}}}"#)
        .expect("failed to write config");
    let config_path = tmp_file.path().to_str().unwrap().to_string();
    let stargate = ReverseStargate::start_with_lb("test-sg-rt-multi", Some(config_path)).await;
    let backend_addr_a = start_dummy_backend("rt-multi-model").await;
    let backend_addr_b = start_dummy_backend("rt-multi-model").await;
    let mut reg_a = stargate.register_backend("rt-multi-a", backend_addr_a, "rt-multi-model");
    let mut reg_b = stargate.register_backend("rt-multi-b", backend_addr_b, "rt-multi-model");

    let seen = wait_for_inference_server_ids(
        stargate.http_addr,
        "rt-multi-model",
        "req-rt-multi-wait",
        2,
        Duration::from_secs(20),
        Duration::from_millis(200),
    )
    .await;
    assert_eq!(
        seen.len(),
        2,
        "expected both reverse tunnel instances to register, saw: {seen:?}"
    );

    let mut ids = HashSet::new();
    for _ in 0..6 {
        let resp = stargate
            .post_streaming_chat("rt-multi-model", "req-rt-multi-run")
            .await;
        assert_eq!(resp.status(), 200);
        let id = resp
            .headers()
            .get("x-inference-server-id")
            .unwrap()
            .to_str()
            .unwrap()
            .to_string();
        ids.insert(id);
    }
    assert_eq!(
        ids.len(),
        2,
        "round-robin over 6 requests should hit both instances, saw: {ids:?}"
    );
    reg_a.stop();
    reg_b.stop();
    stargate.shutdown().await;
}

/// Regression: duplicate registration heartbeat ACKs once caused a QUIC reconnect
/// storm. Count connection events through 30 ACK opportunities and prove the
/// established tunnel remains connected and functional.
#[tokio::test]
async fn reverse_tunnel_does_not_reconnect_on_duplicate_acks() {
    let connect_count = Arc::new(AtomicU64::new(0));
    struct ConnectCounter(Arc<AtomicU64>);
    impl<S: tracing::Subscriber> tracing_subscriber::layer::Layer<S> for ConnectCounter {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _ctx: tracing_subscriber::layer::Context<'_, S>,
        ) {
            if event.metadata().target().contains("pylon_lib") {
                struct MessageVisitor<'a>(&'a AtomicU64);
                impl tracing::field::Visit for MessageVisitor<'_> {
                    fn record_debug(
                        &mut self,
                        field: &tracing::field::Field,
                        value: &dyn std::fmt::Debug,
                    ) {
                        if field.name() == "message"
                            && format!("{value:?}").contains("reverse tunnel connected")
                        {
                            self.0.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                event.record(&mut MessageVisitor(&self.0));
            }
        }
    }
    let _guard = {
        use tracing_subscriber::layer::SubscriberExt;
        use tracing_subscriber::util::SubscriberInitExt;
        tracing_subscriber::registry()
            .with(ConnectCounter(connect_count.clone()))
            .set_default()
    };
    let stargate = ReverseStargate::start("test-sg-rt-no-storm").await;
    let backend_addr = start_dummy_backend("rt-storm-model").await;
    let mut reg_client = stargate.register_backend("rt-storm-inst", backend_addr, "rt-storm-model");
    stargate.wait_for_routing("rt-storm-model").await;
    connect_count.store(0, Ordering::SeqCst);

    // Any reconnect during 30 heartbeat opportunities must fail immediately.
    let mut heartbeat_window = tokio::time::interval(Duration::from_millis(100));
    heartbeat_window.tick().await;
    for _ in 0..30 {
        heartbeat_window.tick().await;
        assert_eq!(
            connect_count.load(Ordering::SeqCst),
            0,
            "tunnel should not reconnect during steady-state duplicate ACK heartbeats"
        );
    }

    let resp = stargate
        .post_streaming_chat("rt-storm-model", "req-rt-storm-verify")
        .await;
    assert_eq!(resp.status(), 200);
    let reconnects = connect_count.load(Ordering::SeqCst);
    assert_eq!(
        reconnects, 0,
        "tunnel should not reconnect during steady-state heartbeats, \
         but reconnected {reconnects} times in 3 seconds"
    );

    reg_client.stop();
    stargate.shutdown().await;
}

/// Regression: dropping a tunnel handle without `shutdown()` must release the
/// server connection so the same inference-server identity can reconnect.
#[tokio::test]
async fn dropped_handle_does_not_block_reconnection() {
    let stargate = ReverseStargate::start("test-sg-rt-drop-leak").await;

    // Raw gRPC registration authorizes the reverse handshake.
    let endpoint = format!("http://{}", stargate.grpc_addr);
    let channel = Channel::from_shared(endpoint)
        .unwrap()
        .connect()
        .await
        .expect("grpc connect failed");
    let mut client = StargateControlPlaneClient::new(channel);
    let (tx, rx) = flume::bounded(8);
    tx.send_async(InferenceServerRegistration {
        inference_server_id: "drop-leak-inst".to_string(),
        cluster_id: String::new(),
        inference_server_url: "http://127.0.0.1:9999".to_string(),
        models: Default::default(),
        reverse_tunnel: true,
    })
    .await
    .unwrap();
    let _reg_stream = client
        .register_inference_server(rx.into_stream())
        .await
        .expect("registration rpc failed");

    let target = format!("localhost:{}", stargate.reverse_addr.port());
    let handle1 = connect_reverse_tunnel(
        &target,
        "drop-leak-inst",
        "http://127.0.0.1:9999",
        Duration::from_millis(50),
        "first reverse tunnel failed",
    )
    .await;
    // Simulate task abortion rather than graceful tunnel shutdown.
    drop(handle1);
    let handle2 = connect_reverse_tunnel(
        &target,
        "drop-leak-inst",
        "http://127.0.0.1:9999",
        Duration::from_millis(100),
        "second reverse tunnel should succeed after first handle was dropped",
    )
    .await;
    handle2.shutdown().await;
    // End the gRPC stream before tonic's graceful shutdown.
    drop(tx);
    stargate.shutdown().await;
}

/// TCP relay that holds bytes in both directions while stalled, like a network
/// stall on Pylon's registration connection that spares its QUIC tunnel.
struct StallableTcpRelay {
    stalled: watch::Sender<bool>,
}

impl StallableTcpRelay {
    fn start(listener: TcpListener, upstream: SocketAddr) -> Self {
        let (stalled, stalled_rx) = watch::channel(false);
        tokio::spawn(async move {
            while let Ok((inbound, _)) = listener.accept().await {
                let Ok(outbound) = TcpStream::connect(upstream).await else {
                    continue;
                };
                let (inbound_read, inbound_write) = inbound.into_split();
                let (outbound_read, outbound_write) = outbound.into_split();
                tokio::spawn(relay_unless_stalled(
                    inbound_read,
                    outbound_write,
                    stalled_rx.clone(),
                ));
                tokio::spawn(relay_unless_stalled(
                    outbound_read,
                    inbound_write,
                    stalled_rx.clone(),
                ));
            }
        });
        Self { stalled }
    }

    fn set_stalled(&self, stalled: bool) {
        self.stalled.send_replace(stalled);
    }
}

async fn relay_unless_stalled(
    mut from: OwnedReadHalf,
    mut to: OwnedWriteHalf,
    mut stalled: watch::Receiver<bool>,
) {
    let mut buffer = vec![0; 16 * 1024];
    loop {
        let read = match from.read(&mut buffer).await {
            Ok(0) | Err(_) => break,
            Ok(read) => read,
        };
        if stalled.wait_for(|stalled| !stalled).await.is_err() {
            break;
        }
        if to.write_all(&buffer[..read]).await.is_err() {
            break;
        }
    }
    let _ = to.shutdown().await;
}

/// Chat backend that answers a "hold" message with one streamed chunk, then
/// sends the rest only after `release`. Other requests answer at once.
struct MidStreamHeldBackend {
    addr: SocketAddr,
    release: Arc<tokio::sync::Notify>,
}

async fn start_mid_stream_held_backend(model: &str) -> MidStreamHeldBackend {
    let release = Arc::new(tokio::sync::Notify::new());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let model = model.to_string();
    let handler_release = release.clone();
    let app = Router::new()
        .route(
            "/v1/chat/completions",
            post(
                move |axum::Json(req): axum::Json<crate::common::ChatRequest>| {
                    let model = model.clone();
                    let release = handler_release.clone();
                    async move {
                        let content = req
                            .messages
                            .first()
                            .and_then(|message| message["content"].as_str());
                        if content != Some("hold") {
                            return crate::common::dummy_chat(
                                State(crate::common::DummyState { model }),
                                axum::Json(req),
                            )
                            .await;
                        }
                        let chunk = move |content: &str| {
                            Event::default().data(
                                serde_json::json!({
                                    "id": "chatcmpl-held", "object": "chat.completion.chunk",
                                    "model": model,
                                    "choices": [{"index": 0, "delta": {"content": content},
                                        "finish_reason": null}],
                                })
                                .to_string(),
                            )
                        };
                        let stream = async_stream::stream! {
                            yield Ok::<_, std::convert::Infallible>(chunk("before stall"));
                            release.notified().await;
                            yield Ok(chunk(" after stall"));
                            yield Ok(Event::default().data("[DONE]"));
                        };
                        Sse::new(stream).into_response()
                    }
                },
            ),
        )
        .route("/health", get(|| async { "ok" }));
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    MidStreamHeldBackend { addr, release }
}

/// A streaming request that a `MidStreamHeldBackend` holds after its first
/// chunk.
struct HeldStream {
    response: reqwest::Response,
    body: String,
}

impl HeldStream {
    /// Sends a "hold" request through `stargate` and reads until the backend
    /// holds the stream.
    async fn open(stargate: &ReverseStargate, model: &str, request_id: &str) -> Self {
        let mut response = stargate
            .post_json(
                "/v1/chat/completions",
                model,
                request_id,
                &serde_json::json!({
                    "model": model,
                    "messages": [{"role": "user", "content": "hold"}],
                    "stream": true,
                }),
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = String::new();
        tokio::time::timeout(ROUTING_TIMEOUT, async {
            while !body.contains("before stall") {
                let chunk = response
                    .chunk()
                    .await
                    .expect("live stream read failed")
                    .expect("live stream ended before its first chunk");
                body.push_str(std::str::from_utf8(&chunk).expect("live stream should be UTF-8"));
            }
        })
        .await
        .expect("first live chunk should arrive within 10s");
        Self { response, body }
    }

    /// Releases the backend and checks that the stream finishes intact.
    async fn finish(self, backend: &MidStreamHeldBackend) {
        let Self { response, mut body } = self;
        backend.release.notify_one();
        body.push_str(&response.text().await.expect("live stream should finish"));
        let events = parse_sse_events(&body).expect("live stream should be valid SSE");
        assert_sse_done(&events);
        assert_eq!(
            chat_completion_contents(&events),
            vec!["before stall", " after stall"]
        );
    }
}

fn registration_stream_connected(metrics: &PylonMetrics) -> Option<bool> {
    let text = metrics.gather_text().expect("pylon metrics should encode");
    text.lines()
        .find(|line| line.starts_with("pylon_registration_stream_connected{"))
        .map(|line| line.ends_with(" 1"))
}

/// A stall on Pylon's registration connection that outlasts the router's idle
/// timeout drops the registration. A stream already on the raw QUIC tunnel must
/// stay open while Pylon registers again, and then finish.
#[tokio::test]
async fn reverse_registration_stall_keeps_live_stream_and_reregisters() {
    const IDLE_TIMEOUT: Duration = Duration::from_secs(1);
    let (stargate, relay) =
        ReverseStargate::start_with_registration_relay("test-sg-rt-stall", IDLE_TIMEOUT).await;
    let backend = start_mid_stream_held_backend("rt-stall-model").await;
    let metrics = PylonMetrics::new().expect("pylon metrics should initialize");
    let mut config = reverse_backend_registration(
        stargate.grpc_addr,
        "rt-stall-inst",
        backend.addr,
        "rt-stall-model",
    );
    config.forwarding.metrics = Some(metrics.clone());
    let mut reg_client = InferenceServerRegistrationClient::default();
    reg_client
        .start(config)
        .expect("reverse backend should register");
    stargate.wait_for_routing("rt-stall-model").await;

    let live = HeldStream::open(&stargate, "rt-stall-model", "req-rt-stall-live").await;

    relay.set_stalled(true);
    tokio::time::sleep(2 * IDLE_TIMEOUT).await;
    relay.set_stalled(false);
    // Keep the stream open until Pylon has seen the registration close and has
    // registered again with a new tunnel. Pylon first waits a bounded time for
    // open streams, then leaves them on the old connection.
    for (connected, waiting_for) in [
        (false, "Pylon to see its registration closed"),
        (true, "Pylon to register again"),
    ] {
        wait_until(
            waiting_for,
            ROUTING_TIMEOUT,
            Duration::from_millis(20),
            || {
                let observed = registration_stream_connected(&metrics);
                async move {
                    if observed == Some(connected) {
                        Ok(())
                    } else {
                        Err(observed)
                    }
                }
            },
        )
        .await;
    }
    live.finish(&backend).await;
    stargate.wait_for_routing("rt-stall-model").await;

    reg_client.stop();
    stargate.shutdown().await;
}

const RETIRE_MODEL: &str = "rt-retire-model";

/// Two routers that list each other, and a Pylon seeded with only `staying`
/// that finds `leaving` through the watch. A stream is held open on `leaving`.
struct RetiringRouter {
    peers: Arc<Mutex<Vec<StargateInfo>>>,
    leaving_id: String,
    leaving: ReverseStargate,
    staying: ReverseStargate,
    backend: MidStreamHeldBackend,
    reg_client: InferenceServerRegistrationClient,
    live: HeldStream,
}

impl RetiringRouter {
    async fn start(name: &str) -> Self {
        Self::start_with_protocol(name, TunnelTransportProtocol::RawQuic).await
    }

    async fn start_with_protocol(name: &str, tunnel_protocol: TunnelTransportProtocol) -> Self {
        let peers = Arc::new(Mutex::new(Vec::new()));
        let leaving_id = format!("test-sg-{name}-leaving");
        let leaving = ReverseStargate::start_shared_with_protocol(
            &leaving_id,
            peers.clone(),
            tunnel_protocol,
        )
        .await;
        let staying = ReverseStargate::start_shared_with_protocol(
            &format!("test-sg-{name}-staying"),
            peers.clone(),
            tunnel_protocol,
        )
        .await;
        let backend = start_mid_stream_held_backend(RETIRE_MODEL).await;
        let mut reg_client = InferenceServerRegistrationClient::default();
        reg_client
            .start(InferenceServerRegistrationConfig {
                tunnel_protocol,
                ..reverse_backend_registration(
                    staying.grpc_addr,
                    &format!("{name}-inst"),
                    backend.addr,
                    RETIRE_MODEL,
                )
            })
            .expect("registration client should start");
        leaving.wait_for_routing(RETIRE_MODEL).await;
        staying.wait_for_routing(RETIRE_MODEL).await;
        let live = HeldStream::open(&leaving, RETIRE_MODEL, &format!("req-{name}-live")).await;
        Self {
            peers,
            leaving_id,
            leaving,
            staying,
            backend,
            reg_client,
            live,
        }
    }

    /// Drops `leaving` from the topology and returns once it stops routing,
    /// which is when Pylon has closed that registration.
    async fn retire_leaving(&self) -> tokio::time::Instant {
        self.peers
            .lock()
            .unwrap()
            .retain(|router| router.stargate_id != self.leaving_id);
        wait_for_unroutable(self.leaving.http_addr, RETIRE_MODEL, ROUTING_TIMEOUT).await;
        tokio::time::Instant::now()
    }
}

/// A router that leaves Pylon's topology, for example when it turns unready,
/// loses the registration. While a stream on its tunnel drains, Pylon still
/// registers with a router that joins, and the stream finishes.
#[tokio::test]
async fn retired_router_drains_while_pylon_follows_the_topology() {
    let mut fixture = RetiringRouter::start("rt-retire").await;
    let retired_at = fixture.retire_leaving().await;

    let joining =
        ReverseStargate::start_shared("test-sg-rt-retire-joining", fixture.peers.clone()).await;
    joining.wait_for_routing(RETIRE_MODEL).await;
    assert!(
        retired_at.elapsed() < TASK_SHUTDOWN_TIMEOUT - Duration::from_secs(1),
        "Pylon should register with a joining router while a retired one drains, \
         not after waiting on it: took {:?}",
        retired_at.elapsed()
    );

    tokio::time::sleep_until(retired_at + TASK_SHUTDOWN_TIMEOUT + Duration::from_secs(1)).await;
    fixture.live.finish(&fixture.backend).await;

    fixture.reg_client.stop();
    joining.shutdown().await;
    fixture.leaving.shutdown().await;
    fixture.staying.shutdown().await;
}

/// Pylon's shutdown waits for a retired router whose tunnel is still draining.
#[tokio::test]
async fn pylon_shutdown_waits_for_retired_router_drain() {
    let fixture = RetiringRouter::start("rt-retire-stop").await;
    let retired_at = fixture.retire_leaving().await;
    // Pylon used to stop tracking a retired router's drain after 5 s.
    tokio::time::sleep_until(retired_at + TASK_SHUTDOWN_TIMEOUT + Duration::from_secs(1)).await;

    let RetiringRouter {
        leaving,
        staying,
        backend,
        mut reg_client,
        live,
        ..
    } = fixture;
    let shutdown = tokio::spawn(async move {
        reg_client.shutdown().await;
    });
    // Nothing runs on the staying router's tunnel, so its own drain takes
    // about 3 s: the 2 s accept window and the 1 s close linger.
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert!(
        !shutdown.is_finished(),
        "Pylon's shutdown should wait for the retired router's stream"
    );

    live.finish(&backend).await;
    tokio::time::timeout(ROUTING_TIMEOUT, shutdown)
        .await
        .expect("Pylon should shut down once the retired router's stream finishes")
        .expect("shutdown task should not panic");
    leaving.shutdown().await;
    staying.shutdown().await;
}

/// Over HTTP/3 and WebTransport, both drains keep a stream that runs past the
/// 2 s accept window: the drain of a router that leaves the topology, and
/// Pylon's own shutdown. HTTP/3 used to close the tunnel when the accept window
/// ended, and WebTransport as soon as its last stream finished, which cut the
/// end of that stream.
#[tokio::test]
async fn http3_and_webtransport_drains_keep_streams_past_the_accept_window() {
    const PAST_ACCEPT_WINDOW: Duration = Duration::from_secs(4);
    for protocol in [
        TunnelTransportProtocol::Http3,
        TunnelTransportProtocol::WebTransport,
    ] {
        let name = format!("rt-drain-{protocol:?}").to_lowercase();
        let fixture = RetiringRouter::start_with_protocol(&name, protocol).await;
        let retired_at = fixture.retire_leaving().await;
        tokio::time::sleep_until(retired_at + PAST_ACCEPT_WINDOW).await;
        let RetiringRouter {
            leaving,
            staying,
            backend,
            mut reg_client,
            live,
            ..
        } = fixture;
        live.finish(&backend).await;

        let live = HeldStream::open(&staying, RETIRE_MODEL, &format!("req-{name}-stop")).await;
        let shutdown = tokio::spawn(async move {
            reg_client.shutdown().await;
        });
        tokio::time::sleep(PAST_ACCEPT_WINDOW).await;
        assert!(
            !shutdown.is_finished(),
            "{protocol:?}: Pylon's shutdown should wait for the stream"
        );
        live.finish(&backend).await;
        tokio::time::timeout(ROUTING_TIMEOUT, shutdown)
            .await
            .expect("Pylon should shut down once the stream finishes")
            .expect("shutdown task should not panic");
        leaving.shutdown().await;
        staying.shutdown().await;
    }
}

/// Chat backend that, once `hold` is set, reports each request on `entered`
/// and answers only after `release`. Health probes answer at once.
struct HeldBackend {
    addr: SocketAddr,
    hold: Arc<AtomicBool>,
    entered: tokio::sync::mpsc::UnboundedReceiver<()>,
    release: Arc<tokio::sync::Notify>,
}

async fn start_held_backend(model: &str) -> HeldBackend {
    let hold = Arc::new(AtomicBool::new(false));
    let (entered_tx, entered) = tokio::sync::mpsc::unbounded_channel();
    let release = Arc::new(tokio::sync::Notify::new());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let model = model.to_string();
    let handler_hold = hold.clone();
    let handler_release = release.clone();
    let app = Router::new()
        .route(
            "/v1/chat/completions",
            post(
                move |axum::Json(req): axum::Json<crate::common::ChatRequest>| {
                    let held = handler_hold.load(Ordering::SeqCst);
                    let entered_tx = entered_tx.clone();
                    let release = handler_release.clone();
                    let model = model.clone();
                    async move {
                        if held {
                            let _ = entered_tx.send(());
                            release.notified().await;
                        }
                        crate::common::dummy_chat(
                            State(crate::common::DummyState { model }),
                            axum::Json(req),
                        )
                        .await
                    }
                },
            ),
        )
        .route("/health", get(|| async { "ok" }));
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    HeldBackend {
        addr,
        hold,
        entered,
        release,
    }
}

/// Regression: Pylon stopped accepting tunnel streams before it closed its
/// registration, so requests the router sent in that gap failed with 502.
#[tokio::test]
async fn reverse_backend_shutdown_under_load_fails_no_requests() {
    let mut tmp_file = tempfile::NamedTempFile::new().expect("failed to create temp file");
    write!(tmp_file, r#"{{"default": "round-robin", "models": {{}}}}"#)
        .expect("failed to write config");
    let config_path = tmp_file.path().to_str().unwrap().to_string();
    let stargate =
        Arc::new(ReverseStargate::start_with_lb("test-sg-rt-drain-load", Some(config_path)).await);
    let backend_addr_a = start_dummy_backend("rt-drain-load-model").await;
    let backend_addr_b = start_dummy_backend("rt-drain-load-model").await;
    let mut reg_a =
        stargate.register_backend("rt-drain-load-a", backend_addr_a, "rt-drain-load-model");
    let mut reg_b =
        stargate.register_backend("rt-drain-load-b", backend_addr_b, "rt-drain-load-model");
    let seen = wait_for_inference_server_ids(
        stargate.http_addr,
        "rt-drain-load-model",
        "req-rt-drain-load-wait",
        2,
        Duration::from_secs(20),
        Duration::from_millis(200),
    )
    .await;
    assert_eq!(
        seen.len(),
        2,
        "expected both instances to register, saw: {seen:?}"
    );

    let stop = Arc::new(AtomicBool::new(false));
    let workers: Vec<_> = (0..16)
        .map(|worker| {
            let stargate = stargate.clone();
            let stop = stop.clone();
            tokio::spawn(async move {
                let mut failures = Vec::new();
                let mut sent = 0;
                while !stop.load(Ordering::Relaxed) {
                    let request_id = format!("req-rt-drain-load-{worker}-{sent}");
                    sent += 1;
                    let resp = stargate
                        .post_streaming_chat("rt-drain-load-model", &request_id)
                        .await;
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    let completed = parse_sse_events(&body).is_ok_and(|events| {
                        events
                            .last()
                            .is_some_and(|event| event.data.trim() == "[DONE]")
                    });
                    if status != StatusCode::OK || !completed {
                        failures.push((request_id, status, body));
                    }
                }
                (sent, failures)
            })
        })
        .collect();

    tokio::time::sleep(Duration::from_millis(300)).await;
    reg_b.shutdown().await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    stop.store(true, Ordering::Relaxed);

    let mut sent = 0;
    let mut failures = Vec::new();
    for worker in workers {
        let (worker_sent, worker_failures) = worker.await.unwrap();
        sent += worker_sent;
        failures.extend(worker_failures);
    }
    assert!(
        failures.is_empty(),
        "{} of {sent} requests failed while one backend shut down: {:?}",
        failures.len(),
        &failures[..failures.len().min(5)]
    );
    reg_a.stop();
    Arc::into_inner(stargate).unwrap().shutdown().await;
}

/// Regression: Pylon aborted in-flight requests 5 s into shutdown. Shutdown now
/// waits for them until the configured drain timeout, counted from its start.
#[tokio::test]
async fn reverse_backend_shutdown_drains_in_flight_request_until_drain_timeout() {
    struct Case {
        name: &'static str,
        drain_timeout: Duration,
        release_after: Duration,
        waits_for_request: bool,
    }
    let cases = [
        // Longer than the 5 s task shutdown timeout that used to cut the request.
        Case {
            name: "default drain timeout",
            drain_timeout: pylon_lib::DEFAULT_SHUTDOWN_DRAIN_TIMEOUT,
            release_after: Duration::from_secs(6),
            waits_for_request: true,
        },
        Case {
            name: "drain timeout shorter than the request",
            drain_timeout: Duration::from_secs(1),
            release_after: Duration::from_secs(3),
            waits_for_request: false,
        },
    ];

    for case in cases {
        let name = case.name;
        let stargate = Arc::new(ReverseStargate::start("test-sg-rt-drain-inflight").await);
        let mut backend = start_held_backend("rt-drain-inflight-model").await;
        let mut reg = stargate.register_backend_with_drain_timeout(
            "rt-drain-inflight-inst",
            backend.addr,
            "rt-drain-inflight-model",
            case.drain_timeout,
        );
        stargate.wait_for_routing("rt-drain-inflight-model").await;
        backend.hold.store(true, Ordering::SeqCst);

        let request = tokio::spawn({
            let stargate = stargate.clone();
            async move {
                let resp = stargate
                    .post_streaming_chat("rt-drain-inflight-model", "req-rt-drain-inflight")
                    .await;
                (resp.status(), resp.text().await)
            }
        });
        tokio::time::timeout(Duration::from_secs(10), backend.entered.recv())
            .await
            .expect("backend should receive the request within 10s")
            .expect("backend should receive the request");
        let shutdown = tokio::spawn(async move {
            let started = tokio::time::Instant::now();
            let summary = reg.shutdown().await;
            (started.elapsed(), summary)
        });
        tokio::time::sleep(case.release_after).await;
        backend.release.notify_one();

        let (status, body) = request.await.unwrap();
        let (shutdown_took, summary) = shutdown.await.unwrap();
        let summary = summary.expect("a reverse tunnel shutdown returns a drain summary");
        assert_eq!(summary.in_flight_at_start, 1, "{name}: {summary:?}");
        assert_eq!(summary.accepted, 0, "{name}: {summary:?}");
        assert_eq!(summary.drain_timeout, case.drain_timeout, "{name}");
        if case.waits_for_request {
            assert!(
                shutdown_took >= case.release_after,
                "{name}: shutdown took {shutdown_took:?}"
            );
            assert_eq!(status, StatusCode::OK, "{name}");
            let body = body.expect("in-flight response body should complete");
            assert_sse_done(
                &parse_sse_events(&body).expect("in-flight response should be valid SSE"),
            );
            assert_eq!(summary.outcome(), "completed", "{name}: {summary:?}");
            assert_eq!(
                (summary.completed, summary.cut_off),
                (1, 0),
                "{name}: {summary:?}"
            );
        } else {
            // The process exit that follows shutdown cuts the request; this
            // harness keeps running, so only the shutdown time is checked.
            assert!(
                shutdown_took < case.drain_timeout + Duration::from_secs(1),
                "{name}: shutdown took {shutdown_took:?}"
            );
            assert_eq!(summary.outcome(), "timed_out", "{name}: {summary:?}");
            assert_eq!(
                (summary.completed, summary.cut_off),
                (0, 1),
                "{name}: {summary:?}"
            );
        }
        Arc::into_inner(stargate).unwrap().shutdown().await;
    }
}

/// Chat backend whose `/health` answers until `stall` is set. Then the next
/// probe fails, so Stargate probes inline on its next update, and every later
/// probe hangs and reports itself on `hung`.
struct StallingHealthBackend {
    addr: SocketAddr,
    answered: Arc<AtomicU64>,
    stall: Arc<AtomicBool>,
    hung: tokio::sync::mpsc::UnboundedReceiver<()>,
}

async fn start_stalling_health_backend(model: &str) -> StallingHealthBackend {
    let answered = Arc::new(AtomicU64::new(0));
    let stall = Arc::new(AtomicBool::new(false));
    let (hung_tx, hung) = tokio::sync::mpsc::unbounded_channel();
    let health = {
        let answered = answered.clone();
        let stall = stall.clone();
        let failed = Arc::new(AtomicBool::new(false));
        move || {
            let answered = answered.clone();
            let stalled = stall.load(Ordering::SeqCst);
            let failed = failed.clone();
            let hung_tx = hung_tx.clone();
            async move {
                if !stalled {
                    answered.fetch_add(1, Ordering::SeqCst);
                    return StatusCode::OK;
                }
                if !failed.swap(true, Ordering::SeqCst) {
                    return StatusCode::SERVICE_UNAVAILABLE;
                }
                let _ = hung_tx.send(());
                std::future::pending().await
            }
        }
    };
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Router::new()
        .route("/v1/chat/completions", post(crate::common::dummy_chat))
        .route("/health", get(health))
        .with_state(crate::common::DummyState {
            model: model.to_string(),
        });
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    StallingHealthBackend {
        addr,
        answered,
        stall,
        hung,
    }
}

/// Issue 3513: a Pylon drains while Stargate's inline `/health` probe of it
/// hangs. Stargate read the registration stream only after the probe, up to
/// 30 s later, so it kept routing to the Pylon and requests it sent after
/// Pylon's 2 s accept window failed.
#[tokio::test]
async fn reverse_backend_drain_during_hung_health_probe_fails_no_requests() {
    const MODEL: &str = "rt-hung-health-model";
    const INSTANCE_B: &str = "rt-hung-health-b";
    const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
    let mut tmp_file = tempfile::NamedTempFile::new().expect("failed to create temp file");
    write!(tmp_file, r#"{{"default": "round-robin", "models": {{}}}}"#)
        .expect("failed to write config");
    let config_path = tmp_file.path().to_str().unwrap().to_string();
    let stargate =
        Arc::new(ReverseStargate::start_with_lb("test-sg-rt-hung-health", Some(config_path)).await);
    let backend_addr_a = start_dummy_backend(MODEL).await;
    let mut backend_b = start_stalling_health_backend(MODEL).await;
    let mut reg_a = stargate.register_backend("rt-hung-health-a", backend_addr_a, MODEL);
    // Above the 2 s accept window, so only the drain is shortened.
    let mut reg_b = stargate.register_backend_with_drain_timeout(
        INSTANCE_B,
        backend_b.addr,
        MODEL,
        Duration::from_secs(3),
    );
    let seen = wait_for_inference_server_ids(
        stargate.http_addr,
        MODEL,
        "req-rt-hung-health-wait",
        2,
        Duration::from_secs(20),
        Duration::from_millis(200),
    )
    .await;
    assert_eq!(
        seen.len(),
        2,
        "expected both instances to register, saw: {seen:?}"
    );

    // B's tunnel is connected, so the background check, which runs every
    // second, soon has a ready RTT for B. From then on B's updates do not
    // probe inline, so that check is the one that sees the failure. Probe
    // counts cannot tell the two callers apart, so wait it out: at least
    // 3 s and two more answers.
    let answered = backend_b.answered.load(Ordering::SeqCst);
    tokio::time::sleep(Duration::from_secs(3)).await;
    tokio::time::timeout(Duration::from_secs(10), async {
        while backend_b.answered.load(Ordering::SeqCst) < answered + 2 {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("Stargate should keep checking B's /health");
    backend_b.stall.store(true, Ordering::SeqCst);
    // B's next update probes inline, and the background check probes again.
    for _ in 0..2 {
        tokio::time::timeout(Duration::from_secs(10), backend_b.hung.recv())
            .await
            .expect("B's /health probes should hang")
            .expect("backend should be running");
    }

    let stop = Arc::new(AtomicBool::new(false));
    let served_by_b = Arc::new(AtomicU64::new(0));
    let workers: Vec<_> = (0..16)
        .map(|worker| {
            let stargate = stargate.clone();
            let stop = stop.clone();
            let served_by_b = served_by_b.clone();
            tokio::spawn(async move {
                let mut results = Vec::new();
                let mut sent = 0;
                while !stop.load(Ordering::Relaxed) {
                    let request_id = format!("req-rt-hung-health-{worker}-{sent}");
                    sent += 1;
                    let started = tokio::time::Instant::now();
                    let response = tokio::time::timeout(REQUEST_TIMEOUT, async {
                        let resp = stargate.post_streaming_chat(MODEL, &request_id).await;
                        let status = resp.status();
                        let instance = resp
                            .headers()
                            .get("x-inference-server-id")
                            .and_then(|value| value.to_str().ok())
                            .map(str::to_owned);
                        (status, instance, resp.text().await.unwrap_or_default())
                    })
                    .await;
                    if let Ok((status, instance, _)) = &response
                        && *status == StatusCode::OK
                        && instance.as_deref() == Some(INSTANCE_B)
                    {
                        served_by_b.fetch_add(1, Ordering::SeqCst);
                    }
                    results.push((request_id, started, response));
                }
                results
            })
        })
        .collect();

    // Drain B only once it has served a request while its probe hangs.
    tokio::time::timeout(Duration::from_secs(10), async {
        while served_by_b.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("B should stay routed while its probe hangs");
    let shutdown_started = tokio::time::Instant::now();
    let shutdown = tokio::spawn(async move { reg_b.shutdown().await });
    // Past Pylon's accept window, and far short of the 30 s probe timeout.
    tokio::time::sleep(Duration::from_secs(5)).await;
    stop.store(true, Ordering::Relaxed);

    let mut sent = 0;
    let mut failures = Vec::new();
    let mut served_by_b_late = Vec::new();
    for worker in workers {
        for (request_id, started, response) in worker.await.unwrap() {
            sent += 1;
            let Ok((status, instance, body)) = response else {
                failures.push(format!(
                    "{request_id}: no response within {REQUEST_TIMEOUT:?}"
                ));
                continue;
            };
            let completed = parse_sse_events(&body).is_ok_and(|events| {
                events
                    .last()
                    .is_some_and(|event| event.data.trim() == "[DONE]")
            });
            if status != StatusCode::OK || !completed {
                failures.push(format!("{request_id}: {status} {body}"));
            }
            if instance.as_deref() == Some(INSTANCE_B)
                && started >= shutdown_started + Duration::from_secs(1)
            {
                served_by_b_late.push(request_id);
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {sent} requests failed while B drained: {:?}",
        failures.len(),
        &failures[..failures.len().min(5)]
    );
    assert!(
        served_by_b_late.is_empty(),
        "B should leave routing within 1 s of closing its registration, but served {:?}",
        &served_by_b_late[..served_by_b_late.len().min(5)]
    );

    tokio::time::timeout(Duration::from_secs(10), shutdown)
        .await
        .expect("B should finish draining")
        .unwrap();
    reg_a.stop();
    Arc::into_inner(stargate).unwrap().shutdown().await;
}
