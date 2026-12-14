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

//! Registration stream handling while an update is still being applied.

use std::sync::Arc;
use std::task::Poll;
use std::time::{Duration, Instant};

use axum::Router;
use axum::routing::get;
use futures::Stream;
use stargate_proto::pb::{
    InferenceServerAck, InferenceServerModelRegistration, InferenceServerRegistration,
    InferenceServerStatus, ModelStats,
};
use stargate_runtime::OwnedTask;
use tokio::net::TcpListener;
use tokio::sync::{Notify, mpsc, watch};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tonic::Status;

use super::health::HealthCheckHandle;
use super::{
    ReceivedRegistrationUpdate, RegistrationConnectionConfig, RegistrationError,
    RegistrationSession, ReverseTunnelRegistrationConfig, Step, UpdateStream,
    process_registration_stream,
};
use crate::auth::{AuthResult, OpenAuthenticator};
use crate::routing_state::{RegistrationIdentity, RoutingTargetKey, StargateState};
use crate::tunnel::{EnsureConnectedResult, QuicHttpProxy, QuicTunnelConfig};

use InferenceServerStatus::{Active, Inactive};

/// What "at once" means here. The waits these tests interrupt last 10 s or
/// more: a hung `/health` probe 30 s, the default reverse tunnel wait 10 s,
/// and a blocked acknowledgement until shutdown.
const PROMPT: Duration = Duration::from_secs(1);
const SETUP_TIMEOUT: Duration = Duration::from_secs(5);
const REVERSE_TARGET: &str = "stargate-0.stargate-headless.stargate.svc.cluster.local:50072";
const REVERSE_DIAL_ADDR: &str = "stargate-quic-lb.stargate.svc.cluster.local:50072";

type UpdateResult = Result<InferenceServerRegistration, Status>;
type AckResult = Result<InferenceServerAck, Status>;

fn connection(reverse_connect_timeout: Option<Duration>) -> RegistrationConnectionConfig {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let quic_proxy = QuicHttpProxy::new(
        QuicTunnelConfig {
            connect_timeout: Duration::from_secs(2),
            // Sized for queued inference as in production, so the 30 s probe
            // deadline is what bounds a hung `/health`.
            request_timeout: Duration::from_secs(60),
            direct_quic_connections: 1,
            tls_cert_pem: None,
            server_tls_identity: stargate_tls::ServerTlsIdentity::SelfSigned,
            server_identity_reloader: None,
            tls_reload_interval: stargate_tls::DEFAULT_TLS_RELOAD_INTERVAL,
            quic_insecure: true,
            tunnel_protocol: Default::default(),
            reverse_tunnel_liveness: Default::default(),
        },
        Arc::new(OpenAuthenticator),
    )
    .expect("quic proxy should initialize");
    RegistrationConnectionConfig {
        quic_proxy: Arc::new(quic_proxy),
        reverse_tunnel: reverse_connect_timeout.map(|connect_timeout| {
            ReverseTunnelRegistrationConfig {
                target: REVERSE_TARGET.to_owned(),
                pylon_dial_addr: REVERSE_DIAL_ADDR.to_owned(),
                connect_timeout,
            }
        }),
    }
}

fn direct_identity(id: &str, url: &str) -> RegistrationIdentity {
    RegistrationIdentity {
        inference_server_id: id.to_owned(),
        cluster_id: id.to_owned(),
        inference_server_url: url.to_owned(),
        routing_key: None,
        reverse_tunnel: false,
    }
}

fn reverse_identity(id: &str) -> RegistrationIdentity {
    RegistrationIdentity {
        inference_server_url: "http://127.0.0.1:8000".to_owned(),
        reverse_tunnel: true,
        ..direct_identity(id, "")
    }
}

/// A full registration snapshot; each model reports `queue_size` queued requests.
fn registration(
    identity: &RegistrationIdentity,
    models: &[(&str, InferenceServerStatus, u64)],
) -> InferenceServerRegistration {
    InferenceServerRegistration {
        inference_server_id: identity.inference_server_id.clone(),
        cluster_id: identity.cluster_id.clone(),
        inference_server_url: identity.inference_server_url.clone(),
        reverse_tunnel: identity.reverse_tunnel,
        models: models
            .iter()
            .map(|&(model_id, status, queue_size)| {
                (
                    model_id.to_owned(),
                    InferenceServerModelRegistration {
                        stats: Some(ModelStats {
                            queue_size,
                            ..Default::default()
                        }),
                        status: status as i32,
                    },
                )
            })
            .collect(),
    }
}

fn target(model_id: &str) -> RoutingTargetKey {
    RoutingTargetKey::new(None, model_id)
}

/// Admits `update` and routes it, as an earlier, fully applied update would have.
async fn start_routed_session(
    state: &Arc<StargateState>,
    update: &InferenceServerRegistration,
    connection: RegistrationConnectionConfig,
) -> RegistrationSession {
    let session = RegistrationSession::start(update, state.clone(), connection, None)
        .expect("registration session should start");
    state
        .apply_registration_update(
            &session.registration,
            update,
            true,
            Some(Duration::from_millis(5)),
        )
        .await;
    for model_id in update.models.keys() {
        assert_eq!(
            state.candidates_for_target(&target(model_id)).await.len(),
            1,
            "{model_id} should be routed before the test starts"
        );
    }
    session
}

async fn routed_within(state: &StargateState, target: &RoutingTargetKey, within: Duration) -> bool {
    tokio::time::timeout(within, async {
        while state.candidates_for_target(target).await.is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .is_ok()
}

async fn removed_within(
    state: &StargateState,
    target: &RoutingTargetKey,
    within: Duration,
) -> bool {
    tokio::time::timeout(within, async {
        while !state.candidates_for_target(target).await.is_empty() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .is_ok()
}

async fn assert_identity_released(state: &StargateState, identity: &RegistrationIdentity) {
    let replacement = state
        .begin_registration(identity)
        .expect("the ended session should release the registration identity");
    state.end_registration(replacement).await;
}

/// A model server behind a Pylon direct QUIC tunnel. Its `/health` answers
/// only once the test opens it, so a probe can be held in flight.
struct GatedHealthServer {
    url: String,
    open: watch::Sender<bool>,
    probes: mpsc::UnboundedReceiver<()>,
    _tunnel: pylon_lib::QuicHttpTunnelHandle,
}

impl GatedHealthServer {
    async fn start() -> Self {
        let (open, open_rx) = watch::channel(false);
        let (probe_tx, probes) = mpsc::unbounded_channel();
        let app = Router::new().route(
            "/health",
            get(move || {
                let mut open_rx = open_rx.clone();
                let probe_tx = probe_tx.clone();
                async move {
                    let _ = probe_tx.send(());
                    // Also answers once the test drops the server.
                    let _ = open_rx.wait_for(|open| *open).await;
                    "ok"
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("model server should bind");
        let backend_url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let tunnel = pylon_lib::start_quic_http_tunnel(pylon_lib::QuicHttpTunnelConfig::new(
            "127.0.0.1:0".parse().unwrap(),
            backend_url,
        ))
        .await
        .expect("pylon direct tunnel should start");
        Self {
            url: format!("quic://{}", tunnel.listen_addr()),
            open,
            probes,
            _tunnel: tunnel,
        }
    }

    async fn wait_for_health_probe(&mut self) {
        tokio::time::timeout(SETUP_TIMEOUT, self.probes.recv())
            .await
            .expect("Stargate should probe /health")
            .expect("model server should be running");
    }

    fn open_health(&self) {
        self.open.send_replace(true);
    }
}

/// Serves `updates` as a registration stream. Each time the session asks for
/// an update, `read` is set to how many it has read so far, so the test knows
/// the session has received those.
fn counted_updates(
    mut updates: mpsc::UnboundedReceiver<UpdateResult>,
    read: watch::Sender<usize>,
) -> impl Stream<Item = UpdateResult> + Unpin {
    let mut count = 0;
    futures::stream::poll_fn(move |cx| {
        read.send_if_modified(|read| {
            let changed = *read != count;
            *read = count;
            changed
        });
        let next = updates.poll_recv(cx);
        if matches!(next, Poll::Ready(Some(_))) {
            count += 1;
        }
        next
    })
}

/// Drives a registration stream that the test writes to and whose
/// acknowledgements it reads.
struct RegistrationStream {
    updates: Option<mpsc::UnboundedSender<UpdateResult>>,
    updates_read: watch::Receiver<usize>,
    acks: flume::Receiver<AckResult>,
    processor: JoinHandle<()>,
    stop: CancellationToken,
}

impl RegistrationStream {
    /// Runs an admitted session, starting with its first update.
    fn run(
        session: RegistrationSession,
        first: InferenceServerRegistration,
        idle_timeout: Option<Duration>,
    ) -> Self {
        let (updates, updates_rx) = mpsc::unbounded_channel();
        let (read_tx, updates_read) = watch::channel(0);
        let (acks_tx, acks) = flume::bounded(16);
        let stop = CancellationToken::new();
        let processor = tokio::spawn({
            let stop = stop.clone();
            async move {
                let mut stream = counted_updates(updates_rx, read_tx);
                let first = ReceivedRegistrationUpdate {
                    update: first,
                    received_at: Instant::now(),
                };
                session
                    .run(first, &mut stream, &acks_tx, idle_timeout, &stop)
                    .await;
            }
        });
        Self {
            updates: Some(updates),
            updates_read,
            acks,
            processor,
            stop,
        }
    }

    /// Opens a registration stream whose first update admits the server.
    fn open(
        state: Arc<StargateState>,
        connection: RegistrationConnectionConfig,
        first: InferenceServerRegistration,
        ack_capacity: usize,
    ) -> Self {
        let (updates, updates_rx) = mpsc::unbounded_channel();
        updates
            .send(Ok(first))
            .expect("stream receiver should be open");
        let (read_tx, updates_read) = watch::channel(0);
        let (acks_tx, acks) = flume::bounded(ack_capacity);
        let stop = CancellationToken::new();
        let processor = tokio::spawn(process_registration_stream(
            counted_updates(updates_rx, read_tx),
            state,
            connection,
            acks_tx,
            AuthResult { routing_key: None },
            None,
            stop.clone(),
        ));
        Self {
            updates: Some(updates),
            updates_read,
            acks,
            processor,
            stop,
        }
    }

    /// Waits until the session has read `count` updates from the stream and
    /// asked for the next one.
    async fn wait_until_read(&mut self, count: usize) {
        tokio::time::timeout(
            SETUP_TIMEOUT,
            self.updates_read.wait_for(|&read| read >= count),
        )
        .await
        .unwrap_or_else(|_| panic!("the session should read {count} updates"))
        .expect("the session should keep reading the stream");
    }

    fn send(&self, update: InferenceServerRegistration) {
        self.push(Ok(update));
    }

    fn fail(&self, status: Status) {
        self.push(Err(status));
    }

    fn push(&self, item: UpdateResult) {
        // A processor that already ended has dropped the receiver; the test
        // asserts on routing and responses instead.
        let _ = self
            .updates
            .as_ref()
            .expect("stream should still be open")
            .send(item);
    }

    /// Ends the stream the way a Pylon that closes its registration does.
    fn end(&mut self) {
        self.updates = None;
    }

    async fn next_response(&self, within: Duration) -> AckResult {
        tokio::time::timeout(within, self.acks.recv_async())
            .await
            .unwrap_or_else(|_| panic!("no registration response within {within:?}"))
            .expect("registration responses should stay open")
    }

    async fn finished_within(&mut self, within: Duration) -> bool {
        tokio::time::timeout(within, &mut self.processor)
            .await
            .is_ok()
    }
}

impl Drop for RegistrationStream {
    fn drop(&mut self) {
        self.stop.cancel();
        self.processor.abort();
    }
}

/// Issue 3513: a Pylon that closes its registration while Stargate waits on a
/// hung `/health` probe leaves routing at once, not when the probe gives up.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stream_end_during_hung_health_probe_removes_routes_at_once() {
    let mut server = GatedHealthServer::start().await;
    let state = Arc::new(StargateState::default());
    let identity = direct_identity("hung-probe", &server.url);
    let update = registration(&identity, &[("model-hung-probe", Active, 0)]);
    let session = start_routed_session(&state, &update, connection(None)).await;

    let mut stream = RegistrationStream::run(session, update, None);
    server.wait_for_health_probe().await;
    stream.end();

    assert!(
        removed_within(&state, &target("model-hung-probe"), PROMPT).await,
        "routes should go when the stream ends, not when the probe gives up"
    );
    assert!(stream.finished_within(PROMPT).await);
    assert_identity_released(&state, &identity).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stream_error_during_reverse_tunnel_wait_removes_routes_at_once() {
    let state = Arc::new(StargateState::default());
    let identity = reverse_identity("reverse-wait");
    let update = registration(&identity, &[("model-reverse-wait", Active, 0)]);
    let mut session =
        start_routed_session(&state, &update, connection(Some(Duration::from_secs(30)))).await;
    // The first update advertised the reverse endpoint, and the tunnel the
    // route used has since dropped.
    assert!(matches!(
        session.tunnel.ensure_connected().await,
        EnsureConnectedResult::ReverseDisconnected
    ));

    let mut stream = RegistrationStream::run(session, update, None);
    // The update now waits up to 30 s for Pylon to dial the tunnel again.
    tokio::time::sleep(Duration::from_millis(50)).await;
    stream.fail(Status::unavailable("pylon stopped"));

    assert!(
        removed_within(&state, &target("model-reverse-wait"), PROMPT).await,
        "routes should go when the stream fails, not when the tunnel wait ends"
    );
    assert!(stream.finished_within(PROMPT).await);
    assert_identity_released(&state, &identity).await;
}

/// A pending update skips `next_event`, so a reverse instance whose tunnel
/// closed must leave routing before that update's wait for a reconnect.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pending_update_after_tunnel_loss_removes_routes_before_reconnect_wait() {
    let state = Arc::new(StargateState::default());
    let identity = reverse_identity("reverse-lost");
    let update = registration(&identity, &[("model-reverse-lost", Active, 0)]);
    let mut session =
        start_routed_session(&state, &update, connection(Some(Duration::from_secs(30)))).await;
    // The routes depended on a tunnel that has since closed.
    session.reverse_routed = true;
    assert!(matches!(
        session.tunnel.ensure_connected().await,
        EnsureConnectedResult::ReverseDisconnected
    ));

    let _stream = RegistrationStream::run(session, update, None);
    assert!(
        removed_within(&state, &target("model-reverse-lost"), PROMPT).await,
        "routes should go before the update waits up to 30 s for the tunnel"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn updates_during_slow_health_probe_apply_latest_with_its_receipt_time() {
    let mut server = GatedHealthServer::start().await;
    let state = Arc::new(StargateState::default());
    let identity = direct_identity("slow-probe", &server.url);
    let model = "model-slow-probe";
    let first = registration(&identity, &[(model, Active, 1)]);
    let session = RegistrationSession::start(&first, state.clone(), connection(None), None)
        .expect("registration session should start");

    let mut stream = RegistrationStream::run(session, first, None);
    server.wait_for_health_probe().await;
    stream.send(registration(&identity, &[(model, Active, 2)]));
    stream.wait_until_read(1).await;
    let latest_sent_at = Instant::now();
    stream.send(registration(&identity, &[(model, Active, 3)]));
    // Both updates are read while the probe still waits.
    stream.wait_until_read(2).await;
    let probe_answered_at = Instant::now();
    server.open_health();

    for update in ["first", "latest"] {
        stream
            .next_response(SETUP_TIMEOUT)
            .await
            .unwrap_or_else(|status| panic!("{update} update should be acknowledged: {status}"));
    }
    let routed = state.candidates_for_target(&target(model)).await;
    assert_eq!(routed.len(), 1);
    assert_eq!(
        routed[0].stats.queue_size, 3,
        "the latest snapshot should replace the one it superseded"
    );
    // Reservations settle against when the applied update arrived.
    assert!(
        routed[0].update_received_at >= latest_sent_at
            && routed[0].update_received_at < probe_answered_at,
        "the latest update should keep the time it was received"
    );

    stream.end();
    assert!(stream.finished_within(PROMPT).await);
    assert!(
        matches!(
            stream.acks.try_recv(),
            Err(flume::TryRecvError::Disconnected)
        ),
        "the superseded update should not be applied or acknowledged"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn identity_change_during_hung_health_probe_rejects_at_once() {
    let mut server = GatedHealthServer::start().await;
    let state = Arc::new(StargateState::default());
    let identity = direct_identity("identity-change", &server.url);
    let update = registration(&identity, &[("model-identity-change", Active, 0)]);
    let session = start_routed_session(&state, &update, connection(None)).await;

    let mut stream = RegistrationStream::run(session, update.clone(), None);
    server.wait_for_health_probe().await;
    stream.send(InferenceServerRegistration {
        cluster_id: "another-cluster".to_owned(),
        ..update
    });

    let status = stream
        .next_response(PROMPT)
        .await
        .expect_err("an identity change should end the registration");
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    assert_eq!(status.message(), "cluster_id changed");
    assert!(removed_within(&state, &target("model-identity-change"), PROMPT).await);
    assert!(stream.finished_within(PROMPT).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn idle_timeout_counts_from_last_received_update() {
    // Ten heartbeat intervals, so a test or session task that a busy runner
    // stalls does not end the registration between two heartbeats.
    let idle_timeout = Duration::from_secs(1);
    let heartbeat_interval = Duration::from_millis(100);
    let mut server = GatedHealthServer::start().await;
    let state = Arc::new(StargateState::default());
    let identity = direct_identity("idle-during-probe", &server.url);
    let update = registration(&identity, &[("model-idle-during-probe", Active, 0)]);
    let mut session = start_routed_session(&state, &update, connection(None)).await;
    // Connect before the first update arrives, so a slow QUIC and TLS
    // handshake does not count against the idle timeout.
    assert!(matches!(
        session.tunnel.ensure_connected().await,
        EnsureConnectedResult::Connected
    ));

    let mut stream = RegistrationStream::run(session, update.clone(), Some(idle_timeout));
    server.wait_for_health_probe().await;
    // Heartbeats keep the registration while its probe hangs, for longer than
    // the idle timeout. The first goes out as soon as the probe arrives.
    for _ in 0..15 {
        stream.send(update.clone());
        tokio::time::sleep(heartbeat_interval).await;
    }
    assert_eq!(
        state
            .candidates_for_target(&target("model-idle-during-probe"))
            .await
            .len(),
        1,
        "updates inside the idle timeout should keep the registration"
    );

    // Silence longer than the idle timeout ends it although the probe still
    // hangs. It counts from the last heartbeat the session read.
    stream.wait_until_read(15).await;
    assert!(
        removed_within(
            &state,
            &target("model-idle-during-probe"),
            idle_timeout + PROMPT
        )
        .await,
        "the idle timeout should count from the last received update"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stream_end_while_ack_send_is_blocked_removes_routes_at_once() {
    let server = GatedHealthServer::start().await;
    server.open_health();
    let state = Arc::new(StargateState::default());
    let identity = direct_identity("blocked-ack", &server.url);
    let update = registration(&identity, &[("model-blocked-ack", Active, 0)]);
    // Nothing reads the acknowledgements, so sending one waits.
    let mut stream = RegistrationStream::open(state.clone(), connection(None), update, 0);
    assert!(routed_within(&state, &target("model-blocked-ack"), SETUP_TIMEOUT).await);

    stream.end();

    assert!(
        removed_within(&state, &target("model-blocked-ack"), PROMPT).await,
        "routes should go when the stream ends, not when the acknowledgement is read"
    );
    assert!(stream.finished_within(PROMPT).await);
    assert_identity_released(&state, &identity).await;
}

/// Pylon learns where to dial the reverse tunnel from the first
/// acknowledgement, so it must not wait for that tunnel.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn first_reverse_update_acks_before_waiting_for_tunnel() {
    let state = Arc::new(StargateState::default());
    let identity = reverse_identity("first-reverse-ack");
    let update = registration(&identity, &[("model-first-reverse-ack", Active, 0)]);

    let stream = RegistrationStream::open(
        state,
        connection(Some(Duration::from_secs(30))),
        update.clone(),
        16,
    );
    // A heartbeat is already queued behind the first update.
    stream.send(update);

    let ack = stream
        .next_response(PROMPT)
        .await
        .expect("the first reverse update should be acknowledged");
    assert_eq!(ack.reverse_tunnel_target, REVERSE_TARGET);
    assert_eq!(ack.reverse_tunnel_pylon_dial_addr, REVERSE_DIAL_ADDR);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn update_without_active_model_acks_without_health_probe() {
    // `/health` never answers.
    let server = GatedHealthServer::start().await;
    let state = Arc::new(StargateState::default());
    let identity = direct_identity("inactive-only", &server.url);
    let update = registration(&identity, &[("model-inactive-only", Inactive, 0)]);

    let stream = RegistrationStream::open(state, connection(None), update, 16);

    stream
        .next_response(PROMPT)
        .await
        .expect("an update without an ACTIVE model should be acknowledged at once");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn close_removes_routes_before_health_check_stops() {
    let state = Arc::new(StargateState::default());
    let identity = direct_identity("slow-health-stop", "quic://127.0.0.1:9");
    let update = registration(&identity, &[("model-slow-health-stop", Active, 0)]);
    let mut session = start_routed_session(&state, &update, connection(None)).await;
    let release = Arc::new(Notify::new());
    session.health_check = HealthCheckHandle::with_task(
        session.connection.quic_proxy.clone(),
        session.registration.generation(),
        OwnedTask::spawn("slow-to-stop health check", {
            let release = release.clone();
            move |_stop| async move { release.notified().await }
        }),
    );

    let close = tokio::spawn(session.close(Err(RegistrationError::StreamClosed)));

    assert!(
        removed_within(&state, &target("model-slow-health-stop"), PROMPT / 2).await,
        "routes should not wait for the health check task to stop"
    );
    assert!(
        !close.is_finished(),
        "close should still be waiting for the health check task"
    );
    release.notify_one();
    close.await.expect("close should finish");
    assert_identity_released(&state, &identity).await;
}

/// A Pylon that stops reporting an ACTIVE model, for example while it drains,
/// leaves routing at once, not after an earlier update's hung `/health` probe.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn update_without_active_model_goes_ahead_of_hung_health_probe() {
    let mut server = GatedHealthServer::start().await;
    let state = Arc::new(StargateState::default());
    let identity = direct_identity("inactive-during-probe", &server.url);
    let model = "model-inactive-during-probe";
    let active = registration(&identity, &[(model, Active, 0)]);
    let session = start_routed_session(&state, &active, connection(None)).await;

    let stream = RegistrationStream::run(session, active, None);
    server.wait_for_health_probe().await;
    stream.send(registration(&identity, &[(model, Inactive, 0)]));

    assert!(
        removed_within(&state, &target(model), PROMPT).await,
        "an update without an ACTIVE model should not wait behind the probe"
    );
    stream
        .next_response(PROMPT)
        .await
        .expect("the update without an ACTIVE model should be acknowledged");
    server.open_health();
    assert!(
        !routed_within(&state, &target(model), PROMPT / 2).await,
        "the ACTIVE update it superseded should not be applied"
    );
}

/// An update that arrived while the tunnel connected, before the probe
/// started, does not wait behind the probe either.
#[tokio::test]
async fn pending_update_supersedes_work_before_it_starts() {
    let identity = direct_identity("pending-supersedes", "quic://127.0.0.1:9");
    let mut stream = futures::stream::pending::<UpdateResult>();
    let stop = CancellationToken::new();
    let mut updates = UpdateStream {
        stream: &mut stream,
        identity: identity.clone(),
        idle_timeout: None,
        idle_since: Instant::now(),
        stop: &stop,
        pending: Some(ReceivedRegistrationUpdate {
            update: registration(&identity, &[("model-pending-supersedes", Inactive, 0)]),
            received_at: Instant::now(),
        }),
    };

    let step = tokio::time::timeout(
        PROMPT,
        updates.during(std::future::pending::<()>(), |_| true),
    )
    .await
    .expect("a pending update that supersedes the work should cancel it at once")
    .expect("the stream is still open");

    assert!(matches!(step, Step::Superseded));
    assert!(
        updates.pending.is_some(),
        "the superseding update should be applied next"
    );
}
