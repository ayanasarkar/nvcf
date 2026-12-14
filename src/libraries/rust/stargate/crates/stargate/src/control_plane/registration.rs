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

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::{Stream, StreamExt};
use tokio_util::sync::CancellationToken;
use tonic::Status;
use tracing::{debug, info, warn};

use crate::auth::AuthResult;
use crate::routing_state::{
    RegistrationIdentity, RunningRegistration, StargateState, update_uses_connection_rtt,
};
use crate::tunnel::{EnsureConnectedResult, QuicHttpProxy, RegistrationTunnel};

use stargate_proto::REGISTRATION_HEARTBEAT_MS_METADATA;
use stargate_proto::pb::{InferenceServerAck, InferenceServerRegistration};

mod health;

use self::admission::{admit_initial_registration, validate_running_update};
use self::health::HealthCheckHandle;

mod admission;
#[cfg(test)]
mod session_tests;

#[derive(Clone)]
pub(crate) struct RegistrationConnectionConfig {
    pub(crate) quic_proxy: Arc<QuicHttpProxy>,
    pub(crate) reverse_tunnel: Option<ReverseTunnelRegistrationConfig>,
}

#[derive(Clone)]
pub(crate) struct ReverseTunnelRegistrationConfig {
    pub(crate) target: String,
    pub(crate) pylon_dial_addr: String,
    pub(crate) connect_timeout: Duration,
}

pub const DEFAULT_REGISTRATION_UPDATE_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
pub const DEFAULT_REGISTRATION_UPDATE_MAX_IDLE_TIMEOUT: Duration = Duration::from_secs(300);

struct RegistrationSession {
    state: Arc<StargateState>,
    connection: RegistrationConnectionConfig,
    registration: RunningRegistration,
    tunnel: RegistrationTunnel,
    health_check: HealthCheckHandle,
    /// The last applied update depended on the reverse tunnel being connected.
    reverse_routed: bool,
}

enum SessionEvent {
    Update(ReceivedRegistrationUpdate),
    ReverseTunnelLost,
    Stop,
}

enum ApplyUpdateOutcome {
    Ack(InferenceServerAck),
    Skip,
    Shutdown,
}

/// Why a registration session ended other than by router shutdown. Logged with
/// the backend identity so a worker loss is attributable from router logs alone.
#[derive(Debug, thiserror::Error)]
enum RegistrationError {
    #[error("registration stream idle for {0:?}")]
    IdleTimeout(Duration),
    #[error("registration stream closed")]
    StreamClosed,
    #[error("registration stream read failed: {0}")]
    StreamRead(Status),
    #[error("registration ack channel closed")]
    AckChannelClosed,
    #[error("registration update rejected: {0}")]
    UpdateRejected(Status),
}

impl RegistrationError {
    /// Stable label for log queries; the Display text is for humans.
    fn kind(&self) -> &'static str {
        match self {
            Self::IdleTimeout(_) => "idle_timeout",
            Self::StreamClosed => "stream_closed",
            Self::StreamRead(_) => "stream_read",
            Self::AckChannelClosed => "ack_channel_closed",
            Self::UpdateRejected(_) => "update_rejected",
        }
    }
}

pub(super) async fn process_registration_stream(
    mut stream: impl Stream<Item = Result<InferenceServerRegistration, Status>> + Unpin,
    state: Arc<StargateState>,
    connection: RegistrationConnectionConfig,
    responses: flume::Sender<Result<InferenceServerAck, Status>>,
    auth_result: AuthResult,
    idle_timeout: Option<Duration>,
    stop: CancellationToken,
) {
    let first_update =
        match next_registration_update(&mut stream, idle_timeout, Instant::now(), &stop).await {
            Ok(Some(received)) => received,
            Ok(None) => return,
            Err(error) => {
                warn!(
                    error = %error,
                    reason = error.kind(),
                    "register inference servers stream exited before admission"
                );
                return;
            }
        };
    let session = match RegistrationSession::start(
        &first_update.update,
        state,
        connection,
        auth_result.routing_key.as_deref(),
    ) {
        Ok(session) => session,
        Err(status) => {
            let _ = send_registration_response(&responses, &stop, Err(status)).await;
            return;
        }
    };

    session
        .run(first_update, &mut stream, &responses, idle_timeout, &stop)
        .await;
}

/// Reads the next update. With `idle_timeout`, the stream is idle once that
/// long has passed since `idle_since`.
async fn next_registration_update(
    stream: &mut (impl Stream<Item = Result<InferenceServerRegistration, Status>> + Unpin),
    idle_timeout: Option<Duration>,
    idle_since: Instant,
    stop: &CancellationToken,
) -> Result<Option<ReceivedRegistrationUpdate>, RegistrationError> {
    let next = if let Some(idle_timeout) = idle_timeout {
        let idle = match idle_since.checked_add(idle_timeout) {
            Some(deadline) => tokio::time::sleep_until(deadline.into()),
            None => tokio::time::sleep(idle_timeout),
        };
        // Once shutdown begins, cleanup must win over another ready stream update.
        tokio::select! {
            biased;
            _ = stop.cancelled() => return Ok(None),
            next = stream.next() => next,
            _ = idle => {
                return Err(RegistrationError::IdleTimeout(idle_timeout));
            }
        }
    } else {
        tokio::select! {
            biased;
            _ = stop.cancelled() => return Ok(None),
            next = stream.next() => next,
        }
    };

    let update = match next {
        None => return Err(RegistrationError::StreamClosed),
        Some(Err(status)) => return Err(RegistrationError::StreamRead(status)),
        Some(Ok(update)) => update,
    };
    // Stamp receipt before any connection or RTT await: routing reservations
    // compare it with their soft expiry to decide whether this update can
    // include their request.
    let received_at = Instant::now();
    debug!(
        inference_server_id = %update.inference_server_id,
        cluster_id = %update.cluster_id,
        model_ids = ?sorted_model_ids(&update),
        "received inference servers update"
    );
    Ok(Some(ReceivedRegistrationUpdate {
        update,
        received_at,
    }))
}

struct ReceivedRegistrationUpdate {
    update: InferenceServerRegistration,
    received_at: Instant,
}

/// The rest of a registration stream. It is read while updates are applied,
/// so the end of the stream is seen at once.
struct UpdateStream<'a, S> {
    stream: &'a mut S,
    identity: RegistrationIdentity,
    idle_timeout: Option<Duration>,
    /// When the last update arrived. The idle timeout counts from it.
    idle_since: Instant,
    stop: &'a CancellationToken,
    /// The latest update received while an earlier one was being applied.
    pending: Option<ReceivedRegistrationUpdate>,
}

/// How work that ran while the stream was read ended.
enum Step<T> {
    Done(T),
    /// A newer update replaced the one the work was for.
    Superseded,
    Stopped,
}

impl<S> UpdateStream<'_, S>
where
    S: Stream<Item = Result<InferenceServerRegistration, Status>> + Unpin,
{
    /// Reads the next update and rejects one that changes the admitted
    /// identity.
    async fn read(&mut self) -> Result<Option<ReceivedRegistrationUpdate>, RegistrationError> {
        let Some(received) =
            next_registration_update(self.stream, self.idle_timeout, self.idle_since, self.stop)
                .await?
        else {
            return Ok(None);
        };
        if let Some(status) = validate_running_update(&self.identity, &received.update) {
            return Err(RegistrationError::UpdateRejected(status));
        }
        self.idle_since = received.received_at;
        Ok(Some(received))
    }

    /// Runs `work` while reading the stream. Shutdown and the end of the
    /// stream cancel it. A newer update waits until `work` is done, unless
    /// `supersedes` accepts it: then it cancels `work` as well.
    async fn during<T>(
        &mut self,
        work: impl Future<Output = T>,
        supersedes: impl Fn(&InferenceServerRegistration) -> bool,
    ) -> Result<Step<T>, RegistrationError> {
        if self
            .pending
            .as_ref()
            .is_some_and(|pending| supersedes(&pending.update))
        {
            return Ok(Step::Superseded);
        }
        let stop = self.stop;
        tokio::pin!(work);
        loop {
            tokio::select! {
                biased;
                _ = stop.cancelled() => return Ok(Step::Stopped),
                done = &mut work => return Ok(Step::Done(done)),
                read = self.read() => {
                    let Some(received) = read? else {
                        return Ok(Step::Stopped);
                    };
                    let superseded = supersedes(&received.update);
                    if self.pending.replace(received).is_some() || superseded {
                        debug!(
                            inference_server_id = %self.identity.inference_server_id,
                            cluster_id = %self.identity.cluster_id,
                            "registration update superseded before it was applied"
                        );
                    }
                    if superseded {
                        return Ok(Step::Superseded);
                    }
                }
            }
        }
    }
}

fn log_deregistration(
    identity: &RegistrationIdentity,
    outcome: &Result<(), RegistrationError>,
    removed_model_ids: &BTreeSet<String>,
) {
    // Router shutdown is a normal state transition; any error means a worker was lost.
    match outcome {
        Ok(()) => info!(
            inference_server_id = %identity.inference_server_id,
            cluster_id = %identity.cluster_id,
            routing_key = ?identity.routing_key,
            reverse_tunnel = identity.reverse_tunnel,
            reason = "shutdown",
            removed_model_ids = ?removed_model_ids,
            "inference server deregistered; removed from routing"
        ),
        Err(error) => warn!(
            inference_server_id = %identity.inference_server_id,
            cluster_id = %identity.cluster_id,
            routing_key = ?identity.routing_key,
            reverse_tunnel = identity.reverse_tunnel,
            reason = error.kind(),
            error = %error,
            removed_model_ids = ?removed_model_ids,
            "inference server deregistered; removed from routing"
        ),
    }
}

fn sorted_model_ids(update: &InferenceServerRegistration) -> Vec<&str> {
    let mut model_ids = update.models.keys().map(String::as_str).collect::<Vec<_>>();
    model_ids.sort_unstable();
    model_ids
}

async fn send_registration_response(
    tx: &flume::Sender<Result<InferenceServerAck, Status>>,
    stop: &CancellationToken,
    response: Result<InferenceServerAck, Status>,
) -> bool {
    tokio::select! {
        biased;
        _ = stop.cancelled() => false,
        result = tx.send_async(response) => result.is_ok(),
    }
}

pub(super) fn negotiated_registration_update_idle_timeout(
    metadata: &tonic::metadata::MetadataMap,
    configured_idle_timeout: Duration,
    configured_max_idle_timeout: Duration,
) -> Option<Duration> {
    if configured_idle_timeout.is_zero() || configured_max_idle_timeout.is_zero() {
        return None;
    }
    let Some(heartbeat_ms) = metadata.get(REGISTRATION_HEARTBEAT_MS_METADATA) else {
        return Some(configured_max_idle_timeout);
    };
    let Ok(heartbeat_ms) = heartbeat_ms.to_str() else {
        warn!(
            "{REGISTRATION_HEARTBEAT_MS_METADATA} must be ascii milliseconds; using configured registration max idle timeout"
        );
        return Some(configured_max_idle_timeout);
    };
    let Ok(heartbeat_ms) = heartbeat_ms.parse::<u64>() else {
        warn!(
            "{REGISTRATION_HEARTBEAT_MS_METADATA} must be integer milliseconds; using configured registration max idle timeout"
        );
        return Some(configured_max_idle_timeout);
    };
    // Untrusted heartbeat metadata must not overflow timeout math; cap through saturation before
    // applying the configured maximum.
    let negotiated_timeout = heartbeat_ms.saturating_mul(3);
    Some(
        Duration::from_millis(negotiated_timeout)
            .max(configured_idle_timeout)
            .min(configured_max_idle_timeout),
    )
}

impl RegistrationSession {
    fn start(
        update: &InferenceServerRegistration,
        state: Arc<StargateState>,
        connection: RegistrationConnectionConfig,
        routing_key: Option<&str>,
    ) -> Result<Self, Status> {
        let identity =
            admit_initial_registration(update, connection.reverse_tunnel.is_some(), routing_key)?;
        let registration = state.begin_registration(&identity)?;
        let generation = registration.generation();
        let tunnel = if identity.reverse_tunnel {
            RegistrationTunnel::reverse(
                connection.quic_proxy.clone(),
                generation.clone(),
                connection
                    .reverse_tunnel
                    .as_ref()
                    .expect("admitted reverse registration requires reverse endpoint config")
                    .connect_timeout,
            )
        } else {
            RegistrationTunnel::direct(connection.quic_proxy.clone(), generation.clone())
        };
        let health_check = HealthCheckHandle::start(connection.quic_proxy.clone(), generation);

        Ok(Self {
            state,
            connection,
            registration,
            tunnel,
            health_check,
            reverse_routed: false,
        })
    }

    async fn run(
        mut self,
        first: ReceivedRegistrationUpdate,
        stream: &mut (impl Stream<Item = Result<InferenceServerRegistration, Status>> + Unpin),
        responses: &flume::Sender<Result<InferenceServerAck, Status>>,
        idle_timeout: Option<Duration>,
        stop: &CancellationToken,
    ) {
        let outcome = self
            .serve(first, stream, responses, idle_timeout, stop)
            .await;
        let rejection = match &outcome {
            Err(RegistrationError::UpdateRejected(status)) => Some(status.clone()),
            _ => None,
        };
        // Routes go before the rejection is sent, so a full response channel
        // cannot keep them.
        self.close(outcome).await;
        if let Some(status) = rejection {
            let _ = send_registration_response(responses, stop, Err(status)).await;
        }
    }

    /// Applies updates one at a time and keeps reading the stream meanwhile,
    /// so its end, a read error, an identity change or the idle timeout ends
    /// the session at once, even while an update waits for its tunnel, its
    /// RTT probe or its acknowledgement. Each update is a full snapshot: of
    /// those received meanwhile, only the latest is applied next, with the
    /// time it was received.
    async fn serve(
        &mut self,
        first: ReceivedRegistrationUpdate,
        stream: &mut (impl Stream<Item = Result<InferenceServerRegistration, Status>> + Unpin),
        responses: &flume::Sender<Result<InferenceServerAck, Status>>,
        idle_timeout: Option<Duration>,
        stop: &CancellationToken,
    ) -> Result<(), RegistrationError> {
        let mut updates = UpdateStream {
            stream,
            identity: self.registration.identity().clone(),
            idle_timeout,
            idle_since: first.received_at,
            stop,
            pending: Some(first),
        };
        let mut last_applied: Option<ReceivedRegistrationUpdate> = None;
        loop {
            let received = match updates.pending.take() {
                Some(pending) => pending,
                None => match self.next_event(&mut updates).await? {
                    SessionEvent::Update(received) => received,
                    SessionEvent::ReverseTunnelLost => {
                        if let Some(last) = &last_applied {
                            self.remove_routes_after_tunnel_loss(last).await;
                        }
                        continue;
                    }
                    SessionEvent::Stop => return Ok(()),
                },
            };
            let ack = match self.apply_update(&received, &mut updates).await? {
                ApplyUpdateOutcome::Ack(ack) => ack,
                ApplyUpdateOutcome::Skip => continue,
                ApplyUpdateOutcome::Shutdown => return Ok(()),
            };
            last_applied = Some(received);
            let send = send_registration_response(responses, stop, Ok(ack));
            let Step::Done(sent) = updates.during(send, |_| false).await? else {
                return Ok(());
            };
            if !sent {
                return if stop.is_cancelled() {
                    Ok(())
                } else {
                    Err(RegistrationError::AckChannelClosed)
                };
            }
        }
    }

    /// Waits, with no update pending, for the next update or a lost tunnel.
    /// A tunnel loss is not checked while an update is being applied, so the
    /// wait for its tunnel, probe or acknowledgement is not cancelled.
    async fn next_event<S>(
        &mut self,
        updates: &mut UpdateStream<'_, S>,
    ) -> Result<SessionEvent, RegistrationError>
    where
        S: Stream<Item = Result<InferenceServerRegistration, Status>> + Unpin,
    {
        let stop = updates.stop;
        // Shutdown wins, then a lost tunnel. The idle timeout counts from
        // `idle_since`, which tunnel events do not move.
        tokio::select! {
            biased;
            _ = stop.cancelled() => Ok(SessionEvent::Stop),
            _ = self.tunnel.reverse_connection_lost(), if self.reverse_routed => {
                Ok(SessionEvent::ReverseTunnelLost)
            }
            read = updates.read() => Ok(match read? {
                Some(received) => SessionEvent::Update(received),
                None => SessionEvent::Stop,
            }),
        }
    }

    /// Removes a reverse instance whose tunnel closed; a reconnect and the
    /// next update restore it.
    async fn remove_routes_after_tunnel_loss(&mut self, received: &ReceivedRegistrationUpdate) {
        if !self.reverse_routed || self.tunnel.has_healthy_connection() {
            return;
        }
        self.state
            .apply_received_registration_update(
                &self.registration,
                &received.update,
                false,
                None,
                received.received_at,
            )
            .await;
        self.reverse_routed = false;
        let identity = self.registration.identity();
        warn!(
            inference_server_id = %identity.inference_server_id,
            cluster_id = %identity.cluster_id,
            routing_key = ?identity.routing_key,
            model_ids = ?sorted_model_ids(&received.update),
            "reverse tunnel closed; removed from routing"
        );
    }

    /// Applies `received` to routing and returns the acknowledgement to send.
    /// Stream input can cancel the wait for the tunnel and the RTT probe, but
    /// never the routing update: once that begins, it finishes.
    async fn apply_update<S>(
        &mut self,
        received: &ReceivedRegistrationUpdate,
        updates: &mut UpdateStream<'_, S>,
    ) -> Result<ApplyUpdateOutcome, RegistrationError>
    where
        S: Stream<Item = Result<InferenceServerRegistration, Status>> + Unpin,
    {
        let ReceivedRegistrationUpdate {
            update,
            received_at,
        } = received;
        // A pending update skips `next_event`, so remove before the wait for a
        // reconnect, which can take the connect timeout.
        self.remove_routes_after_tunnel_loss(received).await;
        let connection = match updates
            .during(self.tunnel.ensure_connected(), |_| false)
            .await?
        {
            Step::Done(connection) => connection,
            Step::Superseded => return Ok(ApplyUpdateOutcome::Skip),
            Step::Stopped => return Ok(ApplyUpdateOutcome::Shutdown),
        };
        let reverse_connected = match connection {
            EnsureConnectedResult::Connected => true,
            EnsureConnectedResult::ReverseDisconnected => false,
            EnsureConnectedResult::Unavailable => {
                // Keep the no-ack retry behavior while clearing any stale route
                // that depended on the now-unavailable direct connection.
                self.state
                    .apply_received_registration_update(
                        &self.registration,
                        update,
                        false,
                        None,
                        *received_at,
                    )
                    .await;
                return Ok(ApplyUpdateOutcome::Skip);
            }
        };
        // Only `ACTIVE` routes use the RTT, so other updates skip the probe,
        // and a newer one does not wait behind it.
        let identity = self.registration.identity();
        let rtt = if update_uses_connection_rtt(identity, update, reverse_connected) {
            let needs_no_rtt = |newer: &InferenceServerRegistration| {
                !update_uses_connection_rtt(identity, newer, reverse_connected)
            };
            match updates
                .during(self.health_check.latest_ready_rtt_or_probe(), needs_no_rtt)
                .await?
            {
                Step::Done(rtt) => rtt,
                Step::Superseded => return Ok(ApplyUpdateOutcome::Skip),
                Step::Stopped => return Ok(ApplyUpdateOutcome::Shutdown),
            }
        } else {
            None
        };
        if updates.stop.is_cancelled() {
            return Ok(ApplyUpdateOutcome::Shutdown);
        }

        self.state
            .apply_received_registration_update(
                &self.registration,
                update,
                reverse_connected,
                rtt,
                *received_at,
            )
            .await;
        self.reverse_routed = identity.reverse_tunnel && reverse_connected;

        Ok(ApplyUpdateOutcome::Ack(build_registration_ack(
            &self.connection,
        )))
    }

    async fn close(self, outcome: Result<(), RegistrationError>) {
        let Self {
            state,
            registration,
            tunnel,
            health_check,
            ..
        } = self;
        let identity = registration.identity().clone();
        // Routes go first, so a health check that is slow to stop cannot keep
        // them.
        let removed_model_ids = state.end_registration(registration).await;
        log_deregistration(&identity, &outcome, &removed_model_ids);
        health_check.shutdown().await;
        // Routing teardown must finish before the exact tunnel generation is released.
        drop(tunnel);
    }
}

fn build_registration_ack(
    registration_connection_config: &RegistrationConnectionConfig,
) -> InferenceServerAck {
    let (reverse_tunnel_target, reverse_tunnel_pylon_dial_addr) =
        match &registration_connection_config.reverse_tunnel {
            Some(reverse_tunnel) => (
                reverse_tunnel.target.clone(),
                reverse_tunnel.pylon_dial_addr.clone(),
            ),
            None => (String::new(), String::new()),
        };
    InferenceServerAck {
        reverse_tunnel_target,
        reverse_tunnel_pylon_dial_addr,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use crate::auth::OpenAuthenticator;
    use crate::tunnel::QuicTunnelConfig;
    use stargate_proto::pb::{InferenceServerModelRegistration, InferenceServerStatus, ModelStats};

    const TEST_SERVER_ID: &str = "server-1";
    const TEST_SERVER_URL: &str = "quic://10.0.0.1:8080";

    fn direct_identity(id: &str, url: &str) -> RegistrationIdentity {
        RegistrationIdentity {
            inference_server_id: id.to_owned(),
            cluster_id: id.to_owned(),
            inference_server_url: url.to_owned(),
            routing_key: None,
            reverse_tunnel: false,
        }
    }

    fn registration_update(
        identity: &RegistrationIdentity,
        active_model: Option<&str>,
    ) -> InferenceServerRegistration {
        InferenceServerRegistration {
            inference_server_id: identity.inference_server_id.clone(),
            cluster_id: identity.cluster_id.clone(),
            inference_server_url: identity.inference_server_url.clone(),
            reverse_tunnel: identity.reverse_tunnel,
            models: active_model
                .map(|model_id| {
                    (
                        model_id.to_owned(),
                        InferenceServerModelRegistration {
                            stats: Some(ModelStats::default()),
                            status: InferenceServerStatus::Active as i32,
                        },
                    )
                })
                .into_iter()
                .collect(),
        }
    }

    fn test_registration_connection_config() -> RegistrationConnectionConfig {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        RegistrationConnectionConfig {
            quic_proxy: Arc::new(
                QuicHttpProxy::new(
                    QuicTunnelConfig {
                        connect_timeout: Duration::from_millis(10),
                        request_timeout: Duration::from_millis(10),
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
                .expect("quic proxy should initialize"),
            ),
            reverse_tunnel: None,
        }
    }

    async fn process_test_stream(
        stream: impl Stream<Item = Result<InferenceServerRegistration, Status>> + Unpin,
        state: Arc<StargateState>,
        responses: flume::Sender<Result<InferenceServerAck, Status>>,
        idle_timeout: Option<Duration>,
        stop: CancellationToken,
    ) {
        process_registration_stream(
            stream,
            state,
            test_registration_connection_config(),
            responses,
            AuthResult { routing_key: None },
            idle_timeout,
            stop,
        )
        .await;
    }

    #[test]
    fn registration_log_model_ids_are_sorted() {
        let update = InferenceServerRegistration {
            models: HashMap::from([
                (
                    "zeta".to_string(),
                    InferenceServerModelRegistration::default(),
                ),
                (
                    "alpha".to_string(),
                    InferenceServerModelRegistration::default(),
                ),
            ]),
            ..Default::default()
        };

        assert_eq!(sorted_model_ids(&update), vec!["alpha", "zeta"]);
    }

    #[tokio::test]
    async fn registration_ack_defaults_empty_reverse_tunnel_fields() {
        let ack = build_registration_ack(&test_registration_connection_config());

        assert!(ack.reverse_tunnel_target.is_empty());
        assert!(ack.reverse_tunnel_pylon_dial_addr.is_empty());
    }

    #[tokio::test]
    async fn registration_ack_includes_reverse_tunnel_target_and_pylon_dial_addr() {
        let config = RegistrationConnectionConfig {
            reverse_tunnel: Some(ReverseTunnelRegistrationConfig {
                target: "stargate-0.stargate-headless.stargate.svc.cluster.local:50072".to_string(),
                pylon_dial_addr: "stargate-quic-lb.stargate.svc.cluster.local:50072".to_string(),
                connect_timeout: Duration::from_millis(10),
            }),
            ..test_registration_connection_config()
        };

        let ack = build_registration_ack(&config);

        assert_eq!(
            ack.reverse_tunnel_target,
            "stargate-0.stargate-headless.stargate.svc.cluster.local:50072"
        );
        assert_eq!(
            ack.reverse_tunnel_pylon_dial_addr,
            "stargate-quic-lb.stargate.svc.cluster.local:50072"
        );
    }

    #[tokio::test]
    async fn registration_session_close_removes_routable_model_and_releases_identity() {
        let state = Arc::new(StargateState::default());
        let identity = direct_identity(TEST_SERVER_ID, TEST_SERVER_URL);
        let update = registration_update(&identity, Some("model-idle"));
        let session = RegistrationSession::start(
            &update,
            state.clone(),
            test_registration_connection_config(),
            None,
        )
        .expect("registration session should start");
        state
            .apply_registration_update(
                &session.registration,
                &update,
                true,
                Some(Duration::from_millis(5)),
            )
            .await;

        let target = crate::routing_state::RoutingTargetKey::new(None, "model-idle");
        assert_eq!(state.candidates_for_target(&target).await.len(), 1);

        session.close(Err(RegistrationError::StreamClosed)).await;

        assert!(state.candidates_for_target(&target).await.is_empty());
        let replacement = state
            .begin_registration(&identity)
            .expect("closing the session should release the registration identity");
        state.end_registration(replacement).await;
    }

    #[tokio::test]
    async fn registration_stream_idle_timeout_closes_admitted_session() {
        let state = Arc::new(StargateState::default());
        let identity = direct_identity(TEST_SERVER_ID, TEST_SERVER_URL);
        let update = registration_update(&identity, None);
        let stream = futures::stream::pending::<Result<InferenceServerRegistration, Status>>();
        let stream = futures::stream::iter([Ok(update)]).chain(stream);
        let (tx, _rx) = flume::bounded(1);
        tokio::time::timeout(
            Duration::from_secs(2),
            process_test_stream(
                stream,
                state.clone(),
                tx,
                Some(Duration::from_millis(1)),
                CancellationToken::new(),
            ),
        )
        .await
        .expect("registration processor should exit after idle timeout");

        let replacement = state
            .begin_registration(&identity)
            .expect("idle timeout should release the registration identity");
        state.end_registration(replacement).await;
    }

    #[tokio::test]
    async fn registration_stream_skips_update_when_direct_connection_unavailable() {
        let state = Arc::new(StargateState::default());
        let identity = direct_identity("unavailable-direct", "quic://127.0.0.1:1");
        let update = registration_update(&identity, Some("model-unavailable"));
        let target = crate::routing_state::RoutingTargetKey::new(None, "model-unavailable");
        let stream = futures::stream::iter([Ok(update)]);
        let (tx, rx) = flume::bounded(1);

        process_test_stream(stream, state.clone(), tx, None, CancellationToken::new()).await;

        assert!(matches!(
            rx.try_recv(),
            Err(flume::TryRecvError::Disconnected)
        ));
        assert!(state.candidates_for_target(&target).await.is_empty());
    }

    #[tokio::test]
    async fn unavailable_direct_update_removes_existing_route_before_stream_cleanup() {
        let state = Arc::new(StargateState::default());
        let identity = direct_identity("lost-direct", "quic://127.0.0.1:1");
        let update = registration_update(&identity, Some("model-lost-direct"));
        let mut session = RegistrationSession::start(
            &update,
            state.clone(),
            test_registration_connection_config(),
            None,
        )
        .expect("registration session should start");
        let target = crate::routing_state::RoutingTargetKey::new(None, "model-lost-direct");
        state
            .apply_registration_update(
                &session.registration,
                &update,
                true,
                Some(Duration::from_millis(5)),
            )
            .await;
        assert_eq!(state.candidates_for_target(&target).await.len(), 1);

        // The stream stays open and sends nothing more.
        let mut stream = futures::stream::pending::<Result<InferenceServerRegistration, Status>>();
        let stop = CancellationToken::new();
        let mut updates = UpdateStream {
            stream: &mut stream,
            identity: identity.clone(),
            idle_timeout: None,
            idle_since: Instant::now(),
            stop: &stop,
            pending: None,
        };
        let outcome = session
            .apply_update(
                &ReceivedRegistrationUpdate {
                    update,
                    received_at: Instant::now(),
                },
                &mut updates,
            )
            .await
            .expect("unavailable direct update should be handled");

        assert!(matches!(outcome, ApplyUpdateOutcome::Skip));
        assert!(state.candidates_for_target(&target).await.is_empty());
        session.close(Err(RegistrationError::StreamClosed)).await;
    }

    #[tokio::test]
    async fn admitted_registration_session_owns_health_check_until_close() {
        let state = Arc::new(StargateState::default());
        let identity = direct_identity(TEST_SERVER_ID, TEST_SERVER_URL);
        let update = registration_update(&identity, None);
        let mut session =
            RegistrationSession::start(&update, state, test_registration_connection_config(), None)
                .expect("registration session should start");

        tokio::time::timeout(Duration::from_secs(1), session.health_check.changed())
            .await
            .expect("admitted session health check should publish initial pending status")
            .expect("health check sender should remain open");

        tokio::time::timeout(Duration::from_millis(200), session.close(Ok(())))
            .await
            .expect("session close should cancel the health-check interval wait");
    }

    #[tokio::test]
    async fn registration_stream_shutdown_interrupts_pending_stream_and_cleans_state() {
        let state = Arc::new(StargateState::default());
        let identity = direct_identity(TEST_SERVER_ID, TEST_SERVER_URL);
        let update = registration_update(&identity, Some("model-idle-timeout"));

        let (polled_tx, polled_rx) = tokio::sync::oneshot::channel();
        let mut polled_tx = Some(polled_tx);
        let pending_stream = futures::stream::poll_fn(move |_cx| {
            if let Some(polled_tx) = polled_tx.take() {
                let _ = polled_tx.send(());
            }
            std::task::Poll::<Option<Result<InferenceServerRegistration, Status>>>::Pending
        });
        let stream = futures::stream::iter([Ok(update)]).chain(pending_stream);
        let (tx, _rx) = flume::bounded(1);
        let stop = CancellationToken::new();
        let processor = tokio::spawn(process_test_stream(
            stream,
            state.clone(),
            tx,
            None,
            stop.clone(),
        ));
        tokio::time::timeout(Duration::from_secs(1), polled_rx)
            .await
            .expect("registration processor should poll the stream")
            .expect("poll marker sender should be alive");

        assert!(!processor.is_finished());
        assert!(
            state.begin_registration(&identity).is_err(),
            "the admitted session should still own the registration identity"
        );

        stop.cancel();
        tokio::time::timeout(Duration::from_secs(1), processor)
            .await
            .expect("registration processor should stop after cancellation")
            .expect("registration processor should finish cleanly");
        let replacement = state
            .begin_registration(&identity)
            .expect("shutdown should release the registration identity");
        state.end_registration(replacement).await;
    }

    fn negotiated_timeout(
        heartbeat_ms: Option<&str>,
        configured_idle_secs: u64,
        configured_max_idle_secs: u64,
    ) -> Option<Duration> {
        let mut metadata = tonic::metadata::MetadataMap::new();
        if let Some(heartbeat_ms) = heartbeat_ms {
            metadata.insert(
                REGISTRATION_HEARTBEAT_MS_METADATA,
                heartbeat_ms
                    .parse()
                    .expect("test heartbeat should be ASCII"),
            );
        }
        negotiated_registration_update_idle_timeout(
            &metadata,
            Duration::from_secs(configured_idle_secs),
            Duration::from_secs(configured_max_idle_secs),
        )
    }

    #[test]
    fn registration_idle_timeout_policy() {
        for (case, heartbeat_ms, idle_secs, max_idle_secs, expected_secs) in [
            ("heartbeat", Some("120000"), 60, 600, Some(360)),
            ("configured floor", Some("1000"), 60, 600, Some(60)),
            ("zero heartbeat", Some("0"), 60, 300, Some(60)),
            ("configured cap", Some("120000"), 60, 300, Some(300)),
            ("missing heartbeat", None, 60, 300, Some(300)),
            ("cap below floor", Some("1000"), 60, 10, Some(10)),
            ("missing with cap below floor", None, 60, 10, Some(10)),
            ("zero idle disables", Some("1000"), 0, 300, None),
            ("zero max disables", Some("1000"), 60, 0, None),
            (
                "malformed heartbeat",
                Some("not-a-number"),
                60,
                300,
                Some(300),
            ),
        ] {
            assert_eq!(
                negotiated_timeout(heartbeat_ms, idle_secs, max_idle_secs),
                expected_secs.map(Duration::from_secs),
                "{case}"
            );
        }
    }
}
