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

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use futures::stream::{FuturesUnordered, StreamExt};
use tokio::sync::watch;
use tokio_util::sync::CancellationToken;

use stargate_runtime::OwnedTask;

use crate::drain::{DrainRecorder, DrainSummary};
use crate::stats::StartupReadiness;

use super::discovery::{WatchDiscoveryConfig, run_watch_stargate_discovery};
use super::grpc_endpoint::StargateGrpcEndpoint;
use super::router_stream::run_router_registration_stream;
use super::topology::RegistrationRouterTopology;
use super::types::{ClientError, InferenceServerRegistrationConfig, RegistrationSessionConfig};

async fn run_registration_session(
    config: RegistrationSessionConfig,
    drain: Option<Arc<DrainRecorder>>,
    stop: CancellationToken,
) {
    let drain_timeout = config.shutdown_drain_timeout;
    let config = Arc::new(config);
    let (router_topology_tx, router_topology_rx) =
        watch::channel(RegistrationRouterTopology::default());
    let watch_seeds = config.watch_seeds.clone();
    let watch_config = WatchDiscoveryConfig {
        cluster_id: config.cluster_id.clone(),
        grpc_tls_ca_cert_pem: config.grpc_tls_ca_cert_pem.clone(),
        idle_timeout: config.watch_idle_timeout,
        metrics: config.forwarding.metrics.clone(),
    };
    let watch_task = OwnedTask::spawn_child("watch stargate discovery", &stop, move |watch_stop| {
        run_watch_stargate_discovery(watch_seeds, watch_config, router_topology_tx, watch_stop)
    });

    let registration_task =
        OwnedTask::spawn_child("registration supervisor", &stop, move |registration_stop| {
            run_registration_supervisor(config, router_topology_rx, registration_stop)
        });

    let tasks = vec![watch_task, registration_task];

    stop.cancelled().await;
    // A child task that exits on its own also stops the session, which then
    // drains without a call to `shutdown`.
    if let Some(drain) = &drain {
        drain.start();
    }
    OwnedTask::shutdown_all(tasks, drain_timeout).await;
}

async fn run_registration_supervisor(
    config: Arc<RegistrationSessionConfig>,
    mut router_topology_rx: watch::Receiver<RegistrationRouterTopology>,
    stop: CancellationToken,
) {
    let mut per_router_tasks: HashMap<StargateGrpcEndpoint, OwnedTask> = HashMap::new();
    // A retired router's stream drains its reverse tunnel for up to the drain
    // deadline. The drains run alongside the loop, so topology changes are
    // still followed, and each one leaves the set when it finishes.
    let mut retired_drains = FuturesUnordered::new();

    loop {
        if stop.is_cancelled() {
            break;
        }

        let desired_routers = router_topology_rx
            .borrow_and_update()
            .published_routers()
            .cloned()
            .unwrap_or_default();
        let retired_routers = per_router_tasks
            .extract_if(|router, _| !desired_routers.contains(router))
            .collect::<Vec<_>>();

        for router in &desired_routers {
            if !per_router_tasks.contains_key(router) {
                let router_endpoint = router.clone();
                let config = config.clone();
                let task = OwnedTask::spawn_child(
                    "router registration stream",
                    &stop,
                    move |worker_stop| {
                        run_router_registration_stream(router_endpoint, config, worker_stop)
                    },
                );
                per_router_tasks.insert(router.clone(), task);
            }
        }
        // Streams to new routers start before the retired ones begin draining.
        for (router, task) in retired_routers {
            retired_drains.push(drain_retired_router(router, task, config.clone()));
        }

        let finished = tokio::select! {
            _ = stop.cancelled() => true,
            changed = router_topology_rx.changed() => changed.is_err(),
            Some(()) = retired_drains.next() => false,
        };
        if finished {
            break;
        }
    }

    // Shutdown also waits for retired routers that are still draining.
    let current_drain = OwnedTask::shutdown_all(
        per_router_tasks.into_values().collect(),
        config.shutdown_drain_timeout,
    );
    tokio::join!(current_drain, retired_drains.collect::<()>());
}

/// Stops a retired router's stream, which drains that router's reverse tunnel,
/// and logs how the drain ended.
async fn drain_retired_router(
    router: StargateGrpcEndpoint,
    task: OwnedTask,
    config: Arc<RegistrationSessionConfig>,
) {
    let started = tokio::time::Instant::now();
    let drain_timeout = config.shutdown_drain_timeout;
    let completed = task.shutdown(drain_timeout).await;
    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let drain_timeout_ms = u64::try_from(drain_timeout.as_millis()).unwrap_or(u64::MAX);
    if completed {
        tracing::info!(
            endpoint = %router,
            cluster_id = %config.cluster_id,
            outcome = "completed",
            duration_ms,
            drain_timeout_ms,
            "retired router drain finished"
        );
    } else {
        tracing::warn!(
            endpoint = %router,
            cluster_id = %config.cluster_id,
            outcome = "timed_out",
            duration_ms,
            drain_timeout_ms,
            "retired router drain finished"
        );
    }
}

#[derive(Default)]
pub struct InferenceServerRegistrationClient {
    running: Option<OwnedTask>,
    drain_timeout: Duration,
    /// Set only for a reverse tunnel, the mode whose shutdown drains.
    drain: Option<Arc<DrainRecorder>>,
    /// The drain of a session that stopped on its own, kept for `shutdown`.
    exited_drain: Option<DrainSummary>,
    /// Marked ready once a router can reach this server.
    readiness: Option<StartupReadiness>,
}

impl InferenceServerRegistrationClient {
    pub fn with_readiness(readiness: StartupReadiness) -> Self {
        Self {
            readiness: Some(readiness),
            ..Self::default()
        }
    }

    pub fn stop(&mut self) {
        self.running = None;
        self.exited_drain = None;
    }

    /// Drains and stops the registration session. For a reverse tunnel, it
    /// returns what the drain did so that the caller can log it. If the
    /// session already stopped on its own, it returns that session's drain.
    pub async fn shutdown(&mut self) -> Option<DrainSummary> {
        let Some(running) = self.running.take() else {
            return self.exited_drain.take();
        };
        let drain = self.drain.take();
        if let Some(drain) = &drain {
            drain.start();
        }
        running.shutdown(self.drain_timeout).await;
        drain?.summary()
    }

    pub async fn wait_for_exit(&mut self) -> std::result::Result<(), tokio::task::JoinError> {
        let Some(running) = self.running.as_mut() else {
            return std::future::pending().await;
        };
        let result = running.wait_for_exit().await;
        self.running = None;
        self.exited_drain = self.drain.take().and_then(|drain| drain.summary());
        result
    }

    pub fn start(&mut self, config: InferenceServerRegistrationConfig) -> Result<(), ClientError> {
        self.stop();
        let mut config: RegistrationSessionConfig = config.try_into()?;
        config.readiness = self.readiness.clone();
        self.drain_timeout = config.shutdown_drain_timeout;
        self.drain = config.reverse_tunnel.then(|| {
            Arc::new(DrainRecorder::new(
                config.forwarding.runtime_state.drain_counters(),
                config.shutdown_drain_timeout,
            ))
        });
        let session_drain = self.drain.clone();
        self.running = Some(OwnedTask::spawn("registration session", move |stop| {
            run_registration_session(config, session_drain, stop)
        }));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::future::pending;
    use std::time::Duration;

    use tokio::sync::oneshot;

    use super::*;

    struct DropNotifier(Option<oneshot::Sender<()>>);

    impl Drop for DropNotifier {
        fn drop(&mut self) {
            if let Some(tx) = self.0.take() {
                let _ = tx.send(());
            }
        }
    }

    async fn spawn_pending_owned_task() -> (OwnedTask, oneshot::Receiver<()>) {
        let (entered_tx, entered_rx) = oneshot::channel();
        let (dropped_tx, dropped_rx) = oneshot::channel();
        let task = OwnedTask::spawn("pending registration session task", |_| async move {
            let _drop_notifier = DropNotifier(Some(dropped_tx));
            let _ = entered_tx.send(());
            pending::<()>().await;
        });
        entered_rx.await.expect("owned task should start");
        (task, dropped_rx)
    }

    #[tokio::test]
    async fn registration_client_drop_aborts_running_session_root() {
        let (running, dropped) = spawn_pending_owned_task().await;
        let client = InferenceServerRegistrationClient {
            running: Some(running),
            ..Default::default()
        };

        // Dropping the client must tear down its one physical session root.
        drop(client);

        tokio::time::timeout(Duration::from_secs(1), dropped)
            .await
            .expect("session root should be aborted when the client drops")
            .expect("session root drop notifier should send");
    }

    #[tokio::test]
    async fn shutdown_returns_the_drain_of_a_session_that_stopped_on_its_own() {
        let config: RegistrationSessionConfig = super::super::tests::test_registration_config()
            .try_into()
            .expect("test registration config should be valid");
        let counters = config.forwarding.runtime_state.drain_counters();
        let drain_timeout = Duration::from_secs(1);
        let drain = Arc::new(DrainRecorder::new(Arc::clone(&counters), drain_timeout));
        let running_request = counters.begin_request();
        let session_drain = Arc::clone(&drain);
        let mut client = InferenceServerRegistrationClient {
            running: Some(OwnedTask::spawn("registration session", move |stop| {
                // What a child task that exits on its own does to the session.
                stop.cancel();
                run_registration_session(config, Some(session_drain), stop)
            })),
            drain_timeout,
            drain: Some(drain),
            exited_drain: None,
            readiness: None,
        };

        tokio::time::timeout(Duration::from_secs(5), client.wait_for_exit())
            .await
            .expect("session should stop")
            .expect("session should not panic");
        // The summary ends when the session stops, before Pylon's exit.
        drop(running_request);

        let summary = client
            .shutdown()
            .await
            .expect("shutdown should return the session's drain");
        assert_eq!(
            (
                summary.in_flight_at_start,
                summary.accepted,
                summary.completed,
                summary.cut_off
            ),
            (1, 0, 0, 1)
        );
        assert_eq!(client.shutdown().await, None);
    }
}
