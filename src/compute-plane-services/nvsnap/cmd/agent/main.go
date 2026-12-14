/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

// Package main implements the nvsnap-agent entrypoint, a DaemonSet/Job
// binary that orchestrates GPU checkpoint and restore on Kubernetes nodes.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/sirupsen/logrus"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/rest"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/agent"
)

func main() {
	// Subcommand dispatch: the per-capture writer Job invokes the agent
	// binary with one of these names. Both flow through runCaptureWrite,
	// which dispatches per-source by Kind (rootfs → treecopy.Copier;
	// criu → criu dump). The Job container has the agent image so the
	// criu binary + cuda-checkpoint are already on disk.
	//
	// "capture-copy" is the legacy name (v0.17.x rootfs Jobs); kept as
	// an alias so a stale Job in flight during a rolling agent upgrade
	// still works. New code paths use "capture-write".
	if len(os.Args) > 1 {
		switch os.Args[1] {
		case "placeholder-files":
			if err := placeholderFilesExec(); err != nil {
				fmt.Fprintln(os.Stderr, "placeholder-files:", err)
				os.Exit(1)
			}
			return
		case "pidns-dump-exec":
			if err := pidNSDumpExec(os.Args[2:]); err != nil {
				fmt.Fprintln(os.Stderr, "pidns-dump-exec:", err)
				os.Exit(1)
			}
			return
		case "pidns-restore-exec":
			if err := pidNSRestoreExec(os.Args[2:]); err != nil {
				fmt.Fprintln(os.Stderr, "pidns-restore-exec:", err)
				os.Exit(1)
			}
			return
		case "capture-write", "capture-copy":
			log := logrus.New()
			log.SetFormatter(&logrus.TextFormatter{FullTimestamp: true})
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			sigCh := make(chan os.Signal, 1)
			signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
			go func() {
				<-sigCh
				cancel()
			}()
			if err := runCaptureWrite(ctx, log.WithField("subsys", os.Args[1])); err != nil {
				log.WithError(err).Fatalf("%s failed", os.Args[1])
			}
			return
		}
	}

	var config agent.Config

	flag.StringVar(&config.TenantLabel, "tenant-label", "",
		"Namespace label naming the tenant a namespace belongs to, such as an account id the platform stamps; captures and caches are shared only within one tenant (empty = each namespace is its own tenant)")

	flag.StringVar(&config.NodeName, "node-name", os.Getenv("NODE_NAME"), "Node name")
	kubeQPS := flag.Float64("kube-client-qps", float64(agent.KubeClientQPS), "Requests per second for each Kubernetes client the agent builds")
	flag.IntVar(&agent.KubeClientBurst, "kube-client-burst", agent.KubeClientBurst, "Request burst for each Kubernetes client the agent builds")
	// Phase 5d.1: catalog URL + node IP for peer-fanout cascade.
	flag.StringVar(&config.CatalogURL, "catalog-url", os.Getenv("NVSNAP_CATALOG_URL"),
		"NvSnap-server base URL for peer-fanout catalog lookups (e.g. http://nvsnap-server.nvsnap-system.svc.cluster.local:8080). Empty disables cross-node cascade.")
	flag.StringVar(&config.NodeIP, "node-ip", os.Getenv("HOST_IP"),
		"This agent's reachable address from peers (downward API status.hostIP when hostNetwork:true). Empty disables peer registration.")
	flag.StringVar(&config.AdvertiseIP, "advertise-ip", os.Getenv("POD_IP"),
		"Address peers dial to reach this agent (downward API status.podIP; equals the node IP under hostNetwork). Falls back to --node-ip when empty. See GH #490.")
	// Cross-cluster replication (docs/design/cross-cluster-replication.md).
	flag.StringVar(&config.Replication.ObjectStore.Provider, "replication-provider", os.Getenv("NVSNAP_REPLICATION_PROVIDER"),
		"Object-store provider for cross-cluster replication: gcs | s3. Empty (default) disables replication. Replication is enabled only when both --replication-provider and --replication-home-bucket are set.")
	flag.StringVar(&config.Replication.ObjectStore.HomeBucket, "replication-home-bucket", os.Getenv("NVSNAP_REPLICATION_HOME_BUCKET"),
		"This cluster's home bucket (bare name, no scheme prefix). On capture commit the tree+manifest are pushed here; POST /v1/replicate/{hash} probes this bucket first. Empty disables replication.")
	var replicationPeerBuckets string
	flag.StringVar(&replicationPeerBuckets, "replication-peer-buckets", os.Getenv("NVSNAP_REPLICATION_PEER_BUCKETS"),
		"Comma-separated peer bucket names probed (in order) on a pull miss against the home bucket. A capture pulled from a peer is cached into the home bucket.")
	flag.DurationVar(&config.Replication.PollInterval, "replication-poll-interval", parseDurationEnv("NVSNAP_REPLICATION_POLL_INTERVAL"),
		"Interval for the cross-cluster auto-pull poller: an elected agent lists the home bucket every interval and pulls every GPU/driver-compatible capture it finds (no manual POST /v1/replicate needed). 0 (default) disables it; a sane value is 60s. Requires --replication-home-bucket.")
	// Phase 2c of the 16-node distribution plan: shared-filesystem
	// backend for clusters with a DFS mounted on every node. When set,
	// captures are published into <FSStorePath>/<id>/ async, and
	// EnsureLocal copies from there before trying peers.
	flag.StringVar(&config.FSStorePath, "fsstore-path", os.Getenv("NVSNAP_FSSTORE_PATH"),
		"Path to a shared filesystem mounted on every node (Lustre/Weka/EFS/Filestore/NFS). When set, captures are published here and the restore cascade copies from this path before peer fanout. Empty disables.")
	flag.StringVar(&config.ListenAddr, "listen", ":8081", "Listen address")
	// The token itself is env-only, never a flag: flag values show up in the
	// pod spec and in `ps`, and this is a credential.
	var authMode string
	flag.StringVar(&authMode, "auth-mode", os.Getenv("NVSNAP_AGENT_AUTH_MODE"),
		"Agent API authentication: disabled (default), permissive (check, log failures, still serve), or required (401). Token comes from NVSNAP_AGENT_TOKEN. See GH #486.")
	flag.StringVar(&config.CheckpointDir, "checkpoint-dir", "/var/lib/nvsnap/checkpoints", "Checkpoint storage directory (in-agent-container path)")
	flag.StringVar(&config.CheckpointHostDir, "checkpoint-host-dir", "/var/lib/containerd/nvsnap-checkpoints", "Host path that backs --checkpoint-dir (must match the DaemonSet hostPath mount; used to translate paths for the capture-write writer Job)")
	flag.StringVar(&config.CRIUPath, "criu-path", "/usr/local/sbin/criu", "Path to CRIU binary (on host filesystem)")
	flag.StringVar(&config.CudaCheckpointPath, "cuda-checkpoint-path", "/usr/local/bin/cuda-checkpoint", "Path to cuda-checkpoint binary (on host filesystem)")
	flag.StringVar(&config.ContainerdSocket, "containerd-socket", "/run/containerd/containerd.sock", "containerd socket path")
	flag.StringVar(&config.ContainerdNamespace, "containerd-namespace", "k8s.io", "containerd namespace")
	flag.StringVar(&config.LogLevel, "log-level", "info", "Log level (debug, info, warn, error)")
	flag.BoolVar(&config.UseNsenter, "use-nsenter", false, "Run CRIU/cuda-checkpoint in host mount namespace (auto-detected if in container)")
	flag.BoolVar(&config.Prewarm, "prewarm", os.Getenv("NVSNAP_PREWARM") != "0",
		"On restore, sequentially read the rox-backed overlay lowerdir into the page cache ahead of the engine's mmap weight-load (default on; set NVSNAP_PREWARM=0 to disable). Requires the agent memory limit >= model working set.")

	// Rootfs-only capture loop (off by default). Backend is always Local
	// post-5d (gpdrox/PVC-fanout was removed; see PHASE5D-PEER-FANOUT-BLOB-STORE.md).
	flag.BoolVar(&config.RootfsCapture.Enabled, "rootfs-capture", false,
		"Enable rootfs-only multi-GPU capture loop (watches pods labeled nvsnap.io/capture=true)")
	flag.StringVar(&config.RootfsCapture.CacheDir, "rootfs-cache-dir", "/var/lib/nvsnap/cache",
		"Directory the Local backend writes captures into")
	flag.StringVar(&config.RootfsCapture.PodCacheDir, "pod-cache-dir", os.Getenv("NVSNAP_POD_CACHE_DIR"),
		"In-pod cache mount path (e.g. /opt/nvsnap) for cachedir mode: capture ONLY this dir as the PVC root, restore RO-mounts the rox here (no overlayfs). Empty = standard whole-rootfs capture. Must match the webhook's cacheDir.")
	flag.BoolVar(&config.RootfsCapture.AllowWholeRootfs, "allow-whole-rootfs", os.Getenv("NVSNAP_ALLOW_WHOLE_ROOTFS") == "1",
		"Permit capture without --pod-cache-dir, i.e. capture the whole container rootfs. Off by default: whole-rootfs capture succeeds silently and only diverges later, at restore, from the cachedir behaviour every workload and benchmark assumes. Set only to run that path deliberately.")
	flag.StringVar(&config.RootfsCapture.PodCacheEnvFile, "cachedir-env-file", os.Getenv("NVSNAP_CACHEDIR_ENV_FILE"),
		"Path to a mounted ConfigMap file with the cachedir env template (NAME=value lines; {root}/{cache}/{model} placeholders). Read on capture inject only — edit the ConfigMap to add/remove cache env vars without an agent rebuild. Empty/unreadable = built-in default. Restore replays the env stamped in the manifest.")
	flag.StringVar(&config.OverlayRoot, "overlay-root", "/var/lib/nvsnap/overlays",
		"Per-pod OverlayFS scratch root (nvsnap#194). MUST be identical in the agent container AND on the host — kubelet binds the merged path via the host namespace.")
	flag.StringVar(&config.RootfsCapture.CMNamespace, "rootfs-cm-namespace", "nvsnap-system",
		"K8s namespace ConfigMaps are written to so any node's webhook can resolve a hash")
	flag.IntVar(&config.RootfsCapture.CUDADriverMajor, "cuda-driver-major", 580,
		"NVIDIA driver major on this node (used in rootfs-only HashInput composition)")
	var rootfsWarmupSec int
	flag.IntVar(&rootfsWarmupSec, "rootfs-warmup-seconds", 5,
		"Seconds to wait after pod becomes Ready before triggering rootfs capture (0 = capture immediately)")
	flag.IntVar(&config.RootfsCapture.Concurrency, "rootfs-concurrency", 2,
		"Max concurrent rootfs captures on this node")

	// In-agent admission webhook (replaces the standalone nvsnap-webhook
	// Deployment). Off by default. When --webhook is on, the agent's
	// existing process additionally listens on --webhook-listen with TLS
	// for AdmissionReview requests, sharing the rootfs-only Backend so
	// manifests + cache + injection stay consistent.
	flag.BoolVar(&config.Webhook.Enabled, "webhook", false,
		"Enable in-agent mutating-admission webhook server")
	flag.StringVar(&config.Webhook.ListenAddr, "webhook-listen", ":8443",
		"Address the in-agent webhook TLS server binds to")
	flag.StringVar(&config.Webhook.CertFile, "webhook-cert", "/etc/nvsnap/webhook/tls.crt",
		"PEM cert for the in-agent webhook TLS server")
	flag.StringVar(&config.Webhook.KeyFile, "webhook-key", "/etc/nvsnap/webhook/tls.key",
		"PEM key for the in-agent webhook TLS server")
	flag.StringVar(&config.Webhook.Path, "webhook-path", "/mutate",
		"HTTP path the in-agent webhook listens on")

	// nvsnap#147: nvsnap-l2-wait init container ref. When set, the
	// webhook prepends a nvsnap-l2-wait init container on restore pods
	// that polls nvsnap-server until the L2 PVC promote is ready.
	// Empty disables the inject (back-compat: PVC mount still works
	// once the rox PVC binds; kubelet may stall in
	// ContainerCreating in the meantime).
	// One-downloader-per-hash admission election for chart-shaped model
	// workloads (docs/ARCHITECTURE.md, section 7). Needs L2.
	flag.BoolVar(&config.Election.Enabled, "election", false,
		"Elect one capture leader per cache hash at admission and gate the other model workers until the capture is promoted (needs L2)")
	flag.DurationVar(&config.Election.Deadline, "election-deadline", 0,
		"Bound on a leader's cold start plus capture; past it nvsnap-server evicts the gated followers for re-election (default 60m)")

	// Write-once model volume for Helm functions
	// (docs/design/helm-shared-model-volume.md). Needs L2.
	flag.BoolVar(&config.ModelVolume.Enabled, "model-volume", false,
		"Download each model once per cluster into a shared volume and attach it to every other pod that names it (needs L2)")
	flag.StringVar(&config.ModelVolume.HostRoot, "model-volume-host-root", "",
		"Host directory (mounted Bidirectional into the agent at the same path) where completed model volumes are bound for readers on block storage (default /var/lib/containerd/nvsnap-models)")
	flag.DurationVar(&config.ModelVolume.ReapInterval, "model-volume-reap-interval", 0,
		"How often the model volume reaper removes read-only PVs without a claim and abandoned primaries (0 = 10m)")
	flag.DurationVar(&config.ModelVolume.Retention, "model-volume-retention", 0,
		"How long a complete model or cache volume is kept after its last use before the reaper frees its storage (0 = keep forever)")
	flag.DurationVar(&config.ModelVolume.WaitDeadline, "model-volume-wait-deadline", 0,
		"How long a reader waits for the writer's download before downloading itself (default 1h)")
	// Node-local model cache (docs/design/node-model-cache.md).
	flag.BoolVar(&config.NodeModelCache.Enabled, "node-model-cache", false,
		"Keep downloaded models on the node's disk and seed later cold pods from it or from a peer node (needs --auth-mode=required; not with --model-volume)")
	flag.StringVar(&config.NodeModelCache.Root, "node-model-cache-root", "",
		"Host directory of the node model cache, mounted into the agent at the same path")
	flag.IntVar(&config.NodeModelCache.MaxPercent, "node-model-cache-max-percent", 30,
		"Most of the cache filesystem the node model cache may use, in percent")
	flag.IntVar(&config.NodeModelCache.Wait, "node-model-cache-wait", 600,
		"Most seconds a download init waits for a peer fetch in progress before downloading itself")
	flag.DurationVar(&config.NodeModelCache.FetchTimeout, "node-model-cache-fetch-timeout", 30*time.Minute,
		"Most time one fetch of a model from one peer may take")
	flag.BoolVar(&config.NodeModelCache.SingleFlight, "node-model-cache-single-flight", false,
		"One pod per model downloads; the others stream its download from its node (docs/design/model-cache-single-flight.md)")
	flag.StringVar(&config.NodeModelCache.PodsRoot, "node-model-cache-pods-root", "/var/lib/nvsnap/kubelet-pods",
		"The kubelet pods directory, mounted read-write: single flight writes waiting pods' volumes there")
	flag.StringVar(&config.ModelVolume.TenantLabel, "model-volume-tenant-label", "",
		"Namespace label naming the tenant a namespace belongs to; model volumes are shared only between namespaces of one tenant (empty = --tenant-label)")
	flag.BoolVar(&config.ModelVolume.RefreshDisabled, "cache-set-refresh-disabled", false,
		"Turn off cache set refresh: warm ranks that gained files no longer propose a new generation of their set")
	flag.DurationVar(&config.ModelVolume.RefreshCooldown, "cache-set-refresh-cooldown", 0,
		"Least time between generations of one cache set (default 6h)")

	flag.StringVar(&config.Webhook.L2WaitImage, "webhook-l2-wait-image", "",
		"Image ref for the nvsnap-l2-wait init container injected onto restore pods (nvsnap#147)")
	flag.StringVar(&config.Webhook.CacheSalt, "webhook-cache-salt", "",
		"Operator salt folded into every cache identity; bump it to start fresh captures cluster-wide (empty: identities unchanged)")

	// nvsnap#147 second half: on-host directory where the
	// nvsnap-agent DaemonSet stages the restore bundle. Function pods
	// mount {root}/nvsnap + {root}/nvsnap-lib via hostPath. Empty →
	// default "/var/lib/nvsnap/bundle" (matches the DaemonSet's
	// nvsnap-bundle-stage initContainer destination). Tests / dev
	// overrides only — production should keep the default.
	flag.StringVar(&config.Webhook.AgentPlacement, "webhook-agent-placement", "",
		"The agent DaemonSet's nodeSelector and nodeAffinity as JSON; pods nvsnap creates without a GPU request run within it.")

	// Accepted and ignored for one release, so a chart that still passes it
	// does not stop the agent: group placeholders always skip the setup of
	// volumes no restored process uses (internal/webhook/unused_volumes.go).
	flag.Bool("webhook-skip-unused-inits", true, "Deprecated and ignored: always on.")

	flag.StringVar(&config.Webhook.DynamoNamespace, "webhook-dynamo-namespace", "",
		"Fixed Dynamo namespace (DYN_NAMESPACE, DYN_NAMESPACE_PREFIX) for Dynamo components whose etcd and NATS are their instance's own; empty keeps the operator's.")

	flag.IntVar(&config.CaptureDiskKeepPercent, "capture-disk-keep-percent", 20,
		"Share of the checkpoint filesystem, in percent, a capture must leave free (the kubelet evicts every pod on the node below its own threshold, 15% by default); 0 turns the check off.")
	flag.Int64Var(&config.CRIUGhostLimit, "criu-ghost-limit", 0,
		"Largest deleted file, in bytes, a CRIU dump saves (criu --ghost-limit), such as an engine's CPU KV-cache tier in /dev/shm; 0 is 1 TiB.")

	flag.IntVar(&config.CRIUMinDriverMajor, "criu-min-driver-major", 0,
		"Oldest NVIDIA driver major CRIU captures and restores on; with any GPU node older, or the GPU nodes on different majors, GPU pods fall back to the cachedir. 0 is 610.")

	flag.BoolVar(&config.RestoreCapturedAddress, "restore-captured-address", false,
		"Give a restored pod its captured pod address on its loopback, translated to its new address at its edge, when no other pod uses that address, so sockets opened after the restore can use it (docs/design/RESTORE-POD-ADDRESS.md).")

	flag.BoolVar(&config.IdentityRestore, "identity-restore", false,
		"Capture a Dynamo worker that registers in an etcd shared with other workers alone, with its etcd identity, and restore it as that identity: its lease granted again with the same ID and its keys rewritten to the new pod address (docs/design/IDENTITY-RESTORE.md).")

	flag.IntVar(&config.Webhook.DynamoLeaseTTL, "webhook-dynamo-lease-ttl", 0,
		"etcd lease TTL in seconds (ETCD_LEASE_TTL) for the Dynamo components that get the fixed Dynamo namespace, unless they set one; it must outlast a capture's freeze. 0 keeps Dynamo's default.")

	flag.IntVar(&config.Webhook.CaptureLivenessBudget, "webhook-capture-liveness-budget", 0,
		"Seconds of silence every liveness probe is widened to tolerate (its failureThreshold raised), so a capture's freeze does not get the pod restarted; 0 leaves probes as they are.")
	flag.BoolVar(&config.Webhook.CaptureHold, "webhook-capture-hold", false,
		"Hold a pod a CRIU capture may freeze out of service (a readiness gate) until the node agent has captured it or decided not to, so that a capture never stops an instance that serves.")
	flag.BoolVar(&config.Webhook.NIXLPause, "webhook-nixl-pause", false,
		"Honor the nvsnap.io/nixl-pause pod annotation: a gpushare pod that sets it has its vLLM NIXL KV connector released before a capture and brought back after a restore (docs/design/NIXL-PAUSE.md). Off: the annotation is ignored, and such pods are refused as before.")

	flag.BoolVar(&config.Webhook.GPUShareIBV, "webhook-gpushare-ibv", false,
		"Point NCCL in every pod under the gpushare library at the bundled verbs library (libnvsnap_ibv.so), so that a workload whose NCCL uses RDMA (IB or RoCE) can be captured; a pod annotated nvsnap.io/gpushare-ibv: \"false\" keeps NCCL's own.")

	flag.StringVar(&config.Webhook.HostBundleRoot, "webhook-host-bundle-root", "",
		"On-host path the nvsnap-agent DaemonSet stages the restore bundle into (default /var/lib/nvsnap/bundle). Function pods mount {root}/nvsnap + {root}/nvsnap-lib via hostPath.")

	// nvsnap#202: restore-prep strategy. "inline" (default) keeps the
	// pre-#202 behavior — Mutate() does the OverlayFS mount syscalls
	// during admission, which blows past the 10–30s webhook timeout
	// for workloads with hundreds of mounts (e.g. DeepSeek-V4-Flash
	// with 355). "init-container" delegates mount work to a
	// nvsnap-mount-prep init container on the restored pod; admission
	// only emits patches with the deterministic merged mountpoints,
	// and the init container polls the agent's async prep manager
	// until ready.
	flag.StringVar(&config.Webhook.RestorePrepStrategy, "webhook-restore-prep-strategy", "inline",
		"Strategy for restore-side overlay mount prep: inline (do mounts during admission, default) or init-container (delegate to nvsnap-mount-prep init container on the restored pod)")
	flag.StringVar(&config.Webhook.MountPrepInitImage, "webhook-mount-prep-init-image", "",
		"Image ref for the nvsnap-mount-prep init container injected when --webhook-restore-prep-strategy=init-container. Must contain /nvsnap-mount-prep (the agent image satisfies this).")
	flag.StringVar(&config.Webhook.AgentBaseURL, "webhook-agent-base-url", os.Getenv("NVSNAP_WEBHOOK_AGENT_BASE_URL"),
		"Base URL the injected nvsnap-mount-prep init container uses to reach its node-local agent. Empty uses http://$(NVSNAP_HOST_IP):<port>, which requires hostPort. Set to the internalTrafficPolicy:Local Service under pod networking. See GH #490.")
	flag.IntVar(&config.Webhook.AgentHostPort, "webhook-agent-host-port", 8081,
		"Port the nvsnap-mount-prep init container reaches the agent on (matches --listen and the agent DaemonSet's hostPort).")

	// nvsnap#63: L2 per-capture PVC backend. When --l2-storage-class is
	// set, the agent provisions a rwx-<hash> PVC + writer Job +
	// VolumeSnapshot + rox-<hash> reader PVC after every successful CRIU
	// dump. Restored pods mount rox-<hash> ReadOnly via the webhook —
	// multi-node fan-out at storage-tier speed. Empty disables L2; CRIU
	// dumps stay node-pinned on L1 hostpath.
	flag.StringVar(&config.L2.StorageClass, "l2-storage-class", os.Getenv("NVSNAP_L2_STORAGE_CLASS"),
		"RWX StorageClass for per-capture PVCs (e.g. hyperdisk-ml). Empty disables L2; CRIU dumps stay node-pinned on L1 hostpath.")
	flag.StringVar(&config.L2.SnapshotClass, "l2-snapshot-class", os.Getenv("NVSNAP_L2_SNAPSHOT_CLASS"),
		"VolumeSnapshotClass for rwx-<hash> → rox-<hash> transition (e.g. csi-gce-pd-snapshot-class). Required when --l2-storage-class is set.")
	flag.StringVar(&config.L2.Namespace, "l2-namespace", os.Getenv("NVSNAP_L2_NAMESPACE"),
		"Namespace where per-capture PVCs, snapshots, Jobs, and Leases are created. Defaults to nvsnap-system.")
	flag.StringVar(&config.L2.WriterImage, "l2-writer-image", os.Getenv("NVSNAP_L2_WRITER_IMAGE"),
		"Image for the capture-write writer Job (typically same as the running agent image).")
	flag.StringVar(&config.L2.WriterPullSecret, "l2-writer-pull-secret", os.Getenv("NVSNAP_L2_WRITER_PULL_SECRET"),
		"imagePullSecret name for the mount-holder pod (created by operators in the workload namespace). Defaults to nvsnap-agent-pull; set to '-' to disable.")

	// Rails tier of the restore fetch (internal/agent/rails_fetch.go).
	flag.StringVar(&config.Rails.Image, "rails-image", os.Getenv("NVSNAP_RAILS_IMAGE"),
		"nvstor-peer image, pinned by digest, for checkpoint copies between nodes over their RDMA NICs. Empty disables the rails tier.")
	flag.StringVar(&config.Rails.Namespace, "rails-namespace", os.Getenv("NVSNAP_RAILS_NAMESPACE"),
		"Namespace of the rails serve and fetch pods, their ResourceClaimTemplate and Secret. Defaults to nvsnap-system.")
	flag.StringVar(&config.Rails.ClaimTemplate, "rails-claim-template", "nvsnap-rails",
		"ResourceClaimTemplate that claims every RDMA NIC of a node.")
	flag.StringVar(&config.Rails.SecretName, "rails-secret", "nvsnap-rails",
		"Secret whose key \"secret\" the rails pods present to each other.")
	railsPullSecrets := flag.String("rails-pull-secrets", "", "Comma-separated imagePullSecret names for the rails pods.")
	flag.IntVar(&config.Rails.Port, "rails-port", 0, "Bootstrap port of the rails serve pods (0: 9890).")
	flag.IntVar(&config.Rails.Connections, "rails-connections", 0, "Parallel connections of a rails fetch (0: 32).")
	flag.IntVar(&config.Rails.MaxSources, "rails-max-sources", 0, "Most source nodes one rails fetch reads from (0: 2).")
	flag.StringVar(&config.Rails.MinSize, "rails-min-size", "",
		"Smallest checkpoint copied over the rails, as a quantity (empty: 16Gi); a smaller one goes to the HTTP peers.")
	flag.IntVar(&config.Rails.ServeMaxFetchers, "rails-serve-max-fetchers", 0,
		"Fetches a node's rails serve pod serves at once (0: 4).")
	flag.StringVar(&config.Rails.ServeCPU, "rails-serve-cpu", "16", "CPU request and limit of a rails serve pod.")
	flag.StringVar(&config.Rails.ServeMemory, "rails-serve-memory", "32Gi", "Memory request and limit of a rails serve pod.")
	flag.StringVar(&config.Rails.FetchCPU, "rails-fetch-cpu", "32", "CPU request and limit of a rails fetch pod.")
	flag.StringVar(&config.Rails.FetchMemory, "rails-fetch-memory", "64Gi", "Memory request and limit of a rails fetch pod.")
	flag.StringVar(&config.Rails.NICMode, "rails-nic-mode", "claim",
		"How a rails pod gets its node's RDMA NICs: claim (every NIC, through DRA), host (none claimed; the --rails-devices in the host's network namespace) or resource (the device-plugin --rails-nic-resource, up to --rails-nic-count of the node's free ones).")
	flag.StringVar(&config.Rails.NICResource, "rails-nic-resource", "",
		"Extended resource of a node's RDMA NICs (nvidia.com/mlnxnics), with --rails-nic-mode=resource.")
	flag.IntVar(&config.Rails.NICCount, "rails-nic-count", 0,
		"Most NICs a rails pod requests with --rails-nic-mode=resource; it takes the node's free ones, at least one.")
	flag.StringVar(&config.Rails.NICNetwork, "rails-nic-network", "",
		"Network attachment (namespace/name) named once per NIC in a rails pod's k8s.v1.cni.cncf.io/networks annotation, with --rails-nic-mode=resource.")
	flag.StringVar(&config.Rails.SecretFile, "rails-secret-file", "",
		"File holding the rails secret, for the nvstor-peer processes started in pods' namespaces (with --rails-tools-dir).")
	flag.IntVar(&config.Rails.PodServeMax, "rails-pod-serve-max", 0, "Most checkpoints one node serves from pods' NICs at once (0: 2).")
	flag.IntVar(&config.Rails.PodFetchMax, "rails-pod-fetch-max", 0, "Most copies one node runs over pods' NICs at once (0: 2).")
	flag.StringVar(&config.Rails.ToolsDir, "rails-tools-dir", "",
		"Directory shared with the agent pod's rails-tools container (nvstor-peer image). With --rails-nic-mode=resource, copies run over the NICs pods already hold (the restoring pod's, and a source pod's of the checkpoint's tenant scope) whenever it is set; without it, over the rails pods.")
	// The agent's own pod, for copies over pods' NICs (downward API).
	config.Rails.AgentPod = os.Getenv("POD_NAME")
	config.Rails.AgentPodNamespace = os.Getenv("POD_NAMESPACE")
	config.Rails.AgentPodUID = os.Getenv("POD_UID")
	flag.StringVar(&config.Rails.Devices, "rails-devices", "",
		"nvstor-peer --devices: all, netns, or comma-separated RDMA device names (empty: all when claiming, netns on host or device-plugin NICs).")
	flag.IntVar(&config.Rails.KeepFreePercent, "rails-keep-free-percent", 0,
		"Share of the checkpoint filesystem a rails copy must leave free (0: 10).")

	// Data on the image filesystem guard (internal/agent/data_fs_guard.go).
	// The chart sets these through the environment, not flags, so that an
	// older agent image, which has no such flags, ignores them instead of
	// exiting on an unknown flag.
	fsEnv := dataFSEnvDefaults()
	imageStorageDir := flag.String("image-storage-dir", fsEnv.imageStorage,
		"Host path of the container runtime's image storage (containerd root, or /var/lib/containers/storage on CRI-O); env NVSNAP_IMAGE_STORAGE_DIR. The agent does not run while a data directory shares its filesystem, unless that is also the kubelet's.")
	kubeletRootDir := flag.String("kubelet-root-dir", fsEnv.kubeletRoot,
		"Host path of the kubelet's root directory; env NVSNAP_KUBELET_ROOT_DIR. Data on the image filesystem is accepted when the kubelet's filesystem is that one too (one disk for both).")
	hostRootDir := flag.String("host-root", "/host",
		"Where the host's / is mounted in the agent container; the image storage and kubelet root are read under it, their symlinks resolved within it.")
	allowDataOnImageFS := flag.Bool("allow-data-on-image-fs", fsEnv.allow,
		"Run even if nvsnap data is on the container runtime's image filesystem; env NVSNAP_ALLOW_DATA_ON_IMAGE_FS=true. For dev setups only: filling that filesystem puts the node in DiskPressure, which evicts the agent.")

	flag.Parse()
	for _, s := range strings.Split(*railsPullSecrets, ",") {
		if s = strings.TrimSpace(s); s != "" {
			config.Rails.PullSecrets = append(config.Rails.PullSecrets, s)
		}
	}
	if config.Rails.Namespace == "" {
		config.Rails.Namespace = "nvsnap-system"
	}
	if err := config.Rails.Validate(); err != nil {
		logrus.WithError(err).Fatal("invalid rails configuration")
	}
	agent.KubeClientQPS = float32(*kubeQPS)
	if raw := os.Getenv("NVSNAP_CRIU_CAPTURE_OPT_IN"); raw != "" {
		if err := json.Unmarshal([]byte(raw), &config.CaptureOptIn); err != nil {
			fmt.Fprintln(os.Stderr, "NVSNAP_CRIU_CAPTURE_OPT_IN is not a valid opt-in list; ignoring it:", err)
			config.CaptureOptIn = nil
		}
	}

	// Fail startup on a bad mode rather than falling back to disabled: an
	// operator who typo'd --auth-mode should hear about it now, not discover
	// months later that the API was open the whole time.
	var authErr error
	if config.AuthMode, authErr = agent.ParseAuthMode(authMode); authErr != nil {
		logrus.WithError(authErr).Fatal("invalid --auth-mode")
	}
	config.AuthToken = os.Getenv("NVSNAP_AGENT_TOKEN")
	if config.AuthMode != agent.AuthDisabled && config.AuthToken == "" {
		logrus.Fatalf("--auth-mode=%s requires NVSNAP_AGENT_TOKEN to be set", config.AuthMode)
	}

	config.RootfsCapture.WarmupDelay = time.Duration(rootfsWarmupSec) * time.Second
	for _, b := range strings.Split(replicationPeerBuckets, ",") {
		if b = strings.TrimSpace(b); b != "" {
			config.Replication.ObjectStore.PeerBuckets = append(config.Replication.ObjectStore.PeerBuckets, b)
		}
	}

	// Auto-detect node name from hostname if not provided
	if config.NodeName == "" {
		hostname, err := os.Hostname()
		if err == nil {
			config.NodeName = hostname
		}
	}

	log := logrus.New()
	log.SetFormatter(&logrus.TextFormatter{FullTimestamp: true})
	// v0.0.88 instrumentation: confirm at boot whether prewarm is enabled.
	log.WithField("prewarm", config.Prewarm).Info("nvsnap-agent config: page-cache prewarm")

	// Pod holds are recorded where a data root move cannot hide them, and
	// recovered from earlier checkpoint directories too (env only, so an
	// older image ignores them).
	configurePodHolds(&config, os.Getenv, log.WithField("subsys", "pod-hold"))

	// Before anything writes data: refuse to run with the data on the
	// runtime's image filesystem. A blocked agent stays alive and not
	// ready, so the pod shows why instead of restarting in a loop.
	fsCheck := agent.DataFSCheck{
		DataDirs:     config.DataDirs(),
		ImageStorage: agent.ImageStorageCandidates(*imageStorageDir),
		KubeletRoot:  *kubeletRootDir,
		HostRoot:     *hostRootDir,
		Allow:        *allowDataOnImageFS,
	}
	verdict := agent.CheckDataFS(fsCheck)
	agent.ReportDataFS(verdict, fsCheck, log.WithField("subsys", "data-fs"))
	agent.ReportDataFSSizes(fsCheck, log.WithField("subsys", "data-fs"))
	if !verdict.Ready {
		ctx, cancel := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
		defer cancel()
		kc := recordDataFSBlocked(ctx, config.NodeName, verdict, log.WithField("subsys", "data-fs"))
		if err := runDataFSBlocked(ctx, config, verdict, kc, log.WithField("subsys", "data-fs"), agent.ServeDataFSBlocked); err != nil {
			log.WithError(err).Fatal("data filesystem guard: serving probes failed")
		}
		return
	}

	a, err := agent.New(config)
	if err != nil {
		log.WithError(err).Fatal("Failed to create agent")
	}
	defer func() { _ = a.Close() }()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// Handle shutdown signals
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-sigCh
		log.Info("Shutting down...")
		cancel()
	}()

	if err := a.Run(ctx); err != nil {
		log.WithError(err).Fatal("Agent failed")
	}
}

// runDataFSBlocked runs a blocked agent: first it releases what an earlier
// run held (frozen pods, cut-short dumps), then it serves the probes and
// /metrics until ctx ends. It starts nothing new.
func runDataFSBlocked(ctx context.Context, cfg agent.Config, v agent.DataFSVerdict, kc kubernetes.Interface,
	log *logrus.Entry, serve func(context.Context, string, agent.DataFSVerdict) error) error {
	agent.RecoverWhileBlocked(ctx, cfg, kc, log)
	return serve(ctx, cfg.ListenAddr, v)
}

// recordDataFSBlocked records the guard's refusal as a Warning Event on the
// node (agent.RecordDataFSBlockedEvent), best effort: a failure is logged
// and the agent still serves its probes and /metrics. It returns the client
// it made, nil when it could not make one.
func recordDataFSBlocked(ctx context.Context, node string, v agent.DataFSVerdict, log logrus.FieldLogger) kubernetes.Interface {
	cfg, err := rest.InClusterConfig()
	if err != nil {
		log.WithError(err).Warn("data filesystem guard: no in-cluster config; node event not recorded")
		return nil
	}
	kc, err := kubernetes.NewForConfig(cfg)
	if err != nil {
		log.WithError(err).Warn("data filesystem guard: no Kubernetes client; node event not recorded")
		return nil
	}
	ectx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	if err := agent.RecordDataFSBlockedEvent(ectx, kc, node, v); err != nil {
		log.WithError(err).Warn("data filesystem guard: node event not recorded")
		return kc
	}
	log.Info("data filesystem guard: recorded Warning event NvsnapDataOnImageFS on the node")
	return kc
}

// dataFSEnv is the data filesystem guard's settings from the environment,
// the defaults of its flags.
type dataFSEnv struct {
	imageStorage, kubeletRoot string
	allow                     bool
}

func dataFSEnvDefaults() dataFSEnv {
	return dataFSEnv{
		imageStorage: envOr("NVSNAP_IMAGE_STORAGE_DIR", "/var/lib/containerd"),
		kubeletRoot:  envOr("NVSNAP_KUBELET_ROOT_DIR", "/var/lib/kubelet"),
		allow:        os.Getenv("NVSNAP_ALLOW_DATA_ON_IMAGE_FS") == "true",
	}
}

// envOr returns the environment variable key, or def when it is unset or
// empty.
func envOr(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

// parseDurationEnv reads a Go duration string (e.g. "60s") from env key,
// returning 0 if unset or unparseable. Used as the default for the
// --replication-poll-interval flag so the env var can configure it directly.
func parseDurationEnv(key string) time.Duration {
	if v := os.Getenv(key); v != "" {
		if d, err := time.ParseDuration(v); err == nil {
			return d
		}
	}
	return 0
}

// configurePodHolds sets where the records startup recovery reads are
// kept (pod holds, capture markers), and the earlier checkpoint
// directories, from the chart's env.
func configurePodHolds(cfg *agent.Config, getenv func(string) string, log *logrus.Entry) {
	cfg.RecordDir, cfg.PreviousCheckpointDirs = agent.RecordDirs(
		getenv("NVSNAP_RECORD_DIR"), getenv("NVSNAP_PREVIOUS_CHECKPOINT_DIRS"), log)
}
