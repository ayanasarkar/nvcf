# NvSnap

**Start GPU inference pods warm.** NvSnap captures a running inference instance, its processes and GPU memory across
every pod and node, and restores it into new pods. A scale-up resumes a warm engine instead of downloading the model and
starting the engine again. It works on unmodified inference images.

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

## Results

| Workload | GPUs | Cold start | With NvSnap | Faster |
|---|---|---:|---:|---:|
| Kimi K3.1 Pro, 1.56 TB, Dynamo + vLLM | 4 pods × 4 GB300 | 45 min | 5 min ¹ | **9×** |
| Disaggregated vLLM prefill worker, NIXL over RDMA | 1 GB300 | 131 s | 28 s | **4.7×** |
| Qwen3-235B FP8, vLLM, 2 nodes (cache restore) | 2 × 8 H100 | 870 s | 367 s | **2.4×** |

¹ Cold start and restore were measured on two clusters with the same workload. How each was measured, and the raw
data: [BENCHMARKS.md](docs/BENCHMARKS.md).

## How it works

- **GPU checkpoint/restore** (`agent.captureMethod: criu`): CRIU saves the processes, and
  [gpushare](docs/design/GPUSHARE.md), a library the webhook preloads, saves their GPU memory. The restored engine
  resumes where it was. Pods of one engine (a LeaderWorkerSet, Grove group or multi-node StatefulSet) are captured and
  restored together, on request (`nvsnap.io/criu-capture: "true"` or `agent.criuCaptureOptIn`).
- **Cache restore** (`cachedir`, the chart default, and the fallback when checkpoint/restore cannot serve a
  configuration): the model and the engine's compile caches are captured; the engine starts again but skips the download
  and most compilation.
- Three components: a node **agent** (DaemonSet) captures and restores; an admission **webhook**, served by the agent,
  prepares pods; a **server** keeps the checkpoint catalog, a REST API and a web UI.

What your workload needs, and what is refused: [SUPPORT.md](docs/SUPPORT.md). Design: [ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quickstart

Needs: GPU nodes with NVIDIA driver 610 or later (the same major on every node), containerd or CRI-O, `kubectl`, `helm` 3.

```bash
kubectl create namespace nvsnap-system
kubectl create secret docker-registry nvsnap-pull-secret --namespace=nvsnap-system \
  --docker-server=nvcr.io --docker-username='$oauthtoken' --docker-password='<NGC_API_KEY>'
helm dependency build deploy/helm/nvsnap
helm install nvsnap deploy/helm/nvsnap --namespace nvsnap-system --set agent.image.tag=<release> \
  --set agent.dataRoot=<directory on the nodes>   # docs/operate/INSTALL.md, Node data paths
kubectl -n nvsnap-system rollout status ds/nvsnap-agent
```

Set `agent.image.tag` to a release: the chart's default image is older than every build in the benchmarks. Options and
troubleshooting: [INSTALL.md](docs/operate/INSTALL.md). Try it: `./scripts/test-e2e.sh vllm-small`.

## Security

The agent runs privileged with `hostPID`: it enters workload namespaces to capture and restore them. Workload pods are
never made privileged. A checkpoint holds process memory, which may include tokens and request data, so a pod restores
only captures from its own tenant, and the agent API can require a token (`agent.auth.enabled`). Details:
[ARCHITECTURE.md §9](docs/ARCHITECTURE.md#9-security-model).

## Documentation

- [docs/](docs/README.md): every document
- [INSTALL.md](docs/operate/INSTALL.md) · [RUNBOOK.md](docs/operate/RUNBOOK.md) · [METRICS.md](docs/operate/METRICS.md): run it
- [SUPPORT.md](docs/SUPPORT.md) · [BENCHMARKS.md](docs/BENCHMARKS.md): what works, and how fast
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) · [GLOSSARY.md](docs/GLOSSARY.md) · [REFERENCE.md](docs/REFERENCE.md): how it works
- REST API: [`internal/server/openapi.yaml`](internal/server/openapi.yaml)
- [CONTRIBUTING.md](CONTRIBUTING.md) · [DEVELOPING.md](docs/operate/DEVELOPING.md): build and change it

## License

Apache 2.0, see [LICENSE](LICENSE). Forked third-party components keep their licenses, see [NOTICE](NOTICE).
