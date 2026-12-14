# Tunnel Transport Selection

Source: Stargate/pylon tunnel protocol implementation and Kubernetes routing constraints.

Stargate proxies supported OpenAI-compatible requests over an established QUIC
connection. Set the same protocol on Stargate and pylon:

```text
--tunnel-protocol=raw-quic|http3|webtransport
```

`raw-quic` is the default. The legacy `custom` and `custom-quic` spellings are
rejected.

Select connection direction separately on both binaries:

```text
--backend-connectivity=direct|reverse
```

Use `direct` for Edge deployments where Stargate can reach pylon's advertised
QUIC listener. Use `reverse` where pylon must dial a Stargate reverse listener.

## Matrix

| Protocol | Shape | Use when | Load balancer |
| --- | --- | --- | --- |
| `raw-quic` | Raw QUIC bidi streams with Stargate frames. | You own both endpoints and want the simplest L4 path. | L4 UDP passthrough or `stargate-k8s-router` in Raw QUIC mode. |
| `http3` | One HTTP/3 request stream per request. | Direct H3 experiments or reverse tunnels that still stay L4. | L4 UDP passthrough. |
| `webtransport` | H3 CONNECT session plus WebTransport bidi streams. | Reverse tunnels must pass through an H3/WebTransport-aware hop. | L4 passthrough or `stargate-k8s-router` in WebTransport mode. |

## Rules

- Gateway traffic never selects the tunnel protocol. It always calls the HTTP
  proxy.
- `--backend-connectivity` must describe the same topology on Stargate and
  pylon. Stargate rejects reverse-listener options in direct mode and requires
  a reverse listener in reverse mode.
- Direct backends advertise `quic://...`.
- Reverse-tunnel backends advertise upstream HTTP URL and set
  `reverse_tunnel=true`.
- Stargate opens one fresh request stream per proxied request.
- Each request holds its stream on every tunnel hop until it finishes. pylon's
  reverse-tunnel connection and every relay's upstream connection to Stargate
  (`stargate-k8s-router` and the development peer relay) allow 16,384
  concurrent streams; listeners keep the QUIC default of 100.
- Upgrade pylon before `stargate-k8s-router` when either limit changes. A
  router that accepts more streams than pylon holds requests at the router,
  where routing no longer counts them.
- `--direct-quic-connections` controls direct backend connection-set size and
  defaults to `1`.
- Stargate's reverse listener sends a QUIC keep-alive every
  `--reverse-tunnel-keep-alive-interval-ms` (default `5000`) and closes a
  tunnel that stays silent for `--reverse-tunnel-max-idle-timeout-ms` (default
  `15000`). QUIC uses the lower idle timeout of the two peers, so Stargate
  notices a pylon that disappears without closing its tunnel after about that
  timeout. It is not a strict deadline: the first ack-eliciting packet Stargate
  sends after the pylon's last packet, such as a keep-alive, restarts the idle
  timer, so detection can take up to one keep-alive interval longer (about 20 s
  with the defaults when nothing else crosses the tunnel). Behind `stargate-k8s-router`, these settings cover the router to
  Stargate connection; the pylon to router connection keeps the router's
  `--relay-idle-timeout-ms` and `--relay-keep-alive-ms`.
- These Stargate flags do not change the pylon to router connection. That
  connection uses the router's relay settings, which default to a 15 s idle
  timeout and a 5 s keep-alive on both router legs. The lower idle timeout of
  router and pylon applies, so the router notices a pylon that disappears
  without closing its tunnel after about 15 to 20 s, then closes its Stargate
  connection. See the router liveness paragraph under Kubernetes.
- When an installed reverse tunnel closes, Stargate removes its pylon from
  routing at once and logs `reverse tunnel closed; removed from routing`. It
  does not wait for the next registration update or the registration idle
  timeout. The pylon's registration stays open, and the pylon's update after
  it reconnects restores its routes. The close handler's warn log carries the
  close reason. Behind `stargate-k8s-router`, the reason is the router's close
  of the Stargate connection, not the original pylon failure.
- `stargate_reverse_tunnel_closes_total` counts installed reverse tunnels that
  closed by peer close or timeout while their registration held them. It does
  not count a tunnel that Stargate closes itself: at shutdown, or when the
  HTTP/3 layer of an `http3` tunnel closes it after a protocol error from the
  pylon. Stargate still removes the pylon from routing
  in that last case.

## Kubernetes

Backend-facing choices:

- Edge/direct: no tunnel router is required; Stargate connects to each pylon's
  reachable `quic://` pod URL.
- Cloud/reverse default: `raw-quic` with `stargate-k8s-router`.
- WebTransport: run `stargate-k8s-router --tunnel-protocol=webtransport`.
- Plain `http3` reverse tunnels are valid only on controlled L4 paths.

`stargate-k8s-router` routes backend gRPC by HTTP/2 authority in every mode.
Its UDP listener is deliberately single-mode: `raw-quic` relays QUIC streams by
SNI, while `webtransport` terminates the downstream H3 extended CONNECT,
opens an upstream H3 extended CONNECT to the selected Stargate pod, and bridges
WebTransport bidirectional streams. It rewrites the upstream session ID in each
bridged stream's prelude to the downstream session ID. The router rejects
`--tunnel-protocol=http3`; that protocol has no router-mediated mode.

WebTransport target selection is snapshotted from the downstream SNI before the
router awaits the upstream connection. A later EndpointSlice removal prevents
new sessions from targeting that pod but does not reassign an existing session.
The router preserves CONNECT request headers and propagates a non-success
upstream CONNECT status to the downstream pylon.

The two TLS hops can use independent material in both Raw QUIC and WebTransport
modes. `--tls-cert-path` and `--tls-key-path` identify the router to pylon, while
`--upstream-tls-cert-path` (or `STARGATE_UPSTREAM_TLS_CERT_PATH`) is the trust
anchor used to verify Stargate. `--quic-insecure` disables only upstream
verification. Raw QUIC retains the serving certificate as a compatibility
fallback when no dedicated upstream trust bundle is configured. Configure the
dedicated bundle so serving-certificate rotation does not also change outbound
trust. WebTransport requires the dedicated upstream trust bundle when
verification is enabled.

The router applies one QUIC liveness setting to both legs of a relayed tunnel,
pylon to router and router to Stargate, in Raw QUIC and WebTransport modes.
It sends a keep-alive after `--relay-keep-alive-ms` (default `5000`) without
other traffic and closes a leg that stays silent for `--relay-idle-timeout-ms`
(default `15000`). When one leg closes, the router closes the other, and
Stargate removes that connection from the pylon's tunnel set and removes the
pylon from routing at once. The pylon's update after it reconnects restores
its routes. A pylon that still answers QUIC but stalls
requests keeps its tunnel. QUIC uses the lower idle timeout of the two peers,
so the bound holds for pylon and Stargate releases that keep the 30 s QUIC
library default.
It is not a strict deadline: the first packet the router sends after the last
one it received restarts the timer, and QUIC never times out sooner than three
probe timeouts. On a normal path, detection takes about 15 to 20 s with the
defaults. When only `--relay-keep-alive-ms` is set, the idle timeout is the
larger of `15000` and three keep-alive intervals. An explicit
`--relay-idle-timeout-ms` must stay above `--relay-keep-alive-ms`. Earlier
routers default the keep-alive to `10000`, so an idle-only override of `10000`
or less needs an explicit keep-alive below it to survive a rollback.

On GKE internal LoadBalancer Services, expose backend-facing gRPC/TCP and
Raw QUIC/UDP with separate single-protocol Services. The active-development
GKE overlay uses the Terraform-managed shared internal VIP
`ip-us-central1-stargate-backend` (`10.69.170.115`) with TCP `443` for gRPC
registration/watch and UDP `8080` for Raw QUIC reverse tunnels.

Remote backend clusters that reach Stargate through split internal load
balancers should point pylon `--stargate-address` at the gRPC/TCP endpoint.
Stargate should set `--grpc-pylon-dial-addr` to the same gRPC/TCP endpoint so
`StargateInfo.grpc_pylon_dial_addr` tells pylon where to dial while
`advertise_addr` remains the per-pod gRPC authority/SNI routing identity.
Stargate should also set `--reverse-tunnel-pylon-dial-addr` to the QUIC/UDP
endpoint so `InferenceServerAck.reverse_tunnel_pylon_dial_addr` tells pylon
where to dial while `reverse_tunnel_target` remains the per-pod QUIC
SNI/routing identity.

When a reverse-tunnel dial address resolves to more than one socket address,
pylon and the WebTransport router try IPv4 candidates first for compatibility,
then IPv6 candidates, preserving DNS order within each family. They retry those
candidates sequentially and bind each QUIC client endpoint in the matching
address family. This is deterministic failover, not a racing Happy Eyeballs
strategy.

The local overlay mirrors the split with ClusterIP Services whose service ports
(`443` and `8080`) differ from the router pod ports (`50071` and `50072`).

### Development-Only Built-In Peer Relay

The built-in relay that sends backend gRPC and reverse-QUIC traffic from one
Stargate pod to another is a development test path, not a production transport
choice. `--enable-dev-peer-forwarding` is CLI-only and defaults to `false`; it
requires pod identity and DNS discovery, emits a startup warning, and must not
be present in production manifests. Use `stargate-k8s-router` or the applicable
L4/L7 path above for production backend traffic.

Frontend services are unaffected:

- `stargate-model-discovery`
- `stargate-proxy`

## Benchmark

Loopback transport comparison:

```bash
cargo run --release -p stargate-bench -- transport-bench \
  --requests 20000 \
  --concurrency 256 \
  --warmup-requests 1000 \
  --output-dir .bench-out/transport
```

Short runs are smoke tests. Use long, repeated runs and representative
load-balancers for performance claims.
