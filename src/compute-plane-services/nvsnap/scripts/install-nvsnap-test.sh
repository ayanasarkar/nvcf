#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Test of scripts/install-nvsnap.sh's chart preflight, against a fake helm
# and kubectl: any render failure stops the script before it touches the
# cluster (no kubectl call beyond the client version), and a good render
# goes on to the cluster checks.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$HERE/install-nvsnap.sh"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fails=0
ok() { echo "ok: $*"; }
bad() { echo "FAIL: $*" >&2; fails=$((fails + 1)); }

mkdir -p "$T/bin"
cat >"$T/bin/helm" <<'H'
#!/usr/bin/env bash
case "$1" in
  version) echo v3.14.0 ;;
  template)
    case "${FAKE_RENDER:-ok}" in
      ok) echo "kind: DaemonSet" ;;
      deps) echo 'Error: found in Chart.yaml, but missing in charts/ directory: cert-manager' >&2; exit 1 ;;
      dataroot) echo 'Error: execution error: agent.dataRoot is required' >&2; exit 1 ;;
    esac ;;
  *) echo "unexpected helm $*" >&2; exit 1 ;;
esac
H
cat >"$T/bin/kubectl" <<K
#!/usr/bin/env bash
echo "\$*" >>"$T/kubectl-calls"
case "\$1" in
  version) echo "gitVersion: v1.31.0" ;;
  *) exit 1 ;;   # no cluster
esac
K
chmod +x "$T/bin/helm" "$T/bin/kubectl"
export PATH="$T/bin:$PATH"

cluster_calls() { grep -vc '^version' "$T/kubectl-calls" 2>/dev/null || true; }

for mode in deps dataroot; do
  rm -f "$T/kubectl-calls"
  if out=$(FAKE_RENDER=$mode "$SCRIPT" --data-root /var/lib/kubelet/nvsnap 2>&1); then
    bad "$mode: render failure did not stop the script"
  else ok "$mode: render failure stops the script"; fi
  [ "$(cluster_calls)" = 0 ] && ok "$mode: no cluster call" || bad "$mode: touched the cluster: $(cat "$T/kubectl-calls")"
  grep -q 'ERROR' <<<"$out" || bad "$mode: no error shown: $out"
done
grep -q 'helm dependency build' <<<"$(FAKE_RENDER=deps "$SCRIPT" --data-root /x 2>&1 || true)" \
  && ok "deps: suggests helm dependency build" || bad "deps: no hint to build the chart dependencies"

rm -f "$T/kubectl-calls"
out=$(FAKE_RENDER=ok "$SCRIPT" --data-root /var/lib/kubelet/nvsnap 2>&1 || true)
grep -q 'cannot reach cluster' <<<"$out" && ok "a good render goes on to the cluster checks" \
  || bad "good render did not reach the cluster checks: $out"

[ "$fails" -eq 0 ] || { echo "$fails failure(s)" >&2; exit 1; }
echo "OK — install-nvsnap preflight checks passed"
