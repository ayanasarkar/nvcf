#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Test of scripts/nvsnap-data-cleanup.sh against a fake kubectl and a fake
# host tree. No nvsnap record shows that an entry of an old directory was
# made by nvsnap and is used by nothing, so the script removes nothing, with
# or without --apply. It reports each entry and its size for the operator
# (RUNBOOK.md, "Old data directories after a move").
# Run: scripts/nvsnap-data-cleanup-test.sh (CI: .github/workflows/nvsnap-chart.yml)

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$HERE/nvsnap-data-cleanup.sh"
[ -x "$SCRIPT" ] || { echo "FAIL: $SCRIPT missing or not executable" >&2; exit 1; }
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fails=0
ok() { echo "ok: $*"; }
bad() { echo "FAIL: $*" >&2; fails=$((fails + 1)); }
HOST="$T/host"
OLD=/var/lib/containerd
CK=$OLD/nvsnap-checkpoints
exists() { [ -e "$HOST$1" ] || [ -L "$HOST$1" ]; }
expect_kept() { if exists "$1"; then ok "kept $(printf %q "$1")"; else bad "removed $(printf %q "$1")"; fi; }
ckpt() { mkdir -p "$HOST$CK/$1"; echo '{"id": "'"$1"'"}' >"$HOST$CK/$1/metadata.json"; printf 'w-%s\n' "$1" >"$HOST$CK/$1/weights.bin"; }

build_host() {
  rm -rf "$HOST"
  mkdir -p "$HOST$CK/gpushare-pods/uid-old" "$HOST$OLD/nvsnap-cache/hash-a/tree" "$HOST/srv" "$HOST/etc/x" "$HOST/proc/1"
  echo "22 1 259:1 / / rw - ext4 /dev/nvme0n1p1 rw" >"$HOST/proc/1/mountinfo"
  ckpt ckpt-orphan; ckpt ckpt-served
  # A vendor directory with its own metadata.json, unrelated to nvsnap.
  mkdir -p "$HOST$CK/vendor-model"; echo '{"vendor": "acme", "format": "gguf"}' >"$HOST$CK/vendor-model/metadata.json"
  echo '{}' >"$HOST$OLD/nvsnap-cache/hash-a/metadata.json"
}
# An unannotated serving pod mounts ckpt-served through a stable symlink.
write_pods() {
  cat >"$T/pods.json" <<EOF
{"items": [
 {"metadata": {"namespace": "fn", "name": "serving"},
  "spec": {"nodeName": "n1", "volumes": [{"name": "m", "hostPath": {"path": "/srv/model"}}]}}
]}
EOF
  echo '{"items": []}' >"$T/records.json"
}
mkdir -p "$T/bin"
cat >"$T/bin/kubectl" <<EOF
#!/usr/bin/env bash
case "\$1 \$2" in
  "get pods") cat "$T/pods.json" ;;
  "get configmaps") cat "$T/records.json" ;;
  debug*)
    echo "\$*" >>"$T/debug-args"
    while [ "\$1" != "--" ]; do shift; done; shift
    NVSNAP_HOST_ROOT="$HOST" "\$@"; exit 0 ;;
  *) echo "unexpected kubectl \$*" >&2; exit 1 ;;
esac
EOF
chmod +x "$T/bin/kubectl"
export PATH="$T/bin:$PATH"
run() { "$SCRIPT" --node n1 --image nvcr.io/example/nvsnap-agent:v1 "$@" 2>&1; }
ALL=("$CK/ckpt-orphan" "$CK/ckpt-served" "$CK/vendor-model/metadata.json" "$CK/gpushare-pods/uid-old" "$OLD/nvsnap-cache/hash-a/tree")

# Tenth pass: an unannotated pod reads its weights through a stable
# symlink to a checkpoint; after --apply it still can, and a vendor
# directory with its own metadata.json is kept.
build_host; write_pods
ln -s "..$CK/ckpt-served" "$HOST/srv/model"   # relative: resolves inside the fake host
out=$(run --apply --old-dir "$CK" --old-dir "$OLD/nvsnap-cache") || bad "apply failed: $out"
if [ "$(cat "$HOST/srv/model/weights.bin" 2>&1)" = "w-ckpt-served" ]; then ok "the serving pod still reads its weights"
else bad "the serving pod lost its weights"; fi
for p in "${ALL[@]}"; do expect_kept "$p"; done
grep -q "nothing removed" <<<"$out" && ok "says nothing was removed" || bad "no statement that nothing was removed: $out"
grep -q "$CK/ckpt-orphan" <<<"$out" && ok "reports the entries" || bad "entries not reported: $out"
grep -q "RUNBOOK" <<<"$out" && ok "points to the RUNBOOK" || bad "no RUNBOOK pointer: $out"

# A size du cannot fully measure (an unreadable subtree) is reported as
# unknown, never as a partial total.
if [ "$(id -u)" != 0 ]; then
  build_host; write_pods
  mkdir -p "$HOST$CK/ckpt-orphan/locked"; head -c 70000 /dev/zero >"$HOST$CK/ckpt-orphan/locked/blob"
  chmod 000 "$HOST$CK/ckpt-orphan/locked"
  out=$(run --old-dir "$CK") || bad "listing failed: $out"
  chmod 755 "$HOST$CK/ckpt-orphan/locked"
  if grep -q "unknown.*$CK/ckpt-orphan\$" <<<"$out" && grep -q "$CK (total unknown" <<<"$out"; then
    ok "a partial size is reported as unknown"
  else bad "a partial size was reported as complete: $out"; fi
fi

# Ninth pass, item 6, live model weights: `current` retargeted after a pod
# mounted what it selected; the weights still read back through the
# existing reference (a held working directory: no unprivileged mount here,
# or a real bind mount where unshare -rm works).
build_host; write_pods
W=$OLD/nvsnap-model-cache
mkdir -p "$HOST$W/rev-1" "$HOST$W/rev-2" "$HOST/srv/mnt"
printf 'weights-v1\n' >"$HOST$W/rev-1/model.safetensors"; printf 'weights-v2\n' >"$HOST$W/rev-2/model.safetensors"
echo '{}' >"$HOST$W/rev-1/metadata.json"
ln -s "$W/rev-1" "$HOST$W/current"
if unshare -rm true 2>/dev/null; then
  got=$(unshare -rm bash -c 'mount --bind "$1" "$2" || exit 9
    ln -sfn "$3" "$4"
    "$5" --node n1 --image nvcr.io/example/nvsnap-agent:v1 --apply --old-dir "$6" >/dev/null 2>&1 || echo "apply failed" >&2
    cat "$2/model.safetensors"' sh "$HOST$W/rev-1" "$HOST/srv/mnt" "$W/rev-2" "$HOST$W/current" "$SCRIPT" "$W" 2>&1) || true
  how="a bind mount"
else
  (cd "$HOST$W/rev-1" && exec sleep 300) & holder=$!
  sleep 0.2
  ln -sfn "$W/rev-2" "$HOST$W/current"
  run --apply --old-dir "$W" >/dev/null || bad "live weights: apply failed"
  got=$(cat "/proc/$holder/cwd/model.safetensors" 2>&1) || true
  kill "$holder" 2>/dev/null; wait "$holder" 2>/dev/null || true
  how="a held working directory (no unprivileged mount here)"
fi
if [ "$got" = weights-v1 ]; then ok "live weights: read back through $how after the retarget and cleanup"
else bad "live weights: through $how, got $(printf %q "$got") instead of weights-v1"; fi

# Hostile names are kept and reported without printing them raw.
for n in "$(printf '\tckpt-tab')" "$(printf 'ckpt\nnewline')"; do
  build_host; write_pods; ckpt "$n"
  out=$(run --apply --old-dir "$CK") || bad "apply failed with name $(printf %q "$n"): $out"
  expect_kept "$CK/$n/metadata.json"
  grep -q "control character" <<<"$out" && ok "reports a control-character name" || bad "name $(printf %q "$n") not reported: $out"
done

# Only nvsnap data directories are listed.
build_host; write_pods
for d in / /etc /var/lib /var/lib/containerd "$OLD/." /var/lib/containers/storage relative/nvsnap-cache; do
  if out=$(run --old-dir "$d"); then bad "accepted --old-dir $d: $out"; else ok "refuses --old-dir $d"; fi
done
if "$SCRIPT" --node n1 --old-dir "$CK" >/dev/null 2>&1; then bad "ran without --image"; else ok "requires --image"; fi

[ "$fails" -eq 0 ] || { echo "$fails failure(s)" >&2; exit 1; }
echo "OK — nvsnap-data-cleanup checks passed"
