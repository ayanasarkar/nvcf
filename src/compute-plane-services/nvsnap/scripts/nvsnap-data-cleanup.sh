#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Report the node directories nvsnap used before its data moved (a new
# agent.dataRoot, or per-path keys removed): docs/operate/INSTALL.md,
# "Moving data". One node at a time.
#
# It removes nothing. A directory may be removed only on evidence from
# nvsnap's own records that nvsnap made it and that nothing uses it, and no
# such record exists for these directories: a metadata.json can be anyone's,
# and a pod can read a checkpoint through a symlink or a mount that names no
# nvsnap path. Paths, mounts and symlinks are not evidence that something is
# unused, so the script does not judge them. It lists each entry of each old
# directory with its size; the operator removes what they have checked by
# hand (RUNBOOK.md, "Old data directories after a move"). --apply is
# accepted and removes nothing, so scripts that pass it change nothing.
#
# Only nvsnap data directories are accepted: an --old-dir, once normalised,
# must be named nvsnap-* or be one of checkpoints, cache, staging, overlays,
# models, model-cache under a directory named nvsnap (the agent.dataRoot
# layout), or under a root given with --old-data-root (a previous dataRoot
# not named nvsnap; never a system, kubelet or runtime directory).
#
# The old directories are given, not assumed: read them from the previous
# release (helm get values nvsnap -n nvsnap-system --all --revision <n>,
# keys agent.hostPaths.{checkpoints,nvsnapCache,nvsnapStaging,nvsnapOverlays,
# nvsnapModels} and agent.nodeModelCache.root).
#
# Runs `kubectl debug node/<node>` with --image, which must have sh and du:
# use the nvsnap agent image from your registry (SRC-07), not a public one.
#
# Usage:
#   scripts/nvsnap-data-cleanup.sh --node <node> --image <registry>/nvsnap-agent:<tag> \
#     --old-dir /var/lib/containerd/nvsnap-checkpoints --old-dir /var/lib/containerd/nvsnap-cache
#
# Test: scripts/nvsnap-data-cleanup-test.sh

set -euo pipefail

NODE="" IMAGE=""
OLD_DIRS=() OLD_ROOTS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --node) NODE="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --old-dir) OLD_DIRS+=("$2"); shift 2 ;;
    --old-data-root) OLD_ROOTS+=("$2"); shift 2 ;;
    --apply) shift ;;  # removes nothing; see above
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$NODE" ]] || { echo "--node is required" >&2; exit 2; }
[[ -n "$IMAGE" ]] || { echo "--image is required (the nvsnap agent image from your registry)" >&2; exit 2; }
[[ ${#OLD_DIRS[@]} -gt 0 ]] || { echo "at least one --old-dir is required" >&2; exit 2; }

# Checks the old directories, prints them normalised.
# shellcheck disable=SC2016 # Python source, not shell
CHECK='
import os, re, sys

LAYOUT = {"checkpoints", "cache", "staging", "overlays", "models", "model-cache"}

def norm(p):
    p = re.sub("/+", "/", p)
    return os.path.normpath(p) if p else p

def within(a, b):  # a is b or lies under it
    return a == b or a.startswith(b.rstrip("/") + "/")

PROTECTED = ["/var/lib/kubelet", "/var/lib/containerd", "/var/lib/containers", "/etc", "/usr", "/boot",
             "/run", "/var/log", "/var/lib", "/var", "/opt", "/home", "/root", "/srv", "/tmp"]
old_roots = set()
for raw in filter(None, os.environ.get("NVSNAP_OLD_DATA_ROOTS", "").split("\n")):
    r = norm(raw)
    if not raw.startswith("/") or ".." in raw.split("/") or r == "/":
        sys.exit("refusing --old-data-root %s: not an absolute directory" % raw)
    if any(within(q, r) for q in PROTECTED) or any(within(r, q) for q in
            ("/var/lib/kubelet/pods", "/var/lib/containerd", "/var/lib/containers", "/proc", "/sys", "/dev", "/etc", "/usr", "/boot")):
        sys.exit("refusing --old-data-root %s: a system, kubelet or runtime directory" % raw)
    old_roots.add(r)
for raw in sys.argv[1:]:
    if not raw.startswith("/") or ".." in raw.split("/"):
        sys.exit("refusing --old-dir %s: not an absolute path without .." % raw)
    d = norm(raw)
    base, parent = os.path.basename(d), os.path.basename(os.path.dirname(d))
    if not ((base in LAYOUT and os.path.dirname(d) in old_roots) or base.startswith("nvsnap-")
            or (base in LAYOUT and parent == "nvsnap")):
        sys.exit("refusing --old-dir %s: not an nvsnap data directory (nvsnap-*, or nvsnap/<%s>)" % (raw, "|".join(sorted(LAYOUT))))
    if any(within(d, p) for p in ("/var/lib/kubelet/pods", "/proc", "/sys", "/dev")):
        sys.exit("refusing --old-dir %s" % raw)
    print(d)
'
for r in "${OLD_ROOTS[@]}"; do [[ "$r" != *$'\n'* ]] || { echo "refusing --old-data-root with a newline" >&2; exit 2; }; done
NVSNAP_OLD_DATA_ROOTS=$(printf '%s\n' "${OLD_ROOTS[@]}")
export NVSNAP_OLD_DATA_ROOTS
DIRS_OUT=$(python3 -c "$CHECK" "${OLD_DIRS[@]}")
mapfile -t DIRS <<<"$DIRS_OUT"

# On the node, with the host's / at $R: each old directory's entries and
# their sizes. Read only.
# shellcheck disable=SC2016 # expands on the node
LIST='
R=${NVSNAP_HOST_ROOT:-/host}
# du prints a partial total, and fails, on a subtree it cannot read.
size() { s=$(du -sxh "$1" 2>/dev/null) && printf "%s" "${s%%[[:space:]]*}" || printf "unknown (du could not read all of it)"; }
for d in "$@"; do
  [ -d "$R$d" ] || { printf "absent: %s\n" "$d"; continue; }
  printf "%s (total %s)\n" "$d" "$(size "$R$d")"
  for e in "$R$d"/* "$R$d"/.[!.]* "$R$d"/..?*; do
    [ -e "$e" ] || [ -L "$e" ] || continue
    case "${e#"$R$d"/}" in *[[:cntrl:]]*) printf "  ?  %s/<a name with a control character>\n" "$d"; continue ;; esac
    if [ -L "$e" ]; then printf "  -  %s (symlink)\n" "${e#"$R"}"; continue; fi
    printf "  %s  %s\n" "$(size "$e")" "${e#"$R"}"
  done
done
'
kubectl debug "node/$NODE" --image="$IMAGE" --profile=sysadmin --quiet --attach=true -- sh -c "$LIST" sh "${DIRS[@]}"
echo "nothing removed: no nvsnap record shows these entries unused. Check and remove them by hand:" >&2
echo "RUNBOOK.md, \"Old data directories after a move\". The debug pod stays on the node: kubectl get pods -A | grep node-debugger" >&2
