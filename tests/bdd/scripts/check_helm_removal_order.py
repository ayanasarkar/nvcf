#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check that removing a Helm function instance stops its utils pod first.

Watches the pods of the instance namespace, runs the removal command given
after "--", and reads the pod events in the order the API server sent them.
The utils pod runs the worker that sends requests to the chart, so a chart pod
may be asked to stop only after the utils pod has stopped: it is deleted, or
the kubelet has deleted it again with grace period 0 because its containers
exited.
"""

import argparse
import json
import queue
import subprocess
import sys
import threading
import time

UTILS_POD = "utils"
# Pods NVCA runs in the instance namespace beside the chart.
NVCA_PODS = {UTILS_POD, "nvcf-smb-server"}
NVCA_INFRA_ANNOTATION = "nvca.nvcf.nvidia.io/nvca-infra-object"


def is_chart_pod(pod):
    metadata = pod["metadata"]
    return metadata["name"] not in NVCA_PODS and not metadata.get("annotations", {}).get(NVCA_INFRA_ANNOTATION)


def is_stopping(event, pod):
    return event == "DELETED" or "deletionTimestamp" in pod["metadata"]


def has_stopped(event, pod):
    return event == "DELETED" or (is_stopping(event, pod) and pod["metadata"].get("deletionGracePeriodSeconds") == 0)


class RemovalOrder:
    """Follows the pod events of one instance namespace."""

    def __init__(self):
        self.utils_seen = False
        self.utils_stopped_at = None
        self.chart_stopped_at = None
        self.chart_pods = set()
        self.chart_gone = set()

    def observe(self, elapsed, event, pod):
        """Records one watch event and returns an error if a chart pod stops first."""
        name = pod["metadata"]["name"]
        if name == UTILS_POD:
            self.utils_seen = True
            if self.utils_stopped_at is None and has_stopped(event, pod):
                self.utils_stopped_at = elapsed
        elif is_chart_pod(pod):
            self.chart_pods.add(name)
            if event == "DELETED":
                self.chart_gone.add(name)
            if is_stopping(event, pod):
                if self.utils_stopped_at is None:
                    return f"chart pod {name} was asked to stop while the utils pod was running"
                if self.chart_stopped_at is None:
                    self.chart_stopped_at = elapsed
        return None

    @property
    def removed(self):
        return self.utils_stopped_at is not None and bool(self.chart_pods) and self.chart_pods <= self.chart_gone


def read_events(stream, events):
    """Queues each event of a kubectl JSON watch, then None when the watch ends."""
    decoder, buffer = json.JSONDecoder(), ""
    for line in stream:
        buffer += line
        if not line.rstrip().endswith("}"):
            continue
        try:
            event, _ = decoder.raw_decode(buffer.strip())
        except json.JSONDecodeError:
            continue
        events.put((event.get("type"), event.get("object")))
        buffer = ""
    events.put(None)


def next_event(events, deadline):
    try:
        item = events.get(timeout=max(deadline - time.monotonic(), 0))
    except queue.Empty:
        sys.exit("the instance was not removed before the timeout")
    if item is None:
        sys.exit("the pod watch ended before the instance was removed")
    if item[0] not in ("ADDED", "MODIFIED", "DELETED"):
        sys.exit(f"the pod watch failed with a {item[0]} event")
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True)
    parser.add_argument("--function-id", required=True)
    parser.add_argument("--timeout", type=float, required=True, help="seconds the whole check may take")
    parser.add_argument("removal", nargs="+", help="the removal command, after --")
    args = parser.parse_args()
    deadline = time.monotonic() + args.timeout
    kubectl = ["kubectl", "--context", args.context, "get", "pods"]

    lookup = subprocess.run([*kubectl, "--all-namespaces", "--selector", f"function-id={args.function_id}", "-o", "json"],
                            capture_output=True, text=True, timeout=args.timeout, check=False)
    if lookup.returncode != 0:
        sys.exit(f"kubectl get pods failed: {lookup.stderr.strip()}")
    utils = [p for p in json.loads(lookup.stdout)["items"] if p["metadata"]["name"] == UTILS_POD]
    if len(utils) != 1:
        sys.exit(f"want one utils pod for function {args.function_id}, found {len(utils)}")
    namespace = utils[0]["metadata"]["namespace"]

    watch = subprocess.Popen([*kubectl, "--namespace", namespace, "--watch", "--output-watch-events", "-o", "json"],
                             stdout=subprocess.PIPE, text=True)
    events = queue.Queue()
    threading.Thread(target=read_events, args=(watch.stdout, events), daemon=True).start()
    try:
        order = RemovalOrder()
        while not (order.utils_seen and order.chart_pods):
            event, pod = next_event(events, deadline)
            order.observe(0, event, pod)
            if is_stopping(event, pod) and (is_chart_pod(pod) or pod["metadata"]["name"] == UTILS_POD):
                sys.exit(f"want a running utils pod and chart pods in {namespace} before the removal")
        start = time.monotonic()
        try:
            removal = subprocess.run(args.removal, timeout=max(deadline - start, 0), check=False)
        except subprocess.TimeoutExpired:
            sys.exit("the removal command did not finish before the timeout")
        if removal.returncode != 0:
            sys.exit(f"removal command failed with exit code {removal.returncode}")
        while not order.removed:
            event, pod = next_event(events, deadline)
            error = order.observe(time.monotonic() - start, event, pod)
            if error:
                sys.exit(error)
    finally:
        watch.kill()
        watch.wait()

    print(f"utils pod in {namespace} stopped at +{order.utils_stopped_at:.1f}s, "
          f"chart pods {', '.join(sorted(order.chart_pods))} from +{order.chart_stopped_at:.1f}s")
    print("removal order: the utils pod stopped before the chart pods")


if __name__ == "__main__":
    main()
