// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes"
)

// Allowed reports whether the agent runs only because of the escape hatch
// (--allow-data-on-image-fs): its data is on the image filesystem, or it
// could not tell. Later changes read it to keep bulk work off such nodes.
func (v DataFSVerdict) Allowed() bool {
	return v.Result == DataFSOnImageAllowed || v.Result == DataFSUnknownAllowed
}

// dataFSEventMessageMax bounds the event message (the API caps it at 1 KiB).
const dataFSEventMessageMax = 1000

// RecordDataFSBlockedEvent records a Warning Event on the node when the
// guard blocks the agent. A blocked agent runs nothing, so its refusal must
// reach the cluster without it: the startup log, nvsnap_agent_data_fs_check
// on the blocked agent's /metrics, and this event, which `kubectl describe
// node` and `kubectl get events` show even when nothing scrapes a pod that
// is not ready. It is written once, at startup.
func RecordDataFSBlockedEvent(ctx context.Context, kc kubernetes.Interface, node string, v DataFSVerdict) error {
	if node == "" {
		return errors.New("no node name (NODE_NAME unset)")
	}
	msg := fmt.Sprintf("nvsnap-agent will not run (%s): %s", v.Result, v.Reason)
	if len(msg) > dataFSEventMessageMax {
		msg = msg[:dataFSEventMessageMax]
	}
	now := metav1.NewTime(time.Now())
	ev := &corev1.Event{
		ObjectMeta: metav1.ObjectMeta{GenerateName: node + ".nvsnap-data-fs.", Namespace: metav1.NamespaceDefault},
		// Nodes are cluster-scoped; the kubelet records their events in
		// "default" with the node's name as UID, and so does this.
		InvolvedObject: corev1.ObjectReference{Kind: "Node", Name: node, UID: types.UID(node)},
		Reason:         "NvsnapDataOnImageFS",
		Message:        msg,
		Type:           corev1.EventTypeWarning,
		Source:         corev1.EventSource{Component: "nvsnap-agent", Host: node},
		FirstTimestamp: now,
		LastTimestamp:  now,
		Count:          1,
	}
	_, err := kc.CoreV1().Events(metav1.NamespaceDefault).Create(ctx, ev, metav1.CreateOptions{})
	return err
}

// RecoverWhileBlocked releases what an earlier run of the agent left
// behind, for an agent the data filesystem guard blocks: pods it held
// frozen for a capture are thawed (invariant: every hold is released on
// every path, an agent restart included), and pods whose dump it cut short
// are deleted for their controllers to replace, in the background while
// the blocked agent serves. It starts no capture or restore. kc may be nil;
// interrupted dumps are then left for a later run with a client.
func RecoverWhileBlocked(ctx context.Context, cfg Config, kc kubernetes.Interface, log *logrus.Entry) {
	a := &Agent{config: cfg, kubeClient: kc, log: log.Logger}
	a.recoverPodHolds(log.WithField("subsys", "pod-hold"))
	if kc != nil {
		go a.recoverInterruptedSources(ctx, log.WithField("subsys", "capture-marker"))
	}
}
