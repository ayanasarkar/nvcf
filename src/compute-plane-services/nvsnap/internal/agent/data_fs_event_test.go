// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sirupsen/logrus"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/kubernetes/fake"
)

// A blocked agent runs nothing, so the refusal must reach the cluster
// without it: a Warning Event on the node, recorded once at startup.
func TestRecordDataFSBlockedEventOnNode(t *testing.T) {
	kc := fake.NewSimpleClientset()
	v := DataFSVerdict{Result: DataFSOnImage, Reason: "checkpoints /var/lib/containers/x is on the image filesystem"}
	if err := RecordDataFSBlockedEvent(context.Background(), kc, "node-a", v); err != nil {
		t.Fatalf("RecordDataFSBlockedEvent: %v", err)
	}
	evs, err := kc.CoreV1().Events(metav1.NamespaceDefault).List(context.Background(), metav1.ListOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(evs.Items) != 1 {
		t.Fatalf("want 1 event, got %d", len(evs.Items))
	}
	e := evs.Items[0]
	if e.Type != "Warning" || e.Reason != "NvsnapDataOnImageFS" {
		t.Errorf("event type/reason = %s/%s, want Warning/NvsnapDataOnImageFS", e.Type, e.Reason)
	}
	if e.InvolvedObject.Kind != "Node" || e.InvolvedObject.Name != "node-a" {
		t.Errorf("event involves %s/%s, want Node/node-a", e.InvolvedObject.Kind, e.InvolvedObject.Name)
	}
	if !strings.Contains(e.Message, "on_image_fs") || !strings.Contains(e.Message, v.Reason) {
		t.Errorf("event message %q lacks the result or reason", e.Message)
	}
}

func TestRecordDataFSBlockedEventNeedsNode(t *testing.T) {
	if err := RecordDataFSBlockedEvent(context.Background(), fake.NewSimpleClientset(), "", DataFSVerdict{Result: DataFSUnknown}); err == nil {
		t.Fatal("no node name: want an error, got nil")
	}
}

// Later changes (the cachedir fallback) branch on whether the agent runs
// only because of the escape hatch.
func TestDataFSVerdictAllowed(t *testing.T) {
	for r, want := range map[string]bool{
		DataFSOK: false, DataFSShared: false, DataFSOnImage: false, DataFSUnknown: false,
		DataFSOnImageAllowed: true, DataFSUnknownAllowed: true,
	} {
		if got := (DataFSVerdict{Result: r}).Allowed(); got != want {
			t.Errorf("%s: Allowed() = %v, want %v", r, got, want)
		}
	}
}

// An agent the guard blocks still releases what its earlier run held: a
// pod frozen for a capture that the restart cut short is thawed, though
// the blocked agent starts nothing else.
func TestRecoverWhileBlockedThawsHolds(t *testing.T) {
	a := &Agent{config: Config{CheckpointDir: t.TempDir()}}
	log := logrus.NewEntry(logrus.New())
	pod := fakePodCgroup(t, "cri-a", "cri-b")
	if err := a.holdCgroups(holdKey("s1", "ns", "p"), filepath.Join(pod, "cri-a"), false, log); err != nil {
		t.Fatal(err)
	}
	RecoverWhileBlocked(context.Background(), a.config, nil, log)
	for _, c := range []string{"cri-a", "cri-b"} {
		if frozenState(t, filepath.Join(pod, c)) != "0" {
			t.Errorf("%s still frozen after a blocked agent started", c)
		}
	}
	if ents, _ := os.ReadDir(a.holdRecordDir()); len(ents) != 0 {
		t.Errorf("hold records left: %d", len(ents))
	}
}

// Ninth pass, item 7: pods frozen under the old checkpoint root by an
// agent from before the move, then the agent exits and its successor
// starts (blocked) with a new data root: every held cgroup thaws.
func TestRecoverWhileBlockedThawsHoldsAfterTheRootMoved(t *testing.T) {
	oldRoot := t.TempDir()
	log := logrus.NewEntry(logrus.New())
	before := &Agent{config: Config{CheckpointDir: oldRoot}}
	p1 := fakePodCgroup(t, "cri-a", "cri-b")
	p2 := fakePodCgroup(t, "cri-c")
	if err := before.holdCgroups(holdKey("s1", "ns", "p1"), filepath.Join(p1, "cri-a"), false, log); err != nil {
		t.Fatal(err)
	}
	if err := before.holdCgroups(holdKey("s1", "ns", "p2"), filepath.Join(p2, "cri-c"), false, log); err != nil {
		t.Fatal(err)
	}
	held := []string{filepath.Join(p1, "cri-a"), filepath.Join(p1, "cri-b"), filepath.Join(p2, "cri-c")}
	for _, c := range held {
		if frozenState(t, c) != "1" {
			t.Fatalf("%s not frozen by the hold", c)
		}
	}
	after := Config{CheckpointDir: t.TempDir(), RecordDir: t.TempDir(),
		PreviousCheckpointDirs: []string{oldRoot}}
	RecoverWhileBlocked(context.Background(), after, nil, log)
	for _, c := range held {
		if frozenState(t, c) != "0" {
			t.Errorf("%s still frozen after the agent restarted with a new data root", c)
		}
	}
}
