// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"testing"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/kubernetes/fake"
)

// etcdSlot is single-rank slot record k of an etcd identity pool, its lease
// held by holder ("" for none).
func etcdSlot(t *testing.T, k int, lease int64, holder *corev1.Pod) *corev1.ConfigMap {
	t.Helper()
	id := &capturedIdentity{Lease: lease, TTL: 30, PodIP: "10.0.0.9", Endpoints: idEtcdEP,
		Keys: []identityKey{{Key: []byte("v1/instances/idpool/backend/generate/x"), Value: []byte("{}")}}}
	d := map[string]string{"state": criuGroupStateComplete, "size": "1", "checkpoint.0": "ck", "node.0": "n0"}
	if err := id.write(d); err != nil {
		t.Fatal(err)
	}
	if holder != nil {
		d[identityHolderKey] = holderOf(holder)
	}
	return &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(poolSlotKey("cfg", k)), Namespace: "nvsnap-system"}, Data: d}
}

// Workers that share an etcd keep one identity per slot (identity_etcd.go):
// admission picks the first slot whose holder is gone, as it does for
// Kubernetes instance IDs. Before the pool, every replica was admitted to
// the one record, and all but its holder were refused at restore and
// started cold.
func TestEtcdIdentityPool_SlotForRestore(t *testing.T) {
	ctx := context.Background()
	w0 := idWorker("worker-0", "10.0.0.10")
	w1 := idWorker("worker-1", "10.0.0.11")
	gone := idWorker("worker-gone", "10.0.0.12") // named as holder, not in the cluster

	for _, tc := range []struct {
		name string
		objs []runtime.Object
		want string
	}{
		{"slot 0 held, slot 1 free", []runtime.Object{w0, etcdSlot(t, 0, 101, w0), etcdSlot(t, 1, 102, nil)}, "cfg-s1"},
		{"slot 0 held, slot 1 held by a pod that is gone", []runtime.Object{w0, etcdSlot(t, 0, 101, w0), etcdSlot(t, 1, 102, gone)}, "cfg-s1"},
		{"every slot held", []runtime.Object{w0, w1, etcdSlot(t, 0, 101, w0), etcdSlot(t, 1, 102, w1)}, ""},
		{"slot 0 held, no slot 1 yet", []runtime.Object{w0, etcdSlot(t, 0, 101, w0)}, ""},
		{"slot 0's holder is gone", []runtime.Object{etcdSlot(t, 0, 101, gone)}, "cfg"},
		{"slot 0 without a holder", []runtime.Object{etcdSlot(t, 0, 101, nil)}, "cfg"},
		{"no record", nil, "cfg"},
	} {
		a := &Agent{kubeClient: fake.NewSimpleClientset(tc.objs...), dynClient: fakeDyn()}
		if got := a.poolSlotForRestore(ctx, "shared", "cfg", ""); got != tc.want {
			t.Errorf("%s: %q, want %q", tc.name, got, tc.want)
		}
	}

	// A record without an identity or registrations is not a pool: it
	// restores every pod of the configuration, as before.
	plain := etcdSlot(t, 0, 101, w0)
	for k := range plain.Data {
		if k != "state" && k != "size" && k != "checkpoint.0" && k != "node.0" {
			delete(plain.Data, k)
		}
	}
	a := &Agent{kubeClient: fake.NewSimpleClientset(w0, plain), dynClient: fakeDyn()}
	if got := a.poolSlotForRestore(ctx, "shared", "cfg", ""); got != "cfg" {
		t.Errorf("plain record: %q, want cfg", got)
	}
}

// The capture side: a replica is captured into a new slot only when every
// slot's identity is held. One that started cold while a slot was free did
// so for another reason, and would only fill the pool.
func TestEtcdIdentityPool_FreeSlot(t *testing.T) {
	ctx := context.Background()
	w0 := idWorker("worker-0", "10.0.0.10")
	cold := idWorker("worker-1", "10.0.0.11")
	gone := idWorker("worker-gone", "10.0.0.12")

	a := &Agent{kubeClient: fake.NewSimpleClientset(w0, cold, etcdSlot(t, 0, 101, w0)), dynClient: fakeDyn()}
	if a.poolHasFreeSlot(ctx, "shared", "cfg", cold) {
		t.Error("the only slot is held: reported free, so the cold replica is never captured")
	}
	c := a.criuRestorer()
	if got, ok, err := c.poolSlotForCapture(ctx, "cfg", cold.Namespace, nil); err != nil || !ok || got != "cfg-s1" {
		t.Errorf("capture slot: %q %v, want cfg-s1", got, ok)
	}

	a = &Agent{kubeClient: fake.NewSimpleClientset(cold, etcdSlot(t, 0, 101, gone)), dynClient: fakeDyn()}
	if !a.poolHasFreeSlot(ctx, "shared", "cfg", cold) {
		t.Error("slot 0's holder is gone: not reported free, so a replica fills a second slot")
	}
}

// A capture of one worker alone with its etcd lease goes into the pool's
// next slot, as a Kubernetes-discovery worker's does; the decision is
// taken for workers the identity restore keeps (keepsDynamoIdentity).
func TestEtcdIdentityPool_CaptureCandidate(t *testing.T) {
	w := idWorker("worker-1", "10.0.0.11")
	if (&Agent{config: Config{IdentityRestore: true}}).keepsDynamoIdentity(w) != true {
		t.Fatal("the identity restore does not keep an etcd worker: the pool would never apply")
	}
	if (&Agent{}).keepsDynamoIdentity(w) {
		t.Error("identity restore off: the worker is kept as itself")
	}
}
