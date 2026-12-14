// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelvolume"
)

// Two deployments of one function version: namespaces pfr-old and pfr-new
// share a scope, so one group record key.
const (
	pfrOld = "pfr-old"
	pfrNew = "pfr-new"

	pfrOldUID = "pfr-old-uid"
	pfrNewUID = "pfr-new-uid"
)

// refusalAgent is fallbackAgent with namespaces pfrOld and pfrNew of one
// function version, and the key of configuration cache://cfg in their
// scope.
func refusalAgent(t *testing.T, objs ...corev1.ConfigMap) (*Agent, string) {
	t.Helper()
	a, cs := fallbackAgent(t)
	ctx := context.Background()
	for ns, uid := range map[string]types.UID{pfrOld: pfrOldUID, pfrNew: pfrNewUID} {
		if _, err := cs.CoreV1().Namespaces().Create(ctx, &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: ns, UID: uid,
			Labels: map[string]string{"function-version-id": "pfr-version"}}}, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	scope, err := a.criuGroupScope(ctx, pfrOld)
	if err != nil {
		t.Fatal(err)
	}
	if other, _ := a.criuGroupScope(ctx, pfrNew); other != scope {
		t.Fatalf("the two deployments do not share a scope: %q, %q", scope, other)
	}
	key := criuGroupKeyDriver("cache://cfg", scope, a.keyDriver(ctx))
	for i := range objs {
		objs[i].Name = criuGroupConfigMapName(key)
		objs[i].Namespace = a.criuFailedNamespace()
		if _, err := cs.CoreV1().ConfigMaps(objs[i].Namespace).Create(ctx, &objs[i], metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	return a, key
}

func leaderIn(ns string) *corev1.Pod {
	p := ready(enginePod(0))
	p.Namespace = ns
	return p
}

// A record of the preflight's refusal under fbBundle of the namespaces of
// UIDs uids, the last refused from pfr-old. With none, a record as
// recordRefusal wrote it before refusals were keyed by namespace UID.
func refusalRecord(captures string, uids ...string) corev1.ConfigMap {
	d := map[string]string{"state": criuGroupStateFailed, "reason": "preflight: kv-0: process 7 (nats-server) holds MPTCP sockets",
		"captures": captures, "source": pfrOld + "/engine-0", "startedAt": time.Now().UTC().Format(time.RFC3339), groupAgentBundleKey: fbBundle}
	for _, u := range uids {
		d[refusalKeyPrefix+u] = fbBundle
	}
	return record("", d)
}

// The webhook's view: a preflight refusal falls back only in the namespace
// whose instance was refused. A later deployment of the configuration is
// admitted for CRIU, so its instance is preflighted (and captured) again.
// A record that names no namespace UID (written before refusals were
// keyed by it) refuses none: each namespace is preflighted again, once.
func TestPreflightRefusalFallsBackOnlyInItsNamespace(t *testing.T) {
	a, _ := refusalAgent(t, refusalRecord("1", pfrOldUID))
	ctx := context.Background()
	if fb, ok := a.criuFallbackFor(ctx, pfrOld, "cache://cfg", 0, ""); !ok || fb.Reason != criuGroupStateFailed {
		t.Errorf("the refused namespace: fallback %v %v, want failed", fb, ok)
	}
	if fb, ok := a.criuFallbackFor(ctx, pfrNew, "cache://cfg", 0, ""); ok {
		t.Errorf("a later deployment falls back on another namespace's refusal: %v", fb)
	}
	legacy, _ := refusalAgent(t, refusalRecord("1"))
	for _, ns := range []string{pfrOld, pfrNew} {
		if fb, ok := legacy.criuFallbackFor(ctx, ns, "cache://cfg", 0, ""); ok {
			t.Errorf("%s falls back on a refusal of no namespace UID: %v", ns, fb)
		}
	}
}

// A namespace whose UID cannot be read is not taken for another: it falls
// back on the refusal (the cachedir always serves).
func TestPreflightRefusalUnreadableNamespaceFallsBack(t *testing.T) {
	a, _ := refusalAgent(t, refusalRecord("1", pfrOldUID))
	cs := a.kubeClient.(*fake.Clientset)
	cs.PrependReactor("get", "namespaces", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if act.(k8stesting.GetAction).GetName() == pfrNew {
			return true, nil, apierrors.NewInternalError(errors.New("injected"))
		}
		return false, nil, nil
	})
	if _, ok := a.criuFallbackFor(context.Background(), pfrNew, "cache://cfg", 0, ""); !ok {
		t.Error("a namespace that could not be read was admitted for CRIU on another namespace's refusal")
	}
}

// A capture that froze the instance and failed is unchanged: every
// deployment of the configuration falls back under this bundle.
func TestCaptureFailureStillFallsBackEverywhere(t *testing.T) {
	failed := refusalRecord("1", pfrOldUID)
	failed.Data["reason"] = "group pfr-old 1 of 1 members failed: engine-0: criu dump exited 1"
	a, _ := refusalAgent(t, failed)
	for _, ns := range []string{pfrOld, pfrNew} {
		if fb, ok := a.criuFallbackFor(context.Background(), ns, "cache://cfg", 0, ""); !ok || fb.Reason != criuGroupStateFailed {
			t.Errorf("%s: fallback %v %v, want failed", ns, fb, ok)
		}
	}
}

// A refusal is retried only by an instance of another namespace: in the
// refused namespace the record is not claimed again (no retry loop), in a
// later deployment it is, whatever attempts the refusals counted before.
func TestPreflightRefusalRetriedInANewNamespaceOnly(t *testing.T) {
	for _, captures := range []string{"1", "3"} {
		a, key := refusalAgent(t, refusalRecord(captures, pfrOldUID))
		c := &criuAutoRestorer{a: a}
		ctx := context.Background()
		if rec, err := c.claimGroupRecord(ctx, key, 0, leaderIn(pfrOld), 2); err != nil || rec != nil {
			t.Errorf("captures %s: the refused namespace claims the record again: %v %v", captures, rec, err)
		}
		rec, err := c.claimGroupRecord(ctx, key, 0, leaderIn(pfrNew), 2)
		if err != nil || rec == nil {
			t.Fatalf("captures %s: a later deployment does not capture again: %v %v", captures, rec, err)
		}
		if rec.Data["state"] != criuGroupStateCapturing || rec.Data["source"] != pfrNew+"/engine-0" {
			t.Errorf("captures %s: claimed record %v", captures, rec.Data)
		}
	}
}

// A refusal froze nothing, so it spends none of the configuration's
// capture attempts, and a refusal in a later deployment is added to the
// record beside the earlier one: both namespaces fall back now, and
// neither is retried under this bundle.
func TestPreflightRefusalSpendsNoAttempt(t *testing.T) {
	a, key := refusalAgent(t, refusalRecord("1", pfrOldUID))
	c := &criuAutoRestorer{a: a}
	ctx := context.Background()
	log := logrus.NewEntry(logrus.New())
	if err := c.recordRefusal(ctx, key, "", 0, []string{"cache://cfg"}, 1, leaderIn(pfrNew), pfrNewUID, "preflight: kv-0: MPTCP again", log); err != nil {
		t.Fatal(err)
	}
	d := getRecord(t, a, criuGroupConfigMapName(key))
	if d["state"] != criuGroupStateFailed || d["reason"] != "preflight: kv-0: MPTCP again" || d["source"] != pfrNew+"/engine-0" || d["captures"] != "1" ||
		!refusedIn(d, pfrOldUID, fbBundle) || !refusedIn(d, pfrNewUID, fbBundle) {
		t.Fatalf("record after the later deployment's refusal: %v", d)
	}
	for _, ns := range []string{pfrOld, pfrNew} {
		if _, ok := a.criuFallbackFor(ctx, ns, "cache://cfg", 0, ""); !ok {
			t.Errorf("%s does not fall back on its refusal", ns)
		}
	}
	// Bounded: the namespace just refused does not claim it again.
	if err := c.recordRefusal(ctx, key, "", 0, []string{"cache://cfg"}, 1, leaderIn(pfrNew), pfrNewUID, "preflight: a third time", log); err != nil {
		t.Fatal(err)
	}
	if again := getRecord(t, a, criuGroupConfigMapName(key)); again["reason"] != "preflight: kv-0: MPTCP again" {
		t.Errorf("refused twice in one namespace: %v", again)
	}
}

// A refusal of an older bundle is over: it is dropped when another
// namespace's refusal is recorded under the current one.
func TestPreflightRefusalOfAnOlderBundleIsDropped(t *testing.T) {
	old := refusalRecord("1")
	old.Data[refusalKeyPrefix+pfrOldUID] = "older-bundle"
	old.Data[groupAgentBundleKey] = "older-bundle"
	a, key := refusalAgent(t, old)
	c := &criuAutoRestorer{a: a}
	if err := c.recordRefusal(context.Background(), key, "", 0, []string{"cache://cfg"}, 1, leaderIn(pfrNew), pfrNewUID, "preflight: x",
		logrus.NewEntry(logrus.New())); err != nil {
		t.Fatal(err)
	}
	d := getRecord(t, a, criuGroupConfigMapName(key))
	if _, kept := d[refusalKeyPrefix+pfrOldUID]; kept || !refusedIn(d, pfrNewUID, fbBundle) {
		t.Errorf("record %v: want only pfr-new's refusal, under the current bundle", d)
	}
}

// A refusal leaves no claim behind when a write of the record fails
// (invariant 7): whichever API write fails, the record is the refusal it
// was or the new one, never a capture under way. A capture under way at
// the attempt limit is never taken over, so a claim left behind would keep
// the configuration from falling back, and every later deployment from
// being preflighted again, for good.
func TestRecordRefusalLeavesNoClaimWhenAWriteFails(t *testing.T) {
	for _, captures := range []string{"1", "3"} {
		for failAt := 0; failAt <= 3; failAt++ { // 0: no write fails
			a, key := refusalAgent(t, refusalRecord(captures, pfrOldUID))
			c := &criuAutoRestorer{a: a}
			name := criuGroupConfigMapName(key)
			writes := 0
			a.kubeClient.(*fake.Clientset).PrependReactor("*", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
				if act.GetVerb() != "create" && act.GetVerb() != "update" {
					return false, nil, nil
				}
				writes++
				if writes == failAt {
					return true, nil, apierrors.NewInternalError(errors.New("injected"))
				}
				return false, nil, nil
			})
			err := c.recordRefusal(context.Background(), key, "", 0, []string{"cache://cfg"}, 1, leaderIn(pfrNew), pfrNewUID, "preflight: kv-0: MPTCP again",
				logrus.NewEntry(logrus.New()))
			d := getRecord(t, a, name)
			if d["state"] != criuGroupStateFailed {
				t.Errorf("captures %s, write %d fails: the refusal left a claim: %v", captures, failAt, d)
				continue
			}
			if !refusedIn(d, pfrOldUID, fbBundle) {
				t.Errorf("captures %s, write %d fails: the earlier refusal was lost: %v", captures, failAt, d)
			}
			// Any write that failed (the record's, or its alias's) is
			// reported, so the caller settles nothing and tries again.
			if injected := failAt > 0 && writes >= failAt; injected != (err != nil) {
				t.Errorf("captures %s, write %d fails: error %v", captures, failAt, err)
			}
			if refusedIn(d, pfrNewUID, fbBundle) {
				if d["captures"] != captures {
					t.Errorf("captures %s, write %d fails: the refusal spent an attempt: %v", captures, failAt, d)
				}
			} else if failAt == 0 {
				t.Errorf("captures %s: the refusal was not recorded: %v", captures, d)
			}
		}
	}
}

// The pure rule, for records of every shape.
func TestCRIUFallbackReasonPreflightRefusal(t *testing.T) {
	now := time.Now()
	refusal := func(reason string, refused map[string]string) map[string]string {
		d := map[string]string{"state": criuGroupStateFailed, "reason": reason, "captures": "1", "source": "a/p", groupAgentBundleKey: fbBundle}
		for uid, bundle := range refused {
			d[refusalKeyPrefix+uid] = bundle
		}
		return d
	}
	a := map[string]string{"a-uid": fbBundle}
	for name, c := range map[string]struct {
		d     map[string]string
		nsUID string
		want  string
	}{
		"refusal, its namespace":                     {refusal("preflight: x", a), "a-uid", criuGroupStateFailed},
		"refusal, another namespace":                 {refusal("preflight: x", a), "b-uid", ""},
		"refusal, its namespace recreated":           {refusal("preflight: x", a), "a-uid-2", ""},
		"refusal, two namespaces":                    {refusal("preflight: x", map[string]string{"a-uid": fbBundle, "b-uid": fbBundle}), "b-uid", criuGroupStateFailed},
		"refusal, its namespace under an old bundle": {refusal("preflight: x", map[string]string{"a-uid": "older"}), "a-uid", ""},
		"refusal of no namespace UID":                {refusal("preflight: x", nil), "b-uid", ""},
		"refusal, namespace unknown":                 {refusal("preflight: x", a), "", criuGroupStateFailed},
		"capture failure, another namespace":         {refusal("criu dump exited 1", a), "b-uid", criuGroupStateFailed},
		"reason only mentions preflight":             {refusal("group: preflight: x", a), "b-uid", criuGroupStateFailed},
		"restore failed with a preflight reason": {map[string]string{"state": criuGroupStateRestoreFailed, "reason": "preflight: x", "captures": "3",
			"source": "a/p", refusalKeyPrefix + "a-uid": fbBundle}, "b-uid", criuGroupStateRestoreFailed},
	} {
		if got := criuFallbackReason(c.d, now, fbBundle, c.nsUID); got != c.want {
			t.Errorf("%s: got %q, want %q", name, got, c.want)
		}
	}
}

// Through the capture entrypoint: a one-pod instance of the refused
// namespace is decided at once (not captured), while one of a later
// deployment goes on to its capture, which runs the preflight again.
func TestConsiderGroupCaptureRetriesARefusalInANewNamespaceOnly(t *testing.T) {
	a, _ := refusalAgent(t)
	ctx := context.Background()
	owner := metav1.OwnerReference{APIVersion: "apps/v1", Kind: "ReplicaSet", Name: "engine", UID: "rs", Controller: ptrTrue()}
	leader := func(ns string) *corev1.Pod {
		p := leaderIn(ns)
		p.UID = "uid-" + types.UID(ns)
		p.OwnerReferences = []metav1.OwnerReference{owner}
		p.Annotations[modelvolume.CacheGroupSizeAnnotation] = "1"
		return p
	}
	scope, err := a.criuGroupScope(ctx, pfrOld)
	if err != nil {
		t.Fatal(err)
	}
	refusal := refusalRecord("1", pfrOldUID)
	refusal.Name = criuGroupConfigMapName(criuGroupKeyDriver(criuURI(leader(pfrOld)), scope, a.keyDriver(ctx)))
	refusal.Namespace = a.criuFailedNamespace()
	if _, err := a.kubeClient.CoreV1().ConfigMaps(refusal.Namespace).Create(ctx, &refusal, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	c := &criuAutoRestorer{a: a}
	if c.considerGroupCapture(ctx, leader(pfrOld)) {
		t.Error("the refused namespace's instance goes on to a capture again")
	}
	// The capture it starts stops at once on the cancelled context.
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	next := leader(pfrNew)
	if !c.considerGroupCapture(cctx, next) {
		t.Fatal("a later deployment's instance is not captured again")
	}
	for deadline := time.Now().Add(10 * time.Second); ; time.Sleep(10 * time.Millisecond) {
		if _, done := c.captureDecided.Load(next.UID); done {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the capture did not end")
		}
	}
}
