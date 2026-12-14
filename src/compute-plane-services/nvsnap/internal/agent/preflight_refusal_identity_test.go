// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
	k8sevents "k8s.io/client-go/tools/record"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
)

// The identity of a preflight refusal, through the capture entrypoint
// (considerGroupCapture) and the webhook's view (criuFallbackFor): a
// refusal is of a live namespace, by UID, and of the agent bundle. Every
// test runs the real preflight against a node agent whose host checks
// find a socket no checkpoint saves (MPTCP), which refuses every capture
// of the configuration.

// refusalBed is an agent on node n0 whose host preflight refuses, with
// namespaces of one function version.
type refusalBed struct {
	t  *testing.T
	a  *Agent
	cs *fake.Clientset
	c  *criuAutoRestorer

	mu         sync.Mutex
	preflights map[string]int // host preflights asked, by namespace
	// onPreflight, when set, runs while a member's host preflight is
	// outstanding (before its node agent answers).
	onPreflight func(ns string)
	leaders     map[string]*corev1.Pod
	serial      int
}

func newRefusalBed(t *testing.T, namespaces ...string) *refusalBed {
	t.Helper()
	saved := groupWarmupWait
	groupWarmupWait = 0
	t.Cleanup(func() { groupWarmupWait = saved })
	a, cs := fallbackAgent(t)
	b := &refusalBed{t: t, a: a, cs: cs, c: &criuAutoRestorer{a: a}, preflights: map[string]int{}, leaders: map[string]*corev1.Pod{}}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		const prefix = "/v1/capture-preflight/pod/"
		if !strings.HasPrefix(r.URL.Path, prefix) {
			_ = json.NewEncoder(w).Encode([]string{}) // a pod's connections: none
			return
		}
		ns, pod, _ := strings.Cut(strings.TrimPrefix(r.URL.Path, prefix), "/")
		b.mu.Lock()
		b.preflights[ns]++
		hook := b.onPreflight
		b.mu.Unlock()
		if hook != nil {
			hook(ns)
		}
		_ = json.NewEncoder(w).Encode([]PreflightFinding{{Pod: pod, Container: r.URL.Query().Get("container"), Severity: preflightBlock,
			Check: "socket", Detail: "process 7 (nats-server) holds MPTCP sockets"}})
	}))
	t.Cleanup(srv.Close)
	_, port, err := net.SplitHostPort(strings.TrimPrefix(srv.URL, "http://"))
	if err != nil {
		t.Fatal(err)
	}
	a.config.ListenAddr = ":" + port
	ctx := context.Background()
	node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "n0"},
		Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: "127.0.0.1"}},
			Allocatable: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("4")}}}
	if _, err := cs.CoreV1().Nodes().Create(ctx, node, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	agent := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "nvsnap-agent-n0", Namespace: a.criuFailedNamespace(), Labels: map[string]string{"app": "nvsnap-agent"}},
		Spec: corev1.PodSpec{NodeName: "n0"}, Status: corev1.PodStatus{Phase: corev1.PodRunning,
			Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}}}}
	if _, err := cs.CoreV1().Pods(agent.Namespace).Create(ctx, agent, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	for _, ns := range namespaces {
		b.createNamespace(ns)
	}
	return b
}

// createNamespace creates ns of function version pfr-version, under a
// UID of its own.
func (b *refusalBed) createNamespace(ns string) {
	b.t.Helper()
	if err := b.tryCreateNamespace(ns); err != nil {
		b.t.Fatal(err)
	}
}

func (b *refusalBed) tryCreateNamespace(ns string) error {
	b.mu.Lock()
	b.serial++
	uid := types.UID(ns + "-uid-" + strconv.Itoa(b.serial))
	b.mu.Unlock()
	n := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: ns, UID: uid,
		Labels: map[string]string{"function-version-id": "pfr-version"}}}
	_, err := b.cs.CoreV1().Namespaces().Create(context.Background(), n, metav1.CreateOptions{})
	return err
}

// recreateNamespace deletes ns and creates it again under its old name.
func (b *refusalBed) recreateNamespace(ns string) {
	b.t.Helper()
	if err := b.tryRecreateNamespace(ns); err != nil {
		b.t.Fatal(err)
	}
}

// tryRecreateNamespace is recreateNamespace, safe off the test goroutine.
func (b *refusalBed) tryRecreateNamespace(ns string) error {
	if err := b.cs.CoreV1().Namespaces().Delete(context.Background(), ns, metav1.DeleteOptions{}); err != nil {
		return err
	}
	return b.tryCreateNamespace(ns)
}

// newLeader replaces ns's one-pod instance with a new, Ready one.
func (b *refusalBed) newLeader(ns string) *corev1.Pod {
	b.t.Helper()
	ctx := context.Background()
	if old := b.leaders[ns]; old != nil {
		if err := b.cs.CoreV1().Pods(ns).Delete(ctx, old.Name, metav1.DeleteOptions{}); err != nil && !apierrors.IsNotFound(err) {
			b.t.Fatal(err)
		}
	}
	b.mu.Lock()
	b.serial++
	b.mu.Unlock()
	p := withLibrary(admittedPod(0, 1, time.Second))
	p.Namespace = ns
	p.UID = types.UID(ns + "-pod-" + strconv.Itoa(b.serial))
	isController := true
	p.OwnerReferences = []metav1.OwnerReference{{APIVersion: "apps/v1", Kind: "StatefulSet", Name: "engine", UID: "sts-" + types.UID(ns), Controller: &isController}}
	if _, err := b.cs.CoreV1().Pods(ns).Create(ctx, p, metav1.CreateOptions{}); err != nil {
		b.t.Fatal(err)
	}
	b.leaders[ns] = p
	return p
}

// deliver hands pod's event to considerGroupCapture and waits for its
// capture to end: settled (decided for good) or left to be tried again.
func (b *refusalBed) deliver(pod *corev1.Pod) (settled bool) {
	b.t.Helper()
	if !b.c.considerGroupCapture(context.Background(), pod) {
		return true // decided at once
	}
	for deadline := time.Now().Add(20 * time.Second); time.Now().Before(deadline); time.Sleep(5 * time.Millisecond) {
		if _, done := b.c.captureDecided.Load(pod.UID); done {
			return true
		}
		if _, running := b.c.attempted.Load("capture/" + string(pod.UID)); !running {
			return false
		}
	}
	b.t.Fatalf("the capture of %s/%s did not end", pod.Namespace, pod.Name)
	return false
}

func (b *refusalBed) preflighted(ns string) int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.preflights[ns]
}

// fallsBack is the webhook's view of ns's next pod of the configuration.
func (b *refusalBed) fallsBack(ns string) bool {
	p := withLibrary(admittedPod(0, 1, time.Second))
	p.Namespace = ns
	_, ok := b.a.criuFallbackFor(context.Background(), ns, criuURI(p), 0, "")
	return ok
}

// A write error while the refusal is recorded settles nothing: the leader
// is tried again, not marked done, and once the API answers the refusal
// is recorded and the configuration falls back in the namespace.
func TestRefusalWriteErrorSettlesNothing(t *testing.T) {
	b := newRefusalBed(t, pfrOld)
	ctx := context.Background()
	scope, err := b.a.criuGroupScope(ctx, pfrOld)
	if err != nil {
		t.Fatal(err)
	}
	leader := b.newLeader(pfrOld)
	name := criuGroupConfigMapName(criuGroupKeyDriver(criuURI(leader), scope, b.a.keyDriver(ctx)))
	failed := false
	b.cs.PrependReactor("create", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		cm, ok := act.(k8stesting.CreateAction).GetObject().(*corev1.ConfigMap)
		if ok && cm.Name == name && !failed {
			failed = true
			return true, nil, apierrors.NewInternalError(errors.New("injected"))
		}
		return false, nil, nil
	})
	if b.deliver(leader) {
		t.Fatal("the leader was settled although its refusal was not recorded")
	}
	if !failed {
		t.Fatal("the record's create was never tried: the preflight did not refuse")
	}
	if b.fallsBack(pfrOld) {
		t.Fatal("falls back on a refusal that was never written")
	}
	// The API answers again; the same leader's next event.
	if !b.deliver(leader) {
		t.Fatal("the retried capture was not settled")
	}
	if !b.fallsBack(pfrOld) {
		t.Errorf("the fallback is not visible after the retry: record %v", getRecord(t, b.a, name))
	}
}

// Two live namespaces of one function version whose new leaders
// alternate: neither displaces the other's refusal, and each namespace is
// preflighted once under the bundle.
func TestRefusalAlternatingNamespacesPreflightOnce(t *testing.T) {
	b := newRefusalBed(t, pfrOld, pfrNew)
	for round := 0; round < 3; round++ {
		for _, ns := range []string{pfrOld, pfrNew} {
			if !b.deliver(b.newLeader(ns)) {
				t.Fatalf("round %d, %s: the capture was left to be tried again", round, ns)
			}
		}
	}
	for _, ns := range []string{pfrOld, pfrNew} {
		if n := b.preflighted(ns); n != 1 {
			t.Errorf("%s was preflighted %d times under one bundle, want 1", ns, n)
		}
		if !b.fallsBack(ns) {
			t.Errorf("%s does not fall back on its own refusal", ns)
		}
	}
}

// A namespace recreated under its old name is another namespace: the old
// one's refusal does not hold for it, and its own instance is preflighted.
func TestRefusalRecreatedNamespaceDecidesAfresh(t *testing.T) {
	b := newRefusalBed(t, pfrOld)
	if !b.deliver(b.newLeader(pfrOld)) || b.preflighted(pfrOld) != 1 || !b.fallsBack(pfrOld) {
		t.Fatalf("the first namespace was not refused: preflights %d", b.preflighted(pfrOld))
	}
	b.recreateNamespace(pfrOld)
	if b.fallsBack(pfrOld) {
		t.Error("the recreated namespace falls back on its predecessor's refusal")
	}
	if !b.deliver(b.newLeader(pfrOld)) {
		t.Fatal("the recreated namespace's capture was left to be tried again")
	}
	if n := b.preflighted(pfrOld); n != 2 {
		t.Errorf("preflights %d, want 2: the recreated namespace's instance is preflighted afresh", n)
	}
	if !b.fallsBack(pfrOld) {
		t.Error("the recreated namespace does not fall back on its own refusal")
	}
}

// A capture's claim at the attempt limit that never ended (its capture
// failed after its pods were deleted, its agent restarted) is taken over
// by no agent (criuGroupRecaptures), so it expires where it is read: the
// configuration falls back as on a failed capture rather than start cold
// for good (invariant 7). A claim still within its capture's time, or one
// with attempts left (taken over), does not.
func TestAbandonedClaimAtTheLimitFallsBack(t *testing.T) {
	long := time.Now().Add(-criuGroupCaptureTimeout - time.Hour).UTC().Format(time.RFC3339)
	recent := time.Now().UTC().Format(time.RFC3339)
	for name, c := range map[string]struct {
		captures, startedAt string
		want                bool
	}{
		"at the limit, abandoned":            {"4", long, true},
		"at the limit exactly, abandoned":    {strconv.Itoa(criuGroupMaxCaptures), long, true},
		"at the limit, no start time":        {"4", "", true},
		"at the limit, capture under way":    {"4", recent, false},
		"attempts left, abandoned (retaken)": {"1", long, false},
	} {
		a, _ := refusalAgent(t, record("", map[string]string{"state": criuGroupStateCapturing, "captures": c.captures,
			"startedAt": c.startedAt, "source": pfrNew + "/engine-0", groupAgentBundleKey: fbBundle}))
		for _, ns := range []string{pfrOld, pfrNew} {
			fb, ok := a.criuFallbackFor(context.Background(), ns, "cache://cfg", 0, "")
			if ok != c.want || (ok && fb.Reason != criuGroupStateFailed) {
				t.Errorf("%s, %s: fallback %+v %v, want %v", name, ns, fb, ok, c.want)
			}
		}
	}
}

// A pooled worker (registered through Kubernetes) whose identity-pool slot
// record cannot be read is tried again, not decided as if the pool were
// full: the read error settles nothing.
func TestPoolSlotReadErrorSettlesNothing(t *testing.T) {
	b := newRefusalBed(t, pfrOld)
	leader := b.newLeader(pfrOld)
	leader.Spec.Containers[0].Env = append(leader.Spec.Containers[0].Env,
		corev1.EnvVar{Name: "DYN_NAMESPACE", Value: "dynamo"}, corev1.EnvVar{Name: "DYN_DISCOVERY_BACKEND", Value: "kubernetes"})
	if _, err := b.cs.CoreV1().Pods(pfrOld).Update(context.Background(), leader, metav1.UpdateOptions{}); err != nil {
		t.Fatal(err)
	}
	if !kubeDiscoveryRank(leader) {
		t.Fatal("the leader is not a worker registered through Kubernetes")
	}
	read := false
	b.cs.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if strings.HasPrefix(act.(k8stesting.GetAction).GetName(), "nvsnap-criu-group-") {
			read = true
			return true, nil, apierrors.NewInternalError(errors.New("injected"))
		}
		return false, nil, nil
	})
	scope, err := b.a.criuGroupScope(context.Background(), pfrOld)
	if err != nil {
		t.Fatal(err)
	}
	if retry := b.c.captureGroup(context.Background(), leader, scope, 1); !retry {
		t.Errorf("the capture was decided on an identity-pool slot it could not read (read: %v)", read)
	}
	if !read {
		t.Error("no slot record was read: the test did not reach the identity pool")
	}
}

// A refusal whose record is written but whose alias write fails is
// observed once (its CaptureRefused metric and event), when the record is
// written: the retry that writes the alias does not lose it or count it
// again.
func TestRefusalObservedOnceWhenAnAliasWriteFails(t *testing.T) {
	a, key := refusalAgent(t)
	c := &criuAutoRestorer{a: a}
	cs := a.kubeClient.(*fake.Clientset)
	aliasFailed := false
	cs.PrependReactor("create", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		cm, ok := act.(k8stesting.CreateAction).GetObject().(*corev1.ConfigMap)
		if ok && cm.Name != criuGroupConfigMapName(key) && strings.HasPrefix(cm.Name, "nvsnap-criu-group-") && !aliasFailed {
			aliasFailed = true
			return true, nil, apierrors.NewInternalError(errors.New("injected"))
		}
		return false, nil, nil
	})
	// Each observation writes the capture summary, outcome refused.
	var logs strings.Builder
	lg := logrus.New()
	lg.SetOutput(&logs)
	log := logrus.NewEntry(lg)
	// The alias is the configuration's own key in another scope: written
	// beside the instance's record.
	uris := []string{"cache://cfg"}
	_ = c.recordRefusal(context.Background(), key, "", 0, uris, 1, leaderIn(pfrOld), pfrOldUID, "preflight: kv-0: MPTCP", log)
	if !aliasFailed {
		t.Fatal("no alias write was tried")
	}
	if err := c.recordRefusal(context.Background(), key, "", 0, uris, 1, leaderIn(pfrOld), pfrOldUID, "preflight: kv-0: MPTCP", log); err != nil {
		t.Fatalf("the retry did not write the alias: %v", err)
	}
	if got := strings.Count(logs.String(), "outcome="+metrics.CaptureRefused); got != 1 {
		t.Errorf("the refusal was observed %d times, want once\n%s", got, logs.String())
	}
}

// A namespace recreated under its old name while its predecessor's
// preflight is outstanding is not given the predecessor's refusal: the
// refusal is of the namespace the preflight ran in, by the UID read
// before it, so the new namespace is decided afresh.
func TestRefusalNamespaceRecreatedDuringPreflight(t *testing.T) {
	b := newRefusalBed(t, pfrOld)
	var once sync.Once
	b.onPreflight = func(ns string) {
		once.Do(func() {
			if err := b.tryRecreateNamespace(ns); err != nil {
				t.Errorf("recreating %s: %v", ns, err)
			}
		})
	}
	if !b.deliver(b.newLeader(pfrOld)) {
		t.Fatal("the capture was left to be tried again")
	}
	if b.fallsBack(pfrOld) {
		t.Error("the namespace recreated during the preflight falls back on its predecessor's refusal")
	}
	b.mu.Lock()
	b.onPreflight = nil
	b.mu.Unlock()
	if !b.deliver(b.newLeader(pfrOld)) {
		t.Fatal("the recreated namespace's capture was left to be tried again")
	}
	if n := b.preflighted(pfrOld); n != 2 {
		t.Errorf("preflights %d, want 2: the recreated namespace's instance gets its own check", n)
	}
	if !b.fallsBack(pfrOld) {
		t.Error("the recreated namespace does not fall back on its own refusal")
	}
}

// A refusal whose write committed but whose reply was lost (an
// ambiguous write error) is tried again, and the retry finds it written:
// the configuration falls back, and the refusal is observed once, its
// NvsnapCaptureRefused event and refused-capture summary included.
func TestRefusalLostWriteReplyObservedOnce(t *testing.T) {
	b := newRefusalBed(t, pfrOld)
	ctx := context.Background()
	scope, err := b.a.criuGroupScope(ctx, pfrOld)
	if err != nil {
		t.Fatal(err)
	}
	var logs strings.Builder
	lg := logrus.New()
	lg.SetOutput(&logs)
	b.a.log = lg
	rec := k8sevents.NewFakeRecorder(16)
	b.a.events = rec
	leader := b.newLeader(pfrOld)
	name := criuGroupConfigMapName(criuGroupKeyDriver(criuURI(leader), scope, b.a.keyDriver(ctx)))
	dropped := false
	b.cs.PrependReactor("create", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		cm, ok := act.(k8stesting.CreateAction).GetObject().(*corev1.ConfigMap)
		if !ok || cm.Name != name || dropped {
			return false, nil, nil
		}
		dropped = true
		// Committed; the reply is lost.
		committed := cm.DeepCopy()
		committed.Namespace = act.GetNamespace()
		if err := b.cs.Tracker().Create(corev1.SchemeGroupVersion.WithResource("configmaps"), committed, committed.Namespace); err != nil {
			t.Errorf("committing the record: %v", err)
		}
		return true, nil, apierrors.NewServerTimeout(corev1.Resource("configmaps"), "create", 1)
	})
	settled := b.deliver(leader)
	if cm, err := b.cs.CoreV1().ConfigMaps(b.a.criuFailedNamespace()).Get(ctx, name, metav1.GetOptions{}); err != nil || !strings.HasPrefix(cm.Data["reason"], preflightRefusalPrefix) {
		t.Fatalf("the dropped reply's write did not commit: %v %v", cm, err)
	}
	if !dropped {
		t.Fatal("the record's create was never tried: the preflight did not refuse")
	}
	if !settled && !b.deliver(leader) {
		t.Fatal("the retried capture was not settled")
	}
	if !b.fallsBack(pfrOld) {
		t.Error("the committed refusal does not make the namespace fall back")
	}
	if got := strings.Count(logs.String(), "outcome="+metrics.CaptureRefused); got != 1 {
		t.Errorf("refused-capture summaries: %d, want 1\n%s", got, logs.String())
	}
	events := 0
	for len(rec.Events) > 0 {
		if strings.Contains(<-rec.Events, eventCaptureRefused) {
			events++
		}
	}
	if events != 1 {
		t.Errorf("%s events: %d, want 1", eventCaptureRefused, events)
	}
}

// An alias that already exists, of an earlier instance (its companion's
// configuration restoring from an older record), is read before it is
// pointed at the refusal. A read that fails (its outcome unknown) is not
// a written alias: the refusal is not recorded as done, so the caller
// tries again, and the retry points the alias at the refusal. Taken as
// written, the alias kept leading the companion's next pod to the older
// record instead of falling back.
func TestRefusalUnreadExistingAliasIsNotWritten(t *testing.T) {
	a, cs := fallbackAgent(t)
	c := &criuAutoRestorer{a: a}
	ctx := context.Background()
	scope := fnScope(t, a)
	uris := []string{"cache://cfg", "cache://kv"}
	key := criuGroupKey(instanceConfigURIOf(uris), scope)
	older := criuGroupKey(instanceConfigURIOf([]string{"cache://cfg-old", "cache://kv"}), scope)
	aliasName := criuGroupConfigMapName(criuGroupKeyDriver("cache://kv", scope, 0))
	if _, err := cs.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: aliasName, Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap"}},
		Data:       map[string]string{"state": criuGroupStateAlias, "alias": older, "slot": "1", "slots": "1"}}, metav1.CreateOptions{}); err != nil {
		t.Fatal(err)
	}
	readFailed := false
	cs.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if act.(k8stesting.GetAction).GetName() != aliasName || readFailed {
			return false, nil, nil
		}
		readFailed = true
		return true, nil, apierrors.NewServerTimeout(corev1.Resource("configmaps"), "get", 1)
	})
	log := logrus.NewEntry(logrus.New())
	err := c.recordRefusal(ctx, key, scope, 0, uris, 1, ready(enginePod(0)), "fn-uid", "preflight: kv-0: MPTCP", log)
	if !readFailed {
		t.Fatal("the existing alias was never read: the test proves nothing")
	}
	if err == nil {
		t.Fatal("the refusal was recorded as done although its companion's alias could not be read")
	}
	if err := c.recordRefusal(ctx, key, scope, 0, uris, 1, ready(enginePod(0)), "fn-uid", "preflight: kv-0: MPTCP", log); err != nil {
		t.Fatalf("the retry did not write the alias: %v", err)
	}
	if d := getRecord(t, a, aliasName); d["alias"] != key {
		t.Fatalf("the companion's alias still leads to %q, not the refusal %q: %v", d["alias"], key, d)
	}
	if fb, ok := a.criuFallbackFor(ctx, "fn", "cache://kv", 1, ""); !ok || fb.Reason != criuGroupStateFailed {
		t.Errorf("the companion's configuration does not fall back: %+v %v", fb, ok)
	}
}

// A refusal whose write committed with its reply lost, and whose readback
// failed too, leaves its outcome unknown: the capture is tried again. The
// retry finds the record settled (it refuses the namespace) and must still
// observe the refusal this agent wrote, once: its NvsnapCaptureRefused event
// and refused-capture summary. Settled without it, both were lost.
func TestRefusalLostWriteReplyAndReadbackObservedOnce(t *testing.T) {
	b := newRefusalBed(t, pfrOld)
	ctx := context.Background()
	scope, err := b.a.criuGroupScope(ctx, pfrOld)
	if err != nil {
		t.Fatal(err)
	}
	var logs strings.Builder
	lg := logrus.New()
	lg.SetOutput(&logs)
	b.a.log = lg
	rec := k8sevents.NewFakeRecorder(16)
	b.a.events = rec
	leader := b.newLeader(pfrOld)
	name := criuGroupConfigMapName(criuGroupKeyDriver(criuURI(leader), scope, b.a.keyDriver(ctx)))
	dropped, readFailed := false, false
	b.cs.PrependReactor("create", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		cm, ok := act.(k8stesting.CreateAction).GetObject().(*corev1.ConfigMap)
		if !ok || cm.Name != name || dropped {
			return false, nil, nil
		}
		dropped = true
		committed := cm.DeepCopy()
		committed.Namespace = act.GetNamespace()
		if err := b.cs.Tracker().Create(corev1.SchemeGroupVersion.WithResource("configmaps"), committed, committed.Namespace); err != nil {
			t.Errorf("committing the record: %v", err)
		}
		return true, nil, apierrors.NewServerTimeout(corev1.Resource("configmaps"), "create", 1)
	})
	b.cs.PrependReactor("get", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
		// The readback right after the lost reply fails too.
		if !dropped || readFailed || act.(k8stesting.GetAction).GetName() != name {
			return false, nil, nil
		}
		readFailed = true
		return true, nil, apierrors.NewServerTimeout(corev1.Resource("configmaps"), "get", 1)
	})
	settled := b.deliver(leader)
	if !dropped || !readFailed {
		t.Fatalf("the reply was dropped %v, the readback failed %v: the test proves nothing", dropped, readFailed)
	}
	if settled {
		t.Fatal("a refusal whose write and readback both failed was settled")
	}
	if !b.deliver(leader) {
		t.Fatal("the retried capture was not settled")
	}
	if !b.fallsBack(pfrOld) {
		t.Error("the committed refusal does not make the namespace fall back")
	}
	if got := strings.Count(logs.String(), "outcome="+metrics.CaptureRefused); got != 1 {
		t.Errorf("refused-capture summaries: %d, want 1\n%s", got, logs.String())
	}
	events := 0
	for len(rec.Events) > 0 {
		if strings.Contains(<-rec.Events, eventCaptureRefused) {
			events++
		}
	}
	if events != 1 {
		t.Errorf("%s events: %d, want 1", eventCaptureRefused, events)
	}
}

// A later leader of an instance whose configuration is already refused in
// its namespace reaches captureGroup's settled branch, which writes the
// refusal's aliases (one per member configuration). While an alias write
// fails, the leader is not settled: settled, its companion's next pod
// could follow an older alias to a record that restores, where the
// refusal says fall back. Once the aliases are written, it settles.
func TestCaptureGroup_SettledRefusalWithAnUnwrittenAliasIsRetried(t *testing.T) {
	for _, aliasFails := range []bool{true, false} {
		saved := groupWarmupWait
		groupWarmupWait = 0
		t.Cleanup(func() { groupWarmupWait = saved })
		isController := true
		a, cs := fallbackAgent(t)
		a.specCacheURI = func(*corev1.Pod) (string, bool) { return "cache://companion", true }
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if strings.Contains(r.URL.Path, "/fn/engine-0/") {
				_ = json.NewEncoder(w).Encode([]string{"10.9.9.7"}) // the rank talks to its etcd
				return
			}
			_ = json.NewEncoder(w).Encode([]string{})
		}))
		defer srv.Close()
		_, port, err := net.SplitHostPort(strings.TrimPrefix(srv.URL, "http://"))
		if err != nil {
			t.Fatal(err)
		}
		a.config.ListenAddr = ":" + port
		ctx := context.Background()
		node := &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "gpu-1"},
			Status: corev1.NodeStatus{Addresses: []corev1.NodeAddress{{Type: corev1.NodeInternalIP, Address: "127.0.0.1"}},
				Allocatable: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("4")}}}
		if _, err := cs.CoreV1().Nodes().Create(ctx, node, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		agent := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "nvsnap-agent-g", Namespace: a.criuFailedNamespace(), Labels: map[string]string{"app": "nvsnap-agent"}},
			Spec: corev1.PodSpec{NodeName: "gpu-1"}}
		if _, err := cs.CoreV1().Pods(agent.Namespace).Create(ctx, agent, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		leader := withLibrary(admittedPod(0, 1, time.Second))
		leader.Spec.NodeName = "gpu-1"
		leader.OwnerReferences = []metav1.OwnerReference{{APIVersion: "apps/v1", Kind: "StatefulSet", Name: "engine", UID: "sts", Controller: &isController}}
		etcd := ready(&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "etcd", Namespace: "fn",
			OwnerReferences: []metav1.OwnerReference{{APIVersion: "apps/v1", Kind: "ReplicaSet", Name: "etcd", UID: "rs-etcd", Controller: &isController}}},
			Spec:   corev1.PodSpec{NodeName: "gpu-1", Containers: []corev1.Container{{Name: "etcd", Image: "etcd"}}},
			Status: corev1.PodStatus{PodIP: "10.9.9.7"}})
		for _, p := range []*corev1.Pod{leader, etcd} {
			if _, err := cs.CoreV1().Pods("fn").Create(ctx, p, metav1.CreateOptions{}); err != nil {
				t.Fatal(err)
			}
		}
		one := int32(1)
		sts := &appsv1.StatefulSet{ObjectMeta: metav1.ObjectMeta{Name: "engine", Namespace: "fn", UID: "sts"}, Spec: appsv1.StatefulSetSpec{Replicas: &one}}
		if _, err := cs.AppsV1().StatefulSets("fn").Create(ctx, sts, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		a.seedDrivers()
		// The configuration is refused in this namespace under this bundle.
		key := criuGroupKeyDriver(instanceConfigURIOf([]string{criuURI(leader), "cache://companion"}), "", a.clusterDriver(ctx).Major())
		record := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key), Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap"}},
			Data: map[string]string{"state": criuGroupStateFailed, "reason": preflightRefusalPrefix + "etcd: MPTCP", "captures": "0", "size": "2",
				refusalKeyPrefix + "fn-uid": a.currentBundle() + "/n0-1", groupAgentBundleKey: a.currentBundle()}}
		if _, err := cs.CoreV1().ConfigMaps(a.criuFailedNamespace()).Create(ctx, record, metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
		aliasTried := false
		cs.PrependReactor("create", "configmaps", func(act k8stesting.Action) (bool, runtime.Object, error) {
			cm, ok := act.(k8stesting.CreateAction).GetObject().(*corev1.ConfigMap)
			if !ok || cm.Data["state"] != criuGroupStateAlias {
				return false, nil, nil
			}
			aliasTried = true
			if aliasFails {
				return true, nil, apierrors.NewServerTimeout(corev1.Resource("configmaps"), "create", 1)
			}
			return false, nil, nil
		})
		var logs strings.Builder
		lg := logrus.New()
		lg.SetOutput(&logs)
		a.log = lg
		retry := (&criuAutoRestorer{a: a}).captureGroup(ctx, leader, "", 1)
		if !aliasTried {
			t.Fatalf("aliasFails=%v: no alias was written: the leader never reached the settled branch (record %s, bundle %q)\n%s", aliasFails, key, a.currentBundle(), logs.String())
		}
		if retry != aliasFails {
			t.Errorf("aliasFails=%v: captureGroup retry=%v, want %v\n%s", aliasFails, retry, aliasFails, logs.String())
		}
	}
}
