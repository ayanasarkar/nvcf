// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/sirupsen/logrus"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	k8stesting "k8s.io/client-go/testing"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/dynamic"
	dynamicfake "k8s.io/client-go/dynamic/fake"
	"k8s.io/client-go/kubernetes"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	typedcorev1 "k8s.io/client-go/kubernetes/typed/core/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

func kubeRank(ns, name, uid, ip, discovery string) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: name, UID: types.UID(uid)},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "main", Env: []corev1.EnvVar{
			{Name: "DYN_NAMESPACE", Value: "qwen"},
			{Name: "DYN_DISCOVERY_BACKEND", Value: discovery},
		}}}},
		Status: corev1.PodStatus{PodIP: ip},
	}
}

// workerSpec is a DynamoWorkerMetadata spec as Dynamo 1.5 writes it.
func workerSpec(ip string) map[string]any {
	return map[string]any{"data": map[string]any{
		"endpoints": map[string]any{"qwen/backend/generate/1c4c": map[string]any{
			"instance_id": int64(7965170713353809), "namespace": "qwen",
			"transport": map[string]any{"tcp": ip + ":44325/1c4c47d2f1de51/generate"},
		}},
		"event_channels": map[string]any{"kv": map[string]any{
			"transport": map[string]any{"kind": "Zmq", "config": map[string]any{"endpoint": "tcp://" + ip + ":34203"}},
		}},
		"model_cards": map[string]any{"qwen/backend/generate/1c4c": map[string]any{
			"card_json": map[string]any{
				"display_name": "Qwen 1.2.3.4",
				"extra_files":  []any{map[string]any{"path": "http://" + ip + ":9090/v1/metadata/qwen/tokenizer.json"}},
			},
		}},
	}}
}

func workerCR(ns, name, ownerName, ownerUID string, controller bool, spec map[string]any) *unstructured.Unstructured {
	u := &unstructured.Unstructured{Object: map[string]any{
		"apiVersion": "nvidia.com/v1alpha1", "kind": "DynamoWorkerMetadata",
		"metadata": map[string]any{"name": name, "namespace": ns},
		"spec":     spec,
	}}
	u.SetOwnerReferences([]metav1.OwnerReference{{APIVersion: "v1", Kind: "Pod", Name: ownerName, UID: types.UID(ownerUID), Controller: &controller}})
	return u
}

func fakeDyn(objs ...runtime.Object) *dynamicfake.FakeDynamicClient {
	return dynamicfake.NewSimpleDynamicClientWithCustomListKinds(runtime.NewScheme(),
		map[schema.GroupVersionResource]string{dynamoWorkerMetadata: "DynamoWorkerMetadataList"}, objs...)
}

// moveIn moves old to new in the string s, as movePodAddresses moves a
// registration's strings.
func moveIn(t *testing.T, s string, old, new []string) string {
	t.Helper()
	raw, _ := json.Marshal(map[string]any{"transport": map[string]any{"k": s}})
	v, err := movePodAddresses(raw, old, new)
	if err != nil {
		t.Fatalf("movePodAddresses(%q): %v", s, err)
	}
	return v["transport"].(map[string]any)["k"].(string)
}

func TestMovePodAddressesWholeAddressOnly(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"10.0.0.1:80/x", "10.9.9.9:80/x"},
		{"tcp://10.0.0.1:5", "tcp://10.9.9.9:5"},
		{"10.0.0.12:80", "10.0.0.12:80"},                     // a longer address
		{"110.0.0.1:80", "110.0.0.1:80"},                     // a longer address
		{"10.0.0.1.5", "10.0.0.1.5"},                         // not an address
		{"a10.0.0.1", "a10.0.0.1"},                           // not a host
		{"10.0.0.1:80/10.0.0.1/x", "10.9.9.9:80/10.0.0.1/x"}, // the host only, not the path
		{"http://10.0.0.1:9/v1/10.0.0.1/t?h=10.0.0.1", "http://10.9.9.9:9/v1/10.0.0.1/t?h=10.0.0.1"},
	} {
		// The other addresses are the destination's too: only what moves is
		// at issue here, not what foreignAddress refuses.
		if got := moveIn(t, tc.in, []string{"10.0.0.1"}, []string{"10.9.9.9", "10.0.0.12", "110.0.0.1"}); got != tc.want {
			t.Errorf("moved %q = %q, want %q", tc.in, got, tc.want)
		}
	}
	if got := moveIn(t, "[fd00:0::5]:1/fd00::5", []string{"fd00::5"}, []string{"fd00:1::7"}); got != "[fd00:1::7]:1/fd00::5" {
		t.Errorf("moved IPv6 = %q", got)
	}
}

// The host a peer connects to is found in a URL (its host only) or at the
// head of a transport string: an address in any of its forms, a name, or
// a host that cannot be told (an IPv6 address with its port and no
// brackets). Other text names none.
func TestEndpointHost(t *testing.T) {
	for _, tc := range []struct {
		in        string
		transport bool
		want      string
	}{
		{"tcp://10.0.0.1:5/1.2.3/4.5.6.7.8", false, "10.0.0.1"},
		{"http://10.0.0.5:9/v1/10.0.0.6/x?h=10.0.0.7", false, "10.0.0.5"},
		{"http://u@10.0.0.5/x", false, "10.0.0.5"},
		{"[fd00:0::5]:44325/x", true, "fd00::5"},
		{"tcp://[fd00::5]:1", false, "fd00::5"},
		{"fd00::5:44325/x", true, "unclear"},
		{"at 12:34:56", true, "unclear"}, // text before a port: a host it cannot tell, refused
		{"at 12h34", true, "none"},
		{"10.0.0.5:9090", true, "10.0.0.5"},
		{"10.0.0.5:9090", false, "none"},
		{"::ffff:10.0.0.5", true, "mapped 10.0.0.5"},
		{"[::ffff:a00:5]:1", true, "mapped 10.0.0.5"},
		{"worker-old:44325/x", true, "name"},
		{"http://worker-old/tokenizer.json", false, "name"},
		{"Zmq", true, "none"},
		{"Worker [fd00::5]", false, "none"},
	} {
		h, ok := endpointHost(tc.in, tc.transport)
		got := "none"
		switch {
		case !ok:
		case h.kind == hostName:
			got = "name"
		case h.kind == hostUnclear:
			got = "unclear"
		case h.mapped:
			got = "mapped " + h.addr.String()
		default:
			got = h.addr.String()
		}
		if got != tc.want {
			t.Errorf("endpointHost(%q, %v) = %s, want %s", tc.in, tc.transport, got, tc.want)
		}
	}
}

func TestMovePodAddresses(t *testing.T) {
	raw, _ := json.Marshal(workerSpec("10.0.0.1"))
	got, err := movePodAddresses(raw, []string{"10.0.0.1"}, []string{"10.9.9.9"})
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(got)
	s := string(b)
	// The model card's files are fetched from the worker's system port by
	// a frontend that has not loaded the model.
	for _, want := range []string{`"tcp":"10.9.9.9:44325/1c4c47d2f1de51/generate"`, `"endpoint":"tcp://10.9.9.9:34203"`,
		`"path":"http://10.9.9.9:9090/v1/metadata/qwen/tokenizer.json"`, `"display_name":"Qwen 1.2.3.4"`} {
		if !strings.Contains(s, want) {
			t.Errorf("spec lacks %s: %s", want, s)
		}
	}
	// The instance ID survives as the integer it was, not a float.
	if !strings.Contains(s, `"instance_id":7965170713353809`) {
		t.Errorf("instance_id changed: %s", s)
	}
}

// An IPv6 address written with its low 32 bits as a dotted quad moves as
// the IPv6 address it is: its embedded IPv4 text is not moved first as
// the captured pod's IPv4 address, which would leave an address neither
// pod has and refuse the registration.
func TestMovePodAddressesMixedNotationIPv6(t *testing.T) {
	raw, _ := json.Marshal(map[string]any{"transport": map[string]any{"tcp": "[2001:db8::10.0.0.1]:8000/path"}})
	if other := foreignAddress(raw, []string{"10.0.0.1", "2001:db8::a00:1"}); other != "" {
		t.Fatalf("the capture would refuse the registration (%s)", other)
	}
	got, err := movePodAddresses(raw, []string{"10.0.0.1", "2001:db8::a00:1"}, []string{"10.0.0.2", "fd00::2"})
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(got)
	if want := `"tcp":"[fd00::2]:8000/path"`; !strings.Contains(string(b), want) {
		t.Errorf("spec lacks %s: %s", want, b)
	}
}

func TestRegistrationsOf(t *testing.T) {
	ctx := context.Background()
	pod := kubeRank("a", "worker-x", "u1", "10.0.0.1", "kubernetes")
	a := &Agent{dynClient: fakeDyn(
		workerCR("a", "worker-x", "worker-x", "u1", true, workerSpec("10.0.0.1")),
		workerCR("a", "worker-x-sidecar", "worker-x", "u1", false, workerSpec("10.0.0.1")),
		workerCR("a", "worker-y", "worker-y", "u2", true, workerSpec("10.0.0.2")), // another pod's
	)}
	got, err := a.registrationsOf(ctx, pod)
	if err != nil {
		t.Fatal(err)
	}
	if got.PodIP != "10.0.0.1" || len(got.Objects) != 2 {
		t.Fatalf("got %+v, want the pod's two objects at 10.0.0.1", got)
	}
	suffixes := map[string]bool{}
	for _, o := range got.Objects {
		suffixes[o.Suffix] = o.Controller
	}
	if c, ok := suffixes[""]; !ok || !c {
		t.Errorf("main container's object: %v", suffixes)
	}
	if c, ok := suffixes["-sidecar"]; !ok || c {
		t.Errorf("sidecar's object: %v", suffixes)
	}
}

func TestRegistrationsOfFailsClosed(t *testing.T) {
	ctx := context.Background()
	for _, tc := range []struct {
		name string
		a    *Agent
		pod  *corev1.Pod
		want string
	}{
		{"no client", &Agent{}, kubeRank("a", "w", "u1", "10.0.0.1", "kubernetes"), "no client"},
		{"not registered", &Agent{dynClient: fakeDyn()}, kubeRank("a", "w", "u1", "10.0.0.1", "kubernetes"), "has not registered"},
		{"no address", &Agent{dynClient: fakeDyn()}, kubeRank("a", "w", "u1", "", "kubernetes"), "no IPv4"},
		{"another address", &Agent{dynClient: fakeDyn(workerCR("a", "w", "w", "u1", true, workerSpec("10.0.0.7")))},
			kubeRank("a", "w", "u1", "10.0.0.1", "kubernetes"), "serves at 10.0.0.7"},
		{"a URL at another address", &Agent{dynClient: fakeDyn(workerCR("a", "w", "w", "u1", true, func() map[string]any {
			s := workerSpec("10.0.0.1")
			card := s["data"].(map[string]any)["model_cards"].(map[string]any)["qwen/backend/generate/1c4c"].(map[string]any)["card_json"].(map[string]any)
			card["extra_files"] = []any{map[string]any{"path": "http://10.0.0.8:9090/x"}}
			return s
		}()))}, kubeRank("a", "w", "u1", "10.0.0.1", "kubernetes"), "serves at 10.0.0.8"},
		{"misnamed", &Agent{dynClient: fakeDyn(workerCR("a", "other", "w", "u1", true, workerSpec("10.0.0.1")))},
			kubeRank("a", "w", "u1", "10.0.0.1", "kubernetes"), "not named after it"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := tc.a.registrationsOf(ctx, tc.pod); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Errorf("err = %v, want %q", err, tc.want)
			}
		})
	}
}

func TestRecordRegistrationsSkipsOtherRanks(t *testing.T) {
	a := &Agent{dynClient: fakeDyn(workerCR("a", "w1", "w1", "u1", true, workerSpec("10.0.0.1")))}
	data, err := a.recordRegistrations(context.Background(), []*corev1.Pod{
		kubeRank("a", "w0", "u0", "10.0.0.0", "etcd"),
		kubeRank("a", "w1", "u1", "10.0.0.1", "kubernetes"),
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := data[fmt.Sprintf(kubeRegistrationKey, 0)]; ok || len(data) != 1 || data[fmt.Sprintf(kubeRegistrationKey, 1)] == "" {
		t.Errorf("got keys %v, want rank 1's only", data)
	}
}

func TestWriteRegistrations(t *testing.T) {
	ctx := context.Background()
	src := &Agent{dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, workerSpec("10.0.0.1")))}
	record, err := src.recordRegistrations(ctx, []*corev1.Pod{kubeRank("a", "w-old", "u-old", "10.0.0.1", "kubernetes")})
	if err != nil {
		t.Fatal(err)
	}
	dyn := fakeDyn()
	dst := &Agent{dynClient: dyn, kubeClient: k8sfake.NewSimpleClientset(), log: logrus.New()}
	placeholder := kubeRank("b", "w-new", "u-new", "10.0.0.2", "kubernetes")
	write := func() error {
		later, err := dst.writeRegistrations(ctx, record, []*corev1.Pod{placeholder})
		if err != nil {
			return err
		}
		return dst.writeRestoredRegistrations(ctx, later)
	}
	if err := write(); err != nil {
		t.Fatal(err)
	}
	got, err := dyn.Resource(dynamoWorkerMetadata).Namespace("b").Get(ctx, "w-new", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	refs := got.GetOwnerReferences()
	if len(refs) != 1 || refs[0].UID != "u-new" || refs[0].Name != "w-new" || refs[0].Controller == nil || !*refs[0].Controller {
		t.Errorf("owner %+v, want the placeholder as controller", refs)
	}
	b, _ := json.Marshal(got.Object["spec"])
	if !strings.Contains(string(b), "10.0.0.2:44325/1c4c47d2f1de51/generate") || !strings.Contains(string(b), "http://10.0.0.2:9090/") || strings.Contains(string(b), "10.0.0.1") {
		t.Errorf("transports not moved to the placeholder's address: %s", b)
	}
	// Driven again: the placeholder's own object is overwritten.
	if err := write(); err != nil {
		t.Errorf("second write: %v", err)
	}
}

func TestWriteRegistrationsFailsClosed(t *testing.T) {
	ctx := context.Background()
	src := &Agent{dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, workerSpec("10.0.0.1")))}
	record, err := src.recordRegistrations(ctx, []*corev1.Pod{kubeRank("a", "w-old", "u-old", "10.0.0.1", "kubernetes")})
	if err != nil {
		t.Fatal(err)
	}
	placeholder := kubeRank("b", "w-new", "u-new", "10.0.0.2", "kubernetes")
	// Another pod's object of that name.
	taken := &Agent{dynClient: fakeDyn(workerCR("b", "w-new", "w-new", "u-other", true, workerSpec("10.0.0.3"))), kubeClient: k8sfake.NewSimpleClientset()}
	if _, err := taken.writeRegistrations(ctx, record, []*corev1.Pod{placeholder}); err == nil {
		t.Error("overwrote another pod's registration")
	}
	// A Kubernetes rank whose capture kept nothing.
	if _, err := (&Agent{dynClient: fakeDyn()}).writeRegistrations(ctx, map[string]string{}, []*corev1.Pod{placeholder}); err == nil {
		t.Error("restored a Kubernetes rank without its registration")
	}
	// An etcd rank needs nothing.
	if _, err := (&Agent{}).writeRegistrations(ctx, map[string]string{}, []*corev1.Pod{kubeRank("b", "e", "u", "10.0.0.4", "etcd")}); err != nil {
		t.Errorf("etcd rank: %v", err)
	}
	// No address yet.
	noIP := kubeRank("b", "w-new", "u-new", "", "kubernetes")
	if _, err := (&Agent{dynClient: fakeDyn(), kubeClient: k8sfake.NewSimpleClientset()}).writeRegistrations(ctx, record, []*corev1.Pod{noIP}); err == nil {
		t.Error("wrote a registration without the placeholder's address")
	}
}

func TestWriteRegistrationsRefusesASecondReplica(t *testing.T) {
	ctx := context.Background()
	src := &Agent{dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, workerSpec("10.0.0.1")))}
	record, err := src.recordRegistrations(ctx, []*corev1.Pod{kubeRank("a", "w-old", "u-old", "10.0.0.1", "kubernetes")})
	if err != nil {
		t.Fatal(err)
	}
	first := kubeRank("b", "w-1", "u-1", "10.0.0.2", "kubernetes")
	second := kubeRank("b", "w-2", "u-2", "10.0.0.3", "kubernetes")
	other := kubeRank("c", "w-3", "u-3", "10.0.0.4", "kubernetes")
	kc := k8sfake.NewSimpleClientset(first, second, other)
	a := &Agent{dynClient: fakeDyn(), kubeClient: kc}
	if _, err := a.writeRegistrations(ctx, record, []*corev1.Pod{first}); err != nil {
		t.Fatal(err)
	}
	// Its own again: fine.
	if _, err := a.writeRegistrations(ctx, record, []*corev1.Pod{first}); err != nil {
		t.Errorf("rewrite of its own: %v", err)
	}
	// Another replica of the same capture in the namespace: refused.
	if _, err := a.writeRegistrations(ctx, record, []*corev1.Pod{second}); err == nil || !strings.Contains(err.Error(), "7965170713353809") {
		t.Errorf("err = %v, want the shared instance ID refused", err)
	}
	// In another namespace the IDs are free: a frontend lists its own.
	if _, err := a.writeRegistrations(ctx, record, []*corev1.Pod{other}); err != nil {
		t.Errorf("another namespace: %v", err)
	}
	// The first replica gone: its claim is taken over.
	if err := kc.CoreV1().Pods("b").Delete(ctx, "w-1", metav1.DeleteOptions{}); err != nil {
		t.Fatal(err)
	}
	if _, err := (&Agent{dynClient: fakeDyn(), kubeClient: kc}).writeRegistrations(ctx, record, []*corev1.Pod{second}); err != nil {
		t.Errorf("after the holder went: %v", err)
	}
}

// Two restores of one capture at once: the claim lets one through, though
// neither sees the other's registration yet.
func TestClaimInstanceIDIsExclusive(t *testing.T) {
	ctx := context.Background()
	p1 := kubeRank("b", "w-1", "u-1", "10.0.0.2", "kubernetes")
	p2 := kubeRank("b", "w-2", "u-2", "10.0.0.3", "kubernetes")
	kc := k8sfake.NewSimpleClientset(p1, p2)
	a := &Agent{kubeClient: kc}
	if err := a.claimInstanceID(ctx, p1, "42"); err != nil {
		t.Fatal(err)
	}
	if err := a.claimInstanceID(ctx, p2, "42"); err == nil {
		t.Error("a second live pod claimed the same instance ID")
	}
	if err := a.claimInstanceID(ctx, p1, "42"); err != nil {
		t.Errorf("its own claim again: %v", err)
	}
}

// The captured pod is deleted as its replacement is admitted; its
// registration outlives it. It must not refuse the replacement's restore.
func TestWriteRegistrationsIgnoresTheTerminatingSource(t *testing.T) {
	ctx := context.Background()
	srcPod := kubeRank("a", "w-old", "u-old", "10.0.0.1", "kubernetes")
	now := metav1.Now()
	srcPod.DeletionTimestamp = &now
	cr := workerCR("a", "w-old", "w-old", "u-old", true, workerSpec("10.0.0.1"))
	record, err := (&Agent{dynClient: fakeDyn(cr)}).recordRegistrations(ctx, []*corev1.Pod{kubeRank("a", "w-old", "u-old", "10.0.0.1", "kubernetes")})
	if err != nil {
		t.Fatal(err)
	}
	ph := kubeRank("a", "w-new", "u-new", "10.0.0.2", "kubernetes")
	a := &Agent{dynClient: fakeDyn(cr), kubeClient: k8sfake.NewSimpleClientset(srcPod, ph)}
	if _, err := a.writeRegistrations(ctx, record, []*corev1.Pod{ph}); err != nil {
		t.Errorf("refused by the terminating source's registration: %v", err)
	}
	// The source still running (not terminating): refused.
	srcPod.DeletionTimestamp = nil
	b := &Agent{dynClient: fakeDyn(cr), kubeClient: k8sfake.NewSimpleClientset(srcPod, ph)}
	if _, err := b.writeRegistrations(ctx, record, []*corev1.Pod{ph}); err == nil {
		t.Error("restored beside the running pod that registers the same IDs")
	}
}

func TestDeleteRegistrations(t *testing.T) {
	ctx := context.Background()
	dyn := fakeDyn(workerCR("b", "w", "w", "u", true, workerSpec("10.0.0.2")), workerCR("b", "x", "x", "u2", true, workerSpec("10.0.0.3")))
	if err := (&Agent{dynClient: dyn}).deleteRegistrations(ctx, "b", "u"); err != nil {
		t.Fatal(err)
	}
	l, _ := dyn.Resource(dynamoWorkerMetadata).Namespace("b").List(ctx, metav1.ListOptions{})
	if len(l.Items) != 1 || l.Items[0].GetName() != "x" {
		t.Errorf("left %d objects, want only x", len(l.Items))
	}
}

func TestForeignAddressNamedHost(t *testing.T) {
	spec := workerSpec("10.0.0.1")
	spec["data"].(map[string]any)["endpoints"].(map[string]any)["qwen/backend/generate/1c4c"].(map[string]any)["transport"] =
		map[string]any{"tcp": "worker-0.svc.cluster.local:44325/1c4c/generate"}
	raw, _ := json.Marshal(spec)
	if got := foreignAddress(raw, []string{"10.0.0.1"}); got == "" {
		t.Error("a transport naming a host passed: the restore cannot move it")
	}
	raw, _ = json.Marshal(workerSpec("10.0.0.1"))
	if got := foreignAddress(raw, []string{"10.0.0.1"}); got != "" {
		t.Errorf("own address flagged: %s", got)
	}
}

func TestInstanceIDs(t *testing.T) {
	raw, _ := json.Marshal(workerSpec("10.0.0.1"))
	if got := instanceIDs(raw); len(got) != 1 || got[0] != "7965170713353809" {
		t.Errorf("got %v", got)
	}
}

// A placeholder starting cold in place keeps no restored registration: when
// it cannot be removed, the pod is deleted instead of starting in place.
func TestColdInPlaceAllowed(t *testing.T) {
	ctx := context.Background()
	log := logrus.NewEntry(logrus.New())
	dyn := fakeDyn(workerCR("b", "w", "w", "u", true, workerSpec("10.0.0.2")))
	a := &Agent{dynClient: dyn}
	if !a.coldInPlaceAllowed(ctx, "b", "u", false, log) {
		t.Error("etcd worker: not allowed in place")
	}
	if !a.coldInPlaceAllowed(ctx, "b", "u", true, log) {
		t.Error("registration removed: not allowed in place")
	}
	if l, _ := dyn.Resource(dynamoWorkerMetadata).Namespace("b").List(ctx, metav1.ListOptions{}); len(l.Items) != 0 {
		t.Errorf("registration left: %d", len(l.Items))
	}
	failing := fakeDyn(workerCR("b", "w", "w", "u", true, workerSpec("10.0.0.2")))
	failing.PrependReactor("delete", "dynamoworkermetadatas", func(k8stesting.Action) (bool, runtime.Object, error) {
		return true, nil, errors.New("apiserver unavailable")
	})
	if (&Agent{dynClient: failing}).coldInPlaceAllowed(ctx, "b", "u", true, log) {
		t.Error("registration not removed: allowed in place; want the pod deleted")
	}
}

// Deletes are bound to the listed object's UID.
func TestDeleteRegistrationsPreconditionUID(t *testing.T) {
	ctx := context.Background()
	cr := workerCR("b", "w", "w", "u", true, workerSpec("10.0.0.2"))
	cr.SetUID("obj-1")
	dyn := fakeDyn(cr)
	var got *metav1.Preconditions
	dyn.PrependReactor("delete", "dynamoworkermetadatas", func(act k8stesting.Action) (bool, runtime.Object, error) {
		got = act.(k8stesting.DeleteAction).GetDeleteOptions().Preconditions
		return true, nil, apierrors.NewConflict(schema.GroupResource{Group: "nvidia.com", Resource: "dynamoworkermetadatas"}, "w", errors.New("uid differs"))
	})
	if err := (&Agent{dynClient: dyn}).deleteRegistrations(ctx, "b", "u"); err != nil {
		t.Fatalf("a replaced object (Conflict) is an error: %v", err)
	}
	if got == nil || got.UID == nil || *got.UID != "obj-1" {
		t.Errorf("delete preconditions %+v, want UID obj-1", got)
	}
}

func TestForeignAddressURLHostWithoutPort(t *testing.T) {
	spec := workerSpec("10.0.0.1")
	spec["data"].(map[string]any)["model_card"] = map[string]any{"tokenizer": map[string]any{"hf_tokenizer_json": map[string]any{"path": "http://worker-old/tokenizer.json"}}}
	raw, _ := json.Marshal(spec)
	if got := foreignAddress(raw, []string{"10.0.0.1"}); got == "" {
		t.Error("a URL naming another host without a port passed")
	}
	spec["data"].(map[string]any)["model_card"] = map[string]any{"tokenizer": map[string]any{"hf_tokenizer_json": map[string]any{"path": "http://10.0.0.1/tokenizer.json"}}}
	raw, _ = json.Marshal(spec)
	if got := foreignAddress(raw, []string{"10.0.0.1"}); got != "" {
		t.Errorf("own address without a port flagged: %s", got)
	}
}

// containerModeRank is a rank in container discovery mode whose GPU
// container has no readiness probe: ready while it is a placeholder.
func containerModeRank(ns, name, uid, ip string) *corev1.Pod {
	p := kubeRank(ns, name, uid, ip, "kubernetes")
	p.Spec.Containers[0].Resources.Limits = corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("1")}
	p.Spec.Containers[0].Env = append(p.Spec.Containers[0].Env, corev1.EnvVar{Name: "DYN_KUBE_DISCOVERY_MODE", Value: "container"})
	return p
}

// Every Kubernetes-discovery rank is captured under one key, probed or
// not, in either mode; the key earlier captures used for some ranks is
// still read, for its instance IDs too (identity pool).
func TestRecordRegistrationsOneKey(t *testing.T) {
	ctx := context.Background()
	a := &Agent{dynClient: fakeDyn(
		workerCR("a", "w0", "w0", "u0", true, workerSpec("10.0.0.1")),
		workerCR("a", "w1", "w1", "u1", true, workerSpec("10.0.0.2")),
		workerCR("a", "w2", "w2", "u2", true, workerSpec("10.0.0.3")),
	)}
	probed := containerModeRank("a", "w1", "u1", "10.0.0.2")
	probed.Spec.Containers[0].ReadinessProbe = &corev1.Probe{}
	data, err := a.recordRegistrations(ctx, []*corev1.Pod{
		kubeRank("a", "w0", "u0", "10.0.0.1", "kubernetes"),
		probed,
		containerModeRank("a", "w2", "u2", "10.0.0.3"),
	})
	if err != nil {
		t.Fatalf("a container-mode rank without a readiness probe refused: %v", err)
	}
	for i := 0; i < 3; i++ {
		if data[fmt.Sprintf(kubeRegistrationKey, i)] == "" || data[fmt.Sprintf(kubeRegistrationAfterRestoreKey, i)] != "" {
			t.Errorf("rank %d: keys %v, want kubeRegistrations.%d only", i, data, i)
		}
	}
	if ids := recordInstanceIDs(map[string]string{fmt.Sprintf(kubeRegistrationAfterRestoreKey, 2): data[fmt.Sprintf(kubeRegistrationKey, 2)]}); len(ids) != 1 {
		t.Errorf("instance IDs under the earlier key: %v", ids)
	}
}

// Nothing routes to a placeholder before its restore, probed or not: each
// rank's registration is only checked and its instance IDs claimed before
// the restore, and written once the restore succeeded.
func TestWriteRegistrationsClaimsBeforeWritesAfter(t *testing.T) {
	ctx := context.Background()
	src := &Agent{dynClient: fakeDyn(
		workerCR("a", "lead-old", "lead-old", "u-l", true, workerSpec("10.0.0.1")),
		workerCR("a", "wkr-old", "wkr-old", "u-w", true, workerSpec("10.0.0.5")),
	)}
	leader := containerModeRank("a", "lead-old", "u-l", "10.0.0.1")
	leader.Spec.Containers[0].ReadinessProbe = &corev1.Probe{}
	record, err := src.recordRegistrations(ctx, []*corev1.Pod{leader, containerModeRank("a", "wkr-old", "u-w", "10.0.0.5")})
	if err != nil {
		t.Fatal(err)
	}
	// Rank 1 is another instance ID, as each pod of a gang is.
	var r1 rankRegistrations
	_ = json.Unmarshal([]byte(record[fmt.Sprintf(kubeRegistrationKey, 1)]), &r1)
	r1.Objects[0].Spec = json.RawMessage(strings.Replace(string(r1.Objects[0].Spec), "7965170713353809", "1111", 1))
	b, _ := json.Marshal(r1)
	record[fmt.Sprintf(kubeRegistrationKey, 1)] = string(b)

	dyn := fakeDyn()
	kc := k8sfake.NewSimpleClientset()
	dst := &Agent{dynClient: dyn, kubeClient: kc, log: logrus.New()}
	// The placeholders have their pods' spec: the leader's probe too.
	newLeader := containerModeRank("b", "lead-new", "u-L", "10.0.1.1")
	newLeader.Spec.Containers[0].ReadinessProbe = &corev1.Probe{}
	ph := []*corev1.Pod{newLeader, containerModeRank("b", "wkr-new", "u-W", "10.0.1.5")}
	later, err := dst.writeRegistrations(ctx, record, ph)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"lead-new", "wkr-new"} {
		if _, err := dyn.Resource(dynamoWorkerMetadata).Namespace("b").Get(ctx, name, metav1.GetOptions{}); !apierrors.IsNotFound(err) {
			t.Errorf("%s's registration exists before its restore (err %v): a frontend routes to its placeholder", name, err)
		}
	}
	if len(later) != 2 || later[0].name != "lead-new" || later[1].name != "wkr-new" {
		t.Fatalf("left for after the restore: %+v", later)
	}
	// Its instance ID is claimed already: a second replica is refused
	// before it restores.
	if _, err := kc.CoreV1().ConfigMaps("b").Get(ctx, instanceClaimPrefix+"1111", metav1.GetOptions{}); err != nil {
		t.Errorf("the unprobed rank's instance ID is not claimed before the restore: %v", err)
	}
	if err := dst.writeRestoredRegistrations(ctx, later); err != nil {
		t.Fatal(err)
	}
	got, err := dyn.Resource(dynamoWorkerMetadata).Namespace("b").Get(ctx, "wkr-new", metav1.GetOptions{})
	if err != nil {
		t.Fatalf("not written after the restore: %v", err)
	}
	if refs := got.GetOwnerReferences(); len(refs) != 1 || refs[0].UID != "u-W" {
		t.Errorf("owner %+v, want the placeholder", refs)
	}
	sb, _ := json.Marshal(got.Object["spec"])
	if !strings.Contains(string(sb), "10.0.1.5:44325") || strings.Contains(string(sb), "10.0.0.5") {
		t.Errorf("not moved to the placeholder's address: %s", sb)
	}
}

// dualStack gives pod its IPv4 address first and an IPv6 address second,
// as a dual-stack cluster lists them.
func dualStack(pod *corev1.Pod, v6 string) *corev1.Pod {
	pod.Status.PodIPs = []corev1.PodIP{{IP: pod.Status.PodIP}, {IP: v6}}
	return pod
}

// workerSpecV6 is workerSpec that also serves at the IPv6 address v6.
func workerSpecV6(ip, v6 string) map[string]any {
	spec := workerSpec(ip)
	for _, e := range spec["data"].(map[string]any)["endpoints"].(map[string]any) {
		e.(map[string]any)["transport"].(map[string]any)["tcp6"] = "[" + v6 + "]:44325/1c4c47d2f1de51/generate"
	}
	return spec
}

// The registration of an unprobed, IPv4-primary dual-stack follower,
// written after its restore, advertises the destination pod's IPv6
// address, not the captured pod's. A destination with no IPv6 address
// gets no registration: the old address is never advertised.
func TestWriteRegistrationsDeferredDualStackFollower(t *testing.T) {
	for _, tc := range []struct {
		name  string
		dstV6 string
	}{
		{"dual-stack destination", "fd00:1::5"},
		{"IPv4-only destination", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			src := &Agent{dynClient: fakeDyn(workerCR("a", "wkr-old", "wkr-old", "u-w", true, workerSpecV6("10.0.0.5", "fd00:0::5")))}
			record, err := src.recordRegistrations(ctx, []*corev1.Pod{dualStack(containerModeRank("a", "wkr-old", "u-w", "10.0.0.5"), "fd00::5")})
			if err != nil {
				t.Fatal(err)
			}
			dyn := fakeDyn()
			dst := &Agent{dynClient: dyn, kubeClient: k8sfake.NewSimpleClientset(), log: logrus.New()}
			ph := containerModeRank("b", "wkr-new", "u-W", "10.0.1.5")
			if tc.dstV6 != "" {
				dualStack(ph, tc.dstV6)
			}
			later, err := dst.writeRegistrations(ctx, record, []*corev1.Pod{ph})
			if err == nil {
				err = dst.writeRestoredRegistrations(ctx, later)
			}
			got, gerr := dyn.Resource(dynamoWorkerMetadata).Namespace("b").Get(ctx, "wkr-new", metav1.GetOptions{})
			if tc.dstV6 == "" {
				if err == nil || gerr == nil {
					t.Fatalf("an IPv4-only destination: err %v, registration written %v; want it refused, none written", err, gerr == nil)
				}
				return
			}
			if err != nil || gerr != nil {
				t.Fatalf("write: %v; get: %v", err, gerr)
			}
			sb, _ := json.Marshal(got.Object["spec"])
			if !strings.Contains(string(sb), "[fd00:1::5]:44325") {
				t.Errorf("the advertised IPv6 address is not the destination pod's: %s", sb)
			}
			if strings.Contains(string(sb), "fd00:0::5") || strings.Contains(string(sb), "fd00::5]") || strings.Contains(string(sb), "10.0.0.5") {
				t.Errorf("the captured pod's address is still advertised: %s", sb)
			}
		})
	}
}

// modeByReference sets the container's discovery mode through another
// variable, $(MODE), which Kubernetes expands to value.
func modeByReference(pod *corev1.Pod, value string) *corev1.Pod {
	c := &pod.Spec.Containers[0]
	env := []corev1.EnvVar{{Name: "MODE", Value: value}}
	for _, e := range c.Env {
		if e.Name == "DYN_KUBE_DISCOVERY_MODE" {
			e.Value = "$(MODE)"
		}
		env = append(env, e)
	}
	c.Env = env
	return pod
}

// Whether a registration waits for the restore is decided from the
// destination placeholder, not from the captured pod. A rollout that drops
// the readiness probe (the process hash unchanged) leaves a placeholder a
// frontend routes to while it is still a placeholder; so does a discovery
// mode set through $(VAR), which Kubernetes expands to "container".
func TestWriteRegistrationsDecidesFromTheDestination(t *testing.T) {
	for _, tc := range []struct {
		name     string
		src, dst func() *corev1.Pod
	}{
		{"probe dropped on rollout",
			func() *corev1.Pod {
				p := containerModeRank("a", "wkr-old", "u-w", "10.0.0.5")
				p.Spec.Containers[0].ReadinessProbe = &corev1.Probe{}
				return p
			},
			func() *corev1.Pod { return containerModeRank("b", "wkr-new", "u-W", "10.0.1.5") }},
		{"mode $(MODE) resolves to container",
			func() *corev1.Pod {
				return modeByReference(containerModeRank("a", "wkr-old", "u-w", "10.0.0.5"), "container")
			},
			func() *corev1.Pod {
				return modeByReference(containerModeRank("b", "wkr-new", "u-W", "10.0.1.5"), "container")
			}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			src := &Agent{dynClient: fakeDyn(workerCR("a", "wkr-old", "wkr-old", "u-w", true, workerSpec("10.0.0.5")))}
			record, err := src.recordRegistrations(ctx, []*corev1.Pod{tc.src()})
			if err != nil {
				t.Fatal(err)
			}
			dyn := fakeDyn()
			dst := &Agent{dynClient: dyn, kubeClient: k8sfake.NewSimpleClientset(), log: logrus.New()}
			later, err := dst.writeRegistrations(ctx, record, []*corev1.Pod{tc.dst()})
			if err != nil {
				t.Fatal(err)
			}
			if _, err := dyn.Resource(dynamoWorkerMetadata).Namespace("b").Get(ctx, "wkr-new", metav1.GetOptions{}); !apierrors.IsNotFound(err) {
				t.Fatalf("the registration exists before the restore (err %v): a frontend routes to the placeholder", err)
			}
			if err := dst.writeRestoredRegistrations(ctx, later); err != nil {
				t.Fatal(err)
			}
			if _, err := dyn.Resource(dynamoWorkerMetadata).Namespace("b").Get(ctx, "wkr-new", metav1.GetOptions{}); err != nil {
				t.Errorf("not written once the restore completed: %v", err)
			}
		})
	}
}

// A URL in a field a peer does not fetch from, such as a model name, is
// left as it is: only transports and the model card's file paths move.
func TestMovePodAddressesLeavesURLShapedNames(t *testing.T) {
	spec := workerSpec("10.0.0.5")
	card := spec["data"].(map[string]any)["model_cards"].(map[string]any)["qwen/backend/generate/1c4c"].(map[string]any)["card_json"].(map[string]any)
	card["display_name"] = "http://[fd00::5]/model"
	raw, _ := json.Marshal(spec)
	got, err := movePodAddresses(raw, []string{"10.0.0.5", "fd00::5"}, []string{"10.0.1.5", "fd00::7"})
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(got)
	if !strings.Contains(string(b), `"display_name":"http://[fd00::5]/model"`) {
		t.Errorf("the model name changed: %s", b)
	}
	if !strings.Contains(string(b), `"path":"http://10.0.1.5:9090/`) {
		t.Errorf("the model card's file did not move: %s", b)
	}
	// Nor does such a name stop the restore.
	card["display_name"] = "http://worker-old/model"
	raw, _ = json.Marshal(spec)
	if _, err := movePodAddresses(raw, []string{"10.0.0.5"}, []string{"10.0.1.5"}); err != nil {
		t.Errorf("a URL-shaped model name stopped the restore: %v", err)
	}
}

// Text a peer does not connect to, such as a model card's display name,
// is left as it is: only transports and URLs are moved.
func TestMovePodAddressesLeavesOtherText(t *testing.T) {
	spec := workerSpec("10.0.0.5")
	card := spec["data"].(map[string]any)["model_cards"].(map[string]any)["qwen/backend/generate/1c4c"].(map[string]any)["card_json"].(map[string]any)
	card["display_name"] = "Worker [fd00::5] 10.0.0.5"
	raw, _ := json.Marshal(spec)
	got, err := movePodAddresses(raw, []string{"10.0.0.5", "fd00::5"}, []string{"10.0.1.5", "fd00::7"})
	if err != nil {
		t.Fatal(err)
	}
	b, _ := json.Marshal(got)
	if !strings.Contains(string(b), `"display_name":"Worker [fd00::5] 10.0.0.5"`) {
		t.Errorf("the display name changed: %s", b)
	}
	if !strings.Contains(string(b), `"tcp":"10.0.1.5:44325`) {
		t.Errorf("the transport did not move: %s", b)
	}
}

// A restored worker's registration waits for its restore, whatever holds
// its readiness: a sidecar may answer the GPU container's readiness probe
// on the shared pod network while the engine is not restored.
func TestWriteRegistrationsAlwaysWaitsForTheRestore(t *testing.T) {
	ctx := context.Background()
	srcPod := containerModeRank("a", "wkr-old", "u-w", "10.0.0.5")
	srcPod.Spec.Containers[0].ReadinessProbe = &corev1.Probe{}
	src := &Agent{dynClient: fakeDyn(workerCR("a", "wkr-old", "wkr-old", "u-w", true, workerSpec("10.0.0.5")))}
	record, err := src.recordRegistrations(ctx, []*corev1.Pod{srcPod})
	if err != nil {
		t.Fatal(err)
	}
	// The placeholder has the configured probe, and a sidecar answers it:
	// the container reports ready before the restore.
	ph := containerModeRank("b", "wkr-new", "u-W", "10.0.1.5")
	ph.Spec.Containers[0].ReadinessProbe = &corev1.Probe{}
	ph.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: ph.Spec.Containers[0].Name, Ready: true}}
	dyn := fakeDyn()
	dst := &Agent{dynClient: dyn, kubeClient: k8sfake.NewSimpleClientset(), log: logrus.New()}
	later, err := dst.writeRegistrations(ctx, record, []*corev1.Pod{ph})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := dyn.Resource(dynamoWorkerMetadata).Namespace("b").Get(ctx, "wkr-new", metav1.GetOptions{}); !apierrors.IsNotFound(err) {
		t.Fatalf("the registration exists before the restore (err %v): a frontend routes to the placeholder", err)
	}
	if err := dst.writeRestoredRegistrations(ctx, later); err != nil {
		t.Fatal(err)
	}
	if _, err := dyn.Resource(dynamoWorkerMetadata).Namespace("b").Get(ctx, "wkr-new", metav1.GetOptions{}); err != nil {
		t.Errorf("not written once the restore completed: %v", err)
	}
}

// A model card's tokenizer URL keeps its path: only its host moves. The
// old address in the path (an opaque segment) is left as it is, and the
// rewritten URL is fetched from the destination.
func TestWriteRegistrationsMovesOnlyAURLHost(t *testing.T) {
	ctx := context.Background()
	const path = "/v1/metadata/10.0.0.5/tokenizer.json"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != path {
			http.NotFound(w, r)
			return
		}
		_, _ = w.Write([]byte("{}"))
	}))
	defer srv.Close()
	port := srv.Listener.Addr().(*net.TCPAddr).Port
	spec := workerSpec("10.0.0.5")
	card := spec["data"].(map[string]any)["model_cards"].(map[string]any)["qwen/backend/generate/1c4c"].(map[string]any)["card_json"].(map[string]any)
	card["extra_files"] = []any{map[string]any{"path": fmt.Sprintf("http://10.0.0.5:%d%s", port, path)}}
	src := &Agent{dynClient: fakeDyn(workerCR("a", "wkr-old", "wkr-old", "u-w", true, spec))}
	record, err := src.recordRegistrations(ctx, []*corev1.Pod{kubeRank("a", "wkr-old", "u-w", "10.0.0.5", "kubernetes")})
	if err != nil {
		t.Fatal(err)
	}
	dyn := fakeDyn()
	dst := &Agent{dynClient: dyn, kubeClient: k8sfake.NewSimpleClientset(), log: logrus.New()}
	later, err := dst.writeRegistrations(ctx, record, []*corev1.Pod{kubeRank("b", "wkr-new", "u-W", "127.0.0.1", "kubernetes")})
	if err == nil {
		err = dst.writeRestoredRegistrations(ctx, later)
	}
	if err != nil {
		t.Fatal(err)
	}
	got, err := dyn.Resource(dynamoWorkerMetadata).Namespace("b").Get(ctx, "wkr-new", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	files, _, _ := unstructured.NestedSlice(got.Object, "spec", "data", "model_cards", "qwen/backend/generate/1c4c", "card_json", "extra_files")
	if len(files) != 1 {
		t.Fatalf("extra_files: %v", files)
	}
	u := files[0].(map[string]any)["path"].(string)
	if want := fmt.Sprintf("http://127.0.0.1:%d%s", port, path); u != want {
		t.Fatalf("tokenizer URL %q, want %q", u, want)
	}
	// The URL is the fixture's own (checked above): fetch that, with a
	// deadline, never a host the code under test returned.
	fctx, fcancel := context.WithTimeout(ctx, 5*time.Second)
	defer fcancel()
	req, err := http.NewRequestWithContext(fctx, http.MethodGet, srv.URL+path, http.NoBody)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := srv.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Errorf("fetching the rewritten tokenizer URL: %s", resp.Status)
	}
}

// A registration naming the pod's IPv4 address as an IPv4-mapped IPv6
// address ([::ffff:a00:5]) advertises the destination pod's address after
// the restore, never the captured pod's.
func TestWriteRegistrationsMovesAnIPv4MappedAddress(t *testing.T) {
	ctx := context.Background()
	spec := workerSpec("10.0.0.5")
	for _, e := range spec["data"].(map[string]any)["endpoints"].(map[string]any) {
		e.(map[string]any)["transport"].(map[string]any)["tcp6"] = "[::ffff:a00:5]:44325/1c4c47d2f1de51/generate"
	}
	src := &Agent{dynClient: fakeDyn(workerCR("a", "wkr-old", "wkr-old", "u-w", true, spec))}
	record, err := src.recordRegistrations(ctx, []*corev1.Pod{kubeRank("a", "wkr-old", "u-w", "10.0.0.5", "kubernetes")})
	if err != nil {
		t.Fatal(err)
	}
	dyn := fakeDyn()
	dst := &Agent{dynClient: dyn, kubeClient: k8sfake.NewSimpleClientset(), log: logrus.New()}
	later, err := dst.writeRegistrations(ctx, record, []*corev1.Pod{kubeRank("b", "wkr-new", "u-W", "10.0.1.5", "kubernetes")})
	if err == nil {
		err = dst.writeRestoredRegistrations(ctx, later)
	}
	if err != nil {
		t.Fatal(err)
	}
	got, err := dyn.Resource(dynamoWorkerMetadata).Namespace("b").Get(ctx, "wkr-new", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	sb, _ := json.Marshal(got.Object["spec"])
	if !strings.Contains(string(sb), "[::ffff:10.0.1.5]:44325") {
		t.Errorf("the mapped address is not the destination pod's: %s", sb)
	}
	if strings.Contains(string(sb), "a00:5") || strings.Contains(string(sb), "10.0.0.5") {
		t.Errorf("the captured pod's address is still advertised: %s", sb)
	}
}

// A capture refuses a registration that serves at an IPv6 address that is
// not its pod's: the restore could not move it.
func TestRegistrationsOfRefusesAForeignIPv6Address(t *testing.T) {
	ctx := context.Background()
	src := &Agent{dynClient: fakeDyn(workerCR("a", "w", "w", "u", true, workerSpecV6("10.0.0.5", "fd00::99")))}
	if _, err := src.registrationsOf(ctx, dualStack(containerModeRank("a", "w", "u", "10.0.0.5"), "fd00::5")); err == nil {
		t.Error("a registration serving at another pod's IPv6 address was captured")
	}
	if _, err := src.registrationsOf(ctx, containerModeRank("a", "w", "u", "10.0.0.5")); err == nil {
		t.Error("a registration serving at an IPv6 address of an IPv4-only pod was captured")
	}
}

// An agent that knows only the key written before the restore finds no
// registration for such a rank, and starts it cold: as if it ran
// writeRegistrations with the after-restore key unknown.
func TestWriteRegistrationsAfterRestoreKeyOnly(t *testing.T) {
	ctx := context.Background()
	record := map[string]string{fmt.Sprintf(kubeRegistrationAfterRestoreKey, 0): `{"podIP":"10.0.0.5","objects":[]}`}
	legacy := map[string]string{}
	for k, v := range record {
		if strings.HasPrefix(k, "kubeRegistrations.") {
			legacy[k] = v
		}
	}
	ph := containerModeRank("b", "w", "u", "10.0.1.5")
	if _, err := (&Agent{dynClient: fakeDyn(), kubeClient: k8sfake.NewSimpleClientset()}).writeRegistrations(ctx, legacy, []*corev1.Pod{ph}); err == nil {
		t.Error("a record read without the after-restore key restores the rank")
	}
	// Both keys for one rank: malformed.
	both := map[string]string{fmt.Sprintf(kubeRegistrationKey, 0): "x", fmt.Sprintf(kubeRegistrationAfterRestoreKey, 0): "y"}
	if _, err := (&Agent{dynClient: fakeDyn(), kubeClient: k8sfake.NewSimpleClientset()}).writeRegistrations(ctx, both, []*corev1.Pod{ph}); err == nil || !strings.Contains(err.Error(), "twice") {
		t.Errorf("both keys: %v", err)
	}
}

// A write after the restore that keeps failing is an error, and what it
// wrote is removed so no frontend routes to part of the instance. The
// write is retried: the test ends the retries by cancelling its context on
// the third failed write, not by a time budget, so the count it asserts
// does not depend on how fast the test runs.
func TestWriteRestoredRegistrationsFailsClosed(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	old := registrationRetry
	registrationRetry.first, registrationRetry.most, registrationRetry.total = time.Nanosecond, time.Nanosecond, time.Hour
	defer func() { registrationRetry = old }()
	dyn := fakeDyn()
	failed := 0
	dyn.PrependReactor("create", "dynamoworkermetadatas", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if act.(k8stesting.CreateAction).GetObject().(*unstructured.Unstructured).GetName() == "w-b" {
			if failed++; failed == 3 {
				cancel()
			}
			return true, nil, errors.New("apiserver unavailable")
		}
		return false, nil, nil
	})
	ph := containerModeRank("b", "w", "u", "10.0.1.5")
	spec := workerSpec("10.0.1.5")
	regs := []pendingRegistration{{pod: ph, name: "w", controller: true, spec: spec}, {pod: ph, name: "w-b", spec: spec}}
	err := (&Agent{dynClient: dyn, log: logrus.New()}).writeRestoredRegistrations(ctx, regs)
	if err == nil {
		t.Fatal("a failed write after the restore passed")
	}
	if failed < 3 {
		t.Errorf("the failing write ran %d times, want it retried", failed)
	}
	if l, _ := dyn.Resource(dynamoWorkerMetadata).Namespace("b").List(context.Background(), metav1.ListOptions{}); len(l.Items) != 0 {
		t.Errorf("%d registrations left after the failure; want none", len(l.Items))
	}
}

// deadlineDyn is a dynamic client whose calls record whether their context
// has a deadline. A create of stall waits for its context to end, as a
// call to an API server that does not answer: with no deadline it would
// never return, so it fails at once instead and is recorded as unbounded.
type deadlineDyn struct {
	dynamic.Interface
	stall     string
	stallGet  string // a get of it waits as the create of stall does
	mu        sync.Mutex
	unbounded []string
	creates   int
	onCreate  func(int)
}

func (d *deadlineDyn) Resource(r schema.GroupVersionResource) dynamic.NamespaceableResourceInterface {
	return deadlineNSResource{d.Interface.Resource(r), d}
}

type deadlineNSResource struct {
	dynamic.NamespaceableResourceInterface
	d *deadlineDyn
}

func (r deadlineNSResource) Namespace(ns string) dynamic.ResourceInterface {
	return deadlineResource{r.NamespaceableResourceInterface.Namespace(ns), r.d}
}

type deadlineResource struct {
	dynamic.ResourceInterface
	d *deadlineDyn
}

func (r deadlineResource) bounded(ctx context.Context, call string) bool {
	if _, ok := ctx.Deadline(); ok {
		return true
	}
	r.d.mu.Lock()
	defer r.d.mu.Unlock()
	r.d.unbounded = append(r.d.unbounded, call)
	return false
}

func (r deadlineResource) Create(ctx context.Context, obj *unstructured.Unstructured, o metav1.CreateOptions, sub ...string) (*unstructured.Unstructured, error) {
	r.d.mu.Lock()
	r.d.creates++
	n := r.d.creates
	r.d.mu.Unlock()
	if r.d.onCreate != nil {
		r.d.onCreate(n)
	}
	if !r.bounded(ctx, "create "+obj.GetName()) {
		return nil, errors.New("unbounded call")
	}
	if obj.GetName() == r.d.stall {
		<-ctx.Done()
		return nil, ctx.Err()
	}
	return r.ResourceInterface.Create(ctx, obj, o, sub...)
}

func (r deadlineResource) Get(ctx context.Context, name string, o metav1.GetOptions, sub ...string) (*unstructured.Unstructured, error) {
	if !r.bounded(ctx, "get "+name) && name == r.d.stallGet {
		return nil, errors.New("unbounded call")
	}
	if name == r.d.stallGet {
		<-ctx.Done()
		return nil, ctx.Err()
	}
	return r.ResourceInterface.Get(ctx, name, o, sub...)
}

func (r deadlineResource) Update(ctx context.Context, obj *unstructured.Unstructured, o metav1.UpdateOptions, sub ...string) (*unstructured.Unstructured, error) {
	r.bounded(ctx, "update "+obj.GetName())
	return r.ResourceInterface.Update(ctx, obj, o, sub...)
}

func (r deadlineResource) List(ctx context.Context, o metav1.ListOptions) (*unstructured.UnstructuredList, error) {
	r.bounded(ctx, "list")
	return r.ResourceInterface.List(ctx, o)
}

func (r deadlineResource) Delete(ctx context.Context, name string, o metav1.DeleteOptions, sub ...string) error {
	r.bounded(ctx, "delete "+name)
	return r.ResourceInterface.Delete(ctx, name, o, sub...)
}

// The checks made before the restore (the name a registration takes, the
// instance IDs) have a deadline: a call to an API server that does not
// answer fails the preparation, and the restore does not run, instead of
// holding the group forever.
func TestWriteRegistrationsBoundsThePreflight(t *testing.T) {
	old := registrationAttemptTimeout
	registrationAttemptTimeout = 20 * time.Millisecond
	defer func() { registrationAttemptTimeout = old }()
	ctx := context.Background()
	src := &Agent{dynClient: fakeDyn(workerCR("a", "wkr-old", "wkr-old", "u-w", true, workerSpec("10.0.0.5")))}
	record, err := src.recordRegistrations(ctx, []*corev1.Pod{kubeRank("a", "wkr-old", "u-w", "10.0.0.5", "kubernetes")})
	if err != nil {
		t.Fatal(err)
	}
	dyn := &deadlineDyn{Interface: fakeDyn(), stallGet: "wkr-new"}
	dst := &Agent{dynClient: dyn, kubeClient: k8sfake.NewSimpleClientset(), log: logrus.New()}
	start := time.Now()
	if _, err := dst.writeRegistrations(ctx, record, []*corev1.Pod{kubeRank("b", "wkr-new", "u-W", "10.0.1.5", "kubernetes")}); err == nil {
		t.Error("a stalled check before the restore passed")
	}
	if d := time.Since(start); d > 5*time.Second {
		t.Errorf("the check took %s", d)
	}
	if len(dyn.unbounded) != 0 {
		t.Errorf("calls with no deadline: %v", dyn.unbounded)
	}
}

// Every API call that publishes a restored rank's registrations, or removes
// them when that fails, has a deadline, though its callers pass a context
// without one (context.WithoutCancel; here a context that is cancelled but
// has no deadline): a call to an API server that does
// not answer returns, and the restore goes on to mark or dispose of the
// pod. The stalled create returns when its own deadline passes; the test
// ends the retries by cancelling its context on the fourth create, and the
// removal, bounded apart from that context, still runs.
func TestWriteRestoredRegistrationsBoundsEveryCall(t *testing.T) {
	old, oldAttempt := registrationRetry, registrationAttemptTimeout
	registrationRetry.first, registrationRetry.most, registrationRetry.total = time.Nanosecond, time.Nanosecond, time.Hour
	registrationAttemptTimeout = time.Millisecond
	defer func() { registrationRetry, registrationAttemptTimeout = old, oldAttempt }()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	dyn := &deadlineDyn{Interface: fakeDyn(), stall: "w-b"}
	// The fourth create is the third of w-b, after w's.
	dyn.onCreate = func(n int) {
		if n == 4 {
			cancel()
		}
	}
	ph := containerModeRank("b", "w", "u", "10.0.1.5")
	spec := workerSpec("10.0.1.5")
	regs := []pendingRegistration{{pod: ph, name: "w", controller: true, spec: spec}, {pod: ph, name: "w-b", spec: spec}}
	err := (&Agent{dynClient: dyn, log: logrus.New()}).writeRestoredRegistrations(ctx, regs)
	if err == nil {
		t.Fatal("a stalled write after the restore passed")
	}
	if len(dyn.unbounded) != 0 {
		t.Errorf("API calls with no deadline: %v", dyn.unbounded)
	}
	if l, _ := dyn.Interface.Resource(dynamoWorkerMetadata).Namespace("b").List(context.Background(), metav1.ListOptions{}); len(l.Items) != 0 {
		t.Errorf("%d registrations left after the failure; want none", len(l.Items))
	}
}

// The restored ranks' registrations are published within one budget,
// registrationRetry.total, not one per object: an API server that answers
// each object only after a while does not hold the instance's disposal for
// the sum of them.
func TestWriteRestoredRegistrationsOneBudget(t *testing.T) {
	old := registrationRetry
	registrationRetry.first, registrationRetry.most, registrationRetry.total = 10*time.Millisecond, 10*time.Millisecond, 300*time.Millisecond
	defer func() { registrationRetry = old }()
	dyn := fakeDyn()
	var mu sync.Mutex
	first := map[string]time.Time{}
	dyn.PrependReactor("create", "dynamoworkermetadatas", func(act k8stesting.Action) (bool, runtime.Object, error) {
		name := act.(k8stesting.CreateAction).GetObject().(*unstructured.Unstructured).GetName()
		mu.Lock()
		defer mu.Unlock()
		if _, ok := first[name]; !ok {
			first[name] = time.Now()
		}
		if time.Since(first[name]) < 200*time.Millisecond {
			return true, nil, errors.New("apiserver unavailable")
		}
		return false, nil, nil
	})
	var regs []pendingRegistration
	for i := 0; i < 3; i++ {
		ph := containerModeRank("b", fmt.Sprintf("w%d", i), fmt.Sprintf("u%d", i), "10.0.1.5")
		regs = append(regs, pendingRegistration{pod: ph, name: ph.Name, controller: true, spec: workerSpec("10.0.1.5")})
	}
	start := time.Now()
	err := (&Agent{dynClient: dyn, log: logrus.New()}).writeRestoredRegistrations(context.Background(), regs)
	took := time.Since(start)
	if err == nil {
		t.Errorf("publication took %s, past its %s budget, and passed", took.Round(time.Millisecond), registrationRetry.total)
	}
	if took > registrationRetry.total+150*time.Millisecond {
		t.Errorf("publication took %s, want about its %s budget", took.Round(time.Millisecond), registrationRetry.total)
	}
}

// A failed publication removes what it wrote with one list of each
// namespace, not one per rank, so its cleanup takes one call's time
// however many ranks the instance has.
func TestWriteRestoredRegistrationsRollbackListsOnce(t *testing.T) {
	old := registrationRetry
	registrationRetry.first, registrationRetry.most, registrationRetry.total = time.Nanosecond, time.Nanosecond, 0
	defer func() { registrationRetry = old }()
	dyn := fakeDyn()
	dyn.PrependReactor("create", "dynamoworkermetadatas", func(act k8stesting.Action) (bool, runtime.Object, error) {
		if act.(k8stesting.CreateAction).GetObject().(*unstructured.Unstructured).GetName() == "w7" {
			return true, nil, errors.New("apiserver unavailable")
		}
		return false, nil, nil
	})
	var regs []pendingRegistration
	for i := 0; i < 8; i++ {
		ph := containerModeRank("b", fmt.Sprintf("w%d", i), fmt.Sprintf("u%d", i), "10.0.1.5")
		regs = append(regs, pendingRegistration{pod: ph, name: ph.Name, controller: true, spec: workerSpec("10.0.1.5")})
	}
	dyn.ClearActions()
	if err := (&Agent{dynClient: dyn, log: logrus.New()}).writeRestoredRegistrations(context.Background(), regs); err == nil {
		t.Fatal("a failed publication passed")
	}
	lists := 0
	for _, act := range dyn.Actions() {
		if act.GetVerb() == "list" {
			lists++
		}
	}
	if lists != 1 {
		t.Errorf("rollback listed the namespace %d times, want once", lists)
	}
	if l, _ := dyn.Resource(dynamoWorkerMetadata).Namespace("b").List(context.Background(), metav1.ListOptions{}); len(l.Items) != 0 {
		t.Errorf("%d registrations left after the failure; want none", len(l.Items))
	}
}

// workerSpecID is workerSpec with its endpoint's instance ID id.
func workerSpecID(ip string, id int64) map[string]any {
	spec := workerSpec(ip)
	for _, e := range spec["data"].(map[string]any)["endpoints"].(map[string]any) {
		e.(map[string]any)["instance_id"] = id
	}
	return spec
}

// A group restore of a probed leader and an unprobed follower, both in
// container discovery mode: neither is registered before the restore, so
// no frontend routes to a placeholder whatever answers its probe; both are
// registered after it, and before any rank is marked restored, so no rank
// is marked with no route to it.
func TestRestoreGroup_PublishesRegistrationsAfterTheRestore(t *testing.T) {
	noServiceAccount(t)
	c, kc, leader := groupFixture(t)
	ctx := context.Background()
	dynEnv := []corev1.EnvVar{{Name: "DYN_NAMESPACE", Value: "qwen"}, {Name: "DYN_DISCOVERY_BACKEND", Value: "kubernetes"}, {Name: "DYN_KUBE_DISCOVERY_MODE", Value: "container"}}
	ips := []string{"10.0.1.5", "10.0.1.6"}
	srcDyn := fakeDyn()
	var sources []*corev1.Pod
	for i, name := range []string{"kimi-0", "kimi-1"} {
		p, err := kc.CoreV1().Pods("fn").Get(ctx, name, metav1.GetOptions{})
		if err != nil {
			t.Fatal(err)
		}
		p.Spec.Containers[1].Env = dynEnv
		if i == 0 {
			p.Spec.Containers[1].ReadinessProbe = &corev1.Probe{}
		}
		p.Annotations[webhook.CRIURestoreContainerAnnotation] = "engine"
		p.Annotations[webhook.CRIUGroupOrdinalAnnotation] = strconv.Itoa(i)
		p.Annotations[webhook.CRIUGroupSizeAnnotation] = "2"
		p.Spec.NodeName = "node-" + name
		p.Status.Phase, p.Status.PodIP = corev1.PodRunning, ips[i]
		p.Status.ContainerStatuses = []corev1.ContainerStatus{{Name: "engine", State: corev1.ContainerState{Running: &corev1.ContainerStateRunning{}}}}
		if p, err = kc.CoreV1().Pods("fn").Update(ctx, p, metav1.UpdateOptions{}); err != nil {
			t.Fatal(err)
		}
		if i == 0 {
			leader = p
		}
		// The captured rank, and its registration.
		src := p.DeepCopy()
		src.Namespace, src.UID, src.Status.PodIP = "src", types.UID("src-"+name), "10.0.0."+strconv.Itoa(i+5)
		sources = append(sources, src)
		if _, err := srcDyn.Resource(dynamoWorkerMetadata).Namespace("src").Create(ctx,
			workerCR("src", name, name, string(src.UID), true, workerSpecID(src.Status.PodIP, int64(1000+i))), metav1.CreateOptions{}); err != nil {
			t.Fatal(err)
		}
	}
	data, err := (&Agent{dynClient: srcDyn}).recordRegistrations(ctx, sources)
	if err != nil {
		t.Fatal(err)
	}
	setRecord(t, kc, data)
	dyn := fakeDyn()
	c.a.dynClient = dyn
	registered := func(name string) bool {
		_, err := dyn.Resource(dynamoWorkerMetadata).Namespace("fn").Get(ctx, name, metav1.GetOptions{})
		return err == nil
	}
	var leaderDuring, followerDuring, ran bool
	saved := restoreInstance
	t.Cleanup(func() { restoreInstance = saved })
	restoreInstance = func(*Agent, context.Context, GroupRestoreRequest, *logrus.Entry) (*GroupRestoreResult, error) {
		ran, leaderDuring, followerDuring = true, registered("kimi-0"), registered("kimi-1")
		return &GroupRestoreResult{}, nil
	}
	// Both ranks' registrations, when each rank is marked restored.
	bothAtMark := map[string]bool{}
	kc.PrependReactor("patch", "pods", func(act k8stesting.Action) (bool, runtime.Object, error) {
		pa := act.(k8stesting.PatchAction)
		if strings.Contains(string(pa.GetPatch()), webhook.CRIURestoredAnnotation) {
			bothAtMark[pa.GetName()] = registered("kimi-0") && registered("kimi-1")
		}
		return false, nil, nil
	})
	rctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()

	c.restoreGroup(rctx, leader, "k1", 2)

	if !ran {
		t.Fatal("the group restore did not run")
	}
	if leaderDuring || followerDuring {
		t.Errorf("during the restore: leader registered %v, follower registered %v; want neither", leaderDuring, followerDuring)
	}
	if !registered("kimi-0") {
		t.Error("the leader has no registration after the restore")
	}
	if !registered("kimi-1") {
		t.Error("the unprobed follower has no registration after the restore")
	}
	for _, name := range []string{"kimi-0", "kimi-1"} {
		at, marked := bothAtMark[name]
		if !marked {
			t.Errorf("%s was not marked restored", name)
		} else if !at {
			t.Errorf("%s was marked restored before both ranks' registrations were written", name)
		}
	}
}

// restoredGroupRank is rank uid of a restored group "k1" in namespace sr-1
// that registers through Kubernetes in container mode.
func restoredGroupRank(name, uid string) *corev1.Pod {
	p := containerModeRank("sr-1", name, uid, "10.0.1.5")
	p.Labels = map[string]string{lwsGroupKeyLabel: "g1"}
	p.Annotations = map[string]string{webhook.CRIURestoreAnnotation: "abc__20261008-101010", webhook.CRIURestoreContainerAnnotation: "main",
		webhook.CRIUGroupAnnotation: "k1", webhook.CRIURestoredAnnotation: "2026-12-10T00:00:00Z"}
	p.Status.Phase = corev1.PodRunning
	return p
}

// A restored group whose engine died loses each rank's registration once:
// the failed rank's first, then the others' with one cleanup, not the
// failed rank's and then one cleanup per rank, the failed one again.
func TestFailRestoredGroupRemovesRegistrationsOnce(t *testing.T) {
	ctx := context.Background()
	r0, r1 := restoredGroupRank("w0", "u0"), restoredGroupRank("w1", "u1")
	kc := k8sfake.NewSimpleClientset(r0, r1)
	dyn := fakeDyn(workerCR("sr-1", "w0", "w0", "u0", true, workerSpec("10.0.1.5")), workerCR("sr-1", "w1", "w1", "u1", true, workerSpec("10.0.1.6")))
	a := &Agent{kubeClient: kc, dynClient: dyn, log: logrus.New()}
	a.config.CheckpointDir = t.TempDir()
	dyn.ClearActions()

	a.criuRestorer().failRestored(ctx, r0, restoredRef{checkpoint: "abc__20261008-101010", group: "k1"}, errors.New("the restored engine is gone"))

	lists := 0
	for _, act := range dyn.Actions() {
		if act.GetVerb() == "list" {
			lists++
		}
	}
	if lists != 2 {
		t.Errorf("the group's registrations were listed %d times, want twice (the failed rank's, then the others')", lists)
	}
	if l, _ := dyn.Resource(dynamoWorkerMetadata).Namespace("sr-1").List(ctx, metav1.ListOptions{}); len(l.Items) != 0 {
		t.Errorf("%d registrations left, want none", len(l.Items))
	}
}

// Ending a restored group keeps the registration of a companion another
// live leader claims after the group's pods were listed: the companion
// keeps running for that leader (deleteCompanionUnlessClaimed), and the
// frontends keep their route to it.
func TestEndGroupKeepsAClaimedCompanionsRegistration(t *testing.T) {
	ctx := context.Background()
	r0 := restoredGroupRank("w0", "u0")
	comp := containerModeRank("sr-1", "c0", "uc", "10.0.1.7")
	comp.Annotations = map[string]string{webhook.CRIUGroupAnnotation: "k1", webhook.CRIUGroupCompanionAnnotation: "true",
		webhook.CRIURestoreAnnotation: "abc__20261008-101010", webhook.CRIURestoredAnnotation: "2026-12-10T00:00:00Z"}
	other := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-1", Name: "other-leader", UID: "u-other"}}
	kc := k8sfake.NewSimpleClientset(r0, comp, other)
	podsGVR := corev1.SchemeGroupVersion.WithResource("pods")
	claimed := false
	kc.PrependReactor("list", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
		if claimed {
			return false, nil, nil
		}
		claimed = true
		// The list endGroup reads, then the claim lands.
		o, err := kc.Tracker().List(podsGVR, corev1.SchemeGroupVersion.WithKind("Pod"), "sr-1")
		if err != nil {
			t.Fatal(err)
		}
		snapshot := o.(*corev1.PodList).DeepCopy()
		c, _ := kc.Tracker().Get(podsGVR, "sr-1", "c0")
		cc := c.(*corev1.Pod).DeepCopy()
		cc.Annotations[companionClaimAnnotation] = "u-other"
		if err := kc.Tracker().Update(podsGVR, cc, "sr-1"); err != nil {
			t.Fatal(err)
		}
		return true, snapshot, nil
	})
	dyn := fakeDyn(workerCR("sr-1", "w0", "w0", "u0", true, workerSpec("10.0.1.5")), workerCR("sr-1", "c0", "c0", "uc", true, workerSpec("10.0.1.7")))
	a := &Agent{kubeClient: kc, dynClient: dyn, log: logrus.New()}
	a.config.CheckpointDir = t.TempDir()

	a.criuRestorer().endGroup(ctx, r0, "k1", true, true, errors.New("the restored engine is gone"), logrus.NewEntry(logrus.New()))

	if !claimed {
		t.Fatal("endGroup never listed the pods")
	}
	if _, err := dyn.Resource(dynamoWorkerMetadata).Namespace("sr-1").Get(ctx, "c0", metav1.GetOptions{}); err != nil {
		t.Errorf("the claimed companion lost its registration: %v", err)
	}
}

// A restored pod whose engine died loses its registration before the pod
// is deleted; a rank that does not register through Kubernetes is left.
func TestUnregisterRestored(t *testing.T) {
	ctx := context.Background()
	dyn := fakeDyn(workerCR("b", "w", "w", "u", true, workerSpec("10.0.1.5")))
	a := &Agent{dynClient: dyn, log: logrus.New()}
	a.unregisterRestored(ctx, kubeRank("b", "w", "u", "10.0.1.5", "etcd"))
	if l, _ := dyn.Resource(dynamoWorkerMetadata).Namespace("b").List(ctx, metav1.ListOptions{}); len(l.Items) != 1 {
		t.Fatalf("etcd rank: %d registrations, want 1", len(l.Items))
	}
	a.unregisterRestored(ctx, containerModeRank("b", "w", "u", "10.0.1.5"))
	if l, _ := dyn.Resource(dynamoWorkerMetadata).Namespace("b").List(ctx, metav1.ListOptions{}); len(l.Items) != 0 {
		t.Errorf("%d registrations left, want none", len(l.Items))
	}
}

// A lone restore of a container-mode rank without a readiness probe: no
// registration while the restore runs, its registration once it
// succeeded, none when it failed.
func TestCRIUAutoRestore_UnprobedContainerModeRegistersAfterRestore(t *testing.T) {
	for _, tc := range []struct {
		name    string
		restore error
		want    bool
	}{
		{"restored", nil, true},
		{"failed", errors.New("criu restore: boom"), false},
		// An agent restarted after the restore resumed the worker and
		// before it wrote the registration: the retry finds the pod
		// running its restored engine. It writes the registration before
		// it marks the pod restored, or no frontend ever routes to it.
		{"restored by an agent before a restart", fmt.Errorf("criu-v2: target pod is running a GPU workload (pid 7): %w", errNotPlaceholder), true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			src := &Agent{dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, workerSpec("10.0.0.5")))}
			data, err := src.recordRegistrations(ctx, []*corev1.Pod{containerModeRank("a", "w-old", "u-old", "10.0.0.5")})
			if err != nil {
				t.Fatal(err)
			}
			data["state"], data["size"], data["checkpoint.0"] = "complete", "1", "abc__20261008-101010"
			pod := containerModeRank("sr-1", "fn-0", "u1", "10.0.1.5")
			pod.Annotations = map[string]string{webhook.CRIURestoreAnnotation: "abc__20261008-101010", webhook.CRIURestoreContainerAnnotation: "main", webhook.CRIUGroupAnnotation: "k1"}
			pod.Status.Phase = corev1.PodRunning
			kc := k8sfake.NewSimpleClientset(pod, &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName("k1"), Namespace: "nvsnap-system"}, Data: data})
			dyn := fakeDyn()
			a := &Agent{kubeClient: kc, dynClient: dyn, log: logrus.New()}
			a.config.CheckpointDir = t.TempDir()
			registeredDuring := true
			prev := restoreForRequest
			restoreForRequest = func(*Agent, context.Context, RestoreRequest) (*RestoreResult, error) {
				_, gerr := dyn.Resource(dynamoWorkerMetadata).Namespace("sr-1").Get(ctx, "fn-0", metav1.GetOptions{})
				registeredDuring = !apierrors.IsNotFound(gerr)
				return &RestoreResult{}, tc.restore
			}
			t.Cleanup(func() { restoreForRequest = prev })

			a.criuRestorer().restore(ctx, "sr-1", "fn-0", "u1", "abc__20261008-101010", "main", "k1", true)

			if registeredDuring {
				t.Error("the placeholder was registered while its restore ran: a frontend routes to it")
			}
			_, gerr := dyn.Resource(dynamoWorkerMetadata).Namespace("sr-1").Get(ctx, "fn-0", metav1.GetOptions{})
			if got := gerr == nil; got != tc.want {
				t.Errorf("registered after the restore = %v (err %v), want %v", got, gerr, tc.want)
			}
			// Marked restored only with its route published: the mark
			// ends every retry.
			p, _ := kc.CoreV1().Pods("sr-1").Get(ctx, "fn-0", metav1.GetOptions{})
			if marked := p.Annotations[webhook.CRIURestoredAnnotation] != ""; marked && gerr != nil {
				t.Error("the pod was marked restored with no registration written")
			}
			// Restored, on the first try or the retry: the restore is
			// recorded, so the restored-pod watch sees its engine die and
			// removes its route.
			if tc.want {
				if rec, ok := a.criuRestorer().restoredRecordOf("u1"); !ok || rec.Checkpoint != "abc__20261008-101010" || rec.Container != "main" {
					t.Errorf("restore record = %+v, %v; want this restore recorded", rec, ok)
				}
				// The restored-pod watch owns the pod: what it reads to act
				// on the engine's death (restored_watch.go).
				if ref, ok, err := a.criuRestorer().restoredBy(ctx, p); err != nil || !ok || ref.container != "main" {
					t.Errorf("restoredBy = %+v, %v, %v; want the watch to own the restored pod", ref, ok, err)
				}
				cm, _ := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
				if got := cm.Data[groupRestoredPodsKey]; got != "u1/main" {
					t.Errorf("group record names restored pods %q, want u1/main", got)
				}
			}
		})
	}
}

// A retry that finds the pod restored by an agent that recorded the
// restore before it restarted keeps that record as it is (a failure
// recorded there stays recorded).
func TestCRIUAutoRestore_RetryKeepsAnExistingRestoreRecord(t *testing.T) {
	ctx := context.Background()
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-1", Name: "fn-0", UID: "u1",
		Annotations: map[string]string{webhook.CRIURestoreAnnotation: "abc__20261008-101010", webhook.CRIURestoreContainerAnnotation: "main"}},
		Status: corev1.PodStatus{Phase: corev1.PodRunning}}
	a := &Agent{kubeClient: k8sfake.NewSimpleClientset(pod), log: logrus.New()}
	a.config.CheckpointDir = t.TempDir()
	c := a.criuRestorer()
	want := restoreRecord{Checkpoint: "abc__20261008-101010", Container: "main", Namespace: "sr-1", Pod: "fn-0", Failed: true}
	if err := c.recordRestore("u1", want); err != nil {
		t.Fatal(err)
	}
	prev := restoreForRequest
	restoreForRequest = func(*Agent, context.Context, RestoreRequest) (*RestoreResult, error) {
		return nil, fmt.Errorf("criu-v2: target pod is running a GPU workload (pid 7): %w", errNotPlaceholder)
	}
	t.Cleanup(func() { restoreForRequest = prev })
	c.restore(ctx, "sr-1", "fn-0", "u1", "abc__20261008-101010", "main", "", false)
	if got, ok := c.restoredRecordOf("u1"); !ok || !got.Failed {
		t.Errorf("record = %+v, %v; want the existing record kept", got, ok)
	}
}

// An agent that restarted after it wrote a restore's node record and before
// it wrote the group record: the retry finds the pod restored and its
// record present, and still names the pod in the group record, which
// restored-pod verification reads (restored_verify.go); the node record is
// kept as it is. On either try the group record names the pod before the
// pod is marked restored, which ends every retry.
func TestCRIUAutoRestore_GroupRecordBeforeMark(t *testing.T) {
	for _, tc := range []struct {
		name    string
		restore error
		local   bool
	}{
		{"restored", nil, false},
		{"retry with the node record written", fmt.Errorf("criu-v2: target pod is running a GPU workload (pid 7): %w", errNotPlaceholder), true},
		{"retry with no record", fmt.Errorf("criu-v2: target pod is running a GPU workload (pid 7): %w", errNotPlaceholder), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-1", Name: "fn-0", UID: "u1",
				Annotations: map[string]string{webhook.CRIURestoreAnnotation: "abc__20261008-101010", webhook.CRIURestoreContainerAnnotation: "main", webhook.CRIUGroupAnnotation: "k1"}},
				Status: corev1.PodStatus{Phase: corev1.PodRunning}}
			data := map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "sr-1", "size": "1", "checkpoint.0": "abc__20261008-101010"}
			kc := k8sfake.NewSimpleClientset(pod, &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName("k1"), Namespace: "nvsnap-system"}, Data: data})
			namedAtMark := "unmarked"
			kc.PrependReactor("patch", "pods", func(k8stesting.Action) (bool, runtime.Object, error) {
				// The tracker, not the client: a reactor runs under the
				// client's lock.
				o, err := kc.Tracker().Get(corev1.SchemeGroupVersion.WithResource("configmaps"), "nvsnap-system", criuGroupConfigMapName("k1"))
				if err == nil {
					namedAtMark = o.(*corev1.ConfigMap).Data[groupRestoredPodsKey]
				}
				return false, nil, nil
			})
			a := &Agent{kubeClient: kc, log: logrus.New()}
			a.config.CheckpointDir = t.TempDir()
			c := a.criuRestorer()
			want := restoreRecord{Checkpoint: "abc__20261008-101010", Container: "main", Namespace: "sr-1", Pod: "fn-0", At: time.Unix(1, 0).UTC()}
			if tc.local {
				if err := c.recordRestore("u1", want); err != nil {
					t.Fatal(err)
				}
			}
			prev := restoreForRequest
			restoreForRequest = func(*Agent, context.Context, RestoreRequest) (*RestoreResult, error) {
				return &RestoreResult{}, tc.restore
			}
			t.Cleanup(func() { restoreForRequest = prev })

			c.restore(ctx, "sr-1", "fn-0", "u1", "abc__20261008-101010", "main", "k1", false)

			cm, _ := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
			if got := cm.Data[groupRestoredPodsKey]; got != "u1/main" {
				t.Errorf("group record names restored pods %q, want u1/main: the capture is never verified", got)
			}
			if namedAtMark != "u1/main" {
				t.Errorf("group record named %q when the pod was marked restored, want u1/main", namedAtMark)
			}
			if tc.local {
				if got, ok := c.restoredRecordOf("u1"); !ok || !got.At.Equal(want.At) {
					t.Errorf("node record = %+v, %v; want the earlier agent's kept", got, ok)
				}
			}
		})
	}
}

// stallingKube is a clientset whose ConfigMap reads record whether their
// context has a deadline, and wait for it to end, as an API server that
// does not answer: with no deadline such a read would never return, so it
// fails at once instead and is recorded as unbounded. Reads stall only
// once stall is set.
type stallingKube struct {
	kubernetes.Interface
	mu        sync.Mutex
	stall     bool
	stalls    int // the next reads to stall, then answer
	gets      int
	unbounded int
	deadlines []time.Time // of every read
}

func (k *stallingKube) CoreV1() typedcorev1.CoreV1Interface {
	return stallingCoreV1{k.Interface.CoreV1(), k}
}

type stallingCoreV1 struct {
	typedcorev1.CoreV1Interface
	k *stallingKube
}

func (c stallingCoreV1) ConfigMaps(ns string) typedcorev1.ConfigMapInterface {
	return stallingConfigMaps{c.CoreV1Interface.ConfigMaps(ns), c.k}
}

type stallingConfigMaps struct {
	typedcorev1.ConfigMapInterface
	k *stallingKube
}

func (c stallingConfigMaps) Get(ctx context.Context, name string, o metav1.GetOptions) (*corev1.ConfigMap, error) {
	c.k.mu.Lock()
	c.k.gets++
	if d, ok := ctx.Deadline(); ok {
		c.k.deadlines = append(c.k.deadlines, d)
	}
	stall := c.k.stall || c.k.stalls > 0
	if c.k.stalls > 0 {
		c.k.stalls--
	}
	c.k.mu.Unlock()
	if !stall {
		return c.ConfigMapInterface.Get(ctx, name, o)
	}
	if _, ok := ctx.Deadline(); !ok {
		c.k.mu.Lock()
		c.k.unbounded++
		c.k.mu.Unlock()
		return nil, errors.New("unbounded call")
	}
	<-ctx.Done()
	return nil, ctx.Err()
}

// A group record write that stalls does not hold the restored pod's mark:
// the write has a deadline though its caller's context has none, and the
// pod is marked restored when it passes.
func TestCRIUAutoRestore_StalledGroupRecordStillMarks(t *testing.T) {
	old, oldR := groupRecordWriteTimeout, groupRecordRetry
	groupRecordWriteTimeout = time.Millisecond
	groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total = time.Nanosecond, time.Nanosecond, 0 // one attempt
	t.Cleanup(func() { groupRecordWriteTimeout, groupRecordRetry = old, oldR })
	ctx := context.Background()
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-1", Name: "fn-0", UID: "u1",
		Annotations: map[string]string{webhook.CRIURestoreAnnotation: "abc__20261008-101010", webhook.CRIURestoreContainerAnnotation: "main", webhook.CRIUGroupAnnotation: "k1"}},
		Status: corev1.PodStatus{Phase: corev1.PodRunning}}
	rec := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName("k1"), Namespace: "nvsnap-system"},
		Data: map[string]string{"state": criuGroupStateComplete, "size": "1", "checkpoint.0": "abc__20261008-101010"}}
	kc := &stallingKube{Interface: k8sfake.NewSimpleClientset(pod, rec)}
	a := &Agent{kubeClient: kc, log: logrus.New()}
	a.config.CheckpointDir = t.TempDir()
	prev := restoreForRequest
	restoreForRequest = func(*Agent, context.Context, RestoreRequest) (*RestoreResult, error) {
		kc.mu.Lock()
		kc.stall = true // the API server stops answering once the restore ran
		kc.mu.Unlock()
		return &RestoreResult{}, nil
	}
	t.Cleanup(func() { restoreForRequest = prev })

	a.criuRestorer().restore(ctx, "sr-1", "fn-0", "u1", "abc__20261008-101010", "main", "k1", false)

	if kc.unbounded != 0 {
		t.Errorf("%d group record reads with no deadline", kc.unbounded)
	}
	p, _ := kc.CoreV1().Pods("sr-1").Get(ctx, "fn-0", metav1.GetOptions{})
	if p.Annotations[webhook.CRIURestoredAnnotation] == "" {
		t.Error("the restored pod is not marked restored after the group record write stalled")
	}
}

// A group record write whose ConfigMap reads stall past their deadline is
// tried again once the API server answers, so a slow API server does not
// cost a restore its bookkeeping (restoredPods, which the restored-pod
// watch reads). A record that is gone is not retried. The retries end on
// success, not on a time budget.
func TestUpdateGroupRecordRetriesAStalledWrite(t *testing.T) {
	oldT, oldR := groupRecordWriteTimeout, groupRecordRetry
	groupRecordWriteTimeout = time.Millisecond
	groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total = time.Nanosecond, time.Nanosecond, time.Hour
	t.Cleanup(func() { groupRecordWriteTimeout, groupRecordRetry = oldT, oldR })
	ctx := context.Background()
	cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName("k1"), Namespace: "nvsnap-system"}, Data: map[string]string{"state": "complete"}}
	kc := &stallingKube{Interface: k8sfake.NewSimpleClientset(cm), stalls: 2}
	c := (&Agent{kubeClient: kc, log: logrus.New()}).criuRestorer()
	err := c.updateGroupRecord(ctx, "k1", func(d map[string]string) bool {
		d[groupRestoredPodsKey] = "u1/main"
		return true
	})
	if err != nil {
		t.Fatalf("a write whose first reads stalled failed: %v", err)
	}
	got, _ := kc.Interface.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
	if got.Data[groupRestoredPodsKey] != "u1/main" {
		t.Errorf("restoredPods = %q, want u1/main", got.Data[groupRestoredPodsKey])
	}
	if kc.unbounded != 0 {
		t.Errorf("%d reads with no deadline", kc.unbounded)
	}

	kc.gets = 0
	err = c.updateGroupRecord(ctx, "gone", func(map[string]string) bool { return true })
	if !apierrors.IsNotFound(err) || kc.gets != 1 {
		t.Errorf("a missing record: err %v after %d reads, want NotFound after 1", err, kc.gets)
	}
}

// A failed restore is counted once however many times its write is tried:
// an update the API server committed but whose reply timed out is tried
// again, and the retry finds its own write in the record instead of
// counting the same failure again. The API server commits and times out
// the first two updates; counted per attempt, they and the third update
// would cost a verified capture all its criuGroupMaxRestoreFailures.
func TestFailedRestoreCountedOnceAcrossCommittedTimeouts(t *testing.T) {
	oldT, oldR := groupRecordWriteTimeout, groupRecordRetry
	groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total = time.Nanosecond, time.Nanosecond, time.Hour
	t.Cleanup(func() { groupRecordWriteTimeout, groupRecordRetry = oldT, oldR })
	ctx := context.Background()
	const id = "abc__20261008-101010"
	cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName("k1"), Namespace: "nvsnap-system"},
		Data: map[string]string{"state": criuGroupStateComplete, "checkpoint.0": id}}
	kc := k8sfake.NewSimpleClientset(cm)
	timeouts, updates := 2, 0
	kc.PrependReactor("update", "configmaps", func(action k8stesting.Action) (bool, runtime.Object, error) {
		updates++
		if timeouts == 0 {
			return false, nil, nil
		}
		timeouts--
		obj := action.(k8stesting.UpdateAction).GetObject()
		if err := kc.Tracker().Update(action.GetResource(), obj, action.GetNamespace()); err != nil {
			t.Fatalf("committing the update: %v", err)
		}
		return true, nil, apierrors.NewTimeoutError("the reply timed out", 1)
	})
	c := (&Agent{kubeClient: kc, log: logrus.New()}).criuRestorer()

	if c.failedRestoreBlocks(ctx, "k1", id, errors.New("restore failed"), logrus.NewEntry(logrus.New())) {
		t.Error("one failed restore blocked a verified capture")
	}
	got, _ := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
	if updates != 1 {
		t.Errorf("%d updates, want 1: the retry finds its write and leaves the record", updates)
	}
	if got.Data[groupRestoreFailuresKey] != "1" || got.Data["state"] != criuGroupStateComplete {
		t.Errorf("after one failed restore: restoreFailures %q, state %q; want 1, %s",
			got.Data[groupRestoreFailuresKey], got.Data["state"], criuGroupStateComplete)
	}
}

// A retry finds its token however many writes land between its lost reply
// and its retry: tens of agents writing one record in that time do not
// evict it, so a capture with one failure to its name is not retired by
// one more failure counted twice.
func TestFailedRestoreCountedOnceAcrossManyInterveningWrites(t *testing.T) {
	oldT, oldR := groupRecordWriteTimeout, groupRecordRetry
	groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total = time.Nanosecond, time.Nanosecond, time.Hour
	t.Cleanup(func() { groupRecordWriteTimeout, groupRecordRetry = oldT, oldR })
	ctx := context.Background()
	const id = "abc__20261008-101010"
	gvr := corev1.SchemeGroupVersion.WithResource("configmaps")
	cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName("k1"), Namespace: "nvsnap-system"},
		Data: map[string]string{"state": criuGroupStateComplete, "checkpoint.0": id, groupRestoreFailuresKey: "1"}}
	kc := k8sfake.NewSimpleClientset(cm)
	lost := true
	kc.PrependReactor("update", "configmaps", func(action k8stesting.Action) (bool, runtime.Object, error) {
		if !lost {
			return false, nil, nil
		}
		lost = false
		if err := kc.Tracker().Update(gvr, action.(k8stesting.UpdateAction).GetObject(), action.GetNamespace()); err != nil {
			t.Fatalf("committing the update: %v", err)
		}
		// Other agents' writes land before the reply is retried.
		for i := 0; i < 200; i++ {
			o, err := kc.Tracker().Get(gvr, "nvsnap-system", criuGroupConfigMapName("k1"))
			if err != nil {
				t.Fatal(err)
			}
			other := o.(*corev1.ConfigMap).DeepCopy()
			other.Data[groupRestoredPodsKey] = fmt.Sprintf("u%d/main", i)
			noteGroupWrite(other.Data, fmt.Sprintf("other%03d", i), time.Now())
			if err := kc.Tracker().Update(gvr, other, "nvsnap-system"); err != nil {
				t.Fatal(err)
			}
		}
		return true, nil, apierrors.NewTimeoutError("the reply timed out", 1)
	})
	c := (&Agent{kubeClient: kc, log: logrus.New()}).criuRestorer()

	if c.failedRestoreBlocks(ctx, "k1", id, errors.New("restore failed"), logrus.NewEntry(logrus.New())) {
		t.Error("a second failed restore blocked a verified capture")
	}
	got, _ := kc.CoreV1().ConfigMaps("nvsnap-system").Get(ctx, criuGroupConfigMapName("k1"), metav1.GetOptions{})
	if got.Data[groupRestoreFailuresKey] != "2" || got.Data["state"] != criuGroupStateComplete {
		t.Errorf("after a second failed restore: restoreFailures %q, state %q; want 2, %s",
			got.Data[groupRestoreFailuresKey], got.Data["state"], criuGroupStateComplete)
	}
}

// A record drops the tokens of its writes by age alone: none younger than
// groupWriteTTL, however many, so a writer still retrying finds its own.
func TestNoteGroupWriteDropsTokensByAgeOnly(t *testing.T) {
	now := time.Unix(1_800_000_000, 0)
	d := map[string]string{"state": criuGroupStateComplete,
		groupWritePrefix + "old":  strconv.FormatInt(now.Add(-groupWriteTTL-time.Minute).Unix(), 10),
		groupWritePrefix + "bad":  "not a time",
		groupWritePrefix + "edge": strconv.FormatInt(now.Add(-groupWriteTTL).Unix(), 10)}
	const fresh = 500
	for i := 0; i < fresh; i++ {
		d[fmt.Sprintf("%s%04d", groupWritePrefix, i)] = strconv.FormatInt(now.Add(-time.Duration(i)*time.Second).Unix(), 10)
	}
	noteGroupWrite(d, "new", now)
	n := 0
	for k := range d {
		if strings.HasPrefix(k, groupWritePrefix) {
			n++
		}
	}
	if n != fresh+2 {
		t.Errorf("%d tokens kept, want %d", n, fresh+2)
	}
	for _, k := range []string{"old", "bad"} {
		if _, ok := d[groupWritePrefix+k]; ok {
			t.Errorf("token %s kept", k)
		}
	}
	for _, k := range []string{"new", "edge", "0000", fmt.Sprintf("%04d", fresh-1)} {
		if _, ok := d[groupWritePrefix+k]; !ok {
			t.Errorf("token %s dropped", k)
		}
	}
	if d["state"] != criuGroupStateComplete {
		t.Error("the record's other keys changed")
	}
}

// uidPreconditionKube rejects a pod patch that names another UID than the
// pod's, as the API server does (metadata.uid is immutable).
func uidPreconditionKube(t *testing.T, kc *k8sfake.Clientset) {
	kc.PrependReactor("patch", "pods", func(action k8stesting.Action) (bool, runtime.Object, error) {
		pa := action.(k8stesting.PatchAction)
		var patch struct {
			Metadata struct {
				UID types.UID `json:"uid"`
			} `json:"metadata"`
		}
		if err := json.Unmarshal(pa.GetPatch(), &patch); err != nil || patch.Metadata.UID == "" {
			return false, nil, nil
		}
		o, err := kc.Tracker().Get(corev1.SchemeGroupVersion.WithResource("pods"), pa.GetNamespace(), pa.GetName())
		if err != nil {
			return false, nil, nil
		}
		if o.(*corev1.Pod).UID != patch.Metadata.UID {
			return true, nil, apierrors.NewConflict(corev1.Resource("pods"), pa.GetName(), errors.New("Precondition failed: UID"))
		}
		return false, nil, nil
	})
}

// A pod replaced while the restore's group record write waits is not
// marked restored: the mark names the pod the restore ran in, and its
// replacement is left to its own restore.
func TestCRIUAutoRestore_MarkSparesAReplacedPod(t *testing.T) {
	ctx := context.Background()
	const id = "abc__20261008-101010"
	ann := map[string]string{webhook.CRIURestoreAnnotation: id, webhook.CRIURestoreContainerAnnotation: "main", webhook.CRIUGroupAnnotation: "k1"}
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-1", Name: "fn-0", UID: "u1", Annotations: ann},
		Status: corev1.PodStatus{Phase: corev1.PodRunning}}
	data := map[string]string{"state": criuGroupStateComplete, "size": "1", "checkpoint.0": id}
	kc := k8sfake.NewSimpleClientset(pod, &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName("k1"), Namespace: "nvsnap-system"}, Data: data})
	uidPreconditionKube(t, kc)
	podsGVR := corev1.SchemeGroupVersion.WithResource("pods")
	replaced := false
	kc.PrependReactor("update", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
		if !replaced {
			replaced = true
			// The controller replaces the pod meanwhile.
			if err := kc.Tracker().Delete(podsGVR, "sr-1", "fn-0"); err != nil {
				t.Fatal(err)
			}
			repl := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-1", Name: "fn-0", UID: "u2", Annotations: map[string]string{webhook.CRIURestoreAnnotation: id}}}
			if err := kc.Tracker().Add(repl); err != nil {
				t.Fatal(err)
			}
		}
		return false, nil, nil
	})
	a := &Agent{kubeClient: kc, log: logrus.New()}
	a.config.CheckpointDir = t.TempDir()
	prev := restoreForRequest
	restoreForRequest = func(*Agent, context.Context, RestoreRequest) (*RestoreResult, error) { return &RestoreResult{}, nil }
	t.Cleanup(func() { restoreForRequest = prev })

	a.criuRestorer().restore(ctx, "sr-1", "fn-0", "u1", id, "main", "k1", false)

	if !replaced {
		t.Fatal("the group record was never written")
	}
	p, err := kc.CoreV1().Pods("sr-1").Get(ctx, "fn-0", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if p.Annotations[webhook.CRIURestoredAnnotation] != "" || restoredConditionTrue(p) {
		t.Errorf("the replacement pod %s was marked restored though the restore ran in another pod", p.UID)
	}
}

// The restored mark carries when the restore finished, not when the pod
// was marked: a container restart while the group record write waited is
// after the restore, and the restored-pod watch sees it as one
// (restoredEngineGone).
func TestCRIUAutoRestore_MarkCarriesTheRestoreTime(t *testing.T) {
	ctx := context.Background()
	const id = "abc__20261008-101010"
	pod := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "sr-1", Name: "fn-0", UID: "u1",
		Annotations: map[string]string{webhook.CRIURestoreAnnotation: id, webhook.CRIURestoreContainerAnnotation: "main", webhook.CRIUGroupAnnotation: "k1"}},
		Status: corev1.PodStatus{Phase: corev1.PodRunning}}
	data := map[string]string{"state": criuGroupStateComplete, "size": "1", "checkpoint.0": id}
	kc := k8sfake.NewSimpleClientset(pod, &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName("k1"), Namespace: "nvsnap-system"}, Data: data})
	kc.PrependReactor("update", "configmaps", func(k8stesting.Action) (bool, runtime.Object, error) {
		time.Sleep(2100 * time.Millisecond) // a slow API server
		return false, nil, nil
	})
	a := &Agent{kubeClient: kc, log: logrus.New()}
	a.config.CheckpointDir = t.TempDir()
	var done time.Time
	prev := restoreForRequest
	restoreForRequest = func(*Agent, context.Context, RestoreRequest) (*RestoreResult, error) {
		done = time.Now()
		return &RestoreResult{}, nil
	}
	t.Cleanup(func() { restoreForRequest = prev })

	a.criuRestorer().restore(ctx, "sr-1", "fn-0", "u1", id, "main", "k1", false)

	p, _ := kc.CoreV1().Pods("sr-1").Get(ctx, "fn-0", metav1.GetOptions{})
	at := restoredAt(p)
	if at.IsZero() {
		t.Fatal("the pod was not marked restored")
	}
	if at.Time.After(done.Add(time.Second)) {
		t.Errorf("restored mark %s, want the restore's end %s", at.Time.UTC(), done.UTC())
	}
}

// A group record write ends within groupRecordRetry.total, its last
// attempt included: no attempt runs past it, and the write reports the
// last attempt's error.
func TestUpdateGroupRecordEndsWithinItsBudget(t *testing.T) {
	oldT, oldR := groupRecordWriteTimeout, groupRecordRetry
	groupRecordWriteTimeout = 200 * time.Millisecond
	groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total = time.Nanosecond, time.Nanosecond, 300*time.Millisecond
	t.Cleanup(func() { groupRecordWriteTimeout, groupRecordRetry = oldT, oldR })
	cm := &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName("k1"), Namespace: "nvsnap-system"}, Data: map[string]string{"state": "complete"}}
	kc := &stallingKube{Interface: k8sfake.NewSimpleClientset(cm), stall: true}
	c := (&Agent{kubeClient: kc, log: logrus.New()}).criuRestorer()
	start := time.Now()
	err := c.updateGroupRecord(context.Background(), "k1", func(d map[string]string) bool { return true })
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("a write that never answered: err %v, want the attempt's deadline", err)
	}
	end := start.Add(groupRecordRetry.total + 20*time.Millisecond)
	for i, d := range kc.deadlines {
		if d.After(end) {
			t.Errorf("read %d may run until %s after the write began, past its %s budget", i, d.Sub(start).Round(time.Millisecond), groupRecordRetry.total)
		}
	}
	if len(kc.deadlines) == 0 {
		t.Fatal("no read had a deadline")
	}
}

// The retry of a restore that an agent restart interrupted after the
// worker resumed cannot publish its route: the pod is not marked restored
// (which would end every retry with the worker unreachable) but handled as
// a restore that did not run, and its registrations are removed.
func TestCRIUAutoRestore_RestoredBeforeRestartRouteFailsClosed(t *testing.T) {
	ctx := context.Background()
	src := &Agent{dynClient: fakeDyn(workerCR("a", "w-old", "w-old", "u-old", true, workerSpec("10.0.0.5")))}
	data, err := src.recordRegistrations(ctx, []*corev1.Pod{containerModeRank("a", "w-old", "u-old", "10.0.0.5")})
	if err != nil {
		t.Fatal(err)
	}
	data["state"], data["size"], data["checkpoint.0"] = "complete", "1", "abc__20261008-101010"
	pod := containerModeRank("sr-1", "fn-0", "u1", "10.0.1.5")
	pod.Annotations = map[string]string{webhook.CRIURestoreAnnotation: "abc__20261008-101010", webhook.CRIURestoreContainerAnnotation: "main", webhook.CRIUGroupAnnotation: "k1"}
	pod.Status.Phase = corev1.PodRunning
	kc := k8sfake.NewSimpleClientset(pod, &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName("k1"), Namespace: "nvsnap-system"}, Data: data})
	dyn := fakeDyn()
	var publishes atomic.Int32
	dyn.PrependReactor("create", "dynamoworkermetadatas", func(k8stesting.Action) (bool, runtime.Object, error) {
		publishes.Add(1)
		return true, nil, errors.New("apiserver unavailable")
	})
	prevRetry := registrationRetry
	registrationRetry.first, registrationRetry.most, registrationRetry.total = time.Millisecond, time.Millisecond, 5*time.Millisecond
	t.Cleanup(func() { registrationRetry = prevRetry })
	a := &Agent{kubeClient: kc, dynClient: dyn, log: logrus.New()}
	prev := restoreForRequest
	restoreForRequest = func(*Agent, context.Context, RestoreRequest) (*RestoreResult, error) {
		return nil, fmt.Errorf("criu-v2: target pod is running a GPU workload (pid 7): %w", errNotPlaceholder)
	}
	t.Cleanup(func() { restoreForRequest = prev })

	a.criuRestorer().restore(ctx, "sr-1", "fn-0", "u1", "abc__20261008-101010", "main", "k1", true)

	if publishes.Load() == 0 {
		t.Fatal("the restore never tried to publish the registration")
	}
	p, gerr := kc.CoreV1().Pods("sr-1").Get(ctx, "fn-0", metav1.GetOptions{})
	if gerr == nil && p.Annotations[webhook.CRIURestoredAnnotation] != "" {
		t.Error("the pod was marked restored though its registration could not be written")
	}
	if !apierrors.IsNotFound(gerr) {
		t.Errorf("the unreachable worker's pod is left (get: %v), want it deleted", gerr)
	}
}
