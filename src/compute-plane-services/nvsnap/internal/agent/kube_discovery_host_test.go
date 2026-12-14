// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	k8sfake "k8s.io/client-go/kubernetes/fake"
)

// hostileHosts are hosts a transport or a model card's file URL may name
// that are not the captured pod's address. Every one is a host a peer
// connects to; none may pass as "no host" and be published unmoved.
var hostileHosts = []string{
	// Digit-leading names: a pod, a StatefulSet's ordinal pod behind its
	// headless service, the service itself.
	"0abc.a.svc.cluster.local",
	"7b-worker-5d9f8",
	"1p-decode-0.1p-decode.a.svc.cluster.local",
	"9-headless.a.svc",
	"worker-0.0svc.a.svc.cluster.local",
	// All digits, which is no address.
	"12345",
	"10.0.0.256",
	"010.0.0.1", // leading zeros: not an address netip accepts
	"10.0.0.1.nip.io",
	// Hyphens at a label's edges, uppercase, a trailing dot, empty labels.
	"-worker",
	"worker-",
	"worker-0.-ns.svc",
	"WORKER-0.A.SVC.CLUSTER.LOCAL",
	"worker-0.a.svc.cluster.local.",
	"0worker.",
	"worker..a.svc",
	".worker",
	// Not a host name at all.
	"_worker._tcp.a.svc",
	"wörker",
}

// Every hostile host is a host, in a transport (host:port) and in a URL,
// with and without a port: endpointHost never reports it as none, and
// never as an address.
func TestEndpointHostClassifiesEveryHost(t *testing.T) {
	for _, h := range hostileHosts {
		for _, tc := range []struct {
			s         string
			transport bool
		}{
			{h + ":44325/1c4c47d2f1de51/generate", true},
			{h + ":44325", true},
			{"tcp://" + h + ":34203", true},
			{"http://" + h + ":9090/v1/metadata/qwen/tokenizer.json", false},
			{"http://" + h + "/tokenizer.json", false},
			{"http://u@" + h + ":9090/x", false},
			// A path url.Parse rejects (a bad escape) is no reason to skip
			// the host.
			{"http://" + h + ":9090/v1/%zz", false},
		} {
			e, ok := endpointHost(tc.s, tc.transport)
			if !ok {
				t.Errorf("endpointHost(%q, %v): no host; want %q refused", tc.s, tc.transport, h)
				continue
			}
			if e.kind == hostAddr {
				t.Errorf("endpointHost(%q, %v) = address %s; want %q as a name", tc.s, tc.transport, e.addr, h)
			}
		}
	}
	// An empty host with a port is a host that cannot be told.
	if e, ok := endpointHost(":44325/x", true); !ok || e.kind != hostUnclear {
		t.Errorf("endpointHost(%q) = %+v, %v; want unclear", ":44325/x", e, ok)
	}
}

// The captured pod's own address still moves when the URL's path is one
// url.Parse rejects, and an empty-authority URL (a file) names no host.
func TestEndpointHostOwnAddressAndFiles(t *testing.T) {
	if got := moveIn(t, "http://10.0.0.1:9090/v1/%zz", []string{"10.0.0.1"}, []string{"10.0.0.2"}); got != "http://10.0.0.2:9090/v1/%zz" {
		t.Errorf("moved = %q", got)
	}
	if _, ok := endpointHost("file:///models/qwen/tokenizer.json", false); ok {
		t.Error("a file URL names a host")
	}
}

// One parser decides: the capture refuses a registration naming a hostile
// host, and so does the restore, which reads a capture an earlier build
// may have kept.
func TestForeignAddressRefusesEveryHost(t *testing.T) {
	for _, h := range hostileHosts {
		for _, put := range []func(map[string]any){
			func(spec map[string]any) {
				spec["data"].(map[string]any)["endpoints"].(map[string]any)["qwen/backend/generate/1c4c"].(map[string]any)["transport"] =
					map[string]any{"tcp": h + ":44325/1c4c47d2f1de51/generate"}
			},
			func(spec map[string]any) {
				spec["data"].(map[string]any)["event_channels"].(map[string]any)["kv"].(map[string]any)["transport"].(map[string]any)["config"] =
					map[string]any{"endpoint": "tcp://" + h + ":34203"}
			},
			func(spec map[string]any) {
				card := spec["data"].(map[string]any)["model_cards"].(map[string]any)["qwen/backend/generate/1c4c"].(map[string]any)["card_json"].(map[string]any)
				card["extra_files"] = []any{map[string]any{"path": "http://" + h + ":9090/v1/metadata/qwen/tokenizer.json"}}
			},
		} {
			spec := workerSpec("10.0.0.1")
			put(spec)
			raw, _ := json.Marshal(spec)
			if got := foreignAddress(raw, []string{"10.0.0.1"}); got == "" {
				t.Errorf("foreignAddress passed a registration naming %q: %s", h, raw)
			}
		}
	}
}

// The reported regression: a worker whose transport names it by a
// digit-leading DNS name is restored into another namespace. The restore
// must not publish the source namespace's name; it fails before the
// restore runs, and nothing is written.
func TestWriteRegistrationsRefusesADigitLeadingNameAcrossNamespaces(t *testing.T) {
	ctx := context.Background()
	for _, h := range hostileHosts {
		t.Run(h, func(t *testing.T) {
			spec := workerSpec("10.0.0.1")
			spec["data"].(map[string]any)["endpoints"].(map[string]any)["qwen/backend/generate/1c4c"].(map[string]any)["transport"] =
				map[string]any{"tcp": h + ":44325/1c4c47d2f1de51/generate"}
			raw, _ := json.Marshal(spec)

			// The capture refuses it.
			src := &Agent{dynClient: fakeDyn(workerCR("a", "0w-old", "0w-old", "u-old", true, spec))}
			if _, err := src.recordRegistrations(ctx, []*corev1.Pod{kubeRank("a", "0w-old", "u-old", "10.0.0.1", "kubernetes")}); err == nil {
				t.Errorf("captured a registration naming %q", h)
			}

			// A record kept by an earlier build: the restore refuses it.
			b, _ := json.Marshal(rankRegistrations{PodIP: "10.0.0.1", PodIPs: []string{"10.0.0.1"},
				Objects: []workerRegistration{{Suffix: "", Controller: true, Spec: raw}}})
			record := map[string]string{fmt.Sprintf(kubeRegistrationKey, 0): string(b)}
			dyn := fakeDyn()
			dst := &Agent{dynClient: dyn, kubeClient: k8sfake.NewSimpleClientset(), log: logrus.New()}
			placeholder := kubeRank("b", "0w-new", "u-new", "10.0.1.2", "kubernetes")
			later, err := dst.writeRegistrations(ctx, record, []*corev1.Pod{placeholder})
			if err == nil {
				err = dst.writeRestoredRegistrations(ctx, later)
				t.Errorf("restored a registration naming %q into namespace b (write: %v)", h, err)
			}
			got, gerr := dyn.Resource(dynamoWorkerMetadata).Namespace("b").Get(ctx, "0w-new", metav1.GetOptions{})
			if !apierrors.IsNotFound(gerr) {
				s, _ := json.Marshal(got.Object["spec"])
				if strings.Contains(string(s), h) {
					t.Errorf("published the source's address %q in namespace b: %s", h, s)
				}
			}
		})
	}
}
