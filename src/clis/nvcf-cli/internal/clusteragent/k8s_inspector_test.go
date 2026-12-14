/*
SPDX-FileCopyrightText: Copyright (c) NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package clusteragent

import (
	"context"
	"errors"
	"strings"
	"testing"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	dynamicfake "k8s.io/client-go/dynamic/fake"
)

func TestFunctionInspectionSortsIdenticalVersionsByNamespace(t *testing.T) {
	insp := newFakeInspector(
		icmsRequest("z-namespace", "request-z", "function", "version", "Create", "RUNNING", false),
		icmsRequest("a-namespace", "request-a", "function", "version", "Create", "RUNNING", false),
		icmsTerminationRequest("a-namespace", "no-identity", "PENDING"),
	)
	got, err := insp.ListFunctions(context.Background(), ListOptions{})
	if err != nil || len(got) != 2 {
		t.Fatalf("functions = %+v, error = %v", got, err)
	}
	if got[0].Namespace != "a-namespace" || got[1].Namespace != "z-namespace" {
		t.Fatalf("namespace order = %+v", got)
	}
	detail, err := insp.GetFunction(context.Background(), "function", "version")
	if err != nil || detail == nil || detail.Namespace != "a-namespace" {
		t.Fatalf("selected function = %+v, error = %v", detail, err)
	}
	missing, err := insp.GetFunction(context.Background(), "function", "missing-version")
	if missing != nil || err == nil || !strings.Contains(err.Error(), "version missing-version") {
		t.Fatalf("missing version = %+v, error = %v", missing, err)
	}
}

func TestInstanceExtractionSkipsMalformedEntriesAndSorts(t *testing.T) {
	obj := map[string]interface{}{"status": map[string]interface{}{"instances": map[string]interface{}{
		"z-instance": map[string]interface{}{"type": "Pod"},
		"a-instance": map[string]interface{}{"type": "Pod"},
		"malformed":  "not-an-object",
	}}}
	got := extractInstances(obj)
	if len(got) != 2 || got[0].ID != "a-instance" || got[1].ID != "z-instance" {
		t.Fatalf("instances = %+v", got)
	}
}

func TestGPUExtractionSkipsMalformedEntriesAndAcceptsJSONNumbers(t *testing.T) {
	obj := map[string]interface{}{"status": map[string]interface{}{"gpuUsage": map[string]interface{}{
		"z-gpu":     map[string]interface{}{"capacity": int64(8)},
		"a-gpu":     map[string]interface{}{"capacity": float64(4), "allocated": float64(1)},
		"malformed": "not-an-object",
	}}}
	got := extractGPUUsage(obj)
	if len(got) != 2 || got[0].Name != "a-gpu" || got[1].Name != "z-gpu" || got[0].Capacity != 4 || got[0].Allocated != 1 {
		t.Fatalf("GPU usage = %+v", got)
	}
}

func TestMissingCRDErrorKeepsItsCause(t *testing.T) {
	cause := apierrors.NewNotFound(schema.GroupResource{Group: "fixture.example", Resource: "widgets"}, "fixture")
	err := wrapCRDError(cause, "Widget", "fixture")
	if !errors.Is(err, cause) || !strings.Contains(err.Error(), "CRD is not installed") {
		t.Fatalf("error = %v, want wrapped missing CRD", err)
	}
}

func newFakeInspector(objs ...runtime.Object) AgentInspector {
	scheme := runtime.NewScheme()
	gvrToListKind := map[schema.GroupVersionResource]string{
		nvcfBackendGVR: "NVCFBackendList",
		icmsRequestGVR: "ICMSRequestList",
	}
	dc := dynamicfake.NewSimpleDynamicClientWithCustomListKinds(scheme, gvrToListKind, objs...)
	return NewK8sInspector(dc)
}

func nvcfBackend(namespace, name string) *unstructured.Unstructured {
	return &unstructured.Unstructured{Object: map[string]interface{}{
		"apiVersion": "nvcf.nvidia.io/v1",
		"kind":       "NVCFBackend",
		"metadata":   map[string]interface{}{"namespace": namespace, "name": name},
		"spec": map[string]interface{}{
			"version": "2.30.4",
			"clusterConfig": map[string]interface{}{
				"clusterId":   "cluster-uuid-1",
				"clusterName": "edge-1",
			},
		},
		"status": map[string]interface{}{
			"agentStatus":       "Healthy",
			"kubernetesVersion": "v1.30.2",
			"lastUpdated":       "2026-05-30T10:00:00Z",
			"gpuUsage": map[string]interface{}{
				"A100": map[string]interface{}{
					"capacity":  int64(8),
					"available": int64(3),
					"allocated": int64(5),
				},
			},
		},
	}}
}

func icmsRequest(namespace, name, functionID, versionID, action, status string, useLegacy bool) *unstructured.Unstructured {
	spec := map[string]interface{}{"action": action}
	if useLegacy {
		spec["functionId"] = functionID
		spec["functionVersionId"] = versionID
	} else {
		spec["functionDetails"] = map[string]interface{}{
			"functionId":        functionID,
			"functionVersionId": versionID,
		}
	}
	return &unstructured.Unstructured{Object: map[string]interface{}{
		"apiVersion": "nvca.nvcf.nvidia.io/v2beta1",
		"kind":       "ICMSRequest",
		"metadata":   map[string]interface{}{"namespace": namespace, "name": name},
		"spec":       spec,
		"status": map[string]interface{}{
			"requestStatus": status,
			"instances": map[string]interface{}{
				"inst-a": map[string]interface{}{
					"id":     "inst-a",
					"type":   "Pod",
					"status": "Running",
				},
			},
		},
	}}
}

// icmsTerminationRequest builds a TerminateInstances-action ICMSRequest CR
// the way NVCA actually constructs one: no spec.functionDetails and no
// deprecated spec.functionId/functionVersionId (NVCA relays the upstream
// termination message verbatim, which never carries function identity), only
// spec.terminationMsgInfo.instanceIds and a status.instances map keyed by
// those same instance IDs.
func icmsTerminationRequest(namespace, name, status string, instanceIDs ...string) *unstructured.Unstructured {
	ids := make([]interface{}, len(instanceIDs))
	instances := map[string]interface{}{}
	for i, id := range instanceIDs {
		ids[i] = id
		instances[id] = map[string]interface{}{"id": id, "type": "Pod", "status": "Terminating"}
	}
	return &unstructured.Unstructured{Object: map[string]interface{}{
		"apiVersion": "nvca.nvcf.nvidia.io/v2beta1",
		"kind":       "ICMSRequest",
		"metadata":   map[string]interface{}{"namespace": namespace, "name": name},
		"spec": map[string]interface{}{
			"action":             actionTermination,
			"terminationMsgInfo": map[string]interface{}{"instanceIds": ids},
		},
		"status": map[string]interface{}{
			"requestStatus": status,
			"instances":     instances,
		},
	}}
}

// podInstanceRecord builds one Pod-backed status.instances record with the
// state NVCA last recorded and the state it last reported to ICMS.
func podInstanceRecord(status, lastReportedStatus string) map[string]interface{} {
	return map[string]interface{}{"type": "Pod", "status": status, "lastReportedStatus": lastReportedStatus}
}

func TestStatusExtractsBackendFields(t *testing.T) {
	insp := newFakeInspector(nvcfBackend("nvca-operator", "backend"))

	st, err := insp.Status(context.Background(), "nvca-operator")
	if err != nil {
		t.Fatalf("Status returned error: %v", err)
	}
	if st.NVCAVersion != "2.30.4" {
		t.Errorf("NVCAVersion = %q, want 2.30.4", st.NVCAVersion)
	}
	if st.AgentHealth != "Healthy" {
		t.Errorf("AgentHealth = %q, want Healthy", st.AgentHealth)
	}
	if st.ClusterID != "cluster-uuid-1" || st.ClusterName != "edge-1" {
		t.Errorf("cluster identity = %q/%q, want cluster-uuid-1/edge-1", st.ClusterID, st.ClusterName)
	}
	if len(st.GPU) != 1 || st.GPU[0].Name != "A100" || st.GPU[0].Capacity != 8 || st.GPU[0].Allocated != 5 {
		t.Errorf("GPU = %+v, want one A100 with capacity 8 allocated 5", st.GPU)
	}
}

func TestStatusErrorsWhenNoBackend(t *testing.T) {
	insp := newFakeInspector()
	if _, err := insp.Status(context.Background(), "nvca-operator"); err == nil {
		t.Fatal("expected error when no NVCFBackend exists")
	}
}

func TestListFunctionsAcrossNamespaces(t *testing.T) {
	insp := newFakeInspector(
		icmsRequest("ns-b", "r2", "fn-2", "v1", "", statusCompleted, false),
		icmsRequest("ns-a", "r1", "fn-1", "v1", "", statusInProgress, true),
		icmsRequest("ns-a", "r3", "fn-1", "v2", "", statusFailed, false),
	)

	got, err := insp.ListFunctions(context.Background(), ListOptions{})
	if err != nil {
		t.Fatalf("ListFunctions returned error: %v", err)
	}
	// FAILED functions are included by default; deterministic order fn-1 then fn-2.
	if len(got) != 3 {
		t.Fatalf("got %d functions, want 3 (failed included): %+v", len(got), got)
	}
	if got[0].FunctionID != "fn-1" || got[1].FunctionID != "fn-1" || got[2].FunctionID != "fn-2" {
		t.Errorf("order = %s,%s,%s want fn-1,fn-1,fn-2", got[0].FunctionID, got[1].FunctionID, got[2].FunctionID)
	}
	if got[0].Phase != PhaseDeploying {
		t.Errorf("fn-1 phase = %q, want DEPLOYING", got[0].Phase)
	}
	if got[0].InstanceCount != 1 {
		t.Errorf("fn-1 instance count = %d, want 1", got[0].InstanceCount)
	}
}

func TestListFunctionsFailedPhaseFilter(t *testing.T) {
	insp := newFakeInspector(
		icmsRequest("ns-a", "r1", "fn-1", "v1", "", statusCompleted, false),
		icmsRequest("ns-a", "r2", "fn-2", "v1", "", statusFailed, false),
	)

	got, err := insp.ListFunctions(context.Background(), ListOptions{PhaseFilter: PhaseFailed})
	if err != nil {
		t.Fatalf("ListFunctions returned error: %v", err)
	}
	if len(got) != 1 || got[0].FunctionID != "fn-2" {
		t.Fatalf("got %+v, want only fn-2 with --phase FAILED", got)
	}
}

func TestListFunctionsPhaseFilter(t *testing.T) {
	insp := newFakeInspector(
		icmsRequest("ns-a", "r1", "fn-1", "v1", "", statusCompleted, false),
		icmsRequest("ns-a", "r2", "fn-2", "v1", "", statusInProgress, false),
		icmsRequest("ns-a", "r3", "fn-3", "v1", actionTermination, statusCompleted, false),
	)

	got, err := insp.ListFunctions(context.Background(), ListOptions{PhaseFilter: PhaseDraining})
	if err != nil {
		t.Fatalf("ListFunctions returned error: %v", err)
	}
	if len(got) != 1 || got[0].FunctionID != "fn-3" {
		t.Fatalf("phase filter DRAINING = %+v, want only fn-3", got)
	}
}

func TestListFunctionsRecoversIdentityForTerminationRequestViaInstanceIDs(t *testing.T) {
	// Regression test: a TerminateInstances-action
	// ICMSRequest CR carries no functionId/functionVersionId directly (see
	// icmsTerminationRequest), but shares an instance ID with the function's
	// creation-action CR. The DRAINING record must recover the real identity
	// via that shared instance ID rather than reporting empty strings. The
	// creation request is DRAINING too, since the termination request lists its
	// instance.
	insp := newFakeInspector(
		icmsRequest("nvcf-backend", "r1", "fn-1", "v1", "", statusCompleted, false),
		icmsTerminationRequest("nvcf-backend", "r2", statusCompleted, "inst-a"),
	)

	got, err := insp.ListFunctions(context.Background(), ListOptions{PhaseFilter: PhaseDraining})
	if err != nil {
		t.Fatalf("ListFunctions returned error: %v", err)
	}
	if len(got) != 2 {
		t.Fatalf("got %d functions, want 2 DRAINING records: %+v", len(got), got)
	}
	actions := map[string]bool{}
	for _, fn := range got {
		actions[fn.Action] = true
		if fn.FunctionID != "fn-1" || fn.FunctionVersionID != "v1" {
			t.Errorf("DRAINING %q record identity = %q/%q, want fn-1/v1 recovered via instance ID", fn.Action, fn.FunctionID, fn.FunctionVersionID)
		}
	}
	if !actions[actionTermination] {
		t.Errorf("DRAINING records %+v lack the termination request", got)
	}
}

// A termination request that failed is not removing the instances it lists, so
// it does not make the function they belong to DRAINING.
func TestListFunctionsIgnoresFailedTerminationRequestsForDrain(t *testing.T) {
	tests := []struct {
		terminationStatus string
		want              Phase
	}{
		{terminationStatus: statusInProgress, want: PhaseDraining},
		{terminationStatus: statusCompleted, want: PhaseDraining},
		{terminationStatus: statusFailed, want: PhaseActive},
		{terminationStatus: statusFailureAcknowledged, want: PhaseActive},
	}
	for _, tt := range tests {
		t.Run(tt.terminationStatus, func(t *testing.T) {
			insp := newFakeInspector(
				icmsRequest("nvcf-backend", "r1", "fn-1", "v1", "", statusCompleted, false),
				icmsTerminationRequest("nvcf-backend", "r2", tt.terminationStatus, "inst-a"),
			)

			got, err := insp.ListFunctions(context.Background(), ListOptions{})
			if err != nil {
				t.Fatalf("ListFunctions returned error: %v", err)
			}
			var creation *ScheduledFunction
			for i := range got {
				if got[i].Action != actionTermination {
					creation = &got[i]
				}
			}
			if creation == nil {
				t.Fatalf("no creation request record in %+v", got)
			}
			if creation.Phase != tt.want {
				t.Errorf("creation request phase = %q, want %q", creation.Phase, tt.want)
			}
		})
	}
}

func TestListFunctionsOmitsTerminationRequestWithNoRecoverableIdentity(t *testing.T) {
	// When no other CR's status.instances shares an instance ID with the
	// termination request, identity truly cannot be recovered. Per the
	// bug's expected behavior, the CLI must omit the record rather than
	// return one with empty functionId/functionVersionId.
	insp := newFakeInspector(
		icmsTerminationRequest("nvcf-backend", "r1", statusCompleted, "inst-orphan"),
	)

	got, err := insp.ListFunctions(context.Background(), ListOptions{})
	if err != nil {
		t.Fatalf("ListFunctions returned error: %v", err)
	}
	if len(got) != 0 {
		t.Fatalf("got %+v, want no records for an unrecoverable termination request", got)
	}
}

func TestListFunctionsDoesNotRecoverIdentityAcrossNamespaces(t *testing.T) {
	// Regression test: instance ID correlation must stay scoped to the
	// termination request's own namespace. If a same-named instance ID
	// happens to exist in another namespace's creation request, that must
	// not be treated as a match; the record must be omitted, not mislabeled.
	insp := newFakeInspector(
		icmsRequest("ns-other", "r1", "fn-other", "v1", "", statusCompleted, false),
		icmsTerminationRequest("nvcf-backend", "r2", statusCompleted, "inst-a"),
	)

	got, err := insp.ListFunctions(context.Background(), ListOptions{PhaseFilter: PhaseDraining})
	if err != nil {
		t.Fatalf("ListFunctions returned error: %v", err)
	}
	if len(got) != 0 {
		t.Fatalf("got %+v, want no DRAINING record: instance ID match in a different namespace must not be used", got)
	}
}

func TestGetFunctionMatchesVersion(t *testing.T) {
	insp := newFakeInspector(
		icmsRequest("ns-a", "r1", "fn-1", "v1", "", statusCompleted, false),
		icmsRequest("ns-a", "r2", "fn-1", "v2", "", statusInProgress, false),
	)

	d, err := insp.GetFunction(context.Background(), "fn-1", "v2")
	if err != nil {
		t.Fatalf("GetFunction returned error: %v", err)
	}
	if d.FunctionVersionID != "v2" || d.Phase != PhaseDeploying {
		t.Errorf("got version %q phase %q, want v2 DEPLOYING", d.FunctionVersionID, d.Phase)
	}
	if len(d.Instances) != 1 || d.Instances[0].ID != "inst-a" {
		t.Errorf("instances = %+v, want one inst-a", d.Instances)
	}
}

func TestGetFunctionRecoversIdentityForTerminationRequestViaInstanceIDs(t *testing.T) {
	// Regression test: GetFunction must apply the same instance-ID identity
	// recovery as ListFunctions. sortICMSRequests orders the termination
	// request (empty direct identity) before the creation request ("fn-1"),
	// so the scan reaches it first; asserting Action here (not just the
	// resolved IDs, which the creation request would also satisfy) proves
	// the termination request itself was matched via correlation, not
	// skipped in favor of the creation request.
	insp := newFakeInspector(
		icmsRequest("nvcf-backend", "r1", "fn-1", "v1", "", statusCompleted, false),
		icmsTerminationRequest("nvcf-backend", "r2", statusCompleted, "inst-a"),
	)

	d, err := insp.GetFunction(context.Background(), "fn-1", "v1")
	if err != nil {
		t.Fatalf("GetFunction returned error: %v", err)
	}
	if d.FunctionID != "fn-1" || d.FunctionVersionID != "v1" {
		t.Errorf("got %q/%q, want fn-1/v1", d.FunctionID, d.FunctionVersionID)
	}
	if d.Action != actionTermination {
		t.Errorf("Action = %q, want %q: the termination request must be matched via correlation, not skipped", d.Action, actionTermination)
	}
}

func TestGetFunctionDeterministicWithoutVersion(t *testing.T) {
	// Same functionID, two versions in different namespaces. With versionID
	// omitted, the result must be stable (lowest version by sort order).
	insp := newFakeInspector(
		icmsRequest("ns-b", "r2", "fn-x", "v2", "", statusCompleted, false),
		icmsRequest("ns-a", "r1", "fn-x", "v1", "", statusInProgress, false),
	)

	d, err := insp.GetFunction(context.Background(), "fn-x", "")
	if err != nil {
		t.Fatalf("GetFunction returned error: %v", err)
	}
	if d.FunctionVersionID != "v1" {
		t.Errorf("GetFunction(fn-x, \"\") = version %q, want deterministic v1", d.FunctionVersionID)
	}
}

func TestGetFunctionNotFound(t *testing.T) {
	insp := newFakeInspector(icmsRequest("ns-a", "r1", "fn-1", "v1", "", statusCompleted, false))
	if _, err := insp.GetFunction(context.Background(), "missing", ""); err == nil {
		t.Fatal("expected error for missing function")
	}
}

// TestScheduledFunctionPhaseWithTerminatedInstances covers an instance NVCA has
// reported terminated, which stays listed while the rest of its request runs.
// Beside a running instance it is not a drain. The request is DRAINING when
// every instance is reported terminated, when an instance is terminated but
// not yet reported, or when a termination request lists an instance that is
// not reported terminated yet.
// Instances NVCA has reported terminated are history: they neither make a
// function DRAINING on their own nor count as its instances.
func TestScheduledFunctionWithTerminatedInstances(t *testing.T) {
	tests := []struct {
		name        string
		instances   map[string]interface{}
		terminating map[string]bool
		want        Phase
		wantCount   int
	}{
		{
			name: "running instances are active",
			instances: map[string]interface{}{
				"inst-a": podInstanceRecord("running", "running"),
				"inst-b": podInstanceRecord("running", "running"),
			},
			want:      PhaseActive,
			wantCount: 2,
		},
		{
			name:      "no instances keeps the request phase",
			instances: map[string]interface{}{},
			want:      PhaseActive,
			wantCount: 0,
		},
		{
			name: "one reported terminated beside running instances is active",
			instances: map[string]interface{}{
				"inst-a": podInstanceRecord("terminated", "terminated"),
				"inst-b": podInstanceRecord("running", "running"),
				"inst-c": podInstanceRecord("running", "running"),
			},
			want:      PhaseActive,
			wantCount: 2,
		},
		{
			name: "every instance reported terminated is draining",
			instances: map[string]interface{}{
				"inst-a": podInstanceRecord("terminated", "terminated"),
				"inst-b": podInstanceRecord("terminated", "terminated"),
			},
			want:      PhaseDraining,
			wantCount: 0,
		},
		{
			// NVCA maintenance eviction records the instance before the
			// status loop reports it.
			name: "evicted instance not yet reported is draining",
			instances: map[string]interface{}{
				"inst-a": podInstanceRecord("terminated", ""),
				"inst-b": podInstanceRecord("running", "running"),
			},
			want:      PhaseDraining,
			wantCount: 2,
		},
		{
			// nvcf-cli kill sets only lastReportedStatus.
			name: "instance killed by nvcf-cli beside a running instance is active",
			instances: map[string]interface{}{
				"inst-a": podInstanceRecord("running", "terminated"),
				"inst-b": podInstanceRecord("running", "running"),
			},
			want:      PhaseActive,
			wantCount: 1,
		},
		{
			// A termination request removes every instance, and one is reported.
			name: "scale to zero before the last instance is reported is draining",
			instances: map[string]interface{}{
				"inst-a": podInstanceRecord("terminated", "terminated"),
				"inst-b": podInstanceRecord("running", "running"),
			},
			terminating: map[string]bool{"inst-a": true, "inst-b": true},
			want:        PhaseDraining,
			wantCount:   1,
		},
		{
			// A termination request removed one instance, which is reported.
			name: "scale down after the removed instance is reported is active",
			instances: map[string]interface{}{
				"inst-a": podInstanceRecord("terminated", "terminated"),
				"inst-b": podInstanceRecord("running", "running"),
			},
			terminating: map[string]bool{"inst-a": true},
			want:        PhaseActive,
			wantCount:   1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			obj := map[string]interface{}{
				"status": map[string]interface{}{
					"requestStatus": statusCompletionAcknowledged,
					"instances":     tt.instances,
				},
			}
			got := scheduledFunctionFromObj(obj, "ns-a", "fn-1", "v1", tt.terminating)
			if got.Phase != tt.want {
				t.Errorf("phase = %q, want %q", got.Phase, tt.want)
			}
			if got.InstanceCount != tt.wantCount {
				t.Errorf("instance count = %d, want %d", got.InstanceCount, tt.wantCount)
			}
		})
	}
}
