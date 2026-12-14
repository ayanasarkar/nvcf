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
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"errors"
	"math/big"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/runtime/schema"
	dynamicfake "k8s.io/client-go/dynamic/fake"
	k8sfake "k8s.io/client-go/kubernetes/fake"
	k8stesting "k8s.io/client-go/testing"
)

func TestDeploymentValidationPreservesBackendAndRequestListErrors(t *testing.T) {
	for _, resource := range []string{"nvcfbackends", "icmsrequests"} {
		t.Run(resource, func(t *testing.T) {
			v := newFakeValidator(nil, []runtime.Object{validatorBackend("system", "Healthy", 0, 0)}, nil)
			cause := errors.New("fixture list failure")
			calls := 0
			v.dc.(*dynamicfake.FakeDynamicClient).PrependReactor("list", resource, func(k8stesting.Action) (bool, runtime.Object, error) { calls++; return true, nil, cause })
			got, err := v.ValidateDeployment(context.Background(), "function", "version", ValidateOptions{BackendNS: testBackendNS})
			if got != nil || !errors.Is(err, cause) {
				t.Fatalf("validation = %v, error = %v, want wrapped list failure", got, err)
			}
			if calls != 1 {
				t.Fatalf("injected list calls = %d, want 1", calls)
			}
		})
	}
}

func TestNVCAReadyReplicasDoNotHideFailedVersionProbe(t *testing.T) {
	v := newFakeValidator(http.DefaultClient, nil, []runtime.Object{validatorNVCADeploy("system", 1, 1)})
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	got := v.checkNVCAReachable(ctx, &clusterContext{systemNS: "system"}, ValidateOptions{NVCAURL: "http://probe.example.invalid"})
	if got.Status != CheckFailed || !strings.Contains(got.Message, "GET /version failed") || !strings.Contains(got.Message, "context canceled") {
		t.Fatalf("check = %+v, want cancelled version probe failure", got)
	}
}

func TestPodReadinessFailsWhenNoFunctionInstancesExist(t *testing.T) {
	got := checkPodReadiness(context.Background(), k8sfake.NewSimpleClientset(), nil, "fixture", nil)
	if got.Status != CheckFailed || got.Message != "no instances running for this function version" {
		t.Fatalf("check = %+v", got)
	}
}

func TestPodSeverityRejectsImagePullAndRepeatedWaiting(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status corev1.ContainerStatus
		init   bool
		want   string
	}{
		{name: "init pull failure", init: true, status: corev1.ContainerStatus{Name: "init", State: corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{Reason: "ErrImagePull", Message: "fixture denied"}}}, want: "ErrImagePull"},
		{name: "container pull backoff", status: corev1.ContainerStatus{Name: "worker", State: corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{Reason: "ImagePullBackOff"}}}, want: "ImagePullBackOff"},
		{name: "last waiting state", status: corev1.ContainerStatus{Name: "worker", RestartCount: podReadinessRestartThreshold, LastTerminationState: corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{Reason: "CrashLoopBackOff"}}}, want: "last state: CrashLoopBackOff"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			pod := &corev1.Pod{}
			if tc.init {
				pod.Status.InitContainerStatuses = []corev1.ContainerStatus{tc.status}
			} else {
				pod.Status.ContainerStatuses = []corev1.ContainerStatus{tc.status}
			}
			message, severity := podReadinessSeverity(pod)
			if severity != podSeverityFailed || !strings.Contains(message, tc.want) {
				t.Fatalf("severity = %v, message = %q, want failed containing %q", severity, message, tc.want)
			}
		})
	}
}

func TestCleanContainerExitWithoutReadyConditionIsNotExempt(t *testing.T) {
	container := corev1.ContainerStatus{State: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{StartedAt: metav1.NewTime(time.Now().Add(-time.Minute)), ExitCode: 0}}}
	if exitedCleanlyAfterPodReady(corev1.PodStatus{}, container) {
		t.Fatal("missing Ready condition must not qualify as a clean post-readiness exit")
	}
}

func newFakeValidator(httpCli *http.Client, dynObjs, k8sObjs []runtime.Object) *k8sValidator {
	scheme := runtime.NewScheme()
	gvrToListKind := map[schema.GroupVersionResource]string{
		nvcfBackendGVR: "NVCFBackendList",
		icmsRequestGVR: "ICMSRequestList",
		miniServiceGVR: "MiniServiceList",
	}
	dc := dynamicfake.NewSimpleDynamicClientWithCustomListKinds(scheme, gvrToListKind, dynObjs...)
	cs := k8sfake.NewSimpleClientset(k8sObjs...)
	return &k8sValidator{cs: cs, dc: dc, httpCli: httpCli}
}

// validatorBackend builds an NVCFBackend CR with the status fields the checks
// read. Zero gpuCapacity and empty agentStatus omit those sections.
func validatorBackend(systemNS, agentStatus string, gpuCapacity, gpuAllocated int64) *unstructured.Unstructured {
	cc := map[string]interface{}{
		"clusterId":       testClusterID,
		"clusterName":     testCluster,
		"systemNamespace": systemNS,
	}
	status := map[string]interface{}{}
	if agentStatus != "" {
		status["agentStatus"] = agentStatus
	}
	if gpuCapacity > 0 || gpuAllocated > 0 {
		status["gpuUsage"] = map[string]interface{}{
			"A100": map[string]interface{}{
				"capacity":  gpuCapacity,
				"available": gpuCapacity - gpuAllocated,
				"allocated": gpuAllocated,
			},
		}
	}
	return &unstructured.Unstructured{Object: map[string]interface{}{
		"apiVersion": "nvcf.nvidia.io/v1",
		"kind":       "NVCFBackend",
		"metadata":   map[string]interface{}{"namespace": testBackendNS, "name": "backend"},
		"spec":       map[string]interface{}{"clusterConfig": cc},
		"status":     status,
	}}
}

func validatorNVCADeploy(systemNS string, desired, ready int32) *appsv1.Deployment {
	return &appsv1.Deployment{
		ObjectMeta: metav1.ObjectMeta{Name: nvcaDeploymentName, Namespace: systemNS},
		Spec:       appsv1.DeploymentSpec{Replicas: &desired},
		Status:     appsv1.DeploymentStatus{ReadyReplicas: ready},
	}
}

func gpuNode(name string, gpus int64) *corev1.Node {
	return &corev1.Node{
		ObjectMeta: metav1.ObjectMeta{Name: name},
		Status: corev1.NodeStatus{
			Allocatable: corev1.ResourceList{
				gpuResourceName: *resource.NewQuantity(gpus, resource.DecimalSI),
			},
		},
	}
}

func dockerSecret(ns, name string, valid bool) *corev1.Secret {
	data := `{"auths":{"nvcr.io":{"auth":"dXNlcjpwYXNz"}}}`
	if !valid {
		data = `{"auths":{}}`
	}
	return &corev1.Secret{
		ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: name},
		Type:       corev1.SecretTypeDockerConfigJson,
		Data:       map[string][]byte{corev1.DockerConfigJsonKey: []byte(data)},
	}
}

func tlsSecret(t *testing.T, ns, name string, notAfter time.Time) *corev1.Secret {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatalf("generate key: %v", err)
	}
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		Subject:      pkix.Name{CommonName: name},
		NotBefore:    notAfter.Add(-365 * 24 * time.Hour),
		NotAfter:     notAfter,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		t.Fatalf("create certificate: %v", err)
	}
	certPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
	return &corev1.Secret{
		ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: name},
		Type:       corev1.SecretTypeTLS,
		Data:       map[string][]byte{corev1.TLSCertKey: certPEM},
	}
}

// icmsWithInstances builds an ICMSRequest with explicit instance statuses, used
// by the deployment checks where the inspector's fixed Running instance is not
// expressive enough.
func icmsWithInstances(ns, name, fid, vid, requestStatus string, instanceStatuses map[string]string) *unstructured.Unstructured {
	insts := map[string]interface{}{}
	for id, st := range instanceStatuses {
		insts[id] = map[string]interface{}{"id": id, "status": st}
	}
	return &unstructured.Unstructured{Object: map[string]interface{}{
		"apiVersion": "nvca.nvcf.nvidia.io/v2beta1",
		"kind":       "ICMSRequest",
		"metadata":   map[string]interface{}{"namespace": ns, "name": name},
		"spec":       map[string]interface{}{"functionDetails": map[string]interface{}{"functionId": fid, "functionVersionId": vid}},
		"status":     map[string]interface{}{"requestStatus": requestStatus, "instances": insts},
	}}
}

// fakePod builds a minimal Pod for the fake typed clientset with a given
// PodReady condition and no container statuses (a clean-ready or
// not-yet-scheduled case).
func fakePod(ns, name string, ready corev1.ConditionStatus) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: ns},
		Status: corev1.PodStatus{
			Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: ready}},
		},
	}
}

// fakeTerminatedPod builds a not-ready Pod whose container is currently
// terminated with a non-zero exit code, matching a container that just
// crashed (Pod phase stays Running under restartPolicy: Always, only the
// container state reflects the crash).
func fakeTerminatedPod(ns, name, containerName string, exitCode int32, reason string) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: ns},
		Status: corev1.PodStatus{
			Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionFalse}},
			ContainerStatuses: []corev1.ContainerStatus{{
				Name:  containerName,
				State: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: exitCode, Reason: reason}},
			}},
		},
	}
}

// fakeCrashLoopingPod builds a not-ready Pod whose container is currently
// cycling (Waiting) but has restarted past the failure threshold, with its
// last crash recorded in LastTerminationState -- the case where the
// container is never caught mid-Terminated by a point-in-time check.
func fakeCrashLoopingPod(ns, name, containerName string, restartCount, lastExitCode int32, lastReason string) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: ns},
		Status: corev1.PodStatus{
			Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionFalse}},
			ContainerStatuses: []corev1.ContainerStatus{{
				Name:         containerName,
				RestartCount: restartCount,
				State:        corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{Reason: "CrashLoopBackOff"}},
				LastTerminationState: corev1.ContainerState{
					Terminated: &corev1.ContainerStateTerminated{ExitCode: lastExitCode, Reason: lastReason},
				},
			}},
		},
	}
}

// checkByName returns the result for one check, failing the test if it is absent.
func checkByName(t *testing.T, checks []CheckResult, name string) CheckResult {
	t.Helper()
	for _, c := range checks {
		if c.Name == name {
			return c
		}
	}
	t.Fatalf("check %q not found in %+v", name, checks)
	return CheckResult{}
}

// --- Validate ---

func TestValidateAllChecksPass(t *testing.T) {
	v := newFakeValidator(nil,
		[]runtime.Object{validatorBackend(testSystemNS, agentStatusHealthy, 8, 5)},
		[]runtime.Object{
			validatorNVCADeploy(testSystemNS, 1, 1),
			gpuNode("node-1", 8),
			dockerSecret(testSystemNS, "ngc-pull", true),
			tlsSecret(t, testSystemNS, "nvca-tls", nowFunc().Add(90*24*time.Hour)),
		},
	)

	res, err := v.Validate(context.Background(), ValidateOptions{BackendNS: testBackendNS})
	if err != nil {
		t.Fatalf("Validate returned error: %v", err)
	}
	if res.ClusterID != testClusterID || res.ClusterName != testCluster {
		t.Errorf("cluster identity = %q/%q, want %q/%q", res.ClusterID, res.ClusterName, testClusterID, testCluster)
	}
	if len(res.Checks) != len(AllClusterChecks) {
		t.Fatalf("ran %d checks, want %d", len(res.Checks), len(AllClusterChecks))
	}
	if res.HasFailure() {
		t.Fatalf("expected no failures, got %+v", res.Checks)
	}
	for _, name := range []string{CheckNVCAReachable, CheckGPUCapacity, CheckNATSHealth, CheckPullSecret, CheckTLSCert} {
		if got := checkByName(t, res.Checks, name); got.Status != CheckPassed {
			t.Errorf("%s = %s (%s), want PASS", name, got.Status, got.Message)
		}
	}
}

func TestValidateNVCAReachableFailsWhenNotReady(t *testing.T) {
	v := newFakeValidator(nil,
		[]runtime.Object{validatorBackend(testSystemNS, agentStatusHealthy, 8, 5)},
		[]runtime.Object{validatorNVCADeploy(testSystemNS, 2, 0)},
	)

	res, err := v.Validate(context.Background(), ValidateOptions{BackendNS: testBackendNS, CheckNames: []string{CheckNVCAReachable}})
	if err != nil {
		t.Fatalf("Validate returned error: %v", err)
	}
	got := checkByName(t, res.Checks, CheckNVCAReachable)
	if got.Status != CheckFailed {
		t.Errorf("nvca-reachable = %s, want FAIL (%s)", got.Status, got.Message)
	}
}

func TestValidateGPUCapacityMismatchWarns(t *testing.T) {
	v := newFakeValidator(nil,
		[]runtime.Object{validatorBackend(testSystemNS, agentStatusHealthy, 8, 0)},
		[]runtime.Object{gpuNode("node-1", 4)},
	)

	res, err := v.Validate(context.Background(), ValidateOptions{BackendNS: testBackendNS, CheckNames: []string{CheckGPUCapacity}})
	if err != nil {
		t.Fatalf("Validate returned error: %v", err)
	}
	got := checkByName(t, res.Checks, CheckGPUCapacity)
	if got.Status != CheckWarning {
		t.Errorf("gpu-capacity = %s, want WARN (%s)", got.Status, got.Message)
	}
}

func TestValidatePullSecretFailsOnMalformed(t *testing.T) {
	v := newFakeValidator(nil,
		[]runtime.Object{validatorBackend(testSystemNS, agentStatusHealthy, 0, 0)},
		[]runtime.Object{dockerSecret(testSystemNS, "bad-pull", false)},
	)

	res, err := v.Validate(context.Background(), ValidateOptions{BackendNS: testBackendNS, CheckNames: []string{CheckPullSecret}})
	if err != nil {
		t.Fatalf("Validate returned error: %v", err)
	}
	got := checkByName(t, res.Checks, CheckPullSecret)
	if got.Status != CheckFailed {
		t.Errorf("pull-secret = %s, want FAIL (%s)", got.Status, got.Message)
	}
}

func TestValidateTLSCertExpiryWindows(t *testing.T) {
	t.Run("warns within window", func(t *testing.T) {
		v := newFakeValidator(nil,
			[]runtime.Object{validatorBackend(testSystemNS, agentStatusHealthy, 0, 0)},
			[]runtime.Object{tlsSecret(t, testSystemNS, "soon", nowFunc().Add(10*24*time.Hour))},
		)
		res, err := v.Validate(context.Background(), ValidateOptions{BackendNS: testBackendNS, CheckNames: []string{CheckTLSCert}})
		if err != nil {
			t.Fatalf("Validate returned error: %v", err)
		}
		if got := checkByName(t, res.Checks, CheckTLSCert); got.Status != CheckWarning {
			t.Errorf("tls-cert = %s, want WARN (%s)", got.Status, got.Message)
		}
	})

	t.Run("fails when expired", func(t *testing.T) {
		v := newFakeValidator(nil,
			[]runtime.Object{validatorBackend(testSystemNS, agentStatusHealthy, 0, 0)},
			[]runtime.Object{tlsSecret(t, testSystemNS, "expired", nowFunc().Add(-time.Hour))},
		)
		res, err := v.Validate(context.Background(), ValidateOptions{BackendNS: testBackendNS, CheckNames: []string{CheckTLSCert}})
		if err != nil {
			t.Fatalf("Validate returned error: %v", err)
		}
		if got := checkByName(t, res.Checks, CheckTLSCert); got.Status != CheckFailed {
			t.Errorf("tls-cert = %s, want FAIL (%s)", got.Status, got.Message)
		}
	})
}

func TestValidateCheckFilterRunsOnlyNamed(t *testing.T) {
	v := newFakeValidator(nil,
		[]runtime.Object{validatorBackend(testSystemNS, agentStatusHealthy, 8, 5)},
		[]runtime.Object{gpuNode("node-1", 8)},
	)

	res, err := v.Validate(context.Background(), ValidateOptions{BackendNS: testBackendNS, CheckNames: []string{CheckGPUCapacity}})
	if err != nil {
		t.Fatalf("Validate returned error: %v", err)
	}
	if len(res.Checks) != 1 || res.Checks[0].Name != CheckGPUCapacity {
		t.Fatalf("ran %+v, want only gpu-capacity", res.Checks)
	}
}

func TestValidateFailFastStopsAfterFirstFailure(t *testing.T) {
	// No NVCA deployment -> nvca-reachable (the first check) fails; fail-fast must
	// stop before running the rest.
	v := newFakeValidator(nil,
		[]runtime.Object{validatorBackend(testSystemNS, agentStatusHealthy, 8, 5)},
		[]runtime.Object{gpuNode("node-1", 8)},
	)

	res, err := v.Validate(context.Background(), ValidateOptions{BackendNS: testBackendNS, FailFast: true})
	if err != nil {
		t.Fatalf("Validate returned error: %v", err)
	}
	if len(res.Checks) != 1 {
		t.Fatalf("fail-fast ran %d checks, want 1: %+v", len(res.Checks), res.Checks)
	}
	if res.Checks[0].Name != CheckNVCAReachable || res.Checks[0].Status != CheckFailed {
		t.Errorf("first check = %+v, want nvca-reachable FAIL", res.Checks[0])
	}
}

func TestValidateErrorsWithoutBackend(t *testing.T) {
	v := newFakeValidator(nil, nil, nil)
	if _, err := v.Validate(context.Background(), ValidateOptions{BackendNS: testBackendNS}); err == nil {
		t.Fatal("expected error when no NVCFBackend exists")
	}
}

func TestValidateNVCAReachableHTTPProbe(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/version" {
			w.WriteHeader(http.StatusOK)
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	v := newFakeValidator(srv.Client(),
		[]runtime.Object{validatorBackend(testSystemNS, agentStatusHealthy, 0, 0)},
		[]runtime.Object{validatorNVCADeploy(testSystemNS, 1, 1)},
	)

	res, err := v.Validate(context.Background(), ValidateOptions{BackendNS: testBackendNS, CheckNames: []string{CheckNVCAReachable}, NVCAURL: srv.URL})
	if err != nil {
		t.Fatalf("Validate returned error: %v", err)
	}
	if got := checkByName(t, res.Checks, CheckNVCAReachable); got.Status != CheckPassed {
		t.Errorf("nvca-reachable = %s, want PASS (%s)", got.Status, got.Message)
	}
}

// --- ValidateDeployment ---

func TestValidateDeploymentPodReadinessFails(t *testing.T) {
	v := newFakeValidator(nil,
		[]runtime.Object{
			validatorBackend(testSystemNS, agentStatusHealthy, 8, 5),
			icmsWithInstances(testRequestsNS, "r1", "fn-1", "v1", statusCompleted, map[string]string{"inst-a": "Error"}),
		},
		nil,
	)

	out, err := v.ValidateDeployment(context.Background(), "fn-1", "v1", ValidateOptions{BackendNS: testBackendNS})
	if err != nil {
		t.Fatalf("ValidateDeployment returned error: %v", err)
	}
	if out.FunctionID != "fn-1" || out.FunctionVersionID != "v1" {
		t.Errorf("identity = %q/%q, want fn-1/v1", out.FunctionID, out.FunctionVersionID)
	}
	if got := checkByName(t, out.Checks, "pod-readiness"); got.Status != CheckFailed {
		t.Errorf("pod-readiness = %s, want FAIL (%s)", got.Status, got.Message)
	}
}

// TestValidateDeploymentPodReadinessFailsOnCrashedContainerDespiteCleanCRStatus
// is the direct regression test for the bug this fix addresses: the
// ICMSRequest CR's mirrored status string looks healthy (NVCA hasn't
// reconciled the crash into it yet), but the real Pod's container has
// terminated with a non-zero exit code. pod-readiness must fail from the
// live Pod, not the stale CR string.
func TestValidateDeploymentPodReadinessFailsOnCrashedContainerDespiteCleanCRStatus(t *testing.T) {
	v := newFakeValidator(nil,
		[]runtime.Object{
			validatorBackend(testSystemNS, agentStatusHealthy, 8, 5),
			icmsWithInstances(testRequestsNS, "r1", "fn-1", "v1", statusInProgress, map[string]string{"inst-a": "starting"}),
		},
		[]runtime.Object{fakeTerminatedPod(testRequestsNS, "inst-a", "inference", 127, "Error")},
	)

	out, err := v.ValidateDeployment(context.Background(), "fn-1", "v1", ValidateOptions{BackendNS: testBackendNS})
	if err != nil {
		t.Fatalf("ValidateDeployment returned error: %v", err)
	}
	got := checkByName(t, out.Checks, "pod-readiness")
	if got.Status != CheckFailed {
		t.Errorf("pod-readiness = %s, want FAIL (%s)", got.Status, got.Message)
	}
	if !strings.Contains(got.Message, "exit code 127") {
		t.Errorf("pod-readiness message = %q, want it to mention exit code 127", got.Message)
	}
}

// TestValidateDeploymentPodReadinessFailsOnCrashedInitContainer confirms an
// init container's terminated state is inspected the same way as a regular
// container's, instead of only pod.Status.ContainerStatuses -- otherwise a
// failing init container falls through to the generic Ready=False message.
func TestValidateDeploymentPodReadinessFailsOnCrashedInitContainer(t *testing.T) {
	pod := fakeTerminatedPod(testRequestsNS, "inst-a", "setup", 1, "Error")
	pod.Status.InitContainerStatuses = pod.Status.ContainerStatuses
	pod.Status.ContainerStatuses = nil

	v := newFakeValidator(nil,
		[]runtime.Object{
			validatorBackend(testSystemNS, agentStatusHealthy, 8, 5),
			icmsWithInstances(testRequestsNS, "r1", "fn-1", "v1", statusInProgress, map[string]string{"inst-a": "starting"}),
		},
		[]runtime.Object{pod},
	)

	out, err := v.ValidateDeployment(context.Background(), "fn-1", "v1", ValidateOptions{BackendNS: testBackendNS})
	if err != nil {
		t.Fatalf("ValidateDeployment returned error: %v", err)
	}
	got := checkByName(t, out.Checks, "pod-readiness")
	if got.Status != CheckFailed {
		t.Errorf("pod-readiness = %s, want FAIL (%s)", got.Status, got.Message)
	}
	if !strings.Contains(got.Message, "setup") || !strings.Contains(got.Message, "exit code 1") {
		t.Errorf("pod-readiness message = %q, want it to name the init container and exit code", got.Message)
	}
}

// TestValidateDeploymentPodReadinessFailsOnCrashLoop covers the case where
// restartPolicy: Always has already cycled the container back to Waiting by
// the time the check runs, so its *current* state isn't Terminated -- the
// crash is only visible via RestartCount + LastTerminationState.
func TestValidateDeploymentPodReadinessFailsOnCrashLoop(t *testing.T) {
	v := newFakeValidator(nil,
		[]runtime.Object{
			validatorBackend(testSystemNS, agentStatusHealthy, 8, 5),
			icmsWithInstances(testRequestsNS, "r1", "fn-1", "v1", statusInProgress, map[string]string{"inst-a": "starting"}),
		},
		[]runtime.Object{fakeCrashLoopingPod(testRequestsNS, "inst-a", "inference", 5, 127, "Error")},
	)

	out, err := v.ValidateDeployment(context.Background(), "fn-1", "v1", ValidateOptions{BackendNS: testBackendNS})
	if err != nil {
		t.Fatalf("ValidateDeployment returned error: %v", err)
	}
	got := checkByName(t, out.Checks, "pod-readiness")
	if got.Status != CheckFailed {
		t.Errorf("pod-readiness = %s, want FAIL (%s)", got.Status, got.Message)
	}
	if !strings.Contains(got.Message, "restarted 5 times") || !strings.Contains(got.Message, "exit code 127") {
		t.Errorf("pod-readiness message = %q, want it to mention the restart count and exit code", got.Message)
	}
}

// TestValidateDeploymentPodReadinessWarnsAfterCleanExit covers a streaming app
// that exits with code 0 when its session ends: the kubelet restarts it in
// place, so a restart count past the threshold is not a crash loop.
func TestValidateDeploymentPodReadinessWarnsAfterCleanExit(t *testing.T) {
	now := time.Now()
	pod := fakeCrashLoopingPod(testRequestsNS, "inst-a", "inference", 3, 0, "Completed")
	pod.Status.Conditions[0].LastTransitionTime = metav1.NewTime(now.Add(-time.Minute))
	cs := &pod.Status.ContainerStatuses[0]
	cs.State = corev1.ContainerState{Running: &corev1.ContainerStateRunning{StartedAt: metav1.NewTime(now.Add(-50 * time.Second))}}
	cs.LastTerminationState.Terminated.StartedAt = metav1.NewTime(now.Add(-17 * time.Hour))

	v := newFakeValidator(nil,
		[]runtime.Object{
			validatorBackend(testSystemNS, agentStatusHealthy, 8, 5),
			icmsWithInstances(testRequestsNS, "r1", "fn-1", "v1", statusInProgress, map[string]string{"inst-a": "starting"}),
		},
		[]runtime.Object{pod},
	)

	out, err := v.ValidateDeployment(context.Background(), "fn-1", "v1", ValidateOptions{BackendNS: testBackendNS})
	if err != nil {
		t.Fatalf("ValidateDeployment returned error: %v", err)
	}
	got := checkByName(t, out.Checks, "pod-readiness")
	if got.Status != CheckWarning {
		t.Errorf("pod-readiness = %s, want WARN (%s)", got.Status, got.Message)
	}
}

func TestValidateDeploymentPodReadinessFailsWhenPodMissing(t *testing.T) {
	v := newFakeValidator(nil,
		[]runtime.Object{
			validatorBackend(testSystemNS, agentStatusHealthy, 8, 5),
			icmsWithInstances(testRequestsNS, "r1", "fn-1", "v1", statusInProgress, map[string]string{"inst-a": "starting"}),
		},
		nil,
	)

	out, err := v.ValidateDeployment(context.Background(), "fn-1", "v1", ValidateOptions{BackendNS: testBackendNS})
	if err != nil {
		t.Fatalf("ValidateDeployment returned error: %v", err)
	}
	if got := checkByName(t, out.Checks, "pod-readiness"); got.Status != CheckFailed {
		t.Errorf("pod-readiness = %s, want FAIL (%s)", got.Status, got.Message)
	}
}

// TestValidateDeploymentPodReadinessWarnsOnOrdinaryStartup confirms a Pod
// that's merely Pending/ContainerCreating (Ready=False, no failure signal)
// warns instead of failing, so validate-deployment doesn't race a normal
// deploy's startup window.
func TestValidateDeploymentPodReadinessWarnsOnOrdinaryStartup(t *testing.T) {
	v := newFakeValidator(nil,
		[]runtime.Object{
			validatorBackend(testSystemNS, agentStatusHealthy, 8, 5),
			icmsWithInstances(testRequestsNS, "r1", "fn-1", "v1", statusInProgress, map[string]string{"inst-a": "starting"}),
		},
		[]runtime.Object{fakePod(testRequestsNS, "inst-a", corev1.ConditionFalse)},
	)

	out, err := v.ValidateDeployment(context.Background(), "fn-1", "v1", ValidateOptions{BackendNS: testBackendNS})
	if err != nil {
		t.Fatalf("ValidateDeployment returned error: %v", err)
	}
	got := checkByName(t, out.Checks, "pod-readiness")
	if got.Status != CheckWarning {
		t.Errorf("pod-readiness = %s, want WARN (%s)", got.Status, got.Message)
	}
	if out.HasFailure() {
		t.Errorf("DeploymentValidation.HasFailure() = true, want false for a warning-only result")
	}
}

// icmsWithMiniServiceInstance builds an ICMSRequest with one MiniService-typed
// instance, plus the MiniService CR it resolves to.
func icmsWithMiniServiceInstance(ns, name, fid, vid, requestStatus, instanceID, crStatus, msNamespace string) (*unstructured.Unstructured, *unstructured.Unstructured) {
	req := icmsWithInstances(ns, name, fid, vid, requestStatus, nil)
	unstructured.SetNestedMap(req.Object, map[string]interface{}{
		instanceID: map[string]interface{}{"id": instanceID, "type": "MiniService", "status": crStatus},
	}, "status", "instances")

	ms := &unstructured.Unstructured{Object: map[string]interface{}{
		"apiVersion": "nvca.nvcf.nvidia.io/v1alpha1",
		"kind":       "MiniService",
		"metadata":   map[string]interface{}{"name": instanceID},
		"spec":       map[string]interface{}{"namespace": msNamespace},
	}}
	return req, ms
}

// TestValidateDeploymentPodReadinessPassesForHealthyMiniServiceInstance
// confirms a MiniService (Helm)-backed instance is checked the same way as a
// plain container function's Pod: resolved to its "utils" Pod via the
// MiniService CR's spec.namespace, not just trusted from the CR status string.
func TestValidateDeploymentPodReadinessPassesForHealthyMiniServiceInstance(t *testing.T) {
	req, ms := icmsWithMiniServiceInstance(testRequestsNS, "r1", "fn-1", "v1", statusCompleted, "inst-a", "Active", "ms-inst-a-ns")

	v := newFakeValidator(nil,
		[]runtime.Object{validatorBackend(testSystemNS, agentStatusHealthy, 8, 5), req, ms},
		[]runtime.Object{fakePod("ms-inst-a-ns", utilsPodName, corev1.ConditionTrue)},
	)

	out, err := v.ValidateDeployment(context.Background(), "fn-1", "v1", ValidateOptions{BackendNS: testBackendNS})
	if err != nil {
		t.Fatalf("ValidateDeployment returned error: %v", err)
	}
	if got := checkByName(t, out.Checks, "pod-readiness"); got.Status != CheckPassed {
		t.Errorf("pod-readiness = %s, want PASS (%s)", got.Status, got.Message)
	}
}

// TestValidateDeploymentPodReadinessFailsForCrashedMiniServiceUtilsPod is the
// MiniService analogue of the crashed-container regression test: the CR
// status looks clean, but the release's utils Pod has actually crashed.
func TestValidateDeploymentPodReadinessFailsForCrashedMiniServiceUtilsPod(t *testing.T) {
	req, ms := icmsWithMiniServiceInstance(testRequestsNS, "r1", "fn-1", "v1", statusInProgress, "inst-a", "Active", "ms-inst-a-ns")

	v := newFakeValidator(nil,
		[]runtime.Object{validatorBackend(testSystemNS, agentStatusHealthy, 8, 5), req, ms},
		[]runtime.Object{fakeTerminatedPod("ms-inst-a-ns", utilsPodName, "utils", 1, "Error")},
	)

	out, err := v.ValidateDeployment(context.Background(), "fn-1", "v1", ValidateOptions{BackendNS: testBackendNS})
	if err != nil {
		t.Fatalf("ValidateDeployment returned error: %v", err)
	}
	if got := checkByName(t, out.Checks, "pod-readiness"); got.Status != CheckFailed {
		t.Errorf("pod-readiness = %s, want FAIL (%s)", got.Status, got.Message)
	}
}

// TestValidateDeploymentPodReadinessWarnsOnOrdinaryMiniServiceStartup is the
// MiniService analogue of TestValidateDeploymentPodReadinessWarnsOnOrdinaryStartup:
// the severity classification is shared code, applied uniformly regardless
// of which Pod (worker vs utils) it resolves to.
func TestValidateDeploymentPodReadinessWarnsOnOrdinaryMiniServiceStartup(t *testing.T) {
	req, ms := icmsWithMiniServiceInstance(testRequestsNS, "r1", "fn-1", "v1", statusInProgress, "inst-a", "Active", "ms-inst-a-ns")

	v := newFakeValidator(nil,
		[]runtime.Object{validatorBackend(testSystemNS, agentStatusHealthy, 8, 5), req, ms},
		[]runtime.Object{fakePod("ms-inst-a-ns", utilsPodName, corev1.ConditionFalse)},
	)

	out, err := v.ValidateDeployment(context.Background(), "fn-1", "v1", ValidateOptions{BackendNS: testBackendNS})
	if err != nil {
		t.Fatalf("ValidateDeployment returned error: %v", err)
	}
	got := checkByName(t, out.Checks, "pod-readiness")
	if got.Status != CheckWarning {
		t.Errorf("pod-readiness = %s, want WARN (%s)", got.Status, got.Message)
	}
	if out.HasFailure() {
		t.Errorf("DeploymentValidation.HasFailure() = true, want false for a warning-only result")
	}
}

// TestValidateDeploymentPodReadinessFallsBackForUnrecognizedInstanceType
// covers a genuinely unrecognized instance type, where the check can't know
// which resource kind backs it and falls back to the CR-reported status
// rather than guessing or silently skipping.
func TestValidateDeploymentPodReadinessFallsBackForUnrecognizedInstanceType(t *testing.T) {
	req := icmsWithInstances(testRequestsNS, "r1", "fn-1", "v1", statusCompleted, nil)
	unstructured.SetNestedMap(req.Object, map[string]interface{}{
		"inst-a": map[string]interface{}{"id": "inst-a", "type": "SomeFutureInstanceType", "status": "Active"},
	}, "status", "instances")

	v := newFakeValidator(nil,
		[]runtime.Object{validatorBackend(testSystemNS, agentStatusHealthy, 8, 5), req},
		nil,
	)

	out, err := v.ValidateDeployment(context.Background(), "fn-1", "v1", ValidateOptions{BackendNS: testBackendNS})
	if err != nil {
		t.Fatalf("ValidateDeployment returned error: %v", err)
	}
	if got := checkByName(t, out.Checks, "pod-readiness"); got.Status != CheckPassed {
		t.Errorf("pod-readiness = %s, want PASS (%s)", got.Status, got.Message)
	}
}

// TestValidateDeploymentSkipsInstancesReportedTerminated covers an instance
// NVCA has reported terminated, which stays listed while the rest of its
// request runs and whose Pod is expected to be gone. pod-readiness checks only
// the other instances, and warns when its Pod is still there and not being
// deleted. queue-health does not take it for a drain unless a termination
// request lists the other instances too.
func TestValidateDeploymentSkipsInstancesReportedTerminated(t *testing.T) {
	deleting := fakePod(testRequestsNS, "inst-a", corev1.ConditionFalse)
	deleting.DeletionTimestamp = &metav1.Time{Time: time.Now()}
	tests := []struct {
		name          string
		instances     map[string]interface{}
		terminating   []string
		pods          []runtime.Object
		wantReadiness CheckStatus
		wantMessage   string
		wantQueue     CheckStatus
	}{
		{
			name: "reported terminated beside running instances",
			instances: map[string]interface{}{
				"inst-a": podInstanceRecord("terminated", "terminated"),
				"inst-b": podInstanceRecord("running", "running"),
				"inst-c": podInstanceRecord("running", "running"),
			},
			pods: []runtime.Object{
				fakePod(testRequestsNS, "inst-b", corev1.ConditionTrue),
				fakePod(testRequestsNS, "inst-c", corev1.ConditionTrue),
			},
			wantReadiness: CheckPassed,
			wantMessage:   "2 instances healthy",
			wantQueue:     CheckPassed,
		},
		{
			// NVCA reports an instance terminated even when deleting its Pod failed.
			name: "reported terminated while its pod is still there",
			instances: map[string]interface{}{
				"inst-a": podInstanceRecord("terminated", "terminated"),
				"inst-b": podInstanceRecord("running", "running"),
			},
			pods: []runtime.Object{
				fakePod(testRequestsNS, "inst-a", corev1.ConditionFalse),
				fakePod(testRequestsNS, "inst-b", corev1.ConditionTrue),
			},
			wantReadiness: CheckWarning,
			wantMessage:   "instance inst-a was reported terminated but its pod still exists",
			wantQueue:     CheckPassed,
		},
		{
			name: "reported terminated while its pod is being deleted",
			instances: map[string]interface{}{
				"inst-a": podInstanceRecord("terminated", "terminated"),
				"inst-b": podInstanceRecord("running", "running"),
			},
			pods:          []runtime.Object{deleting, fakePod(testRequestsNS, "inst-b", corev1.ConditionTrue)},
			wantReadiness: CheckPassed,
			wantMessage:   "1 instance healthy",
			wantQueue:     CheckPassed,
		},
		{
			// nvcf-cli kill sets only lastReportedStatus.
			name: "killed by nvcf-cli beside a running instance",
			instances: map[string]interface{}{
				"inst-a": podInstanceRecord("running", "terminated"),
				"inst-b": podInstanceRecord("running", "running"),
			},
			pods:          []runtime.Object{fakePod(testRequestsNS, "inst-b", corev1.ConditionTrue)},
			wantReadiness: CheckPassed,
			wantMessage:   "1 instance healthy",
			wantQueue:     CheckPassed,
		},
		{
			// A termination request removes every instance, and one is reported.
			name: "scale to zero before the last instance is reported",
			instances: map[string]interface{}{
				"inst-a": podInstanceRecord("terminated", "terminated"),
				"inst-b": podInstanceRecord("running", "running"),
			},
			terminating:   []string{"inst-a", "inst-b"},
			pods:          []runtime.Object{fakePod(testRequestsNS, "inst-b", corev1.ConditionTrue)},
			wantReadiness: CheckPassed,
			wantMessage:   "1 instance healthy",
			wantQueue:     CheckWarning,
		},
		{
			name: "every instance reported terminated",
			instances: map[string]interface{}{
				"inst-a": podInstanceRecord("terminated", "terminated"),
				"inst-b": podInstanceRecord("terminated", "terminated"),
			},
			wantReadiness: CheckFailed,
			wantMessage:   "no instances running for this function version",
			wantQueue:     CheckWarning,
		},
		{
			name: "every instance reported terminated while a pod is still there",
			instances: map[string]interface{}{
				"inst-a": podInstanceRecord("terminated", "terminated"),
				"inst-b": podInstanceRecord("terminated", "terminated"),
			},
			pods:          []runtime.Object{fakePod(testRequestsNS, "inst-a", corev1.ConditionFalse)},
			wantReadiness: CheckFailed,
			wantMessage: "no instances running for this function version; " +
				"instance inst-a was reported terminated but its pod still exists",
			wantQueue: CheckWarning,
		},
		{
			name: "every instance reported terminated while its pod is being deleted",
			instances: map[string]interface{}{
				"inst-a": podInstanceRecord("terminated", "terminated"),
				"inst-b": podInstanceRecord("terminated", "terminated"),
			},
			pods:          []runtime.Object{deleting},
			wantReadiness: CheckFailed,
			wantMessage:   "no instances running for this function version",
			wantQueue:     CheckWarning,
		},
		{
			name: "reported terminated while its pod is still there, beside a pod not ready yet",
			instances: map[string]interface{}{
				"inst-a": podInstanceRecord("terminated", "terminated"),
				"inst-b": podInstanceRecord("running", "running"),
			},
			pods: []runtime.Object{
				fakePod(testRequestsNS, "inst-a", corev1.ConditionTrue),
				fakePod(testRequestsNS, "inst-b", corev1.ConditionFalse),
			},
			wantReadiness: CheckWarning,
			wantMessage: "instance inst-b not yet ready: pod condition Ready=False; " +
				"instance inst-a was reported terminated but its pod still exists",
			wantQueue: CheckPassed,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req := icmsWithInstances(testRequestsNS, "r1", "fn-1", "v1", statusCompletionAcknowledged, nil)
			if err := unstructured.SetNestedMap(req.Object, tt.instances, "status", "instances"); err != nil {
				t.Fatalf("set status.instances: %v", err)
			}
			objs := []runtime.Object{validatorBackend(testSystemNS, agentStatusHealthy, 8, 5), req}
			if tt.terminating != nil {
				objs = append(objs, icmsTerminationRequest(testRequestsNS, "r2", statusCompleted, tt.terminating...))
			}
			v := newFakeValidator(nil, objs, tt.pods)

			out, err := v.ValidateDeployment(context.Background(), "fn-1", "v1", ValidateOptions{BackendNS: testBackendNS})
			if err != nil {
				t.Fatalf("ValidateDeployment returned error: %v", err)
			}
			if got := checkByName(t, out.Checks, "pod-readiness"); got.Status != tt.wantReadiness || got.Message != tt.wantMessage {
				t.Errorf("pod-readiness = %s (%s), want %s (%s)", got.Status, got.Message, tt.wantReadiness, tt.wantMessage)
			}
			if got := checkByName(t, out.Checks, "queue-health"); got.Status != tt.wantQueue {
				t.Errorf("queue-health = %s (%s), want %s", got.Status, got.Message, tt.wantQueue)
			}
		})
	}
}

func TestValidateDeploymentQueueHealthWarnsOnDeploying(t *testing.T) {
	v := newFakeValidator(nil,
		[]runtime.Object{
			validatorBackend(testSystemNS, agentStatusHealthy, 8, 5),
			icmsWithInstances(testRequestsNS, "r1", "fn-1", "v1", statusInProgress, map[string]string{"inst-a": "Running"}),
		},
		[]runtime.Object{fakePod(testRequestsNS, "inst-a", corev1.ConditionTrue)},
	)

	out, err := v.ValidateDeployment(context.Background(), "fn-1", "", ValidateOptions{BackendNS: testBackendNS})
	if err != nil {
		t.Fatalf("ValidateDeployment returned error: %v", err)
	}
	if got := checkByName(t, out.Checks, "queue-health"); got.Status != CheckWarning {
		t.Errorf("queue-health = %s, want WARN (%s)", got.Status, got.Message)
	}
	if got := checkByName(t, out.Checks, "pod-readiness"); got.Status != CheckPassed {
		t.Errorf("pod-readiness = %s, want PASS (%s)", got.Status, got.Message)
	}
	if got := checkByName(t, out.Checks, "gpu-utilization"); got.Status != CheckPassed {
		t.Errorf("gpu-utilization = %s, want PASS (%s)", got.Status, got.Message)
	}
}

func TestValidateDeploymentNotFound(t *testing.T) {
	v := newFakeValidator(nil,
		[]runtime.Object{validatorBackend(testSystemNS, agentStatusHealthy, 8, 5)},
		nil,
	)
	if _, err := v.ValidateDeployment(context.Background(), "missing", "", ValidateOptions{BackendNS: testBackendNS}); err == nil {
		t.Fatal("expected error for a function with no scheduled request")
	}
}

func TestCheckPodReadinessMiniServiceResolutionFailures(t *testing.T) {
	ctx := context.Background()
	instance := []Instance{{ID: "inst-a", Type: "MiniService"}}

	tests := []struct {
		name           string
		dynamicObjects []runtime.Object
		k8sObjects     []runtime.Object
		wantMessage    string
	}{
		{
			name:        "MiniService lookup failure",
			wantMessage: "pod not found",
		},
		{
			name:        "namespace has wrong type",
			wantMessage: "spec.namespace",
		},
		{
			name: "namespace missing",
			dynamicObjects: []runtime.Object{&unstructured.Unstructured{Object: map[string]interface{}{
				"apiVersion": miniServiceGVR.GroupVersion().String(),
				"kind":       "MiniService",
				"metadata":   map[string]interface{}{"name": "inst-a"},
				"spec":       map[string]interface{}{},
			}}},
			wantMessage: "has no spec.namespace",
		},
		{
			name: "utils Pod missing",
			dynamicObjects: []runtime.Object{&unstructured.Unstructured{Object: map[string]interface{}{
				"apiVersion": miniServiceGVR.GroupVersion().String(),
				"kind":       "MiniService",
				"metadata":   map[string]interface{}{"name": "inst-a"},
				"spec":       map[string]interface{}{"namespace": "ms-inst-a-ns"},
			}}},
			wantMessage: "pod not found",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			v := newFakeValidator(nil, tt.dynamicObjects, tt.k8sObjects)
			if tt.name == "namespace has wrong type" {
				namespaceValue := interface{}(42)
				v.dc.(*dynamicfake.FakeDynamicClient).PrependReactor("get", "miniservices", func(k8stesting.Action) (bool, runtime.Object, error) {
					return true, &unstructured.Unstructured{Object: map[string]interface{}{
						"apiVersion": "nvca.nvidia.io/v1alpha1",
						"kind":       "MiniService",
						"metadata":   map[string]interface{}{"name": "inst-a"},
						"spec":       map[string]interface{}{"namespace": namespaceValue},
					}}, nil
				})
			}
			got := checkPodReadiness(ctx, v.cs, v.dc, testRequestsNS, instance)
			if got.Status != CheckFailed {
				t.Fatalf("status = %s, want %s (message: %s)", got.Status, CheckFailed, got.Message)
			}
			if !strings.Contains(got.Message, tt.wantMessage) {
				t.Errorf("message = %q, want it to contain %q", got.Message, tt.wantMessage)
			}
		})
	}
}

type validatorRoundTripFunc func(*http.Request) (*http.Response, error)

func (f validatorRoundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestK8sValidatorAdditionalBranches(t *testing.T) {
	ctx := context.Background()
	backend := validatorBackend(testSystemNS, "Degraded", 0, 0)
	cc := &clusterContext{backend: backend.Object, systemNS: testSystemNS}

	t.Run("constructor and unknown check", func(t *testing.T) {
		v := newFakeValidator(nil, nil, nil)
		got := NewK8sValidator(v.cs, v.dc, nil)
		if _, ok := got.(*k8sValidator); !ok {
			t.Fatalf("NewK8sValidator returned %T", got)
		}
		if res := v.runClusterCheck(ctx, "future-check", cc, ValidateOptions{}); res.Status != CheckSkipped || res.Message != "unknown check" {
			t.Errorf("unknown check = %+v", res)
		}
	})

	t.Run("NVCA API failures", func(t *testing.T) {
		tests := []struct {
			name    string
			objects []runtime.Object
			reactor string
			want    string
		}{
			{"deployment read failure", nil, "deployments", "failed to read NVCA deployment"},
			{"HTTP non-2xx", []runtime.Object{validatorNVCADeploy(testSystemNS, 1, 1)}, "", "returned 503"},
		}
		for _, tt := range tests {
			t.Run(tt.name, func(t *testing.T) {
				v := newFakeValidator(nil, nil, tt.objects)
				if tt.reactor != "" {
					v.cs.(*k8sfake.Clientset).PrependReactor("get", tt.reactor, func(k8stesting.Action) (bool, runtime.Object, error) { return true, nil, errors.New("read denied") })
				}
				probeURL := "http://probe.invalid"
				if tt.name == "HTTP non-2xx" {
					s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
						if r.URL.Path != "/version" {
							t.Errorf("path = %s", r.URL.Path)
						}
						w.WriteHeader(503)
					}))
					defer s.Close()
					v.httpCli = s.Client()
					probeURL = s.URL
				}
				got := v.checkNVCAReachable(ctx, cc, ValidateOptions{NVCAURL: probeURL})
				if got.Status != CheckFailed || !strings.Contains(got.Message, tt.want) {
					t.Errorf("check = %+v, want failed containing %q", got, tt.want)
				}
			})
		}
	})

	t.Run("GPU list failure and zero capacity", func(t *testing.T) {
		v := newFakeValidator(nil, nil, nil)
		v.cs.(*k8sfake.Clientset).PrependReactor("list", "nodes", func(k8stesting.Action) (bool, runtime.Object, error) { return true, nil, errors.New("forbidden") })
		if got := v.checkGPUCapacity(ctx, cc); got.Status != CheckFailed || !strings.Contains(got.Message, "failed to list nodes") {
			t.Errorf("list error = %+v", got)
		}
		v = newFakeValidator(nil, nil, nil)
		if got := v.checkGPUCapacity(ctx, cc); got.Status != CheckSkipped {
			t.Errorf("empty capacity = %+v", got)
		}
	})

	t.Run("NATS probes and CR warning", func(t *testing.T) {
		for _, tt := range []struct {
			name    string
			status  int
			fail    bool
			want    CheckStatus
			message string
		}{{"success", 204, false, CheckPassed, "/livez OK"}, {"non-2xx", 502, false, CheckFailed, "returned 502"}, {"transport", 0, true, CheckFailed, "GET /livez failed"}} {
			t.Run(tt.name, func(t *testing.T) {
				cli := &http.Client{Transport: validatorRoundTripFunc(func(r *http.Request) (*http.Response, error) {
					if r.URL.Path != "/livez" {
						t.Errorf("path = %s", r.URL.Path)
					}
					if tt.fail {
						return nil, errors.New("offline")
					}
					return &http.Response{StatusCode: tt.status, Body: http.NoBody, Header: make(http.Header)}, nil
				})}
				v := newFakeValidator(cli, nil, nil)
				got := v.checkNATSHealth(ctx, cc, ValidateOptions{NVCAURL: "http://probe"})
				if got.Status != tt.want || !strings.Contains(got.Message, tt.message) {
					t.Errorf("check = %+v", got)
				}
			})
		}
		if got := newFakeValidator(nil, nil, nil).checkNATSHealth(ctx, cc, ValidateOptions{}); got.Status != CheckWarning {
			t.Errorf("CR-derived result = %+v", got)
		}
	})

	t.Run("secret list failures and empty results", func(t *testing.T) {
		for _, check := range []struct {
			name  string
			run   func(*k8sValidator) CheckResult
			empty CheckStatus
		}{
			{CheckPullSecret, func(v *k8sValidator) CheckResult { return v.checkPullSecret(ctx, cc) }, CheckWarning},
			{CheckTLSCert, func(v *k8sValidator) CheckResult { return v.checkTLSCert(ctx, cc) }, CheckSkipped},
		} {
			v := newFakeValidator(nil, nil, nil)
			v.cs.(*k8sfake.Clientset).PrependReactor("list", "secrets", func(k8stesting.Action) (bool, runtime.Object, error) { return true, nil, errors.New("denied") })
			if got := check.run(v); got.Status != CheckFailed || !strings.Contains(got.Message, "failed to list secrets") {
				t.Errorf("%s list failure = %+v", check.name, got)
			}
			if got := check.run(newFakeValidator(nil, nil, nil)); got.Status != check.empty {
				t.Errorf("%s empty = %+v", check.name, got)
			}
		}
		v := newFakeValidator(nil, nil, []runtime.Object{&corev1.Secret{ObjectMeta: metav1.ObjectMeta{Namespace: testSystemNS, Name: "invalid"}, Type: corev1.SecretTypeTLS, Data: map[string][]byte{corev1.TLSCertKey: []byte("bad")}}})
		if got := v.checkTLSCert(ctx, cc); got.Status != CheckFailed || !strings.Contains(got.Message, "invalid") {
			t.Errorf("invalid TLS = %+v", got)
		}
	})

	t.Run("HTTP probe errors", func(t *testing.T) {
		v := newFakeValidator(&http.Client{}, nil, nil)
		if _, err := v.httpProbe(ctx, "://bad", "/livez"); err == nil {
			t.Fatal("expected invalid URL error")
		}
		v.httpCli = &http.Client{Transport: validatorRoundTripFunc(func(*http.Request) (*http.Response, error) { return nil, errors.New("offline") })}
		if _, err := v.httpProbe(ctx, "http://probe", "/livez"); err == nil {
			t.Fatal("expected transport error")
		}
	})
}

func TestK8sValidatorDeploymentAndValueHelperBranches(t *testing.T) {
	ctx := context.Background()
	backend := validatorBackend(testSystemNS, agentStatusHealthy, 8, 1)
	other := icmsWithInstances(testRequestsNS, "a", "fn", "old", statusCompleted, map[string]string{"x": "Running"})
	match := icmsWithInstances(testRequestsNS, "b", "fn", "new", statusCompleted, map[string]string{"y": "Running"})
	for _, tt := range []struct {
		name, version string
		objs          []runtime.Object
		want          string
	}{
		{"skip earlier nonmatch", "new", []runtime.Object{backend, other, match}, ""},
		{"version mismatch", "missing", []runtime.Object{backend, match}, "version missing"},
		{"no version", "", []runtime.Object{backend}, "function fn"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			v := newFakeValidator(nil, tt.objs, nil)
			_, err := v.ValidateDeployment(ctx, "fn", tt.version, ValidateOptions{BackendNS: testBackendNS})
			if tt.want == "" {
				if err != nil {
					t.Fatal(err)
				}
			} else if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("error = %v, want %q", err, tt.want)
			}
		})
	}

	unknown := icmsWithInstances(testRequestsNS, "r", "fn", "v", statusCompleted, nil)
	unstructured.SetNestedMap(unknown.Object, map[string]interface{}{"i": map[string]interface{}{"id": "i", "type": "Future", "status": "Unknown"}}, "status", "instances")
	got := checkPodReadiness(ctx, newFakeValidator(nil, nil, nil).cs, nil, testRequestsNS, extractInstances(unknown.Object))
	if got.Status != CheckFailed || !strings.Contains(got.Message, "unhealthy") {
		t.Errorf("unknown unhealthy type = %+v", got)
	}
	got = checkPodReadiness(ctx, newFakeValidator(nil, nil, []runtime.Object{&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: "i", Namespace: testRequestsNS}}}).cs, nil, testRequestsNS, []Instance{{ID: "i"}})
	if got.Status != CheckWarning || !strings.Contains(got.Message, "Ready=") {
		t.Errorf("no Ready condition = %+v", got)
	}
	failed := icmsWithInstances(testRequestsNS, "r", "fn", "v", statusFailed, nil)
	if got = checkQueueHealth(failed.Object, nil, nil); got.Status != CheckFailed {
		t.Errorf("failed queue phase = %+v", got)
	}

	for _, data := range [][]byte{nil, []byte("{"), []byte(`{"auths":{}}`)} {
		if err := validateDockerConfigJSON(data); err == nil {
			t.Errorf("validateDockerConfigJSON(%q) succeeded", data)
		}
	}
	for _, data := range [][]byte{nil, []byte("not pem"), pem.EncodeToMemory(&pem.Block{Type: "PUBLIC KEY", Bytes: []byte("ignored")}), pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: []byte("invalid")})} {
		if _, err := parseLeafCertificate(data); err == nil {
			t.Errorf("parseLeafCertificate(%q) succeeded", data)
		}
	}
	for _, status := range []string{"ERROR", "failed", "terminating", "unknown"} {
		if !instanceUnhealthy(Instance{Status: status}) {
			t.Errorf("instance status %q not unhealthy", status)
		}
	}
	if pluralize(1, "instance") != "1 instance" || pluralize(2, "instance") != "2 instances" || orUnknown("") != "unknown" {
		t.Fatal("pluralize/orUnknown returned unexpected values")
	}
}

func TestInspectorStringMapPreservesMixedMetadataValues(t *testing.T) {
	values := stringMap(map[string]interface{}{"metadata": map[string]interface{}{"labels": map[string]interface{}{"string": "fixture", "number": int64(3), "boolean": true}}}, "metadata", "labels")
	if values["string"] != "fixture" || values["number"] != "3" || values["boolean"] != "true" {
		t.Fatalf("unexpected metadata labels: %+v", values)
	}
	if stringMap(nil, "absent") != nil {
		t.Error("missing map must remain absent")
	}
}

func TestGPUUtilizationWarningThreshold(t *testing.T) {
	for _, row := range []struct {
		name                string
		capacity, allocated int64
		explicitZero        bool
		wantUsageEntries    int
		want                CheckStatus
	}{
		{name: "missing usage", want: CheckSkipped},
		{name: "zero capacity", explicitZero: true, wantUsageEntries: 1, want: CheckSkipped},
		{name: "at warning threshold", capacity: 100, allocated: 90, wantUsageEntries: 1, want: CheckPassed},
		{name: "above warning threshold", capacity: 100, allocated: 91, wantUsageEntries: 1, want: CheckWarning},
	} {
		t.Run(row.name, func(t *testing.T) {
			backend := validatorBackend("fixture", "Ready", row.capacity, row.allocated)
			if row.explicitZero {
				backend.Object["status"].(map[string]interface{})["gpuUsage"] = map[string]interface{}{
					"A100": map[string]interface{}{"capacity": int64(0), "allocated": int64(0)},
				}
			}
			if entries := extractGPUUsage(backend.Object); len(entries) != row.wantUsageEntries {
				t.Fatalf("GPU usage entries = %v, want %d", entries, row.wantUsageEntries)
			}
			result := checkGPUUtilization(backend.Object)
			if result.Status != row.want {
				t.Errorf("capacity=%d allocated=%d status=%s want=%s", row.capacity, row.allocated, result.Status, row.want)
			}
		})
	}
}

func TestDeploymentValidationIgnoresUnrelatedFunctionRequests(t *testing.T) {
	validator := newFakeValidator(nil, []runtime.Object{validatorBackend(testSystemNS, agentStatusHealthy, 8, 5), icmsWithInstances(testRequestsNS, "unrelated", "other-function", "v1", statusCompleted, nil)}, nil)
	result, err := validator.ValidateDeployment(context.Background(), "requested-function", "v1", ValidateOptions{BackendNS: testBackendNS})
	if err == nil || !strings.Contains(err.Error(), "no scheduled function found for function requested-function version v1") {
		t.Fatalf("error=%v, want missing requested deployment", err)
	}
	if result != nil {
		t.Fatal("unrelated deployment must not satisfy the requested function")
	}
}
