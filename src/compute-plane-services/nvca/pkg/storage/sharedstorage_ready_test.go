/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

package storage

import (
	"strings"
	"testing"
	"time"

	nvcaconfig "github.com/dsx-ai-factory/nvcf/src/libraries/go/lib/pkg/types/nvca/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/tools/record"
	clientfake "sigs.k8s.io/controller-runtime/pkg/client/fake"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	nvcak8sutil "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/internal/util/k8sutil"
	nvcav1new "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/apis/nvca/v1"
	nvcav2beta1 "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/apis/nvca/v2beta1"
	featureflagmock "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/featureflag/mock"
)

var (
	smbReadyPodStatus = corev1.PodStatus{
		Phase:      corev1.PodRunning,
		PodIP:      "10.0.0.1",
		Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionTrue}},
	}
	// smbRestartingPodStatus is the SMB server pod right after its container restarted.
	smbRestartingPodStatus = corev1.PodStatus{
		Phase:      corev1.PodRunning,
		PodIP:      "10.0.0.1",
		Conditions: []corev1.PodCondition{{Type: corev1.PodReady, Status: corev1.ConditionFalse}},
		ContainerStatuses: []corev1.ContainerStatus{{
			Name:         SMBServerContainerName,
			RestartCount: 1,
			LastTerminationState: corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{
				ExitCode: 137, Reason: "Error",
			}},
		}},
	}
)

func smbNotReadySince(d time.Duration) []metav1.Condition {
	return []metav1.Condition{{
		Type: ConditionTypeSMBServerReady, Status: metav1.ConditionFalse, Reason: ConditionReasonPodNotReady,
		LastTransitionTime: metav1.NewTime(smbPendingNow.Add(-d)),
	}}
}

func smbReadyConditions() []metav1.Condition {
	return []metav1.Condition{{
		Type: ConditionTypeSMBServerReady, Status: metav1.ConditionTrue, Reason: ConditionReasonPodReady,
		LastTransitionTime: metav1.NewTime(smbPendingNow.Add(-time.Hour)),
	}}
}

// smbReadyReconcile runs one Ready phase reconcile against the given SMB server pod, or none if pod is nil.
func smbReadyReconcile(t *testing.T, name string, pod *corev1.Pod, conds []metav1.Condition,
) (reconcile.Result, *nvcav1new.StorageRequest, *record.FakeRecorder, error) {
	t.Helper()
	sch := newTestScheme()
	ns := &corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: "smb-ready-" + name}}
	builder := clientfake.NewClientBuilder().
		WithScheme(sch).
		WithRESTMapper(newTestRESTMapper(sch)).
		WithObjects(ns).
		WithStatusSubresource(&nvcav1new.StorageRequest{})
	if pod != nil {
		pod.Name, pod.Namespace = SMBServerPodName, ns.Name
		builder = builder.WithObjects(pod)
	}
	st := &nvcav1new.StorageRequest{
		ObjectMeta: metav1.ObjectMeta{
			Name: "shared-storage", Namespace: ns.Name,
			Labels: map[string]string{"function-version-id": "test-function"},
		},
		Spec: nvcav1new.StorageRequestSpec{
			Type: nvcav1new.SharedStorageRequest,
			SharedStorage: &nvcav1new.SharedStorageSpec{
				SMBContainerImage: smbPendingBadImage,
				Size:              resource.MustParse("1Gi"),
			},
		},
		Status: nvcav1new.StorageRequestStatus{Phase: nvcav1new.StorageReady, Conditions: conds},
	}
	stCopy := st.DeepCopy()
	recorder := record.NewFakeRecorder(10)
	r := &Reconciler{
		Client:        builder.Build(),
		fff:           &featureflagmock.Fetcher{},
		eventRecorder: recorder,
		k8sTimeConfig: (&nvcak8sutil.TimeConfig{}).Complete(),
		nowFunc:       func() time.Time { return smbPendingNow },
	}
	res, err := r.doSharedStorageSMB(newTestContext(), st, stCopy)
	return res, stCopy, recorder, err
}

func drainEvents(rec *record.FakeRecorder) []string {
	var events []string
	for {
		select {
		case e := <-rec.Events:
			events = append(events, e)
		default:
			return events
		}
	}
}

// A container restart leaves the pod with its IP and share data, so the request stays ready and
// records why, instead of failing the instance.
func TestSMBServerNotReadyIsTolerated(t *testing.T) {
	res, st, rec, err := smbReadyReconcile(t, "restart", &corev1.Pod{Status: smbRestartingPodStatus}, smbReadyConditions())
	require.NoError(t, err)
	assert.Equal(t, smbServerNotReadyRequeueDelay, res.RequeueAfter)
	assert.Equal(t, nvcav1new.StorageReady, st.Status.Phase)

	cond := meta.FindStatusCondition(st.Status.Conditions, ConditionTypeSMBServerReady)
	require.NotNil(t, cond)
	assert.Equal(t, metav1.ConditionFalse, cond.Status)
	assert.Equal(t, ConditionReasonPodNotReady, cond.Reason)
	assert.Equal(t, smbPendingNow, cond.LastTransitionTime.Time.UTC(), "the not ready timer starts now")
	assert.Contains(t, cond.Message, "last exit code 137")

	events := drainEvents(rec)
	require.Len(t, events, 1)
	assert.True(t, strings.HasPrefix(events[0], "Warning SMBServerNotReady"), events[0])
}

func TestSMBServerNotReadyTimeout(t *testing.T) {
	tolerance := smbDefaultTimes.SMBServerNotReadyTolerance

	t.Run("within-tolerance-keeps-waiting", func(t *testing.T) {
		res, st, rec, err := smbReadyReconcile(t, "within", &corev1.Pod{Status: smbRestartingPodStatus}, smbNotReadySince(tolerance))
		require.NoError(t, err)
		assert.Equal(t, smbServerNotReadyRequeueDelay, res.RequeueAfter)
		assert.Equal(t, nvcav1new.StorageReady, st.Status.Phase)
		cond := meta.FindStatusCondition(st.Status.Conditions, ConditionTypeSMBServerReady)
		require.NotNil(t, cond)
		assert.Equal(t, smbPendingNow.Add(-tolerance), cond.LastTransitionTime.Time.UTC(), "the timer must not restart")
		assert.Contains(t, cond.Message, "last exit code 137", "a restart after the pod became not ready must be recorded")
		assert.Empty(t, drainEvents(rec), "the warning is recorded once, when the pod becomes not ready")
	})

	t.Run("past-tolerance-fails", func(t *testing.T) {
		_, st, _, err := smbReadyReconcile(t, "past", &corev1.Pod{Status: smbRestartingPodStatus}, smbNotReadySince(tolerance+time.Second))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "has not been ready for")
		assert.Contains(t, err.Error(), "last exit code 137")
		assert.Equal(t, nvcav1new.StorageFailed, st.Status.Phase)

		cond := meta.FindStatusCondition(st.Status.Conditions, ConditionTypeSMBServerReady)
		require.NotNil(t, cond)
		assert.Equal(t, err.Error(), cond.Message, "the reported failure must be the final cause, not the waiting message")
		assert.Equal(t, smbPendingNow.Add(-tolerance-time.Second), cond.LastTransitionTime.Time.UTC())
		v2 := &nvcav2beta1.StorageRequest{Status: nvcav2beta1.StorageRequestStatus{
			Phase: nvcav2beta1.StorageFailed, Conditions: st.Status.Conditions,
		}}
		assert.Equal(t, err.Error(), GetStorageRequestErrorLog(v2))
	})
}

func TestSMBServerRecovers(t *testing.T) {
	res, st, rec, err := smbReadyReconcile(t, "recovered", &corev1.Pod{Status: smbReadyPodStatus}, smbNotReadySince(time.Minute))
	require.NoError(t, err)
	assert.Equal(t, reconcile.Result{}, res)
	assert.Equal(t, nvcav1new.StorageReady, st.Status.Phase)

	cond := meta.FindStatusCondition(st.Status.Conditions, ConditionTypeSMBServerReady)
	require.NotNil(t, cond)
	assert.Equal(t, metav1.ConditionTrue, cond.Status)
	assert.Equal(t, ConditionReasonPodReady, cond.Reason)

	events := drainEvents(rec)
	require.Len(t, events, 1)
	assert.True(t, strings.HasPrefix(events[0], "Normal SMBServerRecovered"), events[0])
	assert.Contains(t, events[0], "after 1m0s")
}

func TestSMBServerReadyIsQuiet(t *testing.T) {
	_, st, rec, err := smbReadyReconcile(t, "ready", &corev1.Pod{Status: smbReadyPodStatus}, smbReadyConditions())
	require.NoError(t, err)
	assert.Equal(t, nvcav1new.StorageReady, st.Status.Phase)
	assert.True(t, meta.IsStatusConditionTrue(st.Status.Conditions, ConditionTypeSMBServerReady))
	assert.Empty(t, drainEvents(rec))
}

// A pod that is gone, being deleted, or stopped has lost its IP or share data, so the request fails at once.
func TestSMBServerGoneFailsAtOnce(t *testing.T) {
	now := metav1.NewTime(smbPendingNow)
	for _, tt := range []struct {
		name string
		pod  *corev1.Pod
	}{
		{name: "not-found"},
		{name: "deleting", pod: &corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{DeletionTimestamp: &now, Finalizers: []string{"test/keep"}},
			Status:     smbReadyPodStatus,
		}},
		{name: "failed", pod: &corev1.Pod{Status: corev1.PodStatus{Phase: corev1.PodFailed}}},
		{name: "succeeded", pod: &corev1.Pod{Status: corev1.PodStatus{Phase: corev1.PodSucceeded}}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, st, _, err := smbReadyReconcile(t, tt.name, tt.pod, smbReadyConditions())
			require.Error(t, err)
			assert.Equal(t, nvcav1new.StorageFailed, st.Status.Phase)
		})
	}
}

func TestSMBPodProbes(t *testing.T) {
	st := &nvcav1new.StorageRequest{
		ObjectMeta: metav1.ObjectMeta{
			Name: "shared-storage", Namespace: "smb-probes",
			Labels: map[string]string{"function-version-id": "test-function"},
		},
		Spec: nvcav1new.StorageRequestSpec{
			Type:          nvcav1new.SharedStorageRequest,
			SharedStorage: &nvcav1new.SharedStorageSpec{Size: resource.MustParse("1Gi")},
		},
	}
	pod, err := newSMBPod(st, nvcaconfig.Config{})
	require.NoError(t, err)
	c := pod.Spec.Containers[0]

	require.NotNil(t, c.ReadinessProbe)
	assert.Equal(t, int32(5), c.ReadinessProbe.TimeoutSeconds)
	assert.Equal(t, int32(10), c.ReadinessProbe.PeriodSeconds)
	assert.Equal(t, int32(3), c.ReadinessProbe.FailureThreshold)

	require.NotNil(t, c.LivenessProbe)
	assert.Equal(t, int32(5), c.LivenessProbe.TimeoutSeconds)
	assert.Equal(t, int32(10), c.LivenessProbe.PeriodSeconds)
	assert.Equal(t, int32(6), c.LivenessProbe.FailureThreshold)
}
