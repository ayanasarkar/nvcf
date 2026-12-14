/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package mscontroller

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/libraries/go/lib/pkg/icms-translate/translate/common"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	appsv1 "k8s.io/api/apps/v1"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime/schema"
	"k8s.io/apimachinery/pkg/runtime/serializer"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/internal/miniservice/chartcache"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/apis/nvca/v1alpha1"
	nvcatypes "github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/types"
)

const cleanupTestNamespace = "sr-cleanup-test"

var (
	cleanupTestUtilsPodKey = client.ObjectKey{Namespace: cleanupTestNamespace, Name: common.UtilsPodName}
	cleanupTestChartKey    = client.ObjectKey{Namespace: cleanupTestNamespace, Name: "inference"}
)

type cleanupTestOptions struct {
	funcs          interceptor.Funcs
	task           bool
	mutateUtilsPod func(*corev1.Pod)
}

// setupCleanupTest returns a Reconciler and a deleted MiniService whose
// namespace holds a utils pod and a chart Deployment.
func setupCleanupTest(t *testing.T, start time.Time, opts cleanupTestOptions) (*Reconciler, *v1alpha1.MiniService) {
	t.Helper()

	// The finalizer keeps the deleted pod, as the kubelet does while the worker drains.
	utilsPod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name: common.UtilsPodName, Namespace: cleanupTestNamespace,
			Finalizers: []string{"test.nvcf.nvidia.io/draining"},
		},
		Spec: corev1.PodSpec{TerminationGracePeriodSeconds: ptr.To[int64](120)},
	}
	if opts.mutateUtilsPod != nil {
		opts.mutateUtilsPod(utilsPod)
	}
	chart := &appsv1.Deployment{
		TypeMeta:   metav1.TypeMeta{APIVersion: "apps/v1", Kind: "Deployment"},
		ObjectMeta: metav1.ObjectMeta{Name: cleanupTestChartKey.Name, Namespace: cleanupTestNamespace},
	}
	c, _ := newFakeClientWithInterceptors(mgrScheme, opts.funcs, utilsPod, chart.DeepCopy(),
		&corev1.Namespace{ObjectMeta: metav1.ObjectMeta{Name: cleanupTestNamespace}})
	r := &Reconciler{
		Client:     c,
		Decoder:    serializer.NewCodecFactory(mgrScheme).UniversalDeserializer(),
		chartCache: chartcache.New(t.TempDir()),
		now:        func() time.Time { return start },
	}
	ms := &v1alpha1.MiniService{
		ObjectMeta: metav1.ObjectMeta{
			Name:              "ms-cleanup",
			Finalizers:        []string{finalizer},
			DeletionTimestamp: &metav1.Time{Time: start},
		},
		Spec: v1alpha1.MiniServiceSpec{Namespace: cleanupTestNamespace, ICMSRequestName: "icms-request"},
	}
	if opts.task {
		ms.Labels = map[string]string{nvcatypes.TaskIDKey: "task-id"}
	}
	ctx := newTestContext()
	require.NoError(t, r.chartCache.Start(ctx))
	rendered, err := json.Marshal([]any{chart})
	require.NoError(t, err)
	require.NoError(t, r.saveRenderedData(ctx, ms, rendered))
	return r, ms
}

func chartRemoved(t *testing.T, r *Reconciler) bool {
	t.Helper()

	err := r.Client.Get(newTestContext(), cleanupTestChartKey, &appsv1.Deployment{})
	if apierrors.IsNotFound(err) {
		return true
	}
	require.NoError(t, err)
	return false
}

// A function's utils pod runs the worker that sends requests to the chart, so
// cleanup stops it first and removes the chart only once the pod is gone, or
// utilsPodStopSlack after the pod's deletion deadline.
func TestDoCleanup_FunctionStopsUtilsPodBeforeChart(t *testing.T) {
	start := time.Now()

	t.Run("chart waits until the utils pod is gone", func(t *testing.T) {
		r, ms := setupCleanupTest(t, start, cleanupTestOptions{})
		ctx := newTestContext()

		res, err := r.doCleanup(ctx, ms)
		require.NoError(t, err)
		assert.Equal(t, 120*time.Second+utilsPodStopSlack, res.RequeueAfter)
		utilsPod := &corev1.Pod{}
		require.NoError(t, r.Client.Get(ctx, cleanupTestUtilsPodKey, utilsPod))
		assert.NotNil(t, utilsPod.DeletionTimestamp, "the utils pod must be stopping")
		assert.False(t, chartRemoved(t, r), "the chart must serve while the worker drains")

		res, err = r.doCleanup(ctx, ms)
		require.NoError(t, err)
		assert.Positive(t, res.RequeueAfter)
		assert.False(t, chartRemoved(t, r), "the chart must serve while the worker drains")

		utilsPod.Finalizers = nil
		require.NoError(t, r.Client.Update(ctx, utilsPod))
		_, err = r.doCleanup(ctx, ms)
		require.NoError(t, err)
		assert.True(t, chartRemoved(t, r))
		assert.NotContains(t, ms.Finalizers, finalizer)
	})

	// Once every container has exited, the kubelet deletes the pod again with a
	// zero grace period, which moves its deletion timestamp back to the request.
	t.Run("the kubelet's zero-grace delete ends the wait", func(t *testing.T) {
		r, ms := setupCleanupTest(t, start, cleanupTestOptions{mutateUtilsPod: func(p *corev1.Pod) {
			p.DeletionTimestamp = &metav1.Time{Time: start}
			p.DeletionGracePeriodSeconds = ptr.To[int64](0)
		}})

		_, err := r.doCleanup(newTestContext(), ms)
		require.NoError(t, err)
		assert.True(t, chartRemoved(t, r), "the chart must not wait once the worker has exited")
	})

	t.Run("a utils pod past its deadline does not hold the chart", func(t *testing.T) {
		r, ms := setupCleanupTest(t, start, cleanupTestOptions{})
		ctx := newTestContext()

		_, err := r.doCleanup(ctx, ms)
		require.NoError(t, err)
		utilsPod := &corev1.Pod{}
		require.NoError(t, r.Client.Get(ctx, cleanupTestUtilsPodKey, utilsPod))
		require.NotNil(t, utilsPod.DeletionTimestamp)
		deadline := utilsPod.DeletionTimestamp.Add(utilsPodStopSlack)

		r.now = func() time.Time { return deadline.Add(-time.Second) }
		_, err = r.doCleanup(ctx, ms)
		require.NoError(t, err)
		assert.False(t, chartRemoved(t, r), "the chart must wait until the deadline")

		r.now = func() time.Time { return deadline }
		_, err = r.doCleanup(ctx, ms)
		require.NoError(t, err)
		assert.True(t, chartRemoved(t, r), "a pod stuck past its deadline must not block cleanup")
		assert.NotContains(t, ms.Finalizers, finalizer)
	})
}

// An API error on the utils pod never blocks cleanup: a transient error
// retries, and any other error removes the chart without waiting. A task keeps
// the old order and does not stop its utils pod first.
func TestDoCleanup_UtilsPodErrorsAndTasks(t *testing.T) {
	transient := apierrors.NewServiceUnavailable("unavailable")
	denied := apierrors.NewForbidden(schema.GroupResource{Resource: "pods"}, common.UtilsPodName, errors.New("denied"))
	failGet := func(injected error) interceptor.Funcs {
		return interceptor.Funcs{
			Get: func(ctx context.Context, c client.WithWatch, key client.ObjectKey, obj client.Object, opts ...client.GetOption) error {
				if _, ok := obj.(*corev1.Pod); ok && key == cleanupTestUtilsPodKey {
					return injected
				}
				return c.Get(ctx, key, obj, opts...)
			},
		}
	}
	failDelete := func(injected error) interceptor.Funcs {
		return interceptor.Funcs{
			Delete: func(ctx context.Context, c client.WithWatch, obj client.Object, opts ...client.DeleteOption) error {
				if _, ok := obj.(*corev1.Pod); ok && client.ObjectKeyFromObject(obj) == cleanupTestUtilsPodKey {
					return injected
				}
				return c.Delete(ctx, obj, opts...)
			},
		}
	}

	for _, tc := range []struct {
		name             string
		opts             cleanupTestOptions
		wantRequeue      bool
		wantChartRemoved bool
	}{
		{name: "transient get error retries", opts: cleanupTestOptions{funcs: failGet(transient)}, wantRequeue: true},
		{name: "transient delete error retries", opts: cleanupTestOptions{funcs: failDelete(transient)}, wantRequeue: true},
		{name: "denied get removes the chart", opts: cleanupTestOptions{funcs: failGet(denied)}, wantChartRemoved: true},
		{name: "denied delete removes the chart", opts: cleanupTestOptions{funcs: failDelete(denied)}, wantChartRemoved: true},
		{name: "task does not stop its utils pod first", opts: cleanupTestOptions{task: true}, wantChartRemoved: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, ms := setupCleanupTest(t, time.Now(), tc.opts)
			ctx := newTestContext()

			res, err := r.doCleanup(ctx, ms)
			require.NoError(t, err)
			assert.Equal(t, tc.wantRequeue, res.Requeue)
			assert.Equal(t, tc.wantChartRemoved, chartRemoved(t, r))
			assert.Equal(t, tc.wantChartRemoved, !slices.Contains(ms.Finalizers, finalizer),
				"the finalizer goes only when cleanup has removed the chart")
			if tc.opts.task {
				utilsPod := &corev1.Pod{}
				require.NoError(t, r.Client.Get(ctx, cleanupTestUtilsPodKey, utilsPod))
				assert.Nil(t, utilsPod.DeletionTimestamp, "task cleanup must not delete the utils pod")
			}
		})
	}
}
