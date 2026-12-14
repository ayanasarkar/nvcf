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

package k8sutil

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/libraries/go/lib/pkg/icms-translate/translate/common"
	"github.com/dsx-ai-factory/nvcf/src/libraries/go/lib/pkg/icms-translate/translate/function"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvca/pkg/nodefeatures"
)

const (
	InstanceIDEnvKey              = "INSTANCE_ID"
	UnexpectedAdmissionErrReason  = "UnexpectedAdmissionError"
	ImagePullIssueReason          = "ErrImagePull"
	ImagePullIssueAlternateReason = "ImagePullBackOff"
	RestartCountToFailInstance    = int32(3)
	// WorkerRestartScoreAnnotationKey holds the NVCA worker container's WorkerRestartScore as JSON.
	WorkerRestartScoreAnnotationKey = "nvca.nvcf.nvidia.io/worker-restart-score"
)

// WorkerRestartScore is the NVCA worker container restart score recorded on its Pod. Each worker restart adds 1, and
// the score drops by 1 every WorkerContainerRestartScoreDecayPeriod, never below 0.
type WorkerRestartScore struct {
	// Score is the score at RecordedAt.
	Score float64 `json:"score"`
	// RestartCount is the worker container RestartCount included in Score.
	RestartCount int32 `json:"restartCount"`
	// RecordedAt is when Score was recorded.
	RecordedAt time.Time `json:"recordedAt"`
}

// IsPodReady returns true if a pod is ready; false otherwise.
func IsPodReady(podStatus corev1.PodStatus) bool {
	return isPodReadyConditionTrue(podStatus)
}

// IsUtilsPod returns true if pod either has the static "utils" name,
// for Helm functions, or contains the worker container, for container functions.
func IsUtilsPod(pod *corev1.Pod) bool {
	if pod.Name == common.UtilsPodName && IsMiniServiceNamespaceName(pod.Namespace) {
		return true
	}
	for _, c := range pod.Spec.Containers {
		if c.Name == common.UtilsContainerName || c.Name == function.LLMWorkerContainerName {
			for _, env := range c.Env {
				// Only the infrastructure worker container will have this env set.
				if env.Name == InstanceIDEnvKey {
					return true
				}
			}
			return false
		}
	}
	return false
}

// isWorkerContainer reports whether the named container is the NVCA worker. In the static "utils" Pod of a Helm
// function, that is the "utils" container, or "llm-worker", which takes its place for LLM functions; sidecars such as
// ESS and llm-credential-manager are not the worker. For container functions, it is the worker container that carries
// the instance ID.
func isWorkerContainer(pod *corev1.Pod, containerName string) bool {
	if pod.Name == common.UtilsPodName && IsMiniServiceNamespaceName(pod.Namespace) {
		return containerName == common.UtilsContainerName || containerName == function.LLMWorkerContainerName
	}
	if containerName != common.UtilsContainerName && containerName != function.LLMWorkerContainerName {
		return false
	}
	for _, c := range pod.Spec.Containers {
		if c.Name != containerName {
			continue
		}
		for _, env := range c.Env {
			if env.Name == InstanceIDEnvKey {
				return true
			}
		}
		return false
	}
	return false
}

// IsPodReadyConditionTrue returns true if a pod is ready; false otherwise.
func isPodReadyConditionTrue(status corev1.PodStatus) bool {
	condition := getPodReadyCondition(status)
	return condition != nil && condition.Status == corev1.ConditionTrue
}

// GetPodReadyCondition extracts the pod ready condition from the given status and returns that.
// Returns nil if the condition is not present.
func getPodReadyCondition(status corev1.PodStatus) *corev1.PodCondition {
	_, condition := getPodCondition(&status, corev1.PodReady)
	return condition
}

// GetPodCondition extracts the provided condition from the given status and returns that.
// Returns nil and -1 if the condition is not present, and the index of the located condition.
func getPodCondition(status *corev1.PodStatus, conditionType corev1.PodConditionType) (int, *corev1.PodCondition) {
	if status == nil {
		return -1, nil
	}
	return getPodConditionFromList(status.Conditions, conditionType)
}

// GetPodConditionFromList extracts the provided condition from the given list of condition and
// returns the index of the condition and the condition. Returns -1 and nil if the condition is not present.
func getPodConditionFromList(conditions []corev1.PodCondition, conditionType corev1.PodConditionType) (int, *corev1.PodCondition) {
	if conditions == nil {
		return -1, nil
	}
	for i := range conditions {
		if conditions[i].Type == conditionType {
			return i, &conditions[i]
		}
	}
	return -1, nil
}

func IsPodScheduled(ps corev1.PodStatus) bool {
	for _, cond := range ps.Conditions {
		if cond.Type == corev1.PodScheduled && cond.Status == corev1.ConditionTrue {
			return true
		}
	}
	return false
}

func IsPodAdmissionRejected(ps corev1.PodStatus) (bool, string) {
	if strings.EqualFold(ps.Reason, UnexpectedAdmissionErrReason) {
		return true, UnexpectedAdmissionErrReason
	}
	return false, ""
}

type ContainerImagePullIssues struct {
	Name    string
	Image   string
	Message string
	Reason  string
}

func ImagePullIssuesReported(ps corev1.PodStatus) ([]ContainerImagePullIssues, bool) {
	imagePullIssues := []ContainerImagePullIssues{}
	// Read both slices in place: appending one to the other writes into the spare capacity of
	// the first, which belongs to the informer cache when ps comes from a cached Pod.
	for _, statuses := range [...][]corev1.ContainerStatus{ps.InitContainerStatuses, ps.ContainerStatuses} {
		for _, cs := range statuses {
			if cs.State.Waiting != nil && (strings.EqualFold(cs.State.Waiting.Reason, ImagePullIssueReason) ||
				strings.EqualFold(cs.State.Waiting.Reason, ImagePullIssueAlternateReason)) {
				imagePullIssues = append(imagePullIssues, ContainerImagePullIssues{
					Name:    cs.Name,
					Image:   cs.Image,
					Message: cs.State.Waiting.Message,
					Reason:  cs.State.Waiting.Reason,
				})
			}
		}
	}
	return imagePullIssues, len(imagePullIssues) > 0
}

func ParseImageRegistry(imageTag string) (reg string) {
	parts := strings.SplitN(imageTag, "/", 2)
	if len(parts) == 2 && (strings.ContainsRune(parts[0], '.') || strings.ContainsRune(parts[0], ':')) {
		// The first part of the repository is treated as the registry domain
		// iff it contains a '.' or ':' character, otherwise it is all repository
		// and the domain defaults to Docker Hub.
		reg = parts[0]
	} else if imageTag != "" {
		// No registry means it is docker.
		reg = "docker.io"
	}
	return reg
}

type PodDegraded struct {
	Containers []ContainerDegraded
	Reason     string
}

type ContainerDegraded struct {
	Name    string
	Reason  string
	Message string
}

func IsPodDegraded(pod *corev1.Pod, k8sTimeConfig *TimeConfig) (PodDegraded, bool) {
	status := pod.Status
	containersNotReady := false
	podNotReady := false
	podInitialized := false
	wdp := k8sTimeConfig.WorkerDegradationTimeout
	// If the pod is in the initial startup period
	// use the startup timeout instead of worker degradation timeout
	if IsPodInInitialStartup(status) {
		wdp = k8sTimeConfig.WorkerStartupTimeout
	}
	var containersNotReadyReason string
	var podNotReadyCond corev1.PodCondition
	for _, cond := range status.Conditions {
		if cond.Type == corev1.ContainersReady && cond.Status == corev1.ConditionFalse {
			containersNotReady = true
			containersNotReadyReason = cond.Reason
		}
		if cond.Type == corev1.PodReady && cond.Status == corev1.ConditionFalse {
			podNotReady = true
			podNotReadyCond = cond
		}

		if cond.Type == corev1.PodInitialized && cond.Status == corev1.ConditionTrue {
			podInitialized = true
		}
	}

	if containersNotReady && podNotReady && podInitialized {
		isNonRestartableContainerTerminated := pod.Spec.RestartPolicy == corev1.RestartPolicyNever &&
			slices.ContainsFunc(status.ContainerStatuses, func(cs corev1.ContainerStatus) bool {
				return cs.State.Terminated != nil && cs.State.Terminated.ExitCode != 0
			})
		isWDPPassed := !podNotReadyCond.LastTransitionTime.IsZero() && time.Since(podNotReadyCond.LastTransitionTime.Time) > wdp
		if isNonRestartableContainerTerminated || isWDPPassed {
			return PodDegraded{
				Containers: notReadyContainers(status.ContainerStatuses),
				Reason:     containersNotReadyReason,
			}, true
		}
	}
	return PodDegraded{}, false
}

// notReadyContainers returns a ContainerDegraded entry for every container that is not
// Ready, regardless of why: terminated with a non-zero exit code, stuck in a Waiting
// state (e.g. ImagePullBackOff/CrashLoopBackOff), or otherwise Running but failing
// readiness checks. This must not be restricted by the pod's RestartPolicy: a
// RestartPolicy=Always worker stuck in ImagePullBackOff never terminates, so gating
// container attribution on a Terminated state would leave this list permanently empty
// for every function (only RestartPolicy=Never tasks can terminate a container).
func notReadyContainers(statuses []corev1.ContainerStatus) []ContainerDegraded {
	degraded := []ContainerDegraded{}
	for _, cs := range statuses {
		if cs.Ready {
			continue
		}
		switch {
		case cs.State.Terminated != nil:
			if cs.State.Terminated.ExitCode == 0 {
				continue
			}
			degraded = append(degraded, ContainerDegraded{
				Name:    cs.Name,
				Reason:  cs.State.Terminated.Reason,
				Message: cs.State.Terminated.Message,
			})
		case cs.State.Waiting != nil:
			degraded = append(degraded, ContainerDegraded{
				Name:    cs.Name,
				Reason:  cs.State.Waiting.Reason,
				Message: cs.State.Waiting.Message,
			})
		default:
			// Running but not Ready, e.g. a failing readiness probe.
			degraded = append(degraded, ContainerDegraded{Name: cs.Name})
		}
	}
	return degraded
}

func IsPodInInitialStartup(status corev1.PodStatus) bool {
	if status.StartTime == nil {
		return true
	}

	// Iterate through the conditions and check if the pod ready condition has not started
	// and the last transition time is within a second of the lastTransitionTime
	if podReadyCondition := getPodReadyCondition(status); podReadyCondition != nil && podReadyCondition.Status != corev1.ConditionTrue {
		maxLastTransitionTime := status.StartTime.Add(time.Second)
		return !maxLastTransitionTime.Before(podReadyCondition.LastTransitionTime.Time)
	}

	return false
}

const PodKey = "__pod"

type PodStuckInitializing struct {
	Containers []ContainerStuckInitializing
	Reason     string
}

type ContainerStuckInitializing struct {
	Name    string
	Reason  string
	Message string
}

// IsContainerInRestartLoop reports whether a container has restarted at least RestartCountToFailInstance times in a
// Pod launched more than PodLaunchThresholdSecondsOnFailedRestarts ago. For the NVCA worker container, its restart
// score must reach WorkerContainerRestartCountToFailInstance instead, unless CountAllWorkerRestarts is set. RestartCount
// is never reset during the Pod's lifetime, so a container whose latest run exited with code 0 after the Pod became
// Ready is not counted: the app ended on purpose (for example a streaming app that quits when its session ends) and
// the kubelet restarted it in place.
func IsContainerInRestartLoop(pod *corev1.Pod, cs corev1.ContainerStatus, k8sTimeConfig *TimeConfig) bool {
	threshold := RestartCountToFailInstance
	restartScore := float64(cs.RestartCount)
	if isWorkerContainer(pod, cs.Name) {
		threshold = k8sTimeConfig.workerRestartCountToFailInstance()
		if !k8sTimeConfig.CountAllWorkerRestarts {
			restartScore = workerRestartScore(pod, cs.RestartCount, time.Now(), k8sTimeConfig.workerRestartScoreDecayPeriod())
		}
	}
	if restartScore < float64(threshold) ||
		!IsTimeSincePodLaunchedLaterThan(pod, k8sTimeConfig.PodLaunchThresholdSecondsOnFailedRestarts) {
		return false
	}
	return !exitedCleanlyAfterPodReady(pod.Status, cs)
}

// WorkerRestartScoreToRecord returns the WorkerRestartScoreAnnotationKey value to record on the Pod, and false when
// the recorded score already includes the worker container's RestartCount or CountAllWorkerRestarts is set.
func WorkerRestartScoreToRecord(pod *corev1.Pod, now time.Time, k8sTimeConfig *TimeConfig) (string, bool) {
	if k8sTimeConfig.CountAllWorkerRestarts {
		return "", false
	}
	for _, cs := range pod.Status.ContainerStatuses {
		if !isWorkerContainer(pod, cs.Name) {
			continue
		}
		recorded, ok := recordedWorkerRestartScore(pod)
		if (ok && recorded.RestartCount == cs.RestartCount) || (!ok && cs.RestartCount == 0) {
			return "", false
		}
		value, err := json.Marshal(WorkerRestartScore{
			Score:        workerRestartScore(pod, cs.RestartCount, now, k8sTimeConfig.workerRestartScoreDecayPeriod()),
			RestartCount: cs.RestartCount,
			RecordedAt:   now.UTC(),
		})
		if err != nil {
			return "", false
		}
		return string(value), true
	}
	return "", false
}

// workerRestartScore returns the worker container restart score at now: the recorded score after decay, plus the
// restarts since it was recorded. Without a valid recorded score, or with one above the current RestartCount (for
// example after a node reboot reset the count), every restart counts.
func workerRestartScore(pod *corev1.Pod, restartCount int32, now time.Time, decayPeriod time.Duration) float64 {
	recorded, ok := recordedWorkerRestartScore(pod)
	if !ok || recorded.RestartCount > restartCount {
		return float64(restartCount)
	}
	decayed := recorded.Score - float64(max(now.Sub(recorded.RecordedAt), 0))/float64(decayPeriod)
	return max(decayed, 0) + float64(restartCount-recorded.RestartCount)
}

// recordedWorkerRestartScore returns the score recorded on the Pod, and false when it is missing or invalid.
func recordedWorkerRestartScore(pod *corev1.Pod) (WorkerRestartScore, bool) {
	value, ok := pod.Annotations[WorkerRestartScoreAnnotationKey]
	if !ok {
		return WorkerRestartScore{}, false
	}
	var score WorkerRestartScore
	if err := json.Unmarshal([]byte(value), &score); err != nil ||
		score.Score < 0 || score.RestartCount < 0 || score.RecordedAt.IsZero() {
		return WorkerRestartScore{}, false
	}
	return score, true
}

// exitedCleanlyAfterPodReady reports whether the container's latest run exited with code 0 and the Pod was
// Ready at some point after that run started.
func exitedCleanlyAfterPodReady(status corev1.PodStatus, cs corev1.ContainerStatus) bool {
	// State holds the latest run until the kubelet restarts the container, then LastTerminationState does.
	last := cs.State.Terminated
	if last == nil {
		last = cs.LastTerminationState.Terminated
	}
	if last == nil || last.ExitCode != 0 || last.StartedAt.IsZero() {
		return false
	}
	ready := getPodReadyCondition(status)
	if ready == nil {
		return false
	}
	// PodReady only toggles between True and False, so a False condition was True until its last transition.
	return ready.Status == corev1.ConditionTrue || ready.LastTransitionTime.After(last.StartedAt.Time)
}

func IsPodStuckInitializing(pod *corev1.Pod, k8sTimeConfig *TimeConfig) (PodStuckInitializing, bool) {
	podStatus := pod.Status
	initConditionTrue := false
	for _, cond := range podStatus.Conditions {
		if cond.Type == corev1.PodInitialized && cond.Status == corev1.ConditionTrue {
			initConditionTrue = true
			break
		}
	}
	stuckContainers := []ContainerStuckInitializing{}
	if initConditionTrue {
		for _, containerStatus := range podStatus.ContainerStatuses {
			if IsContainerInRestartLoop(pod, containerStatus, k8sTimeConfig) {
				reason := "ContainerInRestartLoop"
				message := ""
				switch {
				case containerStatus.LastTerminationState.Terminated != nil:
					reason = containerStatus.LastTerminationState.Terminated.Reason
					message = containerStatus.LastTerminationState.Terminated.Message
				case containerStatus.LastTerminationState.Waiting != nil:
					reason = containerStatus.LastTerminationState.Waiting.Reason
					message = containerStatus.LastTerminationState.Waiting.Message
				}
				stuckContainers = append(stuckContainers, ContainerStuckInitializing{
					Name:    containerStatus.Name,
					Reason:  reason,
					Message: message,
				})
			}
			if len(stuckContainers) > 0 {
				return PodStuckInitializing{
					Containers: stuckContainers,
					Reason:     "ContainersInRestartLoop",
				}, true
			}
		}
	} else {
		for _, containerStatus := range podStatus.InitContainerStatuses {
			if IsContainerInRestartLoop(pod, containerStatus, k8sTimeConfig) {
				reason := "InitContainerInRestartLoop"
				message := ""
				switch {
				case containerStatus.LastTerminationState.Terminated != nil:
					reason = containerStatus.LastTerminationState.Terminated.Reason
					message = containerStatus.LastTerminationState.Terminated.Message
				case containerStatus.LastTerminationState.Waiting != nil:
					reason = containerStatus.LastTerminationState.Waiting.Reason
					message = containerStatus.LastTerminationState.Waiting.Message
				}
				stuckContainers = append(stuckContainers, ContainerStuckInitializing{
					Name:    containerStatus.Name,
					Reason:  reason,
					Message: message,
				})
			}
			if len(stuckContainers) > 0 {
				return PodStuckInitializing{
					Containers: stuckContainers,
					Reason:     "InitContainersInRestartLoop",
				}, true
			}
		}
	}
	// Pod seems to be good otherwise
	// Just check if the Pod's init container is stuck for > 120minutes
	if !initConditionTrue {
		if IsTimeSincePodLaunchedLaterThan(pod, k8sTimeConfig.PodLaunchThresholdMinutesOnInitFailure) {
			return PodStuckInitializing{
				Containers: stuckContainers,
				Reason:     "ContainerStuckAfterThreshold",
			}, true
		}
	}
	return PodStuckInitializing{}, false
}

func IsTimeSincePodLaunchedLaterThan(pod *corev1.Pod, dtc time.Duration) bool {
	launched, ok := PodLaunchTime(pod)
	return ok && IsOverTimeout(launched, dtc, time.Now())
}

// PodLaunchTime returns the time that launch timeouts, such as the scheduling
// timeout, are measured from. It returns false when the pod has no such time.
//
// A started pod is measured from its start time. A pod that has not started and
// is not scheduled is measured from its creation time, not from the
// PodScheduled=False condition's LastTransitionTime. Some schedulers, such as the
// KAI scheduler, rewrite that condition with a new LastTransitionTime on every
// scheduling attempt, so a timeout measured from it never expires. A bound pod
// is never unscheduled again: an evicted or preempted pod is replaced by a new
// pod with its own creation time, so the creation time is how long this pod has
// waited to be scheduled. The transition time is used only when the pod has no
// creation time.
func PodLaunchTime(pod *corev1.Pod) (metav1.Time, bool) {
	ps := pod.Status
	if ps.StartTime != nil && !ps.StartTime.IsZero() {
		return *ps.StartTime, true
	}

	// If a Pod is not scheduled due for whatever reason, kubelet will not set the StartTime.
	for _, cond := range ps.Conditions {
		if cond.Type != corev1.PodScheduled {
			continue
		}
		// A scheduled pod that the kubelet has not started yet has no launch time.
		if cond.Status != corev1.ConditionFalse {
			return metav1.Time{}, false
		}
		if !pod.CreationTimestamp.IsZero() {
			return pod.CreationTimestamp, true
		}
		if !cond.LastTransitionTime.IsZero() {
			return cond.LastTransitionTime, true
		}
		return metav1.Time{}, false
	}
	// If there is no scheduled condition, rely on creation timestamp.
	if pod.CreationTimestamp.IsZero() {
		return metav1.Time{}, false
	}
	return pod.CreationTimestamp, true
}

func IsOverTimeout(t metav1.Time, timeoutDuration time.Duration, now time.Time) bool {
	return !t.Add(timeoutDuration).After(now)
}

func AddEnvsToContainers(cs []corev1.Container, envs ...corev1.EnvVar) bool {
	return common.AddEnvsToContainers(cs, envs...)
}

func AddEnvsToContainer(c *corev1.Container, inEnvs ...corev1.EnvVar) bool {
	return common.AddEnvsToContainer(c, inEnvs...)
}

func MergePodSpecTolerations(ps *corev1.PodSpec, tolerations ...corev1.Toleration) bool {
	return common.MergeTolerations(ps, tolerations...)
}

func HasContainerNamed(containers []corev1.Container, name string) bool {
	// Search the slice of containers for one using the provided "name"
	for _, c := range containers {
		if c.Name == name {
			return true
		}
	}

	return false
}

// ValidateAllContainerResourcesSet is a sanity check to ensure all containers
// have resource limits set for required resources.
func ValidateAllContainerResourcesSet(pod *corev1.Pod) error {
	var valErrs []string
	for _, c := range pod.Spec.InitContainers {
		if badStr := validateContainerResourcesSet(c); badStr != "" {
			valErrs = append(valErrs, fmt.Sprintf("init container %q: %s", c.Name, badStr))
		}
	}
	for _, c := range pod.Spec.Containers {
		if badStr := validateContainerResourcesSet(c); badStr != "" {
			valErrs = append(valErrs, fmt.Sprintf("container %q: %s", c.Name, badStr))
		}
	}
	if len(valErrs) != 0 {
		return fmt.Errorf("resources validation failed for Pod %q: %q", pod.Name, valErrs)
	}
	return nil
}

func validateContainerResourcesSet(c corev1.Container) string {
	// Limits will be defaulted to requests inline if not set.
	if len(c.Resources.Requests) == 0 && len(c.Resources.Limits) == 0 {
		return "no requests or limits"
	}
	resources := c.Resources.Limits
	if len(resources) == 0 {
		resources = c.Resources.Requests
	}
	var noLims []corev1.ResourceName
	for _, rn := range []corev1.ResourceName{corev1.ResourceCPU, corev1.ResourceMemory} {
		if rq, ok := resources[rn]; !ok || rq.IsZero() {
			noLims = append(noLims, rn)
		}
	}
	if len(noLims) != 0 {
		return fmt.Sprintf("resources not set: %q", noLims)
	}
	return ""
}

// PodSpecRequestsGPU returns true if any container in the PodSpec requests GPU resources.
// If no gpuResourceNames are provided, nodefeatures.GPUResourceNames is used.
func PodSpecRequestsGPU(ps *corev1.PodSpec, gpuResourceNames ...corev1.ResourceName) bool {
	if len(gpuResourceNames) == 0 {
		gpuResourceNames = nodefeatures.GPUResourceNames
	}
	//nolint:gocritic // This is a valid use of append
	allContainers := append(ps.Containers, ps.InitContainers...)
	for _, c := range allContainers {
		for _, gpuResourceName := range gpuResourceNames {
			if qty, ok := c.Resources.Requests[gpuResourceName]; ok && !qty.IsZero() {
				return true
			}
			if qty, ok := c.Resources.Limits[gpuResourceName]; ok && !qty.IsZero() {
				return true
			}
		}
	}
	return false
}
