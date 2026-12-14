// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// CRIU capture and restore of whole instances: the pods of one Helm
// StatefulSet or LeaderWorkerSet group, ranked by the webhook's
// nvsnap.io/cache-ordinal. The agent on rank 0's node drives both.
//
// Capture: once every rank is Ready and has warmed up, it checkpoints the
// instance (a group checkpoint when it has more than one pod, so the
// ranks suspend together and keep their connections) and records one
// checkpoint per rank under the instance's configuration key, in a
// ConfigMap that doubles as the lock: the agent that creates it captures.
//
// Restore: the webhook admits each pod of a later instance of that
// configuration and size as its rank's placeholder
// (internal/webhook/criu_group.go). Once every placeholder runs, the
// driver restores them as one group. A failure blocks the checkpoints and
// deletes the pods, so their replacements start fresh.

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"k8s.io/apimachinery/pkg/types"
	"maps"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/util/retry"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelvolume"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

const (
	criuGroupConfigMapPrefix = "nvsnap-criu-group-"
	// criuGroupStateAlias marks a record that only names the record of the
	// instance a rank belongs to (data "alias").
	criuGroupStateAlias = "alias"
	// criuGroupWarmup is how long an instance serves before it is
	// captured: the engine's first requests finish its lazy setup.
	criuGroupWarmup = 60 * time.Second
	// criuGroupPlaceholderWait bounds the wait for every placeholder of an
	// instance to run.
	criuGroupPlaceholderWait = 10 * time.Minute
	criuGroupCaptureTimeout  = 60 * time.Minute

	criuGroupStateCapturing = "capturing"
	criuGroupStateComplete  = "complete"
	// criuGroupStateVerifying is a capture whose instance was stopped for
	// it and is being restored from it. Only that instance's namespace
	// (data "sourceNamespace") restores from it. It becomes complete, for
	// every instance of the configuration, once the pods of a restore of
	// it have served (restored_verify.go); processes that restore but
	// never serve do not verify it.
	criuGroupStateVerifying = "verifying"
	criuGroupStateFailed    = "failed"
	// criuGroupStateRestoreFailed is a capture whose restore failed: its
	// checkpoints are blocked and the next Ready instance captures anew. A
	// capture being verified gets there on its first failed restore; a
	// verified one only after criuGroupMaxRestoreFailures.
	criuGroupStateRestoreFailed = "restore-failed"

	// criuGroupMaxCaptures bounds the captures of one configuration, so a
	// workload that cannot be captured or restored stops paying for it.
	criuGroupMaxCaptures = 3
	// groupAgentBundleKey is the node bundle version (the agent's release)
	// a capture ran with. A failed capture is tried again only under
	// another one: each attempt freezes the live instance, and the same
	// code fails the same workload the same way (a NATS server's MPTCP
	// socket failed three captures of one function in a row, each taking
	// its worker down, 2026-10-26).
	groupAgentBundleKey = "agentBundle"
	// criuGroupMaxStalls bounds the restores of one capture that did not
	// get to run (a rank never scheduled, a checkpoint never fetched).
	// Past it the configuration starts cold, keeping its checkpoints.
	criuGroupMaxStalls = 3
	// criuGroupMaxReplacements bounds the target pods one capture's
	// restores replace for an address collision (see addressCollision).
	// Past it the instance starts cold, keeping its checkpoints.
	criuGroupMaxReplacements = 3
	// criuGroupMaxRestoreFailures bounds the restores of a verified capture
	// that ran and failed since one last served. A verified capture has
	// served once; one failed restore may be the engine's own fault after
	// it was handed back (a crash in a library thread), so the capture is
	// kept and the instance restored again, until failures repeat.
	criuGroupMaxRestoreFailures = 3
	// groupRestoreFailuresKey counts those failures in a group record;
	// groupLastRestoreFailureKey holds the last one's cause.
	groupRestoreFailuresKey    = "restoreFailures"
	groupLastRestoreFailureKey = "lastRestoreFailure"
	// groupNodeRefusalsKey counts the restores refused before CRIU because
	// their node could not resume a paused NIXL KV connector
	// (errNIXLResumeUnavailable): node-local, they count neither as a
	// stall nor as a restore failure. groupLastNodeRefusalKey holds the
	// last one's cause.
	groupNodeRefusalsKey    = "nodeRefusals"
	groupLastNodeRefusalKey = "lastNodeRefusal"
	// groupLastNodeRefusalAtKey is when the last one was recorded
	// (RFC 3339).
	groupLastNodeRefusalAtKey = "lastNodeRefusalAt"
	// criuGroupMaxNodeRefusals bounds those refusals: from the third, the
	// configuration starts cold until criuGroupNodeRefusalHold has passed
	// since the last one, so a group re-landing on a node that keeps
	// refusing does not keep its instance from serving. Three, as for
	// stalls: one or two re-landings are a passing API error or a bundle
	// rollout reaching the node; a third says the node lags.
	criuGroupMaxNodeRefusals = 3
	// criuGroupNodeRefusalHold is how long the configuration starts cold
	// after that, before a restore is tried again: about a node bundle's
	// rollout (an estimate, not measured). A success clears the count.
	criuGroupNodeRefusalHold = 30 * time.Minute
	// groupGPUFaultsKey counts the restores of a capture that failed on a
	// GPU the probe found faulty (gpu_probe.go): they say nothing about the
	// capture and do not count toward criuGroupMaxRestoreFailures.
	// groupLastGPUFaultKey names the last one's GPUs.
	groupGPUFaultsKey    = "gpuFaults"
	groupLastGPUFaultKey = "lastGPUFault"

	// groupLeavingKey lists, comma-separated, the UIDs of the captured
	// pods being deleted so their replacements restore from the record;
	// groupLeavingAtKey is when they were listed (RFC 3339), before the
	// first delete (deleteInstance).
	groupLeavingKey   = "leaving"
	groupLeavingAtKey = "leavingAt"

	lwsGroupKeyLabel = "leaderworkerset.sigs.k8s.io/group-key"

	// criuCaptureAnnotation opts a multi-pod instance into the capture.
	// Multi-pod capture is opt-in: a failed multi-node GPU suspend has
	// taken down the engine it suspended (kimi-k3, 2026-10-08).
	criuCaptureAnnotation = "nvsnap.io/criu-capture"
)

// groupWarmupWait is the warmup captureGroup waits; tests shorten it.
var groupWarmupWait = criuGroupWarmup

func criuGroupConfigMapName(key string) string { return criuGroupConfigMapPrefix + key }

// recordUsable reports a group record whose checkpoints may be restored:
// complete, or being verified by its own instance's restore.
func recordUsable(d map[string]string) bool {
	return d["state"] == criuGroupStateComplete || (d["state"] == criuGroupStateVerifying && d["sourceNamespace"] != "")
}

// verifyNamespace is the only namespace a record being verified restores
// into; "" for a complete one.
func verifyNamespace(d map[string]string) string {
	if d["state"] == criuGroupStateVerifying {
		return d["sourceNamespace"]
	}
	return ""
}

// recordRank writes what GPU rank i's restore needs besides its checkpoint
// into a group record: the container it was taken from, what the runtime
// ran ahead of the pod's args, and the process configuration its pod was
// admitted with, which a pod restoring the rank must match
// (webhook/process_config.go). members is the size of the group.
func recordRank(data map[string]string, i int, pod *corev1.Pod, entrypoint string, members int) {
	ctr := gpuContainer(pod)
	data[fmt.Sprintf("container.%d", i)] = ctr
	if entrypoint != "" {
		data[fmt.Sprintf("coldEntrypoint.%d", i)] = entrypoint
	}
	recordProcessConfig(data, i, pod, ctr, members)
}

// recordProcessConfig keeps member i's process configuration, its
// checkpointed container's part of what the webhook stamped on its pod, in
// a group record. Together the members' take at most
// processConfigRecordBudget of the record; one that does not fit its share
// is kept as one digest. A pod without a stamp (admitted before it was
// stamped) records none, and its restores go on unchecked.
func recordProcessConfig(data map[string]string, i int, pod *corev1.Pod, container string, members int) {
	pc := webhook.ProcessConfigOf(pod.Annotations[webhook.ProcessConfigAnnotation], container)
	if pc == "" {
		return
	}
	if len(pc) > processConfigRecordBudget/max(members, 1) {
		pc = webhook.CompactProcessConfig(pc)
	}
	data[fmt.Sprintf("processConfig.%d", i)] = pc
}

// groupUnusedVolumesKey holds, comma-separated, the emptyDir volumes every
// placeholder of the group skips filling (webhook.GroupUnusedVolumes).
const groupUnusedVolumesKey = "unusedVolumes"

// recordUnusedVolumes decides, from the members' dumps, the volumes the
// group's placeholders skip filling, and records them in data; it records
// none, and logs why, when the group skips nothing. members holds the
// ranks first, then the companions, in results' order.
func recordUnusedVolumes(data map[string]string, members []*corev1.Pod, ranks int, companionContainers map[string]string, results []*CheckpointResult, log *logrus.Entry) {
	uses := make([]webhook.MemberVolumeUse, len(results))
	for i, r := range results {
		ctr := companionContainers[members[i].Name]
		if i < ranks {
			ctr = gpuContainer(members[i])
		}
		u := webhook.MemberVolumeUse{Pod: members[i], Container: ctr,
			Large: webhook.VolumesAt(members[i], ctr, r.LargeEmptyDirs)}
		if r.UsedMounts != nil {
			u.Used = webhook.VolumesAt(members[i], ctr, *r.UsedMounts)
		}
		uses[i] = u
	}
	unused, why := webhook.GroupUnusedVolumes(uses)
	if len(unused) == 0 {
		log.WithField("reason", why).Info("CRIU group capture: its restores run all their setup")
		return
	}
	data[groupUnusedVolumesKey] = strings.Join(unused, ",")
	log.WithField("volumes", unused).Info("CRIU group capture: no restored process uses these volumes, too large to copy; its restores skip filling them")
}

// processConfigRecordBudget bounds the room the members' process
// configurations take in a group record, a ConfigMap of at most 1 MiB that
// also holds the members' failures (groupReasonMax). A Dynamo worker's is
// about 4 to 8 KiB: whole for up to 32 members or so, one digest each
// beyond.
const processConfigRecordBudget = 256 << 10

// nodeRefusalsHold reports whether group record d has had
// criuGroupMaxNodeRefusals node refusals, the last less than
// criuGroupNodeRefusalHold before now: its configuration starts cold
// until then. A last refusal of unknown time holds.
func nodeRefusalsHold(d map[string]string, now time.Time) bool {
	if n, _ := strconv.Atoi(d[groupNodeRefusalsKey]); n < criuGroupMaxNodeRefusals {
		return false
	}
	at, err := time.Parse(time.RFC3339, d[groupLastNodeRefusalAtKey])
	return err != nil || now.Sub(at) < criuGroupNodeRefusalHold
}

// parseCRIUGroup reads a complete group record.
func parseCRIUGroup(key string, data map[string]string) (webhook.CRIUGroup, bool) {
	if !recordUsable(data) {
		return webhook.CRIUGroup{}, false
	}
	if n, _ := strconv.Atoi(data["stalls"]); n >= criuGroupMaxStalls {
		return webhook.CRIUGroup{}, false
	}
	if nodeRefusalsHold(data, time.Now()) {
		return webhook.CRIUGroup{}, false
	}
	size, err := strconv.Atoi(data["size"])
	if err != nil || size < 1 {
		return webhook.CRIUGroup{}, false
	}
	g := webhook.CRIUGroup{Key: key, GPUShare: data["gpushare"] == "true", VerifyNamespace: verifyNamespace(data), IdentityNamespace: data[identityNamespaceKey],
		Checkpoints: make([]string, size), Nodes: make([]string, size), Companion: make([]bool, size), Containers: make([]string, size), Bundles: make([]string, size), ColdEntrypoints: make([]string, size),
		ProcessConfigs: make([]string, size)}
	for i := range size {
		g.Checkpoints[i] = data[fmt.Sprintf("checkpoint.%d", i)]
		if g.Checkpoints[i] == "" {
			return webhook.CRIUGroup{}, false
		}
		g.Nodes[i] = data[fmt.Sprintf("node.%d", i)]
		g.Companion[i] = data[fmt.Sprintf("companion.%d", i)] == "true"
		g.Containers[i] = data[fmt.Sprintf("container.%d", i)]
		g.Bundles[i] = data[fmt.Sprintf("bundle.%d", i)]
		g.ColdEntrypoints[i] = data[fmt.Sprintf("coldEntrypoint.%d", i)]
		g.ProcessConfigs[i] = data[fmt.Sprintf("processConfig.%d", i)]
	}
	if at, err := time.Parse(time.RFC3339, data[groupLeavingAtKey]); err == nil && data[groupLeavingKey] != "" {
		g.Leaving, g.LeavingAt = strings.Split(data[groupLeavingKey], ","), at
	}
	if v := data[groupUnusedVolumesKey]; v != "" {
		g.UnusedVolumes = strings.Split(v, ",")
	}
	return g, true
}

// leavingWindow bounds how long after the record lists a captured pod as
// leaving (deleteInstance) admission takes it for leaving rather than
// running: the deletes' retries (deleteRetry), and a minute for the
// replacement's creation and the clocks of the agents. A delete that never
// happened (the agent stopped between the record and the delete, or every
// retry failed) leaves a pod listed; after the window it counts as running
// again.
func leavingWindow() time.Duration { return deleteRetryBounds().total + time.Minute }

// leavingSkew is how far ahead of this agent's clock a listing may be
// stamped, by the clock of the agent that wrote it, and still count.
const leavingSkew = time.Minute

// leaving reports whether g lists p as a captured pod being deleted for
// its replacement to restore, listed within leavingWindow of now. A pod
// not listed may run: admission refuses beside it. ignored says why a
// listed pod does not count as leaving after all, which also refuses:
//   - the listing is stale (its delete may never have happened) or
//     stamped more than leavingSkew ahead of now (the writer's clock);
//   - the pod became Ready, or a container of it started (its current or
//     its last run), after the listing: it was restarted after its dump
//     and may run an engine. A
//     pod still Ready from before the listing is not: its status may lag
//     its dump (no capture hold gate keeps it unready).
func leaving(g webhook.CRIUGroup, p *corev1.Pod, now time.Time) (ok bool, ignored string) {
	if p.UID == "" || g.LeavingAt.IsZero() || !slices.Contains(g.Leaving, string(p.UID)) {
		return false, ""
	}
	switch age := now.Sub(g.LeavingAt); {
	case age <= -leavingSkew:
		return false, "stamped ahead of this agent's clock"
	case age >= leavingWindow():
		return false, "stale"
	}
	for _, c := range p.Status.Conditions {
		if c.Type == corev1.PodReady && c.Status == corev1.ConditionTrue && c.LastTransitionTime.After(g.LeavingAt) {
			return false, "the pod became Ready after the listing"
		}
	}
	for _, cs := range p.Status.ContainerStatuses {
		// The current run, and the last one: a container in restart
		// backoff (Waiting) has no current start, only its last run's.
		for _, st := range []corev1.ContainerState{cs.State, cs.LastTerminationState} {
			if started := containerStart(st); started.After(g.LeavingAt) {
				return false, "a container restarted after the listing"
			}
		}
	}
	return true, ""
}

// containerStart is when the run st describes started; zero for none.
func containerStart(st corev1.ContainerState) time.Time {
	switch {
	case st.Running != nil:
		return st.Running.StartedAt.Time
	case st.Terminated != nil:
		return st.Terminated.StartedAt.Time
	}
	return time.Time{}
}

// leavingPod is leaving, logging a listing it ignores once per record,
// listing, pod and reason: a clock skew between agents, or a restarted
// pod, shows without flooding the log.
func (a *Agent) leavingPod(g webhook.CRIUGroup, p *corev1.Pod, now time.Time) bool {
	ok, ignored := leaving(g, p, now)
	if ignored != "" {
		k := g.Key + "/" + g.LeavingAt.UTC().Format(time.RFC3339) + "/" + string(p.UID) + "/" + ignored
		if _, seen := a.leavingIgnored.LoadOrStore(k, struct{}{}); !seen {
			a.log.WithFields(logrus.Fields{"criuGroup": g.Key, "pod": p.Namespace + "/" + p.Name, "leavingAt": g.LeavingAt.UTC().Format(time.RFC3339),
				"now": now.UTC().Format(time.RFC3339), "why": ignored}).
				Warn("CRIU group restore: leaving listing ignored; the pod counts as running, so its instance's replacement starts cold")
		}
	}
	return ok
}

// lookupCRIUGroup is the webhook's view of the group records.
func (a *Agent) lookupCRIUGroup(ctx context.Context, key string) (webhook.CRIUGroup, bool) {
	cm, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	if err != nil {
		if !apierrors.IsNotFound(err) {
			a.log.WithError(err).WithField("criuGroup", key).Warn("CRIU group restore: cannot read the group record")
		}
		return webhook.CRIUGroup{}, false
	}
	if !a.identityRecordVisible(key, cm.Data) {
		return webhook.CRIUGroup{}, false
	}
	if cm.Data["state"] == criuGroupStateAlias {
		// A rank of an instance whose ranks differ in configuration finds
		// the instance's record through the alias of its own.
		// A companion's alias also names its slots.
		target, slots := cm.Data["alias"], parseSlots(cm.Data)
		if cm, err = a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(target), metav1.GetOptions{}); err != nil {
			return webhook.CRIUGroup{}, false
		}
		if !a.identityRecordVisible(target, cm.Data) {
			return webhook.CRIUGroup{}, false
		}
		g, ok := parseCRIUGroup(target, cm.Data)
		if !ok {
			a.recordNotUsed(target, cm.Data)
		}
		g.Slots = slots
		return g, ok
	}
	g, ok := parseCRIUGroup(key, cm.Data)
	if !ok {
		a.recordNotUsed(key, cm.Data)
	}
	return g, ok
}

// recordNotUsed logs, once per record and reason, why a complete group
// record admission found is not restored from: a capture that silently
// starts every pod cold cannot be told from one that was never taken.
func (a *Agent) recordNotUsed(key string, d map[string]string) {
	why := recordNotUsedWhy(d, time.Now())
	if why == "" {
		return
	}
	if _, seen := a.recordNotUsedSeen.LoadOrStore(key+"\x00"+why, struct{}{}); seen {
		return
	}
	a.log.WithFields(logrus.Fields{"criuGroup": key, "reason": why}).Warn("CRIU group restore: the capture is not used; cold start")
}

// recordNotUsedWhy is why parseCRIUGroup refuses a complete record d, ""
// for a record not complete or refused for another reason.
func recordNotUsedWhy(d map[string]string, now time.Time) string {
	if d["state"] != criuGroupStateComplete {
		return ""
	}
	if n, _ := strconv.Atoi(d["stalls"]); n >= criuGroupMaxStalls {
		return fmt.Sprintf("its restores stalled %d times (last: %s)", n, d["lastStall"])
	}
	if nodeRefusalsHold(d, now) {
		return fmt.Sprintf("%s restores were refused by their nodes (last: %s); cold until %s after %s", d[groupNodeRefusalsKey], d[groupLastNodeRefusalKey], criuGroupNodeRefusalHold, d[groupLastNodeRefusalAtKey])
	}
	return ""
}

// hasInstance reports whether the pod belongs to a workload instance: a
// Grove scaling group replica, a LeaderWorkerSet group or a controller. A
// bare pod is no instance.
func hasInstance(pod *corev1.Pod) bool {
	return groveInstance(pod) != "" || pod.Labels[lwsGroupKeyLabel] != "" || metav1.GetControllerOf(pod) != nil
}

// groveInstance identifies the pod's Grove scaling group replica, or "".
// Its pods have different controllers (one PodClique per role), so the
// controller does not identify the instance.
func groveInstance(pod *corev1.Pod) string {
	g, r := pod.Labels[webhook.GroveScalingGroupLabel], pod.Labels[webhook.GroveScalingGroupReplicaLabel]
	if g == "" || r == "" {
		return ""
	}
	return g + "/" + r
}

// sameInstance reports whether p belongs to leader's instance: the same
// Grove scaling group replica, else the same LeaderWorkerSet group, else
// the same controller.
func sameInstance(leader, p *corev1.Pod) bool {
	if g := groveInstance(leader); g != "" {
		return groveInstance(p) == g
	}
	if g := leader.Labels[lwsGroupKeyLabel]; g != "" {
		return p.Labels[lwsGroupKeyLabel] == g
	}
	lc, pc := metav1.GetControllerOf(leader), metav1.GetControllerOf(p)
	return lc != nil && pc != nil && lc.UID == pc.UID
}

// podRank returns the pod's rank and its instance's size as the webhook
// stamped them.
func podRank(pod *corev1.Pod, ordinalKey, sizeKey string) (ordinal, size int, ok bool) {
	o, err1 := strconv.Atoi(pod.Annotations[ordinalKey])
	s, err2 := strconv.Atoi(pod.Annotations[sizeKey])
	if err1 != nil || err2 != nil || s < 1 || o < 0 || o >= s {
		return 0, 0, false
	}
	return o, s, true
}

// instanceRanks returns the pods of leader's instance that pass keep, in
// rank order, or an error naming the first rank missing.
//
// The leader's rank is the leader itself. The replicas of a Deployment
// share its ReplicaSet as their controller and are each the one rank of
// an instance of one, so by controller and ordinal alone any replica
// would fill it, and a capture decided on one would dump another.
func instanceRanks(pods []corev1.Pod, leader *corev1.Pod, size int, ordinalKey, sizeKey string, keep func(*corev1.Pod) bool) ([]*corev1.Pod, error) {
	ranks := make([]*corev1.Pod, size)
	leaderRank, _, leaderRanked := podRank(leader, ordinalKey, sizeKey)
	for i := range pods {
		p := &pods[i]
		if p.DeletionTimestamp != nil || !groupMember(leader, p) || !keep(p) {
			continue
		}
		o, s, ok := podRank(p, ordinalKey, sizeKey)
		if !ok || s != size || ranks[o] != nil {
			continue
		}
		if leaderRanked && o == leaderRank && p.UID != leader.UID {
			continue
		}
		ranks[o] = p
	}
	for i, p := range ranks {
		if p == nil {
			return nil, fmt.Errorf("rank %d of %d is not ready", i, size)
		}
	}
	return ranks, nil
}

// gpuContainer is the first container that requests GPUs.
func gpuContainer(pod *corev1.Pod) string {
	for _, c := range pod.Spec.Containers {
		if _, ok := c.Resources.Limits["nvidia.com/gpu"]; ok {
			return c.Name
		}
	}
	return ""
}

// criuGroupCaptureLeader reports whether pod is rank 0 of a Ready instance
// that has not been captured from, and returns its cache URI.
func criuGroupCaptureLeader(pod *corev1.Pod) (uri string, size int, ok bool) {
	uri = criuURI(pod)
	if uri == "" || pod.DeletionTimestamp != nil || pod.Annotations[webhook.CRIURestoreAnnotation] != "" {
		return "", 0, false
	}
	o, s, isRank := podRank(pod, modelvolume.CacheOrdinalAnnotation, modelvolume.CacheGroupSizeAnnotation)
	if !isRank || o != 0 || !rootfsonly.IsPodReady(pod) || gpuContainer(pod) == "" || !hasInstance(pod) {
		return "", 0, false
	}
	return uri, s, true
}

// CaptureOptIn opts the pods whose Label has one of Values into the
// multi-pod instance capture, for workloads whose pod spec nvsnap does not
// own (an NVCF function's pods are built by NVCA). No Values opts in every
// pod carrying Label, whatever its value: every function of a cluster.
type CaptureOptIn struct {
	Label  string   `json:"label"`
	Values []string `json:"values"`
}

// captureOptedIn reports whether a multi-pod instance's rank 0 may be
// captured: annotated nvsnap.io/criu-capture, or matched by the agent's
// configured opt-ins.
func (a *Agent) captureOptedIn(pod *corev1.Pod) bool {
	return pod.Annotations[criuCaptureAnnotation] == "true" || a.optInMatches(pod.Labels)
}

// optInMatches reports whether labels match one of the configured opt-ins.
func (a *Agent) optInMatches(labels map[string]string) bool {
	for _, o := range a.config.CaptureOptIn {
		v, ok := labels[o.Label]
		if !ok {
			continue
		}
		if len(o.Values) == 0 {
			return true
		}
		for _, want := range o.Values {
			if v == want {
				return true
			}
		}
	}
	return false
}

// captureCandidate reports whether a pod without GPUs may be frozen by an
// instance capture (webhook.Mutator.CaptureCandidate): it is opted in
// itself (captureOptedIn), or its namespace is, by the configured opt-in
// labels or the label nvsnap.io/criu-capture=true. A capture freezes the
// companions of the instance it captures, the pods without GPUs of its
// namespace; a service of any other namespace never is.
func (a *Agent) captureCandidate(ctx context.Context, pod *corev1.Pod) bool {
	if a.captureOptedIn(pod) {
		return true
	}
	labels, err := a.namespaceLabels(ctx, pod.Namespace)
	if err != nil {
		a.log.WithError(err).WithField("namespace", pod.Namespace).
			Debug("capture candidate: namespace unreadable; the pod's probes stay as they are")
		return false
	}
	return labels[criuCaptureAnnotation] == "true" || a.optInMatches(labels)
}

// mayCaptureInstance reports whether pod may lead a capture of its
// instance once it is warm: criuGroupCaptureLeader's conditions that do
// not depend on its readiness, and the multi-pod opt-in.
func (c *criuAutoRestorer) mayCaptureInstance(pod *corev1.Pod) bool {
	if pod.Annotations[cacheURIAnnotation] == "" || pod.Annotations[webhook.CRIURestoreAnnotation] != "" {
		return false
	}
	o, size, isRank := podRank(pod, modelvolume.CacheOrdinalAnnotation, modelvolume.CacheGroupSizeAnnotation)
	if !isRank || o != 0 || gpuContainer(pod) == "" || !hasInstance(pod) {
		return false
	}
	return size == 1 || c.a.captureOptedIn(pod)
}

// considerGroupCapture starts the capture of pod's instance when pod is
// its leader and it is due. undecided is true while whether pod's
// instance is captured is not known yet: its capture runs or is waited
// for, or the pod is not warm yet. A pod held out of service for its
// capture (capturehold) is released once it is decided.
func (c *criuAutoRestorer) considerGroupCapture(ctx context.Context, pod *corev1.Pod) (undecided bool) {
	if pod.DeletionTimestamp != nil {
		return false
	}
	if pod.Annotations[webhook.FallbackReasonAnnotation] != "" {
		// Admitted to fall back (criu_fallback.go): its cachedir is
		// captured instead, and a CRIU placeholder would not have it.
		return false
	}
	if !c.mayCaptureInstance(pod) {
		// Never captured, whatever its readiness: decided now, so that a
		// pod that never becomes warm holds no other rank of its instance.
		return false
	}
	if why := c.a.driverGate(ctx); why != "" {
		// Admitted before the drivers changed (driver_gate.go): no CRIU
		// capture under these drivers.
		if _, logged := c.attempted.LoadOrStore("driver-gate/"+string(pod.UID), struct{}{}); !logged {
			c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "reason": why}).
				Info("CRIU group capture: skipped; the cluster's drivers keep CRIU from serving")
		}
		return false
	}
	if !rootfsonly.IsPodReady(pod) {
		return true // not warm yet: nothing is decided
	}
	if name := c.a.identityBlocksCapture(pod); name != "" && pod.Annotations[cacheURIAnnotation] != "" {
		if _, seen := c.attempted.LoadOrStore("identity/"+string(pod.UID), struct{}{}); !seen {
			c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "env": name}).
				Info("CRIU group capture: skipped; the pod names its own instance in its configuration, so a restore would run as the wrong instance (it starts from the caches)")
		}
		return false
	}
	uri, size, ok := criuGroupCaptureLeader(pod)
	if !ok || (size > 1 && !c.a.captureOptedIn(pod)) {
		return false
	}
	if _, done := c.captureDecided.Load(pod.UID); done {
		return false
	}
	if _, running := c.attempted.Load("capture/" + string(pod.UID)); running {
		// Its capture runs: the record it claimed says "capturing", which
		// below would read as captured by another.
		return true
	}
	if holdExpired(pod) {
		// Held longer than any capture takes, it is released into service
		// (capture_hold.go): a capture started now would stop it serving.
		c.captureDecided.Store(pod.UID, struct{}{})
		c.a.log.WithField("pod", pod.Namespace+"/"+pod.Name).
			Warn("CRIU group capture: skipped; the pod has been held past the hold limit and is released into service")
		return false
	}
	scope, err := c.a.criuGroupScope(ctx, pod.Namespace)
	if err != nil {
		c.a.log.WithError(err).WithField("namespace", pod.Namespace).Warn("CRIU group capture: cannot read the namespace's scope")
		return true // tried again on the pod's next event
	}
	if size == 1 {
		// One pod: its record is known now, so a captured configuration
		// is not waited on again.
		// Not when the record is an alias (a rank with companions: the
		// instance's own record decides) or of another process
		// configuration that may be replaced (captureGroup decides).
		base := criuGroupKeyDriver(uri, scope, c.a.keyDriver(ctx))
		if kubeDiscoveryRank(pod) || c.a.keepsDynamoIdentity(pod) {
			// An identity pool (identity_pool.go), of Kubernetes instance IDs
			// or of etcd leases (identity_etcd.go): a replica that started
			// cold because every slot was in use is captured into the next
			// one. One that started cold for another reason, while a slot
			// was free, is not: it would only fill the pool.
			if c.a.poolHasFreeSlot(ctx, pod.Namespace, base, pod) {
				return false
			}
			_, ok, perr := c.poolSlotForCapture(ctx, base, pod.Namespace, func(d map[string]string) bool {
				return replaceableRecord(d, time.Now()) && len(processConfigChanged(d, []*corev1.Pod{pod}, 1, nil)) > 0
			})
			if perr != nil {
				c.a.log.WithError(perr).WithField("pod", pod.Namespace+"/"+pod.Name).Info("CRIU group capture: cannot read the identity pool; tried again")
				return true // tried again on the pod's next event
			}
			if !ok {
				return false
			}
		} else if prev, err := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(base), metav1.GetOptions{}); err == nil {
			again, rerr := c.groupRecaptures(ctx, prev.Data, pod.Namespace)
			if rerr != nil {
				c.a.log.WithError(rerr).WithField("pod", pod.Namespace+"/"+pod.Name).Info("CRIU group capture: cannot read the namespace for the record's refusal; tried again")
				return true // tried again on the pod's next event
			}
			// Not a refusal this agent wrote whose write it never
			// confirmed: captureGroup finishes it (observes it once).
			if !again && prev.Data["state"] != criuGroupStateAlias && c.unconfirmedRefusal(base, prev.Data) == "" &&
				(!replaceableRecord(prev.Data, time.Now()) || len(processConfigChanged(prev.Data, []*corev1.Pod{pod}, 1, nil)) == 0) {
				return false
			}
		}
	}
	if _, busy := c.attempted.LoadOrStore("capture/"+string(pod.UID), struct{}{}); busy {
		return true // its capture runs
	}
	go func() {
		retry := c.captureGroup(ctx, pod, scope, size)
		if retry {
			// Not ready yet: a later event of the pod tries again.
			c.attempted.Delete("capture/" + string(pod.UID))
			return
		}
		// Captured (its pods are gone, replaced by its restore), failed
		// or refused: what holds the instance out of service is over.
		c.captureDecided.Store(pod.UID, struct{}{})
		c.releaseInstanceHold(context.WithoutCancel(ctx), pod, "CaptureSettled", "the instance's capture is over or does not apply")
	}()
	return true
}

// sharedCompanionsBlockCapture reports whether leader's instance must not
// be captured now because its namespace's Grove instances share their
// companions (skip), and whether to try again later (again): when their
// count cannot be read yet.
func (c *criuAutoRestorer) sharedCompanionsBlockCapture(ctx context.Context, leader *corev1.Pod, pods []corev1.Pod, log *logrus.Entry) (again, skip bool) {
	why, err := c.a.sharedCompanionsReason(ctx, leader, pods)
	if err != nil {
		log.WithError(err).Info("CRIU group capture: waiting to read the namespace's scaling groups")
		return true, true
	}
	if why != "" {
		log.WithField("reason", why).Info("CRIU group capture: skipped; the instance starts from the caches")
		return false, true
	}
	return false, false
}

// captureGroup captures leader's instance. retry is true when the
// instance was not ready for it yet.
func (c *criuAutoRestorer) captureGroup(ctx context.Context, leader *corev1.Pod, scope string, size int) (retry bool) {
	a := c.a
	log := a.log.WithFields(logrus.Fields{"pod": leader.Namespace + "/" + leader.Name, "size": size})
	cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
	// One read of the drivers for the gate and for every key and record
	// of this capture.
	view := a.clusterDriver(ctx)
	if why := view.Gate(a.criuMinDriverMajor()); why != "" {
		log.WithField("reason", why).Info("CRIU group capture: skipped; the cluster's drivers keep CRIU from serving")
		return false
	}
	drv := view.Major()
	select {
	case <-ctx.Done():
		return false
	case <-time.After(groupWarmupWait):
	}
	pods, err := a.kubeClient.CoreV1().Pods(leader.Namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		log.WithError(err).Warn("CRIU group capture: cannot list the instance's pods")
		return true
	}
	again, skip, alone := c.sharedBlocksCapture(ctx, leader, pods.Items, log)
	if skip {
		return again
	}
	// A rank the webhook never mutated is never one of the instance's ranks
	// below: say so once, rather than wait for it as "not ready"
	// (missed_ranks.go). Its replacement is admitted anew, so the capture
	// is tried again on a later event.
	if c.considerMissed(pods.Items, leader, size, log) {
		// Not captured while that rank runs, however long: the instance
		// serves meanwhile. A later attempt finds it serving and is
		// skipped (holdForCapture).
		c.releaseInstanceHold(context.WithoutCancel(ctx), leader, "NotCaptured", "a rank of the instance was admitted without nvsnap; it is not captured")
		return true
	}
	// The ranks need not share one configuration: a Grove leader and its
	// workers come from different templates. Pods of one template must.
	ranks, err := instanceRanks(pods.Items, leader, size, modelvolume.CacheOrdinalAnnotation, modelvolume.CacheGroupSizeAnnotation, func(p *corev1.Pod) bool {
		return p.Annotations[cacheURIAnnotation] != "" && p.Annotations[webhook.CRIURestoreAnnotation] == "" && rootfsonly.IsPodReady(p)
	})
	if err == nil {
		err = ranksAgreePerTemplate(ranks)
	}
	if err != nil {
		log.WithError(err).Info("CRIU group capture: waiting for the whole instance")
		return true
	}
	for _, r := range ranks {
		if name := a.identityBlocksCapture(r); name != "" {
			log.WithFields(logrus.Fields{"rank": r.Name, "env": name}).Info("CRIU group capture: skipped; a rank names its own instance in its configuration")
			return false
		}
	}
	var companions []*corev1.Pod
	var companionContainers map[string]string
	if !alone {
		// Captured alone with its identity, the instance takes none of
		// what its namespace shares (identity_etcd.go).
		companions, companionContainers, err = a.discoverCompanions(ctx, ranks, log)
	}
	if errors.Is(err, errAgentNotYet) {
		// As agentsSettled below: an agent rollout ends. Bounded: an agent
		// that does not come (a node it cannot run on for a reason the
		// placement does not show) must not hold the instance.
		first, _ := c.agentWaitSince.LoadOrStore(leader.UID, time.Now())
		if time.Since(first.(time.Time)) < agentArrivalWait {
			log.WithError(err).Info("CRIU group capture: waiting for the node agents to settle")
			return true
		}
		c.observeRefusal(ctx, "", leader, len(ranks), fmt.Sprintf("no nvsnap agent came after %s: %v", agentArrivalWait, err), log)
		return false
	}
	c.agentWaitSince.Delete(leader.UID)
	var noAgent *companionWithoutAgentError
	if errors.As(err, &noAgent) {
		// Decided before anything waits on that node's agent, which does
		// not exist, so the instance's held pods serve at once. Counted
		// for this instance only: no record.
		c.observeRefusal(ctx, "", leader, len(ranks), noAgent.Error(), log)
		return false
	}
	if err != nil {
		// Labelled by the ranks' configuration: the instance's own key
		// takes its companions too.
		return c.companionsUnknown(ctx, criuGroupKeyDriver(instanceConfigURI(ranks), scope, drv), leader, len(ranks), err, log)
	}
	c.companionFailures.Delete(leader.UID)
	why, err := a.kubeSharedCompanions(ctx, leader, pods.Items, len(companions) > 0)
	if err == nil && why == "" {
		why, err = a.replicasShareCompanions(ctx, leader, pods.Items, lonePod(leader), len(companions) > 0, false)
	}
	if err != nil {
		// Not read (a controller, the namespace's pods): tried again on the
		// pod's next event, as the check before the hold does.
		log.WithError(err).Info("CRIU group capture: waiting to read the namespace's pods")
		return true
	}
	if why != "" {
		log.WithField("reason", why).Info("CRIU group capture: skipped; the instance starts from the caches")
		return false
	}
	for _, r := range ranks {
		// A rank that registers through Kubernetes has no etcd: its
		// registration is kept with the capture (kube_discovery.go).
		if webhook.DynamoComponent(r) && !kubeDiscoveryRank(r) && len(companions) == 0 && !alone {
			if alone = c.identityAlone(ranks, "a Dynamo rank is connected to no etcd or NATS of its namespace", log); alone {
				break
			}
			log.WithField("rank", r.Name).Warn("CRIU group capture: skipped; a Dynamo rank is connected to no etcd or NATS of its namespace to capture with it")
			return false
		}
	}
	var identity *capturedIdentity
	if alone {
		// Read before the freeze, while the worker holds its lease.
		var why string
		if identity, why = c.captureIdentity(ctx, leader, ranks); identity == nil {
			observeIdentity(identityCaptureRefused)
			log.WithField("reason", why).Warn("CRIU group capture: skipped; the worker's etcd identity cannot be read")
			return false
		}
	} else {
		// A rank that names its own instance was let through only for an
		// identity capture (identityBlocksCapture); without one it is
		// refused as before.
		for _, r := range ranks {
			if name := a.ownInstanceBlocks(r); name != "" {
				log.WithFields(logrus.Fields{"rank": r.Name, "env": name}).Info("CRIU group capture: skipped; a rank names its own instance in its configuration, and is not captured with its etcd identity")
				return false
			}
		}
	}
	uris := make([]string, 0, len(ranks)+len(companions))
	for _, r := range ranks {
		uris = append(uris, criuURI(r))
	}
	for _, p := range companions {
		// The identity its replacement is admitted by: the stamp admission
		// left, else (pods admitted before the stamp) its spec re-hashed.
		u, ok := p.Annotations[webhook.AdmittedConfigAnnotation], p.Annotations[webhook.AdmittedConfigAnnotation] != ""
		if !ok {
			u, ok = a.specCacheURI(p)
		}
		if !ok {
			log.WithField("companion", p.Name).Warn("CRIU group capture: skipped; no configuration for a companion")
			return false
		}
		uris = append(uris, u)
	}
	key := criuGroupKeyDriver(instanceConfigURIOf(uris), scope, drv)
	// A record of another process configuration (a redeploy gave the
	// workers a new DYN_NAMESPACE_WORKER_SUFFIX, which the key leaves out)
	// is one admission never restores this instance from: it is replaced,
	// or the configuration would start cold for good.
	members0 := append(append([]*corev1.Pod{}, ranks...), companions...)
	reconfigured := func(data map[string]string) bool {
		return len(processConfigChanged(data, members0, len(ranks), companionContainers)) > 0
	}
	// One worker that keeps its identity: registered through Kubernetes, or
	// captured alone with its etcd lease (alone).
	pooled := len(ranks) == 1 && len(companions) == 0 && (kubeDiscoveryRank(ranks[0]) || alone)
	if pooled {
		// Into the identity pool's next slot (identity_pool.go).
		slot, ok, perr := c.poolSlotForCapture(ctx, key, leader.Namespace, func(d map[string]string) bool {
			return replaceableRecord(d, time.Now()) && reconfigured(d)
		})
		if perr != nil {
			log.WithError(perr).WithField("criuGroup", key).Info("CRIU group capture: cannot read the identity pool; tried again")
			return true
		}
		if !ok {
			log.WithField("criuGroup", key).Info("CRIU group capture: skipped; the configuration's identity pool is full")
			return false
		}
		key = slot
	}
	log = log.WithField("criuGroup", key)
	// A record that this instance may not capture again: the
	// configuration is captured, being captured, or out of attempts.
	prev, gerr := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	settled := gerr == nil
	if settled {
		again, rerr := c.groupRecaptures(ctx, prev.Data, leader.Namespace)
		if rerr != nil {
			log.WithError(rerr).Info("CRIU group capture: cannot read the namespace for the record's refusal; tried again")
			return true
		}
		settled = !again
	}
	if settled {
		if changed := processConfigChanged(prev.Data, members0, len(ranks), companionContainers); len(changed) > 0 && replaceableRecord(prev.Data, time.Now()) {
			log.WithFields(logrus.Fields{"state": prev.Data["state"], "changed": changed[0]}).
				Info("CRIU group capture: the configuration's record is of another process configuration, which no pod of this one restores from; capturing again")
		} else {
			if uid := c.unconfirmedRefusal(key, prev.Data); uid != "" {
				// A refusal this agent wrote, its write's reply and its
				// readback both lost: finished as any retry of it
				// (recordRefusal), so it is observed once, its event and
				// summary included, rather than settled unobserved.
				if rerr := c.recordRefusal(ctx, key, scope, drv, uris, len(ranks), leader, uid, prev.Data["reason"], log); rerr != nil {
					log.WithError(rerr).Warn("CRIU group capture: cannot finish recording the preflight's refusal; tried again")
					return true
				}
			}
			if aerr := c.groupAliases(ctx, key, scope, drv, uris, len(ranks), log); aerr != nil && isRefusal(prev.Data) {
				// A refusal's alias not known written may still lead a
				// member's configuration to an older record, which
				// restores where the refusal says fall back: tried again,
				// as a refusal write that failed is (recordRefusal).
				return true
			}
			log.WithFields(logrus.Fields{"state": prev.Data["state"], "captures": prev.Data["captures"], "source": prev.Data["source"]}).
				Info("CRIU group capture: skipped; the configuration's record says it is captured, being captured, or out of attempts")
			return false
		}
	}
	for _, r := range ranks {
		if !a.gpushareEnabledFor(r) {
			// Without the library a GPU checkpoint goes through the CUDA
			// plugin: the whole GPU memory into the image, the engine paused
			// for minutes. Instances are captured under gpushare only.
			log.WithField("rank", r.Name).Info("CRIU group capture: skipped; the instance does not run under gpushare")
			return false
		}
	}
	if err := instanceCoversEngine(ranks); err != nil {
		// Part of an engine: pausing it would stall the rest.
		log.WithError(err).Warn("CRIU group capture: skipped; the instance is not the whole engine")
		return false
	}
	members := append(append([]*corev1.Pod{}, ranks...), companions...)
	if ferr := freezeTolerated(members, a.config.Webhook.CaptureLivenessBudget); ferr != nil {
		// Capturing it would take down the instance it captures.
		log.WithError(ferr).Warn("CRIU group capture: skipped; the instance would not outlast its capture's freeze")
		return false
	}
	if serr := a.agentsSettled(ctx, members); serr != nil {
		// A rollout of the agents restarts them one by one; a member
		// whose agent restarts fails the capture, and the instance,
		// stopped for it, restarts cold.
		log.WithError(serr).Info("CRIU group capture: waiting for the node agents to settle")
		return true
	}
	// The namespace the preflight runs in, by its UID read now: a refusal
	// is written for that namespace only (recordRefusal), not for one
	// recreated under its name while the preflight runs.
	nsUID, uerr := a.namespaceUID(ctx, leader.Namespace)
	if uerr != nil {
		log.WithError(uerr).Info("CRIU group capture: cannot read the namespace; tried again")
		return true
	}
	// Everything that would fail the capture, found before it is claimed:
	// a capture that fails stops the instance and uses an attempt.
	findings := a.capturePreflight(withCaptureIntent(ctx), ranks, companions, companionContainers, log)
	for _, f := range findings {
		fl := log.WithFields(logrus.Fields{"member": f.Pod, "container": f.Container, "check": f.Check, "severity": f.Severity})
		if f.Severity == preflightInfo {
			fl.Info("CRIU group capture preflight: " + f.Detail)
		} else {
			fl.Warn("CRIU group capture preflight: " + f.Detail)
		}
	}
	if b := blocking(findings); len(b) > 0 {
		if c.companionBundlesPending(leader, companions, b, time.Now()) {
			log.Info("CRIU group capture: waiting for a companion's node bundle to be fetched and mounted on its node")
			return true
		}
		log.WithField("blocking", len(b)).Warn("CRIU group capture: skipped; the preflight found what would fail it")
		if why := configurationRefusal(b); why != "" {
			if rerr := c.recordRefusal(ctx, key, scope, drv, uris, len(ranks), leader, nsUID, why, log); rerr != nil {
				// Nothing is settled: unrecorded, the refusal would leave
				// the configuration admitted for CRIU in this namespace,
				// not falling back, and the leader decided for good.
				log.WithError(rerr).Warn("CRIU group capture: cannot record the preflight's refusal; tried again")
				return true
			}
		}
		return false
	}
	// Read while the ranks serve: their restore writes them again
	// (kube_discovery.go).
	registrations, rerr := a.recordRegistrations(ctx, ranks)
	if rerr != nil {
		log.WithError(rerr).Warn("CRIU group capture: skipped; cannot keep a rank's Kubernetes registration for its restore")
		return false
	}
	// Again just before the instance is held: the namespace's scaling
	// groups may have grown while the instance warmed up.
	if again, skip := c.sharedRecheck(ctx, leader, alone, log); skip {
		return again
	}
	why, err = a.kubeSharedCompanions(ctx, leader, nil, len(companions) > 0)
	if err == nil && why == "" {
		why, err = a.replicasShareCompanions(ctx, leader, nil, lonePod(leader), len(companions) > 0, false)
	}
	if err != nil {
		log.WithError(err).Info("CRIU group capture: waiting to read the namespace's pods")
		return true
	} else if why != "" {
		log.WithField("reason", why).Info("CRIU group capture: skipped; the instance starts from the caches")
		return false
	}
	// Held for the capture before it is claimed: a member already
	// released into service (its hold expired) is not stopped for it.
	serves, starts, herr := c.holdForCapture(ctx, members, log)
	if serves != "" {
		log.WithField("member", serves).Warn("CRIU group capture: skipped; a member of the instance already serves")
		c.unholdForCapture(ctx, members, log)
		return false
	} else if herr != nil {
		log.WithError(herr).Info("CRIU group capture: cannot hold the instance for its capture; tried again")
		// The members it marked before the failure did not start a
		// capture either.
		c.unholdForCapture(ctx, members, log)
		return true
	}
	record, err := c.claimGroupRecord(ctx, key, drv, leader, len(uris), reconfigured)
	if err != nil {
		log.WithError(err).Warn("CRIU group capture: cannot claim the group record")
		// Not captured yet: the members are held as before, by the limit
		// since they became warm, not by a capture that did not start.
		c.unholdForCapture(ctx, members, log)
		return true
	}
	if record == nil {
		if pooled {
			// Another replica took this slot at the same moment (replicas
			// that start together pick the same free slot): this one tries
			// again on its next event, which picks the next slot.
			log.Info("CRIU group capture: another replica took this identity-pool slot; trying the next")
			// As for a claim that failed: this attempt did not start its
			// capture, so the members are held as before, not as captured.
			c.unholdForCapture(ctx, members, log)
			return true
		}
		return false // another agent captures it
	}
	// The members' process configurations, now: a capture that then fails
	// still says which configuration failed, so the next instance of it
	// is not taken for another configuration's (processConfigChanged reads
	// a record without them as unchanged).
	// In the local snapshot too: the failure path persists record.Data.
	startedAt := record.Data["startedAt"]
	recordMemberConfigs(record.Data, members, len(ranks), companionContainers)
	if err := c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		if d["state"] != criuGroupStateCapturing || d["startedAt"] != startedAt {
			return false
		}
		recordMemberConfigs(d, members, len(ranks), companionContainers)
		return true
	}); err != nil {
		log.WithError(err).Warn("CRIU group capture: cannot record the members' process configurations at the claim")
	}

	log.Info("CRIU group capture: instance ready; checkpointing it")
	// The Services that lead to the instance's pods, read while it serves:
	// once the capture holds the pods, their readiness probes fail and the
	// Services no longer list them, so read after the dump they lead
	// nowhere, and the restore closes every connection through them (seen
	// 2026-10-17: the ranks' etcd and NATS connections, and a worker that
	// shut down when its etcd lease could not reconnect).
	aliases := c.a.instanceServiceAliases(ctx, members)
	cctx, cancel := context.WithTimeout(ctx, criuGroupCaptureTimeout)
	defer cancel()
	if identity != nil {
		cctx = withPeerReset(withIdentityCheck(cctx, identity), memberAddresses(members))
	}
	t0 := time.Now()
	// Read while the ranks run: a capture stops them.
	entrypoints := make([]string, len(ranks))
	for i, r := range ranks {
		if entry := c.a.containerColdEntrypoint(ctx, r.Namespace, r.Name, gpuContainer(r)); len(entry) > 0 {
			if b, jerr := json.Marshal(entry); jerr == nil {
				entrypoints[i] = string(b)
			}
		}
	}
	results, stopped, err := c.checkpointInstance(cctx, ranks, companions, companionContainers, log)
	data := record.Data
	if err != nil {
		log.WithError(err).Error("CRIU group capture failed; this configuration starts fresh")
		data["state"], data["reason"] = criuGroupStateFailed, truncate(err.Error(), groupReasonMax)
	} else {
		// The dump stopped the instance for good. Its replacements restore
		// from the capture, which verifies it: until then, only they may.
		data["state"], data["sourceNamespace"] = criuGroupStateVerifying, leader.Namespace
		for i, r := range results {
			data[fmt.Sprintf("checkpoint.%d", i)] = r.CheckpointID
			data[fmt.Sprintf("node.%d", i)] = members[i].Spec.NodeName
			if id := webhook.PodBundleID(members[i]); id != "" {
				data[fmt.Sprintf("bundle.%d", i)] = id
			}
			if i >= len(ranks) {
				data[fmt.Sprintf("companion.%d", i)] = "true"
				data[fmt.Sprintf("container.%d", i)] = companionContainers[members[i].Name]
				recordProcessConfig(data, i, members[i], companionContainers[members[i].Name], len(members))
			} else {
				recordRank(data, i, members[i], entrypoints[i], len(members))
			}
		}
		if c.a.gpushareEnabledFor(ranks[0]) {
			data["gpushare"] = "true"
		}
		recordUnusedVolumes(data, members, len(ranks), companionContainers, results, log)
		if aliases != "" {
			data["serviceAddrs"] = aliases
		}
		if identity != nil {
			if ierr := identity.write(data); ierr != nil {
				log.WithError(ierr).Error("CRIU group capture: cannot record the worker's etcd identity")
			} else {
				data[identityNamespaceKey] = leader.Namespace
				observeIdentity(identityCaptured)
			}
		}
		for k, v := range registrations {
			data[k] = v
		}
		log.WithField("duration", time.Since(t0).Round(time.Second).String()).Info("CRIU group capture: recorded; the instance restores from it to verify it")
	}
	c.observeGroupCapture(ctx, key, leader, len(ranks), len(members), err, time.Since(t0), log)
	// A failed capture that stopped the instance replaces its pods.
	replaceStopped := err != nil && (stopped || sourceMustBeReplacedText(err.Error()))
	c.commitCapture(context.WithoutCancel(ctx), key, record.Data["startedAt"], data, members, starts, replaceStopped, func() {
		c.writeGroupAliases(context.WithoutCancel(ctx), key, scope, drv, uris, len(ranks), log)
		nodes := make([]string, len(members))
		for i, m := range members {
			nodes[i] = m.Spec.NodeName
		}
		// Off the capture's path: the replacements' restore starts now.
		go c.a.spreadSmallCheckpoints(context.WithoutCancel(ctx), results, nodes, log)
	}, log)
	return false
}

// commitCapture writes data, a capture's outcome, over group record key,
// unless another capture took the record over since this one claimed it
// (started). A capture to verify (data's state verifying) whose outcome
// was written then has published run, and its pods, dumped and gone,
// deleted: listed as leaving first, so their replacements are admitted as
// the restore's placeholders (or cold, without the record).
//
// An outcome not written (the record taken over, or unwritable) is not
// published, and lists nothing: a newer capture's list stays. Its pods
// were stopped by the dump all the same, so they are deleted, and their
// controllers replace them, cold.
//
// A failed capture that stopped its instance (replaceStopped) has its pods
// deleted first, without listing them: rather than resume a stopped
// instance, its controllers replace every pod of it, cold.
func (c *criuAutoRestorer) commitCapture(ctx context.Context, key, started string, data map[string]string, members []*corev1.Pod, starts holdStarts, replaceStopped bool, published func(), log *logrus.Entry) {
	if replaceStopped {
		log.Error("CRIU group capture: the instance was stopped for it; replacing its pods, which start fresh")
		metrics.CountHarm(metrics.HarmSourceReplaced)
		// No key: the record is not being verified, so no replacement of
		// theirs restores and nothing is listed; a read of it would only
		// hold the stopped pods back. Not captured: its holds are not
		// counted (source_replaced harm).
		c.deleteInstance(ctx, "", "", members, nil, log)
	}
	written := false
	if uerr := c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		written = false
		if d["state"] != criuGroupStateCapturing || d["startedAt"] != started {
			return false // another capture took the record over
		}
		for k := range d {
			delete(d, k)
		}
		for k, v := range data {
			d[k] = v
		}
		written = true
		return true
	}); uerr != nil {
		written = false
		log.WithError(uerr).Error("CRIU group capture: cannot update the group record")
	} else if !written {
		log.Warn("CRIU group capture: another capture took the group record over; this one is not recorded")
	}
	if data["state"] != criuGroupStateVerifying {
		return
	}
	// Captured and recorded: the members' holds end as their deletes are
	// accepted (deleteInstance counts each then).
	if !written {
		log.Warn("CRIU group capture: deleting the captured pods unlisted; their replacements start fresh")
		if !replaceStopped {
			// Stopped by a dump nothing restores from: replaced cold.
			metrics.CountHarm(metrics.HarmSourceReplaced)
		}
		// Replaced cold, not restored: source_replaced harm, not a
		// captured hold.
		c.deleteInstance(ctx, "", "", members, nil, log)
		return
	}
	published()
	c.deleteInstance(ctx, key, started, members, starts, log)
}

// companionMaxFailures bounds the attempts to tell an instance's
// companions: each follows the last by a pod event and criuGroupWarmup.
const companionMaxFailures = 5

// companionsUnknown handles an instance whose companions could not be
// told (err): a node's agent that did not answer, a pod that was
// restarting. Such a failure passes, so the capture is tried again on a
// later event of the leader (again true); one that keeps failing is
// counted as a refusal, with its reason, in the metric, the summary line
// and an event on the pod, rather than leave the instance uncaptured with
// nothing but a log line to say so. No record is written: without its
// companions the instance's configuration, its record's key, is not known.
func (c *criuAutoRestorer) companionsUnknown(ctx context.Context, key string, leader *corev1.Pod, ranks int, err error, log *logrus.Entry) (again bool) {
	n := 1
	if v, ok := c.companionFailures.Load(leader.UID); ok {
		n = v.(int) + 1
	}
	c.companionFailures.Store(leader.UID, n)
	if n < companionMaxFailures {
		log.WithError(err).WithField("attempt", n).Warn("CRIU group capture: the instance's companions cannot be told yet; trying again")
		return true
	}
	c.companionFailures.Delete(leader.UID)
	why := fmt.Sprintf("a companion of the instance cannot be captured (%d attempts): %v", n, err)
	log.WithError(err).Warn("CRIU group capture: skipped; " + why)
	c.observeRefusal(ctx, key, leader, ranks, why, log)
	return false
}

// deleteMember is Agent.deletePodRetrying for deleteInstance; tests stub it.
var deleteMember = (*Agent).deletePodRetrying

// deleteInstance deletes the pods of a captured instance so its
// controllers replace them.
//
// A replacement is admitted as its rank's restore placeholder only when no
// other pod of the instance runs (criuGroupAdmits, criuCompanionAdmits),
// and a rank's controller can recreate it, and its replacement be
// admitted, before the API server accepts a sibling's delete. So before
// the first delete, the members are listed as leaving on the record their
// replacements restore from (key, when it is being verified by the
// capture claimed at started): admission
// takes a listed pod for leaving whether or not its delete is visible yet.
// Members not listed (the record could not be written) are deleted all the
// same; a replacement admitted beside one starts cold.
//
// Every member's delete is then issued at once, each retried on its own,
// so the listed pods are gone soon after they are listed.
//
// A captured instance's holds (starts, nil for an instance not captured)
// end as each member's delete is accepted, and are counted then
// (nvsnap_capture_hold_seconds{outcome="captured"}): one whose delete
// fails is still held, and is counted when its hold is released.
func (c *criuAutoRestorer) deleteInstance(ctx context.Context, key, started string, members []*corev1.Pod, starts holdStarts, log *logrus.Entry) {
	c.listLeaving(ctx, key, started, members, log)
	var wg sync.WaitGroup
	for _, p := range members {
		wg.Add(1)
		go func(p *corev1.Pod) {
			defer wg.Done()
			if err := deleteMember(c.a, ctx, p.Namespace, p.Name, p.UID); err != nil {
				log.WithError(err).WithField("pod", p.Name).Error("CRIU group capture: cannot delete a pod of the captured instance")
				return
			}
			observeCapturedHold(starts, p)
		}(p)
	}
	wg.Wait()
}

// listLeaving lists members as leaving on group record key
// (groupLeavingKey), only when the record is being verified by the capture
// claimed at started: the capture the members' replacements restore from.
// Any other record, or a newer capture's, restores no replacement of
// theirs, and is left as it is.
func (c *criuAutoRestorer) listLeaving(ctx context.Context, key, started string, members []*corev1.Pod, log *logrus.Entry) {
	if key == "" || started == "" {
		return
	}
	uids := make([]string, 0, len(members))
	for _, p := range members {
		if p.UID != "" {
			uids = append(uids, string(p.UID))
		}
	}
	if err := c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		if d["state"] != criuGroupStateVerifying || d["startedAt"] != started || len(uids) == 0 {
			return false
		}
		d[groupLeavingKey], d[groupLeavingAtKey] = strings.Join(uids, ","), time.Now().UTC().Format(time.RFC3339)
		return true
	}); err != nil {
		log.WithError(err).Warn("CRIU group capture: cannot list the instance's pods as leaving on the group record; a replacement admitted before a sibling's delete starts cold")
	}
}

// instanceConfigURI is the configuration of an instance: its ranks' shared
// configuration, or, when they differ, one derived from all of them in rank
// order.
// criuURI is the configuration pod's CRIU records are keyed by: its cache
// URI qualified by its role (webhook.CRIUURI).
func criuURI(pod *corev1.Pod) string {
	return webhook.CRIUURI(pod.Annotations[cacheURIAnnotation], pod)
}

func instanceConfigURI(ranks []*corev1.Pod) string {
	uris := make([]string, len(ranks))
	for i, r := range ranks {
		uris[i] = criuURI(r)
	}
	return instanceConfigURIOf(uris)
}

// instanceConfigURIOf is instanceConfigURI of the members' configurations
// in slot order.
func instanceConfigURIOf(uris []string) string {
	if instanceUniform(uris) {
		return uris[0]
	}
	sum := sha256.Sum256([]byte(strings.Join(uris, "\n")))
	return "cache://group-" + hex.EncodeToString(sum[:16])
}

func instanceUniform(uris []string) bool {
	for _, u := range uris {
		if u != uris[0] {
			return false
		}
	}
	return true
}

// ranksAgreePerTemplate refuses an instance whose pods of one template
// (one controller) differ in configuration: a rollout in progress, which a
// capture must not mix.
func ranksAgreePerTemplate(ranks []*corev1.Pod) error {
	seen := map[types.UID]*corev1.Pod{}
	for _, r := range ranks {
		ctrl := metav1.GetControllerOf(r)
		if ctrl == nil {
			continue
		}
		if prev, ok := seen[ctrl.UID]; ok && prev.Annotations[cacheURIAnnotation] != r.Annotations[cacheURIAnnotation] {
			return fmt.Errorf("pods %s and %s of %s %s differ in configuration (a rollout in progress)", prev.Name, r.Name, ctrl.Kind, ctrl.Name)
		}
		seen[ctrl.UID] = r
	}
	return nil
}

// writeGroupAliases lets each rank of an instance whose ranks differ in
// configuration find the instance's record from its own configuration, as
// admission looks it up. A real record already under a rank's key (a
// uniform instance of that configuration) is left alone.
func (c *criuAutoRestorer) writeGroupAliases(ctx context.Context, key, scope string, drv int, uris []string, ranks int, log *logrus.Entry) {
	_ = c.groupAliases(ctx, key, scope, drv, uris, ranks, log)
}

// groupAliases is writeGroupAliases, with the writes that failed (each
// logged) as its error.
func (c *criuAutoRestorer) groupAliases(ctx context.Context, key, scope string, drv int, uris []string, ranks int, log *logrus.Entry) error {
	var errs []error
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	// A companion is admitted by its own configuration alone: its alias
	// names its slot, or the slots of every companion of that
	// configuration (replicas of one template), which are
	// interchangeable.
	slots := map[string][]string{}
	for i := ranks; i < len(uris); i++ {
		slots[uris[i]] = append(slots[uris[i]], strconv.Itoa(i))
	}
	done := map[string]bool{key: true}
	for i, uri := range uris {
		akey := criuGroupKeyDriver(uri, scope, drv)
		if done[akey] {
			continue
		}
		done[akey] = true
		data := map[string]string{"state": criuGroupStateAlias, "alias": key}
		if i >= ranks {
			data["slots"] = strings.Join(slots[uri], ",")
			if len(slots[uri]) == 1 {
				data["slot"] = slots[uri][0] // for agents that read one slot
			}
		}
		alias := &corev1.ConfigMap{
			ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(akey), Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap"}},
			Data:       data,
		}
		_, err := cms.Create(ctx, alias, metav1.CreateOptions{})
		if apierrors.IsAlreadyExists(err) {
			// An alias already there may lead elsewhere (an earlier
			// instance's record): unread, it is not written.
			prev, gerr := cms.Get(ctx, alias.Name, metav1.GetOptions{})
			switch {
			case gerr != nil:
				err = gerr
			case prev.Data["state"] != criuGroupStateAlias ||
				(prev.Data["alias"] == key && prev.Data["slot"] == data["slot"] && prev.Data["slots"] == data["slots"]):
				continue
			default:
				prev.Data = data
				_, err = cms.Update(ctx, prev, metav1.UpdateOptions{})
			}
		}
		if err != nil {
			errs = append(errs, err)
			log.WithError(err).WithField("slot", i).Warn("CRIU group capture: cannot record a member's alias; it will start cold")
		}
	}
	return errors.Join(errs...)
}

// criuGroupRecaptures reports whether a group record lets its
// configuration be captured again by an agent running node bundle
// version bundle: its capture failed under another bundle version, or its
// restore failed, and attempts remain; or its capture stopped without
// finishing.
func criuGroupRecaptures(data map[string]string, now time.Time, bundle string) bool {
	n, _ := strconv.Atoi(data["captures"])
	switch data["state"] {
	case criuGroupStateFailed, criuGroupStateGPUShareFailed:
		return n < criuGroupMaxCaptures && data[groupAgentBundleKey] != bundle
	case criuGroupStateRestoreFailed:
		return n < criuGroupMaxCaptures
	case criuGroupStateVerifying:
		// Its own instance never got to restore from it.
		stalls, _ := strconv.Atoi(data["stalls"])
		return n < criuGroupMaxCaptures && stalls >= criuGroupMaxStalls
	case criuGroupStateCapturing:
		started, err := time.Parse(time.RFC3339, data["startedAt"])
		return n < criuGroupMaxCaptures && (err != nil || now.Sub(started) > criuGroupCaptureTimeout+10*time.Minute)
	}
	return false
}

// groupRecaptures is criuGroupRecaptures for an instance of namespace ns
// ("" when not known), with the facts the record cannot hold.
//
// Whether the namespace of a capture being verified still exists. Only
// that namespace restores from such a capture, so once it is gone (the
// function undeployed, or scaled to zero, before a restore of it had
// served) the capture can never be verified or retried there, and the
// configuration would start cold for good. The next Ready instance
// captures it anew instead.
//
// Whether a preflight refusal is not of namespace ns under this bundle
// (refusedIn): a namespace it did not refuse is preflighted again,
// whatever attempts are left, since a refusal froze nothing. One it
// refused is not, so each namespace is preflighted at most once per
// bundle; there, the configuration falls back (criuFallbackReason). The
// namespace is told by its UID, read from the API server: err when it
// cannot be read, and nothing may be decided on the record.
func (c *criuAutoRestorer) groupRecaptures(ctx context.Context, data map[string]string, ns string) (bool, error) {
	bundle := c.a.currentBundle()
	if criuGroupRecaptures(data, time.Now(), bundle) {
		return true, nil
	}
	if isRefusal(data) {
		if ns == "" {
			return false, nil
		}
		uid, err := c.a.namespaceUID(ctx, ns)
		if err != nil {
			return false, err
		}
		return !refusedIn(data, uid, bundle), nil
	}
	if data["state"] != criuGroupStateVerifying || data["sourceNamespace"] == "" {
		return false, nil
	}
	if n, _ := strconv.Atoi(data["captures"]); n >= criuGroupMaxCaptures {
		return false, nil
	}
	return c.namespaceGone(ctx, data["sourceNamespace"]), nil
}

// namespaceGone reports a namespace that no longer exists or is being
// deleted. Any other error reads as present: a record is only given up on
// what is known.
func (c *criuAutoRestorer) namespaceGone(ctx context.Context, name string) bool {
	ns, err := c.a.kubeClient.CoreV1().Namespaces().Get(ctx, name, metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return true
	}
	return err == nil && ns.DeletionTimestamp != nil
}

// claimGroupRecord makes the agent the capturer of key: it creates the
// record, or takes over one that may be captured again. It returns nil
// when another agent holds it.
//
// replaceIf, when given, also lets it take over a record that may not be
// captured again but is of another process configuration than the
// instance's (replaceableRecord): that configuration's attempts start over.
func (c *criuAutoRestorer) claimGroupRecord(ctx context.Context, key string, drv int, leader *corev1.Pod, size int, replaceIf ...func(map[string]string) bool) (*corev1.ConfigMap, error) {
	return c.takeGroupRecord(ctx, key, drv, leader, size, nil, replaceIf...)
}

// takeGroupRecord is claimGroupRecord; finish, when given, changes the
// claimed record's data d before it is written, so the record is taken and
// left in its final state in one write (create or compare-and-swap): an
// API error leaves the record as it was, not claimed (invariant 7). prev
// is the data of the record taken over; nil when it is created.
func (c *criuAutoRestorer) takeGroupRecord(ctx context.Context, key string, drv int, leader *corev1.Pod, size int, finish func(d, prev map[string]string), replaceIf ...func(map[string]string) bool) (*corev1.ConfigMap, error) {
	if finish == nil {
		finish = func(_, _ map[string]string) {}
	}
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	data := map[string]string{"state": criuGroupStateCapturing, "size": strconv.Itoa(size), "captures": "1",
		"source": leader.Namespace + "/" + leader.Name, "startedAt": time.Now().UTC().Format(time.RFC3339),
		groupAgentBundleKey: c.a.currentBundle()}
	if drv > 0 {
		// The driver its key was made with (driver_gate.go).
		data[recordDriverKey] = strconv.Itoa(drv)
	}
	record := &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key), Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap"}},
		Data:       maps.Clone(data),
	}
	finish(record.Data, nil)
	created, err := cms.Create(ctx, record, metav1.CreateOptions{})
	if err == nil {
		c.a.nameRecordLater(key, leader.Namespace)
		return created, nil
	}
	if !apierrors.IsAlreadyExists(err) {
		return nil, err
	}
	prev, err := cms.Get(ctx, record.Name, metav1.GetOptions{})
	if err != nil {
		return nil, err
	}
	replace := false
	again, err := c.groupRecaptures(ctx, prev.Data, leader.Namespace)
	if err != nil {
		return nil, err
	}
	if !again {
		for _, f := range replaceIf {
			replace = replace || (replaceableRecord(prev.Data, time.Now()) && f(prev.Data))
		}
		if !replace {
			return nil, nil
		}
	}
	n, _ := strconv.Atoi(prev.Data["captures"])
	if replace {
		n = 0 // a new configuration: its own attempts
	}
	data["captures"] = strconv.Itoa(n + 1)
	if prev.Data["reason"] != "" {
		data["previousReason"] = truncate(prev.Data["reason"], groupReasonMax)
	}
	old := prev.Data
	prev.Data = data
	finish(prev.Data, old)
	// The resource version makes the takeover a compare-and-swap: of two
	// agents taking over, one gets a conflict.
	updated, err := cms.Update(ctx, prev, metav1.UpdateOptions{})
	if apierrors.IsConflict(err) {
		return nil, nil
	}
	if err == nil {
		c.a.nameRecordLater(key, leader.Namespace)
	}
	return updated, err
}

// recordMemberConfigs writes every member's process configuration, and
// which members are companions, into record data d: ranks first, then
// companions, as the capture records them.
func recordMemberConfigs(d map[string]string, members []*corev1.Pod, ranks int, companionContainers map[string]string) {
	for i, m := range members {
		ctr := gpuContainer(m)
		if i >= ranks {
			ctr = companionContainers[m.Name]
			d[fmt.Sprintf("companion.%d", i)] = "true"
		}
		recordProcessConfig(d, i, m, ctr, len(members))
	}
}

// replaceableRecord reports whether a record may be replaced by a capture of
// another process configuration: not while a capture of it is under way or
// being verified (two configurations racing for one key: the first keeps
// it).
//
// Nor before recordReplaceCooldown has passed since it was verified (or,
// unverified, started): a value of the process configuration that differs
// per instance rather than per deploy, or two configurations alternating
// during a rollout, then cost at most one capture per cooldown instead of
// one per instance.
func replaceableRecord(data map[string]string, now time.Time) bool {
	switch data["state"] {
	case criuGroupStateCapturing, criuGroupStateVerifying:
		return false
	}
	for _, k := range []string{"verifiedAt", "startedAt"} {
		if at, err := time.Parse(time.RFC3339, data[k]); err == nil {
			return now.Sub(at) >= recordReplaceCooldown
		}
	}
	return true
}

// recordReplaceCooldown is how long a record is kept before a capture of
// another process configuration may replace it.
const recordReplaceCooldown = 30 * time.Minute

// processConfigChanged names, for the first member whose process
// configuration differs from its slot in a group record, what differs
// (webhook.ProcessConfigChanges, as admission compares a restoring pod).
// members are the ranks, then the companions, as the record's slots are.
// A slot or a pod with no configuration recorded is not called changed.
//
// As admission compares a restoring pod: its whole stamp against the slot
// (on the slot's containers), a rank against its own slot, a companion
// against every companion slot (changed only if none matches), since which
// companion lands in which slot, and which of its containers was
// checkpointed, may differ from instance to instance.
func processConfigChanged(data map[string]string, members []*corev1.Pod, ranks int, companionContainers map[string]string) []string {
	size, _ := strconv.Atoi(data["size"])
	if size < len(members) {
		size = len(members)
	}
	var companionSlots []string
	for i := 0; i < size; i++ {
		if data[fmt.Sprintf("companion.%d", i)] == "true" || (data[fmt.Sprintf("companion.%d", i)] == "" && i >= ranks) {
			companionSlots = append(companionSlots, data[fmt.Sprintf("processConfig.%d", i)])
		}
	}
	for i, m := range members {
		cur := m.Annotations[webhook.ProcessConfigAnnotation]
		if cur == "" {
			continue
		}
		if i < ranks {
			if changed := webhook.ProcessConfigChanges(data[fmt.Sprintf("processConfig.%d", i)], cur); len(changed) > 0 {
				return append([]string{m.Name + ": " + changed[0]}, changed[1:]...)
			}
			continue
		}
		var first []string
		matched := len(companionSlots) == 0
		for _, slot := range companionSlots {
			changed := webhook.ProcessConfigChanges(slot, cur)
			if len(changed) == 0 {
				matched = true
				break
			}
			if first == nil {
				first = changed
			}
		}
		if !matched {
			return append([]string{m.Name + ": " + first[0]}, first[1:]...)
		}
	}
	return nil
}

// recordRefusal records on group record key that the preflight refuses
// every capture of the configuration (configurationRefusal) in leader's
// namespace: the capture is failed for the current agent bundle without
// freezing the instance, so the configuration falls back to the cachedir
// in that namespace (criuFallbackReason), any other namespace, or this
// one recreated, is preflighted again, and a new bundle tries CRIU again.
// The refusal is keyed by the namespace's UID and the bundle (refusedIn),
// and the refusals of other live namespaces under this bundle are kept:
// namespaces that alternate do not displace each other's refusal, and
// once recorded, a namespace is not preflighted again under the bundle.
//
// The record is taken as for a capture, so only one agent writes it, but
// in the same write it is failed and, as nothing was frozen, the attempt
// is given back: no claim is ever left to release (invariant 7). Like a
// capture's record, it gets the aliases admission looks it up by: an
// instance with companions is keyed by all its members, its pods by their
// own configuration.
//
// nsUID is the UID of leader's namespace read before the preflight ran:
// the refusal is written for that namespace only. One deleted or recreated
// under the same name since is another namespace, whose own instance is
// preflighted; nothing is written then.
//
// err when the refusal, or an alias of it, is not written: the caller
// settles nothing and tries again, which finds the refusal already
// recorded and writes what is missing. A write whose reply was lost (an
// ambiguous error) may have committed: the record is read again, and a
// refusal found there with this agent's token is this agent's, observed
// once (its metric and event) as one whose reply came back.
func (c *criuAutoRestorer) recordRefusal(ctx context.Context, key, scope string, drv int, uris []string, ranks int, leader *corev1.Pod, nsUID, why string, log *logrus.Entry) error {
	now, err := c.a.namespaceUID(ctx, leader.Namespace)
	if err != nil && !apierrors.IsNotFound(err) {
		return err
	}
	if now != nsUID {
		log.WithFields(logrus.Fields{"preflighted": nsUID, "now": now}).
			Info("CRIU group capture: the namespace was deleted or recreated during the preflight; its refusal is not recorded, and a namespace of that name now is preflighted on its own")
		return nil
	}
	bundle := c.a.currentBundle()
	// This agent's token for the refusal, the same on every try until the
	// refusal is observed, so a try whose reply was lost is recognised.
	pending := "refusal/" + key + "/" + nsUID
	t, _ := c.attempted.LoadOrStore(pending, bundle+"/"+c.a.config.NodeName+"-"+strconv.FormatInt(time.Now().UnixNano(), 36))
	token := t.(string)
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	record, err := c.takeGroupRecord(ctx, key, drv, leader, len(uris), func(d, prev map[string]string) {
		if isRefusal(prev) {
			// Other namespaces' refusals under this bundle; those of an
			// older bundle are over (it tries CRIU again).
			for k, v := range prev {
				if strings.HasPrefix(k, refusalKeyPrefix) && refusalBundle(v) == bundle {
					d[k] = v
				}
			}
		}
		d[refusalKeyPrefix+nsUID] = token
		d["state"], d["reason"] = criuGroupStateFailed, truncate(why, groupReasonMax)
		if n, _ := strconv.Atoi(d["captures"]); n > 0 {
			d["captures"] = strconv.Itoa(n - 1)
		}
	})
	if err != nil {
		cur, gerr := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
		if gerr != nil || cur.Data[refusalKeyPrefix+nsUID] != token {
			return err
		}
		record = cur // committed; its reply was lost
	}
	if record == nil {
		// Not taken: the record refuses this namespace already (an earlier
		// try whose alias write failed or whose reply was lost, or another
		// agent of it), another namespace's refusal was written at the same
		// moment, or another agent's capture holds the record.
		cur, err := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
		if err != nil {
			return err
		}
		if !refusedIn(cur.Data, nsUID, bundle) {
			if isRefusal(cur.Data) {
				return errors.New("another namespace's refusal was recorded at the same moment")
			}
			c.attempted.CompareAndDelete(pending, token)
			return nil // another agent captures it
		}
		if cur.Data[refusalKeyPrefix+nsUID] == token {
			record = cur
		} else {
			c.attempted.CompareAndDelete(pending, token) // another agent's refusal
		}
	}
	if record != nil && c.attempted.CompareAndDelete(pending, token) {
		// Observed once, when the refusal is known written: before the
		// aliases, whose write may fail and be retried.
		log.Warn("CRIU group capture: recorded as refused; the configuration falls back in this namespace under this agent version, and any other namespace of it is preflighted again")
		c.observeRefusal(ctx, key, leader, ranks, why, log)
	}
	return c.groupAliases(ctx, key, scope, drv, uris, ranks, log)
}

// unconfirmedRefusal is the namespace UID of a refusal in record d of key
// that this agent wrote and has not observed (recordRefusal's token still
// pending): its write's outcome was unknown when it was tried. "" when
// there is none.
func (c *criuAutoRestorer) unconfirmedRefusal(key string, d map[string]string) string {
	if !isRefusal(d) {
		return ""
	}
	for k, v := range d {
		uid, ok := strings.CutPrefix(k, refusalKeyPrefix)
		if !ok || uid == "" {
			continue
		}
		if t, ok := c.attempted.Load("refusal/" + key + "/" + uid); ok && t == v {
			return uid
		}
	}
	return ""
}

// groupRecordWriteTimeout bounds one attempt of updateGroupRecord: a get
// and an update of one ConfigMap, repeated on a conflict (retry.DefaultRetry:
// at most 5 tries, 10ms apart), each round trip normally milliseconds. Many
// callers pass contexts that carry no deadline and the clients set no
// request timeout, so without it a ConfigMap call to an API server that does
// not answer holds what follows it, such as a restored pod's mark, forever.
// 10s, as a registration write's attempt. Unmeasured.
var groupRecordWriteTimeout = 10 * time.Second

// groupRecordRetry bounds the attempts of updateGroupRecord: an attempt that
// timed out or met an API server error is tried again, so a slow API server
// does not cost a restore its bookkeeping (restoredPods, which the
// restored-pod watch and verification read). 60s rides out an API server's
// restart or failover, normally tens of seconds; the write then fails and
// its caller logs it. Unmeasured.
var groupRecordRetry = struct{ first, most, total time.Duration }{time.Second, 4 * time.Second, time.Minute}

// groupWritePrefix keys the writes updateGroupRecord made to a group
// record: groupWritePrefix + a token drawn for one call, valued with when
// it was written (Unix seconds). An update the API server committed but
// whose reply was lost (a timeout) is tried again; the retry finds its
// token and leaves the record as it is, so a change that counts (a failed
// restore, a stall, a GPU fault) is counted once per call, not once per
// attempt.
const groupWritePrefix = "write."

// groupWriteTTL is how long a record keeps a write's token. A writer reads
// its token back only within its own retry loop: the token is written no
// earlier than the call starts, and every attempt of the call, its reads
// included, ends within groupRecordRetry.total of that (one context bounds
// them all), 60s as set. Tokens are dropped by age alone, never by count,
// so no number of writes by other agents evicts a token whose writer may
// still retry. noteGroupWrite uses the larger of this and twice the sum of
// groupRecordRetry.total and groupRecordWriteTimeout; the 10 minutes leave
// about 9 for the clocks of the agents that write the record to differ. A
// token takes about 30 bytes, so a record reaches the 1 MiB ConfigMap limit
// only past about 60 writes a second for 10 minutes; a group record is
// written per capture and restore event of its instance. Unmeasured.
var groupWriteTTL = 10 * time.Minute

// newGroupWriteToken draws a token for one updateGroupRecord call.
func newGroupWriteToken() string {
	b := make([]byte, 8)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

// noteGroupWrite records token on group record d, and drops the tokens
// older than groupWriteTTL.
func noteGroupWrite(d map[string]string, token string, now time.Time) {
	ttl := max(groupWriteTTL, 2*(groupRecordRetry.total+groupRecordWriteTimeout))
	for k, v := range d {
		if !strings.HasPrefix(k, groupWritePrefix) {
			continue
		}
		at, err := strconv.ParseInt(v, 10, 64)
		if err != nil || now.Sub(time.Unix(at, 0)) > ttl {
			delete(d, k)
		}
	}
	d[groupWritePrefix+token] = strconv.FormatInt(now.Unix(), 10)
}

// updateGroupRecord applies change to the group record of key; change
// returns false to leave the record as it is. Each attempt is bounded by
// groupRecordWriteTimeout; one that fails on an error the API server may
// not give again is retried within groupRecordRetry. The change is applied
// at most once: its write carries a token (groupWritePrefix), and an
// attempt that finds it in the record, written by an earlier attempt whose
// reply was lost, does not apply it again. change's own results (variables
// it sets) are then those of the call that was written.
func (c *criuAutoRestorer) updateGroupRecord(ctx context.Context, key string, change func(map[string]string) bool) error {
	token := newGroupWriteToken()
	once := func(d map[string]string) bool {
		if _, written := d[groupWritePrefix+token]; written {
			return false
		}
		if !change(d) {
			return false
		}
		noteGroupWrite(d, token, time.Now())
		return true
	}
	// One budget for every attempt, the last included: an attempt that
	// starts near its end is cut short with it, and the write reports
	// that attempt's error.
	octx, ocancel := context.WithTimeout(ctx, groupRecordRetry.total)
	defer ocancel()
	var final error
	err := retryUntil(octx, groupRecordRetry.first, groupRecordRetry.most, groupRecordRetry.total, func() (bool, error) {
		actx, cancel := context.WithTimeout(octx, groupRecordWriteTimeout)
		defer cancel()
		err := c.updateGroupRecordOnce(actx, key, once)
		if err == nil || !retriableAPIError(err) {
			final = err
			return true, nil
		}
		return false, err
	})
	if err != nil {
		return err
	}
	return final
}

// updateGroupRecordOnce is one attempt of updateGroupRecord.
func (c *criuAutoRestorer) updateGroupRecordOnce(ctx context.Context, key string, change func(map[string]string) bool) error {
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	// The attempt's own error: retry.RetryOnConflict returns nil for a
	// first try that ends with its context (wait.Interrupted), which would
	// report a write that timed out as done.
	var last error
	err := retry.RetryOnConflict(retry.DefaultRetry, func() error {
		last = func() error {
			cm, err := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
			if err != nil {
				return err
			}
			if cm.Data == nil {
				cm.Data = map[string]string{}
			}
			if !change(cm.Data) {
				return nil
			}
			_, err = cms.Update(ctx, cm, metav1.UpdateOptions{})
			return err
		}()
		return last
	})
	if err == nil {
		err = last
	}
	return err
}

// retriableAPIError reports whether an API call that failed with err may
// succeed when tried again: not for an object that is gone or a request the
// API server refuses as such.
func retriableAPIError(err error) bool {
	return !apierrors.IsNotFound(err) && !apierrors.IsForbidden(err) && !apierrors.IsUnauthorized(err) &&
		!apierrors.IsInvalid(err) && !apierrors.IsBadRequest(err) && !apierrors.IsMethodNotSupported(err)
}

// recordOf reports whether the group record data is of the capture
// checkpoint id belongs to.
func recordOf(d map[string]string, id string) bool {
	if id == "" {
		return false
	}
	for k, v := range d {
		if strings.HasPrefix(k, "checkpoint.") && v == id {
			return true
		}
	}
	return false
}

// checkpointInstance checkpoints the instance, ranks then companions, and
// returns their results in that order. The dump stops the instance for
// good (no --leave-running): a capture freezes it for minutes, and what
// keeps time around a frozen engine (an etcd lease, a watchdog sidecar, a
// liveness probe) would take down an instance resumed after it. Its pods
// are replaced by a restore instead (captureGroup). stopped reports that
// a failed capture got as far as stopping the instance.
func (c *criuAutoRestorer) checkpointInstance(ctx context.Context, ranks, companions []*corev1.Pod, companionContainers map[string]string, log *logrus.Entry) (results []*CheckpointResult, stopped bool, err error) {
	defer metrics.Active("checkpoint")()
	capture := time.Now().UTC().Format("20060102T150405.000000000")
	reqs := make([]CheckpointRequest, 0, len(ranks)+len(companions))
	// Only an instance of several members restores as a group, whose
	// placeholders may skip setup.
	use := len(ranks)+len(companions) > 1
	// The identity read before the freeze is checked again under it, by
	// the agent that dumps the rank holding the lease (maybe on another
	// node).
	idc := identityCheckFrom(ctx)
	for i, p := range ranks {
		req := CheckpointRequest{Namespace: p.Namespace, PodName: p.Name, ContainerName: gpuContainer(p), CaptureID: capture, VolumeUse: use,
			ResetPeersOutside: peerResetFrom(ctx)}
		if idc != nil && i == idc.Member {
			req.IdentityCheck = idc
		}
		reqs = append(reqs, req)
	}
	for _, p := range companions {
		reqs = append(reqs, CheckpointRequest{Namespace: p.Namespace, PodName: p.Name, ContainerName: companionContainers[p.Name],
			CaptureID: capture, Companion: true, VolumeUse: use})
	}
	if len(reqs) == 1 {
		// A failed dump puts the pod back as it was.
		r, cerr := checkpointMember(c.a, ctx, reqs[0])
		if cerr != nil {
			return nil, false, cerr
		}
		out := []*CheckpointResult{r}
		if err := peersResetDone(reqs, out); err != nil {
			return nil, true, err
		}
		if ierr := identityUnchecked(idc, out); ierr != nil {
			return nil, true, ierr // dumped: the source is gone
		}
		return out, true, nil
	}
	res, err := c.a.groupCheckpoint(ctx, GroupCheckpointRequest{Members: reqs}, log)
	stopped = res != nil && res.Fabric.Went
	if err != nil {
		return nil, stopped, err
	}
	out := make([]*CheckpointResult, len(res.Members))
	for i, m := range res.Members {
		if m.Result == nil || m.Result.CheckpointID == "" {
			return nil, stopped, fmt.Errorf("member %s/%s returned no checkpoint", m.Namespace, m.PodName)
		}
		out[i] = m.Result
	}
	if err := peersResetDone(reqs, out); err != nil {
		return nil, true, err
	}
	if ierr := identityUnchecked(idc, out); ierr != nil {
		return nil, true, ierr // every member was dumped: the instance is gone
	}
	return out, stopped, nil
}

// peersResetDone fails a capture one of whose members was asked to reset
// its source's outside connections and did not say it did (an agent of a
// version that ignores the request): its dead source's sessions may stay
// open beside a restore. The dump stopped the source, so the capture's
// pods are replaced.
func peersResetDone(reqs []CheckpointRequest, results []*CheckpointResult) error {
	for i, r := range results {
		if i < len(reqs) && len(reqs[i].ResetPeersOutside) > 0 && (r == nil || !r.PeersReset) {
			return fmt.Errorf("identity capture: member %s/%s did not reset its source's connections to peers outside the group (an agent without identity restore?)", reqs[i].Namespace, reqs[i].PodName)
		}
	}
	return nil
}

// identityBlocksCapture returns the env variable through which a GPU pod
// names its own instance, unless a group restore keeps that identity
// consistent: a Dynamo component that runs under the fixed Dynamo
// namespace and registers in its instance's etcd (webhook.DynamoRestorable),
// whose etcd is captured with it as a companion.
//
// With identity restore on, a Dynamo worker the identity restore can take
// (identityRestoreCandidate: its etcd named literally, as its namespace
// may be) is not refused here: its capture goes on, and is kept only when
// it records the worker's identity (ownInstanceBlocks, after the identity
// is read). Such a capture restores only into the namespace it was taken
// in: the configuration hash leaves the Dynamo wiring env out
// (rootfsonly cacheRelevantEnv), and a tenant's namespaces share
// captures, so the record names the namespace (identityNamespaceKey),
// admission admits only a placeholder in it (CRIUGroup.IdentityNamespace)
// and the restore refuses any other (identityBeforeRestore).
func (a *Agent) identityBlocksCapture(pod *corev1.Pod) string {
	name := a.ownInstanceBlocks(pod)
	if name == "" {
		return ""
	}
	if a.identityEnabled() {
		if b, _ := identityRestoreCandidate(pod); b != "" {
			return ""
		}
	}
	return name
}

// ownInstanceBlocks is identityBlocksCapture without the identity
// restore: the env variable through which pod names its own instance,
// unless the fixed Dynamo namespace keeps it consistent.
func (a *Agent) ownInstanceBlocks(pod *corev1.Pod) string {
	name := webhook.NamesOwnInstance(pod)
	if name == "" {
		return ""
	}
	fixed := a.config.Webhook.DynamoNamespace
	if webhook.DynamoRestorable(pod, fixed) && webhook.DynamoNamespaceIs(pod, fixed) {
		return ""
	}
	return name
}

// gpushareEnabledFor reports whether the pod runs under the gpushare
// library, so its restore mounts the checkpoint's chunk store.
func (a *Agent) gpushareEnabledFor(pod *corev1.Pod) bool {
	for _, c := range pod.Spec.Containers {
		for _, e := range c.Env {
			if e.Name == "LD_PRELOAD" && strings.Contains(e.Value, webhook.GPUShareLibPath) {
				return true
			}
		}
	}
	return false
}

// criuGroupRestoreLeader reports whether pod is the running rank-0
// placeholder of a multi-pod group restore.
func criuGroupRestoreLeader(pod *corev1.Pod) (key string, size int, ok bool) {
	key = pod.Annotations[webhook.CRIUGroupAnnotation]
	if key == "" {
		return "", 0, false
	}
	o, s, ok := podRank(pod, webhook.CRIUGroupOrdinalAnnotation, webhook.CRIUGroupSizeAnnotation)
	if !ok || o != 0 || s < 2 || !hasInstance(pod) {
		return "", 0, false
	}
	if _, _, running := criuRestoreTarget(pod); !running {
		return "", 0, false
	}
	return key, s, true
}

// isGroupPlaceholder reports a placeholder restored by its group's driver
// rather than on its own.
func isGroupPlaceholder(pod *corev1.Pod) bool {
	_, s, ok := podRank(pod, webhook.CRIUGroupOrdinalAnnotation, webhook.CRIUGroupSizeAnnotation)
	return pod.Annotations[webhook.CRIUGroupAnnotation] != "" && ok && s >= 2
}

func (c *criuAutoRestorer) considerGroupRestore(ctx context.Context, pod *corev1.Pod) {
	if pod.DeletionTimestamp != nil {
		return // a leader on its way out restores nothing, and ends nothing
	}
	key, size, ok := criuGroupRestoreLeader(pod)
	if !ok {
		return
	}
	if _, done := c.attempted.LoadOrStore("restore/"+string(pod.UID), struct{}{}); done {
		return
	}
	go c.restoreGroup(ctx, pod, key, size)
}

// mayRestoreShared reports whether leader's group restore may go on as
// far as shared companions go (grove_replicas.go). When the namespace runs
// several Grove instances, the restore ends as not run, so its ranks start
// cold rather than hold their GPUs waiting. When their count cannot be
// read yet, it is tried again on the leader's next event.
func (c *criuAutoRestorer) mayRestoreShared(ctx context.Context, leader *corev1.Pod, key string, log *logrus.Entry) bool {
	why, err := c.a.sharedCompanionsReason(ctx, leader, nil)
	if err != nil {
		log.WithError(err).Warn("CRIU group restore: trying again on the leader's next event")
		c.attempted.Delete("restore/" + string(leader.UID))
		return false
	}
	if why == "" {
		cm, gerr := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
		if gerr != nil {
			log.WithError(gerr).Warn("CRIU group restore: cannot read the record; trying again on the leader's next event")
			c.attempted.Delete("restore/" + string(leader.UID))
			return false
		}
		if kubeDiscoveryRank(leader) {
			why, err = c.a.kubeSharedCompanions(ctx, leader, nil, recordHasCompanions(cm.Data))
		}
		if err == nil && why == "" {
			// A placeholder carries the group's annotations, not the cache
			// rank stamps: the record says how many GPU ranks it has.
			why, err = c.a.replicasShareCompanions(ctx, leader, nil, recordGPURanks(cm.Data) == 1, recordHasCompanions(cm.Data), true)
		}
		if err != nil {
			log.WithError(err).Warn("CRIU group restore: trying again on the leader's next event")
			c.attempted.Delete("restore/" + string(leader.UID))
			return false
		}
	}
	if why != "" {
		c.failGroup(ctx, leader, key, false, errors.New(why), log)
		return false
	}
	return true
}

// errPlaceholdersUnschedulable: a placeholder of the restore could not be
// scheduled, as the cluster has no room for it. That says nothing about the
// capture: the restore counts as a node refusal (the configuration starts
// cold for criuGroupNodeRefusalHold), not as a stall, which after
// criuGroupMaxStalls retires a complete capture for good.
var errPlaceholdersUnschedulable = errors.New("a placeholder cannot be scheduled: the cluster has no room for it")

// groupPlaceholderWait and groupPlaceholderPoll are how long restoreGroup
// waits for an instance's placeholders to run (criuGroupPlaceholderWait)
// and how often it looks; tests shorten them.
var (
	groupPlaceholderWait = criuGroupPlaceholderWait
	groupPlaceholderPoll = 5 * time.Second
)

// placeholderWaitError is why the wait for the placeholders of leader's
// instance (group key) ran out, pods being the namespace as listed when
// it ran out (never an older listing):
// errPlaceholdersUnschedulable when one of them is unschedulable. Only the
// instance's own placeholders count: another instance of the same
// configuration in the namespace shares the key, and its unschedulable
// placeholder says nothing about why this one's did not run.
func placeholderWaitError(pods []corev1.Pod, leader *corev1.Pod, key string, waitErr error) error {
	for i := range pods {
		p := &pods[i]
		if p.Annotations[webhook.CRIUGroupAnnotation] != key || p.Spec.NodeName != "" || p.Status.Phase != corev1.PodPending || !groupMember(leader, p) {
			continue
		}
		for _, c := range p.Status.Conditions {
			if c.Type == corev1.PodScheduled && c.Status == corev1.ConditionFalse && c.Reason == corev1.PodReasonUnschedulable {
				return fmt.Errorf("placeholders not running after %s: %w: %s/%s: %w", groupPlaceholderWait, errPlaceholdersUnschedulable, p.Namespace, p.Name, waitErr)
			}
		}
	}
	return fmt.Errorf("placeholders not running after %s: %w", groupPlaceholderWait, waitErr)
}

func (c *criuAutoRestorer) restoreGroup(ctx context.Context, leader *corev1.Pod, key string, size int) {
	a := c.a
	log := a.log.WithFields(logrus.Fields{"criuGroup": key, "pod": leader.Namespace + "/" + leader.Name, "size": size})
	if !c.mayRestoreShared(ctx, leader, key, log) {
		return
	}
	t0 := time.Now()
	var ranks []*corev1.Pod
	var waitErr error
	var listed []corev1.Pod
	for {
		pods, err := a.kubeClient.CoreV1().Pods(leader.Namespace).List(ctx, metav1.ListOptions{})
		if err == nil {
			listed = pods.Items
			if err := doubledSlot(pods.Items, leader, key); err != nil {
				// No restore can use both; replacements are admitted anew.
				c.failGroup(ctx, leader, key, false, err, log)
				return
			}
			ranks, waitErr = instanceRanks(pods.Items, leader, size, webhook.CRIUGroupOrdinalAnnotation, webhook.CRIUGroupSizeAnnotation, func(p *corev1.Pod) bool {
				_, _, running := criuRestoreTarget(p)
				return p.Annotations[webhook.CRIUGroupAnnotation] == key && running
			})
			if waitErr == nil {
				break
			}
			// A placeholder on a node no agent will run on is never
			// restored (a pod without GPUs on a CPU node): the restore does
			// not run, and the instance starts cold now rather than after
			// the wait.
			if stray := c.placeholderWithoutAgent(ctx, pods.Items, leader, key); stray != nil {
				c.failGroup(ctx, leader, key, false, stray, log)
				return
			}
		} else {
			// An older listing says nothing about the placeholders now: one
			// unschedulable then may be scheduled since, its wait the
			// capture's to answer for.
			waitErr, listed = err, nil
		}
		if ctx.Err() != nil {
			return // the agent stops; the next one drives the restore
		}
		if time.Since(t0) > groupPlaceholderWait {
			if listed == nil {
				// The last listing failed: the wait is classified from a
				// fresh one, so a placeholder still unschedulable remains a
				// node refusal. None to be had, it is a stall.
				if pods, err := a.kubeClient.CoreV1().Pods(leader.Namespace).List(ctx, metav1.ListOptions{}); err == nil {
					listed = pods.Items
				}
				if ctx.Err() != nil {
					return // the agent stopped during it; the next one drives the restore
				}
			}
			c.failGroup(ctx, leader, key, false, placeholderWaitError(listed, leader, key, waitErr), log)
			return
		}
		time.Sleep(groupPlaceholderPoll)
	}

	// Every rank's restore is its pod's to ask for, so each is checked as
	// the leader was (restore_trust.go).
	for _, p := range ranks {
		why, err := c.restoreRefusal(ctx, p)
		if err != nil {
			log.WithError(err).WithField("placeholder", p.Name).Warn("CRIU group restore: cannot verify a rank's restore yet; trying again on the leader's next event")
			c.attempted.Delete("restore/" + string(leader.UID))
			return
		}
		if why != "" {
			log.WithFields(logrus.Fields{"placeholder": p.Name, "reason": why}).
				Warn("CRIU group restore refused: a rank names a restore it may not have; leaving the instance as it is")
			return
		}
	}
	// A capture is restored only under the driver it was taken with, on
	// every rank's node (driver_gate.go). Not run, and not held against the
	// capture: the replacements are admitted under the drivers as they are
	// now.
	if why := c.groupDriverMismatch(ctx, key, ranks); why != "" {
		c.failGroup(ctx, leader, key, false, fmt.Errorf("%w: %s", errCheckpointUnavailable, why), log)
		return
	}
	// failGroup deletes the pods after it has blocked their checkpoints. Were
	// the driver to delete them first, their replacements could be admitted
	// as placeholders of the same checkpoints and wait for a restore that
	// never comes.
	req := GroupRestoreRequest{Members: make([]GroupRestoreMember, size), KeepFailedPods: true, ServiceAddrs: c.groupServiceAddrs(ctx, key)}
	for i, p := range ranks {
		req.Members[i] = GroupRestoreMember{
			CheckpointID:             p.Annotations[webhook.CRIURestoreAnnotation],
			PlaceholderNamespace:     p.Namespace,
			PlaceholderPodName:       p.Name,
			PlaceholderUID:           string(p.UID),
			PlaceholderContainerName: p.Annotations[webhook.CRIURestoreContainerAnnotation],
			ReservePIDs:              true,
		}
	}
	// Placeholders an earlier agent admitted for a scaling group of
	// several replicas start cold instead: each replica's restore would
	// restore the companions they share (grove_replicas.go).
	if !c.mayRestoreShared(ctx, leader, key, log) {
		return
	}
	// A companion is restored by one group restore only. Losing it to
	// another live leader ends this leader's restore as not run: its ranks
	// start again, and the claimed companions are spared
	// (groupPlaceholders).
	if err := claimCompanions(ctx, a.kubeClient, ranks, leader); err != nil {
		var claimed errCompanionClaimed
		if errors.As(err, &claimed) {
			c.failGroup(ctx, leader, key, false, err, log)
			return
		}
		log.WithError(err).Warn("CRIU group restore: cannot claim the companions yet; trying again on the leader's next event")
		c.attempted.Delete("restore/" + string(leader.UID))
		return
	}
	// Before the restore: a rank that registers through Kubernetes is
	// routed to only once its registration names its placeholder. Not
	// written, the instance starts cold rather than restore unreachable.
	// A rank whose container is ready while it is a placeholder gets its
	// registration only after the restore (kube_discovery.go).
	later, err := c.writeGroupRegistrations(ctx, key, ranks)
	if err != nil {
		c.failGroup(ctx, leader, key, false, fmt.Errorf("registrations: %w", err), log)
		return
	}
	log.Info("CRIU group restore: every placeholder runs; restoring the instance")
	rctx, cancel := context.WithTimeout(ctx, criuAutoRestoreTimeout)
	defer cancel()
	keeper, ierr := c.identityBeforeRestore(rctx, ctx, key, ranks, leader, log)
	if ierr != nil {
		if ctx.Err() != nil {
			return // the agent stops; the next one drives the restore
		}
		// Nothing restored, nothing counted against the capture.
		c.identityRefused(context.WithoutCancel(ctx), key, leader.Annotations[webhook.CRIURestoreAnnotation], ranks, ierr,
			func() { c.attempted.Delete("restore/" + string(leader.UID)) }, log)
		return
	}
	_, err = restoreInstance(a, rctx, req, log)
	finished := time.Now() // the restored marks' time
	keeper.restored(err)
	if ac := new(addressCollision); errors.As(err, &ac) {
		c.replaceColliding(ctx, leader, key, ac, log)
		return
	}
	if err == nil {
		if werr := a.writeRestoredRegistrations(context.WithoutCancel(ctx), later); werr != nil {
			// Restored, with no route to it: its pods are deleted and
			// their replacements restore again; the capture is not at
			// fault.
			c.failGroup(ctx, leader, key, false, fmt.Errorf("registrations: %w", werr), log)
			return
		}
		log.WithField("duration", time.Since(t0).Round(time.Millisecond).String()).Info("CRIU group restore: restored")
		c.observeRestore(key, leader, a.podGPU(ctx, leader), gpuRanks(ranks), metrics.RestoreRestored, nil, time.Since(t0), log)
		uids := make([]string, 0, len(ranks))
		for _, p := range ranks {
			a.markRestored(context.WithoutCancel(ctx), p.Namespace, p.Name, p.UID, finished, log)
			uids = append(uids, string(p.UID)+"/"+p.Annotations[webhook.CRIURestoreContainerAnnotation])
		}
		id := leader.Annotations[webhook.CRIURestoreAnnotation]
		took, now := time.Since(t0), time.Now()
		if uerr := c.updateGroupRecord(context.WithoutCancel(ctx), key, func(d map[string]string) bool {
			// The pods this restore made: the restored-pod watch acts on a
			// rank only when its group record names it.
			changed := recordRestored(d, id, strings.Join(uids, ","))
			return recordRestoreHistory(d, id, now, took, ranks[0].UID) || changed
		}); uerr != nil && !apierrors.IsNotFound(uerr) {
			log.WithError(uerr).Warn("CRIU group restore: cannot record the restored pods; their engines are not watched")
		}
		return
	}
	if ctx.Err() != nil && !errors.As(err, new(*groupRestoreFailure)) {
		return // the agent stops before the restore ran
	}
	c.failGroup(ctx, leader, key, errors.As(err, new(*groupRestoreFailure)), err, log)
}

// placeholderWithoutAgent is why a placeholder of leader's instance (group
// key) cannot be restored where it was scheduled: a node no nvsnap agent
// runs on or will (withoutAgent). nil when there is none, or when it cannot
// tell (the wait decides then).
func (c *criuAutoRestorer) placeholderWithoutAgent(ctx context.Context, pods []corev1.Pod, leader *corev1.Pod, key string) error {
	var agents map[string]bool
	for i := range pods {
		p := &pods[i]
		if p.DeletionTimestamp != nil || p.Spec.NodeName == "" || p.Annotations[webhook.CRIUGroupAnnotation] != key ||
			p.Annotations[webhook.CRIURestoreAnnotation] == "" || !groupMember(leader, p) {
			continue
		}
		if agents == nil {
			var err error
			if agents, err = c.a.agentNodeNames(ctx); err != nil {
				return nil
			}
		}
		if agents[p.Spec.NodeName] {
			continue
		}
		var none *companionWithoutAgentError
		if err := c.a.withoutAgent(ctx, p); errors.As(err, &none) {
			return fmt.Errorf("%w: placeholder %s: %w", errCheckpointUnavailable, p.Name, err)
		}
	}
	return nil
}

// replaceColliding deletes the target pods of an address collision so their
// replacements get other addresses; nothing has been restored. The
// replacements are admitted as placeholders of the same checkpoints, and
// their instance's leader drives the restore again (this one, unless it is
// among them). The group record counts the replacements across leaders;
// past criuGroupMaxReplacements the instance starts cold.
func (c *criuAutoRestorer) replaceColliding(agentCtx context.Context, leader *corev1.Pod, key string, ac *addressCollision, log *logrus.Entry) {
	ctx := context.WithoutCancel(agentCtx)
	id := leader.Annotations[webhook.CRIURestoreAnnotation]
	// A replaced companion's slot is its replacement's: its claim, held for
	// companionClaimTTL after its admission, would leave the replacement
	// no slot and start it cold.
	var claims []string
	for _, name := range ac.Pods {
		ns, pod, _ := strings.Cut(name, "/")
		p, err := c.a.kubeClient.CoreV1().Pods(ns).Get(ctx, pod, metav1.GetOptions{})
		if err != nil || !isCompanion(p) || p.Annotations[webhook.CRIUGroupAnnotation] != key {
			continue
		}
		if o, aerr := strconv.Atoi(p.Annotations[webhook.CRIUGroupOrdinalAnnotation]); aerr == nil {
			claims = append(claims, claimKey(ns, o))
		}
	}
	n := 0
	if err := c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		if !recordOf(d, id) {
			return false
		}
		n, _ = strconv.Atoi(d["replacements"])
		n++
		d["replacements"] = strconv.Itoa(n)
		for _, k := range claims {
			delete(d, k)
		}
		return true
	}); err != nil && !apierrors.IsNotFound(err) {
		log.WithError(err).Warn("CRIU group restore: cannot update the group record")
	}
	log = log.WithFields(logrus.Fields{"replace": ac.Pods, "replacements": n})
	if n > criuGroupMaxReplacements {
		c.failGroup(ctx, leader, key, false, fmt.Errorf("%w; replaced target pods %d times", ac, n-1), log)
		return
	}
	log.Warn("CRIU group restore: a target pod got an address another pod of the instance had at capture; replacing it before restoring")
	for _, name := range ac.Pods {
		ns, pod, _ := strings.Cut(name, "/")
		if err := c.a.kubeClient.CoreV1().Pods(ns).Delete(ctx, pod, metav1.DeleteOptions{}); err != nil && !apierrors.IsNotFound(err) {
			log.WithError(err).WithField("placeholder", name).Error("CRIU group restore: could not replace the target pod")
		}
	}
	if slices.Contains(ac.Pods, leader.Namespace+"/"+leader.Name) {
		return // the leader's replacement drives the restore
	}
	// The same leader drives it again once the replacements run.
	c.attempted.Delete("restore/" + string(leader.UID))
	c.considerGroupRestore(agentCtx, leader)
}

// groupRestoredPodsKey in a group record lists the pods its last restore
// made, as UID/container, comma-separated.
const groupRestoredPodsKey = "restoredPods"

// groupRestoredContainer returns the container the agent restored into
// pod uid as a rank of group record key, per the record, or "" when the
// record names no such pod.
func (c *criuAutoRestorer) groupRestoredContainer(ctx context.Context, key string, uid types.UID) (string, error) {
	cm, err := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	if err != nil {
		if apierrors.IsNotFound(err) {
			return "", nil
		}
		return "", err
	}
	for _, e := range strings.Split(cm.Data[groupRestoredPodsKey], ",") {
		if u, container, ok := strings.Cut(e, "/"); ok && u == string(uid) && container != "" {
			return container, nil
		}
	}
	return "", nil
}

// failGroup ends a group restore that did not succeed: it deletes every
// pod of the instance admitted for it, so their replacements start again.
// A restore that ran and failed (restoreFailed) also blocks the
// checkpoints and lets the configuration be captured again; any other
// failure keeps them, and counts toward criuGroupMaxStalls.
func (c *criuAutoRestorer) failGroup(ctx context.Context, leader *corev1.Pod, key string, restoreFailed bool, cause error, log *logrus.Entry) {
	outcome := metrics.RestoreNotRun
	switch {
	case restoreFailed && onFaultyGPU(cause) != nil:
		outcome = metrics.RestoreGPUFault
	case restoreFailed:
		outcome = metrics.RestoreFailed
	}
	c.observeRestore(key, leader, c.a.podGPU(ctx, leader), c.instanceRanks(ctx, leader), outcome, cause, 0, log)
	c.endGroup(ctx, leader, key, restoreFailed, false, cause, log)
}

// endGroup is failGroup, also deleting the instance's restored pods when
// includeRestored (their engine died).
func (c *criuAutoRestorer) endGroup(ctx context.Context, leader *corev1.Pod, key string, restoreFailed, includeRestored bool, cause error, log *logrus.Entry) {
	ctx = context.WithoutCancel(ctx)
	log = log.WithField("restoreRan", restoreFailed)
	pods, err := c.a.kubeClient.CoreV1().Pods(leader.Namespace).List(ctx, metav1.ListOptions{})
	if err != nil {
		log.WithError(err).Error("CRIU group restore: cannot list the instance's pods")
		return
	}
	members := groupPlaceholders(pods.Items, leader, key, includeRestored)
	if includeRestored {
		// A restored rank whose container is ready with no engine in it
		// is routed to while its registration lasts: the other ranks'
		// registrations go first, with one cleanup; failRestored removed
		// the failed rank's (leader) already. Not a companion's: another
		// live leader may claim it after the list above, and keep it
		// (deleteCompanionUnlessClaimed); its registration goes with it.
		var ranks []*corev1.Pod
		for _, p := range members {
			if p.UID != leader.UID && !isCompanion(p) {
				ranks = append(ranks, p)
			}
		}
		c.a.unregisterRestoredPods(ctx, ranks)
	}
	// The checkpoints these pods restore from: the record may since name
	// another capture of the configuration, which this failure says
	// nothing about.
	leaderID := leader.Annotations[webhook.CRIURestoreAnnotation]
	// A member's checkpoint is blocked only when it is a capture of the
	// pods' tenant scope: the annotations are the pods' to write, and a
	// pod naming another tenant's checkpoint must not get it blocked.
	ids := map[string]bool{}
	for _, p := range append([]*corev1.Pod{leader}, members...) {
		id := p.Annotations[webhook.CRIURestoreAnnotation]
		if id == "" || ids[id] {
			continue
		}
		if why, err := c.restoreRefusal(ctx, p); err != nil || why != "" {
			log.WithError(err).WithFields(logrus.Fields{"placeholder": p.Name, "checkpoint": id, "reason": why}).
				Warn("CRIU group restore: not blocking a checkpoint the pod may not restore")
			continue
		}
		ids[id] = true
	}
	// The record and the checkpoint are named by the pod's annotations:
	// record the failure only for a pod that may act under that record and
	// restore that checkpoint (restore_trust.go), or a pod could add
	// failures to another tenant's capture and have its restores start cold.
	why, rerr := c.groupRecordRefusal(ctx, leader, key)
	mayRecord := rerr == nil && why == "" && ids[leaderID]
	if !mayRecord {
		log.WithError(rerr).WithField("reason", why).Warn("CRIU group restore: not recording the failure on a group record the pod may not act under")
	}
	switch fault := onFaultyGPU(cause); {
	case restoreFailed && fault != nil:
		log.WithError(cause).Warn("CRIU group restore failed on a faulty GPU; it is not counted against the capture, and its pods are deleted so their replacements restore again")
		if !mayRecord {
			break
		}
		if err := c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
			return recordGPUFault(d, leaderID, fault)
		}); err != nil && !apierrors.IsNotFound(err) {
			log.WithError(err).Warn("CRIU group restore: cannot update the group record")
		}
	case !restoreFailed:
		log.WithError(cause).Warn("CRIU group restore did not run; deleting its pods so their replacements try again")
		if !mayRecord {
			break
		}
		if err := c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
			return recordFailure(d, leaderID, false, cause)
		}); err != nil && !apierrors.IsNotFound(err) {
			log.WithError(err).Warn("CRIU group restore: cannot update the group record")
		}
	case !mayRecord || c.failedRestoreBlocks(ctx, key, leaderID, cause, log):
		// Without a record it may act under, a failed restore blocks the
		// pods' own checkpoints, as when the record cannot be read.
		log.WithError(cause).Error("CRIU group restore failed; blocking its checkpoints and deleting its pods so their replacements start fresh")
		for id := range ids {
			if id == "" {
				continue
			}
			if err := c.markFailed(ctx, id, cause); err != nil {
				log.WithError(err).WithField("checkpoint", id).Error("CRIU group restore: could not block the checkpoint")
			}
		}
	default:
		log.WithError(cause).Error("CRIU group restore failed; its capture was verified, so it is kept and the replacements restore from it again")
	}
	for _, p := range members {
		var del error
		if isCompanion(p) {
			// Another leader may claim it between the list above and the
			// delete (grove_replicas.go).
			del = deleteCompanionUnlessClaimed(ctx, c.a.kubeClient, p, leader, log)
		} else {
			del = c.a.deletePodRetrying(ctx, p.Namespace, p.Name, p.UID)
		}
		if del != nil {
			log.WithError(del).WithField("placeholder", p.Name).Error("CRIU group restore: could not delete the placeholder")
		}
	}
}

// failedRestoreBlocks records on group record key that a restore of
// checkpoint id ran and failed, and reports whether its checkpoints are to
// be blocked: always but for a verified capture of this record that has
// failures to spare. When the record cannot be read or updated, they are.
func (c *criuAutoRestorer) failedRestoreBlocks(ctx context.Context, key, id string, cause error, log *logrus.Entry) bool {
	if key == "" {
		return true
	}
	blocked := true
	err := c.updateGroupRecord(ctx, key, func(d map[string]string) bool {
		blocked = true
		if !recordFailure(d, id, true, cause) {
			return false
		}
		blocked = d["state"] == criuGroupStateRestoreFailed
		return true
	})
	if err != nil {
		if !apierrors.IsNotFound(err) {
			log.WithError(err).Warn("CRIU restore: cannot update the group record")
		}
		return true
	}
	return blocked
}

// recordFailure records on group record d a restore of checkpoint id that
// failed (restoreFailed) or did not get to run. A restore that failed ends
// a capture being verified, and a verified one once it has failed
// criuGroupMaxRestoreFailures times since a restore of it last served. A
// record of another capture is left as it is.
func recordFailure(d map[string]string, id string, restoreFailed bool, cause error) bool {
	if !recordUsable(d) || !recordOf(d, id) {
		return false
	}
	if restoreFailed {
		if d["state"] == criuGroupStateComplete {
			n, _ := strconv.Atoi(d[groupRestoreFailuresKey])
			if n+1 < criuGroupMaxRestoreFailures {
				d[groupRestoreFailuresKey], d[groupLastRestoreFailureKey] = strconv.Itoa(n+1), truncate(cause.Error(), groupReasonMax)
				return true
			}
		}
		delete(d, groupRestoreFailuresKey)
		delete(d, groupLastRestoreFailureKey)
		d["state"], d["reason"] = criuGroupStateRestoreFailed, truncate(cause.Error(), groupReasonMax)
		return true
	}
	if errors.Is(cause, errNIXLResumeUnavailable) || errors.Is(cause, errPlaceholdersUnschedulable) {
		n, _ := strconv.Atoi(d[groupNodeRefusalsKey])
		d[groupNodeRefusalsKey], d[groupLastNodeRefusalKey] = strconv.Itoa(n+1), truncate(cause.Error(), groupReasonMax)
		d[groupLastNodeRefusalAtKey] = time.Now().UTC().Format(time.RFC3339)
		return true
	}
	n, _ := strconv.Atoi(d["stalls"])
	d["stalls"], d["lastStall"] = strconv.Itoa(n+1), truncate(cause.Error(), groupReasonMax)
	return true
}

// recordGPUFault records on group record d a restore of checkpoint id that
// failed on faulty GPUs: counted apart from its failures. A record of
// another capture is left as it is.
func recordGPUFault(d map[string]string, id string, f *gpuFaultError) bool {
	if !recordUsable(d) || !recordOf(d, id) {
		return false
	}
	gpus := make([]string, len(f.Faults))
	for i, g := range f.Faults {
		gpus[i] = g.String()
	}
	n, _ := strconv.Atoi(d[groupGPUFaultsKey])
	d[groupGPUFaultsKey], d[groupLastGPUFaultKey] = strconv.Itoa(n+1), truncate(strings.Join(gpus, ", "), groupReasonMax)
	return true
}

// recordRestored records a restore of the capture checkpoint id belongs
// to, which made pods (groupRestoredPodsKey entries, uid/container): its
// stalls and node refusals are cleared as its restores run. A capture being verified stays
// so until those pods serve (restored_verify.go).
func recordRestored(d map[string]string, id, pods string) bool {
	if !recordOf(d, id) {
		return false
	}
	changed := false
	if d[groupRestoredPodsKey] != pods {
		d[groupRestoredPodsKey], changed = pods, true
	}
	if d["stalls"] != "" || d["replacements"] != "" || d[groupNodeRefusalsKey] != "" {
		delete(d, "stalls")
		delete(d, "replacements")
		delete(d, groupNodeRefusalsKey)
		delete(d, groupLastNodeRefusalKey)
		delete(d, groupLastNodeRefusalAtKey)
		changed = true
	}
	return changed
}

// groupPlaceholders returns the pods of leader's instance admitted as
// placeholders of group key, leader included, whether running or not;
// restored ones only when includeRestored.
func groupPlaceholders(pods []corev1.Pod, leader *corev1.Pod, key string, includeRestored bool) []*corev1.Pod {
	var out []*corev1.Pod
	for i := range pods {
		p := &pods[i]
		if p.DeletionTimestamp == nil && p.Annotations[webhook.CRIUGroupAnnotation] == key &&
			(includeRestored || p.Annotations[webhook.CRIURestoredAnnotation] == "") && groupMember(leader, p) &&
			!claimedByAnother(p, leader, pods) {
			out = append(out, p)
		}
	}
	return out
}

// groupMemberErrorMax bounds one member's error in a group's failure, and
// groupReasonMax a failure recorded in a group record: every member's
// error is kept, not the first member's alone. One member's own failure
// (a NATS server's MPTCP socket) was hidden behind another's abort, which
// filled the record's whole reason (2026-10-26).
const (
	groupMemberErrorMax = 768
	groupReasonMax      = 16 << 10
)

// memberFailure is one member's part of a group's failure: the start of
// its error (what failed) and its end (why: a tool's error comes last,
// after its command line and progress). A failed gpushare resume's error
// was cut after the progress, losing the cause (2026-11-06).
func memberFailure(name, err string) string {
	return name + ": " + truncateMiddle(err, groupMemberErrorMax)
}

// truncateMiddle bounds s to n bytes, keeping its first third and its end,
// with "…" between them.
func truncateMiddle(s string, n int) string {
	const gap = " … "
	if len(s) <= n || n <= 3*len(gap) {
		return truncate(s, n)
	}
	// Both cuts move inward to rune boundaries, so a multibyte rune at
	// either is left out whole, never split.
	head := n / 3
	for head > 0 && !utf8.RuneStart(s[head]) {
		head--
	}
	from := len(s) - (n - n/3 - len(gap))
	for from < len(s) && !utf8.RuneStart(s[from]) {
		from++
	}
	return s[:head] + gap + s[from:]
}

// membersFailed is the failure of a group operation (what, in session)
// that failed members of total failed, each named with its own error.
func membersFailed(what, session string, total int, failed []string) error {
	return fmt.Errorf("%s %s: %d of %d members failed: %s", what, session, len(failed), total, strings.Join(failed, "; "))
}

func truncate(s string, n int) string {
	if len(s) > n {
		return s[:n]
	}
	return s
}

// groupServiceAddrs returns the Service aliases group key's capture
// recorded (serviceAliases), "" when there are none or the record cannot
// be read.
func (c *criuAutoRestorer) groupServiceAddrs(ctx context.Context, key string) string {
	cm, err := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace()).Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	if err != nil {
		return ""
	}
	return cm.Data["serviceAddrs"]
}
