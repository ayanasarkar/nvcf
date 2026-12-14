// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// A configuration CRIU cannot serve falls back to the caches
// (docs/design/CRIU-CAPTURE-FALLBACK.md §2.2, §2.6, §2.7):
//   - the webhook asks criuFallbackFor whether the configuration of a pod
//     it admits falls back, and for the cachedir capture of its rank;
//   - the agent marks a configuration whose pods do not start under the
//     gpushare library (considerGPUShareFailure);
//   - the agent on a fallback rank's node captures that rank's cachedir
//     into the checkpoint directory (considerFallbackCapture), and the
//     agent on the node of a pod seeded from a capture fetches it there
//     the way it fetches a checkpoint (considerFallbackFetch).

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/util/retry"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/modelvolume"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/rootfsonly"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

const (
	// criuGroupStateGPUShareFailed is a configuration whose pods do not
	// start under the gpushare library. groupGPUShareFailureKey holds the
	// last failed start; groupGPUSharePreviousKey the state it replaced
	// ("" for a record the mark created); groupGPUShareClearedKey the
	// bundle under which the mark was cleared, because pods without the
	// library failed the same way.
	criuGroupStateGPUShareFailed = webhook.FallbackGPUShareFailed
	groupGPUShareFailureKey      = "gpushareFailure"
	groupGPUSharePreviousKey     = "gpusharePreviousState"
	groupGPUShareClearedKey      = "gpushareCleared"
	// groupReconfiguredKey is set on a failed record, when a pod of another
	// process configuration than a slot's was admitted, to when it was:
	// the configuration changed, and no pod of the record's falls back
	// until a capture replaces the record or a failure under the library
	// marks it again (criuFallbackFor, markFailedConfiguration).
	groupReconfiguredKey = "reconfiguredAt"
	// gpushareFailedStarts is how many failed starts of a GPU container,
	// its pod never Ready, mark the configuration.
	gpushareFailedStarts = 2

	// cachedirRecordPrefix names the record of a configuration's cachedir
	// captures, one entry set per rank: rank.<n> (capturing, complete),
	// node.<n>, startedAt.<n>, bytes.<n>.
	cachedirRecordPrefix = "nvsnap-cachedir-"
	cachedirCapturing    = "capturing"
	cachedirComplete     = "complete"
	// cachedirFormat marks a capture, and its record rank (format.<n>), as
	// holding only the compile caches (cachedirAllowed). A capture or rank
	// without it was written when the cachedir was the pod's HOME and may
	// hold its credentials: it is never served.
	cachedirFormat = "compile-caches"
	// cachedirCaptureStale is how long a rank may be capturing before
	// another pod of it may take it over.
	cachedirCaptureStale = 30 * time.Minute
	// cachedirManifestFile, beside the tree in a capture, lists what the
	// capture holds. It is written last: a capture is complete when it
	// is there and every file it lists has its size.
	cachedirManifestFile = webhook.FallbackManifestFile
)

// cachedirWarmup is how long a fallback pod serves before its cachedir is
// captured, and cachedirSettle how long its tree must stay unchanged. The
// engine's first requests finish its lazy compiles. cachedirPodsRoot is
// the kubelet's pod directory in the agent's view of the host, where a
// pod's emptyDirs are. Variables for tests.
var (
	cachedirWarmup   = 60 * time.Second
	cachedirSettle   = 20 * time.Second
	cachedirPodsRoot = "/host/var/lib/kubelet/pods"
)

func cachedirRecordName(key string) string { return cachedirRecordPrefix + key }

// criuFallbackReason is the reason a configuration falls back, from its
// group record, for an agent of node bundle version bundle and a pod of
// the namespace of UID nsUID; "" when it does not. A capture or restore
// that failed, or a workload that does not start under the library, falls
// back once CRIU will not try it again under this bundle: a new bundle
// gets one more try.
//
// A preflight refusal froze nothing, and what it found may be of one
// deployment only (a companion admitted before a webhook fix): it falls
// back only in the namespaces it refused under this bundle (refusedIn).
// A pod of any other namespace, a later deployment of the configuration
// or its namespace recreated under the same name, is admitted for CRIU,
// and its instance's capture runs the preflight again. An unknown nsUID
// ("", the namespace could not be read) is not another namespace.
func criuFallbackReason(d map[string]string, now time.Time, bundle, nsUID string) string {
	switch d["state"] {
	case criuGroupStateFailed, criuGroupStateRestoreFailed, criuGroupStateGPUShareFailed:
	case criuGroupStateCapturing:
		if bundle != "" && claimAbandonedAtLimit(d, now) {
			return criuGroupStateFailed
		}
		return ""
	default:
		return ""
	}
	if bundle == "" || criuGroupRecaptures(d, now, bundle) {
		return ""
	}
	if isRefusal(d) && nsUID != "" && !refusedIn(d, nsUID, bundle) {
		return ""
	}
	return d["state"]
}

// claimAbandonedAtLimit reports a capture's claim (state capturing) past
// its capture's time with no attempt left. No agent takes it over
// (criuGroupRecaptures takes over a stale claim only while attempts
// remain), and its capture may have failed where nothing wrote the
// failure (its pods deleted, its agent restarted): the claim expires as a
// failed capture, so the configuration falls back rather than start cold
// for good (invariant 7).
func claimAbandonedAtLimit(d map[string]string, now time.Time) bool {
	n, _ := strconv.Atoi(d["captures"])
	if n < criuGroupMaxCaptures {
		return false
	}
	started, err := time.Parse(time.RFC3339, d["startedAt"])
	return err != nil || now.Sub(started) > criuGroupCaptureTimeout+10*time.Minute
}

// refusalKeyPrefix keys, on a record of a preflight refusal, each
// namespace the preflight refused: refused.<namespace UID> = the agent
// bundle it was refused under, "/", and the token of the agent's write
// (recordRefusal: how it knows a write whose reply was lost for its own). A refusal is of a namespace (by UID, so a
// namespace recreated under its old name is a new one) and a bundle: once
// recorded, a namespace is not preflighted again under that bundle, and
// one namespace's refusal does not displace another's.
const refusalKeyPrefix = "refused."

// isRefusal reports a record of a preflight refusal (recordRefusal: state
// failed, a reason with preflightRefusalPrefix), as opposed to a capture
// that failed.
func isRefusal(d map[string]string) bool {
	return d["state"] == criuGroupStateFailed && strings.HasPrefix(d["reason"], preflightRefusalPrefix)
}

// refusedIn reports whether refusal record d refuses the namespace of UID
// nsUID under agent bundle bundle. A record written before refusals were
// keyed by namespace UID refuses none: each namespace is preflighted
// again, once.
func refusedIn(d map[string]string, nsUID, bundle string) bool {
	return nsUID != "" && bundle != "" && refusalBundle(d[refusalKeyPrefix+nsUID]) == bundle
}

// refusalBundle is the bundle of a refused.<UID> value: before its token.
func refusalBundle(v string) string {
	b, _, _ := strings.Cut(v, "/")
	return b
}

// namespaceUID is the UID of namespace ns, read from the API server and
// never cached: a namespace recreated under the same name is another
// namespace, with its own preflight.
func (a *Agent) namespaceUID(ctx context.Context, ns string) (string, error) {
	n, err := a.kubeClient.CoreV1().Namespaces().Get(ctx, ns, metav1.GetOptions{})
	if err != nil {
		return "", err
	}
	if n.UID == "" {
		return "", fmt.Errorf("namespace %s has no UID", ns)
	}
	return string(n.UID), nil
}

// criuFallbackFor is the webhook's view: why the configuration uri falls
// back in namespace ns's scope, and the complete cachedir capture of rank
// ordinal.
//
// processConfig is the pod's (webhook.ProcessConfig). A record whose slot
// for the pod's ordinal holds another process configuration, and that a
// capture may replace (replaceableRecord), is not this configuration's
// failure: the pod does not fall back, and its instance's capture replaces
// the record. The record is marked reconfigured (groupReconfiguredKey), so
// a rank whose own slot still matches, such as a leader when a redeploy
// changed only the workers, does not fall back either: a fallback leader
// would keep its instance from ever capturing again.
func (a *Agent) criuFallbackFor(ctx context.Context, ns, uri string, ordinal int, processConfig string) (webhook.CRIUFallback, bool) {
	scope, err := a.criuGroupScope(ctx, ns)
	if err != nil {
		return webhook.CRIUFallback{}, false
	}
	key := criuGroupKeyDriver(uri, scope, a.keyDriver(ctx))
	// The cluster's drivers keep CRIU from serving (driver_gate.go): the
	// configuration falls back whatever its record says, or with none.
	reason := ""
	if why := a.driverGate(ctx); why != "" {
		reason = webhook.FallbackDriver
	} else {
		data, err := a.groupRecordData(ctx, key)
		if err != nil {
			if !apierrors.IsNotFound(err) {
				a.log.WithError(err).WithField("criuGroup", key).Warn("CRIU fallback: cannot read the group record")
			}
			return webhook.CRIUFallback{}, false
		}
		a.nameRecordLater(key, ns)
		nsUID := ""
		if isRefusal(data) {
			// Unread, the namespace is not taken for another: it falls
			// back, and the cachedir always serves.
			if nsUID, err = a.namespaceUID(ctx, ns); err != nil {
				a.log.WithError(err).WithField("criuGroup", key).Warn("CRIU fallback: cannot read the namespace's UID for the record's refusal")
			}
		}
		reason = criuFallbackReason(data, time.Now(), a.currentBundle(), nsUID)
		if reason != "" && otherConfiguration(data, ordinal, processConfig, time.Now()) {
			a.log.WithFields(logrus.Fields{"criuGroup": key, "state": data["state"]}).
				Info("CRIU fallback: the record is of another process configuration; the pod's instance captures again")
			reason = ""
			if data[groupReconfiguredKey] == "" {
				a.markReconfigured(ctx, key, ordinal, processConfig)
			}
		} else if reason != "" && data[groupReconfiguredKey] != "" && replaceableRecord(data, time.Now()) {
			a.log.WithFields(logrus.Fields{"criuGroup": key, "state": data["state"], "reconfiguredAt": data[groupReconfiguredKey]}).
				Info("CRIU fallback: a pod of another process configuration was admitted for the record; the pod's instance captures again")
			reason = ""
		}
	}
	if reason == "" {
		return webhook.CRIUFallback{}, false
	}
	fb := webhook.CRIUFallback{Reason: reason}
	rec, err := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace()).Get(ctx, cachedirRecordName(key), metav1.GetOptions{})
	if n := strconv.Itoa(ordinal); err == nil && rec.Data["rank."+n] == cachedirComplete && rec.Data["format."+n] == cachedirFormat {
		fb.Capture = webhook.FallbackCaptureID(key, ordinal)
	}
	return fb, true
}

// otherConfiguration reports whether a record's slot for rank ordinal holds
// another process configuration than processConfig, and the record may be
// replaced by a capture of this one.
func otherConfiguration(data map[string]string, ordinal int, processConfig string, now time.Time) bool {
	slot := data[fmt.Sprintf("processConfig.%d", ordinal)]
	if slot == "" || processConfig == "" || !replaceableRecord(data, now) {
		return false
	}
	return len(webhook.ProcessConfigChanges(slot, processConfig)) > 0
}

// markReconfigured marks the failed group record of key (its instance's
// through an alias) reconfigured, if its slot for rank ordinal still holds
// another process configuration than processConfig: a failure under the
// library may have rewritten the record to processConfig since the caller
// read it (markFailedConfiguration), and that configuration's pods must
// keep falling back. A failure to mark is logged: the pods that see the
// record unmarked fall back as before.
func (a *Agent) markReconfigured(ctx context.Context, key string, ordinal int, processConfig string) {
	cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
	err := retry.RetryOnConflict(retry.DefaultRetry, func() error {
		cm, err := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
		if err == nil && cm.Data["state"] == criuGroupStateAlias {
			cm, err = cms.Get(ctx, criuGroupConfigMapName(cm.Data["alias"]), metav1.GetOptions{})
		}
		if err != nil {
			return err
		}
		switch cm.Data["state"] {
		case criuGroupStateFailed, criuGroupStateRestoreFailed, criuGroupStateGPUShareFailed:
		default:
			return nil // taken over meanwhile
		}
		if !otherConfiguration(cm.Data, ordinal, processConfig, time.Now()) {
			return nil // the record now holds this pod's configuration
		}
		if cm.Data[groupReconfiguredKey] != "" {
			return nil
		}
		cm.Data[groupReconfiguredKey] = time.Now().UTC().Format(time.RFC3339)
		_, err = cms.Update(ctx, cm, metav1.UpdateOptions{})
		return err
	})
	if err != nil {
		a.log.WithError(err).WithField("criuGroup", key).Warn("CRIU fallback: cannot mark the record reconfigured; its other ranks may still fall back")
	}
}

// markFailedConfiguration makes record data d, which a failure under the
// library of pod, rank ordinal, just marked, name the pod's process
// configuration as the one that failed: unless its slot already holds it,
// every slot is dropped (they may be of a configuration that no longer
// runs; an empty slot is not compared) and the pod's written, so the configuration's next pods fall back
// instead of failing under the library again. The reconfigured mark goes:
// the record is now of the configuration that runs.
func markFailedConfiguration(d map[string]string, pod *corev1.Pod, ordinal int) {
	delete(d, groupReconfiguredKey)
	if pod == nil || pod.Annotations[webhook.ProcessConfigAnnotation] == "" {
		return
	}
	slot := d[fmt.Sprintf("processConfig.%d", ordinal)]
	if slot != "" && len(webhook.ProcessConfigChanges(slot, pod.Annotations[webhook.ProcessConfigAnnotation])) == 0 {
		return
	}
	for k := range d {
		if strings.HasPrefix(k, "processConfig.") {
			delete(d, k)
		}
	}
	size, _ := strconv.Atoi(d["size"])
	recordProcessConfig(d, ordinal, pod, gpuContainer(pod), max(size, ordinal+1))
}

// groupRecordData returns the group record of key, through its alias when
// it is one: the instance's record a rank of several configurations
// belongs to.
func (a *Agent) groupRecordData(ctx context.Context, key string) (map[string]string, error) {
	cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
	cm, err := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	if err != nil {
		return nil, err
	}
	if cm.Data["state"] != criuGroupStateAlias {
		return cm.Data, nil
	}
	if cm, err = cms.Get(ctx, criuGroupConfigMapName(cm.Data["alias"]), metav1.GetOptions{}); err != nil {
		return nil, err
	}
	return cm.Data, nil
}

// podFallbackKey returns the group record key of a pod's own configuration
// in its namespace's scope, and its rank, from the identity the webhook
// stamped. The scope is the agent's to read, so a pod names only a key of
// its own tenant.
func (a *Agent) podFallbackKey(ctx context.Context, pod *corev1.Pod) (key string, ordinal int, err error) {
	uri := criuURI(pod)
	if uri == "" {
		return "", 0, errors.New("the pod carries no configuration")
	}
	ordinal, err = strconv.Atoi(pod.Annotations[modelvolume.CacheOrdinalAnnotation])
	if err != nil || ordinal < 0 {
		return "", 0, fmt.Errorf("the pod carries no rank: %q", pod.Annotations[modelvolume.CacheOrdinalAnnotation])
	}
	scope, err := a.criuGroupScope(ctx, pod.Namespace)
	if err != nil {
		return "", 0, err
	}
	return criuGroupKeyDriver(uri, scope, a.keyDriver(ctx)), ordinal, nil
}

// considerFallback runs the fallback's part of the agent for a pod on this
// node.
func (c *criuAutoRestorer) considerFallback(ctx context.Context, pod *corev1.Pod) {
	if pod.DeletionTimestamp != nil {
		return
	}
	if rootfsonly.IsPodReady(pod) {
		c.seenReady.Store(pod.UID, struct{}{})
	}
	c.considerGPUShareFailure(ctx, pod)
	c.considerFallbackCapture(ctx, pod)
	c.considerFallbackFetch(ctx, pod)
}

// fallbackAttempts are the attempted-map prefixes of the fallback's work
// on a pod.
var fallbackAttempts = []string{"gpushare-start/", "cachedir-capture/", "cachedir-fetch/"}

// forgetFallback drops what the fallback kept about a deleted pod.
func (c *criuAutoRestorer) forgetFallback(uid types.UID) {
	c.seenReady.Delete(uid)
	for _, p := range fallbackAttempts {
		c.attempted.Delete(p + string(uid))
	}
}

// failedStart returns the last failed termination of the pod's GPU
// container once it has failed gpushareFailedStarts times, and the pod is
// not Ready: "" otherwise.
func failedStart(pod *corev1.Pod) string {
	name, t, failures := lastFailure(pod)
	if t == nil || failures < gpushareFailedStarts {
		return ""
	}
	s := fmt.Sprintf("container %s failed %d times; last: %s, exit code %d, signal %d", name, failures, t.Reason, t.ExitCode, t.Signal)
	if m := strings.TrimSpace(t.Message); m != "" {
		s += ": " + truncateMiddle(m, terminationMessageMax)
	}
	return s
}

// terminationMessageMax bounds a container's termination message in a
// failure.
const terminationMessageMax = 512

// lastFailure is the pod's GPU container, its last failed termination and
// how many times it has failed; nil when it has not failed or the pod is
// Ready.
func lastFailure(pod *corev1.Pod) (name string, last *corev1.ContainerStateTerminated, failures int) {
	name = gpuContainer(pod)
	if name == "" || rootfsonly.IsPodReady(pod) {
		return name, nil, 0
	}
	for i := range pod.Status.ContainerStatuses {
		cs := &pod.Status.ContainerStatuses[i]
		if cs.Name != name {
			continue
		}
		t := cs.LastTerminationState.Terminated
		failures = int(cs.RestartCount)
		if cur := cs.State.Terminated; cur != nil && (cur.ExitCode != 0 || cur.Signal != 0) {
			t = cur
			failures++
		}
		if t == nil || (t.ExitCode == 0 && t.Signal == 0) {
			return name, nil, 0
		}
		return name, t, failures
	}
	return name, nil, 0
}

// killedFromOutside is whether a termination is a SIGKILL its process did
// not choose and the kernel's OOM killer did not send: the kubelet's, as
// a probe failed, or another's.
func killedFromOutside(t *corev1.ContainerStateTerminated) bool {
	return t != nil && (t.ExitCode == 137 || t.Signal == int32(syscall.SIGKILL)) && t.Reason != "OOMKilled"
}

// kubeletKillEventsTimeout bounds the read of a pod's events.
const kubeletKillEventsTimeout = 5 * time.Second

// killEventSlack is how long after a run's end its kill's event may be
// stamped: the kubelet records it as it stops the container.
const killEventSlack = 5 * time.Second

// kubeletKill is why the kubelet killed container of pod in its failed
// run t, from the pod's events: the "Killing" (e.g. "Container main failed
// liveness probe, will be restarted") and the probe failure before it
// ("Liveness probe failed: …") that happened during t, from its start to
// its end (killEventSlack after it); "" when no event of t says so or the
// events cannot be read. Exit code 137 alone does not tell a probe's kill
// from any other SIGKILL, and an earlier run's kill is not t's.
func (a *Agent) kubeletKill(ctx context.Context, pod *corev1.Pod, container string, t *corev1.ContainerStateTerminated) string {
	if a.kubeClient == nil || t == nil || t.StartedAt.IsZero() || t.FinishedAt.IsZero() {
		return ""
	}
	during := func(e *corev1.Event) bool {
		// A repeated event keeps its first and its last time: it belongs to
		// t when any of it falls in t's run.
		first, last := e.FirstTimestamp.Time, eventTime(e)
		if first.IsZero() {
			first = last
		}
		return !last.Before(t.StartedAt.Time) && !first.After(t.FinishedAt.Add(killEventSlack))
	}
	ctx, cancel := context.WithTimeout(ctx, kubeletKillEventsTimeout)
	defer cancel()
	evs, err := a.kubeClient.CoreV1().Events(pod.Namespace).List(ctx, metav1.ListOptions{FieldSelector: "involvedObject.uid=" + string(pod.UID)})
	if err != nil {
		a.log.WithError(err).WithField("pod", pod.Namespace+"/"+pod.Name).Debug("cannot read the pod's events for why it was killed")
		return ""
	}
	fieldPath := "spec.containers{" + container + "}"
	var killing, unhealthy *corev1.Event
	for i := range evs.Items {
		e := &evs.Items[i]
		if e.InvolvedObject.UID != pod.UID || e.InvolvedObject.FieldPath != fieldPath || !during(e) {
			continue
		}
		switch e.Reason {
		case "Killing":
			if killing == nil || eventTime(e).After(eventTime(killing)) {
				killing = e
			}
		case "Unhealthy":
			if unhealthy == nil || eventTime(e).After(eventTime(unhealthy)) {
				unhealthy = e
			}
		}
	}
	if killing == nil {
		return ""
	}
	why := "the kubelet: " + killing.Message
	if unhealthy != nil && !eventTime(unhealthy).After(eventTime(killing)) {
		why += " (" + unhealthy.Message + ")"
	}
	return truncateMiddle(why, terminationMessageMax)
}

// eventTime is when an event last happened.
func eventTime(e *corev1.Event) time.Time {
	switch {
	case !e.LastTimestamp.IsZero():
		return e.LastTimestamp.Time
	case !e.EventTime.IsZero():
		return e.EventTime.Time
	default:
		return e.FirstTimestamp.Time
	}
}

// considerGPUShareFailure marks the configuration of a pod that does not
// start under the gpushare library, and deletes the pod so its replacement
// is admitted without it; and clears the mark when a pod admitted without
// the library fails the same way.
func (c *criuAutoRestorer) considerGPUShareFailure(ctx context.Context, pod *corev1.Pod) {
	if pod.Annotations[webhook.CRIURestoreAnnotation] != "" || pod.Annotations[webhook.CRIUGroupAnnotation] != "" {
		return // a placeholder: a failed restore is the restorer's
	}
	if _, seen := c.seenReady.Load(pod.UID); seen {
		return
	}
	failure := failedStart(pod)
	if failure == "" {
		return
	}
	withLib := c.a.gpushareEnabledFor(pod)
	without := pod.Annotations[webhook.FallbackReasonAnnotation] == webhook.FallbackGPUShareFailed && !withLib
	if !withLib && !without {
		return
	}
	attempt := "gpushare-start/" + string(pod.UID)
	if _, done := c.attempted.LoadOrStore(attempt, struct{}{}); done {
		return
	}
	// Once per pod: the events say why a SIGKILL came, which its exit code
	// does not.
	if name, t, _ := lastFailure(pod); killedFromOutside(t) {
		if why := c.a.kubeletKill(ctx, pod, name, t); why != "" {
			failure += "; " + why
		}
	}
	log := c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "failure": failure})
	key, ordinal, err := c.a.podFallbackKey(ctx, pod)
	if err != nil {
		log.WithError(err).Info("gpushare: a pod failed to start; its configuration cannot be named, so it is not marked")
		return
	}
	// A failure to read or write the record is tried again on the pod's
	// next event.
	retryLater := func() { c.attempted.Delete(attempt) }
	bundle := c.a.currentBundle()
	if bundle == "" {
		log.Warn("gpushare: a pod failed to start; the node bundle version is unknown, so its configuration is not marked")
		return
	}
	log = log.WithField("criuGroup", key)
	// A pod on a faulty GPU fails with the library or without it: its
	// failure says nothing about the library, either way.
	if onFaultyGPU(c.a.onPodGPUFault(ctx, pod, gpuContainer(pod), errors.New(failure), log)) != nil {
		log.Warn("gpushare: the pod failed on a faulty GPU; that says nothing about the library, so its configuration is left as it is")
		return
	}
	if without {
		cleared, err := c.clearGPUShareFailed(ctx, key, bundle, failure)
		switch {
		case err != nil:
			retryLater()
			log.WithError(err).Warn("gpushare: cannot clear the configuration's mark")
		case cleared:
			log.Warn("gpushare: the pod fails without the library as it did with it; the library was not the cause, so the configuration gets it again")
		}
		return
	}
	evidence := c.a.gpushareFailureEvidence(ctx, pod, log)
	marked, err := c.markGPUShareFailed(ctx, key, bundle, failure, evidence, pod, ordinal)
	if err != nil {
		retryLater()
		log.WithError(err).Warn("gpushare: cannot mark the configuration; the pod is left as it is")
		return
	}
	c.a.nameRecordLater(key, pod.Namespace)
	if !marked {
		return
	}
	c.observeGPUShareFailed(ctx, pod, log)
	if !podRecreatedOnDelete(pod) {
		// Deleted, it would just be gone. Left as it is, it goes on as it
		// would without nvsnap; its configuration's next pods start
		// without the library.
		log.Warn("gpushare: the pod never started under the library; its configuration falls back to the cachedir without it. Nothing would recreate the pod, so it is left as it is")
		return
	}
	log.Warn("gpushare: the pod never started under the library; its configuration falls back to the cachedir without it, and the pod is replaced")
	// Its logs go with it: the end of the failed run's, into the agent's.
	c.a.logFailedRunTail(ctx, pod, gpuContainer(pod), log)
	if err := c.a.deletePodRetrying(ctx, pod.Namespace, pod.Name, pod.UID); err != nil {
		log.WithError(err).Warn("gpushare: cannot delete the pod; its replacement will be admitted without the library")
	}
}

// markGPUShare records on group record data d that the configuration does
// not start under the library with bundle. A usable record (its pods
// restore and never start under the library), one being captured, or one
// whose mark was cleared under bundle, is left alone.
func markGPUShare(d map[string]string, bundle, failure string, now time.Time) bool {
	if recordUsable(d) || d[groupGPUShareClearedKey] == bundle {
		return false
	}
	switch d["state"] {
	case "", criuGroupStateFailed, criuGroupStateRestoreFailed:
		d[groupGPUSharePreviousKey] = d["state"]
	case criuGroupStateGPUShareFailed:
		if d[groupAgentBundleKey] == bundle {
			d[groupGPUShareFailureKey] = truncate(failure, groupReasonMax)
			return true
		}
	case criuGroupStateCapturing:
		started, err := time.Parse(time.RFC3339, d["startedAt"])
		if err == nil && now.Sub(started) <= criuGroupCaptureTimeout+10*time.Minute {
			return false
		}
		d[groupGPUSharePreviousKey] = criuGroupStateFailed
	default:
		return false
	}
	d["state"], d[groupAgentBundleKey] = criuGroupStateGPUShareFailed, bundle
	d[groupGPUShareFailureKey] = truncate(failure, groupReasonMax)
	return true
}

// clearGPUShare undoes the mark of bundle on d.
func clearGPUShare(d map[string]string, bundle, failure string) bool {
	if d["state"] != criuGroupStateGPUShareFailed || d[groupAgentBundleKey] != bundle {
		return false
	}
	d["state"] = d[groupGPUSharePreviousKey]
	if d["state"] == "" {
		// The mark made the record: it records nothing else.
		d["state"] = criuGroupStateFailed
	}
	d[groupGPUShareClearedKey] = bundle
	d[groupGPUShareFailureKey] = truncate("without the library too: "+failure, groupReasonMax)
	delete(d, groupGPUSharePreviousKey)
	return true
}

// markGPUShareFailed marks the group record of key (its instance's
// through an alias), creating it when there is none, and keeps the failed
// pod's evidence (gpushare_evidence.go) and process configuration
// (markFailedConfiguration; pod is rank ordinal) with the mark.
func (c *criuAutoRestorer) markGPUShareFailed(ctx context.Context, key, bundle, failure, evidence string, pod *corev1.Pod, ordinal int) (bool, error) {
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	target := key
	if cm, err := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{}); err == nil && cm.Data["state"] == criuGroupStateAlias {
		target = cm.Data["alias"]
	} else if apierrors.IsNotFound(err) {
		d := map[string]string{}
		markGPUShare(d, bundle, failure, time.Now())
		keepEvidence(d, evidence)
		markFailedConfiguration(d, pod, ordinal)
		_, err := cms.Create(ctx, &corev1.ConfigMap{
			ObjectMeta: metav1.ObjectMeta{Name: criuGroupConfigMapName(key), Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap"}},
			Data:       d,
		}, metav1.CreateOptions{})
		if err == nil {
			return true, nil
		}
		if !apierrors.IsAlreadyExists(err) {
			return false, err
		}
	} else if err != nil {
		return false, err
	}
	marked := false
	err := c.updateGroupRecord(ctx, target, func(d map[string]string) bool {
		marked = markGPUShare(d, bundle, failure, time.Now())
		if marked {
			keepEvidence(d, evidence)
			markFailedConfiguration(d, pod, ordinal)
		}
		return marked
	})
	return marked, err
}

// clearGPUShareFailed clears the mark of bundle on the group record of key
// (its instance's through an alias).
func (c *criuAutoRestorer) clearGPUShareFailed(ctx context.Context, key, bundle, failure string) (bool, error) {
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	target := key
	cm, err := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
	if apierrors.IsNotFound(err) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if cm.Data["state"] == criuGroupStateAlias {
		target = cm.Data["alias"]
	}
	cleared := false
	err = c.updateGroupRecord(ctx, target, func(d map[string]string) bool {
		cleared = clearGPUShare(d, bundle, failure)
		return cleared
	})
	if apierrors.IsNotFound(err) {
		return false, nil
	}
	return cleared, err
}

// cachedirAllows reports whether rel (slash-separated, under the
// cachedir) is in a compile cache (webhook.CachedirCompileDirs, the only
// subtrees a capture holds) or, for a directory, on the way to one.
func cachedirAllows(rel string, dir bool) bool {
	for _, a := range webhook.CachedirCompileDirs {
		if rel == a || strings.HasPrefix(rel, a+"/") || (dir && (rel == "." || strings.HasPrefix(a, rel+"/"))) {
			return true
		}
	}
	return false
}

// cachedirManifest is what a cachedir capture holds, under its tree: the
// regular files with their sizes, the directories (empty ones included)
// and the symbolic links, which a fetch from another node does not carry.
type cachedirManifest struct {
	Format string            `json:"format,omitempty"`
	Files  []cachedirFile    `json:"files"`
	Dirs   []string          `json:"dirs,omitempty"`
	Links  map[string]string `json:"links,omitempty"`
	Bytes  int64             `json:"bytes"`
	Node   string            `json:"node,omitempty"`
	At     time.Time         `json:"capturedAt"`
}

type cachedirFile struct {
	Path string `json:"path"`
	Size int64  `json:"size"`
}

// claimCachedirRank makes this node the capturer of rank ordinal of key's
// cachedir: it creates the record or takes the rank over when nobody
// captured it or its capture went stale. False when another node holds or
// completed it.
func (c *criuAutoRestorer) claimCachedirRank(ctx context.Context, key string, ordinal int, now time.Time) (bool, error) {
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	n := strconv.Itoa(ordinal)
	claim := func(d map[string]string) {
		d["rank."+n], d["node."+n], d["startedAt."+n] = cachedirCapturing, c.a.config.NodeName, now.UTC().Format(time.RFC3339)
		delete(d, "bytes."+n)
		delete(d, "format."+n)
	}
	d := map[string]string{}
	claim(d)
	_, err := cms.Create(ctx, &corev1.ConfigMap{
		ObjectMeta: metav1.ObjectMeta{Name: cachedirRecordName(key), Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap"}},
		Data:       d,
	}, metav1.CreateOptions{})
	if err == nil {
		return true, nil
	}
	if !apierrors.IsAlreadyExists(err) {
		return false, err
	}
	rec, err := cms.Get(ctx, cachedirRecordName(key), metav1.GetOptions{})
	if err != nil {
		return false, err
	}
	if rec.Data == nil {
		rec.Data = map[string]string{}
	}
	switch rec.Data["rank."+n] {
	case cachedirComplete:
		if rec.Data["format."+n] == cachedirFormat {
			return false, nil
		} // else captured when the cachedir was HOME: captured again
	case cachedirCapturing:
		started, err := time.Parse(time.RFC3339, rec.Data["startedAt."+n])
		if err == nil && now.Sub(started) < cachedirCaptureStale {
			return false, nil
		}
	}
	claim(rec.Data)
	// The resource version makes the claim a compare-and-swap.
	if _, err := cms.Update(ctx, rec, metav1.UpdateOptions{}); err != nil {
		if apierrors.IsConflict(err) {
			return false, nil
		}
		return false, err
	}
	return true, nil
}

// endCachedirRank records the end of this node's capture of rank ordinal:
// complete with its bytes, or released for another pod to capture.
func (c *criuAutoRestorer) endCachedirRank(ctx context.Context, key string, ordinal int, bytes int64, ok bool) error {
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	n := strconv.Itoa(ordinal)
	return retry.RetryOnConflict(retry.DefaultRetry, func() error {
		rec, err := cms.Get(ctx, cachedirRecordName(key), metav1.GetOptions{})
		if err != nil {
			return err
		}
		if rec.Data["rank."+n] != cachedirCapturing || rec.Data["node."+n] != c.a.config.NodeName {
			return nil // taken over
		}
		if ok {
			rec.Data["rank."+n], rec.Data["bytes."+n] = cachedirComplete, strconv.FormatInt(bytes, 10)
			rec.Data["format."+n] = cachedirFormat
		} else {
			delete(rec.Data, "rank."+n)
			delete(rec.Data, "node."+n)
			delete(rec.Data, "startedAt."+n)
		}
		_, err = cms.Update(ctx, rec, metav1.UpdateOptions{})
		return err
	})
}

// cachedirSource is the host path, in the agent's view, of a pod's
// cachedir emptyDir.
func cachedirSource(pod *corev1.Pod) (string, error) {
	for i := range pod.Spec.Volumes {
		v := &pod.Spec.Volumes[i]
		if v.Name != webhook.CacheDirVolumeName {
			continue
		}
		if v.EmptyDir == nil {
			return "", fmt.Errorf("volume %s is not an emptyDir", v.Name)
		}
		return filepath.Join(cachedirPodsRoot, string(pod.UID), "volumes", "kubernetes.io~empty-dir", v.Name), nil
	}
	return "", fmt.Errorf("the pod has no %s volume", webhook.CacheDirVolumeName)
}

// considerFallbackCapture captures the cachedir of a fallback pod's rank
// once the pod has served for the warm-up and its tree has settled.
func (c *criuAutoRestorer) considerFallbackCapture(ctx context.Context, pod *corev1.Pod) {
	if pod.Annotations[webhook.FallbackReasonAnnotation] == "" || pod.Annotations[webhook.FallbackCaptureAnnotation] != "" ||
		!rootfsonly.IsPodReady(pod) {
		return
	}
	if _, busy := c.attempted.LoadOrStore("cachedir-capture/"+string(pod.UID), struct{}{}); busy {
		return
	}
	go func() {
		again, err := c.captureFallbackRank(ctx, pod)
		log := c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name})
		if err != nil {
			log.WithError(err).Warn("CRIU fallback: cachedir capture failed")
		}
		if again {
			c.attempted.Delete("cachedir-capture/" + string(pod.UID))
		}
	}()
}

// captureFallbackRank captures the pod's rank. again reports a capture
// that may succeed on a later event (the tree was still changing).
func (c *criuAutoRestorer) captureFallbackRank(ctx context.Context, pod *corev1.Pod) (again bool, err error) {
	defer metrics.Active("checkpoint")()
	key, ordinal, err := c.a.podFallbackKey(ctx, pod)
	if err != nil {
		return false, err
	}
	log := c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "criuGroup": key, "rank": ordinal})
	rec, err := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace()).Get(ctx, cachedirRecordName(key), metav1.GetOptions{})
	if n := strconv.Itoa(ordinal); err == nil && rec.Data["rank."+n] == cachedirComplete && rec.Data["format."+n] == cachedirFormat {
		return false, nil // another pod of the rank was captured
	}
	src, err := cachedirSource(pod)
	if err != nil {
		return false, err
	}
	select {
	case <-time.After(cachedirWarmup):
	case <-ctx.Done():
		return false, ctx.Err()
	}
	before, err := treeSignature(src)
	if err != nil {
		return true, err
	}
	select {
	case <-time.After(cachedirSettle):
	case <-ctx.Done():
		return false, ctx.Err()
	}
	if after, err := treeSignature(src); err != nil || after != before {
		log.Info("CRIU fallback: the cachedir is still changing; capturing on a later event")
		return true, err
	}
	if denied, derr := c.a.cachedirDenials(ctx, pod); derr != nil {
		return true, derr
	} else if len(denied) > 0 {
		log.WithField("env", denialNames(denied)).Warn("CRIU fallback: the pod points env into the cachedir where a credential may be kept; not capturing it")
		return false, nil
	}
	ok, err := c.claimCachedirRank(ctx, key, ordinal, time.Now())
	if err != nil || !ok {
		return false, err
	}
	id := webhook.FallbackCaptureID(key, ordinal)
	start := time.Now()
	man, err := c.a.writeCachedirCapture(src, id, func() error {
		if denied, derr := c.a.cachedirDenials(ctx, pod); derr != nil {
			return derr
		} else if len(denied) > 0 {
			return fmt.Errorf("a process of the pod now points %v into the cachedir; nothing is captured", denialNames(denied))
		}
		return nil
	})
	if err == nil {
		err = c.a.markCachedirReady(id)
	}
	if err != nil {
		c.observeCachedirCapture(ctx, pod, 0, err, time.Since(start), log)
		if endErr := c.endCachedirRank(context.WithoutCancel(ctx), key, ordinal, 0, false); endErr != nil {
			log.WithError(endErr).Warn("CRIU fallback: cannot release the rank")
		}
		return errors.Is(err, errCachedirChanged) || errors.Is(err, errCachedirRetry), err
	}
	if c.a.config.CatalogURL != "" {
		rctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 30*time.Second)
		if _, err := c.a.registerCheckpointInCatalog(rctx, id, pod.Namespace, pod.Name, gpuContainer(pod), "", man.Bytes, time.Since(start).Seconds(), false, CatalogInfo{}); err != nil {
			log.WithError(err).Warn("CRIU fallback: cannot register the capture; other nodes cannot fetch it")
		} else if err := c.a.registerAsPeer(rctx, id); err != nil {
			log.WithError(err).Warn("CRIU fallback: cannot advertise this node as the capture's source")
		}
		cancel()
	}
	if err := c.endCachedirRank(context.WithoutCancel(ctx), key, ordinal, man.Bytes, true); err != nil {
		return false, fmt.Errorf("record the rank complete: %w", err)
	}
	log.WithFields(logrus.Fields{"capture": id, "bytes": man.Bytes, "files": len(man.Files), "elapsed": time.Since(start).Round(time.Millisecond)}).
		Info("CRIU fallback: captured the rank's cachedir")
	c.observeCachedirCapture(ctx, pod, man.Bytes, nil, time.Since(start), log)
	return false, nil
}

// treeSignature summarizes a tree for the settle check: its entries,
// bytes and latest modification or status change.
func treeSignature(root string) (string, error) {
	var files, bytes, latest int64
	err := filepath.WalkDir(root, func(_ string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		info, err := d.Info()
		if err != nil {
			return err
		}
		files++
		if info.Mode().IsRegular() {
			bytes += info.Size()
		}
		if t := info.ModTime().UnixNano(); t > latest {
			latest = t
		}
		if st, ok := info.Sys().(*syscall.Stat_t); ok && st.Ctim.Nano() > latest {
			latest = st.Ctim.Nano()
		}
		return nil
	})
	return fmt.Sprintf("%d/%d/%d", files, bytes, latest), err
}

// writeCachedirCapture copies the cachedir at src into capture id under
// the checkpoint directory, in place (a pod on this node may mount the
// directory already), with owners and modes; the manifest last. The pod
// can write src while it is read, so it is read through an os.Root: no
// path resolves outside it. Its symbolic links are recorded in the
// manifest only, never made in the checkpoint directory, which the peers
// serve; the seed makes them in the pod's own cachedir.
//
// What it holds is decided by identity, not by name: no file with more
// than one link (it may be a credential anywhere in the volume). safe is
// asked again once the copy is done; an error from it, or a tree that
// changed while it was copied, keeps nothing; nil asks nothing more.
func (a *Agent) writeCachedirCapture(src, id string, safe func() error) (cachedirManifest, error) {
	man, err := a.copyCachedirCapture(src, id, safe)
	if err != nil {
		// Nothing of a refused or failed capture stays on the node.
		dir := filepath.Join(a.config.CheckpointDir, id)
		_ = os.RemoveAll(filepath.Join(dir, webhook.FallbackCaptureTree))
		_ = os.Remove(filepath.Join(dir, "."+cachedirManifestFile+".tmp"))
	}
	return man, err
}

// copyCachedirCapture is writeCachedirCapture but for the removal of what
// it copied when it fails.
func (a *Agent) copyCachedirCapture(src, id string, safe func() error) (cachedirManifest, error) {
	dir := filepath.Join(a.config.CheckpointDir, id)
	tree := filepath.Join(dir, webhook.FallbackCaptureTree)
	_ = os.Remove(filepath.Join(dir, cachedirManifestFile))
	if err := os.RemoveAll(tree); err != nil {
		return cachedirManifest{}, err
	}
	root, err := os.OpenRoot(src)
	if err != nil {
		return cachedirManifest{}, err
	}
	defer func() { _ = root.Close() }()
	// The tree must not change from here until the copy is done: what
	// was judged safe before it is what is copied.
	before, err := treeState(src)
	if err != nil {
		return cachedirManifest{}, err
	}
	man := cachedirManifest{Format: cachedirFormat, Links: map[string]string{}, Node: a.config.NodeName, At: time.Now().UTC()}
	beforeCachedirWalk()
	err = fs.WalkDir(root.FS(), ".", func(rel string, d fs.DirEntry, walkErr error) error {
		if dir := d != nil && d.IsDir(); !cachedirAllows(rel, dir) {
			if dir {
				return fs.SkipDir
			}
			return nil
		}
		if walkErr != nil {
			return walkErr
		}
		info, err := root.Lstat(rel)
		if err != nil {
			return err
		}
		dst := filepath.Join(tree, filepath.FromSlash(rel))
		switch {
		case info.IsDir():
			if err := os.MkdirAll(dst, 0o755); err != nil {
				return err
			}
			if rel != "." {
				man.Dirs = append(man.Dirs, rel)
			}
		case info.Mode()&os.ModeSymlink != 0:
			target, err := root.Readlink(rel)
			if err != nil {
				return err
			}
			man.Links[rel] = target
			return nil
		case info.Mode().IsRegular():
			n, err := copyConfinedFile(root, rel, dst, info)
			if err != nil {
				return err
			}
			if n < 0 {
				return nil // refused, or no longer a regular file
			}
			man.Files = append(man.Files, cachedirFile{Path: rel, Size: n})
			man.Bytes += n
		default:
			return nil // sockets, fifos: nothing an engine reads back
		}
		keepOwner(dst, info)
		return nil
	})
	if err != nil {
		return cachedirManifest{}, err
	}
	if after, serr := treeState(src); serr != nil || !maps.Equal(after, before) {
		return cachedirManifest{}, errors.Join(errCachedirChanged, serr)
	}
	if safe != nil {
		if serr := safe(); serr != nil {
			return cachedirManifest{}, serr
		}
	}
	b, err := json.Marshal(man)
	if err != nil {
		return cachedirManifest{}, err
	}
	tmp := filepath.Join(dir, "."+cachedirManifestFile+".tmp")
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return cachedirManifest{}, err
	}
	return man, os.Rename(tmp, filepath.Join(dir, cachedirManifestFile))
}

// entryState is what treeState records of one entry: any change to it
// (replaced, retargeted, written, renamed over) changes the record.
type entryState struct {
	id           inode
	mode         fs.FileMode
	size         int64
	mtime, ctime int64
	target       string
}

// treeState records every entry of the tree at root by path, for the
// capture's check that the tree did not change while it was taken.
func treeState(root string) (map[string]entryState, error) {
	out := map[string]entryState{}
	err := filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		info, err := d.Info()
		if err != nil {
			return err
		}
		e := entryState{id: inodeOf(info), mode: info.Mode(), size: info.Size(), mtime: info.ModTime().UnixNano()}
		if st, ok := info.Sys().(*syscall.Stat_t); ok {
			e.ctime = st.Ctim.Nano()
		}
		if info.Mode()&fs.ModeSymlink != 0 {
			if e.target, err = os.Readlink(p); err != nil {
				return err
			}
		}
		out[p] = e
		return nil
	})
	return out, err
}

// errCachedirChanged is a cachedir that changed while it was captured:
// nothing is captured, and a later event tries again.
var errCachedirChanged = errors.New("the cachedir changed while it was captured")

// beforeCachedirWalk runs between the resolution of the denied paths and
// the walk; a test hook.
var beforeCachedirWalk = func() {}

// cachedirProcRoot lists the node's processes; "" is the host's /proc
// (/host/proc when the agent mounts it there). A variable for tests.
var cachedirProcRoot = ""

func procRootForCachedir() string {
	if cachedirProcRoot != "" {
		return cachedirProcRoot
	}
	if _, err := os.Stat("/host/proc"); err == nil {
		return "/host/proc"
	}
	return "/proc"
}

// cachedirDenials judges the pod's cachedir env (webhook.CachedirJudge):
// as the spec sets it, and as each process of the pod that has the
// cachedir mounted runs with it, already expanded (Secret, ConfigMap and
// pod-field values included) with its working directory, against the
// mounts the process really has (its mountinfo: each mount's subtree,
// subPath and subPathExpr resolved, and what lies over the cachedir).
// Container IDs are read from the API at each call, so a container
// restarted since the pod was read is placed by its new ID.
//
// What cannot be judged denies: the pod gone or replaced, the cachedir on
// a medium its mounts cannot be told apart on, a process the agent cannot
// read, a process of the pod in no container the API names that sees the
// cachedir (the sandbox does not), and a container mounting the cachedir
// with a value the spec does not hold (valueFrom, envFrom) and no process
// seen, an init container that has run included. A pod the API cannot be
// asked about now is errCachedirRetry: neither judged nor denied.
func (a *Agent) cachedirDenials(ctx context.Context, pod *corev1.Pod) ([]webhook.CachedirDenial, error) {
	out := webhook.CachedirEnvDenied(pod)
	unseen := map[string]bool{}
	for _, cs := range [][]corev1.Container{pod.Spec.InitContainers, pod.Spec.Containers} {
		for i := range cs {
			c := &cs[i]
			if len(webhook.CachedirMounts(c)) > 0 {
				unseen[c.Name] = len(c.EnvFrom) > 0 || slices.ContainsFunc(c.Env, func(e corev1.EnvVar) bool { return e.ValueFrom != nil })
			}
		}
	}
	if len(unseen) == 0 {
		return out, nil
	}
	vol := slices.IndexFunc(pod.Spec.Volumes, func(v corev1.Volume) bool { return v.Name == webhook.CacheDirVolumeName })
	if vol < 0 || pod.Spec.Volumes[vol].EmptyDir == nil || pod.Spec.Volumes[vol].EmptyDir.Medium != corev1.StorageMediumDefault {
		return append(out, webhook.CachedirDenial{Name: "(the cachedir's mounts cannot be told apart)", Path: "."}), nil
	}
	live, err := a.kubeClient.CoreV1().Pods(pod.Namespace).Get(ctx, pod.Name, metav1.GetOptions{})
	switch {
	case apierrors.IsNotFound(err) || err == nil && live.UID != pod.UID:
		return append(out, webhook.CachedirDenial{Name: "(the pod is gone or replaced)", Path: "."}), nil
	case err != nil:
		return nil, fmt.Errorf("%w: read the pod's containers: %w", errCachedirRetry, err)
	}
	ids := map[string]string{} // container id: name
	sts := slices.Concat(live.Status.InitContainerStatuses, live.Status.ContainerStatuses)
	for i := range sts {
		if _, id, ok := strings.Cut(sts[i].ContainerID, "://"); ok && id != "" {
			ids[id] = sts[i].Name
		}
	}
	base := procRootForCachedir()
	ents, err := os.ReadDir(base)
	if err != nil {
		return append(out, webhook.CachedirDenial{Name: "(processes unreadable)", Path: "."}), nil
	}
	uid := string(pod.UID)
	marks := []string{"pod" + uid, "pod" + strings.ReplaceAll(uid, "-", "_")}
	for _, e := range ents {
		if _, err := strconv.Atoi(e.Name()); err != nil {
			continue
		}
		dir := filepath.Join(base, e.Name())
		cg, err := os.ReadFile(filepath.Join(dir, "cgroup")) //nolint:gosec // a /proc entry of the node
		if err != nil || !strings.Contains(string(cg), marks[0]) && !strings.Contains(string(cg), marks[1]) {
			continue // another pod's, or gone
		}
		name := ""
		for id, n := range ids {
			if strings.Contains(string(cg), id) {
				name = n
			}
		}
		mounts, sees, err := processMounts(dir, uid)
		switch {
		case ended(err):
			continue
		case err != nil:
			out = append(out, webhook.CachedirDenial{Name: "(a process of the pod unreadable)", Path: "."})
			continue
		case !sees:
			continue // the sandbox, or a container without the cachedir
		case name == "":
			out = append(out, webhook.CachedirDenial{Name: "(a process of a container the pod does not name)", Path: "."})
			continue
		}
		environ, eerr := os.ReadFile(filepath.Join(dir, "environ")) //nolint:gosec // a /proc entry of the node
		cwd, cerr := os.Readlink(filepath.Join(dir, "cwd"))
		if ended(eerr) || ended(cerr) {
			continue
		}
		if eerr != nil || cerr != nil {
			out = append(out, webhook.CachedirDenial{Name: "(a process of " + name + " unreadable)", Path: "."})
			continue
		}
		var env []corev1.EnvVar
		for _, kv := range strings.Split(string(environ), "\x00") {
			if k, v, ok := strings.Cut(kv, "="); ok {
				env = append(env, corev1.EnvVar{Name: k, Value: v})
			}
		}
		unseen[name] = false
		out = append(out, webhook.CachedirJudge(mounts, env, cwd)...)
	}
	for name, u := range unseen {
		if u {
			out = append(out, webhook.CachedirDenial{Name: "(" + name + ": env from references, no process seen)", Path: "."})
		}
	}
	return out, nil
}

// errCachedirRetry is a judgment that could not be made now (the API did
// not answer): the capture is not kept, and is tried on a later event.
var errCachedirRetry = errors.New("cannot judge the cachedir now")

// ended reports an error reading a /proc entry of a process that is gone.
func ended(err error) bool {
	return errors.Is(err, fs.ErrNotExist) || errors.Is(err, syscall.ESRCH)
}

// processMounts returns the mounts of the process at dir (a /proc entry),
// from its mountinfo, as the container sees them: a mount of the cachedir
// of the pod with uid (its source the volume's directory or one under it)
// as the cachedir volume at its subtree, and every other mount as another
// volume, so the deepest mount holding a path decides where it lands.
// sees reports a mount of the cachedir.
func processMounts(dir, uid string) (mounts []corev1.VolumeMount, sees bool, err error) {
	b, err := os.ReadFile(filepath.Join(dir, "mountinfo")) //nolint:gosec // a /proc entry of the node
	if err != nil {
		return nil, false, err
	}
	want := "/" + uid + "/volumes/kubernetes.io~empty-dir/" + webhook.CacheDirVolumeName
	for _, e := range parseMountinfo(string(b)) {
		vm := corev1.VolumeMount{Name: "(other)", MountPath: e.MountPoint}
		if _, sub, ok := strings.Cut(e.Root+"/", want+"/"); ok {
			vm.Name, vm.SubPath, sees = webhook.CacheDirVolumeName, strings.TrimSuffix(sub, "/"), true
		}
		mounts = append(mounts, vm)
	}
	return mounts, sees, nil
}

// denialNames are the env names of denied, never their values.
func denialNames(denied []webhook.CachedirDenial) []string {
	names := make([]string, 0, len(denied))
	for _, d := range denied {
		names = append(names, d.Name)
	}
	return names
}

// inode is a file's identity on the node.
type inode struct{ dev, ino uint64 }

func inodeOf(fi os.FileInfo) inode {
	st, ok := fi.Sys().(*syscall.Stat_t)
	if !ok {
		return inode{}
	}
	return inode{uint64(st.Dev), st.Ino} //nolint:unconvert // Dev is not uint64 on every platform
}

// copyConfinedFile copies rel, opened through root without blocking on
// anything but a regular file, to dst; it returns the bytes copied, -1
// when what was opened is not a regular file of one link.
func copyConfinedFile(root *os.Root, rel, dst string, info os.FileInfo) (int64, error) {
	in, err := root.OpenFile(rel, os.O_RDONLY|syscall.O_NONBLOCK|syscall.O_NOCTTY, 0)
	if err != nil {
		return 0, err
	}
	defer func() { _ = in.Close() }()
	st, err := in.Stat()
	if err != nil {
		return -1, err
	}
	if sys, ok := st.Sys().(*syscall.Stat_t); !st.Mode().IsRegular() || !ok || sys.Nlink != 1 {
		return -1, nil
	}
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, info.Mode().Perm())
	if err != nil {
		return 0, err
	}
	n, err := io.Copy(out, in)
	if cerr := out.Close(); err == nil {
		err = cerr
	}
	return n, err
}

// keepOwner gives dst the owner and mode src had; best effort, as the seed
// opens the copy to the engine's user anyway.
func keepOwner(dst string, info os.FileInfo) {
	if st, ok := info.Sys().(*syscall.Stat_t); ok {
		_ = os.Lchown(dst, int(st.Uid), int(st.Gid))
	}
	if info.Mode()&os.ModeSymlink == 0 {
		_ = os.Chmod(dst, info.Mode().Perm())
	}
}

// readCachedirManifest returns the manifest of capture dir.
func readCachedirManifest(dir string) (cachedirManifest, error) {
	var man cachedirManifest
	b, err := os.ReadFile(filepath.Join(dir, cachedirManifestFile))
	if err != nil {
		return man, err
	}
	err = json.Unmarshal(b, &man)
	return man, err
}

// validCachedirCapture is the one check of a cachedir capture, made by
// the node that serves it (cachedirServed) and the node that receives it
// (completeCachedirCapture): its manifest is of the compile caches only
// (cachedirFormat), names nothing outside them, and its tree holds
// exactly the regular files it lists, at their sizes, and directories.
func validCachedirCapture(dir string) (cachedirManifest, error) {
	man, err := readCachedirManifest(dir)
	if err != nil {
		return man, err
	}
	if man.Format != cachedirFormat {
		return man, errors.New("a capture from when the cachedir was HOME, which may hold credentials")
	}
	sizes := make(map[string]int64, len(man.Files))
	for _, f := range man.Files {
		if !cachedirAllows(f.Path, false) {
			return man, fmt.Errorf("%s is outside the compile caches", f.Path)
		}
		sizes[f.Path] = f.Size
	}
	for l := range man.Links {
		if !cachedirAllows(l, false) {
			return man, fmt.Errorf("%s is outside the compile caches", l)
		}
	}
	for _, d := range man.Dirs {
		if !cachedirAllows(d, true) {
			return man, fmt.Errorf("%s is outside the compile caches", d)
		}
	}
	tree := filepath.Join(dir, webhook.FallbackCaptureTree)
	seen := 0
	err = filepath.WalkDir(tree, func(p string, d fs.DirEntry, err error) error { //nolint:gosec // dir is a capture in the agent's own checkpoint directory
		if errors.Is(err, fs.ErrNotExist) && p == tree {
			return nil // nothing fetched yet: the files are counted below
		}
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(tree, p)
		rel = filepath.ToSlash(rel)
		want, listed := sizes[rel]
		fi, err := d.Info()
		if err != nil {
			return err
		}
		if !listed || !fi.Mode().IsRegular() || fi.Size() != want {
			return fmt.Errorf("%s: %d bytes of mode %v, not as the manifest lists it", rel, fi.Size(), fi.Mode())
		}
		seen++
		return nil
	})
	if err == nil && seen != len(sizes) {
		err = fmt.Errorf("%d of the %d files the manifest lists are in the capture", seen, len(sizes))
	}
	return man, err
}

// completeCachedirCapture checks capture dir (validCachedirCapture), and
// makes the directories a fetch does not carry. Its links are the seed's
// to make.
func completeCachedirCapture(dir string) error {
	man, err := validCachedirCapture(dir)
	if err != nil {
		return err
	}
	tree := filepath.Join(dir, webhook.FallbackCaptureTree)
	for _, d := range man.Dirs {
		p, err := joinWithinRoot(tree, d)
		if err != nil {
			return err
		}
		if err := os.MkdirAll(p, 0o755); err != nil {
			return err
		}
	}
	return nil
}

// cachedirReadyDir is the per-capture directory a seeding pod mounts.
func (a *Agent) cachedirReadyDir(id string) string {
	return filepath.Join(a.config.CheckpointDir, webhook.FallbackReadySubdir, id)
}

// markCachedirReady tells the pods seeded from capture id on this node
// that it is whole.
func (a *Agent) markCachedirReady(id string) error {
	dir := a.cachedirReadyDir(id)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, webhook.FallbackReadyFile), nil, 0o644)
}

// considerFallbackFetch brings the capture a pod is seeded from to this
// node and marks it ready. The pod may name only its own rank's capture.
func (c *criuAutoRestorer) considerFallbackFetch(ctx context.Context, pod *corev1.Pod) {
	id := pod.Annotations[webhook.FallbackCaptureAnnotation]
	if id == "" {
		return
	}
	if _, done := c.attempted.LoadOrStore("cachedir-fetch/"+string(pod.UID), struct{}{}); done {
		return
	}
	log := c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "capture": id})
	key, ordinal, err := c.a.podFallbackKey(ctx, pod)
	if err != nil || webhook.FallbackCaptureID(key, ordinal) != id {
		log.WithError(err).Warn("CRIU fallback: the pod names a capture that is not its own rank's; not fetching it")
		return
	}
	if _, err := os.Stat(filepath.Join(c.a.cachedirReadyDir(id), webhook.FallbackReadyFile)); err == nil {
		if completeCachedirCapture(filepath.Join(c.a.config.CheckpointDir, id)) == nil {
			return
		}
		// Marked ready by an earlier agent, of a capture that may hold
		// credentials: it goes, and the capture the record names now is
		// fetched in its place.
		log.Warn("CRIU fallback: withdrawing a capture this node holds from when the cachedir was HOME")
		_ = os.Remove(filepath.Join(c.a.cachedirReadyDir(id), webhook.FallbackReadyFile))
		_ = clearFiles(filepath.Join(c.a.config.CheckpointDir, id))
	}
	go func() {
		start := time.Now()
		if err := c.a.fetchCachedirCapture(ctx, id); err != nil {
			log.WithError(err).Warn("CRIU fallback: cannot bring the capture to this node; the pod starts without it")
			return
		}
		log.WithField("elapsed", time.Since(start).Round(time.Millisecond)).Info("CRIU fallback: the capture is on this node")
	}()
}

// fetchCachedirCapture fetches capture id like a checkpoint, checks it
// against its manifest and marks it ready.
func (a *Agent) fetchCachedirCapture(ctx context.Context, id string) error {
	if err := a.EnsureLocal(ctx, id); err != nil {
		return err
	}
	if err := completeCachedirCapture(filepath.Join(a.config.CheckpointDir, id)); err != nil {
		// Not kept: a kept manifest would stop every later fetch.
		_ = clearFiles(filepath.Join(a.config.CheckpointDir, id))
		return fmt.Errorf("the fetched capture is not whole: %w", err)
	}
	return a.markCachedirReady(id)
}

// cachedirCaptureComplete reports a cachedir capture that is whole and
// valid (validCachedirCapture): this node may serve it, and need not fetch
// it again.
func cachedirCaptureComplete(dir string) bool {
	if !strings.HasPrefix(filepath.Base(dir), webhook.FallbackCapturePrefix) {
		return false
	}
	_, err := validCachedirCapture(dir)
	return err == nil
}

// cachedirServeSets holds, by capture directory, what cachedirServed
// found in a valid capture, with the manifest it read: a peer fetches a
// capture one file a request, and the check reads the whole capture. A
// capture is rewritten with a new manifest (writeCachedirCapture).
var cachedirServeSets sync.Map

type cachedirServeSet struct {
	manifest    inode
	mtime       time.Time
	files, dirs map[string]bool
}

// cachedirServed returns what of checkpoint id the peer API may serve,
// by slash-separated path under the checkpoint and whether it is a
// directory; nil for a cachedir capture the receiving side would refuse
// (validCachedirCapture), which is not served at all. Of a valid one, it
// is the manifest, the files it lists and the directories on the way to
// them. cachedir is false for a checkpoint that is not a cachedir capture.
// The set is kept by the manifest's identity; fresh judges the tree again
// (a listed file removed without a new manifest is seen only so).
func (a *Agent) cachedirServed(id string, fresh bool) (serves func(rel string, dir bool) bool, cachedir bool) {
	if !strings.HasPrefix(id, webhook.FallbackCapturePrefix) {
		return nil, false
	}
	dir := filepath.Join(a.config.CheckpointDir, id)
	fi, err := os.Stat(filepath.Join(dir, cachedirManifestFile))
	if err != nil {
		return nil, true
	}
	set, ok := cachedirServeSets.Load(dir)
	if s, _ := set.(cachedirServeSet); fresh || !ok || s.manifest != inodeOf(fi) || !s.mtime.Equal(fi.ModTime()) {
		man, err := validCachedirCapture(dir)
		if err != nil {
			cachedirServeSets.Delete(dir)
			return nil, true
		}
		s = cachedirServeSet{manifest: inodeOf(fi), mtime: fi.ModTime(), files: map[string]bool{cachedirManifestFile: true}, dirs: map[string]bool{".": true}}
		for _, f := range man.Files {
			p := path.Join(webhook.FallbackCaptureTree, f.Path)
			s.files[p] = true
			for d := path.Dir(p); !s.dirs[d]; d = path.Dir(d) {
				s.dirs[d] = true
			}
		}
		cachedirServeSets.Store(dir, s)
		set = s
	}
	files, dirs := set.(cachedirServeSet).files, set.(cachedirServeSet).dirs
	return func(rel string, dir bool) bool {
		rel = path.Clean(rel)
		if dir {
			return dirs[rel]
		}
		return files[rel]
	}, true
}
