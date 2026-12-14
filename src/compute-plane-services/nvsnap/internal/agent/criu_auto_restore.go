// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// CRIU auto-restore. With CRIU as the cluster's capture method, the webhook
// admits a pod whose nvsnap.io/restore-from names a CRIU capture as its own
// restore placeholder (internal/webhook/criu_restore.go). This controller,
// on the pod's node, restores the checkpoint into it once its container
// runs. A failed restore marks the checkpoint blocked, so the webhook starts
// the pod's replacements fresh, and deletes the pod so its controller
// creates that replacement.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/informers"
	"k8s.io/client-go/tools/cache"
	"k8s.io/client-go/util/retry"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/checkpointstore"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

const (
	// criuRestoreFailedConfigMap lists checkpoints that failed to restore
	// (key: checkpoint id, value: when and why).
	criuRestoreFailedConfigMap = "nvsnap-criu-restore-failed"
	// criuAutoRestoreTimeout bounds a restore, the fetch of a checkpoint
	// from another node's copy included (a rank of a large model holds
	// its GPU memory: a TB and more).
	criuAutoRestoreTimeout = 60 * time.Minute
	criuBlockedCacheTTL    = 10 * time.Second
)

// criuIsDefault reports whether CRIU is this cluster's capture method
// (chart value agent.captureMethod).
func criuIsDefault() bool { return !RootfsIsDefault() }

// criuRestoreTarget returns the checkpoint and container of a pod the
// webhook prepared for a CRIU restore, once that container runs.
func criuRestoreTarget(pod *corev1.Pod) (checkpointID, container string, ready bool) {
	checkpointID = pod.Annotations[webhook.CRIURestoreAnnotation]
	container = pod.Annotations[webhook.CRIURestoreContainerAnnotation]
	if checkpointID == "" || container == "" || pod.DeletionTimestamp != nil || pod.Status.Phase != corev1.PodRunning ||
		pod.Annotations[webhook.CRIURestoredAnnotation] != "" || coldStarted(pod) {
		return checkpointID, container, false
	}
	for _, cs := range pod.Status.ContainerStatuses {
		if cs.Name == container {
			return checkpointID, container, cs.State.Running != nil
		}
	}
	return checkpointID, container, false
}

// criuReservePIDArgs raises the next pid of the pod's pid namespace above
// the dumped range. The placeholder cannot: function pods are not
// privileged. ns_last_pid applies to the writer's own pid namespace, so
// entering only that namespace is enough.
func criuReservePIDArgs(hostPID int) []string {
	return []string{"-t", strconv.Itoa(hostPID), "-p", "--", "/bin/sh", "-c",
		fmt.Sprintf("echo %d > /proc/sys/kernel/ns_last_pid", reservedPIDFloor*2)}
}

// criuAutoRestorer restores CRIU checkpoints into the placeholder pods on
// this node.
type criuAutoRestorer struct {
	a *Agent
	// bundleWaitSince: leader pod UID -> when its capture first found a
	// companion's node bundle missing (companionBundlesPending).
	bundleWaitSince sync.Map
	// agentWaitSince: leader pod UID -> when its capture first found a
	// node of the instance whose agent is not running yet.
	agentWaitSince sync.Map
	// bundleMissSince: placeholder pod UID/version -> when a fetch first
	// found that version on no peer, unbroken since; bundleFailingSince:
	// -> when its fetch first failed, for any reason (bundle_versions.go).
	bundleMissSince    sync.Map
	bundleFailingSince sync.Map
	// bundleServed: placeholder pod UID/version -> struct{}: a peer served
	// the version while its fetch was failing, so it exists.
	bundleServed sync.Map
	// fetchBundle fetches a bundle version from a peer; nil: the agent's
	// own (tests stub it).
	fetchBundle func(ctx context.Context, id string) error
	attempted   sync.Map // pod UID -> struct{}
	goneSince   sync.Map // restored pod UID -> when its engine was first seen gone
	verdicts    sync.Map // pod UID, checkpoint, group key -> why its restore is refused ("" admitted); restore_trust.go
	seenReady   sync.Map // pod UID -> struct{}: seen Ready, so its failures are not a failed start (criu_fallback.go)
	// captureDecided: leader pod UID -> struct{}: whether its instance is
	// captured is settled (captured, failed or refused), so it is not
	// held out of service for it (capture_hold.go).
	captureDecided sync.Map
	// readyObserved: pod UID -> struct{}: its start was recorded
	// (lifecycle_metrics.go); pods Ready before watchStart are not.
	readyObserved sync.Map
	// companionFailures: leader pod UID -> int: its instance's companions
	// could not be told this many times in a row (criu_group.go).
	companionFailures sync.Map
	watchStart        time.Time

	mu        sync.Mutex
	blocked   map[string]bool
	blockedAt time.Time
}

func (a *Agent) startCRIUAutoRestore(ctx context.Context) error {
	if !criuIsDefault() {
		return nil
	}
	if a.kubeClient == nil || a.config.NodeName == "" {
		return fmt.Errorf("CRIU auto-restore needs the kube client and the node name")
	}
	c := a.criuRestorer()
	c.watchStart = time.Now()
	a.publishBuildInfo()
	go c.recoverInterruptedCaptures(ctx, c.watchStart)
	factory := informers.NewSharedInformerFactoryWithOptions(a.kubeClient, 30*time.Second,
		informers.WithTweakListOptions(func(o *metav1.ListOptions) { o.FieldSelector = "spec.nodeName=" + a.config.NodeName }))
	informer := factory.Core().V1().Pods().Informer()
	handle := func(obj any) {
		if pod, ok := obj.(*corev1.Pod); ok {
			c.consider(ctx, pod)
		}
	}
	if _, err := informer.AddEventHandler(cache.ResourceEventHandlerFuncs{
		AddFunc:    handle,
		UpdateFunc: func(_, obj any) { handle(obj) },
		DeleteFunc: func(obj any) {
			if t, ok := obj.(cache.DeletedFinalStateUnknown); ok {
				obj = t.Obj
			}
			if pod, ok := obj.(*corev1.Pod); ok {
				c.forgetPod(pod)
			}
		},
	}); err != nil {
		return fmt.Errorf("CRIU auto-restore: %w", err)
	}
	go factory.Start(ctx.Done())
	go func() {
		// Records of pods deleted while no agent ran.
		if cache.WaitForCacheSync(ctx.Done(), informer.HasSynced) {
			onNode := map[types.UID]bool{}
			for _, obj := range informer.GetStore().List() {
				if pod, ok := obj.(*corev1.Pod); ok {
					onNode[pod.UID] = true
				}
			}
			c.sweepRestoreRecords(onNode)
		}
	}()
	a.log.WithField("node", a.config.NodeName).Info("CRIU auto-restore: watching this node's pods")
	return nil
}

func (a *Agent) criuRestorer() *criuAutoRestorer {
	a.criuRestoreOnce.Do(func() { a.criuRestore = &criuAutoRestorer{a: a} })
	return a.criuRestore
}

func (c *criuAutoRestorer) consider(ctx context.Context, pod *corev1.Pod) {
	c.ensurePlaceholderBundles(ctx, pod)
	c.considerFallback(ctx, pod)
	c.considerReservePIDs(ctx, pod)
	c.considerCaptureHold(ctx, pod, c.considerGroupCapture(ctx, pod))
	c.considerCompanionPlaceholder(ctx, pod)
	c.considerRestored(ctx, pod)
	c.considerRestoredCondition(ctx, pod)
	c.considerColdStart(ctx, pod)
	c.considerRestoredIdentity(ctx, pod)
	c.considerRestoredStacks(ctx, pod)
	c.considerTeardown(ctx, pod)
	c.observePodReady(ctx, pod)
	if c.considerRefusing(ctx, pod) {
		return
	}
	if !c.admitted(ctx, pod) {
		return
	}
	c.prefetch(ctx, pod)
	if isGroupPlaceholder(pod) {
		c.considerGroupRestore(ctx, pod)
		return
	}
	id, container, ready := criuRestoreTarget(pod)
	if !ready {
		return
	}
	if _, done := c.attempted.LoadOrStore(pod.UID, struct{}{}); done {
		return
	}
	go c.restore(ctx, pod.Namespace, pod.Name, pod.UID, id, container, pod.Annotations[webhook.CRIUGroupAnnotation], kubeDiscoveryRank(pod))
}

// admitted reports whether the restorer may act on pod's restore
// annotations (restore_trust.go). A pod refused is left as it is: nothing
// is fetched or restored for it, no checkpoint is blocked and the pod is
// not deleted, which a controller recreating it with the same annotations
// would only repeat.
func (c *criuAutoRestorer) admitted(ctx context.Context, pod *corev1.Pod) bool {
	if pod.DeletionTimestamp != nil || pod.Annotations[webhook.CRIURestoredAnnotation] != "" || coldStarted(pod) {
		return true // nothing to fetch or restore; considerRestored has its own check
	}
	why, err := c.restoreRefusal(ctx, pod)
	log := c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name,
		"checkpoint": pod.Annotations[webhook.CRIURestoreAnnotation], "criuGroup": pod.Annotations[webhook.CRIUGroupAnnotation]})
	if err != nil {
		log.WithError(err).Warn("CRIU restore: cannot verify the pod's restore yet; trying again on its next event")
		return false
	}
	if why != "" {
		if _, logged := c.attempted.LoadOrStore("refused/"+string(pod.UID), struct{}{}); !logged {
			log.WithField("reason", why).Warn("CRIU restore refused: the pod names a restore it may not have; leaving it as it is")
		}
		return false
	}
	return true
}

// errCheckpointUnavailable marks a restore that did not run: the
// checkpoint could not be brought to the node. It says nothing about the
// checkpoint itself.
var errCheckpointUnavailable = errors.New("the checkpoint could not be brought to this node")

// prefetch starts fetching the checkpoint of a placeholder scheduled on
// this node, while its containers start: the restore finds it local.
func (c *criuAutoRestorer) prefetch(ctx context.Context, pod *corev1.Pod) {
	id := pod.Annotations[webhook.CRIURestoreAnnotation]
	if id == "" || pod.Annotations[webhook.CRIURestoredAnnotation] != "" || coldStarted(pod) || pod.DeletionTimestamp != nil || pod.Spec.NodeName == "" {
		return
	}
	if localCheckpointComplete(c.a.config.CheckpointDir, id) {
		return
	}
	if _, busy := c.attempted.LoadOrStore("fetch/"+id, struct{}{}); busy {
		return
	}
	go func() {
		defer c.attempted.Delete("fetch/" + id)
		fctx, cancel := context.WithTimeout(ctx, criuAutoRestoreTimeout)
		defer cancel()
		// The pod was admitted for this checkpoint (admitted): the rails
		// may copy it over the pod's own NICs (rails_netns.go).
		fctx = withRailsPod(fctx, pod.DeepCopy())
		log := c.a.log.WithFields(logrus.Fields{"pod": pod.Namespace + "/" + pod.Name, "checkpoint": id})
		t0 := time.Now()
		if err := c.a.EnsureLocal(fctx, id); err != nil {
			log.WithError(err).Warn("CRIU restore: prefetch of the checkpoint failed; the restore fetches it again")
			return
		}
		log.WithField("duration", time.Since(t0).Round(time.Second).String()).Info("CRIU restore: checkpoint fetched to this node")
	}()
}

func (c *criuAutoRestorer) restore(ctx context.Context, ns, pod string, uid types.UID, id, container, groupKey string, kube bool) {
	defer metrics.Active("restore")()
	a := c.a
	log := a.log.WithFields(logrus.Fields{"pod": ns + "/" + pod, "checkpoint": id, "container": container})
	rctx, cancel := context.WithTimeout(ctx, criuAutoRestoreTimeout)
	defer cancel()
	t0 := time.Now()
	ref := &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: pod, UID: uid}}
	// Registrations left for after the restore (kube_discovery.go).
	var laterRegs []pendingRegistration
	var refusedPod *corev1.Pod
	// When the restore returned: the restored mark's time.
	var finished time.Time
	err := func() error {
		if why := c.driverMismatch(rctx, groupKey); why != "" {
			// Not run, and not held against the capture: the replacement is
			// admitted under the cluster's drivers as they are now.
			return fmt.Errorf("%w: %s", errCheckpointUnavailable, why)
		}
		// Before the restore, as a group's (kube_discovery.go): a worker
		// that registers through Kubernetes is routed to only once its
		// registration names this pod.
		if kube {
			if groupKey == "" {
				return fmt.Errorf("%w: a worker that registers through Kubernetes restores only from a group record, which keeps its registration", errCheckpointUnavailable)
			}
			p, gerr := a.kubeClient.CoreV1().Pods(ns).Get(rctx, pod, metav1.GetOptions{})
			if gerr == nil && p.UID != uid {
				gerr = fmt.Errorf("pod %s/%s was replaced", ns, pod)
			}
			if gerr != nil {
				return fmt.Errorf("%w: placeholder: %w", errCheckpointUnavailable, gerr)
			}
			later, werr := c.writeGroupRegistrations(rctx, groupKey, []*corev1.Pod{p})
			if werr != nil {
				return fmt.Errorf("%w: registrations: %w", errCheckpointUnavailable, werr)
			}
			laterRegs = later
		}
		keeper, target, ierr := c.loneIdentityBeforeRestore(rctx, ctx, groupKey, ns, pod, uid, id, log)
		if ierr != nil {
			refusedPod = target
			return ierr
		}
		req := RestoreRequest{
			CheckpointID:             id,
			PlaceholderNamespace:     ns,
			PlaceholderPodName:       pod,
			PlaceholderContainerName: container,
			ReservePIDs:              true,
		}
		if keeper != nil {
			// The identity is set up for pod uid, which the wait for the
			// captured lease may have outlived: the pod is read again, and
			// the restore takes only that pod's container.
			if _, serr := c.samePlaceholder(rctx, ns, pod, uid, id); serr != nil {
				keeper.restored(serr)
				refusedPod = target
				return serr
			}
			req.PlaceholderPodUID = string(uid)
		}
		_, err := restoreForRequest(a, rctx, req)
		finished = time.Now()
		keeper.restored(err)
		if errors.Is(err, errPlaceholderReplaced) {
			// Nothing restored: refused, so the replacement is left to its
			// own restore and nothing is counted.
			refusedPod = target
			return refuseIdentity(identityRefusedError, err)
		}
		// errNotPlaceholder: the pod runs its restored engine already, an
		// agent that restarted after the restore resumed the worker and
		// before it wrote the registration and marked the pod (a pod
		// named for a restore and not cold-started runs the placeholder
		// until restored: criuRestoreTarget). Its registration is written
		// now, as for a restore that just ran (applyRegistration updates
		// one written already), before the pod is marked restored, which
		// ends every retry.
		if err != nil && !errors.Is(err, errNotPlaceholder) {
			return err
		}
		// Restored, with no route to it when this fails: the pod is
		// deleted and its replacement restores again; the capture is not
		// at fault.
		if werr := a.writeRestoredRegistrations(context.WithoutCancel(rctx), laterRegs); werr != nil {
			return fmt.Errorf("%w: registrations: %w", errCheckpointUnavailable, werr)
		}
		return err
	}()
	record := func(change func(map[string]string) bool) {
		if groupKey != "" {
			if err := c.updateGroupRecord(context.WithoutCancel(ctx), groupKey, change); err != nil && !apierrors.IsNotFound(err) {
				log.WithError(err).Warn("CRIU auto-restore: cannot update the group record")
			}
		}
	}
	if err == nil {
		log.WithField("duration", time.Since(t0).Round(time.Millisecond).String()).Info("CRIU auto-restore: restored")
		c.observeRestore(groupKey, ref, a.nodeGPU(ctx, a.config.NodeName), 1, metrics.RestoreRestored, nil, time.Since(t0), log)
		c.recordLoneRestore(ctx, ns, pod, id, container, log)
		// The group record before the mark, which ends every retry: an
		// agent that stops between them retries and names the pod there.
		// A write that fails or times out (groupRecordWriteTimeout) is
		// logged and the pod marked all the same: it runs its restored
		// engine, and only its capture's verification waits on the record.
		took, now := time.Since(t0), time.Now()
		record(func(d map[string]string) bool {
			changed := recordRestored(d, id, string(uid)+"/"+container)
			return recordRestoreHistory(d, id, now, took, uid) || changed
		})
		a.markRestored(context.WithoutCancel(ctx), ns, pod, uid, finished, log)
		return
	}
	if ctx.Err() != nil {
		return // the agent stops; the next one restores the pod
	}
	if errors.Is(err, errIdentityRefused) {
		// Nothing restored, nothing held against the capture.
		if refusedPod == nil || refusedPod.UID == "" {
			refusedPod = &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: ns, Name: pod, UID: uid,
				Annotations: map[string]string{webhook.CRIURestoreAnnotation: id, webhook.CRIURestoreContainerAnnotation: container}}}
		}
		c.identityRefused(context.WithoutCancel(ctx), groupKey, id, []*corev1.Pod{refusedPod}, err, func() { c.attempted.Delete(uid) }, log)
		return
	}
	if errors.Is(err, errNotPlaceholder) {
		// Restored already (by this agent before a restart, which kept its
		// record), or a pod that runs its own workload: leave it be.
		log.WithError(err).Warn("CRIU auto-restore: the pod already runs its workload; not restoring, not deleting")
		// Restored by an agent that stopped before it recorded the restore
		// (its registration is written above): recorded now as the first
		// try records it, so the restored-pod watch acts on the engine's
		// death and removes its route (restored_watch.go). A record that
		// exists is the earlier agent's, kept as it is. The restore's
		// duration is not known: none is observed.
		rec, recorded := c.restoredRecordOf(uid)
		if !recorded {
			c.observeRestore(groupKey, ref, a.nodeGPU(ctx, a.config.NodeName), 1, metrics.RestoreRestored, nil, 0, log)
			if rerr := c.recordRestore(uid, restoreRecord{Checkpoint: id, Container: container, Namespace: ns, Pod: pod, At: time.Now().UTC()}); rerr != nil {
				log.WithError(rerr).Warn("CRIU auto-restore: cannot record the restore; its engine is not watched")
			}
		}
		// The group record names the pod whether or not the node's record
		// exists: an agent that stopped after it wrote that record and
		// before the group record leaves the capture unverified otherwise
		// (restored_verify.go). Not for a restore recorded failed: its
		// engine died, and it does not verify the capture.
		if !rec.Failed {
			record(func(d map[string]string) bool { return recordRestored(d, id, string(uid)+"/"+container) })
		}
		// The earlier agent's restore finished before its record.
		at := finished
		if recorded {
			at = rec.At
		}
		a.markRestored(context.WithoutCancel(ctx), ns, pod, uid, at, log)
		return
	}
	outcome := metrics.RestoreFailed
	fault := onFaultyGPU(err)
	switch {
	case errors.Is(err, errCheckpointUnavailable):
		outcome = metrics.RestoreNotRun
	case fault != nil:
		outcome = metrics.RestoreGPUFault
	}
	c.observeRestore(groupKey, ref, a.nodeGPU(ctx, a.config.NodeName), 1, outcome, err, 0, log)
	inPlace := false
	switch {
	case errors.Is(err, errNIXLResumeUnavailable):
		// The node's, not the checkpoint's nor the configuration's: not a
		// stall (recordFailure). The pod starts cold in place, where a
		// replacement could land on this node again.
		log.WithError(err).Warn("CRIU auto-restore refused: this node cannot resume the pod's NIXL KV connector; the pod starts cold in place")
		record(func(d map[string]string) bool { return recordFailure(d, id, false, err) })
		inPlace = a.coldInPlaceAllowed(context.WithoutCancel(ctx), ns, uid, kube, log)
	case fault != nil:
		log.WithError(err).Warn("CRIU auto-restore failed on a faulty GPU; it is not counted against the checkpoint, and the pod is deleted so its replacement restores again")
		record(func(d map[string]string) bool { return recordGPUFault(d, id, fault) })
	case errors.Is(err, errCheckpointUnavailable):
		log.WithError(err).Warn("CRIU auto-restore did not run; deleting the pod so its replacement tries again")
		record(func(d map[string]string) bool { return recordFailure(d, id, false, err) })
	case c.failedRestoreBlocks(context.WithoutCancel(ctx), groupKey, id, err, log):
		log.WithError(err).Error("CRIU auto-restore failed; blocking the checkpoint and deleting the pod so its replacement starts fresh")
		if merr := c.markFailed(context.WithoutCancel(ctx), id, err); merr != nil {
			log.WithError(merr).Error("CRIU auto-restore: could not record the failed checkpoint; its next pods will try it again")
		}
	default:
		log.WithError(err).Error("CRIU auto-restore failed; its capture was verified, so it is kept and the replacement restores from it again")
	}
	if a.disposeFailedPlaceholderIn(context.WithoutCancel(ctx), ns, pod, uid, container, inPlace, log) {
		releaseNotServing(err)
	}
}

func (a *Agent) criuFailedNamespace() string {
	if ns := a.config.RootfsCapture.CMNamespace; ns != "" {
		return ns
	}
	return "nvsnap-system"
}

// markFailed records id in the blocked list.
func (c *criuAutoRestorer) markFailed(ctx context.Context, id string, cause error) error {
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	reason := time.Now().UTC().Format(time.RFC3339) + " " + cause.Error()
	if len(reason) > 1024 {
		reason = reason[:1024]
	}
	err := retry.RetryOnConflict(retry.DefaultRetry, func() error {
		cm, err := cms.Get(ctx, criuRestoreFailedConfigMap, metav1.GetOptions{})
		if apierrors.IsNotFound(err) {
			_, err = cms.Create(ctx, &corev1.ConfigMap{
				ObjectMeta: metav1.ObjectMeta{Name: criuRestoreFailedConfigMap, Labels: map[string]string{"app.kubernetes.io/managed-by": "nvsnap"}},
				Data:       map[string]string{id: reason},
			}, metav1.CreateOptions{})
			return err
		}
		if err != nil {
			return err
		}
		if cm.Data == nil {
			cm.Data = map[string]string{}
		}
		cm.Data[id] = reason
		_, err = cms.Update(ctx, cm, metav1.UpdateOptions{})
		return err
	})
	c.mu.Lock()
	c.blocked = nil // reread on the next check
	c.mu.Unlock()
	return err
}

// Blocked reports whether id failed to restore before. The list is read at
// most every criuBlockedCacheTTL; an unreadable list blocks nothing.
func (c *criuAutoRestorer) Blocked(ctx context.Context, id string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.blocked == nil || time.Since(c.blockedAt) > criuBlockedCacheTTL {
		m := map[string]bool{}
		cm, err := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace()).Get(ctx, criuRestoreFailedConfigMap, metav1.GetOptions{})
		if err != nil && !apierrors.IsNotFound(err) {
			c.a.log.WithError(err).Warn("CRIU restore: cannot read the failed-checkpoint list")
			return false
		}
		if cm != nil {
			for k := range cm.Data {
				m[k] = true
			}
		}
		c.blocked, c.blockedAt = m, time.Now()
	}
	return c.blocked[id]
}

// recordCRIUCapture makes a CRIU checkpoint findable by its hash: the
// webhook reads capture records to decide how a pod with
// nvsnap.io/restore-from restores. The checkpoint stays where it is; only
// the record is written.
func (a *Agent) recordCRIUCapture(ctx context.Context, hash, checkpointID string, req CheckpointRequest, image string, gpushare bool, log *logrus.Entry) {
	r, ok := a.captureBackend.(checkpointstore.ManifestRecorder)
	if !ok || hash == "" {
		log.Debug("CRIU capture not recorded: no capture record store")
		return
	}
	// The catalog is content-addressed: a later capture of the same hash
	// keeps the first checkpoint's id. Keep the record on that checkpoint
	// too, or a restore on another node asks the catalog for an id it
	// never registered.
	if prev, err := a.captureBackend.Stat(ctx, hash); err == nil {
		if id := prev.SourcePodMeta["checkpoint_id"]; id != "" && id != checkpointID && prev.CaptureMethod == "criu" {
			log.WithFields(logrus.Fields{"hash": checkpointstore.ShortHash(hash), "recorded": id, "new": checkpointID}).
				Info("CRIU capture of an already recorded hash; restores keep using the recorded checkpoint")
			return
		}
	}
	// The restore admits only pods of the capture's tenant scope; without
	// it recorded, no pod could restore this checkpoint.
	scope, err := a.criuGroupScope(ctx, req.Namespace)
	if err != nil {
		log.WithError(err).Warn("CRIU capture not recorded: cannot read the namespace's tenant scope; pods restoring from it will start fresh")
		return
	}
	m := checkpointstore.Manifest{
		Hash:          hash,
		CaptureMethod: "criu",
		CapturedAt:    time.Now().UTC(),
		SourcePodMeta: map[string]string{
			"engine": "criu", "checkpoint_id": checkpointID,
			"namespace": req.Namespace, "pod": req.PodName, "image": image, "node": a.config.NodeName,
			checkpointstore.CRIUScopeMetaKey: scope,
		},
	}
	if gpushare || a.podGPUShareMounted(ctx, req.Namespace, req.PodName, req.ContainerName) {
		// The restore mounts the checkpoint's chunk store and the library.
		// It must also when the pod had them mounted but its processes
		// never loaded the library (their GPU state went through the CUDA
		// plugin): the dump saved those mounts, and CRIU cannot restore a
		// mount whose mountpoint the placeholder lacks ("Can't stat
		// mountpoint .../nvsnap").
		m.SourcePodMeta["gpushare"] = "true"
	}
	if id := a.podBundle(ctx, req.Namespace, req.PodName); id != "" {
		// ... the library of the bundle version the pod ran with.
		m.SourcePodMeta[webhook.BundleMeta] = id
	}
	if entry := a.containerColdEntrypoint(ctx, req.Namespace, req.PodName, req.ContainerName); len(entry) > 0 {
		// A placeholder whose restore fails, in a pod nothing would
		// recreate, starts the workload in place with it.
		if b, err := json.Marshal(entry); err == nil {
			m.SourcePodMeta[webhook.ColdEntrypointMeta] = string(b)
		}
	}
	pc, err := a.podProcessConfig(ctx, req.Namespace, req.PodName)
	if err != nil {
		log.WithError(err).Warn("CRIU capture not recorded: cannot read the pod's process configuration; pods restoring from it will start fresh")
		return
	}
	if pc != "" {
		// A pod restores from it only with the same process configuration
		// of the checkpointed container (of every container when the
		// request names none).
		if req.ContainerName != "" {
			pc = webhook.ProcessConfigOf(pc, req.ContainerName)
		}
		if pc != "" {
			m.SourcePodMeta[webhook.ProcessConfigMeta] = pc
		}
	}
	if req.CaptureID != "" {
		m.SourcePodMeta[checkpointstore.InstanceCaptureMetaKey] = "true"
	}
	if a.config.NodeName != "" {
		m.CapturedOnNodes = []string{a.config.NodeName}
	}
	if err := r.RecordManifest(ctx, hash, m); err != nil {
		log.WithError(err).Warn("CRIU capture not recorded; pods restoring from it will start fresh")
		return
	}
	log.WithFields(logrus.Fields{"hash": checkpointstore.ShortHash(hash), "checkpoint": checkpointID}).Info("CRIU capture recorded for restore")
}

// recordLoneRestore keeps the agent's record of a lone restore into pod,
// which the restored-pod watch acts on (restore_trust.go).
func (c *criuAutoRestorer) recordLoneRestore(ctx context.Context, ns, pod, id, container string, log *logrus.Entry) {
	p, err := c.a.kubeClient.CoreV1().Pods(ns).Get(context.WithoutCancel(ctx), pod, metav1.GetOptions{})
	if err == nil {
		err = c.recordRestore(p.UID, restoreRecord{Checkpoint: id, Container: container, Namespace: ns, Pod: pod, At: time.Now().UTC()})
	}
	if err != nil {
		log.WithError(err).Warn("CRIU auto-restore: cannot record the restore; its engine is not watched")
	}
}

// markRestored annotates restored placeholder ns/pod, pod uid, so a
// restarted agent does not restore into it again (and, refused, delete
// it), and lets its readiness pass (restored_condition.go). The annotation
// comes first: the condition makes the pod Ready, and the pod's start is
// recorded from the first event that shows it Ready (observePodReady),
// which must already say the pod was restored. A condition that fails
// here is set on the pod's next event, from the annotation. Both writes
// name uid (metadata.uid cannot change, so the API server refuses a patch
// that names another): a pod replaced since the restore ran is not
// marked, and is left to its own restore. The annotation holds at, when
// the restore finished, which the restored-pod watch compares a container
// restart with (restoredEngineGone): a restart while the restore's
// bookkeeping ran is after the restore.
func (a *Agent) markRestored(ctx context.Context, ns, pod string, uid types.UID, at time.Time, log *logrus.Entry) {
	meta := map[string]any{"annotations": map[string]string{webhook.CRIURestoredAnnotation: at.UTC().Format(time.RFC3339)}}
	if uid != "" {
		meta["uid"] = uid
	}
	patch, err := json.Marshal(map[string]any{"metadata": meta})
	if err == nil {
		_, err = a.kubeClient.CoreV1().Pods(ns).Patch(ctx, pod, types.MergePatchType, patch, metav1.PatchOptions{})
	}
	switch {
	case apierrors.IsNotFound(err):
		return
	case apierrors.IsConflict(err) || apierrors.IsInvalid(err):
		log.WithError(err).Warn("CRIU restore: the pod was replaced since the restore ran; not marking its replacement restored")
		return
	case err != nil:
		log.WithError(err).Warn("CRIU restore: could not mark the pod restored; an agent restart may try it again")
	}
	if err := a.setRestoredCondition(ctx, ns, pod, uid); err != nil {
		log.WithError(err).Warn("CRIU restore: could not set the pod's restored condition; the agent sets it on the pod's next event")
	}
}

// considerReservePIDs raises the next pid of a restore placeholder's pid
// namespace while its webhook.PIDReserveInit step waits for it, before any
// of the pod's long-lived processes start (webhook.withPIDReserve).
func (c *criuAutoRestorer) considerReservePIDs(ctx context.Context, pod *corev1.Pod) {
	if pod.Annotations[webhook.CRIURestoreAnnotation] == "" || !initRunning(pod, webhook.PIDReserveInit) {
		return
	}
	if _, done := c.attempted.LoadOrStore("reserve-pids/"+string(pod.UID), struct{}{}); done {
		return
	}
	log := c.a.log.WithField("pod", pod.Namespace+"/"+pod.Name)
	info, err := c.a.runtime.FindContainerByPod(ctx, pod.Namespace, pod.Name, webhook.PIDReserveInit)
	if err != nil || info == nil || info.PID == 0 {
		log.WithError(err).Warn("CRIU restore: cannot find the placeholder's pid-reserve step; its sidecars may take pids the restore needs")
		c.attempted.Delete("reserve-pids/" + string(pod.UID))
		return
	}
	rctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	if out, err := exec.CommandContext(rctx, "nsenter", criuReservePIDArgs(int(info.PID))...).CombinedOutput(); err != nil { //nolint:gosec // fixed command; the pid comes from the runtime
		log.WithError(err).WithField("output", strings.TrimSpace(string(out))).Warn("CRIU restore: cannot raise the placeholder's next pid")
		c.attempted.Delete("reserve-pids/" + string(pod.UID))
		return
	}
	log.Info("CRIU restore: placeholder's pid range reserved before its sidecars start")
}

// initRunning reports whether the pod's init container name runs.
func initRunning(pod *corev1.Pod, name string) bool {
	for i := range pod.Status.InitContainerStatuses {
		if s := &pod.Status.InitContainerStatuses[i]; s.Name == name {
			return s.State.Running != nil
		}
	}
	return false
}
