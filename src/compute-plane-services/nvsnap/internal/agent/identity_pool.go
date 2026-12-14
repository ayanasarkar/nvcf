// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Identity pool. A Dynamo worker that registers through Kubernetes has an
// identity, its instance ID (a hash of its pod name), that it computes once
// and keeps: every copy restored from one capture carries its source's ID,
// so two copies in one namespace would register the same worker twice, and
// the restore refuses the second (instanceIDsFree). To restore several
// replicas of one configuration in one namespace, the configuration keeps
// a pool of captures, each of a different source pod and so of a different
// ID: slot 0 is the configuration's record (its key unchanged), slot k its
// key with "-s<k>". A replica of such a worker that started cold while every
// slot was in use is captured into the next free slot; admission restores a
// replica from the first complete slot whose IDs no pod of the namespace
// holds. The restore's own claim (claimInstanceID) stays the authority: two
// replicas that pick the same slot at once resolve there, the second
// starting cold.

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"

	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/webhook"
)

// identityPoolSlots bounds the slots of one configuration in one tenant
// scope: past it a replica starts cold and is not captured.
const identityPoolSlots = 32

// poolSlotKey is slot k of the configuration whose record key is base.
func poolSlotKey(base string, k int) string {
	if k == 0 {
		return base
	}
	return base + "-s" + strconv.Itoa(k)
}

// poolSlotOf reports whether key is a slot of base, and which.
func poolSlotOf(base, key string) (int, bool) {
	if key == base {
		return 0, true
	}
	rest, ok := strings.CutPrefix(key, base+"-s")
	if !ok {
		return 0, false
	}
	k, err := strconv.Atoi(rest)
	if err != nil || k < 1 || k >= identityPoolSlots || strconv.Itoa(k) != rest {
		return 0, false
	}
	return k, true
}

// recordInstanceIDs returns the Dynamo instance IDs the registrations of
// record data name (kube_discovery.go), sorted; none for a record of
// workers that do not register through Kubernetes.
func recordInstanceIDs(d map[string]string) []string {
	seen := map[string]bool{}
	for k, v := range d {
		if !isKubeRegistrationKey(k) {
			continue
		}
		var r rankRegistrations
		if json.Unmarshal([]byte(v), &r) != nil {
			continue
		}
		for _, o := range r.Objects {
			for _, id := range instanceIDs(o.Spec) {
				seen[id] = true
			}
		}
	}
	ids := make([]string, 0, len(seen))
	for id := range seen {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	return ids
}

// instanceIDHeld returns an ID of ids that a running pod of ns holds: by the
// claim a restore made for it, or by its own registration. "" when none is.
func (a *Agent) instanceIDHeld(ctx context.Context, ns string, ids []string) (string, error) {
	nobody := &corev1.Pod{}
	want := map[string]bool{}
	for _, id := range ids {
		want[id] = true
		cm, err := a.kubeClient.CoreV1().ConfigMaps(ns).Get(ctx, instanceClaimPrefix+id, metav1.GetOptions{})
		if apierrors.IsNotFound(err) {
			continue
		}
		if err != nil {
			return "", fmt.Errorf("read the claim of instance %s: %w", id, err)
		}
		live, err := a.ownerLive(ctx, nobody, ns, cm.OwnerReferences)
		if err != nil {
			return "", err
		}
		if live {
			return id, nil
		}
	}
	if a.dynClient == nil {
		return "", nil
	}
	list, err := a.dynClient.Resource(dynamoWorkerMetadata).Namespace(ns).List(ctx, metav1.ListOptions{})
	if err != nil {
		return "", fmt.Errorf("list DynamoWorkerMetadata in %s: %w", ns, err)
	}
	for i := range list.Items {
		o := &list.Items[i]
		raw, err := json.Marshal(o.Object["spec"])
		if err != nil {
			continue
		}
		for _, id := range instanceIDs(raw) {
			if !want[id] {
				continue
			}
			live, err := a.ownerLive(ctx, nobody, ns, o.GetOwnerReferences())
			if err != nil {
				return "", err
			}
			if live {
				return id, nil
			}
		}
	}
	return "", nil
}

// poolSlotForRestore returns the record key a pod of the configuration base
// in ns, of process configuration processConfig, restores from: base itself for a configuration without a pool (its
// record names no instance ID, or there is none), else the first complete
// slot whose identity no running pod of ns holds (slotIdentity: Kubernetes
// instance IDs or an etcd lease) and no other admitted
// restore is about to take (slotRestoresPending). "" when every slot is
// in use: the pod starts cold, and is captured into a new slot.
func (a *Agent) poolSlotForRestore(ctx context.Context, ns, base, processConfig string) string {
	cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
	var pending map[string]bool // slots a restore of ns is admitted to, listed once
	for k := 0; k < identityPoolSlots; k++ {
		key := poolSlotKey(base, k)
		cm, err := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
		if apierrors.IsNotFound(err) {
			if k == 0 {
				return base
			}
			return ""
		}
		if err != nil {
			return "" // cannot tell which record restores this pod: cold
		}
		if pooled, _, _ := a.slotIdentity(ctx, ns, withoutHolder(cm.Data)); !pooled {
			// Not a pool: workers with no identity a capture keeps
			// (Kubernetes registrations or an etcd lease), or an instance of
			// several ranks (only single-rank configurations get slots),
			// whose ranks the restore checks per ordinal.
			return key
		}
		if !slotRestorableIn(key, cm.Data, ns) || !slotOfConfig(cm.Data, processConfig) {
			continue
		}
		if pending == nil {
			if pending, err = a.slotRestoresPending(ctx, ns); err != nil {
				return "" // cannot tell whether a restore already takes it: cold
			}
		}
		if pending[key] {
			continue // another pod's restore from it is admitted and has not run yet
		}
		_, held, err := a.slotIdentity(ctx, ns, cm.Data)
		if err != nil {
			return "" // cannot tell whether its identity is free: cold
		}
		if !held {
			return key
		}
	}
	return ""
}

// withoutHolder is d without its etcd identity's holder: whether a record
// is a pool's slot does not depend on who holds it, so asking it reads no
// pod.
func withoutHolder(d map[string]string) map[string]string {
	if d[identityHolderKey] == "" {
		return d
	}
	c := make(map[string]string, len(d))
	for k, v := range d {
		if k != identityHolderKey {
			c[k] = v
		}
	}
	return c
}

// slotIdentity reports whether single-rank slot record d is a slot of an
// identity pool, and whether a pod of ns holds its identity now:
//   - Kubernetes discovery: the slot's instance IDs, held while a live pod
//     of ns claims them (instanceIDHeld);
//   - etcd discovery (identity_etcd.go): the slot's lease, held while the
//     pod its record names as holder exists (holderAlive). The restore's
//     claim and lease grant still decide (claimIdentity refuses a live
//     holder, etcd refuses a live lease); this only picks the slot.
//
// pooled is false for a record of neither (it restores every pod of the
// configuration, as before pools) and for an instance of several ranks.
func (a *Agent) slotIdentity(ctx context.Context, ns string, d map[string]string) (pooled, held bool, err error) {
	if d["size"] != "1" {
		return false, false, nil
	}
	if ids := recordInstanceIDs(d); len(ids) > 0 {
		h, err := a.instanceIDHeld(ctx, ns, ids)
		return true, h != "", err
	}
	if hasIdentity(d) {
		h := d[identityHolderKey]
		if h == "" {
			return true, false, nil
		}
		alive, err := a.holderAlive(ctx, h)
		return true, alive, err
	}
	return false, false, nil
}

// slotOfConfig reports whether the single-rank slot record d was captured
// with process configuration pc (webhook.ProcessConfig): the one rule
// admission and capture share, so a pod restores only from a slot its
// restored process could run as, and a slot of another configuration is
// replaced by a new capture. A record or a pod without one matches.
func slotOfConfig(d map[string]string, pc string) bool {
	if pc == "" {
		return true
	}
	return len(webhook.ProcessConfigChanges(d["processConfig.0"], pc)) == 0
}

// slotRestorableIn reports whether the slot record key, with data d, can
// restore a pod of ns now: a record admission accepts (complete, or being
// verified by its own instance's restore, and not stalled), whose
// verification, if any, is ns's.
func slotRestorableIn(key string, d map[string]string, ns string) bool {
	g, ok := parseCRIUGroup(key, d)
	if !ok {
		return false
	}
	return g.VerifyNamespace == "" || g.VerifyNamespace == ns
}

// poolHasFreeSlot reports whether the configuration base has a slot pod
// could restore from in ns (slotRestorableIn, of pod's process
// configuration) whose identity no running pod of ns holds (slotIdentity)
// and that no
// admitted restore is about to take (slotRestoresPending): a replica that
// started cold anyway did so for another reason than a full pool, and is not
// captured into a new slot. False when it has no record at all.
func (a *Agent) poolHasFreeSlot(ctx context.Context, ns, base string, pod *corev1.Pod) bool {
	cms := a.kubeClient.CoreV1().ConfigMaps(a.criuFailedNamespace())
	var pending map[string]bool // slots a restore of ns is admitted to, listed once
	for k := 0; k < identityPoolSlots; k++ {
		cm, err := cms.Get(ctx, criuGroupConfigMapName(poolSlotKey(base, k)), metav1.GetOptions{})
		if apierrors.IsNotFound(err) {
			return false
		}
		if err != nil {
			return true // cannot tell: not captured now; a later event tries again
		}
		// Only a slot pod could restore from counts: one admission accepts in
		// ns (not a stalled verification, which a capture may replace) and of
		// pod's process configuration (an older one is replaced instead).
		if !slotRestorableIn(poolSlotKey(base, k), cm.Data, ns) ||
			!slotOfConfig(cm.Data, pod.Annotations[webhook.ProcessConfigAnnotation]) {
			continue
		}
		if pending == nil {
			var err error
			if pending, err = a.slotRestoresPending(ctx, ns); err != nil {
				return true // cannot tell: not captured now; a later event tries again
			}
		}
		if pending[poolSlotKey(base, k)] {
			continue // its restore is admitted: taken
		}
		pooled, held, err := a.slotIdentity(ctx, ns, cm.Data)
		if !pooled || err != nil || !held {
			return true
		}
	}
	return false
}

// slotRestoresPending returns the record keys that a restore of ns is
// admitted to but has not run yet. Such a restore takes the slot, but
// claims its instance IDs only when it runs (claimInstanceID), seconds
// after admission; until then the slot must not read as free, to capture
// or to admission. Counted: a live rank placeholder (CRIUGroupLabel set,
// not a companion) that is neither restored nor started cold and has not
// ended. Once it has restored, its claim speaks for it.
func (a *Agent) slotRestoresPending(ctx context.Context, ns string) (map[string]bool, error) {
	pods, err := a.kubeClient.CoreV1().Pods(ns).List(ctx, metav1.ListOptions{LabelSelector: webhook.CRIUGroupLabel})
	if err != nil {
		return nil, err
	}
	keys := map[string]bool{}
	for i := range pods.Items {
		p := &pods.Items[i]
		if p.DeletionTimestamp != nil || p.Status.Phase == corev1.PodFailed || p.Status.Phase == corev1.PodSucceeded ||
			isCompanion(p) || coldStarted(p) || p.Annotations[webhook.CRIURestoredAnnotation] != "" {
			continue
		}
		if key := p.Annotations[webhook.CRIUGroupAnnotation]; key != "" {
			keys[key] = true
		}
	}
	return keys, nil
}

// poolSlotForCapture returns the slot key of the configuration base that
// a capture of a cold-started replica goes into: the first slot with no
// record, or whose record may be captured again by an instance of
// namespace ns (or replaced, by replace). false when the pool is full;
// err when a slot's record, or the namespace a refusal is told by, cannot
// be read: nothing is known of the pool then, and the caller tries again.
func (c *criuAutoRestorer) poolSlotForCapture(ctx context.Context, base, ns string, replace func(map[string]string) bool) (slot string, ok bool, err error) {
	cms := c.a.kubeClient.CoreV1().ConfigMaps(c.a.criuFailedNamespace())
	for k := 0; k < identityPoolSlots; k++ {
		key := poolSlotKey(base, k)
		cm, err := cms.Get(ctx, criuGroupConfigMapName(key), metav1.GetOptions{})
		if apierrors.IsNotFound(err) {
			return key, true, nil
		}
		if err != nil {
			return "", false, err
		}
		again, err := c.groupRecaptures(ctx, cm.Data, ns)
		if err != nil {
			return "", false, err
		}
		if again || (replace != nil && replace(cm.Data)) {
			return key, true, nil
		}
	}
	return "", false, nil
}
