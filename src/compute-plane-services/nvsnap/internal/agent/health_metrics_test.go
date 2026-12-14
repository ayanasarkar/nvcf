// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"errors"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/capturehold"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/nvsnap/internal/metrics"
)

// metricCount is the value of c's series with labels want: a counter's
// value, a histogram's number of observations; 0 when it has none.
func metricCount(t *testing.T, c prometheus.Collector, want map[string]string) float64 {
	t.Helper()
	reg := prometheus.NewRegistry()
	reg.MustRegister(c)
	mfs, err := reg.Gather()
	if err != nil {
		t.Fatal(err)
	}
	for _, mf := range mfs {
		for _, m := range mf.GetMetric() {
			got := map[string]string{}
			for _, l := range m.GetLabel() {
				got[l.GetName()] = l.GetValue()
			}
			match := len(got) == len(want)
			for k, v := range want {
				match = match && got[k] == v
			}
			if match {
				return m.GetCounter().GetValue() + float64(m.GetHistogram().GetSampleCount())
			}
		}
	}
	return 0
}

func harm(t *testing.T, kind string) float64 {
	return metricCount(t, metrics.HarmEvents, map[string]string{"kind": kind})
}

func holds(t *testing.T, outcome string) float64 {
	return metricCount(t, metrics.CaptureHoldSeconds, map[string]string{"outcome": outcome})
}

// Every state a capture record is written with has its own group_records
// value: a new state added here without the enum would be counted as
// unknown.
func TestRecordStatesCoverEveryRecordState(t *testing.T) {
	for _, s := range []string{
		criuGroupStateCapturing, criuGroupStateVerifying, criuGroupStateComplete, criuGroupStateFailed,
		criuGroupStateRestoreFailed, criuGroupStateGPUShareFailed, criuGroupStateAlias, captureRecordAbandoned,
	} {
		if !slices.Contains(metrics.RecordStates, s) || metrics.RecordState(s) != s {
			t.Errorf("record state %q is not in metrics.RecordStates", s)
		}
	}
}

// The leader exports group_records by state, summed over bundles, with
// every state present; a state outside the enum is unknown. Not leading,
// or no longer, it exports none.
func TestCaptureInventoryExportsGroupRecords(t *testing.T) {
	inv := &captureInventory{}
	t.Cleanup(inv.clear)
	now := time.Unix(1_800_000_000, 0)
	tally := recordTally{records: map[[2]string]int{{"complete", "v1"}: 3, {"complete", "v2"}: 1, {"weird", "v1"}: 2}}
	inv.export(tally, now)
	if _, ok := gaugeValue(t, metrics.GroupRecords, map[string]string{"state": "complete"}); ok {
		t.Fatal("an agent that does not lead exported group_records")
	}
	inv.lead()
	inv.export(tally, now)
	for state, want := range map[string]float64{"complete": 4, metrics.RecordStateUnknown: 2, "verifying": 0, "abandoned": 0} {
		if v, ok := gaugeValue(t, metrics.GroupRecords, map[string]string{"state": state}); !ok || v != want {
			t.Errorf("group_records{state=%q} = %v (present %v), want %v", state, v, ok, want)
		}
	}
	inv.clear()
	if _, ok := gaugeValue(t, metrics.GroupRecords, map[string]string{"state": "complete"}); ok {
		t.Error("an agent no longer the leader still exports group_records")
	}
}

// A hold released at its limit is a harm event and an expired hold; one
// released by a decision is a released hold, and no harm.
func TestReleaseCaptureHoldCountsHoldAndHarm(t *testing.T) {
	c, kc := trustFixture(t)
	ctx := context.Background()
	expired := held(stsRank("expired", "0", "1", "rs-1", false), time.Now().Add(-captureHoldLimit-time.Minute))
	decided := held(stsRank("decided", "0", "1", "rs-2", false), time.Now().Add(-time.Minute))
	createPods(t, kc, expired, decided)
	harmBefore, expBefore, relBefore := harm(t, metrics.HarmHoldExpired), holds(t, metrics.HoldExpired), holds(t, metrics.HoldReleased)

	c.considerCaptureHold(ctx, expired, true)
	if !settled(t, kc, expired) {
		t.Fatal("a hold past its limit was not released")
	}
	if got := harm(t, metrics.HarmHoldExpired); got != harmBefore+1 {
		t.Errorf("harm_events_total{kind=hold_expired} = %v, want %v", got, harmBefore+1)
	}
	if got := holds(t, metrics.HoldExpired); got != expBefore+1 {
		t.Errorf("capture_hold_seconds{outcome=expired} = %v observations, want %v", got, expBefore+1)
	}

	c.releaseCaptureHold(ctx, decided, "NotCaptured", "test")
	if got := holds(t, metrics.HoldReleased); got != relBefore+1 {
		t.Errorf("capture_hold_seconds{outcome=released} = %v observations, want %v", got, relBefore+1)
	}
	if got := harm(t, metrics.HarmHoldExpired); got != harmBefore+1 {
		t.Errorf("a decided release counted as harm: %v", got)
	}
	// Already released: nothing is counted again.
	cur, err := kc.CoreV1().Pods(decided.Namespace).Get(ctx, decided.Name, metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	c.releaseCaptureHold(ctx, cur, "NotCaptured", "again")
	if got := holds(t, metrics.HoldReleased); got != relBefore+1 {
		t.Errorf("a pod released twice was counted twice: %v", got)
	}
}

// A pod gone before its release is not counted as released.
func TestReleaseCaptureHoldOfAGonePodCountsNothing(t *testing.T) {
	c, _ := trustFixture(t)
	gone := held(stsRank("gone", "0", "1", "rs-1", false), time.Now().Add(-captureHoldLimit-time.Minute))
	harmBefore, relBefore, expBefore := harm(t, metrics.HarmHoldExpired), holds(t, metrics.HoldReleased), holds(t, metrics.HoldExpired)
	c.releaseCaptureHold(context.Background(), gone, holdExpiredReason, "test")
	c.releaseCaptureHold(context.Background(), gone, "NotCaptured", "test")
	if harm(t, metrics.HarmHoldExpired) != harmBefore || holds(t, metrics.HoldReleased) != relBefore || holds(t, metrics.HoldExpired) != expBefore {
		t.Error("the release of a pod that is gone was counted")
	}
}

// A captured instance's held members end their holds as captured when
// its outcome is committed; a member without the gate was not held.
func TestCommitCapture_CapturedMembersEndTheirHolds(t *testing.T) {
	c, _, members := capturedInstance(t)
	ctx := context.Background()
	if err := c.updateGroupRecord(ctx, "k1", func(d map[string]string) bool {
		d["state"], d["startedAt"] = criuGroupStateCapturing, "t0"
		return true
	}); err != nil {
		t.Fatal(err)
	}
	members[0] = held(*members[0], time.Now().Add(-2*time.Minute))
	before, harmBefore := holds(t, metrics.HoldCaptured), harm(t, metrics.HarmSourceReplaced)
	data := map[string]string{"state": criuGroupStateVerifying, "sourceNamespace": "fn", "size": "2", "captures": "1",
		"startedAt": "t0", "checkpoint.0": "c0", "checkpoint.1": "c1"}
	published := false
	starts := holdStarts{members[0].UID: time.Now().Add(-2 * time.Minute)}
	c.commitCapture(ctx, "k1", "t0", data, members, starts, false, func() { published = true }, c.a.log.WithField("t", 1))
	if !published {
		t.Fatal("the capture was not published")
	}
	if got := holds(t, metrics.HoldCaptured); got != before+1 {
		t.Errorf("capture_hold_seconds{outcome=captured} = %v observations, want %v (the one held member)", got, before+1)
	}
	if got := harm(t, metrics.HarmSourceReplaced); got != harmBefore {
		t.Errorf("a published capture counted as harm: %v", got)
	}
}

// A capture whose outcome another capture took over is not recorded, yet
// its dump stopped the instance, whose pods are replaced cold: harm.
func TestCommitCapture_UnrecordedCaptureIsHarm(t *testing.T) {
	c, _, members := capturedInstance(t)
	ctx := context.Background()
	if err := c.updateGroupRecord(ctx, "k1", func(d map[string]string) bool {
		d["startedAt"] = "t1"
		return true
	}); err != nil {
		t.Fatal(err)
	}
	before, holdsBefore := harm(t, metrics.HarmSourceReplaced), holds(t, metrics.HoldCaptured)
	data := map[string]string{"state": criuGroupStateVerifying, "startedAt": "t0"}
	// Its members were held: replaced cold, they are harm, not captured holds.
	starts := holdStarts{members[0].UID: time.Now().Add(-time.Minute), members[1].UID: time.Now()}
	c.commitCapture(ctx, "k1", "t0", data, members, starts, false, func() { t.Error("published") }, c.a.log.WithField("t", 1))
	if got := harm(t, metrics.HarmSourceReplaced); got != before+1 {
		t.Errorf("harm_events_total{kind=source_replaced} = %v, want %v", got, before+1)
	}
	if got := holds(t, metrics.HoldCaptured); got != holdsBefore {
		t.Errorf("an unrecorded capture's pods, replaced cold, counted %v captured holds", got-holdsBefore)
	}
}

// A held pod already being deleted (a captured member) ends its hold with
// its deletion: its release is not counted as released.
func TestReleaseCaptureHoldOfADeletingPodCountsNothing(t *testing.T) {
	c, kc := trustFixture(t)
	ctx := context.Background()
	p := held(stsRank("going", "0", "1", "rs-1", false), time.Now().Add(-time.Minute))
	now := metav1.Now()
	p.DeletionTimestamp, p.Finalizers = &now, []string{"test/keep"}
	createPods(t, kc, p)
	stale := p.DeepCopy()
	stale.DeletionTimestamp = nil // read before the delete
	before := holds(t, metrics.HoldReleased)
	c.releaseCaptureHold(ctx, stale, "CaptureSettled", "test")
	if got := holds(t, metrics.HoldReleased); got != before {
		t.Errorf("the release of a pod being deleted was counted: %v, want %v", got, before)
	}
}

// A failed capture that replaces its stopped instance is a harm event;
// one that leaves the instance running is not.
func TestCommitCapture_ReplacingTheSourceIsHarm(t *testing.T) {
	for _, replace := range []bool{false, true} {
		c, _, members := capturedInstance(t)
		ctx := context.Background()
		if err := c.updateGroupRecord(ctx, "k1", func(d map[string]string) bool {
			d["state"], d["startedAt"] = criuGroupStateCapturing, "t0"
			return true
		}); err != nil {
			t.Fatal(err)
		}
		before := harm(t, metrics.HarmSourceReplaced)
		data := map[string]string{"state": criuGroupStateFailed, "reason": "dump failed", "startedAt": "t0"}
		c.commitCapture(ctx, "k1", "t0", data, members, nil, replace, func() {}, c.a.log.WithField("t", 1))
		want := before
		if replace {
			want++
		}
		if got := harm(t, metrics.HarmSourceReplaced); got != want {
			t.Errorf("replace=%v: harm_events_total{kind=source_replaced} = %v, want %v", replace, got, want)
		}
	}
}

// A configuration marked to start without the gpushare library is a harm
// event.
func TestObserveGPUShareFailedIsHarm(t *testing.T) {
	c, _ := trustFixture(t)
	p := stsRank("w-0", "0", "1", "rs-1", true)
	before := harm(t, metrics.HarmGPUShareFailed)
	c.observeGPUShareFailed(context.Background(), &p, c.a.log.WithField("t", 1))
	if got := harm(t, metrics.HarmGPUShareFailed); got != before+1 {
		t.Errorf("harm_events_total{kind=gpushare_failed} = %v, want %v", got, before+1)
	}
}

// A refusal counts in not_capturable_total by its class, never its text.
func TestObserveRefusalCountsNotCapturable(t *testing.T) {
	c, _ := trustFixture(t)
	p := stsRank("w-0", "0", "1", "rs-1", true)
	mptcp := func() float64 {
		return metricCount(t, metrics.NotCapturable, map[string]string{"reason": metrics.NotCapturableMPTCP})
	}
	other := func() float64 {
		return metricCount(t, metrics.NotCapturable, map[string]string{"reason": metrics.NotCapturableOther})
	}
	m0, o0 := mptcp(), other()
	log := c.a.log.WithField("t", 1)
	c.observeRefusal(context.Background(), "k", &p, 1, "preflight: w-0: process 7 (nats-server) holds MPTCP sockets (fd 4)", log)
	c.observeRefusal(context.Background(), "k", &p, 1, "no nvsnap agent came after 10m0s: n1", log)
	if mptcp() != m0+1 || other() != o0+1 {
		t.Errorf("not_capturable_total mptcp %v other %v, want %v and %v", mptcp(), other(), m0+1, o0+1)
	}
}

// holdSum is the total of capture_hold_seconds{outcome} in seconds.
func holdSum(t *testing.T, outcome string) float64 {
	t.Helper()
	reg := prometheus.NewRegistry()
	reg.MustRegister(metrics.CaptureHoldSeconds)
	mfs, err := reg.Gather()
	if err != nil {
		t.Fatal(err)
	}
	for _, mf := range mfs {
		for _, m := range mf.GetMetric() {
			for _, l := range m.GetLabel() {
				if l.GetName() == "outcome" && l.GetValue() == outcome {
					return m.GetHistogram().GetSampleSum()
				}
			}
		}
	}
	return 0
}

// A rank that went unready and Ready again after the pod list the
// capture started from is held from its latest transition to Ready, the
// one on the pod holdForCapture marks, not the list's earlier one: a hold
// measured from the earlier one reads past the limit (NvsnapHoldLong)
// although the pod served until minutes ago.
func TestHoldForCapture_StartsFromTheLatestWarmTransition(t *testing.T) {
	c, kc := trustFixture(t)
	ctx := context.Background()
	latest := time.Now().Add(-time.Minute).Truncate(time.Second)
	createPods(t, kc, held(stsRank("h", "0", "1", "rs-1", false), latest))
	cur, err := kc.CoreV1().Pods("fn").Get(ctx, "h", metav1.GetOptions{})
	if err != nil {
		t.Fatal(err)
	}
	// The list the capture started from: warm since two hours ago.
	listed := held(*cur.DeepCopy(), time.Now().Add(-2*time.Hour))
	notWarm := stsRank("cold", "0", "1", "rs-2", false)
	notWarm.Spec.ReadinessGates = []corev1.PodReadinessGate{{ConditionType: capturehold.Condition}}
	createPods(t, kc, &notWarm)
	plain := stsRank("plain", "0", "1", "rs-3", true)
	createPods(t, kc, &plain)
	_, starts, err := c.holdForCapture(ctx, []*corev1.Pod{listed, &notWarm, &plain}, c.a.log.WithField("t", 1))
	if err != nil {
		t.Fatal(err)
	}
	if got, ok := starts[listed.UID]; !ok || !got.Equal(latest) {
		t.Errorf("hold start %v (present %v), want the latest transition to Ready %v", got, ok, latest)
	}
	if got, ok := starts[notWarm.UID]; !ok || !got.IsZero() {
		t.Errorf("a held member not warm: start %v (present %v), want the zero time", got, ok)
	}
	if _, ok := starts[plain.UID]; ok {
		t.Error("a member without the gate has a hold start")
	}
}

// A captured member's hold is counted as its delete is accepted, not
// before: a delete retried past the limit counts past the limit. One
// whose delete fails is still held and not counted as captured; a member
// without a hold start (no gate) is not counted.
func TestDeleteInstance_CapturedHoldCountedWhenDeleteAccepted(t *testing.T) {
	c, _, members := capturedInstance(t)
	before, sumBefore := holds(t, metrics.HoldCaptured), holdSum(t, metrics.HoldCaptured)
	prev := deleteMember
	t.Cleanup(func() { deleteMember = prev })
	var mu sync.Mutex
	checking := true
	deleteMember = func(a *Agent, ctx context.Context, ns, name string, uid types.UID) error {
		mu.Lock()
		defer mu.Unlock()
		if name == members[1].Name {
			return errors.New("delete refused")
		}
		// The only member counted is this one, after this returns.
		if got := holds(t, metrics.HoldCaptured); checking && got != before {
			t.Errorf("%s: the hold was counted before its delete was accepted (%v observations, want %v)", name, got, before)
		}
		return prev(a, ctx, ns, name, uid)
	}
	starts := holdStarts{members[0].UID: time.Now().Add(-(captureHoldLimit + time.Minute)), members[1].UID: time.Now()}
	c.deleteInstance(context.Background(), "k1", "t0", members, starts, c.a.log.WithField("t", 1))
	if got := holds(t, metrics.HoldCaptured); got != before+1 {
		t.Fatalf("capture_hold_seconds{outcome=captured} = %v observations, want %v (the member whose delete was accepted)", got, before+1)
	}
	if d := holdSum(t, metrics.HoldCaptured) - sumBefore; d < (captureHoldLimit + time.Minute).Seconds() {
		t.Errorf("the hold counted %.0fs, want at least %.0fs, from its start to its delete", d, (captureHoldLimit + time.Minute).Seconds())
	}

	// Not captured (nil starts): nothing is counted.
	mu.Lock()
	checking = false
	mu.Unlock()
	c.deleteInstance(context.Background(), "k1", "t0", members[:1], nil, c.a.log.WithField("t", 1))
	if got := holds(t, metrics.HoldCaptured); got != before+1 {
		t.Errorf("an instance not captured counted a captured hold: %v", got)
	}
}
