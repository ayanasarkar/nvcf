// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package metrics

import (
	"slices"
	"strings"
	"time"

	"github.com/prometheus/client_golang/prometheus"
)

// Health metrics: what nvsnap did to the workloads it touched (harm
// events), why it could not capture (not capturable), how long it held
// pods out of service for a capture, and the capture records by state.
// The alerts in files/prometheus-rules-health.yaml read them.
//
// Every series of the counters and the hold histogram is created at zero
// when the agent registers its metrics (seedHealth), one per value of its
// label: the label values are fixed enums, so the series are few, and
// absent() means the agent does not export them at all. As for the
// lifecycle counters, a series' first observation in this process is held
// until a scrape has read its zero (first_sight.go): an event right after
// an agent restart, before its first scrape, is still counted by
// increase(). A value outside an enum is dropped (or, for a refusal's
// text, counted as "other"): no label takes free text. The record gauge
// (GroupRecords) is not seeded: the inventory leader exports it after a
// successful scan.

// Harm event kinds: a workload nvsnap touched was hurt.
const (
	// HarmGPUShareFailed: a pod never started under the gpushare library,
	// and its configuration was marked to start without it.
	HarmGPUShareFailed = "gpushare_failed"
	// HarmSourceReplaced: a failed capture left its running instance
	// stopped, suspended or network-locked, so its pods were deleted and
	// start again, cold.
	HarmSourceReplaced = "source_replaced"
	// HarmHoldExpired: a pod held out of service for a capture was
	// released at the hold limit rather than by a decision.
	HarmHoldExpired = "hold_expired"
)

// HarmKinds are the values of harm_events_total's kind label.
var HarmKinds = []string{HarmGPUShareFailed, HarmSourceReplaced, HarmHoldExpired}

// Capture hold outcomes: how a pod's capture hold ended.
const (
	HoldCaptured = "captured" // its instance was captured; the pod was replaced by its restore
	HoldReleased = "released" // released into service by a decision (not captured)
	HoldExpired  = "expired"  // released at the hold limit
)

// HoldOutcomes are the values of capture_hold_seconds' outcome label.
var HoldOutcomes = []string{HoldCaptured, HoldReleased, HoldExpired}

// Not-capturable reasons: why a configuration was refused a capture.
// Only the reasons the agent can tell apart from its refusal texts today
// are here; every other refusal is "other".
const (
	// NotCapturableRDMAOutsideShim: a process holds RDMA devices the GPU
	// library does not release at the suspend.
	NotCapturableRDMAOutsideShim = "rdma_outside_shim"
	// NotCapturableMPTCP: a process holds MPTCP sockets.
	NotCapturableMPTCP = "mptcp"
	// NotCapturableOther: any other refusal.
	NotCapturableOther = "other"
)

// NotCapturableReasons are the values of not_capturable_total's reason
// label.
var NotCapturableReasons = []string{NotCapturableRDMAOutsideShim, NotCapturableMPTCP, NotCapturableOther}

// RecordStateUnknown is the state label of a record whose state is empty
// or none of RecordStates.
const RecordStateUnknown = "unknown"

// RecordStates are the values of group_records' state label: the states
// a capture record is written with (internal/agent/criu_group.go and
// criu_fallback.go), "abandoned" (a verifying record whose namespace went
// first, capture_inventory.go) and RecordStateUnknown.
var RecordStates = []string{
	"capturing", "verifying", "complete", "failed", "restore-failed",
	"gpushare-failed", "alias", "abandoned", RecordStateUnknown,
}

// holdBuckets are secondsBuckets with 3960, 4200 and 7200 added: a
// capture hold is limited to 66 minutes (3960 s), past the shared buckets'
// last (3600), and a quantile cannot exceed the highest finite bucket. The
// bucket at the limit itself keeps holds that ended under it from being
// interpolated past it.
var holdBuckets = append(slices.Clone(secondsBuckets), 3960, 4200, 7200)

func newHarmEvents() *prometheus.CounterVec {
	return prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "harm_events_total",
		Help:      "Workloads nvsnap hurt, by kind: gpushare_failed, source_replaced, hold_expired.",
	}, []string{"kind"})
}

func newNotCapturable() *prometheus.CounterVec {
	return prometheus.NewCounterVec(prometheus.CounterOpts{
		Namespace: namespace,
		Name:      "not_capturable_total",
		Help:      "Configurations refused a capture, by reason (a fixed set; other for the rest).",
	}, []string{"reason"})
}

func newCaptureHoldSeconds() *prometheus.HistogramVec {
	return prometheus.NewHistogramVec(prometheus.HistogramOpts{
		Namespace: namespace,
		Name:      "capture_hold_seconds",
		Help: "Time a warm pod was held out of service for a capture, by how the hold ended: captured, released, expired. " +
			"A pod replaced because its capture failed is not counted (see nvsnap_harm_events_total{kind=\"source_replaced\"}).",
		Buckets: holdBuckets,
	}, []string{"outcome"})
}

var (
	// HarmEvents counts harm events by kind.
	HarmEvents = newHarmEvents()

	// NotCapturable counts the configurations refused a capture, by reason.
	NotCapturable = newNotCapturable()

	// CaptureHoldSeconds is the time a pod was held out of service for a
	// capture while its containers were Ready, by how the hold ended. The
	// pods of an instance replaced because its capture failed are not
	// counted: that is a source_replaced harm event.
	CaptureHoldSeconds = newCaptureHoldSeconds()

	// GroupRecords is the number of capture records by state, every
	// state exported (0 where none). Exported by the inventory leader once
	// a scan of the records succeeds.
	GroupRecords = prometheus.NewGaugeVec(prometheus.GaugeOpts{
		Namespace: namespace,
		Name:      "group_records",
		Help:      "Capture records by state, every state exported (inventory leader only, after a successful scan).",
	}, []string{"state"})
)

var healthCollectors = []prometheus.Collector{HarmEvents, NotCapturable, CaptureHoldSeconds, GroupRecords}

// seedHealth creates every series of the health counters and the hold
// histogram at zero.
func seedHealth() { seedHealthInto(HarmEvents, NotCapturable, CaptureHoldSeconds) }

func seedHealthInto(harm, notCapturable *prometheus.CounterVec, hold *prometheus.HistogramVec) {
	for _, k := range HarmKinds {
		harm.WithLabelValues(k).Add(0)
	}
	for _, r := range NotCapturableReasons {
		notCapturable.WithLabelValues(r).Add(0)
	}
	for _, o := range HoldOutcomes {
		hold.WithLabelValues(o)
	}
}

// CountHarm counts a harm event of kind, held on its first sight; a kind
// outside HarmKinds is dropped.
func CountHarm(kind string) {
	if !slices.Contains(HarmKinds, kind) {
		return
	}
	count("harm_events", HarmEvents, kind)
}

// NotCapturableReason classes a refusal's text into NotCapturableReasons.
func NotCapturableReason(why string) string {
	t := strings.ToLower(why)
	switch {
	case strings.Contains(t, "holds mptcp sockets"):
		return NotCapturableMPTCP
	case strings.Contains(t, "holds rdma devices"):
		return NotCapturableRDMAOutsideShim
	default:
		return NotCapturableOther
	}
}

// CountNotCapturable counts a configuration refused a capture for why.
func CountNotCapturable(why string) {
	count("not_capturable", NotCapturable, NotCapturableReason(why))
}

// ObserveCaptureHold records a pod's capture hold that ended with outcome
// after d warm; an outcome outside HoldOutcomes is dropped.
func ObserveCaptureHold(outcome string, d time.Duration) {
	if !slices.Contains(HoldOutcomes, outcome) {
		return
	}
	observe("capture_hold", CaptureHoldSeconds, max(d, 0).Seconds(), outcome)
}

// RecordState is the group_records state label of a record's state.
func RecordState(state string) string {
	if state == RecordStateUnknown || !slices.Contains(RecordStates, state) {
		return RecordStateUnknown
	}
	return state
}

// SetGroupRecords exports the records by state (RecordState folds any
// other into unknown), every state at zero where there is none.
func SetGroupRecords(byState map[string]int) {
	n := map[string]int{}
	for s, c := range byState {
		n[RecordState(s)] += c
	}
	for _, s := range RecordStates {
		GroupRecords.WithLabelValues(s).Set(float64(n[s]))
	}
}

// ClearGroupRecords drops every group_records series: this agent no
// longer exports the inventory.
func ClearGroupRecords() {
	GroupRecords.Reset()
}
