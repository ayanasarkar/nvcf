// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package metrics

import (
	"slices"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	dto "github.com/prometheus/client_model/go"
)

// gathered is every series of the default registry by metric name, each
// as its labels.
func gathered(t *testing.T) map[string][]map[string]string {
	t.Helper()
	mfs, err := prometheus.DefaultGatherer.Gather()
	if err != nil {
		t.Fatal(err)
	}
	out := map[string][]map[string]string{}
	for _, mf := range mfs {
		for _, m := range mf.GetMetric() {
			out[mf.GetName()] = append(out[mf.GetName()], labelMap(m))
		}
	}
	return out
}

// labelMap is a series' labels.
func labelMap(m *dto.Metric) map[string]string {
	l := map[string]string{}
	for _, p := range m.GetLabel() {
		l[p.GetName()] = p.GetValue()
	}
	return l
}

// values is the set of values label takes across series.
func values(series []map[string]string, label string) []string {
	var out []string
	for _, s := range series {
		out = append(out, s[label])
	}
	slices.Sort(out)
	return slices.Compact(out)
}

func sorted(v []string) []string {
	v = slices.Clone(v)
	slices.Sort(v)
	return v
}

// The agent exports every value of the harm, not-capturable and hold
// series at zero from its start, before any event: increase() then counts
// the first event, and absent() means the agent does not export them.
func TestRegisterAgentSeedsHealthSeriesAtZero(t *testing.T) {
	RegisterAgent()
	got := gathered(t)
	for name, want := range map[string]struct {
		label  string
		values []string
	}{
		"nvsnap_harm_events_total":    {"kind", HarmKinds},
		"nvsnap_not_capturable_total": {"reason", NotCapturableReasons},
		"nvsnap_capture_hold_seconds": {"outcome", HoldOutcomes},
	} {
		series := got[name]
		if len(series) == 0 {
			t.Errorf("%s: no series after RegisterAgent; want one per %s at zero", name, want.label)
			continue
		}
		if v := values(series, want.label); !slices.Equal(v, sorted(want.values)) {
			t.Errorf("%s: %s values %v, want %v", name, want.label, v, sorted(want.values))
		}
	}
	// The record gauge is exported by the inventory leader once its scan
	// succeeds, not at start: NvsnapRecordsMissing fires on a leader whose
	// scans never do.
	if s := got["nvsnap_group_records"]; len(s) != 0 {
		t.Errorf("nvsnap_group_records has %d series before any scan, want none", len(s))
	}
}

// Seeding creates every series at zero (on collectors of its own, so the
// test does not depend on what other tests counted).
func TestSeedHealthStartsAtZero(t *testing.T) {
	harm, refused, hold := newHarmEvents(), newNotCapturable(), newCaptureHoldSeconds()
	seedHealthInto(harm, refused, hold)
	for _, c := range []struct {
		vec    prometheus.Collector
		values []string
	}{{harm, HarmKinds}, {refused, NotCapturableReasons}, {hold, HoldOutcomes}} {
		got := series(t, c.vec)
		if len(got) != len(c.values) {
			t.Errorf("%d series after seeding, want %d", len(got), len(c.values))
		}
		for vals, v := range got {
			if v != 0 {
				t.Errorf("series %v = %v after seeding, want 0", *vals, v)
			}
		}
	}
}

// An event before the first scrape after an agent start (a hold released
// while the agent catches up) is held until a scrape read the seeded zero:
// applied at once, Prometheus would first see 1 and increase() would miss
// it.
func TestHealthEventsAreHeldOnFirstSight(t *testing.T) {
	fs := newFakeSight(2 * time.Minute)
	prev := sight
	sight = fs.firstSight
	defer func() { sight = prev }()
	seedHealth()
	h0 := value(t, HarmEvents, HarmSourceReplaced)
	r0 := value(t, NotCapturable, NotCapturableMPTCP)
	o0 := samples(t, CaptureHoldSeconds, HoldExpired)
	CountHarm(HarmSourceReplaced)
	CountNotCapturable("preflight: p: process 1 (x) holds MPTCP sockets (fd 3)")
	ObserveCaptureHold(HoldExpired, time.Hour)
	if value(t, HarmEvents, HarmSourceReplaced) != h0 || value(t, NotCapturable, NotCapturableMPTCP) != r0 ||
		samples(t, CaptureHoldSeconds, HoldExpired) != o0 {
		t.Fatal("an event was applied before any scrape read the zero")
	}
	fs.advance(2 * time.Minute)
	if value(t, HarmEvents, HarmSourceReplaced) != h0+1 || value(t, NotCapturable, NotCapturableMPTCP) != r0+1 ||
		samples(t, CaptureHoldSeconds, HoldExpired) != o0+1 {
		t.Error("a held event was not applied after the hold")
	}
}

// A kind outside the enum makes no series: the label stays bounded.
func TestCountHarmUnknownKindIsDropped(t *testing.T) {
	seedHealth()
	CountHarm("shim_off")
	CountHarm("")
	if v := values(seriesLabels(t, HarmEvents), "kind"); !slices.Equal(v, sorted(HarmKinds)) {
		t.Errorf("harm kinds %v, want only %v", v, sorted(HarmKinds))
	}
}

// Refusal texts as the agent writes them map onto the enum; anything else
// is "other", never the text.
func TestNotCapturableReason(t *testing.T) {
	for text, want := range map[string]string{
		"preflight: mini-service-nats-5c4d577bb5-kv6rh: process 3438359 (nats-server) holds MPTCP sockets (fd 4, fd 7)": NotCapturableMPTCP,
		"preflight: w-0: process 12 (python3) holds RDMA devices uverbs0 through libibverbs.so: NCCL's are released":    NotCapturableRDMAOutsideShim,
		"preflight: w-0: process 12 (python3) holds RDMA devices uverbs0: a checkpoint cannot save RDMA state":          NotCapturableRDMAOutsideShim,
		"no nvsnap agent came after 10m0s: node n1":                                                                     NotCapturableOther,
		"a companion of the instance cannot be captured (5 attempts): timeout":                                          NotCapturableOther,
		"":                                     NotCapturableOther,
		"some text naming pod ns/x-7f9 and 42": NotCapturableOther,
	} {
		if got := NotCapturableReason(text); got != want {
			t.Errorf("NotCapturableReason(%q) = %q, want %q", text, got, want)
		}
		if !slices.Contains(NotCapturableReasons, NotCapturableReason(text)) {
			t.Errorf("NotCapturableReason(%q) is outside the enum", text)
		}
	}
}

func TestCountNotCapturableStaysInEnum(t *testing.T) {
	seedHealth()
	before := value(t, NotCapturable, NotCapturableMPTCP)
	CountNotCapturable("preflight: p: process 1 (x) holds MPTCP sockets (fd 3)")
	CountNotCapturable("free text 1234 that must not become a label")
	if got := value(t, NotCapturable, NotCapturableMPTCP); got != before+1 {
		t.Errorf("not_capturable_total{reason=mptcp} = %v, want %v", got, before+1)
	}
	if v := values(seriesLabels(t, NotCapturable), "reason"); !slices.Equal(v, sorted(NotCapturableReasons)) {
		t.Errorf("reasons %v, want only %v", v, sorted(NotCapturableReasons))
	}
}

// The hold histogram reaches past the 66-minute hold limit (3960 s), so
// NvsnapHoldLong's p99 > 3960 can be true: the shared buckets end at 3600.
// A bucket at the limit keeps holds under it below it.
func TestCaptureHoldBucketsReachPastTheHoldLimit(t *testing.T) {
	for _, b := range []float64{3960, 4200, 7200} {
		if !slices.Contains(holdBuckets, b) {
			t.Errorf("capture_hold_seconds buckets %v lack %v", holdBuckets, b)
		}
	}
	if n := len(holdBuckets); n != len(secondsBuckets)+3 {
		t.Errorf("capture_hold_seconds has %d buckets, want %d", n, len(secondsBuckets)+3)
	}
	if !slices.IsSorted(holdBuckets) {
		t.Errorf("capture_hold_seconds buckets not sorted: %v", holdBuckets)
	}
}

func TestObserveCaptureHold(t *testing.T) {
	seedHealth()
	before := samples(t, CaptureHoldSeconds, HoldExpired)
	ObserveCaptureHold(HoldExpired, 66*time.Minute+30*time.Second)
	ObserveCaptureHold("bogus", time.Minute) // dropped: outside the enum
	if got := samples(t, CaptureHoldSeconds, HoldExpired); got != before+1 {
		t.Errorf("capture_hold_seconds{outcome=expired} has %d observations, want %d", got, before+1)
	}
	if v := values(seriesLabels(t, CaptureHoldSeconds), "outcome"); !slices.Equal(v, sorted(HoldOutcomes)) {
		t.Errorf("outcomes %v, want only %v", v, sorted(HoldOutcomes))
	}
}

// RecordState bounds the record state label: an unknown or empty state is
// "unknown".
func TestRecordState(t *testing.T) {
	for _, s := range RecordStates {
		if got := RecordState(s); got != s {
			t.Errorf("RecordState(%q) = %q", s, got)
		}
	}
	for _, s := range []string{"", "Complete", "nvsnap-criu-group-abc", "weird"} {
		if got := RecordState(s); got != RecordStateUnknown {
			t.Errorf("RecordState(%q) = %q, want %q", s, got, RecordStateUnknown)
		}
	}
}

// SetGroupRecords exports every state, at zero where there is none, so a
// state's series does not come and go; ClearGroupRecords drops them all.
func TestSetGroupRecords(t *testing.T) {
	SetGroupRecords(map[string]int{"complete": 3, "weird": 2, "": 1})
	got := map[string]float64{}
	for vals, v := range series(t, GroupRecords) {
		got[(*vals)[0]] = v
	}
	if len(got) != len(RecordStates) {
		t.Errorf("group_records has %d series, want one per state (%d): %v", len(got), len(RecordStates), got)
	}
	if got["complete"] != 3 || got[RecordStateUnknown] != 3 || got["verifying"] != 0 {
		t.Errorf("group_records = %v, want complete 3, unknown 3, verifying 0", got)
	}
	ClearGroupRecords()
	if n := len(series(t, GroupRecords)); n != 0 {
		t.Errorf("group_records has %d series after ClearGroupRecords, want none", n)
	}
}

// seriesLabels is every series of c, as its labels.
func seriesLabels(t *testing.T, c prometheus.Collector) []map[string]string {
	t.Helper()
	reg := prometheus.NewRegistry()
	reg.MustRegister(c)
	mfs, err := reg.Gather()
	if err != nil {
		t.Fatal(err)
	}
	var out []map[string]string
	for _, mf := range mfs {
		for _, m := range mf.GetMetric() {
			out = append(out, labelMap(m))
		}
	}
	return out
}
