// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package journalfs

import (
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
)

func TestAutoReleaseStrandTimeSurvivesSettlementAndRecovery(t *testing.T) {
	h := newHarness(t)
	store := h.open()
	submittedForResend(t, h, store, 2, journal.StateStranded)
	before := mustBatch(t, store, "b1", journal.StateStranded).UpdatedAt
	for range 2 {
		h.clock.Advance(3 * time.Hour)
		if err := store.SettleBatches(); err != nil {
			t.Fatal(err)
		}
		if _, err := store.Recover(RecoverOptions{Backend: "fake"}); err != nil {
			t.Fatal(err)
		}
		store = h.restart(store)
		if got := mustBatch(t, store, "b1", journal.StateStranded).UpdatedAt; !got.Equal(before) {
			t.Fatalf("strand time changed: %v -> %v", before, got)
		}
	}
}

func TestCountStrandedBefore(t *testing.T) {
	h := newHarness(t)
	store := h.open()
	submittedForResend(t, h, store, 2, journal.StateSubmitted)
	h.clock.Advance(5 * time.Hour)
	if err := store.MarkBatchStranded("b1"); err != nil {
		t.Fatal(err)
	}
	strand := mustBatch(t, store, "b1", journal.StateStranded).UpdatedAt
	if got := store.CountStrandedBefore(strand, strand, nil); got != 0 {
		t.Fatalf("at boundary = %d, want 0", got)
	}
	now := strand.Add(time.Hour)
	cutoff := strand.Add(time.Nanosecond)
	if got := store.CountStrandedBefore(cutoff, now, nil); got != 1 {
		t.Fatalf("after boundary = %d, want 1", got)
	}
	if allocations := testing.AllocsPerRun(100, func() { store.CountStrandedBefore(cutoff, now, nil) }); allocations != 0 {
		t.Errorf("gauge scan allocated %v times, want no copies", allocations)
	}
	exempt := map[string]time.Time{"b1": now}
	if got := store.CountStrandedBefore(cutoff, now, exempt); got != 0 {
		t.Fatalf("exempt = %d, want 0", got)
	}
	if got := store.CountStrandedBefore(cutoff, now.Add(time.Nanosecond), exempt); got != 1 {
		t.Fatalf("expired exemption = %d, want 1", got)
	}
	if err := store.ReleaseStranded("b1"); err != nil {
		t.Fatal(err)
	}
	if got := store.CountStrandedBefore(cutoff, now, nil); got != 0 {
		t.Fatalf("released = %d, want 0", got)
	}
}

func TestSegmentResendsToReadsWithoutCopying(t *testing.T) {
	h := newHarness(t)
	store := h.open()
	ids, _ := submittedForResend(t, h, store, 1, journal.StateStranded)
	if err := store.ReleaseStranded("b1"); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		id, destination string
		count           int
		found           bool
	}{
		{ids[0], "primary", 1, true}, {ids[0], "secondary", 0, true}, {"missing", "primary", 0, false},
	} {
		got, found := store.SegmentResendsTo(tc.id, tc.destination)
		if got != tc.count || found != tc.found {
			t.Errorf("count=%d found=%v, want %d/%v", got, found, tc.count, tc.found)
		}
	}
	if allocations := testing.AllocsPerRun(100, func() { store.SegmentResendsTo(ids[0], "primary") }); allocations != 0 {
		t.Errorf("lookup allocated %v times", allocations)
	}
	// Legacy counts without a destination split must still consume allowance.
	store.mu.Lock()
	store.segments[ids[0]].UnconfirmedResends = 3
	store.segments[ids[0]].DestinationResends = nil
	store.mu.Unlock()
	if got, found := store.SegmentResendsTo(ids[0], "secondary"); !found || got != 3 {
		t.Fatalf("legacy count=%d found=%v", got, found)
	}
}
