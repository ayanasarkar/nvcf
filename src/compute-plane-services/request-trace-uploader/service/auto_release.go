// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package service

import (
	"log/slog"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/telemetry"
)

type autoReleaseAdmission struct {
	at       time.Time
	segments int
}

// autoReleaseAllowance includes operator releases and legacy resends. The
// <= N check permits up to N+1 resends: N releases after an initial resend,
// or N+1 after a direct strand. Every member must have allowance left.
func (u *Uploader) autoReleaseAllowance(b journal.Batch) (int, bool) {
	limit := u.cfg.StrandedAutoReleases
	if limit == nil || *limit == 0 || len(b.Members) == 0 {
		return 0, false
	}
	resends := 0
	for _, m := range b.Members {
		count, ok := u.store.SegmentResendsTo(m.SegmentID, b.Destination)
		if !ok {
			return 0, false
		}
		if count > *limit {
			return 0, false
		}
		resends = max(resends, count)
	}
	return resends, true
}

type autoReleaseStatus struct {
	status backend.Status
	readAt time.Time
	// retryAt backs off a failed release write without changing its status read time.
	retryAt time.Time
}

func (s autoReleaseStatus) eligible(b journal.Batch) bool {
	return s.readAt.After(b.UpdatedAt) && (s.status == backend.StatusFailed || s.status == backend.StatusNotFound)
}

// autoReleaseRoom only reads admission history. An empty window admits one
// whole batch even when it exceeds the budget, so large batches progress.
func (u *Uploader) autoReleaseRoom(now time.Time, segments int) bool {
	used := 0
	for _, admission := range u.autoReleases {
		if now.Sub(admission.at) < time.Minute {
			used += admission.segments
		}
	}
	return used == 0 || segments <= u.faults.CreatesPerMinute-used
}

func (u *Uploader) autoReleaseBlocked(b journal.Batch, now time.Time) bool {
	return u.draining.Load() || u.policy.Held(now, b.Destination).Active(now) || !u.autoReleaseRoom(now, len(b.Members))
}

// recordAutoRelease prunes history only when admitting a transition. The
// poll lock protects both the history and cached status/admission decisions.
func (u *Uploader) recordAutoRelease(now time.Time, segments int) {
	first := 0
	for first < len(u.autoReleases) && now.Sub(u.autoReleases[first].at) >= time.Minute {
		first++
	}
	u.autoReleases = append(u.autoReleases[first:], autoReleaseAdmission{at: now, segments: segments})
}

// autoRelease uses the same durable move as an operator release. A visible
// release with failed member writes still counts as a possible duplicate;
// settlement or recovery frees those members exactly once.
func (u *Uploader) autoRelease(b journal.Batch, status backend.Status, now time.Time) error {
	resends, allowed := u.autoReleaseAllowance(b)
	if !allowed || now.Before(b.UpdatedAt.Add(u.cfg.StrandedAutoReleaseWait)) || u.draining.Load() {
		return nil
	}
	if u.autoReleaseBlocked(b, now) {
		u.autoReleaseDeferred[b.ID] = true
		u.setReleaseGrace(b.ID, now)
		return nil
	}
	// Run takes this same lock to begin drain. A release already writing
	// finishes before that boundary; one arriving afterward cannot free work.
	u.point(pointDrainLockAttempt)
	u.drainMu.Lock()
	defer u.drainMu.Unlock()
	if u.draining.Load() {
		return nil
	}
	before, _ := u.store.Batch(b.ID)
	err := u.store.ReleaseStranded(b.ID)
	if err != nil {
		delete(u.autoReleaseDeferred, b.ID)
		cached := u.lastStatus[b.ID]
		cached.retryAt = now.Add(strandedPollInterval)
		u.lastStatus[b.ID] = cached
		u.stateMu.Lock()
		u.releaseGrace[b.ID] = time.Time{}
		delete(u.releaseExemptUntil, b.ID)
		u.stateMu.Unlock()
	}
	if after, ok := u.store.Batch(b.ID); ok && before.State == journal.StateStranded && after.State == journal.StateReleased {
		u.recordAutoRelease(now, len(b.Members))
		u.metrics.Add(telemetry.SubmitsAmbiguous, 1, nil)
		if err == nil {
			u.metrics.Add(telemetry.JobsAutoReleased, 1, telemetry.Labels{"status": string(status)})
		}
		slog.Warn("stranded batch automatically released; its work is sent again alone per segment and may land twice",
			"batch", b.ID, "segments", len(b.Members), "resends", resends+1)
		u.point(PointAutoReleased)
	}
	return err
}

// prepareReleaseGrace runs before the first age observation of a poll round.
// Legacy backlog gets a bounded chance to drain before it raises an alert.
// Any ineligible status read revokes the exemption; subsequent rounds never
// extend it. Pending, unreadable, exhausted and write-failed work still alerts.
func (u *Uploader) prepareReleaseGrace(batches []journal.Batch, now time.Time) {
	for _, b := range batches {
		if b.State != journal.StateStranded || b.Receipt == nil || b.Receipt.Backend != u.name || now.Before(b.UpdatedAt.Add(u.cfg.StrandedAutoReleaseWait)) {
			continue
		}
		// Anchor grace even while the status is ineligible, so later failures
		// cannot hide work that has already aged into the operator gauge.
		u.stateMu.Lock()
		if _, seen := u.releaseGrace[b.ID]; !seen {
			u.releaseGrace[b.ID] = now
		}
		u.stateMu.Unlock()
		_, allowed := u.autoReleaseAllowance(b)
		cached, read := u.lastStatus[b.ID]
		eligible := allowed && (!read || cached.eligible(b))
		if eligible {
			u.setReleaseGrace(b.ID, now)
		} else {
			u.stateMu.Lock()
			delete(u.releaseExemptUntil, b.ID)
			if !now.Before(b.UpdatedAt.Add(u.cfg.StrandedAutoReleaseWait + time.Hour)) {
				u.releaseGrace[b.ID] = time.Time{}
			}
			u.stateMu.Unlock()
		}
	}
	u.stateMu.Lock()
	u.releaseGaugeReady = true
	u.stateMu.Unlock()
}

func (u *Uploader) setReleaseGrace(id string, now time.Time) {
	u.stateMu.Lock()
	defer u.stateMu.Unlock()
	since, seen := u.releaseGrace[id]
	if !seen {
		since = now
		u.releaseGrace[id] = since
	}
	u.releaseExemptUntil[id] = since.Add(time.Hour)
}
