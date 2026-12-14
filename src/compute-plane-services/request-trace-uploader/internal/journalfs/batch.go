// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package journalfs

import (
	"errors"
	"fmt"
	"slices"
	"sort"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
)

// CreateBatch writes the batch at Submitting before the backend is called,
// then points every member destination at it. The batch file is written
// first and is the source of truth for membership, so a crash between the
// two steps is repaired by Recover.
//
// Member transport fields are taken from the member's own entry; the path a
// caller passes must match it.
func (s *Store) CreateBatch(b journal.Batch) error {
	if !batchIDPattern.MatchString(b.ID) {
		return errors.New("create batch: id must be 1 to 128 letters, digits, '-' or '_'")
	}
	if b.Backend == "" || b.Destination == "" || len(b.Members) == 0 {
		return errors.New("create batch: a backend, a destination and at least one member are required")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.openLocked(); err != nil {
		return err
	}
	if _, exists := s.batches[b.ID]; exists {
		return fmt.Errorf("create batch: batch %s already exists", b.ID)
	}
	members := make([]journal.Member, 0, len(b.Members))
	seen := make(map[string]bool, len(b.Members))
	for _, m := range b.Members {
		if seen[m.SegmentID] {
			return fmt.Errorf("create batch: segment %s listed twice", shortID(m.SegmentID))
		}
		seen[m.SegmentID] = true
		dest, err := s.batchableLocked(m, b)
		if err != nil {
			return fmt.Errorf("create batch: %w", err)
		}
		members = append(members, journal.Member{
			SegmentID: m.SegmentID,
			Path:      dest.Transport.Path,
			SHA256:    dest.Transport.SHA256,
			Bytes:     dest.Transport.Bytes,
			Rows:      dest.Transport.Rows,
		})
	}
	now := s.now()
	record := &journal.Batch{
		V:           journal.SchemaVersion,
		ID:          b.ID,
		Backend:     b.Backend,
		Destination: b.Destination,
		State:       journal.StateSubmitting,
		Members:     members,
		Attempts:    1,
		CreatedAt:   now,
		UpdatedAt:   now,
	}
	if err := s.writeBatch(record); err != nil {
		if errors.Is(err, ErrNotSynced) {
			s.batches[record.ID] = record
		}
		return err
	}
	s.batches[record.ID] = record
	for _, m := range record.Members {
		if err := s.attachLocked(m.SegmentID, record); err != nil {
			return fmt.Errorf("attach batch member: %w", err)
		}
	}
	return nil
}

func (s *Store) batchableLocked(m journal.Member, b journal.Batch) (*journal.Destination, error) {
	seg, ok := s.segments[m.SegmentID]
	if !ok {
		return nil, fmt.Errorf("%w: segment %s", journal.ErrNotFound, shortID(m.SegmentID))
	}
	if seg.Backend != b.Backend {
		return nil, fmt.Errorf("segment %s was prepared for another backend", shortID(seg.ID))
	}
	dest := seg.Destinations[b.Destination]
	if dest == nil {
		return nil, fmt.Errorf("segment %s has no transport for this destination", shortID(seg.ID))
	}
	if (seg.State != journal.StatePrepared && seg.State != journal.StateSubmitting) ||
		dest.State != journal.StatePrepared || dest.BatchID != "" {
		return nil, fmt.Errorf("%w: segment %s is %s and its destination is %s", journal.ErrInvalidTransition, shortID(seg.ID), seg.State, dest.State)
	}
	if m.Path != dest.Transport.Path {
		return nil, fmt.Errorf("segment %s member path does not match its transport", shortID(seg.ID))
	}
	if live := s.liveBatchListingLocked(seg.ID, b.Destination); live != "" {
		return nil, fmt.Errorf("%w: segment %s is listed by live batch %s", journal.ErrInvalidTransition, shortID(seg.ID), live)
	}
	return dest, nil
}

// liveBatchListingLocked returns a batch that is not finished and lists the
// segment for the destination, such as one whose attach of that member
// failed. Recover attaches the member to it; it never joins a second batch.
func (s *Store) liveBatchListingLocked(segmentID, destination string) string {
	for _, b := range s.batches {
		if terminalBatch(b.State) || b.Destination != destination {
			continue
		}
		for _, m := range b.Members {
			if m.SegmentID == segmentID {
				return b.ID
			}
		}
	}
	return ""
}

// attachLocked points one member destination at its batch. It is a no-op
// when the destination already points there.
func (s *Store) attachLocked(segmentID string, b *journal.Batch) error {
	seg, ok := s.segments[segmentID]
	if !ok {
		return fmt.Errorf("%w: segment %s", journal.ErrNotFound, shortID(segmentID))
	}
	if dest := seg.Destinations[b.Destination]; dest != nil && dest.BatchID == b.ID {
		return nil
	}
	return s.updateSegmentLocked(segmentID, func(seg *journal.Segment) error {
		dest := seg.Destinations[b.Destination]
		if dest == nil || dest.State != journal.StatePrepared || dest.BatchID != "" {
			return fmt.Errorf("%w: segment %s cannot join batch %s", journal.ErrInvalidTransition, shortID(seg.ID), b.ID)
		}
		dest.BatchID = b.ID
		dest.State = journal.StateSubmitting
		return s.settleInFlight(seg)
	})
}

// Batch returns a copy of one batch entry.
func (s *Store) Batch(id string) (journal.Batch, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	b, ok := s.batches[id]
	if !ok {
		return journal.Batch{}, false
	}
	return copyBatch(b), true
}

// Batches returns copies of every batch entry, oldest first.
func (s *Store) Batches() []journal.Batch {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]journal.Batch, 0, len(s.batches))
	for _, b := range s.batches {
		out = append(out, copyBatch(b))
	}
	sort.Slice(out, func(i, j int) bool {
		if !out[i].CreatedAt.Equal(out[j].CreatedAt) {
			return out[i].CreatedAt.Before(out[j].CreatedAt)
		}
		return out[i].ID < out[j].ID
	})
	return out
}

// OldestJobAges returns, for each of states, the age at now of the oldest
// job in that state: the largest now minus SubmittedAt of a batch with a
// receipt. A state with none is absent. Each age is taken per batch, as a
// caller would from a copy, so a time read in this process keeps its
// monotonic reading. It reads the entries in place, without copying or
// sorting them, so a gauge can call it on every round.
func (s *Store) OldestJobAges(now time.Time, states ...journal.State) map[journal.State]time.Duration {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make(map[journal.State]time.Duration, len(states))
	for _, b := range s.batches {
		if b.Receipt == nil || b.SubmittedAt.IsZero() || !slices.Contains(states, b.State) {
			continue
		}
		age := now.Sub(b.SubmittedAt)
		if oldest, ok := out[b.State]; !ok || age > oldest {
			out[b.State] = age
		}
	}
	return out
}

// SetReceipt records what the backend returned for a batch, in one write to
// the batch file, so every member becomes Submitted together. It must be
// called as soon as a non-empty id comes back, even when the call also
// returned an error. The receipt is written once: the same id again is a
// no-op, and a different id is ErrReceiptExists.
func (s *Store) SetReceipt(batchID string, r journal.Receipt) error {
	if r.ID == "" || r.Backend == "" {
		return errors.New("set receipt: a backend and an id are required")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	b, ok := s.batches[batchID]
	if !ok {
		return fmt.Errorf("%w: batch %s", journal.ErrNotFound, batchID)
	}
	if r.Backend != b.Backend {
		return fmt.Errorf("set receipt: batch %s belongs to another backend", batchID)
	}
	if b.Receipt != nil {
		if b.Receipt.ID == r.ID {
			return nil
		}
		return fmt.Errorf("%w: batch %s", journal.ErrReceiptExists, batchID)
	}
	return s.updateBatchLocked(batchID, func(b *journal.Batch) error {
		if err := batchTransition(b, journal.StateSubmitted); err != nil {
			return err
		}
		now := s.now()
		if r.At.IsZero() {
			r.At = now
		}
		b.Receipt = &r
		b.SubmittedAt = now
		return nil
	})
}

// RetryBatch records a retryable failure that created nothing, with the time
// of the next attempt, so the wait survives a restart. A batch with a
// receipt has a job and is polled instead.
func (s *Store) RetryBatch(batchID string, next time.Time, errorClass string) error {
	return s.updateBatch(batchID, func(b *journal.Batch) error {
		if b.Receipt != nil {
			return fmt.Errorf("%w: batch %s has a job to poll", journal.ErrReceiptExists, batchID)
		}
		if err := batchTransition(b, journal.StateRetryWait); err != nil {
			return err
		}
		b.NextRetryAt = next
		b.LastErrorClass = errorClass
		return nil
	})
}

// ResumeBatch moves a waiting or ambiguous batch back to Submitting and counts
// the attempt. A batch with a receipt is never submitted again; resubmitting
// its members means releasing it and creating a new batch.
func (s *Store) ResumeBatch(batchID string) error {
	return s.updateBatch(batchID, func(b *journal.Batch) error {
		if b.Receipt != nil {
			return fmt.Errorf("%w: batch %s cannot be submitted again", journal.ErrReceiptExists, batchID)
		}
		if err := batchTransition(b, journal.StateSubmitting); err != nil {
			return err
		}
		b.Attempts++
		b.NextRetryAt = time.Time{}
		return nil
	})
}

// MarkBatchAmbiguous records that a submit may or may not have committed.
func (s *Store) MarkBatchAmbiguous(batchID, errorClass string) error {
	return s.updateBatch(batchID, func(b *journal.Batch) error {
		if err := batchTransition(b, journal.StateAmbiguous); err != nil {
			return err
		}
		b.LastErrorClass = errorClass
		return nil
	})
}

// MarkBatchStranded pins a job and sets UpdatedAt as its strand time.
// Polling and settlement leave that time intact, so automatic release waits
// survive restarts. A late success or ReleaseStranded ends the strand.
func (s *Store) MarkBatchStranded(batchID string) error {
	return s.updateBatch(batchID, func(b *journal.Batch) error {
		return batchTransition(b, journal.StateStranded)
	})
}

// ConfirmBatch records SUCCESS for a batch with a receipt, then for every member
// destination. A member whose destinations are all confirmed becomes
// Confirmed and is ready for cleanup. Recover finishes a fan-out that a crash
// interrupted.
func (s *Store) ConfirmBatch(batchID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	err := s.updateBatchLocked(batchID, func(b *journal.Batch) error {
		if b.Receipt == nil {
			return fmt.Errorf("%w: batch %s has no receipt to confirm", journal.ErrInvalidTransition, batchID)
		}
		if err := batchTransition(b, journal.StateConfirmed); err != nil {
			return err
		}
		b.ConfirmedAt = s.now()
		return nil
	})
	if err != nil {
		return err
	}
	return s.settleMembersLocked(s.batches[batchID])
}

// ReleaseBatch ends a batch and returns its members' destinations to
// Prepared, so they can be batched again: alone after a split, or under a new
// batch after an ambiguous receipt. Quarantined or finished members stay as
// they are.
func (s *Store) ReleaseBatch(batchID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	err := s.updateBatchLocked(batchID, func(b *journal.Batch) error {
		return batchTransition(b, journal.StateReleased)
	})
	if err != nil {
		return err
	}
	return s.settleMembersLocked(s.batches[batchID])
}

// ReleaseForResend releases the batch as a resend, so its members are
// batched and sent again as a new job, each with one resend counted for the
// batch's destination.
//
// The release is written first and each member's count in the write that
// frees it, so a stop in between leaves the members held by the released
// batch until SettleBatches or Recover counts and frees them. A stop before
// the release counts nothing, and the job is still sent again.
func (s *Store) ReleaseForResend(batchID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	b, ok := s.batches[batchID]
	if !ok {
		return fmt.Errorf("batch %s is not in the journal", shortID(batchID))
	}
	return s.releaseCountedLocked(b, func(b *journal.Batch) error {
		return batchTransition(b, journal.StateReleased)
	})
}

// ReleaseStranded releases a stranded batch for one more send, either by
// operator request or after the service checks automatic-release eligibility.
// It counts one resend per member in the write that frees that member, as
// ReleaseForResend does. Eligibility and pacing belong to the caller.
//
// This move stays outside the transition table. A batch that is not stranded
// is refused, so a repeated request changes nothing. A crash before the
// release record leaves the batch stranded with nothing counted. After that
// record, SettleBatches or Recover finishes the members exactly once.
func (s *Store) ReleaseStranded(batchID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.openLocked(); err != nil {
		return err
	}
	b, ok := s.batches[batchID]
	if !ok {
		return fmt.Errorf("%w: batch %s", journal.ErrNotFound, batchID)
	}
	if b.State != journal.StateStranded {
		return fmt.Errorf("%w: batch %s is %s, not stranded", journal.ErrInvalidTransition, batchID, b.State)
	}
	return s.releaseCountedLocked(b, func(b *journal.Batch) error {
		if b.State != journal.StateStranded {
			return fmt.Errorf("%w: batch %s is %s, not stranded", journal.ErrInvalidTransition, b.ID, b.State)
		}
		b.State = journal.StateReleased
		return nil
	})
}

// releaseCountedLocked applies release to the batch, marked as a resend,
// then settles its members, which counts the resend on each.
func (s *Store) releaseCountedLocked(b *journal.Batch, release func(*journal.Batch) error) error {
	err := s.updateBatchLocked(b.ID, func(b *journal.Batch) error {
		if err := release(b); err != nil {
			return err
		}
		b.Resend = true
		return nil
	})
	if err != nil {
		return err
	}
	return s.settleMembersLocked(s.batches[b.ID])
}

// SettleBatches applies every confirmed or released batch to the members
// it has not reached yet, such as after a member write failed during
// ConfirmBatch. It writes nothing when every member is settled, so a caller
// can run it on every round.
func (s *Store) SettleBatches() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.openLocked(); err != nil {
		return err
	}
	var errs []error
	for _, b := range s.sortedBatchesLocked() {
		if terminalBatch(b.State) {
			errs = append(errs, s.settleMembersLocked(b))
		}
	}
	return errors.Join(errs...)
}

// settleMembersLocked applies a terminal batch state to every member
// destination that still points at the batch. It is idempotent and skips a
// destination that is already settled. A released resend counts the resend
// in the same write that frees the destination, so it is counted once.
func (s *Store) settleMembersLocked(b *journal.Batch) error {
	var errs []error
	for _, m := range b.Members {
		seg, ok := s.segments[m.SegmentID]
		if !ok {
			continue
		}
		dest := seg.Destinations[b.Destination]
		if dest == nil || dest.BatchID != b.ID {
			continue
		}
		if b.State == journal.StateConfirmed && dest.State == journal.StateConfirmed && inFlightTarget(seg) == seg.State {
			continue
		}
		err := s.updateSegmentLocked(seg.ID, func(seg *journal.Segment) error {
			dest := seg.Destinations[b.Destination]
			switch b.State {
			case journal.StateConfirmed:
				dest.State = journal.StateConfirmed
				dest.ConfirmedAt = b.ConfirmedAt
				dest.Exported = b.Receipt != nil && b.Receipt.Exported
			case journal.StateReleased:
				dest.BatchID = ""
				if dest.State == journal.StateSubmitting {
					dest.State = journal.StatePrepared
				}
				if b.Resend {
					countResend(seg, b.Destination)
				}
			}
			return s.settleInFlight(seg)
		})
		errs = append(errs, err)
	}
	return errors.Join(errs...)
}

// countResend counts one resend of seg's work to destination. The
// segment-wide count goes up too, so an older version still sees it.
func countResend(seg *journal.Segment, destination string) {
	seg.UnconfirmedResends++
	if seg.DestinationResends == nil {
		seg.DestinationResends = map[string]int{}
	}
	seg.DestinationResends[destination]++
}

// settleInFlight derives a segment's state from its destinations while it is
// in flight: Confirmed when every destination is, Submitting while any is in
// a batch, and Prepared otherwise.
func (s *Store) settleInFlight(seg *journal.Segment) error {
	target := inFlightTarget(seg)
	if target == seg.State {
		return nil
	}
	if err := transition(seg, target); err != nil {
		return err
	}
	if target == journal.StateConfirmed {
		seg.ConfirmedAt = s.now()
	}
	return nil
}

func (s *Store) updateBatch(id string, change func(*journal.Batch) error) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.updateBatchLocked(id, change)
}

func (s *Store) updateBatchLocked(id string, change func(*journal.Batch) error) error {
	current, ok := s.batches[id]
	if !ok {
		return fmt.Errorf("%w: batch %s", journal.ErrNotFound, id)
	}
	next := copyBatch(current)
	if err := change(&next); err != nil {
		return err
	}
	next.UpdatedAt = s.now()
	err := s.writeBatch(&next)
	if err == nil || errors.Is(err, ErrNotSynced) {
		s.batches[id] = &next
	}
	return err
}

func batchTransition(b *journal.Batch, to journal.State) error {
	if !journal.CanTransitionBatch(b.State, to) {
		return fmt.Errorf("%w: batch %s from %s to %s", journal.ErrInvalidTransition, b.ID, b.State, to)
	}
	b.State = to
	if to == journal.StateAmbiguous {
		b.MayHaveLanded = true
	}
	return nil
}

// inFlightTarget returns the state an in-flight segment should hold given
// its destinations. A segment that is not in flight keeps its state.
func inFlightTarget(seg *journal.Segment) journal.State {
	if !inFlight(seg.State) {
		return seg.State
	}
	target := journal.StatePrepared
	confirmed := 0
	for _, dest := range seg.Destinations {
		switch dest.State {
		case journal.StateSubmitting:
			target = journal.StateSubmitting
		case journal.StateConfirmed:
			confirmed++
		}
	}
	if confirmed > 0 && confirmed == len(seg.Destinations) {
		target = journal.StateConfirmed
	}
	return target
}

// CountStrandedBefore counts in place, without copying or sorting batches.
// Exemptions expire strictly after their deadline. The caller must keep the
// exemption map stable during this call.
func (s *Store) CountStrandedBefore(cutoff, now time.Time, exemptUntil map[string]time.Time) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	count := 0
	for _, b := range s.batches {
		if b.State != journal.StateStranded || !b.UpdatedAt.Before(cutoff) {
			continue
		}
		if until, ok := exemptUntil[b.ID]; ok && !now.After(until) {
			continue
		}
		count++
	}
	return count
}
