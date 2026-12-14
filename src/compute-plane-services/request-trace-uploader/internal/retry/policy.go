// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package retry

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend"
)

// Stage says which call failed.
type Stage string

const (
	// StageSubmit means Submit returned an error.
	StageSubmit Stage = "submit"
	// StageStatus means a Status read failed, so the job's state is unknown.
	StageStatus Stage = "status"
	// StageJob means Status read the job and reported StatusFailed.
	StageJob Stage = "job"
)

// Action is what the caller does with the failed item: one segment, or one
// batch of segments submitted as one job.
type Action string

const (
	// ActionHold keeps the item and sends it again once the gate opens. No
	// attempt is counted, and a batch is neither split nor quarantined.
	ActionHold Action = "hold"
	// ActionRetry counts an attempt and sends the item again when its own
	// State.Failed backoff is due.
	ActionRetry Action = "retry"
	// ActionQuarantine quarantines the item. A batch first splits into solo
	// jobs to find the member at fault.
	ActionQuarantine Action = "quarantine"
	// ActionPoll keeps polling the item's job. A job that exists is never
	// submitted again.
	ActionPoll Action = "poll"
	// ActionResubmit sends the item again and counts it as a possible
	// duplicate.
	ActionResubmit Action = "resubmit"
	// ActionRetain keeps the item and waits for an operator.
	ActionRetain Action = "retain"
	// ActionResendOnce sends a job's work again as a new job, but only once:
	// the job failed in a way that may still have landed, so the resend is
	// counted as a possible duplicate. A second such failure is stranded,
	// subject to the automatic-release wait and allowance.
	ActionResendOnce Action = "resend_once"
)

// Failure is one failed call for one item.
type Failure struct {
	// Key identifies the item: a segment id, or a batch id for a batch job.
	Key string
	// Lane is the destination the item was sent to. It matters only after
	// IsolateLanes; empty means the backend's one destination.
	Lane  string
	Stage Stage
	Fault backend.Fault
	// JobID reports whether a job id is known for the item.
	JobID bool
	// Attempts counts the item's failures so far that were not of the whole
	// backend, including this one, as the journal records them. A failure
	// while the backend is held is not counted.
	Attempts int
}

// Decision is what Policy.Failed decided.
type Decision struct {
	Action Action
	// Scope is the fault's scope after auth and correlation are applied.
	Scope backend.Scope
	// Hold is the hold on every submit in effect after this failure.
	Hold Hold
}

// Policy turns failures into actions and keeps the gate, the correlator, the
// create budget and the breaker for one uploader.
type Policy struct {
	cfg         Config
	gate        *Gate
	correlator  *Correlator
	limiter     *Limiter
	breaker     *Breaker
	unconfirmed unconfirmedCounts
	// lanes is set once by IsolateLanes and read-only after.
	lanes map[string]*lane
}

// unconfirmedIdle is how long a count is kept with no new unconfirmed
// upload. Work that was released into other batches or evicted never
// reports success or quarantine under its old key, so this bounds the map.
const unconfirmedIdle = 24 * time.Hour

// unconfirmedCounts counts, per item, the uploads the destination could not
// confirm. It is kept in memory, cleared when the item succeeds or is
// quarantined, and forgotten after unconfirmedIdle without a new one.
type unconfirmedCounts struct {
	mu     sync.Mutex
	counts map[string]unconfirmedCount
}

type unconfirmedCount struct {
	n    int
	last time.Time
}

// add counts one more unconfirmed upload of key at now and returns its
// count, after dropping the counts idle for longer than unconfirmedIdle.
func (u *unconfirmedCounts) add(now time.Time, key string) int {
	u.mu.Lock()
	defer u.mu.Unlock()
	if u.counts == nil {
		u.counts = map[string]unconfirmedCount{}
	}
	cutoff := now.Add(-unconfirmedIdle)
	for k, c := range u.counts {
		if c.last.Before(cutoff) {
			delete(u.counts, k)
		}
	}
	c := u.counts[key]
	c.n++
	c.last = now
	u.counts[key] = c
	return c.n
}

func (u *unconfirmedCounts) forget(key string) {
	u.mu.Lock()
	defer u.mu.Unlock()
	delete(u.counts, key)
}

// NewPolicy validates cfg and builds a policy. rand returns uniform values in
// [0, 1); nil uses math/rand/v2.
func NewPolicy(cfg Config, rand func() float64) (*Policy, error) {
	if err := cfg.Validate(); err != nil {
		return nil, fmt.Errorf("fault handling config: %w", err)
	}
	return &Policy{
		cfg:        cfg,
		gate:       NewGate(cfg, rand),
		correlator: NewCorrelator(cfg.CorrelationWindow, cfg.BackendScopeSegments, cfg.SegmentScopeFailures),
		limiter:    NewLimiter(cfg.CreatesPerMinute, cfg.CreateBurst),
		breaker:    NewBreaker(cfg.QuarantineTrip, cfg.QuarantineResume),
	}, nil
}

// Gate returns the hold on every submit. Submitters call WaitSubmit instead
// of waiting on it directly.
func (p *Policy) Gate() *Gate { return p.gate }

// Limiter returns the per-pod create budget that WaitSubmit draws from.
func (p *Policy) Limiter() *Limiter { return p.limiter }

// Breaker returns the quarantine breaker. The caller records every
// quarantine on it and stops preparing new segments while it is tripped.
func (p *Policy) Breaker() *Breaker { return p.breaker }

// Failed decides what to do after f and updates the gate. An auth fault is
// always backend scope, so it holds every submit whatever it claims. A fault
// with empty fields, such as a failed job that gave no reason, counts as
// retryable with unknown scope. The action rules, in order:
//
//  1. A failed status read keeps polling: the job may still land.
//  2. A submit that returned a job id keeps polling that job.
//  3. An auth fault holds, so auth never splits a batch or quarantines
//     anything.
//  4. An uncertain job failure is sent again once as a new job. An
//     uncertain submit with no job id follows Config.AmbiguousWithoutID,
//     unless the backend is resubmit safe, where it is an ordinary
//     retryable fault. With resubmit, an upload the destination could not
//     confirm is sent again until the item has gone unconfirmed more than
//     Config.UnconfirmedResends times, then quarantined; any other
//     uncertain submit is sent again with no limit.
//  5. Backend scope holds.
//  6. Segment scope quarantines when terminal or after
//     Config.SegmentScopeFailures attempts, and retries otherwise.
//  7. An unknown scope that correlation cannot settle retries, except that
//     a permanent fault is quarantined after Config.SegmentScopeFailures
//     attempts, because the same request fails the same way.
func (p *Policy) Failed(now time.Time, caps backend.Capabilities, f Failure) Decision {
	fault := normalize(f.Fault)
	auth := fault.Reason == backend.ReasonAuth
	own := p.lanes[f.Lane]
	correlator := p.correlator
	if own != nil {
		correlator = own.correlator
	}
	correlated := false
	switch {
	case auth:
		fault.Scope = backend.ScopeBackend
	case fault.Scope == backend.ScopeUnknown:
		fault.Scope = correlator.Failure(now, f.Key, fault.Reason, f.Attempts)
		correlated = true
	}
	if own != nil && correlated {
		// Only this lane's items failed alike: hold this lane, and the
		// whole backend once no lane is left sending.
		own.gate.Report(now, fault)
		if fault.Scope == backend.ScopeBackend && p.everyLaneHeld(now) {
			p.gate.Report(now, fault)
		}
	} else {
		p.gate.Report(now, fault)
	}
	action := p.action(now, caps, f, fault, auth)
	if action == ActionQuarantine {
		correlator.Forget(f.Key)
		p.unconfirmed.forget(f.Lane + "/" + f.Key)
	}
	return Decision{Action: action, Scope: fault.Scope, Hold: p.Held(now, f.Lane)}
}

func normalize(fault backend.Fault) backend.Fault {
	if fault.Class == "" {
		fault.Class = backend.ClassRetryable
	}
	if fault.Scope == "" {
		fault.Scope = backend.ScopeUnknown
	}
	if fault.Reason == "" {
		fault.Reason = backend.ReasonUnknown
	}
	return fault
}

func (p *Policy) action(now time.Time, caps backend.Capabilities, f Failure, fault backend.Fault, auth bool) Action {
	switch {
	case f.Stage == StageStatus:
		return ActionPoll
	case f.Stage == StageSubmit && f.JobID:
		return ActionPoll
	case auth:
		return ActionHold
	case fault.Class == backend.ClassUncertain && f.Stage == StageJob:
		return ActionResendOnce
	case fault.Class == backend.ClassUncertain && !caps.ResubmitSafe:
		if p.cfg.AmbiguousWithoutID == AmbiguousRetain {
			return ActionRetain
		}
		// The destination could not confirm the upload, so it may have
		// landed: it is sent again a bounded number of times, then its
		// segment is quarantined. Any other uncertain submit, such as a
		// timeout during an outage, is sent again with no limit.
		if fault.Reason == backend.ReasonUploadUnconfirmed && p.unconfirmed.add(now, f.Lane+"/"+f.Key) > p.cfg.UnconfirmedResends {
			return ActionQuarantine
		}
		return ActionResubmit
	}
	switch fault.Scope {
	case backend.ScopeBackend:
		return ActionHold
	case backend.ScopeSegment:
		if fault.Class == backend.ClassPermanent || f.Attempts >= p.cfg.SegmentScopeFailures {
			return ActionQuarantine
		}
		return ActionRetry
	default:
		if fault.Class == backend.ClassPermanent && f.Attempts >= p.cfg.SegmentScopeFailures {
			return ActionQuarantine
		}
		return ActionRetry
	}
}

// Succeeded records that the item key reached success in lane at now. It
// clears an auth failure, resets the hold backoff of the backend and of the
// lane, ends a run of quarantines, and counts as another item succeeding for
// correlation: in the lane's own correlator after IsolateLanes.
func (p *Policy) Succeeded(now time.Time, name, key string) {
	p.gate.Succeeded()
	if l := p.lanes[name]; l != nil {
		l.gate.Succeeded()
		l.correlator.Success(now, key)
	} else {
		p.correlator.Success(now, key)
	}
	p.breaker.Succeeded()
	p.unconfirmed.forget(name + "/" + key)
}

// lane is the fault state one destination keeps for itself after
// IsolateLanes: a correlator that sees only its own items and a hold on
// only its own submits.
type lane struct {
	gate       *Gate
	correlator *Correlator
}

// IsolateLanes gives each named destination its own correlation and hold,
// so unknown faults that fail every item in one destination hold only that
// destination while the others keep sending. When every lane is held, the
// whole backend is held, as it would be without isolation. Auth faults and
// faults that name backend scope still hold every lane: the destinations
// share one endpoint and one credential. Call it once, before the first
// failure, and only for a backend with more than one destination; without
// it every lane shares one correlator and one hold.
func (p *Policy) IsolateLanes(names []string) {
	if len(names) < 2 {
		return
	}
	p.lanes = make(map[string]*lane, len(names))
	for _, name := range names {
		p.lanes[name] = &lane{
			gate:       NewGate(p.cfg, p.gate.rand),
			correlator: NewCorrelator(p.cfg.CorrelationWindow, p.cfg.BackendScopeSegments, p.cfg.SegmentScopeFailures),
		}
	}
}

// Held returns the hold on submits to lane at now: the later of the
// backend's hold and the lane's own, or the zero Hold.
func (p *Policy) Held(now time.Time, name string) Hold {
	hold := p.gate.Hold(now)
	if l := p.lanes[name]; l != nil {
		if own := l.gate.Hold(now); own.Until.After(hold.Until) {
			hold = own
		}
	}
	return hold
}

// LaneHold returns the hold lane keeps for itself at now, apart from the
// backend's hold, or the zero Hold. It is always the zero Hold without
// IsolateLanes. A submitter skips a lane under its own hold instead of
// waiting in WaitSubmit, so the other lanes keep sending.
func (p *Policy) LaneHold(now time.Time, name string) Hold {
	if l := p.lanes[name]; l != nil {
		return l.gate.Hold(now)
	}
	return Hold{}
}

// LaneDown reports whether lane is under a hold of its own at now, or one
// ended and no item has succeeded in lane since. It is always false without
// IsolateLanes.
func (p *Policy) LaneDown(now time.Time, name string) bool {
	if l := p.lanes[name]; l != nil {
		return l.gate.Down(now)
	}
	return false
}

// everyLaneHeld reports whether every isolated lane is held at now.
func (p *Policy) everyLaneHeld(now time.Time) bool {
	for _, l := range p.lanes {
		if !l.gate.Hold(now).Active(now) {
			return false
		}
	}
	return len(p.lanes) > 0
}

// ErrLaneHeld is returned by WaitSubmit when the create's lane is under a
// hold of its own. The caller keeps the work for a later round instead of
// waiting, so the other lanes keep sending.
var ErrLaneHeld = errors.New("destination held")

// WaitSubmit blocks until one create to lane may start: the create budget
// allows it and no hold on the backend is in effect. A hold on the backend
// that begins during the budget wait sends the caller back to wait it out
// and spends that budget slot, so creates queued behind a hold resume at
// the budget's pace instead of together. A hold on the lane alone, before
// or during the budget wait, returns ErrLaneHeld; a slot already taken is
// spent.
func (p *Policy) WaitSubmit(ctx context.Context, lane string) error {
	for {
		// A done context gets its error before any create is spent, so a
		// request that is never sent is never counted as one that may have
		// landed.
		if err := ctx.Err(); err != nil {
			return err
		}
		if p.LaneHold(p.gate.now(), lane).Active(p.gate.now()) {
			return ErrLaneHeld
		}
		if err := p.gate.Wait(ctx); err != nil {
			return err
		}
		if err := p.limiter.Wait(ctx); err != nil {
			return err
		}
		now := p.gate.now()
		if p.LaneHold(now, lane).Active(now) {
			return ErrLaneHeld
		}
		if !p.gate.Hold(now).Active(now) {
			return nil
		}
	}
}
