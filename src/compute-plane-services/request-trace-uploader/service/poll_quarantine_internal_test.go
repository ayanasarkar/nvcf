// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package service

import (
	"context"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/backend/backendtest"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/config"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/journal"
	"github.com/dsx-ai-factory/nvcf/src/compute-plane-services/request-trace-uploader/uploadertest"
)

type pollQuarantineGate struct {
	*backendtest.Fake
	mu      sync.Mutex
	calls   int
	gateAt  int
	arrived chan struct{}
	release chan struct{}
}

func (g *pollQuarantineGate) Submit(ctx context.Context, r backend.SubmitRequest) (string, error) {
	g.mu.Lock()
	g.calls++
	n := g.calls
	g.mu.Unlock()
	if n == g.gateAt {
		close(g.arrived)
		select {
		case <-g.release:
		case <-ctx.Done():
			return "", ctx.Err()
		}
	}
	return g.Fake.Submit(ctx, r)
}

// Default lane concurrency (1): a poll round that quarantines a failed job
// should not wait for an unrelated upload still in flight.
func TestPollQuarantineDoesNotWaitForInFlightUpload(t *testing.T) {
	spool := uploadertest.NewSpool(t, config.DefaultSegmentPrefix)
	for i := range 4 {
		spool.Roll(uploadertest.NewSegment().Member(uploadertest.RequestEnd(fmt.Sprint(i), uint64(i+1))).Bytes())
	}
	fake := backendtest.NewFake()
	fake.Script(
		backendtest.SubmitStep{Statuses: []backendtest.StatusStep{{Status: backend.StatusFailed, Err: &backend.Fault{Class: backend.ClassPermanent, Scope: backend.ScopeSegment}}}},
		backendtest.SubmitStep{},
	)
	g := &pollQuarantineGate{Fake: fake, gateAt: 3, arrived: make(chan struct{}), release: make(chan struct{})}
	u := newInternalUploader(t, spool, g)
	t.Logf("lane concurrency setting = %d", u.cfg.LaneConcurrency)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := u.start(ctx); err != nil {
		t.Fatal(err)
	}
	if err := u.intake(ctx, true); err != nil {
		t.Fatal(err)
	}
	round := make(chan error, 1)
	go func() { round <- u.locked(&u.submitMu, func() error { return u.submitPrepared(ctx) }) }()
	select {
	case <-g.arrived:
	case <-time.After(5 * time.Second):
		t.Fatal("third upload never started")
	}
	polled := make(chan error, 1)
	start := time.Now()
	go func() { polled <- u.Poll(ctx) }()
	blocked := false
	var pollErr error
	select {
	case pollErr = <-polled:
	case <-time.After(5 * time.Second):
		blocked = true
	}
	confirmed, quarantined := 0, 0
	for _, b := range u.store.Batches() {
		if b.State == journal.StateConfirmed {
			confirmed++
		}
	}
	for _, s := range u.store.Segments() {
		if s.State == journal.StateQuarantined {
			quarantined++
		}
	}
	t.Logf("poll blocked=%v after %v; confirmed batches=%d quarantined segments=%d (before the in-flight upload finished)", blocked, time.Since(start).Round(time.Millisecond), confirmed, quarantined)
	close(g.release)
	if blocked {
		pollErr = <-polled
	}
	if err := <-round; err != nil {
		t.Errorf("round: %v", err)
	}
	if pollErr != nil {
		t.Errorf("poll: %v", pollErr)
	}
	if confirmed != 1 || quarantined != 1 {
		t.Errorf("confirmed=%d quarantined=%d, want one each", confirmed, quarantined)
	}
	if blocked {
		t.Fatalf("Poll waited for an unrelated in-flight upload; the successful job was not confirmed meanwhile (confirmed=%d)", confirmed)
	}
}
