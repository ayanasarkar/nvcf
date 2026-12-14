// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// Pod holds. A group capture stops the whole instance at one moment
// (criu_group.go), in two steps (instanceHold, group_freeze.go): once its
// GPU ranks are quiesced, their pods are frozen but for the containers
// that save their GPU memory, so a sidecar does not count a suspending
// engine as failed and kill it (a Dynamo gang-health watchdog gives up
// after about 15 s); once the ranks are suspended, at the freeze point,
// the companions' pods are frozen too, so an etcd does not keep counting
// and expire the stopped ranks' leases. A companion frozen any earlier is
// gone for the engines that still run their save.
//
// A hold freezes a pod's containers through their cgroup v2 freezers,
// except the one a GPU rank's agent is saving (it runs until its dump). A
// companion's dumped container is frozen too and thawed just before its
// dump, which stops it again. The hold ends with the member's capture;
// a hold is also written down, so an agent that restarts thaws what it
// froze.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/sirupsen/logrus"
)

// podHoldTimeout ends a hold whose capture never ended it: its driver
// was lost.
const podHoldTimeout = criuGroupCaptureTimeout

// podHoldFreezeWait bounds the wait for a cgroup to report frozen.
const podHoldFreezeWait = 10 * time.Second

// podHold is one pod's hold.
type podHold struct {
	mu     sync.Mutex
	frozen []string // cgroup directories the hold froze
	target string   // the dumped container's directory, while frozen
	// frozenAt is when target was frozen (frozen_clock.go); zero when the
	// hold left it running.
	frozenAt clocks
	record   holdRecord // the hold's record, for an agent that restarts
	timer    *time.Timer
}

type podHolds struct {
	mu sync.Mutex
	m  map[string]*podHold
	// released holds the keys released in the last podHoldTimeout, held or
	// not: a hold that arrives after its release (the driver's request
	// overtaken by the member's own end) must not freeze the pod.
	released map[string]time.Time
}

// holdKey names one member's hold in one capture.
func holdKey(session, ns, pod string) string { return freezeKey(session, ns, pod) }

// cgroupRoot is the host's cgroup v2 hierarchy as the agent sees it.
func cgroupRoot() string {
	if _, err := os.Stat("/host/sys/fs/cgroup/cgroup.controllers"); err == nil {
		return "/host/sys/fs/cgroup"
	}
	return "/sys/fs/cgroup"
}

// processCgroup returns the cgroup v2 path of host pid pid ("/kubepods/...").
func processCgroup(procBase string, pid int) (string, error) {
	b, err := os.ReadFile(filepath.Join(procBase, strconv.Itoa(pid), "cgroup"))
	if err != nil {
		return "", err
	}
	for _, line := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		if rest, ok := strings.CutPrefix(line, "0::"); ok && rest != "" {
			return rest, nil
		}
	}
	return "", fmt.Errorf("no cgroup v2 entry for pid %d", pid)
}

// podHoldDirs returns the cgroups to freeze to hold the pod whose
// container's cgroup is target: every container cgroup of the pod (the
// children of its pod cgroup), target included unless keep.
func podHoldDirs(target string, keep bool) ([]string, error) {
	podDir := filepath.Dir(target)
	entries, err := os.ReadDir(podDir)
	if err != nil {
		return nil, fmt.Errorf("read pod cgroup %s: %w", podDir, err)
	}
	dirs := make([]string, 0, len(entries))
	for _, e := range entries {
		if !e.IsDir() {
			continue
		}
		d := filepath.Join(podDir, e.Name())
		if _, err := os.Stat(filepath.Join(d, "cgroup.freeze")); err != nil {
			continue
		}
		if keep && d == target {
			continue
		}
		dirs = append(dirs, d)
	}
	return dirs, nil
}

// setFrozen freezes or thaws cgroup dir. A freeze waits, bounded, for
// the cgroup to report every task stopped.
func setFrozen(dir string, frozen bool) error {
	v := "0"
	if frozen {
		v = "1"
	}
	if err := os.WriteFile(filepath.Join(dir, "cgroup.freeze"), []byte(v), 0o644); err != nil {
		return err
	}
	if !frozen {
		return nil
	}
	for deadline := time.Now().Add(podHoldFreezeWait); ; {
		b, err := os.ReadFile(filepath.Join(dir, "cgroup.events"))
		if err != nil || strings.Contains(string(b), "frozen 1") {
			return nil
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("cgroup %s not frozen after %s", dir, podHoldFreezeWait)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func (h *podHolds) get(key string) *podHold {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.m[key]
}

// holdPod holds the pod of container (host pid pid): it freezes the pod's
// containers, the container itself too unless keep.
func (a *Agent) holdPod(key string, pid int, keep bool, log *logrus.Entry) error {
	cg, err := processCgroup(hostProcBase(), pid)
	if err != nil {
		return err
	}
	return a.holdCgroups(key, filepath.Join(cgroupRoot(), cg), keep, log)
}

// holdCgroups holds the pod whose container's cgroup is target.
func (a *Agent) holdCgroups(key, target string, keep bool, log *logrus.Entry) error {
	dirs, err := podHoldDirs(target, keep)
	if err != nil {
		return err
	}
	a.holds.mu.Lock()
	if a.holds.m == nil {
		a.holds.m = map[string]*podHold{}
	}
	if a.holds.m[key] != nil {
		a.holds.mu.Unlock()
		return nil // held already
	}
	if _, gone := a.holds.released[key]; gone {
		a.holds.mu.Unlock()
		return errHoldReleased
	}
	h := &podHold{record: a.holdRecordPath(key)}
	a.holds.m[key] = h
	a.holds.mu.Unlock()
	if holdRegistered != nil {
		holdRegistered(key)
	}

	h.mu.Lock()
	defer h.mu.Unlock()
	// A release that came between the registration above and here found
	// nothing frozen yet: freezing now would outlive it.
	if a.holds.get(key) != h {
		return errHoldReleased
	}
	// Unrecorded, a hold would outlive an agent restart: the record is
	// what the next run thaws (recoverPodHolds).
	if err := h.record.write(dirs); err != nil {
		a.holds.mu.Lock()
		if a.holds.m[key] == h {
			delete(a.holds.m, key)
		}
		a.holds.mu.Unlock()
		return fmt.Errorf("pod hold: record the hold: %w", err)
	}
	var errs []error
	for _, d := range dirs {
		if err := setFrozen(d, true); err != nil {
			errs = append(errs, err)
		}
		h.frozen = append(h.frozen, d)
		if d == target {
			h.target = d
			if c, cerr := readClocks(); cerr == nil {
				h.frozenAt = c
			}
		}
	}
	h.timer = time.AfterFunc(podHoldTimeout, func() {
		log.Warn("pod hold: the capture never ended it; thawing the pod")
		a.releaseHold(key, log)
	})
	log.WithFields(logrus.Fields{"containers": len(dirs), "keep": keep}).Info("pod hold: pod frozen for the capture")
	return errors.Join(errs...)
}

// thawHoldTarget thaws the dumped container of a hold just before its
// dump (the dump stops it again).
func (a *Agent) thawHoldTarget(key string, log *logrus.Entry) {
	h := a.holds.get(key)
	if h == nil {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.target == "" {
		return
	}
	if err := setFrozen(h.target, false); err != nil {
		log.WithError(err).Warn("pod hold: cannot thaw the container to dump")
		return
	}
	h.target = ""
}

// heldTargetDir is the cgroup of a hold's dumped container while it is
// frozen (a companion's), "" otherwise. A dump of it from outside seizes
// its tasks straight from the frozen cgroup (criu --freeze-cgroup), so the
// container never runs between the freeze point and its dump.
func (a *Agent) heldTargetDir(key string) string {
	h := a.holds.get(key)
	if h == nil {
		return ""
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.target
}

// heldTargetSince is when the hold froze its dumped container, if it did.
func (a *Agent) heldTargetSince(key string) (clocks, bool) {
	h := a.holds.get(key)
	if h == nil {
		return clocks{}, false
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.frozenAt, h.frozenAt != (clocks{})
}

// holdRegistered, when set (tests), runs between a hold's registration
// and its freeze, where a release can come in.
var holdRegistered func(key string)

// errHoldReleased refuses a hold whose capture already released it.
var errHoldReleased = errors.New("pod hold: the capture already released this hold")

// releaseHold thaws every container a hold froze. A key without a hold is
// remembered as released, so a hold arriving after it does not freeze.
func (a *Agent) releaseHold(key string, log *logrus.Entry) {
	now := time.Now()
	a.holds.mu.Lock()
	h := a.holds.m[key]
	delete(a.holds.m, key)
	if a.holds.released == nil {
		a.holds.released = map[string]time.Time{}
	}
	for k, at := range a.holds.released {
		if now.Sub(at) > podHoldTimeout {
			delete(a.holds.released, k)
		}
	}
	a.holds.released[key] = now
	a.holds.mu.Unlock()
	if h == nil {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.timer != nil {
		h.timer.Stop()
	}
	if left := thawAll(h.frozen, log); len(left) > 0 {
		// Kept recorded until thawed: retried here, and by the next run.
		_ = h.record.update(left)
		go retryThaw(h.record, left, log)
		return
	}
	h.record.remove()
	log.WithField("containers", len(h.frozen)).Info("pod hold: pod thawed")
}

// thawAll thaws dirs and returns those it could not thaw (a cgroup gone
// with its container is thawed).
func thawAll(dirs []string, log *logrus.Entry) []string {
	var left []string
	for _, d := range dirs {
		if err := setFrozen(d, false); err != nil && !os.IsNotExist(err) {
			log.WithError(err).WithField("cgroup", d).Warn("pod hold: cannot thaw a container")
			left = append(left, d)
		}
	}
	return left
}

// thawRetry bounds the retries of a thaw that failed; past it the record
// stays for the next run of the agent.
var thawRetry = struct{ first, max, total time.Duration }{time.Second, 30 * time.Second, podHoldTimeout}

// retryThaw thaws dirs until it can, then removes their record.
func retryThaw(record holdRecord, dirs []string, log *logrus.Entry) {
	wait := thawRetry.first
	for deadline := time.Now().Add(thawRetry.total); time.Now().Before(deadline); wait = min(2*wait, thawRetry.max) {
		time.Sleep(wait)
		if dirs = thawAll(dirs, log); len(dirs) == 0 {
			record.remove()
			log.Info("pod hold: pod thawed on a retry")
			return
		}
		_ = record.update(dirs)
	}
	log.WithField("cgroups", dirs).Error("pod hold: cannot thaw the pod; the next run of the agent tries again")
}

// holdRecordDir is where this run records its holds.
func (a *Agent) holdRecordDir() string { return a.recordDirs(podHoldRecords)[0] }

// holdRecordDirsToRecover lists every directory a hold may be recorded in
// (recordDirs). A data root move must not hide a frozen pod.
func (a *Agent) holdRecordDirsToRecover() []string { return a.recordDirs(podHoldRecords) }

// holdRecordPath is the record of hold key: in holdRecordDir, and also in
// every other directory an agent may recover from: under the checkpoint
// directory, and under each earlier one. An agent rolled back to (older
// image, older checkpoint directory) reads only <its CheckpointDir>/.pod-holds.
func (a *Agent) holdRecordPath(key string) holdRecord {
	return a.holdRecordFor(strings.NewReplacer("/", "_").Replace(key) + ".json")
}

func (a *Agent) holdRecordFor(name string) holdRecord {
	return holdRecord(a.recordPaths(podHoldRecords, name))
}

// holdRecord is a hold's record files: the primary, then the copies for
// other agents. All must be written: a hold without its copy would be
// invisible to an agent rolled back to, and stay frozen.
type holdRecord []string

// write records a new hold: every copy, or none.
func (r holdRecord) write(dirs []string) error {
	for _, p := range r {
		if err := writeHoldRecord(p, dirs); err != nil {
			r.remove()
			return err
		}
	}
	return nil
}

// update rewrites the record of a hold still (partly) frozen. It never
// deletes a copy: one it cannot rewrite keeps naming what it named, which
// still thaws the pod. It fails only when the primary cannot be written.
func (r holdRecord) update(dirs []string) error {
	var first error
	for i, p := range r {
		if err := writeHoldRecord(p, dirs); err != nil && i == 0 {
			first = err
		}
	}
	return first
}

func (r holdRecord) remove() {
	for _, p := range r {
		_ = os.Remove(p)
	}
}

func writeHoldRecord(path string, dirs []string) error {
	b, err := json.Marshal(dirs)
	if err != nil {
		return err
	}
	return writeRecordFile(path, b)
}

// recoverPodHolds thaws the pods an earlier run of the agent held: their
// captures ended with it. It reads every directory a hold may have been
// recorded in; a hold it cannot thaw yet is kept in this run's directory,
// which it can write, for the retries and the next run.
func (a *Agent) recoverPodHolds(log *logrus.Entry) {
	primary := a.holdRecordDir()
	handled := map[string]bool{}
	for _, dir := range a.holdRecordDirsToRecover() {
		entries, err := os.ReadDir(dir)
		if err != nil {
			if !os.IsNotExist(err) {
				log.WithError(err).WithField("dir", dir).Error("pod hold: cannot read the hold records of an earlier run")
			}
			continue
		}
		for _, e := range entries {
			p := filepath.Join(dir, e.Name())
			if isRecordTemp(e.Name()) {
				continue // a record being written
			}
			if handled[e.Name()] && filepath.Clean(dir) != filepath.Clean(primary) {
				continue // the copy of a record handled above
			}
			var dirs []string
			if b, err := os.ReadFile(p); err == nil && json.Unmarshal(b, &dirs) == nil {
				if filepath.Clean(dir) == filepath.Clean(primary) {
					// Only a record that reads: else its copy is read below.
					handled[e.Name()] = true
				}
				rec := a.holdRecordFor(e.Name())
				if left := thawAll(dirs, log); len(left) > 0 {
					if filepath.Clean(dir) != filepath.Clean(primary) {
						var have []string
						if b, err := os.ReadFile(rec[0]); err == nil && json.Unmarshal(b, &have) == nil {
							left = append(have, left...)
						}
						if err := rec.update(left); err != nil {
							log.WithError(err).WithField("hold", p).Error("pod hold: cannot move an unthawed hold record")
							rec = holdRecord{p}
						} else if !slices.Contains(rec, p) {
							_ = os.Remove(p)
						}
					} else {
						_ = rec.update(left)
					}
					go retryThaw(rec, left, log)
					continue
				}
				log.WithFields(logrus.Fields{"hold": e.Name(), "dir": dir}).Warn("pod hold: thawed a pod held by an earlier run of the agent")
				if filepath.Clean(dir) == filepath.Clean(primary) {
					rec.remove()
					continue
				}
			}
			_ = os.Remove(p) // unreadable, or thawed: its copy, if any, is read next
		}
	}
}

// holdMember holds a member pod of capture session (the freeze handler's
// hold phase): it finds the member's container and freezes its pod.
func (a *Agent) holdMember(ctx context.Context, session, ns, pod, container string, keep bool) error {
	info, err := a.runtime.FindContainerByPod(ctx, ns, pod, container)
	if err != nil {
		return fmt.Errorf("find container %s of %s/%s: %w", container, ns, pod, err)
	}
	log := a.log.WithFields(logrus.Fields{"pod": ns + "/" + pod, "session": session})
	return a.holdPod(holdKey(session, ns, pod), int(info.PID), keep, log)
}

// thawAfterDump thaws the cgroup a pid-namespace dump froze, and removes
// its hold record. A dump that ends the container's processes (a capture
// that stops the instance) leaves no cgroup to thaw: that is the end of
// the hold, not a failure. A thaw that fails otherwise is retried.
func thawAfterDump(cg string, record holdRecord, log *logrus.Entry) {
	err := setFrozen(cg, false)
	switch {
	case err == nil:
	case os.IsNotExist(err):
		log.WithField("cgroup", cg).Debug("criu-v2: the dumped container has ended; nothing to thaw")
	default:
		log.WithError(err).WithField("cgroup", cg).Warn("criu-v2: cannot thaw the dumped container; retrying")
		go retryThaw(record, []string{cg}, log)
		return
	}
	record.remove()
}
