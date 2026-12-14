// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

// A dump of a pod's container stops it: a GPU suspend releases its GPU
// memory, CRIU locks its network and seizes its tasks. The agent settles
// the source when the dump ends, or reports it unusable to the caller,
// which replaces it. An agent that stops mid-dump (a rollout, a crash)
// does neither, and the pod may read Ready while it serves nothing.
//
// So each dump leaves a marker on the node until it ends, a recovery
// record (recovery_records.go) that no data root change can hide; and so does each restore, which changes its
// placeholder from the CRIU restore until the GPU resume. A marker that
// outlives the agent's run names a pod the agent may have left stopped or
// half restored. It is no proof by itself (a capture whose end could not
// be written leaves it too): the next run deletes the pod, for its
// controller to replace, only when the pod reads not Ready, or when this
// agent marked it for disposal; a pod that stays Ready through its
// readiness probe window, or has no probe, is left and reported. A group capture also recovers through its
// record (criu_group_recover.go); the marker covers each member's own part
// and a single pod's capture.

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
)

// captureMarker names the pod a dump in progress stopped, and says
// whether it is still in progress. Recovery deletes the pod only on proof
// that the dump was cut short: State markerCapturing, written in this boot
// (Boot) by an earlier run of the agent (Epoch). Anything else leaves the
// pod: a healthy pod deleted is worse than a stopped one reported.
type captureMarker struct {
	Namespace string `json:"namespace"`
	Pod       string `json:"pod"`
	UID       string `json:"uid"`
	State     string `json:"state,omitempty"`
	Boot      string `json:"boot,omitempty"`
	Epoch     string `json:"epoch,omitempty"`
}

const (
	// markerPending: being created; no dump has started.
	markerPending   = "pending"
	markerCapturing = "capturing"
	// markerDispose: the agent found the pod serves nothing (a restore
	// whose engine takes no requests) and hands it to its disposal; a
	// later run replaces it should this one stop first.
	markerDispose = "dispose"
	// markerDone: the dump ended (the pod settled, or reported to the
	// caller). Written into every copy before they are unlinked, so a
	// copy whose unlink fails says done, never capturing.
	markerDone = "done"
)

// bootID names the node's current boot; a hook for tests.
var bootID = func() string {
	b, err := os.ReadFile("/proc/sys/kernel/random/boot_id")
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

// markerEpoch names this run of the agent: a marker it wrote is in flight,
// never interrupted.
func (a *Agent) markerEpoch() string {
	a.markers.once.Do(func() {
		var b [8]byte
		_, _ = rand.Read(b[:])
		a.markers.epoch = hex.EncodeToString(b[:])
	})
	return a.markers.epoch
}

// validPodUID is the shape of a pod uid, which names the marker's file.
var validPodUID = regexp.MustCompile(`^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)

// captureMarkerDir is where this run writes its markers first.
func (a *Agent) captureMarkerDir() string { return a.recordDirs(captureMarkers)[0] }

// markCapturing records that a dump is about to stop pod m. The returned
// func removes the record, once the dump has ended.
func (a *Agent) markCapturing(m captureMarker) (func(), error) {
	if !validPodUID.MatchString(m.UID) {
		return nil, fmt.Errorf("capture marker: invalid pod uid %q", m.UID)
	}
	m.Boot, m.Epoch = bootID(), a.markerEpoch()
	enc := func(state string) []byte {
		m.State = state
		b, _ := json.Marshal(m)
		return b
	}
	pendingB, capturingB, doneB := enc(markerPending), enc(markerCapturing), enc(markerDone)
	// Every copy, or no dump: a marker an agent rolled back to cannot see
	// would leave the pod stopped.
	paths := a.recordPaths(captureMarkers, m.UID+".json")
	a.markers.mu.Lock()
	defer a.markers.mu.Unlock()
	// end retires the marker: every copy says done first, and the copies
	// go only when every one does. A copy that cannot be rewritten keeps
	// its last content; the done copies stay beside it as evidence, and
	// the next run's recovery removes it first, then them.
	end := func() {
		allDone := true
		for _, p := range paths {
			if writeMarkerFile(p, doneB) != nil {
				allDone = false
			}
		}
		if !allDone {
			return
		}
		for _, p := range paths {
			_ = removeRecordFile(p)
		}
	}
	// Two steps, so that a failure at any write leaves a copy that does
	// not say capturing (a failed write keeps the old content): every
	// copy says pending, then each says capturing.
	for _, state := range [][]byte{pendingB, capturingB} {
		for _, p := range paths {
			if err := writeMarkerFile(p, state); err != nil {
				end()
				return nil, fmt.Errorf("capture marker: %w", err)
			}
		}
	}
	return func() {
		a.markers.mu.Lock()
		defer a.markers.mu.Unlock()
		end()
	}, nil
}

// recoverInterruptedSources deletes the pods an earlier run of the agent
// stopped for a dump (or a restore) it did not finish, retrying until each
// delete goes through. The delete is bound to the pod's uid: a pod since
// replaced under the same name is left alone.
func (a *Agent) recoverInterruptedSources(ctx context.Context, log *logrus.Entry) {
	_ = retryUntil(ctx, recoverRetry.first, recoverRetry.max, recoverRetry.total, func() (bool, error) {
		return a.recoverInterruptedSourcesOnce(ctx, log), nil
	})
}

// recoverInterruptedSourcesOnce is one pass of recoverInterruptedSources;
// it reports whether every marker was handled.
func (a *Agent) recoverInterruptedSourcesOnce(ctx context.Context, log *logrus.Entry) bool {
	// Read every copy of every marker first, then decide per pod.
	copies := map[string][]string{}
	var names []string
	for _, dir := range a.recordDirs(captureMarkers) {
		entries, err := readMarkerDir(dir)
		markersScanned(dir)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			// A copy there may say done: decide nothing until it lists.
			log.WithError(err).WithField("dir", dir).Warn("capture marker: cannot list a record directory; leaving every marker and pod, retrying")
			return false
		}
		for _, e := range entries {
			if isRecordTemp(e.Name()) {
				continue // a marker being written
			}
			if copies[e.Name()] == nil {
				names = append(names, e.Name())
			}
			copies[e.Name()] = append(copies[e.Name()], filepath.Join(dir, e.Name()))
		}
	}
	done := true
	for _, name := range names {
		if !a.recoverMarker(ctx, name, copies[name], log) {
			done = false
		}
	}
	return done
}

// recoverMarker handles one marker, every copy of it, under the marker
// lock: a capture cannot start or end on that pod meanwhile. It deletes
// the pod only when every copy that reads proves an interrupted dump of
// that pod uid; it reports whether the marker is settled.
func (a *Agent) recoverMarker(ctx context.Context, name string, paths []string, log *logrus.Entry) bool {
	a.markers.mu.Lock()
	defer a.markers.mu.Unlock()
	var m captureMarker
	interrupted, dispose := true, false
	var evidenceCopies, capturingCopies []string
	for _, p := range paths {
		var c captureMarker
		b, err := readMarkerFile(p)
		if os.IsNotExist(err) {
			continue // gone since the scan: its capture ended
		}
		if err != nil {
			// It may say done: decide nothing until it reads.
			log.WithError(err).WithField("marker", p).Warn("capture marker: cannot read a copy; leaving the pod and the marker, retrying")
			return false
		}
		if json.Unmarshal(b, &c) != nil || !validPodUID.MatchString(c.UID) || c.UID+".json" != name {
			log.WithField("marker", p).Warn("capture marker: unparseable copy; no proof, so the pod is left")
			interrupted = false
			evidenceCopies = append(evidenceCopies, p)
			continue
		}
		if c.Epoch == a.markerEpoch() {
			return true // a capture of this run, in flight: not ours to judge
		}
		m = c
		if c.State == markerCapturing || c.State == markerDispose {
			capturingCopies = append(capturingCopies, p)
			dispose = dispose || c.State == markerDispose
		} else {
			evidenceCopies = append(evidenceCopies, p) // done, pending or unknown: evidence against capturing
		}
		interrupted = interrupted && (c.State == markerCapturing || c.State == markerDispose) && c.Boot != "" && c.Boot == bootID()
	}
	if len(capturingCopies)+len(evidenceCopies) == 0 {
		return true
	}
	// removeAll removes the copies that say capturing first; the others
	// (done, pending, unparseable) go only once those are gone, so a copy
	// that says capturing never outlives the evidence against it.
	removeAll := func() bool {
		for _, p := range capturingCopies {
			if err := removeRecordFile(p); err != nil && !os.IsNotExist(err) {
				log.WithError(err).WithField("marker", p).Warn("capture marker: cannot remove a copy yet; keeping the other copies, retrying")
				return false
			}
		}
		for _, p := range evidenceCopies {
			_ = removeRecordFile(p)
		}
		return true
	}
	fl := log.WithField("pod", m.Namespace+"/"+m.Pod)
	if !interrupted {
		if m.State != markerDone && m.State != markerPending {
			// No proof (an older agent's marker, or another boot's):
			// leave the pod, and say so.
			fl.Warn("capture marker: cannot prove the capture was interrupted in this boot; leaving the pod (check it serves)")
		}
		return removeAll()
	}
	if a.kubeClient == nil {
		return false
	}
	dctx, cancel := context.WithTimeout(ctx, markerDeleteTimeout)
	defer cancel()
	// A marker cannot prove the dump was cut short: a capture whose end
	// could not be written (a full disk) leaves it saying capturing too.
	// The proof is the pod's: its containers read not ready, or this agent marked it
	// for disposal. A Ready pod is left once its readiness probe had the
	// time to fail; one without a probe gives no proof and is left.
	if !dispose {
		pod, err := a.kubeClient.CoreV1().Pods(m.Namespace).Get(dctx, m.Pod, metav1.GetOptions{})
		switch {
		case apierrors.IsNotFound(err):
			return removeAll()
		case err != nil:
			fl.WithError(err).Warn("capture marker: cannot read the pod yet; retrying")
			return false
		case string(pod.UID) != m.UID:
			return removeAll() // replaced already
		}
		if ready, known := podReadyCondition(pod); !known || ready {
			window, probed := readinessWindow(pod)
			if !probed {
				fl.Warn("capture marker: a capture may have been interrupted, but the pod has no readiness probe to prove it stopped; leaving the pod (check it serves)")
				return removeAll()
			}
			if a.markers.seen == nil {
				a.markers.seen = map[string]time.Time{}
			}
			first, ok := a.markers.seen[name]
			if !ok {
				first = markerNow()
				a.markers.seen[name] = first
			}
			if markerNow().Before(first.Add(window)) {
				return false // its probe has not had the time to fail yet
			}
			fl.Info("capture marker: the pod stayed Ready through its readiness probe window; its capture ended or did not stop it, leaving the pod")
			return removeAll()
		}
	}
	uid := types.UID(m.UID)
	err := a.kubeClient.CoreV1().Pods(m.Namespace).Delete(dctx, m.Pod, metav1.DeleteOptions{Preconditions: &metav1.Preconditions{UID: &uid}})
	switch {
	case err == nil:
		fl.Error("a capture was interrupted by this agent's restart and left the pod not serving; deleted it, for its controller to replace")
	case apierrors.IsNotFound(err) || apierrors.IsConflict(err):
		// Gone, or replaced already: nothing left to recover.
	default:
		fl.WithError(err).Warn("capture marker: cannot delete the pod of an interrupted capture yet; retrying")
		return false
	}
	// Every copy said capturing; one left behind deletes again on the
	// next start, which the uid precondition makes NotFound.
	return removeAll()
}

// removeRecordFile removes a record file; a hook for tests.
var removeRecordFile = os.Remove

// Marker file access; hooks for tests (which may run as root, where
// permissions do not make a read or write fail).
var (
	readMarkerFile  = os.ReadFile
	readMarkerDir   = os.ReadDir
	writeMarkerFile = writeRecordFile
)

// markerNow is the clock of the readiness wait; a hook for tests.
var markerNow = time.Now

// readinessSlack covers the kubelet's report of a failed probe; chosen,
// not measured.
const readinessSlack = 10 * time.Second

// podReadyCondition reads the pod's ContainersReady condition (known:
// present): its containers' own readiness probes, without the readiness
// gates Ready also waits on, which a healthy pod can lack.
func podReadyCondition(p *corev1.Pod) (ready, known bool) {
	for _, c := range p.Status.Conditions {
		if c.Type == corev1.ContainersReady {
			return c.Status == corev1.ConditionTrue, true
		}
	}
	return false, false
}

// readinessWindow is the longest time any of the pod's readiness probes
// takes to fail a stopped container (period x failures + timeout, with
// the kubelet's defaults), plus readinessSlack; probed is false when no
// container has one.
func readinessWindow(p *corev1.Pod) (window time.Duration, probed bool) {
	or := func(v, def int32) time.Duration {
		if v <= 0 {
			v = def
		}
		return time.Duration(v) * time.Second
	}
	for i := range p.Spec.Containers {
		pr := p.Spec.Containers[i].ReadinessProbe
		if pr == nil {
			continue
		}
		probed = true
		failures := pr.FailureThreshold
		if failures <= 0 {
			failures = 3
		}
		window = max(window, or(pr.PeriodSeconds, 10)*time.Duration(failures)+or(pr.TimeoutSeconds, 1))
	}
	return window + readinessSlack, probed
}

// markDisposal turns the marker of this run's restore into pod uid to
// dispose: the placeholder serves nothing, and should this run stop
// before it is disposed of, the next replaces it whether or not it reads
// Ready. Best effort: a copy not rewritten leaves the readiness proof.
func (a *Agent) markDisposal(uid string) {
	if !validPodUID.MatchString(uid) {
		return
	}
	a.markers.mu.Lock()
	defer a.markers.mu.Unlock()
	for _, p := range a.recordPaths(captureMarkers, uid+".json") {
		var c captureMarker
		b, err := readMarkerFile(p)
		if err != nil || json.Unmarshal(b, &c) != nil || c.Epoch != a.markerEpoch() || c.State != markerCapturing {
			continue
		}
		c.State = markerDispose
		if nb, err := json.Marshal(c); err == nil {
			_ = writeMarkerFile(p, nb)
		}
	}
}

// markerDeleteTimeout bounds the delete of an interrupted capture's pod,
// which holds the marker lock: a delete the API server never answers
// gives up and is retried, rather than stalling every capture start. 30s
// is a single API write's ceiling chosen well above normal latency, not
// a measured value.
var markerDeleteTimeout = 30 * time.Second

// markersScanned runs after recovery has read one marker directory; a
// hook for tests.
var markersScanned = func(dir string) {}

// recoverRetry paces the recovery of what an earlier run left: it goes on
// until done, for as long as the agent runs.
var recoverRetry = struct{ first, max, total time.Duration }{time.Second, 30 * time.Second, 24 * time.Hour}

// deleteRetry bounds the retries of a pod delete that failed for a reason
// that may pass (the API server unreachable for a moment).
var deleteRetry = struct{ first, max, total time.Duration }{time.Second, 15 * time.Second, 2 * time.Minute}

// deleteRetryMu guards deleteRetry, which tests change while disposals
// that earlier tests started may still read it.
var deleteRetryMu sync.RWMutex

// deleteRetryBounds is deleteRetry, read under deleteRetryMu.
func deleteRetryBounds() struct{ first, max, total time.Duration } {
	deleteRetryMu.RLock()
	defer deleteRetryMu.RUnlock()
	return deleteRetry
}

// deletePodRetrying deletes pod ns/name, bound to uid when it is known, and
// retries a failure that may pass. A pod gone, or replaced under the same
// name, is done.
func (a *Agent) deletePodRetrying(ctx context.Context, ns, name string, uid types.UID) error {
	opts := metav1.DeleteOptions{}
	if uid != "" {
		opts.Preconditions = &metav1.Preconditions{UID: &uid}
	}
	b := deleteRetryBounds()
	return retryUntil(ctx, b.first, b.max, b.total, func() (bool, error) {
		err := a.kubeClient.CoreV1().Pods(ns).Delete(ctx, name, opts)
		if err == nil || apierrors.IsNotFound(err) || apierrors.IsConflict(err) {
			return true, nil
		}
		return false, err
	})
}

// retryUntil runs step until it is done, waiting first, then twice as long
// each time up to most, for at most total or until ctx ends. It returns
// the last step's error when it never got done.
func retryUntil(ctx context.Context, first, most, total time.Duration, step func() (bool, error)) error {
	deadline := time.Now().Add(total)
	for wait := first; ; wait = min(2*wait, most) {
		done, err := step()
		if done {
			return nil
		}
		if time.Now().Add(wait).After(deadline) {
			return err
		}
		select {
		case <-ctx.Done():
			return err
		case <-time.After(wait):
		}
	}
}
