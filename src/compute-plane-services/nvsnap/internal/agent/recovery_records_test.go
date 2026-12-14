// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"context"
	"encoding/json"
	"go/ast"
	"go/parser"
	"go/token"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/kubernetes"
	"k8s.io/client-go/kubernetes/fake"
	"k8s.io/client-go/rest"
)

// notRecoveryRecords are the fixed directories the agent keeps under its
// checkpoint directory that startup recovery does not read, and why a data
// root change cannot leave a pod frozen or stopped through them. Anything
// else fixed under the checkpoint directory fails
// TestRecoveryRecordsOutliveARootChange: a record recovery reads belongs
// in recoveryRecords.
var notRecoveryRecords = map[string]string{
	".group-freeze":    "the post-dump barrier of a dump running in this agent run; criu and its hook end with the run",
	".restore-work":    "criu's work directory of a restore running in this agent run",
	".rails-jobs":      "rails fetch job files; startup deletes them with the rails pods of the earlier run",
	".catalog-pending": "retries of catalog deletes for checkpoints in this directory; a root change orphans both together (restores start cold once)",
	".diagnostics":     "logs of restored process stacks, read by people only",
	".disk-wanted":     "the free space a capture on this directory's filesystem needs; meaningless for another filesystem",
	".cachedir-ready":  "readiness of cachedir captures stored in this directory, data that moves with it",
	"gpushare-pods":    "per-pod gpushare stores in this directory; the gpushare-store preflight refuses a pod whose store is elsewhere",
}

// rootChangeTests drive each kind of recovery record across a checkpoint
// root change, forward and back. A kind without one fails.
var rootChangeTests = map[recordKind]func(*testing.T){
	podHoldRecords: TestRollbackToTheOldRootThawsEveryHold,
	captureMarkers: TestRecoverInterruptedSourcesAfterTheRootChanged,
	restoreRecords: TestRestoreRecordsAfterTheRootChanged,
}

func TestRecoveryRecordsOutliveARootChange(t *testing.T) {
	// 1. Every fixed directory under the checkpoint directory is a known
	// kind: a recovery record, or listed as not one.
	known := map[string]bool{}
	for _, k := range recoveryRecords {
		known[k.legacy] = true
	}
	consts := map[string]string{"webhook.FallbackReadySubdir": ".cachedir-ready"}
	fset := token.NewFileSet()
	var files []*ast.File
	srcs, _ := filepath.Glob("*.go")
	for _, f := range srcs {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		af, err := parser.ParseFile(fset, f, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, af)
		for _, d := range af.Decls {
			if g, ok := d.(*ast.GenDecl); ok && g.Tok == token.CONST {
				for _, sp := range g.Specs {
					vs := sp.(*ast.ValueSpec)
					for i, n := range vs.Names {
						if i < len(vs.Values) {
							if bl, ok := vs.Values[i].(*ast.BasicLit); ok && bl.Kind == token.STRING {
								consts[n.Name], _ = strconv.Unquote(bl.Value)
							}
						}
					}
				}
			}
		}
	}
	var unknown []string
	for _, af := range files {
		ast.Inspect(af, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok || len(call.Args) < 2 {
				return true
			}
			if fn, ok := call.Fun.(*ast.SelectorExpr); !ok || fn.Sel.Name != "Join" {
				return true
			}
			if sel, ok := call.Args[0].(*ast.SelectorExpr); !ok || sel.Sel.Name != "CheckpointDir" {
				return true
			}
			var name string
			switch e := call.Args[1].(type) {
			case *ast.BasicLit:
				name, _ = strconv.Unquote(e.Value)
			case *ast.Ident:
				name = consts[e.Name]
			case *ast.SelectorExpr:
				if x, ok := e.X.(*ast.Ident); ok {
					name = consts[x.Name+"."+e.Sel.Name]
				}
			}
			if name == "" {
				return true // a checkpoint id, or a recordKind's directory
			}
			if !known[name] && notRecoveryRecords[name] == "" {
				unknown = append(unknown, fset.Position(call.Pos()).String()+" "+name)
			}
			return true
		})
	}
	sort.Strings(unknown)
	for _, u := range unknown {
		t.Errorf("%s: a fixed directory under the checkpoint directory that is neither a recovery record (recoveryRecords) nor listed in notRecoveryRecords", u)
	}

	// 2. Every recovery record is written outside the data root and under
	// each checkpoint directory an agent may run with, and read from all.
	state, r1, r2 := t.TempDir(), t.TempDir(), t.TempDir()
	cur := &Agent{config: Config{CheckpointDir: r2, RecordDir: state, PreviousCheckpointDirs: []string{r1}}}
	for _, k := range recoveryRecords {
		got := cur.recordPaths(k, "x")
		want := []string{filepath.Join(state, k.name, "x"), filepath.Join(r2, k.legacy, "x"), filepath.Join(r1, k.legacy, "x")}
		if strings.Join(got, "|") != strings.Join(want, "|") {
			t.Errorf("%s: records at %v, want %v", k.name, got, want)
		}
		for _, other := range []Config{{CheckpointDir: r1}, {CheckpointDir: t.TempDir(), RecordDir: state}} {
			reads := (&Agent{config: other}).recordDirs(k)
			found := false
			for _, d := range reads {
				for _, w := range want {
					found = found || filepath.Join(d, "x") == w
				}
			}
			if !found {
				t.Errorf("%s: an agent with %+v reads none of the record's copies", k.name, other)
			}
		}
		if _, ok := rootChangeTests[k]; !ok {
			t.Errorf("%s: no root change test in rootChangeTests", k.name)
		}
	}
	if len(rootChangeTests) != len(recoveryRecords) {
		t.Errorf("rootChangeTests lists %d kinds, recoveryRecords %d", len(rootChangeTests), len(recoveryRecords))
	}
	for k, test := range rootChangeTests {
		t.Run(k.name, test)
	}
}

// Recovery runs while new captures and restores do: a record being
// written (its temp file, before the rename) is not taken for an
// unreadable record and removed.
func TestRecoveryLeavesRecordsBeingWritten(t *testing.T) {
	a := &Agent{config: Config{CheckpointDir: t.TempDir(), RecordDir: t.TempDir()}}
	var temps []string
	for _, k := range recoveryRecords {
		d := a.recordDirs(k)[0]
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
		f, err := os.CreateTemp(d, ".rec-*")
		if err != nil {
			t.Fatal(err)
		}
		_ = f.Close()
		temps = append(temps, f.Name())
	}
	log := logrus.NewEntry(logrus.New())
	a.recoverPodHolds(log)
	a.kubeClient = fake.NewClientset()
	a.recoverInterruptedSourcesOnce(t.Context(), log)
	(&criuAutoRestorer{a: a}).sweepRestoreRecords(map[types.UID]bool{})
	for _, p := range temps {
		if _, err := os.Stat(p); err != nil {
			t.Errorf("a record being written was removed: %s", p)
		}
	}
}

// Twelfth pass: recovery deletes a pod only on proof of an interrupted
// capture of that pod. A capture that starts while recovery runs (its
// marker written into a mirror recovery has not read yet) is in flight,
// not interrupted: its pod survives.
func TestRecoverySparesACaptureStartedDuringIt(t *testing.T) {
	state, r1, r2 := t.TempDir(), t.TempDir(), t.TempDir()
	a := &Agent{config: Config{CheckpointDir: r2, RecordDir: state, PreviousCheckpointDirs: []string{r1}}}
	live := captureMarker{Namespace: "ns", Pod: "live", UID: markerUID}
	cs := fake.NewClientset(&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "ns", Name: "live", UID: types.UID(markerUID)}})
	a.kubeClient = cs
	first := a.recordDirs(captureMarkers)[0]
	prev := markersScanned
	t.Cleanup(func() { markersScanned = prev })
	markersScanned = func(dir string) {
		if dir == first {
			if _, err := a.markCapturing(live); err != nil { // a capture starts now
				t.Error(err)
			}
		}
	}
	a.recoverInterruptedSourcesOnce(t.Context(), logrus.NewEntry(logrus.New()))
	if _, err := cs.CoreV1().Pods("ns").Get(t.Context(), "live", metav1.GetOptions{}); err != nil {
		t.Errorf("recovery deleted the pod of a capture in flight: %v", err)
	}
}

// Twelfth pass: a leave-running capture ends well, but one copy of its
// marker cannot be unlinked. After write access returns and the agent
// restarts, the healthy pod survives: the marker says the capture is done.
func TestRecoverySparesAPodWhoseMarkerUnlinkFailed(t *testing.T) {
	state, r1, r2 := t.TempDir(), t.TempDir(), t.TempDir()
	cfg := Config{CheckpointDir: r2, RecordDir: state, PreviousCheckpointDirs: []string{r1}}
	a := &Agent{config: cfg}
	healthy := captureMarker{Namespace: "ns", Pod: "healthy", UID: markerUID}
	done, err := a.markCapturing(healthy)
	if err != nil {
		t.Fatal(err)
	}
	stuck := a.recordPaths(captureMarkers, markerUID+".json")[1]
	prev := removeRecordFile
	t.Cleanup(func() { removeRecordFile = prev })
	removeRecordFile = func(p string) error {
		if p == stuck {
			return os.ErrPermission // this copy's unlink fails
		}
		return prev(p)
	}
	done() // the capture succeeded; the pod keeps running
	removeRecordFile = prev
	if _, err := os.Stat(stuck); err != nil {
		t.Fatalf("the failed unlink left no copy, so the test proves nothing: %v", err)
	}
	cs := fake.NewClientset(&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "ns", Name: "healthy", UID: types.UID(markerUID)}})
	restarted := &Agent{config: cfg, kubeClient: cs}
	restarted.recoverInterruptedSourcesOnce(t.Context(), logrus.NewEntry(logrus.New()))
	if _, err := cs.CoreV1().Pods("ns").Get(t.Context(), "healthy", metav1.GetOptions{}); err != nil {
		t.Errorf("recovery deleted a healthy pod whose capture had ended: %v", err)
	}
}

// No proof, no delete: a marker from another boot (the node restarted;
// its pods restarted with it), or one without a state (an older agent's,
// which cannot tell an unlink that failed after a good capture), leaves
// the pod and goes.
func TestRecoveryLeavesThePodWithoutProof(t *testing.T) {
	for name, m := range map[string]captureMarker{
		"another boot":     {Namespace: "ns", Pod: "p", UID: markerUID, State: markerCapturing, Boot: "an-earlier-boot", Epoch: "old"},
		"an older agent's": {Namespace: "ns", Pod: "p", UID: markerUID},
	} {
		t.Run(name, func(t *testing.T) {
			a := &Agent{config: Config{CheckpointDir: t.TempDir(), RecordDir: t.TempDir()}}
			b, _ := json.Marshal(m)
			for _, p := range a.recordPaths(captureMarkers, markerUID+".json") {
				if err := writeRecordFile(p, b); err != nil {
					t.Fatal(err)
				}
			}
			cs := fake.NewClientset(&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "ns", Name: "p", UID: types.UID(markerUID)}})
			a.kubeClient = cs
			if !a.recoverInterruptedSourcesOnce(t.Context(), logrus.NewEntry(logrus.New())) {
				t.Error("recovery did not settle the marker")
			}
			if _, err := cs.CoreV1().Pods("ns").Get(t.Context(), "p", metav1.GetOptions{}); err != nil {
				t.Errorf("deleted without proof: %v", err)
			}
			for _, p := range a.recordPaths(captureMarkers, markerUID+".json") {
				if _, err := os.Stat(p); err == nil {
					t.Errorf("marker left: %s", p)
				}
			}
		})
	}
}

// A copy's directory turns read-only while a good capture ends: its done
// write and its unlink both fail. The done copies elsewhere must stay as
// evidence until that copy is gone, through restarts in the same boot,
// with the directory still read-only and after access returns.
func TestRecoveryKeepsDoneEvidenceWhileACopySaysCapturing(t *testing.T) {
	state, r1, r2 := t.TempDir(), t.TempDir(), t.TempDir()
	cfg := Config{CheckpointDir: r2, RecordDir: state, PreviousCheckpointDirs: []string{r1}}
	a := &Agent{config: cfg}
	done, err := a.markCapturing(captureMarker{Namespace: "ns", Pod: "healthy", UID: markerUID})
	if err != nil {
		t.Fatal(err)
	}
	stuck := a.recordPaths(captureMarkers, markerUID+".json")[2]
	readOnly := true // the copy's directory, until access returns
	prevW, prevR := writeMarkerFile, removeRecordFile
	t.Cleanup(func() { writeMarkerFile, removeRecordFile = prevW, prevR })
	writeMarkerFile = func(p string, b []byte) error {
		if readOnly && p == stuck {
			return os.ErrPermission
		}
		return prevW(p, b)
	}
	removeRecordFile = func(p string) error {
		if readOnly && p == stuck {
			return os.ErrPermission
		}
		return prevR(p)
	}
	done() // the capture succeeded; the pod keeps running
	cs := fake.NewClientset(&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "ns", Name: "healthy", UID: types.UID(markerUID)}})
	log := logrus.NewEntry(logrus.New())
	(&Agent{config: cfg, kubeClient: cs}).recoverInterruptedSourcesOnce(t.Context(), log) // still read-only
	if _, err := os.Stat(stuck); err != nil {
		t.Fatalf("the stuck copy is gone, so the test proves nothing: %v", err)
	}
	readOnly = false
	(&Agent{config: cfg, kubeClient: cs}).recoverInterruptedSourcesOnce(t.Context(), log) // access back
	if _, err := cs.CoreV1().Pods("ns").Get(t.Context(), "healthy", metav1.GetOptions{}); err != nil {
		t.Errorf("recovery deleted a healthy pod whose capture had ended: %v", err)
	}
}

// A done copy that cannot be read, or a record directory that cannot be
// listed, is unresolved: recovery leaves the pod and every copy, and
// retries; it does not judge from the capturing copy alone.
func TestRecoveryDefersWhenAMarkerCopyCannotBeRead(t *testing.T) {
	for name, hide := range map[string]func(t *testing.T, doneCopy string){
		"unreadable copy": func(t *testing.T, doneCopy string) {
			prev := readMarkerFile
			t.Cleanup(func() { readMarkerFile = prev })
			readMarkerFile = func(p string) ([]byte, error) {
				if p == doneCopy {
					return nil, os.ErrPermission
				}
				return prev(p)
			}
		},
		"unlistable directory": func(t *testing.T, doneCopy string) {
			prev := readMarkerDir
			t.Cleanup(func() { readMarkerDir = prev })
			readMarkerDir = func(d string) ([]os.DirEntry, error) {
				if d == filepath.Dir(doneCopy) {
					return nil, os.ErrPermission
				}
				return prev(d)
			}
		},
	} {
		t.Run(name, func(t *testing.T) {
			a := &Agent{config: Config{CheckpointDir: t.TempDir(), RecordDir: t.TempDir()}}
			m := captureMarker{Namespace: "ns", Pod: "p", UID: markerUID, State: markerCapturing, Boot: bootID(), Epoch: "an-earlier-run"}
			paths := a.recordPaths(captureMarkers, markerUID+".json")
			for i, p := range paths {
				m.State = markerCapturing
				if i == 1 {
					m.State = markerDone // the agent stopped between the done writes
				}
				b, _ := json.Marshal(m)
				if err := writeRecordFile(p, b); err != nil {
					t.Fatal(err)
				}
			}
			hide(t, paths[1])
			cs := fake.NewClientset(&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "ns", Name: "p", UID: types.UID(markerUID)}})
			a.kubeClient = cs
			if a.recoverInterruptedSourcesOnce(t.Context(), logrus.NewEntry(logrus.New())) {
				t.Error("recovery settled a marker it could not read")
			}
			if _, err := cs.CoreV1().Pods("ns").Get(t.Context(), "p", metav1.GetOptions{}); err != nil {
				t.Errorf("deleted on a capturing copy while the done copy was unreadable: %v", err)
			}
			if _, err := os.Stat(paths[0]); err != nil {
				t.Errorf("the capturing copy was dropped: %v", err)
			}
		})
	}
}

// A pod delete the API server never answers gives up after its deadline:
// recovery retries later, and captures can start meanwhile.
func TestRecoveryDeleteHasADeadline(t *testing.T) {
	stop := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select { // never answers, until the test ends
		case <-r.Context().Done():
		case <-stop:
		}
	}))
	t.Cleanup(srv.Close)
	t.Cleanup(func() { close(stop) }) // runs first
	cs, err := kubernetes.NewForConfig(&rest.Config{Host: srv.URL})
	if err != nil {
		t.Fatal(err)
	}
	prev := markerDeleteTimeout
	t.Cleanup(func() { markerDeleteTimeout = prev })
	markerDeleteTimeout = 200 * time.Millisecond
	a := &Agent{config: Config{CheckpointDir: t.TempDir(), RecordDir: t.TempDir()}, kubeClient: cs}
	b, _ := json.Marshal(captureMarker{Namespace: "ns", Pod: "p", UID: markerUID, State: markerCapturing, Boot: bootID(), Epoch: "an-earlier-run"})
	for _, p := range a.recordPaths(captureMarkers, markerUID+".json") {
		if err := writeRecordFile(p, b); err != nil {
			t.Fatal(err)
		}
	}
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	res := make(chan bool, 1)
	go func() { res <- a.recoverInterruptedSourcesOnce(ctx, logrus.NewEntry(logrus.New())) }()
	select {
	case ok := <-res:
		if ok {
			t.Error("a delete that timed out counted as settled")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("recovery still waits on a delete the API server never answers")
	}
}

// A marker that cannot be created on every copy means no dump. If a copy
// was written and then its directory turned read-only (its rewrite and
// its unlink fail), what is left must not prove an interrupted dump: the
// healthy pod survives a restart in the same boot.
func TestRecoverySparesAPodWhoseMarkerCreationFailed(t *testing.T) {
	for name, failsAt := range map[string]int{
		"a copy's first write fails":  1, // copy 1 never written
		"a copy's second write fails": 2, // copy 1 written once, then read-only
	} {
		t.Run(name, func(t *testing.T) {
			state, r1, r2 := t.TempDir(), t.TempDir(), t.TempDir()
			cfg := Config{CheckpointDir: r2, RecordDir: state, PreviousCheckpointDirs: []string{r1}}
			a := &Agent{config: cfg}
			paths := a.recordPaths(captureMarkers, markerUID+".json")
			writes := map[string]int{}
			prevW, prevR := writeMarkerFile, removeRecordFile
			t.Cleanup(func() { writeMarkerFile, removeRecordFile = prevW, prevR })
			writeMarkerFile = func(p string, b []byte) error {
				writes[p]++
				switch {
				case p == paths[1] && writes[p] >= failsAt:
					return os.ErrPermission
				case p == paths[0] && writes[p] > 1: // read-only after its first write
					return os.ErrPermission
				}
				return prevW(p, b)
			}
			removeRecordFile = func(p string) error {
				if p == paths[0] {
					return os.ErrPermission
				}
				return prevR(p)
			}
			if _, err := a.markCapturing(captureMarker{Namespace: "ns", Pod: "healthy", UID: markerUID}); err == nil {
				t.Fatal("marker creation succeeded; the test proves nothing")
			}
			if _, err := os.Stat(paths[0]); err != nil {
				t.Fatalf("no residue left, so the test proves nothing: %v", err)
			}
			writeMarkerFile, removeRecordFile = prevW, prevR // access returns
			cs := fake.NewClientset(&corev1.Pod{ObjectMeta: metav1.ObjectMeta{Namespace: "ns", Name: "healthy", UID: types.UID(markerUID)}})
			(&Agent{config: cfg, kubeClient: cs}).recoverInterruptedSourcesOnce(t.Context(), logrus.NewEntry(logrus.New()))
			if _, err := cs.CoreV1().Pods("ns").Get(t.Context(), "healthy", metav1.GetOptions{}); err != nil {
				t.Errorf("recovery deleted a healthy pod whose dump never started: %v", err)
			}
		})
	}
}

// servingPod is a healthy source: Ready, with a readiness probe that
// would have failed had the dump left it stopped.
func servingPod(name string) *corev1.Pod {
	return &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{Namespace: "ns", Name: name, UID: types.UID(markerUID)},
		Spec: corev1.PodSpec{Containers: []corev1.Container{{Name: "engine", ReadinessProbe: &corev1.Probe{
			ProbeHandler:  corev1.ProbeHandler{HTTPGet: &corev1.HTTPGetAction{Path: "/health"}},
			PeriodSeconds: 10, FailureThreshold: 3, TimeoutSeconds: 1,
		}}}},
		Status: corev1.PodStatus{Conditions: []corev1.PodCondition{{Type: corev1.ContainersReady, Status: corev1.ConditionTrue}, {Type: corev1.PodReady, Status: corev1.ConditionTrue}}},
	}
}

// restartAfterTheProbeWindow runs recovery as the next run of the agent:
// once, then again after the pod's readiness probe would have failed.
func restartAfterTheProbeWindow(t *testing.T, cfg Config, cs *fake.Clientset) {
	t.Helper()
	clock := time.Now()
	prev := markerNow
	t.Cleanup(func() { markerNow = prev })
	markerNow = func() time.Time { return clock }
	a := &Agent{config: cfg, kubeClient: cs}
	log := logrus.NewEntry(logrus.New())
	a.recoverInterruptedSourcesOnce(t.Context(), log)
	clock = clock.Add(time.Hour)
	if !a.recoverInterruptedSourcesOnce(t.Context(), log) {
		t.Error("recovery did not settle the marker after the probe window")
	}
}

// 13th pass: a good capture whose every completion write fails (ENOSPC)
// leaves every copy saying capturing. That is no proof the dump was cut
// short: the serving source survives the restart.
func TestRecoverySparesAServingPodWhenEveryCompletionWriteFails(t *testing.T) {
	state, r1, r2 := t.TempDir(), t.TempDir(), t.TempDir()
	cfg := Config{CheckpointDir: r2, RecordDir: state, PreviousCheckpointDirs: []string{r1}}
	a := &Agent{config: cfg}
	done, err := a.markCapturing(captureMarker{Namespace: "ns", Pod: "healthy", UID: markerUID})
	if err != nil {
		t.Fatal(err)
	}
	prevW := writeMarkerFile
	t.Cleanup(func() { writeMarkerFile = prevW })
	writeMarkerFile = func(string, []byte) error { return syscall.ENOSPC }
	done() // the capture succeeded; the pod keeps running
	writeMarkerFile = prevW
	for _, p := range a.recordPaths(captureMarkers, markerUID+".json") {
		if b, err := os.ReadFile(p); err != nil || !strings.Contains(string(b), `"state":"capturing"`) {
			t.Fatalf("%s does not say capturing, so the test proves nothing: %q %v", p, b, err)
		}
	}
	cs := fake.NewClientset(servingPod("healthy"))
	restartAfterTheProbeWindow(t, cfg, cs)
	if _, err := cs.CoreV1().Pods("ns").Get(t.Context(), "healthy", metav1.GetOptions{}); err != nil {
		t.Errorf("recovery deleted a serving pod whose capture had ended: %v", err)
	}
}

// 13th pass: the only copy that says done is lost (its directory gone
// or unmounted); every copy left says capturing. The serving source
// survives the restart.
func TestRecoverySparesAServingPodWhoseOnlyDoneCopyIsGone(t *testing.T) {
	state, r1, r2 := t.TempDir(), t.TempDir(), t.TempDir()
	cfg := Config{CheckpointDir: r2, RecordDir: state, PreviousCheckpointDirs: []string{r1}}
	a := &Agent{config: cfg}
	done, err := a.markCapturing(captureMarker{Namespace: "ns", Pod: "healthy", UID: markerUID})
	if err != nil {
		t.Fatal(err)
	}
	paths := a.recordPaths(captureMarkers, markerUID+".json")
	only := paths[1]
	prevW := writeMarkerFile
	t.Cleanup(func() { writeMarkerFile = prevW })
	writeMarkerFile = func(p string, b []byte) error {
		if p != only {
			return syscall.ENOSPC
		}
		return prevW(p, b)
	}
	done()
	writeMarkerFile = prevW
	if err := os.RemoveAll(filepath.Dir(only)); err != nil { // the done mirror is lost
		t.Fatal(err)
	}
	cs := fake.NewClientset(servingPod("healthy"))
	restartAfterTheProbeWindow(t, cfg, cs)
	if _, err := cs.CoreV1().Pods("ns").Get(t.Context(), "healthy", metav1.GetOptions{}); err != nil {
		t.Errorf("recovery deleted a serving pod whose done copy was lost: %v", err)
	}
}

// The positive proofs: a pod that reads not Ready under a capturing
// marker of an earlier run in this boot, or a marker its restore turned
// to dispose (a placeholder that may read Ready yet serves nothing), is
// deleted. A Ready pod without a readiness probe gives no proof, and a
// Ready pod within its probe window is not judged yet.
func TestRecoveryDeletesOnlyOnProof(t *testing.T) {
	notReady := servingPod("p")
	notReady.Status.Conditions[0].Status = corev1.ConditionFalse // its containers fail their probe
	notReady.Status.Conditions[1].Status = corev1.ConditionFalse
	noProbe := servingPod("p")
	noProbe.Spec.Containers[0].ReadinessProbe = nil
	gated := servingPod("p") // its containers serve; a readiness gate is not met yet
	gated.Status.Conditions = []corev1.PodCondition{
		{Type: corev1.ContainersReady, Status: corev1.ConditionTrue},
		{Type: corev1.PodReady, Status: corev1.ConditionFalse},
	}
	for name, tc := range map[string]struct {
		state      string
		pod        *corev1.Pod
		advance    bool
		deleted    bool
		settledNow bool
	}{
		"capturing, not Ready":          {markerCapturing, notReady, false, true, true},
		"dispose, Ready":                {markerDispose, servingPod("p"), false, true, true},
		"capturing, Ready, no probe":    {markerCapturing, noProbe, false, false, true},
		"capturing, Ready, in window":   {markerCapturing, servingPod("p"), false, false, false},
		"capturing, Ready, past window": {markerCapturing, servingPod("p"), true, false, true},
		"capturing, gate unmet":         {markerCapturing, gated, true, false, true},
	} {
		t.Run(name, func(t *testing.T) {
			cfg := Config{CheckpointDir: t.TempDir(), RecordDir: t.TempDir()}
			b, _ := json.Marshal(captureMarker{Namespace: "ns", Pod: "p", UID: markerUID, State: tc.state, Boot: bootID(), Epoch: "an-earlier-run"})
			a := &Agent{config: cfg}
			for _, p := range a.recordPaths(captureMarkers, markerUID+".json") {
				if err := writeRecordFile(p, b); err != nil {
					t.Fatal(err)
				}
			}
			clock := time.Now()
			prev := markerNow
			t.Cleanup(func() { markerNow = prev })
			markerNow = func() time.Time { return clock }
			cs := fake.NewClientset(tc.pod)
			a.kubeClient = cs
			log := logrus.NewEntry(logrus.New())
			settled := a.recoverInterruptedSourcesOnce(t.Context(), log)
			if tc.advance {
				clock = clock.Add(time.Hour)
				settled = a.recoverInterruptedSourcesOnce(t.Context(), log)
			}
			if settled != tc.settledNow {
				t.Errorf("settled = %v, want %v", settled, tc.settledNow)
			}
			_, err := cs.CoreV1().Pods("ns").Get(t.Context(), "p", metav1.GetOptions{})
			if gone := err != nil; gone != tc.deleted {
				t.Errorf("deleted = %v, want %v (%v)", gone, tc.deleted, err)
			}
		})
	}
}

// A restore that leaves a placeholder serving nothing (it may read Ready)
// marks it for disposal; should the agent stop before disposing of it,
// the next run deletes it though it reads Ready.
func TestRecoveryReplacesAPlaceholderMarkedForDisposal(t *testing.T) {
	cfg := Config{CheckpointDir: t.TempDir(), RecordDir: t.TempDir()}
	a := &Agent{config: cfg}
	if _, err := a.markCapturing(captureMarker{Namespace: "ns", Pod: "p", UID: markerUID}); err != nil {
		t.Fatal(err)
	}
	a.markDisposal(markerUID) // restoredNotServing; the agent stops before the disposal
	for _, p := range a.recordPaths(captureMarkers, markerUID+".json") {
		if b, err := os.ReadFile(p); err != nil || !strings.Contains(string(b), `"state":"dispose"`) {
			t.Fatalf("%s not marked for disposal: %q %v", p, b, err)
		}
	}
	cs := fake.NewClientset(servingPod("p"))
	if !(&Agent{config: cfg, kubeClient: cs}).recoverInterruptedSourcesOnce(t.Context(), logrus.NewEntry(logrus.New())) {
		t.Error("recovery did not settle the marker")
	}
	if _, err := cs.CoreV1().Pods("ns").Get(t.Context(), "p", metav1.GetOptions{}); err == nil {
		t.Error("a placeholder marked for disposal was not replaced")
	}
}
