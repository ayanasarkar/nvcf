// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package agent

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sirupsen/logrus"
)

// fakePodCgroup makes a pod cgroup with the given container cgroups, each
// reporting itself frozen as soon as asked (cgroup.events).
func fakePodCgroup(t *testing.T, containers ...string) string {
	t.Helper()
	pod := filepath.Join(t.TempDir(), "kubepods", "podabc")
	for _, c := range containers {
		d := filepath.Join(pod, c)
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
		for name, v := range map[string]string{"cgroup.freeze": "0", "cgroup.events": "populated 1\nfrozen 1\n"} {
			if err := os.WriteFile(filepath.Join(d, name), []byte(v), 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	// Not a container cgroup: no freezer file.
	if err := os.MkdirAll(filepath.Join(pod, "misc"), 0o755); err != nil {
		t.Fatal(err)
	}
	return pod
}

func frozenState(t *testing.T, dir string) string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(dir, "cgroup.freeze"))
	if err != nil {
		t.Fatal(err)
	}
	return strings.TrimSpace(string(b))
}

func TestPodHoldDirs(t *testing.T) {
	pod := fakePodCgroup(t, "cri-pause", "cri-main", "cri-sidecar")
	target := filepath.Join(pod, "cri-main")
	keep, err := podHoldDirs(target, true)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{filepath.Join(pod, "cri-pause"), filepath.Join(pod, "cri-sidecar")}; !slices.Equal(keep, want) {
		t.Errorf("a GPU rank's hold: %v, want every container but the one it saves: %v", keep, want)
	}
	all, err := podHoldDirs(target, false)
	if err != nil || len(all) != 3 {
		t.Errorf("a companion's hold: %v (%v), want all three containers", all, err)
	}
}

// A companion's hold freezes its whole pod, thaws the container to dump
// just before the dump, and thaws the rest when released.
func TestPodHold_Companion(t *testing.T) {
	a := &Agent{config: Config{CheckpointDir: t.TempDir()}}
	log := logrus.NewEntry(logrus.New())
	pod := fakePodCgroup(t, "cri-pause", "cri-etcd")
	target := filepath.Join(pod, "cri-etcd")
	key := holdKey("s1", "ns", "etcd-0")
	if err := a.holdCgroups(key, target, false, log); err != nil {
		t.Fatal(err)
	}
	for _, c := range []string{"cri-pause", "cri-etcd"} {
		if got := frozenState(t, filepath.Join(pod, c)); got != "1" {
			t.Errorf("%s: freeze = %s, want 1", c, got)
		}
	}
	if _, err := os.Stat(a.holdRecordPath(key)[0]); err != nil {
		t.Errorf("the hold is not recorded: %v", err)
	}
	if a.heldTargetDir(key) != target {
		t.Errorf("held target %q, want %q: a dump from outside seizes it frozen", a.heldTargetDir(key), target)
	}
	a.thawHoldTarget(key, log)
	if a.heldTargetDir(key) != "" {
		t.Error("a thawed target is no longer held frozen")
	}
	if frozenState(t, target) != "0" || frozenState(t, filepath.Join(pod, "cri-pause")) != "1" {
		t.Error("before its dump only the companion's container is thawed")
	}
	a.releaseHold(key, log)
	if frozenState(t, filepath.Join(pod, "cri-pause")) != "0" {
		t.Error("a released hold leaves the pod frozen")
	}
	if _, err := os.Stat(a.holdRecordPath(key)[0]); !os.IsNotExist(err) {
		t.Errorf("a released hold is still recorded: %v", err)
	}
	a.releaseHold(key, log) // twice: a no-op
}

// A GPU rank's hold leaves the container it saves running.
func TestPodHold_RankKeepsItsContainer(t *testing.T) {
	a := &Agent{config: Config{CheckpointDir: t.TempDir()}}
	log := logrus.NewEntry(logrus.New())
	pod := fakePodCgroup(t, "cri-main", "cri-gang-health")
	key := holdKey("s1", "ns", "worker-0")
	if err := a.holdCgroups(key, filepath.Join(pod, "cri-main"), true, log); err != nil {
		t.Fatal(err)
	}
	if frozenState(t, filepath.Join(pod, "cri-main")) != "0" || frozenState(t, filepath.Join(pod, "cri-gang-health")) != "1" {
		t.Error("a rank's hold must freeze its sidecar and keep its engine running")
	}
	if a.heldTargetDir(key) != "" {
		t.Error("a rank's engine container is not held frozen")
	}
	a.thawHoldTarget(key, log) // nothing to thaw
	if err := a.holdCgroups(key, filepath.Join(pod, "cri-main"), true, log); err != nil {
		t.Errorf("a second hold of one key: %v", err)
	}
	a.releaseHold(key, log)
	if frozenState(t, filepath.Join(pod, "cri-gang-health")) != "0" {
		t.Error("released hold left the sidecar frozen")
	}
}

// An agent that restarts thaws what its earlier run held.
func TestRecoverPodHolds(t *testing.T) {
	a := &Agent{config: Config{CheckpointDir: t.TempDir()}}
	log := logrus.NewEntry(logrus.New())
	pod := fakePodCgroup(t, "cri-a", "cri-b")
	if err := a.holdCgroups(holdKey("s1", "ns", "p"), filepath.Join(pod, "cri-a"), false, log); err != nil {
		t.Fatal(err)
	}
	restarted := &Agent{config: a.config}
	restarted.recoverPodHolds(log)
	for _, c := range []string{"cri-a", "cri-b"} {
		if frozenState(t, filepath.Join(pod, c)) != "0" {
			t.Errorf("%s still frozen after the agent restarted", c)
		}
	}
	if ents, _ := os.ReadDir(a.holdRecordDir()); len(ents) != 0 {
		t.Errorf("hold records left: %d", len(ents))
	}
}

func TestProcessCgroup(t *testing.T) {
	proc := t.TempDir()
	if err := os.MkdirAll(filepath.Join(proc, "42"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(proc, "42", "cgroup"), []byte("0::/kubepods/podabc/cri-main\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if got, err := processCgroup(proc, 42); err != nil || got != "/kubepods/podabc/cri-main" {
		t.Errorf("got %q %v", got, err)
	}
	if _, err := processCgroup(proc, 43); err == nil {
		t.Error("a missing process has no cgroup")
	}
}

// A hold that arrives after its capture released it does not freeze the
// pod: the member's own end overtook the driver's request.
func TestPodHold_AfterItsRelease(t *testing.T) {
	a := &Agent{config: Config{CheckpointDir: t.TempDir()}}
	log := logrus.NewEntry(logrus.New())
	pod := fakePodCgroup(t, "cri-pause", "cri-etcd")
	key := holdKey("s1", "ns", "etcd-0")
	a.releaseHold(key, log)
	if err := a.holdCgroups(key, filepath.Join(pod, "cri-etcd"), false, log); !errors.Is(err, errHoldReleased) {
		t.Fatalf("hold after release: %v, want errHoldReleased", err)
	}
	for _, c := range []string{"cri-pause", "cri-etcd"} {
		if got := frozenState(t, filepath.Join(pod, c)); got == "1" {
			t.Errorf("%s frozen by a hold that arrived after its release", c)
		}
	}
	// Another capture's hold of the same pod is not affected.
	if err := a.holdCgroups(holdKey("s2", "ns", "etcd-0"), filepath.Join(pod, "cri-etcd"), false, log); err != nil {
		t.Fatalf("a later capture's hold: %v", err)
	}
	a.releaseHold(holdKey("s2", "ns", "etcd-0"), log)
}

// A release that comes between a hold's registration and its freeze keeps
// the hold from freezing anything.
func TestPodHold_ReleaseBeforeTheFreeze(t *testing.T) {
	a := &Agent{config: Config{CheckpointDir: t.TempDir()}}
	log := logrus.NewEntry(logrus.New())
	pod := fakePodCgroup(t, "cri-pause", "cri-etcd")
	key := holdKey("s1", "ns", "etcd-0")
	holdRegistered = func(k string) { a.releaseHold(k, log) }
	t.Cleanup(func() { holdRegistered = nil })
	if err := a.holdCgroups(key, filepath.Join(pod, "cri-etcd"), false, log); !errors.Is(err, errHoldReleased) {
		t.Fatalf("hold: %v, want errHoldReleased", err)
	}
	for _, c := range []string{"cri-pause", "cri-etcd"} {
		if frozenState(t, filepath.Join(pod, c)) == "1" {
			t.Errorf("%s frozen by a hold released before its freeze", c)
		}
	}
}

// A hold that cannot be recorded does not freeze: an agent restart would
// leave it frozen.
func TestPodHold_UnrecordedHoldDoesNotFreeze(t *testing.T) {
	file := filepath.Join(t.TempDir(), "not-a-dir")
	if err := os.WriteFile(file, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	a := &Agent{config: Config{CheckpointDir: file}}
	log := logrus.NewEntry(logrus.New())
	pod := fakePodCgroup(t, "cri-pause", "cri-etcd")
	key := holdKey("s1", "ns", "etcd-0")
	if err := a.holdCgroups(key, filepath.Join(pod, "cri-etcd"), false, log); err == nil {
		t.Fatal("an unrecorded hold went ahead")
	}
	if frozenState(t, filepath.Join(pod, "cri-pause")) == "1" || a.holds.get(key) != nil {
		t.Error("an unrecorded hold froze the pod or stayed registered")
	}
}

// A thaw that fails keeps its record and is retried until it succeeds.
func TestPodHold_FailedThawIsRetried(t *testing.T) {
	prev := thawRetry
	thawRetry.first, thawRetry.max, thawRetry.total = 10*time.Millisecond, 20*time.Millisecond, 5*time.Second
	t.Cleanup(func() { thawRetry = prev })
	a := &Agent{config: Config{CheckpointDir: t.TempDir()}}
	log := logrus.NewEntry(logrus.New())
	pod := fakePodCgroup(t, "cri-pause", "cri-etcd")
	key := holdKey("s1", "ns", "etcd-0")
	if err := a.holdCgroups(key, filepath.Join(pod, "cri-etcd"), false, log); err != nil {
		t.Fatal(err)
	}
	// The pause container's freeze file cannot be written for now.
	freeze := filepath.Join(pod, "cri-pause", "cgroup.freeze")
	if err := os.Remove(freeze); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(freeze, 0o755); err != nil {
		t.Fatal(err)
	}
	a.releaseHold(key, log)
	if _, err := os.Stat(a.holdRecordPath(key)[0]); err != nil {
		t.Fatalf("a hold whose thaw failed lost its record: %v", err)
	}
	if err := os.Remove(freeze); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(freeze, []byte("1"), 0o644); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(3 * time.Second)
	for frozenState(t, filepath.Join(pod, "cri-pause")) != "0" {
		if time.Now().After(deadline) {
			t.Fatal("the failed thaw was not retried")
		}
		time.Sleep(10 * time.Millisecond)
	}
	for deadline := time.Now().Add(3 * time.Second); ; time.Sleep(10 * time.Millisecond) {
		if _, err := os.Stat(a.holdRecordPath(key)[0]); os.IsNotExist(err) {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the record of a thawed hold stayed")
		}
	}
}

// After a dump, a frozen cgroup is thawed and its hold record removed; a
// cgroup gone with the container (the dump ended it) is the end of the
// hold, not a failure to retry.
func TestThawAfterDump(t *testing.T) {
	log := logrus.NewEntry(logrus.New())
	dir := t.TempDir()
	cg := filepath.Join(dir, "cg")
	if err := os.MkdirAll(cg, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cg, "cgroup.freeze"), []byte("1"), 0o644); err != nil {
		t.Fatal(err)
	}
	record := filepath.Join(dir, "rec.json")
	if err := writeHoldRecord(record, []string{cg}); err != nil {
		t.Fatal(err)
	}
	thawAfterDump(cg, holdRecord{record}, log)
	if b, _ := os.ReadFile(filepath.Join(cg, "cgroup.freeze")); string(b) != "0" {
		t.Errorf("cgroup.freeze = %q, want 0", b)
	}
	if _, err := os.Stat(record); !os.IsNotExist(err) {
		t.Error("the hold record of a thawed cgroup was kept")
	}

	gone := filepath.Join(dir, "gone")
	if err := writeHoldRecord(record, []string{gone}); err != nil {
		t.Fatal(err)
	}
	thawAfterDump(gone, holdRecord{record}, log)
	if _, err := os.Stat(record); !os.IsNotExist(err) {
		t.Error("the hold record of a cgroup gone with its container was kept")
	}
}

// A data root move between two runs of the agent: the second run has a new
// checkpoint directory, and must still thaw what the first one held.
func TestRecoverPodHoldsAfterTheCheckpointDirMoved(t *testing.T) {
	holdDir := t.TempDir()
	a := &Agent{config: Config{CheckpointDir: t.TempDir(), RecordDir: holdDir}}
	log := logrus.NewEntry(logrus.New())
	pod := fakePodCgroup(t, "cri-a", "cri-b")
	if err := a.holdCgroups(holdKey("s1", "ns", "p"), filepath.Join(pod, "cri-a"), false, log); err != nil {
		t.Fatal(err)
	}
	moved := &Agent{config: Config{CheckpointDir: t.TempDir(), RecordDir: holdDir}}
	moved.recoverPodHolds(log)
	for _, c := range []string{"cri-a", "cri-b"} {
		if frozenState(t, filepath.Join(pod, c)) != "0" {
			t.Errorf("%s still frozen after the agent restarted with a new checkpoint directory", c)
		}
	}
	if ents, _ := os.ReadDir(filepath.Join(holdDir, "pod-holds")); len(ents) != 0 {
		t.Errorf("hold records left: %d", len(ents))
	}
}

// An agent from before RecordDir recorded its holds under its own
// checkpoint directory. After an upgrade that also moves the data root,
// the new agent reads that old directory too and thaws the pod.
func TestRecoverPodHoldsFromAPreviousCheckpointDir(t *testing.T) {
	oldCkpt := t.TempDir()
	old := &Agent{config: Config{CheckpointDir: oldCkpt}}
	log := logrus.NewEntry(logrus.New())
	pod := fakePodCgroup(t, "cri-a")
	if err := old.holdCgroups(holdKey("s1", "ns", "p"), filepath.Join(pod, "cri-a"), false, log); err != nil {
		t.Fatal(err)
	}
	holdDir := t.TempDir()
	upgraded := &Agent{config: Config{CheckpointDir: t.TempDir(), RecordDir: holdDir,
		PreviousCheckpointDirs: []string{oldCkpt}}}
	upgraded.recoverPodHolds(log)
	if frozenState(t, filepath.Join(pod, "cri-a")) != "0" {
		t.Error("the pod an older agent held under its old checkpoint directory is still frozen")
	}
	if ents, _ := os.ReadDir(filepath.Join(oldCkpt, ".pod-holds")); len(ents) != 0 {
		t.Errorf("old hold records left: %d", len(ents))
	}
}

// A previous hold directory the agent can read but not write (the host
// root is mounted read-only): a hold it cannot thaw yet moves to RecordDir,
// where the retries and the next run find it.
func TestRecoverPodHoldsMovesAnUnthawedOldRecord(t *testing.T) {
	oldRoot := t.TempDir()
	oldDir := filepath.Join(oldRoot, ".pod-holds")
	pod := fakePodCgroup(t, "cri-a")
	// A cgroup.freeze that is a directory cannot be written: the thaw fails.
	stuck := filepath.Join(pod, "cri-a")
	if err := os.Remove(filepath.Join(stuck, "cgroup.freeze")); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(stuck, "cgroup.freeze"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := writeHoldRecord(filepath.Join(oldDir, "s1_ns_p.json"), []string{stuck}); err != nil {
		t.Fatal(err)
	}
	// The retry it starts waits a second before its first try: past the
	// check below.
	holdDir := t.TempDir()
	a := &Agent{config: Config{CheckpointDir: t.TempDir(), RecordDir: holdDir, PreviousCheckpointDirs: []string{oldRoot}}}
	a.recoverPodHolds(logrus.NewEntry(logrus.New()))
	moved := filepath.Join(holdDir, "pod-holds", "s1_ns_p.json")
	if _, err := os.Stat(moved); err != nil {
		t.Errorf("the unthawed hold was not moved to the hold directory: %v", err)
	}
	// The cgroup thaws again: the retry thaws it and removes the record,
	// and ends before the test does.
	if err := os.Remove(filepath.Join(stuck, "cgroup.freeze")); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(stuck, "cgroup.freeze"), []byte("1"), 0o644); err != nil {
		t.Fatal(err)
	}
	for deadline := time.Now().Add(10 * time.Second); ; time.Sleep(50 * time.Millisecond) {
		if _, err := os.Stat(moved); os.IsNotExist(err) {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the retry did not thaw the pod")
		}
	}
	if frozenState(t, stuck) != "0" {
		t.Error("the retry left the pod frozen")
	}
}

func TestRecordDirsFromTheChart(t *testing.T) {
	log := logrus.NewEntry(logrus.New())
	mounted, old1, old2 := t.TempDir(), t.TempDir(), t.TempDir()
	dir, prev := RecordDirs(mounted, " "+old1+", relative,,"+filepath.Join(old1, "absent")+","+old2+"/ ", log)
	if dir != mounted {
		t.Errorf("hold dir = %q, want the mounted %q", dir, mounted)
	}
	// Relative and unmounted entries are skipped: a required copy there
	// would fail every hold.
	want := []string{old1, old2}
	if strings.Join(prev, "|") != strings.Join(want, "|") {
		t.Errorf("previous = %q, want %q", prev, want)
	}
	// Not mounted: a record in the container's own filesystem would be lost
	// with it, so holds stay under the checkpoint directory.
	if dir, _ := RecordDirs(filepath.Join(mounted, "absent"), "", log); dir != "" {
		t.Errorf("an absent hold dir was used: %q", dir)
	}
}

// A rollback to an agent from before RecordDir, mid-capture: that agent
// reads only <CheckpointDir>/.pod-holds, so the hold is recorded there
// too, and it thaws the pod. A thaw removes both records.
func TestPodHoldRecordMirroredForRollback(t *testing.T) {
	ckpt := t.TempDir()
	a := &Agent{config: Config{CheckpointDir: ckpt, RecordDir: t.TempDir()}}
	log := logrus.NewEntry(logrus.New())
	pod := fakePodCgroup(t, "cri-a")
	key := holdKey("s1", "ns", "p")
	if err := a.holdCgroups(key, filepath.Join(pod, "cri-a"), false, log); err != nil {
		t.Fatal(err)
	}
	if ents, _ := os.ReadDir(filepath.Join(ckpt, ".pod-holds")); len(ents) != 1 {
		t.Fatalf("hold not mirrored under the checkpoint directory: %d records", len(ents))
	}
	older := &Agent{config: Config{CheckpointDir: ckpt}}
	older.recoverPodHolds(log)
	if frozenState(t, filepath.Join(pod, "cri-a")) != "0" {
		t.Error("an agent rolled back to reads no record and leaves the pod frozen")
	}
	// The newer agent's own release removes both records.
	pod2 := fakePodCgroup(t, "cri-b")
	key2 := holdKey("s2", "ns", "q")
	if err := a.holdCgroups(key2, filepath.Join(pod2, "cri-b"), false, log); err != nil {
		t.Fatal(err)
	}
	rec := a.holdRecordPath(key2)
	if len(rec) != 2 {
		t.Fatalf("record files %v, want the hold dir and the checkpoint dir", rec)
	}
	a.releaseHold(key2, log)
	for _, p := range rec {
		if _, err := os.Stat(p); !os.IsNotExist(err) {
			t.Errorf("record %s left after the release", p)
		}
	}
	// The record the older agent could not remove (in the hold dir) is
	// thawed again, harmlessly, and removed by the next newer agent.
	a.recoverPodHolds(log)
	if ents, _ := os.ReadDir(filepath.Join(a.config.RecordDir, "pod-holds")); len(ents) != 0 {
		t.Errorf("records left in the hold dir: %d", len(ents))
	}
}

// A hold whose copy for an older agent cannot be written is not taken: a
// rollback would find no record of it. The primary record goes too.
func TestPodHoldNeedsTheRollbackCopy(t *testing.T) {
	file := filepath.Join(t.TempDir(), "not-a-dir")
	if err := os.WriteFile(file, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	holdDir := t.TempDir()
	a := &Agent{config: Config{CheckpointDir: file, RecordDir: holdDir}}
	pod := fakePodCgroup(t, "cri-a")
	if err := a.holdCgroups(holdKey("s1", "ns", "p"), filepath.Join(pod, "cri-a"), false, logrus.NewEntry(logrus.New())); err == nil {
		t.Error("a hold without its rollback copy was taken")
	}
	if frozenState(t, filepath.Join(pod, "cri-a")) == "1" {
		t.Error("the pod was frozen without its rollback copy")
	}
	if ents, _ := os.ReadDir(filepath.Join(holdDir, "pod-holds")); len(ents) != 0 {
		t.Errorf("primary record left: %d", len(ents))
	}
}

// A primary record left empty by a failed rewrite: the copy under the
// checkpoint directory still names the hold, and recovery thaws it.
func TestRecoverPodHoldsFallsBackToTheCopy(t *testing.T) {
	ckpt, holdDir := t.TempDir(), t.TempDir()
	a := &Agent{config: Config{CheckpointDir: ckpt, RecordDir: holdDir}}
	log := logrus.NewEntry(logrus.New())
	pod := fakePodCgroup(t, "cri-a")
	key := holdKey("s1", "ns", "p")
	if err := a.holdCgroups(key, filepath.Join(pod, "cri-a"), false, log); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(a.holdRecordPath(key)[0], nil, 0o644); err != nil {
		t.Fatal(err)
	}
	(&Agent{config: a.config}).recoverPodHolds(log)
	if frozenState(t, filepath.Join(pod, "cri-a")) != "0" {
		t.Error("the pod stayed frozen: recovery skipped the valid copy")
	}
}

// Rewriting a record (a thaw that failed in part) never deletes the
// records there are: a copy that cannot be rewritten keeps its old content,
// and the primary still names what is frozen.
func TestPodHoldRecordUpdateKeepsRecords(t *testing.T) {
	primary, copyDir := t.TempDir(), t.TempDir()
	rec := holdRecord{filepath.Join(primary, "k.json"), filepath.Join(copyDir, "k.json")}
	if err := rec.write([]string{"/a", "/b"}); err != nil {
		t.Fatal(err)
	}
	if os.Geteuid() == 0 {
		t.Skip("root ignores directory permissions")
	}
	// The copy cannot be rewritten: its directory takes no new file, so
	// the temp file of the atomic replace fails.
	if err := os.Chmod(copyDir, 0o555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(copyDir, 0o755) })
	if err := writeHoldRecord(rec[1], []string{"/b"}); err == nil {
		t.Fatal("the copy's rewrite did not fail; the test proves nothing")
	}
	if err := rec.update([]string{"/b"}); err != nil {
		t.Errorf("update with only the copy unwritable: %v", err)
	}
	if b, err := os.ReadFile(rec[0]); err != nil || string(b) != `["/b"]` {
		t.Errorf("primary = %q, %v; want [\"/b\"]", b, err)
	}
	// The copy keeps its old record, which still names what is frozen.
	if b, err := os.ReadFile(rec[1]); err != nil || string(b) != `["/a","/b"]` {
		t.Errorf("copy = %q, %v; want the old record kept", b, err)
	}
}

// Tenth pass: pods frozen by the new agent (new checkpoint root), the agent
// interrupted, then chart and image rolled back. The older agent runs with
// the old checkpoint root and knows nothing of RecordDir; every held
// cgroup still thaws, because the hold was also recorded under each earlier
// checkpoint root the chart mounts.
func TestRollbackToTheOldRootThawsEveryHold(t *testing.T) {
	oldRoot, newRoot := t.TempDir(), t.TempDir()
	log := logrus.NewEntry(logrus.New())
	current := &Agent{config: Config{CheckpointDir: newRoot, RecordDir: t.TempDir(),
		PreviousCheckpointDirs: []string{oldRoot}}}
	p1 := fakePodCgroup(t, "cri-a", "cri-b")
	p2 := fakePodCgroup(t, "cri-c")
	if err := current.holdCgroups(holdKey("s1", "ns", "p1"), filepath.Join(p1, "cri-a"), false, log); err != nil {
		t.Fatal(err)
	}
	if err := current.holdCgroups(holdKey("s1", "ns", "p2"), filepath.Join(p2, "cri-c"), false, log); err != nil {
		t.Fatal(err)
	}
	// Interrupted: no release. Rolled back: the old image, the old root.
	rolledBack := &Agent{config: Config{CheckpointDir: oldRoot}}
	rolledBack.recoverPodHolds(log)
	for _, c := range []string{filepath.Join(p1, "cri-a"), filepath.Join(p1, "cri-b"), filepath.Join(p2, "cri-c")} {
		if frozenState(t, c) != "0" {
			t.Errorf("%s still frozen after the rollback to the old root", c)
		}
	}
}
