#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""suspend --memory-vote: one node's host-memory refusal stops every node.

In a --fabric-map session every node releases before any checkpoints, so a
node whose checkpoint would not fit in its container's memory cannot roll
back alone: its peers would wait for its handles. With --memory-vote each
node writes its measured figures to DIR/m and waits for DIR/md from the
driver: "go" if no node refused, else "abort", and then every node rolls
back with its launches held until every node has resumed (sync-open).

No GPU: a fake rank per node answers the control socket (as in
test_sync_open), a stub libnvidia-ml.so.1 reports its GPU memory, the tool
reads its cgroup files from a directory the test writes, and a thread here
drives the nodes as the agent does: the quiesce vote, the memory vote, the
handle exchange (DIR/out to DIR/in) and sync-open (DIR/resumed to DIR/o).
The test checks that

  * with two nodes that fit, both vote "fit" and both checkpoint;
  * when one node refuses, both roll back: each node measures once its
    processes are locked, so an allocation that lands after release and
    before the lock is counted; no checkpoint, every rank unlocked, held at its
    resume and opened only once both nodes resumed, and each node says
    "refused:", the one over the limit with its figures;
  * the driver counts only a vote it claimed (renamed DIR/m to DIR/mc). A
    node with no verdict by its deadline takes an unclaimed "fit" back
    (DIR/m then reads "refuse") and rolls back: no node can be told "go",
    and the "refuse" aborts the others. A node whose "fit" was claimed
    waits for the verdict and follows it: it goes on on a late "go"; with
    none it neither rolls back nor checkpoints while a peer told "go"
    checkpoints, and asks to be replaced. So does a node whose vote cannot
    be removed;
  * a failed rollback prints the line the agent reads as a source left
    suspended;
  * every node takes part in a rollback, so that no peer waits for it: a
    node whose processes have no control socket (nothing to release) still
    writes its handle list (empty) and its resumed marker, and a node whose
    "release" fails votes "refuse" (the others abort at once) and rolls back
    with them;
  * a vote or verdict left in DIR by a previous suspend is removed first,
    also under a long directory path, and one that cannot be removed stops
    the suspend before anything is held;
  * usage over the limit (cgroup v2 allows it for a while) is no headroom,
    not "no limit";
  * --memory-vote goes only with --fabric-map and suspend.

Run: python3 -I tests/gpushare/host/test_memory_vote.py
(CUDA_INC names the directory with cuda.h and nvml.h; default /usr/local/cuda/include.)
"""

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_memory_guard import NVML  # noqa: E402
from test_sync_open import CUDA_INC, RANK, SRC, STUB, write_atomic  # noqa: E402

GIB = 1 << 30

# A GPU process without libnvsnap_gpushare: no control socket.
NOSOCK = r"""
import ctypes, time
ctypes.CDLL(None).prctl(0x59616d61, ctypes.c_ulong(-1 & 0xffffffffffffffff), 0, 0, 0)  # PR_SET_PTRACER, any
print("ready", flush=True)
while True:
    time.sleep(0.05)
"""


class Driver(threading.Thread):
    """The agent's side of a session across the nodes' directories. It
    counts a node's memory vote only once it has claimed it, by renaming
    DIR/m to DIR/mc, and a verdict, once decided for an attempt, is final.

    memory: take part in the memory vote at all (False: never claims or
    answers). unread: directories whose "fit" or "unknown" it never claims
    (only a "refuse" there). answer: write the verdict (False: claim and go
    silent). delay: seconds from claiming every vote to deciding. deliver:
    the directories it writes the verdict to (default all). seal: make each
    directory read-only once its vote is there, unclaimed (the vote cannot
    be removed). break_exchange: put a directory at out.tmp before writing a
    verdict, so that the rollback's handle exchange fails."""

    def __init__(self, dirs, memory=True, unread=(), answer=True, delay=0, deliver=None, seal=False,
                 break_exchange=False, grow=None):
        super().__init__(daemon=True)
        # grow: (file, MiB) written when the quiesce vote goes, as a process
        # allocating through a path the shim does not hold (NVML_STUB_GROWN).
        self.grow = grow
        self.dirs, self.memory, self.unread, self.answer = dirs, memory, set(unread), answer
        self.delay, self.deliver, self.seal, self.break_exchange = delay, deliver or dirs, seal, break_exchange
        self.sealed = set()
        self.exchange = None  # the directories whose handle exchange it serves (default all)
        self.stop = threading.Event()
        self.done = {}  # (file, attempt) -> verdict
        self.claimed_at = {}
        self.opened_at = None

    def read(self, d, name):
        try:
            with open(os.path.join(d, name)) as f:
                return f.read()
        except OSError:
            return None

    def vote(self, ask, answer, decide):
        votes = [self.read(d, ask) for d in self.dirs]
        if not all(votes):
            return
        attempts = {v.split()[0] for v in votes}
        if len(attempts) != 1:
            return
        a = attempts.pop()
        if (answer, a) not in self.done:
            self.done[(answer, a)] = decide([v.split()[1] for v in votes])
            if self.grow and self.done[(answer, a)] == "go":
                write_atomic(self.grow[0], "%d\n" % self.grow[1])
        for d in self.dirs:
            if self.read(d, answer) != "%s %s\n" % (a, self.done[(answer, a)]):
                write_atomic(os.path.join(d, answer), "%s %s\n" % (a, self.done[(answer, a)]))

    def memory_vote(self):
        for d in self.dirs:
            m = self.read(d, "m")
            if not m or d in self.sealed:
                continue
            if self.seal:
                os.chmod(d, 0o555)
                self.sealed.add(d)
                continue
            if d not in self.unread or m.split()[1] == "refuse":
                try:
                    os.rename(os.path.join(d, "m"), os.path.join(d, "mc"))
                except OSError:
                    pass
        votes = [self.read(d, "mc") for d in self.dirs]
        if not all(votes) or len({v.split()[0] for v in votes}) != 1:
            return
        a = votes[0].split()[0]
        if ("md", a) not in self.done:
            t = self.claimed_at.setdefault(a, time.monotonic())
            if time.monotonic() - t < self.delay:
                return
            self.done[("md", a)] = "abort" if any(v.split()[1] == "refuse" for v in votes) else "go"
        if not self.answer:
            return
        line = "%s %s\n" % (a, self.done[("md", a)])
        for d in self.deliver:
            if self.read(d, "md") != line:
                if self.break_exchange and not os.path.isdir(os.path.join(d, "out.tmp")):
                    os.mkdir(os.path.join(d, "out.tmp"))
                write_atomic(os.path.join(d, "md"), line)

    def run(self):
        while not self.stop.is_set():
            self.vote("q", "d", lambda v: "go" if all(x == "ok" for x in v) else "retry")
            if self.memory:
                self.memory_vote()
            ex = self.exchange or self.dirs
            outs = [self.read(d, "out") for d in ex]
            if all(o is not None for o in outs) and any(self.read(d, "in") is None for d in ex):
                for d in ex:
                    write_atomic(os.path.join(d, "in"), "".join(outs))
            resumed = [self.read(d, "resumed") for d in self.dirs]
            if all(resumed):
                for d, r in zip(self.dirs, resumed):
                    if self.read(d, "o") != "%s open\n" % r.strip():
                        write_atomic(os.path.join(d, "o"), "%s open\n" % r.strip())
                        self.opened_at = self.opened_at or time.monotonic()
            time.sleep(0.02)


class MemoryVote(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(CUDA_INC, "nvml.h")):
            raise unittest.SkipTest("needs gcc, cuda.h and nvml.h (CUDA_INC)")
        try:
            with open("/proc/sys/kernel/yama/ptrace_scope") as f:
                if int(f.read()) > 1:
                    raise unittest.SkipTest("Yama ptrace_scope above 1: the holder cannot freeze the fake ranks")
        except OSError:
            pass
        cls.tmp = tempfile.mkdtemp()
        cls.cg = os.path.join(cls.tmp, "cg")
        for name, text, inc in (("libcuda.so.1", STUB, []), ("libnvidia-ml.so.1", NVML, ["-I", CUDA_INC])):
            with open(os.path.join(cls.tmp, name + ".c"), "w") as f:
                f.write(text)
            subprocess.run(["gcc", "-shared", "-fPIC", *inc, "-o", os.path.join(cls.tmp, name),
                            os.path.join(cls.tmp, name + ".c")], check=True)
        cls.tool = os.path.join(cls.tmp, "nvsnap-gpu-suspend")
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", '-DGPUSHARE_CGROUP_ROOT="%s"' % cls.cg,
                        "-I", SRC, "-I", CUDA_INC, "-o", cls.tool, os.path.join(SRC, "nvsnap-gpu-suspend.c"),
                        "-ldl", "-lpthread"], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def node(self, current=1 * GIB, mode=None):
        """A fake rank and its session directory: (pid, rank log, dir).
        mode: the rank's (test_sync_open.RANK), or "nosock" for a process
        with no control socket."""
        d = tempfile.mkdtemp(dir=self.tmp)
        log, fabric = os.path.join(d, "rank.log"), os.path.join(d, "fabric")
        os.mkdir(fabric)
        argv = ["-c", NOSOCK] if mode == "nosock" else ["-c", RANK, log] + ([mode] if mode else [])
        p = subprocess.Popen([sys.executable, "-I", *argv], stdout=subprocess.PIPE, text=True)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.assertEqual(p.stdout.readline().strip(), "ready")
        with open("/proc/%d/cgroup" % p.pid) as f:
            cg = self.cg + [l.strip()[3:] for l in f if l.startswith("0::")][0]
        os.makedirs(cg, exist_ok=True)
        for name, v in (("memory.max", 8 * GIB), ("memory.current", current)):  # 7 GiB headroom by default
            with open(os.path.join(cg, name), "w") as f:
                f.write("%d\n" % v)
        with open(os.path.join(cg, "memory.stat"), "w") as f:
            f.write("anon %d\nfile 0\nactive_file 0\ninactive_file 0\n" % GIB)
        return p.pid, log, fabric

    def suspend(self, node, mib, timeout_ms=10000, vote_ms=30000, env=None):
        pid, _, fabric = node
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, NVML_STUB_PID=str(pid), NVML_STUB_MIB=str(mib),
                   NVML_STUB_GROWN=self.grown(node), **(env or {}))
        return subprocess.Popen([self.tool, "--timeout-ms", str(timeout_ms), "--fabric-map", fabric,
                                 "--memory-vote", str(vote_ms), "suspend", str(pid)],
                                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def grown(self, node):
        """The node's NVML_STUB_GROWN file (see Driver's grow)."""
        return os.path.join(os.path.dirname(node[2]), "grown")

    def finish(self, procs, timeout=90):
        outs = []
        for p in procs:
            self.addCleanup(p.kill)
            out, err = p.communicate(timeout=timeout)
            outs.append((p.returncode, out, err))
        return outs

    def resume(self, *nodes):
        """Resume the nodes together, as the agent does: each one's handle
        exchange waits for the others'."""
        procs = [subprocess.Popen([self.tool, "resume", str(n[0])], env=dict(os.environ, LD_LIBRARY_PATH=self.tmp),
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for n in nodes]
        for r, out, err in self.finish(procs):
            self.assertEqual(r, 0, out + err)

    def commands(self, log):
        with open(log) as f:
            return [l.rstrip("\n").split(" ", 1) for l in f]

    def drive(self, nodes, **kw):
        driver = Driver([n[2] for n in nodes], **kw)
        driver.start()
        self.addCleanup(driver.stop.set)
        return driver

    def vote_of(self, node, name="mc"):
        with open(os.path.join(node[2], name)) as f:
            return f.read().split()[1:]

    def after_release(self, node):
        """The verbs a node's rank got after its "release", less the queries
        any libnvsnap_gpushare process on the host may send to every
        control socket it finds (find_exporter: "whose", "export",
        "ipcget"), which do not come from this tool."""
        verbs = [c[1].split(" ")[0] for c in self.commands(node[1])]
        return [v for v in verbs[verbs.index("release") + 1:] if v not in ("whose", "export", "ipcget")]

    def assert_unlocked(self, out):
        """No driver checkpoint, and every process the tool locked (it
        measures once locked) unlocked again."""
        self.assertNotIn("checkpoint=", out)
        self.assertEqual(out.count(" lock=CUDA_SUCCESS"), out.count(" unlock=CUDA_SUCCESS"), out)

    def assert_undecided(self, node, r, out):
        """No verdict while this node's vote may count: neither checkpointed
        nor rolled back, and the agent is asked to replace it."""
        self.assertNotEqual(r, 0, out)
        self.assertIn("neither checkpointed nor rolled back", out)
        self.assertIn("suspend failed and so did the rollback", out)  # gpushare.go suspendRollbackFailed
        self.assertIn(" lock=CUDA_SUCCESS", out)  # locked, then measured: it stays locked
        self.assertNotIn("checkpoint=", out)
        self.assertNotIn("unlock=", out)
        self.assertNotIn("sync-open", out)
        # Still released, launches held: no load, remap, resume or open.
        self.assertEqual(self.after_release(node), [])

    def test_nodes_that_fit_go_on(self):
        a, b = self.node(), self.node()
        self.drive([a, b])
        (ra, oa, ea), (rb, ob, eb) = self.finish([self.suspend(a, 1024), self.suspend(b, 2048)])
        self.assertEqual(ra, 0, oa + ea)
        self.assertEqual(rb, 0, ob + eb)
        self.assertIn("memory guard: checkpoint copies 1024 MiB into host memory; 7168 MiB headroom "
                      "(0 MiB of it page cache); voting fit", oa)
        self.assertIn("voting fit", ob)
        for out in (oa, ob):
            self.assertIn("checkpoint=", out)
            self.assertNotIn("refused:", out)
        self.assertEqual(self.vote_of(a), ["fit", "1024", "7168"])
        self.resume(a, b)

    def test_one_refusal_rolls_back_every_node(self):
        a, b = self.node(), self.node()
        driver = self.drive([a, b])
        t0 = time.monotonic()
        (ra, oa, ea), (rb, ob, eb) = self.finish([self.suspend(a, 1024), self.suspend(b, 10240)])
        took = time.monotonic() - t0
        self.assertNotEqual(ra, 0, oa)
        self.assertNotEqual(rb, 0, ob)
        self.assertIn("refused: the memory vote was aborted: another node refused", oa)
        self.assertIn("refused: the checkpoint would copy 10240 MiB of GPU memory into host memory, over the "
                      "container's 7168 MiB headroom (less a 2048 MiB margin)", ob)
        self.assertEqual(self.vote_of(b), ["refuse", "10240", "7168"])
        for out in (oa, ob):  # (the holder's stderr goes to its log)
            self.assert_unlocked(out)
            self.assertIn("sync-open: every node resumed: launches let through", out)
        # Each rank was held at its resume and opened only after both nodes resumed.
        self.assertIsNotNone(driver.opened_at)
        held, opened = [], []
        for node in (a, b):
            cmds = self.commands(node[1])
            after = self.after_release(node)
            self.assertIn("load", after)
            self.assertIn("remap", after)
            held.append(next(float(t) for t, c in cmds if c.startswith("resume hold")))
            opened.append(next(float(t) for t, c in cmds if c == "open"))
        # No rank opens before every node's ranks are held at their resume
        # (multicast bound everywhere): the ranks log one monotonic clock.
        self.assertLess(max(held), min(opened))
        self.assertLess(took, 60, "a refusal must not wait out a timeout")

    def test_an_allocation_that_lands_before_the_lock_is_in_the_vote(self):
        """Node b allocates through a path the shim does not hold, and the
        allocation completes after release, just before the lock. Its vote
        must count it: both nodes roll back, neither checkpoints."""
        a, b = self.node(), self.node()
        self.drive([a, b])
        (ra, oa, ea), (rb, ob, eb) = self.finish([self.suspend(a, 1024),
                                                  self.suspend(b, 1024, env={"STUB_GROW_AT_LOCK": "9216"})])
        if ra == 0 and rb == 0:
            self.resume(a, b)
        self.assertNotEqual(rb, 0, ob)
        self.assertNotEqual(ra, 0, oa)
        self.assertIn("refused: the checkpoint would copy 10240 MiB of GPU memory into host memory", ob)
        self.assertIn("refused: the memory vote was aborted: another node refused", oa)
        for out in (oa, ob):
            self.assertNotIn("checkpoint=", out)
            self.assertIn("unlock=CUDA_SUCCESS", out)
        for node in (a, b):
            after = self.after_release(node)
            self.assertIn("load", after)
            self.assertIn("remap", after)

    def read(self, node, name):
        try:
            with open(os.path.join(node[2], name)) as f:
                return f.read()
        except OSError:
            return None

    def test_a_node_without_a_control_socket_takes_part_in_the_rollback(self):
        """Nothing released there, but its peers' rollback waits for its
        handle list (DIR/out) and its resumed marker: it must write both."""
        a, b = self.node(mode="nosock"), self.node()
        driver = self.drive([a, b])
        t0 = time.monotonic()
        (ra, oa, ea), (rb, ob, eb) = self.finish([self.suspend(a, 1024), self.suspend(b, 10240)], timeout=60)
        took = time.monotonic() - t0
        self.assertNotEqual(ra, 0, oa)
        self.assertNotEqual(rb, 0, ob)
        self.assertIn("refused: the memory vote was aborted: another node refused", oa)
        self.assertIn("refused: the checkpoint would copy 10240 MiB", ob)
        self.assertEqual(self.read(a, "out"), "")  # its handle list: empty
        self.assertIsNotNone(self.read(a, "resumed"))
        for out in (oa, ob):
            self.assert_unlocked(out)
            self.assertIn("sync-open: every node resumed: launches let through", out)
            self.assertNotIn("suspend failed and so did the rollback", out)
        self.assertIsNotNone(driver.opened_at)
        self.assertIn("remap", self.after_release(b))
        self.assertLess(took, 30, "the peer must not wait out a timeout for this node")

    def test_a_failed_release_votes_refuse_and_every_node_rolls_back(self):
        """A node whose release fails never measures: it votes "refuse" at
        once so that the driver aborts the others, and rolls back with them
        (handle list and resumed marker), instead of leaving them to wait
        out the vote."""
        a, b = self.node(), self.node(mode="releasefails")
        driver = self.drive([a, b])
        t0 = time.monotonic()
        (ra, oa, ea), (rb, ob, eb) = self.finish([self.suspend(a, 1024), self.suspend(b, 1024)], timeout=90)
        took = time.monotonic() - t0
        self.assertNotEqual(ra, 0, oa)
        self.assertNotEqual(rb, 0, ob)
        self.assertEqual(self.vote_of(b), ["refuse", "-1", "-2"])
        self.assertIn("refused: the memory vote was aborted", oa)
        self.assertNotIn("neither checkpointed nor rolled back", oa)
        for node, out in ((a, oa), (b, ob)):
            self.assert_unlocked(out)
            self.assertIn("sync-open: every node resumed: launches let through", out)
            self.assertNotIn("suspend failed and so did the rollback", out)
            self.assertIn("remap", self.after_release(node))
        self.assertIsNotNone(driver.opened_at)
        self.assertLess(took, 30, "the peer must follow the failed node's \"refuse\", not its own deadline")

    def test_a_claimed_vote_goes_on_on_a_late_go(self):
        a = self.node()
        self.drive([a], delay=3.5)  # claims at once, decides after the node's 2 s deadline
        (r, out, err), = self.finish([self.suspend(a, 1024, timeout_ms=2000)])
        self.assertEqual(r, 0, out + err)
        self.assertIn("the driver has read this node's vote: waiting", out)
        self.assertIn('"go" for attempt', out)
        self.assertIn("checkpoint=", out)
        self.assertEqual(self.vote_of(a), ["fit", "1024", "7168"])  # never rewritten
        self.resume(a)

    def test_an_unread_vote_is_taken_back_and_aborts_every_node(self):
        a, b = self.node(), self.node()
        self.drive([a, b], unread=[a[2]])  # b's "fit" counted at once, a's never
        t0 = time.monotonic()
        (ra, oa, ea), (rb, ob, eb) = self.finish([self.suspend(a, 1024, timeout_ms=2000),
                                                  self.suspend(b, 1024, timeout_ms=30000)])
        took = time.monotonic() - t0
        self.assertNotEqual(ra, 0, oa)
        self.assertNotEqual(rb, 0, ob)
        self.assertIn("vote taken back before the driver read it", oa)
        self.assertIn("refused: no memory vote verdict by the deadline (this node took its vote back before the "
                      "driver read it", oa)
        self.assertEqual(self.vote_of(a), ["refuse", "1024", "7168"])  # what the driver counted
        self.assertIn("refused: the memory vote was aborted", ob)
        for node, out in ((a, oa), (b, ob)):
            self.assert_unlocked(out)
            self.assertIn("sync-open: every node resumed: launches let through", out)
            self.assertIn("remap", self.after_release(node))
        self.assertLess(took, 25, "b follows a's \"refuse\", not its own deadline")

    def test_no_driver_a_vote_is_taken_back_and_rolls_back_at_the_deadline(self):
        a = self.node()
        self.drive([a], memory=False)
        t0 = time.monotonic()
        (r, out, err), = self.finish([self.suspend(a, 1024, timeout_ms=2000, vote_ms=30000)])
        self.assertLess(time.monotonic() - t0, 25, "no wait for a verdict once no node can be told go")
        self.assertNotEqual(r, 0, out)
        self.assertIn("this node took its vote back before the driver read it", out)
        self.assertEqual(self.vote_of(a, "m"), ["refuse", "1024", "7168"])
        self.assert_unlocked(out)
        self.assertIn("sync-open: every node resumed: launches let through", out)

    def test_go_to_one_node_and_silence_to_another_does_not_split_them(self):
        a, b = self.node(), self.node()
        driver = self.drive([a, b], deliver=[b[2]])  # both votes counted, "go" reaches b only
        t0 = time.monotonic()
        (ra, oa, ea), (rb, ob, eb) = self.finish([self.suspend(a, 1024, timeout_ms=2000, vote_ms=3000),
                                                  self.suspend(b, 1024, timeout_ms=2000, vote_ms=3000)])
        self.assertGreater(time.monotonic() - t0, 4.5, "a waited past its deadline for the verdict")
        self.assertEqual(rb, 0, ob + eb)
        self.assertIn("checkpoint=", ob)
        # a must not roll back (its remap would wait on b's released memory)
        # nor checkpoint without a "go".
        self.assertIn("the driver has read this node's vote", oa)
        self.assert_undecided(a, ra, oa)
        driver.exchange = [b[2]]  # a is replaced, not resumed: b's resume exchanges with no one else
        self.resume(b)

    def test_a_vote_that_cannot_be_removed_is_not_rolled_back(self):
        if os.geteuid() == 0:
            self.skipTest("root writes to a read-only directory")
        a = self.node()
        self.addCleanup(os.chmod, a[2], 0o755)
        self.drive([a], seal=True)  # the vote stays in DIR/m, readable
        (r, out, err), = self.finish([self.suspend(a, 1024, timeout_ms=2000, vote_ms=3000)])
        self.assertIn("the vote cannot be taken back", out)
        self.assertEqual(self.vote_of(a, "m"), ["fit", "1024", "7168"])
        self.assert_undecided(a, r, out)

    def test_a_failed_rollback_asks_to_be_replaced(self):
        a = self.node()
        self.drive([a], break_exchange=True)
        (r, out, err), = self.finish([self.suspend(a, 10240)])
        self.assertNotEqual(r, 0, out)
        self.assertIn("refused: the checkpoint would copy 10240 MiB", out)
        self.assertIn("suspend failed and so did the rollback", out)  # gpushare.go suspendRollbackFailed

    def test_a_failed_exchange_is_no_failed_rollback_where_nothing_was_released(self):
        """A node with no control socket released nothing: its workload
        runs whatever its exchange does, so the agent must not be told to
        replace it."""
        a = self.node(mode="nosock")
        # Fits when quiesced (the memory plan lets it vote "ok"); over the
        # limit once the vote has gone, so the memory vote refuses it.
        self.drive([a], break_exchange=True, grow=(self.grown(a), 9216))
        (r, out, err), = self.finish([self.suspend(a, 1024)])
        self.assertNotEqual(r, 0, out)
        self.assertIn("refused: the checkpoint would copy 10240 MiB", out)
        self.assertIn("no process here released GPU memory, so the workload runs", out)
        self.assertIn("suspend refused; rolled back, the workload runs as before", out)
        self.assertNotIn("suspend failed and so did the rollback", out)

    def test_a_verdict_left_from_a_previous_suspend_is_removed(self):
        """A fabric directory with a long path (253 characters: DIR/md is
        256 with its NUL) holding a previous suspend's "0 go": a node that
        refuses must not read it as its verdict."""
        pid, log, fabric = self.node()
        deep = fabric + "/" + "x" * (253 - len(fabric) - 1)
        self.assertEqual(len(deep), 253)
        os.mkdir(deep)
        for name in ("md", "mc"):
            write_atomic(os.path.join(deep, name), "0 go\n")
        a = (pid, log, deep)
        self.drive([a], memory=False)  # answers the quiesce vote only
        (r, out, err), = self.finish([self.suspend(a, 10240, timeout_ms=2000)])
        if r == 0:
            self.resume(a)  # (let the rank go before failing)
        self.assertNotEqual(r, 0, out)
        self.assertNotIn("checkpoint=", out)
        self.assertIn("refused: the checkpoint would copy 10240 MiB", out)
        self.assertFalse(os.path.exists(os.path.join(deep, "md")))
        self.assertFalse(os.path.exists(os.path.join(deep, "mc")))

    def test_a_vote_file_that_cannot_be_removed_stops_the_suspend(self):
        for name in ("m", "md", "mc"):
            with self.subTest(name=name):
                pid, log, fabric = self.node()
                os.makedirs(os.path.join(fabric, name, "x"))  # unlink(2) fails: a directory
                a = (pid, log, fabric)
                self.drive([a])
                (r, out, err), = self.finish([self.suspend(a, 1024, timeout_ms=2000)])
                if r == 0:
                    self.resume(a)  # (let the rank go before failing)
                self.assertNotEqual(r, 0, out)
                self.assertIn("%s/%s: " % (fabric, name), out)
                self.assertIn("a previous memory vote file cannot be removed", out)
                self.assertEqual(self.commands(log), [])  # nothing held, nothing released

    def test_usage_over_the_limit_is_no_headroom(self):
        a = self.node(current=9 * GIB)
        self.drive([a])
        (r, out, err), = self.finish([self.suspend(a, 1024)])
        self.assertNotEqual(r, 0, out)
        self.assertEqual(self.vote_of(a), ["refuse", "1024", "0"])
        self.assertIn("over the container's 0 MiB headroom", out)

    def test_unknown_memory_votes_unknown(self):
        a = self.node()
        self.drive([a])
        (r, out, err), = self.finish([self.suspend(a, "na")])
        self.assertEqual(r, 0, out + err)
        self.assertIn("voting unknown", out)
        self.assertEqual(self.vote_of(a), ["unknown", "-1", "-2"])
        self.resume(a)

    def test_usage(self):
        for args in (["--memory-vote", "1000", "suspend", "1"],
                     ["--timeout-ms", "1000", "--fabric-map", self.tmp, "--memory-vote", "1000", "resume", "1"],
                     ["--timeout-ms", "1000", "--fabric-map", self.tmp, "--memory-vote", "0", "suspend", "1"]):
            r = subprocess.run([self.tool, *args], capture_output=True, text=True, timeout=30)
            self.assertNotEqual(r.returncode, 0, args)
            self.assertIn("--memory-vote", r.stderr)


if __name__ == "__main__":
    unittest.main()
