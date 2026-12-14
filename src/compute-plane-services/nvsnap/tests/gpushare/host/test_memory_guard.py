#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""suspend refuses a checkpoint that would not fit in the container's memory.

After "release", the driver checkpoint copies the GPU memory the processes
still hold into their host memory. When that is more than the container's
memory limit leaves (less a 2 GiB margin), the copy gets the container
OOM-killed, so the tool refuses once the processes are locked, before the
checkpoint: it rolls back (the workload runs as before) and says "refused:
the checkpoint would copy ...".

No GPU: the fake rank of test_sync_open answers the control socket, a stub
libnvidia-ml.so.1 reports the rank's GPU memory, and the tool is built to
read its cgroup files from a directory the test writes. The test checks that

  * a checkpoint over the headroom is refused, after release and the lock
    and before any checkpoint, and the rank is unlocked, loaded, remapped
    and resumed again;
  * one that fits goes on, and the tool says how much it copies;
  * when NVML does not report the memory, the guard says it did not check
    and the suspend goes on;
  * page cache (the file LRUs: memory.stat active_file + inactive_file)
    counts as headroom: the kernel drops it before it OOM-kills; tmpfs and
    mlocked pages are not on them and do not count, also when locked tmpfs
    pages show in both shmem and unevictable;
  * cache and usage read at different moments make the headroom err low:
    cache reclaimed and refilled between the reads is not counted as room;
  * NVML listing none of the pids (another pid namespace) is unknown, not 0;
  * the guard after release measures once the processes are locked, so an
    allocation through a path the shim does not hold (cuMemAllocPitch),
    made after the vote or landing just before the lock, is counted;
  * with --fabric-map it refuses too: a session of one member rolls back as
    on one node; with more members, or none said (DIR/members), and no
    --memory-vote, it neither checkpoints nor rolls back (a rollback would
    wait on peer handles that peers which suspended never send) and asks
    to be replaced;
  * before any release ("plan"): GPU memory held less what release saves
    over the headroom is refused with nothing released, in a --fabric-map
    session of any size too, after a "busy" vote; one that fits goes on;
    a library without "plan" leaves the check to after release; without
    --store the host allocations release copies count too.

Run: python3 -I tests/gpushare/host/test_memory_guard.py
(CUDA_INC names the directory with cuda.h and nvml.h; default /usr/local/cuda/include.)
"""

import itertools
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
from test_sync_open import CUDA_INC, RANK, SRC, STUB, Driver, write_atomic  # noqa: E402

GIB = 1 << 30

# One GPU; the process NVML_STUB_PID uses NVML_STUB_MIB MiB ("na": not reported).
NVML = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <nvml.h>
nvmlReturn_t nvmlInit_v2(void) { return NVML_SUCCESS; }
nvmlReturn_t nvmlShutdown(void) { return NVML_SUCCESS; }
nvmlReturn_t nvmlDeviceGetCount_v2(unsigned *n) { *n = 1; return NVML_SUCCESS; }
nvmlReturn_t nvmlDeviceGetHandleByIndex_v2(unsigned i, nvmlDevice_t *d) { (void)i; *d = (nvmlDevice_t)1; return NVML_SUCCESS; }
nvmlReturn_t nvmlDeviceGetComputeRunningProcesses_v3(nvmlDevice_t d, unsigned *n, nvmlProcessInfo_t *p)
{
    (void)d;
    const char *mib = getenv("NVML_STUB_MIB");
    /* MiB the fake rank has freed at "release" (NVML_STUB_FREED, a file it writes). */
    unsigned long long freed = 0;
    FILE *f = getenv("NVML_STUB_FREED") ? fopen(getenv("NVML_STUB_FREED"), "r") : NULL;
    if (f) { if (fscanf(f, "%llu", &freed) != 1) freed = 0; fclose(f); }
    /* MiB the process allocated through a path the shim does not hold
     * (cuMemAllocPitch, say) since the test wrote NVML_STUB_GROWN. */
    unsigned long long grown = 0;
    f = getenv("NVML_STUB_GROWN") ? fopen(getenv("NVML_STUB_GROWN"), "r") : NULL;
    if (f) { if (fscanf(f, "%llu", &grown) != 1) grown = 0; fclose(f); }
    memset(&p[0], 0, sizeof(p[0]));
    p[0].pid = atoi(getenv("NVML_STUB_PID"));
    p[0].usedGpuMemory = !strcmp(mib, "na") ? NVML_VALUE_NOT_AVAILABLE : (strtoull(mib, NULL, 10) - freed + grown) << 20;
    *n = 1;
    return NVML_SUCCESS;
}
"""


class RetryOnce(Driver):
    """A driver that answers "retry" to the node's first vote, then "go"."""

    def run(self):
        first = None
        handed = False
        while not self.stop.is_set():
            out = self.read("out")  # as Driver: a node that went on gets its fabric map back
            if out is not None and not handed:
                write_atomic(os.path.join(self.fabric, "in"), out)
                handed = True
            q = self.read("q")
            if q:
                attempt = q.split()[0]
                if first is None:
                    first = attempt
                    write_atomic(os.path.join(self.fabric, "d"), "%s retry\n" % attempt)
                elif attempt != first:
                    write_atomic(os.path.join(self.fabric, "d"), "%s go\n" % attempt)
            time.sleep(0.02)


class GrowDriver(Driver):
    """A Driver that, before it answers the quiesce vote "go", has the
    process allocate MiB more GPU memory through a path the shim does not
    hold (cuMemAllocPitch on a Blackwell GPU took 128 MiB after a
    zero-byte plan): NVML's figure grows (NVML_STUB_GROWN) after the plan
    and before release, whenever the holder acts on "go"."""

    def __init__(self, fabric, grown, mib):
        super().__init__(fabric, None)
        self.grown, self.mib = grown, mib

    def run(self):
        voted = handed = False
        while not self.stop.is_set():
            q = self.read("q")
            if q and not voted:
                write_atomic(self.grown, "%d\n" % self.mib)
                write_atomic(os.path.join(self.fabric, "d"), "%s go\n" % q.split()[0])
                voted = True
            out = self.read("out")
            if out is not None and not handed:
                write_atomic(os.path.join(self.fabric, "in"), out)
                handed = True
            time.sleep(0.02)


class MemoryGuard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(CUDA_INC, "nvml.h")):
            raise unittest.SkipTest("needs gcc, cuda.h and nvml.h (CUDA_INC)")
        try:
            with open("/proc/sys/kernel/yama/ptrace_scope") as f:
                if int(f.read()) > 1:
                    raise unittest.SkipTest("Yama ptrace_scope above 1: the holder cannot freeze the fake rank")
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

    def setUp(self):
        self.start_rank()

    def start_rank(self, *mode):
        d = tempfile.mkdtemp(dir=self.tmp)
        self.log = os.path.join(d, "rank.log")
        p = subprocess.Popen([sys.executable, "-I", "-c", RANK, self.log, *mode], stdout=subprocess.PIPE, text=True)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.assertEqual(p.stdout.readline().strip(), "ready")
        self.pid = p.pid

    def limit(self, max_, current, file=0, shmem=0, unevictable=0, lru=None):
        """lru: the file LRU pages (active_file + inactive_file); by default
        what file holds besides shmem and mlocked pages."""
        if lru is None:
            lru = max(file - shmem - unevictable, 0)
        """The rank's cgroup, as the tool will find it."""
        with open("/proc/%d/cgroup" % self.pid) as f:
            path = [l.strip()[3:] for l in f if l.startswith("0::")][0]
        d = self.cg + path
        os.makedirs(d, exist_ok=True)
        for name in ("memory.max", "memory.current", "memory.stat"):  # a FIFO left by serve() too
            if os.path.lexists(os.path.join(d, name)):
                os.unlink(os.path.join(d, name))
        for name, v in (("memory.max", max_), ("memory.current", current)):
            with open(os.path.join(d, name), "w") as f:
                f.write("%s\n" % v)
        with open(os.path.join(d, "memory.stat"), "w") as f:
            f.write("anon %d\nfile %d\nkernel 0\nshmem %d\nfile_mapped 0\nactive_file %d\ninactive_file %d\n"
                    "unevictable %d\n" % (current - file, file, shmem, lru // 2, lru - lru // 2, unevictable))

    def tool_run(self, mib, *args, nvml_pid=None, env=None):
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, NVML_STUB_PID=str(nvml_pid or self.pid), NVML_STUB_MIB=str(mib),
                   NVML_STUB_FREED=self.log + ".freed", NVML_STUB_GROWN=self.log + ".grown", **(env or {}))
        return subprocess.run([self.tool, *args, str(self.pid)], env=env, capture_output=True, text=True, timeout=60)

    def commands(self):
        with open(self.log) as f:
            return [l.rstrip("\n").split(" ", 1)[1] for l in f]

    def refused(self, mib, *args):
        s = self.tool_run(mib, *args, "suspend")
        if s.returncode == 0:  # not refused: let the holder go before failing
            self.tool_run(mib, "resume")
        self.assertNotEqual(s.returncode, 0, s.stdout)
        return s

    def suspend_and_resume(self, mib, *args):
        s = self.tool_run(mib, *args, "suspend")
        self.assertEqual(s.returncode, 0, s.stdout + s.stderr)
        r = self.tool_run(mib, "resume")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return s

    def test_refuses_a_checkpoint_over_the_headroom(self):
        self.limit(8 * GIB, 1 * GIB)
        s = self.refused(10240)
        self.assertIn("refused: the checkpoint would copy 10240 MiB of GPU memory into host memory, over the "
                      "container's 7168 MiB headroom (less a 2048 MiB margin)", s.stdout)
        # Measured once locked (no allocation can land after it), then unlocked.
        self.assertNotIn("checkpoint=", s.stdout)
        self.assertIn("unlock=CUDA_SUCCESS", s.stdout)
        # Rolled back: the rank runs as before.
        cmds = [c.split(" ")[0] for c in self.commands()]
        after = [c for c in cmds[cmds.index("release") + 1:] if c in ("load", "remap", "resume")]
        self.assertEqual(after, ["load", "remap", "resume"], cmds)

    def test_the_margin_counts(self):
        self.limit(8 * GIB, 1 * GIB)
        s = self.refused(6 * 1024)  # 6 GiB + 2 GiB margin > 7 GiB
        self.assertIn("refused:", s.stdout)

    def test_a_checkpoint_that_fits_goes_on(self):
        self.limit(8 * GIB, 1 * GIB)
        s = self.suspend_and_resume(1024)
        self.assertIn("memory guard: checkpoint copies 1024 MiB into host memory; 7168 MiB headroom "
                      "(0 MiB of it page cache)", s.stdout)

    def test_page_cache_counts_as_headroom(self):
        self.limit(8 * GIB, 8 * GIB - (256 << 20), file=6 * GIB)  # near the limit, mostly cache
        s = self.suspend_and_resume(2048)
        self.assertIn("memory guard: checkpoint copies 2048 MiB into host memory; 6400 MiB headroom "
                      "(6144 MiB of it page cache)", s.stdout)

    def test_tmpfs_pages_are_not_headroom(self):
        self.limit(8 * GIB, 8 * GIB - (256 << 20), file=6 * GIB, shmem=6 * GIB)
        s = self.refused(2048)
        self.assertIn("over the container's 256 MiB headroom", s.stdout)

    def test_mlocked_pages_are_not_headroom(self):
        self.limit(8 * GIB, 8 * GIB - (256 << 20), file=6 * GIB, unevictable=6 * GIB)
        s = self.refused(2048)
        self.assertIn("over the container's 256 MiB headroom", s.stdout)

    def test_locked_tmpfs_pages_are_not_taken_off_twice(self):
        # Locked /dev/shm pages count in shmem and in unevictable (a vLLM
        # worker with 600 GB of locked shared memory); the page cache next to
        # them still counts.
        self.limit(16 * GIB, 16 * GIB - (256 << 20), file=9 * GIB, shmem=6 * GIB, unevictable=6 * GIB, lru=3 * GIB)
        s = self.suspend_and_resume(512)
        self.assertIn("memory guard: checkpoint copies 512 MiB into host memory; 3328 MiB headroom "
                      "(3072 MiB of it page cache)", s.stdout)

    def serve(self, name, values):
        """Make the rank's cgroup file name a FIFO that answers each read
        with the next of values, as a file the kernel changes between reads,
        then with the last one (the file settles)."""
        with open("/proc/%d/cgroup" % self.pid) as f:
            path = os.path.join(self.cg + [l.strip()[3:] for l in f if l.startswith("0::")][0], name)
        os.unlink(path)
        os.mkfifo(path)

        # Opening a FIFO to write returns at once while a reader still has
        # it open, so a reopen of the same FIFO can hand the next value to
        # the reader of the last one, which closes it unread, and the next
        # read then waits for a writer that has gone. Once a reader has this
        # FIFO open, a fresh one replaces it at the path, for the next read.
        def feed():
            for v in itertools.chain(values, itertools.repeat(values[-1])):
                with open(path, "w") as f:
                    staging = "%s.%s" % (path, os.urandom(8).hex())
                    os.mkfifo(staging)
                    os.rename(staging, path)
                    f.write(v)
        threading.Thread(target=feed, daemon=True).start()

    def test_cache_reclaimed_and_refilled_between_reads_is_not_room(self):
        # 8 GiB limit, 4 GiB anon: the cache (4 GiB) is reclaimed before the
        # first usage read and refilled before the second cache read.
        self.limit(8 * GIB, 8 * GIB, file=4 * GIB)
        stat = "anon %d\nfile %d\nactive_file %d\ninactive_file %d\n" % (4 * GIB, 4 * GIB, 2 * GIB, 2 * GIB)
        self.serve("memory.stat", [stat, stat])
        self.serve("memory.current", ["%d\n" % (4 * GIB), "%d\n" % (8 * GIB)])
        s = self.refused(3072)
        self.assertIn("refused: the checkpoint would copy 3072 MiB of GPU memory into host memory, over the "
                      "container's 4096 MiB headroom", s.stdout)

    def test_nvml_listing_none_of_the_pids_is_not_checked(self):
        self.limit(8 * GIB, 1 * GIB)
        s = self.tool_run(10240, "suspend", nvml_pid=1)  # NVML's pids are another namespace's
        if s.returncode == 0:
            self.tool_run(10240, "resume", nvml_pid=1)
        self.assertEqual(s.returncode, 0, s.stdout + s.stderr)
        self.assertIn("memory guard: NVML lists none of the pids (another pid namespace?); not checked", s.stdout)

    def fabric_suspend(self, members):
        """Suspend over the headroom with --fabric-map; members: DIR/members (None: absent)."""
        self.limit(8 * GIB, 1 * GIB)
        fabric = self.fabric = tempfile.mkdtemp(dir=self.tmp)
        if members is not None:
            with open(os.path.join(fabric, "members"), "w") as f:
                f.write("%d\n" % members)
        driver = Driver(fabric, None)
        driver.start()
        self.addCleanup(driver.stop.set)
        s = self.tool_run(10240, "--timeout-ms", "10000", "--fabric-map", fabric, "suspend")
        if s.returncode == 0:
            self.tool_run(10240, "resume")
        return s

    def test_a_multi_node_suspend_over_the_headroom_is_refused_and_not_rolled_back(self):
        """Without --memory-vote the other nodes were not asked and go on:
        no checkpoint (the copy would get the container OOM-killed), no
        rollback (its remap would wait on handles they never send), and the
        line the agent reads as a source left suspended (replace it)."""
        for members in (2, None):
            self.start_rank()
            s = self.fabric_suspend(members)
            self.assertNotEqual(s.returncode, 0, s.stdout)
            self.assertIn("refused: the checkpoint would copy 10240 MiB of GPU memory into host memory", s.stdout)
            self.assertNotIn("checkpoint=", s.stdout)
            self.assertIn("suspend failed and so did the rollback", s.stdout)  # gpushare.go suspendRollbackFailed
            cmds = [c.split(" ")[0] for c in self.commands()]
            self.assertEqual([c for c in cmds[cmds.index("release") + 1:] if c in ("load", "remap", "resume")], [])

    def test_a_one_member_fabric_session_is_refused(self):
        # A group capture's only GPU pod: its rollback waits on no peer.
        s = self.fabric_suspend(1)
        if s.returncode == 0:
            self.fail("not refused:\n" + s.stdout)
        self.assertIn("refused: the checkpoint would copy 10240 MiB", s.stdout)
        self.assertNotIn("checkpoint=", s.stdout)
        self.assertIn("unlock=CUDA_SUCCESS", s.stdout)

    def store(self):
        """--store and --ckpt-dir: release saves to a chunk store, not host memory."""
        d = tempfile.mkdtemp(dir=self.tmp)
        return ["--store", os.path.join(d, "store"), "--ckpt-dir", d]

    def test_refused_before_release_when_what_release_leaves_does_not_fit(self):
        self.start_rank("plan=1024")  # release saves 1 GiB of the 10 GiB held
        self.limit(8 * GIB, 1 * GIB)
        s = self.refused(10240, *self.store())
        self.assertIn("refused: the checkpoint would copy 9216 MiB of GPU memory into host memory, over the "
                      "container's 7168 MiB headroom (less a 2048 MiB margin): 10240 MiB held, 1024 MiB saved to "
                      "the store by release; nothing released", s.stdout)
        cmds = [c.split(" ")[0] for c in self.commands()]
        self.assertNotIn("release", cmds)
        self.assertEqual(cmds[-1], "resume", cmds)

    def test_goes_on_when_release_saves_enough(self):
        self.start_rank("plan=9216")
        self.limit(8 * GIB, 1 * GIB)
        s = self.suspend_and_resume(10240, *self.store())
        self.assertIn("memory plan: checkpoint will copy 1024 MiB into host memory (10240 MiB held, 9216 MiB "
                      "saved to the store by release); 7168 MiB headroom", s.stdout)
        self.assertIn("memory guard: checkpoint copies 1024 MiB into host memory", s.stdout)
        self.assertIn("checkpoint=", s.stdout)

    def test_saves_kept_in_host_memory_count_without_a_store(self):
        # Without --store, release keeps what it saves in host memory: 9 GiB
        # saved there and 1 GiB copied by the driver do not fit 7 GiB.
        self.start_rank("plan=9216")
        self.limit(8 * GIB, 1 * GIB)
        s = self.refused(10240)
        self.assertIn("refused: the checkpoint would copy 10240 MiB of GPU memory into host memory, over the "
                      "container's 7168 MiB headroom (less a 2048 MiB margin): 10240 MiB held, 9216 MiB kept in "
                      "host memory by release (no --store); nothing released", s.stdout)
        self.assertNotIn("release", [c.split(" ")[0] for c in self.commands()])

    def test_host_allocations_release_copies_count_without_a_store(self):
        # Without --store, release copies a host (HOST_NUMA) allocation it
        # saves into host memory before freeing it; NVML does not count it.
        # 4 GiB held and 2 GiB of host allocations do not fit 7 GiB less
        # the margin. Before, the plan let release run and its copy failed
        # with CUDA_ERROR_OUT_OF_MEMORY part way (invariant 11).
        self.start_rank("plan=4096:2048")
        self.limit(8 * GIB, 1 * GIB)
        s = self.refused(4096)
        self.assertIn("memory plan: release copies 2048 MiB of host allocations into host memory (no --store)",
                      s.stdout)
        self.assertIn("refused: the checkpoint would copy 6144 MiB", s.stdout)
        self.assertNotIn("release", [c.split(" ")[0] for c in self.commands()])

    def test_host_allocations_do_not_count_with_a_store(self):
        # With --store they go to the store through a small staging buffer.
        self.start_rank("plan=4096:2048")
        self.limit(8 * GIB, 1 * GIB)
        s = self.suspend_and_resume(4096, *self.store())
        self.assertIn("memory plan: checkpoint will copy 0 MiB into host memory", s.stdout)

    def test_a_busy_plan_reply_does_not_let_release_run(self):
        # The library is too busy to answer "plan" once: the attempt counts
        # as a busy quiesce and is made again, and the plan then refuses.
        self.start_rank("plan=busy,0")
        self.limit(8 * GIB, 1 * GIB)
        s = self.refused(10240)
        self.assertIn("memory plan: pid %d is busy; quiescing again" % self.pid, s.stdout)
        self.assertIn("refused: the checkpoint would copy 10240 MiB", s.stdout)
        self.assertIn("nothing released", s.stdout)
        verbs = [c.split(" ")[0] for c in self.commands()]
        self.assertNotIn("release", verbs)
        # The busy plan led to a fresh quiesce before the next plan.
        plans = [i for i, v in enumerate(verbs) if v == "plan"]
        self.assertGreaterEqual(len(plans), 2, verbs)
        self.assertIn("quiesce", verbs[plans[0] + 1:plans[1]], verbs)

    def test_plan_is_checked_again_after_a_retried_vote(self):
        # Round 1: release would save 9 GiB of 10, so it fits; the driver
        # answers "retry". Before round 2 the process allocated memory
        # release cannot save: the plan must be made again and refuse.
        self.start_rank("plan=9216,0")
        self.limit(8 * GIB, 1 * GIB)
        fabric = tempfile.mkdtemp(dir=self.tmp)
        with open(os.path.join(fabric, "members"), "w") as f:
            f.write("2\n")
        driver = RetryOnce(fabric, None)
        driver.start()
        self.addCleanup(driver.stop.set)
        s = self.tool_run(10240, *self.store(), "--timeout-ms", "10000", "--fabric-map", fabric, "suspend")
        if s.returncode == 0:
            self.tool_run(10240, "resume")
            self.fail("not refused:\n" + s.stdout)
        self.assertIn("memory plan: checkpoint will copy 1024 MiB", s.stdout)
        self.assertIn("refused: the checkpoint would copy 10240 MiB", s.stdout)
        self.assertNotIn("release", [c.split(" ")[0] for c in self.commands()])

    def test_a_multi_node_suspend_is_refused_before_release(self):
        # Nothing is released yet: the node votes "busy" (no "go" can count
        # it) and gives up; the driver aborts the other nodes.
        self.start_rank("plan=0")
        s = self.fabric_suspend(11)
        if s.returncode == 0:
            self.fail("not refused:\n" + s.stdout)
        self.assertIn("refused: the checkpoint would copy 10240 MiB", s.stdout)
        self.assertIn("nothing released", s.stdout)
        self.assertNotIn("release", [c.split(" ")[0] for c in self.commands()])
        with open(os.path.join(self.fabric, "q")) as f:
            self.assertEqual(f.read().split()[1], "busy")

    def test_a_busy_pid_after_an_older_library_still_counts_as_busy(self):
        # Every pid is asked: an older library listed first must not hide
        # a busy pid after it (the answer depended on pid order).
        self.start_rank()
        old = self.pid
        self.start_rank("plan=busy,0")
        busy = self.pid
        self.limit(8 * GIB, 1 * GIB)
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, NVML_STUB_PID=str(old), NVML_STUB_MIB="10240",
                   NVML_STUB_FREED=self.log + ".freed")
        run = lambda cmd: subprocess.run([self.tool, cmd, str(old), str(busy)], env=env, capture_output=True,
                                         text=True, timeout=60)
        s = run("suspend")
        if s.returncode == 0:
            run("resume")
        self.assertIn("memory plan: pid %d is busy; quiescing again" % busy, s.stdout,
                      "a busy pid after an older library was never asked for its plan:\n" + s.stdout)

    def test_an_allocation_after_the_vote_is_counted_before_the_checkpoint(self):
        """The 13th review's sequence: every node votes on a zero-byte plan
        that fits, then the process allocates through an allocator the shim
        does not hold, before release. The checkpoint would now copy more
        than the headroom: the suspend must refuse, never checkpoint."""
        self.start_rank("plan=0")
        self.limit(8 * GIB, 1 * GIB)
        fabric = tempfile.mkdtemp(dir=self.tmp)
        with open(os.path.join(fabric, "members"), "w") as f:
            f.write("2\n")
        driver = GrowDriver(fabric, self.log + ".grown", 9216)
        driver.start()
        self.addCleanup(driver.stop.set)
        s = self.tool_run(1024, "--timeout-ms", "10000", "--fabric-map", fabric, "suspend")
        if s.returncode == 0:
            self.tool_run(10240, "resume")
        self.assertIn("memory plan: checkpoint will copy 1024 MiB", s.stdout)  # the vote passed
        self.assertNotEqual(s.returncode, 0, s.stdout)
        self.assertNotIn("checkpoint=", s.stdout)
        self.assertIn("refused: the checkpoint would copy 10240 MiB of GPU memory into host memory", s.stdout)

    def test_an_allocation_that_lands_before_the_lock_is_counted(self):
        """One node: an allocation the shim does not hold completes between
        release and the lock. The guard must see it: it measures once the
        processes are locked, then rolls back (unlock, load, remap, resume)."""
        self.limit(8 * GIB, 1 * GIB)
        s = self.tool_run(1024, "suspend", env={"STUB_GROW_AT_LOCK": "9216"})
        if s.returncode == 0:
            self.tool_run(10240, "resume")
        self.assertNotEqual(s.returncode, 0, s.stdout)
        self.assertNotIn("checkpoint=", s.stdout)
        self.assertIn("refused: the checkpoint would copy 10240 MiB of GPU memory into host memory", s.stdout)
        self.assertIn("unlock=CUDA_SUCCESS", s.stdout)
        cmds = [c.split(" ")[0] for c in self.commands()]
        after = [c for c in cmds[cmds.index("release") + 1:] if c in ("load", "remap", "resume")]
        self.assertEqual(after, ["load", "remap", "resume"], cmds)

    def test_a_library_without_plan_is_checked_after_release(self):
        self.limit(8 * GIB, 1 * GIB)
        s = self.refused(10240)
        self.assertIn("library predates \"plan\"; checked after release", s.stdout)
        self.assertIn("refused: the checkpoint would copy 10240 MiB of GPU memory into host memory, over the "
                      "container's 7168 MiB headroom (less a 2048 MiB margin)\n", s.stdout)

    def test_no_limit_goes_on(self):
        self.limit("max", 1 * GIB)
        s = self.suspend_and_resume(10240)
        self.assertIn("memory guard: checkpoint copies 10240 MiB into host memory; no memory limit", s.stdout)

    def test_unknown_gpu_memory_is_not_checked(self):
        self.limit(8 * GIB, 1 * GIB)
        s = self.suspend_and_resume("na")
        self.assertIn("memory guard: NVML does not report pid %d's GPU memory; not checked" % self.pid, s.stdout)


if __name__ == "__main__":
    unittest.main()
