#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
""""release" answers, and the worker lives, when stderr's reader is gone.

"release" always logs one line on what it leaves to the driver checkpoint.
If stderr is a pipe whose reader closed after "quiesce", that write fails
with EPIPE and raises SIGPIPE, whose default action ends the process. The
control thread, which serves "release", blocks SIGPIPE (wc_thread_init),
so the signal stays pending on that thread and is never delivered. No GPU:
a probe program includes gpushare.c against a stub driver, with SIGPIPE at
its default action; the test is the tool on its control socket. It checks
that the worker replies "ok released" and is still alive afterwards.

Run: python3 -I tests/gpushare/host/test_release_dead_stderr.py
(CUDA_INC names the directory with cuda.h; default /usr/local/cuda/include.)
"""

import os
import shutil
import socket
import subprocess
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "../../../docker/agent/gpushare"))
CUDA_INC = os.environ.get("CUDA_INC", "/usr/local/cuda/include")

STUB = r"""
typedef int CUresult;
CUresult cuInit(unsigned f) { (void)f; return 0; }
CUresult cuGetErrorName(CUresult r, const char **s) { (void)r; *s = "stub"; return 0; }
CUresult cuGetErrorString(CUresult r, const char **s) { (void)r; *s = "stub"; return 0; }
CUresult cuDeviceGetCount(int *n) { *n = 1; return 0; }
CUresult cuDevicePrimaryCtxGetState(int d, unsigned *f, int *a) { (void)d; *f = 0; *a = 1; return 0; }
CUresult cuDevicePrimaryCtxRetain(void **c, int d) { (void)d; *c = (void *)1; return 0; }
CUresult cuDevicePrimaryCtxRelease(int d) { (void)d; return 0; }
CUresult cuCtxPushCurrent(void *c) { (void)c; return 0; }
CUresult cuCtxPopCurrent(void **c) { *c = (void *)1; return 0; }
CUresult cuCtxSynchronize(void) { return 0; }
"""

PROBE = r"""
#include "gpushare.c"

int main(void)
{
    /* The control thread serves the test, as in a workload. */
    start_ctl();
    printf("ready\n");
    fflush(stdout);
    for (;;) pause();
}
"""


def request(pid, cmd, timeout=30):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    s.settimeout(timeout)
    try:
        s.connect("\0nvsnap-gpushare.%d" % pid)
        s.send(cmd.encode() + b"\0")
        return s.recv(4096).rstrip(b"\0").decode()
    finally:
        s.close()


class ReleaseDeadStderr(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc and cuda.h (CUDA_INC)")
        cls.tmp = tempfile.mkdtemp()
        for name, text in (("stub.c", STUB), ("probe.c", PROBE)):
            with open(os.path.join(cls.tmp, name), "w") as f:
                f.write(text)
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", os.path.join(cls.tmp, "libcuda.so.1"),
                        os.path.join(cls.tmp, "stub.c")], check=True)
        subprocess.run(["gcc", "-O2", "-I", SRC, "-I", CUDA_INC, "-o", os.path.join(cls.tmp, "probe"),
                        os.path.join(cls.tmp, "probe.c"), os.path.join(cls.tmp, "libcuda.so.1"),
                        "-Wl,-rpath," + cls.tmp, "-ldl", "-lpthread"], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_release_answers_after_stderr_reader_closes(self):
        # The worker logs to a pipe; its reader goes away after "quiesce";
        # "release" (which logs) must still answer, and the worker live.
        r, w = os.pipe()
        p = subprocess.Popen([os.path.join(self.tmp, "probe")], stdout=subprocess.PIPE, stderr=w, text=True)
        os.close(w)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(lambda: p.poll() is None and p.kill())
        self.assertEqual(p.stdout.readline().strip(), "ready")
        q = request(p.pid, "quiesce")
        self.assertTrue(q.startswith("ok"), q)
        os.close(r)
        try:
            rep = request(p.pid, "release")
        except OSError as e:
            time.sleep(0.2)
            self.fail("no reply to release (%s); worker exit status %s" % (e, p.poll()))
        self.assertTrue(rep.startswith("ok released"), rep)
        time.sleep(0.2)
        self.assertIsNone(p.poll(), "the worker died after release: status %s" % p.returncode)


if __name__ == "__main__":
    unittest.main(verbosity=2)
