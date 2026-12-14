#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A log line of the gpushare libraries never kills the workload.

The libraries log to the process's stderr. When that is a pipe whose
reader has gone (a log collector that exited, say), a write raises SIGPIPE,
and its default action ends the process. No GPU: a probe program includes
gpushare.c (or nvsnap_ibv.c) against a stub driver, with SIGPIPE at its
default action, and its stderr a pipe whose reader is gone. (The control
thread blocks SIGPIPE already; this is about application threads, which log
from the wrappers.) The test checks that

  * a log line from an application thread to a dead stderr neither kills
    the process nor leaves a SIGPIPE pending on that thread, and a SIGPIPE
    already pending there stays pending;
  * the signal mask of the thread that logged is the same afterwards, and
    SIGPIPE keeps its default action, for the application's own writes;
  * the same holds for libnvsnap_ibv's log lines.

Run: python3 -I tests/gpushare/host/test_log_sigpipe.py
(CUDA_INC names the directory with cuda.h; default /usr/local/cuda/include.
IBV_INC the one with infiniband/verbs.h; default /usr/include.)
"""

import os
import shutil
import signal
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "../../../docker/agent/gpushare"))
CUDA_INC = os.environ.get("CUDA_INC", "/usr/local/cuda/include")
IBV_INC = os.environ.get("IBV_INC", "/usr/include")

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

static int sigpipe_pending(void)
{
    sigset_t p;
    sigpending(&p);
    return sigismember(&p, SIGPIPE);
}

static int sigpipe_blocked(void)
{
    sigset_t m;
    pthread_sigmask(SIG_SETMASK, NULL, &m);
    return sigismember(&m, SIGPIPE);
}

int main(int argc, char **argv)
{
    if (argc > 1 && !strcmp(argv[1], "applog")) {
        /* stderr's reader is gone (the test closed it). */
        logf_("one line to a dead stderr");
        printf("alive=1 pending=%d blocked=%d\n", sigpipe_pending(), sigpipe_blocked());
        fflush(stdout);
        /* A SIGPIPE the application had pending stays pending. */
        sigset_t s;
        sigemptyset(&s);
        sigaddset(&s, SIGPIPE);
        pthread_sigmask(SIG_BLOCK, &s, NULL);
        pthread_kill(pthread_self(), SIGPIPE);
        logf_("another line to a dead stderr");
        printf("kept_pending=%d still_blocked=%d\n", sigpipe_pending(), sigpipe_blocked());
        fflush(stdout);
        /* Consume it, unblock, and show the application's own write to
         * the dead pipe still gets the default action. */
        int sig;
        sigwait(&s, &sig);
        pthread_sigmask(SIG_UNBLOCK, &s, NULL);
        ssize_t __attribute__((unused)) w = write(2, "x", 1);
        printf("app_write_survived=1\n");
        return 0;
    }
    return 2;
}
"""

IBV_PROBE = r"""
#include "nvsnap_ibv.c"
#include <signal.h>

int main(void)
{
    logf_("one line to a dead stderr");
    sigset_t p, m;
    sigpending(&p);
    pthread_sigmask(SIG_SETMASK, NULL, &m);
    printf("alive=1 pending=%d blocked=%d\n", sigismember(&p, SIGPIPE), sigismember(&m, SIGPIPE));
    return 0;
}
"""


def kv(out):
    return dict(x.split("=", 1) for line in out.split("\n") for x in line.split() if "=" in x)


def dead_stderr_run(exe, *args):
    """Run EXE with stderr a pipe whose reader is already closed."""
    r, w = os.pipe()
    os.close(r)
    try:
        return subprocess.run([exe, *args], stderr=w, stdout=subprocess.PIPE, text=True, timeout=60)
    finally:
        os.close(w)


class LogSigpipe(unittest.TestCase):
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

    def test_app_thread_log_to_dead_stderr(self):
        p = dead_stderr_run(os.path.join(self.tmp, "probe"), "applog")
        out = kv(p.stdout)
        self.assertEqual(out.get("alive"), "1", "a log line killed the process (status %s)" % p.returncode)
        self.assertEqual(out.get("pending"), "0", "the log left a SIGPIPE pending: " + p.stdout)
        self.assertEqual(out.get("blocked"), "0", "the log left SIGPIPE blocked: " + p.stdout)
        self.assertEqual(out.get("kept_pending"), "1", "the log took the application's SIGPIPE: " + p.stdout)
        self.assertEqual(out.get("still_blocked"), "1", p.stdout)
        # The application's own write to the dead pipe still gets SIGPIPE's
        # default action: the library changed nothing process-wide.
        self.assertNotIn("app_write_survived", out, p.stdout)
        self.assertEqual(p.returncode, -signal.SIGPIPE, p.stdout)

    def test_ibv_log_to_dead_stderr(self):
        if not os.path.exists(os.path.join(IBV_INC, "infiniband", "verbs.h")):
            self.skipTest("needs the verbs headers (IBV_INC)")
        with open(os.path.join(self.tmp, "ibv_probe.c"), "w") as f:
            f.write(IBV_PROBE)
        exe = os.path.join(self.tmp, "ibv_probe")
        subprocess.run(["gcc", "-O2", "-I", SRC, "-I", IBV_INC, "-I", CUDA_INC, "-o", exe,
                        os.path.join(self.tmp, "ibv_probe.c"), "-ldl", "-lpthread"], check=True)
        p = dead_stderr_run(exe)
        out = kv(p.stdout)
        self.assertEqual(out.get("alive"), "1", "a log line killed the process (status %s)" % p.returncode)
        self.assertEqual(out.get("pending"), "0", p.stdout)
        self.assertEqual(out.get("blocked"), "0", p.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
