#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An NCCL without NCCL_IBVERBS_LIB still gets libnvsnap_ibv.

NCCL reads NCCL_IBVERBS_LIB from 2.30.7; an older one dlopens
"libibverbs.so", then "libibverbs.so.1", by name. Its RDMA devices then
open outside libnvsnap_ibv, and "quiesce" refuses the capture ("RDMA
device file(s) open ... outside NCCL's verbs library"). With the variable
naming libnvsnap_ibv.so, the library sends NCCL's dlopen of either name to
it.

No NIC, no root: the library is built with GPUSHARE_RDMA_DIR naming a
temporary directory whose files stand for /dev/infiniband's. A fake system
libibverbs.so.1 and a fake libnvsnap_ibv.so each open a device file in
ibv_open_device (IBVERBS_1.1); a fake NCCL (it defines ncclGetVersion)
loads its verbs as NCCL 2.29 does and opens a device. The test checks that

  * NCCL's device then opens through libnvsnap_ibv, and "quiesce" passes
    with it (it refused before);
  * libnvsnap_ibv's own dlopen of libibverbs.so.1 gets the system's, not
    itself;
  * NCCL keeps the system's verbs, and the process runs on, when the
    library cannot be loaded (and "quiesce" refuses, as before), when the
    variable is unset, names another library or is a bare name, and for a
    global load;
  * a library that is not NCCL (TensorPipe-like) loading libibverbs.so.1
    keeps the system's;
  * NCCL keeps its own load when only its RUNPATH finds the system's
    verbs, which libnvsnap_ibv could not load, and a redirect that fails
    leaves no verbs loaded for NCCL's own call to find instead;
  * every other dlopen still searches its caller's RUNPATH (the library
    hands the call on as a tail call);
  * callers ld.so loaded at startup (DT_NEEDED), NCCL or not, run on;
  * libnvsnap_ibv wraps the verbs NCCL would have loaded (a private copy
    in NCCL's RUNPATH over the distro's);
  * a preload after this library that hooks dlopen still sees every call.

Run: python3 -I tests/gpushare/host/test_ibverbs_dlopen.py
(CUDA_INC names the directory with cuda.h; default /usr/local/cuda/include.)
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_rdma_nccl import CUDA_INC, SRC, STUB, rdma_defines  # noqa: E402

# Both fakes: ibv_open_device opens IBDIR/uverbs0 and keeps it;
# fake_name tells which one a caller got.
SYSTEM = r"""
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#ifndef FAKE_NAME
#define FAKE_NAME "system"
#endif
static int fd = -1;
const char *fake_name(void) { return FAKE_NAME; }
void *ibv_open_device(void *dev)
{
    char p[512];
    (void)dev;
    snprintf(p, sizeof(p), "%s/uverbs0", getenv("IBDIR"));
    fd = open(p, O_RDWR | O_CLOEXEC);
    return fd < 0 ? NULL : &fd;
}
"""
SYSTEM_MAP = "IBVERBS_1.1 { global: ibv_open_device; fake_name; local: *; };\n"

# libnvsnap_ibv: loads the real verbs by name, as load_real does; its
# device file is NCCL's (nvsnap_ibv_fds), and "release" closes it.
NVSNAP_IBV = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static int fd = -1;
static const char *real = "none";
const char *fake_name(void) { return "nvsnap"; }
const char *shim_real(void) { return real; }
void *ibv_open_device(void *dev)
{
    char p[512];
    (void)dev;
    const char *rl = getenv("NVSNAP_IBV_REAL_LIB");
    void *h = dlopen(rl && *rl ? rl : "libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
    const char *(*name)(void) = h ? (const char *(*)(void))dlsym(h, "fake_name") : NULL;
    real = name ? name() : "none";
    if (!h) return NULL;  /* no real verbs: no device, as load_real */
    snprintf(p, sizeof(p), "%s/uverbs0", getenv("IBDIR"));
    fd = open(p, O_RDWR | O_CLOEXEC);
    return fd < 0 ? NULL : &fd;
}
int nvsnap_ibv_fence(char *r, size_t n) { snprintf(r, n, "ok"); return 0; }
int nvsnap_ibv_suspend(char *r, size_t n) { if (fd >= 0) close(fd); fd = -1; snprintf(r, n, "ok"); return 0; }
int nvsnap_ibv_restore(char *r, size_t n) { snprintf(r, n, "ok"); return 0; }
int nvsnap_ibv_map(FILE *fp) { (void)fp; return 0; }
int nvsnap_ibv_connect(const char *p, char *r, size_t n) { (void)p; snprintf(r, n, "ok"); return 0; }
void nvsnap_ibv_open(void) {}
int nvsnap_ibv_count(void) { return fd >= 0; }
int nvsnap_ibv_doomed(void) { return 0; }
int nvsnap_ibv_doom_if_fenced(void) { return 0; }
int nvsnap_ibv_fds(int *fds, int max)
{
    if (fd < 0) return 0;
    if (max > 0) fds[0] = fd;
    return 1;
}
"""
NVSNAP_IBV_MAP = """IBVERBS_1.1 { global: ibv_open_device; fake_name; local: *; };
NVSNAP_IBV_1 {
  global: nvsnap_ibv_fence; nvsnap_ibv_suspend; nvsnap_ibv_restore; nvsnap_ibv_map; nvsnap_ibv_connect;
          nvsnap_ibv_open; nvsnap_ibv_count; nvsnap_ibv_fds; nvsnap_ibv_doomed; nvsnap_ibv_doom_if_fenced;
          shim_real;
};
"""

# NCCL 2.29 (src/misc/ibvsymbols.cc): dlopen "libibverbs.so", then
# "libibverbs.so.1", RTLD_NOW; dlvsym IBVERBS_1.1. GLOBAL: a global load.
NCCL = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
int ncclGetVersion(int *v) { *v = 22907; return 0; }
void nccl_init(void)
{
    int mode = RTLD_NOW | (getenv("GLOBAL") ? RTLD_GLOBAL : 0);
    void *h = getenv("ONLY_SO1") ? NULL : dlopen("libibverbs.so", mode);
    if (!h) h = dlopen("libibverbs.so.1", mode);
    if (!h) { printf("nccl=none\n"); return; }
    void *(*open_dev)(void *) = (void *(*)(void *))dlvsym(h, "ibv_open_device", "IBVERBS_1.1");
    const char *(*name)(void) = (const char *(*)(void))dlsym(h, "fake_name");
    const char *(*real)(void) = (const char *(*)(void))dlsym(h, "shim_real");
    int opened = open_dev && open_dev(NULL) != NULL;
    printf("nccl=%s opened=%d real=%s\n", name ? name() : "unknown", opened, real ? real() : "-");
}
"""

# Not NCCL: loads the verbs by name too (TensorPipe's ibv_lib.h).
OTHER = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
void other_init(void)
{
    void *h = dlopen("libibverbs.so.1", RTLD_LOCAL | RTLD_LAZY);
    const char *(*name)(void) = h ? (const char *(*)(void))dlsym(h, "fake_name") : NULL;
    printf("other=%s\n", name ? name() : "none");
}
"""

# Its dependency is found only through its RUNPATH.
RUNPATH = r"""
#include <dlfcn.h>
#include <stdio.h>
void runpath_init(void) { printf("runpath=%s\n", dlopen("libdep.so", RTLD_NOW) ? "found" : "missing"); }
"""

# A process loading the three, LD_PRELOADed with the library.
APP = r"""
#include <dlfcn.h>
#include <stdio.h>
static void run(const char *lib, const char *fn)
{
    void *h = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    void (*f)(void) = h ? (void (*)(void))dlsym(h, fn) : NULL;
    if (!f) { printf("%s: %s\n", lib, dlerror()); return; }
    f();
}
int main(int argc, char **argv)
{
    (void)argc;
    run(argv[1], "nccl_init");
    run(argv[2], "other_init");
    run(argv[3], "runpath_init");
    fflush(stdout);
    return 0;
}
"""

# Startup-linked (DT_NEEDED) callers: ld.so loads them, not dlopen.
LINKED = r"""
#include <stdio.h>
#ifdef WITH_NCCL
void nccl_init(void);
#endif
void other_init(void);
int main(void)
{
#ifdef WITH_NCCL
    nccl_init();
#endif
    other_init();
    fflush(stdout);
    return 0;
}
"""

# A later preload hooking the unversioned dlopen, as many tracers do.
HOOK = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
static int n;
void *dlopen(const char *file, int mode)
{
    static void *(*next)(const char *, int);
    if (!next) next = (void *(*)(const char *, int))dlsym(RTLD_NEXT, "dlopen");
    n++;
    return next(file, mode);
}
__attribute__((destructor)) static void fini(void) { printf("hook_calls=%d\n", n); fflush(stdout); }
"""

# The library's own quiesce check, in process: its dlopen exported (the
# dynamic list) so the fake NCCL's call reaches it, as when preloaded.
PROBE = r"""
#include "gpushare.c"

int main(int argc, char **argv)
{
    (void)argc;
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    void (*init)(void) = h ? (void (*)(void))dlsym(h, "nccl_init") : NULL;
    if (!init) { puts(dlerror()); return 3; }
    init();
    int o, m;
    int scanned = rdma_files(&o, &m, NULL, 1) == 0;
    printf("scanned=%d pause_open=%d pause_mapped=%d\n", scanned, o, m);
    char rep[GPUSHARE_REPLY_MAX];
    do_quiesce(rep, sizeof(rep));
    printf("quiesce_ok=%d\n", !strcmp(rep, "ok quiesced"));
    if (strcmp(rep, "ok quiesced")) fprintf(stderr, "quiesce: %s\n", rep);
    gate_open();
    ibv_unfence();
    return 0;
}
"""


class IbverbsDlopen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc and cuda.h (CUDA_INC)")
        cls.tmp = t = tempfile.mkdtemp()
        cls.ib = os.path.join(t, "ib")
        for d in ("ib", "sys", "rp", "lib"):
            os.mkdir(os.path.join(t, d))
        with open(os.path.join(cls.ib, "uverbs0"), "wb") as f:
            f.write(b"\0" * 4096)

        def write(name, text):
            path = os.path.join(t, name)
            with open(path, "w") as f:
                f.write(text)
            return path

        def cc(*args):
            subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", SRC, "-I", CUDA_INC,
                            *rdma_defines(cls.ib), *args], check=True)
        so = ("-shared", "-fPIC")
        cc(*so, "-o", os.path.join(t, "libcuda.so.1"), write("stub.c", STUB))
        cc(*so, "-Wl,-soname,libibverbs.so.1", "-Wl,--version-script=" + write("system.map", SYSTEM_MAP),
           "-o", os.path.join(t, "sys", "libibverbs.so.1"), write("system.c", SYSTEM))
        os.symlink("libibverbs.so.1", os.path.join(t, "sys", "libibverbs.so"))
        # Another system's verbs (same soname), named by path only.
        os.mkdir(os.path.join(t, "other"))
        cc(*so, "-DFAKE_NAME=\"other\"", "-Wl,-soname,libibverbs.so.1", "-Wl,--version-script=" +
           os.path.join(t, "system.map"), "-o", os.path.join(t, "other", "libibverbs.so.1"), os.path.join(t, "system.c"))
        # A name for the real verbs that only the sys directory has.
        os.symlink("libibverbs.so.1", os.path.join(t, "sys", "libibverbs-test.so.1"))
        cc(*so, "-Wl,-soname,libnvsnap_ibv.so", "-Wl,--version-script=" + write("nvsnap_ibv.map", NVSNAP_IBV_MAP),
           "-o", os.path.join(t, "lib", "libnvsnap_ibv.so"), write("nvsnap_ibv.c", NVSNAP_IBV), "-ldl")
        cc(*so, "-o", os.path.join(t, "libnccl.so.2"), write("nccl.c", NCCL), "-ldl")
        # An NCCL whose RUNPATH alone finds the system's verbs.
        os.mkdir(os.path.join(t, "rpnccl"))
        cc(*so, "-Wl,--enable-new-dtags,-rpath," + os.path.join(t, "sys"), "-o",
           os.path.join(t, "rpnccl", "libnccl.so.2"), os.path.join(t, "nccl.c"), "-ldl")
        cc(*so, "-o", os.path.join(t, "libother.so"), write("other.c", OTHER), "-ldl")
        # NCCL with a private verbs copy only its RUNPATH finds; the
        # distro's (ld.so.cache) is found by everyone else.
        os.mkdir(os.path.join(t, "priv"))
        cc(*so, "-DFAKE_NAME=\"private\"", "-Wl,-soname,libibverbs.so.1", "-Wl,--version-script=" +
           os.path.join(t, "system.map"), "-o", os.path.join(t, "priv", "libibverbs.so.1"), os.path.join(t, "system.c"))
        os.symlink("libibverbs.so.1", os.path.join(t, "priv", "libibverbs.so"))
        os.mkdir(os.path.join(t, "privnccl"))
        cc(*so, "-Wl,--enable-new-dtags,-rpath," + os.path.join(t, "priv"), "-o",
           os.path.join(t, "privnccl", "libnccl.so.2"), os.path.join(t, "nccl.c"), "-ldl")
        write("linked.c", LINKED)
        cc("-DWITH_NCCL", "-o", os.path.join(t, "linked_nccl"), os.path.join(t, "linked.c"),
           os.path.join(t, "libnccl.so.2"), os.path.join(t, "libother.so"))
        cc("-o", os.path.join(t, "linked_other"), os.path.join(t, "linked.c"), os.path.join(t, "libother.so"))
        cc(*so, "-o", os.path.join(t, "libhook.so"), write("hook.c", HOOK), "-ldl")
        cc(*so, "-o", os.path.join(t, "rp", "libdep.so"), write("dep.c", "int dep;\n"))
        cc(*so, "-Wl,--enable-new-dtags,-rpath," + os.path.join(t, "rp"), "-o", os.path.join(t, "librunpath.so"),
           write("runpath.c", RUNPATH), "-ldl")
        cc("-o", os.path.join(t, "app"), write("app.c", APP), "-ldl")
        # As the Makefile builds it.
        cc("-fpatchable-function-entry=4", *so, "-o", os.path.join(t, "libnvsnap_gpushare.so"),
           os.path.join(SRC, "gpushare.c"), "-ldl", "-lpthread")
        cc("-Wno-unused-function", "-Wl,--dynamic-list=" + write("probe.list", "{ dlopen; };\n"),
           "-o", os.path.join(t, "probe"), write("probe.c", PROBE), os.path.join(t, "libcuda.so.1"),
           "-Wl,-rpath," + t, "-ldl", "-lpthread")
        # The fake system verbs come first, as the system's would.
        cls.env = dict(os.environ, LD_LIBRARY_PATH="%s:%s" % (os.path.join(t, "sys"), t), IBDIR=cls.ib)
        cls.env.pop("NCCL_IBVERBS_LIB", None)
        cls.env.pop("NVSNAP_IBV_REAL_LIB", None)
        cls.ours = os.path.join(t, "lib", "libnvsnap_ibv.so")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_prog(self, argv, verbs_lib, preload, **env):
        e = dict(self.env, **env)
        if verbs_lib is not None:
            e["NCCL_IBVERBS_LIB"] = verbs_lib
        if preload:
            e["LD_PRELOAD"] = os.path.join(self.tmp, "libnvsnap_gpushare.so")
        p = subprocess.run(argv, capture_output=True, text=True, timeout=60, env=e)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        out = {}
        for line in p.stdout.split("\n"):
            for kv in line.split():
                k, _, v = kv.partition("=")
                out[k] = v
        return out, p.stderr

    def app(self, verbs_lib, preload=True, **env):
        t = self.tmp
        return self.run_prog([os.path.join(t, "app"), os.path.join(t, "libnccl.so.2"),
                              os.path.join(t, "libother.so"), os.path.join(t, "librunpath.so")],
                             verbs_lib, preload, **env)

    def probe(self, verbs_lib):
        return self.run_prog([os.path.join(self.tmp, "probe"), os.path.join(self.tmp, "libnccl.so.2")],
                             verbs_lib, False)[0]

    def test_nccl_gets_the_verbs_library(self):
        out, err = self.app(self.ours)
        self.assertEqual((out["nccl"], out["opened"]), ("nvsnap", "1"),
                         "NCCL's dlopen of libibverbs did not get NCCL_IBVERBS_LIB: %s %s" % (out, err))
        self.assertEqual(out["real"], "system", "libnvsnap_ibv's own dlopen of the real verbs was redirected: %s" % out)
        self.assertIn("loaded %s (NCCL_IBVERBS_LIB)" % self.ours, err)

    def test_quiesce_passes_with_nccls_devices(self):
        out = self.probe(self.ours)
        self.assertEqual((out["nccl"], out["opened"]), ("nvsnap", "1"), out)
        self.assertEqual((out["scanned"], out["pause_open"], out["pause_mapped"]), ("1", "0", "0"), out)
        self.assertEqual(out["quiesce_ok"], "1", out)

    def test_missing_library_keeps_the_systems_verbs(self):
        missing = os.path.join(self.tmp, "gone", "libnvsnap_ibv.so")
        out, err = self.app(missing)
        self.assertEqual((out["nccl"], out["opened"]), ("system", "1"), out)
        self.assertEqual((out["other"], out["runpath"]), ("system", "found"), out)
        self.assertIn("cannot load %s" % missing, err)
        # And the capture is refused, as without the redirect.
        out = self.probe(missing)
        self.assertEqual((out["nccl"], out["pause_open"], out["quiesce_ok"]), ("system", "1", "0"), out)

    def test_left_alone_without_our_library(self):
        # Unset, another library named, a global load: as without nvsnap.
        base, _ = self.app(None, preload=False)
        self.assertEqual((base["nccl"], base["other"], base["runpath"]), ("system", "system", "found"), base)
        # A bare name is searched from the library's RUNPATH, not NCCL's:
        # left alone too, even where it would resolve (LD_LIBRARY_PATH).
        for lib, env in ((None, {}), (os.path.join(self.tmp, "sys", "libibverbs.so.1"), {}),
                         (self.ours, {"GLOBAL": "1"}),
                         ("libnvsnap_ibv.so", {"LD_LIBRARY_PATH": self.env["LD_LIBRARY_PATH"] + ":" +
                                               os.path.dirname(self.ours)})):
            out, err = self.app(lib, **env)
            self.assertEqual(out, base, "%s %s: %s %s" % (lib, env, out, err))
            self.assertNotIn("NCCL's dlopen", err)

    def test_verbs_only_nccls_runpath_finds_are_kept(self):
        # libnvsnap_ibv could not load them from its own search path: NCCL
        # must keep its own load, which still finds them. The real verbs go
        # by a name only the sys directory has (NVSNAP_IBV_REAL_LIB, which
        # load_real honours), so a system libibverbs cannot stand in.
        t = self.tmp
        out, err = self.run_prog([os.path.join(t, "app"), os.path.join(t, "rpnccl", "libnccl.so.2"),
                                  os.path.join(t, "libother.so"), os.path.join(t, "librunpath.so")],
                                 self.ours, True, LD_LIBRARY_PATH=t, NVSNAP_IBV_REAL_LIB="libibverbs-test.so.1")
        self.assertEqual((out["nccl"], out["opened"]), ("system", "1"),
                         "NCCL lost the verbs only its RUNPATH finds: %s %s" % (out, err))
        self.assertIn("cannot load the real verbs", err)

    def test_a_failed_redirect_leaves_no_verbs_loaded(self):
        # The real verbs load (another copy, by path), the library does not:
        # NCCL's own call must still find the copy its RUNPATH has, not the
        # one loaded for the library (a loaded soname matches first).
        t = self.tmp
        out, err = self.run_prog([os.path.join(t, "app"), os.path.join(t, "rpnccl", "libnccl.so.2"),
                                  os.path.join(t, "libother.so"), os.path.join(t, "librunpath.so")],
                                 os.path.join(t, "gone", "libnvsnap_ibv.so"), True, LD_LIBRARY_PATH=t, ONLY_SO1="1",
                                 NVSNAP_IBV_REAL_LIB=os.path.join(t, "other", "libibverbs.so.1"))
        self.assertEqual((out["nccl"], out["opened"]), ("system", "1"),
                         "NCCL got the verbs loaded for a redirect that failed: %s %s" % (out, err))
        self.assertIn("cannot load %s" % os.path.join(t, "gone", "libnvsnap_ibv.so"), err)

    def test_startup_linked_callers(self):
        # ld.so loaded these (DT_NEEDED): asking whether one is NCCL must
        # not crash it, NCCL or not.
        for exe, want in (("linked_other", {"other": "system"}),
                          ("linked_nccl", {"other": "system", "nccl": "nvsnap", "opened": "1", "real": "system"})):
            out, err = self.run_prog([os.path.join(self.tmp, exe)], self.ours, True)
            self.assertEqual({k: out.get(k) for k in want}, want, "%s: %s %s" % (exe, out, err))

    def test_redirect_loads_the_verbs_nccl_would_have(self):
        # NCCL's RUNPATH has a private copy; the distro's comes from the
        # cache. Without nvsnap NCCL gets the private one; libnvsnap_ibv must
        # wrap that one, not the distro's.
        t = self.tmp
        argv = [os.path.join(t, "app"), os.path.join(t, "privnccl", "libnccl.so.2"),
                os.path.join(t, "libother.so"), os.path.join(t, "librunpath.so")]
        base, _ = self.run_prog(argv, None, False, LD_LIBRARY_PATH=t)
        self.assertEqual((base["nccl"], base["opened"]), ("private", "1"), base)
        out, err = self.run_prog(argv, self.ours, True, LD_LIBRARY_PATH=t)
        self.assertEqual((out["nccl"], out["opened"], out["real"]), ("nvsnap", "1", "private"),
                         "the redirect wrapped other verbs than NCCL would have loaded: %s %s" % (out, err))

    def test_later_dlopen_interposers_still_see_every_call(self):
        # A preload after this library hooking dlopen sees the same calls
        # as without it (redirection unset, and enabled).
        hook = os.path.join(self.tmp, "libhook.so")
        gs = os.path.join(self.tmp, "libnvsnap_gpushare.so")
        base, _ = self.app(None, preload=False, LD_PRELOAD=hook)
        self.assertGreater(int(base["hook_calls"]), 0, base)
        out, err = self.app(None, preload=False, LD_PRELOAD=gs + ":" + hook)
        self.assertEqual(out["hook_calls"], base["hook_calls"], "a later dlopen hook lost calls: %s %s" % (out, err))
        self.assertEqual((out["nccl"], out["other"], out["runpath"]), ("system", "system", "found"), out)

    def test_other_users_of_verbs_keep_the_systems(self):
        out, _ = self.app(self.ours)
        self.assertEqual(out["other"], "system", "a library that is not NCCL got libnvsnap_ibv: %s" % out)

    def test_other_dlopens_search_their_callers_runpath(self):
        out, err = self.app(self.ours)
        self.assertEqual(out["runpath"], "found", "a dlopen lost its caller's RUNPATH: %s %s" % (out, err))


if __name__ == "__main__":
    unittest.main(verbosity=2)
