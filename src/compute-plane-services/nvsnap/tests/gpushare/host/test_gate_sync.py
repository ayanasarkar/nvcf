#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The launch gate and GPU drain checks in libnvsnap_gpushare.

No GPU: a probe program includes gpushare.c and calls its gate and sync
functions directly, against a stub driver whose cuCtxSynchronize takes
SYNC_MS and counts its calls. The test checks that

  * a "step" permit a held launch has not taken yet counts as busy, and
    quiesce takes it back, so that launch cannot pass the gate afterwards;
  * a permit taken between the drain check's reads still counts as busy;
  * a drain check ("poll") uses a synchronization that finished between
    two polls, instead of discarding it and reporting busy forever;
  * quiesce never uses a synchronization that finished, or started, before
    it was called;
  * a quiesce that finds the GPU busy while launches are held keeps them
    held (the ranks are catching up), and opens the gates otherwise;
  * a held resume with a lease ("resume hold lease") keeps the gates
    closed while its sender lives, and opens them once it exits, also when
    it was gone before the library took the lease;
  * when the process that sent "hold" exits, the gates open again, also
    when the state lock is busy at that moment (retried until it is free),
    and also after a "resume" from it that failed, or an "open" that found
    nothing to open;
  * synchronous allocations (cuMemAlloc, cuMemCreate) wait at the memory
    gate, so the memory "plan" measured after "quiesce" still holds at
    "release"; so do cuMemMap, cuMemUnmap and cuMemRetainAllocationHandle,
    which change which allocations "release" may drop; and a call already
    past the memory gate when "quiesce" starts finishes (it takes the state
    lock, which quiesce does not hold while it drains the gates);
  * "plan" counts each physical allocation once, and only when "release"
    drops every live mapping of it and every reference to it: an alias
    mapped at a second address through a retained handle keeps the backing
    resident (an import of its own export does not: "release" drops it);
    host (HOST_NUMA) allocations "release" saves are reported apart, as
    its second number;
  * a batched copy (CUDA 12 and 13 entry points) waits at the memory gate,
    and a lookup through cuGetProcAddress gets the wrapper of the version
    and stream it asked for, even at an address no exported name has.

Run: python3 -I tests/gpushare/host/test_gate_sync.py
(CUDA_INC names the directory with cuda.h; default /usr/local/cuda/include.)
"""

import os
import shutil
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "../../../docker/agent/gpushare"))
CUDA_INC = os.environ.get("CUDA_INC", "/usr/local/cuda/include")

STUB = r"""
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
typedef int CUresult;
int stub_syncs;
CUresult cuInit(unsigned f) { (void)f; return 0; }
CUresult cuGetErrorName(CUresult r, const char **s) { (void)r; *s = "stub"; return 0; }
CUresult cuDeviceGetCount(int *n) { *n = 1; return 0; }
CUresult cuDevicePrimaryCtxGetState(int d, unsigned *f, int *a) { (void)d; *f = 0; *a = 1; return 0; }
CUresult cuDevicePrimaryCtxRetain(void **c, int d) { (void)d; *c = (void *)1; return 0; }
CUresult cuDevicePrimaryCtxRelease(int d) { (void)d; return 0; }
CUresult cuCtxPushCurrent(void *c) { (void)c; return 0; }
CUresult cuCtxPopCurrent(void **c) { *c = (void *)1; return 0; }
/* The names cuda.h maps these to (push_dev_ctx, pop_ctx). */
CUresult cuCtxPushCurrent_v2(void *c) { (void)c; return 0; }
CUresult cuCtxPopCurrent_v2(void **c) { *c = (void *)1; return 0; }
CUresult cuDevicePrimaryCtxRelease_v2(int d) { (void)d; return 0; }
int stub_allocs;
CUresult cuMemAlloc_v2(unsigned long long *d, size_t n)
{ (void)n; *d = 0x1000; __atomic_add_fetch(&stub_allocs, 1, __ATOMIC_SEQ_CST); return 0; }
/* Each handle's references, as the driver counts them: cuMemCreate makes
 * one, cuMemRetainAllocationHandle adds one, cuMemRelease takes one.
 * stub_over_released counts releases of a handle with none left. */
int stub_refs[512], stub_over_released;
unsigned long long stub_over_h;
CUresult cuMemCreate(unsigned long long *h, size_t n, const void *p, unsigned long long f)
{
    (void)n; (void)p; (void)f;
    *h = 7 + __atomic_fetch_add(&stub_allocs, 1, __ATOMIC_SEQ_CST);
    if (*h < 512) stub_refs[*h] = 1;
    return 0;
}
/* Mapping calls fail unless stub_map_ok, so the probe's bookkeeping and
 * control thread stay out of the gate test, which counts calls that reach
 * the driver. With stub_map_ok they succeed, and a retain returns the
 * handle mapped at the address, as the driver does. */
int stub_maps, stub_map_ok;
static unsigned long long map_va[64], map_h[64];
static int n_map;
CUresult cuMemMap(unsigned long long va, size_t n, size_t o, unsigned long long h, unsigned long long f)
{
    (void)n; (void)o; (void)f;
    __atomic_add_fetch(&stub_maps, 1, __ATOMIC_SEQ_CST);
    if (!stub_map_ok || n_map == 64) return 1;
    map_va[n_map] = va; map_h[n_map++] = h;
    return 0;
}
CUresult cuMemUnmap(unsigned long long va, size_t n)
{
    (void)n;
    __atomic_add_fetch(&stub_maps, 1, __ATOMIC_SEQ_CST);
    if (!stub_map_ok) return 1;
    for (int i = 0; i < n_map; i++) if (map_va[i] == va) map_va[i] = 0;
    return 0;
}
/* stub_retain77: every retain returns handle 0x77, staying in the driver
 * (stub_in_retain = 1) until stub_retain_go, at most 5 s. */
int stub_retain77, stub_in_retain, stub_retain_go;
CUresult cuMemRetainAllocationHandle(unsigned long long *h, void *a)
{
    __atomic_add_fetch(&stub_maps, 1, __ATOMIC_SEQ_CST);
    if (stub_retain77) {
        *h = 0x77;
        __atomic_store_n(&stub_in_retain, 1, __ATOMIC_SEQ_CST);
        for (int i = 0; i < 5000 && !__atomic_load_n(&stub_retain_go, __ATOMIC_SEQ_CST); i++) usleep(1000);
        return 0;
    }
    for (int i = n_map - 1; stub_map_ok && i >= 0; i--)
        if (map_va[i] == (unsigned long long)a) {
            *h = map_h[i];
            if (*h < 512) stub_refs[*h]++;
            return 0;
        }
    return 1;
}
/* stub_release_fail: refuse that many releases (CUDA_ERROR_INVALID_VALUE),
 * taking no reference. stub_last_rel: the handle the last release named. */
int stub_release_fail;
unsigned long long stub_last_rel;
CUresult cuMemRelease(unsigned long long h)
{
    stub_last_rel = h;
    if (stub_release_fail > 0) { stub_release_fail--; return 1; }
    if (h < 512 && --stub_refs[h] < 0) { stub_over_released++; stub_over_h = h; }
    return 0;
}
int stub_exports;  /* refused: the probes need only that the call reached the driver */
CUresult cuMemExportToShareableHandle(void *sh, unsigned long long h, int t, unsigned long long f)
{ (void)sh; (void)h; (void)t; (void)f; __atomic_add_fetch(&stub_exports, 1, __ATOMIC_SEQ_CST); return 801; }
int stub_noaccess;  /* no location has access yet (granted later) */
CUresult cuMemGetAccess(unsigned long long *f, const void *l, unsigned long long va)
{ (void)l; (void)va; *f = stub_noaccess ? 0 : 3; return 0; }  /* CU_MEM_ACCESS_FLAGS_PROT_READWRITE */
CUresult cuMemcpyDtoH_v2(void *d, unsigned long long s, size_t n) { (void)d; (void)s; (void)n; return 0; }
CUresult cuMemcpyHtoD_v2(unsigned long long d, const void *s, size_t n) { (void)d; (void)s; (void)n; return 0; }
/* What replace_alloc needs besides the mapping calls. */
CUresult cuMemcpyDtoD_v2(unsigned long long d, unsigned long long s, size_t n) { (void)d; (void)s; (void)n; return 0; }
CUresult cuMemAddressFree(unsigned long long va, size_t n) { (void)va; (void)n; return 0; }
/* What alloc_sync needs to back a cuMemAlloc of 2 MiB or more with cuMem. */
CUresult cuCtxGetDevice(int *d) { *d = 0; return 0; }
CUresult cuMemGetAllocationGranularity(size_t *g, const void *p, int o) { (void)p; (void)o; *g = 2 << 20; return 0; }
static unsigned long long next_va = 0x40000000ULL;
CUresult cuMemAddressReserve(unsigned long long *va, size_t n, size_t al, unsigned long long a, unsigned long long f)
{ (void)al; (void)a; (void)f; *va = __atomic_fetch_add(&next_va, n + (2 << 20), __ATOMIC_SEQ_CST); return 0; }
CUresult cuMemSetAccess(unsigned long long va, size_t n, const void *d, size_t c) { (void)va; (void)n; (void)d; (void)c; return 0; }
/* Device memory: CUmemAllocationProp's location.type (the probe checks
 * the offset) is CU_MEM_LOCATION_TYPE_DEVICE. */
unsigned long long stub_numa_h;  /* this handle is HOST_NUMA memory (location.type 3) */
int stub_props_fail;  /* the property query fails (CUDA_ERROR_INVALID_VALUE) */
CUresult cuMemGetAllocationPropertiesFromHandle(int *p, unsigned long long h)
{ if (stub_props_fail) return 1; memset(p, 0, 4 * sizeof(int)); p[2] = h && h == stub_numa_h ? 3 : 1; return 0; }
int stub_batches;
CUresult cuMemcpyBatchAsync(void) { __atomic_add_fetch(&stub_batches, 1, __ATOMIC_SEQ_CST); return 0; }
CUresult cuMemcpyBatchAsync_v2(void) { __atomic_add_fetch(&stub_batches, 1, __ATOMIC_SEQ_CST); return 0; }
/* An entry point at an address no exported name has, as a driver may
 * return from cuGetProcAddress. */
static CUresult unexported(void) { __atomic_add_fetch(&stub_batches, 1, __ATOMIC_SEQ_CST); return 0; }
CUresult cuGetProcAddress_v2(const char *s, void **p, int v, unsigned long long f, void *q)
{ (void)s; (void)v; (void)f; (void)q; *p = (void *)unexported; return 0; }
CUresult cuCtxSynchronize(void)
{
    const char *e = getenv("SYNC_MS");
    usleep((e ? atoi(e) : 0) * 1000);
    __atomic_add_fetch(&stub_syncs, 1, __ATOMIC_SEQ_CST);
    return 0;
}
"""

PROBE = r"""
#define _GNU_SOURCE  /* as gpushare.c: its headers come after this one */
#include <pthread.h>
/* Runs once, on the next lock of gate_mu: what another thread did just
 * before the lock was taken. */
static void (*on_gate_lock)(void);
/* Set on a thread whose next lock of the state lock (mu) first waits for
 * mu_lock_after (see mapquiesce). */
static __thread int probe_mu_wait;
static int (*mu_lock_after)(void);
static int probe_at_mu;
static int probe_lock(pthread_mutex_t *m);
#define pthread_mutex_lock(m) probe_lock(m)
/* FAIL_PIDFD: pidfd_open fails (EMFILE), so no lease can be taken. */
#include <errno.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>
#ifndef SYS_pidfd_open
#define SYS_pidfd_open 434
#endif
static int probe_pidfd_open(pid_t pid)
{
    if (getenv("FAIL_PIDFD")) { errno = EMFILE; return -1; }
    return (int)syscall(SYS_pidfd_open, pid, 0);
}
#define GPUSHARE_PIDFD_OPEN(pid) probe_pidfd_open(pid)
#include "gpushare.c"
#undef pthread_mutex_lock
#include <sys/wait.h>

static int probe_lock(pthread_mutex_t *m)
{
    void (*f)(void) = m == &gate_mu ? on_gate_lock : NULL;
    if (f) on_gate_lock = NULL, f();
    if (m == &mu && probe_mu_wait) {
        probe_mu_wait = 0;
        __atomic_store_n(&probe_at_mu, 1, __ATOMIC_SEQ_CST);
        for (int i = 0; i < 5000 && !mu_lock_after(); i++) usleep(1000);
    }
    return pthread_mutex_lock(m);
}
/* What gate_enter does for a held launch let through by "step". */
static void take_permit(void) { lgate.pass--; __atomic_add_fetch(&lgate.inflight, 1, __ATOMIC_SEQ_CST); }
static int closed(struct gate *g) { return __atomic_load_n(&g->closed, __ATOMIC_SEQ_CST); }
/* Wait until n threads wait at gate g; none within 5 s fails the probe:
 * a check of the closed gate that ran before its waiter got there would
 * pass without testing it. */
static void wait_waiting(struct gate *g, int n)
{
    for (int i = 0; i < 5000; i++) {
        pthread_mutex_lock(&gate_mu);
        int w = g->waiting;
        pthread_mutex_unlock(&gate_mu);
        if (w >= n) return;
        usleep(1000);
    }
    printf("no_waiter=1\n");
    exit(9);
}

extern int stub_syncs, stub_batches;
static void *waiter(void *arg) { gate_enter(&lgate); gate_exit(&lgate); *(int *)arg = 1; return NULL; }
static CUresult (*batch_fn)(CUdeviceptr *, CUdeviceptr *, size_t *, size_t, CUmemcpyAttributes *, size_t *,
                            size_t, size_t *, CUstream);
static void *batcher(void *arg) { (void)arg; batch_fn(NULL, NULL, NULL, 0, NULL, NULL, 0, NULL, NULL); return NULL; }
extern int stub_allocs;
static void *allocator(void *arg)
{
    CUdeviceptr d = 0;
    w_alloc(&d, 4096);  /* under VMM_MIN: the driver's cuMemAlloc */
    return arg;
}
static void *creator(void *arg)
{
    CUmemGenericAllocationHandle h = 0;
    CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                              .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
    w_mem_create(&h, 2 << 20, &p, 0);
    return arg;
}

extern int stub_maps, stub_map_ok, stub_refs[512], stub_over_released;
extern unsigned long long stub_over_h;
/* "release" then "load" of the app's shared allocations, as do_release and
 * do_load run them (mu held; "release" turns on handle virtualization). */
static void cycle(void)
{
    int nx = 0;
    size_t nb = 0;
    char rep[256] = "";
    pthread_mutex_lock(&mu);
    virt = 1;
    CUresult r = xdrop_save_all(&nx, &nb);
    if (r == CUDA_SUCCESS) r = xdrop_load_all(&nx, &nb, rep, sizeof(rep));
    pthread_mutex_unlock(&mu);
    if (r != CUDA_SUCCESS) { printf("cycle_failed=%d %s\n", r, rep); exit(3); }
}
_Static_assert(offsetof(CUmemAllocationProp, location.type) == 2 * sizeof(int) &&
               CU_MEM_LOCATION_TYPE_DEVICE == 1 && sizeof(CUmemAllocationProp) >= 4 * sizeof(int),
               "the stub cuMemGetAllocationPropertiesFromHandle writes the first 4 ints, location.type at int 2");
/* This process's Python, as do_py finds it (dlsym RTLD_DEFAULT: the probe
 * is linked -rdynamic), on only for "ctl_wired". The code it runs retains
 * a handle through the wrapper, as UCX's memory registration does when
 * NIXL resumes on the control thread. */
static int py_on, py_retained;
int Py_IsInitialized(void) { return py_on; }
int PyGILState_Ensure(void) { return 0; }
void PyGILState_Release(int g) { (void)g; }
int PyRun_SimpleString(const char *code)
{
    (void)code;
    CUmemGenericAllocationHandle h = 0;
    (void)w_retain(&h, (void *)0x200000);
    __atomic_store_n(&py_retained, 1, __ATOMIC_SEQ_CST);
    return 0;
}
static void *nixl_resume(void *arg)
{
    char rep[256] = "";
    (void)arg;
    request(getpid(), "nixl resume", -1, rep, sizeof(rep), NULL);
    return NULL;
}
/* A wrapped call on the control thread: it opens the gates, so it must
 * never wait at one (*arg set once it returned). */
static void *ctl_retainer(void *arg)
{
    ctl_thread = 1;  /* as ctl_main */
    CUmemGenericAllocationHandle h = 0;
    (void)w_retain(&h, (void *)0x200000);
    __atomic_store_n((int *)arg, 1, __ATOMIC_SEQ_CST);
    return NULL;
}
static void *mapper(void *arg) { (void)w_map(0x200000, 2 << 20, 0, 7, 0); return arg; }
/* An app thread's cuMemMap that is past the memory gate and reaches for the
 * state lock only once "quiesce" has started closing the gates. */
static int quiesce_closing(void) { return __atomic_load_n(&lgate.closed, __ATOMIC_SEQ_CST); }
static void *gated_mapper(void *arg)
{
    probe_mu_wait = 1;
    mu_lock_after = quiesce_closing;
    (void)w_map(0x200000, 2 << 20, 0, 7, 0);
    return arg;
}
static void *unmapper(void *arg) { (void)w_unmap(0x200000, 2 << 20); return arg; }
static int released_done;
/* cuMemRelease as an app gets it: through the lookup the shim answers. */
static CUresult (*looked_up_release)(unsigned long long);
static void *releaser(void *arg)
{
    (void)looked_up_release(7);
    __atomic_store_n(&released_done, 1, __ATOMIC_SEQ_CST);
    return arg;
}
static void *exporter(void *arg)
{
    int fd = -1;
    (void)w_export(&fd, 7, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
    return arg;
}
static void *retainer(void *arg)
{
    CUmemGenericAllocationHandle h = 0;
    (void)w_retain(&h, (void *)0x200000);
    return arg;
}

extern int stub_retain77, stub_in_retain, stub_retain_go;
static int c_done, c_eligible;
static void *race_retainer(void *arg)
{
    CUmemGenericAllocationHandle h;
    w_retain(&h, (void *)(uintptr_t)0x100000);
    (void)arg;
    return NULL;
}
static void *race_releaser(void *arg) { w_release(0x77); __atomic_store_n((int *)arg, 1, __ATOMIC_SEQ_CST); return NULL; }
static void *save_check(void *arg)
{
    (void)arg;
    pthread_mutex_lock(&mu);
    c_eligible = xd_eligible(0);
    pthread_mutex_unlock(&mu);
    __atomic_store_n(&c_done, 1, __ATOMIC_SEQ_CST);
    return NULL;
}
/* An unshared allocation at va (mu not held): the index of its mapping. */
static int lmap_at(CUdeviceptr va)
{
    int k = 0;
    while (k < n_lmaps && lmaps[k].va != va) k++;
    return k < n_lmaps ? k : -1;
}

int main(int argc, char **argv)
{
    CUresult r;
    char rep[256];
    if (argc > 1 && !strcmp(argv[1], "permit")) {
        /* A "step" permit not taken yet (the waiter has not run). */
        lgate.closed = 1;
        lgate.pass = 1;
        printf("drained=%d\n", drained(50, &r));
        do_quiesce(rep, sizeof(rep));
        printf("quiesce=%s pass=%d\n", rep[0] ? rep : "ok", lgate.pass);
        int passed = 0;
        pthread_t t;
        pthread_create(&t, NULL, waiter, &passed);
        wait_waiting(&lgate, 1);
        usleep(50000);
        printf("passed_after_quiesce=%d\n", __atomic_load_n(&passed, __ATOMIC_SEQ_CST));
        gate_open();
        pthread_join(t, NULL);
        printf("passed_after_open=%d\n", passed);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "permitrace")) {
        /* The held launch takes a "step" permit between the drain check's
         * read of the launches in flight and its read of the permit. */
        lgate.closed = 1;
        lgate.pass = 1;
        on_gate_lock = take_permit;
        int d = drained(50, &r);
        printf("drained=%d inflight=%d\n", d, lgate.inflight);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "between")) {
        /* Polls 2 ms long, 10 ms apart; each sync takes SYNC_MS (5). */
        lgate.closed = 1;
        int idle = 0;
        for (int i = 0; i < 10; i++) {
            idle += drained(2, &r) == 1;
            usleep(10000);
        }
        printf("idle_polls=%d\n", idle);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "fresh")) {
        /* A poll's sync finishes and is not consumed; quiesce must sync
         * again after closing each gate. */
        lgate.closed = 1;
        drained(0, &r);
        usleep(20000);
        int before = __atomic_load_n(&stub_syncs, __ATOMIC_SEQ_CST);
        do_quiesce(rep, sizeof(rep));
        printf("quiesce=%s syncs=%d\n", rep[0] ? rep : "ok",
               __atomic_load_n(&stub_syncs, __ATOMIC_SEQ_CST) - before);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "busy")) {
        /* Each sync takes SYNC_MS (2500), longer than quiesce waits. */
        do_quiesce(rep, sizeof(rep));
        printf("unheld=%s:%d:%d\n", rep[0] == 'e' ? "busy" : "ok", lgate.closed, mgate.closed);
        do_hold(rep, sizeof(rep));
        do_quiesce(rep, sizeof(rep));
        printf("held=%s:%d:%d\n", rep[0] == 'e' ? "busy" : "ok", lgate.closed, mgate.closed);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "leasenotrelease")) {
        /* A child sends "hold", then a command that only starts like
         * "release" (unknown here), then exits: its lease must stand. */
        start_ctl();
        int up[2], down[2];
        if (pipe(up) || pipe(down)) return 3;
        pid_t c = fork();
        if (!c) {
            char b, r2[256] = "";
            int ok = request(getppid(), "hold", -1, rep, sizeof(rep), NULL) == 0 && !strcmp(rep, "ok held");
            request(getppid(), "release-status", -1, r2, sizeof(r2), NULL);
            ok = ok && !strcmp(r2, "err unknown command");
            if (write(up[1], ok ? "1" : "0", 1) != 1 || read(down[0], &b, 1) != 1) _exit(1);
            _exit(0);
        }
        char b = 0;
        if (read(up[0], &b, 1) != 1) return 4;
        printf("hold=%c closed_while_alive=%d\n", b, closed(&lgate));
        if (write(down[1], "x", 1) != 1) return 5;
        waitpid(c, NULL, 0);
        for (int i = 0; i < 300 && closed(&lgate); i++) usleep(10000);
        printf("closed_after_exit=%d\n", closed(&lgate));
        return 0;
    }
    if (argc > 1 && (!strcmp(argv[1], "lease") || !strcmp(argv[1], "leaseopen"))) {
        /* A child sends "hold" over the control socket, then exits.
         * leaseopen: it sends "open" before it exits, which finds nothing
         * a restore held ("ok not held") and opens nothing. */
        int open_ = !strcmp(argv[1], "leaseopen");
        start_ctl();
        int up[2], down[2];
        if (pipe(up) || pipe(down)) return 3;
        pid_t c = fork();
        if (!c) {
            char b;
            int ok = request(getppid(), "hold", -1, rep, sizeof(rep), NULL) == 0 && !strcmp(rep, "ok held");
            if (ok && open_) ok = request(getppid(), "open", -1, rep, sizeof(rep), NULL) == 0 && !strcmp(rep, "ok not held");
            if (write(up[1], ok ? "1" : "0", 1) != 1 || read(down[0], &b, 1) != 1) _exit(1);
            _exit(0);
        }
        char b = 0;
        if (read(up[0], &b, 1) != 1) return 4;
        usleep(300000);
        printf("hold=%c closed_while_alive=%d\n", b, closed(&lgate));
        if (write(down[1], "x", 1) != 1) return 5;
        waitpid(c, NULL, 0);
        for (int i = 0; i < 100 && closed(&lgate); i++) usleep(10000);
        printf("closed_after_exit=%d\n", closed(&lgate));
        return 0;
    }
    if (argc > 1 && (!strcmp(argv[1], "resumelease") || !strcmp(argv[1], "resumeleaseopen"))) {
        /* As after "resume hold" (--sync-open): the launches are held for an
         * "open" and no lease is left (release ended it). A child sends
         * "lease", then exits. resumeleaseopen: it sends "open" first, which
         * opens the gates and ends the lease; the gates are closed again
         * before it exits, and must stay closed. */
        int open_ = !strcmp(argv[1], "resumeleaseopen");
        start_ctl();
        hold_launches();
        held = 1;
        int up[2], down[2];
        if (pipe(up) || pipe(down)) return 3;
        pid_t c = fork();
        if (!c) {
            char b;
            int ok = request(getppid(), "lease", -1, rep, sizeof(rep), NULL) == 0 && !strcmp(rep, "ok leased");
            if (ok && open_) ok = request(getppid(), "open", -1, rep, sizeof(rep), NULL) == 0 && !strcmp(rep, "ok opened");
            if (write(up[1], ok ? "1" : "0", 1) != 1 || read(down[0], &b, 1) != 1) _exit(1);
            _exit(0);
        }
        char b = 0;
        if (read(up[0], &b, 1) != 1) return 4;
        if (open_) hold_launches();  /* a later hold of some other caller's */
        usleep(300000);
        printf("lease=%c closed_while_alive=%d\n", b, closed(&lgate));
        if (write(down[1], "x", 1) != 1) return 5;
        waitpid(c, NULL, 0);
        for (int i = 0; i < 100 && closed(&lgate); i++) usleep(10000);
        printf("closed_after_exit=%d\n", closed(&lgate));
        return 0;
    }
    if (argc > 1 && (!strcmp(argv[1], "nolease_resume") || !strcmp(argv[1], "nolease_lease") ||
                     !strcmp(argv[1], "nolease_hold"))) {
        /* No lease can be taken (FAIL_PIDFD). A sender asks for one with a
         * held resume, after one ("lease"), or with "hold". Whatever it
         * gets, the launches must not stay held with no lease. */
        const char *cmd = !strcmp(argv[1], "nolease_resume") ? "resume hold lease"
                        : !strcmp(argv[1], "nolease_lease") ? "lease" : "hold";
        start_ctl();
        if (strcmp(cmd, "hold")) hold_launches();
        if (!strcmp(cmd, "lease")) held = 1;  /* as after "resume hold" */
        int up[2], down[2];
        if (pipe(up) || pipe(down)) return 3;
        pid_t c = fork();
        if (!c) {
            char b, r[256] = "";
            request(getppid(), cmd, -1, r, sizeof(r), NULL);
            /* n: ok, but "no lease" (the launches went through); o: ok; e: err */
            char k = r[0] != 'o' ? 'e' : strstr(r, "no lease") ? 'n' : 'o';
            if (write(up[1], &k, 1) != 1 || read(down[0], &b, 1) != 1) _exit(1);
            _exit(0);
        }
        char k = 0;
        if (read(up[0], &k, 1) != 1) return 4;
        for (int i = 0; i < 300 && closed(&lgate); i++) usleep(10000);
        printf("reply=%c closed_while_alive=%d\n", k, closed(&lgate));
        if (write(down[1], "x", 1) != 1) return 5;
        waitpid(c, NULL, 0);
        return 0;
    }
    if (argc > 1 && (!strcmp(argv[1], "holdlease") || !strcmp(argv[1], "holdleasegone"))) {
        /* --sync-open's resume: one request resumes with the launches held
         * and takes the sender's lease. holdlease: the sender lives on
         * after the reply, then exits. holdleasegone: the sender is gone
         * (exited and reaped) before the library gets to its request (the
         * state lock is busy until then). Each way the gates open once
         * the sender is gone, and not before. */
        int gone = !strcmp(argv[1], "holdleasegone");
        start_ctl();
        hold_launches();
        if (gone) pthread_mutex_lock(&mu);
        int up[2], down[2];
        if (pipe(up) || pipe(down)) return 3;
        pid_t c = fork();
        if (!c) {
            char b;
            if (gone) {
                alarm(1);  /* dies waiting for the reply */
                request(getppid(), "resume hold lease", -1, rep, sizeof(rep), NULL);
                _exit(1);
            }
            int ok = request(getppid(), "resume hold lease", -1, rep, sizeof(rep), NULL) == 0 && !strncmp(rep, "ok resumed", 10);
            if (write(up[1], ok ? "1" : "0", 1) != 1 || read(down[0], &b, 1) != 1) _exit(1);
            _exit(0);
        }
        if (gone) {
            waitpid(c, NULL, 0);
            printf("closed_while_locked=%d\n", closed(&lgate));
            pthread_mutex_unlock(&mu);
        } else {
            char b = 0;
            if (read(up[0], &b, 1) != 1) return 4;
            usleep(300000);
            printf("resume=%c closed_while_alive=%d\n", b, closed(&lgate));
            if (write(down[1], "x", 1) != 1) return 5;
            waitpid(c, NULL, 0);
        }
        for (int i = 0; i < 300 && closed(&lgate); i++) usleep(10000);
        printf("closed_after_exit=%d\n", closed(&lgate));
        return 0;
    }
    if (argc > 1 && (!strcmp(argv[1], "leasebusy") || !strcmp(argv[1], "resumefail") || !strcmp(argv[1], "releasefail"))) {
        /* leasebusy: the holder exits while the state lock is busy.
         * resumefail: the holder's "resume" fails on the busy state lock,
         * then the holder exits while the lock is still busy. releasefail:
         * the same with a "release" refused on the busy lock (nothing was
         * released). Each way the gates must open once the lock is free. */
        const char *cmd2 = !strcmp(argv[1], "resumefail") ? "resume" : !strcmp(argv[1], "releasefail") ? "release" : NULL;
        int resume = cmd2 != NULL;
        start_ctl();
        int up[2], down[2];
        if (pipe(up) || pipe(down)) return 3;
        pid_t c = fork();
        if (!c) {
            char b, rr[256] = "";
            int ok = request(getppid(), "hold", -1, rep, sizeof(rep), NULL) == 0 && !strcmp(rep, "ok held");
            if (write(up[1], ok ? "1" : "0", 1) != 1 || read(down[0], &b, 1) != 1) _exit(1);
            if (resume) {
                request(getppid(), cmd2, -1, rr, sizeof(rr), NULL);
                if (write(up[1], rr[0] == 'o' ? "o" : "e", 1) != 1) _exit(1);
            }
            _exit(0);
        }
        char b = 0, rb = '-';
        if (read(up[0], &b, 1) != 1) return 4;
        pthread_mutex_lock(&mu);
        if (write(down[1], "x", 1) != 1) return 5;
        if (resume && read(up[0], &rb, 1) != 1) return 6;
        waitpid(c, NULL, 0);
        usleep(2600000);  /* lock_ctl gives up after 2 s */
        printf("hold=%c resume=%c closed_while_locked=%d\n", b, rb, closed(&lgate));
        pthread_mutex_unlock(&mu);
        for (int i = 0; i < 300 && closed(&lgate); i++) usleep(10000);
        printf("closed_after_unlock=%d\n", closed(&lgate));
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "batch")) {
        /* cuGetProcAddress("cuMemcpyBatchAsync") returns the CUDA 12
         * function or, for CUDA 13, _v2: each gets its own wrapper. */
        void *v1 = cuda_sym("cuMemcpyBatchAsync"), *v2 = cuda_sym("cuMemcpyBatchAsync_v2");
        printf("v1=%d v2=%d\n", wrapper_for("cuMemcpyBatchAsync", v1, 0, 0) == (void *)w_cuMemcpyBatchAsync,
               wrapper_for("cuMemcpyBatchAsync", v2, 0, 0) == (void *)w_cuMemcpyBatchAsync_v2);
        batch_fn = wrapper_for("cuMemcpyBatchAsync", v1, 0, 0);
        mgate.closed = 1;
        pthread_t t;
        pthread_create(&t, NULL, batcher, NULL);
        wait_waiting(&mgate, 1);
        printf("copied_while_closed=%d\n", __atomic_load_n(&stub_batches, __ATOMIC_SEQ_CST));
        gate_open();
        pthread_join(t, NULL);
        printf("copied_after_open=%d\n", stub_batches);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "alloc")) {
        /* Between "quiesce" and "release" or "resume" the memory gate is
         * closed: a synchronous allocation would grow what "plan" measured. */
        mgate.closed = 1;
        pthread_t a, c;
        pthread_create(&a, NULL, allocator, NULL);
        pthread_create(&c, NULL, creator, NULL);
        wait_waiting(&mgate, 2);
        printf("allocated_while_closed=%d\n", __atomic_load_n(&stub_allocs, __ATOMIC_SEQ_CST));
        gate_open();
        pthread_join(a, NULL);
        pthread_join(c, NULL);
        printf("allocated_after_open=%d\n", stub_allocs);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "releasegate")) {
        /* The release of an open retain can make an allocation "plan"
         * left out eligible: held like a mapping. */
        /* the driver's function, as cuGetProcAddress or dlsym on libcuda
         * finds it, handed to the shim's lookup */
        void *drv = cuda_sym("cuMemRelease");
        looked_up_release = (CUresult (*)(unsigned long long))wrapper_for("cuMemRelease", drv, 0, 0);
        printf("release_wrapped=%d\n", drv && (void *)looked_up_release != drv);
        mgate.closed = 1;
        pthread_t t;
        pthread_create(&t, NULL, releaser, NULL);
        wait_waiting(&mgate, 1);
        printf("released_while_closed=%d\n", __atomic_load_n(&released_done, __ATOMIC_SEQ_CST));
        gate_open();
        pthread_join(t, NULL);
        printf("released_after_open=%d\n", released_done);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "exportgate")) {
        /* An export registers the allocation as shared, which can make it
         * eligible after "plan" left it out: held like a mapping. */
        extern int stub_exports;
        mgate.closed = 1;
        pthread_t t;
        pthread_create(&t, NULL, exporter, NULL);
        wait_waiting(&mgate, 1);
        printf("exported_while_closed=%d\n", __atomic_load_n(&stub_exports, __ATOMIC_SEQ_CST));
        gate_open();
        pthread_join(t, NULL);
        printf("exported_after_open=%d\n", stub_exports);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "remap")) {
        /* A mapping, unmap or retained handle after "plan" changes which
         * allocations "release" drops (xd_eligible): held like allocations. */
        mgate.closed = 1;
        pthread_t t[3];
        pthread_create(&t[0], NULL, mapper, NULL);
        pthread_create(&t[1], NULL, unmapper, NULL);
        pthread_create(&t[2], NULL, retainer, NULL);
        wait_waiting(&mgate, 3);
        printf("mapped_while_closed=%d\n", __atomic_load_n(&stub_maps, __ATOMIC_SEQ_CST));
        gate_open();
        for (int i = 0; i < 3; i++) pthread_join(t[i], NULL);
        printf("mapped_after_open=%d\n", stub_maps);
        printf("inflight_after=%d\n", __atomic_load_n(&mgate.inflight, __ATOMIC_SEQ_CST));
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "mapquiesce")) {
        /* A cuMemMap enters the memory gate, then "quiesce" starts before
         * the map takes the state lock. Quiesce must let it finish (it
         * changes what "plan" counts) and then quiesce, not wait for it
         * while holding the lock it needs. */
        stub_map_ok = 1;
        pthread_t t;
        pthread_create(&t, NULL, gated_mapper, NULL);
        for (int i = 0; i < 5000 && !__atomic_load_n(&probe_at_mu, __ATOMIC_SEQ_CST); i++) usleep(1000);
        printf("in_gate=%d\n", __atomic_load_n(&mgate.inflight, __ATOMIC_SEQ_CST));
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        do_quiesce(rep, sizeof(rep));
        clock_gettime(CLOCK_MONOTONIC, &t1);
        long ms = (t1.tv_sec - t0.tv_sec) * 1000 + (t1.tv_nsec - t0.tv_nsec) / 1000000;
        /* The map's bookkeeping is in before quiesce answers. */
        pthread_mutex_lock(&mu);
        int mapped = lmap_at(0x200000) >= 0;
        pthread_mutex_unlock(&mu);
        printf("quiesce=%s\n", rep[0] == 'o' ? "ok" : "busy");
        printf("quiesce_ms=%ld map_recorded=%d closed=%d:%d\n", ms, mapped, closed(&lgate), closed(&mgate));
        gate_open();
        pthread_join(t, NULL);
        printf("inflight_after=%d\n", __atomic_load_n(&mgate.inflight, __ATOMIC_SEQ_CST));
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "plan")) {
        /* "plan" counts only what "release" frees. "release" drops one
         * reference the app holds (references are alike: its cuMemCreate
         * handle or a retained one); a second it still holds keeps a
         * shared allocation resident after "release": not freed. */
        static const struct { const char *name; int shared, retain, release_retained, release_created, late; } c[] = {
            { "shared_retained_held", 1, 1, 0, 0 },
            { "shared_retained_released_created_held", 1, 1, 1, 0 },
            { "shared_created_held", 1, 0, 0, 0 },   /* release drops the app's reference */
            { "unshared_created_held", 0, 0, 0, 0 },
            { "shared_created_released", 1, 0, 0, 1 },  /* the unmap frees it */
            { "shared_retained_all_released", 1, 1, 1, 1 },
            /* its handle released, then a reference taken again */
            { "shared_created_released_then_retained", 1, 1, 0, 1, 1 },
        };
        stub_map_ok = 1;
        const size_t sz = 2 << 20;
        for (unsigned i = 0; i < sizeof(c) / sizeof(c[0]); i++) {
            CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                      .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
            CUmemGenericAllocationHandle h = 0, rh = 0;
            CUdeviceptr va = 0x10000000ULL + i * (4ULL << 20);
            if (w_mem_create(&h, sz, &p, 0) || w_map(va, sz, 0, h, 0)) { printf("setup_failed=%s\n", c[i].name); return 3; }
            if (c[i].shared) { pthread_mutex_lock(&mu); xreg_id(va, 0); pthread_mutex_unlock(&mu); }  /* exported */
            if (c[i].late) w_release(h);
            if (c[i].retain && w_retain(&rh, (void *)(uintptr_t)va)) { printf("setup_failed=%s\n", c[i].name); return 3; }
            if (c[i].release_retained) w_release(rh);
            if (c[i].release_created && !c[i].late) w_release(h);
        }
        char rep[64];
        do_plan(rep, sizeof(rep));
        unsigned long long b = 0;
        printf("plan=%llu\n", sscanf(rep, "ok plan %llu", &b) == 1 ? b : ~0ULL);
        return 0;
    }
    if (argc > 1 && (!strcmp(argv[1], "plan_numa") || !strcmp(argv[1], "plan_numa_ret") ||
                     !strcmp(argv[1], "plan_numa_late") || !strcmp(argv[1], "plan_numa_unread"))) {
        /* One shared device allocation and one shared HOST_NUMA one a GPU
         * maps: "release" saves both. The host one is not GPU memory, but
         * without a store release copies it into host memory: plan's
         * second number. plan_numa_ret: the app also holds a retained
         * reference to the host one (release leaves it to the driver: no
         * copy, nothing freed); plan_numa_late: no GPU has access to it when "plan"
         * runs, and the app grants it after. */
        extern unsigned long long stub_numa_h;
        extern int stub_noaccess, stub_props_fail;
        stub_map_ok = 1;
        const size_t sz = 2 << 20;
        for (int i = 0; i < 2; i++) {
            CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                      .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
            CUmemGenericAllocationHandle h = 0;
            CUdeviceptr va = 0x10000000ULL + i * (4ULL << 20);
            if (w_mem_create(&h, sz, &p, 0) || w_map(va, sz, 0, h, 0)) { printf("setup_failed=%d\n", i); return 3; }
            pthread_mutex_lock(&mu); xreg_id(va, 0); pthread_mutex_unlock(&mu);  /* exported */
            if (i) { pthread_mutex_lock(&mu); stub_numa_h = own_h(h); pthread_mutex_unlock(&mu); }
            CUmemGenericAllocationHandle rh;
            if (i && !strcmp(argv[1], "plan_numa_ret") && w_retain(&rh, (void *)(uintptr_t)va)) return 3;
        }
        stub_noaccess = !strcmp(argv[1], "plan_numa_late");
        stub_props_fail = !strcmp(argv[1], "plan_numa_unread");
        char rep[64];
        do_plan(rep, sizeof(rep));
        stub_noaccess = stub_props_fail = 0;
        printf("busy=%d\n", !strncmp(rep, "err busy", 8));
        unsigned long long b = 0, hb = 0;
        int got = sscanf(rep, "ok plan %llu %llu", &b, &hb);
        printf("plan=%llu host=%llu\n", got >= 1 ? b : ~0ULL, got == 2 ? hb : ~0ULL);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "plan_shim")) {
        /* Allocations the shim made or re-created: "release" drops only the
         * shim's own reference, so one the app retained and still holds
         * stays resident. cuMemAlloc of 2 MiB or more (a valloc), and an
         * app allocation re-created by "load" (ours). */
        stub_map_ok = 1;
        const size_t sz = 2 << 20;
        CUdeviceptr d[3];
        CUmemGenericAllocationHandle rh[3];
        for (int i = 0; i < 3; i++)
            if (w_alloc(&d[i], sz)) { printf("setup_failed=valloc%d\n", i); return 3; }
        if (n_vallocs != 3) { printf("setup_failed=not_vallocs\n"); return 3; }
        /* d[0]: no app reference; d[1]: retained, held; d[2]: retained, released */
        if (w_retain(&rh[1], (void *)(uintptr_t)d[1]) || w_retain(&rh[2], (void *)(uintptr_t)d[2])) {
            printf("setup_failed=retain\n"); return 3;
        }
        w_release(rh[2]);
        /* re-created by "load": the shim's handle; then the app retains it */
        CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                  .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
        CUmemGenericAllocationHandle h[2];
        CUdeviceptr va[2] = { 0x30000000ULL, 0x30400000ULL };
        for (int i = 0; i < 2; i++) {
            if (w_mem_create(&h[i], sz, &p, 0) || w_map(va[i], sz, 0, h[i], 0)) { printf("setup_failed=ours\n"); return 3; }
            /* the app released its create reference before the save, so
             * "load" left the replacement to the shim: app_rel and ours */
            if (w_release(h[i])) { printf("setup_failed=app_release\n"); return 3; }
            pthread_mutex_lock(&mu);
            xreg_id(va[i], 0);  /* exported */
            int seen = 0;
            for (int k = 0; k < n_lmaps; k++)
                if (lmaps[k].va == va[i]) {
                    if (!lmaps[k].app_rel) { pthread_mutex_unlock(&mu); printf("setup_failed=app_rel\n"); return 3; }
                    lmaps[k].ours = 1;  /* as load: ours = app_rel */
                    seen++;
                }
            pthread_mutex_unlock(&mu);
            if (seen != 1) { printf("setup_failed=lmap\n"); return 3; }
        }
        CUmemGenericAllocationHandle orh;
        if (w_retain(&orh, (void *)(uintptr_t)va[0])) { printf("setup_failed=ours_retain\n"); return 3; }
        char rep[64];
        unsigned long long b = 0, hb = 0;
        do_plan(rep, sizeof(rep));
        printf("plan=%llu\n", sscanf(rep, "ok plan %llu %llu", &b, &hb) >= 1 ? b : ~0ULL);
        printf("host=%llu\n", hb);
        return 0;
    }
    if (argc > 2 && !strcmp(argv[1], "plan_alias")) {
        /* One physical allocation mapped at a second address (an alias),
         * through a handle the app retained. "release" unmaps and frees
         * only the mapping it drops; the alias keeps the backing resident,
         * so "plan" must not count it, whatever references are left. */
        const char *k = argv[2];
        stub_map_ok = 1;
        size_t sz = !strcmp(k, "valloc_large_alias") ? (64UL << 20) : (2UL << 20);
        const CUdeviceptr alias = 0x70000000ULL, other = 0x74000000ULL;
        CUmemGenericAllocationHandle h = 0, rh = 0;
        CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                  .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
        CUdeviceptr d = 0;
        if (!strncmp(k, "valloc", 6)) {
            if (w_alloc(&d, sz) || n_vallocs != 1) { printf("setup_failed=valloc\n"); return 3; }
        } else {
            d = 0x60000000ULL;
            if (w_mem_create(&h, sz, &p, 0) || w_map(d, sz, 0, h, 0)) { printf("setup_failed=create\n"); return 3; }
        }
        if (!strcmp(k, "valloc_plain") || !strcmp(k, "create_plain")) goto plan;
        if (!strncmp(k, "valloc_self_import", 18)) {
            /* The app imported its own export of the cuMemAlloc memory
             * (peer = our pid) and maps it: "release" unmaps and releases
             * every import first, so it does not keep the backing. */
            pthread_mutex_lock(&mu);
            unsigned long long id = xreg_id(d, vallocs[0].h);
            PUSH(imps, ((struct imp){ .app_h = 400, .cur_h = 400, .peer = getpid(), .key = id }));
            PUSH(maps, ((struct map){ .va = other, .size = sz, .imp = n_imps - 1 }));
            pthread_mutex_unlock(&mu);
            goto plan;
        }
        if (w_retain(&rh, (void *)(uintptr_t)d) || w_map(alias, sz, 0, rh, 0)) { printf("setup_failed=alias\n"); return 3; }
        if (!strcmp(k, "valloc_alias_retain_held") || !strcmp(k, "create_alias_retain_held")) goto plan;
        if (strstr(k, "_unmapped") && w_unmap(alias, sz)) { printf("setup_failed=unmap\n"); return 3; }
        if (w_release(rh)) { printf("setup_failed=release\n"); return 3; }
        if (!strncmp(k, "create", 6) && strstr(k, "all_released") && w_release(h)) { printf("setup_failed=release_h\n"); return 3; }
        if (!strcmp(k, "valloc_alias_and_other")) {
            CUdeviceptr o;  /* a second, unaliased cuMemAlloc: still freed */
            if (w_alloc(&o, 2UL << 20)) { printf("setup_failed=other\n"); return 3; }
        }
    plan:;
        char rep[64];
        unsigned long long b = 0;
        do_plan(rep, sizeof(rep));
        printf("plan=%llu\n", sscanf(rep, "ok plan %llu", &b) == 1 ? b : ~0ULL);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "reload_release")) {
        /* After a "load", the app retains its re-created allocation and
         * releases its first handle; a second checkpoint re-creates it as
         * one the shim releases (ours); the app then releases its retained
         * handle, which now stands for that one. A third "release" must not
         * release that handle again, nor must an unmap. */
        stub_map_ok = 1;
        const size_t sz = 2 << 20;
        const CUdeviceptr va = 0x50000000ULL;
        CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                  .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
        CUmemGenericAllocationHandle v0 = 0, v1 = 0;
        if (w_mem_create(&v0, sz, &p, 0) || w_map(va, sz, 0, v0, 0)) { printf("setup_failed=1\n"); return 3; }
        pthread_mutex_lock(&mu);
        xreg_id(va, 0);  /* exported */
        pthread_mutex_unlock(&mu);
        cycle();
        if (w_retain(&v1, (void *)(uintptr_t)va) || w_release(v0)) { printf("setup_failed=2\n"); return 3; }
        cycle();
        if (w_release(v1)) { printf("setup_failed=3\n"); return 3; }
        cycle();
        if (w_unmap(va, sz)) { printf("setup_failed=4\n"); return 3; }
        printf("over_released=%d\n", stub_over_released);
        printf("over_released_handle=%llu\n", stub_over_h);
        int leaked = 0;  /* references the app no longer holds, never released */
        for (int h = 7; h < 7 + stub_allocs && h < 512; h++) leaked += stub_refs[h] > 0;
        printf("leaked=%d\n", leaked);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "ctl_pass")) {
        /* The memory gate is held (after "quiesce"): an app thread's retain
         * waits; the control thread's, as UCX's registration at "load"
         * makes, goes through, and stays counted. */
        mgate.closed = 1;
        int ctl_done = 0;
        pthread_t app, ctl;
        pthread_create(&app, NULL, retainer, NULL);
        wait_waiting(&mgate, 1);
        pthread_create(&ctl, NULL, ctl_retainer, &ctl_done);
        for (int i = 0; i < 2000 && !__atomic_load_n(&ctl_done, __ATOMIC_SEQ_CST); i++) usleep(1000);
        printf("ctl_passed=%d\n", __atomic_load_n(&ctl_done, __ATOMIC_SEQ_CST));
        pthread_mutex_lock(&gate_mu);
        int w = mgate.waiting;
        pthread_mutex_unlock(&gate_mu);
        printf("app_waiting=%d\n", w);
        printf("inflight_held=%d\n", __atomic_load_n(&mgate.inflight, __ATOMIC_SEQ_CST));
        gate_open();
        pthread_join(app, NULL);
        pthread_join(ctl, NULL);
        printf("inflight_after=%d\n", __atomic_load_n(&mgate.inflight, __ATOMIC_SEQ_CST));
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "retainrace")) {
        /* The app made allocation 0x77 at 0x100000 (its own reference) and
         * retained one handle of it before. Thread A retains another: its
         * driver call has succeeded (the driver holds the reference).
         * Meanwhile B releases one, and the save check runs. The check
         * must still see a retained handle: none may leave the allocation
         * eligible while the driver holds A's reference. */
        stub_retain77 = 1;
        PUSH(lmaps, ((struct lmap){ .va = 0x100000, .size = 2 << 20, .h = 0x77 }));
        PUSH(rtns, ((struct rtn){ 0x77, 1, 0 }));
        pthread_t a, b, c;
        int b_done = 0;
        pthread_create(&a, NULL, race_retainer, NULL);
        for (int i = 0; i < 5000 && !__atomic_load_n(&stub_in_retain, __ATOMIC_SEQ_CST); i++) usleep(1000);
        if (!stub_in_retain) { printf("no_retain=1\n"); return 9; }
        pthread_create(&b, NULL, race_releaser, &b_done);
        for (int i = 0; i < 1000 && !__atomic_load_n(&b_done, __ATOMIC_SEQ_CST); i++) usleep(1000);
        pthread_create(&c, NULL, save_check, NULL);
        for (int i = 0; i < 1000 && !__atomic_load_n(&c_done, __ATOMIC_SEQ_CST); i++) usleep(1000);
        int during = __atomic_load_n(&c_done, __ATOMIC_SEQ_CST);  /* the check ran while A was in the driver */
        __atomic_store_n(&stub_retain_go, 1, __ATOMIC_SEQ_CST);
        pthread_join(a, NULL), pthread_join(b, NULL), pthread_join(c, NULL);
        printf("check_during_retain=%d eligible=%d held=%d\n", during, c_eligible, rtn_held(0x77));
        return 0;
    }
    if (argc > 1 && (!strcmp(argv[1], "retainremap") || !strcmp(argv[1], "retainremapkept"))) {
        /* An unshared allocation the app created, mapped at va.
         * "retainremap": the app releases the handle cuMemCreate gave (the
         * mapping keeps the memory), retains one by VA, unmaps, maps the
         * retained handle again and releases it: it holds no reference.
         * "retainremapkept": the same without the first release: it still
         * holds the one cuMemCreate gave. What "release" (xdrop_save_all)
         * would hand to cuMemRelease is the app's reference only if it
         * still holds one: otherwise the driver sees that handle released
         * twice. */
        int dropped_first = !strcmp(argv[1], "retainremap");
        stub_map_ok = 1;
        const CUdeviceptr va = 0x100000;
        const size_t sz = 2 << 20;
        CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                  .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
        CUmemGenericAllocationHandle h = 0, rh = 0;
        if (w_mem_create(&h, sz, &p, 0) || w_map(va, sz, 0, h, 0)) { printf("setup_failed=1\n"); return 3; }
        if (dropped_first) w_release(h);
        if (w_retain(&rh, (void *)(uintptr_t)va) || w_unmap(va, sz) || w_map(va, sz, 0, rh, 0)) {
            printf("setup_failed=2\n"); return 3;
        }
        w_release(rh);
        pthread_mutex_lock(&mu);
        int k = lmap_at(va);
        if (k < 0) { printf("no_lmap=1\n"); return 9; }
        CUmemGenericAllocationHandle would = (lmaps[k].ours || !lmaps[k].app_rel) ? lmaps[k].h : 0;
        printf("app_rel=%d would_release_app=%d held=%d eligible=%d\n", lmaps[k].app_rel,
               would == lmaps[k].h, rtn_held(lmaps[k].h), xd_eligible(k));
        pthread_mutex_unlock(&mu);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "sharedremap")) {
        stub_map_ok = 1;
        const CUdeviceptr va = 0x100000;
        const size_t sz = 2 << 20;
        CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                  .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
        CUmemGenericAllocationHandle h = 0, rh = 0;
        int kept = argc > 2 && !strcmp(argv[2], "kept");  /* the app keeps its own handle */
        if (w_mem_create(&h, sz, &p, 0) || w_map(va, sz, 0, h, 0)) { printf("setup_failed=1\n"); return 3; }
        if (!kept) w_release(h);
        if (w_retain(&rh, (void *)(uintptr_t)va) || w_unmap(va, sz) || w_map(va, sz, 0, rh, 0)) {
            printf("setup_failed=2\n"); return 3;
        }
        pthread_mutex_lock(&mu);
        xreg_id(va, 0);  /* exported again where it is mapped now */
        pthread_mutex_unlock(&mu);
        w_release(rh);
        pthread_mutex_lock(&mu);
        int k = lmap_at(va);
        printf("eligible=%d\n", k >= 0 && xd_eligible(k));
        pthread_mutex_unlock(&mu);
        cycle();
        cycle();
        printf("over_released=%d\n", stub_over_released);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "relretry")) {
        /* After the first "release" a retain hands the app a reserved
         * value (swaps translates it). The driver refuses the app's first
         * release of it; the retry must reach the driver as the handle. */
        extern int stub_release_fail;
        extern unsigned long long stub_last_rel;
        stub_map_ok = 1;
        const CUdeviceptr va = 0x100000;
        CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                  .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
        CUmemGenericAllocationHandle h = 0, rh = 0;
        if (w_mem_create(&h, 2 << 20, &p, 0) || w_map(va, 2 << 20, 0, h, 0)) { printf("setup_failed=1\n"); return 3; }
        pthread_mutex_lock(&mu);
        virt = 1;
        pthread_mutex_unlock(&mu);
        if (w_retain(&rh, (void *)(uintptr_t)va)) { printf("setup_failed=2\n"); return 3; }
        stub_release_fail = 1;
        CUresult r1 = w_release(rh);
        unsigned long long first = stub_last_rel;
        CUresult r2 = w_release(rh);
        pthread_mutex_lock(&mu);
        int open = rtn_of(h) && rtn_of(h)->open;
        pthread_mutex_unlock(&mu);
        printf("virtual=%d first=%d first_h=%d retry=%d retry_h=%d open=%d over=%d\n", rh != h, r1, first == h, r2,
               stub_last_rel == h, open, stub_over_released);
        return 0;
    }
    if (argc > 1 && (!strcmp(argv[1], "retainreleased") || !strcmp(argv[1], "retainheld"))) {
        /* An unshared allocation the app created and mapped, then retained
         * by VA three times: "retainreleased" releases each at once (UCX's
         * memory type check, NCCL's buffer registration), "retainheld"
         * keeps the last. Released: "release" must still save and free it
         * (left to the driver, a decode pod's KV cache ran its host out of
         * memory). Held: that reference would keep the old memory, so it is
         * left to the driver. */
        int held = !strcmp(argv[1], "retainheld");
        stub_map_ok = 1;
        const CUdeviceptr va = 0x100000;
        const size_t sz = 2 << 20;
        CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                  .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
        CUmemGenericAllocationHandle h = 0, rh = 0;
        if (w_mem_create(&h, sz, &p, 0) || w_map(va, sz, 0, h, 0)) { printf("setup_failed=1\n"); return 3; }
        for (int i = 0; i < 3; i++) {
            if (w_retain(&rh, (void *)(uintptr_t)va)) { printf("setup_failed=2\n"); return 3; }
            if (!(held && i == 2)) w_release(rh);
        }
        char rep2[64];
        unsigned long long b = 0;
        do_plan(rep2, sizeof(rep2));
        pthread_mutex_lock(&mu);
        int k = lmap_at(va);
        printf("eligible=%d app_rel=%d\n", k >= 0 && xd_eligible(k), k >= 0 ? lmaps[k].app_rel : -1);
        pthread_mutex_unlock(&mu);
        printf("plan=%llu\n", sscanf(rep2, "ok plan %llu", &b) == 1 ? b : ~0ULL);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "ctl_wired")) {
        /* The same through the production call site: the control thread
         * (ctl_main, started by start_ctl) serves "nixl resume" while the
         * memory gate is held, and the Python it runs retains a handle.
         * That retain must go through; an app thread's still waits. */
        py_on = 1;
        start_ctl();
        mgate.closed = 1;
        pthread_t app, req;
        pthread_create(&app, NULL, retainer, NULL);
        wait_waiting(&mgate, 1);
        pthread_create(&req, NULL, nixl_resume, NULL);
        for (int i = 0; i < 3000 && !__atomic_load_n(&py_retained, __ATOMIC_SEQ_CST); i++) usleep(1000);
        printf("ctl_passed=%d\n", __atomic_load_n(&py_retained, __ATOMIC_SEQ_CST));
        pthread_mutex_lock(&gate_mu);
        int w = mgate.waiting;
        pthread_mutex_unlock(&gate_mu);
        printf("app_waiting=%d\n", w);
        gate_open();
        pthread_join(app, NULL);
        pthread_join(req, NULL);
        return 0;
    }
    if (argc > 2 && !strcmp(argv[1], "plan_reload")) {
        /* A shared allocation "release" saved and "load" re-created for
         * the app (it had not released its handle): its value now stands
         * for the new handle, one reference the app holds. A retain after
         * that is a second: "release" drops one, so plan must not count it. */
        stub_map_ok = 1;
        const size_t sz = 2 << 20;
        const CUdeviceptr va = 0x58000000ULL;
        CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                  .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
        CUmemGenericAllocationHandle h = 0, rh = 0;
        if (w_mem_create(&h, sz, &p, 0) || w_map(va, sz, 0, h, 0)) { printf("setup_failed=1\n"); return 3; }
        pthread_mutex_lock(&mu);
        xreg_id(va, 0);  /* exported */
        pthread_mutex_unlock(&mu);
        if (!strncmp(argv[2], "replaced", 8)) {
            /* Not reloaded: replaced after a restore (replace_alloc), its
             * contents moved to a new allocation the app's values stand
             * for. The app's references move with them. */
            if (!strcmp(argv[2], "replaced_retained") && w_retain(&rh, (void *)(uintptr_t)va)) {
                printf("setup_failed=2\n"); return 3;
            }
            pthread_mutex_lock(&mu);
            CUresult r = replace_alloc(n_lmaps - 1);
            pthread_mutex_unlock(&mu);
            if (r) { printf("setup_failed=replace %d\n", r); return 3; }
        } else {
            cycle();
        }
        if (!strcmp(argv[2], "retained") && w_retain(&rh, (void *)(uintptr_t)va)) { printf("setup_failed=2\n"); return 3; }
        char rep[64];
        unsigned long long b = 0;
        do_plan(rep, sizeof(rep));
        printf("plan=%llu\n", sscanf(rep, "ok plan %llu", &b) == 1 ? b : ~0ULL);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "lookup")) {
        /* cuGetProcAddress returns a function no exported name has: the
         * wrapper is the one of the version and stream asked for. CUDA 13
         * has another cuMemcpyBatchAsync (no failIdx); CUDA 12.2 another
         * cuMemPrefetchAsync. */
        enum { PT = CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM };
        struct { const char *name; int ver, flags; void *want; } c[] = {
            { "cuMemcpyBatchAsync", 13000, PT, (void *)w_cuMemcpyBatchAsync_v2_ptsz },
            { "cuMemcpyBatchAsync", 13000, 0, (void *)w_cuMemcpyBatchAsync_v2 },
            { "cuMemcpyBatchAsync", 12080, PT, (void *)w_cuMemcpyBatchAsync_ptsz },
            { "cuMemcpyBatchAsync", 12080, 0, (void *)w_cuMemcpyBatchAsync },
            { "cuMemPrefetchAsync", 12020, PT, (void *)w_cuMemPrefetchAsync_v2_ptsz },
            { "cuMemPrefetchAsync", 12000, 0, (void *)w_cuMemPrefetchAsync },
            { "cuLaunchKernel", 13000, PT, (void *)w_cuLaunchKernel_ptsz },
            { "cuMemcpy", 13000, PT, (void *)w_cuMemcpy_ptds },
        };
        for (size_t i = 0; i < sizeof(c) / sizeof(c[0]); i++) {
            void *p = NULL;
            w_gpa2(c[i].name, &p, c[i].ver, c[i].flags, NULL);
            printf("%s@%d/%d=%d\n", c[i].name, c[i].ver, c[i].flags, p == c[i].want);
        }
        /* The wrapper calls the function the lookup returned, with the
         * CUDA 13 arguments. */
        void *p = NULL;
        w_gpa2("cuMemcpyBatchAsync", &p, 13000, PT, NULL);
        int before = stub_batches;
        ((CUresult (*)(CUdeviceptr *, CUdeviceptr *, size_t *, size_t, CUmemcpyAttributes *, size_t *, size_t,
                       CUstream))p)(NULL, NULL, NULL, 0, NULL, NULL, 0, NULL);
        printf("called=%d\n", stub_batches - before);
        return 0;
    }
    return 2;
}
"""


class GateSync(unittest.TestCase):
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
        subprocess.run(["gcc", "-O2", "-rdynamic", "-I", SRC, "-I", CUDA_INC, "-o", os.path.join(cls.tmp, "probe"),
                        os.path.join(cls.tmp, "probe.c"), os.path.join(cls.tmp, "libcuda.so.1"),
                        "-Wl,-rpath," + cls.tmp, "-ldl", "-lpthread"], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def probe(self, mode, sync_ms=0, case=None, **env):
        p = subprocess.run([os.path.join(self.tmp, "probe"), mode] + ([case] if case else []), capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, SYNC_MS=str(sync_ms), **env))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return dict(kv.split("=", 1) for line in p.stdout.split("\n") for kv in line.split() if "=" in kv)

    def test_untaken_permit_is_busy_and_revoked(self):
        out = self.probe("permit")
        self.assertEqual(out["drained"], "0", out)
        self.assertEqual(out["quiesce"], "ok", out)
        self.assertEqual(out["pass"], "0", out)
        self.assertEqual(out["passed_after_quiesce"], "0", "a launch passed the gate after quiesce")
        self.assertEqual(out["passed_after_open"], "1", out)

    def test_permit_taken_during_the_drain_check_is_busy(self):
        out = self.probe("permitrace")
        self.assertEqual(out["inflight"], "1", out)
        self.assertEqual(out["drained"], "0", "a launch let through during the drain check was reported drained")

    def test_sync_finished_between_polls_is_used(self):
        out = self.probe("between", sync_ms=5)
        self.assertGreater(int(out["idle_polls"]), 0, "every poll reported busy on a drained GPU")

    def test_quiesce_syncs_again(self):
        out = self.probe("fresh", sync_ms=1)
        self.assertEqual(out["quiesce"], "ok", out)
        self.assertGreaterEqual(int(out["syncs"]), 2, out)

    def test_busy_quiesce_keeps_held_launches_held(self):
        out = self.probe("busy", sync_ms=2500)
        self.assertEqual(out["unheld"], "busy:0:0", "without a hold, a busy quiesce opens the gates")
        self.assertEqual(out["held"], "busy:1:0", "a busy quiesce let held launches run ahead of their peers")

    def test_gates_open_when_the_holder_exits(self):
        out = self.probe("lease")
        self.assertEqual(out["hold"], "1", out)
        self.assertEqual(out["closed_while_alive"], "1", out)
        self.assertEqual(out["closed_after_exit"], "0", "launches stayed held after the tool that held them exited")

    def test_open_that_opened_nothing_keeps_the_lease(self):
        out = self.probe("leaseopen")
        self.assertEqual(out["hold"], "1", out)
        self.assertEqual(out["closed_while_alive"], "1", out)
        self.assertEqual(out["closed_after_exit"], "0", "an open that opened nothing ended the lease: launches stayed held")

    def test_gates_open_when_the_tool_that_leased_a_resume_hold_exits(self):
        out = self.probe("resumelease")
        self.assertEqual(out["lease"], "1", out)
        self.assertEqual(out["closed_while_alive"], "1", out)
        self.assertEqual(out["closed_after_exit"], "0",
                         "launches held by \"resume hold\" stayed held after the tool that would open them exited")

    def test_held_resume_takes_the_lease_of_its_sender(self):
        out = self.probe("holdlease")
        self.assertEqual(out["resume"], "1", out)
        self.assertEqual(out["closed_while_alive"], "1", "the held resume let the launches through")
        self.assertEqual(out["closed_after_exit"], "0", "the tool that sent the held resume exited: launches stayed held")

    def test_command_that_is_not_release_keeps_the_lease(self):
        out = self.probe("leasenotrelease")
        self.assertEqual((out["hold"], out["closed_while_alive"]), ("1", "1"), out)
        self.assertEqual(out["closed_after_exit"], "0", "an unknown command starting with release ended the lease")

    def test_no_lease_never_leaves_launches_held(self):
        # A held resume that cannot take its lease resumes without the hold,
        # and says so ("no lease"); "lease" and "hold" refuse. Each way the
        # launches run while the sender lives.
        for case, reply in (("nolease_resume", "n"), ("nolease_lease", "e"), ("nolease_hold", "e")):
            out = self.probe(case, FAIL_PIDFD="1")
            self.assertEqual((out["reply"], out["closed_while_alive"]), (reply, "0"),
                             "%s: launches held with no lease (reply %s): %s" % (case, out["reply"], out))

    def test_held_resume_from_a_sender_already_gone_opens(self):
        out = self.probe("holdleasegone")
        self.assertEqual(out["closed_while_locked"], "1", out)
        self.assertEqual(out["closed_after_exit"], "0", "a held resume whose sender was gone left the launches held")

    def test_open_ends_the_lease(self):
        out = self.probe("resumeleaseopen")
        self.assertEqual(out["lease"], "1", out)
        self.assertEqual(out["closed_after_exit"], "1", "a lease outlived the open that ended it and opened a later hold")

    def test_gates_open_when_the_holder_exits_on_a_busy_lock(self):
        out = self.probe("leasebusy")
        self.assertEqual(out["hold"], "1", out)
        self.assertEqual(out["closed_while_locked"], "1", out)
        self.assertEqual(out["closed_after_unlock"], "0", "launches stayed held after the state lock was free again")

    def test_failed_resume_keeps_the_lease(self):
        out = self.probe("resumefail")
        self.assertEqual(out["hold"], "1", out)
        self.assertEqual(out["resume"], "e", "resume was expected to fail on the busy state lock: %s" % out)
        self.assertEqual(out["closed_after_unlock"], "0", "a failed resume ended the lease: launches stayed held")

    def test_refused_release_keeps_the_lease(self):
        out = self.probe("releasefail")
        self.assertEqual(out["hold"], "1", out)
        self.assertEqual(out["resume"], "e", "release was expected to be refused on the busy state lock: %s" % out)
        self.assertEqual(out["closed_after_unlock"], "0", "a refused release ended the lease: launches stayed held")

    def test_batched_copy_waits_at_the_memory_gate(self):
        out = self.probe("batch")
        self.assertEqual((out["v1"], out["v2"]), ("1", "1"), out)
        self.assertEqual(out["copied_while_closed"], "0", "a batched copy passed the closed memory gate")
        self.assertEqual(out["copied_after_open"], "1", out)

    def test_synchronous_allocations_wait_at_the_memory_gate(self):
        out = self.probe("alloc")
        self.assertEqual(out["allocated_while_closed"], "0",
                         "cuMemAlloc or cuMemCreate passed the closed memory gate: the memory plan no longer holds")
        self.assertEqual(out["allocated_after_open"], "2")

    def test_mapping_changes_wait_at_the_memory_gate(self):
        out = self.probe("remap")
        self.assertEqual(out["mapped_while_closed"], "0",
                         "cuMemMap, cuMemUnmap or cuMemRetainAllocationHandle passed the closed memory gate: "
                         "the memory plan no longer holds")
        self.assertEqual(out["mapped_after_open"], "3", out)
        self.assertEqual(out["inflight_after"], "0", "a mapping call left the memory gate held")

    def test_releases_wait_at_the_memory_gate(self):
        p = subprocess.run([os.path.join(self.tmp, "probe"), "releasegate"], capture_output=True, text=True, timeout=60)
        self.assertNotIn("no_waiter=1", p.stdout, "cuMemRelease passed the closed memory gate: the release of an "
                         "open retain after plan could make an allocation release copies uncounted")
        out = dict(kv.split("=", 1) for kv in p.stdout.split() if "=" in kv)
        self.assertEqual(out.get("release_wrapped"), "1", "a cuMemRelease lookup returned the driver's "
                         "function, which no gate holds: " + p.stdout + p.stderr)
        self.assertEqual(out.get("released_while_closed"), "0", p.stdout + p.stderr)
        self.assertEqual(out.get("released_after_open"), "1", p.stdout + p.stderr)

    def test_exports_wait_at_the_memory_gate(self):
        p = subprocess.run([os.path.join(self.tmp, "probe"), "exportgate"], capture_output=True, text=True, timeout=60)
        self.assertNotIn("no_waiter=1", p.stdout, "cuMemExportToShareableHandle passed the closed memory gate: "
                         "an export after plan could make an allocation release copies uncounted")
        out = dict(kv.split("=", 1) for kv in p.stdout.split() if "=" in kv)
        self.assertEqual(out.get("exported_while_closed"), "0", p.stdout + p.stderr)
        self.assertEqual(out.get("exported_after_open"), "1", p.stdout + p.stderr)

    def test_quiesce_lets_a_map_already_in_the_memory_gate_finish(self):
        # The map entered the memory gate, then quiesce started: quiesce must
        # not hold the state lock the map needs while it waits for the map.
        out = self.probe("mapquiesce")
        self.assertEqual(out["in_gate"], "1", out)
        self.assertEqual(out["quiesce"], "ok",
                         "quiesce waited for a map in the memory gate while holding the lock it needs: %s" % out)
        self.assertLess(int(out["quiesce_ms"]), 1500, out)
        self.assertEqual(out["map_recorded"], "1",
                         "quiesce answered before the map in the memory gate was recorded: %s" % out)
        self.assertEqual(out["closed"], "1:1", out)
        self.assertEqual(out["inflight_after"], "0", out)

    def test_plan_counts_only_what_release_frees(self):
        out = self.probe("plan")
        # Of the seven 2 MiB device allocations, the two with a retain the
        # app has not released stay resident: references are never counted,
        # so "release" never drops a retained one for the app.
        self.assertEqual(out["plan"], str(5 * (2 << 20)),
                         "plan counted an allocation release leaves resident: the memory guard under-counts")

    def test_plan_reports_host_allocations_release_saves(self):
        # Before, a HOST_NUMA allocation release saves counted nowhere in
        # the plan, and without a store release's copy of it ran out of
        # host memory part way (invariant 11).
        out = self.probe("plan_numa")
        self.assertEqual((out.get("plan"), out.get("host")), (str(2 << 20), str(2 << 20)), repr(out))

    def test_a_refused_release_of_a_reserved_value_is_retried_translated(self):
        # Review: the release dropped the value's translation (swaps) before
        # the driver call; refused, the retry sent the reserved value to
        # the driver as if it were a handle.
        out = self.probe("relretry")
        self.assertEqual(out["virtual"], "1", "the retain did not hand out a reserved value: %s" % out)
        self.assertEqual((out["first"], out["first_h"]), ("1", "1"), out)
        self.assertEqual((out["retry"], out["retry_h"], out["open"], out["over"]), ("0", "1", "0", "0"), out)

    def test_plan_with_unreadable_allocation_properties_is_busy(self):
        # Review: the property query of an eligible allocation fails at
        # "plan" (counted 0 bytes) and succeeds at "release", which then
        # copies a HOST_NUMA allocation the plan never counted. Unknown is
        # not 0: busy, so the tool quiesces again (invariant 5).
        out = self.probe("plan_numa_unread")
        self.assertEqual(out.get("busy"), "1", "plan answered with an allocation it could not size: %r" % out)

    def test_plan_counts_host_allocations_release_copies_even_if_retained_or_unmapped_yet(self):
        # A shared HOST_NUMA allocation no GPU had access to when "plan"
        # ran, granted after: release copies it, so the plan's host part
        # counts it (invariants 5, 11). One the app also holds a retained
        # reference to stays with the driver (load could not give the
        # retained handle back): release neither copies nor frees it, and
        # the plan counts nothing for it; the post-lock guard counts what
        # the driver checkpoint copies.
        for case, host in (("plan_numa_late", 2 << 20), ("plan_numa_ret", 0)):
            out = self.probe(case)
            self.assertEqual(out.get("host"), str(host), "%s: %r" % (case, out))
            self.assertEqual(out.get("plan"), str(2 << 20), "%s: %r" % (case, out))

    def test_plan_counts_only_what_release_frees_of_shim_allocations(self):
        out = self.probe("plan_shim")
        # Credited: the valloc with no app reference, the one whose retained
        # reference the app released, and the re-created one not retained.
        self.assertEqual(out.get("plan"), str(3 * (2 << 20)),
                         "plan counted a shim allocation the app still holds a reference to: " + repr(out))
        # Host copies: release copies the held valloc (valloc_drop) while
        # the app's reference keeps its backing. The re-created one the app
        # retained stays with the driver (a held retain), no copy.
        self.assertEqual(out.get("host"), str(2 << 20),
                         "plan left out the host copy of a retained valloc, or counted a retained one release "
                         "leaves to the driver: " + repr(out))

    def test_plan_counts_an_aliased_allocation_by_its_backing(self):
        # Third-pass review P1: a retained allocation mapped at a second
        # address, then the retain released. "release" frees only the
        # mapping it drops; the alias keeps the backing, so "plan" must
        # count by physical allocation, never by address.
        mib2, mib64 = 2 << 20, 64 << 20
        cases = {
            "valloc_plain": mib2,                       # control: freed
            "create_plain": mib2,                       # control: release drops the app's only reference
            "valloc_alias_retain_released": 0,          # the reported case
            "valloc_large_alias": 0,                    # same, 64 MiB
            "valloc_alias_retain_held": 0,
            # Alias gone first, then the retain released: a map and an
            # unmap came between the retain and its release, so they cannot
            # be paired, and unsure keeps it resident.
            "valloc_alias_unmapped": 0,
            "valloc_alias_and_other": mib2,             # only the unaliased one
            "create_alias_retain_held": 0,
            "create_alias_retain_released": 0,
            "create_alias_all_released": 0,             # no reference left, the alias still maps it
            # The same for the app's own allocation: left to the driver.
            "create_alias_unmapped": 0,
            "valloc_self_import": mib2,                 # release drops imports, its own ones too
        }
        self.maxDiff = None
        got = {k: self.probe("plan_alias", case=k).get("plan") for k in cases}
        want = {k: str(v) for k, v in cases.items()}
        self.assertEqual(got, want, "plan credited memory an alias keeps resident (or missed memory release frees)")

    def test_handle_the_app_released_after_a_reload_is_not_released_again(self):
        out = self.probe("reload_release")
        self.assertEqual(out.get("over_released"), "0",
                         "a handle was released more times than it had references: " + repr(out))
        self.assertEqual(out.get("leaked"), "0", "an allocation was left with a reference nobody holds: " + repr(out))

    def test_control_thread_passes_the_memory_gate_app_threads_wait(self):
        out = self.probe("ctl_pass")
        self.assertEqual(out["ctl_passed"], "1",
                         "a call on the control thread waited at the memory gate it alone opens: " + repr(out))
        self.assertEqual(out["app_waiting"], "1", "an app thread's call passed the held memory gate: " + repr(out))
        self.assertEqual(out["inflight_held"], "0", out)  # the control thread's call returned and exited the gate
        self.assertEqual(out["inflight_after"], "0", out)

    def test_save_check_sees_a_retain_still_in_the_driver(self):
        # A retain the driver has accepted is counted before a release of
        # the same handle or the save check can run: the check never finds
        # the allocation free of retained handles while one is held.
        out = self.probe("retainrace")
        self.assertEqual(out["eligible"], "0",
                         "the save check admitted an allocation whose retained handle the driver still held: %s" % out)
        self.assertEqual(out["check_during_retain"], "0", out)
        self.assertEqual(out["held"], "1", out)

    def test_retain_across_unmap_and_remap_keeps_who_holds_the_handle(self):
        # The app released its own handle, retained one, unmapped, mapped the
        # retained one again and released it: it holds no reference, so
        # "release" must not release the handle again (INVALID_VALUE).
        # The retain and its release cannot be paired (an unmap and a map
        # came between), so whether the app still holds a reference is
        # unknown: "release" leaves the allocation to the driver and
        # releases nothing for the app.
        for case in ("retainremap", "retainremapkept"):
            out = self.probe(case)
            self.assertEqual(out["held"], "1", out)
            self.assertEqual(out["eligible"], "0", out)
            self.assertFalse(out["eligible"] == "1" and out["would_release_app"] == "1", out)

    def test_unpaired_retain_of_shared_memory_never_releases_for_the_app(self):
        # Shared memory is saved even with a retain held. The app released
        # its own handle, retained one, unmapped, mapped it again and
        # released it: whether it holds a reference is unknown, so
        # "release" drops none for it; no handle is released more times
        # than the driver gave references, over two checkpoints. (Guard:
        # the old count got this right; it pins it for the bit.)
        out = self.probe("sharedremap")
        self.assertEqual(out.get("over_released"), "0", "release dropped a reference the app no longer held: " + repr(out))

    def test_unpaired_retain_of_shared_memory_stays_resident(self):
        # The same, but the app keeps its own handle: "load" would not
        # translate it, and a later map through it would name the old
        # backing. Unsure, the allocation is left to the driver.
        out = self.probe("sharedremap", case="kept")
        self.assertEqual(out.get("eligible"), "0",
                         "shared memory with an unproven retain was saved: the app's handle would map stale memory")
        self.assertEqual(out.get("over_released"), "0", out)

    def test_retained_and_released_handles_do_not_keep_memory_from_release(self):
        out = self.probe("retainreleased")
        self.assertEqual(out["eligible"], "1",
                         "an allocation whose retained handles were all released was left to the driver: %s" % out)
        self.assertEqual(out["app_rel"], "0", out)  # its own handle is still held
        self.assertEqual(out["plan"], str(2 << 20), out)
        out = self.probe("retainheld")
        self.assertEqual(out["eligible"], "0", "an allocation with a retained handle held was dropped: %s" % out)
        self.assertEqual(out["plan"], "0", out)

    def test_control_thread_marker_is_set_by_ctl_main(self):
        # Wiring: through start_ctl/ctl_main and a real command ("nixl
        # resume"), not a thread that sets the marker itself.
        out = self.probe("ctl_wired")
        self.assertEqual(out.get("ctl_passed"), "1",
                         "a wrapped call made while ctl_main serves a command waited at the memory gate: " + repr(out))
        self.assertEqual(out.get("app_waiting"), "1", "an app thread's call passed the held memory gate: " + repr(out))

    def test_plan_counts_a_retain_of_a_reloaded_shared_allocation(self):
        # After a release/load cycle the app holds the re-created handle;
        # retained once more, "release" leaves it resident.
        self.assertEqual(self.probe("plan_reload", case="retained").get("plan"), "0",
                         "plan credited a reloaded shared allocation the app retained again")
        self.assertEqual(self.probe("plan_reload", case="held").get("plan"), str(2 << 20),
                         "plan no longer credits a reloaded shared allocation release frees")
        # The same after replace_alloc moved the allocation (restore path).
        self.assertEqual(self.probe("plan_reload", case="replaced_retained").get("plan"), "0",
                         "plan credited a replaced shared allocation the app still holds a retain of")
        self.assertEqual(self.probe("plan_reload", case="replaced").get("plan"), str(2 << 20),
                         "plan no longer credits a replaced shared allocation release frees")

    def test_lookup_gets_the_wrapper_of_the_version_asked_for(self):
        out = self.probe("lookup")
        lookups = {k: v for k, v in out.items() if "@" in k}
        self.assertEqual(len(lookups), 8, out)
        self.assertEqual([k for k, v in lookups.items() if v != "1"], [], out)
        self.assertEqual(out["called"], "1", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
