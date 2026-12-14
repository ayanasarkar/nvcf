#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What no release can take back is refused by name at "quiesce", before
anything stops; and the library changes nothing for a workload that is never
checkpointed.

Every case runs a workload with the library preloaded (LD_PRELOAD of the
built libnvsnap_gpushare.so) and sends "quiesce" to its control socket.
No NIC, no GPU and no root: fake libibverbs copies open IBDIR/uverbsN
(plain files standing for /dev/infiniband's) and a timerfd as a context's
event file; a signalfd stands for a DEVX event channel; a stub libcuda
answers the driver calls, and cuLaunchKernel through the library's gate is
the workload's progress. A fake NCCL loads a stub plugin "SPCX" (exporting
ncclNetPlugin_v12, ncclGinPlugin_v14 "SPCX_GIN" with GDAKI contexts, and
ncclGinPlugin_v13) and an RMA plugin (ncclRmaPlugin_v13 to v16, and
ncclGinPlugin_v15) as NCCL 2.31 does, and makes DEVX objects through a
fake libmlx5 as NCCL's DOCA layer does. The test checks that

  * the library defines no verbs function: with two copies of libibverbs
    in one process (NIXL bundles its own), each user reaches its own copy,
    as without the library;
  * live GIN contexts refuse, naming the plugin and type; destroyed, they
    count 0 and only the net plugin's RDMA refuses; a plugin that holds no
    RDMA and no context is not refused;
  * NCCL's RMA lookup of ncclGinPlugin_v13 is refused as RMA, and so are
    the tables NCCL looks up by RMA name, ncclRmaPlugin_v13, v14 and v15;
  * a GIN or RMA table of a version the library does not know refuses
    every capture by name;
  * a context or DEVX object created after "quiesce" waits until the gates
    open (none is made while quiesced or released); a context under way at
    "quiesce" refuses it; "release" refuses live contexts and DEVX objects
    before anything goes;
  * the table NCCL gets follows a plugin that fills in an entry later, and
    one its init fills in, with no call through the table in between;
  * one table looked up as v14 and then as v13 gets a v13 copy of its own,
    whose contexts are counted;
  * plugins loaded and unloaded more times than there are slots are still
    counted;
  * DEVX objects NCCL makes (its GDAKI backend) refuse as built-in GIN,
    also after a destroy that failed, and not once destroyed;
  * a NIC doorbell registered for GPU access refuses;
  * one DEVX file alone (NIXL's UCX) is not refused;
  * RDMA left by another user is refused naming the objects that link
    libibverbs; tens of NCCL's own NICs are left out;
  * a refusal closes no gate: the workload's launches go on throughout.

Run: python3 -I tests/gpushare/host/test_net_plugin.py
(IBV_INC names the directory with infiniband/verbs.h; default /usr/include.
CUDA_INC names the one with cuda.h; default /usr/local/cuda/include.)
"""

import os
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_mx_host import CUDA_INC, SRC  # noqa: E402
from test_rdma_nccl import STUB as RDMA_STUB  # noqa: E402
from test_rdma_nccl import rdma_defines  # noqa: E402

IBV_INC = os.environ.get("IBV_INC", "/usr/include")
NDEVS = 48

STUB = RDMA_STUB + r"""
CUresult cuMemHostRegister_v2(void *p, unsigned long s, unsigned f) { (void)p; (void)s; (void)f; return 0; }
CUresult cuMemHostUnregister(void *p) { (void)p; return 0; }
CUresult cuMemHostGetDevicePointer_v2(unsigned long long *d, void *p, unsigned f) { (void)f; *d = (unsigned long long)p; return 0; }
CUresult cuLaunchKernel(void *f, unsigned a, unsigned b, unsigned c, unsigned d, unsigned e, unsigned g,
                        unsigned sm, void *st, void **p, void **x)
{
    (void)f; (void)a; (void)b; (void)c; (void)d; (void)e; (void)g; (void)sm; (void)st; (void)p; (void)x;
    return 0;
}
"""

# A libibverbs copy; MARK tells which (a context's num_comp_vectors).
FAKE = r"""
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/timerfd.h>
#include <unistd.h>

static struct ibv_device devs[%(n)d];
static struct ibv_device *list[%(n)d + 1];
struct ibv_device **ibv_get_device_list(int *n)
{
    for (int i = 0; i < %(n)d; i++) {
        snprintf(devs[i].name, sizeof(devs[i].name), "fake%%d", i);
        list[i] = &devs[i];
    }
    if (n) *n = %(n)d;
    return list;
}
void ibv_free_device_list(struct ibv_device **l) { (void)l; }
const char *ibv_get_device_name(struct ibv_device *d) { return d->name; }
struct ibv_context *ibv_open_device(struct ibv_device *d)
{
    char p[512];
    struct ibv_context *c = calloc(1, sizeof(*c));
    snprintf(p, sizeof(p), "%%s/uverbs%%d", getenv("IBDIR"), (int)(d - devs));
    c->device = d;
    c->cmd_fd = open(p, O_RDWR | O_CLOEXEC);
    c->async_fd = timerfd_create(CLOCK_MONOTONIC, TFD_CLOEXEC);
    c->num_comp_vectors = MARK;
    return c;
}
int ibv_close_device(struct ibv_context *c)
{
    close(c->cmd_fd);
    close(c->async_fd);
    free(c);
    return 0;
}
""" % {"n": NDEVS}

FAKE_MAP = r"""
IBVERBS_1.0 { };
IBVERBS_1.1 {
  global: ibv_get_device_list; ibv_free_device_list; ibv_get_device_name; ibv_open_device; ibv_close_device;
  local: *;
} IBVERBS_1.0;
"""

# libmlx5's DEVX objects; mlx5_fail makes destroys fail (the object stays).
MLX5 = r"""
#include <errno.h>
#include <stdlib.h>
static int live, fail;
void *mlx5dv_devx_obj_create(void *c, const void *i, size_t il, void *o, size_t ol)
{
    (void)c; (void)i; (void)il; (void)o; (void)ol;
    __atomic_add_fetch(&live, 1, __ATOMIC_SEQ_CST);
    return malloc(16);
}
int mlx5dv_devx_obj_destroy(void *o)
{
    if (__atomic_load_n(&fail, __ATOMIC_SEQ_CST)) return EBUSY;
    free(o);
    __atomic_sub_fetch(&live, 1, __ATOMIC_SEQ_CST);
    return 0;
}
int mlx5_live(void) { return __atomic_load_n(&live, __ATOMIC_SEQ_CST); }
void mlx5_fail(int on) { __atomic_store_n(&fail, on, __ATOMIC_SEQ_CST); }
"""

# UCX's IB transport as NIXL bundles it: linked to its own libibverbs copy;
# a DEVX event channel beside its devices.
UCT = r"""
#include <infiniband/verbs.h>
#include <signal.h>
#include <sys/signalfd.h>
int uct_open(int ndev)
{
    int n, mark = -1;
    struct ibv_device **l = ibv_get_device_list(&n);
    for (int i = 0; i < ndev; i++) mark = ibv_open_device(l[i])->num_comp_vectors;
    sigset_t ss;
    sigemptyset(&ss);
    signalfd(-1, &ss, SFD_CLOEXEC);
    return mark;
}
"""

# A net plugin that is also a GIN plugin, as SPCX is; linked to the system
# libibverbs. Its tables are writable: spcx_patch fills in queryLastError.
SPCX = r"""
#include <infiniband/verbs.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/signalfd.h>
#include <unistd.h>

static struct ibv_context *ctx[64];
static int nctx, devx[256], ndevx, mark;
static int init(int ndev, int nx)
{
    int n;
    struct ibv_device **l = ibv_get_device_list(&n);
    for (int i = 0; i < n && i < ndev; i++) {
        if (!(ctx[nctx++] = ibv_open_device(l[i]))) return -2;
        mark = ctx[0]->num_comp_vectors;
    }
    sigset_t ss;
    sigemptyset(&ss);
    for (int i = 0; i < nx; i++)
        if ((devx[ndevx++] = signalfd(-1, &ss, SFD_CLOEXEC)) < 0) return -4;
    return mark;
}
static int fini(void)
{
    while (nctx) ibv_close_device(ctx[--nctx]);
    while (ndevx) close(devx[--ndevx]);
    return 0;
}
struct net { const char *name; int (*init)(int, int); int (*fini)(void); };
const struct net ncclNetPlugin_v12 = { "SPCX", init, fini };

struct handle { int type, version; void *h; size_t size; int needs_proxy; };
static struct handle gdaki = { 3, 1, NULL, 0, 0 };
static int live, slow, entered;
static int create(void *coll, void *cfg, void **x, struct handle **dh)
{
    (void)coll; (void)cfg;
    __atomic_add_fetch(&entered, 1, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&slow, __ATOMIC_SEQ_CST)) usleep(1000); /* spcx_slow: a create under way */
    *x = malloc(1);
    *dh = &gdaki;
    __atomic_add_fetch(&live, 1, __ATOMIC_SEQ_CST);
    return 0;
}
static int destroy(void *x) { free(x); __atomic_sub_fetch(&live, 1, __ATOMIC_SEQ_CST); return 0; }
static int query(void *x, int *e) { (void)x; *e = 0; return 0; }
int spcx_live(void) { return __atomic_load_n(&live, __ATOMIC_SEQ_CST); }
void spcx_slow(int on) { __atomic_store_n(&slow, on, __ATOMIC_SEQ_CST); }
int spcx_entered(void) { return __atomic_load_n(&entered, __ATOMIC_SEQ_CST); }
void *ncclGinPlugin_v14[17];
/* devices is filled in by init, as a plugin may. */
static int devices(int *n) { *n = 4; return 0; }
static int gin_init(void **c, unsigned long f, void *l)
{
    (void)c; (void)f; (void)l;
    ncclGinPlugin_v14[2] = (void *)devices;
    return 0;
}
/* ncclGin_v14_t: init 1st, devices 2nd, createContext 7th, destroyContext 11th, queryLastError 15th. */
void *ncclGinPlugin_v14[17] = { "SPCX_GIN", (void *)gin_init, 0, 0, 0, 0, 0, (void *)create, 0, 0, 0,
                                (void *)destroy };
/* ncclGin_v13_t: createContext 6th, destroyContext 10th. */
void *ncclGinPlugin_v13[21] = { "SPCX_GIN", 0, 0, 0, 0, 0, (void *)create, 0, 0, 0, (void *)destroy };
void spcx_patch(void) { ncclGinPlugin_v14[15] = (void *)query; }
"""

# One table exported under two names, ncclGinPlugin_v14 and _v13 (at one
# address, as a plugin unloaded and another loaded where it was would
# be): createContext and destroyContext where either version has them.
ALIAS = r"""
#include <stdlib.h>
struct handle { int type, version; void *h; size_t size; int needs_proxy; };
static struct handle gdaki = { 3, 1, NULL, 0, 0 };
static int create(void *coll, void *cfg, void **x, struct handle **dh)
{
    (void)coll; (void)cfg;
    *x = malloc(1);
    *dh = &gdaki;
    return 0;
}
static int destroy(void *x) { free(x); return 0; }
void *ncclGinPlugin_v14[21] = { "ALIAS_GIN", 0, 0, 0, 0, 0, (void *)create, (void *)create, 0, 0,
                                (void *)destroy, (void *)destroy };
extern void *ncclGinPlugin_v13[21] __attribute__((alias("ncclGinPlugin_v14")));
"""

# An RMA plugin exporting every table NCCL 2.31 looks up by its own name
# (src/plugin/rma/rma_v1[345].cc), each named for its version, and tables
# of versions this library does not know.
RMAP = r"""
#include <stdlib.h>
struct handle { int type, version; void *h; size_t size; int needs_proxy; };
static struct handle proxy = { 2, 1, NULL, 0, 0 };
static int live;
static int create4(void *coll, void *cfg, void **x, struct handle **dh)
{
    (void)coll; (void)cfg;
    *x = malloc(1);
    *dh = &proxy;
    live++;
    return 0;
}
static int create3(void *coll, void *cfg, void **x)
{
    (void)coll; (void)cfg;
    *x = malloc(1);
    live++;
    return 0;
}
static int destroy(void *x) { free(x); live--; return 0; }
int rmap_live(void) { return live; }
/* ncclRma_v13_t is ncclGin_v13_t: createContext 6th (4 arguments), destroyContext 10th. */
void *ncclRmaPlugin_v13[21] = { "RMA13", 0, 0, 0, 0, 0, (void *)create4, 0, 0, 0, (void *)destroy };
/* ncclRma_v14_t and _v15_t: createContext 6th (3 arguments), destroyContext 10th. */
void *ncclRmaPlugin_v14[21] = { "RMA14", 0, 0, 0, 0, 0, (void *)create3, 0, 0, 0, (void *)destroy };
void *ncclRmaPlugin_v15[21] = { "RMA15", 0, 0, 0, 0, 0, (void *)create3, 0, 0, 0, (void *)destroy };
void *ncclRmaPlugin_v16[21] = { "RMA16", 0, 0, 0, 0, 0, (void *)create3, 0, 0, 0, (void *)destroy };
void *ncclGinPlugin_v15[21] = { "GIN15", 0, 0, 0, 0, 0, 0, (void *)create4, 0, 0, 0, (void *)destroy };
"""

# NCCL 2.31's lookups: the net plugin's table; GIN (v14); RMA
# (ncclRmaPlugin_v13, then ncclGinPlugin_v13); its DOCA layer's libmlx5.
NCCL = r"""
#include <dlfcn.h>
#include <stddef.h>
struct net { const char *name; int (*init)(int, int); int (*fini)(void); };
typedef int (*create_fn)(void *, void *, void **, void **);
typedef int (*create3_fn)(void *, void *, void **);
typedef int (*destroy_fn)(void *);
static void *plugin, *ctxs[64], *objs[64];
static void **gin;
static int nctxs, nobjs, ci, di, cargs = 4;
static void *(*devx_create)(void *, const void *, size_t, void *, size_t);
static int (*devx_destroy)(void *);

int ncclGetVersion(int *v) { *v = 23102; return 0; }
static void *load(const char *path)
{
    if (!plugin) plugin = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    return plugin;
}
int nccl_net(const char *path, int ndev, int ndevx)
{
    const struct net *n = load(path) ? dlsym(plugin, "ncclNetPlugin_v12") : NULL;
    return n ? n->init(ndev, ndevx) : -100;
}
void **nccl_gin(const char *path)
{
    if (!load(path) || !(gin = dlsym(plugin, "ncclGinPlugin_v14"))) return NULL;
    ci = 7, di = 11;
    return gin;
}
void **nccl_rma(const char *path)
{
    if (!load(path) || dlsym(plugin, "ncclRmaPlugin_v13") || !(gin = dlsym(plugin, "ncclGinPlugin_v13"))) return NULL;
    ci = 6, di = 10;
    return gin;
}
int nccl_contexts(int k)
{
    void *dh;
    for (int i = 0; i < k; i++)
        if (cargs == 3 ? ((create3_fn)gin[ci])(NULL, NULL, &ctxs[nctxs++])
                       : ((create_fn)gin[ci])(NULL, NULL, &ctxs[nctxs++], &dh))
            return -1;
    return 0;
}
/* The table sym of the plugin at path, as NCCL looks a version up: its
 * createContext (nargs arguments) at c, destroyContext at d. */
void **nccl_table(const char *path, const char *sym, int c, int d, int nargs)
{
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h || !(gin = dlsym(h, sym))) return NULL;
    ci = c, di = d, cargs = nargs;
    return gin;
}
int nccl_destroy_contexts(void)
{
    while (nctxs)
        if (((destroy_fn)gin[di])(ctxs[--nctxs])) return -1;
    return 0;
}
/* A plugin loaded, a context made and destroyed, the plugin loaded before
 * unloaded (after this one is loaded: each is at an address of its own). */
int nccl_cycle(const char *path)
{
    static void *prev;
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL), *x, *dh;
    void **t = h ? dlsym(h, "ncclGinPlugin_v14") : NULL;
    if (!t || ((create_fn)t[7])(NULL, NULL, &x, &dh) || ((destroy_fn)t[11])(x)) return -1;
    int r = prev ? dlclose(prev) : 0;
    prev = h;
    return r;
}
int nccl_gdaki(int k)
{
    void *h = dlopen("libmlx5.so.1", RTLD_NOW);
    devx_create = h ? (void *(*)(void *, const void *, size_t, void *, size_t))dlsym(h, "mlx5dv_devx_obj_create") : NULL;
    devx_destroy = h ? (int (*)(void *))dlsym(h, "mlx5dv_devx_obj_destroy") : NULL;
    if (!devx_create || !devx_destroy) return -1;
    for (int i = 0; i < k; i++)
        if (!(objs[nobjs++] = devx_create(NULL, NULL, 0, NULL, 0))) return -1;
    return 0;
}
/* The objects whose destroy failed are kept, to try again: how many. */
int nccl_gdaki_free(void)
{
    int n = 0;
    for (int i = 0; i < nobjs; i++)
        if (devx_destroy(objs[i])) objs[n++] = objs[i];
    nobjs = n;
    return n;
}
/* The table looked up as v14, then as v13 (GIN, not RMA); k contexts made
 * through the v13 one. 1 when the two copies differ. */
int nccl_alias(const char *path, int k)
{
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL), *dh, *x;
    void **t14 = h ? dlsym(h, "ncclGinPlugin_v14") : NULL, **t13 = h ? dlsym(h, "ncclGinPlugin_v13") : NULL;
    if (!t14 || !t13) return -1;
    for (int i = 0; i < k; i++)
        if (((create_fn)t13[6])(NULL, NULL, &x, &dh)) return -2;
    return t13 != t14;
}
"""

# The workload: actions from argv, then a thread launching through the
# library's gate; stdin: "ticks", "do ACTION"; EOF ends it.
WORK = r"""
#define _GNU_SOURCE
#include <cuda.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/signalfd.h>
#include <sys/syscall.h>
#include <unistd.h>

static long ticks;
static void *nccl;
static char *tmp;
static int bg_k, bg_gdaki, bg_started, bg_done, bg_result, bg_tid;

static void *sym(const char *n);
static void *bg(void *a)  /* NCCL making contexts on a thread of its own */
{
    (void)a;
    __atomic_store_n(&bg_tid, (int)syscall(SYS_gettid), __ATOMIC_SEQ_CST);
    __atomic_store_n(&bg_started, 1, __ATOMIC_SEQ_CST);
    int r = ((int (*)(int))sym(bg_gdaki ? "nccl_gdaki" : "nccl_contexts"))(bg_k);
    __atomic_store_n(&bg_result, r, __ATOMIC_SEQ_CST);
    __atomic_store_n(&bg_done, 1, __ATOMIC_SEQ_CST);
    return NULL;
}

static void *ticker(void *a)
{
    (void)a;
    for (;;) {
        if (cuLaunchKernel(NULL, 1, 1, 1, 1, 1, 1, 0, NULL, NULL, NULL) == CUDA_SUCCESS)
            __atomic_add_fetch(&ticks, 1, __ATOMIC_RELAXED);
        usleep(1000);
    }
    return NULL;
}

static void *sym(const char *n)
{
    void *f = dlsym(nccl, n);
    if (!f) { printf("error=%s\n", n); exit(3); }
    return f;
}

static void *own_sym(void *h, const char *n)  /* what the plugin has, past the library */
{
    void *(*rd)(void *, const char *) = (void *(*)(void *, const char *))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
    if (!rd) rd = (void *(*)(void *, const char *))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
    if (!rd) rd = (void *(*)(void *, const char *))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.17");
    return rd(h, n);
}

static void act(const char *a)
{
    char path[600], name[64];
    int x, y, c, d;
    snprintf(path, sizeof(path), "%s/libnccl-net-spcx.so", tmp);
    if (sscanf(a, "net:%d:%d", &x, &y) == 2) {
        printf("net=%d\n", ((int (*)(const char *, int, int))sym("nccl_net"))(path, x, y));
    } else if (sscanf(a, "gin:%d", &x) == 1 || sscanf(a, "rma:%d", &x) == 1) {
        void **t = ((void **(*)(const char *))sym(a[0] == 'g' ? "nccl_gin" : "nccl_rma"))(path);
        void *h = dlopen(path, RTLD_NOW | RTLD_NOLOAD);
        if (!t || !h) { printf("error=table\n"); exit(4); }
        printf("copied=%d\n", (void *)t != own_sym(h, a[0] == 'g' ? "ncclGinPlugin_v14" : "ncclGinPlugin_v13"));
        printf("contexts=%d\n", ((int (*)(int))sym("nccl_contexts"))(x));
        printf("plugin_live=%d\n", ((int (*)(void))own_sym(h, "spcx_live"))());
    } else if (sscanf(a, "sym:%63[^:]:%d:%d:%d:%d", name, &c, &d, &y, &x) == 5) {
        snprintf(path, sizeof(path), "%s/libnccl-rma.so", tmp);
        void **t = ((void **(*)(const char *, const char *, int, int, int))sym("nccl_table"))(path, name, c, d, y);
        void *h = dlopen(path, RTLD_NOW | RTLD_NOLOAD);
        if (!t || !h) { printf("error=table\n"); exit(4); }
        printf("copied=%d\n", (void *)t != own_sym(h, name));
        printf("contexts=%d\n", ((int (*)(int))sym("nccl_contexts"))(x));
        printf("rmap_live=%d\n", ((int (*)(void))own_sym(h, "rmap_live"))());
    } else if (sscanf(a, "bgcontexts:%d", &x) == 1 || sscanf(a, "bggdaki:%d", &x) == 1) {
        pthread_t th;
        bg_k = x;
        bg_gdaki = a[2] == 'g';
        printf("bgstarted=%d\n", pthread_create(&th, NULL, bg, NULL) == 0);
    } else if (!strcmp(a, "bgstate") || sscanf(a, "spcxslow:%d", &x) == 1) {
        void *h = dlopen(path, RTLD_NOW | RTLD_NOLOAD), *m = dlopen("libmlx5.so.1", RTLD_NOW | RTLD_NOLOAD);
        if (a[0] == 's' && !h) { printf("error=spcx\n"); exit(4); }
        if (a[0] == 's') ((void (*)(int))own_sym(h, "spcx_slow"))(x);
        printf("bg_started=%d\n", __atomic_load_n(&bg_started, __ATOMIC_SEQ_CST));
        printf("bg_tid=%d\n", __atomic_load_n(&bg_tid, __ATOMIC_SEQ_CST));
        printf("bg_entered=%d\n", h ? ((int (*)(void))own_sym(h, "spcx_entered"))() : 0);
        printf("bg_done=%d\n", __atomic_load_n(&bg_done, __ATOMIC_SEQ_CST));
        printf("bg_result=%d\n", __atomic_load_n(&bg_result, __ATOMIC_SEQ_CST));
        printf("plugin_live=%d\n", h ? ((int (*)(void))own_sym(h, "spcx_live"))() : 0);
        printf("mlx5_live=%d\n", m ? ((int (*)(void))own_sym(m, "mlx5_live"))() : 0);
    } else if (!strcmp(a, "initfill")) {
        /* NCCL 2.31: init, then devices straight from the table. */
        void **t = ((void **(*)(const char *))sym("nccl_gin"))(path);
        int n = 0;
        printf("devices_before=%d\n", t[2] != NULL);
        printf("init=%d\n", ((int (*)(void **, unsigned long, void *))t[1])(NULL, 0, NULL));
        printf("devices_after=%d\n", t[2] != NULL);
        int r = t[2] ? ((int (*)(int *))t[2])(&n) : -1;
        printf("devices_call=%d,%d\n", r, n);
    } else if (sscanf(a, "alias:%d", &x) == 1) {
        snprintf(path, sizeof(path), "%s/libnccl-gin-alias.so", tmp);
        printf("alias=%d\n", ((int (*)(const char *, int))sym("nccl_alias"))(path, x));
    } else if (sscanf(a, "mlx5fail:%d", &x) == 1) {
        void *h = dlopen("libmlx5.so.1", RTLD_NOW | RTLD_NOLOAD);
        if (!h) { printf("error=mlx5\n"); exit(5); }
        ((void (*)(int))dlsym(h, "mlx5_fail"))(x);
        printf("mlx5fail=%d\n", x);
    } else if (!strcmp(a, "gindestroy")) {
        printf("destroyed=%d\n", ((int (*)(void))sym("nccl_destroy_contexts"))());
    } else if (!strcmp(a, "patch")) {
        void **t = ((void **(*)(const char *))sym("nccl_gin"))(path);
        void *h = dlopen(path, RTLD_NOW | RTLD_NOLOAD);
        printf("query_before=%d\n", t[15] != NULL);
        ((void (*)(void))own_sym(h, "spcx_patch"))();
        void *dh, *c;  /* any call through the table */
        ((int (*)(void *, void *, void **, void **))t[7])(NULL, NULL, &c, &dh);
        ((int (*)(void *))t[11])(c);
        int e = 1;
        printf("query_after=%d\n", t[15] != NULL);
        int r = t[15] ? ((int (*)(void *, int *))t[15])(NULL, &e) : -1;
        printf("query_call=%d,%d\n", r, e);
    } else if (sscanf(a, "cycle:%d", &x) == 1) {
        int r = 0;
        for (int i = 0; i < x; i++) {
            snprintf(path, sizeof(path), "%s/spcx%d/libnccl-net-spcx.so", tmp, i);
            r |= ((int (*)(const char *))sym("nccl_cycle"))(path);
        }
        printf("cycled=%d\n", r);
    } else if (sscanf(a, "gdaki:%d", &x) == 1) {
        printf("gdaki=%d\n", ((int (*)(int))sym("nccl_gdaki"))(x));
    } else if (!strcmp(a, "gdakifree")) {
        printf("gdakifree=%d\n", ((int (*)(void))sym("nccl_gdaki_free"))());
    } else if (sscanf(a, "uct:%d", &x) == 1) {
        snprintf(path, sizeof(path), "%s/libuct_ib.so", tmp);
        void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        printf("uct=%d\n", h ? ((int (*)(int))dlsym(h, "uct_open"))(x) : -100);
    } else if (sscanf(a, "nccl:%d", &x) == 1) {
        /* NCCL's own NICs, through libnvsnap_ibv. */
        void *ib = dlopen(getenv("NCCL_IBVERBS_LIB"), RTLD_NOW | RTLD_LOCAL);
        void **(*list)(int *) = ib ? (void **(*)(int *))dlvsym(ib, "ibv_get_device_list", "IBVERBS_1.1") : NULL;
        void *(*op)(void *) = ib ? (void *(*)(void *))dlvsym(ib, "ibv_open_device", "IBVERBS_1.1") : NULL;
        int nd, k = 0;
        void **l = list ? list(&nd) : NULL;
        for (int i = 0; l && i < x; i++) k += op(l[i]) != NULL;
        printf("nccl=%d\n", k);
    } else if (!strcmp(a, "devx1")) {
        sigset_t ss;
        sigemptyset(&ss);
        printf("devx1=%d\n", signalfd(-1, &ss, SFD_CLOEXEC) >= 0);
    } else if (!strcmp(a, "doorbell")) {
        snprintf(path, sizeof(path), "%s/uverbs0", getenv("IBDIR"));
        int fd = open(path, O_RDWR | O_CLOEXEC);
        void *p = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        printf("doorbell=%d\n", cuMemHostRegister(p, 4096, CU_MEMHOSTREGISTER_IOMEMORY | CU_MEMHOSTREGISTER_DEVICEMAP));
    } else {
        printf("error=action %s\n", a);
        exit(2);
    }
}

int main(int argc, char **argv)
{
    tmp = getenv("TESTDIR");
    char nc[600];
    snprintf(nc, sizeof(nc), "%s/libnccl.so.2", tmp);
    nccl = dlopen(nc, RTLD_NOW | RTLD_LOCAL);
    if (!nccl) { printf("error=%s\n", dlerror()); return 3; }
    /* Host memory registered: the library's control thread starts. */
    static char host[4096] __attribute__((aligned(4096)));
    cuMemHostRegister(host, sizeof(host), 0);
    for (int i = 1; i < argc; i++) act(argv[i]);
    pthread_t t;
    pthread_create(&t, NULL, ticker, NULL);
    printf("ready\n");
    fflush(stdout);
    char line[256];
    while (fgets(line, sizeof(line), stdin)) {
        line[strcspn(line, "\n")] = 0;
        if (!strcmp(line, "ticks")) printf("ticks=%ld\n", __atomic_load_n(&ticks, __ATOMIC_RELAXED));
        else if (!strncmp(line, "do ", 3)) act(line + 3);
        printf("done\n");
        fflush(stdout);
    }
    return 0;
}
"""

GIN_TAIL = "GPU kernels hold NIC queues and doorbells that no release can take back"
GIN_TEXT = ("err NCCL GIN is in use (%d device context(s), plugin SPCX_GIN, type GDAKI): GPU kernels hold NIC "
            "queues and doorbells that no release can take back")
NET_TEXT = "err NCCL net plugin SPCX holds RDMA (%d device file(s), %d DEVX event file(s)): not releasable yet"


class Phase0(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(IBV_INC, "infiniband/verbs.h")) or \
                not os.path.exists(os.path.join(CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc, infiniband/verbs.h (IBV_INC) and cuda.h (CUDA_INC)")
        cls.tmp = t = tempfile.mkdtemp()
        cls.ib = os.path.join(t, "ib")
        os.mkdir(cls.ib)
        for i in range(NDEVS):
            with open(os.path.join(cls.ib, "uverbs%d" % i), "wb") as f:
                f.write(b"\0" * 4096)
        for name, text in (("fake.c", FAKE), ("fake.map", FAKE_MAP), ("mlx5.c", MLX5), ("uct.c", UCT),
                           ("spcx.c", SPCX), ("alias.c", ALIAS), ("rmap.c", RMAP), ("nccl.c", NCCL), ("work.c", WORK),
                           ("stub.c", STUB)):
            with open(os.path.join(t, name), "w") as f:
                f.write(text)

        def cc(*args):
            subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", IBV_INC, "-I", SRC, "-I", CUDA_INC,
                            *args], check=True)
        # Two libibverbs copies: the system's, and one bundled as NIXL's is.
        sysdir, bundir = os.path.join(t, "verbs"), os.path.join(t, "bun")
        os.mkdir(sysdir)
        os.mkdir(bundir)
        bundled = "libibverbs-f44649ea.so.1.14.48.0"
        cc("-shared", "-fPIC", "-DMARK=1", "-Wl,-soname,libibverbs.so.1",
           "-Wl,--version-script=" + os.path.join(t, "fake.map"), "-o", os.path.join(sysdir, "libibverbs.so.1"),
           os.path.join(t, "fake.c"))
        cc("-shared", "-fPIC", "-DMARK=2", "-Wl,-soname," + bundled,
           "-Wl,--version-script=" + os.path.join(t, "fake.map"), "-o", os.path.join(bundir, bundled),
           os.path.join(t, "fake.c"))
        cc("-shared", "-fPIC", "-Wl,-soname,libmlx5.so.1", "-o", os.path.join(t, "libmlx5.so.1"),
           os.path.join(t, "mlx5.c"))
        cc("-shared", "-fPIC", "-o", os.path.join(t, "libuct_ib.so"), os.path.join(t, "uct.c"),
           os.path.join(bundir, bundled), "-Wl,-rpath," + bundir)
        spcx = os.path.join(t, "libnccl-net-spcx.so")
        cc("-shared", "-fPIC", "-o", spcx, os.path.join(t, "spcx.c"),
           "-L" + sysdir, "-l:libibverbs.so.1", "-Wl,-rpath," + sysdir)
        cc("-shared", "-fPIC", "-o", os.path.join(t, "libnccl-gin-alias.so"), os.path.join(t, "alias.c"))
        cc("-shared", "-fPIC", "-o", os.path.join(t, "libnccl-rma.so"), os.path.join(t, "rmap.c"))
        for i in range(6):  # copies, each loaded at an address of its own
            os.mkdir(os.path.join(t, "spcx%d" % i))
            shutil.copy(spcx, os.path.join(t, "spcx%d" % i, "libnccl-net-spcx.so"))
        cc("-shared", "-fPIC", "-Wl,-soname,libnccl.so.2", "-o", os.path.join(t, "libnccl.so.2"),
           os.path.join(t, "nccl.c"), "-ldl")
        cc("-shared", "-fPIC", "-o", os.path.join(t, "libcuda.so.1"), os.path.join(t, "stub.c"))
        cc("-o", os.path.join(t, "work"), os.path.join(t, "work.c"), os.path.join(t, "libcuda.so.1"),
           "-Wl,-rpath," + t, "-ldl", "-lpthread")
        ibv = os.path.join(t, "libnvsnap_ibv.so")
        cc("-fPIC", "-shared", "-fvisibility=hidden", "-Wl,--version-script=" + os.path.join(SRC, "nvsnap_ibv.map"),
           "-Wl,-soname,libnvsnap_ibv.so", "-o", ibv, os.path.join(SRC, "nvsnap_ibv.c"), "-ldl", "-lpthread")
        # The library as the Makefile builds it, with this test's device
        # directory, a timerfd for a verbs event file and a signalfd for a
        # DEVX one.
        cls.shim = os.path.join(t, "libnvsnap_gpushare.so")
        cc("-fpatchable-function-entry=4", "-fPIC", "-shared", *rdma_defines(cls.ib),
           "-DGPUSHARE_DEVX_EVENT=\"anon_inode:[signalfd]\"", "-o", cls.shim, os.path.join(SRC, "gpushare.c"),
           "-ldl", "-lpthread")
        cls.env = dict(os.environ, LD_LIBRARY_PATH=t, IBDIR=cls.ib, TESTDIR=t, NCCL_IBVERBS_LIB=ibv,
                       NVSNAP_IBV_REAL_LIB=os.path.join(sysdir, "libibverbs.so.1"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def start(self, *actions, preload=True):
        env = dict(self.env, LD_PRELOAD=self.shim) if preload else self.env
        p = subprocess.Popen([os.path.join(self.tmp, "work"), *actions], env=env, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.addCleanup(p.stdin.close)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.proc, self.buf = p, b""
        return self.read_until("ready")

    def read_until(self, last):
        """KEY=VALUE lines up to the line last (read unbuffered: a line
        buffered and not yet seen would hide behind a select)."""
        out, fd = {}, self.proc.stdout.fileno()
        while True:
            while b"\n" not in self.buf:
                r, _, _ = select.select([fd], [], [], 30)
                if not r:
                    self.fail("workload silent: %r" % out)
                chunk = os.read(fd, 4096)
                if not chunk:
                    self.fail("workload ended: %r" % out)
                self.buf += chunk
            line, self.buf = self.buf.split(b"\n", 1)
            line = line.decode().strip()
            if line == last:
                return out
            if "=" in line:
                k, v = line.split("=", 1)
                out[k] = v

    def send(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        return self.read_until("done")

    def ticks(self):
        return int(self.send("ticks")["ticks"])

    def ctl(self, cmd):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        s.settimeout(30)
        try:
            s.connect("\0nvsnap-gpushare.%d" % self.proc.pid)
            s.send(cmd.encode())
            return s.recv(4096).split(b"\0")[0].decode()
        finally:
            s.close()

    def quiesce(self):
        """quiesce's reply; after a refusal the workload's launches go on
        (counted from when the reply came: launches made while "quiesce"
        ran do not hide a gate it left closed)."""
        reply = self.ctl("quiesce")
        if reply != "ok quiesced":
            t0 = self.ticks()
            time.sleep(0.1)
            self.assertGreater(self.ticks(), t0 + 10, "launches stopped after a refusal: " + reply)
        return reply

    def test_no_verbs_symbols_and_each_copy_reaches_its_own(self):
        syms = subprocess.run(["nm", "-D", "--defined-only", self.shim], capture_output=True, text=True).stdout
        self.assertNotRegex(syms, r"\b(ibv_|mlx5dv_|nccl)\w*", "the library defines a verbs or NCCL symbol")
        plain = self.start("uct:1", "net:1:0", preload=False)
        self.assertEqual((plain["uct"], plain["net"]), ("2", "1"), plain)
        self.assertEqual(self.start("uct:1", "net:1:0"), plain, "the library changed which libibverbs a user reached")

    def test_gin_contexts_refused_then_only_the_net_plugin(self):
        out = self.start("net:4:3", "gin:2")
        self.assertEqual((out["net"], out["copied"], out["contexts"], out["plugin_live"]), ("1", "1", "0", "2"), out)
        self.assertEqual(self.quiesce(), GIN_TEXT % 2)
        self.assertEqual(self.send("do gindestroy")["destroyed"], "0")
        self.assertEqual(self.quiesce(), NET_TEXT % (8, 3))

    def test_plugin_with_neither_rdma_nor_context_is_not_refused(self):
        self.start("gin:3")
        self.send("do gindestroy")
        self.assertEqual(self.quiesce(), "ok quiesced")

    def test_rma_lookup_is_refused_as_rma(self):
        out = self.start("rma:2")
        self.assertEqual((out["copied"], out["plugin_live"]), ("1", "2"), out)
        self.assertEqual(self.quiesce(), "err NCCL RMA is in use (2 context(s), plugin SPCX_GIN): not releasable yet")

    def test_every_rma_version_nccl_looks_up_is_counted(self):
        # NCCL 2.31 looks ncclRmaPlugin_v15, _v14 and _v13 up by name; only
        # a plugin without any of them reaches the ncclGinPlugin_v13 fallback.
        for symbol, name, nargs in (("ncclRmaPlugin_v13", "RMA13", 4), ("ncclRmaPlugin_v14", "RMA14", 3),
                                    ("ncclRmaPlugin_v15", "RMA15", 3)):
            with self.subTest(symbol=symbol):
                out = self.start("sym:%s:6:10:%d:2" % (symbol, nargs))
                self.assertEqual((out["contexts"], out["rmap_live"]), ("0", "2"), out)
                self.assertEqual(self.quiesce(),
                                 "err NCCL RMA is in use (2 context(s), plugin %s): not releasable yet" % name)
                self.assertEqual(out["copied"], "1", out)
                self.assertEqual(self.send("do gindestroy")["destroyed"], "0")
                self.assertEqual(self.quiesce(), "ok quiesced")

    def test_gin_or_rma_table_of_an_unknown_version_refuses_every_capture(self):
        for symbol, name, kind in (("ncclRmaPlugin_v16", "RMA16", "RMA"), ("ncclGinPlugin_v15", "GIN15", "GIN")):
            with self.subTest(symbol=symbol):
                out = self.start("sym:%s:6:10:3:0" % symbol)
                self.assertEqual((out["copied"], out["rmap_live"]), ("0", "0"), out)
                self.assertEqual(self.quiesce(), "err NCCL %s plugin %s (%s) is loaded and its contexts are not "
                                 "counted: %s use cannot be ruled out" % (kind, name, symbol, kind))

    def test_context_created_after_quiesce_waits_for_resume(self):
        out = self.start("gin:0")
        self.assertEqual(out["plugin_live"], "0", out)
        self.assertEqual(self.quiesce(), "ok quiesced")
        self.assertEqual(self.send("do bgcontexts:2")["bgstarted"], "1")
        self.wait_bg_asleep()
        out = self.send("do bgstate")
        self.assertEqual((out["bg_entered"], out["bg_done"], out["plugin_live"]), ("0", "0", "0"),
                         "a context was made after quiesce: %s" % out)
        rel = self.ctl("release")
        self.assertTrue(rel.startswith("ok released "), rel)
        out = self.send("do bgstate")
        self.assertEqual((out["bg_done"], out["plugin_live"]), ("0", "0"), "a context was made after release: %s" % out)
        for cmd in ("load", "remap", "resume"):  # the rollback the tool sends
            rep = self.ctl(cmd)
            self.assertTrue(rep.startswith("ok"), "%s: %s" % (cmd, rep))
        for _ in range(300):
            out = self.send("do bgstate")
            if out["bg_done"] == "1":
                break
            time.sleep(0.01)
        self.assertEqual((out["bg_done"], out["bg_result"], out["plugin_live"]), ("1", "0", "2"), out)
        self.assertEqual(self.quiesce(), GIN_TEXT % 2)

    def wait_bg(self, key):
        """bgstate once key is 1 (up to 3 s)."""
        for _ in range(300):
            out = self.send("do bgstate")
            if out[key] != "0":
                return out
            time.sleep(0.01)
        self.fail("%s never set: %s" % (key, out))

    def wait_bg_asleep(self):
        """bgstate once the background thread has started and sleeps (held
        at the gate), up to 3 s; fails if it finished instead."""
        out = self.wait_bg("bg_started")
        stat = "/proc/%d/task/%s/stat" % (self.proc.pid, out["bg_tid"])
        for _ in range(300):
            out = self.send("do bgstate")
            self.assertEqual(out["bg_done"], "0", "the thread was not held: %s" % out)
            try:
                with open(stat) as f:
                    if f.read().rsplit(")", 1)[1].split()[0] == "S":
                        return out
            except FileNotFoundError:
                self.fail("the thread ended: %s" % out)
            time.sleep(0.01)
        self.fail("the thread never slept: %s" % out)

    def test_release_refuses_live_contexts_before_anything_goes(self):
        # "hold" closes the launch gate alone (a release takes it as
        # quiesced); the contexts made before it refuse the release.
        self.start("gin:2")
        rep = self.ctl("hold")
        self.assertTrue(rep.startswith("ok"), rep)
        self.assertEqual(self.ctl("release"), GIN_TEXT % 2)
        rep = self.ctl("resume")
        self.assertTrue(rep.startswith("ok"), rep)
        t0 = self.ticks()
        time.sleep(0.1)
        self.assertGreater(self.ticks(), t0 + 10, "launches stopped after the refused release")

    def test_devx_object_created_after_quiesce_waits_for_resume(self):
        # NCCL's GDAKI (its DOCA layer) makes DEVX objects through what it
        # looked up with dlsym; none is made while quiesced or released.
        out = self.start("gdaki:0")
        self.assertEqual(out["gdaki"], "0", out)
        self.assertEqual(self.quiesce(), "ok quiesced")
        self.assertEqual(self.send("do bggdaki:2")["bgstarted"], "1")
        self.wait_bg_asleep()
        out = self.send("do bgstate")
        self.assertEqual((out["bg_done"], out["mlx5_live"]), ("0", "0"), "a DEVX object was made after quiesce: %s" % out)
        rel = self.ctl("release")
        self.assertTrue(rel.startswith("ok released "), rel)
        out = self.send("do bgstate")
        self.assertEqual((out["bg_done"], out["mlx5_live"]), ("0", "0"), "a DEVX object was made after release: %s" % out)
        for cmd in ("load", "remap", "resume"):
            rep = self.ctl(cmd)
            self.assertTrue(rep.startswith("ok"), "%s: %s" % (cmd, rep))
        out = self.wait_bg("bg_done")
        self.assertEqual((out["bg_result"], out["mlx5_live"]), ("0", "2"), out)
        self.assertEqual(self.quiesce(), "err NCCL GIN is in use (2 DEVX object(s), plugin NCCL built-in, type "
                         "GDAKI): GPU kernels hold NIC queues and doorbells that no release can take back")

    def test_release_refuses_live_devx_objects_before_anything_goes(self):
        self.start("gdaki:2")
        rep = self.ctl("hold")
        self.assertTrue(rep.startswith("ok"), rep)
        self.assertEqual(self.ctl("release"), "err 2 DEVX object(s) made through dlsym are live or being made (NCCL "
                         "GIN's GDAKI, or another user): " + GIN_TAIL)
        rep = self.ctl("resume")
        self.assertTrue(rep.startswith("ok"), rep)

    def test_context_under_way_at_quiesce_is_refused(self):
        self.start("gin:0")
        self.send("do spcxslow:1")
        self.assertEqual(self.send("do bgcontexts:1")["bgstarted"], "1")
        self.wait_bg("bg_entered")  # inside the plugin's createContext
        self.assertEqual(self.quiesce(), "err NCCL GIN is in use (1 device context(s), plugin SPCX_GIN, type unknown): "
                         "GPU kernels hold NIC queues and doorbells that no release can take back")
        self.send("do spcxslow:0")
        for _ in range(300):
            out = self.send("do bgstate")
            if out["bg_done"] == "1":
                break
            time.sleep(0.01)
        self.assertEqual((out["bg_done"], out["bg_result"], out["plugin_live"]), ("1", "0", "1"), out)

    def test_table_follows_an_entry_the_plugin_fills_in(self):
        out = self.start("patch")
        self.assertEqual((out["query_before"], out["query_after"], out["query_call"]), ("0", "1", "0,0"), out)

    def test_table_follows_an_entry_init_fills_in(self):
        out = self.start("initfill")
        self.assertEqual((out["devices_before"], out["init"], out["devices_after"], out["devices_call"]),
                         ("0", "0", "1", "0,4"), out)

    def test_one_table_at_two_versions_gets_a_copy_each(self):
        out = self.start("alias:2")
        self.assertEqual(out["alias"], "1", out)
        self.assertEqual(self.quiesce(), "err NCCL GIN is in use (2 device context(s), plugin ALIAS_GIN, type GDAKI): "
                         "GPU kernels hold NIC queues and doorbells that no release can take back")

    def test_more_plugin_loads_than_slots_are_counted(self):
        out = self.start("cycle:6", "gin:1")
        self.assertEqual(out["cycled"], "0", out)
        self.assertEqual(self.quiesce(), GIN_TEXT % 1)

    def test_nccl_devx_objects_are_builtin_gin(self):
        out = self.start("gdaki:5")
        self.assertEqual(out["gdaki"], "0", out)
        self.assertEqual(self.quiesce(), "err NCCL GIN is in use (5 DEVX object(s), plugin NCCL built-in, type "
                         "GDAKI): GPU kernels hold NIC queues and doorbells that no release can take back")
        self.send("do gdakifree")
        self.assertEqual(self.quiesce(), "ok quiesced")

    def test_devx_object_whose_destroy_failed_still_refuses(self):
        out = self.start("gdaki:3", "mlx5fail:1")
        self.assertEqual((out["gdaki"], out["mlx5fail"]), ("0", "1"), out)
        self.assertEqual(self.send("do gdakifree")["gdakifree"], "3")
        self.assertEqual(self.quiesce(), "err NCCL GIN is in use (3 DEVX object(s), plugin NCCL built-in, type "
                         "GDAKI): GPU kernels hold NIC queues and doorbells that no release can take back")
        self.send("do mlx5fail:0")
        self.assertEqual(self.send("do gdakifree")["gdakifree"], "0")
        self.assertEqual(self.quiesce(), "ok quiesced")

    def test_gpu_mapped_doorbell_is_refused(self):
        out = self.start("doorbell")
        self.assertEqual(out["doorbell"], "0", out)
        self.assertEqual(self.quiesce(), "err 1 NIC doorbell page(s) registered for GPU access (GPU-initiated "
                         "networking, as NCCL GIN's GDAKI): GPU kernels hold NIC queues and doorbells that no "
                         "release can take back")

    def test_one_devx_file_alone_is_not_refused(self):
        out = self.start("devx1")
        self.assertEqual(out["devx1"], "1", out)
        self.assertEqual(self.quiesce(), "ok quiesced")

    def test_other_rdma_names_the_objects_linking_libibverbs(self):
        out = self.start("uct:2")
        self.assertEqual(out["uct"], "2", out)
        self.assertEqual(self.quiesce(), "err 4 RDMA device file(s) open, 0 mapped, 1 DEVX event file(s), outside "
                         "NCCL's verbs library (objects linking libibverbs: %s/libuct_ib.so): CRIU cannot dump them"
                         % self.tmp)

    def test_tens_of_nics_of_nccl_are_all_left_out(self):
        out = self.start("nccl:40")
        self.assertEqual(out["nccl"], "40", out)
        self.assertEqual(self.quiesce(), "ok quiesced")


if __name__ == "__main__":
    unittest.main(verbosity=2)
