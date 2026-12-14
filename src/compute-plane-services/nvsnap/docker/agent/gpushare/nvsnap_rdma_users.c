/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
/*
 * What holds RDMA outside libnvsnap_ibv, and NCCL's GIN and net plugins (one
 * translation unit with gpushare.c, included at its end).
 *
 * NCCL's own verbs go through libnvsnap_ibv (NCCL_IBVERBS_LIB), which
 * "release" closes. What NCCL GIN, an NCCL RMA plugin and an external net
 * plugin hold cannot be released yet: "quiesce" refuses it by name before
 * any gate closes, and the workload runs on unchanged (docs/design/
 * GPUSHARE.md, "NCCL GIN and net plugins").
 *
 * The library defines no verbs function: every user of libibverbs (one
 * process can load several copies: NIXL bundles its own) reaches its own
 * copy as without it. What it sees, it sees through lookups NCCL and its
 * libraries make with dlsym on a handle, and it changes nothing those calls
 * return but a pointer to a function that calls the one asked for:
 *
 * - GIN and RMA plugin contexts. NCCL names each table ncclGinPlugin_vN or
 *   ncclRmaPlugin_vN (N its version: NCCL 2.31 looks GIN v14 and v13 up,
 *   and RMA v15, v14 and v13; ncclRma_v13_t is ncclGin_v13_t). A lookup of
 *   a version whose table this library knows gets a copy of the plugin's
 *   table. Each of its functions calls the plugin's current entry (an
 *   entry the plugin fills in or clears later is filled in or cleared in
 *   the copy at the next call, and as each call returns: NCCL calls
 *   devices right after init, which may fill it in); createContext and
 *   destroyContext also count live contexts, and one under way counts. A
 *   table looked up under another version (or role) gets a copy of its
 *   own. NCCL's RMA loader looks ncclGinPlugin_v13 up right after
 *   ncclRmaPlugin_v13 is not found on the same handle (NCCL 2.31
 *   src/plugin/rma/rma_v13.cc): that lookup gets a copy of its own,
 *   counted as RMA. Any other name of either form (a version not known
 *   here: a later NCCL's), or more loaded tables than slots, is handed out
 *   as it is and refuses every capture by name (its contexts cannot be
 *   counted). A slot whose contexts are all destroyed and whose plugin is
 *   unloaded is used again, only if no other lookup took it meanwhile (its
 *   generation).
 *   From a "quiesce" that drained (the memory gate closed) until the gates
 *   open again, a createContext waits before it reaches the plugin: no
 *   context is made while the process is quiesced or released. One under
 *   way when the gate closed refuses that "quiesce" (and "release").
 * - GIN in NCCL's own GDAKI backend. Its DOCA layer (src/transport/net_ib/
 *   gdaki/doca-gpunetio, built with DOCA_VERBS_USE_NET_WRAPPER) dlopens
 *   libmlx5 and looks mlx5dv_devx_obj_create and _destroy up with dlsym;
 *   its queue pairs and completion queues are such objects, and nothing
 *   else in NCCL makes them. A lookup of these gets a function that calls
 *   libmlx5's and counts live objects with the address that made each:
 *   objects made from libnccl are GIN's, live until NCCL tears GIN down.
 *   As for a createContext, a create waits while the process is quiesced
 *   or released, and "release" refuses any object live or under way.
 *   NCCL's GIN proxy backend (host-initiated, over NCCL's own verbs) is
 *   not seen.
 * - NIC doorbells mapped for GPU access: a host registration with
 *   CU_MEMHOSTREGISTER_IOMEMORY over a mapping of an RDMA device (DOCA
 *   exports a queue pair's doorbell so, doca_gpu_verbs_export_uar): a GPU
 *   kernel rings the NIC itself (GDAKI, in NCCL or a plugin).
 * - Net plugins. A lookup of ncclNetPlugin_v* or ncclCollNetPlugin_v*
 *   records the plugin's name and object. A plugin that links libibverbs
 *   holds the RDMA files left outside libnvsnap_ibv.
 *
 * Addresses are resolved to objects (dladdr, dl_iterate_phdr) only when
 * "quiesce" asks, outside the state lock. A child of fork starts with no
 * contexts or objects counted.
 */
#include <elf.h>
#include <stdbool.h>

#define USERS_PATH 256
#define NCCL_SLOTS 4
#define NCCL_NAME 64
#define GIN_MAX_PTRS 21 /* ncclGin_v13_t, ncclRma_v14_t, _v15_t; ncclGin_v14_t has 17 */
#define NCCL_INTERNAL_ERROR 3

typedef int nres; /* ncclResult_t */

/* Taken only around these tables' own fields; never across a call. */
static pthread_mutex_t nccl_mu = PTHREAD_MUTEX_INITIALIZER;

enum { ROLE_GIN, ROLE_RMA };
/* The tables known here: ncclGin_v13_t (also ncclRma_v13_t), ncclGin_v14_t,
 * ncclRma_v14_t, ncclRma_v15_t (src/include/plugin/gin, rma). */
enum { LAY_GIN13, LAY_GIN14, LAY_RMA14, LAY_RMA15, N_LAYS };
static const struct layout {
    int np, ci, di; /* entries; createContext's, destroyContext's */
} lays[N_LAYS] = { { 21, 6, 10 }, { 17, 7, 11 }, { 21, 6, 10 }, { 21, 6, 10 } };
static struct gin_table {
    const void *orig;         /* the plugin's table */
    void *copy[GIN_MAX_PTRS]; /* what NCCL gets */
    int lay, np, ci, di, role, used;
    unsigned gen;  /* times the slot was taken */
    long live;     /* contexts created and not destroyed */
    long creating; /* createContext calls under way (atomic) */
    int type;      /* netDeviceType of the last one, -1 none */
} gins[NCCL_SLOTS];
/* A table whose contexts are not counted: "NAME (SYMBOL)", and its role. */
static char gin_uncounted[NCCL_NAME + 32];
static int gin_uncounted_role;

static struct net_plugin {
    const void *orig;
    char name[NCCL_NAME], path[USERS_PATH];
} nets[NCCL_SLOTS];
static int n_nets;

static void table_name(const void *table, char *out)
{
    const char *s = *(const char *const volatile *)table; /* every NCCL plugin table starts with its name */
    snprintf(out, NCCL_NAME, "%s", s && *s ? s : "(unnamed)");
}

/* The plugin's entry i now. */
static void *gin_cur(int s, int i)
{
    return ((void *const volatile *)gins[s].orig)[i];
}

static void gin_sync(int s);

/* A createContext starts: counted as under way, unless the memory gate is
 * closed ("quiesce" drained, and the gates have not opened since), when it
 * waits for them to open. Counted before the gate is looked at, and the
 * gate closed before "quiesce" counts: either this sees it closed, or
 * "quiesce" sees this under way (gin_refuse). */
static void gin_create_enter(int s)
{
    for (;;) {
        __atomic_add_fetch(&gins[s].creating, 1, __ATOMIC_SEQ_CST);
        if (!__atomic_load_n(&mgate.closed, __ATOMIC_SEQ_CST)) return;
        __atomic_sub_fetch(&gins[s].creating, 1, __ATOMIC_SEQ_CST);
        pthread_mutex_lock(&gate_mu);
        while (mgate.closed) pthread_cond_wait(&gate_cv, &gate_mu);
        pthread_mutex_unlock(&gate_mu);
    }
}

/* It returned r: under way no more, and live if it made one (both at once,
 * for gin_refuse). */
static void gin_create_exit(int s, nres r, int type)
{
    pthread_mutex_lock(&nccl_mu);
    if (r == 0) {
        gins[s].live++;
        gins[s].type = type;
    }
    __atomic_sub_fetch(&gins[s].creating, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&nccl_mu);
}

static nres gin_create(int s, void *coll, void *cfg, void **ctx, void **dh)
{
    gin_create_enter(s);
    gin_sync(s);
    nres (*f)(void *, void *, void **, void **) = (nres(*)(void *, void *, void **, void **))gin_cur(s, gins[s].ci);
    nres r = f ? f(coll, cfg, ctx, dh) : NCCL_INTERNAL_ERROR;
    gin_sync(s);
    gin_create_exit(s, r, r == 0 && dh && *dh ? *(const int *)*dh : -1); /* ncclNetDeviceHandle_v11_t.netDeviceType */
    return r;
}

/* ncclRma_v14_t and _v15_t: no device handle. */
static nres gin_create3(int s, void *coll, void *cfg, void **ctx)
{
    gin_create_enter(s);
    gin_sync(s);
    nres (*f)(void *, void *, void **) = (nres(*)(void *, void *, void **))gin_cur(s, gins[s].ci);
    nres r = f ? f(coll, cfg, ctx) : NCCL_INTERNAL_ERROR;
    gin_sync(s);
    gin_create_exit(s, r, -1);
    return r;
}

static nres gin_destroy(int s, void *ctx)
{
    gin_sync(s);
    nres (*f)(void *) = (nres(*)(void *))gin_cur(s, gins[s].di);
    if (!f) return NCCL_INTERNAL_ERROR;
    nres r = f(ctx);
    gin_sync(s);
    if (r == 0) {
        pthread_mutex_lock(&nccl_mu);
        if (gins[s].live > 0) gins[s].live--;
        pthread_mutex_unlock(&nccl_mu);
    }
    return r;
}

/* One function per entry, per slot: the entry's own prototype
 * (src/include/plugin/gin/gin_v13.h, gin_v14.h, rma/rma_v14.h,
 * rma_v15.h; rma_v13.h is gin_v13.h), calling the plugin's
 * current entry. The copy follows the plugin's table again when the call
 * returns: NCCL calls an entry init filled in (devices) straight from the
 * copy, with no call through it in between. */
#define GIN_FWD(s, v, i, P, A)                         \
    static nres gin##v##_##i##_##s P                   \
    {                                                  \
        gin_sync(s);                                   \
        nres(*fn_) P = (nres(*) P)gin_cur(s, i);       \
        nres r_ = fn_ ? fn_ A : NCCL_INTERNAL_ERROR;   \
        gin_sync(s);                                   \
        return r_;                                     \
    }
#define GIN_COMMON(s, v, X)                                \
    X(s, v, 1, (void **a, uint64_t b, void *c), (a, b, c)) \
    X(s, v, 2, (int *a), (a))
#define GIN_V14(s, X)                                                                                        \
    GIN_COMMON(s, 14, X)                                                                                     \
    X(s, 14, 3, (void *a), (a))                                                                              \
    X(s, 14, 4, (int a, void *b), (a, b))                                                                    \
    X(s, 14, 5, (void *a, int b, void *c, void **d), (a, b, c, d))                                           \
    X(s, 14, 6, (void *a, void **b, int c, int d, void *e, void **g), (a, b, c, d, e, g))                    \
    X(s, 14, 8, (void *a, void *b, size_t c, int d, uint64_t e, void **g, void **h), (a, b, c, d, e, g, h))  \
    X(s, 14, 9, (void *a, void *b, size_t c, int d, uint64_t e, int g, uint64_t h, void **k, void **l),      \
      (a, b, c, d, e, g, h, k, l))                                                                           \
    X(s, 14, 10, (void *a, void *b), (a, b))                                                                 \
    X(s, 14, 12, (void *a), (a))                                                                             \
    X(s, 14, 13, (void *a), (a))                                                                             \
    X(s, 14, 14, (void *a), (a))                                                                             \
    X(s, 14, 15, (void *a, bool *b), (a, b))                                                                 \
    X(s, 14, 16, (void *a), (a))
#define GIN_V13(s, X)                                                                                        \
    GIN_COMMON(s, 13, X)                                                                                     \
    X(s, 13, 3, (int a, void *b), (a, b))                                                                    \
    X(s, 13, 4, (void *a, int b, void *c, void **d), (a, b, c, d))                                           \
    X(s, 13, 5, (void *a, void **b, int c, int d, void *e, void **g), (a, b, c, d, e, g))                    \
    X(s, 13, 7, (void *a, void *b, size_t c, int d, uint64_t e, void **g, void **h), (a, b, c, d, e, g, h))  \
    X(s, 13, 8, (void *a, void *b, size_t c, int d, uint64_t e, int g, uint64_t h, void **k, void **l),      \
      (a, b, c, d, e, g, h, k, l))                                                                           \
    X(s, 13, 9, (void *a, void *b), (a, b))                                                                  \
    X(s, 13, 11, (void *a), (a))                                                                             \
    X(s, 13, 12, (void *a), (a))                                                                             \
    X(s, 13, 13, (void *a, int b, uint64_t c, void *d, size_t e, uint64_t g, void *h, uint32_t k, void **l), \
      (a, b, c, d, e, g, h, k, l))                                                                           \
    X(s, 13, 14,                                                                                             \
      (void *a, int b, uint64_t c, void *d, size_t e, uint64_t g, void *h, uint32_t k, uint64_t l, void *m,  \
       uint64_t o, uint32_t q, void **r),                                                                    \
      (a, b, c, d, e, g, h, k, l, m, o, q, r))                                                               \
    X(s, 13, 15, (void *a, int b, uint64_t c, void *d, size_t e, uint64_t g, void *h, uint32_t k, void **l), \
      (a, b, c, d, e, g, h, k, l))                                                                           \
    X(s, 13, 16, (void *a, int b, void *c, uint32_t d, void **e), (a, b, c, d, e))                           \
    X(s, 13, 17, (void *a, void *b, int *c), (a, b, c))                                                      \
    X(s, 13, 18, (void *a), (a))                                                                             \
    X(s, 13, 19, (void *a, bool *b), (a, b))                                                                 \
    X(s, 13, 20, (void *a), (a))
/* ncclRma_v14_t and _v15_t: alike but for iput, iputSignal and iget (v15
 * adds optFlags). */
#define RMA_COMMON(s, v, X)                                                                                  \
    GIN_COMMON(s, v, X)                                                                                      \
    X(s, v, 3, (int a, void *b), (a, b))                                                                     \
    X(s, v, 4, (void *a, int b, void *c, void **d), (a, b, c, d))                                            \
    X(s, v, 5, (void *a, void **b, int c, int d, void *e, void **g), (a, b, c, d, e, g))                     \
    X(s, v, 7, (void *a, void *b, size_t c, int d, uint64_t e, void **g), (a, b, c, d, e, g))                \
    X(s, v, 8, (void *a, void *b, size_t c, int d, uint64_t e, int g, uint64_t h, void **k),                 \
      (a, b, c, d, e, g, h, k))                                                                              \
    X(s, v, 9, (void *a, void *b), (a, b))                                                                   \
    X(s, v, 11, (void *a), (a))                                                                              \
    X(s, v, 12, (void *a), (a))                                                                              \
    X(s, v, 16, (void *a, int b, void *c, uint32_t d, void **e), (a, b, c, d, e))                            \
    X(s, v, 17, (void *a, void *b, int *c), (a, b, c))                                                       \
    X(s, v, 18, (void *a), (a))                                                                              \
    X(s, v, 19, (void *a, bool *b), (a, b))                                                                  \
    X(s, v, 20, (void *a), (a))
#define RMA_V14(s, X)                                                                                        \
    RMA_COMMON(s, 24, X)                                                                                     \
    X(s, 24, 13, (void *a, int b, uint64_t c, void *d, size_t e, uint64_t g, void *h, uint32_t k, void **l), \
      (a, b, c, d, e, g, h, k, l))                                                                           \
    X(s, 24, 14,                                                                                             \
      (void *a, int b, uint64_t c, void *d, size_t e, uint64_t g, void *h, uint32_t k, uint64_t l, void *m,  \
       uint64_t o, uint32_t q, bool r, void **t),                                                            \
      (a, b, c, d, e, g, h, k, l, m, o, q, r, t))                                                            \
    X(s, 24, 15, (void *a, int b, uint64_t c, void *d, size_t e, uint64_t g, void *h, uint32_t k, void **l), \
      (a, b, c, d, e, g, h, k, l))
#define RMA_V15(s, X)                                                                                        \
    RMA_COMMON(s, 25, X)                                                                                     \
    X(s, 25, 13,                                                                                             \
      (void *a, int b, uint64_t c, void *d, size_t e, uint64_t g, void *h, uint32_t k, uint32_t l, void **m), \
      (a, b, c, d, e, g, h, k, l, m))                                                                        \
    X(s, 25, 14,                                                                                             \
      (void *a, int b, uint64_t c, void *d, size_t e, uint64_t g, void *h, uint32_t k, uint64_t l, void *m,  \
       uint64_t o, uint32_t q, bool r, uint32_t t, void **u),                                                \
      (a, b, c, d, e, g, h, k, l, m, o, q, r, t, u))                                                         \
    X(s, 25, 15,                                                                                             \
      (void *a, int b, uint64_t c, void *d, size_t e, uint64_t g, void *h, uint32_t k, uint32_t l, void **m), \
      (a, b, c, d, e, g, h, k, l, m))
#define GIN_SLOT(s)                                                         \
    GIN_V14(s, GIN_FWD)                                                     \
    GIN_V13(s, GIN_FWD)                                                     \
    RMA_V14(s, GIN_FWD)                                                     \
    RMA_V15(s, GIN_FWD)                                                     \
    static nres gin_create_##s(void *c, void *g, void **x, void **h)        \
    {                                                                       \
        return gin_create(s, c, g, x, h);                                   \
    }                                                                       \
    static nres gin_create3_##s(void *c, void *g, void **x)                 \
    {                                                                       \
        return gin_create3(s, c, g, x);                                     \
    }                                                                       \
    static nres gin_destroy_##s(void *x) { return gin_destroy(s, x); }
GIN_SLOT(0)
GIN_SLOT(1)
GIN_SLOT(2)
GIN_SLOT(3)
#define GIN_T14(s)                                                                                              \
    { NULL, gin14_1_##s, gin14_2_##s, gin14_3_##s, gin14_4_##s, gin14_5_##s, gin14_6_##s, gin_create_##s,     \
      gin14_8_##s, gin14_9_##s, gin14_10_##s, gin_destroy_##s, gin14_12_##s, gin14_13_##s, gin14_14_##s,     \
      gin14_15_##s, gin14_16_##s }
#define GIN_T13(s)                                                                                              \
    { NULL, gin13_1_##s, gin13_2_##s, gin13_3_##s, gin13_4_##s, gin13_5_##s, gin_create_##s, gin13_7_##s,     \
      gin13_8_##s, gin13_9_##s, gin_destroy_##s, gin13_11_##s, gin13_12_##s, gin13_13_##s, gin13_14_##s,     \
      gin13_15_##s, gin13_16_##s, gin13_17_##s, gin13_18_##s, gin13_19_##s, gin13_20_##s }
/* RMA v14 is "24" in the forwarders' names, v15 "25". */
#define RMA_T(s, v)                                                                                             \
    { NULL, gin##v##_1_##s, gin##v##_2_##s, gin##v##_3_##s, gin##v##_4_##s, gin##v##_5_##s, gin_create3_##s,  \
      gin##v##_7_##s, gin##v##_8_##s, gin##v##_9_##s, gin_destroy_##s, gin##v##_11_##s, gin##v##_12_##s,      \
      gin##v##_13_##s, gin##v##_14_##s, gin##v##_15_##s, gin##v##_16_##s, gin##v##_17_##s, gin##v##_18_##s,   \
      gin##v##_19_##s, gin##v##_20_##s }
static void *const gin14_stubs[NCCL_SLOTS][17] = { GIN_T14(0), GIN_T14(1), GIN_T14(2), GIN_T14(3) };
static void *const gin13_stubs[NCCL_SLOTS][21] = { GIN_T13(0), GIN_T13(1), GIN_T13(2), GIN_T13(3) };
static void *const rma14_stubs[NCCL_SLOTS][21] = { RMA_T(0, 24), RMA_T(1, 24), RMA_T(2, 24), RMA_T(3, 24) };
static void *const rma15_stubs[NCCL_SLOTS][21] = { RMA_T(0, 25), RMA_T(1, 25), RMA_T(2, 25), RMA_T(3, 25) };

static void *const *lay_stubs(int lay, int s)
{
    switch (lay) {
    case LAY_GIN14: return gin14_stubs[s];
    case LAY_RMA14: return rma14_stubs[s];
    case LAY_RMA15: return rma15_stubs[s];
    default: return gin13_stubs[s];
    }
}

/* NCCL's copy follows the plugin's table: an entry the plugin has is ours,
 * one it has not is NULL, the name is its name. */
static void gin_sync(int s)
{
    struct gin_table *g = &gins[s];
    void *const *stubs = lay_stubs(g->lay, s);
    __atomic_store_n(&g->copy[0], gin_cur(s, 0), __ATOMIC_RELAXED);
    for (int i = 1; i < g->np; i++) {
        void *want = gin_cur(s, i) ? stubs[i] : NULL;
        if (__atomic_load_n(&g->copy[i], __ATOMIC_RELAXED) != want)
            __atomic_store_n(&g->copy[i], want, __ATOMIC_RELAXED);
    }
}

/* NCCL's RMA loader's lookup of ncclRmaPlugin_v13 was not found on this
 * handle (this thread): its next lookup there, ncclGinPlugin_v13, is
 * RMA's. */
static __thread const void *rma_miss;

static void nccl_miss(void *handle, const char *name)
{
    if (!strncmp(name, "nccl", 4)) rma_miss = strcmp(name, "ncclRmaPlugin_v13") ? NULL : handle;
}

/* N of a name "PREFIXN" (N digits only), else -1. */
static int plugin_ver(const char *name, size_t prefix)
{
    const char *p = name + prefix;
    if (!*p || strlen(p) > 6 || strspn(p, "0123456789") != strlen(p)) return -1;
    return atoi(p);
}

/* ncclGinPlugin_vN or ncclRmaPlugin_vN (rma) on handle: the table NCCL is
 * to use. A copy is the table's at one layout and role: the same address
 * looked up at another version (a plugin unloaded and another loaded where
 * it was, or one table exported under two names) gets a copy of its own,
 * with that version's entries; the other copy may still be in use, so it
 * is not changed. A version not known here: handed out as it is, and every
 * capture refused (nccl_refuse). */
static void *gin_sym(void *handle, const char *name, void *real, int rma)
{
    int ver = plugin_ver(name, sizeof("ncclGinPlugin_v") - 1); /* as long as "ncclRmaPlugin_v" */
    int role = rma || (ver == 13 && rma_miss == handle) ? ROLE_RMA : ROLE_GIN;
    int lay = ver == 13 ? LAY_GIN13 : !rma && ver == 14 ? LAY_GIN14 : rma && ver == 14 ? LAY_RMA14
            : rma && ver == 15 ? LAY_RMA15 : -1;
    rma_miss = NULL;
    void *out = real;
    for (;;) {
        /* Slots free again: no context left, and the plugin unloaded
         * (looked at outside the lock: dladdr takes the loader's). Each
         * with the generation it was seen at: another lookup may take it
         * before this one locks again. */
        int stale[NCCL_SLOTS] = { 0 };
        unsigned gen[NCCL_SLOTS];
        for (int i = 0; i < NCCL_SLOTS; i++) {
            pthread_mutex_lock(&nccl_mu);
            const void *o = gins[i].used && !gins[i].live && !__atomic_load_n(&gins[i].creating, __ATOMIC_SEQ_CST)
                                ? gins[i].orig : NULL;
            gen[i] = gins[i].gen;
            pthread_mutex_unlock(&nccl_mu);
            Dl_info di;
            stale[i] = o && o != real && !dladdr(o, &di);
        }
        pthread_mutex_lock(&nccl_mu);
        int i = 0;
        while (i < NCCL_SLOTS &&
               !(gins[i].used && gins[i].orig == real && gins[i].role == role && gins[i].lay == lay))
            i++;
        if (i < NCCL_SLOTS) out = gins[i].copy;
        else if (lay >= 0) {
            for (i = 0; i < NCCL_SLOTS && gins[i].used &&
                        !(stale[i] && !gins[i].live && !__atomic_load_n(&gins[i].creating, __ATOMIC_SEQ_CST));
                 i++) {}
            if (i < NCCL_SLOTS && gins[i].used && gins[i].gen != gen[i]) {
                /* Taken by another lookup since it was seen stale: it
                 * may already be that lookup's copy. Choose again. */
                pthread_mutex_unlock(&nccl_mu);
                continue;
            }
            if (i < NCCL_SLOTS) {
                struct gin_table *g = &gins[i];
                unsigned next = g->gen + 1;
                memset(g, 0, sizeof(*g));
                g->gen = next;
                g->orig = real;
                g->lay = lay;
                g->np = lays[lay].np;
                g->ci = lays[lay].ci;
                g->di = lays[lay].di;
                g->role = role;
                g->type = -1;
                g->used = 1;
                gin_sync(i);
                out = g->copy;
            }
        }
        if (out == real && !gin_uncounted[0]) {
            char nm[NCCL_NAME];
            table_name(real, nm);
            snprintf(gin_uncounted, sizeof(gin_uncounted), "%s (%s)", nm, name);
            gin_uncounted_role = role;
        }
        pthread_mutex_unlock(&nccl_mu);
        return out;
    }
}

static void net_note(void *real)
{
    Dl_info di;
    char path[USERS_PATH] = "";
    if (dladdr(real, &di) && di.dli_fname) snprintf(path, sizeof(path), "%s", di.dli_fname);
    pthread_mutex_lock(&nccl_mu);
    int i = 0;
    while (i < n_nets && nets[i].orig != real) i++;
    if (i == n_nets && n_nets < NCCL_SLOTS) {
        nets[i].orig = real;
        table_name(real, nets[i].name);
        snprintf(nets[i].path, sizeof(nets[i].path), "%s", path);
        n_nets++;
    }
    pthread_mutex_unlock(&nccl_mu);
}

/* ── DEVX objects (mlx5dv_devx_obj_create / _destroy from dlsym) ─────── */

static void *devx_create_real[NCCL_SLOTS], *devx_destroy_real[NCCL_SLOTS];
static int devx_uncounted;
static struct devx_obj {
    const void *obj, *caller;
    int dying; /* its destroy is under way: still live until it succeeds */
} *devx_objs;
static int n_devx_objs, cap_devx_objs;
static long devx_creating; /* creates under way (atomic) */

/* As for a createContext (gin_create_enter): a create waits while the
 * memory gate is closed, so no DEVX object is made while the process is
 * quiesced or released; one under way is counted. */
static void *devx_create(int s, void *ctx, const void *in, size_t inlen, void *out, size_t outlen, const void *caller)
{
    for (;;) {
        __atomic_add_fetch(&devx_creating, 1, __ATOMIC_SEQ_CST);
        if (!__atomic_load_n(&mgate.closed, __ATOMIC_SEQ_CST)) break;
        __atomic_sub_fetch(&devx_creating, 1, __ATOMIC_SEQ_CST);
        pthread_mutex_lock(&gate_mu);
        while (mgate.closed) pthread_cond_wait(&gate_cv, &gate_mu);
        pthread_mutex_unlock(&gate_mu);
    }
    void *(*f)(void *, const void *, size_t, void *, size_t) =
        (void *(*)(void *, const void *, size_t, void *, size_t))devx_create_real[s];
    void *o = f(ctx, in, inlen, out, outlen);
    int e = errno;
    pthread_mutex_lock(&nccl_mu);
    if (o) {
        if (n_devx_objs == cap_devx_objs) {
            int nc = cap_devx_objs ? 2 * cap_devx_objs : 64;
            void *q = realloc(devx_objs, nc * sizeof(*devx_objs));
            if (q) devx_objs = q, cap_devx_objs = nc;
        }
        if (n_devx_objs < cap_devx_objs) devx_objs[n_devx_objs++] = (struct devx_obj){ o, caller, 0 };
        else devx_uncounted = 1; /* no memory: refuse rather than miss one */
    }
    __atomic_sub_fetch(&devx_creating, 1, __ATOMIC_SEQ_CST); /* with the object counted, for gin_refuse */
    pthread_mutex_unlock(&nccl_mu);
    errno = e;
    return o;
}

/* An object stays counted until libmlx5 has destroyed it: a destroy that
 * fails leaves it allocated, and live, for the caller to try again. Marked
 * while the destroy runs, so a new object libmlx5 makes at the same
 * address meanwhile is not the one taken off. */
static int devx_destroy(int s, void *o)
{
    pthread_mutex_lock(&nccl_mu);
    for (int i = 0; i < n_devx_objs; i++)
        if (devx_objs[i].obj == o && !devx_objs[i].dying) {
            devx_objs[i].dying = 1;
            break;
        }
    pthread_mutex_unlock(&nccl_mu);
    int r = ((int (*)(void *))devx_destroy_real[s])(o);
    int e = errno;
    pthread_mutex_lock(&nccl_mu);
    for (int i = 0; i < n_devx_objs; i++)
        if (devx_objs[i].obj == o && devx_objs[i].dying) {
            if (r) devx_objs[i].dying = 0;
            else devx_objs[i] = devx_objs[--n_devx_objs];
            break;
        }
    pthread_mutex_unlock(&nccl_mu);
    errno = e;
    return r;
}

#define DEVX_SLOT(s)                                                                    \
    static void *devx_create_##s(void *c, const void *i, size_t il, void *o, size_t ol) \
    {                                                                                   \
        return devx_create(s, c, i, il, o, ol, __builtin_return_address(0));            \
    }                                                                                   \
    static int devx_destroy_##s(void *o) { return devx_destroy(s, o); }
DEVX_SLOT(0)
DEVX_SLOT(1)
DEVX_SLOT(2)
DEVX_SLOT(3)
static void *const devx_creates[NCCL_SLOTS] = { devx_create_0, devx_create_1, devx_create_2, devx_create_3 };
static void *const devx_destroys[NCCL_SLOTS] = { devx_destroy_0, devx_destroy_1, devx_destroy_2, devx_destroy_3 };

/* real (one copy of libmlx5's function) in a slot of reals; ours for it.
 * One slot per copy of libmlx5 the process loads; more: as it is, and
 * every capture refused. */
static void *devx_sym(void **reals, void *const *ours, void *real)
{
    void *out = real;
    pthread_mutex_lock(&nccl_mu);
    int i = 0;
    while (i < NCCL_SLOTS && reals[i] && reals[i] != real) i++;
    if (i < NCCL_SLOTS) {
        reals[i] = real;
        out = ours[i];
    } else
        devx_uncounted = 1;
    pthread_mutex_unlock(&nccl_mu);
    return out;
}

/* The dlsym interposer's lookups on a handle of the names NCCL, its plugins
 * and its DOCA layer look up: real is what the handle has. */
static void *nccl_sym(void *handle, const char *name, void *real)
{
    if (!strcmp(name, "mlx5dv_devx_obj_create")) return devx_sym(devx_create_real, devx_creates, real);
    if (!strcmp(name, "mlx5dv_devx_obj_destroy")) return devx_sym(devx_destroy_real, devx_destroys, real);
    if (!strncmp(name, "ncclGinPlugin_v", 15)) return gin_sym(handle, name, real, 0);
    if (!strncmp(name, "ncclRmaPlugin_v", 15)) return gin_sym(handle, name, real, 1);
    rma_miss = NULL;
    if (!strncmp(name, "ncclNetPlugin_v", 15) || !strncmp(name, "ncclCollNetPlugin_v", 19)) net_note(real);
    return real;
}

/* ── Naming ───────────────────────────────────────────────────────────── */

/* Whether a loaded object links libibverbs (DT_NEEDED). */
static int needs_verbs(const struct dl_phdr_info *in)
{
    for (int i = 0; i < in->dlpi_phnum; i++) {
        if (in->dlpi_phdr[i].p_type != PT_DYNAMIC) continue;
        const ElfW(Dyn) *d = (const ElfW(Dyn) *)(in->dlpi_addr + in->dlpi_phdr[i].p_vaddr);
        uintptr_t str = 0;
        for (const ElfW(Dyn) *e = d; e->d_tag != DT_NULL; e++)
            if (e->d_tag == DT_STRTAB) str = e->d_un.d_ptr;
        if (!str) return 0;
        if (str < in->dlpi_addr) str += in->dlpi_addr; /* not relocated in place (the vDSO) */
        for (const ElfW(Dyn) *e = d; e->d_tag != DT_NULL; e++)
            if (e->d_tag == DT_NEEDED && strstr((const char *)str + e->d_un.d_val, "libibverbs")) return 1;
    }
    return 0;
}

struct users {
    char *out;
    size_t n, off;
    const char *path;
    int found;
};

/* Objects that link libibverbs, but libnvsnap_ibv and verbs libraries. */
static int users_cb(struct dl_phdr_info *in, size_t sz, void *arg)
{
    (void)sz;
    struct users *u = arg;
    const char *p = in->dlpi_name && *in->dlpi_name ? in->dlpi_name : "the program", *b = strrchr(p, '/');
    b = b ? b + 1 : p;
    if (!strncmp(b, "libibverbs", 10) || !strncmp(b, "libmlx", 6) || !strncmp(b, "librdmacm", 9) ||
        strstr(b, "-rdmav") || !strcmp(b, "libnvsnap_ibv.so") || !needs_verbs(in))
        return 0;
    if (u->path) {
        u->found |= !strcmp(p, u->path);
        return 0;
    }
    if (u->off < u->n) {
        int w = snprintf(u->out + u->off, u->n - u->off, "%s%s", u->off ? ", " : "", p);
        u->off += w > 0 ? (size_t)w : 0;
    }
    return 0;
}

/* "objects linking libibverbs: A, B" (empty: none). */
static void rdma_owners(char *out, size_t n)
{
    static const char head[] = "objects linking libibverbs: ";
    out[0] = 0;
    if (n <= sizeof(head)) return;
    struct users u = { out + sizeof(head) - 1, n - sizeof(head) + 1, 0, NULL, 0 };
    dl_iterate_phdr(users_cb, &u);
    if (u.off) memcpy(out, head, sizeof(head) - 1);
}

static int links_verbs(const char *path)
{
    struct users u = { NULL, 0, 0, path, 0 };
    dl_iterate_phdr(users_cb, &u);
    return u.found;
}

static const char *gin_type(int t)
{
    static const char *const names[] = { "HOST", "UNPACK", "PROXY", "GDAKI", "GPI", "EFA_GDA" };
    return t >= 0 && t < (int)(sizeof(names) / sizeof(names[0])) ? names[t] : "unknown";
}

#define GIN_TAIL "GPU kernels hold NIC queues and doorbells that no release can take back"

/* Contexts of the GIN and RMA tables, live or under way, and the name of
 * the first table with any (and its device type); the table whose contexts
 * are not counted. No address is resolved: also with the state lock held. */
struct gin_counts {
    long gin, rma;
    int type;
    char gname[NCCL_NAME], rname[NCCL_NAME], unc[sizeof(gin_uncounted)];
    int unc_role;
};

static void gin_count(struct gin_counts *c)
{
    memset(c, 0, sizeof(*c));
    c->type = -1;
    pthread_mutex_lock(&nccl_mu);
    for (int i = 0; i < NCCL_SLOTS; i++) {
        struct gin_table *g = &gins[i];
        long k = g->live + __atomic_load_n(&g->creating, __ATOMIC_SEQ_CST);
        if (!g->used || k <= 0) continue;
        char *nm = g->role == ROLE_RMA ? c->rname : c->gname;
        if (!nm[0]) {
            table_name(g->orig, nm);
            if (g->role == ROLE_GIN) c->type = g->type;
        }
        *(g->role == ROLE_RMA ? &c->rma : &c->gin) += k;
    }
    memcpy(c->unc, gin_uncounted, sizeof(c->unc));
    c->unc_role = gin_uncounted_role;
    pthread_mutex_unlock(&nccl_mu);
}

static void gin_refuse_gin(const struct gin_counts *c, char *reply, size_t n)
{
    snprintf(reply, n, "err NCCL GIN is in use (%ld device context(s), plugin %s, type %s): " GIN_TAIL, c->gin,
             c->gname, gin_type(c->type));
}

static void gin_refuse_rma(const struct gin_counts *c, char *reply, size_t n)
{
    snprintf(reply, n, "err NCCL RMA is in use (%ld context(s), plugin %s): not releasable yet", c->rma, c->rname);
}

static void gin_refuse_unc(const struct gin_counts *c, char *reply, size_t n)
{
    const char *k = c->unc_role == ROLE_RMA ? "RMA" : "GIN";
    snprintf(reply, n, "err NCCL %s plugin %s is loaded and its contexts are not counted: %s use cannot be ruled out",
             k, c->unc, k);
}

/* GIN or RMA contexts live or under way, a table not counted, or DEVX
 * objects made through dlsym live or under way: 1, reply set. With the gates closed ("quiesce" after it drained, and "release"):
 * no createContext starts while the memory gate is closed. */
static int gin_refuse(char *reply, size_t n)
{
    struct gin_counts c;
    /* A createContext that found the gate closed is counted only until it
     * backs out (gin_create_enter), within microseconds; one that passed
     * the gate before it closed stays counted until the plugin returns. Up
     * to 1 ms for the first to settle, so they do not refuse falsely. */
    for (int t = 0; t < 10; t++) {
        long k = __atomic_load_n(&devx_creating, __ATOMIC_SEQ_CST);
        for (int i = 0; i < NCCL_SLOTS; i++) k += __atomic_load_n(&gins[i].creating, __ATOMIC_SEQ_CST);
        if (!k) break;
        usleep(100);
    }
    gin_count(&c);
    /* DEVX objects made through dlsym: "quiesce" refused any live at its
     * start, so these were made since. Not told apart by maker here (that
     * resolves addresses, not with the state lock held). */
    pthread_mutex_lock(&nccl_mu);
    long dx = n_devx_objs + __atomic_load_n(&devx_creating, __ATOMIC_SEQ_CST);
    int dxu = devx_uncounted;
    pthread_mutex_unlock(&nccl_mu);
    if (c.gin) gin_refuse_gin(&c, reply, n);
    else if (c.rma) gin_refuse_rma(&c, reply, n);
    else if (c.unc[0]) gin_refuse_unc(&c, reply, n);
    else if (dx)
        snprintf(reply, n, "err %ld DEVX object(s) made through dlsym are live or being made (NCCL GIN's GDAKI, or "
                 "another user): " GIN_TAIL, dx);
    else if (dxu)
        snprintf(reply, n, "err DEVX objects made through dlsym are not all counted: GIN use cannot be ruled out");
    else return 0;
    return 1;
}

/* What no release can take back yet, by name. Outside the state lock (it
 * resolves addresses). 1, reply set. */
static int nccl_refuse(char *reply, size_t n)
{
    int nd, nn, uncounted;
    struct gin_counts gc;
    struct net_plugin np[NCCL_SLOTS];
    struct devx_obj *dx = NULL;
    gin_count(&gc);
    pthread_mutex_lock(&nccl_mu);
    nn = n_nets;
    memcpy(np, nets, sizeof(np));
    uncounted = devx_uncounted;
    nd = n_devx_objs;
    if (nd && (dx = malloc(nd * sizeof(*dx)))) memcpy(dx, devx_objs, nd * sizeof(*dx));
    else if (nd) uncounted = 1;
    pthread_mutex_unlock(&nccl_mu);
    /* DEVX objects by the object that made them: NCCL's are its GDAKI's. */
    int nccl_objs = 0, other = 0;
    char who[USERS_PATH] = "";
    for (int i = 0; dx && i < nd; i++) {
        Dl_info di;
        const char *p = dladdr(dx[i].caller, &di) && di.dli_fname ? di.dli_fname : "", *b = strrchr(p, '/');
        b = b ? b + 1 : p;
        if (!strncmp(b, "libnccl.so", 10)) nccl_objs++;
        else if (!other++) snprintf(who, sizeof(who), "%s", *p ? p : "an object not known");
    }
    free(dx);
    if (gc.gin)
        gin_refuse_gin(&gc, reply, n);
    else if (nccl_objs)
        snprintf(reply, n, "err NCCL GIN is in use (%d DEVX object(s), plugin NCCL built-in, type GDAKI): " GIN_TAIL,
                 nccl_objs);
    else if (gc.rma)
        gin_refuse_rma(&gc, reply, n);
    else if (gc.unc[0])
        gin_refuse_unc(&gc, reply, n);
    else if (uncounted)
        snprintf(reply, n, "err DEVX objects made through dlsym are not all counted: GIN use cannot be ruled out");
    else {
        int ro = 0, rm = 0, rx = 0;
        if (nn && rdma_files(&ro, &rm, &rx, 1) == 0 && ro)
            for (int i = 0; i < nn; i++)
                if (np[i].path[0] && links_verbs(np[i].path)) {
                    snprintf(reply, n,
                             "err NCCL net plugin %s holds RDMA (%d device file(s), %d DEVX event file(s)): not "
                             "releasable yet",
                             np[i].name, ro, rx);
                    return 1;
                }
        if (!other) return 0;
        snprintf(reply, n, "err %d DEVX object(s) made by %s%s are live: not releasable yet", other, who,
                 other > 1 ? " (or others)" : "");
    }
    return 1;
}

/* NIC doorbells registered for GPU access: host registrations with
 * CU_MEMHOSTREGISTER_IOMEMORY over a mapping of an RDMA device. The state
 * lock held (hregs); no address resolved. */
static int doorbells_refuse(char *reply, size_t n)
{
    static const size_t dl = sizeof(GPUSHARE_RDMA_DIR) - 1;
    int k = 0;
    FILE *f = NULL;
    char l[512];
    for (int i = 0; i < n_hregs; i++) {
        if (!(hregs[i].flags & CU_MEMHOSTREGISTER_IOMEMORY) || hregs[i].down) continue;
        if (!f && !(f = fopen(GPUSHARE_PROC_SELF "/maps", "re"))) break;
        rewind(f);
        uintptr_t p = (uintptr_t)hregs[i].p;
        while (fgets(l, sizeof(l), f)) {
            unsigned long lo, hi;
            int at = 0;
            if (sscanf(l, "%lx-%lx %*s %*s %*s %*s %n", &lo, &hi, &at) < 2 || !at || p < lo || p >= hi) continue;
            k += !strncmp(l + at, GPUSHARE_RDMA_DIR, dl);
            break;
        }
    }
    if (f) fclose(f);
    if (!k) return 0;
    snprintf(reply, n,
             "err %d NIC doorbell page(s) registered for GPU access (GPU-initiated networking, as NCCL GIN's GDAKI): "
             GIN_TAIL, k);
    return 1;
}

/* A child of fork has none of the parent's contexts or objects, nor its
 * lock's state. */
static void rdma_users_child(void)
{
    pthread_mutex_init(&nccl_mu, NULL);
    for (int i = 0; i < NCCL_SLOTS; i++) gins[i].live = gins[i].creating = 0;
    n_devx_objs = 0;
    devx_creating = 0;
}

__attribute__((constructor)) static void rdma_users_init(void)
{
    pthread_atfork(NULL, NULL, rdma_users_child);
}
