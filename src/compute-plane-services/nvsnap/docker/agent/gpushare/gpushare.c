/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
/*
 * nvsnap gpushare — release/remap cross-process cuMem mappings around a CUDA
 * checkpoint. See gpushare.h.
 *
 * Built as libnvsnap_gpushare.so and loaded with LD_PRELOAD. CUDA libraries
 * (cudart, NCCL, PyTorch) fetch driver entry points with dlsym() on a
 * libcuda handle and with cuGetProcAddress(), which LD_PRELOAD alone does
 * not intercept, so both are hooked here.
 *
 * "release" must not race with the app: while it is pending, kernel and
 * graph launches wait in a gate (in our wrapper, outside the driver, so
 * cuCheckpointProcessLock still succeeds), in-flight GPU work is drained,
 * then the imported mappings are dropped. "remap" opens the gate again.
 */
#define _GNU_SOURCE
#include <cuda.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <link.h>
#include <linux/kcmp.h>
#include <linux/netlink.h>
#include <linux/rtnetlink.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "gpushare.h"

#define MAX_ACC 8

/* Write a log line to stderr. A dead stderr (a pipe whose reader has gone)
 * must never end the process: the write raises SIGPIPE on this thread, and
 * its default action kills. SIGPIPE is blocked on this thread only, around
 * the write; the one the write raised is taken back with a zero-timeout
 * sigtimedwait, unless one was pending before (the application's, which
 * stays). The application's disposition, every other thread's mask, and
 * errno are left as they were. */
static void log_write(const char *b, size_t n)
{
    int e = errno;
    sigset_t pipe_sig, old, pend;
    sigemptyset(&pipe_sig);
    sigaddset(&pipe_sig, SIGPIPE);
    int masked = pthread_sigmask(SIG_BLOCK, &pipe_sig, &old) == 0;
    int had = !masked || sigpending(&pend) != 0 || sigismember(&pend, SIGPIPE);
    ssize_t w = write(2, b, n);
    if (w < 0 && errno == EPIPE && !had) {
        static const struct timespec now = { 0, 0 };
        while (sigtimedwait(&pipe_sig, NULL, &now) < 0 && errno == EINTR) {}
    }
    if (masked) pthread_sigmask(SIG_SETMASK, &old, NULL);
    errno = e;
}

static void logf_(const char *fmt, ...)
{
    char buf[512];
    int off = snprintf(buf, sizeof(buf), "[nvsnap-gpushare %d] ", getpid());
    va_list ap;
    va_start(ap, fmt);
    off += vsnprintf(buf + off, sizeof(buf) - off - 1, fmt, ap);
    va_end(ap);
    if (off > (int)sizeof(buf) - 2) off = sizeof(buf) - 2;
    buf[off++] = '\n';
    log_write(buf, off);
}

/* ── Real symbols ─────────────────────────────────────────────────────── */

typedef void *(*dlsym_fn)(void *, const char *);
static dlsym_fn real_dlsym_fn;

/* glibc's dlsym (ours is exported over it), read atomically by every
 * caller. No lock and no pthread_once: a caller that waited on another
 * thread's lookup could deadlock, since dlvsym takes the loader lock, which
 * a constructor calling our dlsym already holds. Racing first callers each
 * look it up and store the same address. Each attempt goes to a local and
 * only the one found is stored, so no caller ever gets a NULL that a later
 * attempt replaces (glibc before 2.34 has no GLIBC_2.34 dlsym). */
static dlsym_fn real_dlsym(void)
{
    dlsym_fn f = __atomic_load_n(&real_dlsym_fn, __ATOMIC_ACQUIRE);
    if (f) return f;
    f = (dlsym_fn)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
    if (!f) f = (dlsym_fn)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");  /* x86_64 */
    if (!f) f = (dlsym_fn)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.17");   /* aarch64 */
    if (f) __atomic_store_n(&real_dlsym_fn, f, __ATOMIC_RELEASE);
    return f;
}

static void *cuda_sym(const char *name)
{
    static void *lib;
    if (!lib) lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!lib) lib = dlopen("libcuda.so.1", RTLD_LAZY);
    return lib ? real_dlsym()(lib, name) : NULL;
}

#define STR_(x) #x
#define STR(x) STR_(x)
/* Call a driver function we do not wrap (macro-expanded name, e.g. _v2). */
#define CU(fn, ...) ({ static __typeof__(&fn) p_; \
    if (!p_) p_ = (__typeof__(&fn))cuda_sym(STR(fn)); \
    p_ ? p_(__VA_ARGS__) : CUDA_ERROR_NOT_FOUND; })

/* ── IMEX channel ─────────────────────────────────────────────────────── */

/* Fabric handles need the driver client to be subscribed to an IMEX
 * channel. libcuda subscribes once, with the RM control
 * NV0000_CTRL_CMD_CLIENT_SUBSCRIBE_TO_IMEX_CHANNEL on its root client,
 * passing the fd of /dev/nvidia-caps-imex-channels/channelN. A driver
 * restore (610) closes that fd and re-creates the root client without the
 * subscription, and libcuda never subscribes again: fabric create, import
 * and multicast fail with NOT_PERMITTED. So the shim watches libcuda's
 * ioctls for root clients and the subscription, and after a restore
 * subscribes the new root client again (imex_resubscribe). The RM ABI is
 * from open-gpu-kernel-modules (nvos.h, nv_escape.h, ctrl0000client.h). */
struct rm_control { uint32_t hClient, hObject, cmd, flags; uint64_t params; uint32_t paramsSize, status; };
struct rm_alloc { uint32_t hRoot, hObjectParent, hObjectNew, hClass; uint64_t pAllocParms, pRights;
                  uint32_t paramsSize, flags, status; };
struct rm_subscribe { uint64_t devDescriptor; uint32_t channel, pad; };
struct rm_os_event { uint32_t hClient, hDevice, fd, status; };
/* NV00F9_ALLOCATION_PARAMETERS (cl00f9.h): import of a fabric handle */
struct rm_fabric_import { uint32_t imexChannel; uint8_t packet[32]; uint16_t index; uint32_t flags;
                          uint64_t pOsEvent, id; };
#define NV_ESC_ALLOC_OS_EVENT 206
#define NV00F9_MEMORY_FABRIC_IMPORT_V2 0xf9
#define NV_ERR_OBJECT_NOT_FOUND 0x57
#define NV_ESC_RM_CONTROL 0x2A
#define NV_ESC_RM_ALLOC 0x2B
#define NV01_ROOT_CLIENT 0x41
#define CMD_SUBSCRIBE_IMEX 0xd08
#define NV_IOC(nr, T) ((3UL << 30) | ((unsigned long)sizeof(T) << 16) | ('F' << 8) | (nr))

#define N_ROOTS 64
static struct { int fd; uint32_t h; } roots[N_ROOTS];  /* newest root clients, a ring */
static unsigned n_roots;
static char imex_path[64];                      /* channel libcuda subscribed to */
static pthread_mutex_t imex_mu = PTHREAD_MUTEX_INITIALIZER;
static int (*real_ioctl)(int, unsigned long, ...);
/* OS events the shim registered for imports after a restore, by client
 * (see ioctl); closed at "release". */
static struct { uint32_t h; int fd; } evs[16];
static int n_evs;
/* libcuda then waits on, and reads, the event fd it holds, which is -1:
 * this thread's last import event stands in for it (ioctl, poll, ppoll). */
static __thread int import_ev = -1;

/* An OS event for client h: a GPU device file, like libcuda's (imex_mu). */
static int import_event(uint32_t h)
{
    for (int i = 0; i < n_evs; i++)
        if (evs[i].h == h) return evs[i].fd;
    if (n_evs == (int)(sizeof(evs) / sizeof(evs[0]))) return -1;
    char p[64], t[64] = "";
    DIR *d = opendir("/proc/self/fd");
    struct dirent *e;
    while (d && !t[0] && (e = readdir(d))) {
        snprintf(p, sizeof(p), "/proc/self/fd/%.20s", e->d_name);
        ssize_t k = readlink(p, t, sizeof(t) - 1);
        t[k > 0 ? k : 0] = 0;
        if (strncmp(t, "/dev/nvidia", 11) || t[11] < '0' || t[11] > '9') t[0] = 0;
    }
    if (d) closedir(d);
    int fd = t[0] ? open(t, O_RDWR | O_CLOEXEC) : -1;
    struct rm_os_event ev = { h, 0, (uint32_t)fd, 0 };
    if (fd >= 0 && (real_ioctl(fd, NV_IOC(NV_ESC_ALLOC_OS_EVENT, struct rm_os_event), &ev) != 0 || ev.status)) {
        close(fd);
        fd = -1;
    }
    if (fd >= 0) {
        evs[n_evs].h = h;
        evs[n_evs++].fd = fd;
    }
    return fd;
}

int ioctl(int fd, unsigned long req, ...)
{
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (fd == -1 && import_ev >= 0 && ((req >> 8) & 0xff) == 'F') fd = import_ev;
    if (!real_ioctl) {
        real_ioctl = (int (*)(int, unsigned long, ...))real_dlsym()(RTLD_NEXT, "ioctl");
    }
    int r = real_ioctl(fd, req, arg);
    if (r || !arg) return r;
    if (req == NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc)) {
        struct rm_alloc *a = arg;
        /* Importing a fabric handle from another node is signalled on an OS
         * event, a GPU device file libcuda opens once. A driver restore
         * closes it, and libcuda then passes none (-1): the import fails
         * with OBJECT_NOT_FOUND. Give it one of ours and retry. */
        if (a->hClass == NV00F9_MEMORY_FABRIC_IMPORT_V2 && a->status == NV_ERR_OBJECT_NOT_FOUND && a->pAllocParms) {
            struct rm_fabric_import *p = (void *)(uintptr_t)a->pAllocParms;
            pthread_mutex_lock(&imex_mu);
            int ev = import_event(a->hRoot);
            pthread_mutex_unlock(&imex_mu);
            if (ev >= 0) {
                import_ev = ev;
                p->pOsEvent = (uint64_t)ev;
                a->status = 0;
                if ((r = real_ioctl(fd, req, arg)) != 0) return r;
            }
        }
        if (!a->status && a->hClass == NV01_ROOT_CLIENT) {
            pthread_mutex_lock(&imex_mu);
            roots[n_roots % N_ROOTS].fd = fd;
            roots[n_roots++ % N_ROOTS].h = a->hObjectNew;
            /* A root client libcuda's restore re-creates: subscribe it at
             * once, before the restore re-creates its memory exports,
             * which take the client's channel when created. */
            if (imex_path[0]) {
                int ch = open(imex_path, O_RDONLY | O_CLOEXEC);
                struct rm_subscribe s = { (uint64_t)ch, (uint32_t)-1, 0 };
                struct rm_control c = { a->hObjectNew, a->hObjectNew, CMD_SUBSCRIBE_IMEX, 0,
                                        (uint64_t)(uintptr_t)&s, sizeof(s), 0 };
                if (ch >= 0) real_ioctl(fd, NV_IOC(NV_ESC_RM_CONTROL, struct rm_control), &c);
                if (ch >= 0) close(ch);
            }
            pthread_mutex_unlock(&imex_mu);
        }
    } else if (req == NV_IOC(NV_ESC_RM_CONTROL, struct rm_control)) {
        struct rm_control *c = arg;
        if (!c->status && c->cmd == CMD_SUBSCRIBE_IMEX && !imex_path[0]) {
            struct rm_subscribe *s = (void *)(uintptr_t)c->params;
            char p[64];
            snprintf(p, sizeof(p), "/proc/self/fd/%d", (int)s->devDescriptor);
            pthread_mutex_lock(&imex_mu);
            ssize_t k = readlink(p, imex_path, sizeof(imex_path) - 1);
            imex_path[k > 0 ? k : 0] = 0;
            pthread_mutex_unlock(&imex_mu);
        }
    }
    return r;
}

static int stand_in(struct pollfd *fds, nfds_t n)
{
    if (n != 1 || fds[0].fd != -1 || import_ev < 0) return 0;
    fds[0].fd = import_ev;
    fds[0].events = POLLIN;
    return 1;
}

int poll(struct pollfd *fds, nfds_t n, int timeout)
{
    static int (*real)(struct pollfd *, nfds_t, int);
    if (!real) {
        real = (int (*)(struct pollfd *, nfds_t, int))real_dlsym()(RTLD_NEXT, "poll");
    }
    int s = stand_in(fds, n), r = real(fds, n, timeout);
    if (s) fds[0].fd = -1;
    return r;
}

int ppoll(struct pollfd *fds, nfds_t n, const struct timespec *ts, const sigset_t *mask)
{
    static int (*real)(struct pollfd *, nfds_t, const struct timespec *, const sigset_t *);
    if (!real) {
        real = (int (*)(struct pollfd *, nfds_t, const struct timespec *, const sigset_t *))real_dlsym()(RTLD_NEXT, "ppoll");
    }
    int s = stand_in(fds, n), r = real(fds, n, ts, mask);
    if (s) fds[0].fd = -1;
    return r;
}

/* After a restore: subscribe the process's root clients to the channel
 * again. libcuda's is among them, next to others (NVML's); stale ones are
 * refused (invalid client). Returns 0 if one was subscribed, or if libcuda
 * never was. */
static int imex_resubscribe(void)
{
    pthread_mutex_lock(&imex_mu);
    int ok = !imex_path[0], ch = ok ? -1 : open(imex_path, O_RDONLY | O_CLOEXEC), ns = 0;
    uint32_t st = 0;
    for (unsigned i = 0; ch >= 0 && i < N_ROOTS && i < n_roots; i++) {
        unsigned k = (n_roots - 1 - i) % N_ROOTS;
        struct rm_subscribe s = { (uint64_t)ch, (uint32_t)-1, 0 };
        struct rm_control c = { roots[k].h, roots[k].h, CMD_SUBSCRIBE_IMEX, 0, (uint64_t)(uintptr_t)&s, sizeof(s), 0 };
        if (real_ioctl(roots[k].fd, NV_IOC(NV_ESC_RM_CONTROL, struct rm_control), &c) == 0 && !(st = c.status))
            ns++;
    }
    ok |= ns > 0;
    if (ch >= 0) close(ch);
    if (!ok) logf_("IMEX channel %s: subscribing again failed (status %#x)", imex_path, st);
    else if (getenv("NVSNAP_GPUSHARE_DEBUG"))
        logf_("IMEX channel '%s': subscribed %d of %u root client(s) again", imex_path, ns, n_roots);
    pthread_mutex_unlock(&imex_mu);
    return ok ? 0 : -1;
}

/* Wrapped functions: real pointer, set from whichever lookup path the
 * application used first (dlsym, cuGetProcAddress or direct linking). */
static __typeof__(&cuMemMap) r_map;
static __typeof__(&cuMemUnmap) r_unmap;
static __typeof__(&cuMemRelease) r_release;
static __typeof__(&cuMemSetAccess) r_set_access;
static __typeof__(&cuMemImportFromShareableHandle) r_import;
static __typeof__(&cuMemExportToShareableHandle) r_export;
static CUresult (*r_gpa2)(const char *, void **, int, cuuint64_t, CUdriverProcAddressQueryResult *);
static CUresult (*r_gpa1)(const char *, void **, int, cuuint64_t);
static __typeof__(&cuMemHostRegister) r_host_reg;
static __typeof__(&cuMemHostUnregister) r_host_unreg;
static __typeof__(&cuMulticastCreate) r_mc_create;
static __typeof__(&cuMulticastAddDevice) r_mc_add;
static __typeof__(&cuMulticastBindMem) r_mc_bind_mem;
static __typeof__(&cuMulticastBindAddr) r_mc_bind_addr;
static __typeof__(&cuMulticastUnbind) r_mc_unbind;
static __typeof__(&cuMemCreate) r_mem_create;

static void *real_of(void **p, const char *name)
{
    if (!*p) *p = cuda_sym(name);
    return *p;
}
#define REAL(p, name) ((__typeof__(p))real_of((void **)&p, name))

/* ── State ───────────────────────────────────────────────────────────── */

/* An allocation imported from another process. */
struct imp {
    CUmemGenericAllocationHandle app_h;  /* handle the app knows */
    CUmemGenericAllocationHandle cur_h;  /* live handle (differs after remap) */
    int peer;                            /* exporter pid, 0 = unknown */
    unsigned long long key;              /* exporter's registry id (struct xreg) */
    int app_released;                    /* app called cuMemRelease */
    int released;                        /* dropped by "release" */
    int fab;                             /* shared as a fabric handle (IMEX) */
    /* Exporter not found at import (it exported before mapping): looked up
     * again at "quiesce" by the fabric handle or a dup of the fd. */
    CUmemFabricHandle fh;
    int ufd;                             /* 0 = none */
    /* The exporter, found at "quiesce", says this is a multicast object:
     * not restorable as an import (see do_quiesce). Kept so that every
     * later "quiesce" refuses too, not only the one that found it. */
    int mc;
};

/* A mapping of an imported allocation. */
struct map {
    CUdeviceptr va;
    size_t size, offset;
    int imp;
    int ipc;  /* opened by w_ipc_open: we own the VA reservation */
    int gone; /* exporter freed it before checkpoint: left unmapped */
    int down; /* unmapped by "release" */
    CUmemAccessDesc acc[MAX_ACC];
    int nacc;
};

/* A mapping of a local allocation (to re-export by VA if needed). */
struct lmap {
    CUdeviceptr va; size_t size; CUmemGenericAllocationHandle h; size_t off;
    int app_rel;  /* the app released its handle (the mapping keeps the memory) */
    int ours;     /* re-created by "load" (see struct xdrop): the shim releases h at unmap */
    int fresh;    /* created after the checkpoint: exports as is (see replace_alloc) */
    int host;     /* created at CU_MEM_LOCATION_TYPE_HOST (see hostcs) */
};
/* A local allocation the shim replaced (see replace_alloc): the app's
 * handle stands for the new one. Also a handle value of ours that the app
 * holds for a driver handle (see "Handle values"); ret: one from
 * cuMemRetainAllocationHandle, so the app may hold the driver's value too.
 * loaded: cur_h is already a handle of this "load" (see xdrop_load_all). */
struct swap { CUmemGenericAllocationHandle app_h, cur_h; int ret; int loaded; };

/* An fd this process exported (dup kept until "release", to identify it).
 * id 0: the handle h was not mapped yet; w_map assigns the id (NCCL exports
 * symmetric buffers before mapping them). */
struct exp { int fd; unsigned long long id; int mc; /* a multicast object */ CUmemGenericAllocationHandle h; };
/* A fabric handle this process exported (IMEX): importers identify us by
 * its bytes. Stale after a checkpoint, so dropped by "release". */
struct fexp { CUmemFabricHandle fh; unsigned long long id; int mc; CUmemGenericAllocationHandle h; };

/* An allocation this process shares, by id. VAs and handle values are
 * reused once freed, so peers re-request exports by id, and an id dies with
 * its allocation: a re-export never hands out a different allocation. */
struct xreg {
    unsigned long long id;
    CUdeviceptr va;                      /* where it is mapped here */
    CUmemGenericAllocationHandle h;      /* held handle (valloc), else 0 */
};

#define VEC(T, name) static T *name; static int n_##name, cap_##name
/* Out of memory: losing track of an allocation would corrupt a restore. */
#define PUSH(name, v) do { if (n_##name == cap_##name) { \
    void *p_ = realloc(name, (cap_##name ? 2 * cap_##name : 16) * sizeof(*name)); \
    if (!p_) { logf_("out of memory"); abort(); } \
    name = p_; cap_##name = cap_##name ? 2 * cap_##name : 16; } \
    name[n_##name++] = (v); } while (0)
#define DEL(name, i) (name[i] = name[--n_##name])

VEC(struct imp, imps);
VEC(struct map, maps);
VEC(struct lmap, lmaps);
VEC(struct lmap, rets);  /* handles from cuMemRetainAllocationHandle */
/* Driver handles the app has retained (cuMemRetainAllocationHandle), kept
 * until cuMemCreate hands out the value for a new allocation. References
 * are never counted (the driver's count cannot be read): open from a
 * retain to the release of that value; unproven once another retain, or a
 * map or unmap of the allocation, came while one was open. A retain and
 * its release with nothing between (NCCL and UCX register an export so)
 * leave the app's reference as it was (see xd_why_not). */
struct rtn { CUmemGenericAllocationHandle h; int open, unproven; };
VEC(struct rtn, rtns);
/* Driver handles of allocations created at CU_MEM_LOCATION_TYPE_HOST. The
 * driver reports such an allocation as HOST_NUMA node 0, like one created
 * there: only this record tells "load" which it may create at HOST again
 * (see xdrop_load_all). w_map copies it into the lmap, which outlives the
 * app's handle. A mark belongs to the allocation, not to one reference: a
 * release may drop only a reference the app retained, and references are
 * not counted (see struct rtn). So it stays until the value is handed out
 * for a new allocation, and cuMemCreate (w_mem_create) or "load" marks it
 * anew. */
VEC(CUmemGenericAllocationHandle, hostcs);
VEC(struct swap, swaps);
/* cuMemAlloc backed by cuMem (see "CUDA IPC on cuMem"). */
struct valloc {
    CUdeviceptr va; size_t size; CUmemGenericAllocationHandle h; CUdevice dev;
    int dropped;     /* freed by "release" (see valloc_drop); contents in: */
    void *save;      /*   host memory, or */
    struct chunk *chunks;  /* the chunk store, one per STAGE_SIZE */
};
struct chunk { uint64_t h[2]; };  /* content hash; 0 = all zero, not stored */
VEC(struct valloc, vallocs);
VEC(struct exp, exps);
VEC(struct fexp, fexps);
/* Fabric handles change across a restore. At "load" the exporter exports
 * again what it shared as fabric handles and lists old -> new ("fabmap");
 * importers of memory exported on other nodes look theirs up in the list
 * merged from all nodes ("remap <file>"). */
struct fabmap { CUmemFabricHandle old, cur; };
VEC(struct fabmap, pubs);   /* ours, since the last "release" */
VEC(struct fabmap, fmap);   /* all nodes', from "remap <file>" */
VEC(struct xreg, xregs);
/* Page-locked host memory (see "Host memory"). */
struct hreg { void *p; size_t size; unsigned flags; int owned; CUdeviceptr dptr; int down; /* unregistered by "release" */ };
VEC(struct hreg, hregs);

/* A multicast object (NCCL NVLS) this process created or imported. The
 * driver restores none: "release" unmaps, unbinds and drops it; "remap"
 * re-creates it (creator) or re-imports it from the creator, and rejoins
 * this process's devices; "resume" binds the memory again and maps it. */
#define MAX_DEV 16
struct mcobj {
    CUmemGenericAllocationHandle app_h, cur_h;
    CUmulticastObjectProp prop;          /* creator: to re-create it */
    int creator, peer;                   /* peer: creator pid (importer) */
    unsigned long long key;              /* id at the creator */
    CUdevice devs[MAX_DEV];              /* added by this process */
    int ndev;
    int app_released, released, dead;    /* dead: app done with it (importers only) */
    int own;                             /* cur_h is ours: re-created or re-imported after the app released it */
    int fab;                             /* imported as a fabric handle */
    CUmemFabricHandle fh;                /* from another node: its handle */
    int ufd;                             /* creator not found yet: a dup of the fd (0 = none) */
};
/* Memory this process bound to a multicast object. */
struct mcbind {
    int mc;
    CUdevice dev;
    size_t mcoff, size;
    unsigned long long flags;
    CUmemGenericAllocationHandle memh;   /* cuMulticastBindMem, else 0 */
    size_t memoff;
    CUdeviceptr addr;                    /* cuMulticastBindAddr */
    int memh_released;                   /* app released memh: retain from ucva */
    CUdeviceptr ucva;
    int unbound;
    int loaded;                          /* memh is already a handle of this "load" (see xdrop_load_all) */
};
VEC(struct mcobj, mcs);
VEC(struct mcbind, mcbinds);
VEC(struct map, mcmaps);  /* .imp: index into mcs */
/* An allocation the app created (cuMemCreate + cuMemMap), shared or not:
 * the driver checkpoint saves it otherwise, into the process's host
 * memory (TensorRT-LLM's KV cache manager v2 maps its whole KV cache this
 * way: tens of GB per rank), and on driver 610 it fails with
 * OUT_OF_MEMORY on some shared ones (a 512 MiB FlashInfer MNNVL workspace
 * in a multi-node vLLM worker). "release" saves it like a valloc and frees
 * it; "load" creates it again at the same VA with the same access. Host
 * memory shared this way (NCCL's SHM transport, between GPUs without P2P)
 * too: the driver checkpoints it but cannot restore it (UNKNOWN). */
struct xdrop {
    CUdeviceptr va; size_t size;
    CUmemGenericAllocationHandle old;
    int app_rel;
    CUmemAllocationProp prop;
    CUmemAccessDesc acc[MAX_DEV + 1]; int na;  /* devices, and the CPU for host memory */
    struct valloc sv;  /* contents, as for a valloc */
    CUmemGenericAllocationHandle nh;  /* "load": the new one */
    int numa;  /* host memory on the NUMA node of the GPU it is copied through (sv.dev): that node, else -1 */
    int host;  /* the app created it at CU_MEM_LOCATION_TYPE_HOST (lmap.host) */
};
VEC(struct xdrop, xdrops);
static unsigned long long next_id = 1;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;

/* Registry id for the allocation mapped at va (mu held). */
static unsigned long long xreg_id(CUdeviceptr va, CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_xregs; i++)
        if (xregs[i].va == va) return xregs[i].id;
    PUSH(xregs, ((struct xreg){ next_id, va, h }));
    return next_id++;
}

static struct rtn *rtn_of(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_rtns; i++)
        if (rtns[i].h == h) return &rtns[i];
    return NULL;
}

/* The app may hold a retained reference to h: one open, or one whose
 * release could not be paired with its retain. Unsure counts as held. */
static int rtn_held(CUmemGenericAllocationHandle h)
{
    const struct rtn *t = rtn_of(h);
    return t && (t->open || t->unproven);
}

/* A map or unmap of h: an open retain cannot be paired any more. */
static void rtn_moved(CUmemGenericAllocationHandle h)
{
    struct rtn *t = rtn_of(h);
    if (t && t->open) t->unproven = 1;
}

/* cuMemCreate handed out h: a new allocation, whatever the value's old one
 * had (mu held). */
static void rtn_new(CUmemGenericAllocationHandle h)
{
    for (int i = n_rtns - 1; i >= 0; i--) if (rtns[i].h == h) DEL(rtns, i);
}

/* The allocation at [va, va+size) is going away (mu held). */
static void xreg_kill(CUdeviceptr va, size_t size)
{
    for (int i = n_xregs - 1; i >= 0; i--)
        if (xregs[i].va >= va && xregs[i].va < va + size) DEL(xregs, i);
}

/* Control thread: app threads may be frozen while holding mu. */
static int lock_ctl(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += 2;
    return pthread_mutex_timedlock(&mu, &ts);
}

static int fabric_hidden(void);

/* Entries are found by the value the app holds, never by cur_h: after a
 * remap, cur_h may equal a stale value the app holds for another entry. */
static int find_imp(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_imps; i++)
        if (!imps[i].app_released && imps[i].app_h == h) return i;
    return -1;
}

/* Forget driver handle h in hostcs; mark it again when host (mu held). A
 * freed handle's value is reused, so each creation sets it anew. */
static void host_mark(CUmemGenericAllocationHandle h, int host)
{
    for (int i = n_hostcs - 1; i >= 0; i--) if (hostcs[i] == h) DEL(hostcs, i);
    if (host) PUSH(hostcs, h);
}

static int host_marked(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_hostcs; i++) if (hostcs[i] == h) return 1;
    return 0;
}

/* The live handle for a local allocation handle of the app (mu held). */
static CUmemGenericAllocationHandle own_h(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_swaps; i++)
        if (swaps[i].app_h == h) return swaps[i].cur_h;
    return h;
}

static int find_mc(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_mcs; i++)
        if (!mcs[i].dead && !mcs[i].app_released && mcs[i].app_h == h) return i;
    return -1;
}

/* The live handle for any handle of the app (mu held). */
static CUmemGenericAllocationHandle real_h(CUmemGenericAllocationHandle h)
{
    int i = find_imp(h), m = i < 0 ? find_mc(h) : -1;
    return i >= 0 ? imps[i].cur_h : m >= 0 ? mcs[m].cur_h : own_h(h);
}

/* ── Handle values ───────────────────────────────────────────────────── */

/* "release" frees allocations whose handles the app keeps (imports,
 * multicast objects, shared allocations), and the tables above map those
 * values to the live handles. Driver handles are heap addresses, so the
 * driver may give a freed value to a new allocation: a table entry would
 * then take it (w_map would map the entry's allocation at the app's VA,
 * w_release would free it). So from the first "release" on, the app gets
 * each new handle as a value of ours, from address space reserved for
 * that, which no driver handle can have; swaps, imps and mcs translate it. */
#define PH_SPAN (1UL << 30)
static uintptr_t ph_base, ph_next;
static int virt;  /* set by the first "release" */

/* Does h equal a freed handle the app holds (debug log)? mu held. */
static int stale(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_imps; i++) if (imps[i].app_h == h && imps[i].cur_h != h) return 1;
    for (int i = 0; i < n_mcs; i++) if (mcs[i].app_h == h && mcs[i].cur_h != h) return 1;
    for (int i = 0; i < n_swaps; i++) if (swaps[i].app_h == h) return 1;
    return 0;
}

/* The value to give the app for its new driver handle h (mu held): h
 * itself before the first "release", else one of ours, which the caller
 * records. */
static CUmemGenericAllocationHandle app_value(CUmemGenericAllocationHandle h)
{
    if (!virt) return h;
    if (!ph_base) {
        void *p = mmap(NULL, PH_SPAN, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) {
            logf_("reserving handle values: %s; new handles go to the app as is", strerror(errno));
            virt = 0;
            return h;
        }
        ph_base = ph_next = (uintptr_t)p;
    }
    if (ph_next == ph_base + PH_SPAN) ph_next = ph_base;  /* after 2^30 handles */
    CUmemGenericAllocationHandle v = ph_next++;
    if (getenv("NVSNAP_GPUSHARE_DEBUG") && stale(h))
        logf_("new handle %#llx has a freed handle's value; the app gets %#llx",
              (unsigned long long)h, (unsigned long long)v);
    return v;
}

static const char *errstr(CUresult r);

/* mu held, context current. */
static CUresult mc_recreate(struct mcobj *m)
{
    CUmemGenericAllocationHandle h;
    /* Without an IMEX channel subscription (see "IMEX channel"), fabric is
     * refused: importers on this node re-import as POSIX fds. */
    CUmulticastObjectProp p = m->prop;
    CUresult r = REAL(r_mc_create, "cuMulticastCreate")(&h, &p);
    if (r == CUDA_ERROR_NOT_PERMITTED && (p.handleTypes & CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)) {
        p.handleTypes &= ~CU_MEM_HANDLE_TYPE_FABRIC;
        r = REAL(r_mc_create, "cuMulticastCreate")(&h, &p);
    }
    if (r != CUDA_SUCCESS) { logf_("cuMulticastCreate: %s", errstr(r)); return r; }
    for (int d = 0; r == CUDA_SUCCESS && d < m->ndev; d++)
        if ((r = REAL(r_mc_add, "cuMulticastAddDevice")(h, m->devs[d])) != CUDA_SUCCESS)
            logf_("cuMulticastAddDevice(dev %d): %s", m->devs[d], errstr(r));
    if (r != CUDA_SUCCESS) return r;
    m->cur_h = h;
    m->released = 0;
    m->own = m->app_released;
    return CUDA_SUCCESS;
}

/* Fabric handles travel as hex text. */
static void hex_encode(const unsigned char *b, size_t n, char *out)
{
    for (size_t i = 0; i < n; i++) sprintf(out + 2 * i, "%02x", b[i]);
}

static int hex_decode(const char *in, unsigned char *b, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        unsigned v;
        if (sscanf(in + 2 * i, "%2x", &v) != 1) return -1;
        b[i] = v;
    }
    return 0;
}

/* ── Messages ─────────────────────────────────────────────────────────── */

static int msg_send(int s, const char *txt, int fd)
{
    char cbuf[CMSG_SPACE(sizeof(int))] = {0};
    struct iovec iov = { (void *)txt, strlen(txt) + 1 };
    struct msghdr m = { .msg_iov = &iov, .msg_iovlen = 1 };
    if (fd >= 0) {
        m.msg_control = cbuf;
        m.msg_controllen = sizeof(cbuf);
        struct cmsghdr *c = CMSG_FIRSTHDR(&m);
        c->cmsg_level = SOL_SOCKET;
        c->cmsg_type = SCM_RIGHTS;
        c->cmsg_len = CMSG_LEN(sizeof(int));
        memcpy(CMSG_DATA(c), &fd, sizeof(int));
    }
    return sendmsg(s, &m, MSG_NOSIGNAL) > 0 ? 0 : -1;
}

static int msg_recv(int s, char *buf, size_t n, int *fd)
{
    char cbuf[CMSG_SPACE(sizeof(int))];
    struct iovec iov = { buf, n - 1 };
    struct msghdr m = { .msg_iov = &iov, .msg_iovlen = 1, .msg_control = cbuf, .msg_controllen = sizeof(cbuf) };
    ssize_t r = recvmsg(s, &m, MSG_CMSG_CLOEXEC);
    if (r <= 0) return -1;
    buf[r] = 0;
    if (m.msg_flags & MSG_CTRUNC) logf_("recvmsg: control data truncated (fd dropped)");
    if (fd) {
        *fd = -1;
        struct cmsghdr *c = CMSG_FIRSTHDR(&m);
        if (c && c->cmsg_type == SCM_RIGHTS) memcpy(fd, CMSG_DATA(c), sizeof(int));
    }
    return 0;
}

static int sock_addr(int pid, struct sockaddr_un *a)
{
    memset(a, 0, sizeof(*a));
    a->sun_family = AF_UNIX;
    int n = snprintf(a->sun_path + 1, sizeof(a->sun_path) - 1, GPUSHARE_SOCK_FMT, pid);
    return offsetof(struct sockaddr_un, sun_path) + 1 + n;
}

/* Abstract sockets have no permissions: anything in the network namespace
 * (a sidecar; with hostNetwork, the whole node) can connect or bind a name.
 * As a server (pid 0), accept a peer that runs as root or as us and is in
 * our pid namespace (pid 0 here: a sidecar or a host process). As a
 * client, talk only to process pid itself, never to whoever bound its name. */
static int peer_ok(int s, int pid)
{
    struct ucred c;
    socklen_t l = sizeof(c);
    if (getsockopt(s, SOL_SOCKET, SO_PEERCRED, &c, &l) != 0) return 0;
    if (pid ? c.pid == pid : c.pid != 0 && (c.uid == 0 || c.uid == geteuid())) return 1;
    logf_("control socket: refused peer pid %d uid %u%s", c.pid, c.uid, pid ? " (expected the socket's owner)" : "");
    return 0;
}

/* One request/reply to another process's control thread. Each control
 * thread serves one request at a time, so every step is bounded:
 * SO_SNDTIMEO also bounds connect(), which otherwise waits forever once the
 * peer's accept queue is full. */
static int request(int pid, const char *txt, int fd_in, char *reply, size_t n, int *fd_out)
{
    struct sockaddr_un a;
    socklen_t len = sock_addr(pid, &a);
    int s = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    struct timeval tv = { 30, 0 };
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int rc = (s >= 0 && connect(s, (struct sockaddr *)&a, len) == 0 && peer_ok(s, pid) &&
              msg_send(s, txt, fd_in) == 0 && msg_recv(s, reply, n, fd_out) == 0) ? 0 : -1;
    if (s >= 0) close(s);
    return rc;
}

static CUresult export_id(unsigned long long id, int fab, int *fd, CUmemFabricHandle *fh);
static CUresult valloc_drop(struct valloc *v);
static CUresult valloc_restore(struct valloc *v);
static CUresult xdrop_save_all(int *nx, size_t *nb);
static void do_plan(char *reply, size_t n);
static const char *xd_why_not(int k);
/* Eligible allocations xdrop_save_all left by location (last "release"):
 * HOST or HOST_NUMA_CURRENT, and HOST_NUMA that no device maps. */
static int xd_left_host, xd_left_numa;
static size_t xd_left_host_b, xd_left_numa_b;
static CUresult xdrop_load_all(int *nx, size_t *nb, char *reply, size_t n);
static void stage_put(void);
#define STAGE_SIZE (64UL << 20)
static void *stage;           /* pinned staging buffer for the chunk store */
static char store[400];       /* chunk store directory (see valloc_drop) */
static char cache[400];       /* optional node-local cache of the store (same layout) */
static FILE *chunk_list;      /* this checkpoint's chunks, for accounting/GC */
static size_t st_written, st_dedup, st_zero, st_hit, st_miss;
static __typeof__(&cuMemAllocHost) r_alloc_host;
static __typeof__(&cuMemFreeHost) r_free_host;

/* Fetch a fresh export of `key` from its exporter and import it, as an fd
 * or (fab) a fabric handle. On failure rep holds the peer's reply. Our own
 * exports (an app importing its own handle) are taken directly: mu is held. */
static CUresult fetch_import(int peer, unsigned long long key, int fab, CUmemGenericAllocationHandle *h,
                             char *rep, size_t n)
{
    char req[64];
    int fd = -1;
    CUmemFabricHandle fh;
    if (peer == getpid()) {
        CUresult e = export_id(key, fab, &fd, &fh);
        if (e == CUDA_SUCCESS) {
            snprintf(rep, n, "ok ");  /* the fabric handle is already in fh */
        } else {
            snprintf(rep, n, e == CUDA_ERROR_NOT_FOUND ? "err gone" : "err export: %s", errstr(e));
        }
    } else {
        snprintf(req, sizeof(req), "%s %llu", fab ? "exportfab" : "export", key);
        if (request(peer, req, -1, rep, n, &fd) < 0) {
            snprintf(rep, n, "err no reply");
            return CUDA_ERROR_INVALID_HANDLE;
        }
    }
    CUresult r = CUDA_ERROR_INVALID_HANDLE;
    if (strncmp(rep, "ok", 2)) {
        /* rep explains */
    } else if (fab) {
        if (peer == getpid() || hex_decode(rep + 3, fh.data, sizeof(fh.data)) == 0)
            r = REAL(r_import, "cuMemImportFromShareableHandle")(h, &fh, CU_MEM_HANDLE_TYPE_FABRIC);
        else snprintf(rep, n, "err bad fabric handle");
    } else if (fd >= 0) {
        r = REAL(r_import, "cuMemImportFromShareableHandle")(h, (void *)(uintptr_t)fd, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    } else {
        snprintf(rep, n, "err no fd");
    }
    if (fd >= 0) close(fd);
    return r;
}

/* Re-import what was shared as a fabric handle as a fabric handle again
 * (see "IMEX channel"), and as a POSIX fd if that fails: memory created
 * with fabric handles also allows fds (see w_mem_create). */
static CUresult refetch(int peer, unsigned long long key, int fab, CUmemGenericAllocationHandle *h,
                        char *rep, size_t n)
{
    CUresult r = fetch_import(peer, key, fab, h, rep, n);
    if (r != CUDA_SUCCESS && fab && strncmp(rep, "err gone", 8)) {
        logf_("re-import id %llu from pid %d as fabric: %s (%s); trying fd", key, peer, errstr(r), rep);
        r = fetch_import(peer, key, 0, h, rep, n);
    }
    return r;
}

/* ── CUDA helpers for the control thread ─────────────────────────────── */

/* Push an active primary context (VMM calls need one); returns its device. */
static int push_any_ctx(void)
{
    int n = 0;
    if (CU(cuDeviceGetCount, &n) != CUDA_SUCCESS) return -1;
    for (int d = 0; d < n; d++) {
        unsigned flags; int active = 0; CUcontext c;
        if (CU(cuDevicePrimaryCtxGetState, d, &flags, &active) == CUDA_SUCCESS && active &&
            CU(cuDevicePrimaryCtxRetain, &c, d) == CUDA_SUCCESS) {
            CU(cuCtxPushCurrent, c);
            return d;
        }
    }
    return -1;
}

static void pop_ctx(int dev)
{
    CUcontext c;
    if (dev < 0) return;
    CU(cuCtxPopCurrent, &c);
    CU(cuDevicePrimaryCtxRelease, dev);
}

/* Push dev's primary context (pop_ctx undoes it): a process may drive
 * several GPUs, and an allocation is copied on its own device. */
static int push_dev_ctx(CUdevice dev)
{
    CUcontext c;
    if (CU(cuDevicePrimaryCtxRetain, &c, dev) != CUDA_SUCCESS) return -1;
    if (CU(cuCtxPushCurrent, c) == CUDA_SUCCESS) return dev;
    CU(cuDevicePrimaryCtxRelease, dev);
    return -1;
}

/* Host NUMA node by GPU UUID, from nvsnap-gpu-suspend ("numa"): after a
 * restore onto other GPUs the driver still describes a device as the one
 * captured, so only a process started fresh can tell the node of the GPU
 * each device now is. Both the captured GPU's UUID and the new one's map
 * to the new node. */
struct gnuma { CUuuid u; int numa; };
static struct gnuma gnumas[4 * MAX_DEV];
static int n_gnumas;

/* "numa <uuid hex> <node>". */
static void do_numa(char *reply, size_t n, const char *arg)
{
    struct gnuma g;
    if (strlen(arg) < 2 * sizeof(g.u.bytes) + 2 || hex_decode(arg, (unsigned char *)g.u.bytes, sizeof(g.u.bytes)) ||
        sscanf(arg + 2 * sizeof(g.u.bytes), " %d", &g.numa) != 1) {
        snprintf(reply, n, "err usage: numa <uuid hex> <node>");
        return;
    }
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    int i = 0;
    while (i < n_gnumas && memcmp(gnumas[i].u.bytes, g.u.bytes, sizeof(g.u.bytes))) i++;
    if (i == n_gnumas && n_gnumas == (int)(sizeof(gnumas) / sizeof(gnumas[0]))) {
        snprintf(reply, n, "err numa: table full");
    } else {
        gnumas[i] = g;
        if (i == n_gnumas) n_gnumas++;
        snprintf(reply, n, "ok");
    }
    pthread_mutex_unlock(&mu);
}

/* The host NUMA node of GPU ordinal dev, or -1 when unknown. */
static int dev_numa(int dev)
{
    CUdevice d;
    CUuuid u;
    int numa = -1;
    if (dev < 0 || CU(cuDeviceGet, &d, dev) != CUDA_SUCCESS) return -1;
    if (CU(cuDeviceGetUuid, &u, d) == CUDA_SUCCESS)
        for (int i = 0; i < n_gnumas; i++)
            if (!memcmp(gnumas[i].u.bytes, u.bytes, sizeof(u.bytes))) return gnumas[i].numa;
    if (CU(cuDeviceGetAttribute, &numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, d) != CUDA_SUCCESS) return -1;
    return numa;
}

/* Wait for all work on every active primary context. */
static CUresult sync_all(void)
{
    int n = 0;
    CUresult r = CU(cuDeviceGetCount, &n);
    for (int d = 0; r == CUDA_SUCCESS && d < n; d++) {
        unsigned flags; int active = 0; CUcontext c;
        if (CU(cuDevicePrimaryCtxGetState, d, &flags, &active) != CUDA_SUCCESS || !active) continue;
        if (CU(cuDevicePrimaryCtxRetain, &c, d) != CUDA_SUCCESS) continue;
        CU(cuCtxPushCurrent, c);
        r = CU(cuCtxSynchronize);
        CU(cuCtxPopCurrent, &c);
        CU(cuDevicePrimaryCtxRelease, d);
    }
    return r;
}

/* sync_all() with a timeout. With the app frozen, work on the GPU can wait
 * forever for work a frozen thread has not launched yet (e.g. the matching
 * NCCL kernel of a peer). Then "release" reports busy; the tool thaws the
 * app and retries. The sync keeps running in its own thread meanwhile. */
static pthread_mutex_t sync_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t sync_cv = PTHREAD_COND_INITIALIZER;
static int sync_running, sync_done;
static CUresult sync_res;
/* Bumped when a launch passes a closed launch gate ("step") and returns:
 * a sync started before then may not cover that launch. */
static unsigned long launch_gen;
static unsigned long sync_gen;  /* launch_gen when the running sync started */

static void wc_thread_init(void);

static void *sync_main(void *arg)
{
    wc_thread_init();  /* named GPUSHARE_THREAD: the tool must not freeze it */
    CUresult r = sync_all();
    pthread_mutex_lock(&sync_mu);
    sync_res = r;
    sync_running = 0;
    sync_done = 1;
    pthread_cond_broadcast(&sync_cv);
    pthread_mutex_unlock(&sync_mu);
    return arg;
}

/* A finished result is used while no launch has gone through since its
 * sync started ("poll"). fresh ("quiesce"): only a sync that starts now
 * counts, since copies and memsets do not bump launch_gen; bumping it here
 * makes an earlier result, or a sync still running, stale. */
static int timed_sync(int ms, CUresult *r, int fresh)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += ms / 1000;
    ts.tv_nsec += (ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
    pthread_mutex_lock(&sync_mu);
    int done;
    if (fresh) __atomic_add_fetch(&launch_gen, 1, __ATOMIC_SEQ_CST);
    for (;;) {
        if (!sync_running && !sync_done) {
            pthread_t t;
            sync_gen = __atomic_load_n(&launch_gen, __ATOMIC_SEQ_CST);
            sync_running = pthread_create(&t, NULL, sync_main, NULL) == 0;
            if (sync_running) pthread_detach(t);
            else { sync_done = 1; sync_res = CUDA_ERROR_OPERATING_SYSTEM; }
        }
        while (!sync_done && pthread_cond_timedwait(&sync_cv, &sync_mu, &ts) == 0) {}
        done = sync_done;
        /* A launch went through after this sync started: sync again. */
        if (!done || sync_gen == __atomic_load_n(&launch_gen, __ATOMIC_SEQ_CST)) break;
        sync_done = 0;
    }
    if (done) { *r = sync_res; sync_done = 0; }
    pthread_mutex_unlock(&sync_mu);
    return done ? 0 : -1;
}

static const char *errstr(CUresult r)
{
    const char *s = "?";
    CU(cuGetErrorName, r, &s);
    return s;
}

static int n_legacy;  /* imports through the driver's own CUDA IPC */

/* ── Gates ─────────────────────────────────────────────────────────────── */

/* Two gates hold the app's CUDA calls during a checkpoint. "quiesce" closes
 * the launch gate (kernels, graphs) and drains the GPU, then closes the
 * memory gate (copies, memsets, stream memory operations, allocations) and
 * drains again.
 * Copies wait for the drain to finish before they are held: NCCL's proxy
 * thread issues copies that its kernels in flight need to complete. */
struct gate { int closed, inflight, waiting, pass; };
static struct gate lgate, mgate;
static pthread_mutex_t gate_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t gate_cv = PTHREAD_COND_INITIALIZER;
#define gated (lgate.closed)

/* Set on the control thread (ctl_main), the thread that opens the gates: a
 * CUDA call it makes through a wrapper never waits at one. The memory gate
 * holds cuMemRetainAllocationHandle and allocations from "quiesce" until
 * "resume", and a library the control thread drives at "load" (UCX's
 * memory registration retains handles) would otherwise wait for good. */
static __thread int ctl_thread;

static void gate_enter(struct gate *g)
{
    if (ctl_thread) {  /* counted, so gate_exit stays paired */
        __atomic_add_fetch(&g->inflight, 1, __ATOMIC_SEQ_CST);
        return;
    }
    for (;;) {
        __atomic_add_fetch(&g->inflight, 1, __ATOMIC_SEQ_CST);
        if (!__atomic_load_n(&g->closed, __ATOMIC_SEQ_CST)) return;
        __atomic_sub_fetch(&g->inflight, 1, __ATOMIC_SEQ_CST);
        pthread_mutex_lock(&gate_mu);
        g->waiting++;
        while (g->closed && !g->pass) pthread_cond_wait(&gate_cv, &gate_mu);
        g->waiting--;
        if (g->closed) {  /* let through by "step" */
            g->pass--;
            __atomic_add_fetch(&g->inflight, 1, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&gate_mu);
            return;
        }
        pthread_mutex_unlock(&gate_mu);
    }
}

static void gate_exit(struct gate *g)
{
    /* A launch that ran with the gate closed (let through, or already past
     * it when it closed): a sync must start after it to cover it. */
    if (__atomic_load_n(&g->closed, __ATOMIC_SEQ_CST)) __atomic_add_fetch(&launch_gen, 1, __ATOMIC_SEQ_CST);
    __atomic_sub_fetch(&g->inflight, 1, __ATOMIC_SEQ_CST);
}

/* Close the gate and wait for calls already past it. */
static int gate_close(struct gate *g, int ms)
{
    __atomic_store_n(&g->closed, 1, __ATOMIC_SEQ_CST);
    for (int i = 0; i < ms && __atomic_load_n(&g->inflight, __ATOMIC_SEQ_CST); i++) usleep(1000);
    return __atomic_load_n(&g->inflight, __ATOMIC_SEQ_CST) ? -1 : 0;
}

static void ibv_unfence(void);

/* Set for good by a "release" that NCCL's verbs refused after the fence
 * (libnvsnap_ibv's nvsnap_ibv_doomed): every rank fenced, so the others
 * may be destroying their queue pairs, and this one's are not re-created
 * by a rollback (it released nothing). The process must not run again:
 * its gates stay closed, and every command that would let it run answers
 * DOOMED_REPLY (the tool's rollback fails, and the workload is replaced). */
static int ibv_doomed_here;
/* The last "quiesce" fenced NCCL's verbs, and nothing has let them run
 * since (ibv_unfence) or released them. A "release" that then cannot even
 * take the state lock leaves this process as one that refused its release
 * after the fence (do_release). Only the control thread touches both. */
static int ibv_fenced_here;
#define DOOMED_REPLY "err this process refused its RDMA release after its peers were fenced; " \
                     "it cannot run again (replace it)"

/* mu held: 1 (reply set, mu released) once a release was refused so. */
static int refuse_doomed(char *reply, size_t n)
{
    if (!ibv_doomed_here) return 0;
    snprintf(reply, n, DOOMED_REPLY);
    pthread_mutex_unlock(&mu);
    return 1;
}

/* Open both gates, and NCCL's verbs if a "quiesce" left them held. Never
 * after a refused release (ibv_doomed_here). */
static void gate_open(void)
{
    if (ibv_doomed_here) return;
    pthread_mutex_lock(&gate_mu);
    lgate.closed = mgate.closed = 0;
    lgate.pass = mgate.pass = 0;
    __atomic_add_fetch(&launch_gen, 1, __ATOMIC_SEQ_CST);  /* syncs running now miss what launches next */
    pthread_cond_broadcast(&gate_cv);
    pthread_mutex_unlock(&gate_mu);
    ibv_unfence();
}

static int held;  /* "resume hold" left the gates closed for "open" */

/* ── Control commands ─────────────────────────────────────────────────── */

/* Is the import still in use by the app (mu held)? NCCL imports its own
 * fabric export to probe IMEX, then drops it. */
static int imp_live(int i)
{
    if (!imps[i].app_released) return 1;
    for (int j = 0; j < n_maps; j++) if (maps[j].imp == i) return 1;
    return 0;
}

static int find_exporter(const char *req, int fd, unsigned long long *key, int *mc);

/* Look up the exporter of an import made before the exporter registered it
 * (mu held: the peers' replies do not need it, and the tool asks one
 * process at a time). */
static void resolve_import(struct imp *im)
{
    unsigned long long key = 0;
    int mc = 0;
    if (im->fab) {
        char req[16 + 2 * sizeof(im->fh.data)] = "whosefab ";
        hex_encode(im->fh.data, sizeof(im->fh.data), req + 9);
        im->peer = find_exporter(req, -1, &key, &mc);
    } else if (im->ufd) {
        im->peer = find_exporter("whose", im->ufd, &key, &mc);
    }
    if (!im->peer) return;
    im->key = key;
    if (im->ufd) close(im->ufd);
    im->ufd = 0;
    im->mc = mc;
}

/* The same for a multicast object imported before its creator registered
 * the export (see imp_to_mc). */
static void resolve_mc(struct mcobj *m)
{
    unsigned long long key = 0;
    int mc = 0;
    m->peer = find_exporter("whose", m->ufd, &key, &mc);
    if (!m->peer) return;
    m->key = key;
    close(m->ufd);
    m->ufd = 0;
}

/* Is the multicast object still in use by the app (mu held)? */
static int mc_live(int i)
{
    if (!mcs[i].app_released) return 1;
    for (int j = 0; j < n_mcmaps; j++) if (mcmaps[j].imp == i) return 1;
    for (int j = 0; j < n_mcbinds; j++) if (mcbinds[j].mc == i) return 1;
    return 0;
}

/* Where memh is mapped here, 0 if nowhere (mu held). */
static CUdeviceptr lmap_va(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_lmaps; i++) if (lmaps[i].h == h) return lmaps[i].va;
    return 0;
}

/* ── Verification (NVSNAP_GPUSHARE_VERIFY=1) ─────────────────────────── */

/* With NVSNAP_GPUSHARE_VERIFY=1, "quiesce" and "resume" log a hash of the
 * contents of every allocation this process shares and of every mapping of
 * another process's allocation, as this process sees it. Across a restore
 * the hashes must not change, and an importer must see what its exporter
 * holds: a mismatch names the allocation a restore lost or mapped wrongly.
 * Off by default: it reads all shared memory. */
static int verify_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("NVSNAP_GPUSHARE_VERIFY"); on = e && *e == '1'; }
    return on;
}

/* FNV-1a over size bytes of device memory at va (a context current). */
static int dev_hash(CUdeviceptr va, size_t size, uint64_t *out)
{
    static unsigned char *buf;
    const size_t chunk = 4u << 20;
    if (!buf && !(buf = malloc(chunk))) return -1;
    uint64_t h = 1469598103934665603ULL;
    for (size_t o = 0; o < size; o += chunk) {
        size_t len = size - o < chunk ? size - o : chunk;
        if (CU(cuMemcpyDtoH_v2, buf, va + o, len) != CUDA_SUCCESS) return -1;
        for (size_t i = 0; i < len; i++) { h ^= buf[i]; h *= 1099511628211ULL; }
    }
    *out = h;
    return 0;
}

static unsigned long long fh_prefix(const CUmemFabricHandle *fh)
{
    unsigned long long v = 0;
    memcpy(&v, fh->data, sizeof(v));
    return v;
}

/* Read every mapping of another process's allocation, and with own every
 * allocation this process shares, through this process's mappings; with
 * log, log their hashes (mu held, gates closed). Returns how many were
 * read, -1 without a context; *bytes the total. */
static int scan_shared(const char *phase, int own, int log, size_t *bytes)
{
    int dev = push_any_ctx(), nr = 0;
    *bytes = 0;
    if (dev < 0) { logf_("verify %s: no context", phase); return -1; }
    uint64_t h;
    for (int j = 0; j < n_maps; j++) {
        const struct map *m = &maps[j];
        if (m->down || m->gone) continue;
        const struct imp *im = &imps[m->imp];
        if (dev_hash(m->va, m->size, &h) < 0) { logf_("verify %s imp va=%#llx: unreadable", phase, (unsigned long long)m->va); continue; }
        nr++, *bytes += m->size;
        if (log)
            logf_("verify %s imp peer=%d key=%llu fab=%d fh=%016llx off=%zu size=%zu hash=%016llx", phase, im->peer, im->key,
                  im->fab, im->fab ? fh_prefix(&im->fh) : 0ULL, m->offset, m->size, (unsigned long long)h);
    }
    for (int j = 0; own && j < n_lmaps; j++) {
        const struct lmap *l = &lmaps[j];
        unsigned long long fh = 0, id = xreg_id(l->va, l->h);
        for (int k = 0; k < n_fexps; k++) if (fexps[k].h == l->h) fh = fh_prefix(&fexps[k].fh);
        if (!id && !fh) continue;  /* not shared */
        if (dev_hash(l->va, l->size, &h) < 0) { logf_("verify %s own va=%#llx: unreadable", phase, (unsigned long long)l->va); continue; }
        nr++, *bytes += l->size;
        if (log)
            logf_("verify %s own id=%llu fh=%016llx off=%zu size=%zu hash=%016llx", phase, id, fh, l->off, l->size,
                  (unsigned long long)h);
    }
    pop_ctx(dev);
    return nr;
}

static void verify_log(const char *phase)
{
    size_t b;
    if (verify_on()) scan_shared(phase, 1, 1, &b);
}

/* Diagnostic, between "remap" and "resume" (see NVSNAP_GPUSHARE_RESUME_DIAG
 * in nvsnap-gpu-suspend.c): args "none", "imp" (read every mapping of
 * another process's allocation) or "all" (those and every allocation this
 * process shares: what verify mode reads at resume, without the log). The
 * reply gives the wall-clock time, to order the nodes' resumes. */
static void do_touch(char *reply, size_t n, const char *args)
{
    int imp = !strcmp(args, "imp"), all = !strcmp(args, "all");
    if (!imp && !all && strcmp(args, "none")) { snprintf(reply, n, "err usage: touch none|imp|all"); return; }
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    struct timespec t0, t1, w;
    size_t bytes = 0;
    int nr = 0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (imp || all) nr = scan_shared("touch", all, 0, &bytes);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    clock_gettime(CLOCK_REALTIME, &w);
    pthread_mutex_unlock(&mu);
    double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    if (nr < 0) snprintf(reply, n, "err no context");
    else snprintf(reply, n, "ok read %d mapping(s) (%zu MiB) in %.2fs; at %lld.%03ld", nr, bytes >> 20, dt,
                  (long long)w.tv_sec, w.tv_nsec / 1000000);
}

/* Catching up to a consistent point. Holding every rank's launches at
 * one instant still catches ranks at different places: a rank ahead has
 * launched a collective that waits for the same collective on a rank
 * behind, which the gate holds, so no drain finishes. "hold" closes the
 * launch gate (the memory gate stays open: NCCL's proxy copies serve the
 * kernels in flight). "poll" says whether this process's GPU work has
 * drained. "step", on a drained process, lets one held launch through.
 * The tool steps the drained ranks while any rank is busy, one launch at
 * a time, so the ranks behind catch up and none passes the ones ahead;
 * once every rank has drained at once, "quiesce" finishes. */
static void hold_launches(void)
{
    pthread_mutex_lock(&gate_mu);
    __atomic_store_n(&lgate.closed, 1, __ATOMIC_SEQ_CST);
    __atomic_store_n(&mgate.closed, 0, __ATOMIC_SEQ_CST);  /* after a "quiesce": back to holding launches only */
    mgate.pass = 0;
    pthread_cond_broadcast(&gate_cv);
    pthread_mutex_unlock(&gate_mu);
    ibv_unfence();  /* the kernels let through by "step" need NCCL's sends */
}

static void do_hold(char *reply, size_t n)
{
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    if (refuse_doomed(reply, n)) return;
    held = 0;  /* an "open" from a restore is no longer due */
    hold_launches();
    snprintf(reply, n, "ok held");
    pthread_mutex_unlock(&mu);
}

/* Drained: no launch is in a launch call and a sync started after the
 * last one finished within ms. -1 on a sync error (r). */
static int drained(int ms, CUresult *r)
{
    *r = CUDA_SUCCESS;
    /* A launch let through by "step" and not taken yet still goes to the
     * GPU: not drained until it has. One taken moves its permit to the
     * launches in flight under gate_mu: read both there, so one taken
     * between two reads is not missed. With the permit gone no launch can
     * pass the closed gate until the next "step", which needs the state
     * lock the caller holds. */
    pthread_mutex_lock(&gate_mu);
    int busy = lgate.pass || __atomic_load_n(&lgate.inflight, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&gate_mu);
    if (busy) return 0;
    if (timed_sync(ms, r, 0) < 0) return 0;
    return *r == CUDA_SUCCESS ? 1 : -1;
}

/* "poll": "ok idle <launches held>" or "ok busy". "step": the same, and
 * on an idle process with launches held, lets one through and waits for
 * its launch call to return: "ok stepped". */
static void do_poll(char *reply, size_t n, int step)
{
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    if (refuse_doomed(reply, n)) return;
    CUresult r;
    int d = lgate.closed ? drained(step ? 20 : 2, &r) : -2;
    pthread_mutex_lock(&gate_mu);
    int waiting = lgate.waiting;
    if (d == 1 && step && waiting) lgate.pass = 1, pthread_cond_broadcast(&gate_cv);
    pthread_mutex_unlock(&gate_mu);
    pthread_mutex_unlock(&mu);
    if (d == -2) snprintf(reply, n, "err not held");
    else if (d < 0) snprintf(reply, n, "err synchronize: %s", errstr(r));
    else if (!d) snprintf(reply, n, "ok busy");
    else if (!step || !waiting) snprintf(reply, n, "ok idle %d", waiting);
    else {
        /* Wait for the launch to be taken and its call to return (it may
         * block while the launch queue is full: then a poll says busy). */
        for (int i = 0; i < 1000; i++) {
            pthread_mutex_lock(&gate_mu);
            int taken = !lgate.pass;
            pthread_mutex_unlock(&gate_mu);
            if (taken && !__atomic_load_n(&lgate.inflight, __ATOMIC_SEQ_CST)) break;
            usleep(1000);
        }
        snprintf(reply, n, "ok stepped");
    }
}

/* ── NCCL's verbs ─────────────────────────────────────────────────────
 * With NCCL_IBVERBS_LIB naming libnvsnap_ibv.so, NCCL's RDMA devices,
 * queue pairs and registrations are destroyed at "release" and created
 * again at "load", on the NICs the process has then; "quiesce" first
 * lets every send NCCL posted complete, and holds NCCL's verbs calls until
 * "release" (or until the process runs again without one: ibv_unfence);
 * "fabmap" adds their
 * new numbers to the exchange and "remap" reconnects them (see
 * nvsnap_ibv.c). */
static struct {
    int (*fence)(char *, size_t), (*suspend)(char *, size_t), (*restore)(char *, size_t), (*map)(FILE *);
    int (*connect)(const char *, char *, size_t), (*count)(void), (*fds)(int *, int);
    void (*open)(void);
    int (*doomed)(void), (*doom_if_fenced)(void);
} ibv;

/* NCCL's RDMA devices open through libnvsnap_ibv (0: none, or not loaded). */
static int ibv_devices(void);

/* A "quiesce" leaves NCCL's verbs calls held until "release" (see
 * nvsnap_ibv_fence): every path that lets the app run again without a
 * release lets them run too. Nothing after a release (the library keeps
 * them held until its objects are back). */
static void ibv_unfence(void)
{
    if (ibv_doomed_here) return;
    ibv_fenced_here = 0;
    if (ibv_devices() > 0) ibv.open();
}

static int ibv_devices(void)
{
    if (!ibv.count) {
        void *h = dlopen("libnvsnap_ibv.so", RTLD_NOW | RTLD_NOLOAD);
        if (!h) return 0;
        *(void **)&ibv.fence = real_dlsym()(h, "nvsnap_ibv_fence");
        *(void **)&ibv.suspend = real_dlsym()(h, "nvsnap_ibv_suspend");
        *(void **)&ibv.restore = real_dlsym()(h, "nvsnap_ibv_restore");
        *(void **)&ibv.map = real_dlsym()(h, "nvsnap_ibv_map");
        *(void **)&ibv.connect = real_dlsym()(h, "nvsnap_ibv_connect");
        *(void **)&ibv.open = real_dlsym()(h, "nvsnap_ibv_open");
        if (!ibv.fence || !ibv.suspend || !ibv.restore || !ibv.map || !ibv.connect || !ibv.open) return 0;
        /* Optional: without it, the pause checks count NCCL's files too. */
        *(void **)&ibv.fds = real_dlsym()(h, "nvsnap_ibv_fds");
        /* Optional: without it, a refused release is not known to have
         * come after the fence (an older library reopens NCCL's calls). */
        *(void **)&ibv.doomed = real_dlsym()(h, "nvsnap_ibv_doomed");
        *(void **)&ibv.doom_if_fenced = real_dlsym()(h, "nvsnap_ibv_doom_if_fenced");
        *(void **)&ibv.count = real_dlsym()(h, "nvsnap_ibv_count");
        if (!ibv.count) return 0;
    }
    return ibv.count();
}

#ifndef GPUSHARE_RDMA_DIR
#define GPUSHARE_RDMA_DIR "/dev/infiniband/"  /* the host tests name their own */
#endif
#ifndef GPUSHARE_RDMA_EVENT
#define GPUSHARE_RDMA_EVENT "anon_inode:[infinibandevent]"  /* a verbs event file */
#endif
#ifndef GPUSHARE_PROC_SELF
#define GPUSHARE_PROC_SELF "/proc/self"  /* the host tests name one that is not there */
#endif
/* DEVX (mlx5dv) event and command channels: anonymous files a device
 * context makes. Counted, and named in a refusal, but alone they refuse
 * nothing: UCX's IB transport (NIXL) keeps one, and the nixl pause
 * releases what it holds. */
#ifndef GPUSHARE_DEVX_EVENT
#define GPUSHARE_DEVX_EVENT "anon_inode:[devx_async_event]"
#endif
#ifndef GPUSHARE_DEVX_CMD
#define GPUSHARE_DEVX_CMD "anon_inode:[devx_async_cmd]"
#endif

/* RDMA device files this process has open (and verbs event files), and
 * mappings of devices: the dump fails on any; and its DEVX channel files
 * (devx, if not NULL). nccl: leave out NCCL's own,
 * which libnvsnap_ibv holds and "release" closes (nvsnap_ibv_fds): its open
 * files, and mappings of the devices they are, which cannot be told from
 * another user's. Another user's open file still counts, even on one of
 * those devices. A mapping another user left of one of them after closing
 * its file (rdma-core unmaps at close) is not seen here: the dump fails on
 * it, and the capture rolls back as for any failed dump. */

/* NCCL's files (nvsnap_ibv_fds) in *own (malloc'd; the caller frees it),
 * as many as there are: two per device NCCL and the plugins on
 * libnvsnap_ibv opened, tens of NICs and more. 0 when there are none, or
 * when the list kept growing while it was read (cannot tell: count them
 * all). */
static int nccl_rdma_fds(int **own)
{
    *own = NULL;
    if (ibv_devices() <= 0 || !ibv.fds) return 0;
    for (int cap = 64, tries = 0; tries < 4; tries++) {
        int *a = malloc(cap * sizeof(int));
        if (!a) return 0;
        int n = ibv.fds(a, cap);
        if (n <= 0) { free(a); return 0; }
        if (n <= cap) { *own = a; return n; }
        free(a);
        cap = 2 * n;
    }
    return 0;
}

/* rdma_files with the files in own[n_own] left out. -1 (errno set) when
 * the file table or the mappings could not be read through, or a listed
 * file could not be looked at (other than one closed meanwhile): the
 * counts then prove nothing. */
static int rdma_scan(int *open, int *mapped, int *devx, const int *own, int n_own)
{
    static const size_t dl = sizeof(GPUSHARE_RDMA_DIR) - 1;
    int n_devs = 0, dx = 0;
    char (*devs)[128] = NULL, p[300], l[256];
    *open = *mapped = 0;
    if (devx) *devx = 0;
    /* NCCL's devices: no more than its files. */
    if (n_own > 0 && !(devs = malloc(n_own * sizeof(*devs)))) return -1;
    DIR *d = opendir(GPUSHARE_PROC_SELF "/fd");
    if (!d) { free(devs); return -1; }
    errno = 0;
    for (struct dirent *e; (e = readdir(d)); errno = 0) {
        if (e->d_name[0] == '.') continue;  /* "." and ".." */
        snprintf(p, sizeof(p), GPUSHARE_PROC_SELF "/fd/%s", e->d_name);
        ssize_t k;
        while ((k = readlink(p, l, sizeof(l) - 1)) < 0 && errno == EINTR) {}
        if (k < 0 && errno == ENOENT) continue;  /* closed since it was listed */
        if (k <= 0) {
            int err = k < 0 ? errno : EIO;
            closedir(d);
            free(devs);
            errno = err;
            return -1;
        }
        l[k] = 0;
        if (!strcmp(l, GPUSHARE_DEVX_EVENT) || !strcmp(l, GPUSHARE_DEVX_CMD)) { dx++; continue; }
        int dev = !strncmp(l, GPUSHARE_RDMA_DIR, dl);
        if (!dev && strcmp(l, GPUSHARE_RDMA_EVENT)) continue;
        int fd = atoi(e->d_name), mine = 0;
        for (int i = 0; !mine && i < n_own; i++) mine = own[i] == fd;
        if (!mine) { (*open)++; continue; }
        if (!dev) continue;
        int seen = (size_t)k >= sizeof(devs[0]);  /* too long to keep: its mappings count */
        for (int i = 0; !seen && i < n_devs; i++) seen = !strcmp(devs[i], l);
        if (!seen && n_devs < n_own) memcpy(devs[n_devs++], l, k + 1);
    }
    int e = errno;
    closedir(d);
    if (e) { free(devs); errno = e; return -1; }
    FILE *f = fopen(GPUSHARE_PROC_SELF "/maps", "re");
    if (!f) { free(devs); return -1; }
    while (fgets(p, sizeof(p), f)) {
        char *s = strstr(p, " " GPUSHARE_RDMA_DIR);
        if (!s) continue;
        s[strcspn(s, "\n")] = 0;
        int mine = 0;
        for (int i = 0; !mine && i < n_devs; i++) mine = !strcmp(devs[i], s + 1);
        *mapped += !mine;
    }
    int bad = ferror(f);
    fclose(f);
    free(devs);
    if (devx) *devx = dx;
    return bad ? (errno = EIO, -1) : 0;
}

/* -1 (errno set) when the scan could not finish: see rdma_scan. */
static int rdma_files(int *open, int *mapped, int *devx, int nccl)
{
    int *own = NULL, *again = NULL;
    int n = nccl ? nccl_rdma_fds(&own) : 0, r = rdma_scan(open, mapped, devx, own, n);
    /* NCCL opened or closed a device meanwhile: a number in the list may
     * have gone to another user. Count them all. */
    if (!r && n && (nccl_rdma_fds(&again) != n || memcmp(own, again, n * sizeof(int))))
        r = rdma_scan(open, mapped, devx, own, 0);
    free(own);
    free(again);
    return r;
}

/* nvsnap_rdma_users.c: the objects that link libibverbs; NCCL GIN or RMA
 * in use, or a net plugin holding RDMA (outside the state lock: they
 * resolve addresses); NIC doorbells registered for GPU access (the state
 * lock held). Reply set, 1. */
static void rdma_owners(char *out, size_t n);
static int nccl_refuse(char *reply, size_t n);
static int doorbells_refuse(char *reply, size_t n);
/* GIN or RMA plugin contexts, or DEVX objects made through dlsym, live or
 * under way (no address resolved: the state lock may be held). Reply set,
 * 1. */
static int gin_refuse(char *reply, size_t n);

/* Hold launches, drain GPU work, and check that "release" can drop every
 * shared mapping. Separate from "release" so that a busy or refusing
 * process leaves every process's mappings untouched. */
static void do_quiesce(char *reply, size_t n)
{
    /* What no release can take back is refused before anything stops: the
     * workload runs on as it was. Named before the state lock is taken:
     * naming takes the loader's lock. */
    char gin[GPUSHARE_REPLY_MAX], who[1024];
    int gin_refused = nccl_refuse(gin, sizeof(gin));
    rdma_owners(who, sizeof(who));
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    if (refuse_doomed(reply, n)) return;
    if (gin_refused || doorbells_refuse(gin, sizeof(gin))) {
        snprintf(reply, n, "%s", gin);
        pthread_mutex_unlock(&mu);
        return;
    }
    /* Busy: GPU work waits on work a gated thread has not launched yet
     * (e.g. a peer's NCCL kernel). Reopen the gate; the tool retries. If
     * "hold" held the launches, hold them again instead: the tool is
     * catching the ranks up, and this one must not run ahead of its peers,
     * which stay held. */
    held = 0;  /* an "open" from a restore is no longer due */
    int holding = __atomic_load_n(&lgate.closed, __ATOMIC_SEQ_CST);
    CUresult r;
    /* Take back a "step" permit not used yet: no launch may pass the gate
     * once quiesce has drained (one already let through counts as
     * inflight, and gate_close waits for it). */
    pthread_mutex_lock(&gate_mu);
    lgate.closed = 1;
    lgate.pass = mgate.pass = 0;
    pthread_mutex_unlock(&gate_mu);
    /* Drain without the state lock: a call already past the memory gate
     * (w_map, w_alloc, ...) takes it, and gate_close waits for that call.
     * Only this thread runs commands, so nothing else opens the gates or
     * steps a launch meanwhile; what the calls draining now change is read
     * below, once the lock is taken again with both gates closed. */
    pthread_mutex_unlock(&mu);
    int busy = gate_close(&lgate, 2000) < 0 || timed_sync(2000, &r, 1) < 0 ||
               gate_close(&mgate, 2000) < 0 || timed_sync(2000, &r, 1) < 0;
    if (busy || lock_ctl()) {
        if (holding) hold_launches();
        else gate_open();
        snprintf(reply, n, busy ? "err busy (GPU work did not drain)" : "err busy (state lock)");
        return;
    }
    /* From here no GIN or RMA plugin context and no DEVX object is made
     * until the gates open (nvsnap_rdma_users.c): one made or under way
     * since the check above refuses now, while the workload can run on. */
    reply[0] = 0;
    gin_refuse(reply, n);
    for (int i = 0; i < n_imps; i++) {
        if (!imps[i].peer && !imps[i].released && imp_live(i)) resolve_import(&imps[i]);
        /* A multicast object the app joins is tracked as one (imp_to_mc):
         * remapped as an import, its mapping would wait for every device
         * of the group, this one included, and never return. */
        if (imps[i].mc && !imps[i].released && imp_live(i) && !reply[0])
            snprintf(reply, n, "err import of handle %llu is multicast object %llu of pid %d, which this process "
                     "never joined", (unsigned long long)imps[i].app_h, imps[i].key, imps[i].peer);
    }
    for (int i = 0; i < n_mcs; i++)
        if (!mcs[i].creator && !mcs[i].peer && mcs[i].ufd && !mcs[i].dead && mc_live(i)) resolve_mc(&mcs[i]);
    if (r != CUDA_SUCCESS)
        snprintf(reply, n, "err synchronize: %s", errstr(r));
    else if (n_legacy)
        snprintf(reply, n, "err %d CUDA IPC import(s) of memory not allocated through "
                 "libnvsnap_gpushare (cuMemAlloc >= 2 MiB) cannot be restored", n_legacy);
    /* Fabric imports with no exporter on this node: from another node (see
     * struct fabmap), unless fabric support is hidden. */
    int remote_ok = !fabric_hidden();
    for (int i = 0; !reply[0] && i < n_imps; i++)
        if (!imps[i].peer && !(imps[i].fab && remote_ok) && !imps[i].released && imp_live(i))
            snprintf(reply, n, "err import of handle %llu has no known exporter",
                     (unsigned long long)imps[i].app_h);
    for (int i = 0; !reply[0] && i < n_mcs; i++)
        if (!mcs[i].dead && !mcs[i].creator && !mcs[i].peer && !(mcs[i].fab && remote_ok) && mc_live(i))
            snprintf(reply, n, "err multicast import of handle %llu has no known creator",
                     (unsigned long long)mcs[i].app_h);
    for (int i = 0; !reply[0] && i < n_mcbinds; i++) {
        struct mcbind *b = &mcbinds[i];
        if (b->memh && b->memh_released && !(b->ucva = lmap_va(b->memh)))
            snprintf(reply, n, "err memory bound to a multicast object is neither held nor mapped");
    }
    /* RDMA left in the process but NCCL's (which "release" closes) fails
     * the dump after the workload has stopped: refuse here instead, while
     * it can still run on. The pauses (mx, nixl) have dropped theirs. */
    int ro, rm, rx;
    if (!reply[0] && rdma_files(&ro, &rm, &rx, 1) < 0)
        snprintf(reply, n, "err cannot read this process's open files (%s): RDMA a dump cannot save was not "
                 "looked for", strerror(errno));
    else if (!reply[0] && (ro || rm)) {
        char dx[48] = "";
        if (rx) snprintf(dx, sizeof(dx), ", %d DEVX event file(s)", rx);
        snprintf(reply, n, "err %d RDMA device file(s) open, %d mapped%s, outside NCCL's verbs library%s%s%s: CRIU "
                 "cannot dump them", ro, rm, dx, who[0] ? " (" : "", who, who[0] ? ")" : "");
    }
    /* NCCL's sends complete while every peer still has its queue pairs. */
    char fq[200];
    if (!reply[0] && ibv_devices() > 0 && ibv.fence(fq, sizeof(fq)) < 0)
        snprintf(reply, n, "err busy (NCCL verbs: %s)", fq + (strncmp(fq, "err ", 4) ? 0 : 4));
    if (reply[0]) gate_open();
    else {
        verify_log("quiesce");
        snprintf(reply, n, "ok quiesced");
        ibv_fenced_here = ibv_devices() > 0;
    }
    pthread_mutex_unlock(&mu);
}

static double secs(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

/* Point the app's own copies of the fds it exported at /dev/null (mu
 * held, before our dups in exps are closed). Apps can keep them: FlashInfer
 * sends its export to itself and closes neither copy. They pin the
 * pre-checkpoint memory and CRIU cannot dump them. The fd numbers stay
 * valid, for the app to close. Returns how many, or -1. */
static int void_export_copies(void)
{
    DIR *d = opendir("/proc/self/fd");
    int nul = open("/dev/null", O_RDWR | O_CLOEXEC), nv = 0;
    pid_t me = getpid();
    struct dirent *e;
    if (!d || nul < 0) nv = -1;
    while (nv >= 0 && (e = readdir(d))) {
        int fd = atoi(e->d_name), fl;
        if (e->d_name[0] == '.' || fd == dirfd(d) || fd == nul) continue;
        for (int i = 0; i < n_exps; i++) {
            if (fd == exps[i].fd || syscall(SYS_kcmp, me, me, KCMP_FILE, exps[i].fd, fd) != 0) continue;
            if ((fl = fcntl(fd, F_GETFD)) < 0 || dup3(nul, fd, fl & FD_CLOEXEC ? O_CLOEXEC : 0) < 0) nv = -1;
            else nv++;
            break;
        }
    }
    if (d) closedir(d);
    if (nul >= 0) close(nul);
    return nv;
}

/* The last "release" refused before it changed anything, as "err not
 * quiesced" does: its lease stands. */
static int release_untouched;

/* args "<store> <ckpt-dir> [cache]": save the cuMemAlloc allocations to a
 * chunk store (see valloc_drop), with a copy in the node cache; NULL: to
 * host memory. */
/* After a successful "release": one line on what the driver checkpoint
 * still takes from this process (mu held). Counts are n/MiB. "maps" are
 * this process's mappings of NVIDIA device files, which include memory
 * the shim never sees (the driver's own, managed, pinned). */
static void log_left_to_driver(void)
{
    static const char *why[] = { "offset", "multi", "valloc", "retained" };
    int nw[4] = { 0 }, ndev = 0, nm[3] = { 0 };
    size_t bw[4] = { 0 }, bm[3] = { 0 };
    unsigned long long pres = 0, pused = 0, gres = 0;
    for (int k = 0; k < n_lmaps; k++) {
        const char *w = xd_why_not(k);
        for (int i = 0; w && i < 4; i++)
            if (!strcmp(w, why[i])) nw[i]++, bw[i] += lmaps[k].size;
    }
    CU(cuDeviceGetCount, &ndev);
    for (int d = 0; d < ndev && d < MAX_DEV; d++) {
        CUmemoryPool pl[2] = { 0 };
        cuuint64_t v;
        CU(cuDeviceGetDefaultMemPool, &pl[0], d);
        CU(cuDeviceGetMemPool, &pl[1], d);
        for (int i = 0; i < 2; i++) {
            if (!pl[i] || (i && pl[1] == pl[0])) continue;
            if (CU(cuMemPoolGetAttribute, pl[i], CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, &v) == CUDA_SUCCESS) pres += v;
            if (CU(cuMemPoolGetAttribute, pl[i], CU_MEMPOOL_ATTR_USED_MEM_CURRENT, &v) == CUDA_SUCCESS) pused += v;
        }
        if (CU(cuDeviceGetGraphMemAttribute, d, CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT, &v) == CUDA_SUCCESS) gres += v;
    }
    FILE *f = fopen("/proc/self/maps", "re");
    char line[512];
    while (f && fgets(line, sizeof(line), f)) {
        unsigned long a, b;
        char *p = strstr(line, " /dev/nvidia");
        if (!p || sscanf(line, "%lx-%lx", &a, &b) != 2) continue;
        int i = !strncmp(p + 1, "/dev/nvidiactl", 14) ? 0 : !strncmp(p + 1, "/dev/nvidia-uvm", 15) ? 1 : 2;
        nm[i]++, bm[i] += b - a;
    }
    if (f) fclose(f);
    logf_("left to driver: app cuMem offset=%d/%zu multi=%d/%zu valloc=%d/%zu retained=%d/%zu host=%d/%zu "
          "numa-unmapped=%d/%zu; pools reserved=%llu used=%llu; graph-mem=%llu; "
          "maps nvidiactl=%d/%zu nvidia-uvm=%d/%zu nvidiaN=%d/%zu (MiB)",
          nw[0], bw[0] >> 20, nw[1], bw[1] >> 20, nw[2], bw[2] >> 20, nw[3], bw[3] >> 20, xd_left_host,
          xd_left_host_b >> 20, xd_left_numa, xd_left_numa_b >> 20, pres >> 20, pused >> 20, gres >> 20,
          nm[0], bm[0] >> 20, nm[1], bm[1] >> 20, nm[2], bm[2] >> 20);
}

static void do_release(char *reply, size_t n, const char *args)
{
    release_untouched = 0;
    if (lock_ctl()) {
        snprintf(reply, n, "err busy (state lock)");
        /* After the fence, the other ranks release now: this one, which
         * could not, must never run again (see ibv_doomed_here). Without
         * the state lock: the library is told on its own (an older one,
         * without the call, keeps the calls held as gpushare never opens
         * them again). */
        if (ibv_fenced_here && !ibv_doomed_here) {
            if (ibv.doom_if_fenced) ibv.doom_if_fenced();
            ibv_doomed_here = 1;
            logf_("release: the state lock is busy after the fence: this process cannot run again");
        }
        return;
    }
    if (refuse_doomed(reply, n)) return;
    if (!gated) {
        snprintf(reply, n, "err not quiesced");
        pthread_mutex_unlock(&mu);
        return;
    }
    /* A GIN or RMA plugin context or DEVX object: none is made while the
     * process is quiesced, and one under way refused the "quiesce"; checked
     * again before anything goes. */
    if (gin_refuse(reply, n)) {
        release_untouched = 1;
        pthread_mutex_unlock(&mu);
        return;
    }
    /* Before any memory goes: NCCL's registrations of it come first. */
    if (ibv_devices() > 0 && ibv.suspend(reply, n) < 0) {
        if (ibv.doomed && ibv.doomed()) {
            ibv_doomed_here = 1;
            logf_("release: NCCL's verbs refused after the fence (%s): this process cannot run again", reply);
        }
        pthread_mutex_unlock(&mu);
        return;
    }
    virt = 1;  /* handles the app holds are freed from now on */
    store[0] = cache[0] = 0;
    st_written = st_dedup = st_zero = 0;
    if (args) {
        char ckdir[400], path[512];
        if (sscanf(args, "%399s %399s %399s", store, ckdir, cache) < 2) {
            snprintf(reply, n, "err usage: release <store> <ckpt-dir> [cache]");
            store[0] = 0;
            pthread_mutex_unlock(&mu);
            return;
        }
        mkdir(store, 0755);
        snprintf(path, sizeof(path), "%s/chunks", store);
        mkdir(path, 0755);
        mkdir(ckdir, 0755);
        snprintf(path, sizeof(path), "%s/gpu-%d.chunks", ckdir, getpid());
        if (!(chunk_list = fopen(path, "we"))) {
            snprintf(reply, n, "err open %.200s: %s", path, strerror(errno));
            store[0] = 0;
            pthread_mutex_unlock(&mu);
            return;
        }
    }
    /* Each object is marked dropped only once it is: if a step fails, the
     * tool rolls back with "load", "remap" and "resume", which restore
     * exactly what was dropped. */
    CUresult r = CUDA_SUCCESS;
    const char *what = "";
    int dev = push_any_ctx();
    int nm = 0, nmc = 0;
    for (int i = 0; r == CUDA_SUCCESS && i < n_maps; i++)
        if (!maps[i].gone && !maps[i].down) {
            what = "unmap import";
            if ((r = REAL(r_unmap, "cuMemUnmap")(maps[i].va, maps[i].size)) == CUDA_SUCCESS) maps[i].down = 1;
            nm++;
        }
    for (int i = 0; i < n_mcs; i++) {
        if (mcs[i].ufd) close(mcs[i].ufd);  /* as below */
        mcs[i].ufd = 0;
    }
    for (int i = 0; r == CUDA_SUCCESS && i < n_imps; i++) {
        if (imps[i].ufd) close(imps[i].ufd);  /* would pin the exporter's memory */
        imps[i].ufd = 0;
        if (imps[i].released) continue;
        what = "release import";
        if (!imps[i].app_released) r = REAL(r_release, "cuMemRelease")(imps[i].cur_h);
        if (r == CUDA_SUCCESS) imps[i].released = 1;
    }
    /* Multicast: unmap, unbind, then drop the object. */
    for (int i = 0; r == CUDA_SUCCESS && i < n_mcmaps; i++) {
        if (mcmaps[i].down) continue;
        what = "unmap multicast";
        if ((r = REAL(r_unmap, "cuMemUnmap")(mcmaps[i].va, mcmaps[i].size)) == CUDA_SUCCESS) mcmaps[i].down = 1;
    }
    for (int i = 0; r == CUDA_SUCCESS && i < n_mcbinds; i++) {
        struct mcbind *b = &mcbinds[i];
        if (b->unbound) continue;
        what = "unbind multicast";
        r = REAL(r_mc_unbind, "cuMulticastUnbind")(mcs[b->mc].cur_h, b->dev, b->mcoff, b->size);
        if (r == CUDA_SUCCESS) b->unbound = 1;
    }
    /* A creator cannot tell whether its object is still used once the app
     * has let go of it here: by importers in other processes, or by this
     * one through its own export (an entry with peer = our pid). It stays
     * restorable, and is re-created when an importer asks (export_id). */
    for (int i = 0; r == CUDA_SUCCESS && i < n_mcs; i++) {
        if (mcs[i].dead || mcs[i].released) continue;
        int live = mc_live(i);
        if (!live && !mcs[i].creator) {
            /* The app let go of this importer and no longer maps or binds
             * it. A handle we re-imported for it (own) is ours to release;
             * only then is it dead, so a failed release rolls back as is. */
            if (mcs[i].own) {
                what = "release multicast";
                if ((r = REAL(r_release, "cuMemRelease")(mcs[i].cur_h)) != CUDA_SUCCESS) continue;
                mcs[i].own = 0;
            }
            mcs[i].dead = 1;
            continue;
        }
        what = "release multicast";
        if (!mcs[i].app_released || mcs[i].own) r = REAL(r_release, "cuMemRelease")(mcs[i].cur_h);
        if (r == CUDA_SUCCESS) mcs[i].released = 1, mcs[i].own = 0;
        nmc += live;
    }
    size_t nb = 0;
    double t0 = secs();
    for (int i = 0; r == CUDA_SUCCESS && i < n_vallocs; i++) {
        what = "save allocation";
        r = valloc_drop(&vallocs[i]);
        nb += vallocs[i].size;
    }
    int nx = 0;
    size_t nxb = 0;
    if (r == CUDA_SUCCESS) {
        what = "save app allocation";
        r = xdrop_save_all(&nx, &nxb);
        nb += nxb;
    }
    if (nx) logf_("release: saved and freed %d allocation(s) of the app (%zu MiB)", nx, nxb >> 20);
    for (int i = 0; i < n_lmaps; i++) lmaps[i].fresh = 0;  /* pre-checkpoint from now on */
    for (int i = 0; i < n_swaps; i++) swaps[i].loaded = 0;
    for (int i = 0; i < n_mcbinds; i++) mcbinds[i].loaded = 0;
    if (r == CUDA_SUCCESS) what = "write chunk list";
    if (chunk_list) {  /* durable before the checkpoint is reported done */
        if (fclose(chunk_list) != 0 && r == CUDA_SUCCESS) r = CUDA_ERROR_FILE_NOT_FOUND;
        chunk_list = NULL;
        int sfd = open(store, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (sfd < 0 || syncfs(sfd) != 0) r = r == CUDA_SUCCESS ? CUDA_ERROR_FILE_NOT_FOUND : r;
        if (sfd >= 0) close(sfd);
    }
    double ts = secs() - t0;
    stage_put();
    for (int i = 0; r == CUDA_SUCCESS && i < n_hregs; i++) {
        if (hregs[i].down) continue;
        what = "unregister host memory";
        r = CU(cuMemHostGetDevicePointer_v2, &hregs[i].dptr, hregs[i].p, 0);
        if (r == CUDA_SUCCESS) r = REAL(r_host_unreg, "cuMemHostUnregister")(hregs[i].p);
        if (r == CUDA_SUCCESS) hregs[i].down = 1;
    }
    /* Exported fds pin the pre-checkpoint memory: drop them, once nothing
     * is left to roll back. */
    int nv = 0;
    if (r == CUDA_SUCCESS && (nv = void_export_copies()) < 0) {
        what = "point exported fds at /dev/null";
        r = CUDA_ERROR_OPERATING_SYSTEM;
    }
    if (nv > 0) logf_("pointed %d fd(s) the app kept of its exports at /dev/null", nv);
    for (int i = 0; r == CUDA_SUCCESS && i < n_exps; i++) close(exps[i].fd);
    if (r == CUDA_SUCCESS) n_exps = n_pubs = 0;
    if (r == CUDA_SUCCESS) {  /* our import events (see ioctl): CRIU cannot dump them */
        pthread_mutex_lock(&imex_mu);
        for (int i = 0; i < n_evs; i++) close(evs[i].fd);
        n_evs = 0;
        pthread_mutex_unlock(&imex_mu);
    }
    if (r == CUDA_SUCCESS) log_left_to_driver();
    pop_ctx(dev);
    if (r == CUDA_SUCCESS)
        snprintf(reply, n, "ok released %d mapping(s), %d multicast object(s), %d host buffer(s), "
                 "saved %d allocation(s) (%zu MiB) to %s in %.1fs: %zu MiB written, %zu MiB already stored, "
                 "%zu MiB zero", nm, nmc, n_hregs, n_vallocs, nb >> 20, args ? "store" : "memory", ts,
                 (args ? st_written : nb) >> 20, st_dedup >> 20, st_zero >> 20);
    else snprintf(reply, n, "err release: %s: %s", what, errstr(r));
    pthread_mutex_unlock(&mu);
}

/* Re-create the saved allocations (each process at once; "remap" needs
 * them, and peers' re-imports of them, after this). */
/* cache: this node's cache of the store, NULL for none. */
static CUresult replace_alloc(int k);

/* Prefault: "remap" registers the host buffers "release" unregistered
 * again, and the first process to register memory without pages (a large
 * /dev/shm pool, e.g. ModelExpress's, comes back from a restore empty)
 * allocates and zeroes them: 30-40 s for 600 GiB, while the other ranks
 * wait. "load" is bound by the store's disk, so fault the pages in then,
 * in the background; "remap" waits for it before registering. Chunks are
 * taken from a different start in each process, so that the processes
 * mapping one pool share the work. */
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#define MADV_POPULATE_WRITE 23
#endif
#define PREFAULT_THREADS 2
#define PREFAULT_CHUNK (64UL << 20)  /* each madvise holds the mmap lock: keep it short */
struct pf_chunk { char *p; size_t len; int ro; };
static struct pf_chunk *pf_chunks;
static size_t pf_n, pf_start, pf_next;
static int pf_err;
static pthread_t pf_t[PREFAULT_THREADS];
static int pf_nt;
static double pf_t0, pf_done[PREFAULT_THREADS];

static void *prefault_main(void *arg)
{
    for (size_t i; (i = __atomic_fetch_add(&pf_next, 1, __ATOMIC_RELAXED)) < pf_n; ) {
        struct pf_chunk *c = &pf_chunks[(pf_start + i) % pf_n];
        if (madvise(c->p, c->len, c->ro ? MADV_POPULATE_READ : MADV_POPULATE_WRITE) != 0)
            __atomic_store_n(&pf_err, errno, __ATOMIC_RELAXED);
    }
    *(double *)arg = secs();
    return NULL;
}

/* Split host buffer i into chunks (madvise wants page-aligned ranges);
 * with out NULL, only count them. */
static size_t pf_split(int i, struct pf_chunk *out)
{
    size_t pg = sysconf(_SC_PAGESIZE), k = 0;
    char *b = (char *)((uintptr_t)hregs[i].p & ~(pg - 1)), *e = (char *)hregs[i].p + hregs[i].size;
    for (char *c = b; c < e; c += PREFAULT_CHUNK, k++)
        if (out)
            out[k] = (struct pf_chunk){ c, (size_t)(e - c) < PREFAULT_CHUNK ? (size_t)(e - c) : PREFAULT_CHUNK,
                                        !!(hregs[i].flags & CU_MEMHOSTREGISTER_READ_ONLY) };
    return k;
}

/* Start faulting in the unregistered host buffers (mu held). */
static void prefault_start(void)
{
    size_t n = 0;
    for (int i = 0; i < n_hregs; i++)
        if (hregs[i].down) n += pf_split(i, NULL);
    if (!n || !(pf_chunks = calloc(n, sizeof(*pf_chunks)))) return;
    pf_n = 0;
    for (int i = 0; i < n_hregs; i++)
        if (hregs[i].down) pf_n += pf_split(i, pf_chunks + pf_n);
    pf_start = (size_t)getpid() * 7919 % pf_n;
    pf_next = 0;
    pf_err = 0;
    pf_t0 = secs();
    for (pf_nt = 0; pf_nt < PREFAULT_THREADS; pf_nt++)
        if (pthread_create(&pf_t[pf_nt], NULL, prefault_main, &pf_done[pf_nt]) != 0) break;
}

/* Wait for the prefault ("remap", mu held): how long it ran (0 if it did
 * not), and how long this waited for it. */
static double prefault_wait(double *ran)
{
    double t = secs();
    *ran = 0;
    for (int i = 0; i < pf_nt; i++) {
        pthread_join(pf_t[i], NULL);
        if (pf_done[i] - pf_t0 > *ran) *ran = pf_done[i] - pf_t0;
    }
    if (pf_nt) {
        if (pf_err) logf_("prefault host memory: %s (registering faults the rest in)", strerror(pf_err));
    }
    pf_nt = 0;
    free(pf_chunks);
    pf_chunks = NULL;
    return secs() - t;
}

/* Set by "load"; from then on UCX route checks read the kernel (see
 * kernel_routes). The process may now be in another pod even when its
 * network namespace has the inode number of the one UCX read its routes in:
 * the kernel hands freed inode numbers out again, so a pod restored onto its
 * capture node can get the captured pod's number back. */
static int routes_restored;

static void do_load(char *reply, size_t n, const char *cache_dir)
{
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    __atomic_store_n(&routes_restored, 1, __ATOMIC_SEQ_CST);  /* see kernel_routes */
    snprintf(cache, sizeof(cache), "%s", cache_dir ? cache_dir : "");
    imex_resubscribe();  /* before any fabric use (see "IMEX channel") */
    if (!pf_nt) prefault_start();
    st_hit = st_miss = 0;
    int dev = push_any_ctx(), nl = 0;
    size_t nb = 0;
    double t0 = secs();
    CUresult r = CUDA_SUCCESS;
    for (int i = 0; r == CUDA_SUCCESS && i < n_vallocs; i++) {
        if (!vallocs[i].dropped) continue;
        if ((r = valloc_restore(&vallocs[i])) != CUDA_SUCCESS)
            snprintf(reply, n, "err load allocation %#llx+%zu: %s", (unsigned long long)vallocs[i].va,
                     vallocs[i].size, errstr(r));
        nl++;
        nb += vallocs[i].size;
    }
    int nx = 0;
    size_t nxb = 0;
    if (r == CUDA_SUCCESS) r = xdrop_load_all(&nx, &nxb, reply, n);
    nl += nx;
    nb += nxb;
    stage_put();
    for (int i = 0; r == CUDA_SUCCESS && i < n_fexps; i++) {  /* see struct fabmap */
        CUmemFabricHandle old = fexps[i].fh, nf;
        int done = !fexps[i].id;
        for (int k = 0; !done && k < n_pubs; k++) done = !memcmp(pubs[k].cur.data, old.data, sizeof(old.data));
        if (done) continue;
        /* A fabric handle exported again for memory created before the
         * checkpoint does not import (INVALID_VALUE): replace the memory
         * first (see replace_alloc). Multicast objects are re-created. */
        int k = -1;
        for (int x = 0; !fexps[i].mc && k < 0 && x < n_xregs; x++)
            if (xregs[x].id == fexps[i].id && !xregs[x].h)
                for (int l = 0; k < 0 && l < n_lmaps; l++)
                    if (lmaps[l].va == xregs[x].va) k = l;
        if (k >= 0 && !lmaps[k].fresh && (r = replace_alloc(k)) != CUDA_SUCCESS) {
            snprintf(reply, n, "err replace fabric id %llu: %s", fexps[i].id, errstr(r));
            break;
        }
        CUresult e = export_id(fexps[i].id, 1, NULL, &nf);
        if (e == CUDA_ERROR_NOT_FOUND) continue;  /* freed */
        if ((r = e) != CUDA_SUCCESS) {
            snprintf(reply, n, "err export fabric id %llu again: %s", fexps[i].id, errstr(r));
            break;
        }
        PUSH(pubs, ((struct fabmap){ old, nf }));
        for (int j = i; j < n_fexps; j++)
            if (!memcmp(fexps[j].fh.data, old.data, sizeof(old.data))) fexps[j].fh = nf;
    }
    char rq[160] = "";
    if (r == CUDA_SUCCESS && ibv_devices() > 0 && ibv.restore(rq, sizeof(rq)) < 0) {
        snprintf(reply, n, "%s", rq);  /* GPU memory is back: NCCL's registrations of it now */
        r = CUDA_ERROR_UNKNOWN;
    }
    if (r == CUDA_SUCCESS)
        snprintf(reply, n, "ok loaded %d allocation(s) (%zu MiB) in %.1fs: %zu MiB from cache, %zu MiB from store%s%s",
                 nl, nb >> 20, secs() - t0, st_hit >> 20, st_miss >> 20, rq[0] ? "; NCCL verbs: " : "", rq + (rq[0] ? 3 : 0));
    pop_ctx(dev);
    pthread_mutex_unlock(&mu);
}

/* Write our fabric handles' old -> new list ("load") to path, as hex. */
static void do_fabmap(char *reply, size_t n, const char *path)
{
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    FILE *fp = fopen(path, "we");
    char a[2 * sizeof(((CUmemFabricHandle *)0)->data) + 1], b[sizeof(a)];
    for (int i = 0; fp && i < n_pubs; i++) {
        hex_encode(pubs[i].old.data, sizeof(pubs[i].old.data), a);
        hex_encode(pubs[i].cur.data, sizeof(pubs[i].cur.data), b);
        fprintf(fp, "%s %s\n", a, b);
    }
    int nv = fp && ibv_devices() > 0 ? ibv.map(fp) : 0;  /* NCCL's queue pairs, keys and ports */
    if (!fp || fclose(fp)) snprintf(reply, n, "err write %.200s: %s", path, strerror(errno));
    else snprintf(reply, n, "ok %d fabric handle(s), %d verbs line(s)", n_pubs, nv);
    pthread_mutex_unlock(&mu);
}

/* Read the fabric handles of all nodes (mu held). */
static int read_fabmap(const char *path, char *reply, size_t n)
{
    FILE *fp = fopen(path, "re");
    char a[2 * sizeof(((CUmemFabricHandle *)0)->data) + 1], b[sizeof(a)];
    if (!fp) { snprintf(reply, n, "err read %.200s: %s", path, strerror(errno)); return -1; }
    n_fmap = 0;
    while (fscanf(fp, "%128s %128s", a, b) == 2) {
        struct fabmap m;
        if (hex_decode(a, m.old.data, sizeof(m.old.data)) == 0 && hex_decode(b, m.cur.data, sizeof(m.cur.data)) == 0)
            PUSH(fmap, m);
    }
    fclose(fp);
    return 0;
}

/* Import again what was exported on another node, by its new fabric
 * handle; fh becomes the new handle. */
static CUresult remote_fetch(CUmemFabricHandle *fh, CUmemGenericAllocationHandle *h, char *rep, size_t n)
{
    for (int i = 0; i < n_fmap; i++)
        if (!memcmp(fmap[i].old.data, fh->data, sizeof(fh->data))) {
            snprintf(rep, n, "ok");
            CUresult r = REAL(r_import, "cuMemImportFromShareableHandle")(h, &fmap[i].cur, CU_MEM_HANDLE_TYPE_FABRIC);
            if (r == CUDA_SUCCESS) {
                *fh = fmap[i].cur;
            } else {
                char o[2 * sizeof(fh->data) + 1], c[sizeof(o)];
                hex_encode(fh->data, sizeof(fh->data), o);
                hex_encode(fmap[i].cur.data, sizeof(fmap[i].cur.data), c);
                logf_("import fabric handle %.40s (was %.40s): %s", c, o, errstr(r));
            }
            return r;
        }
    snprintf(rep, n, "err not in the fabric map of the other nodes");
    return CUDA_ERROR_NOT_FOUND;
}

static void do_remap(char *reply, size_t n, const char *fabmap_path)
{
    char rep[256] = "no reply";
    int nm = 0, ngone = 0, nh = 0;
    size_t hb = 0;
    CUresult r = CUDA_SUCCESS;
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    /* Where the time goes: host register, imports from this node's
     * processes and from other nodes, map + set access, multicast. */
    double t0 = secs(), t, th = 0, tl = 0, tr = 0, tm = 0, tmc = 0, tpf, tpr;
    int dev = push_any_ctx();
    if (fabmap_path && read_fabmap(fabmap_path, reply, n) < 0) goto out;
    for (int i = 0; i < n_vallocs; i++)
        if ((r = valloc_restore(&vallocs[i])) != CUDA_SUCCESS) {
            snprintf(reply, n, "err restore allocation %#llx+%zu: %s", (unsigned long long)vallocs[i].va,
                     vallocs[i].size, errstr(r));
            goto out;
        }
    tpf = prefault_wait(&tpr);
    t = secs();
    for (int i = 0; i < n_hregs; i++) {
        CUdeviceptr d = 0;
        if (!hregs[i].down) continue;
        hb += hregs[i].size;
        r = REAL(r_host_reg, "cuMemHostRegister_v2")(hregs[i].p, hregs[i].size, hregs[i].flags);
        if (r == CUDA_SUCCESS) r = CU(cuMemHostGetDevicePointer_v2, &d, hregs[i].p, 0);
        if (r == CUDA_SUCCESS && d != hregs[i].dptr) r = CUDA_ERROR_INVALID_VALUE;
        if (r != CUDA_SUCCESS) {
            snprintf(reply, n, "err re-register host %p+%zu (device pointer %#llx -> %#llx): %s", hregs[i].p,
                     hregs[i].size, (unsigned long long)hregs[i].dptr, (unsigned long long)d, errstr(r));
            goto out;
        }
        hregs[i].down = 0;
        nh++;
    }
    th = secs() - t;
    for (int i = 0; r == CUDA_SUCCESS && i < n_imps; i++) {
        struct imp *im = &imps[i];
        if (!im->released) continue;
        int mapped = 0;
        for (int j = 0; j < n_maps; j++) mapped |= maps[j].imp == i;
        if (im->app_released && !mapped) { im->released = 0; continue; }  /* nothing to restore */
        CUmemGenericAllocationHandle h;
        const char *what = "import";
        t = secs();
        r = im->peer > 0 ? refetch(im->peer, im->key, im->fab, &h, rep, sizeof(rep))
                         : remote_fetch(&im->fh, &h, rep, sizeof(rep));
        *(im->peer > 0 ? &tl : &tr) += secs() - t;
        t = secs();
        if (r != CUDA_SUCCESS && !strncmp(rep, "err gone", 8)) {
            /* The exporter freed it: like CUDA IPC after the exporter's
             * cuMemFree, the memory is undefined. Keep the VA reserved
             * and unmapped. */
            for (int j = 0; j < n_maps; j++)
                if (maps[j].imp == i) { maps[j].gone = 1; maps[j].down = 0; ngone++; }
            im->released = 0;
            im->app_released = 1;
            r = CUDA_SUCCESS;
            continue;
        }
        if (r != CUDA_SUCCESS && strncmp(rep, "ok", 2)) {
            snprintf(reply, n, "err export of id %llu from pid %d: %.160s", im->key, im->peer, rep);
            goto out;
        }
        for (int j = 0; r == CUDA_SUCCESS && j < n_maps; j++) {
            if (maps[j].imp != i || !maps[j].down) continue;
            what = "map";
            r = REAL(r_map, "cuMemMap")(maps[j].va, maps[j].size, maps[j].offset, h, 0);
            if (r == CUDA_SUCCESS && maps[j].nacc) {
                what = "set access";
                r = REAL(r_set_access, "cuMemSetAccess")(maps[j].va, maps[j].size, maps[j].acc, maps[j].nacc);
            }
            if (r != CUDA_SUCCESS)
                snprintf(reply, n, "err remap id %llu from pid %d: %s %#llx+%zu: %s", im->key, im->peer,
                         what, (unsigned long long)maps[j].va, maps[j].size, errstr(r));
            else maps[j].down = 0;
            nm++;
        }
        tm += secs() - t;
        if (r != CUDA_SUCCESS) {
            if (!strcmp(what, "import"))
                snprintf(reply, n, "err remap id %llu from pid %d: import: %s", im->key, im->peer, errstr(r));
            goto out;
        }
        im->cur_h = h;
        im->released = 0;
        if (im->app_released) REAL(r_release, "cuMemRelease")(h);  /* mappings hold the memory */
    }
    /* A release that failed after unmapping an import but before releasing
     * it: the handle is still held, map it again. */
    for (int j = 0; r == CUDA_SUCCESS && j < n_maps; j++) {
        struct map *m = &maps[j];
        if (!m->down || m->gone || imps[m->imp].released) continue;
        r = REAL(r_map, "cuMemMap")(m->va, m->size, m->offset, imps[m->imp].cur_h, 0);
        if (r == CUDA_SUCCESS && m->nacc) r = REAL(r_set_access, "cuMemSetAccess")(m->va, m->size, m->acc, m->nacc);
        if (r != CUDA_SUCCESS) {
            snprintf(reply, n, "err map again %#llx+%zu: %s", (unsigned long long)m->va, m->size, errstr(r));
            goto out;
        }
        m->down = 0;
        nm++;
    }
    /* Multicast objects: rejoin now, bind in "resume" (binding blocks until
     * every device of the group has been added, in every process). */
    int nmc = 0;
    t = secs();
    for (int i = 0; i < n_mcs; i++) {
        struct mcobj *m = &mcs[i];
        if (m->dead || !m->released) continue;  /* a creator may be re-created by a peer's request */
        if (m->creator && !mc_live(i)) continue;  /* only importers use it: re-created when one asks */
        nmc++;
        if (m->creator) {
            if ((r = mc_recreate(m)) != CUDA_SUCCESS) {
                snprintf(reply, n, "err re-create multicast id %llu (%d device(s), first %d, %zu bytes, %u in group): %s",
                         m->key, m->ndev, m->ndev ? m->devs[0] : -1, m->prop.size, m->prop.numDevices, errstr(r));
                goto out;
            }
            continue;
        }
        CUmemGenericAllocationHandle h;
        r = m->peer > 0 ? refetch(m->peer, m->key, m->fab, &h, rep, sizeof(rep))
                        : remote_fetch(&m->fh, &h, rep, sizeof(rep));
        if (r != CUDA_SUCCESS && strncmp(rep, "ok", 2)) {
            snprintf(reply, n, "err export of multicast id %llu from pid %d: %.160s", m->key, m->peer, rep);
            goto out;
        }
        for (int d = 0; r == CUDA_SUCCESS && d < m->ndev; d++)
            r = REAL(r_mc_add, "cuMulticastAddDevice")(h, m->devs[d]);
        if (r != CUDA_SUCCESS) {
            snprintf(reply, n, "err rejoin multicast id %llu from pid %d: %s", m->key, m->peer, errstr(r));
            goto out;
        }
        m->cur_h = h;
        m->released = 0;
        m->own = m->app_released;
    }
    tmc = secs() - t;
    snprintf(reply, n, "ok remapped %d mapping(s), %d freed by their exporter, %d multicast object(s), "
             "%d host buffer(s) in %.2fs: host register %.2fs (%zu MiB; prefault %.1fs, waited %.1fs), "
             "import %.2fs here + %.2fs remote, map %.2fs, multicast %.2fs", nm, ngone, nmc, nh, secs() - t0, th,
             hb >> 20, tpr, tpf, tl, tr, tm, tmc);
    if (ibv_devices() > 0 && ibv.connect(fabmap_path, rep, sizeof(rep)) < 0)
        snprintf(reply, n, "%.*s", (int)n - 1, rep);
out:
    stage_put();
    pop_ctx(dev);
    pthread_mutex_unlock(&mu);
}

/* Bind multicast memory and map multicast objects again, then let the
 * app's launches through. hold ("resume hold"): keep them held until
 * "open". Across nodes, a process that launches before another node has
 * bound its memory to a multicast object they share loses its writes to
 * that node, and the kernels waiting for them spin: the caller opens once
 * every node has resumed. */
static void do_resume(char *reply, size_t n, int hold)
{
    CUresult r = CUDA_SUCCESS;
    int nb = 0, nm = 0;
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    if (refuse_doomed(reply, n)) return;
    int dev = push_any_ctx();
    for (int i = 0; r == CUDA_SUCCESS && i < n_mcbinds; i++) {
        struct mcbind *b = &mcbinds[i];
        if (!b->unbound) continue;
        CUmemGenericAllocationHandle mc = mcs[b->mc].cur_h, h = b->memh;
        if (b->memh && b->memh_released)
            r = CU(cuMemRetainAllocationHandle, &h, (void *)b->ucva);
        if (r == CUDA_SUCCESS)
            r = b->memh ? REAL(r_mc_bind_mem, "cuMulticastBindMem")(mc, b->mcoff, h, b->memoff, b->size, b->flags)
                        : REAL(r_mc_bind_addr, "cuMulticastBindAddr")(mc, b->mcoff, b->addr, b->size, b->flags);
        if (b->memh && b->memh_released && h) REAL(r_release, "cuMemRelease")(h);
        if (r != CUDA_SUCCESS)
            snprintf(reply, n, "err rebind multicast id %llu: %s", mcs[b->mc].key, errstr(r));
        else b->unbound = 0;
        nb++;
    }
    for (int i = 0; r == CUDA_SUCCESS && i < n_mcmaps; i++) {
        struct map *m = &mcmaps[i];
        if (!m->down) continue;
        r = REAL(r_map, "cuMemMap")(m->va, m->size, m->offset, mcs[m->imp].cur_h, 0);
        if (r == CUDA_SUCCESS && m->nacc) r = REAL(r_set_access, "cuMemSetAccess")(m->va, m->size, m->acc, m->nacc);
        if (r != CUDA_SUCCESS)
            snprintf(reply, n, "err map multicast %#llx+%zu: %s", (unsigned long long)m->va, m->size, errstr(r));
        else m->down = 0;
        nm++;
    }
    if (r == CUDA_SUCCESS) {
        verify_log("resume");
        snprintf(reply, n, "ok resumed (%d multicast bind(s), %d multicast mapping(s))%s", nb, nm,
                 hold ? "; launches held until open" : "");
        held = hold;
        ibv_unfence();  /* NCCL's verbs calls run again */
        if (!hold) gate_open();
    }
    pop_ctx(dev);
    pthread_mutex_unlock(&mu);
}

/* After "resume hold": let the app's launches through. */
static void do_open(char *reply, size_t n)
{
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    if (refuse_doomed(reply, n)) return;
    if (held) {
        held = 0;
        gate_open();
        snprintf(reply, n, "ok opened");
    } else snprintf(reply, n, "ok not held");
    pthread_mutex_unlock(&mu);
}

/* Reply to an export request: an fd, or (fab) the fabric handle as hex. */
static void send_export(int s, CUresult r, int fab, int fd, const CUmemFabricHandle *fh, const char *what)
{
    char rep[200];
    if (r != CUDA_SUCCESS) {
        snprintf(rep, sizeof(rep), "err export%s: %s", what, errstr(r));
        msg_send(s, rep, -1);
    } else if (fab) {
        strcpy(rep, "ok ");
        hex_encode(fh->data, sizeof(fh->data), rep + 3);
        msg_send(s, rep, -1);
    } else {
        msg_send(s, "ok", fd);
    }
    if (fd >= 0) close(fd);
}

/* Driver 610 will not export an allocation of 512 MiB or more that a
 * restored process created before its checkpoint (INVALID_VALUE), while
 * one created afterwards exports. FlashInfer's all-reduce workspace is
 * such an allocation. So the app's allocation mapped by lmaps[k] is
 * replaced (mu held): a new one with the same properties gets its
 * contents and takes its place, and the app's reference to the old one is
 * dropped. Only an allocation mapped once, from offset 0, is replaced. */
static CUresult replace_alloc(int k)
{
    struct lmap *l = &lmaps[k];
    CUmemGenericAllocationHandle old = l->h, nh;
    CUmemAllocationProp p;
    for (int j = 0; j < n_lmaps; j++)
        if (j != k && lmaps[j].h == old) return CUDA_ERROR_NOT_SUPPORTED;
    CUresult r = CU(cuMemGetAllocationPropertiesFromHandle, &p, old);
    if (r != CUDA_SUCCESS) return r;
    if (l->off || p.location.type != CU_MEM_LOCATION_TYPE_DEVICE) return CUDA_ERROR_NOT_SUPPORTED;
    CUmemAccessDesc a[MAX_DEV], own = { { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = p.location.id }, CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
    int na = 0, ndev = 0;
    CU(cuDeviceGetCount, &ndev);
    for (int d = 0; d < ndev && d < MAX_DEV; d++) {
        CUmemLocation loc = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = d };
        unsigned long long f = CU_MEM_ACCESS_FLAGS_PROT_NONE;
        if (CU(cuMemGetAccess, &f, &loc, l->va) == CUDA_SUCCESS && f != CU_MEM_ACCESS_FLAGS_PROT_NONE)
            a[na++] = (CUmemAccessDesc){ loc, (CUmemAccess_flags)f };
    }
    int dev = push_dev_ctx(p.location.id);
    CUdeviceptr tmp = 0;
    r = REAL(r_mem_create, "cuMemCreate")(&nh, l->size, &p, 0);
    if (r == CUDA_ERROR_NOT_PERMITTED && (p.requestedHandleTypes & CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)) {
        p.requestedHandleTypes &= ~CU_MEM_HANDLE_TYPE_FABRIC;  /* see "IMEX channel" */
        r = REAL(r_mem_create, "cuMemCreate")(&nh, l->size, &p, 0);
    }
    if (r != CUDA_SUCCESS) goto out;
    rtn_new(nh);
    if ((r = CU(cuMemAddressReserve, &tmp, l->size, 0, 0, 0)) == CUDA_SUCCESS &&
        (r = REAL(r_map, "cuMemMap")(tmp, l->size, 0, nh, 0)) == CUDA_SUCCESS) {
        if ((r = REAL(r_set_access, "cuMemSetAccess")(tmp, l->size, &own, 1)) == CUDA_SUCCESS &&
            (r = CU(cuMemcpyDtoD_v2, tmp, l->va, l->size)) == CUDA_SUCCESS)
            r = CU(cuCtxSynchronize);
        REAL(r_unmap, "cuMemUnmap")(tmp, l->size);
    }
    if (tmp) CU(cuMemAddressFree, tmp, l->size);
    if (r == CUDA_SUCCESS && (r = REAL(r_unmap, "cuMemUnmap")(l->va, l->size)) == CUDA_SUCCESS) {
        if ((r = REAL(r_map, "cuMemMap")(l->va, l->size, 0, nh, 0)) == CUDA_SUCCESS && na)
            r = REAL(r_set_access, "cuMemSetAccess")(l->va, l->size, a, na);
        if (r != CUDA_SUCCESS) {  /* put the old one back */
            REAL(r_unmap, "cuMemUnmap")(l->va, l->size);
            if (REAL(r_map, "cuMemMap")(l->va, l->size, 0, old, 0) != CUDA_SUCCESS ||
                (na && REAL(r_set_access, "cuMemSetAccess")(l->va, l->size, a, na) != CUDA_SUCCESS))
                logf_("replace %#llx: could not map the old allocation back", (unsigned long long)l->va);
        }
    }
    if (r != CUDA_SUCCESS) { REAL(r_release, "cuMemRelease")(nh); goto out; }
    REAL(r_release, "cuMemRelease")(old);
    l->h = nh;
    /* The app's retains of old are now of nh (its values stand for nh,
     * below), so "plan" sees what the app may still hold. */
    struct rtn *t = rtn_of(old);
    if (t) t->h = nh;
    for (int j = 0; j < n_mcbinds; j++)
        if (mcbinds[j].memh == old) mcbinds[j].memh = nh;
    /* The app's values for old now stand for nh; unless only retained
     * ones did, it also holds old itself. */
    int held = 0;
    for (int j = 0; j < n_swaps; j++)
        if (swaps[j].cur_h == old) { swaps[j].cur_h = nh; held |= !swaps[j].ret; }
    if (!held) PUSH(swaps, ((struct swap){ old, nh, 0, 1 }));  /* nh is new: not translated again */
out:
    pop_ctx(dev);
    return r;
}

/* Export our allocation or multicast object `id` afresh (mu held, a
 * context current): an fd, or (fab) a fabric handle. NOT_FOUND: freed. */
static CUresult export_id(unsigned long long id, int fab, int *fd, CUmemFabricHandle *fh)
{
    CUmemAllocationHandleType type = fab ? CU_MEM_HANDLE_TYPE_FABRIC : CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    void *out = fab ? (void *)fh : (void *)fd;
    for (int m = 0; m < n_mcs; m++) {
        if (!mcs[m].creator || mcs[m].key != id || mcs[m].dead) continue;  /* ids are ours */
        CUresult r = CUDA_SUCCESS;
        if (mcs[m].released) r = mc_recreate(&mcs[m]);  /* a peer rejoins before our own "remap" */
        return r == CUDA_SUCCESS ? REAL(r_export, "cuMemExportToShareableHandle")(out, mcs[m].cur_h, type, 0) : r;
    }
    int i = 0;
    while (i < n_xregs && xregs[i].id != id) i++;
    if (i == n_xregs) return CUDA_ERROR_NOT_FOUND;  /* freed: never export a handle we do not hold (the driver crashes) */
    for (int v = 0; v < n_vallocs; v++)  /* a peer re-imports before our own "remap" */
        if (xregs[i].va >= vallocs[v].va && xregs[i].va < vallocs[v].va + vallocs[v].size) {
            CUresult r = valloc_restore(&vallocs[v]);
            if (r != CUDA_SUCCESS) return r;
        }
    /* NCCL exports a retained handle and releases it: take our own. */
    CUmemGenericAllocationHandle h = xregs[i].h;
    int retained = !h;
    CUresult r = retained ? CU(cuMemRetainAllocationHandle, &h, (void *)xregs[i].va) : CUDA_SUCCESS;
    if (r == CUDA_SUCCESS)
        r = REAL(r_export, "cuMemExportToShareableHandle")(out, h, type, 0);
    if (retained && h) REAL(r_release, "cuMemRelease")(h);
    if (r == CUDA_ERROR_INVALID_VALUE && retained) {  /* see replace_alloc */
        int k = 0;
        while (k < n_lmaps && lmaps[k].va != xregs[i].va) k++;
        CUresult r2 = k < n_lmaps ? replace_alloc(k) : CUDA_ERROR_NOT_FOUND;
        logf_("export id %llu va %#llx: %s; replaced the allocation: %s", id, (unsigned long long)xregs[i].va,
              errstr(r), errstr(r2));
        if (r2 == CUDA_SUCCESS)
            r = REAL(r_export, "cuMemExportToShareableHandle")(out, lmaps[k].h, type, 0);
    }
    if (getenv("NVSNAP_GPUSHARE_DEBUG")) {
        CUmemAllocationProp p = {0};
        CUmemGenericAllocationHandle ph;
        if (CU(cuMemRetainAllocationHandle, &ph, (void *)xregs[i].va) == CUDA_SUCCESS) {
            CU(cuMemGetAllocationPropertiesFromHandle, &p, ph);
            REAL(r_release, "cuMemRelease")(ph);
        }
        logf_("export id %llu va %#llx (loc %d/%d handles %#x): %s", id, (unsigned long long)xregs[i].va,
              p.location.type, p.location.id, p.requestedHandleTypes, errstr(r));
    }
    return r;
}

/* A peer asks for a fresh export of our shared allocation `id`. */
static void do_export(unsigned long long id, int fab, int s)
{
    int fd = -1;
    CUmemFabricHandle fh;
    if (lock_ctl()) { msg_send(s, "err busy", -1); return; }
    int dev = push_any_ctx();
    CUresult r = export_id(id, fab, &fd, &fh);
    pop_ctx(dev);
    pthread_mutex_unlock(&mu);
    if (r == CUDA_ERROR_NOT_FOUND) msg_send(s, "err gone", -1);
    else send_export(s, r, fab, fd, &fh, "");
}

/* A peer that imported fd asks whether we exported it, and as what. */
static void do_whose(int fd, int s)
{
    char rep[64] = "err not ours";
    pid_t me = getpid();
    if (lock_ctl()) { msg_send(s, "err busy", -1); return; }
    for (int i = 0; i < n_exps; i++)
        if (exps[i].id && syscall(SYS_kcmp, me, me, KCMP_FILE, exps[i].fd, fd) == 0) {
            snprintf(rep, sizeof(rep), "ok %llu%s", exps[i].id, exps[i].mc ? " mc" : "");
            break;
        }
    pthread_mutex_unlock(&mu);
    msg_send(s, rep, -1);
}

/* ... or, for a fabric handle (hex), whether we exported it. */
static void do_whosefab(const char *hex, int s)
{
    char rep[64] = "err not ours";
    CUmemFabricHandle fh;
    if (hex_decode(hex, fh.data, sizeof(fh.data)) < 0) { msg_send(s, "err bad fabric handle", -1); return; }
    if (lock_ctl()) { msg_send(s, "err busy", -1); return; }
    for (int i = 0; i < n_fexps; i++)
        if (fexps[i].id && !memcmp(fexps[i].fh.data, fh.data, sizeof(fh.data))) {
            snprintf(rep, sizeof(rep), "ok %llu%s", fexps[i].id, fexps[i].mc ? " mc" : "");
            break;
        }
    pthread_mutex_unlock(&mu);
    msg_send(s, rep, -1);
}

/* A peer opens a lazy IPC handle of ours: export the legacy memory now. */
static __typeof__(&cuIpcGetMemHandle) r_ipc_get;
static void do_ipcget(unsigned long long base, int s)
{
    char rep[200];
    CUcontext c = NULL, old;
    CUipcMemHandle h;
    CUresult r = CU(cuPointerGetAttribute, &c, CU_POINTER_ATTRIBUTE_CONTEXT, (CUdeviceptr)base);
    if (r == CUDA_SUCCESS && (r = CU(cuCtxPushCurrent, c)) == CUDA_SUCCESS) {
        r = REAL(r_ipc_get, "cuIpcGetMemHandle")(&h, (CUdeviceptr)base);
        CU(cuCtxPopCurrent, &old);
    }
    if (r != CUDA_SUCCESS) {
        snprintf(rep, sizeof(rep), "err cuIpcGetMemHandle: %s", errstr(r));
    } else {
        memcpy(rep, "ok ", 3);
        hex_encode((const unsigned char *)h.reserved, sizeof(h.reserved), rep + 3);
    }
    msg_send(s, rep, -1);
}

/* A lease on "hold": the tool holds launches for up to its timeout plus a
 * minute while the nodes catch up, and if it dies then (killed, OOM), the
 * gates would stay closed until someone sends "resume". So "hold" takes a
 * pidfd of the process that sent it, and when that process exits the gates
 * open again. "resume hold lease" takes one with the held resume, before it
 * answers: a tool that will send "open" itself (--sync-open) is then never
 * without one while the launches are held, so that its death does not
 * leave the gates closed for good. "lease" takes one alone. A sender
 * already gone when its lease would be taken counts as exited. When no
 * lease can be taken (its pid or pidfd cannot be had), no hold is left
 * without one: the gates open (once the state lock is free), "hold" and
 * "lease" answer an error, and "resume hold lease" answers that it let
 * the launches through ("no lease"). "release" ends the lease (released memory must not be used
 * until "resume"), and so do "resume" and "open". Only the control thread
 * touches it. */
#ifndef SYS_pidfd_open
#define SYS_pidfd_open 434  /* the same on every architecture */
#endif
#ifndef GPUSHARE_PIDFD_OPEN  /* the host tests name their own */
#define GPUSHARE_PIDFD_OPEN(pid) ((int)syscall(SYS_pidfd_open, (pid), 0))
#endif
static int lease_fd = -1;
static pid_t lease_pid;
/* The holder exited while the state lock was busy: the gates are reopened
 * once the lock is free (ctl_main retries about every 3 s: a second's wait,
 * then up to 2 s for the lock). A new "hold", a "release" that got past its
 * checks, or a "resume" or "open" that succeeded takes over the gates and
 * clears it. */
static pid_t expiry_pid;

static void lease_end(void)
{
    if (lease_fd >= 0) close(lease_fd);
    lease_fd = -1;
    lease_pid = 0;
}

static int lease_recover(void);

/* Take the lease on the sender of s. 0 when it holds one (or was already
 * gone: its exit is handled as a lease's); else -1, with why, and the
 * gates are opened as if the sender had exited: no hold is left without a
 * lease. */
static int lease_take(int s, char *why, size_t n)
{
    struct ucred c = { .pid = -1 };
    socklen_t l = sizeof(c);
    int fd = -1, gone = 0;
    if (getsockopt(s, SOL_SOCKET, SO_PEERCRED, &c, &l) != 0) {
        snprintf(why, n, "SO_PEERCRED: %s", strerror(errno));
        c.pid = -1;
    } else if (lease_fd >= 0 && c.pid == lease_pid) {
        return 0;
    } else {
        lease_end();
        expiry_pid = 0;
        fd = GPUSHARE_PIDFD_OPEN(c.pid);
        gone = fd < 0 && errno == ESRCH;  /* the sender is already gone: as if it exited holding */
        if (fd < 0 && !gone) snprintf(why, n, "pidfd_open: %s", strerror(errno));
    }
    if (fd >= 0) {
        lease_fd = fd;
        lease_pid = c.pid;
        return 0;
    }
    if (!gone) logf_("hold: no lease on pid %d (%s): launches are not left held", c.pid, why);
    expiry_pid = c.pid;
    if (lease_recover() < 0)
        logf_("hold: no lease on pid %d, and the state lock is busy: launches stay held until it is free (retrying)",
              c.pid);
    return gone ? 0 : -1;
}

/* After a command that left the launches held for its sender: take the
 * sender's lease, or (none) say so in rep; resumed: the command resumed,
 * which stands, else it fails. */
static void lease_or_open(int s, char *rep, size_t n, int resumed)
{
    char why[128] = "";
    if (lease_take(s, why, sizeof(why)) == 0) return;
    if (resumed) {
        size_t k = strlen(rep);
        snprintf(rep + k, n - k, "; no lease (%s): launches let through", why);
    } else {
        snprintf(rep, n, "err no lease (%s): launches let through", why);
    }
}

/* Reopen the gates after the holder's exit, once the state lock is free.
 * Returns 0 when done, -1 while the lock stays busy (retried). */
static int lease_recover(void)
{
    pid_t pid = expiry_pid;
    if (!pid) return 0;
    if (lock_ctl()) return -1;
    if (ibv_doomed_here) {
        logf_("hold: pid %d, which held the launches, exited: launches stay held (a release was refused after the "
              "fence)", pid);
    } else if (__atomic_load_n(&lgate.closed, __ATOMIC_SEQ_CST)) {
        gate_open();
        logf_("hold: pid %d, which held the launches, exited: launches run again", pid);
    }
    expiry_pid = 0;
    pthread_mutex_unlock(&mu);
    return 0;
}

/* The process that held the launches exited. */
static void lease_expired(void)
{
    expiry_pid = lease_pid;
    lease_end();
    if (lease_recover() < 0)
        logf_("hold: pid %d exited, but the state lock is busy: launches stay held until it is free (retrying)",
              expiry_pid);
}

/* ── ModelExpress ─────────────────────────────────────────────────────── */

/* ModelExpress (a vLLM weight loader) serves the loaded weights to peers
 * over NIXL/UCX, and holds RDMA state CRIU cannot dump (uverbs device files,
 * memory registrations of the GPU memory "release" frees, queue pairs to
 * peers). Its lifecycle module drops that state (pause_serving) and, once
 * the weights are back, registers them again and republishes under a new
 * worker id (resume_serving), but nothing in vLLM calls them. "mx pause"
 * (before quiesce) and "mx resume" (after open) do, in this process's own
 * Python. Not while launches are held: a Python thread waiting in the gate
 * holds the GIL. Needs ModelExpress >= 0.7: earlier releases keep no load
 * context once loaded, so there is nothing to pause. The reply counts the
 * RDMA device files still open or mapped, and the pause fails on any:
 * CRIU cannot dump them. NCCL's, through libnvsnap_ibv, are left out:
 * "release", right after, closes them (rdma_files).
 *
 * "mx resume HOST": ModelExpress publishes MX_WORKER_HOST, else the
 * address its sockets route from, as the address peers pull from. After a
 * restore into another pod both are the captured pod's address, which the
 * restored process keeps; only the caller knows the new one. HOST becomes
 * MX_WORKER_HOST, which ModelExpress reads again on every publish. */
static const char mx_py[] =
    "def _nvsnap_mx(op, fd, host):\n"
    "    import gc, os, sys\n"
    "    try:\n"
    "        if host:\n"
    "            os.environ['MX_WORKER_HOST'] = host\n"
    "        L = sys.modules.get('modelexpress.engines.vllm.loader')\n"
    "        if L is None:\n"
    "            rep = 'ok no ModelExpress loader'\n"
    "        else:\n"
    "            if not hasattr(L, '_loader_registry'):\n"
    "                raise RuntimeError('needs ModelExpress >= 0.7 '\n"
    "                                   '(earlier releases drop the load context after loading)')\n"
    "            from modelexpress import lifecycle\n"
    "            n = bad = 0\n"
    "            for dev, ld in list(L._loader_registry.items()):\n"
    "                ctx = getattr(ld, '_ctx', None)\n"
    "                if ctx is None or not ctx.p2p_enabled:\n"
    "                    continue\n"
    "                if op == 'pause' and (ctx.nixl_manager or ctx.mx_client):\n"
    "                    lifecycle.pause_serving(ctx)\n"
    "                    L._nixl_managers.pop(dev, None)\n"
    "                    n += 1\n"
    "                elif op == 'resume' and ctx.nixl_manager is None:\n"
    "                    lifecycle.resume_serving(ctx, None)\n"
    "                    if ctx.nixl_manager is None:\n"
    "                        bad += 1\n"
    "                    else:\n"
    "                        L._nixl_managers[dev] = ctx.nixl_manager\n"
    "                        n += 1\n"
    "            gc.collect()\n"
    "            rep = ('err %d of %d not registered again (see the log)' % (bad, n + bad) if bad\n"
    "                   else 'ok %sd %d ModelExpress worker(s)' % (op, n))\n"
    "    except BaseException as e:\n"
    "        rep = 'err %s: %s' % (type(e).__name__, e)\n"
    "    os.write(fd, rep.encode()[:160])\n";

static unsigned ucx_ver[3];
static int ucx_loaded(void);

/* Run fn(op, fd, host EXTRA) from src in this process's Python ("mx",
 * "nixl"); EXTRA is more arguments, from this file only. */
static void do_py(char *reply, size_t n, const char *src, size_t srclen, const char *fn, const char *op,
                  const char *extra)
{
    int (*is_init)(void) = (int (*)(void))dlsym(RTLD_DEFAULT, "Py_IsInitialized");
    int (*ensure)(void) = (int (*)(void))dlsym(RTLD_DEFAULT, "PyGILState_Ensure");
    void (*release)(int) = (void (*)(int))dlsym(RTLD_DEFAULT, "PyGILState_Release");
    int (*run)(const char *) = (int (*)(const char *))dlsym(RTLD_DEFAULT, "PyRun_SimpleString");
    char out[320] = "err no result";
    const char *host = !strncmp(op, "resume ", 7) ? op + 7 : "";
    int p[2], fds, maps;
    /* HOST goes into Python source: an IP address or DNS name only (a
     * request is at most 255 bytes). */
    if (strcmp(op, "pause") && strcmp(op, "resume") &&
        (!*host || strlen(host) > 200 || host[strspn(host, "0123456789abcdefghijklmnopqrstuvwxyz"
                                                    "ABCDEFGHIJKLMNOPQRSTUVWXYZ.:-")])) {
        snprintf(reply, n, "err unknown command"); return;
    }
    if (!is_init || !ensure || !release || !run || !is_init()) {
        snprintf(out, sizeof(out), "ok no Python");
    } else if (__atomic_load_n(&lgate.closed, __ATOMIC_SEQ_CST)) {
        snprintf(reply, n, "err launches are held: %s pause goes before quiesce, %s resume after open", fn, fn);
        return;
    } else if (pipe2(p, O_CLOEXEC) != 0) {
        snprintf(reply, n, "err pipe: %s", strerror(errno));
        return;
    } else {
        size_t len = srclen + 400;
        char *code = malloc(len);
        if (!code) { close(p[0]); close(p[1]); snprintf(reply, n, "err out of memory"); return; }
        snprintf(code, len, "%s_nvsnap_%s('%s', %d, '%s'%s)\ndel _nvsnap_%s\n", src, fn,
                 *op == 'p' ? "pause" : "resume", p[1], host, extra, fn);
        int g = ensure();
        int r = run(code);
        release(g);
        free(code);
        close(p[1]);
        ssize_t k = read(p[0], out, sizeof(out) - 1);
        close(p[0]);
        if (k > 0) out[k] = 0;
        else if (r) snprintf(out, sizeof(out), "err Python raised (see stderr)");
    }
    int scanned = rdma_files(&fds, &maps, NULL, 1) == 0;
    /* RDMA left after a pause (UCX outside ModelExpress, say) fails the
     * dump: fail the pause instead. NCCL's is left to "release". A scan
     * that could not finish proves nothing: that fails it too. */
    if (*op == 'p' && !scanned && !strncmp(out, "ok ", 3))
        snprintf(reply, n, "err cannot read this process's open files (%s): RDMA device files were not looked "
                 "for (%s)", strerror(errno), out + 3);
    else if (*op == 'p' && (fds || maps) && !strncmp(out, "ok ", 3))
        snprintf(reply, n, "err %d RDMA device file(s) still open, %d mapped (%s): CRIU cannot dump them",
                 fds, maps, out + 3);
    else
        snprintf(reply, n, "%s; %d RDMA device file(s) open, %d mapped", out, fds, maps);
}

/* ── NIXL KV transfer (vLLM disaggregated prefill/decode) ────────────── */

/* vLLM's NixlConnector (pull mode) moves KV between prefill and decode
 * engines over NIXL/UCX, and over RDMA holds what CRIU cannot dump. vLLM
 * creates its NIXL agent once and has no call to drop it, so "nixl pause"
 * does it from outside, through vLLM's own functions: in the engine-core
 * process it stops taking new requests, waits (up to 60 s) until no KV
 * transfer is in flight, stops the handshake listener and shuts down the
 * connector on every TP worker (which frees the NIXL agent and its memory
 * registrations); in a TP worker process it waits until the engine has
 * done so. If that fails, or a worker still has RDMA device files open
 * afterwards (other than NCCL's through libnvsnap_ibv, which "release"
 * closes), the engine resumes. "nixl resume [HOST]"
 * creates the connectors again on the same KV memory under a new engine
 * id, so peers handshake with it afresh instead of using the queue pairs
 * and keys they cached, restarts the listener (on HOST, the pod's new IP,
 * when given) and takes requests again. Requests that reached a paused
 * decode engine are prefilled locally if the pause outlasted a third of
 * prefill's hold on their KV (kv_lease_duration): the prefill side may have
 * reused those blocks. Only the pull connector with KV in GPU memory is
 * handled. Not while launches are held, as for "mx". */
static const char nixl_py[] =
    "def _nvsnap_nixl(op, fd, host, ucx):\n"
    "    import os, queue, sys, threading, time, uuid\n"
    "\n"
    "    def conn():\n"
    "        st = sys.modules.get('vllm.distributed.kv_transfer.kv_transfer_state')\n"
    "        if st is None or not st.has_kv_transfer_group():\n"
    "            return None\n"
    "        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import connector as m\n"
    "        c = st.get_kv_transfer_group()\n"
    "        if not isinstance(c, m.NixlBaseConnector):\n"
    "            return None\n"
    "        if not isinstance(c, m.NixlPullConnector):\n"
    "            raise RuntimeError('%s is not handled, only NixlPullConnector' % type(c).__name__)\n"
    "        return c\n"
    "\n"
    "    def w_busy(_w):\n"
    "        from vllm.distributed.kv_transfer import get_kv_transfer_group\n"
    "        w = get_kv_transfer_group().connector_worker\n"
    "        return 0 if w is None else (len(w._recving_transfers) + len(w._reqs_to_send)\n"
    "                                    + len(w._handshake_futures))\n"
    "\n"
    "    def w_release(_w):\n"
    "        import gc\n"
    "        from vllm.distributed.kv_transfer import get_kv_transfer_group\n"
    "        c = get_kv_transfer_group()\n"
    "        w = c.connector_worker\n"
    "        if w is None:\n"
    "            return 0\n"
    "        if w.use_host_buffer:\n"
    "            raise RuntimeError('KV in a host buffer is not handled')\n"
    "        c._nvsnap_kv, c._nvsnap_cls = w.device_kv_caches, type(w)\n"
    "        try:\n"
    "            w._handshake_initiation_executor.shutdown(wait=True)\n"
    "            if hasattr(w, '_finish_shutdown'):\n"
    "                w._finish_shutdown()\n"
    "            else:\n"
    "                # vLLM before 0.31: one shutdown() releases the same handles\n"
    "                # (no host buffer: refused above; its executor is stopped).\n"
    "                w.shutdown()\n"
    "        finally:\n"
    "            # Dropped even after a failed shutdown, so every worker comes back\n"
    "            # under the same new engine id; \"released\" is set only once the\n"
    "            # agent is freed, which is what a waiting TP worker checks.\n"
    "            c.connector_worker = None\n"
    "            del w\n"
    "            gc.collect()\n"
    "            c._nvsnap_state = 'released'\n"
    "        return 1\n"
    "\n"
    "    def w_rdma(_w, skip=True):\n"
    "        # As rdma_files: NCCL's own, through libnvsnap_ibv, are left to\n"
    "        # \"release\", which closes them.\n"
    "        import ctypes\n"
    "        d, own, devs, n, m = '" GPUSHARE_RDMA_DIR "', set(), set(), 0, 0\n"
    "        def nccl_fds():\n"
    "            try:\n"
    "                f = ctypes.CDLL('libnvsnap_ibv.so', mode=os.RTLD_NOLOAD).nvsnap_ibv_fds\n"
    "                a = (ctypes.c_int * (2 * max(f(None, 0), 32)))()\n"
    "                k = f(a, len(a))\n"
    "                return list(a[:k]) if 0 <= k <= len(a) else []\n"
    "            except (OSError, AttributeError):\n"
    "                return []\n"
    "        first = nccl_fds() if skip else []\n"
    "        own = set(first)\n"
    "        for f in os.listdir('/proc/self/fd'):\n"
    "            try:\n"
    "                t = os.readlink('/proc/self/fd/' + f)\n"
    "            except OSError:\n"
    "                continue\n"
    "            if t.startswith(d) or t == '" GPUSHARE_RDMA_EVENT "':\n"
    "                if int(f) not in own:\n"
    "                    n += 1\n"
    "                elif t.startswith(d):\n"
    "                    devs.add(t)\n"
    "        with open('/proc/self/maps') as fm:\n"
    "            for l in fm:\n"
    "                i = l.find(' ' + d)\n"
    "                m += i >= 0 and l[i + 1:].rstrip('\\n') not in devs\n"
    "        # NCCL opened or closed a device meanwhile: count them all.\n"
    "        if own and nccl_fds() != first:\n"
    "            return w_rdma(_w, False)\n"
    "        return os.getpid(), n, m\n"
    "\n"
    "    def w_released(_w):\n"
    "        from vllm.distributed.kv_transfer import get_kv_transfer_group\n"
    "        return getattr(get_kv_transfer_group(), '_nvsnap_state', None) == 'released'\n"
    "\n"
    "    def w_resume(_w, engine_id):\n"
    "        from vllm.distributed.kv_transfer import get_kv_transfer_group\n"
    "        c = get_kv_transfer_group()\n"
    "        if c.connector_worker is not None:  # never released: release it, so all match\n"
    "            w_release(_w)\n"
    "        c.kv_transfer_config.engine_id = c.engine_id = engine_id\n"
    "        w = c._nvsnap_cls(c._vllm_config, engine_id, c.kv_cache_config)\n"
    "        w.register_kv_caches(c._nvsnap_kv)\n"
    "        c.connector_worker = w\n"
    "        del c._nvsnap_kv, c._nvsnap_cls\n"
    "        c._nvsnap_state = 'up'\n"
    "        return 1\n"
    "\n"
    "    def engine():\n"
    "        core = sys.modules.get('vllm.v1.engine.core')\n"
    "        f = sys._current_frames().get(threading.main_thread().ident)\n"
    "        while core is not None and f is not None:\n"
    "            if isinstance(f.f_locals.get('self'), core.EngineCoreProc):\n"
    "                return f.f_locals['self']\n"
    "            f = f.f_back\n"
    "        return None\n"
    "\n"
    "    # fn runs on the engine's main thread, at its next idle point. The\n"
    "    # deadline is for the engine to get there: a call it has started\n"
    "    # (claimed) runs to its end and is waited for, so nothing it does\n"
    "    # (a release RPC) runs after this reports failure, and a rollback\n"
    "    # queued next starts after it.\n"
    "    def on_main(e, fn, timeout):\n"
    "        from vllm.v1.engine import EngineCoreRequestType\n"
    "        deadline = time.monotonic() + timeout\n"
    "        while True:\n"
    "            box, lock, st = queue.Queue(), threading.Lock(), ['queued']\n"
    "\n"
    "            def cb(_e=None):\n"
    "                with lock:\n"
    "                    if st[0] != 'queued':\n"
    "                        return\n"
    "                    st[0] = 'claimed'\n"
    "                try:\n"
    "                    box.put(fn(e))\n"
    "                except BaseException as x:\n"
    "                    box.put((True, x))\n"
    "            e._idle_state_callbacks.append(cb)\n"
    "            e.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))\n"
    "            try:\n"
    "                done, res = box.get(timeout=max(0.1, deadline - time.monotonic()))\n"
    "            except queue.Empty:\n"
    "                with lock:\n"
    "                    claimed = st[0] == 'claimed'\n"
    "                    if not claimed:\n"
    "                        st[0] = 'cancelled'\n"
    "                if not claimed:\n"
    "                    raise TimeoutError('the engine did not go idle in %d s' % timeout)\n"
    "                done, res = box.get()\n"
    "            if isinstance(res, BaseException):\n"
    "                raise res\n"
    "            if done:\n"
    "                return res\n"
    "            if time.monotonic() > deadline:\n"
    "                raise TimeoutError('KV transfers still in flight after %d s: %r' % (timeout, res))\n"
    "            time.sleep(0.2)\n"
    "\n"
    "    def stop_listener(s):\n"
    "        t = s._nixl_handshake_listener_t\n"
    "        if t is not None:\n"
    "            s._stop_event.set()\n"
    "            t.join(5)\n"
    "            if t.is_alive():\n"
    "                raise RuntimeError('the NIXL handshake listener did not stop in 5 s')\n"
    "            s._stop_event = threading.Event()\n"
    "            s._nixl_handshake_listener_t = None\n"
    "\n"
    "    def e_resume(e):\n"
    "        from vllm.v1.engine import EngineCoreRequestType\n"
    "        from vllm.v1.request import RequestStatus\n"
    "        st = e.__dict__.get('_nvsnap_nixl')  # dropped only once resumed: a failure can be retried\n"
    "        if st is None:\n"
    "            return True, 'not paused'\n"
    "        kc = e.scheduler.get_kv_connector()\n"
    "        s = kc.connector_scheduler\n"
    "        new_id = None\n"
    "        if any(e.model_executor.collective_rpc(w_released)):\n"
    "            new_id = str(uuid.uuid4())\n"
    "            e.model_executor.collective_rpc(w_resume, args=(new_id,))\n"
    "            e.vllm_config.kv_transfer_config.engine_id = kc.engine_id = s.engine_id = new_id\n"
    "        if host:\n"
    "            s.side_channel_host = os.environ['VLLM_NIXL_SIDE_CHANNEL_HOST'] = host\n"
    "        if new_id or host or s._nixl_handshake_listener_t is None:\n"
    "            stop_listener(s)\n"
    "            meta = {}\n"
    "            for d in e.model_executor.get_kv_connector_handshake_metadata():\n"
    "                meta.update(d or {})\n"
    "            kc.set_xfer_handshake_metadata_pp_aware(meta)\n"
    "        # Wall-clock time: the monotonic clock does not carry across a restore.\n"
    "        n = 0\n"
    "        if time.time() - st['at'] > s._kv_lease_duration / 3:\n"
    "            for r in list(e.scheduler.requests.values()):\n"
    "                p = r.kv_transfer_params\n"
    "                if r.status == RequestStatus.WAITING and p and p.get('do_remote_prefill'):\n"
    "                    p['do_remote_prefill'] = False\n"
    "                    n += 1\n"
    "        e.scheduler.set_pause_state(st['prev'])\n"
    "        del e._nvsnap_nixl\n"
    "        e.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))\n"
    "        return True, ('resumed as engine %s, side channel %s:%s, %d request(s) prefilled here'\n"
    "                      % (new_id or kc.engine_id, s.side_channel_host, s.side_channel_port, n))\n"
    "\n"
    "    # Restored into another pod, only UCX 1.21 to 1.23 read their routes again (see\n"
    "    # ucs_netlink_route_exists in gpushare.c): refuse the pause for another.\n"
    "    def ucx_ok():\n"
    "        if op == 'pause' and ucx and not ucx.startswith(('1.21.', '1.22.', '1.23.')):\n"
    "            raise RuntimeError('UCX %s is not 1.21, 1.22 or 1.23: restored into another pod, it would keep the old '\n"
    "                               'pod\\'s routes, and NIXL would reach no peer' % ucx)\n"
    "        return ', UCX ' + ucx if op == 'pause' and ucx else ''\n"
    "\n"
    "    def run():\n"
    "        e = engine()\n"
    "        if e is None:\n"
    "            c = conn()\n"
    "            if c is None:\n"
    "                return 'ok no NIXL KV connector'\n"
    "            v = ucx_ok()\n"
    "            pause = op == 'pause'\n"
    "            deadline = time.monotonic() + 90\n"
    "            while (getattr(c, '_nvsnap_state', None) == 'released') != pause:\n"
    "                if time.monotonic() > deadline:\n"
    "                    raise TimeoutError('the engine did not %s this worker\\'s NIXL connector'\n"
    "                                       % ('release' if pause else 're-create'))\n"
    "                time.sleep(0.2)\n"
    "            return 'ok TP worker: NIXL connector %s%s' % ('released' if pause else 'up', v)\n"
    "        kc = e.scheduler.get_kv_connector()\n"
    "        m = sys.modules.get('vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector')\n"
    "        if kc is None or m is None or not isinstance(kc, m.NixlBaseConnector):\n"
    "            return 'ok no NIXL KV connector'\n"
    "        if not isinstance(kc, m.NixlPullConnector):\n"
    "            raise RuntimeError('%s is not handled, only NixlPullConnector' % type(kc).__name__)\n"
    "        v = ucx_ok()\n"
    "        if op == 'resume':\n"
    "            return 'ok ' + on_main(e, e_resume, 60)\n"
    "        st = e.__dict__.get('_nvsnap_nixl')\n"
    "        if st is not None and st.get('paused'):\n"
    "            return 'ok already paused'\n"
    "        if st is not None:  # a failed pause whose rollback failed too: resume reconciles it\n"
    "            raise RuntimeError('an earlier nixl pause did not finish and was not rolled back: '\n"
    "                               'nixl resume first')\n"
    "        from vllm.v1.core.sched.interface import PauseState\n"
    "        prev = e.scheduler.pause_state\n"
    "        e._nvsnap_nixl = {'prev': prev, 'at': time.time()}\n"
    "        if prev == PauseState.UNPAUSED:\n"
    "            e.scheduler.set_pause_state(PauseState.PAUSED_NEW)\n"
    "\n"
    "        def step(e):\n"
    "            busy = e.model_executor.collective_rpc(w_busy)\n"
    "            if any(busy):\n"
    "                return False, busy\n"
    "            stop_listener(e.scheduler.get_kv_connector().connector_scheduler)\n"
    "            e._nvsnap_nixl['released'] = True\n"
    "            n = sum(e.model_executor.collective_rpc(w_release))\n"
    "            # RDMA left in any worker (but NCCL's, see w_rdma) would fail\n"
    "            # the dump: fail here, so the engine resumes itself.\n"
    "            left = [r for r in e.model_executor.collective_rpc(w_rdma) if r[1] or r[2]]\n"
    "            if left:\n"
    "                raise RuntimeError('RDMA device files still open after the release (pid, open, '\n"
    "                                   'mapped): %s' % left)\n"
    "            e._nvsnap_nixl['paused'] = True  # every worker released and checked\n"
    "            return True, n\n"
    "        try:\n"
    "            n = on_main(e, step, 60)\n"
    "        except BaseException:\n"
    "            try:\n"
    "                on_main(e, e_resume, 30)\n"
    "            except BaseException:\n"
    "                st = e.__dict__.get('_nvsnap_nixl')\n"
    "                if st and not st.get('released'):  # nothing released: just unpause\n"
    "                    del e._nvsnap_nixl\n"
    "                    e.scheduler.set_pause_state(st['prev'])\n"
    "            raise\n"
    "        return 'ok engine paused, NIXL connector released on %d worker(s)%s' % (n, v)\n"
    "\n"
    "    try:\n"
    "        rep = run()\n"
    "    except BaseException as x:\n"
    "        rep = 'err %s: %s' % (type(x).__name__, x)\n"
    "    os.write(fd, rep.encode()[:300])\n";

/* A reply's longest form ("ok remapped ...", do_remap) fits: the tool
 * reads at most GPUSHARE_REPLY_MAX bytes of it (nvsnap-gpu-suspend.c). */
static void serve(int s)
{
    char buf[256], rep[GPUSHARE_REPLY_MAX];
    int fd = -1;
    if (msg_recv(s, buf, sizeof(buf), &fd) < 0) return;
    if (!strcmp(buf, "quiesce")) { do_quiesce(rep, sizeof(rep)); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "hold")) {
        do_hold(rep, sizeof(rep));
        if (!strcmp(rep, "ok held")) lease_or_open(s, rep, sizeof(rep), 0);
        msg_send(s, rep, -1);
    }
    else if (!strcmp(buf, "poll")) { do_poll(rep, sizeof(rep), 0); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "plan")) { do_plan(rep, sizeof(rep)); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "step")) { do_poll(rep, sizeof(rep), 1); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "release")) { do_release(rep, sizeof(rep), NULL); msg_send(s, rep, -1); }
    else if (!strncmp(buf, "release ", 8)) { do_release(rep, sizeof(rep), buf + 8); msg_send(s, rep, -1); }
    else if (!strncmp(buf, "numa ", 5)) { do_numa(rep, sizeof(rep), buf + 5); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "load")) { do_load(rep, sizeof(rep), NULL); msg_send(s, rep, -1); }
    else if (!strncmp(buf, "load ", 5)) { do_load(rep, sizeof(rep), buf + 5); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "remap")) { do_remap(rep, sizeof(rep), NULL); msg_send(s, rep, -1); }
    else if (!strncmp(buf, "remap ", 6)) { do_remap(rep, sizeof(rep), buf + 6); msg_send(s, rep, -1); }
    else if (!strncmp(buf, "fabmap ", 7)) { do_fabmap(rep, sizeof(rep), buf + 7); msg_send(s, rep, -1); }
    else if (!strncmp(buf, "touch ", 6)) { do_touch(rep, sizeof(rep), buf + 6); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "resume")) { do_resume(rep, sizeof(rep), 0); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "resume hold")) { do_resume(rep, sizeof(rep), 1); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "resume hold lease")) {
        /* The lease first: the sender's death after the reply still opens. */
        do_resume(rep, sizeof(rep), 1);
        if (!strncmp(rep, "ok", 2)) lease_or_open(s, rep, sizeof(rep), 1);
        msg_send(s, rep, -1);
    }
    else if (!strcmp(buf, "open")) { do_open(rep, sizeof(rep)); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "lease")) {
        snprintf(rep, sizeof(rep), "ok leased");
        lease_or_open(s, rep, sizeof(rep), 0);
        msg_send(s, rep, -1);
    }
    else if (!strcmp(buf, "ibv")) { snprintf(rep, sizeof(rep), "ok ibv %d", ibv_devices()); msg_send(s, rep, -1); }
    else if (!strncmp(buf, "mx ", 3)) { do_py(rep, sizeof(rep), mx_py, sizeof(mx_py), "mx", buf + 3, ""); msg_send(s, rep, -1); }
    else if (!strncmp(buf, "nixl ", 5)) {
        char ucx[32] = ", ''";
        if (ucx_loaded()) snprintf(ucx, sizeof(ucx), ", '%u.%u.%u'", ucx_ver[0], ucx_ver[1], ucx_ver[2]);
        do_py(rep, sizeof(rep), nixl_py, sizeof(nixl_py), "nixl", buf + 5, ucx);
        msg_send(s, rep, -1);
    }
    else if (!strncmp(buf, "export ", 7)) do_export(strtoull(buf + 7, NULL, 10), 0, s);
    else if (!strncmp(buf, "exportfab ", 10)) do_export(strtoull(buf + 10, NULL, 10), 1, s);
    else if (!strcmp(buf, "whose") && fd >= 0) do_whose(fd, s);
    else if (!strncmp(buf, "whosefab ", 9)) do_whosefab(buf + 9, s);
    else if (!strncmp(buf, "ipcget ", 7)) do_ipcget(strtoull(buf + 7, NULL, 10), s);
    else { snprintf(rep, sizeof(rep), "err unknown command"); msg_send(s, rep, -1); }
    /* "release" ends the lease unless it refused before changing anything
     * (busy state lock, not quiesced, a GIN or RMA context): reopening the gates over memory that
     * may be partly released could corrupt it. "resume" ends it once it
     * reopened the gates, or ("resume hold") left them for "open"; "open"
     * only once it opened them ("ok not held" opened nothing). If one fails
     * (a busy state lock), the holder's exit still reopens them. "hold",
     * "lease" and "resume hold lease" took their lease above, before
     * answering. */
    if (((!strcmp(buf, "release") || !strncmp(buf, "release ", 8)) && strcmp(rep, "err busy (state lock)") &&
         strcmp(rep, "err not quiesced") && !release_untouched) ||
             (!strncmp(buf, "resume", 6) && strcmp(buf, "resume hold lease") && !strncmp(rep, "ok", 2)) ||
             (!strcmp(buf, "open") && !strcmp(rep, "ok opened"))) {
        lease_end();
        expiry_pid = 0;
    }
    if (fd >= 0) close(fd);
    if (strncmp(buf, "export", 6) && strncmp(buf, "whose", 5) && strncmp(buf, "ipcget", 6) &&
        strcmp(buf, "poll") && strcmp(buf, "step"))
        logf_("%s: %s", buf, rep);
}

/* Our threads block every signal but synchronous faults, which would
 * otherwise kill the process without a trace. */
static __thread int wc_thread;
static struct sigaction old_sa[NSIG];
static const int fault_sigs[] = { SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT };

static void on_fault(int sig, siginfo_t *si, void *uc)
{
    if (wc_thread) {
        char b[160];
        int n = snprintf(b, sizeof(b), "[nvsnap-gpushare %d] signal %d in a gpushare thread, addr %p\n",
                         getpid(), sig, si->si_addr);
        ssize_t __attribute__((unused)) w = write(2, b, n);
        void *bt[48];
        backtrace_symbols_fd(bt, backtrace(bt, 48), 2);
    }
    /* Re-run the fault under the previous handler (e.g. Python faulthandler). */
    sigaction(sig, &old_sa[sig], NULL);
    (void)uc;
}

static void wc_thread_init(void)
{
    sigset_t m;
    sigfillset(&m);
    for (size_t i = 0; i < sizeof(fault_sigs) / sizeof(fault_sigs[0]); i++) sigdelset(&m, fault_sigs[i]);
    pthread_sigmask(SIG_SETMASK, &m, NULL);
    prctl(PR_SET_NAME, GPUSHARE_THREAD);
    wc_thread = 1;
}

static void install_fault_handler(void)
{
    void *bt[1];
    backtrace(bt, 1);  /* load libgcc now, not in the handler */
    struct sigaction sa = { .sa_sigaction = on_fault, .sa_flags = SA_SIGINFO | SA_NODEFER };
    sigemptyset(&sa.sa_mask);
    for (size_t i = 0; i < sizeof(fault_sigs) / sizeof(fault_sigs[0]); i++)
        sigaction(fault_sigs[i], &sa, &old_sa[fault_sigs[i]]);
}

static int listen_fd = -1;
static pid_t ctl_pid;  /* pid the control thread was started for */

static void *ctl_main(void *arg)
{
    wc_thread_init();
    ctl_thread = 1;
    for (;;) {
        struct pollfd p[2] = { { listen_fd, POLLIN, 0 }, { lease_fd, POLLIN, 0 } };
        int r = poll(p, 2, expiry_pid ? 1000 : -1);
        if (r < 0) { if (errno == EINTR) continue; break; }
        if (p[1].revents) lease_expired();
        else if (expiry_pid && lease_recover() == 0) logf_("hold: the state lock is free again: launches run");
        if (!p[0].revents) continue;
        int s = accept4(listen_fd, NULL, NULL, SOCK_CLOEXEC);
        if (s < 0) { if (errno == EINTR || errno == ECONNABORTED) continue; break; }
        if (peer_ok(s, 0)) serve(s);
        close(s);
    }
    return arg;
}

static void start_ctl(void)
{
    static pthread_mutex_t smu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&smu);
    if (ctl_pid != getpid()) {
        struct sockaddr_un a;
        socklen_t len = sock_addr(getpid(), &a);
        if (listen_fd >= 0) close(listen_fd);  /* inherited across fork */
        listen_fd = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
        pthread_t t;
        if (listen_fd >= 0 && bind(listen_fd, (struct sockaddr *)&a, len) == 0 &&
            listen(listen_fd, 16) == 0 && pthread_create(&t, NULL, ctl_main, NULL) == 0) {
            pthread_detach(t);
            if (!ctl_pid) install_fault_handler();
            ctl_pid = getpid();
        } else {
            logf_("control socket: %s", strerror(errno));
        }
    }
    pthread_mutex_unlock(&smu);
}

/* Ask every process with a control socket whether it exported fd, or
 * (req "whosefab <hex>") a fabric handle. Only processes on this node are
 * asked: memory shared across nodes (multi-node NVLink) is not tracked, so
 * its checkpoint is refused. */
static int find_exporter(const char *req, int fd, unsigned long long *key, int *mc)
{
    char line[512], rep[64], name[64];
    int me = getpid(), found = 0;
    FILE *fp = fopen("/proc/net/unix", "r");
    if (!fp) return 0;
    while (!found && fgets(line, sizeof(line), fp)) {
        char *p = strstr(line, "@nvsnap-gpushare.");
        int pid;
        unsigned long flags = 0;
        /* Only the listening socket (__SO_ACCEPTCON): a connection to it
         * shows its name too, and a peer that does not accept must cost one
         * timeout, not one per queued connection. */
        if (!p || sscanf(line, "%*s %*x %*x %lx", &flags) != 1 || !(flags & 0x10000)) continue;
        if (sscanf(p + 1, GPUSHARE_SOCK_FMT, &pid) != 1 || pid == me) continue;
        snprintf(name, sizeof(name), GPUSHARE_SOCK_FMT, pid);
        if (strncmp(p + 1, name, strlen(name)) || (p[1 + strlen(name)] != '\n' && p[1 + strlen(name)] != 0))
            continue;
        if (request(pid, req, fd, rep, sizeof(rep), NULL) == 0 && !strncmp(rep, "ok ", 3)) {
            char *end;
            *key = strtoull(rep + 3, &end, 10);
            *mc = !strcmp(end, " mc");
            found = pid;
        }
    }
    fclose(fp);
    return found;
}

/* ── UCX route checks after a restore into another pod ───────────────── */

/* UCX checks that a RoCE device can reach a peer against the routing
 * table, which it reads once per process (ucs_netlink_init_routing_table_cache
 * in UCX 1.22) and never again. A process restored into another pod keeps
 * the old pod's table, in which the new pod's interfaces have no routes, so
 * UCX finds no device that reaches anything (NIXL: NIXL_ERR_BACKEND). UCX's
 * RoCE and TCP transports call the functions below in libucs through the
 * dynamic linker, so they are defined here: while the process is in the
 * network namespace it was in at the first call (when UCX read its table),
 * they call UCX's; in another one, they read the routes again on each call
 * and match them as UCX does: every table (policy rules, as in pods whose
 * RoCE interfaces have their own tables, are ignored), longest prefix on the
 * interface. Only for UCX 1.21, 1.22 and 1.23, whose signatures these are;
 * other versions keep UCX's table. 1.23 replaced ucs_netlink_is_best_route
 * with ucs_netlink_route_matches (a relaxed mode that accepts any route
 * but a default one) and added ucs_netlink_foreach_route; the others are
 * unchanged. */

struct ucx_find { const char *stem; char path[512]; };

static int ucx_find_cb(struct dl_phdr_info *info, size_t size, void *arg)
{
    struct ucx_find *f = arg;
    const char *b = strrchr(info->dlpi_name, '/');
    size_t n = strlen(f->stem);
    (void)size;
    b = b ? b + 1 : info->dlpi_name;
    if (strncmp(b, f->stem, n) || (b[n] != '-' && b[n] != '.')) return 0;
    snprintf(f->path, sizeof(f->path), "%s", info->dlpi_name);
    return 1;
}

/* NAME in the loaded UCX library STEM ("libucs", "libucp"; NIXL bundles
 * them as libucs-<hash>.so and loads them RTLD_LOCAL). */
static void *ucx_sym(const char *stem, const char *name)
{
    struct ucx_find f = { stem, "" };
    void *h, *p;
    if (!dl_iterate_phdr(ucx_find_cb, &f) || !(h = dlopen(f.path, RTLD_LAZY | RTLD_NOLOAD))) return NULL;
    p = real_dlsym()(h, name);
    dlclose(h);
    return p;
}

/* 1 with the version of the UCX loaded in this process in ucx_ver; 0 if
 * none is (yet). */
static int ucx_loaded(void)
{
    static int found;
    if (!__atomic_load_n(&found, __ATOMIC_ACQUIRE)) {
        unsigned v[3];
        void (*get)(unsigned *, unsigned *, unsigned *) =
            (void (*)(unsigned *, unsigned *, unsigned *))ucx_sym("libucp", "ucp_get_version");
        if (!get) return 0;
        get(&v[0], &v[1], &v[2]);
        memcpy(ucx_ver, v, sizeof(v));
        __atomic_store_n(&found, 1, __ATOMIC_RELEASE);
    }
    return 1;
}

/* UCX 1.21 to 1.23: ucs_netlink_route_exists is the same in all three
 * (1.22 adds ucs_netlink_get_local_route_ndev_index, which 1.21's
 * transports never call; 1.23 replaces ucs_netlink_is_best_route, see
 * above). */
static int ucx_routes_known(void)
{
    return ucx_loaded() && ucx_ver[0] == 1 && ucx_ver[1] >= 21 && ucx_ver[1] <= 23;
}

static unsigned long first_netns;

/* 1 when the kernel answers: the process was restored, or left the network
 * namespace UCX read its routes in. */
static int kernel_routes(void)
{
    static int said;
    unsigned long want = 0;
    struct stat st;
    int restored = __atomic_load_n(&routes_restored, __ATOMIC_SEQ_CST);
    if (!restored) {
        if (stat("/proc/self/ns/net", &st)) return 0;
        if (__atomic_compare_exchange_n(&first_netns, &want, (unsigned long)st.st_ino, 0, __ATOMIC_SEQ_CST,
                                        __ATOMIC_SEQ_CST) || want == st.st_ino)
            return 0;
    }
    int k = ucx_routes_known();
    const char *why = restored ? "restored" : "network namespace changed";
    if (!__atomic_exchange_n(&said, 1, __ATOMIC_SEQ_CST)) {
        if (k) logf_("%s since UCX read its routes: UCX route checks read the routes again", why);
        else logf_("%s since UCX read its routes, but UCX %u.%u.%u is not 1.21, 1.22 or 1.23: "
                   "UCX keeps the old routes, and RoCE peers may look unreachable", why, ucx_ver[0], ucx_ver[1],
                   ucx_ver[2]);
    }
    return k;
}

struct rt { int oif, type, len, family; unsigned char dst[16]; };

/* The routes of address family FAM in every table, as UCX reads them
 * (RTM_GETROUTE dump; a route without an interface or a destination it
 * needs is left out): each to EACH as it arrives, however many there are.
 * Their count, -1, or RT_DUMP_INTR when the kernel marked the dump
 * interrupted (NLM_F_DUMP_INTR: the tables changed during it, and a route
 * may be missing): what went to EACH is then incomplete. */
#define RT_DUMP_INTR (-2)
static int rt_dump(int fam, void (*each)(const struct rt *, void *), void *arg)
{
    struct { struct nlmsghdr h; struct rtmsg r; } req = {
        { NLMSG_LENGTH(sizeof(struct rtmsg)), RTM_GETROUTE, NLM_F_REQUEST | NLM_F_DUMP, 1, 0 },
        { .rtm_family = (unsigned char)fam } };
    /* On the heap: UCX looks routes up on its threads, whose stack may be
     * only a few KiB. No room: no routes read (-1), as a failed socket. */
    enum { RT_BUF = 16384 };
    char *buf = malloc(RT_BUF);
    struct timeval tv = { 1, 0 };
    if (!buf) return -1;
    int fd = socket(AF_NETLINK, SOCK_RAW | SOCK_CLOEXEC, NETLINK_ROUTE), k = 0, done = 0, intr = 0;
    if (fd < 0) { free(buf); return -1; }
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    if (send(fd, &req, req.h.nlmsg_len, 0) != (ssize_t)req.h.nlmsg_len) done = 1, k = -1;
    while (!done) {
        ssize_t got = recv(fd, buf, RT_BUF, 0);
        int left = (int)got;
        if (got <= 0) { k = -1; break; }
        for (struct nlmsghdr *h = (struct nlmsghdr *)buf; NLMSG_OK(h, left); h = NLMSG_NEXT(h, left)) {
            if (h->nlmsg_flags & NLM_F_DUMP_INTR) intr = 1;
            if (h->nlmsg_type == NLMSG_DONE || h->nlmsg_type == NLMSG_ERROR) {
                if (h->nlmsg_type == NLMSG_ERROR) k = -1;
                done = 1;
                break;
            }
            if (h->nlmsg_type != RTM_NEWROUTE) continue;
            struct rtmsg *m = NLMSG_DATA(h);
            struct rt e = { -1, m->rtm_type, m->rtm_dst_len, m->rtm_family, { 0 } };
            int alen = RTM_PAYLOAD(h), dst = 0;
            for (struct rtattr *x = RTM_RTA(m); RTA_OK(x, alen); x = RTA_NEXT(x, alen)) {
                if (x->rta_type == RTA_OIF && RTA_PAYLOAD(x) >= sizeof(int)) memcpy(&e.oif, RTA_DATA(x), sizeof(int));
                else if (x->rta_type == RTA_DST && RTA_PAYLOAD(x) <= sizeof(e.dst)) {
                    memcpy(e.dst, RTA_DATA(x), RTA_PAYLOAD(x));
                    dst = 1;
                }
            }
            if (e.oif != -1 && (!e.len || dst)) each(&e, arg), k++;
        }
    }
    close(fd);
    free(buf);
    return k >= 0 && intr ? RT_DUMP_INTR : k;
}

struct rt_match { const unsigned char *a; int bits, oif, type, best, dev, all; };

/* Of the routes of type TYPE (any when 0) that hold the address: the
 * longest prefix out of interface OIF (any when < 0) in BEST, its
 * interface in DEV, and the longest out of any interface in ALL. */
static void rt_match(const struct rt *e, void *arg)
{
    struct rt_match *q = arg;
    int full = e->len / 8, rem = e->len % 8;
    if ((q->type && e->type != q->type) || e->len > q->bits || (e->len <= q->best && e->len <= q->all)) return;
    if (memcmp(q->a, e->dst, full) || (rem && ((q->a[full] ^ e->dst[full]) & (0xff << (8 - rem)) & 0xff))) return;
    if (e->len > q->all) q->all = e->len;
    if ((q->oif < 0 || e->oif == q->oif) && e->len > q->best) {
        q->best = e->len;
        q->dev = e->oif;
    }
}

/* The longest prefix among the routes that hold SA, out of interface OIF
 * (any when < 0) and of type TYPE (any when 0); its interface in *DEV, and
 * in *ALL (when not NULL) the longest out of any interface, from the same
 * dump (two dumps could each see different tables). -1 if none, or if
 * every dump was interrupted (read up to 3 times: a partial one could miss
 * the longer prefix and name the wrong interface). */
static int rt_len(const struct sockaddr *sa, int oif, int type, int *dev, int *all)
{
    struct rt_match q = {
        sa->sa_family == AF_INET ? (const unsigned char *)&((const struct sockaddr_in *)sa)->sin_addr
        : sa->sa_family == AF_INET6 ? (const unsigned char *)&((const struct sockaddr_in6 *)sa)->sin6_addr
        : NULL,
        sa->sa_family == AF_INET ? 32 : 128, oif, type, -1, -1, -1 };
    if (all) *all = -1;
    if (!q.a) return -1;
    int k = RT_DUMP_INTR;
    for (int i = 0; i < 3 && k == RT_DUMP_INTR; i++) {
        q.best = q.dev = q.all = -1;
        k = rt_dump(sa->sa_family, rt_match, &q);
    }
    if (k < 0) return -1;
    if (q.best >= 0) *dev = q.dev;
    if (all) *all = q.all;
    return q.best;
}

int ucs_netlink_route_exists(int if_index, const struct sockaddr *sa_remote, int *netmask_len_p)
{
    static int (*real)(int, const struct sockaddr *, int *);
    int len, dev;
    if (!kernel_routes()) {
        if (!real) real = (int (*)(int, const struct sockaddr *, int *))ucx_sym("libucs", __func__);
        return real ? real(if_index, sa_remote, netmask_len_p) : 0;
    }
    len = rt_len(sa_remote, if_index, 0, &dev, NULL);
    if (netmask_len_p) *netmask_len_p = len;
    return len > -1;
}

int ucs_netlink_is_best_route(int if_index, const struct sockaddr *sa_remote)
{
    static int (*real)(int, const struct sockaddr *);
    int len, dev;
    if (!kernel_routes()) {
        if (!real) real = (int (*)(int, const struct sockaddr *))ucx_sym("libucs", __func__);
        return real ? real(if_index, sa_remote) : 0;
    }
    int all;
    len = rt_len(sa_remote, if_index, 0, &dev, &all);
    return len > -1 && all == len;
}

/* UCX 1.23: ROUTE_CHECK 1 (UCS_NETLINK_ROUTE_CHECK_RELAXED) accepts any
 * route to SA_REMOTE out of IF_INDEX but a default one; otherwise, and for
 * a default route, only the longest prefix among every interface's. */
int ucs_netlink_route_matches(int if_index, const struct sockaddr *sa_remote, int route_check)
{
    static int (*real)(int, const struct sockaddr *, int);
    int len, dev;
    if (!kernel_routes()) {
        if (!real) real = (int (*)(int, const struct sockaddr *, int))ucx_sym("libucs", __func__);
        return real ? real(if_index, sa_remote, route_check) : 0;
    }
    int all;
    len = rt_len(sa_remote, if_index, 0, &dev, &all);
    if (len < 0) return 0;
    if (route_check == 1 && len > 0) return 1;
    return all == len;
}

struct rt_list { int oif, n, cap; struct rt *v; };

static void rt_keep(const struct rt *e, void *arg)
{
    struct rt_list *l = arg;
    if (e->oif != l->oif || l->n < 0) return;
    if (l->n == l->cap) {
        struct rt *v = realloc(l->v, (size_t)(l->cap ? l->cap * 2 : 16) * sizeof(*v));
        if (!v) { l->n = -1; return; }
        l->v = v, l->cap = l->cap ? l->cap * 2 : 16;
    }
    l->v[l->n++] = *e;
}

/* UCX 1.23: CB for each route out of IF_INDEX, IPv4 then IPv6, from every
 * table: with its destination (the family's zero address for a default
 * route), prefix length and type. Read in full first (up to 3 times, as
 * rt_len): an interrupted or failed dump calls CB for no route. */
void ucs_netlink_foreach_route(int if_index, void (*cb)(const struct sockaddr *, unsigned, uint8_t, void *),
                               void *arg)
{
    static void (*real)(int, void (*)(const struct sockaddr *, unsigned, uint8_t, void *), void *);
    if (!kernel_routes()) {
        if (!real)
            real = (void (*)(int, void (*)(const struct sockaddr *, unsigned, uint8_t, void *), void *))ucx_sym(
                "libucs", __func__);
        if (real) real(if_index, cb, arg);
        return;
    }
    struct rt_list l = { if_index, 0, 0, NULL };
    static const int fams[] = { AF_INET, AF_INET6 };
    for (int f = 0; f < 2 && l.n >= 0; f++) {
        int start = l.n, k = RT_DUMP_INTR;
        for (int i = 0; i < 3 && k == RT_DUMP_INTR; i++) {
            l.n = start;
            k = rt_dump(fams[f], rt_keep, &l);
        }
        if (k < 0) l.n = -1;
    }
    for (int i = 0; i < l.n; i++) {
        struct sockaddr_storage ss;
        memset(&ss, 0, sizeof(ss));
        ss.ss_family = (sa_family_t)l.v[i].family;
        if (l.v[i].family == AF_INET) memcpy(&((struct sockaddr_in *)&ss)->sin_addr, l.v[i].dst, 4);
        else memcpy(&((struct sockaddr_in6 *)&ss)->sin6_addr, l.v[i].dst, 16);
        cb((const struct sockaddr *)&ss, (unsigned)l.v[i].len, (uint8_t)l.v[i].type, arg);
    }
    free(l.v);
}

int ucs_netlink_get_local_route_ndev_index(const struct sockaddr *sa_remote)
{
    static int (*real)(const struct sockaddr *);
    int dev = -1;
    if (!kernel_routes()) {
        if (!real) real = (int (*)(const struct sockaddr *))ucx_sym("libucs", __func__);
        return real ? real(sa_remote) : -1;
    }
    return rt_len(sa_remote, -1, RTN_LOCAL, &dev, NULL) > -1 ? dev : -1;
}

/* ── Wrappers ─────────────────────────────────────────────────────────── */

static CUresult mem_export(void *sh, CUmemGenericAllocationHandle h, CUmemAllocationHandleType type,
                           unsigned long long flags)
{
    pthread_mutex_lock(&mu);
    int mc = find_mc(h);
    h = real_h(h);
    pthread_mutex_unlock(&mu);
    CUresult r = REAL(r_export, "cuMemExportToShareableHandle")(sh, h, type, flags);
    if (r == CUDA_SUCCESS && type == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        start_ctl();
        int fd = fcntl(*(int *)sh, F_DUPFD_CLOEXEC, 0);
        CUdeviceptr va = 0;
        pthread_mutex_lock(&mu);
        if (mc >= 0) {
            /* Ids are per creator: a re-export by an importer stays
             * unregistered, so its importers' checkpoint is refused. */
            if (fd >= 0 && mcs[mc].creator) PUSH(exps, ((struct exp){ fd, mcs[mc].key, 1, 0 }));
            else if (fd >= 0) close(fd);
            pthread_mutex_unlock(&mu);
            return r;
        }
        for (int i = 0; !va && i < n_lmaps; i++) if (lmaps[i].h == h) va = lmaps[i].va;
        for (int i = 0; !va && i < n_rets; i++) if (rets[i].h == h) va = rets[i].va;
        /* Not mapped yet: registered when it is (w_map). Until then importers
         * find no exporter, and checkpoint is refused. */
        if (fd >= 0) PUSH(exps, ((struct exp){ fd, va ? xreg_id(va, 0) : 0, 0, va ? 0 : h }));
        pthread_mutex_unlock(&mu);
    } else if (r == CUDA_SUCCESS && type == CU_MEM_HANDLE_TYPE_FABRIC) {
        start_ctl();
        struct fexp e = { .fh = *(CUmemFabricHandle *)sh };
        if (getenv("NVSNAP_GPUSHARE_DEBUG")) {
            char hx[129];
            hex_encode(e.fh.data, sizeof(e.fh.data), hx);
            logf_("fabric export h=%llu mc=%d %.32s", (unsigned long long)h, mc, hx);
        }
        pthread_mutex_lock(&mu);
        if (mc >= 0) {
            e.id = mcs[mc].key;
            e.mc = 1;
            if (mcs[mc].creator) PUSH(fexps, e);  /* ids are per creator, as above */
        } else {
            CUdeviceptr va = 0;
            for (int i = 0; !va && i < n_lmaps; i++) if (lmaps[i].h == h) va = lmaps[i].va;
            for (int i = 0; !va && i < n_rets; i++) if (rets[i].h == h) va = rets[i].va;
            if (va) e.id = xreg_id(va, 0);
            else e.h = h;  /* registered when mapped, as above */
            PUSH(fexps, e);
        }
        pthread_mutex_unlock(&mu);
    }
    return r;
}

/* In the memory gate, as w_map: an export registers the allocation as
 * shared, which can make it eligible after "plan" counted it as not. The
 * control thread's own exports pass (gate_enter). */
static CUresult w_export(void *sh, CUmemGenericAllocationHandle h, CUmemAllocationHandleType type,
                         unsigned long long flags)
{
    gate_enter(&mgate);
    CUresult r = mem_export(sh, h, type, flags);
    gate_exit(&mgate);
    return r;
}

/* Did this process export os (an fd, or a fabric handle)? Returns our pid. */
static int self_export(void *os, int fab, unsigned long long *key, int *mc)
{
    pid_t me = getpid();
    int found = 0;
    pthread_mutex_lock(&mu);
    for (int i = 0; fab && !found && i < n_fexps; i++)
        if (fexps[i].id && !memcmp(fexps[i].fh.data, ((CUmemFabricHandle *)os)->data, sizeof(fexps[i].fh.data))) {
            *key = fexps[i].id; *mc = fexps[i].mc; found = me;
        }
    for (int i = 0; !fab && !found && i < n_exps; i++)
        if (exps[i].id && syscall(SYS_kcmp, me, me, KCMP_FILE, exps[i].fd, (int)(uintptr_t)os) == 0) {
            *key = exps[i].id; *mc = exps[i].mc; found = me;
        }
    pthread_mutex_unlock(&mu);
    return found;
}

static CUresult w_import(CUmemGenericAllocationHandle *h, void *os, CUmemAllocationHandleType type)
{
    CUresult r = REAL(r_import, "cuMemImportFromShareableHandle")(h, os, type);
    int fab = type == CU_MEM_HANDLE_TYPE_FABRIC;
    if (r != CUDA_SUCCESS || (type != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR && !fab)) return r;
    start_ctl();
    unsigned long long key = 0;
    int mc = 0, peer = self_export(os, fab, &key, &mc);
    if (peer) {
        /* our own export (NCCL probes IMEX this way) */
    } else if (fab) {
        char req[16 + 2 * sizeof(((CUmemFabricHandle *)0)->data)] = "whosefab ";
        hex_encode(((CUmemFabricHandle *)os)->data, sizeof(((CUmemFabricHandle *)os)->data), req + 9);
        peer = find_exporter(req, -1, &key, &mc);
        if (getenv("NVSNAP_GPUSHARE_DEBUG")) logf_("fabric import h=%llu peer=%d %.32s", (unsigned long long)*h, peer, req + 9);
    } else {
        peer = find_exporter("whose", (int)(uintptr_t)os, &key, &mc);
    }
    /* Not found: looked up again at "quiesce" (see struct imp). */
    struct imp im = { .app_h = *h, .cur_h = *h, .peer = peer, .key = key, .fab = fab };
    if (!peer && fab) im.fh = *(CUmemFabricHandle *)os;
    if (!peer && !fab) im.ufd = fcntl((int)(uintptr_t)os, F_DUPFD_CLOEXEC, 3);
    if (im.ufd < 0) im.ufd = 0;
    pthread_mutex_lock(&mu);
    im.app_h = *h = app_value(*h);
    if (mc) PUSH(mcs, ((struct mcobj){ .app_h = *h, .cur_h = im.cur_h, .peer = peer, .key = key, .fab = fab }));
    else PUSH(imps, im);
    pthread_mutex_unlock(&mu);
    return r;
}

/* The app's cuMemMap, cuMemUnmap and cuMemRetainAllocationHandle wait in
 * the memory gate, as its allocations do (see w_alloc): each can change
 * which of its allocations "release" may save and free (xd_eligible). A
 * second mapping of a handle, an unmap that keeps the handle, or a retained
 * handle would leave memory "plan" counted as freed in place, after the
 * nodes voted on that plan. The gate is entered before mu, never with it
 * held; the shim's own calls use REAL and never wait here. */
static CUresult w_map(CUdeviceptr va, size_t size, size_t off, CUmemGenericAllocationHandle h,
                      unsigned long long flags)
{
    gate_enter(&mgate);
    __typeof__(r_map) map = REAL(r_map, "cuMemMap");  /* before mu, as mem_release */
    pthread_mutex_lock(&mu);
    int i = find_imp(h), m = i < 0 ? find_mc(h) : -1;
    if (i >= 0) h = imps[i].cur_h;
    if (m >= 0) h = mcs[m].cur_h;
    if (i < 0 && m < 0) h = own_h(h);
    CUresult r = map ? map(va, size, off, h, flags) : CUDA_ERROR_NOT_FOUND;
    if (r == CUDA_SUCCESS) {
        if (i >= 0) PUSH(maps, ((struct map){ .va = va, .size = size, .offset = off, .imp = i }));
        else if (m >= 0) PUSH(mcmaps, ((struct map){ .va = va, .size = size, .offset = off, .imp = m }));
        else {
            /* Whether the app released its handle: as another mapping of h
             * says. */
            int rel = 0;
            for (int j = 0; j < n_lmaps; j++) if (lmaps[j].h == h) rel |= lmaps[j].app_rel;
            PUSH(lmaps, ((struct lmap){ .va = va, .size = size, .h = h, .off = off, .app_rel = rel, .host = host_marked(h) }));
            rtn_moved(h);
            for (int j = 0; j < n_exps; j++) if (exps[j].h == h && !exps[j].id) { exps[j].id = xreg_id(va, 0); exps[j].h = 0; }
            for (int j = 0; j < n_fexps; j++) if (fexps[j].h == h && !fexps[j].id) { fexps[j].id = xreg_id(va, 0); fexps[j].h = 0; }
        }
    }
    pthread_mutex_unlock(&mu);
    gate_exit(&mgate);
    if (r == CUDA_SUCCESS && i < 0 && m < 0) start_ctl();  /* "release" must save it (xdrop) */
    return r;
}

static CUresult mem_unmap(CUdeviceptr va, size_t size)
{
    CUresult r = REAL(r_unmap, "cuMemUnmap")(va, size);
    if (r != CUDA_SUCCESS) return r;
    __typeof__(r_release) rel = REAL(r_release, "cuMemRelease");  /* before mu, as mem_release */
    pthread_mutex_lock(&mu);
    for (int i = n_maps - 1; i >= 0; i--)
        if (maps[i].va >= va && maps[i].va < va + size) DEL(maps, i);
    for (int i = n_mcmaps - 1; i >= 0; i--)
        if (mcmaps[i].va >= va && mcmaps[i].va < va + size) DEL(mcmaps, i);
    for (int i = n_lmaps - 1; i >= 0; i--)
        if (lmaps[i].va >= va && lmaps[i].va < va + size) {
            if (lmaps[i].ours && rel) rel(lmaps[i].h);
            rtn_moved(lmaps[i].h);
            DEL(lmaps, i);
        }
    for (int i = n_rets - 1; i >= 0; i--)
        if (rets[i].va >= va && rets[i].va < va + size) DEL(rets, i);
    xreg_kill(va, size);
    /* Forget imports the app released that are no longer mapped. Imports
     * are referenced by index from maps, so only trailing ones go. */
    while (n_imps && imps[n_imps - 1].app_released) {
        int used = 0;
        for (int j = 0; j < n_maps; j++) used |= maps[j].imp == n_imps - 1;
        if (used) break;
        n_imps--;
    }
    pthread_mutex_unlock(&mu);
    return r;
}

/* In the memory gate, as w_map. */
static CUresult w_unmap(CUdeviceptr va, size_t size)
{
    gate_enter(&mgate);
    CUresult r = mem_unmap(va, size);
    gate_exit(&mgate);
    return r;
}

static CUresult mem_release(CUmemGenericAllocationHandle h)
{
    /* Resolved before mu: a first lookup may dlopen libcuda (the loader
     * lock), and a thread in a constructor holding that lock may wait for
     * mu. */
    __typeof__(r_release) rel = REAL(r_release, "cuMemRelease");
    pthread_mutex_lock(&mu);
    /* What the release changes is recorded only once the driver took it: a
     * refused release leaves every record as it was, so a retry is
     * translated and paired the same way (a reserved app value never
     * reaches the driver as itself). */
    int i = find_imp(h), m = i < 0 ? find_mc(h) : -1, sw = -1;
    CUmemGenericAllocationHandle app_h = h;
    if (i >= 0) h = imps[i].cur_h;
    if (m >= 0) h = mcs[m].cur_h;
    for (int j = 0; i < 0 && m < 0 && j < n_swaps && sw < 0; j++)  /* as own_h */
        if (swaps[j].app_h == app_h) sw = j, h = swaps[j].cur_h;
    /* The release of an open retain: the app's own reference stays. */
    struct rtn *t = i < 0 && m < 0 ? rtn_of(h) : NULL;
    int paired = t && t->open;
    /* The HOST mark stays (see hostcs): this may be one of several
     * references (cuMemRetainAllocationHandle), and they are not counted. */
    CUresult r = rel ? rel(h) : CUDA_ERROR_NOT_FOUND;
    if (r != CUDA_SUCCESS) {
        pthread_mutex_unlock(&mu);
        return r;
    }
    if (i >= 0) imps[i].app_released = 1;
    if (i >= 0 && imps[i].ufd && !imp_live(i)) { close(imps[i].ufd); imps[i].ufd = 0; }  /* pins the exporter's memory */
    if (m >= 0) mcs[m].app_released = 1;
    if (sw >= 0) DEL(swaps, sw);
    if (paired) t->open = 0;
    for (int j = 0; !paired && i < 0 && m < 0 && j < n_mcbinds; j++)
        if (mcbinds[j].memh == h) mcbinds[j].memh_released = 1;
    /* Not paired: the app's own reference. Its value may stand for a
     * handle "load" re-created (ours, see swaps): then this release took
     * the shim's reference, and neither the unmap nor the next "release"
     * may release it again. */
    for (int j = 0; !paired && i < 0 && m < 0 && j < n_lmaps; j++)
        if (lmaps[j].h == h) lmaps[j].app_rel = 1, lmaps[j].ours = 0;
    /* Exported, never mapped: forget it before the handle value is reused. */
    for (int j = n_exps - 1; !paired && i < 0 && m < 0 && j >= 0; j--)
        if (!exps[j].id && exps[j].h == h) { close(exps[j].fd); DEL(exps, j); }
    for (int j = n_fexps - 1; !paired && i < 0 && m < 0 && j >= 0; j--)
        if (!fexps[j].id && fexps[j].h == h) DEL(fexps, j);
    pthread_mutex_unlock(&mu);
    return r;
}

/* In the memory gate, as w_map: the release of an open retain can make an
 * allocation "plan" left out eligible, and "release" would copy it. */
static CUresult w_release(CUmemGenericAllocationHandle h)
{
    gate_enter(&mgate);
    CUresult r = mem_release(h);
    gate_exit(&mgate);
    return r;
}

/* cuMemSetAccess changes the access of the locations it names and keeps
 * the others': merge, so that remap grants all of them again. */
static void acc_merge(struct map *m, const CUmemAccessDesc *d, size_t n)
{
    for (size_t k = 0; k < n; k++) {
        int j = 0;
        while (j < m->nacc && (m->acc[j].location.type != d[k].location.type ||
                               m->acc[j].location.id != d[k].location.id)) j++;
        if (d[k].flags == CU_MEM_ACCESS_FLAGS_PROT_NONE) {
            if (j < m->nacc) m->acc[j] = m->acc[--m->nacc];
        } else if (j < m->nacc) {
            m->acc[j] = d[k];
        } else if (m->nacc < MAX_ACC) {
            m->acc[m->nacc++] = d[k];
        } else {
            logf_("access for %#llx: more than %d locations, not all restored", (unsigned long long)m->va, MAX_ACC);
        }
    }
}

static CUresult w_set_access(CUdeviceptr va, size_t size, const CUmemAccessDesc *d, size_t n)
{
    CUresult r = REAL(r_set_access, "cuMemSetAccess")(va, size, d, n);
    if (r != CUDA_SUCCESS) return r;
    pthread_mutex_lock(&mu);
    for (int i = 0; i < n_maps; i++)
        if (maps[i].va >= va && maps[i].va < va + size) acc_merge(&maps[i], d, n);
    for (int i = 0; i < n_mcmaps; i++)
        if (mcmaps[i].va >= va && mcmaps[i].va < va + size) acc_merge(&mcmaps[i], d, n);
    pthread_mutex_unlock(&mu);
    return r;
}

static __typeof__(&cuMemRetainAllocationHandle) r_retain;

/* Remember which VA a retained handle came from (see do_export). */
static CUresult mem_retain(CUmemGenericAllocationHandle *h, void *addr)
{
    /* The driver call runs under mu, as w_release's: a reference the
     * driver has accepted is recorded before a release of the same handle
     * or the save check (xd_eligible) can run. */
    __typeof__(r_retain) ret = REAL(r_retain, "cuMemRetainAllocationHandle");  /* before mu, as mem_release */
    pthread_mutex_lock(&mu);
    CUresult r = ret ? ret(h, addr) : CUDA_ERROR_NOT_FOUND;
    if (r != CUDA_SUCCESS) {
        pthread_mutex_unlock(&mu);
        return r;
    }
    CUdeviceptr a = (CUdeviceptr)addr, base = a;
    for (int i = 0; i < n_lmaps; i++)
        if (a >= lmaps[i].va && a < lmaps[i].va + lmaps[i].size) base = lmaps[i].va;
    int i = 0;
    while (i < n_rets && rets[i].h != *h) i++;
    if (i == n_rets) PUSH(rets, ((struct lmap){ .va = base, .h = *h }));
    else rets[i].va = base;
    struct rtn *t = rtn_of(*h);
    if (!t) PUSH(rtns, ((struct rtn){ *h, 1, 0 }));
    else t->unproven |= t->open, t->open = 1;
    CUmemGenericAllocationHandle v = app_value(*h);
    /* Retained between a partial load and its retry: *h is already this
     * load's (see xdrop_load_all), not to be translated again. */
    if (v != *h) PUSH(swaps, ((struct swap){ v, *h, 1, n_xdrops > 0 }));
    *h = v;
    pthread_mutex_unlock(&mu);
    return r;
}

/* In the memory gate, as w_map: a retained handle makes the allocation
 * ineligible for "release" (xd_eligible). */
static CUresult w_retain(CUmemGenericAllocationHandle *h, void *addr)
{
    gate_enter(&mgate);
    CUresult r = mem_retain(h, addr);
    gate_exit(&mgate);
    return r;
}

static __typeof__(&cuMemGetAllocationPropertiesFromHandle) r_props;

static CUresult w_props(CUmemAllocationProp *p, CUmemGenericAllocationHandle h)
{
    pthread_mutex_lock(&mu);
    h = real_h(h);
    pthread_mutex_unlock(&mu);
    return REAL(r_props, "cuMemGetAllocationPropertiesFromHandle")(p, h);
}

/* ── CUDA IPC on cuMem ───────────────────────────────────────────────── */

/* The driver restores neither legacy CUDA IPC imports nor the ability to
 * export a restored allocation (cuIpcOpenMemHandle: NOT_PERMITTED). So
 * cuMemAlloc of at least VMM_MIN bytes is backed by an exportable cuMem
 * allocation, and its IPC handles are ours: opening one fetches an fd from
 * the exporter's control thread and maps it like any other import, which
 * release/remap then cover. VLLM custom all-reduce shares its buffers and
 * PyTorch's (CUDA graph inputs) this way. */
#define VMM_MIN (2UL << 20)
#define IPC_MAGIC 0x4E56475348ULL  /* "NVGSH" */

/* Smaller cuMemAlloc memory stays legacy, and a legacy IPC export of it
 * makes the driver's checkpoint (610) crash the process: NULL read in the
 * restore thread, libcuda+0x352f84. So its handle is ours too ("lazy"):
 * the driver export is only made when a peer opens the handle (ipcget),
 * and a handle nobody opens (vLLM's multi-node custom all-reduce) never
 * reaches the driver. */
struct wc_ipc { uint64_t magic; int32_t pid, lazy; uint64_t base, size, key; /* xreg id */ };
_Static_assert(sizeof(struct wc_ipc) <= sizeof(CUipcMemHandle), "IPC handle too small");

static __typeof__(&cuMemAlloc) r_alloc;
static __typeof__(&cuMemFree) r_free;
static __typeof__(&cuIpcGetMemHandle) r_ipc_get;
static __typeof__(&cuIpcOpenMemHandle) r_ipc_open;
static __typeof__(&cuIpcCloseMemHandle) r_ipc_close;

static CUmemAccessDesc rw_on(CUdevice dev)
{
    CUmemAccessDesc a = { { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = dev }, CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
    return a;
}

/* Peer access the app enabled (cuCtxEnablePeerAccess), [owner][accessor].
 * cuMemAlloc memory gets it from the driver; cuMem memory (ours, w_alloc)
 * only through cuMemSetAccess on each allocation. */
static unsigned char peer_acc[MAX_DEV][MAX_DEV];

/* Access for an allocation on dev: dev, and its peers (mu held). */
static int valloc_access(CUdevice dev, CUmemAccessDesc *a)
{
    int n = 0;
    a[n++] = rw_on(dev);
    for (int d = 0; dev < MAX_DEV && d < MAX_DEV; d++)
        if (peer_acc[dev][d]) a[n++] = rw_on(d);
    return n;
}

static CUmemAllocationProp valloc_prop(CUdevice dev)
{
    CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
        .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = dev },
        .requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR };
    return p;
}

/* Whether code at addr is UCX's own (libucs, libuct and its modules,
 * libucp, libucm; any copy, e.g. NIXL's bundled libuct-<hash>.so). */
static int ucx_code(void *addr)
{
    Dl_info di;
    if (!addr || !dladdr(addr, &di) || !di.dli_fname) return 0;
    const char *b = strrchr(di.dli_fname, '/');
    b = b ? b + 1 : di.dli_fname;
    return !strncmp(b, "libuc", 5) && strchr("stpm", b[5]) && (b[6] == '-' || b[6] == '.' || b[6] == '_');
}

/* UCX's own GPU memory (its rc_gda channel pools, staging buffers) stays
 * cuMemAlloc memory: UCX sets CU_POINTER_ATTRIBUTE_SYNC_MEMOPS on it, which
 * cuMem allocations do not support, and UCX frees it when it is released
 * (nvsnap_ucx.c, "release"), so nothing of it is left to save. */
static CUresult alloc_sync(CUdeviceptr *dptr, size_t size, void *caller)
{
    CUdevice dev;
    if (size < VMM_MIN || ucx_code(caller) || CU(cuCtxGetDevice, &dev) != CUDA_SUCCESS)
        return REAL(r_alloc, "cuMemAlloc_v2")(dptr, size);
    CUmemAllocationProp p = valloc_prop(dev);
    size_t gran = 0;
    CUresult r = CU(cuMemGetAllocationGranularity, &gran, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (r != CUDA_SUCCESS) return r;
    if (!gran) return CUDA_ERROR_INVALID_VALUE;
    size = (size + gran - 1) / gran * gran;
    CUmemGenericAllocationHandle h;
    CUdeviceptr va = 0;
    if ((r = CU(cuMemCreate, &h, size, &p, 0)) != CUDA_SUCCESS) return r;
    if ((r = CU(cuMemAddressReserve, &va, size, 0, 0, 0)) != CUDA_SUCCESS) goto free_h;
    if ((r = REAL(r_map, "cuMemMap")(va, size, 0, h, 0)) != CUDA_SUCCESS) goto free_va;
    CUmemAccessDesc a[MAX_DEV + 1];
    pthread_mutex_lock(&mu);
    int na = valloc_access(dev, a);
    pthread_mutex_unlock(&mu);
    if ((r = REAL(r_set_access, "cuMemSetAccess")(va, size, a, na)) != CUDA_SUCCESS) goto unmap;
    pthread_mutex_lock(&mu);
    rtn_new(h);
    PUSH(vallocs, ((struct valloc){ va, size, h, dev, 0, NULL, NULL }));
    pthread_mutex_unlock(&mu);
    start_ctl();  /* "release" must save it (valloc_drop) */
    *dptr = va;
    return CUDA_SUCCESS;
unmap:
    REAL(r_unmap, "cuMemUnmap")(va, size);
free_va:
    CU(cuMemAddressFree, va, size);
free_h:
    REAL(r_release, "cuMemRelease")(h);
    return r;
}

/* Synchronous allocations wait in the memory gate, as stream-ordered ones
 * do: from a "quiesce" until "release" or "resume", the GPU memory a
 * process holds must stay what "plan" measured, or the checkpoint copies
 * more than the tool approved, after peer nodes voted on it (see
 * plan_guard in nvsnap-gpu-suspend.c). One already past the gate when
 * "quiesce" closes it is waited for, bookkeeping included, so "plan" and
 * "release" see it. UCX's own allocations wait too (they stay cuMemAlloc
 * memory, see alloc_sync, but are GPU memory all the same). The shim's own
 * allocations call the driver directly and never wait here. */
static CUresult w_alloc_at(CUdeviceptr *dptr, size_t size, void *caller)
{
    gate_enter(&mgate);
    CUresult r = alloc_sync(dptr, size, caller);
    gate_exit(&mgate);
    return r;
}

static CUresult w_alloc(CUdeviceptr *dptr, size_t size)
{
    return w_alloc_at(dptr, size, __builtin_return_address(0));
}

/* On Grace (driver 610) the checkpoint of a TP worker fails (OUT_OF_MEMORY)
 * once it holds a dozen or so of these allocations, while the same memory
 * from cuMemAlloc checkpoints. So "release" saves each one and frees it,
 * keeping the VA reserved; "load" or "remap" (or a peer's export request,
 * whichever comes first) re-creates it at the same VA.
 *
 * "release <store> <ckpt-dir>" saves them to a chunk store instead of host
 * memory: each STAGE_SIZE chunk goes to <store>/chunks/xx/<hash> unless an
 * identical chunk is there already (weights repeat across checkpoints of a
 * model), all-zero chunks are not stored, and <ckpt-dir>/gpu-<pid>.chunks
 * lists the chunks used. Every process saves at once, and the data stays out
 * of a CRIU image of the process. mu held, a context current. */
static CUresult stage_get(void)
{
    return stage ? CUDA_SUCCESS : REAL(r_alloc_host, "cuMemAllocHost_v2")(&stage, STAGE_SIZE);
}

/* Page-locked memory must not outlive "release" or "remap". */
static void stage_put(void)
{
    if (stage) REAL(r_free_host, "cuMemFreeHost")(stage);
    stage = NULL;
}

static inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
static inline uint64_t fmix64(uint64_t k)
{
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; return k ^ (k >> 33);
}

/* 128-bit content hash (four xxHash64-style lanes): identifies chunks in
 * the store. Not cryptographic; accidental collisions are negligible. */
static struct chunk chunk_hash(const void *p, size_t len)
{
    const uint64_t P1 = 0x9E3779B185EBCA87ULL, P2 = 0xC2B2AE3D27D4EB4FULL;
    const uint64_t *q = p;
    const size_t n = len / 8;
    uint64_t a = P1 + P2, b = P2, c = 0, d = 0 - P1;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        a = rotl64(a + q[i] * P2, 31) * P1;
        b = rotl64(b + q[i + 1] * P2, 31) * P1;
        c = rotl64(c + q[i + 2] * P2, 31) * P1;
        d = rotl64(d + q[i + 3] * P2, 31) * P1;
    }
    for (; i < n; i++) a = rotl64(a ^ q[i] * P2, 27) * P1;
    for (size_t j = n * 8; j < len; j++) b = rotl64(b ^ ((const unsigned char *)p)[j] * P1, 11) * P2;
    /* both halves depend on every lane */
    uint64_t h0 = fmix64(a ^ rotl64(b, 17) ^ rotl64(c, 31) ^ rotl64(d, 47) ^ len);
    uint64_t h1 = fmix64(b ^ rotl64(c, 13) ^ rotl64(d, 29) ^ rotl64(a, 43) ^ (h0 * P1));
    struct chunk h = { { h0, h1 } };
    if (!h.h[0] && !h.h[1]) h.h[1] = 1;  /* 0 means "all zero" */
    return h;
}

static void chunk_path(const char *root, const struct chunk *c, char *out, size_t n)
{
    snprintf(out, n, "%s/chunks/%02x/%016llx%016llx", root, (unsigned)(c->h[0] >> 56),
             (unsigned long long)c->h[0], (unsigned long long)c->h[1]);
}

/* Chunk files bypass the page cache (O_DIRECT): buffered I/O on network
 * block storage (a PVC) ran at a third of its direct-I/O throughput,
 * and nothing re-reads a chunk soon. stage is page aligned; fall back to
 * buffered I/O for odd lengths or filesystems without O_DIRECT. */
static int chunk_open(const char *path, int flags, size_t len)
{
    if (len % 4096 == 0) {
        int fd = open(path, flags | O_DIRECT | O_CLOEXEC, 0644);
        if (fd >= 0 || errno == EEXIST) return fd;
    }
    return open(path, flags | O_CLOEXEC, 0644);
}

/* Read (pread from 0) or write len bytes of stage; returns bytes moved.
 * Some filesystems accept O_DIRECT at open and fail the I/O (EINVAL, e.g.
 * a larger alignment): carry on buffered. */
static size_t chunk_io(int fd, int wr, size_t len)
{
    size_t done = 0;
    while (done < len) {
        ssize_t k = wr ? write(fd, (char *)stage + done, len - done) : pread(fd, (char *)stage + done, len - done, done);
        int fl;
        if (k < 0 && errno == EINVAL && (fl = fcntl(fd, F_GETFL)) >= 0 && (fl & O_DIRECT) &&
            fcntl(fd, F_SETFL, fl & ~O_DIRECT) == 0) continue;
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) break;
        done += k;
    }
    return done;
}

static int all_zero(const void *p, size_t len)
{
    const uint64_t *q = p;
    for (size_t i = 0; i < len / 8; i++) if (q[i]) return 0;
    for (size_t i = len / 8 * 8; i < len; i++) if (((const unsigned char *)p)[i]) return 0;
    return 1;
}

/* Write the chunk in stage to path: a temp file, synced, then renamed, so
 * neither concurrent writers nor a crash expose a partial one. Writers in
 * other pods (other pid namespaces, same pids) share the store and the
 * cache: the temp name is random and created exclusively. */
static int chunk_write(char *path, size_t len)
{
    char tmp[560];
    *strrchr(path, '/') = 0;  /* <root>/chunks/xx: create both levels */
    *strrchr(path, '/') = 0;
    mkdir(path, 0755);
    path[strlen(path)] = '/';
    mkdir(path, 0755);
    path[strlen(path)] = '/';
    int fd = -1;
    for (int i = 0; fd < 0 && i < 8; i++) {
        uint64_t r;
        /* the system call, not the glibc 2.25 wrapper: the binaries run in
         * workload images back to glibc 2.17 */
        if (syscall(SYS_getrandom, &r, sizeof(r), 0) != (long)sizeof(r)) return -1;
        snprintf(tmp, sizeof(tmp), "%s.%016llx.tmp", path, (unsigned long long)r);
        if ((fd = chunk_open(tmp, O_WRONLY | O_CREAT | O_EXCL, len)) < 0 && errno != EEXIST) return -1;
    }
    if (fd < 0) return -1;
    /* Data on disk before the name: after a crash, a chunk name must never
     * point at torn data (dedupe and cache hits trust the name). */
    int ok = chunk_io(fd, 1, len) == len && fdatasync(fd) == 0;
    close(fd);
    if (!ok || rename(tmp, path) != 0) { unlink(tmp); return -1; }
    return 0;
}

/* Copy the chunk in stage into the node cache (best effort: the store has it). */
static void cache_put(const struct chunk *c, size_t len)
{
    char path[512];
    if (!cache[0]) return;
    chunk_path(cache, c, path, sizeof(path));
    if (access(path, F_OK) != 0) chunk_write(path, len);
}

/* Store one chunk (in stage) unless already there; keep a copy in the cache. */
static CUresult chunk_put(const struct chunk *c, size_t len)
{
    char path[512];
    chunk_path(store, c, path, sizeof(path));
    if (chunk_list) fprintf(chunk_list, "%s\n", strrchr(path, '/') + 1);
    if (access(path, F_OK) == 0) st_dedup += len;
    else if (chunk_write(path, len) == 0) st_written += len;
    else return CUDA_ERROR_FILE_NOT_FOUND;
    cache_put(c, len);
    return CUDA_SUCCESS;
}

/* Read chunk c into stage: from the node cache if there (marking it used,
 * for cache-gc's LRU), else from the store. A miss does not fill the cache:
 * that would put cache writes on the restore's critical path. Saves write
 * through to it, and nvsnap-gpu-suspend cache-prefetch fills it (e.g. in
 * the background after a restore). */
static int chunk_get(const struct chunk *c, size_t len)
{
    char path[512];
    for (int from_cache = !!cache[0]; from_cache >= 0; from_cache--) {
        chunk_path(from_cache ? cache : store, c, path, sizeof(path));
        int fd = chunk_open(path, O_RDONLY, len);
        if (fd < 0) {
            if (!from_cache) logf_("chunk %s: %s", path, strerror(errno));
            continue;
        }
        size_t got = chunk_io(fd, 0, len);
        if (got == len && from_cache) futimens(fd, NULL);
        close(fd);
        if (got < len) continue;
        if (from_cache) st_hit += len;
        else st_miss += len;
        return 0;
    }
    return -1;
}

static CUresult valloc_save(struct valloc *v);

static CUresult valloc_drop(struct valloc *v)
{
    if (v->dropped) return CUDA_SUCCESS;
    int dev = push_dev_ctx(v->dev);
    if (dev < 0) return CUDA_ERROR_INVALID_CONTEXT;
    CUresult r = valloc_save(v);
    pop_ctx(dev);
    return r;
}

/* valloc_drop, with v's device current. */
static CUresult valloc_save(struct valloc *v)
{
    CUresult r = CUDA_SUCCESS;
    if (store[0]) {
        if ((r = stage_get()) != CUDA_SUCCESS) return r;
        free(v->chunks);
        if (!(v->chunks = calloc((v->size + STAGE_SIZE - 1) / STAGE_SIZE, sizeof(*v->chunks))))
            return CUDA_ERROR_OUT_OF_MEMORY;
        for (size_t o = 0; r == CUDA_SUCCESS && o < v->size; o += STAGE_SIZE) {
            size_t len = v->size - o < STAGE_SIZE ? v->size - o : STAGE_SIZE;
            if ((r = CU(cuMemcpyDtoH_v2, stage, v->va + o, len)) != CUDA_SUCCESS) break;
            if (all_zero(stage, len)) { st_zero += len; continue; }  /* "load" memsets it */
            v->chunks[o / STAGE_SIZE] = chunk_hash(stage, len);
            r = chunk_put(&v->chunks[o / STAGE_SIZE], len);
        }
    } else {
        if (!(v->save = malloc(v->size))) return CUDA_ERROR_OUT_OF_MEMORY;
        r = CU(cuMemcpyDtoH_v2, v->save, v->va, v->size);
    }
    int unmapped = 0;
    if (r == CUDA_SUCCESS && (r = REAL(r_unmap, "cuMemUnmap")(v->va, v->size)) == CUDA_SUCCESS) unmapped = 1;
    if (r == CUDA_SUCCESS && v->h) r = REAL(r_release, "cuMemRelease")(v->h);
    if (r != CUDA_SUCCESS && !unmapped) {
        free(v->save); v->save = NULL;
        free(v->chunks); v->chunks = NULL;
        return r;
    }
    /* Unmapped: the saved contents are all there is, so keep them for
     * "load", also when the release failed (its handle then leaks). */
    v->dropped = 1;
    return r;
}

static CUresult valloc_load(struct valloc *v);

static CUresult valloc_restore(struct valloc *v)
{
    if (!v->dropped) return CUDA_SUCCESS;
    int dev = push_dev_ctx(v->dev);
    if (dev < 0) return CUDA_ERROR_INVALID_CONTEXT;
    CUresult r = valloc_load(v);
    pop_ctx(dev);
    return r;
}

/* valloc_restore, with v's device current. */
static CUresult valloc_load(struct valloc *v)
{
    if (v->chunks && stage_get() != CUDA_SUCCESS) return CUDA_ERROR_OUT_OF_MEMORY;
    CUmemAllocationProp p = valloc_prop(v->dev);
    CUmemGenericAllocationHandle h;
    CUresult r = CU(cuMemCreate, &h, v->size, &p, 0);
    if (r != CUDA_SUCCESS) return r;
    rtn_new(h);
    CUmemAccessDesc a[MAX_DEV + 1];
    int na = valloc_access(v->dev, a);
    if ((r = REAL(r_map, "cuMemMap")(v->va, v->size, 0, h, 0)) == CUDA_SUCCESS &&
        (r = REAL(r_set_access, "cuMemSetAccess")(v->va, v->size, a, na)) == CUDA_SUCCESS) {
        if (!v->chunks) r = CU(cuMemcpyHtoD_v2, v->va, v->save, v->size);
        for (size_t o = 0; v->chunks && r == CUDA_SUCCESS && o < v->size; o += STAGE_SIZE) {
            size_t len = v->size - o < STAGE_SIZE ? v->size - o : STAGE_SIZE;
            const struct chunk *c = &v->chunks[o / STAGE_SIZE];
            if (!c->h[0] && !c->h[1]) { r = CU(cuMemsetD8_v2, v->va + o, 0, len); continue; }
            if (chunk_get(c, len) != 0) { r = CUDA_ERROR_FILE_NOT_FOUND; break; }
            r = CU(cuMemcpyHtoD_v2, v->va + o, stage, len);
        }
    }
    if (r != CUDA_SUCCESS) {
        REAL(r_unmap, "cuMemUnmap")(v->va, v->size);
        REAL(r_release, "cuMemRelease")(h);
        return r;
    }
    for (int i = 0; i < n_xregs; i++) if (xregs[i].va == v->va && xregs[i].h) xregs[i].h = h;
    v->h = h;
    free(v->save);
    v->save = NULL;
    free(v->chunks);
    v->chunks = NULL;
    v->dropped = 0;
    return CUDA_SUCCESS;
}

/* ── The app's own allocations (see struct xdrop) ─────────────────── */

/* lmaps[k] is an allocation the app created, shared or not, mapped once
 * from offset 0 (mu held); the driver maps an allocation only whole
 * (cuMemMap of part of one: NOT_SUPPORTED on 610). One the app shares with
 * nobody and holds a reference to besides the one "release" drops (a
 * handle from cuMemRetainAllocationHandle not released yet) is left to the
 * driver: that reference would keep the old memory past "release". A
 * shared one is saved with a retain open (its old backing stays resident).
 * One with a retain unproven (struct rtn) is left to the driver, shared or
 * not: the app may hold a handle "load" would not translate. One
 * whose retained handles were released again is saved: UCX (cuda_copy's
 * memory type check, cuda_ipc) and NCCL (buffer registration) retain and
 * release at once, on the KV cache too. */
/* NULL when lmaps[k] is eligible, else why not (the "left to driver" line's names). */
static const char *xd_why_not(int k)
{
    const struct lmap *l = &lmaps[k];
    if (l->off) return "offset";
    /* Another live mapping of the same allocation (another lmap, or the
     * cuMemAlloc mapping it aliases through a retained handle) would keep
     * the backing, and see none of what "load" restores: never dropped. */
    for (int j = 0; j < n_lmaps; j++)
        if (j != k && lmaps[j].h == l->h) return "multi";
    for (int j = 0; j < n_vallocs; j++)
        if (!vallocs[j].dropped && vallocs[j].h == l->h) return "valloc";
    for (int j = 0; j < n_vallocs; j++)
        if (l->va >= vallocs[j].va && l->va < vallocs[j].va + vallocs[j].size) return "valloc";
    /* A retain the app may still hold, open or unproven, shared or not:
     * "load" gives back one reference and translates the values it knows,
     * so the retained handle would name the old memory, or share the
     * replacement's one reference with the create handle. Left to the
     * driver (a peer's re-import of a shared one then fails, never a
     * wrong copy). */
    return rtn_held(l->h) ? "retained" : NULL;
}

static int xd_eligible(int k) { return !xd_why_not(k); }

/* Does "release" free the physical allocation whose driver handle is h
 * (mu held)? Counted by allocation, never by address: an allocation can be
 * mapped at several addresses (an alias through a retained handle) and
 * referenced by several handles. Its backing is freed only when "release"
 * drops every live mapping of it and every reference to it:
 *   - mappings: the shim's own cuMemAlloc mapping (valloc) and each of the
 *     app's mappings of it (lmaps). "release" drops a valloc (valloc_drop)
 *     and the lmaps it finds eligible (xd_eligible);
 *   - references: "release" drops the shim's (a valloc's, or an lmap
 *     "load" re-created: ours) and the app's cuMemCreate one of an eligible
 *     lmap the app has not released (see xdrop_save_all). References are
 *     never counted: a retain the app may still hold (rtn_held, also one
 *     whose release could not be paired with it) keeps the backing.
 * Anything left, or unsure, keeps the backing resident, so "plan" must not
 * credit it: at worst memory is left in place, never a wrong copy.
 * Imports, of the app's own exports too, are not counted: "release"
 * unmaps and releases every one (do_release) before the allocations. */
static int release_frees(CUmemGenericAllocationHandle h)
{
    int nmap = 0, nmap_dropped = 0;
    for (int i = 0; i < n_vallocs; i++)
        if (!vallocs[i].dropped && vallocs[i].h == h) nmap++, nmap_dropped++;
    for (int k = 0; k < n_lmaps; k++)
        if (lmaps[k].h == h) nmap++, nmap_dropped += xd_eligible(k);
    return nmap && nmap == nmap_dropped && !rtn_held(h);
}

/* "plan": the GPU memory "release" would save and free, without doing it:
 * each physical allocation it frees (release_frees), counted once, if it
 * is device memory. The tool subtracts it from what NVML says the process
 * holds, to tell before any process releases whether the driver
 * checkpoint will fit in host memory. Second number: what "release"
 * copies (every allocation it saves, xd_eligible) that no GPU memory it
 * frees pays for: each HOST_NUMA one, whether a GPU has access now or not
 * (the app may grant it after "plan"), and each device one whose backing
 * stays resident (a retained reference: release_frees). Without a store
 * those copies go to host memory on top of the driver checkpoint, so the
 * tool adds them (invariants 5, 11: a release must not run out of memory
 * part way; counted from above, never below).
 * The allocations are chosen under mu; their properties are read after mu
 * is dropped, so no driver call is made under it here (the shim's locking
 * rule, #3990). "plan" follows "quiesce", so the memory gate holds the
 * app's maps, unmaps, retains, releases, exports and allocations
 * meanwhile. */
struct plan_item { CUdeviceptr va; size_t size; int device; int saved; int frees; };
static void do_plan(char *reply, size_t n)
{
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    struct plan_item *it = calloc((size_t)n_vallocs + 2 * (size_t)n_lmaps + 1, sizeof(*it));
    if (!it) { pthread_mutex_unlock(&mu); snprintf(reply, n, "err busy (no memory)"); return; }
    int ni = 0;
    unsigned long long b = 0, hb = 0;
    for (int i = 0; i < n_vallocs; i++) {
        const struct valloc *v = &vallocs[i];
        if (v->dropped) continue;
        if (release_frees(v->h)) it[ni++] = (struct plan_item){ v->va, v->size, 1, 0, 1 };  /* device */
        else hb += v->size;  /* valloc_drop copies it all the same; the app's reference keeps the backing */
    }
    for (int k = 0; k < n_lmaps; k++) {
        const struct lmap *l = &lmaps[k];
        int seen = 0;  /* each allocation once, by handle */
        for (int i = 0; !seen && i < n_vallocs; i++) seen = !vallocs[i].dropped && vallocs[i].h == l->h;
        for (int j = 0; !seen && j < k; j++) seen = lmaps[j].h == l->h;
        if (!seen && release_frees(l->h)) it[ni++] = (struct plan_item){ l->va, l->size, 0, 0, 1 };
    }
    for (int k = 0; k < n_lmaps; k++)  /* what xdrop_save_all copies */
        if (xd_eligible(k))
            it[ni++] = (struct plan_item){ lmaps[k].va, lmaps[k].size, 0, 1, release_frees(lmaps[k].h) };
    pthread_mutex_unlock(&mu);
    int unknown = 0;
    for (int i = 0; !unknown && i < ni; i++) {
        if (!it[i].device) {
            CUmemGenericAllocationHandle rh;
            CUmemAllocationProp prop;
            /* Unknown is not 0: "release" may read it and copy it (busy:
             * the tool quiesces again, never releases on this plan). */
            if (CU(cuMemRetainAllocationHandle, &rh, (void *)(uintptr_t)it[i].va) != CUDA_SUCCESS) { unknown = 1; continue; }
            CUresult r = CU(cuMemGetAllocationPropertiesFromHandle, &prop, rh);
            REAL(r_release, "cuMemRelease")(rh);
            if (r != CUDA_SUCCESS) { unknown = 1; continue; }
            int host = prop.location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA;
            if (it[i].saved) {
                if (host || (prop.location.type == CU_MEM_LOCATION_TYPE_DEVICE && !it[i].frees)) hb += it[i].size;
                continue;
            }
            if (prop.location.type != CU_MEM_LOCATION_TYPE_DEVICE) continue;
        }
        b += it[i].size;
    }
    free(it);
    if (unknown) snprintf(reply, n, "err busy (allocation properties unreadable)");
    else snprintf(reply, n, "ok plan %llu %llu", b, hb);
}

/* "release": save and free them (mu held). */
static CUresult xdrop_save_all(int *nx, size_t *nb)
{
    CUresult r = CUDA_SUCCESS;
    xd_left_host = xd_left_numa = 0;
    xd_left_host_b = xd_left_numa_b = 0;
    for (int k = 0; r == CUDA_SUCCESS && k < n_lmaps; k++) {
        if (!xd_eligible(k)) continue;
        struct lmap *l = &lmaps[k];
        struct xdrop x;
        memset(&x, 0, sizeof(x));
        x.va = l->va;
        x.size = l->size;
        x.old = l->h;
        x.app_rel = l->app_rel;  /* shared memory is saved with an open retain, never an unproven one */
        x.host = l->host;
        CUmemGenericAllocationHandle rh;  /* the app's handle may be released */
        if ((r = CU(cuMemRetainAllocationHandle, &rh, (void *)(uintptr_t)l->va)) != CUDA_SUCCESS) break;
        r = CU(cuMemGetAllocationPropertiesFromHandle, &x.prop, rh);
        REAL(r_release, "cuMemRelease")(rh);
        if (r != CUDA_SUCCESS) break;
        int host = x.prop.location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA;
        if (x.prop.location.type != CU_MEM_LOCATION_TYPE_DEVICE && !host) {
            xd_left_host++, xd_left_host_b += l->size;
            continue;
        }
        int ndev = 0;
        CU(cuDeviceGetCount, &ndev);
        x.sv.dev = host ? -1 : x.prop.location.id;
        for (int d = 0; d < ndev && d < MAX_DEV; d++) {
            CUmemLocation loc = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = d };
            unsigned long long f = CU_MEM_ACCESS_FLAGS_PROT_NONE;
            if (CU(cuMemGetAccess, &f, &loc, l->va) == CUDA_SUCCESS && f != CU_MEM_ACCESS_FLAGS_PROT_NONE) {
                x.acc[x.na++] = (CUmemAccessDesc){ loc, (CUmemAccess_flags)f };
                if (x.sv.dev < 0) x.sv.dev = d;  /* host memory: copied through a device that maps it */
            }
        }
        if (host) {
            unsigned long long f = CU_MEM_ACCESS_FLAGS_PROT_NONE;
            if (CU(cuMemGetAccess, &f, &x.prop.location, l->va) == CUDA_SUCCESS && f != CU_MEM_ACCESS_FLAGS_PROT_NONE)
                x.acc[x.na++] = (CUmemAccessDesc){ x.prop.location, (CUmemAccess_flags)f };
            if (x.sv.dev < 0) {
                xd_left_numa++, xd_left_numa_b += l->size;
                continue;
            }
        }
        if (host) {
            int dn = dev_numa(x.sv.dev);
            x.numa = dn == x.prop.location.id ? dn : -1;
            logf_("shared host allocation %#llx+%zu: NUMA node %d, GPU %d's node %d%s", (unsigned long long)l->va,
                  l->size, x.prop.location.id, x.sv.dev, dn, x.numa >= 0 ? " (follows its GPU)" : "");
        } else {
            x.numa = -1;
        }
        x.sv.va = l->va;
        x.sv.size = l->size;
        /* Drop the app's reference (its handle then stands for the new
         * allocation, see swaps) or ours; one the app released already
         * goes with the unmap. */
        x.sv.h = (l->ours || !x.app_rel) ? l->h : 0;
        int dev = push_dev_ctx(x.sv.dev);
        if (dev < 0) { r = CUDA_ERROR_INVALID_CONTEXT; break; }
        r = valloc_save(&x.sv);
        pop_ctx(dev);
        if (x.sv.dropped && x.sv.h) host_mark(x.sv.h, 0);  /* released: x.host keeps it */
        if (r != CUDA_SUCCESS && !x.sv.dropped) break;
        PUSH(xdrops, x);  /* dropped, also when its handle's release failed: "load" maps it again */
        (*nx)++;
        *nb += x.size;
        if (r != CUDA_SUCCESS) break;
    }
    return r;
}

/* "load": create them again in place (mu held). */
static CUresult xdrop_load_all(int *nx, size_t *nb, char *reply, size_t n)
{
    CUresult r = CUDA_SUCCESS;
    int i = 0;
    for (; r == CUDA_SUCCESS && i < n_xdrops; i++) {
        struct xdrop *x = &xdrops[i];
        if (x->sv.chunks && stage_get() != CUDA_SUCCESS) { r = CUDA_ERROR_OUT_OF_MEMORY; break; }
        int dev = push_dev_ctx(x->sv.dev);
        if (dev < 0) { r = CUDA_ERROR_INVALID_CONTEXT; break; }
        int numa = x->numa >= 0 ? dev_numa(x->sv.dev) : -1;
        if (x->numa >= 0 && numa < 0)
            logf_("shared host allocation %#llx+%zu: GPU %d's NUMA node unknown; keeping node %d",
                  (unsigned long long)x->va, x->size, x->sv.dev, x->numa);
        if (numa >= 0 && numa != x->numa) {
            /* Host memory the app put on its GPU's NUMA node (NCCL's SHM
             * buffers do) goes on the node of the GPU it has now. A restore
             * onto other GPUs may change it, and CUDA creates pinned host
             * memory only on a node one of the process's GPUs sits on
             * (INVALID_VALUE otherwise): four GPUs all on node 0 cannot
             * have it on node 1. The CPU's access follows it. */
            for (int a = 0; a < x->na; a++)
                if (x->acc[a].location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA && x->acc[a].location.id == x->numa)
                    x->acc[a].location.id = numa;
            logf_("shared host allocation %#llx+%zu: NUMA node %d -> %d (its GPU's now)",
                  (unsigned long long)x->va, x->size, x->numa, numa);
            x->prop.location.id = x->numa = numa;
        }
        CUmemGenericAllocationHandle nh = 0;
        CUmemAllocationProp p = x->prop;
        const char *step = "cuMemCreate";
        r = REAL(r_mem_create, "cuMemCreate")(&nh, x->size, &p, 0);
        if (r == CUDA_ERROR_NOT_PERMITTED && (p.requestedHandleTypes & CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)) {
            p.requestedHandleTypes &= ~CU_MEM_HANDLE_TYPE_FABRIC;  /* see "IMEX channel" */
            r = REAL(r_mem_create, "cuMemCreate")(&nh, x->size, &p, 0);
        }
        if (r == CUDA_ERROR_INVALID_VALUE && p.location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA && x->host) {
            /* The driver reports an allocation created at
             * CU_MEM_LOCATION_TYPE_HOST as HOST_NUMA (node 0 on 610), and
             * those properties create nothing: create it at HOST again.
             * Only such a one: one created at HOST_NUMA node N is created
             * there or not at all (the error names the node), never moved
             * to another node silently. */
            CUmemAllocationProp hp = p;
            hp.location.type = CU_MEM_LOCATION_TYPE_HOST;
            hp.location.id = 0;
            if ((r = REAL(r_mem_create, "cuMemCreate")(&nh, x->size, &hp, 0)) == CUDA_SUCCESS) {
                logf_("shared host allocation %#llx+%zu: HOST_NUMA node %d does not create it; created at HOST",
                      (unsigned long long)x->va, x->size, p.location.id);
                x->prop = p = hp;
                x->numa = -1;
            }
        }
        if (r == CUDA_SUCCESS) rtn_new(nh);
        int mapped = 0;
        if (r == CUDA_SUCCESS && (step = "cuMemMap", r = REAL(r_map, "cuMemMap")(x->va, x->size, 0, nh, 0)) == CUDA_SUCCESS) {
            mapped = 1;
            /* Copied in with write access; read-only mappings get theirs after. */
            CUmemAccessDesc rw[MAX_DEV + 1];
            int ro = 0;
            for (int a = 0; a < x->na; a++) {
                rw[a] = x->acc[a];
                ro |= rw[a].flags != CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                rw[a].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            }
            if (x->na) step = "cuMemSetAccess", r = REAL(r_set_access, "cuMemSetAccess")(x->va, x->size, rw, x->na);
            if (r == CUDA_SUCCESS) step = "copy";
            const struct valloc *v = &x->sv;
            if (r == CUDA_SUCCESS && !v->chunks && v->save) r = CU(cuMemcpyHtoD_v2, v->va, v->save, v->size);
            for (size_t o = 0; v->chunks && r == CUDA_SUCCESS && o < v->size; o += STAGE_SIZE) {
                size_t len = v->size - o < STAGE_SIZE ? v->size - o : STAGE_SIZE;
                const struct chunk *c = &v->chunks[o / STAGE_SIZE];
                if (!c->h[0] && !c->h[1]) { r = CU(cuMemsetD8_v2, v->va + o, 0, len); continue; }
                if (chunk_get(c, len) != 0) { r = CUDA_ERROR_FILE_NOT_FOUND; break; }
                r = CU(cuMemcpyHtoD_v2, v->va + o, stage, len);
            }
            if (r == CUDA_SUCCESS && ro) step = "cuMemSetAccess", r = REAL(r_set_access, "cuMemSetAccess")(x->va, x->size, x->acc, x->na);
        }
        pop_ctx(dev);
        if (r != CUDA_SUCCESS) {
            if (mapped) REAL(r_unmap, "cuMemUnmap")(x->va, x->size);
            if (nh) REAL(r_release, "cuMemRelease")(nh);
            /* Which call failed, on which device, granting access to which
             * locations: the error alone does not tell a refused peer
             * access from a bad address. */
            char accs[96] = "";
            for (int a = 0, o = 0; a < x->na && o < (int)sizeof(accs) - 12; a++)
                o += snprintf(accs + o, sizeof(accs) - o, "%s%d:%d/%d", a ? "," : "", (int)x->acc[a].location.type,
                              x->acc[a].location.id, (int)x->acc[a].flags);
            snprintf(reply, n, "err load shared allocation %#llx+%zu (%s on %s %d, handle types %#x, access [%s]): %s",
                     (unsigned long long)x->va, x->size, step,
                     p.location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA ? "host NUMA node"
                     : p.location.type == CU_MEM_LOCATION_TYPE_HOST ? "host" : "device",
                     p.location.id, (unsigned)p.requestedHandleTypes, accs, errstr(r));
            break;
        }
        x->nh = nh;
        host_mark(nh, x->host);  /* a remap of it is still one created at HOST */
        for (int l = 0; l < n_lmaps; l++)  /* by VA: unambiguous */
            if (lmaps[l].va == x->va && lmaps[l].size == x->size) {
                lmaps[l].h = nh;
                lmaps[l].app_rel = x->app_rel;
                lmaps[l].ours = x->app_rel;  /* nobody else releases it */
                lmaps[l].fresh = 1;
            }
        free(x->sv.save);
        free(x->sv.chunks);
        x->sv.save = NULL;
        x->sv.chunks = NULL;
        (*nx)++;
        *nb += x->size;
    }
    int done = i;  /* xdrops[0..done) are loaded */
    /* The new allocations take the old ones' place (as in replace_alloc).
     * Old handle values are free again and a new handle may reuse one, so
     * each reference is translated once, from its value before the load: a
     * retry after a partial load skips what that load already moved (loaded),
     * whose new value may equal a pending entry's old one. */
    for (int j = 0; j < n_mcbinds; j++)
        for (int k = 0; !mcbinds[j].loaded && k < done; k++)
            if (mcbinds[j].memh == xdrops[k].old) { mcbinds[j].memh = xdrops[k].nh; mcbinds[j].loaded = 1; break; }
    for (int j = 0; j < n_swaps; j++)
        for (int k = 0; !swaps[j].loaded && k < done; k++)
            if (swaps[j].cur_h == xdrops[k].old) {
                swaps[j].cur_h = xdrops[k].nh;
                swaps[j].loaded = 1;
                if (!swaps[j].ret && !xdrops[k].app_rel) xdrops[k].app_rel = -1;  /* the app's handle */
                break;
            }
    for (int k = 0; k < done; k++)  /* none yet: the app's handle is the old one */
        if (!xdrops[k].app_rel) PUSH(swaps, ((struct swap){ xdrops[k].old, xdrops[k].nh, 0, 1 }));
    /* Keep what is not loaded yet, for a retry. */
    if (done > 0) {
        memmove(xdrops, xdrops + done, (n_xdrops - done) * sizeof(*xdrops));
        n_xdrops -= done;
    }
    return r;
}

static CUresult w_free(CUdeviceptr va)
{
    pthread_mutex_lock(&mu);
    int i = 0;
    while (i < n_vallocs && vallocs[i].va != va) i++;
    if (i == n_vallocs) {
        pthread_mutex_unlock(&mu);
        return REAL(r_free, "cuMemFree_v2")(va);
    }
    struct valloc v = vallocs[i];
    DEL(vallocs, i);
    xreg_kill(v.va, v.size);
    pthread_mutex_unlock(&mu);
    CU(cuCtxSynchronize);  /* cuMemFree waits for work using it; cuMemUnmap does not */
    REAL(r_unmap, "cuMemUnmap")(v.va, v.size);
    REAL(r_release, "cuMemRelease")(v.h);
    return CU(cuMemAddressFree, v.va, v.size);
}

static CUresult w_ipc_get(CUipcMemHandle *out, CUdeviceptr p)
{
    struct wc_ipc w = { .magic = IPC_MAGIC, .pid = getpid() };
    pthread_mutex_lock(&mu);
    for (int i = 0; i < n_vallocs && !w.size; i++)
        if (p >= vallocs[i].va && p < vallocs[i].va + vallocs[i].size) {
            w.base = vallocs[i].va;
            w.size = vallocs[i].size;
            w.key = xreg_id(vallocs[i].va, vallocs[i].h);  /* same id for the same allocation */
        }
    pthread_mutex_unlock(&mu);
    if (!w.size) {
        int legacy = 0;
        CUdeviceptr base = 0;
        size_t size = 0;
        if (CU(cuPointerGetAttribute, &legacy, CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE, p) != CUDA_SUCCESS ||
            !legacy || CU(cuMemGetAddressRange, &base, &size, p) != CUDA_SUCCESS)
            return REAL(r_ipc_get, "cuIpcGetMemHandle")(out, p);
        w.base = base;
        w.size = size;
        w.lazy = 1;
        if (getenv("NVSNAP_GPUSHARE_DEBUG")) logf_("IPC get %#llx+%zu: lazy (legacy memory)", (unsigned long long)base, size);
    }
    start_ctl();
    memset(out, 0, sizeof(*out));
    memcpy(out, &w, sizeof(w));
    return CUDA_SUCCESS;
}

static CUresult w_ipc_open(CUdeviceptr *out, CUipcMemHandle hd, unsigned flags)
{
    struct wc_ipc w;
    memcpy(&w, &hd, sizeof(w));
    if (w.magic != IPC_MAGIC) {
        CUresult r = REAL(r_ipc_open, "cuIpcOpenMemHandle_v2")(out, hd, flags);
        if (r == CUDA_SUCCESS) __atomic_add_fetch(&n_legacy, 1, __ATOMIC_SEQ_CST);
        return r;
    }
    start_ctl();
    char req[64], rep[256] = "";
    int fd = -1;
    if (w.lazy) {
        CUipcMemHandle lh;
        snprintf(req, sizeof(req), "ipcget %llu", (unsigned long long)w.base);
        if (w.pid == getpid() || request(w.pid, req, -1, rep, sizeof(rep), NULL) < 0 || strncmp(rep, "ok ", 3) ||
            hex_decode(rep + 3, (unsigned char *)lh.reserved, sizeof(lh.reserved)) < 0) {
            logf_("IPC open: legacy export from pid %d failed: %s", w.pid, w.pid == getpid() ? "own handle" : rep);
            return CUDA_ERROR_INVALID_HANDLE;
        }
        CUresult r = REAL(r_ipc_open, "cuIpcOpenMemHandle_v2")(out, lh, flags);
        if (r == CUDA_SUCCESS) __atomic_add_fetch(&n_legacy, 1, __ATOMIC_SEQ_CST);
        return r;
    }
    snprintf(req, sizeof(req), "export %llu", (unsigned long long)w.key);
    if (request(w.pid, req, -1, rep, sizeof(rep), &fd) < 0 || fd < 0) {
        logf_("IPC open: export from pid %d failed: %s", w.pid, fd < 0 ? rep : strerror(errno));
        return CUDA_ERROR_INVALID_HANDLE;
    }
    CUmemGenericAllocationHandle h;
    CUresult r = REAL(r_import, "cuMemImportFromShareableHandle")(&h, (void *)(uintptr_t)fd,
                                                                CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    close(fd);
    if (r != CUDA_SUCCESS) return r;
    CUdevice dev;
    CUdeviceptr va = 0;
    CUmemAccessDesc a[MAX_DEV + 1];
    int na;
    if ((r = CU(cuCtxGetDevice, &dev)) != CUDA_SUCCESS) goto release;
    pthread_mutex_lock(&mu);
    na = valloc_access(dev, a);  /* opened in this context: its peers have access too */
    pthread_mutex_unlock(&mu);
    if (na > MAX_ACC) na = MAX_ACC;
    if ((r = CU(cuMemAddressReserve, &va, w.size, 0, 0, 0)) != CUDA_SUCCESS) goto release;
    if ((r = REAL(r_map, "cuMemMap")(va, w.size, 0, h, 0)) != CUDA_SUCCESS) goto free_va;
    if ((r = REAL(r_set_access, "cuMemSetAccess")(va, w.size, a, na)) != CUDA_SUCCESS) {
        REAL(r_unmap, "cuMemUnmap")(va, w.size);
        goto free_va;
    }
    pthread_mutex_lock(&mu);
    /* The mapping holds the memory: track it as released by the app. */
    PUSH(imps, ((struct imp){ .app_h = h, .cur_h = h, .peer = w.pid, .key = w.key, .app_released = 1 }));
    struct map m = { .va = va, .size = w.size, .imp = n_imps - 1, .ipc = 1, .nacc = na };
    memcpy(m.acc, a, na * sizeof(*a));
    PUSH(maps, m);
    pthread_mutex_unlock(&mu);
    REAL(r_release, "cuMemRelease")(h);
    *out = va;
    return CUDA_SUCCESS;
free_va:
    CU(cuMemAddressFree, va, w.size);
release:
    REAL(r_release, "cuMemRelease")(h);
    return r;
}

static CUresult w_ipc_close(CUdeviceptr va)
{
    size_t size = 0;
    int gone = 0;
    pthread_mutex_lock(&mu);
    for (int i = n_maps - 1; i >= 0; i--)
        if (maps[i].ipc && maps[i].va == va) {
            size = maps[i].size;
            if ((gone = maps[i].gone)) DEL(maps, i);
        }
    pthread_mutex_unlock(&mu);
    if (gone) return CU(cuMemAddressFree, va, size);
    if (!size) {
        CUresult r = REAL(r_ipc_close, "cuIpcCloseMemHandle")(va);
        if (r == CUDA_SUCCESS) __atomic_sub_fetch(&n_legacy, 1, __ATOMIC_SEQ_CST);
        return r;
    }
    CU(cuCtxSynchronize);
    CUresult r = w_unmap(va, size);
    return r == CUDA_SUCCESS ? CU(cuMemAddressFree, va, size) : r;
}

/* Fabric handles (IMEX). A restored process may not use them, and the
 * driver (610) will not export memory created fabric-capable once the
 * process is restored, so its peers cannot re-import it. With an IMEX
 * channel, NCCL, PyTorch and FlashInfer create such memory even on one
 * node, where POSIX fds would do. So unless NVSNAP_GPUSHARE_FABRIC=1, the
 * shim hides fabric support: the device attribute reads 0 and fabric
 * creates fail as without an IMEX channel (NOT_PERMITTED), and those
 * libraries fall back to POSIX fds. Multi-node NVLink needs fabric
 * handles: set NVSNAP_GPUSHARE_FABRIC=1 there (not checkpointable). */
static int fabric_hidden(void)
{
    static int hidden = -1;
    if (hidden < 0) {
        const char *e = getenv("NVSNAP_GPUSHARE_FABRIC");
        hidden = !(e && !strcmp(e, "1"));
        if (hidden) logf_("hiding fabric handle support (NVSNAP_GPUSHARE_FABRIC=1 keeps it)");
    }
    return hidden;
}

static __typeof__(&cuDeviceGetAttribute) r_dev_attr;

static CUresult w_dev_attr(int *v, CUdevice_attribute a, CUdevice dev)
{
    CUresult r = REAL(r_dev_attr, "cuDeviceGetAttribute")(v, a, dev);
    if (r == CUDA_SUCCESS && a == CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED && fabric_hidden()) *v = 0;
    return r;
}

/* With NVSNAP_GPUSHARE_FABRIC=1, memory shared as fabric handles can also be
 * exported as a POSIX fd: a restored process may not use fabric handles,
 * and its peers re-import it as an fd instead (see refetch). */

static CUresult mem_create(CUmemGenericAllocationHandle *h, size_t size, const CUmemAllocationProp *p,
                           unsigned long long flags)
{
    if ((p->requestedHandleTypes & CU_MEM_HANDLE_TYPE_FABRIC) && fabric_hidden()) return CUDA_ERROR_NOT_PERMITTED;
    CUmemAllocationProp q = *p;
    if (q.requestedHandleTypes & CU_MEM_HANDLE_TYPE_FABRIC)
        q.requestedHandleTypes |= CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    CUresult r = REAL(r_mem_create, "cuMemCreate")(h, size, &q, flags);
    if (r != CUDA_SUCCESS && q.requestedHandleTypes != p->requestedHandleTypes) {
        logf_("cuMemCreate(%zu, loc %d/%d, handles %#x, rdma %d, comp %d) with fds too: %s", size,
              p->location.type, p->location.id, p->requestedHandleTypes, p->allocFlags.gpuDirectRDMACapable,
              p->allocFlags.compressionType, errstr(r));
        r = REAL(r_mem_create, "cuMemCreate")(h, size, p, flags);
    }
    if (r != CUDA_SUCCESS) return r;
    pthread_mutex_lock(&mu);
    rtn_new(*h);
    host_mark(*h, p->location.type == CU_MEM_LOCATION_TYPE_HOST);
    CUmemGenericAllocationHandle v = app_value(*h);
    if (v != *h) PUSH(swaps, ((struct swap){ v, *h, 0, 0 }));
    *h = v;
    pthread_mutex_unlock(&mu);
    return r;
}

/* In the memory gate, as w_alloc. */
static CUresult w_mem_create(CUmemGenericAllocationHandle *h, size_t size, const CUmemAllocationProp *p,
                             unsigned long long flags)
{
    gate_enter(&mgate);
    CUresult r = mem_create(h, size, p, flags);
    gate_exit(&mgate);
    return r;
}

/* ── Multicast (NVLS) ────────────────────────────────────────────────── */

static CUresult w_mc_create(CUmemGenericAllocationHandle *h, const CUmulticastObjectProp *p)
{
    if ((p->handleTypes & CU_MEM_HANDLE_TYPE_FABRIC) && fabric_hidden()) return CUDA_ERROR_NOT_PERMITTED;
    CUmulticastObjectProp q = *p;
    if (q.handleTypes & CU_MEM_HANDLE_TYPE_FABRIC) q.handleTypes |= CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    CUresult r = REAL(r_mc_create, "cuMulticastCreate")(h, &q);
    if (r != CUDA_SUCCESS && q.handleTypes != p->handleTypes) r = REAL(r_mc_create, "cuMulticastCreate")(h, (q = *p, &q));
    if (r != CUDA_SUCCESS) return r;
    pthread_mutex_lock(&mu);
    CUmemGenericAllocationHandle v = app_value(*h);
    PUSH(mcs, ((struct mcobj){ .app_h = v, .cur_h = *h, .prop = q, .creator = 1, .key = next_id++ }));
    *h = v;
    pthread_mutex_unlock(&mu);
    return r;
}

/* An import whose exporter was not found is not known to be a multicast
 * object until the app joins or binds it: a fabric handle from another
 * node, or an fd imported before its creator registered the export (seen
 * with vLLM 0.31 at TP=2). Track it as one from then on (mu held). */
static int imp_to_mc(CUmemGenericAllocationHandle h)
{
    int i = find_imp(h);
    if (i < 0 || imps[i].peer) return -1;
    for (int j = 0; j < n_maps; j++)
        if (maps[j].imp == i) return -1;
    PUSH(mcs, ((struct mcobj){ .app_h = imps[i].app_h, .cur_h = imps[i].cur_h, .fab = imps[i].fab,
                               .fh = imps[i].fh, .ufd = imps[i].ufd }));
    imps[i].ufd = 0;  /* the multicast object's now */
    imps[i].app_h = imps[i].cur_h = 0;  /* no longer an import */
    imps[i].app_released = 1;
    return n_mcs - 1;
}

static CUresult w_mc_add(CUmemGenericAllocationHandle h, CUdevice dev)
{
    pthread_mutex_lock(&mu);
    int m = find_mc(h);
    if (m < 0) m = imp_to_mc(h);
    if (m >= 0) h = mcs[m].cur_h;
    CUresult r = REAL(r_mc_add, "cuMulticastAddDevice")(h, dev);
    if (r == CUDA_SUCCESS && m >= 0 && mcs[m].ndev < MAX_DEV) mcs[m].devs[mcs[m].ndev++] = dev;
    pthread_mutex_unlock(&mu);
    return r;
}

/* Binding blocks until every device has joined: not under mu, which the
 * control thread needs to serve the peers' exports. */
static CUresult mc_bind(CUmemGenericAllocationHandle mch, size_t mcoff, CUmemGenericAllocationHandle memh,
                        size_t memoff, CUdeviceptr addr, size_t size, unsigned long long flags)
{
    pthread_mutex_lock(&mu);
    int m = find_mc(mch);
    if (m < 0) m = imp_to_mc(mch);
    if (m >= 0) mch = mcs[m].cur_h;
    if (memh) memh = own_h(memh);
    pthread_mutex_unlock(&mu);
    CUresult r = memh ? REAL(r_mc_bind_mem, "cuMulticastBindMem")(mch, mcoff, memh, memoff, size, flags)
                      : REAL(r_mc_bind_addr, "cuMulticastBindAddr")(mch, mcoff, addr, size, flags);
    if (r != CUDA_SUCCESS || m < 0) return r;
    int dev = -1;
    if (memh) {
        CUmemAllocationProp p;
        if (CU(cuMemGetAllocationPropertiesFromHandle, &p, memh) == CUDA_SUCCESS) dev = p.location.id;
    } else {
        CU(cuPointerGetAttribute, &dev, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, addr);
    }
    pthread_mutex_lock(&mu);
    PUSH(mcbinds, ((struct mcbind){ .mc = m, .dev = dev, .mcoff = mcoff, .size = size, .flags = flags,
                                    .memh = memh, .memoff = memoff, .addr = addr }));
    pthread_mutex_unlock(&mu);
    return r;
}

static CUresult w_mc_bind_mem(CUmemGenericAllocationHandle mch, size_t mcoff, CUmemGenericAllocationHandle memh,
                              size_t memoff, size_t size, unsigned long long flags)
{
    return mc_bind(mch, mcoff, memh, memoff, 0, size, flags);
}

static CUresult w_mc_bind_addr(CUmemGenericAllocationHandle mch, size_t mcoff, CUdeviceptr addr, size_t size,
                               unsigned long long flags)
{
    return mc_bind(mch, mcoff, 0, 0, addr, size, flags);
}

static CUresult w_mc_unbind(CUmemGenericAllocationHandle mch, CUdevice dev, size_t mcoff, size_t size)
{
    pthread_mutex_lock(&mu);
    int m = find_mc(mch);
    if (m >= 0) mch = mcs[m].cur_h;
    CUresult r = REAL(r_mc_unbind, "cuMulticastUnbind")(mch, dev, mcoff, size);
    for (int i = n_mcbinds - 1; r == CUDA_SUCCESS && i >= 0; i--)
        if (mcbinds[i].mc == m && mcbinds[i].dev == dev && mcbinds[i].mcoff >= mcoff && mcbinds[i].mcoff < mcoff + size)
            DEL(mcbinds, i);
    pthread_mutex_unlock(&mu);
    return r;
}

/* ── Host memory ─────────────────────────────────────────────────────── */

/* On Grace (driver 580) the driver restores no page-locked host memory
 * (cuMemHostAlloc, cuMemHostRegister: NOT_SUPPORTED). Its contents are
 * ordinary process memory, so "release" unregisters every buffer and
 * "remap" registers it again; the device pointer stays the same. Memory
 * from cuMemHostAlloc is the driver's and cannot be re-registered, so it
 * is allocated here instead (anonymous memory, then registered). */
static __typeof__(&cuMemHostAlloc) r_host_alloc;

static CUresult w_host_alloc(void **pp, size_t size, unsigned flags)
{
    size_t pg = sysconf(_SC_PAGESIZE), len = (size + pg - 1) / pg * pg;
    void *p = mmap(NULL, len ? len : pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return CUDA_ERROR_OUT_OF_MEMORY;
    /* WRITECOMBINED has no register equivalent; it only affects speed. */
    unsigned rf = (flags & CU_MEMHOSTALLOC_PORTABLE ? CU_MEMHOSTREGISTER_PORTABLE : 0) |
                  (flags & CU_MEMHOSTALLOC_DEVICEMAP ? CU_MEMHOSTREGISTER_DEVICEMAP : 0);
    pthread_mutex_lock(&mu);
    CUresult r = REAL(r_host_reg, "cuMemHostRegister_v2")(p, len ? len : pg, rf);
    if (r == CUDA_SUCCESS) PUSH(hregs, ((struct hreg){ p, len ? len : pg, rf, 1, 0, 0 }));
    pthread_mutex_unlock(&mu);
    if (r != CUDA_SUCCESS) { munmap(p, len ? len : pg); return r; }
    start_ctl();  /* "release" must reach every process with host memory */
    *pp = p;
    return CUDA_SUCCESS;
}

static CUresult w_alloc_host(void **pp, size_t size) { return w_host_alloc(pp, size, 0); }

static CUresult w_free_host(void *p)
{
    pthread_mutex_lock(&mu);
    int i = 0;
    while (i < n_hregs && !(hregs[i].owned && hregs[i].p == p)) i++;
    if (i == n_hregs) {
        pthread_mutex_unlock(&mu);
        return REAL(r_free_host, "cuMemFreeHost")(p);
    }
    struct hreg h = hregs[i];
    DEL(hregs, i);
    CUresult r = REAL(r_host_unreg, "cuMemHostUnregister")(p);
    pthread_mutex_unlock(&mu);
    munmap(h.p, h.size);
    return r;
}

static CUresult w_host_reg(void *p, size_t size, unsigned flags)
{
    pthread_mutex_lock(&mu);
    CUresult r = REAL(r_host_reg, "cuMemHostRegister_v2")(p, size, flags);
    if (r == CUDA_SUCCESS) PUSH(hregs, ((struct hreg){ p, size, flags, 0, 0, 0 }));
    pthread_mutex_unlock(&mu);
    if (r == CUDA_SUCCESS) start_ctl();
    return r;
}

static CUresult w_host_unreg(void *p)
{
    pthread_mutex_lock(&mu);
    CUresult r = REAL(r_host_unreg, "cuMemHostUnregister")(p);
    if (r == CUDA_SUCCESS)
        for (int i = 0; i < n_hregs; i++)
            if (!hregs[i].owned && hregs[i].p == p) { DEL(hregs, i); break; }
    pthread_mutex_unlock(&mu);
    return r;
}

/* cuCtxEnablePeerAccess gives the current context access to the cuMemAlloc
 * memory of peer's, present and future; ours is cuMem memory, which needs
 * cuMemSetAccess per allocation: grant (or revoke) it here, and on every
 * allocation and re-creation after (valloc_access). Memory opened through
 * CUDA IPC belongs to the opening context, as with the driver's own. */
static __typeof__(&cuCtxEnablePeerAccess) r_peer_on;
static __typeof__(&cuCtxDisablePeerAccess) r_peer_off;

static CUresult peer_access(CUcontext peer, int on)
{
    CUdevice me, owner;
    CUcontext c;
    CUresult r = CU(cuCtxGetDevice, &me);
    if (r != CUDA_SUCCESS || (r = CU(cuCtxPushCurrent, peer)) != CUDA_SUCCESS) return r;
    r = CU(cuCtxGetDevice, &owner);
    CU(cuCtxPopCurrent, &c);
    if (r != CUDA_SUCCESS) return r;
    if (me >= MAX_DEV || owner >= MAX_DEV) {
        logf_("peer access between devices %d and %d: more than %d devices", me, owner, MAX_DEV);
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    CUmemAccessDesc a = rw_on(me);
    if (!on) a.flags = CU_MEM_ACCESS_FLAGS_PROT_NONE;
    pthread_mutex_lock(&mu);
    peer_acc[owner][me] = on;
    for (int i = 0; r == CUDA_SUCCESS && i < n_vallocs; i++)
        if (vallocs[i].dev == owner && !vallocs[i].dropped)
            r = REAL(r_set_access, "cuMemSetAccess")(vallocs[i].va, vallocs[i].size, &a, 1);
    for (int i = 0; r == CUDA_SUCCESS && i < n_maps; i++) {
        struct map *m = &maps[i];
        if (!m->ipc || m->gone || m->acc[0].location.id != owner) continue;
        acc_merge(m, &a, 1);
        if (!imps[m->imp].released) r = REAL(r_set_access, "cuMemSetAccess")(m->va, m->size, &a, 1);
    }
    pthread_mutex_unlock(&mu);
    if (r != CUDA_SUCCESS) logf_("peer access %d -> %d: cuMemSetAccess: %s", me, owner, errstr(r));
    return r;
}

static CUresult w_peer_on(CUcontext peer, unsigned flags)
{
    CUresult r = REAL(r_peer_on, "cuCtxEnablePeerAccess")(peer, flags);
    return r == CUDA_SUCCESS ? peer_access(peer, 1) : r;
}

static CUresult w_peer_off(CUcontext peer)
{
    CUresult r = REAL(r_peer_off, "cuCtxDisablePeerAccess")(peer);
    return r == CUDA_SUCCESS ? peer_access(peer, 0) : r;
}

/* Gated launches. Each has a default-stream and a per-thread-stream
 * (_ptsz) entry point, which cuGetProcAddress returns under one name. */
#define GATED_G(g, name, params, args) \
    static CUresult (*r_##name) params, (*r_##name##_ptsz) params; \
    static CUresult w_##name params \
    { gate_enter(&g); CUresult r_ = REAL(r_##name, #name) args; gate_exit(&g); return r_; } \
    static CUresult w_##name##_ptsz params \
    { gate_enter(&g); CUresult r_ = REAL(r_##name##_ptsz, #name "_ptsz") args; gate_exit(&g); return r_; }
#define GATED(name, params, args) GATED_G(lgate, name, params, args)
#define GATED_M(name, params, args) GATED_G(mgate, name, params, args)

GATED(cuLaunchKernel, (CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
      unsigned bz, unsigned sh, CUstream st, void **p, void **x), (f, gx, gy, gz, bx, by, bz, sh, st, p, x))
GATED(cuLaunchKernelEx, (const CUlaunchConfig *c, CUfunction f, void **p, void **x), (c, f, p, x))
GATED(cuLaunchCooperativeKernel, (CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
      unsigned by, unsigned bz, unsigned sh, CUstream st, void **p), (f, gx, gy, gz, bx, by, bz, sh, st, p))
GATED(cuGraphLaunch, (CUgraphExec g, CUstream st), (g, st))

/* Copies, memsets and stream memory operations wait in the memory gate: an
 * app thread past the drain must not touch memory "release" is freeing. The
 * synchronous ones have a per-thread-default-stream (_ptds) entry point. */
#define GATED_DS(name, params, args) \
    static CUresult (*r_##name) params, (*r_##name##_ptds) params; \
    static CUresult w_##name params \
    { gate_enter(&mgate); CUresult r_ = REAL(r_##name, #name) args; gate_exit(&mgate); return r_; } \
    static CUresult w_##name##_ptds params \
    { gate_enter(&mgate); CUresult r_ = REAL(r_##name##_ptds, #name "_ptds") args; gate_exit(&mgate); return r_; }

GATED_DS(cuMemcpy, (CUdeviceptr d, CUdeviceptr s, size_t n), (d, s, n))
GATED_DS(cuMemcpyPeer, (CUdeviceptr d, CUcontext dc, CUdeviceptr s, CUcontext sc, size_t n), (d, dc, s, sc, n))
GATED_DS(cuMemcpyHtoD_v2, (CUdeviceptr d, const void *s, size_t n), (d, s, n))
GATED_DS(cuMemcpyDtoH_v2, (void *d, CUdeviceptr s, size_t n), (d, s, n))
GATED_DS(cuMemcpyDtoD_v2, (CUdeviceptr d, CUdeviceptr s, size_t n), (d, s, n))
GATED_DS(cuMemcpy2D_v2, (const CUDA_MEMCPY2D *c), (c))
GATED_DS(cuMemcpy2DUnaligned_v2, (const CUDA_MEMCPY2D *c), (c))
GATED_DS(cuMemcpy3D_v2, (const CUDA_MEMCPY3D *c), (c))
GATED_DS(cuMemcpy3DPeer, (const CUDA_MEMCPY3D_PEER *c), (c))
GATED_DS(cuMemsetD8_v2, (CUdeviceptr d, unsigned char v, size_t n), (d, v, n))
GATED_DS(cuMemsetD16_v2, (CUdeviceptr d, unsigned short v, size_t n), (d, v, n))
GATED_DS(cuMemsetD32_v2, (CUdeviceptr d, unsigned int v, size_t n), (d, v, n))
GATED_DS(cuMemsetD2D8_v2, (CUdeviceptr d, size_t p, unsigned char v, size_t w, size_t h), (d, p, v, w, h))
GATED_DS(cuMemsetD2D16_v2, (CUdeviceptr d, size_t p, unsigned short v, size_t w, size_t h), (d, p, v, w, h))
GATED_DS(cuMemsetD2D32_v2, (CUdeviceptr d, size_t p, unsigned int v, size_t w, size_t h), (d, p, v, w, h))
GATED_M(cuMemcpyAsync, (CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st), (d, s, n, st))
GATED_M(cuMemcpyPeerAsync, (CUdeviceptr d, CUcontext dc, CUdeviceptr s, CUcontext sc, size_t n, CUstream st),
      (d, dc, s, sc, n, st))
GATED_M(cuMemcpyHtoDAsync_v2, (CUdeviceptr d, const void *s, size_t n, CUstream st), (d, s, n, st))
GATED_M(cuMemcpyDtoHAsync_v2, (void *d, CUdeviceptr s, size_t n, CUstream st), (d, s, n, st))
GATED_M(cuMemcpyDtoDAsync_v2, (CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st), (d, s, n, st))
GATED_M(cuMemcpy2DAsync_v2, (const CUDA_MEMCPY2D *c, CUstream st), (c, st))
GATED_M(cuMemcpy3DAsync_v2, (const CUDA_MEMCPY3D *c, CUstream st), (c, st))
GATED_M(cuMemcpy3DPeerAsync, (const CUDA_MEMCPY3D_PEER *c, CUstream st), (c, st))
GATED_M(cuMemsetD8Async, (CUdeviceptr d, unsigned char v, size_t n, CUstream st), (d, v, n, st))
GATED_M(cuMemsetD16Async, (CUdeviceptr d, unsigned short v, size_t n, CUstream st), (d, v, n, st))
GATED_M(cuMemsetD32Async, (CUdeviceptr d, unsigned int v, size_t n, CUstream st), (d, v, n, st))
GATED_M(cuMemsetD2D8Async, (CUdeviceptr d, size_t p, unsigned char v, size_t w, size_t h, CUstream st),
      (d, p, v, w, h, st))
GATED_M(cuMemsetD2D16Async, (CUdeviceptr d, size_t p, unsigned short v, size_t w, size_t h, CUstream st),
      (d, p, v, w, h, st))
GATED_M(cuMemsetD2D32Async, (CUdeviceptr d, size_t p, unsigned int v, size_t w, size_t h, CUstream st),
      (d, p, v, w, h, st))
GATED_M(cuStreamWriteValue32_v2, (CUstream st, CUdeviceptr a, cuuint32_t v, unsigned f), (st, a, v, f))
GATED_M(cuStreamWriteValue64_v2, (CUstream st, CUdeviceptr a, cuuint64_t v, unsigned f), (st, a, v, f))
GATED_M(cuStreamWaitValue32_v2, (CUstream st, CUdeviceptr a, cuuint32_t v, unsigned f), (st, a, v, f))
GATED_M(cuStreamWaitValue64_v2, (CUstream st, CUdeviceptr a, cuuint64_t v, unsigned f), (st, a, v, f))
GATED_M(cuStreamBatchMemOp_v2, (CUstream st, unsigned n, CUstreamBatchMemOpParams *p, unsigned f), (st, n, p, f))
GATED_M(cuLaunchHostFunc, (CUstream st, CUhostFn fn, void *u), (st, fn, u))
/* Batched copies (vLLM's KV block copies), managed-memory prefetches and
 * stream-ordered allocations (flashinfer's top-k, PyTorch's cudaMallocAsync
 * backend). cuda.h maps cuMemcpyBatchAsync and cuMemPrefetchAsync to _v2:
 * GATED_G keeps the names of the CUDA 12 versions unexpanded. */
GATED_G(mgate, cuMemcpyBatchAsync, (CUdeviceptr *d, CUdeviceptr *s, size_t *n, size_t c, CUmemcpyAttributes *a,
        size_t *ai, size_t na, size_t *fail, CUstream st), (d, s, n, c, a, ai, na, fail, st))
GATED_M(cuMemcpyBatchAsync_v2, (CUdeviceptr *d, CUdeviceptr *s, size_t *n, size_t c, CUmemcpyAttributes *a,
        size_t *ai, size_t na, CUstream st), (d, s, n, c, a, ai, na, st))
GATED_G(mgate, cuMemPrefetchAsync, (CUdeviceptr p, size_t n, CUdevice dev, CUstream st), (p, n, dev, st))
GATED_M(cuMemPrefetchAsync_v2, (CUdeviceptr p, size_t n, CUmemLocation l, unsigned f, CUstream st), (p, n, l, f, st))
GATED_M(cuMemAllocAsync, (CUdeviceptr *p, size_t n, CUstream st), (p, n, st))
GATED_M(cuMemAllocFromPoolAsync, (CUdeviceptr *p, size_t n, CUmemoryPool pool, CUstream st), (p, n, pool, st))
GATED_M(cuMemFreeAsync, (CUdeviceptr p, CUstream st), (p, st))

static void *wrapper_for(const char *name, void *real, int ver, cuuint64_t flags);

/* A process that uses the GPU but allocates nothing itself (vLLM's engine
 * core at TP > 1: its workers own the GPU memory) still needs a control
 * socket for "nixl", which runs in its Python. Every CUDA user looks up
 * driver entry points first. Only with NVSNAP_GPUSHARE_CTL_ON_CUDA_USE=1
 * (set for workloads opted in to nixl): with a socket, such a process takes
 * part in every suspend (hold, quiesce, release, load), where it is
 * otherwise skipped. */
static void ctl_on_cuda_use(void)
{
    static pid_t tried;  /* once per process: a failure is logged once */
    static int on = -1;
    if (on < 0) { const char *e = getenv("NVSNAP_GPUSHARE_CTL_ON_CUDA_USE"); on = e && *e == '1'; }
    pid_t me = getpid();
    if (on && __atomic_exchange_n(&tried, me, __ATOMIC_RELAXED) != me) start_ctl();
}

static CUresult w_gpa2(const char *sym, void **pfn, int ver, cuuint64_t flags,
                       CUdriverProcAddressQueryResult *st)
{
    CUresult r = REAL(r_gpa2, "cuGetProcAddress_v2")(sym, pfn, ver, flags, st);
    if (r == CUDA_SUCCESS && *pfn) *pfn = wrapper_for(sym, *pfn, ver, flags);
    ctl_on_cuda_use();
    return r;
}

static CUresult w_gpa1(const char *sym, void **pfn, int ver, cuuint64_t flags)
{
    CUresult r = REAL(r_gpa1, "cuGetProcAddress")(sym, pfn, ver, flags);
    if (r == CUDA_SUCCESS && *pfn) *pfn = wrapper_for(sym, *pfn, ver, flags);
    ctl_on_cuda_use();
    return r;
}

static const struct { const char *name; void *wrapper; void **real; } hooks[] = {
    { "cuMemMap", w_map, (void **)&r_map },
    { "cuMemUnmap", w_unmap, (void **)&r_unmap },
    { "cuMemRelease", w_release, (void **)&r_release },
    { "cuMemSetAccess", w_set_access, (void **)&r_set_access },
    { "cuMemImportFromShareableHandle", w_import, (void **)&r_import },
    { "cuMemExportToShareableHandle", w_export, (void **)&r_export },
    { "cuGetProcAddress_v2", w_gpa2, (void **)&r_gpa2 },
    { "cuGetProcAddress", w_gpa1, (void **)&r_gpa1 },
    { "cuMemRetainAllocationHandle", w_retain, (void **)&r_retain },
    { "cuMemGetAllocationPropertiesFromHandle", w_props, (void **)&r_props },
    { "cuMemAlloc_v2", w_alloc, (void **)&r_alloc },
    { "cuMemFree_v2", w_free, (void **)&r_free },
    { "cuIpcGetMemHandle", w_ipc_get, (void **)&r_ipc_get },
    { "cuIpcOpenMemHandle_v2", w_ipc_open, (void **)&r_ipc_open },
    { "cuIpcCloseMemHandle", w_ipc_close, (void **)&r_ipc_close },
    { "cuMemHostAlloc", w_host_alloc, (void **)&r_host_alloc },
    { "cuMemAllocHost_v2", w_alloc_host, (void **)&r_alloc_host },
    { "cuMemFreeHost", w_free_host, (void **)&r_free_host },
    { "cuMemHostRegister_v2", w_host_reg, (void **)&r_host_reg },
    { "cuMemHostUnregister", w_host_unreg, (void **)&r_host_unreg },
    { "cuMemCreate", w_mem_create, (void **)&r_mem_create },
    { "cuDeviceGetAttribute", w_dev_attr, (void **)&r_dev_attr },
    { "cuMulticastCreate", w_mc_create, (void **)&r_mc_create },
    { "cuMulticastAddDevice", w_mc_add, (void **)&r_mc_add },
    { "cuMulticastBindMem", w_mc_bind_mem, (void **)&r_mc_bind_mem },
    { "cuMulticastBindAddr", w_mc_bind_addr, (void **)&r_mc_bind_addr },
    { "cuMulticastUnbind", w_mc_unbind, (void **)&r_mc_unbind },
    { "cuCtxEnablePeerAccess", w_peer_on, (void **)&r_peer_on },
    { "cuCtxDisablePeerAccess", w_peer_off, (void **)&r_peer_off },
#define G(name) { #name, w_##name, (void **)&r_##name }, { #name "_ptsz", w_##name##_ptsz, (void **)&r_##name##_ptsz }
#define GD(name) { #name, w_##name, (void **)&r_##name }, { #name "_ptds", w_##name##_ptds, (void **)&r_##name##_ptds }
    G(cuLaunchKernel), G(cuLaunchKernelEx), G(cuLaunchCooperativeKernel), G(cuGraphLaunch),
    GD(cuMemcpy), GD(cuMemcpyPeer), GD(cuMemcpyHtoD_v2), GD(cuMemcpyDtoH_v2), GD(cuMemcpyDtoD_v2),
    GD(cuMemcpy2D_v2), GD(cuMemcpy2DUnaligned_v2), GD(cuMemcpy3D_v2), GD(cuMemcpy3DPeer),
    GD(cuMemsetD8_v2), GD(cuMemsetD16_v2), GD(cuMemsetD32_v2),
    GD(cuMemsetD2D8_v2), GD(cuMemsetD2D16_v2), GD(cuMemsetD2D32_v2),
    G(cuMemcpyAsync), G(cuMemcpyPeerAsync), G(cuMemcpyHtoDAsync_v2), G(cuMemcpyDtoHAsync_v2),
    G(cuMemcpyDtoDAsync_v2), G(cuMemcpy2DAsync_v2), G(cuMemcpy3DAsync_v2), G(cuMemcpy3DPeerAsync),
    G(cuMemsetD8Async), G(cuMemsetD16Async), G(cuMemsetD32Async),
    G(cuMemsetD2D8Async), G(cuMemsetD2D16Async), G(cuMemsetD2D32Async),
    G(cuStreamWriteValue32_v2), G(cuStreamWriteValue64_v2), G(cuStreamWaitValue32_v2),
    G(cuStreamWaitValue64_v2), G(cuStreamBatchMemOp_v2), G(cuLaunchHostFunc),
    G(cuMemcpyBatchAsync), G(cuMemcpyBatchAsync_v2), G(cuMemPrefetchAsync), G(cuMemPrefetchAsync_v2),
    G(cuMemAllocAsync), G(cuMemAllocFromPoolAsync), G(cuMemFreeAsync),
#undef GD
#undef G
};

static void *bind_hook(size_t i, void *real)
{
    if (real == hooks[i].wrapper) return real;
    if (!*hooks[i].real) *hooks[i].real = real;
    return hooks[i].wrapper;
}

/* Entry points whose unversioned name means another function, with other
 * parameters, from a CUDA version on (cudaTypedefs.h): CUDA 13 dropped
 * cuMemcpyBatchAsync's failIdx; 12.2 gave cuMemPrefetchAsync a location. */
static const struct { const char *name; int ver; } v2_from[] = {
    { "cuMemcpyBatchAsync", 13000 },
    { "cuMemPrefetchAsync", 12020 },
};

static int hook_named(const char *name)
{
    for (size_t i = 0; i < sizeof(hooks) / sizeof(hooks[0]); i++)
        if (!strcmp(hooks[i].name, name)) return i;
    return -1;
}

/* cuGetProcAddress takes unversioned names and returns the current
 * version ("cuMemAlloc" → cuMemAlloc_v2), or the _ptsz/_ptds variant for
 * per-thread default streams: match the hook by the function returned.
 * A function at an address no hooked name exports gets the hook of what
 * the lookup asked for (ver, flags; ver 0: dlsym, the exact name): never
 * the exact name's by default, whose parameters may differ. */
static void *wrapper_for(const char *name, void *real, int ver, cuuint64_t flags)
{
    size_t len = strlen(name);
    int exact = -1;
    for (size_t i = 0; i < sizeof(hooks) / sizeof(hooks[0]); i++) {
        if (strncmp(hooks[i].name, name, len)) continue;
        const char *suf = hooks[i].name + len;
        if (!*suf) exact = i;
        else if ((!strcmp(suf, "_v2") || !strcmp(suf, "_ptsz") || !strcmp(suf, "_ptds") ||
                  !strcmp(suf, "_v2_ptsz") || !strcmp(suf, "_v2_ptds")) && real == cuda_sym(hooks[i].name))
            return bind_hook(i, real);
    }
    if (!ver || real == cuda_sym(name)) return exact >= 0 ? bind_hook(exact, real) : real;
    /* The version: _v2 where the name changed meaning at ver, or where only
     * a _v2 is hooked ("cuMemcpyHtoD" has meant cuMemcpyHtoD_v2 since CUDA
     * 3.2); then the per-thread variant if asked for. */
    int v2 = exact < 0;
    for (size_t i = 0; i < sizeof(v2_from) / sizeof(v2_from[0]); i++)
        if (!strcmp(name, v2_from[i].name) && ver >= v2_from[i].ver) v2 = 1;
    int pt = !!(flags & CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM), k = -1;
    char want[96];
    for (int j = 0; k < 0 && j < (pt ? 2 : 1); j++) {
        snprintf(want, sizeof(want), "%s%s%s", name, v2 ? "_v2" : "", !pt ? "" : j ? "_ptds" : "_ptsz");
        k = hook_named(want);
    }
    if (k >= 0) return bind_hook(k, real);
    snprintf(want, sizeof(want), "%s_v2", name);
    if (exact >= 0 || hook_named(want) >= 0)  /* hooked, but not that version or stream */
        logf_("%s (CUDA %d, flags %#llx): no wrapper for that version; not gated", name, ver,
              (unsigned long long)flags);
    return real;
}

/* Exported entry points: direct callers (linked against libcuda) and
 * dlsym() lookups reach the wrappers through these. */
#define EXPORT(ret, sym, wrapper, params, args) \
    ret sym##_export params __asm__(#sym) __attribute__((visibility("default"))); \
    ret sym##_export params { return wrapper args; }

EXPORT(CUresult, cuMemMap, w_map, (CUdeviceptr va, size_t s, size_t o, CUmemGenericAllocationHandle h, unsigned long long f), (va, s, o, h, f))
EXPORT(CUresult, cuMemUnmap, w_unmap, (CUdeviceptr va, size_t s), (va, s))
EXPORT(CUresult, cuMemRelease, w_release, (CUmemGenericAllocationHandle h), (h))
EXPORT(CUresult, cuMemSetAccess, w_set_access, (CUdeviceptr va, size_t s, const CUmemAccessDesc *d, size_t n), (va, s, d, n))
EXPORT(CUresult, cuMemImportFromShareableHandle, w_import, (CUmemGenericAllocationHandle *h, void *os, CUmemAllocationHandleType t), (h, os, t))
EXPORT(CUresult, cuMemExportToShareableHandle, w_export, (void *sh, CUmemGenericAllocationHandle h, CUmemAllocationHandleType t, unsigned long long f), (sh, h, t, f))
EXPORT(CUresult, cuMemRetainAllocationHandle, w_retain, (CUmemGenericAllocationHandle *h, void *a), (h, a))
EXPORT(CUresult, cuMemGetAllocationPropertiesFromHandle, w_props, (CUmemAllocationProp *p, CUmemGenericAllocationHandle h), (p, h))
/* Its own caller: UCX links libcuda and calls this one (see w_alloc_at). */
CUresult cuMemAlloc_v2_export(CUdeviceptr *p, size_t s) __asm__("cuMemAlloc_v2") __attribute__((visibility("default")));
CUresult cuMemAlloc_v2_export(CUdeviceptr *p, size_t s) { return w_alloc_at(p, s, __builtin_return_address(0)); }
EXPORT(CUresult, cuMemFree_v2, w_free, (CUdeviceptr p), (p))
EXPORT(CUresult, cuIpcGetMemHandle, w_ipc_get, (CUipcMemHandle *h, CUdeviceptr p), (h, p))
EXPORT(CUresult, cuIpcOpenMemHandle_v2, w_ipc_open, (CUdeviceptr *p, CUipcMemHandle h, unsigned f), (p, h, f))
EXPORT(CUresult, cuIpcCloseMemHandle, w_ipc_close, (CUdeviceptr p), (p))
EXPORT(CUresult, cuMemHostAlloc, w_host_alloc, (void **p, size_t s, unsigned f), (p, s, f))
EXPORT(CUresult, cuMemAllocHost_v2, w_alloc_host, (void **p, size_t s), (p, s))
EXPORT(CUresult, cuMemFreeHost, w_free_host, (void *p), (p))
EXPORT(CUresult, cuMemHostRegister_v2, w_host_reg, (void *p, size_t s, unsigned f), (p, s, f))
EXPORT(CUresult, cuMemHostUnregister, w_host_unreg, (void *p), (p))
EXPORT(CUresult, cuMemCreate, w_mem_create, (CUmemGenericAllocationHandle *h, size_t s, const CUmemAllocationProp *p, unsigned long long f), (h, s, p, f))
EXPORT(CUresult, cuDeviceGetAttribute, w_dev_attr, (int *v, CUdevice_attribute a, CUdevice d), (v, a, d))
EXPORT(CUresult, cuMulticastCreate, w_mc_create, (CUmemGenericAllocationHandle *h, const CUmulticastObjectProp *p), (h, p))
EXPORT(CUresult, cuMulticastAddDevice, w_mc_add, (CUmemGenericAllocationHandle h, CUdevice d), (h, d))
EXPORT(CUresult, cuMulticastBindMem, w_mc_bind_mem, (CUmemGenericAllocationHandle mh, size_t mo, CUmemGenericAllocationHandle h, size_t o, size_t s, unsigned long long f), (mh, mo, h, o, s, f))
EXPORT(CUresult, cuMulticastBindAddr, w_mc_bind_addr, (CUmemGenericAllocationHandle mh, size_t mo, CUdeviceptr p, size_t s, unsigned long long f), (mh, mo, p, s, f))
EXPORT(CUresult, cuMulticastUnbind, w_mc_unbind, (CUmemGenericAllocationHandle mh, CUdevice d, size_t mo, size_t s), (mh, d, mo, s))
EXPORT(CUresult, cuCtxEnablePeerAccess, w_peer_on, (CUcontext c, unsigned f), (c, f))
EXPORT(CUresult, cuCtxDisablePeerAccess, w_peer_off, (CUcontext c), (c))
EXPORT(CUresult, cuGetProcAddress_v2, w_gpa2, (const char *s, void **p, int v, cuuint64_t f, CUdriverProcAddressQueryResult *q), (s, p, v, f, q))

static void *nccl_sym(void *handle, const char *name, void *real);
static void nccl_miss(void *handle, const char *name);

/* glibc resolves RTLD_NEXT relative to the object that calls its dlsym, so
 * that lookup is a tail call (-O2; musttail where the compiler has it): our
 * caller's, not ours. A library after this one asking for the next
 * definition of a function it interposes would otherwise get its own back.
 * It is not wrapped: callers linking the driver reach the exports above,
 * and an interposer after this library wants the driver's. */
void *dlsym(void *handle, const char *name)
{
    dlsym_fn next = real_dlsym();
    if (handle != RTLD_NEXT && name[0] == 'c' && name[1] == 'u') {
        void *real = next(handle, name);
        return real ? wrapper_for(name, real, 0, 0) : NULL;
    }
    /* NCCL's plugin tables, and the DEVX functions its DOCA layer looks up
     * in libmlx5 (nvsnap_rdma_users.c). Only from a handle: the default
     * scope is the caller's. */
    if (handle != RTLD_NEXT && handle != RTLD_DEFAULT &&
        (!strncmp(name, "nccl", 4) || !strncmp(name, "mlx5dv_devx_obj_", 16))) {
        void *real = next(handle, name);
        if (!real) nccl_miss(handle, name);
        return real ? nccl_sym(handle, name, real) : NULL;
    }
#if __has_attribute(musttail)
    __attribute__((musttail))
#endif
    return next(handle, name);
}

/* ── NCCL's verbs library, for an NCCL without NCCL_IBVERBS_LIB ────────
 * NCCL reads NCCL_IBVERBS_LIB from 2.30.7 (src/misc/ibvsymbols.cc); an
 * older one dlopens "libibverbs.so", then "libibverbs.so.1", and its RDMA
 * devices stay outside libnvsnap_ibv, so "quiesce" refuses the capture.
 * With the variable naming libnvsnap_ibv.so (the webhook's
 * webhook.gpushareIBV), NCCL's own dlopen of either name gets that
 * library, as a newer NCCL would load it.
 *
 * Only NCCL's: the dlopen comes from code in an object that defines
 * ncclGetVersion. libnvsnap_ibv exports only the verbs NCCL looks up, at
 * the versions NCCL asks for (nvsnap_ibv.map); another user (PyTorch's
 * TensorPipe looks up ibv_create_srq) would lose its RDMA, and the
 * library's own dlopen of the real verbs would get itself back. Only a
 * local load: a global one would hand its verbs to every library loaded
 * after it (UCX). A library that links libibverbs (DT_NEEDED: UCX's
 * libuct_ib, an NCCL net plugin) is loaded by ld.so, not by dlopen, and
 * keeps the real verbs; its devices are its own files.
 *
 * Fails open: when the library cannot be loaded, the call goes on as NCCL
 * made it, and NCCL gets the system's verbs ("quiesce" refuses, as
 * without this). Takes no state lock (mu) and makes no driver call. */
typedef void *(*dlopen_fn)(const char *, int);
static dlopen_fn glibc_dlopen_fn, next_dlopen_fn;

/* glibc's dlopen, for this library's own loads and lookups: a dlopen
 * interposer after this library does not see them. */
static dlopen_fn glibc_dlopen(void)
{
    dlopen_fn f = __atomic_load_n(&glibc_dlopen_fn, __ATOMIC_ACQUIRE);
    if (f) return f;
    f = (dlopen_fn)dlvsym(RTLD_NEXT, "dlopen", "GLIBC_2.34");
    if (!f) f = (dlopen_fn)dlvsym(RTLD_NEXT, "dlopen", "GLIBC_2.2.5");  /* x86_64 */
    if (!f) f = (dlopen_fn)dlvsym(RTLD_NEXT, "dlopen", "GLIBC_2.17");   /* aarch64 */
    dlsym_fn d = f ? NULL : real_dlsym();
    if (d) f = (dlopen_fn)d(RTLD_NEXT, "dlopen");
    if (f) __atomic_store_n(&glibc_dlopen_fn, f, __ATOMIC_RELEASE);
    return f;
}

/* The next dlopen after this library, for the calls it hands on: looked up
 * unversioned, as the program's own call was bound, so a preload after this
 * one that hooks dlopen without a version still gets every call (dlvsym's
 * GLIBC_2.34 skips such a definition and goes straight to glibc's).
 * noinline: dlopen below must make no indirect call but its tail call. */
static __attribute__((noinline)) dlopen_fn next_dlopen(void)
{
    dlopen_fn f = __atomic_load_n(&next_dlopen_fn, __ATOMIC_ACQUIRE);
    if (f) return f;
    dlsym_fn d = real_dlsym();
    f = d ? (dlopen_fn)d(RTLD_NEXT, "dlopen") : NULL;
    if (!f) f = glibc_dlopen();
    if (f) __atomic_store_n(&next_dlopen_fn, f, __ATOMIC_RELEASE);
    return f;
}

/* A dlopen handle for the object with the code at addr, if that object
 * defines ncclGetVersion itself (not only through a library it links);
 * NULL otherwise. Release it with dlclose. The handle comes from dlopen
 * (RTLD_NOLOAD; the main program's from dlopen(NULL)), never the object's
 * link_map: ld.so builds no search list for one it loaded at startup
 * (DT_NEEDED), and dlsym on that link_map crashes. */
static void *nccl_object(const void *addr)
{
    Dl_info ci, si;
    struct link_map *lm = NULL;
    dlopen_fn g = glibc_dlopen();
    if (!g || !dladdr1(addr, &ci, (void **)&lm, RTLD_DL_LINKMAP) || !lm) return NULL;
    void *h = g(lm->l_name && *lm->l_name ? lm->l_name : NULL, RTLD_LAZY | RTLD_NOLOAD);
    if (!h) return NULL;
    void *s = real_dlsym()(h, "ncclGetVersion");
    if (s && dladdr(s, &si) && si.dli_fbase == ci.dli_fbase) return h;
    dlclose(h);
    return NULL;
}

/* The library name as the object h would load it: from h's own search path
 * first (DT_RPATH, LD_LIBRARY_PATH, DT_RUNPATH, in the order ld.so searches
 * them; dlinfo lists them), then from the cache and the system directories,
 * as any caller. A plain dlopen here searches this library's path and can
 * load another copy: the distro's verbs over NCCL's private one. */
static void *load_as(void *h, const char *name)
{
    dlopen_fn g = glibc_dlopen();
    if (!g) return NULL;
    Dl_serinfo sz;
    if (!strchr(name, '/') && !dlinfo(h, RTLD_DI_SERINFOSIZE, &sz) && sz.dls_size >= sizeof(Dl_serinfo)) {
        Dl_serinfo *si = malloc(sz.dls_size);
        if (si) {
            si->dls_size = sz.dls_size;
            si->dls_cnt = sz.dls_cnt;
            if (!dlinfo(h, RTLD_DI_SERINFO, si))
                for (unsigned i = 0; i < si->dls_cnt; i++) {
                    char p[4096];
                    if (si->dls_serpath[i].dls_flags & LA_SER_DEFAULT) continue;  /* after the cache */
                    if (snprintf(p, sizeof(p), "%s/%s", si->dls_serpath[i].dls_name, name) >= (int)sizeof(p) ||
                        access(p, F_OK))
                        continue;
                    void *r = g(p, RTLD_NOW | RTLD_LOCAL);
                    if (r) { free(si); return r; }  /* else on, as ld.so skips a file it cannot load */
                }
            free(si);
        }
    }
    return g(name, RTLD_NOW | RTLD_LOCAL);
}

/* libnvsnap_ibv for NCCL's dlopen of the system's verbs (file, mode), from
 * code at caller; NULL to leave the call as it was. */
static __attribute__((noinline)) void *ibv_redirect(const char *file, int mode, const void *caller)
{
    if (!file || (strcmp(file, "libibverbs.so") && strcmp(file, "libibverbs.so.1")) ||
        (mode & (RTLD_NOLOAD | RTLD_GLOBAL)))
        return NULL;
    /* A path only (the webhook sets one): a bare name would be searched
     * from this library's RUNPATH, not NCCL's, and could load another file. */
    const char *lib = getenv("NCCL_IBVERBS_LIB"), *base = lib ? strrchr(lib, '/') : NULL;
    if (!base || strcmp(base + 1, "libnvsnap_ibv.so")) return NULL;
    void *nccl = nccl_object(caller);
    dlopen_fn next = next_dlopen(), g = glibc_dlopen();
    if (!nccl || !next || !g) {
        if (nccl) dlclose(nccl);
        return NULL;
    }
    /* libnvsnap_ibv loads the real verbs by name from its own search path
     * (no RUNPATH; nvsnap_ibv.c load_real). Load the copy NCCL would have
     * loaded first: a loaded soname is matched before any path is searched,
     * so libnvsnap_ibv gets it; kept for libnvsnap_ibv when it loads,
     * released when it does not, so NCCL's own call then finds what it
     * would have. */
    const char *real = getenv("NVSNAP_IBV_REAL_LIB");
    if (!real || !*real) real = "libibverbs.so.1";
    void *backend = load_as(nccl, real);
    const char *err = backend ? NULL : dlerror();
    if (!backend) {
        logf_("NCCL's dlopen of %s: %s cannot load the real verbs (%s); NCCL keeps the system's verbs", file, lib,
              err ? err : "?");
        dlclose(nccl);
        return NULL;
    }
    dlclose(nccl);
    /* What libnvsnap_ibv's own dlopen of that name will get (its search
     * path is this library's): if not the copy NCCL's path found, it would
     * wrap other verbs than NCCL would have used. */
    void *same = g(real, RTLD_LAZY | RTLD_NOLOAD);
    if (same) dlclose(same);
    if (same != backend) {
        logf_("NCCL's dlopen of %s: %s cannot load the real verbs NCCL's search path finds (%s); NCCL keeps the "
              "system's verbs", file, lib, real);
        dlclose(backend);
        return NULL;
    }
    void *h = next(lib, mode);
    if (h) {
        logf_("NCCL's dlopen of %s: loaded %s (NCCL_IBVERBS_LIB)", file, lib);
        return h;
    }
    logf_("NCCL's dlopen of %s: cannot load %s (%s); NCCL keeps the system's verbs", file, lib, dlerror());
    dlclose(backend);
    return NULL;
}

/* glibc's dlopen searches the caller's RUNPATH and namespace, so the call
 * it is left to is a tail call (as dlsym above): the caller's, not ours. */
void *dlopen(const char *file, int mode)
{
    void *h = ibv_redirect(file, mode, __builtin_return_address(0));
    if (h) return h;
#if __has_attribute(musttail)
    __attribute__((musttail))
#endif
    return next_dlopen()(file, mode);
}

/* What holds RDMA outside libnvsnap_ibv, and NCCL's GIN and net plugins
 * (one translation unit with this file). */
#include "nvsnap_rdma_users.c"
