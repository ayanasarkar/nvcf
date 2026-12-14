/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
/*
 * nvsnap-gpu-suspend — GPU checkpoint/restore via CUDA Checkpoint API.
 *
 * Uses the official cuCheckpointProcess* functions from the CUDA Driver API.
 * No ioctl replay, no cuda-checkpoint CLI.
 *
 * Usage:
 *   nvsnap-gpu-suspend [--timeout-ms N] <action> <pid> [pid ...]
 *
 *   state         Query state of each pid
 *   lock          Lock (pause CUDA) each pid
 *   checkpoint    Save GPU→host for each pid (after lock)
 *   restore       Reload host→GPU for each pid (after CRIU)
 *   unlock        Resume CUDA in each pid
 *   full-save     Lock ALL pids, then checkpoint ALL pids.
 *                 On any failure, every pid is rolled back to RUNNING.
 *   full-restore  Restore ALL pids, then unlock ALL pids.
 *                 Pids are only unlocked once every pid is restored, so
 *                 NCCL peers never resume without each other.
 *   suspend       full-save, but also freeze every thread of every pid
 *                 (ptrace) except the driver's restore thread, and keep
 *                 them frozen until `resume`. Returns once all pids are
 *                 CHECKPOINTED; a background holder keeps the freeze.
 *   stop          After suspend: hand the pids over to CRIU. Every thread
 *                 is left SIGSTOPped (CRIU dumps and restores them stopped)
 *                 and the holder exits.
 *   resume        Restore + unlock all pids, then let them run. With a
 *                 holder (suspend) it asks the holder; otherwise (after
 *                 stop + CRIU restore, or full-save) it freezes every thread
 *                 except the restore thread itself, SIGCONTs, restores.
 *   open          After resume --hold-gate: let the pids' GPU launches through.
 *   mx-pause      Before suspend: ModelExpress in each pid stops serving its
 *                 weights to peers and drops its NIXL/RDMA state, which CRIU
 *                 cannot dump. Each reply counts the RDMA device files the
 *                 pid still has open or mapped; mx-pause fails while any
 *                 are left (RDMA outside ModelExpress, too), but NCCL's
 *                 through libnvsnap_ibv, which suspend releases. Needs
 *                 ModelExpress >= 0.7: with an earlier one, mx-pause fails
 *                 (the load context is gone, nothing to pause); upgrade it.
 *                 When it fails, every pid is mx-resumed.
 *   mx-resume     After open (or resume without --hold-gate): ModelExpress
 *                 registers the weights again and republishes them. After a
 *                 restore into another pod, pass --host with that pod's IP:
 *                 the restored process still has the captured pod's address
 *                 and would publish it, unreachable from other pods.
 *   nixl-pause    Before suspend (after mx-pause, if both): vLLM's NIXL KV
 *                 connector (disaggregated prefill/decode) in each pid stops:
 *                 the engine takes no new requests, waits for KV transfers in
 *                 flight, and drops its NIXL agent and RDMA state. Fails, as
 *                 mx-pause does, while any RDMA device file is left other
 *                 than NCCL's through libnvsnap_ibv (which suspend
 *                 releases), or when the process's UCX is not 1.21 to 1.23
 *                 (restored into another pod, it would keep the old pod's
 *                 routes); then every pid is resumed. The reply names the
 *                 UCX ("..., UCX 1.22.0").
 *   nixl-resume   After open: the connectors come back under a new engine id
 *                 and the engine takes requests again. --host as for
 *                 mx-resume: the address decode engines reach it at.
 *   gpus [FILE]   Print (or write to FILE) the UUIDs of the GPUs visible here.
 *
 * --hold-gate (resume after stop + CRIU restore): the pids run, but their
 * GPU launches wait in libnvsnap_gpushare's gate until `open`. Multi-node
 * NVLink: open once every node has resumed. A node that launches first
 * writes to multicast memory (NCCL NVLS) that another node has not bound
 * again yet; those writes are lost and the kernels waiting for them spin.
 * A library that predates it resumes as without it.
 * --sync-open MS (resume after stop, with --fabric-map; not with
 * --hold-gate): the same for a resume in place, where no one else sends
 * "open". The resume holds the launches, thaws, writes DIR/resumed
 * ("<token>", its pid and round), and lets them through ("open") once DIR/o
 * reads "<token> open": the driver writes it once every node has resumed.
 * On "<token> abort" (a node failed to resume, or did not in time), or with
 * no verdict after MS, it lets them through anyway and says "GPU launches
 * let through before every node resumed": closed gates would wedge the
 * workload for good, while an early launch only hangs it if a node has not
 * bound its memory yet. It says so too when a process's library has no
 * "resume hold lease", or could not take the lease (it opened at its
 * resume: no hold is left without a lease). Without --sync-open the resume
 * opens at once, as before.
 * --clock-at NS (resume after stop + CRIU restore): NS is the CLOCK_MONOTONIC
 * CRIU dumped. Thaw only once the pids' clock (in their time namespace) has
 * reached it, so that no thread sees its clock behind the dump, nor the
 * restore count as time it ran (a peer it last heard from then is not
 * taken for dead). The restore's own budget must let the clock start far
 * enough behind.
 * --cache DIR (suspend, resume): node-local cache of the chunk store (e.g. on
 * NVMe; same layout): saved chunks are copied into it, and loads read it
 * first. A load does not fill it (that would slow the restore down):
 * cache-prefetch does, e.g. in the background once resumed. The cache is
 * never the only copy.
 *   cache-prefetch S C DIR   copy checkpoint C's chunks from store S into DIR
 *   cache-gc DIR MAX-GiB     LRU-evict DIR's chunks to 80% of MAX-GiB
 *
 * --store S --ckpt-dir C (suspend): processes using libnvsnap_gpushare save the
 * GPU memory it saves at "release" to the chunk store S (chunks shared by
 * every checkpoint in S, e.g. a model's weights, are stored once; C lists
 * this checkpoint's), all at once, instead of keeping it in host memory: a
 * CRIU image of them then needs S at restore.
 *
 * --gpu-map FILE (resume/restore/full-restore): FILE holds the `gpus` output
 * from where the checkpoint was taken; GPU i in FILE is restored onto the
 * i-th GPU visible here (e.g. a new pod got different physical GPUs).
 *
 * NVSNAP_GPUSHARE_RESUME_DIAG (resume; diagnostic): after "resume", before
 * the threads run, "delay:S" waits S seconds, "imp" makes every process read
 * every mapping of another process's allocation, "all" those and every
 * allocation it shares (what NVSNAP_GPUSHARE_VERIFY=1 reads at resume),
 * "none" nothing. Each process logs the wall-clock time ("touch"), to order
 * the nodes' resumes. Read from this tool's environment, so one capture can
 * be restored under each.
 *
 * Why suspend: a CHECKPOINTED process has its pinned host buffers unmapped
 * too, but its CPU threads still run. Any CPU access to those buffers
 * (e.g. vLLM staging the next request) segfaults the process. Only CUDA
 * calls block. suspend keeps the CPU side frozen while checkpointed.
 * Needs CAP_SYS_PTRACE (or ptrace_scope=0) to attach to the pids.
 *
 * GPU memory shared between processes with cuMem (NCCL P2P) cannot be
 * restored by the driver. Run the workload with LD_PRELOAD=
 * libnvsnap_gpushare.so: suspend/resume then ask each process to release its
 * shared mappings (and multicast objects, page-locked host memory) before
 * lock (launches held back) and to re-create them at the same VA after
 * restore (see gpushare.h). Legacy CUDA IPC of memory not
 * allocated under libnvsnap_gpushare is not supported.
 *
 * Multi-GPU (TP/PP workers): pass every rank's pid in ONE invocation.
 * Locks are taken concurrently with a timeout: a rank blocked in a
 * collective whose peer is already locked cannot drain its work, so a
 * sequential lock-then-checkpoint loop can hang forever. With a timeout
 * the lock fails, everything is rolled back, and the caller can retry.
 */
#define _GNU_SOURCE  /* O_DIRECT */
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <stddef.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/time.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <cuda.h>
#include <nvml.h>

#include "gpushare.h"

static __typeof__(cuInit) *fn_init;
static __typeof__(cuGetErrorName) *fn_errname;
static __typeof__(cuCheckpointProcessLock) *fn_lock;
static __typeof__(cuCheckpointProcessCheckpoint) *fn_ckpt;
static __typeof__(cuCheckpointProcessRestore) *fn_restore;
static __typeof__(cuCheckpointProcessUnlock) *fn_unlock;
static __typeof__(cuCheckpointProcessGetState) *fn_state;
static __typeof__(cuCheckpointProcessGetRestoreThreadId) *fn_restore_tid;

/* The libcuda pid has mapped, in path (empty: none). Every libcuda mapping
 * is checked: a pid that maps two different ones is refused, and so is a
 * path that no longer names the file mapped there (device and inode from
 * the maps line; overlayfs reports the same ones as stat). */
static int pid_libcuda(int pid, char *path, size_t len, struct stat *st)
{
    char maps[64], line[4352];
    snprintf(maps, sizeof(maps), "/proc/%d/maps", pid);
    FILE *f = fopen(maps, "r");
    if (!f) { fprintf(stderr, "%s: %s\n", maps, strerror(errno)); return -1; }
    path[0] = 0;
    int r = 0;
    while (r == 0 && fgets(line, sizeof(line), f)) {
        char *p = strchr(line, '/'), *b;
        struct stat o, *t = path[0] ? &o : st;
        unsigned maj, min;
        unsigned long long ino;
        if (!p) continue;
        p[strcspn(p, "\n")] = 0;
        b = strrchr(p, '/') + 1;
        if (strncmp(b, "libcuda.so", 10) || (path[0] && !strcmp(p, path))) continue;
        if (stat(p, t) != 0) {
            fprintf(stderr, "pid=%d: %s: %s\n", pid, p, strerror(errno));
            r = -1;
        } else if (sscanf(line, "%*s %*s %*s %x:%x %llu", &maj, &min, &ino) != 3 ||
                   t->st_dev != makedev(maj, min) || t->st_ino != ino) {
            fprintf(stderr, "pid=%d: %s is not the file it maps there (replaced?): not loaded\n", pid, p);
            r = -1;
        } else if (!path[0]) {
            snprintf(path, len, "%s", p);
        } else if (o.st_dev != st->st_dev || o.st_ino != st->st_ino) {
            fprintf(stderr, "pid=%d maps two libcudas, %s and %s: one checkpoint cannot serve both\n", pid, path, p);
            r = -1;
        }
    }
    if (r == 0 && ferror(f)) {  /* not "no libcuda": that would load libcuda.so.1 */
        fprintf(stderr, "%s: read error\n", maps);
        r = -1;
    }
    fclose(f);
    return r;
}

/* Only root, or this tool's own user, can change st: it owns it and nobody
 * else may write it (a sticky directory, as /tmp, only keeps their entries
 * apart). The tool runs as root in the workload's mount namespace and loads
 * what passes, so any other owner could have it run their code. */
static int trusted(const struct stat *st)
{
    if (st->st_uid != 0 && st->st_uid != geteuid()) return 0;
    return !(st->st_mode & (S_IWGRP | S_IWOTH)) || (S_ISDIR(st->st_mode) && (st->st_mode & S_ISVTX));
}

/* Open the libcuda at path for dlopen if it and every directory above it is
 * trusted; -1 (with the reason) otherwise. Loaded through /proc/self/fd, so
 * the file checked is the file loaded. */
static int open_trusted(const char *path, const struct stat *want)
{
    char dir[4096];
    struct stat st;
    snprintf(dir, sizeof(dir), "%s", path);
    for (char *e = strrchr(dir, '/'); e; e = strrchr(dir, '/')) {
        *e = 0;
        const char *d = *dir ? dir : "/";
        if (lstat(d, &st) != 0 || !S_ISDIR(st.st_mode) || !trusted(&st)) {
            fprintf(stderr, "%s: directory %s is not root's or can be written by others: not loaded\n", path, d);
            return -1;
        }
        if (!*dir) break;
    }
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) { fprintf(stderr, "%s: %s\n", path, strerror(errno)); return -1; }
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || !trusted(&st) ||
        st.st_dev != want->st_dev || st.st_ino != want->st_ino) {
        fprintf(stderr, "%s: not root's, can be written by others, or changed: not loaded\n", path);
        close(fd);
        return -1;
    }
    return fd;
}

/* The checkpoint API must come from the libcuda the pids use. An image with
 * CUDA's forward-compatibility libcuda (compat/, newer than the driver) maps
 * that one, while libcuda.so.1 here is the driver's: asked through the
 * driver's, a checkpoint returns CUDA_SUCCESS but leaves the processes'
 * device mappings (CRIU cannot dump them), and their state reads wrong, so a
 * resume skips the restore and then waits for good. Pids with no libcuda
 * mapped do not choose; without any, libcuda.so.1. The pids' libcuda is
 * loaded only if trusted (open_trusted): the workload picks it. */
static int load_api(const int *pids, int n)
{
    char lib[4096] = "libcuda.so.1", path[4096];
    struct stat st, first;
    memset(&first, 0, sizeof(first));  /* set with from: older gcc cannot tell */
    int from = -1;
    for (int i = 0; i < n; i++) {
        if (pid_libcuda(pids[i], path, sizeof(path), &st) < 0) return -1;
        if (!path[0]) continue;
        if (from < 0) {
            snprintf(lib, sizeof(lib), "%s", path);
            first = st, from = pids[i];
        } else if (st.st_dev != first.st_dev || st.st_ino != first.st_ino) {
            fprintf(stderr, "pid=%d uses %s, pid=%d %s: one checkpoint cannot serve both\n",
                    from, lib, pids[i], path);
            return -1;
        }
    }
    int fd = -1;
    char fdpath[32];
    if (from >= 0) {
        if ((fd = open_trusted(lib, &first)) < 0) return -1;
        snprintf(fdpath, sizeof(fdpath), "/proc/self/fd/%d", fd);
    }
    void *h = dlopen(fd >= 0 ? fdpath : lib, RTLD_LAZY);
    if (fd >= 0) close(fd);
    if (!h) { fprintf(stderr, "Cannot load %s: %s\n", lib, dlerror()); return -1; }

    fn_init = dlsym(h, "cuInit");
    fn_errname = dlsym(h, "cuGetErrorName");
    fn_lock = dlsym(h, "cuCheckpointProcessLock");
    fn_ckpt = dlsym(h, "cuCheckpointProcessCheckpoint");
    fn_restore = dlsym(h, "cuCheckpointProcessRestore");
    fn_unlock = dlsym(h, "cuCheckpointProcessUnlock");
    fn_state = dlsym(h, "cuCheckpointProcessGetState");
    fn_restore_tid = dlsym(h, "cuCheckpointProcessGetRestoreThreadId");

    if (!fn_init || !fn_lock || !fn_ckpt || !fn_restore || !fn_unlock || !fn_state) {
        fprintf(stderr, "CUDA Checkpoint API not available (need driver 555+)\n");
        return -1;
    }

    /* Restore requires cuInit (or persistence mode) in the caller. */
    CUresult r = fn_init(0);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "cuInit failed: %d\n", r);
        return -1;
    }
    return 0;
}

static const char *err_name(CUresult r)
{
    const char *s = NULL;
    if (fn_errname && fn_errname(r, &s) == CUDA_SUCCESS && s)
        return s;
    return "UNKNOWN_ERROR";
}

static const char *state_name(CUprocessState s)
{
    switch (s) {
    case CU_PROCESS_STATE_RUNNING: return "RUNNING";
    case CU_PROCESS_STATE_LOCKED: return "LOCKED";
    case CU_PROCESS_STATE_CHECKPOINTED: return "CHECKPOINTED";
    case CU_PROCESS_STATE_FAILED: return "FAILED";
    default: return "UNKNOWN";
    }
}

static int thread_stopped(int pid, int tid)
{
    char path[96], buf[512];
    snprintf(path, sizeof(path), "/proc/%d/task/%d/stat", pid, tid);
    FILE *fp = fopen(path, "r");
    if (!fp) return 0;
    char *p = fgets(buf, sizeof(buf), fp) ? strrchr(buf, ')') : NULL;
    fclose(fp);
    return p && p[1] == ' ' && (p[2] == 'T' || p[2] == 't');
}

/* 1 if pid's CUDA restore thread is stopped. CUDA state queries are served
 * by that thread and block forever while it is stopped (SIGSTOP / CRIU). */
static int is_stopped(int pid)
{
    int tid = -1;
    if (!fn_restore_tid || fn_restore_tid(pid, &tid) != CUDA_SUCCESS || tid <= 0)
        return 0;
    return thread_stopped(pid, tid);
}

static int get_state(int pid, CUprocessState *s)
{
    if (is_stopped(pid)) {
        fprintf(stderr, "pid=%d is SIGSTOPped (after stop / CRIU restore); "
                        "CUDA state unavailable until resume\n", pid);
        return -1;
    }
    CUresult r = fn_state(pid, s);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "pid=%d get_state failed: %s\n", pid, err_name(r));
        return -1;
    }
    return 0;
}

static int do_lock(int pid, unsigned timeout_ms)
{
    CUcheckpointLockArgs args;
    memset(&args, 0, sizeof(args));
    args.timeoutMs = timeout_ms;
    CUresult r = fn_lock(pid, &args);
    printf("pid=%d lock=%s\n", pid, err_name(r));
    return r == CUDA_SUCCESS ? 0 : -1;
}

static int do_checkpoint(int pid)
{
    CUresult r = fn_ckpt(pid, NULL);
    printf("pid=%d checkpoint=%s\n", pid, err_name(r));
    return r == CUDA_SUCCESS ? 0 : -1;
}

static __typeof__(cuDeviceGetCount) *fn_dev_count;
static __typeof__(cuDeviceGet) *fn_dev_get;
static CUresult (*fn_dev_uuid)(CUuuid *, CUdevice);
static __typeof__(cuDeviceGetAttribute) *fn_dev_attr;

static void uuid_str(const CUuuid *u, char out[41])
{
    const unsigned char *b = (const unsigned char *)u->bytes;
    snprintf(out, 41, "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-"
             "%02x%02x%02x%02x%02x%02x", b[0], b[1], b[2], b[3], b[4], b[5],
             b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
}

#if CUDA_VERSION >= 13000
static int parse_uuid(const char *str, CUuuid *u)
{
    unsigned char *b = (unsigned char *)u->bytes;
    int i = 0;
    if (strncmp(str, "GPU-", 4) == 0) str += 4;
    for (; *str && i < 16; str++) {
        if (*str == '-') continue;
        unsigned v;
        if (sscanf(str, "%2x", &v) != 1) return -1;
        b[i++] = (unsigned char)v;
        str++;
    }
    return i == 16 ? 0 : -1;
}
#endif

static int visible_gpus(CUuuid *out, int max)
{
    void *h = dlopen("libcuda.so.1", RTLD_LAZY);
    fn_dev_count = dlsym(h, "cuDeviceGetCount");
    fn_dev_get = dlsym(h, "cuDeviceGet");
    fn_dev_attr = dlsym(h, "cuDeviceGetAttribute");
    fn_dev_uuid = dlsym(h, "cuDeviceGetUuid_v2");
    if (!fn_dev_uuid) fn_dev_uuid = dlsym(h, "cuDeviceGetUuid");
    int n = 0;
    if (!fn_dev_count || !fn_dev_get || !fn_dev_uuid || fn_dev_count(&n) != CUDA_SUCCESS)
        return -1;
    for (int i = 0; i < n && i < max; i++) {
        CUdevice d;
        if (fn_dev_get(&d, i) != CUDA_SUCCESS || fn_dev_uuid(&out[i], d) != CUDA_SUCCESS)
            return -1;
    }
    return n < max ? n : max;
}

/*
 * probe: is the GPU visible here usable without libnvsnap_gpushare? The
 * caller makes one GPU visible (CUDA_VISIBLE_DEVICES=<UUID>); the probe
 * opens a context on it, fills a buffer, reads it back and frees it. It
 * prints "ok", or the step that failed and the driver's error name
 * ("context CUDA_ERROR_UNKNOWN"), and exits 0 or 2. It exits 1, with the
 * reason on stderr, when it cannot ask the driver at all: the driver
 * library does not load or lacks an entry point.
 */
static const char *libcuda_path = "libcuda.so.1";  /* --libcuda */
static const char *mx_host;  /* --host (mx-resume, nixl-resume) */

#define PROBE_BYTES (1 << 20)

static int probe_failed(const char *step, CUresult r, __typeof__(cuGetErrorName) *name)
{
    const char *s = NULL;
    if (!name || name(r, &s) != CUDA_SUCCESS || !s)
        s = "CUDA_ERROR_UNRECOGNIZED";
    printf("%s %s\n", step, s);
    return 2;
}

static int probe(void)
{
    void *h = dlopen(libcuda_path, RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "cannot load %s: %s\n", libcuda_path, dlerror()); return 1; }
    __typeof__(cuInit) *init = dlsym(h, "cuInit");
    __typeof__(cuGetErrorName) *name = dlsym(h, "cuGetErrorName");
    __typeof__(cuDeviceGetCount) *count = dlsym(h, "cuDeviceGetCount");
    __typeof__(cuDeviceGet) *get = dlsym(h, "cuDeviceGet");
    __typeof__(cuDevicePrimaryCtxRetain) *retain = dlsym(h, "cuDevicePrimaryCtxRetain");
    __typeof__(cuDevicePrimaryCtxRelease) *release = dlsym(h, "cuDevicePrimaryCtxRelease_v2");
    __typeof__(cuCtxSetCurrent) *set = dlsym(h, "cuCtxSetCurrent");
    __typeof__(cuMemAlloc) *alloc = dlsym(h, "cuMemAlloc_v2");
    __typeof__(cuMemsetD8) *fill = dlsym(h, "cuMemsetD8_v2");
    __typeof__(cuMemcpyDtoH) *dtoh = dlsym(h, "cuMemcpyDtoH_v2");
    __typeof__(cuCtxSynchronize) *sync = dlsym(h, "cuCtxSynchronize");
    __typeof__(cuMemFree) *mfree = dlsym(h, "cuMemFree_v2");
    if (!init || !count || !get || !retain || !release || !set || !alloc || !fill || !dtoh || !sync || !mfree) {
        fprintf(stderr, "%s lacks an entry point the probe uses\n", libcuda_path);
        return 1;
    }
    CUresult r = init(0);
    if (r != CUDA_SUCCESS) return probe_failed("init", r, name);
    int n = 0;
    if ((r = count(&n)) != CUDA_SUCCESS) return probe_failed("count", r, name);
    if (n != 1) {
        /* The caller names one GPU: none visible is the driver not
         * offering it; more is a caller that named none. */
        if (n == 0) return probe_failed("count", CUDA_ERROR_NO_DEVICE, name);
        fprintf(stderr, "%d GPUs visible; the probe checks one (set CUDA_VISIBLE_DEVICES)\n", n);
        return 1;
    }
    CUdevice d;
    CUcontext ctx;
    CUdeviceptr buf;
    static unsigned char back[PROBE_BYTES];
    if ((r = get(&d, 0)) != CUDA_SUCCESS) return probe_failed("device", r, name);
    if ((r = retain(&ctx, d)) != CUDA_SUCCESS) return probe_failed("context", r, name);
    if ((r = set(ctx)) != CUDA_SUCCESS) return probe_failed("context", r, name);
    if ((r = alloc(&buf, PROBE_BYTES)) != CUDA_SUCCESS) return probe_failed("alloc", r, name);
    if ((r = fill(buf, 0xa5, PROBE_BYTES)) != CUDA_SUCCESS) return probe_failed("write", r, name);
    if ((r = sync()) != CUDA_SUCCESS) return probe_failed("write", r, name);
    if ((r = dtoh(back, buf, PROBE_BYTES)) != CUDA_SUCCESS) return probe_failed("read", r, name);
    for (size_t i = 0; i < PROBE_BYTES; i++) {
        if (back[i] != 0xa5) {
            printf("read MISMATCH\n");
            return 2;
        }
    }
    if ((r = mfree(buf)) != CUDA_SUCCESS) return probe_failed("free", r, name);
    if ((r = release(d)) != CUDA_SUCCESS) return probe_failed("context", r, name);
    printf("ok\n");
    return 0;
}

#define MAX_GPUS 64
static const char *gpu_map_file;
static const char *store_dir, *ckpt_dir, *cache_dir, *fabric_dir;
static int hold_gate;  /* --hold-gate */
static unsigned sync_open_ms;  /* --sync-open */
static unsigned memory_vote_ms;  /* --memory-vote: the rollback's sync-open wait */
static int sync_gate;  /* resume_unheld, with --sync-open: hold, then open_synced */
static int held_fallback;  /* resume_held: processes resumed without the hold (see there) */
static long long clock_at = -1;  /* --clock-at, ns */
static int resume_held(const int *pids, int n);

static int do_restore(int pid)
{
    void *args = NULL;
#if CUDA_VERSION >= 13000
    CUcheckpointGpuPair pairs[MAX_GPUS];
    CUcheckpointRestoreArgs rargs;
    memset(&rargs, 0, sizeof(rargs));
    if (gpu_map_file) {
        CUuuid now[MAX_GPUS];
        int n_now = visible_gpus(now, MAX_GPUS), n = 0;
        char line[128];
        FILE *fp = fopen(gpu_map_file, "r");
        if (!fp || n_now < 0) {
            fprintf(stderr, "cannot read %s or query GPUs\n", gpu_map_file);
            if (fp) fclose(fp);
            return -1;
        }
        while (n < MAX_GPUS && fgets(line, sizeof(line), fp)) {
            if (parse_uuid(line, &pairs[n].oldUuid) < 0) continue;
            if (n >= n_now) { fprintf(stderr, "%s lists more GPUs than visible\n", gpu_map_file); fclose(fp); return -1; }
            pairs[n].newUuid = now[n];
            char a[41], b[41];
            uuid_str(&pairs[n].oldUuid, a);
            uuid_str(&pairs[n].newUuid, b);
            printf("pid=%d gpu map %s -> %s\n", pid, a, b);
            n++;
        }
        fclose(fp);
        rargs.gpuPairs = pairs;
        rargs.gpuPairsCount = n;
        args = &rargs;
    }
#else
    if (gpu_map_file) {
        fprintf(stderr, "--gpu-map needs CUDA 13 headers (CUcheckpointGpuPair)\n");
        return -1;
    }
#endif
    CUresult r = fn_restore(pid, args);
    printf("pid=%d restore=%s\n", pid, err_name(r));
    return r == CUDA_SUCCESS ? 0 : -1;
}

static int do_unlock(int pid)
{
    CUresult r = fn_unlock(pid, NULL);
    printf("pid=%d unlock=%s\n", pid, err_name(r));
    return r == CUDA_SUCCESS ? 0 : -1;
}

/* ── Concurrent lock ──────────────────────────────────────────────────── */

struct lock_job {
    pthread_t thread;
    int started;  /* thread created: join it, then read ret */
    int pid;
    unsigned timeout_ms;
    int ret;
};

static void *lock_thread(void *arg)
{
    struct lock_job *j = arg;
    j->ret = do_lock(j->pid, j->timeout_ms);
    return NULL;
}

/* Lock every RUNNING pid concurrently; already-LOCKED pids are skipped. */
static int lock_all(const int *pids, int n, unsigned timeout_ms)
{
    struct lock_job *jobs = calloc(n, sizeof(*jobs));
    int failures = 0;

    for (int i = 0; i < n; i++) {
        CUprocessState s;
        jobs[i].pid = pids[i];
        jobs[i].timeout_ms = timeout_ms;
        if (get_state(pids[i], &s) < 0) { failures++; continue; }
        if (s == CU_PROCESS_STATE_LOCKED) continue;
        if (s != CU_PROCESS_STATE_RUNNING) {
            fprintf(stderr, "pid=%d cannot lock from state %s\n",
                    pids[i], state_name(s));
            failures++;
            continue;
        }
        if (pthread_create(&jobs[i].thread, NULL, lock_thread, &jobs[i]) != 0) {
            fprintf(stderr, "pid=%d pthread_create failed\n", pids[i]);
            failures++;
            continue;
        }
        jobs[i].started = 1;
    }
    for (int i = 0; i < n; i++) {
        if (!jobs[i].started) continue;
        pthread_join(jobs[i].thread, NULL);  /* ret is the thread's only after this */
        if (jobs[i].ret != 0) failures++;
    }

    free(jobs);
    return failures ? -1 : 0;
}

/* Bring every pid back to RUNNING after a failed full-save. */
/* Returns the number of pids left not RUNNING. */
static int rollback(const int *pids, int n)
{
    int bad = 0;
    fprintf(stderr, "rolling back %d pid(s) to RUNNING\n", n);
    for (int i = 0; i < n; i++) {
        CUprocessState s;
        if (get_state(pids[i], &s) < 0) { bad++; continue; }
        if (s == CU_PROCESS_STATE_CHECKPOINTED) {
            if (do_restore(pids[i]) < 0) { bad++; continue; }
            s = CU_PROCESS_STATE_LOCKED;
        }
        if (s == CU_PROCESS_STATE_LOCKED && do_unlock(pids[i]) < 0) bad++;
    }
    return bad;
}

/* Run fn on every pid at once (the driver checkpoints and restores each
 * process independently); returns the number of failures. */
struct pid_job { int pid; int (*fn)(int); int r; };

static void *pid_thread(void *arg)
{
    struct pid_job *j = arg;
    j->r = j->fn(j->pid);
    return NULL;
}

static int each_par(const int *pids, int n, int (*fn)(int))
{
    struct pid_job *j = calloc(n, sizeof(*j));
    pthread_t *t = calloc(n, sizeof(*t));
    int failures = 0;
    for (int i = 0; i < n; i++) {
        j[i] = (struct pid_job){ pids[i], fn, -1 };
        if (pthread_create(&t[i], NULL, pid_thread, &j[i]) != 0) pid_thread(&j[i]), t[i] = 0;
    }
    for (int i = 0; i < n; i++) {
        if (t[i]) pthread_join(t[i], NULL);
        failures += j[i].r < 0;
    }
    free(j);
    free(t);
    return failures;
}

static int full_save(const int *pids, int n, unsigned timeout_ms)
{
    if (lock_all(pids, n, timeout_ms) < 0) {
        rollback(pids, n);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (do_checkpoint(pids[i]) < 0) {
            rollback(pids, n);
            return -1;
        }
    }
    return 0;
}

static int full_restore(const int *pids, int n)
{
    /* Restore every CHECKPOINTED pid; LOCKED pids were already restored
     * and RUNNING ones also unlocked (e.g. by a previous run that failed
     * later, in "remap"), so re-running is safe and lets a resume retry. */
    int failures = 0, *todo = calloc(n, sizeof(int)), nt = 0;
    for (int i = 0; i < n; i++) {
        CUprocessState s;
        if (get_state(pids[i], &s) < 0) { failures++; continue; }
        if (s == CU_PROCESS_STATE_LOCKED || s == CU_PROCESS_STATE_RUNNING) continue;
        if (s != CU_PROCESS_STATE_CHECKPOINTED) {
            fprintf(stderr, "pid=%d cannot restore from state %s\n",
                    pids[i], state_name(s));
            failures++;
            continue;
        }
        todo[nt++] = pids[i];
    }
    failures += each_par(todo, nt, do_restore);
    free(todo);
    if (failures) {
        fprintf(stderr, "%d pid(s) not restored; restored pids stay LOCKED "
                        "(re-run full-restore to retry)\n", failures);
        return -1;
    }

    for (int i = 0; i < n; i++) {
        CUprocessState s;
        if (get_state(pids[i], &s) < 0) failures++;
        else if (s == CU_PROCESS_STATE_LOCKED && do_unlock(pids[i]) < 0) failures++;
    }
    return failures ? -1 : 0;
}

/* ── Thread freeze (ptrace) ───────────────────────────────────────────── */

struct frozen {
    int *tids;
    int *sigs;  /* signal caught while stopping, re-injected on thaw */
    int n, cap;
};

static int frozen_has(const struct frozen *f, int tid)
{
    for (int i = 0; i < f->n; i++)
        if (f->tids[i] == tid) return 1;
    return 0;
}

/* 1 if tid is libnvsnap_gpushare's control thread. */
static int is_ctl_thread(int pid, int tid)
{
    char path[64], comm[32] = "";
    snprintf(path, sizeof(path), "/proc/%d/task/%d/comm", pid, tid);
    FILE *fp = fopen(path, "r");
    if (!fp) return 0;
    if (!fgets(comm, sizeof(comm), fp)) comm[0] = 0;
    fclose(fp);
    comm[strcspn(comm, "\n")] = 0;
    return !strcmp(comm, GPUSHARE_THREAD);
}

/* Stop every thread of pid except the CUDA restore thread, which the
 * driver needs to run checkpoint/restore inside the process, and the
 * libnvsnap_gpushare control thread, which releases/remaps shared memory. */
static int freeze_pid(int pid, struct frozen *f)
{
    int keep = -1;
    CUresult r = fn_restore_tid ? fn_restore_tid(pid, &keep) : CUDA_ERROR_NOT_SUPPORTED;
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "pid=%d get restore thread failed: %s\n", pid, err_name(r));
        return -1;
    }

    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/task", pid);

    /* Re-scan until stable: a thread may spawn another before it is stopped. */
    for (int added = 1; added; ) {
        added = 0;
        DIR *d = opendir(path);
        if (!d) { fprintf(stderr, "pid=%d opendir %s: %s\n", pid, path, strerror(errno)); return -1; }
        struct dirent *e;
        while ((e = readdir(d)) != NULL) {
            int tid = atoi(e->d_name);
            if (tid <= 0 || tid == keep || frozen_has(f, tid) || is_ctl_thread(pid, tid)) continue;
            if (ptrace(PTRACE_SEIZE, tid, 0, 0) != 0) {
                if (errno == ESRCH) continue; /* thread exited */
                fprintf(stderr, "pid=%d tid=%d ptrace seize: %s "
                                "(need CAP_SYS_PTRACE)\n", pid, tid, strerror(errno));
                closedir(d);
                return -1;
            }
            if (f->n == f->cap) {
                f->cap = f->cap ? 2 * f->cap : 64;
                f->tids = realloc(f->tids, f->cap * sizeof(int));
                f->sigs = realloc(f->sigs, f->cap * sizeof(int));
            }
            f->tids[f->n] = tid;
            f->sigs[f->n] = 0;
            f->n++;
            added = 1;

            int st;
            ptrace(PTRACE_INTERRUPT, tid, 0, 0);
            if (waitpid(tid, &st, __WALL) == tid && WIFSTOPPED(st) &&
                (st >> 16) != PTRACE_EVENT_STOP)
                f->sigs[f->n - 1] = WSTOPSIG(st); /* signal-delivery-stop */
        }
        closedir(d);
    }
    printf("pid=%d froze %d thread(s), restore thread %d left running\n",
           pid, f->n, keep);
    return 0;
}

static void thaw(struct frozen *f)
{
    for (int i = 0; i < f->n; i++)
        ptrace(PTRACE_DETACH, f->tids[i], 0, (void *)(long)f->sigs[i]);
    free(f->tids);
    free(f->sigs);
    memset(f, 0, sizeof(*f));
}

static void thaw_all(struct frozen *fz, int n)
{
    for (int i = 0; i < n; i++) thaw(&fz[i]);
}

/* ── Shared GPU memory (libnvsnap_gpushare control socket) ─────────────── */

/* Send cmd to pid's control thread; its reply goes to rep (if not NULL),
 * and is printed unless quiet. Returns 1 if pid has none (it shares no GPU
 * memory), 0 on "ok", -2 on "busy" (retry), -3 if its library predates
 * cmd, -4 if no reply came within ms (0: cmd's own limit), -1 on error. */
static int ctl_rep_ms(int pid, const char *cmd, char *out, size_t outlen, int quiet, int ms)
{
    struct sockaddr_un a = { .sun_family = AF_UNIX };
    int n = snprintf(a.sun_path + 1, sizeof(a.sun_path) - 1, GPUSHARE_SOCK_FMT, pid);
    socklen_t len = offsetof(struct sockaddr_un, sun_path) + 1 + n;
    int s = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (s < 0) return -1;
    /* "release"/"load" move the saved GPU memory: allow for slow disks.
     * "open" waits at most 2 s for the state lock: a pid silent for longer
     * is stuck or dying, and the restore should fail now. The send timeout
     * also bounds connect(), which waits while pid's accept queue is full. */
    int slow = !strncmp(cmd, "release", 7) || !strncmp(cmd, "load", 4);
    struct timeval tv = { slow ? 3600 : !strcmp(cmd, "open") ? 10 : 120, 0 };
    if (ms > 0) tv.tv_sec = ms / 1000, tv.tv_usec = ms % 1000 * 1000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    if (connect(s, (struct sockaddr *)&a, len) != 0) {
        int e = errno;
        close(s);
        if (e != EAGAIN) return 1;  /* no control socket */
        printf("pid=%d %s: err control socket not accepting (%s)\n", pid, cmd, strerror(e));
        return ms > 0 ? -4 : -1;
    }
    /* An abstract name can be bound by anyone in the network namespace:
     * talk only to pid itself (so this tool must run in its pid namespace). */
    struct ucred cr;
    socklen_t cl = sizeof(cr);
    if (getsockopt(s, SOL_SOCKET, SO_PEERCRED, &cr, &cl) != 0 || cr.pid != pid) {
        close(s);
        printf("pid=%d %s: err control socket @" GPUSHARE_SOCK_FMT " is not pid %d's (peer pid %d)\n",
               pid, cmd, pid, pid, cl == sizeof(cr) ? cr.pid : -1);
        return -1;
    }
    char rep[GPUSHARE_REPLY_MAX] = "err no reply (timeout)";
    int timed_out = 0;
    if (send(s, cmd, strlen(cmd) + 1, MSG_NOSIGNAL) < 0) {
        timed_out = errno == EAGAIN || errno == EWOULDBLOCK;
        snprintf(rep, sizeof(rep), "err send: %s", strerror(errno));
    } else {
        ssize_t r = recv(s, rep, sizeof(rep) - 1, 0);
        if (r > 0) rep[r] = 0;
        else timed_out = r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK),
             snprintf(rep, sizeof(rep), "err no reply (%s)", r < 0 ? strerror(errno) : "closed");
    }
    close(s);
    if (!quiet || strncmp(rep, "ok", 2)) printf("pid=%d %s: %s\n", pid, cmd, rep);
    if (out) snprintf(out, outlen, "%s", rep);
    if (timed_out) return -4;
    if (!strncmp(rep, "err busy", 8)) return -2;
    if (!strcmp(rep, "err unknown command")) return -3;
    return strncmp(rep, "ok", 2) ? -1 : 0;
}

static int ctl_rep(int pid, const char *cmd, char *out, size_t outlen, int quiet)
{
    int r = ctl_rep_ms(pid, cmd, out, outlen, quiet, 0);
    return r == -4 ? -1 : r;
}

static int ctl(int pid, const char *cmd) { return ctl_rep(pid, cmd, NULL, 0, 0); }

/* Reopen every pid's gates after a failed or abandoned quiesce: each pid,
 * even after one fails (ctl_all would stop there and leave the rest held).
 * Failures are printed by ctl. */
static void resume_all(const int *pids, int n)
{
    for (int i = 0; i < n; i++) ctl(pids[i], "resume");
}

/* Run cmd on every pid that shares GPU memory. Returns the first error
 * (see ctl), otherwise the number of pids that had a control socket. */
static int ctl_all(const int *pids, int n, const char *cmd)
{
    int count = 0;
    for (int i = 0; i < n; i++) {
        int r = ctl(pids[i], cmd);
        if (r < 0) return r;
        count += r == 0;
    }
    return count;
}

struct ctl_job { int pid; const char *cmd; int r; };

static void *ctl_thread(void *arg)
{
    struct ctl_job *j = arg;
    j->r = ctl(j->pid, j->cmd);
    return NULL;
}

/* ctl_all on every pid at once: for commands that do not talk to peers
 * ("release", "load"), so each process saves/loads its GPU memory in
 * parallel. */
static int ctl_all_par(const int *pids, int n, const char *cmd)
{
    struct ctl_job *j = calloc(n, sizeof(*j));
    pthread_t *t = calloc(n, sizeof(*t));
    int count = 0, err = 0;
    for (int i = 0; i < n; i++) {
        j[i] = (struct ctl_job){ pids[i], cmd, -1 };
        if (pthread_create(&t[i], NULL, ctl_thread, &j[i]) != 0) ctl_thread(&j[i]), t[i] = 0;
    }
    for (int i = 0; i < n; i++) {
        if (t[i]) pthread_join(t[i], NULL);
        if (j[i].r < 0 && !err) err = j[i].r;
        count += j[i].r == 0;
    }
    free(j);
    free(t);
    return err ? err : count;
}

/* Re-create shared mappings in three passes: every process re-creates the
 * GPU memory it saved ("load", all at once), then re-imports (and rejoins
 * its multicast groups) before any binds multicast memory, which blocks
 * until all devices have rejoined. "resume" reopens the launch gate. */
static int fabric_exchange(const int *pids, int n, char *remap, size_t len);
static int local_exchange(const int *pids, int n, char *remap, size_t len);
static char local_dir[32];  /* local_exchange's directory, removed after "remap" */

/* Tell every process the host NUMA node of each GPU it now has, by the
 * GPU's UUID and, with --gpu-map, by the UUID of the GPU it replaces:
 * inside a process restored onto other GPUs the driver still describes
 * the GPUs captured (see "numa" in gpushare.c). Best effort: a library
 * without "numa" (an older capture) answers "err unknown command" and
 * loads as before. */
static void send_numa(const int *pids, int n)
{
    CUuuid now[MAX_GPUS], old[MAX_GPUS];
    int n_now = visible_gpus(now, MAX_GPUS), n_old = 0;
    if (n_now <= 0 || !fn_dev_attr) return;
#if CUDA_VERSION >= 13000
    FILE *fp = gpu_map_file ? fopen(gpu_map_file, "r") : NULL;
    char line[128];
    while (fp && n_old < n_now && fgets(line, sizeof(line), fp))
        if (parse_uuid(line, &old[n_old]) == 0) n_old++;
    if (fp) fclose(fp);
#endif
    for (int i = 0; i < n_now; i++) {
        CUdevice d;
        int node = -1;
        if (fn_dev_get(&d, i) != CUDA_SUCCESS ||
            fn_dev_attr(&node, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, d) != CUDA_SUCCESS || node < 0)
            continue;
        for (int k = 0; k < (i < n_old ? 2 : 1); k++) {
            const unsigned char *b = (const unsigned char *)(k ? old[i] : now[i]).bytes;
            char cmd[64];
            int o = snprintf(cmd, sizeof(cmd), "numa ");
            for (int j = 0; j < 16; j++) o += snprintf(cmd + o, sizeof(cmd) - o, "%02x", b[j]);
            snprintf(cmd + o, sizeof(cmd) - o, " %d", node);
            for (int p = 0; p < n; p++) ctl(pids[p], cmd);
        }
    }
}

/* NVSNAP_GPUSHARE_RESUME_DIAG (see the top). Best effort: an older
 * libnvsnap_gpushare answers "err unknown command" and resumes as before. */
static void resume_diag(const int *pids, int n)
{
    const char *d = getenv("NVSNAP_GPUSHARE_RESUME_DIAG");
    if (!d || !*d) return;
    int is_delay = !strncmp(d, "delay:", 6), delay = is_delay ? atoi(d + 6) : 0;
    char cmd[32];
    snprintf(cmd, sizeof(cmd), "touch %.16s", is_delay ? "none" : d);
    for (int i = 0; i < n; i++) ctl(pids[i], cmd);
    if (delay > 0) {
        printf("resume diag: waiting %d s before the threads run\n", delay);
        sleep(delay);
    }
}

static int remap_all(const int *pids, int n)
{
    char load[512] = "load", remap[600] = "remap";
    send_numa(pids, n);
    if (cache_dir) snprintf(load, sizeof(load), "load %s", cache_dir);
    if (fabric_dir) {  /* a previous cycle's lists (unlink never follows a symlink) */
        char p[512];
        snprintf(p, sizeof(p), "%s/in", fabric_dir);
        unlink(p);
        snprintf(p, sizeof(p), "%s/out", fabric_dir);
        unlink(p);
    }
    int r = ctl_all_par(pids, n, load);
    if (r >= 0 && fabric_dir) r = fabric_exchange(pids, n, remap, sizeof(remap));
    else if (r >= 0) r = local_exchange(pids, n, remap, sizeof(remap));
    if (r >= 0) r = ctl_all(pids, n, remap);
    if (local_dir[0]) {
        char p[64];
        snprintf(p, sizeof(p), "%s/out", local_dir);
        unlink(p);
        if (rmdir(local_dir) != 0) fprintf(stderr, "%s: %s (left behind)\n", local_dir, strerror(errno));
        local_dir[0] = 0;
    }
    if (r >= 0 && (hold_gate || sync_gate)) r = resume_held(pids, n);
    else if (r >= 0) r = ctl_all(pids, n, "resume");
    if (r >= 0) resume_diag(pids, n);
    return r;
}

/* --hold-gate: "resume hold" each pid; a library that predates it resumes
 * and opens its gate at once, as before ("open" comes later, from another
 * process: no lease on this one). --sync-open: "resume hold lease", which
 * takes this tool's lease on the held launches in the same request, so
 * that they are never held without one: this tool's death opens them. A
 * library without it, or one that could not take the lease ("no lease":
 * it let the launches through), is resumed without the hold and counts as
 * not synced (held_fallback). A separate "resume hold" then "lease" would
 * leave the launches held with no lease between the two. */
static int resume_held(const int *pids, int n)
{
    int count = 0;
    for (int i = 0; i < n; i++) {
        char rep[GPUSHARE_REPLY_MAX] = "";
        int r;
        if (sync_gate) {
            r = ctl_rep(pids[i], "resume hold lease", rep, sizeof(rep), 0);
            if (r == -3) r = ctl(pids[i], "resume"), held_fallback += r == 0;
            else if (r == 0 && strstr(rep, "no lease")) held_fallback++;
        } else {
            r = ctl(pids[i], "resume hold");
            if (r == -3) r = ctl(pids[i], "resume"), held_fallback += r == 0;
        }
        if (r < 0) return r;
        count += r == 0;
    }
    return count;
}

/* open: after resume --hold-gate, let every pid's launches through, all at
 * once, so that a pid that does not answer holds no other. A library that
 * predates "open" opened its gate at resume. */
static int open_all(const int *pids, int n)
{
    struct ctl_job *j = calloc(n, sizeof(*j));
    pthread_t *t = calloc(n, sizeof(*t));
    int bad = 0;
    for (int i = 0; i < n; i++) {
        j[i] = (struct ctl_job){ pids[i], "open", -1 };
        if (pthread_create(&t[i], NULL, ctl_thread, &j[i]) != 0) ctl_thread(&j[i]), t[i] = 0;
    }
    for (int i = 0; i < n; i++) {
        if (t[i]) pthread_join(t[i], NULL);
        if (j[i].r < 0 && j[i].r != -3) bad++;
    }
    free(j);
    free(t);
    return bad ? -1 : 0;
}

/* NCCL's verbs (libnvsnap_ibv.so): its queue pairs and keys have new
 * numbers after "load", and their peers here need them. Without
 * --fabric-map the peers are all among pids: merge their lists into a
 * directory of the workload's user (they write their parts) and pass the
 * merged list to "remap" at once. Nothing to do when no pid has NCCL's
 * verbs open (an older library answers "err unknown command"). */
static int local_exchange(const int *pids, int n, char *remap, size_t len)
{
    char rep[GPUSHARE_REPLY_MAX];
    int any = 0;
    for (int i = 0; i < n && !any; i++) {
        int d = 0;
        any = ctl_rep(pids[i], "ibv", rep, sizeof(rep), 1) == 0 && sscanf(rep, "ok ibv %d", &d) == 1 && d > 0;
    }
    if (!any) return 0;
    char path[64];
    struct stat st;
    snprintf(local_dir, sizeof(local_dir), "/tmp/nvsnap-ibv-XXXXXX");
    snprintf(path, sizeof(path), "/proc/%d", pids[0]);
    if (!mkdtemp(local_dir) || stat(path, &st) != 0 || chown(local_dir, st.st_uid, st.st_gid) != 0) {
        fprintf(stderr, "%s: %s\n", local_dir, strerror(errno));
        return -1;
    }
    const char *saved = fabric_dir;
    fabric_dir = local_dir;
    int r = fabric_exchange(pids, n, remap, len);
    fabric_dir = saved;
    return r;
}

/* Multi-node NVLink: memory shared across nodes is imported by fabric
 * handle, and fabric handles change across a restore. After "load", every
 * process has exported its shared memory again: collect old -> new into
 * DIR/out, then wait for DIR/in, the lists of all nodes merged by whoever
 * drives the nodes, and pass it to "remap". */
static int fabric_exchange(const int *pids, int n, char *remap, size_t len)
{
    char in[512], out[512], part[600], name[32], cmd[700], line[300];
    snprintf(in, sizeof(in), "%s/in", fabric_dir);
    snprintf(out, sizeof(out), "%s/out", fabric_dir);
    /* The session directory belongs to the workload's user, and this tool
     * is often root: every name in it is opened relative to the directory
     * and never through a symlink the workload planted. */
    int dfd = open(fabric_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) { fprintf(stderr, "%s: %s\n", fabric_dir, strerror(errno)); return -1; }
    unlinkat(dfd, "out.tmp", 0);
    int ofd = openat(dfd, "out.tmp", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    FILE *o = ofd < 0 ? NULL : fdopen(ofd, "w");
    if (!o) {
        fprintf(stderr, "%s/out.tmp: %s\n", fabric_dir, strerror(errno));
        if (ofd >= 0) close(ofd);
        close(dfd);
        return -1;
    }
    int nh = 0;
    for (int i = 0; i < n; i++) {
        snprintf(name, sizeof(name), "out.%d", pids[i]);
        snprintf(part, sizeof(part), "%s/%s", fabric_dir, name);
        snprintf(cmd, sizeof(cmd), "fabmap %s", part);
        if (ctl(pids[i], cmd) < 0) {
            fclose(o);
            unlinkat(dfd, name, 0);
            unlinkat(dfd, "out.tmp", 0);
            close(dfd);
            return -1;
        }
        int pfd = openat(dfd, name, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        FILE *f = pfd < 0 ? NULL : fdopen(pfd, "r");
        if (!f && pfd >= 0) close(pfd);
        while (f && fgets(line, sizeof(line), f)) { fputs(line, o); nh++; }
        if (f) fclose(f);
        unlinkat(dfd, name, 0);
    }
    int r = fclose(o) != 0 || renameat(dfd, "out.tmp", dfd, "out") != 0 ? -1 : 0;
    if (r < 0) fprintf(stderr, "%s: %s\n", out, strerror(errno)), unlinkat(dfd, "out.tmp", 0);
    close(dfd);
    if (r < 0) return -1;
    if (fabric_dir == local_dir) {  /* local_exchange: every peer is here */
        printf("verbs map: %d line(s) in %s\n", nh, out);
        snprintf(remap, len, "remap %s", out);
        return 0;
    }
    printf("fabric map: %d handle(s) in %s; waiting for %s\n", nh, out, in);
    for (int t = 0; access(in, R_OK) != 0; t++) {
        if (t >= 6000) { fprintf(stderr, "no %s after 600 s\n", in); return -1; }
        usleep(100000);
    }
    snprintf(remap, len, "remap %s", in);
    return 0;
}

/* ── suspend / resume ─────────────────────────────────────────────────── */

#define STATE_DIR "/tmp/nvsnap-gpu-suspend"

/* The state directory has a predictable path in /tmp, where another user
 * could create it first and plant symlinks for this tool (often root) to
 * follow. Use it only if it is a directory owned by us that no one else can
 * write to, and open files in it relative to it, never through a symlink. */
static int state_dir(void)
{
    static int fd = -1;
    struct stat st;
    if (fd >= 0) return fd;
    if (mkdir(STATE_DIR, 0700) != 0 && errno != EEXIST) {
        fprintf(stderr, STATE_DIR ": %s\n", strerror(errno));
        return -1;
    }
    int d = open(STATE_DIR, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (d < 0 || fstat(d, &st) != 0 || st.st_uid != geteuid() || (st.st_mode & 077)) {
        fprintf(stderr, STATE_DIR ": not a directory of uid %d with mode 0700 (%s); refusing to use it\n",
                (int)geteuid(), d < 0 ? strerror(errno) : "wrong owner or mode");
        if (d >= 0) close(d);
        return -1;
    }
    return fd = d;
}

/* Name of pid's state file in the state directory. */
static void state_path(char *buf, size_t len, int pid, const char *ext)
{
    snprintf(buf, len, "%d.%s", pid, ext);
}

static int state_open(const char *name, int flags)
{
    int d = state_dir();
    return d < 0 ? -1 : openat(d, name, flags | O_NOFOLLOW | O_CLOEXEC, 0600);
}

static FILE *state_fopen(const char *name)
{
    int fd = state_open(name, O_RDONLY);
    FILE *fp = fd >= 0 ? fdopen(fd, "r") : NULL;
    if (fd >= 0 && !fp) close(fd);
    return fp;
}

static int state_exists(const char *name)
{
    int d = state_dir();
    return d >= 0 && faccessat(d, name, F_OK, AT_SYMLINK_NOFOLLOW) == 0;
}

static void state_unlink(const char *name)
{
    int d = state_dir();
    if (d >= 0) unlinkat(d, name, 0);
}

static void write_file(const char *name, const char *text)
{
    int fd = state_open(name, O_WRONLY | O_CREAT | O_TRUNC);
    if (fd < 0) return;
    ssize_t __attribute__((unused)) w = write(fd, text, strlen(text));
    close(fd);
}

/* Wait until every thread of pid is in stopped state ('T'). */
static int wait_all_stopped(int pid)
{
    char path[64], stat[512];
    snprintf(path, sizeof(path), "/proc/%d/task", pid);
    for (int tries = 0; tries < 100; tries++) {
        int running = 0;
        DIR *d = opendir(path);
        if (!d) return -1;
        struct dirent *e;
        while ((e = readdir(d)) != NULL) {
            if (e->d_name[0] == '.') continue;
            char sp[384];
            snprintf(sp, sizeof(sp), "%s/%s/stat", path, e->d_name);
            FILE *fp = fopen(sp, "r");
            if (!fp) continue;
            /* state is the field after "(comm)" */
            if (fgets(stat, sizeof(stat), fp)) {
                char *p = strrchr(stat, ')');
                if (p && p[1] == ' ' && p[2] != 'T' && p[2] != 't') running++;
            }
            fclose(fp);
        }
        closedir(d);
        if (!running) return 0;
        usleep(10000);
    }
    fprintf(stderr, "pid=%d: threads still running after SIGSTOP\n", pid);
    return -1;
}

/* A process's CLOCK_MONOTONIC offset (its time namespace's), in ns. */
static int mono_offset(const char *pid, long long *ns)
{
    char path[64], name[32];
    long long sec, nsec;
    snprintf(path, sizeof(path), "/proc/%s/timens_offsets", pid);
    FILE *f = fopen(path, "re");
    if (!f) return -1;
    int r = -1;
    while (r < 0 && fscanf(f, "%31s %lld %lld", name, &sec, &nsec) == 3)
        if (strcmp(name, "monotonic") == 0) *ns = sec * 1000000000LL + nsec, r = 0;
    fclose(f);
    return r;
}

/* --clock-at: how far pid's CLOCK_MONOTONIC is from clock_at now, in ns
 * (as CRIU's timens_wait_dumped_clocks: ours, less our offset, plus its). */
static int clock_behind(int pid, long long *ns)
{
    char p[16];
    long long self, its;
    struct timespec ts;
    snprintf(p, sizeof(p), "%d", pid);
    if (mono_offset("self", &self) < 0 || mono_offset(p, &its) < 0) {
        fprintf(stderr, "pid=%d --clock-at: timens_offsets: %s\n", pid, strerror(errno));
        return -1;
    }
    clock_gettime(CLOCK_MONOTONIC, &ts);
    *ns = clock_at - (ts.tv_sec * 1000000000LL + ts.tv_nsec - self + its);
    return 0;
}

static void wait_clock(int pid)
{
    long long d;
    if (clock_behind(pid, &d) < 0) return;  /* checked before the freeze */
    printf("pid=%d clock %.3fs %s the dump\n", pid, (d < 0 ? -d : d) / 1e9, d > 0 ? "behind" : "past");
    if (d <= 0) return;
    struct timespec w = { d / 1000000000LL, d % 1000000000LL };
    while (nanosleep(&w, &w) != 0 && errno == EINTR) {}
}

/* Resume without a holder: pids are CHECKPOINTED and possibly SIGSTOPped
 * (after stop + CRIU restore). Freeze everything but the restore threads,
 * SIGCONT, restore + unlock, thaw. */
static int open_synced(const int *pids, int n);

static int resume_unheld(const int *pids, int n)
{
    if (load_api(pids, n) < 0) return -1;
    sync_gate = fabric_dir && sync_open_ms;
    long long d;
    if (clock_at >= 0 && clock_behind(pids[0], &d) < 0) return -1;
    struct frozen *fz = calloc(n, sizeof(*fz));
    int rc = -1;
    for (int i = 0; i < n; i++)
        if (freeze_pid(pids[i], &fz[i]) < 0) goto out;
    for (int i = 0; i < n; i++) kill(pids[i], SIGCONT);
    for (int i = 0; i < n; i++)  /* wait for SIGCONT to reach the restore thread */
        for (int t = 0; t < 500 && is_stopped(pids[i]); t++) usleep(10000);
    if (full_restore(pids, n) < 0) goto out;
    if (remap_all(pids, n) < 0) {
        /* Restored and unlocked, but shared mappings are missing: running
         * would fault on them. Stay frozen; re-run resume. */
        for (int i = 0; i < n; i++) kill(pids[i], SIGSTOP);
        thaw_all(fz, n);
        fprintf(stderr, "remap failed; pids left SIGSTOPped\n");
        free(fz);
        return -1;
    }
    rc = 0;
out:
    if (rc == 0) {
        if (clock_at >= 0) wait_clock(pids[0]);  /* every pid is in one time namespace */
        thaw_all(fz, n);
        printf("thawed all pids\n");
        /* --sync-open: the pids run, their launches held until every node
         * has resumed. A pid that then fails to open is not CHECKPOINTED,
         * but may be held for good: the resume fails. */
        if (sync_gate && open_synced(pids, n) < 0) {
            fprintf(stderr, "resumed, but not every pid's GPU launches were let through (open failed above)\n");
            rc = -1;
        }
    } else {
        /* Do not let CHECKPOINTED threads run: leave them stopped. */
        for (int i = 0; i < n; i++) kill(pids[i], SIGSTOP);
        thaw_all(fz, n);
        fprintf(stderr, "resume failed; pids left SIGSTOPped (re-run resume)\n");
    }
    free(fz);
    return rc;
}

/* Holder: runs in the background, owns the ptrace freeze. */
/* A suspend failed: undo the driver lock or checkpoint (locked), then
 * what "release" dropped (shared), and say whether the workload runs. */
static void undo(const int *pids, int n, int locked, int shared)
{
    int bad = locked ? rollback(pids, n) : 0;
    if (shared && remap_all(pids, n) < 0) bad++;
    if (bad) fprintf(stderr, "suspend failed and so did the rollback: the workload may be stuck (errors above)\n");
    else fprintf(stderr, "suspend failed; rolled back, the workload runs as before\n");
}

/* Multi-node NVLink: a node that releases memory while another still runs
 * kernels that read it crashes those kernels, and a node's in-flight
 * collectives wait for the ranks other nodes hold. So each attempt to
 * quiesce is a vote: write DIR/q ("<attempt> ok" or "<attempt> busy") and
 * wait for DIR/d, written by whoever drives the nodes once every node has
 * voted: "<attempt> go" if all are quiesced, else "<attempt> retry", or
 * "<attempt> abort" once the session cannot succeed (a node is gone, or the
 * driver's quiesce deadline passed: it keeps the nodes' deadline, so they
 * stop at the same attempt). Returns 1 for go, 0 for retry, -1 on abort or
 * when deadline (now_ms() time) passes with no verdict.
 *
 * A node that gives up at its deadline first takes back an "ok" vote: left
 * in DIR/q, a late driver could still count it and send "go" to the other
 * nodes, which would release while this one rolls back. It then waits a
 * while for a verdict the driver may already be sending: a "go" decided
 * before the vote was taken back is followed, not rolled back. The wait
 * covers a delivery the driver retries for a while (an agent unreachable
 * for a moment); it ends as soon as any verdict arrives. */
static double now_ms(void);

#define VOTE_WITHDRAW_MS 20000  /* the driver retries a verdict each poll: every 200 ms to an agent that
                                  * refuses, about every 20 s to one that does not answer */

/* The session directory belongs to the workload's user, and this tool is
 * often root: the vote is written relative to the directory, to a file it
 * creates itself, never through a symlink the workload planted. */
static int write_vote(int dfd, int attempt, int quiesced)
{
    char line[64];
    int len = snprintf(line, sizeof(line), "%d %s\n", attempt, quiesced ? "ok" : "busy");
    unlinkat(dfd, "q.tmp", 0);
    int fd = openat(dfd, "q.tmp", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    struct stat mine, published;
    int ok = fd >= 0 && write(fd, line, len) == len && fstat(fd, &mine) == 0;
    if (ok && renameat(dfd, "q.tmp", dfd, "q") != 0) ok = 0;
    /* The workload may swap q.tmp between the write and the rename: the
     * vote counts only if DIR/q is the file written here. */
    if (ok && (fstatat(dfd, "q", &published, AT_SYMLINK_NOFOLLOW) != 0 ||
               published.st_dev != mine.st_dev || published.st_ino != mine.st_ino)) {
        errno = EEXIST;
        ok = 0;
    }
    if (fd >= 0 && close(fd) != 0) ok = 0;
    if (!ok) {
        fprintf(stderr, "%s/q: %s\n", fabric_dir, strerror(errno));
        unlinkat(dfd, "q.tmp", 0);
        return -1;
    }
    return 0;
}

/* Reads the verdict in DIR/d: non-blocking, and a regular file only (the
 * workload could put a FIFO there). Anything else is no verdict yet. */
static void read_verdict(int dfd, int *attempt, char verdict[16])
{
    char line[64];
    struct stat st;
    int fd = openat(dfd, "d", O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd >= 0 && (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))) close(fd), fd = -1;
    if (fd < 0) return;
    ssize_t r = read(fd, line, sizeof(line) - 1);
    close(fd);
    line[r > 0 ? r : 0] = 0;
    sscanf(line, "%d %15s", attempt, verdict);
}

static int node_vote_in(int dfd, const char *d, int attempt, int quiesced, double deadline)
{
    if (write_vote(dfd, attempt, quiesced) < 0) return -1;
    int withdrawn = 0;
    for (;;) {
        int a = -1;
        char verdict[16] = "";
        read_verdict(dfd, &a, verdict);
        if (a == attempt) {
            if (!strcmp(verdict, "abort")) {
                printf("quiesce: the vote was aborted at attempt %d: rolling back\n", attempt);
                return -1;
            }
            if (!strcmp(verdict, "go") && withdrawn)
                printf("quiesce: \"go\" for attempt %d came after the deadline, before the vote was taken back: "
                       "going on\n", attempt);
            /* A "retry" after the deadline: the caller rolls back. */
            return !strcmp(verdict, "go");
        }
        if (now_ms() >= deadline) {
            if (withdrawn || !quiesced) break;
            if (write_vote(dfd, attempt, 0) < 0) return -1;
            withdrawn = 1;
            deadline = now_ms() + VOTE_WITHDRAW_MS;
        }
        usleep(100000);
    }
    fprintf(stderr, "no verdict in %s for attempt %d by the deadline\n", d, attempt);
    return -1;
}

static int node_vote(int attempt, int quiesced, double deadline)
{
    char d[512];
    snprintf(d, sizeof(d), "%s/d", fabric_dir);
    int dfd = open(fabric_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) {
        fprintf(stderr, "%s: %s\n", fabric_dir, strerror(errno));
        return -1;
    }
    int r = node_vote_in(dfd, d, attempt, quiesced, deadline);
    close(dfd);
    return r;
}

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

/* Bring the held ranks (see "hold" in gpushare.c) to a point where all
 * have drained at once, then quiesce them: while any rank is busy, let one
 * held launch through on each drained one. A drained rank has seen every
 * collective it launched complete, so it is behind or level with every
 * peer, and one launch at a time never takes it past them. nudge: these
 * ranks had all drained but another node's had not (they wait for these):
 * let one launch through on each first. Returns what ctl_all returns for
 * "quiesce", -2 if they did not all drain (a busy rank waits for another
 * node, or for work the gate does not hold), -1 on error. Its polls and
 * steps share its 10 s: a rank that stops answering ends it as busy then,
 * so that the other ranks are not held past the vote while one request
 * waits out its own limit. The final "quiesce" keeps its own. */
#define CATCH_UP_MS 10000
static int catch_up(const int *pids, int n, int nudge)
{
    char rep[GPUSHARE_REPLY_MAX];
    int *st = calloc(n, sizeof(*st));  /* -2 busy, -1 no control socket, else launches held */
    double t0 = now_ms(), last = t0;
    int steps = 0, r = -2;
    for (;;) {
        int busy = 0, err = 0;
        for (int i = 0; i < n && !err; i++) {
            int left = (int)(t0 + CATCH_UP_MS - now_ms());
            int c = left <= 0 ? -4 : ctl_rep_ms(pids[i], "poll", rep, sizeof(rep), 1, left);
            if (c == 1) st[i] = -1;
            else if (c < 0) err = c;
            else if (sscanf(rep, "ok idle %d", &st[i]) != 1) st[i] = -2, busy++;
        }
        if (err == -4) break;  /* out of time: busy */
        if (err) { r = err; break; }
        /* One at a time: a quiescing process asks its peers' control
         * threads about imports it has not matched yet ("whose"). */
        if (!busy && !nudge) { r = ctl_all(pids, n, "quiesce"); break; }
        int stepped = 0;
        for (int i = 0; i < n && !err; i++) {
            if (st[i] <= 0) continue;
            int left = (int)(t0 + CATCH_UP_MS - now_ms());
            int c = left <= 0 ? -4 : ctl_rep_ms(pids[i], "step", rep, sizeof(rep), 1, left);
            if (c < 0) err = c;
            else stepped += !strcmp(rep, "ok stepped");
        }
        if (err == -4) break;
        if (err) { r = err; break; }
        nudge = 0;
        double t = now_ms();
        if (stepped) steps += stepped, last = t;
        else if (t - last > 2000) break;  /* stuck */
        else usleep(1000);
        if (t - t0 > CATCH_UP_MS) break;
    }
    printf("catch-up: %d launch(es) let through in %.0f ms: %s\n", steps, now_ms() - t0,
           r >= 0 ? "quiesced" : r == -2 ? "busy" : "failed");
    free(st);
    return r;
}

/* Wait for the next whole second of the wall clock at least 300 ms away.
 * Nodes that read a verdict at about the same time hold their ranks at the
 * same instant, so the ranks of one node are not far ahead of another's. */
static void wait_slot(void)
{
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    t.tv_sec += t.tv_nsec >= 700000000L ? 2 : 1;
    t.tv_nsec = 0;
    while (clock_nanosleep(CLOCK_REALTIME, TIMER_ABSTIME, &t, NULL) == EINTR) {}
}

/* Attempts in a row that keep the ranks held (catching up across nodes)
 * before all are let go and held again at a common instant. */
#define HOLD_ROUNDS 8

#define SYNC_OPEN_UNSYNCED "GPU launches let through before every node resumed"

/* --sync-open: after resume_unheld resumed the pids with their launches held,
 * report this node resumed (DIR/resumed, "<token>") and let the launches
 * through once the driver answers "<token> open" in DIR/o, or anyway on
 * "<token> abort" or after sync_open_ms with no answer (see the top). The
 * token, this tool's pid and round, keeps a verdict for another tool or
 * round from counting; a verdict left from one is removed first. DIR
 * belongs to the workload's user: every name is opened relative to it,
 * never through a symlink. Returns what open_all returns. */
static int sync_round;
static int open_synced(const int *pids, int n)
{
    char tok[32], line[96], why[160] = "", t[32], v[16];
    snprintf(tok, sizeof(tok), "%d-%d", (int)getpid(), sync_round++);
    int got = 0;  /* 1 open, -1 abort */
    int dfd = open(fabric_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) snprintf(why, sizeof(why), "%s: %s", fabric_dir, strerror(errno));
    if (dfd >= 0) {
        if (unlinkat(dfd, "o", 0) != 0 && errno != ENOENT)
            fprintf(stderr, "%s/o: %s (a verdict left there is ignored: its token is not this one)\n", fabric_dir, strerror(errno));
        unlinkat(dfd, "resumed.tmp", 0);
        int fd = openat(dfd, "resumed.tmp", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
        int len = snprintf(line, sizeof(line), "%s\n", tok);
        int ok = fd >= 0 && write(fd, line, len) == len;
        if (fd >= 0 && close(fd) != 0) ok = 0;
        if (!ok || renameat(dfd, "resumed.tmp", dfd, "resumed") != 0) {
            snprintf(why, sizeof(why), "cannot report resumed in %s: %s", fabric_dir, strerror(errno));
            unlinkat(dfd, "resumed.tmp", 0);
        }
    }
    if (!why[0]) {
        printf("sync-open: resumed with launches held (%s); waiting up to %u ms for every node\n", tok, sync_open_ms);
        double t0 = now_ms();
        while (!got) {
            /* Non-blocking, and a regular file only: the workload could
             * put a FIFO there, whose open or read would block past the
             * deadline. Anything else is no verdict yet. */
            int fd = openat(dfd, "o", O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
            struct stat st;
            if (fd >= 0 && (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))) close(fd), fd = -1;
            if (fd >= 0) {
                ssize_t r = read(fd, line, sizeof(line) - 1);
                close(fd);
                line[r > 0 ? r : 0] = 0;
                if (sscanf(line, "%31s %15s", t, v) == 2 && !strcmp(t, tok))
                    got = !strcmp(v, "open") ? 1 : !strcmp(v, "abort") ? -1 : 0;
            }
            if (got) break;
            if (now_ms() - t0 >= sync_open_ms) {
                snprintf(why, sizeof(why), "no verdict in %s/o after %u ms", fabric_dir, sync_open_ms);
                break;
            }
            usleep(100000);
        }
        if (got < 0) snprintf(why, sizeof(why), "the driver answered abort (a node did not resume, or not in time)");
    }
    if (dfd >= 0) close(dfd);
    int r = open_all(pids, n);
    if (got > 0 && held_fallback)
        snprintf(why, sizeof(why), "%d process(es) without \"resume hold lease\" (or its lease) opened at their resume",
                 held_fallback);
    if (got > 0 && !held_fallback) {
        /* A failed open is reported by the caller. */
        if (r == 0) printf("sync-open: every node resumed: launches let through\n");
    } else printf("sync-open: %s; " SYNC_OPEN_UNSYNCED "\n", why);
    return r;
}

/* ── Memory guard ─────────────────────────────────────────────────────── */

#ifndef GPUSHARE_CGROUP_ROOT
#define GPUSHARE_CGROUP_ROOT "/sys/fs/cgroup"  /* the host tests build with another */
#endif
#define GUARD_MARGIN (2LL << 30)

/* A cgroup v2 file of pid's cgroup as a number (key: that line of a flat
 * keyed file, as memory.stat; "a+b": the sum of those lines, from one read
 * so they describe one moment): -1 for "max", -2 if it cannot be read. Run
 * without a cgroup namespace of its own, the tool sees the host's path for
 * pid; the container's mount shows the container's cgroup at its root. */
static long long cg_read(int pid, const char *file, const char *key)
{
    char p[1100], line[512], cg[512] = "";
    snprintf(p, sizeof(p), "/proc/%d/cgroup", pid);
    FILE *f = fopen(p, "r");
    while (f && fgets(line, sizeof(line), f))
        if (!strncmp(line, "0::", 3)) snprintf(cg, sizeof(cg), "%s", line + 3), cg[strcspn(cg, "\n")] = 0;
    if (f) fclose(f);
    snprintf(p, sizeof(p), GPUSHARE_CGROUP_ROOT "%s/%s", cg, file);
    if (!(f = fopen(p, "r"))) {
        snprintf(p, sizeof(p), GPUSHARE_CGROUP_ROOT "/%s", file);
        if (!(f = fopen(p, "r"))) return -2;
    }
    long long v = -2;
    if (!key) {
        if (fgets(line, sizeof(line), f)) v = !strncmp(line, "max", 3) ? -1 : strtoll(line, NULL, 10);
        fclose(f);
        return v;
    }
    int want = 1, got = 0;
    for (const char *k = key; (k = strchr(k, '+')); k++) want++;
    v = 0;
    while (got < want && fgets(line, sizeof(line), f)) {
        size_t kl = strcspn(line, " ");
        for (const char *k = key; *k; k += strcspn(k, "+"), k += *k == '+')
            if (kl == strcspn(k, "+") && !strncmp(line, k, kl)) { v += strtoll(line + kl + 1, NULL, 10); got++; }
    }
    fclose(f);
    return got == want ? v : -2;
}

/* How many GPU members the --fabric-map session has, from DIR/members
 * (written by whoever drives it); -1 if it does not say. The directory is
 * the workload's: read without following a link. */
static int fabric_members(void)
{
    int dfd = open(fabric_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC), fd, n = -1;
    char b[16] = "";
    if (dfd < 0) return -1;
    if ((fd = openat(dfd, "members", O_RDONLY | O_NOFOLLOW | O_CLOEXEC)) >= 0) {
        ssize_t got = read(fd, b, sizeof(b) - 1);
        char *e;
        long v = got > 0 ? strtol(b, &e, 10) : -1;
        if (got > 0 && e != b && v > 0 && v < 100000) n = (int)v;
        close(fd);
    }
    close(dfd);
    return n;
}

/* Bytes of GPU memory the pids hold, from NVML; -1 (with why) if unknown. */
static long long gpu_held(const int *pids, int n, char *why, size_t wl)
{
    void *h = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) { snprintf(why, wl, "cannot load libnvidia-ml.so.1"); return -1; }
    __typeof__(nvmlInit_v2) *init = dlsym(h, "nvmlInit_v2");
    __typeof__(nvmlShutdown) *fini = dlsym(h, "nvmlShutdown");
    __typeof__(nvmlDeviceGetCount_v2) *count = dlsym(h, "nvmlDeviceGetCount_v2");
    __typeof__(nvmlDeviceGetHandleByIndex_v2) *dev = dlsym(h, "nvmlDeviceGetHandleByIndex_v2");
    __typeof__(nvmlDeviceGetComputeRunningProcesses_v3) *procs = dlsym(h, "nvmlDeviceGetComputeRunningProcesses_v3");
    long long sum = -1;
    unsigned nd = 0;
    int matched = 0;
    if (!init || !fini || !count || !dev || !procs) snprintf(why, wl, "libnvidia-ml.so.1 lacks an entry point");
    else if (init() != NVML_SUCCESS) snprintf(why, wl, "nvmlInit failed");
    else {
        if (count(&nd) != NVML_SUCCESS) snprintf(why, wl, "nvmlDeviceGetCount failed");
        else sum = 0;
        for (unsigned d = 0; sum >= 0 && d < nd; d++) {
            nvmlDevice_t dh;
            nvmlProcessInfo_t info[256];
            unsigned np = 256;
            if (dev(d, &dh) != NVML_SUCCESS || procs(dh, &np, info) != NVML_SUCCESS) {
                snprintf(why, wl, "cannot list the processes on GPU %u", d);
                sum = -1;
            }
            for (unsigned k = 0; sum >= 0 && k < np; k++)
                for (int i = 0; i < n; i++) {
                    if ((int)info[k].pid != pids[i]) continue;
                    if (info[k].usedGpuMemory == (unsigned long long)NVML_VALUE_NOT_AVAILABLE) {
                        snprintf(why, wl, "NVML does not report pid %d's GPU memory", pids[i]);
                        sum = -1;
                    } else sum += info[k].usedGpuMemory, matched = 1;
                }
        }
        fini();
    }
    dlclose(h);
    /* A pid without a context has no record, but NVML listing none of them
     * means it reports pids from another pid namespace: their memory is
     * unknown, not 0. */
    if (sum >= 0 && !matched) snprintf(why, wl, "NVML lists none of the pids (another pid namespace?)"), sum = -1;
    return sum;
}

/* After "release", once the pids are locked: the driver checkpoint copies
 * the GPU memory the pids still hold into their host memory. Refuse (-1)
 * if that would not fit in the container's memory limit, less
 * GUARD_MARGIN: the copy would get the container OOM-killed. The headroom counts the page cache the kernel
 * reclaims before it OOM-kills, or a container near its limit with cache
 * (the store's writes, model files) is refused for nothing: the file LRU
 * pages, memory.stat active_file + inactive_file. tmpfs pages sit on the
 * anon LRUs and mlocked ones on the unevictable LRU, so neither is in it
 * (file less shmem less unevictable takes locked /dev/shm pages off twice).
 * Without NVML or a cgroup v2 limit it cannot tell, says so and lets the
 * suspend go on (0).
 *
 * It refuses in a --fabric-map session too; holder decides how far to roll
 * back (without --memory-vote, only a session of one member, DIR/members,
 * rolls back: other nodes were not asked and go on). The pids are one
 * container's. */
/* The container's host memory headroom for pid: limit less usage plus
 * the page cache the kernel reclaims first (see memory_guard). 0 with
 * *room and *cache set, 1 if there is no limit, -1 if none is readable. */
static int host_room(int pid, long long *room, long long *cache)
{
    /* No read sees cache and usage at one moment: cache, usage, cache,
     * usage. The cache counts only from a sample where both cache reads
     * and both usage reads agree: reclaimed and refilled between the
     * reads, it could be credited while usage no longer shows it
     * reclaimable. A few tries; with no agreeing sample no cache is room
     * and the larger usage counts. The headroom errs low, never high. */
    long long max = cg_read(pid, "memory.max", NULL), lru = -1, cur = -1, lru2 = -1, cur2 = -1;
    for (int t = 0; t < 8; t++) {
        lru = cg_read(pid, "memory.stat", "active_file+inactive_file");
        cur = cg_read(pid, "memory.current", NULL);
        lru2 = cg_read(pid, "memory.stat", "active_file+inactive_file");
        cur2 = cg_read(pid, "memory.current", NULL);
        if (lru == lru2 && cur == cur2) break;
    }
    if (max == -1) return 1;
    if (max < 0 || cur < 0) return -1;
    *cache = lru >= 0 && lru == lru2 && cur == cur2 ? lru : 0;
    if (cur2 > cur) cur = cur2;
    *room = max - cur + *cache;
    return 0;
}

/* Before any process releases, while the vote can still stop every node
 * at no cost: what the checkpoint will put into host memory is the GPU
 * memory the pids hold (NVML) less what "release" saves ("plan") to the
 * store. Without --store, release keeps what it saves in host memory too
 * (valloc_save, xdrop_save_all), so all of it counts, and so do the host
 * allocations it saves (plan's second number), which NVML does not count.
 * Refuse (-1) if it would not fit the container's headroom less
 * GUARD_MARGIN; in a --fabric-map session too, as nothing is released yet.
 * Without NVML, a limit, or a library that answers "plan" (an older one),
 * it says so and leaves the decision to memory_guard (0). A process too busy
 * to answer gives -2: the caller treats the attempt as a busy quiesce. The DeepSeek
 * capture this guards against: ~165 GB left per prefill container against
 * ~74 GB of headroom; the copy got every container OOM-killed and no
 * rollback could follow. */
static int plan_guard(const int *pids, int n)
{
    char why[128] = "", rep[GPUSHARE_REPLY_MAX];
    long long held = gpu_held(pids, n, why, sizeof(why)), saves = 0, hsaves = 0, room = 0, cache = 0;
    /* Without NVML's figure every pid is still asked: a busy one means no
     * release on this quiesce. */
    int unknown = held < 0;  /* every pid is asked: a busy one after an unknown answer still gives -2 */
    for (int i = 0; i < n; i++) {
        int r = ctl_rep(pids[i], "plan", rep, sizeof(rep), 1);
        unsigned long long b = 0, hb = 0;
        if (r == 1) continue;  /* shares no GPU memory: releases nothing */
        /* Busy (its state lock): no plan, and no release without one. */
        if (r == -2) { printf("memory plan: pid %d is busy; quiescing again\n", pids[i]); return -2; }
        if (r == -3) { printf("memory plan: pid %d's library predates \"plan\"; checked after release\n", pids[i]); unknown = 1; continue; }
        /* hb: host allocations release copies (absent from an older library: 0). */
        if (r < 0 || sscanf(rep, "ok plan %llu %llu", &b, &hb) < 1) {
            printf("memory plan: pid %d: %s; checked after release\n", pids[i], rep);
            unknown = 1;
            continue;
        }
        saves += (long long)b;
        hsaves += (long long)hb;
    }
    if (held < 0) { printf("memory plan: %s; checked after release\n", why); return 0; }
    if (unknown) return 0;
    /* Without --store, release copies the host allocations it saves into
     * host memory before it frees them, as it does GPU memory: count both. */
    long long need = !store_dir ? held + hsaves : held > saves ? held - saves : 0;
    if (!store_dir && hsaves)
        printf("memory plan: release copies %lld MiB of host allocations into host memory (no --store)\n", hsaves >> 20);
    const char *saved = store_dir ? "saved to the store by release" : "kept in host memory by release (no --store)";
    int h = host_room(pids[0], &room, &cache);
    if (h == 1) { printf("memory plan: checkpoint will copy %lld MiB into host memory; no memory limit\n", need >> 20); return 0; }
    if (h < 0) { printf("memory plan: no cgroup v2 memory limit readable for pid %d; checked after release\n", pids[0]); return 0; }
    if (need + GUARD_MARGIN <= room) {
        printf("memory plan: checkpoint will copy %lld MiB into host memory (%lld MiB held, %lld MiB %s); "
               "%lld MiB headroom\n", need >> 20, held >> 20, saves >> 20, saved, room >> 20);
        return 0;
    }
    printf("refused: the checkpoint would copy %lld MiB of GPU memory into host memory, over the container's "
           "%lld MiB headroom (less a %lld MiB margin): %lld MiB held, %lld MiB %s; nothing released\n",
           need >> 20, room >> 20, GUARD_MARGIN >> 20, held >> 20, saves >> 20, saved);
    return -1;
}

/* What the guard measured: need is the bytes the driver checkpoint would
 * copy, room the container's headroom (0 when usage is at or over the
 * limit, which cgroup v2 allows for a while), unlimited set when there is
 * no limit; known 0 (with why) when either cannot be told. */
struct guard { long long need, room, cache; int known, unlimited; char why[128]; };

static void memory_measure(const int *pids, int n, struct guard *g)
{
    memset(g, 0, sizeof(*g));
    g->need = gpu_held(pids, n, g->why, sizeof(g->why));
    if (g->need < 0) return;
    int h = host_room(pids[0], &g->room, &g->cache);
    if (h == 1) { g->unlimited = g->known = 1; return; }
    if (h < 0) { snprintf(g->why, sizeof(g->why), "no cgroup v2 memory limit readable for pid %d", pids[0]); return; }
    if (g->room < 0) g->room = 0;
    g->known = 1;
}

/* 1 if the measured copy does not fit, with the margin. */
static int guard_over(const struct guard *g)
{
    return g->known && !g->unlimited && g->need + GUARD_MARGIN > g->room;
}

static void refused_line(const struct guard *g)
{
    printf("refused: the checkpoint would copy %lld MiB of GPU memory into host memory, over the container's "
           "%lld MiB headroom (less a %lld MiB margin)\n", g->need >> 20, g->room >> 20, GUARD_MARGIN >> 20);
}

static int memory_guard(const int *pids, int n)
{
    struct guard g;
    memory_measure(pids, n, &g);
    long long need = g.need, room = g.room, cache = g.cache;
    if (!g.known) { printf("memory guard: %s; not checked\n", g.why); return 0; }
    if (g.unlimited) { printf("memory guard: checkpoint copies %lld MiB into host memory; no memory limit\n", need >> 20); return 0; }
    if (!guard_over(&g)) {
        printf("memory guard: checkpoint copies %lld MiB into host memory; %lld MiB headroom (%lld MiB of it page cache)\n",
               need >> 20, room >> 20, cache >> 20);
        return 0;
    }
    refused_line(&g);
    return -1;
}

/* --memory-vote: the guard across the nodes of a --fabric-map session.
 * Every node has released and locked by now, so a refusal must stop all
 * of them:
 * each writes its measured figures to DIR/m, "<attempt> fit|refuse|unknown
 * <need MiB> <headroom MiB>" (headroom -1: no limit; unknown: NVML or the
 * limit cannot be read), and waits for DIR/md, written by whoever drives
 * the nodes once every node has: "<attempt> go" if none refused, else
 * "<attempt> abort". attempt is the quiesce attempt that got "go". The
 * driver sends one verdict per attempt to every node and never changes it.
 *
 * The driver counts only a vote it has claimed: it renames DIR/m to
 * DIR/mc (on the node's filesystem, an atomic step) and reads DIR/mc. A
 * node that voted "fit" or "unknown" and has no verdict by deadline tries
 * to take its vote back by removing DIR/m. One of the two wins:
 *   - the removal succeeds: the driver never read this vote, so it cannot
 *     send "go" to any node for this attempt. The node writes "refuse" to
 *     DIR/m (so that the driver aborts the others at once) and rolls back.
 *   - the removal fails (the driver claimed the vote, or DIR/m cannot be
 *     removed): the vote may count toward a "go". The node waits another
 *     memory_vote_ms for the verdict and follows it. With none, it neither
 *     rolls back nor goes on, since another node may have been told "go":
 *     it stays released with its launches held (MVOTE_UNDECIDED), and the
 *     agent replaces the group.
 * A node that voted "refuse" gives up at deadline: no driver sends "go" over
 * a "refuse". So a node rolls back only on "abort" or when no node can be
 * told "go", and a node told "go" checkpoints: no two nodes of an attempt
 * act on different outcomes. Returns 1 for go, 0 for abort, -1 with no
 * verdict and no "go" possible (roll back), MVOTE_UNDECIDED with no verdict
 * and a "go" possible. */
#define MVOTE_UNDECIDED (-2)
static int write_mvote(int dfd, const char *line)
{
    unlinkat(dfd, "m.tmp", 0);
    int fd = openat(dfd, "m.tmp", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    int len = (int)strlen(line), ok = fd >= 0 && write(fd, line, len) == len;
    if (fd >= 0 && close(fd) != 0) ok = 0;
    if (!ok || renameat(dfd, "m.tmp", dfd, "m") != 0) {
        fprintf(stderr, "%s/m: %s\n", fabric_dir, strerror(errno));
        unlinkat(dfd, "m.tmp", 0);
        return -1;
    }
    return 0;
}

/* How memory_vote ended without a verdict, for holder's "refused:" line. */
static const char *mvote_why = "";

static int memory_vote(const int *pids, int n, int attempt, double deadline, struct guard *g)
{
    char line[160], v[16];
    memory_measure(pids, n, g);
    const char *mine = !g->known ? "unknown" : guard_over(g) ? "refuse" : "fit";
    if (!g->known) printf("memory guard: %s; voting unknown\n", g->why);
    else if (g->unlimited) printf("memory guard: checkpoint copies %lld MiB into host memory; no memory limit; voting fit\n", g->need >> 20);
    else printf("memory guard: checkpoint copies %lld MiB into host memory; %lld MiB headroom (%lld MiB of it page cache); "
                "voting %s\n", g->need >> 20, g->room >> 20, g->cache >> 20, mine);
    int dfd = open(fabric_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) { fprintf(stderr, "%s: %s\n", fabric_dir, strerror(errno)); mvote_why = "no vote written"; return -1; }
    snprintf(line, sizeof(line), "%d %s %lld %lld\n", attempt, mine, g->need < 0 ? -1 : g->need >> 20,
             !g->known ? -2 : g->unlimited ? -1 : g->room >> 20);
    int r = -2, counted = 0;
    if (write_mvote(dfd, line) < 0) r = -1, mvote_why = "no vote written";  /* no vote: nothing to count */
    while (r == -2) {
        /* A regular file only, read without blocking: the directory is the
         * workload's, which could put a FIFO there. */
        int fd = openat(dfd, "md", O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC), a = -1;
        struct stat st;
        if (fd >= 0 && (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))) close(fd), fd = -1;
        if (fd >= 0) {
            ssize_t got = read(fd, line, sizeof(line) - 1);
            close(fd);
            line[got > 0 ? got : 0] = 0;
            if (sscanf(line, "%d %15s", &a, v) == 2 && a == attempt && (!strcmp(v, "go") || !strcmp(v, "abort"))) {
                r = !strcmp(v, "go");
                if (r && counted)
                    printf("memory vote: \"go\" for attempt %d came after the deadline: going on\n", attempt);
                break;
            }
        }
        if (now_ms() >= deadline) {
            if (counted) {
                fprintf(stderr, "no verdict in %s/md for attempt %d, and this node's vote may count toward a \"go\"\n",
                        fabric_dir, attempt);
                r = MVOTE_UNDECIDED;
                break;
            }
            if (!strcmp(mine, "refuse")) {
                fprintf(stderr, "no verdict in %s/md for attempt %d by the deadline\n", fabric_dir, attempt);
                mvote_why = "this node voted refuse, so no node can be told \"go\"";
                r = -1;
                break;
            }
            /* Take the vote back before the driver claims it (DIR/mc). */
            if (unlinkat(dfd, "m", 0) == 0) {
                snprintf(line, sizeof(line), "%d refuse %lld %lld\n", attempt, g->need < 0 ? -1 : g->need >> 20,
                         !g->known ? -2 : g->unlimited ? -1 : g->room >> 20);
                if (write_mvote(dfd, line) < 0)
                    fprintf(stderr, "%s/m: cannot write \"refuse\" (above); the other nodes give up at their own "
                            "deadline\n", fabric_dir);
                printf("memory vote: no verdict for attempt %d by the deadline: vote taken back before the driver "
                       "read it\n", attempt);
                mvote_why = "this node took its vote back before the driver read it, so no node can be told \"go\"";
                r = -1;
                break;
            }
            int e = errno;
            if (e == ENOENT)
                printf("memory vote: no verdict for attempt %d by the deadline, and the driver has read this node's "
                       "vote: waiting up to %u ms for its verdict\n", attempt, memory_vote_ms);
            else
                printf("memory vote: no verdict for attempt %d by the deadline, and the vote cannot be taken back "
                       "(%s/m: %s): waiting up to %u ms for the driver's verdict\n", attempt, fabric_dir, strerror(e),
                       memory_vote_ms);
            counted = 1;
            deadline = now_ms() + memory_vote_ms;
        }
        usleep(100000);
    }
    close(dfd);
    return r;
}

/* After a memory vote's "abort": every node rolls back. Their resumes
 * re-bind multicast memory across the nodes, so this node's launches stay
 * held until every node has resumed (sync-open, DIR/resumed and DIR/o),
 * or memory_vote_ms. Every node writes its handle list (DIR/out) and its
 * resumed marker, even one that released nothing (no process with a
 * control socket: an empty list), as its resume after a checkpoint does:
 * the driver merges every node's list before any node gets DIR/in, and
 * opens only once every node has resumed, so a node that skipped them
 * would leave its peers' rollback waiting with their launches held. Such
 * a node's workload runs whatever the exchange does: its failure is the
 * peers' (they wait for the list, bounded), not a rollback failure here.
 * what names the failure ("suspend refused", "suspend failed"). Returns 0
 * if the workload runs as before. A failure prints the line the agent
 * reads as a source left suspended (gpushare.go, suspendRollbackFailed). */
static int memory_rollback(const int *pids, int n, int shared, int locked, const char *what)
{
    sync_gate = 1;
    sync_open_ms = memory_vote_ms;
    int stuck = locked && rollback(pids, n);  /* a process left locked cannot run */
    int r = remap_all(pids, n);  /* even so: the other nodes wait for this node's list */
    if (r >= 0) r = open_synced(pids, n);
    int bad = stuck || (shared && r < 0);
    if (r < 0 && !bad)
        fprintf(stderr, "no process here released GPU memory, so the workload runs; the handle exchange or "
                "sync-open with the other nodes failed (above)\n");
    if (bad) fprintf(stderr, "%s; suspend failed and so did the rollback: the "
                     "workload may be stuck (errors above)\n", what);
    else fprintf(stderr, "%s; rolled back, the workload runs as before\n", what);
    return bad ? -1 : 0;
}

/* A node that cannot take part in the memory vote (its "release" or its
 * lock failed)
 * votes "refuse" for attempt, with unknown figures, so that the driver
 * aborts the others at once instead of leaving them to their deadline.
 * Returns -1 if the vote cannot be written: the others then give up at
 * their own deadline. */
static int mvote_refuse(int attempt)
{
    char line[64];
    int dfd = open(fabric_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    snprintf(line, sizeof(line), "%d refuse -1 -2\n", attempt);
    int r = dfd < 0 ? -1 : write_mvote(dfd, line);
    if (dfd < 0) fprintf(stderr, "%s: %s\n", fabric_dir, strerror(errno));
    if (dfd >= 0) close(dfd);
    if (r < 0) fprintf(stderr, "cannot vote \"refuse\" (above); the other nodes give up at their own deadline\n");
    return r;
}

static int holder(const int *pids, int n, unsigned timeout_ms, int report_fd)
{
    struct frozen *fz = calloc(n, sizeof(*fz));
    char path[256], buf[32];
    int ok = 0;

    if (load_api(pids, n) < 0) goto out;

    /* Processes that share GPU memory drop their shared mappings first:
     * CUDA calls block once locked. "hold" holds the app's launches in
     * libnvsnap_gpushare's gate (until "resume"), catch_up lets the ranks
     * behind catch up, and "quiesce" checks every process can release; only
     * then does any process "release". Busy: GPU work waits on work not
     * launched yet (e.g. a peer's NCCL kernel on another node). With other
     * nodes, the ranks stay held and catch up over the next attempts. A
     * library without "hold" quiesces one process at a time: busy reopens
     * and retries. */
    int shared = 0;
    if (fabric_dir) {  /* a previous suspend's votes, relative to DIR: a path of any length */
        static const char *const stale[] = { "q", "d", "m", "md", "mc" };
        int dfd = open(fabric_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (dfd < 0) { fprintf(stderr, "%s: %s\n", fabric_dir, strerror(errno)); goto out; }
        for (size_t i = 0; i < sizeof(stale) / sizeof(stale[0]); i++) {
            /* A memory vote or verdict left over would be read as this
             * suspend's (attempts start at 0 again): no vote without
             * removing it. */
            if (unlinkat(dfd, stale[i], 0) != 0 && errno != ENOENT && memory_vote_ms && stale[i][0] == 'm') {
                fprintf(stderr, "%s/%s: %s: a previous memory vote file cannot be removed\n", fabric_dir, stale[i],
                        strerror(errno));
                close(dfd);
                goto out;
            }
        }
        close(dfd);
    }
    /* The deadline is wall-clock time: an attempt takes far longer than its
     * 250 ms pause (a busy pid waits up to 2 s to drain, a catch-up up to
     * 10 s, and a node's vote waits for every other node's), so counting
     * attempts let a 120 s timeout run for 27 minutes. With --fabric-map the
     * driver ends the session at the deadline with an "abort" verdict, the
     * same attempt on every node; this node's own deadline, a minute later,
     * only covers a driver that never answers. */
    /* --timeout-ms 0 waits forever, on one node only: main refuses it with
     * --fabric-map. */
    double deadline = timeout_ms ? now_ms() + timeout_ms + (fabric_dir ? 60000 : 0) : 1e300;
    int catchup = 1, holding = 0, nudge = 0, vote_attempt = 0;
    for (int tries = 0;; tries++) {
        int r = -3;
        if (catchup) {
            if (!holding && fabric_dir) wait_slot();
            r = ctl_all_par(pids, n, "hold");  /* after a quiesce: launches only */
            if (r == -3) catchup = 0;  /* nothing held */
            else if (r >= 0) holding = 1, r = catch_up(pids, n, nudge);
        }
        if (!catchup) r = ctl_all(pids, n, "quiesce");
        nudge = 0;
        if (r < 0 && r != -2) { resume_all(pids, n); goto out; }
        /* Each time quiesced, before voting "ok": every process's
         * allocations are known and none is released. Every quiesce, not
         * the first only: between attempts the processes run (or keep
         * running host code while held) and may allocate more. A refusal
         * votes "busy", so no "go" counts this node, then gives up: the
         * driver aborts the other nodes (a member that fails ends the
         * session). */
        int plan = r >= 0 ? plan_guard(pids, n) : 0;
        if (plan == -2) r = -2;  /* as a busy quiesce: resumed or held, voted "busy", tried again */
        if (plan == -1) {
            if (fabric_dir) {
                int dfd = open(fabric_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
                if (dfd >= 0) {
                    write_vote(dfd, tries, 0);
                    close(dfd);
                }
            }
            resume_all(pids, n);
            goto out;
        }
        /* Busy with no other node to wait for (or an older library): start over. */
        if (r == -2 && (!holding || !fabric_dir)) resume_all(pids, n), holding = 0;
        if (fabric_dir) {  /* every node must be quiesced before any releases */
            int v = node_vote(tries, r >= 0, deadline);
            if (v < 0) { resume_all(pids, n); goto out; }
            if (v == 1) { shared = r > 0; vote_attempt = tries; break; }
            if (holding && (tries + 1) % HOLD_ROUNDS) nudge = r >= 0;  /* keep holding: catch up */
            else {
                if (r >= 0 || holding) resume_all(pids, n);
                holding = 0;
            }
        } else if (r >= 0) {
            shared = r > 0;
            break;
        }
        if (now_ms() >= deadline) {
            if (holding) resume_all(pids, n);
            printf("quiesce: not quiesced after %d attempt(s) in %u ms: rolling back\n", tries + 1,
                   timeout_ms + (fabric_dir ? 60000 : 0));
            goto out;
        }
        if (!holding) usleep(250000);
    }
    char release[600] = "release";
    if (store_dir) snprintf(release, sizeof(release), "release %s %s%s%s", store_dir, ckpt_dir,
                            cache_dir ? " " : "", cache_dir ? cache_dir : "");
    if (shared && ctl_all_par(pids, n, release) < 0) {
        if (memory_vote_ms) {
            /* The other nodes have released and wait for this node's
             * vote: refuse, so that they are aborted, and roll back with
             * them (handle list and resumed marker), as on an abort. */
            printf("release failed (above): voting refuse, so that every node of the session rolls back\n");
            mvote_refuse(vote_attempt);
            memory_rollback(pids, n, shared, 0, "suspend failed");
        } else undo(pids, n, 0, shared);
        goto out;
    }
    if (lock_all(pids, n, timeout_ms) < 0) {
        if (memory_vote_ms) {  /* as a failed release: the others wait for this node's vote */
            printf("lock failed (above): voting refuse, so that every node of the session rolls back\n");
            mvote_refuse(vote_attempt);
            memory_rollback(pids, n, shared, 1, "suspend failed");
        } else undo(pids, n, 1, shared);
        goto out;
    }
    /* The memory guard measures only now: locked, the processes make no
     * CUDA call until the unlock, so NVML's figure is what the driver
     * checkpoint copies. Measured before the lock, an allocation through a
     * path the shim does not hold (cuMemAllocPitch, managed memory, arrays,
     * a module load) could land after it, and the plan before release
     * cannot hold those either. */
    if (memory_vote_ms) {
        struct guard g;
        int v = memory_vote(pids, n, vote_attempt, now_ms() + timeout_ms, &g);
        if (v == MVOTE_UNDECIDED) {
            /* Not rolled back: a node told "go" has released for good, and
             * this one's remap would wait on its handles. The processes stay
             * released and locked until the agent replaces the group, which
             * the line below asks for (suspendRollbackFailed). */
            printf("refused: no memory vote verdict, and this node's vote may have counted toward a \"go\" another "
                   "node took: neither checkpointed nor rolled back\n");
            fprintf(stderr, "suspend failed and so did the rollback: not attempted after a memory vote with no "
                    "verdict; the workload stays released and locked (replace it)\n");
            goto out;
        }
        if (v != 1) {
            if (guard_over(&g)) refused_line(&g);
            else if (v == 0) printf("refused: the memory vote was aborted: another node refused (its checkpoint would not "
                                    "fit in its host memory, or it had no verdict in time)\n");
            else printf("refused: no memory vote verdict by the deadline (%s)\n", mvote_why);
            memory_rollback(pids, n, shared, 1, "suspend refused");
            goto out;
        }
    } else if (memory_guard(pids, n) < 0) {
        if (fabric_dir && shared && fabric_members() != 1) {
            /* No memory vote: the other nodes were not asked and go on to
             * checkpoint, so this node's remap would wait on handles they
             * never send (with nothing released here, undo only unlocks). Neither checkpoint (the copy would get the
             * container OOM-killed) nor roll back: the processes stay
             * released and locked, and the line below asks the agent to
             * replace them (suspendRollbackFailed). */
            fprintf(stderr, "suspend failed and so did the rollback: not attempted in a --fabric-map session of "
                    "other nodes without --memory-vote; the workload stays released and locked (replace it)\n");
            goto out;
        }
        undo(pids, n, 1, shared);
        goto out;
    }
    for (int i = 0; i < n; i++) {
        if (freeze_pid(pids[i], &fz[i]) < 0) {
            thaw_all(fz, n);
            undo(pids, n, 1, shared);
            goto out;
        }
    }
    if (each_par(pids, n, do_checkpoint)) {
        undo(pids, n, 1, shared); /* restore runs on the (unfrozen) restore thread */
        thaw_all(fz, n);
        goto out;
    }
    ok = 1;

out:;
    /* Block the control signals before anyone can learn this holder exists:
     * a resume or stop sent between the success report and the block would
     * take its default action and kill the holder, losing the freeze while
     * GPU state stays checkpointed. Blocked, they wait for sigwait below. */
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGUSR1);
    sigaddset(&set, SIGUSR2);
    sigaddset(&set, SIGTERM);
    sigaddset(&set, SIGINT);
    sigprocmask(SIG_BLOCK, &set, NULL);

    snprintf(buf, sizeof(buf), "%d\n", ok ? (int)getpid() : 0);
    for (int i = 0; ok && i < n; i++) {
        state_path(path, sizeof(path), pids[i], "holder");
        write_file(path, buf);
    }
    if (write(report_fd, ok ? "1" : "0", 1) != 1) { /* parent gone */ }
    close(report_fd);
    if (!ok) { free(fz); return 1; }

    /* Hold the freeze until resume (SIGUSR1/SIGTERM/SIGINT) or stop (SIGUSR2). */

    char result[256];
    state_path(result, sizeof(result), pids[0], "result");
    for (;;) {
        int sig;
        sigwait(&set, &sig);
        if (sig == SIGUSR2) {
            /* SIGSTOP first: the traced threads stop again as soon as they
             * are detached, and the untraced restore thread stops now. */
            for (int i = 0; i < n; i++) kill(pids[i], SIGSTOP);
            thaw_all(fz, n);
            int ok_stop = 1;
            for (int i = 0; i < n; i++) ok_stop &= wait_all_stopped(pids[i]) == 0;
            printf("stop: all pids SIGSTOPped, holder exiting (%s)\n", ok_stop ? "ok" : "FAILED");
            for (int i = 0; i < n; i++) {
                state_path(path, sizeof(path), pids[i], "holder");
                state_unlink(path);
            }
            write_file(result, ok_stop ? "ok\n" : "fail\n");
            free(fz);
            return ok_stop ? 0 : 1;
        }
        printf("resume requested (signal %d)\n", sig);
        if (full_restore(pids, n) == 0 && remap_all(pids, n) >= 0) break;
        /* Stay frozen: a thawed CHECKPOINTED process would crash. */
        write_file(result, "fail\n");
    }
    thaw_all(fz, n);
    printf("thawed all pids\n");
    for (int i = 0; i < n; i++) {
        state_path(path, sizeof(path), pids[i], "holder");
        state_unlink(path);
    }
    write_file(result, "ok\n");
    free(fz);
    return 0;
}

static void cat_file(const char *name, long from)
{
    char line[512];
    FILE *fp = state_fopen(name);
    if (!fp) return;
    fseek(fp, from, SEEK_SET);
    while (fgets(line, sizeof(line), fp)) fputs(line, stdout);
    fclose(fp);
}

static int suspend(const int *pids, int n, unsigned timeout_ms)
{
    char log[256], path[256];
    int fds[2];

    if (state_dir() < 0) return -1;
    state_path(path, sizeof(path), pids[0], "holder");
    if (state_exists(path)) {
        fprintf(stderr, "pid=%d already suspended (" STATE_DIR "/%s exists)\n", pids[0], path);
        return -1;
    }
    state_path(log, sizeof(log), pids[0], "log");
    if (pipe(fds) != 0) return -1;

    /* Fork before any CUDA call: CUDA is not usable across fork(). */
    pid_t child = fork();
    if (child < 0) return -1;
    if (child == 0) {
        close(fds[0]);
        setsid();
        int fd = state_open(log, O_WRONLY | O_CREAT | O_TRUNC);
        if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); close(fd); }
        int nul = open("/dev/null", O_RDONLY);
        if (nul >= 0) { dup2(nul, 0); close(nul); }
        setvbuf(stdout, NULL, _IOLBF, 0);
        _exit(holder(pids, n, timeout_ms, fds[1]));
    }
    close(fds[1]);
    char ok = '0';
    if (read(fds[0], &ok, 1) != 1) ok = '0';
    close(fds[0]);
    cat_file(log, 0);
    if (ok != '1') {
        waitpid(child, NULL, 0);
        return -1;
    }
    printf("suspended; holder pid=%d (log: " STATE_DIR "/%s)\n", child, log);
    return 0;
}

static int signal_holder(const int *pids, int sig, unsigned timeout_s);

static int resume(const int *pids, int n, unsigned timeout_s)
{
    char hp[256];
    state_path(hp, sizeof(hp), pids[0], "holder");
    if (state_exists(hp)) {
        if (hold_gate) printf("--hold-gate: not for an in-place resume; launches go through at once\n");
        if (clock_at >= 0) printf("--clock-at: not for an in-place resume; ignored\n");
        /* The stop failed after the suspend: the holder resumes and opens
         * at once, so the caller learns this node was not held. */
        if (sync_open_ms) printf("sync-open: only after stop; " SYNC_OPEN_UNSYNCED "\n");
        return signal_holder(pids, SIGUSR1, timeout_s);
    }
    return resume_unheld(pids, n);
}

static int signal_holder(const int *pids, int sig, unsigned timeout_s)
{
    char path[256], result[256], log[256];
    state_path(path, sizeof(path), pids[0], "holder");
    state_path(result, sizeof(result), pids[0], "result");
    state_path(log, sizeof(log), pids[0], "log");

    FILE *fp = state_fopen(path);
    if (!fp) { fprintf(stderr, "pid=%d is not suspended (no " STATE_DIR "/%s)\n", pids[0], path); return -1; }
    int holder_pid = 0;
    if (fscanf(fp, "%d", &holder_pid) != 1) holder_pid = 0;
    fclose(fp);
    if (holder_pid <= 0 || kill(holder_pid, 0) != 0) {
        fprintf(stderr, "holder for pid=%d is gone; pids are no longer frozen\n", pids[0]);
        state_unlink(path);
        return -1;
    }

    struct stat st;
    long log_off = state_dir() >= 0 && fstatat(state_dir(), log, &st, AT_SYMLINK_NOFOLLOW) == 0 ? (long)st.st_size : 0;
    state_unlink(result);
    if (kill(holder_pid, sig) != 0) { perror("kill holder"); return -1; }
    for (unsigned waited = 0; !state_exists(result); waited++) {
        if (waited >= timeout_s * 10) { fprintf(stderr, "holder timed out\n"); return -1; }
        usleep(100000);
    }
    char buf[16] = "";
    fp = state_fopen(result);
    if (fp) { if (!fgets(buf, sizeof(buf), fp)) buf[0] = 0; fclose(fp); }
    cat_file(log, log_off);
    state_unlink(result);
    if (strncmp(buf, "ok", 2) != 0) {
        fprintf(stderr, "holder reported failure; pids stay frozen + CHECKPOINTED (retry)\n");
        return -1;
    }
    return 0;
}

static int parse_pid(const char *s, int *out)
{
    char *end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || *end || v <= 0 || v > 0x7fffffff) return -1;
    *out = (int)v;
    return 0;
}

/* ── Chunk cache (see --cache) ────────────────────────────────────────── */

#define CHUNK_MAX (64UL << 20)  /* libnvsnap_gpushare's STAGE_SIZE */

static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

struct prefetch { const char *store, *cache; char **hashes; int n, next; size_t copied, cached, failed; pthread_mutex_t mu; };

static void chunk_file(const char *root, const char *hash, char *out, size_t n)
{
    snprintf(out, n, "%s/chunks/%.2s/%s", root, hash, hash);
}

static int open_direct(const char *path, int flags)
{
    int fd = open(path, flags | O_DIRECT | O_CLOEXEC, 0644);
    return fd >= 0 || errno == EEXIST ? fd : open(path, flags | O_CLOEXEC, 0644);
}

/* Read up to len bytes (wr: write len bytes) of buf; returns the count.
 * Some filesystems accept O_DIRECT at open and fail the I/O with EINVAL:
 * carry on buffered. */
static ssize_t full_io(int fd, int wr, char *buf, size_t len)
{
    size_t done = 0;
    while (done < len) {
        ssize_t k = wr ? write(fd, buf + done, len - done) : read(fd, buf + done, len - done);
        int fl;
        if (k < 0 && errno == EINVAL && (fl = fcntl(fd, F_GETFL)) >= 0 && (fl & O_DIRECT) &&
            fcntl(fd, F_SETFL, fl & ~O_DIRECT) == 0) continue;
        if (k < 0 && errno == EINTR) continue;
        if (k < 0) return -1;
        if (k == 0) break;
        done += k;
    }
    return done;
}

/* Create a temp file next to dst, under a random name: writers in other
 * pods (same pids, other pid namespaces) share the cache. */
static int open_tmp(const char *dst, char *tmp, size_t n, int direct)
{
    for (int i = 0; i < 8; i++) {
        unsigned long long r;
        /* the system call, not the glibc 2.25 wrapper: the binaries run in
         * workload images back to glibc 2.17 */
        if (syscall(SYS_getrandom, &r, sizeof(r), 0) != (long)sizeof(r)) return -1;
        snprintf(tmp, n, "%s.%016llx.tmp", dst, r);
        int fd = direct ? open_direct(tmp, O_WRONLY | O_CREAT | O_EXCL)
                        : open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (fd >= 0 || errno != EEXIST) return fd;
    }
    return -1;
}

static void *prefetch_thread(void *arg)
{
    struct prefetch *p = arg;
    void *buf;
    if (posix_memalign(&buf, 4096, CHUNK_MAX)) return NULL;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        int i = p->next++;
        pthread_mutex_unlock(&p->mu);
        if (i >= p->n) break;
        char src[1024], dst[1024], tmp[1100];
        chunk_file(p->cache, p->hashes[i], dst, sizeof(dst));
        if (access(dst, F_OK) == 0) { __atomic_add_fetch(&p->cached, 1, __ATOMIC_RELAXED); continue; }
        chunk_file(p->store, p->hashes[i], src, sizeof(src));
        int in = open_direct(src, O_RDONLY);
        ssize_t len = in < 0 ? -1 : full_io(in, 0, buf, CHUNK_MAX);
        if (in >= 0) close(in);
        *strrchr(dst, '/') = 0;  /* <cache>/chunks/xx: create both levels */
        *strrchr(dst, '/') = 0;
        mkdir(dst, 0755);
        dst[strlen(dst)] = '/';
        mkdir(dst, 0755);
        dst[strlen(dst)] = '/';
        int out = len > 0 ? open_tmp(dst, tmp, sizeof(tmp), len % 4096 == 0) : -1;
        ssize_t w = out >= 0 ? full_io(out, 1, buf, len) : 0;
        /* synced before the rename: a crash never leaves a torn chunk under its name */
        if (out >= 0 && w == len && fdatasync(out) != 0) w = -1;
        if (out >= 0) close(out);
        if (len <= 0 || out < 0 || w < len || rename(tmp, dst) != 0) {
            if (out >= 0) unlink(tmp);
            fprintf(stderr, "prefetch %s failed\n", p->hashes[i]);
            __atomic_add_fetch(&p->failed, 1, __ATOMIC_RELAXED);
            continue;
        }
        __atomic_add_fetch(&p->copied, (size_t)len, __ATOMIC_RELAXED);
    }
    free(buf);
    return NULL;
}

/* Copy every chunk of checkpoint ckpt (its gpu-*.chunks lists) from store
 * into cache, with 16 threads. */
static int cache_prefetch(const char *store, const char *ckpt, const char *cache)
{
    struct prefetch p = { .store = store, .cache = cache, .mu = PTHREAD_MUTEX_INITIALIZER };
    int cap = 0;
    DIR *d = opendir(ckpt);
    if (!d) { fprintf(stderr, "%s: %s\n", ckpt, strerror(errno)); return -1; }
    struct dirent *e;
    while ((e = readdir(d))) {
        size_t l = strlen(e->d_name);
        if (l < 7 || strcmp(e->d_name + l - 7, ".chunks")) continue;
        char path[1024], line[128];
        snprintf(path, sizeof(path), "%s/%s", ckpt, e->d_name);
        FILE *fp = fopen(path, "r");
        while (fp && fgets(line, sizeof(line), fp)) {
            line[strcspn(line, "\n")] = 0;
            if (strlen(line) != 32) continue;
            if (p.n == cap) p.hashes = realloc(p.hashes, (cap = cap ? 2 * cap : 1024) * sizeof(char *));
            p.hashes[p.n++] = strdup(line);
        }
        if (fp) fclose(fp);
    }
    closedir(d);
    qsort(p.hashes, p.n, sizeof(char *), cmp_str);
    int u = 0;
    for (int i = 0; i < p.n; i++) if (!u || strcmp(p.hashes[i], p.hashes[u - 1])) p.hashes[u++] = p.hashes[i];
    p.n = u;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    pthread_t t[16];
    for (int i = 0; i < 16; i++) pthread_create(&t[i], NULL, prefetch_thread, &p);
    for (int i = 0; i < 16; i++) pthread_join(t[i], NULL);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double secs = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    printf("prefetched %zu MiB of %d chunk(s) in %.1fs (%.1f GB/s), %zu already cached, %zu failed\n",
           p.copied >> 20, p.n, secs, p.copied / secs / 1e9, p.cached, p.failed);
    return p.failed ? -1 : 0;
}

struct centry { time_t mtime; off_t size; char *path; };

static int cmp_mtime(const void *a, const void *b)
{
    const struct centry *x = a, *y = b;
    return x->mtime < y->mtime ? -1 : x->mtime > y->mtime;
}

/* Evict least recently used chunks (mtime: libnvsnap_gpushare touches a chunk
 * on every cache hit) once the cache exceeds max bytes, down to 80% of it;
 * chunks used in the last 10 minutes stay (a restore may be reading them).
 * Leftover temp files older than an hour go too. */
static int cache_gc(const char *cache, unsigned long long max)
{
    char top[1024];
    snprintf(top, sizeof(top), "%s/chunks", cache);
    DIR *d = opendir(top);
    if (!d) { fprintf(stderr, "%s: %s\n", top, strerror(errno)); return -1; }
    struct centry *v = NULL;
    int n = 0, cap = 0, tmps = 0;
    unsigned long long total = 0;
    time_t now = time(NULL);
    struct dirent *e;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        char sub[1300];
        snprintf(sub, sizeof(sub), "%s/%s", top, e->d_name);
        DIR *sd = opendir(sub);
        struct dirent *f;
        while (sd && (f = readdir(sd))) {
            if (f->d_name[0] == '.') continue;
            char path[1600];
            struct stat st;
            snprintf(path, sizeof(path), "%s/%s", sub, f->d_name);
            if (stat(path, &st) != 0) continue;
            if (strstr(f->d_name, ".tmp")) {
                if (now - st.st_mtime > 3600 && unlink(path) == 0) tmps++;
                continue;
            }
            if (n == cap) v = realloc(v, (cap = cap ? 2 * cap : 1024) * sizeof(*v));
            v[n++] = (struct centry){ st.st_mtime, st.st_size, strdup(path) };
            total += st.st_size;
        }
        if (sd) closedir(sd);
    }
    closedir(d);
    unsigned long long freed = 0, before = total;
    int gone = 0;
    if (total > max) {
        qsort(v, n, sizeof(*v), cmp_mtime);
        for (int i = 0; i < n && total > max / 10 * 8; i++) {
            if (now - v[i].mtime < 600) break;  /* sorted: the rest are newer */
            if (unlink(v[i].path) == 0) { total -= v[i].size; freed += v[i].size; gone++; }
        }
    }
    printf("cache %s: %d chunk(s), %llu GiB -> %llu GiB (limit %llu GiB): evicted %d chunk(s), %llu GiB; "
           "removed %d stale temp file(s)\n", cache, n, before >> 30, total >> 30, max >> 30, gone, freed >> 30, tmps);
    for (int i = 0; i < n; i++) free(v[i].path);
    free(v);
    return 0;
}

static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s [--timeout-ms N] <action> <pid> [pid ...]\n"
        "Actions: state, lock, checkpoint, restore, unlock\n"
        "         full-save    (lock all, then checkpoint all; rollback on failure)\n"
        "         full-restore (restore all, then unlock all)\n"
        "         suspend      (full-save + freeze CPU threads until resume)\n"
        "         stop         (after suspend: leave pids SIGSTOPped for CRIU dump)\n"
        "         resume       (restore + unlock all, then thaw)\n"
        "         open         (after resume --hold-gate: let the pids' GPU launches through)\n"
        "         mx-pause     (before suspend: ModelExpress drops its NIXL/RDMA state)\n"
        "         mx-resume    (after open: ModelExpress registers and republishes again)\n"
        "         nixl-pause   (before suspend: vLLM's NIXL KV connector drops its RDMA state)\n"
        "         nixl-resume  (after open: the connector comes back under a new engine id)\n"
        "         gpus [FILE]  (print or write the visible GPU UUIDs, for --gpu-map)\n"
        "         probe        (is the one visible GPU usable? prints ok or the failing\n"
        "                       step and CUDA error; exit 0, 2 on a failure, 1 if it cannot ask)\n"
        "--libcuda PATH: (probe) the driver library to load (default libcuda.so.1)\n"
        "--host H: (mx-resume, nixl-resume) the address peers reach this pod at (its IP)\n"
        "--timeout-ms N: lock timeout per pid (default 10000, 0 = wait forever; not with --fabric-map)\n"
        "--gpu-map FILE: restore GPUs listed in FILE onto the GPUs visible here\n"
        "--store S --ckpt-dir C: (suspend) libnvsnap_gpushare processes save GPU memory\n"
        "         to chunk store S; C lists the chunks of this checkpoint\n"
        "--cache DIR: (suspend, resume) node-local cache of the chunk store\n"
        "--fabric-map DIR: (suspend, resume) multi-node NVLink: after load, write the new\n"
        "         fabric handles to DIR/out and wait for DIR/in, all nodes' out merged\n"
        "--hold-gate: (resume after CRIU restore) thaw with GPU launches held until open\n"
        "--sync-open MS: (resume after stop, with --fabric-map) hold the GPU launches,\n"
        "         write DIR/resumed and open on DIR/o, or anyway after MS\n"
        "--memory-vote MS: (suspend, with --fabric-map) after release and the lock, vote on\n"
        "         host memory in DIR/m (the driver claims it as DIR/mc) and wait for DIR/md; on abort\n"
        "         roll back with the launches held until every node resumed\n"
        "         (DIR/resumed, DIR/o), or anyway after MS\n"
        "--clock-at NS: (resume after CRIU restore) thaw once the pids' CLOCK_MONOTONIC\n"
        "         reaches NS, the value CRIU dumped\n"
        "Cache:   cache-prefetch STORE CKPT-DIR CACHE | cache-gc CACHE MAX-GiB\n"
        "Multi-GPU: pass all ranks in one call, e.g.:\n"
        "  %s full-save 503 504 505 508\n", prog, prog);
}

int main(int argc, char **argv)
{
    unsigned timeout_ms = 10000;
    int argi = 1;

    setvbuf(stdout, NULL, _IOLBF, 0); /* keep stdout/stderr ordered in logs */

    while (argi + 1 < argc && strncmp(argv[argi], "--", 2) == 0) {
        if (strcmp(argv[argi], "--hold-gate") == 0) {
            hold_gate = 1;
            argi++;
            continue;
        }
        if (strcmp(argv[argi], "--timeout-ms") == 0)
            timeout_ms = (unsigned)strtoul(argv[argi + 1], NULL, 10);
        else if (strcmp(argv[argi], "--clock-at") == 0)
            clock_at = strtoll(argv[argi + 1], NULL, 10);
        else if (strcmp(argv[argi], "--gpu-map") == 0)
            gpu_map_file = argv[argi + 1];
        else if (strcmp(argv[argi], "--store") == 0)
            store_dir = argv[argi + 1];
        else if (strcmp(argv[argi], "--ckpt-dir") == 0)
            ckpt_dir = argv[argi + 1];
        else if (strcmp(argv[argi], "--cache") == 0)
            cache_dir = argv[argi + 1];
        else if (strcmp(argv[argi], "--fabric-map") == 0)
            fabric_dir = argv[argi + 1];
        else if (strcmp(argv[argi], "--sync-open") == 0) {
            char *end;
            errno = 0;
            unsigned long v = strtoul(argv[argi + 1], &end, 10);
            if (errno || end == argv[argi + 1] || *end || argv[argi + 1][0] == '-' || v == 0 || v > 86400000UL) {
                fprintf(stderr, "--sync-open needs a number of milliseconds above 0, not %s\n", argv[argi + 1]);
                return 1;
            }
            sync_open_ms = (unsigned)v;
        }
        else if (strcmp(argv[argi], "--memory-vote") == 0) {
            char *end;
            errno = 0;
            unsigned long v = strtoul(argv[argi + 1], &end, 10);
            if (errno || end == argv[argi + 1] || *end || argv[argi + 1][0] == '-' || v == 0 || v > 86400000UL) {
                fprintf(stderr, "--memory-vote needs a number of milliseconds above 0, not %s\n", argv[argi + 1]);
                return 1;
            }
            memory_vote_ms = (unsigned)v;
        }
        else if (strcmp(argv[argi], "--libcuda") == 0)
            libcuda_path = argv[argi + 1];
        else if (strcmp(argv[argi], "--host") == 0)
            mx_host = argv[argi + 1];
        else
            break;
        argi += 2;
    }
    if (!store_dir != !ckpt_dir) {
        fprintf(stderr, "--store and --ckpt-dir go together\n");
        return 1;
    }
    /* A node that votes must give up shortly after the driver does. With no
     * deadline it would hold its ranks forever if the driver never answers;
     * with one shorter than the driver's, it would roll back while the driver
     * can still send "go" to the other nodes. */
    if (fabric_dir && timeout_ms == 0) {
        fprintf(stderr, "--fabric-map needs --timeout-ms above 0\n");
        return 1;
    }
    /* Only the driver of a fabric session answers DIR/resumed; after
     * --hold-gate the caller sends "open" itself. */
    if (sync_open_ms && !fabric_dir) {
        fprintf(stderr, "--sync-open goes with --fabric-map\n");
        return 1;
    }
    if (sync_open_ms && hold_gate) {
        fprintf(stderr, "--sync-open does not go with --hold-gate\n");
        return 1;
    }
    /* The memory vote is a fabric session's, and only suspend releases. */
    if (memory_vote_ms && (!fabric_dir || argi >= argc || strcmp(argv[argi], "suspend"))) {
        fprintf(stderr, "--memory-vote goes with --fabric-map and suspend\n");
        return 1;
    }
    if (sync_open_ms && (argi >= argc || strcmp(argv[argi], "resume"))) {
        fprintf(stderr, "--sync-open goes with resume\n");
        return 1;
    }

    if (argc - argi == 4 && strcmp(argv[argi], "cache-prefetch") == 0)
        return cache_prefetch(argv[argi + 1], argv[argi + 2], argv[argi + 3]) ? 1 : 0;
    if (argc - argi == 3 && strcmp(argv[argi], "cache-gc") == 0)
        return cache_gc(argv[argi + 1], strtoull(argv[argi + 2], NULL, 10) << 30) ? 1 : 0;
    if (argc - argi == 1 && strcmp(argv[argi], "probe") == 0)
        return probe();
    if (argi < argc && strcmp(argv[argi], "gpus") == 0) {
        /* gpus [FILE]: the caller can keep the map out of the workload's filesystem. */
        CUuuid u[MAX_GPUS];
        char str[41];
        FILE *out = argc - argi > 1 ? fopen(argv[argi + 1], "w") : stdout;
        if (!out) { fprintf(stderr, "%s: %s\n", argv[argi + 1], strerror(errno)); return 1; }
        if (load_api(NULL, 0) < 0) return 1;
        int n = visible_gpus(u, MAX_GPUS);
        if (n < 0) { fprintf(stderr, "cannot query GPUs\n"); return 1; }
        for (int i = 0; i < n; i++) { uuid_str(&u[i], str); fprintf(out, "%s\n", str); }
        return fclose(out) == 0 ? 0 : 1;
    }
    if (argc - argi < 2) { usage(argv[0]); return 1; }

    const char *action = argv[argi++];
    int n = argc - argi;
    int *pids = malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) {
        if (parse_pid(argv[argi + i], &pids[i]) < 0) {
            fprintf(stderr, "Invalid pid: %s\n", argv[argi + i]);
            free(pids);
            return 1;
        }
    }

    int failures = 0;

    /* suspend forks and resume may only signal: no CUDA init here. */
    if (strcmp(action, "suspend") == 0) {
        failures = suspend(pids, n, timeout_ms) < 0;
        free(pids);
        return failures;
    }
    if (strcmp(action, "resume") == 0) {
        failures = resume(pids, n, 600) < 0;
        free(pids);
        return failures;
    }
    if (strcmp(action, "open") == 0) {
        failures = open_all(pids, n) < 0;
        free(pids);
        return failures;
    }
    if (!strcmp(action, "mx-pause") || !strcmp(action, "mx-resume") ||
        !strcmp(action, "nixl-pause") || !strcmp(action, "nixl-resume")) {
        /* "mx-pause" -> "mx pause", "nixl-resume" -> "nixl resume [HOST]" */
        const char *dash = strchr(action, '-');
        int kind = (int)(dash - action), pause = dash[1] == 'p';
        char cmd[300];
        if (mx_host && pause) {
            fprintf(stderr, "--host goes with %.*s-resume\n", kind, action);
            free(pids);
            return 1;
        }
        snprintf(cmd, sizeof(cmd), "%.*s %s%s%s", kind, action, pause ? "pause" : "resume",
                 mx_host ? " " : "", mx_host ? mx_host : "");
        failures = ctl_all_par(pids, n, cmd) < 0;
        /* A pid that paused would serve nothing until resumed. */
        if (failures && pause) {
            fprintf(stderr, "%s failed: resuming every pid\n", action);
            snprintf(cmd, sizeof(cmd), "%.*s resume", kind, action);
            ctl_all_par(pids, n, cmd);
        }
        free(pids);
        return failures;
    }
    if (strcmp(action, "stop") == 0) {
        failures = signal_holder(pids, SIGUSR2, 60) < 0;
        free(pids);
        return failures;
    }

    if (load_api(pids, n) < 0) { free(pids); return 1; }

    if (strcmp(action, "full-save") == 0) {
        failures = full_save(pids, n, timeout_ms) < 0;
    } else if (strcmp(action, "full-restore") == 0) {
        failures = full_restore(pids, n) < 0;
    } else if (strcmp(action, "lock") == 0) {
        failures = lock_all(pids, n, timeout_ms) < 0;
    } else if (strcmp(action, "state") == 0 || strcmp(action, "checkpoint") == 0 ||
               strcmp(action, "restore") == 0 || strcmp(action, "unlock") == 0) {
        for (int i = 0; i < n; i++) {
            int r = 0;
            if (action[0] == 's') {
                CUprocessState s;
                r = get_state(pids[i], &s);
                if (r == 0) printf("pid=%d state=%s\n", pids[i], state_name(s));
            } else if (action[0] == 'c') {
                r = do_checkpoint(pids[i]);
            } else if (action[0] == 'r') {
                r = do_restore(pids[i]);
            } else {
                r = do_unlock(pids[i]);
            }
            if (r < 0) failures++;
        }
    } else {
        fprintf(stderr, "Unknown action: %s\n", action);
        usage(argv[0]);
        free(pids);
        return 1;
    }

    free(pids);
    return failures > 0 ? 1 : 0;
}
