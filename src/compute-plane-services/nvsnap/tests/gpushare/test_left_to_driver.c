/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
/*
 * "release" logs what it leaves to the driver checkpoint, by kind.
 *
 * A child under the library holds one allocation of each kind the shim
 * leaves to the driver, and one it saves:
 *   retained  4 MiB, a handle the app retained (cuMemRetainAllocationHandle)
 *   multi     6 MiB, mapped at two VAs (two mappings, 12 MiB)
 *   pool     32 MiB, cuMemAllocAsync, not freed
 *   saved    10 MiB, plain cuMemCreate: "release" saves it, so it is not listed
 * The tool suspends and resumes it in place; the child then checks its data.
 * The test checks the "left to driver" line in the child's log.
 *
 * Build: gcc -O2 -I/usr/local/cuda/include -o test_left_to_driver \
 *            test_left_to_driver.c -lcuda
 * Run:   ./test_left_to_driver <nvsnap-gpu-suspend> <libnvsnap_gpushare.so>
 */
#include <cuda.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef SYS_pidfd_open  /* glibc before 2.31; the same on every architecture */
#define SYS_pidfd_open 434
#endif
#ifndef SYS_pidfd_send_signal
#define SYS_pidfd_send_signal 424
#endif

#define MB (1UL << 20)
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char *s_ = "?"; \
    cuGetErrorString(r_, &s_); fprintf(stderr, "[%d] %s: %s\n", getpid(), #x, s_); exit(2); } } while (0)

static CUdeviceptr map(CUmemGenericAllocationHandle h, size_t sz)
{
    CUdeviceptr va;
    CUmemAccessDesc a = { { CU_MEM_LOCATION_TYPE_DEVICE, 0 }, CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
    CK(cuMemAddressReserve(&va, sz, 0, 0, 0));
    CK(cuMemMap(va, sz, 0, h, 0));
    CK(cuMemSetAccess(va, sz, &a, 1));
    return va;
}

static CUmemGenericAllocationHandle create(CUmemLocationType t, size_t sz)
{
    CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED, .location = { t, 0 } };
    CUmemGenericAllocationHandle h;
    CK(cuMemCreate(&h, sz, &p, 0));
    return h;
}

static int child(void)
{
    CUdevice d;
    CUcontext c;
    CUmemGenericAllocationHandle rh;
    CUdeviceptr pool;
    unsigned v[4] = { 0 };
    CK(cuInit(0));
    CK(cuDeviceGet(&d, 0));
    CK(cuDevicePrimaryCtxRetain(&c, d));
    CK(cuCtxSetCurrent(c));
    CUdeviceptr ret = map(create(CU_MEM_LOCATION_TYPE_DEVICE, 4 * MB), 4 * MB);
    CK(cuMemRetainAllocationHandle(&rh, (void *)ret));
    CUmemGenericAllocationHandle mh = create(CU_MEM_LOCATION_TYPE_DEVICE, 6 * MB);
    CUdeviceptr m1 = map(mh, 6 * MB), m2 = map(mh, 6 * MB);
    CK(cuMemAllocAsync(&pool, 32 * MB, 0));
    CUdeviceptr saved = map(create(CU_MEM_LOCATION_TYPE_DEVICE, 10 * MB), 10 * MB);
    CUdeviceptr all[4] = { ret, m1, pool, saved };
    for (int i = 0; i < 4; i++) CK(cuMemsetD32(all[i], 0x1000 + i, MB / 4));
    CK(cuCtxSynchronize());
    printf("ready\n");
    fflush(stdout);
    char line[16];
    if (!fgets(line, sizeof(line), stdin)) return 2;
    for (int i = 0; i < 4; i++) CK(cuMemcpyDtoH(&v[i], all[i], 4));
    unsigned w;
    CK(cuMemcpyDtoH(&w, m2, 4));  /* the second mapping of multi */
    int ok = w == 0x1001;
    for (int i = 0; i < 4; i++) ok &= v[i] == 0x1000u + i;
    printf("%s\n", ok ? "data ok" : "data wrong");
    return ok ? 0 : 1;
}

/* A setup failure: show the child's log (its stderr), then remove it. */
static int fail_with_log(const char *log, const char *what, const char *line)
{
    char b[4096];
    fprintf(stderr, "FAIL: %s%s\n--- child log %s ---\n", what, line, log);
    FILE *f = fopen(log, "r");
    while (f && fgets(b, sizeof(b), f)) fputs(b, stderr);
    if (f) fclose(f);
    unlink(log);
    return 1;
}

/* The holder the tool's "suspend" just started for this child: a pidfd,
 * taken right after that suspend succeeded, of the pid in the tool's state
 * file for this child, kept only if that process is the tool. The child is
 * alive and the file was written by this suspend (the tool refuses a
 * suspend while one exists), so it is not a stale file or a recycled pid;
 * the pidfd keeps it that way until it is used. -1 for none. */
static int holder_pidfd(pid_t pid, const char *tool)
{
    char p[128];
    int h = 0;
    snprintf(p, sizeof(p), "/tmp/nvsnap-gpu-suspend/%d.holder", (int)pid);
    FILE *f = fopen(p, "r");
    if (f) { if (fscanf(f, "%d", &h) != 1) h = 0; fclose(f); }
    int pfd = h > 0 ? (int)syscall(SYS_pidfd_open, h, 0) : -1;
    if (pfd < 0) return -1;
    /* Its argv[0] is the tool's path, whole: the path and its NUL. */
    size_t n = strlen(tool), k = 0;
    char *cl = malloc(n + 1);
    snprintf(p, sizeof(p), "/proc/%d/cmdline", h);
    FILE *c = cl ? fopen(p, "r") : NULL;
    if (c) k = fread(cl, 1, n + 1, c), fclose(c);
    int same = k == n + 1 && !memcmp(cl, tool, n) && cl[n] == 0;
    free(cl);
    if (!same) { close(pfd); return -1; }
    return pfd;
}

/* After a failed suspend or resume the child may stay frozen, and the
 * tool's holder (hfd, from holder_pidfd; -1 for none) waits for a signal
 * forever: end both and reap the child. A holder the test could not
 * identify (no pidfd: an old kernel, say) is named, never signalled. */
static void end_child(pid_t pid, int hfd)
{
    char p[128];
    int h = 0;
    snprintf(p, sizeof(p), "/tmp/nvsnap-gpu-suspend/%d.holder", (int)pid);
    FILE *f = hfd < 0 ? fopen(p, "r") : NULL;
    if (f) { if (fscanf(f, "%d", &h) != 1) h = 0; fclose(f); }
    if (h > 0)  /* no pidfd of it (none taken, or not the tool): name it, never signal it */
        fprintf(stderr, "FAIL: holder pid %d (%s) was not identified and is left running\n", h, p);
    if (hfd >= 0) syscall(SYS_pidfd_send_signal, hfd, SIGKILL, NULL, 0), close(hfd);
    kill(pid, SIGKILL);
    waitpid(pid, NULL, 0);
}

int main(int argc, char **argv)
{
    if (getenv("LTD_CHILD")) return child();
    if (argc < 3) { fprintf(stderr, "usage: %s <nvsnap-gpu-suspend> <libnvsnap_gpushare.so>\n", argv[0]); return 1; }
    char log[] = "/tmp/left-to-driver-XXXXXX", cmd[1024], line[4096] = "";
    int lfd = mkstemp(log), in[2], out[2];
    if (lfd < 0 || pipe(in) || pipe(out)) return 1;
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); return 1; }
    if (pid == 0) {
        /* Only the parent writes in[1] and reads out[0]. */
        close(in[1]), close(out[0]);
        dup2(in[0], 0), dup2(out[1], 1), dup2(lfd, 2);
        setenv("LD_PRELOAD", argv[2], 1);
        setenv("LTD_CHILD", "1", 1);
        execl("/proc/self/exe", argv[0], (char *)NULL);
        _exit(127);
    }
    /* A child that exits before "ready" must end the read with EOF. */
    close(in[0]), close(out[1]);
    FILE *co = fdopen(out[0], "r");
    if (!fgets(line, sizeof(line), co) || strcmp(line, "ready\n")) {
        waitpid(pid, NULL, 0);  /* it closed its stdout: exited, or about to */
        return fail_with_log(log, "child not ready: ", line);
    }
    snprintf(cmd, sizeof(cmd), "%s suspend %d", argv[1], pid);
    if (system(cmd)) {
        end_child(pid, -1);  /* the tool rolled back: no holder */
        return fail_with_log(log, cmd, "");
    }
    int hfd = holder_pidfd(pid, argv[1]);
    snprintf(cmd, sizeof(cmd), "%s resume %d", argv[1], pid);
    if (system(cmd)) {
        end_child(pid, hfd);
        return fail_with_log(log, cmd, "");
    }
    if (hfd >= 0) close(hfd);
    if (write(in[1], "go\n", 3) != 3 || !fgets(line, sizeof(line), co)) return 1;
    int st, fail = strcmp(line, "data ok\n") != 0;
    if (fail) fprintf(stderr, "FAIL: child: %s", line);
    waitpid(pid, &st, 0);
    FILE *lf = fopen(log, "r");
    char *left = NULL;
    while (lf && fgets(line, sizeof(line), lf))
        if ((left = strstr(line, "left to driver: "))) break;
    if (lf) fclose(lf);
    unlink(log);
    if (!left) { fprintf(stderr, "FAIL: no \"left to driver\" line\n"); return 1; }
    printf("%s", left);
    static const char *want[] = { "offset=0/0 ", "multi=2/12 ", "valloc=0/0 ", "retained=1/4 ", "host=0/0 ",
                                  "numa-unmapped=0/0;" };
    for (int i = 0; i < 6; i++)
        if (!strstr(left, want[i])) fprintf(stderr, "FAIL: no \"%s\"\n", want[i]), fail = 1;
    unsigned long long res = 0;
    char *p = strstr(left, "pools reserved=");
    if (!p || sscanf(p, "pools reserved=%llu", &res) != 1 || res < 32) fprintf(stderr, "FAIL: pool reserved\n"), fail = 1;
    printf("%s\n", fail ? "FAIL" : "PASS");
    return fail;
}
