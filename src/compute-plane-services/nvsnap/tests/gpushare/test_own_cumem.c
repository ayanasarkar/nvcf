/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
/*
 * An allocation the app creates and maps itself (cuMemCreate + cuMemMap),
 * shared with nobody, must go to the store at "release", not into the
 * process's host memory through the driver checkpoint. TensorRT-LLM's KV
 * cache manager v2 maps its whole KV cache this way; left to the driver,
 * tens of GB per rank landed in host memory and the container was
 * OOM-killed.
 *
 * A creates 4 GiB on its GPU, reserves and maps it itself, and fills it.
 * suspend (with a store) + resume. While suspended, A's resident memory
 * must not have grown by the allocation's size. Afterwards A must see its
 * data, and its own handle must unmap and release cleanly. A second, 64 MiB
 * allocation is filled, then made read-only: after resume it must read
 * back the same (load copies with write access, then restores read-only).
 *
 * Modes (third argument):
 *   released: A retains a handle of the 4 GiB (cuMemRetainAllocationHandle)
 *     and releases it at once, three times, as UCX's memory type check and
 *     NCCL's buffer registration do. It must still go to the store: a
 *     DeepSeek decode pod whose KV cache UCX had checked kept ~205 GB per
 *     GPU after "release", and the driver checkpoint ran out of memory.
 *   held: A keeps one retained handle. That reference would keep the old
 *     memory past "release", so it is left to the driver (host memory
 *     grows), and the data must still come back; 'x' releases it too.
 *
 * Build: gcc -O2 -I/usr/local/cuda/include -o test_own_cumem test_own_cumem.c \
 *            -L/usr/local/cuda/lib64/stubs -lcuda
 * Run:   LD_PRELOAD=.../libnvsnap_gpushare.so ./test_own_cumem <nvsnap-gpu-suspend> [dev=0] [released|held]
 */
#include <cuda.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#define RO (64UL << 20)  /* the read-only allocation; buf holds it */
#define SIZE (4UL << 30)  /* well above the CUDA context the driver checkpoint also copies (~0.7 GiB on GB300) */
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char *s_ = "?"; \
    cuGetErrorString(r_, &s_); fprintf(stderr, "[%d] %s: %s\n", getpid(), #x, s_); exit(2); } } while (0)

/* The app: on 'w' fill with the word that follows, on 'r' check it, on
 * 'R' check the read-only allocation, on 'x' unmap and release with its
 * own handle. Replies one byte: 0 ok. */
static int mode;  /* 0, 1 released, 2 held */

static void child(int dev, int cmd, int rep)
{
    CUdevice d;
    CUcontext ctx;
    CK(cuInit(0));
    CK(cuDeviceGet(&d, dev));
    CK(cuDevicePrimaryCtxRetain(&ctx, d));
    CK(cuCtxSetCurrent(ctx));
    CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED, .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = dev } };
    CUmemGenericAllocationHandle h;
    CUdeviceptr va;
    CK(cuMemCreate(&h, SIZE, &p, 0));
    CK(cuMemAddressReserve(&va, SIZE, 0, 0, 0));
    CK(cuMemMap(va, SIZE, 0, h, 0));
    CUmemAccessDesc a = { { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = dev }, CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
    CK(cuMemSetAccess(va, SIZE, &a, 1));
    CUmemGenericAllocationHandle rh;
    for (int i = 0; mode == 1 && i < 3; i++) {
        CK(cuMemRetainAllocationHandle(&rh, (void *)(va + ((size_t)i << 20))));
        CK(cuMemRelease(rh));
    }
    if (mode == 2) CK(cuMemRetainAllocationHandle(&rh, (void *)va));
    CUmemGenericAllocationHandle h2;
    CUdeviceptr va2;
    CK(cuMemCreate(&h2, RO, &p, 0));
    CK(cuMemAddressReserve(&va2, RO, 0, 0, 0));
    CK(cuMemMap(va2, RO, 0, h2, 0));
    CK(cuMemSetAccess(va2, RO, &a, 1));
    CK(cuMemsetD32(va2, 0x3c3c3c3c, RO / 4));
    CK(cuCtxSynchronize());
    CUmemAccessDesc r = { { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = dev }, CU_MEM_ACCESS_FLAGS_PROT_READ };
    CK(cuMemSetAccess(va2, RO, &r, 1));
    static uint32_t buf[(64UL << 20) / 4];
    char c = 1;
    if (write(rep, &c, 1) != 1) exit(2);  /* ready */
    unsigned w;
    while (read(cmd, &c, 1) == 1) {
        char ok = 0;
        if (c != 'x' && c != 'R' && read(cmd, &w, sizeof(w)) != sizeof(w)) exit(2);
        if (c == 'w') {
            ok = cuMemsetD32(va, w, SIZE / 4) != CUDA_SUCCESS || cuCtxSynchronize() != CUDA_SUCCESS;
        } else if (c == 'r') {
            for (size_t o = 0; !ok && o < SIZE; o += sizeof(buf)) {
                ok = cuMemcpyDtoH(buf, va + o, sizeof(buf)) != CUDA_SUCCESS;
                for (size_t i = 0; !ok && i < sizeof(buf) / 4; i++) ok = buf[i] != w;
            }
        } else if (c == 'R') {
            ok = cuMemcpyDtoH(buf, va2, RO) != CUDA_SUCCESS;
            for (size_t i = 0; !ok && i < RO / 4; i++) ok = buf[i] != 0x3c3c3c3c;
        } else if (c == 'x') {
            ok = cuMemUnmap(va, SIZE) != CUDA_SUCCESS || cuMemRelease(h) != CUDA_SUCCESS ||
                 (mode == 2 && cuMemRelease(rh) != CUDA_SUCCESS) || cuMemAddressFree(va, SIZE) != CUDA_SUCCESS;
        }
        if (write(rep, &ok, 1) != 1) exit(2);
    }
    exit(0);
}

static int pid, cmd, rep;

static int call(char c, unsigned w)
{
    char ok = 1;
    if (write(cmd, &c, 1) != 1 || (c != 'x' && c != 'R' && write(cmd, &w, sizeof(w)) != sizeof(w))) return -1;
    return read(rep, &ok, 1) == 1 ? ok : -1;
}

static const char *tool;
static char store[64];
static int run(const char *op)
{
    char c[1024];
    snprintf(c, sizeof c, "%s --store %s/store --ckpt-dir %s %s %d", tool, store, store, op, pid);
    printf("$ %s\n", c);
    int st = system(c);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

static long rss_kib(void)
{
    char path[64], line[256];
    long kib = -1;
    snprintf(path, sizeof path, "/proc/%d/status", pid);
    FILE *f = fopen(path, "r");
    while (f && fgets(line, sizeof line, f))
        if (sscanf(line, "VmRSS: %ld kB", &kib) == 1) break;
    if (f) fclose(f);
    return kib;
}

static int fails;
#define EXPECT(cond, msg) do { int ok_ = (cond); printf("  %s: %s\n", ok_ ? "ok  " : "FAIL", msg); \
    if (!ok_) fails++; } while (0)

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s <nvsnap-gpu-suspend> [dev] [released|held]\n", argv[0]); return 1; }
    tool = argv[1];
    if (argc > 3) mode = !strcmp(argv[3], "released") ? 1 : !strcmp(argv[3], "held") ? 2 : -1;
    if (mode < 0) { fprintf(stderr, "unknown mode %s\n", argv[3]); return 1; }
    int dev = argc > 2 ? atoi(argv[2]) : 0, c[2], r[2];
    setvbuf(stdout, NULL, _IOLBF, 0);
    snprintf(store, sizeof store, "/tmp/test_own_cumem.XXXXXX");
    if (!mkdtemp(store) || pipe(c) || pipe(r)) return 1;
    if ((pid = fork()) == 0) {
        close(c[1]); close(r[0]);
        child(dev, c[0], r[1]);
    }
    close(c[0]); close(r[1]);
    cmd = c[1], rep = r[0];
    char ready = 0;
    EXPECT(read(rep, &ready, 1) == 1 && ready == 1, "4 GiB created and mapped by the app, shared with nobody");
    EXPECT(call('w', 0x5a5a5a5a) == 0 && call('r', 0x5a5a5a5a) == 0, "filled");
    long before = rss_kib(), during = -1;
    int suspended = 0;
    if (!fails) EXPECT((suspended = run("suspend") == 0), "suspend");
    if (suspended) {
        during = rss_kib();
        printf("  resident memory: %ld MiB before, %ld MiB suspended\n", before >> 10, during >> 10);
        if (mode == 2)
            EXPECT(during - before >= (long)(SIZE >> 10) / 2, "held: the allocation was left to the driver checkpoint");
        else
            EXPECT(during - before < (long)(SIZE >> 10) / 2, "the allocation went to the store, not into host memory");
        /* Resume even after a failure: the holder keeps A frozen until then. */
        EXPECT(run("resume") == 0, "resume");
    }
    if (!fails) EXPECT(call('r', 0x5a5a5a5a) == 0, "the data is back");
    if (!fails) EXPECT(call('w', 0x66666666) == 0 && call('r', 0x66666666) == 0, "the allocation is usable");
    if (!fails) EXPECT(call('R', 0) == 0, "a read-only allocation reads back the same");
    if (!fails) EXPECT(call('x', 0) == 0, "the app's handle unmaps and releases");

    close(cmd);
    if (fails) kill(pid, SIGKILL);
    waitpid(pid, NULL, 0);
    printf(fails ? "=== FAIL (%d)\n" : "=== PASS\n", fails);
    return fails != 0;
}
