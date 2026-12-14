/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
/*
 * A cuMem allocation created at CU_MEM_LOCATION_TYPE_HOST survives
 * suspend and resume.
 *
 * The driver reports such an allocation as HOST_NUMA, and "release" saves
 * it; "load" must create it again. A child under the library maps 8 MiB of
 * it on a GPU, fills it, and is suspended and resumed in place by the tool;
 * it then checks the contents from the GPU and that the GPU can write it.
 * The child sees one GPU, on a host NUMA node other than 0: the driver
 * reports the allocation at node 0, and CUDA creates host memory on a node
 * only for a process with a GPU there. Without such a GPU the test says
 * SKIP.
 *
 * Build: gcc -O2 -I/usr/local/cuda/include -o test_host_location \
 *            test_host_location.c -lcuda
 * Run:   ./test_host_location <nvsnap-gpu-suspend> <libnvsnap_gpushare.so>
 */
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#define SIZE (8UL << 20)
#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char *s_ = "?"; \
    cuGetErrorString(r_, &s_); fprintf(stderr, "[%d] %s: %s\n", getpid(), #x, s_); exit(2); } } while (0)

static int child(void)
{
    CUdevice d;
    CUcontext c;
    CUmemGenericAllocationHandle h;
    CUdeviceptr va;
    CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED, .location = { CU_MEM_LOCATION_TYPE_HOST, 0 } };
    unsigned first = 0, last = 0;
    CUmemAccessDesc a = { { CU_MEM_LOCATION_TYPE_DEVICE, 0 }, CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
    CK(cuInit(0));
    CK(cuDeviceGet(&d, 0));
    CK(cuDevicePrimaryCtxRetain(&c, d));
    CK(cuCtxSetCurrent(c));
    CK(cuMemCreate(&h, SIZE, &p, 0));
    CK(cuMemAddressReserve(&va, SIZE, 0, 0, 0));
    CK(cuMemMap(va, SIZE, 0, h, 0));
    CK(cuMemSetAccess(va, SIZE, &a, 1));
    CK(cuMemsetD32(va, 0x600d, SIZE / 4));
    CK(cuCtxSynchronize());
    printf("ready\n");
    fflush(stdout);
    char line[16];
    if (!fgets(line, sizeof(line), stdin)) return 2;
    CK(cuMemcpyDtoH(&first, va, 4));
    CK(cuMemcpyDtoH(&last, va + SIZE - 4, 4));
    CK(cuMemsetD32(va, 0xbeef, 1));
    unsigned w = 0;
    CK(cuMemcpyDtoH(&w, va, 4));
    int ok = first == 0x600d && last == 0x600d && w == 0xbeef;
    printf("%s first=%#x last=%#x written=%#x\n", ok ? "data ok" : "data wrong", first, last, w);
    return ok ? 0 : 1;
}

int main(int argc, char **argv)
{
    if (getenv("THL_CHILD")) return child();
    if (argc < 3) { fprintf(stderr, "usage: %s <nvsnap-gpu-suspend> <libnvsnap_gpushare.so>\n", argv[0]); return 1; }
    char cmd[1024], line[512] = "", vis[48];
    int in[2], out[2], n = 0, numa = 0, dev = -1;
    CUdevice d;
    CK(cuInit(0));
    CK(cuDeviceGetCount(&n));
    for (int i = 0; dev < 0 && i < n; i++)
        if (cuDeviceGet(&d, i) == CUDA_SUCCESS &&
            cuDeviceGetAttribute(&numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, d) == CUDA_SUCCESS && numa > 0) dev = i;
    if (dev < 0) { printf("SKIP: no GPU on a host NUMA node other than 0\n"); return 0; }
    printf("GPU %d, host NUMA node %d\n", dev, numa);
    /* By UUID: dev is an ordinal among the GPUs this process sees, which
     * CUDA_VISIBLE_DEVICES may already have renumbered. */
    CUuuid u;
    CK(cuDeviceGetUuid(&u, d));
    const unsigned char *b = (const unsigned char *)u.bytes;
    snprintf(vis, sizeof(vis), "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", b[0], b[1],
             b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
    setenv("CUDA_VISIBLE_DEVICES", vis, 1);
    if (pipe(in) || pipe(out)) return 1;
    pid_t pid = fork();
    if (pid < 0) return 1;
    if (pid == 0) {
        dup2(in[0], 0), dup2(out[1], 1);
        close(in[0]), close(in[1]), close(out[0]), close(out[1]);
        setenv("LD_PRELOAD", argv[2], 1);
        setenv("THL_CHILD", "1", 1);
        execl("/proc/self/exe", argv[0], (char *)NULL);
        _exit(127);
    }
    /* The child's ends: a child that exits early gives EOF, not a hang. */
    close(in[0]), close(out[1]);
    FILE *co = fdopen(out[0], "r");
    int st;
    if (!co || !fgets(line, sizeof(line), co) || strcmp(line, "ready\n")) {
        fprintf(stderr, "child: %s\n", line);
        kill(pid, 9);
        waitpid(pid, &st, 0);
        return 1;
    }
    snprintf(cmd, sizeof(cmd), "%s suspend %d && %s resume %d", argv[1], pid, argv[1], pid);
    if (system(cmd)) {
        fprintf(stderr, "FAIL: %s\n", cmd);
        kill(pid, 9);
        return 1;
    }
    if (write(in[1], "go\n", 3) != 3 || !fgets(line, sizeof(line), co)) {
        kill(pid, 9);
        waitpid(pid, &st, 0);
        return 1;
    }
    waitpid(pid, &st, 0);
    printf("child: %s", line);
    int fail = strncmp(line, "data ok", 7) != 0;
    printf("%s\n", fail ? "FAIL" : "PASS");
    return fail;
}
