/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
/*
 * UCX's own GPU memory stays cuMemAlloc memory under libnvsnap_gpushare.
 * UCX's rc_gda transport (UCX 1.20 and later, bundled with NIXL) allocates
 * its channel pools with cuMemAlloc and sets CU_POINTER_ATTRIBUTE_SYNC_MEMOPS
 * on them; the library used to turn every cuMemAlloc of 2 MiB or more into a
 * cuMem allocation, which does not support that attribute, and NIXL's UCX
 * backend failed to start.
 *
 * Built twice from this file: libuct_probe.so (-DUCT_PROBE, named as UCX's
 * libuct modules are) allocates 4 MiB with cuMemAlloc and sets SYNC_MEMOPS;
 * the program dlopens it, then does the same from its own code. The probe's
 * must succeed. The program's must be a cuMem allocation (it has an
 * allocation handle), as before.
 *
 * Build: gcc -O2 -DUCT_PROBE -shared -fPIC -I/usr/local/cuda/include -o libuct_probe.so test_ucx_alloc.c \
 *            -L/usr/local/cuda/lib64/stubs -lcuda
 *        gcc -O2 -I/usr/local/cuda/include -o test_ucx_alloc test_ucx_alloc.c -L/usr/local/cuda/lib64/stubs -lcuda -ldl
 * Run:   LD_PRELOAD=.../libnvsnap_gpushare.so ./test_ucx_alloc ./libuct_probe.so [dev=0]
 */
#include <cuda.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

/* 0 when SYNC_MEMOPS could be set on 4 MiB from cuMemAlloc; *cumem: the
 * allocation has a cuMem handle. */
#ifdef UCT_PROBE
__attribute__((visibility("default")))
#else
static
#endif
int probe_alloc(int *cumem)
{
    CUdeviceptr p;
    unsigned flag = 1;
    CUmemGenericAllocationHandle h;
    if (cuMemAlloc(&p, 4 << 20) != CUDA_SUCCESS) return -1;
    CUresult r = cuPointerSetAttribute(&flag, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, p);
    *cumem = cuMemRetainAllocationHandle(&h, (void *)p) == CUDA_SUCCESS;
    if (*cumem) cuMemRelease(h);
    cuMemFree(p);
    return r == CUDA_SUCCESS ? 0 : (int)r;
}

#ifndef UCT_PROBE
int main(int argc, char **argv)
{
    CUdevice d;
    CUcontext c;
    if (argc < 2) return fprintf(stderr, "usage: %s ./libuct_probe.so [dev]\n", argv[0]), 2;
    if (cuInit(0) || cuDeviceGet(&d, argc > 2 ? atoi(argv[2]) : 0) || cuDevicePrimaryCtxRetain(&c, d) ||
        cuCtxSetCurrent(c))
        return fprintf(stderr, "no GPU\n"), 2;
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    int (*ucx)(int *) = h ? (int (*)(int *))dlsym(h, "probe_alloc") : NULL;
    if (!ucx) return fprintf(stderr, "%s: %s\n", argv[1], dlerror()), 2;
    int ucx_cumem = -1, app_cumem = -1;
    int ur = ucx(&ucx_cumem);
    int ar = probe_alloc(&app_cumem);
    /* -1: the allocation itself failed (probe_alloc did not get to the check). */
    static const char *kind[] = { "cuMemAlloc", "cuMem", "allocation failed" };
    printf("UCX's allocation: SYNC_MEMOPS %s, %s\n", ur ? "refused" : "set", kind[ucx_cumem < 0 ? 2 : ucx_cumem]);
    printf("the app's allocation: SYNC_MEMOPS %s, %s\n", ar ? "refused" : "set", kind[app_cumem < 0 ? 2 : app_cumem]);
    int ok = ur == 0 && ucx_cumem == 0 && app_cumem == 1;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return !ok;
}
#endif
