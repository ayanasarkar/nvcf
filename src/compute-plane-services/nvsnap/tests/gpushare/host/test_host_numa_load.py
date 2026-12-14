#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
""""load" re-creates host cuMem allocations on the NUMA node they had.

The driver reports an allocation the app created at
CU_MEM_LOCATION_TYPE_HOST as HOST_NUMA node 0, and CUDA creates host memory
on a node only for a process with a GPU there. So "load" creates such an
allocation at HOST again when node 0 is refused. Only those: an allocation
the app created at HOST_NUMA node N is created on node N, or "load" fails
and names the node; it never lands on another node silently.

No GPU: a probe program includes gpushare.c and calls cuMemCreate,
cuMemMap and cuMemRelease through the shim, then "release" and "load"
(xdrop_save_all, xdrop_load_all), against a stub driver that has one GPU on
NUMA node 1, reports HOST allocations as HOST_NUMA node 0, refuses
HOST_NUMA on the nodes the probe names, and reuses freed handle values.
The test checks that

  * an allocation created at HOST is created at HOST again when node 0 is
    refused, also after the app released its handle, and again on a
    second "release" and "load";
  * an allocation created at HOST_NUMA node 1 is not created at HOST when
    node 1 is refused: "load" fails with INVALID_VALUE and names node 1;
  * the same for HOST_NUMA node 0, which the driver reports exactly like a
    HOST one;
  * a HOST_NUMA allocation whose handle value a released HOST allocation
    had is not taken for a HOST one;
  * releasing a temporary reference (cuMemRetainAllocationHandle) to a
    HOST allocation, then unmapping, mapping and exporting it again,
    keeps it HOST.

Run: python3 -I tests/gpushare/host/test_host_numa_load.py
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
#include <fcntl.h>
#include <string.h>
#include <cuda.h>
#define NH 16
/* Handle values 1..NH; a freed one is handed out again (lowest first). */
static struct { int refs; CUmemAllocationProp p; } hs[NH + 1];
static struct { CUdeviceptr va; CUmemGenericAllocationHandle h; } ms[NH];
int stub_refuse_numa[4];      /* HOST_NUMA nodes cuMemCreate refuses */
int stub_creates[8];          /* cuMemCreate calls that succeeded, by location type */
int stub_last_type = -1, stub_last_id = -1;

static void unref(CUmemGenericAllocationHandle h) { if (h && h <= NH && hs[h].refs) hs[h].refs--; }

CUresult cuInit(unsigned f) { (void)f; return CUDA_SUCCESS; }
CUresult cuGetErrorName(CUresult r, const char **s)
{ *s = r == CUDA_ERROR_INVALID_VALUE ? "CUDA_ERROR_INVALID_VALUE" : r ? "CUDA_ERROR_OTHER" : "CUDA_SUCCESS"; return 0; }
CUresult cuGetErrorString(CUresult r, const char **s) { return cuGetErrorName(r, s); }
CUresult cuDeviceGetCount(int *n) { *n = 1; return CUDA_SUCCESS; }
CUresult cuDeviceGet(CUdevice *d, int i) { *d = i; return CUDA_SUCCESS; }
CUresult cuDeviceGetUuid(CUuuid *u, CUdevice d) { (void)d; memset(u, 7, sizeof(*u)); return CUDA_SUCCESS; }
CUresult cuDeviceGetAttribute(int *v, CUdevice_attribute a, CUdevice d)
{ (void)d; *v = a == CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID ? 1 : 0; return CUDA_SUCCESS; }
CUresult cuDevicePrimaryCtxRetain(CUcontext *c, CUdevice d) { (void)d; *c = (CUcontext)1; return CUDA_SUCCESS; }
CUresult cuDevicePrimaryCtxRelease(CUdevice d) { (void)d; return CUDA_SUCCESS; }
CUresult cuCtxPushCurrent(CUcontext c) { (void)c; return CUDA_SUCCESS; }
CUresult cuCtxPopCurrent(CUcontext *c) { *c = (CUcontext)1; return CUDA_SUCCESS; }
CUresult cuMemcpyDtoH(void *d, CUdeviceptr s, size_t n) { (void)s; memset(d, 0x5a, n); return CUDA_SUCCESS; }
CUresult cuMemcpyHtoD(CUdeviceptr d, const void *s, size_t n) { (void)d; (void)s; (void)n; return CUDA_SUCCESS; }

CUresult cuMemCreate(CUmemGenericAllocationHandle *h, size_t size, const CUmemAllocationProp *p, unsigned long long f)
{
    (void)size; (void)f;
    if (p->location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA)
        for (int i = 0; i < 4; i++)
            if (stub_refuse_numa[i] && stub_refuse_numa[i] - 1 == p->location.id) return CUDA_ERROR_INVALID_VALUE;
    for (CUmemGenericAllocationHandle i = 1; i <= NH; i++)
        if (!hs[i].refs) {
            hs[i].refs = 1;
            hs[i].p = *p;
            if (p->location.type == CU_MEM_LOCATION_TYPE_HOST) {  /* as 610 reports it */
                hs[i].p.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
                hs[i].p.location.id = 0;
            }
            stub_creates[p->location.type & 7]++;
            stub_last_type = p->location.type;
            stub_last_id = p->location.id;
            *h = i;
            return CUDA_SUCCESS;
        }
    return CUDA_ERROR_OUT_OF_MEMORY;
}
CUresult cuMemRelease(CUmemGenericAllocationHandle h) { unref(h); return CUDA_SUCCESS; }
CUresult cuMemGetAllocationPropertiesFromHandle(CUmemAllocationProp *p, CUmemGenericAllocationHandle h)
{
    if (!h || h > NH || !hs[h].refs) return CUDA_ERROR_INVALID_VALUE;
    *p = hs[h].p;
    return CUDA_SUCCESS;
}
CUresult cuMemMap(CUdeviceptr va, size_t size, size_t off, CUmemGenericAllocationHandle h, unsigned long long f)
{
    (void)size; (void)off; (void)f;
    for (int i = 0; i < NH; i++)
        if (!ms[i].va) { ms[i].va = va; ms[i].h = h; hs[h].refs++; return CUDA_SUCCESS; }
    return CUDA_ERROR_OUT_OF_MEMORY;
}
CUresult cuMemUnmap(CUdeviceptr va, size_t size)
{
    (void)size;
    for (int i = 0; i < NH; i++)
        if (ms[i].va == va) { unref(ms[i].h); ms[i].va = 0; return CUDA_SUCCESS; }
    return CUDA_ERROR_INVALID_VALUE;
}
CUresult cuMemRetainAllocationHandle(CUmemGenericAllocationHandle *h, void *addr)
{
    for (int i = 0; i < NH; i++)
        if (ms[i].va == (CUdeviceptr)addr) { *h = ms[i].h; hs[*h].refs++; return CUDA_SUCCESS; }
    return CUDA_ERROR_INVALID_VALUE;
}
/* An fd export: a file standing for the allocation. */
CUresult cuMemExportToShareableHandle(void *sh, CUmemGenericAllocationHandle h, CUmemAllocationHandleType t,
                                      unsigned long long f)
{
    (void)f;
    if (!h || h > NH || !hs[h].refs || t != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) return CUDA_ERROR_INVALID_VALUE;
    *(int *)sh = open("/dev/null", O_RDONLY | O_CLOEXEC);
    return *(int *)sh < 0 ? CUDA_ERROR_OUT_OF_MEMORY : CUDA_SUCCESS;
}
CUresult cuMemSetAccess(CUdeviceptr va, size_t size, const CUmemAccessDesc *d, size_t n)
{ (void)va; (void)size; (void)d; (void)n; return CUDA_SUCCESS; }
CUresult cuMemGetAccess(unsigned long long *f, const CUmemLocation *l, CUdeviceptr va)
{ (void)l; (void)va; *f = CU_MEM_ACCESS_FLAGS_PROT_READWRITE; return CUDA_SUCCESS; }
"""

PROBE = r"""
#define _GNU_SOURCE  /* as gpushare.c: its headers come after this one */
#include "gpushare.c"

extern int stub_refuse_numa[4], stub_creates[8], stub_last_type, stub_last_id;
#define SZ (2u << 20)

/* "release" then "load", as nvsnap-gpu-suspend sends them; refusing the
 * HOST_NUMA nodes in refuse (node + 1, 0 ends) during the load only. */
static void cycle(const char *tag, const int *refuse)
{
    char reply[512] = "";
    int nx = 0;
    size_t nb = 0;
    pthread_mutex_lock(&mu);
    CUresult rs = xdrop_save_all(&nx, &nb);
    int saved = nx;
    for (int i = 0; refuse[i]; i++) stub_refuse_numa[i] = refuse[i];
    int hosts = stub_creates[CU_MEM_LOCATION_TYPE_HOST];
    nx = 0;
    CUresult rl = xdrop_load_all(&nx, &nb, reply, sizeof(reply));
    memset(stub_refuse_numa, 0, sizeof(stub_refuse_numa));
    pthread_mutex_unlock(&mu);
    for (char *c = reply; *c; c++) if (*c == ' ') *c = '_';
    printf("%s_save=%d %s_saved=%d %s_load=%d %s_loaded=%d %s_host_creates=%d %s_type=%s %s_id=%d %s_reply=%s\n",
           tag, rs, tag, saved, tag, rl, tag, nx, tag, stub_creates[CU_MEM_LOCATION_TYPE_HOST] - hosts,
           tag, stub_last_type == CU_MEM_LOCATION_TYPE_HOST ? "HOST" : stub_last_type == CU_MEM_LOCATION_TYPE_HOST_NUMA ? "HOST_NUMA" : "other", tag, stub_last_id, tag, reply[0] ? reply : "-");
}

static CUmemGenericAllocationHandle create(int type, int id)
{
    CUmemAllocationProp p;
    memset(&p, 0, sizeof(p));
    p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type = (CUmemLocationType)type;
    p.location.id = id;
    CUmemGenericAllocationHandle h = 0;
    if (w_mem_create(&h, SZ, &p, 0) != CUDA_SUCCESS) { printf("create_failed=1\n"); exit(3); }
    return h;
}

int main(int argc, char **argv)
{
    const char *c = argc > 1 ? argv[1] : "";
    CUdeviceptr va = 0x7f0000000000ull;
    static const int node0[] = { 1, 0 }, node1[] = { 2, 0 };
    if (!strcmp(c, "host") || !strcmp(c, "hostrel")) {
        CUmemGenericAllocationHandle h = create(CU_MEM_LOCATION_TYPE_HOST, 0);
        if (w_map(va, SZ, 0, h, 0) != CUDA_SUCCESS) return 4;
        if (!strcmp(c, "hostrel")) w_release(h);  /* the mapping keeps it */
        cycle("first", node0);
        cycle("second", node0);
    } else if (!strcmp(c, "tempref")) {
        /* Hostile app: retains a temporary reference to its HOST
         * allocation and releases it, then unmaps and maps the allocation
         * again (its own handle still held) and exports it (shared, so
         * "release" saves it although a handle was retained). */
        CUmemGenericAllocationHandle h = create(CU_MEM_LOCATION_TYPE_HOST, 0), rh = 0;
        if (w_map(va, SZ, 0, h, 0) != CUDA_SUCCESS) return 4;
        if (w_retain(&rh, (void *)va) != CUDA_SUCCESS) return 4;
        printf("same_value=%d\n", rh == h);
        w_release(rh);
        if (w_unmap(va, SZ) != CUDA_SUCCESS || w_map(va, SZ, 0, h, 0) != CUDA_SUCCESS) return 4;
        int fd = -1;
        if (w_export(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) != CUDA_SUCCESS) return 4;
        cycle("first", node0);
    } else if (!strcmp(c, "numa1") || !strcmp(c, "numa0")) {
        CUmemGenericAllocationHandle h = create(CU_MEM_LOCATION_TYPE_HOST_NUMA, c[4] - '0');
        if (w_map(va, SZ, 0, h, 0) != CUDA_SUCCESS) return 4;
        cycle("first", c[4] == '1' ? node1 : node0);
    } else if (!strcmp(c, "reuse")) {
        CUmemGenericAllocationHandle h = create(CU_MEM_LOCATION_TYPE_HOST, 0);
        w_release(h);
        CUmemGenericAllocationHandle h2 = create(CU_MEM_LOCATION_TYPE_HOST_NUMA, 0);
        printf("same_value=%d\n", h2 == h);
        if (w_map(va, SZ, 0, h2, 0) != CUDA_SUCCESS) return 4;
        cycle("first", node0);
    } else {
        return 2;
    }
    return 0;
}
"""


class HostNumaLoad(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc and cuda.h (CUDA_INC)")
        cls.tmp = tempfile.mkdtemp()
        for name, text in (("stub.c", STUB), ("probe.c", PROBE)):
            with open(os.path.join(cls.tmp, name), "w") as f:
                f.write(text)
        subprocess.run(["gcc", "-shared", "-fPIC", "-I", CUDA_INC, "-o", os.path.join(cls.tmp, "libcuda.so.1"),
                        os.path.join(cls.tmp, "stub.c")], check=True)
        subprocess.run(["gcc", "-O2", "-I", SRC, "-I", CUDA_INC, "-o", os.path.join(cls.tmp, "probe"),
                        os.path.join(cls.tmp, "probe.c"), os.path.join(cls.tmp, "libcuda.so.1"),
                        "-Wl,-rpath," + cls.tmp, "-ldl", "-lpthread"], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def probe(self, case):
        p = subprocess.run([os.path.join(self.tmp, "probe"), case], capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, NVSNAP_GPUSHARE_SOCK_DIR=self.tmp))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        out = dict(kv.split("=", 1) for line in p.stdout.split("\n") for kv in line.split() if "=" in kv)
        out["log"] = p.stderr
        return out

    def recreated_at_host(self, out, tag):
        self.assertEqual(out[tag + "_save"], "0", out)
        self.assertEqual(out[tag + "_saved"], "1", out)
        self.assertEqual(out[tag + "_load"], "0", out)
        self.assertEqual(out[tag + "_loaded"], "1", out)
        self.assertEqual(out[tag + "_host_creates"], "1", out)
        self.assertEqual(out[tag + "_type"], "HOST", out)

    def test_host_allocation_is_created_at_host_again(self):
        out = self.probe("host")
        self.recreated_at_host(out, "first")
        self.recreated_at_host(out, "second")
        self.assertIn("HOST_NUMA node 0 does not create it; created at HOST", out["log"])

    def test_released_host_allocation_is_created_at_host_again(self):
        out = self.probe("hostrel")
        self.recreated_at_host(out, "first")
        self.recreated_at_host(out, "second")

    def test_temporary_reference_release_keeps_host_mark(self):
        # Before: releasing the retained reference cleared the allocation's
        # HOST mark, the remap carried no mark, and "load" failed with
        # INVALID_VALUE on a GPU of NUMA node 1 (invariant 11: load puts
        # back what the app had).
        out = self.probe("tempref")
        self.assertEqual(out["same_value"], "1", "the stub did not return the same value: %s" % out)
        self.recreated_at_host(out, "first")

    def refused_by_name(self, out, node):
        self.assertEqual(out["first_saved"], "1", out)
        self.assertEqual(out["first_host_creates"], "0",
                         "a HOST_NUMA node %d allocation was created at HOST, on any node: %s" % (node, out))
        self.assertEqual(out["first_load"], str(1), out)  # CUDA_ERROR_INVALID_VALUE
        self.assertIn("cuMemCreate_on_host_NUMA_node_%d" % node, out["first_reply"], out)
        self.assertIn("CUDA_ERROR_INVALID_VALUE", out["first_reply"], out)

    def test_numa_node_1_allocation_does_not_fall_back_to_host(self):
        self.refused_by_name(self.probe("numa1"), 1)

    def test_numa_node_0_allocation_does_not_fall_back_to_host(self):
        self.refused_by_name(self.probe("numa0"), 0)

    def test_reused_handle_value_is_not_taken_for_host(self):
        out = self.probe("reuse")
        self.assertEqual(out["same_value"], "1", "the stub did not reuse the handle value: %s" % out)
        self.refused_by_name(out, 0)


if __name__ == "__main__":
    unittest.main()
