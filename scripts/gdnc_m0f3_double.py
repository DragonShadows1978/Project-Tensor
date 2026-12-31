"""Run the device pool test's body on a host pool model, plain and with registered faults."""
# Project-Tensor ENG8-A stand-in (2026), included. CUDA Programming Guide 4.3.4.3, counter and reset semantics.
# Mutation testing (1978). Local pool model. Unverified — lead to check.
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gdnc_m0f3_build import ART, TMP, check, now, save, sha
from gdnc_m0f3_suite import SLOT, checked_tree

MODEL = r'''
#define cudaMallocAsync base_malloc
#define cudaFreeAsync base_free
#define cudaMemPoolSetAttribute base_set
#define cudaMemPoolTrimTo base_trim
#include "eng8_fakert.c"
#undef cudaMallocAsync
#undef cudaFreeAsync
#undef cudaMemPoolSetAttribute
#undef cudaMemPoolTrimTo
static struct { void* p; size_t n; } g_live[4096];
static uint64_t used, used_high, reserved, reserved_high;
static int fault(const char* name) { const char* s = getenv("GDNC_POOL_FAULT"); return s && !strcmp(s, name); }
static void account(void) {
  if (used > reserved) reserved = used;
  if (used > used_high) used_high = used;
  if (reserved > reserved_high) reserved_high = reserved;
}
cudaError_t cudaMallocAsync(void** p, size_t n, cudaStream_t s) {
  cudaError_t e = base_malloc(p, n, s); if (e) return e;
  for (int i = 0; i < 4096; ++i) if (!g_live[i].p) { g_live[i].p = *p; g_live[i].n = n; used += n; break; }
  account(); return cudaSuccess;
}
cudaError_t cudaFreeAsync(void* p, cudaStream_t s) {
  for (int i = 0; i < 4096; ++i) if (g_live[i].p == p) { g_live[i].p = 0; used -= g_live[i].n; break; }
  return base_free(p, s);
}
cudaError_t cudaMemPoolTrimTo(cudaMemPool_t p, size_t n) { (void)p; (void)n; reserved = used; return cudaSuccess; }
cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t p, enum cudaMemPoolAttr a, void* v) {
  (void)p; (void)v;
  if (a == cudaMemPoolAttrUsedMemHigh && !fault("used_reset_ignored")) used_high = used;
  if (a == cudaMemPoolAttrReservedMemHigh && !fault("reserved_reset_ignored")) reserved_high = reserved;
  return cudaSuccess;
}
cudaError_t cudaMemGetInfo(size_t* f, size_t* t) { *f = 1000; *t = 2000; return cudaSuccess; }
cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t p, enum cudaMemPoolAttr a, void* v) {
  (void)p;
  *(uint64_t*)v = fault("counters_flat") ? 0 : a == cudaMemPoolAttrUsedMemCurrent ? used : a == cudaMemPoolAttrUsedMemHigh ? used_high
                : a == cudaMemPoolAttrReservedMemCurrent ? reserved : reserved_high;
  return cudaSuccess;
}
'''
CHILD = "import sys; sys.path[:0] = sys.argv[1:]; import test_gdnc_m0f3_slot as t; t.test_pool_counters_follow_an_allocation()"

work = TMP / "double"
work.mkdir()
root = checked_tree("E4g")
(work / "model.c").write_text(MODEL)
subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I" + str(root / "tensor_cuda/tests/support"), "-I/usr/local/cuda-12.6/include",
                "-o", str(work / "model.so"), str(work / "model.c")], check=True, timeout=120)
rows = {}
for name in ("none", "counters_flat", "used_reset_ignored", "reserved_reset_ignored"):
    p = subprocess.run(["timeout", "120s", "nice", "-n", "19", sys.executable, "-B", "-P", "-c", CHILD, str(root / "tensor_cuda"),
                        str(root / "tensor_cuda/tests")], capture_output=True, text=True,
                       env=dict(os.environ, LD_PRELOAD=str(work / "model.so"), GDNC_POOL_FAULT=name))
    rows[name] = dict(exit=p.returncode, tail=p.stderr.replace(os.path.expanduser("~"), "$HOME").splitlines()[-6:])
ok = rows["none"]["exit"] == 0 and all(r["exit"] == 1 and any("AssertionError" in s for s in r["tail"])
                                       for k, r in rows.items() if k != "none")
save(ART / "POOL_DOUBLE.json", dict(verdict="PASS" if ok else "RED", time=now(), test=SLOT, test_sha256=sha(root / SLOT),
     module_sha256=check("E4")["module_sha256"], rows=rows, scope="Host pool model, not a device result."))
print("double", ok, {k: r["exit"] for k, r in rows.items()})
raise SystemExit(int(not ok))
