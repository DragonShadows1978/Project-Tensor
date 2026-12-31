"""Error slot and pool counter checks for tc.memory_stats and tc.reset_memory_high."""
# Prior art: ENG8-A stand-in rows (2026, this repo); library-level fault injection (LFI, Marinescu and Candea, 2009;
# unverified -- lead to check); CUDA Runtime API "Error Handling"; CUDA Programming Guide 4.3.4.3 (pool counters).
import gc
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import tensor_cuda as tc

HERE = os.path.dirname(os.path.abspath(__file__))
SUPPORT = os.path.join(HERE, "support")
PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(tc.__file__)))
HIDDEN = os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "99")
CUDA_INCLUDE = next((d for d in ("/usr/local/cuda-12.6/include", "/usr/local/cuda/include")
                     if os.path.exists(os.path.join(d, "cuda_runtime_api.h"))), None)
POOL = ["cudaDeviceSynchronize", "cudaGetDevice", "cudaDeviceGetDefaultMemPool"]
CALLS = {"memory_stats": POOL + ["cudaMemGetInfo"] + ["cudaMemPoolGetAttribute"] * 4,
         "reset_memory_high": POOL + ["cudaMemPoolSetAttribute"] * 2}
ROWS = [(fn, call, calls[:i + 1].count(call)) for fn, calls in CALLS.items() for i, call in enumerate(calls)]

STAND_IN = r'''
#include "eng8_fakert.c"
cudaError_t cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
  cudaError_t e = inj("cudaMemGetInfo"); if (e) return e;
  *free_bytes = 1000; *total_bytes = 2000; return cudaSuccess;
}
cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t p, enum cudaMemPoolAttr a, void* v) {
  (void)p; cudaError_t e = inj("cudaMemPoolGetAttribute"); if (e) return e;
  *(uint64_t*)v = a == cudaMemPoolAttrUsedMemCurrent ? 1 : a == cudaMemPoolAttrUsedMemHigh ? 2
                : a == cudaMemPoolAttrReservedMemCurrent ? 3 : a == cudaMemPoolAttrReservedMemHigh ? 4 : 0;
  return cudaSuccess;
}
'''

CHILD = r'''
import ctypes, json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
L = ctypes.CDLL(None)
L.eng8_calls.restype = L.eng8_injected.restype = ctypes.c_ulong
L.eng8_arm.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
fn, call, nth = sys.argv[2], sys.argv[3], int(sys.argv[4])

def step(body):
    try:
        row = {"outcome": "ok", "value": body()}
    except Exception as e:
        row = {"outcome": type(e).__name__, "message": str(e)}
    return dict(row, slot=L.cudaPeekAtLastError())

def upload_add():
    a = tc.tensor(np.ones(4, np.float32))
    b = a + a
    return list(b.shape)

rec = {"warm": step(upload_add)}
L.eng8_reset()
if nth:
    L.eng8_arm(call.encode(), nth, 1)
rec["call"] = dict(step(getattr(tc, fn)), calls=L.eng8_calls(), injected=L.eng8_injected())
L.eng8_disarm()
rec["after"] = step(upload_add)
print("GDNCROW " + json.dumps(rec))
'''


@pytest.fixture(scope="module")
def stand_in(tmp_path_factory):
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None or CUDA_INCLUDE is None:
        pytest.skip("no C compiler or no CUDA toolkit headers for the stand-in")
    work = tmp_path_factory.mktemp("gdnc_m0f3")
    (work / "stand_in.c").write_text(STAND_IN)
    subprocess.run([cc, "-O1", "-fPIC", "-shared", "-I" + SUPPORT, "-I" + CUDA_INCLUDE, "-o", str(work / "stand_in.so"),
                    str(work / "stand_in.c")], check=True, timeout=120)
    return str(work / "stand_in.so")


def run_row(stand_in, fn, call="none", nth=0):
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, PKG_PARENT, fn, call, str(nth)],
                       env=dict(os.environ, LD_PRELOAD=stand_in), capture_output=True, text=True, timeout=300)
    lines = [s for s in p.stdout.splitlines() if s.startswith("GDNCROW ")]
    assert p.returncode == 0 and len(lines) == 1, p.stderr[-2000:]
    rec = dict(json.loads(lines[0][8:]), row=[fn, call, nth],
               markers=[s for s in p.stderr.splitlines() if s.startswith("GDNC_M0F3_MUTANT_LINE")])
    out = os.environ.get("GDNC_M0F3_ROW_DIR")
    if out:
        with open(os.path.join(out, f"{fn}-{call}-{nth}.json"), "w") as f:
            json.dump(rec, f, indent=1)
    clean = {"outcome": "ok", "value": [4], "slot": 0}
    assert rec["warm"] == clean, rec
    return rec, clean


@pytest.mark.skipif(not HIDDEN, reason="stand-in rows run only with the GPU hidden")
@pytest.mark.parametrize("fn", CALLS)
def test_every_call_has_a_row(stand_in, fn):
    rec, clean = run_row(stand_in, fn)
    value = dict(device_free=1000, device_total=2000, pool_used_current=1, pool_used_high=2, pool_reserved_current=3,
                 pool_reserved_high=4) if fn == "memory_stats" else None
    assert rec["call"] == {"outcome": "ok", "value": value, "slot": 0, "calls": len(CALLS[fn]), "injected": 0}, rec
    assert rec["after"] == clean, rec


@pytest.mark.skipif(not HIDDEN, reason="stand-in rows run only with the GPU hidden")
@pytest.mark.parametrize("fn,call,nth", ROWS)
def test_failed_call_leaves_a_clean_slot(stand_in, fn, call, nth):
    rec, clean = run_row(stand_in, fn, call, nth)
    got = rec["call"]
    assert got["outcome"] == "RuntimeError" and got["message"].startswith(f"{fn}: {call}"), rec
    assert got["injected"] == 1 and got["slot"] == 0, rec
    assert rec["after"] == clean, rec


@pytest.mark.skipif(HIDDEN, reason="needs a GPU")
def test_pool_counters_follow_an_allocation():
    size = 64 << 20

    def reset():
        tc.reset_memory_high()
        s = tc.memory_stats()
        for kind in ("used", "reserved"):
            assert s[f"pool_{kind}_high"] == s[f"pool_{kind}_current"], s

    tc.set_alloc_pooling(True)
    try:
        before = tc.memory_stats()["pool_used_current"]
        x = tc.tensor(np.zeros(size // 4, np.float32))
        assert tc.memory_stats()["pool_used_current"] - before >= size
        y = tc.tensor(np.zeros(size // 4, np.float32))
        del y
        gc.collect()
        s = tc.memory_stats()
        assert s["pool_used_high"] - s["pool_used_current"] >= size, s
        reset()
        del x
        gc.collect()
        tc.synchronize()
        tc.empty_cache()
        s = tc.memory_stats()
        assert abs(s["pool_used_current"] - before) <= 1 << 20, s
        for kind in ("used", "reserved"):
            assert s[f"pool_{kind}_high"] - s[f"pool_{kind}_current"] >= size, s
        reset()
    finally:
        tc.set_alloc_pooling(False)
