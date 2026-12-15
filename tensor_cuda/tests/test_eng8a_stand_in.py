"""ENG8-A CPU rows under the host-memory CUDA runtime stand-in (tests/support/eng8_fakert.c), GPU hidden.

GA1: compact packed rotate / prepare / append allocate and launch on the operands' device and restore the caller's.
GA2: after each raise class (and each R-A3 site) the thread's CUDA error slot is clean and an unrelated upload plus
a + a succeeds; messages are the exact pre-change texts. GA5 (CPU): tc.causal_pv exists and refuses bad arguments
with no CUDA call. Each row runs in its own child interpreter with the stand-in preloaded, on the tensor_cuda package
this pytest process imported. ENG8A_ROW_RECORD_DIR, when set, receives each row's record as <row>.json.

Prior art: LD_PRELOAD interposition (ENG3/ENG5 counters, ENG8 S0's stand-in, this repo); library-level fault
injection (LFI, Marinescu and Candea, 2009; unverified -- lead to check); the CUDA Runtime error model.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

import tensor_cuda as tc

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "support", "eng8_fakert.c")
PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(tc.__file__)))
HIDDEN = os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "99")
pytestmark = pytest.mark.skipif(not HIDDEN, reason="stand-in rows run only with the GPU hidden")
CUDA_INCLUDE = next((d for d in ("/usr/local/cuda-12.6/include", "/usr/local/cuda/include")
                     if os.path.exists(os.path.join(d, "cuda_runtime_api.h"))), None)
INV = "cudaErrorInvalidValue: invalid argument"

CHILD = r'''
import ctypes, json, os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
L = ctypes.CDLL(None)
for n in ("eng8_alloc", "eng8_launch", "eng8_setdev", "eng8_oom", "eng8_calls", "eng8_injected"):
    getattr(L, n).restype = ctypes.c_ulong
L.cudaPeekAtLastError.restype = ctypes.c_int
L.cudaGetLastError.restype = ctypes.c_int
L.eng8_arm.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
row = sys.argv[2]
rec = {"row": row, "module": os.path.realpath(tc._C.__file__)}

def counts():
    return {"alloc_dev0": L.eng8_alloc(0), "alloc_dev1": L.eng8_alloc(1), "launch_dev0": L.eng8_launch(0),
            "launch_dev1": L.eng8_launch(1), "cudaSetDevice_calls": L.eng8_setdev(), "calls": L.eng8_calls(),
            "injected": L.eng8_injected()}

def T(shape, dtype="float32", host=None):
    a = np.random.default_rng(20261214).standard_normal(shape).astype(np.float32) if host is None else host
    t = tc._C.tensor(a, "cuda", False)
    return t.astype(dtype) if dtype not in ("float32",) and host is None else t

def arm(name, nth, code=1):
    L.eng8_arm(name.encode(), nth, code)

def step(name, fn):
    L.eng8_reset()
    try:
        r = fn()
        rec[name] = {"outcome": "ok"}
    except Exception as e:
        rec[name] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)}
    L.eng8_disarm()
    rec[name]["slot_after"] = L.cudaPeekAtLastError()
    rec[name]["counts"] = counts()

def after():
    step("after_upload_add", lambda: (lambda t: t + t)(T((4,))))

def bwd_inputs(dtype, D=64):
    q = T((1, 1, 1, D), dtype); k = T((1, 1, 1, D), dtype); kq = T((1, 1, 1, D), dtype); v = T((1, 1, 1, D), dtype)
    dO = T((1, 1, 1, D), dtype); out = T((1, 1, 1, D), dtype)
    lse = T((1, 1, 1)); thr = T((1, 1, 1))
    return q, k, kq, v, dO, lse, thr, out

def bwd(variant, dtype):
    tc._C.bp_kernel_3_profile(True)
    a = bwd_inputs(dtype)
    return lambda: tc._C.apa_selective_bwd_variant(*a, 0.125, False, variant)

def packed_inputs():
    k = T((1, 1, 4, 128), "bfloat16"); q = T((1, 1, 1, 128), "bfloat16"); r = T((1, 128, 128))
    codes = tc._C.tensor(np.zeros((1, 1, 4, 64), np.uint8), "cuda", False)
    return k, q, r, codes, T((1, 1, 4)), T((15,))

def gemv(entry):
    K, N = 16384, 2
    x = T((1, K))
    if entry == "int4":
        p = tc._C.tensor(np.zeros((N, K // 2), np.uint8), "cuda", False)
        s = T((N, K // 128), "float16"); z = T((N, K // 128), "float16")
        return lambda: tc._C.int4_linear_fused(x, p, s, z, 128)
    if entry == "intn":
        p = tc._C.tensor(np.zeros((N, K // 4), np.uint8), "cuda", False)
        s = T((N, K // 128), "float16"); z = T((N, K // 128), "float16")
        return lambda: tc._C.intn_linear_fused(x, p, s, z, 2, K, 128)
    b = tc._C.tensor(np.zeros((N, K // 32, 16), np.uint8), "cuda", False)
    s = tc._C.tensor(np.full((N, K // 32), 127, np.uint8), "cuda", False)
    return lambda: tc._C.mxfp4_linear(x, b, s)

if row == "control":
    a = T((4,)); after()
elif row.startswith("ga1_"):
    k, q, r, codes, sc, bnd = packed_inputs()
    rot, norms = T((1, 1, 4, 128)), T((1, 1, 4, 1))
    rec["k_device"] = k.device
    L.cudaSetDevice(1)
    name = row[4:]
    if name.endswith("_switch_fails"):
        arm("cudaSetDevice", 1, 101); name = name[:-len("_switch_fails")]
    if name.endswith("_restore_fails"):
        arm("cudaSetDevice", 2, 101); name = name[:-len("_restore_fails")]
    calls = {
        "packed_rotate": lambda: tc._spo2.packed_rotate(q, r, 1, True),
        "packed_prepare": lambda: tc._spo2.packed_prepare(k, r, 0),
        "packed_append_tq": lambda: tc._spo2.packed_append(k, codes, sc, rot, norms, bnd, 0, True),
        "packed_append_int4": lambda: tc._spo2.packed_append(k, codes, sc, rot, norms, bnd, 0, False),
        "packed_prepare_pitched_control": lambda: tc._spo2.packed_prepare_pitched(k, r, 0, 4, 4 * 128, 4),
    }
    fn = calls[name]
    L.eng8_reset()
    try:
        fn(); rec["call"] = {"outcome": "ok"}
    except Exception as e:
        rec["call"] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)}
    L.eng8_disarm()
    rec["call"]["slot_after"] = L.cudaPeekAtLastError()
    rec["call"]["counts"] = counts()
    cur = ctypes.c_int(-1); L.cudaGetDevice(ctypes.byref(cur)); rec["current_device_after"] = cur.value
    L.cudaSetDevice(0)
    after()
elif row == "ga2_to":
    a = T((4,)); arm("cudaMemcpy", 1); step("call", lambda: tc._C._core_to(a, "cpu")); after()
elif row == "ga2_storage_oom":
    a = T((1,)); step("call", lambda: a.expand([2 ** 38])); after()
elif row == "ga2_check_cuda":
    q = T((1, 1, 1, 64), "bfloat16"); k = T((1, 1, 2, 64), "bfloat16"); v = T((1, 1, 2, 64), "bfloat16")
    arm("cudaMemsetAsync", 1)
    step("call", lambda: tc._C.apa_gemm_selective_attention(q, k, v, 0.125, 1.0, False))
    after()
elif row in ("ga2_pv_copy", "ga2_pv_flags"):
    w = T((1, 1, 4, 6)); v = T((1, 1, 6, 8))
    arm("cudaMemcpy" if row == "ga2_pv_copy" else "cudaMemset", 1)
    step("call", lambda: tc._C._masked_nonfinite_keys(w, v)); after()
elif row == "ga2_backward":
    a = tc._C.tensor(np.zeros((2, 0), np.float32), "cuda", True)
    b = tc._C.tensor(np.zeros((0, 3), np.float32), "cuda", True)
    c = tc._C.matmul(a, b, 1.0, False).sum()
    arm("cudaGetDevice", 0)
    step("call", lambda: c.backward()); after()
elif row == "ga2_raster":
    i64 = lambda: tc._C.tensor(np.zeros((1,), np.int64), "cuda", False)
    p, d, f = i64(), i64(), i64()
    arm("cudaMemset", 1)
    step("call", lambda: tc._C.raster_winner_scatter_min(p, d, f, 4, 256)); after()
elif row in ("ga2_event_bk2", "ga2_event_bk3"):
    fn = bwd("f", "float32") if row.endswith("bk2") else bwd("g1", "bfloat16")
    arm("cudaEventCreate", 1); step("call", fn); after()
elif row in ("ga2_eb3_resources", "ga2_eb4_resources"):
    arm("cudaFuncGetAttributes", 1)
    step("call", tc._spo2.eb3_resources if "eb3" in row else tc._spo2.eb4_resources); after()
elif row == "ga2_apamq_timer":
    q = T((1, 1, 1, 64), "float16"); k = T((1, 1, 2, 64), "float16"); v = T((1, 1, 2, 64), "float16")
    arm("cudaEventCreate", 1)
    step("call", lambda: tc._C._apa_int4_profile_stages(q, k, v, 0.125, 1.0, False, 0, 1)); after()
elif row == "ga2_refine_stats":
    q = T((1, 1, 4, 64), "float16"); k = T((1, 1, 4, 64), "float16"); v = T((1, 1, 4, 64), "float16")
    step("setup_frac", lambda: tc._C.apa_int4_sdpa_noncausal(q, k, v, 0.125, 1.0, False))
    arm("cudaMemcpy", 1); step("call", lambda: tc._C.apa_refine_stats(False)); after()
elif row in ("ra3_pool_setattr", "ra3_pool_getdevice"):
    arm("cudaMemPoolSetAttribute" if row.endswith("setattr") else "cudaGetDevice", 1)
    step("call", lambda: T((4,))); after()
elif row in ("ra3_empty_trim", "ra3_empty_getdevice"):
    a = T((4,))
    arm("cudaMemPoolTrimTo" if row.endswith("trim") else "cudaGetDevice", 1)
    step("call", tc.empty_cache); after()
elif row.startswith("ra3_bk2_destroy") or row.startswith("ra3_bk3_destroy"):
    fn = bwd("f", "float32") if "bk2" in row else bwd("g1", "bfloat16")
    if row.endswith("unwind"):
        arm("cudaEventRecord", 2)
    arm("cudaEventDestroy", 1)
    step("call", fn); after()
elif row == "ra3_eb3_ticket_free":
    S = 64
    q = T((1, 2, 1, 128), "bfloat16"); k = T((1, 1, S, 128), "bfloat16"); v = T((1, 1, S, 128), "bfloat16")
    codes = tc._C.tensor(np.zeros((1, 1, S, 64), np.uint8), "cuda", False)
    sc = T((1, 1, S)); rot = T((1, 128, 128)); cb = T((16,))
    arm("cudaMemset", 1); arm("cudaFree", 1)
    step("call", lambda: tc._spo2.eb3_run(q, k, v, (codes, sc, rot, cb), 0.088, 8.0, None, "partition", False, False,
                                          False, 0))
    after()
elif row.startswith("ra3_funcattr_"):
    fn = gemv(row[len("ra3_funcattr_"):])
    arm("cudaFuncSetAttribute", 1); step("call", fn); after()
elif row.startswith("ga5_"):
    w = T((1, 1, 4, 6)); v = T((1, 1, 6, 8))
    rec["has_causal_pv"] = hasattr(tc, "causal_pv") and "causal_pv" in tc.__all__
    kw = {"ga5_divisor": dict(chunk_rows=3, first_query=2), "ga5_zero_rows": dict(chunk_rows=0, first_query=2),
          "ga5_float_rows": dict(chunk_rows=2.0, first_query=2), "ga5_bool_window": dict(chunk_rows=4, first_query=2,
                                                                                         window=True),
          "ga5_negative_window": dict(chunk_rows=4, first_query=2, window=-1),
          "ga5_str_first_query": dict(chunk_rows=4, first_query="2")}[row]
    step("call", lambda: tc.causal_pv(w, v, **kw))
print("ENG8AROW " + json.dumps(rec), flush=True)
'''

GA1 = ["packed_rotate", "packed_prepare", "packed_append_tq", "packed_append_int4"]
GA2_RAISE = {
    "ga2_to": ("RuntimeError", "NDArray::to: cudaMemcpy failed: " + INV),
    "ga2_storage_oom": ("RuntimeError", "cudaMalloc failed: out of memory"),
    "ga2_check_cuda": ("RuntimeError", "SB2 initialize call counters: invalid argument"),
    "ga2_pv_copy": ("RuntimeError", "causal PV: invalid argument"),
    "ga2_pv_flags": ("RuntimeError", "causal PV key flags: cudaMemset failed: " + INV),
    "ga2_backward": ("RuntimeError", "matmul backward: cudaGetDevice: invalid argument"),
    "ga2_raster": ("RuntimeError", "CUDA error at raster_winner_scatter_min(init): invalid argument"),
    "ga2_event_bk2": ("RuntimeError", "invalid argument"),
    "ga2_event_bk3": ("RuntimeError", "invalid argument"),
    "ga2_eb3_resources": ("RuntimeError", "apa_eb3_resources: attributes"),
    "ga2_eb4_resources": ("RuntimeError", "apa_eb4_resources: attributes"),
    "ga2_apamq_timer": ("RuntimeError", "APAMQ-DF1 cudaEventCreate failed"),
    "ga2_refine_stats": ("RuntimeError", "apa_refine_stats: counter copy failed"),
}
RA3_QUIET = ["ra3_pool_setattr", "ra3_pool_getdevice", "ra3_empty_trim", "ra3_empty_getdevice", "ra3_bk2_destroy",
             "ra3_bk3_destroy"]
RA3_UNWIND = ["ra3_bk2_destroy_unwind", "ra3_bk3_destroy_unwind"]
RA3_FUNCATTR = {"ra3_funcattr_int4": "int4_linear_fused", "ra3_funcattr_intn": "intn_linear_fused",
                "ra3_funcattr_mxfp4": "mxfp4_linear"}
GA5_REFUSALS = {"ga5_divisor": ("ValueError", "causal PV row geometry"),
                "ga5_zero_rows": ("ValueError", "causal PV row geometry"),
                "ga5_float_rows": ("TypeError", "chunk_rows must be an int"),
                "ga5_bool_window": ("TypeError", "window must be an int"),
                "ga5_negative_window": ("ValueError", "window must be >= 0"),
                "ga5_str_first_query": ("TypeError", "first_query must be an int")}


@pytest.fixture(scope="session")
def stand_in(tmp_path_factory):
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None or CUDA_INCLUDE is None:
        pytest.skip("no C compiler or no CUDA toolkit headers for the stand-in")
    so = tmp_path_factory.mktemp("eng8a_fakert") / "eng8_fakert.so"
    subprocess.run([cc, "-O1", "-fPIC", "-shared", "-I" + CUDA_INCLUDE, "-o", str(so), SRC], check=True, timeout=120)
    return str(so)


def run_row(stand_in, row):
    env = dict(os.environ, LD_PRELOAD=stand_in, TC_APA_SP="1", PYTHONDONTWRITEBYTECODE="1")
    if row == "ga2_refine_stats":
        env["TC_APA_FRAC"] = "1"
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, PKG_PARENT, row], env=env, capture_output=True,
                       text=True, timeout=300)
    lines = [l for l in p.stdout.splitlines() if l.startswith("ENG8AROW ")]
    rec = json.loads(lines[-1][9:]) if lines else {"row": row, "child_error": p.returncode,
                                                   "stderr_tail": p.stderr[-2000:]}
    rec["markers"] = sorted({l.strip() for l in p.stderr.splitlines() if "ENG8_MUTANT_LINE" in l})
    out = os.environ.get("ENG8A_ROW_RECORD_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, row + ".json"), "w") as f:
            json.dump(rec, f, indent=1)
    assert "child_error" not in rec, rec
    return rec


def assert_clean_after(rec):
    assert rec["after_upload_add"]["outcome"] == "ok", rec["after_upload_add"]
    assert rec["after_upload_add"]["slot_after"] == 0, rec["after_upload_add"]


def test_control_row(stand_in):
    rec = run_row(stand_in, "control")
    assert_clean_after(rec)


@pytest.mark.parametrize("name", GA1)
def test_ga1_operand_device(stand_in, name):
    rec = run_row(stand_in, "ga1_" + name)
    c = rec["call"]
    assert c["outcome"] == "ok", c
    assert c["counts"]["alloc_dev1"] == 0 and c["counts"]["launch_dev1"] == 0, c
    assert c["counts"]["launch_dev0"] >= 1, c
    assert rec["current_device_after"] == 1, rec
    assert c["slot_after"] == 0, c


def test_ga1_pitched_control(stand_in):
    rec = run_row(stand_in, "ga1_packed_prepare_pitched_control")
    c = rec["call"]
    assert c["outcome"] == "ok" and c["counts"]["alloc_dev1"] == 0 and c["counts"]["launch_dev1"] == 0, c
    assert rec["current_device_after"] == 1, rec


@pytest.mark.parametrize("name", GA1)
def test_ga1_switch_refusal(stand_in, name):
    rec = run_row(stand_in, "ga1_" + name + "_switch_fails")
    c = rec["call"]
    assert c["outcome"] == "raised" and "cudaSetDevice failed" in c["message"], c
    assert c["counts"]["launch_dev0"] == 0 and c["counts"]["launch_dev1"] == 0, c
    assert c["slot_after"] == 0, c
    assert rec["current_device_after"] == 1, rec
    assert_clean_after(rec)


@pytest.mark.parametrize("name", GA1)
def test_ga1_restore_failure_raised(stand_in, name):
    rec = run_row(stand_in, "ga1_" + name + "_restore_fails")
    c = rec["call"]
    assert c["outcome"] == "raised" and "restoring the caller's CUDA device 1 failed" in c["message"], c
    assert c["slot_after"] == 0, c


@pytest.mark.parametrize("row", sorted(GA2_RAISE))
def test_ga2_raise_class(stand_in, row):
    rec = run_row(stand_in, row)
    c = rec["call"]
    exc, msg = GA2_RAISE[row]
    assert c["outcome"] == "raised" and c["exc_type"] == exc and c["message"] == msg, c
    assert c["slot_after"] == 0, c
    assert_clean_after(rec)


@pytest.mark.parametrize("row", RA3_QUIET)
def test_ra3_cleanup_and_pool(stand_in, row):
    rec = run_row(stand_in, row)
    c = rec["call"]
    assert c["counts"]["injected"] >= 1, c
    assert c["outcome"] == "ok", c
    assert c["slot_after"] == 0, c
    assert_clean_after(rec)


@pytest.mark.parametrize("row", RA3_UNWIND)
def test_ra3_cleanup_on_unwind(stand_in, row):
    rec = run_row(stand_in, row)
    c = rec["call"]
    assert c["counts"]["injected"] >= 2, c
    assert c["outcome"] == "raised" and c["message"] == "invalid argument", c
    assert c["slot_after"] == 0, c
    assert_clean_after(rec)


def test_ra3_eb3_ticket_free_on_error(stand_in):
    rec = run_row(stand_in, "ra3_eb3_ticket_free")
    c = rec["call"]
    assert c["counts"]["injected"] >= 2, c
    assert c["outcome"] == "raised" and c["message"] == "apa tickets: zero", c
    assert c["slot_after"] == 0, c
    assert_clean_after(rec)


@pytest.mark.parametrize("row", sorted(RA3_FUNCATTR))
def test_ra3_func_set_attribute(stand_in, row):
    rec = run_row(stand_in, row)
    c = rec["call"]
    assert c["outcome"] == "raised", c
    assert c["message"] == RA3_FUNCATTR[row] + ": cudaFuncSetAttribute failed: " + INV, c
    assert c["counts"]["launch_dev0"] == 0 and c["counts"]["launch_dev1"] == 0, c
    assert c["slot_after"] == 0, c
    assert_clean_after(rec)


@pytest.mark.parametrize("row", sorted(GA5_REFUSALS))
def test_ga5_causal_pv_refusal(stand_in, row):
    rec = run_row(stand_in, row)
    assert rec["has_causal_pv"], rec
    c = rec["call"]
    exc, text = GA5_REFUSALS[row]
    assert c["outcome"] == "raised" and c["exc_type"] == exc and text in c["message"], c
    assert c["counts"]["calls"] == 0, c
