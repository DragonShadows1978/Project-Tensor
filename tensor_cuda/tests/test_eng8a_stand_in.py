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
elif row.startswith("gf1_"):
    if row.startswith("gf1_bwd_"):
        env, armed = {"gf1_bwd_getdevice": ({}, ("cudaGetDevice", 1, 1)),
                      "gf1_bwd_report_alloc": ({"ENG8F1_AUX_NEW_FAILS_AFTER_GETDEVICE": "1"}, ("cudaGetDevice", 1, 1)),
                      "gf1_bwd_driver_version": ({"ENG8F1_AUX_DRIVER_FAILS": "35"}, ("cudaGetDeviceCount", 1, 35))}[row]
        os.environ.update(env)
        arm(*armed)
        step("call", lambda: rec.__setitem__("returned", tc._C._bwd_native_selftest("current-device")))
        for key in env:
            os.environ.pop(key)
    elif row.startswith("gf1_timer_"):
        q = T((1, 1, 1, 64), "float16"); k = T((1, 1, 2, 64), "float16"); v = T((1, 1, 2, 64), "float16")
        if row == "gf1_timer_unwind":
            arm("cudaEventSynchronize", 1)
        arm("cudaEventDestroy", 1)
        step("call", lambda: tc._C._apa_int4_profile_stages(q, k, v, 0.125, 1.0, False, 0, 1))
    else:
        a = tc._C.tensor(np.ones((2, 4), np.float32), "cuda", True)
        b = tc._C.tensor(np.ones((4, 3), np.float32), "cuda", True)
        c = tc._C.matmul(a, b, 1.0, False).sum()
        os.environ["ENG8F1_AUX_WORKSPACE_FAILS_THEN"] = "cudaFree" if row == "gf1_bwdgemm_free" else "cudaGetDevice"
        step("call", lambda: c.backward())
        os.environ.pop("ENG8F1_AUX_WORKSPACE_FAILS_THEN")
    after()
elif row.startswith("gf2_"):
    w = T((1, 1, 4, 6)); v = T((1, 1, 6, 8))
    big = [1] * 7
    kw = {"gf2_fq_2p63": dict(first_query=2 ** 63), "gf2_fq_m2p63m1": dict(first_query=-2 ** 63 - 1),
          "gf2_win_2p63": dict(first_query=4, window=2 ** 63), "gf2_win_m2p63m1": dict(first_query=4, window=-2 ** 63 - 1),
          "gf2_rank9_weights": dict(first_query=2), "gf2_rank9_value": dict(first_query=2),
          "gf2_accept_fq_2p63m1": dict(first_query=2 ** 63 - 1), "gf2_accept_fq_m2p63": dict(first_query=-2 ** 63),
          "gf2_accept_win_2p63m1": dict(first_query=4, window=2 ** 63 - 1)}[row]
    if row == "gf2_rank9_weights":
        w = T((4, 6)).reshape(big + [4, 6])
    if row == "gf2_rank9_value":
        v = T((6, 8)).reshape(big + [6, 8])
    step("call", lambda: tc.causal_pv(w, v, chunk_rows=4, **kw))
elif row.startswith("gf3_hidden_") or row.startswith("f02_sdpa_"):
    from tensor_cuda import functional as F
    cap = {}
    def fake(w, v, keys, hidden):
        cap["keys"] = list(keys)
        cap["hidden"] = np.asarray(hidden).astype(bool).tolist()
    F._pv_hiding = fake
    if row.startswith("gf3_hidden_"):
        fq, S, rows, chunk = int(row[len("gf3_hidden_"):]), 6, 8, 4
        tc._C._nonfinite_value_keys = lambda ww, vv: list(range(S))
        w = T((1, 1, rows, S)); v = T((1, 1, S, 4))
        step("call", lambda: tc.causal_pv(w, v, chunk_rows=chunk, first_query=fq))
        cap["hi"] = [sum(1 for h in hr if not h) for hr in cap.get("hidden", [])]
        cap["hi_reference"] = [min(max(fq + r % chunk + 1, 0), S) for r in range(rows)]
    else:
        lq = int(row[len("f02_sdpa_lq"):])
        tc._C._nonfinite_value_keys = lambda ww, vv: [3]
        q = T((1, 1, lq, 8)); k = T((1, 1, 4, 8)); v = T((1, 1, 4, 8))
        m = tc._C.tensor(np.zeros((1, 1, 4, 4), np.float32), "cuda", False)
        step("call", lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=m, is_causal=True))
        cap["hidden_reference"] = [[False]] * 4 if lq == 1 else [[True], [True], [True], [False]]
    rec["capture"] = cap
elif row == "gf8_alignment":
    sizes = [1, 3, 8, 16, 17, 100, 255, 256, 257, 1000, 4096, 65537]
    rec["pointers"] = []
    for name in ("cudaMalloc", "cudaMallocAsync"):
        for n in sizes:
            p = ctypes.c_void_p()
            e = L.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(n)) if name == "cudaMalloc" else \
                L.cudaMallocAsync(ctypes.byref(p), ctypes.c_size_t(n), None)
            rec["pointers"].append({"fn": name, "bytes": n, "status": e, "mod256": (p.value or 0) % 256})
elif row.startswith("gf8_unwind_"):
    mode = row[len("gf8_unwind_"):]
    k = T((1, 1, 4, 128), "bfloat16"); q = T((1, 1, 1, 128), "bfloat16"); r = T((1, 128, 128))
    codes = tc._C.tensor(np.zeros((1, 1, 4, 64), np.uint8), "cuda", False)
    sc = T((1, 1, 4)); bnd = T((15,)); rot = T((1, 1, 4, 128)); norms = T((1, 1, 4, 1))
    L.cudaSetDevice(1)
    entry = mode
    arm("cudaLaunchKernel", 1)
    if mode.endswith("_and_restore_fails"):
        arm("cudaSetDevice", 2, 101); entry = mode[:-len("_and_restore_fails")]
    fns = {"rotate": lambda: tc._spo2.packed_rotate(q, r, 1, True), "prepare": lambda: tc._spo2.packed_prepare(k, r, 0),
           "append_tq": lambda: tc._spo2.packed_append(k, codes, sc, rot, norms, bnd, 0, True),
           "append_int4": lambda: tc._spo2.packed_append(k, codes, sc, rot, norms, bnd, 0, False)}
    step("call", fns[entry])
    cur = ctypes.c_int(-1); L.cudaGetDevice(ctypes.byref(cur)); rec["current_device_after"] = cur.value
    L.cudaSetDevice(0)
    after()
elif row in ("gf8_pool_getdefault", "gf8_empty_getdefault"):
    if row == "gf8_empty_getdefault":
        _ = T((4,))
    arm("cudaDeviceGetDefaultMemPool", 1)
    step("call", (lambda: T((4,))) if row == "gf8_pool_getdefault" else tc.empty_cache); after()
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


AUX_SRC = r'''// ENG8A-F1 row support, preloaded before eng8_fakert for the F1 rows only: cuBLAS handle and GEMM stubs (no device
// work), an injectable cudaDriverGetVersion, and a one-shot operator new failure after a failed cudaGetDevice.
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <cstddef>
#include <cstdlib>
#include <new>

extern "C" int eng8_arm(const char* name, int nth, int code);

namespace {
thread_local bool fail_next_new = false;
int env_int(const char* key) {
  const char* s = std::getenv(key);
  return s ? std::atoi(s) : 0;
}
template <class F> F next_symbol(const char* name) { return reinterpret_cast<F>(dlsym(RTLD_NEXT, name)); }
}  // namespace

void* operator new(std::size_t n) {
  if (fail_next_new) {
    fail_next_new = false;
    throw std::bad_alloc();
  }
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

extern "C" {
cudaError_t cudaGetDevice(int* device) {
  static auto next = next_symbol<cudaError_t (*)(int*)>("cudaGetDevice");
  const cudaError_t e = next(device);
  if (e != cudaSuccess && std::getenv("ENG8F1_AUX_NEW_FAILS_AFTER_GETDEVICE")) fail_next_new = true;
  return e;
}
cudaError_t cudaDriverGetVersion(int* version) {
  const int code = env_int("ENG8F1_AUX_DRIVER_FAILS");
  if (!code) {
    static auto next = next_symbol<cudaError_t (*)(int*)>("cudaDriverGetVersion");
    return next(version);
  }
  eng8_arm("cudaGetDevice", 1, code);
  int device = 0;
  return cudaGetDevice(&device);
}
int cublasCreate_v2(void** handle) {
  *handle = std::malloc(16);
  return 0;
}
int cublasDestroy_v2(void* handle) {
  std::free(handle);
  return 0;
}
int cublasSetStream_v2(void*, cudaStream_t) { return 0; }
int cublasSetAtomicsMode(void*, int) { return 0; }
int cublasSetMathMode(void*, int) { return 0; }
int cublasSetWorkspace_v2(void*, void*, std::size_t) {
  const char* then = std::getenv("ENG8F1_AUX_WORKSPACE_FAILS_THEN");
  if (!then) return 0;
  if (*then) eng8_arm(then, 1, 1);
  return 14;
}
int cublasSgemmStridedBatched(...) { return 0; }
}
'''

GF1 = {"gf1_bwd_getdevice": ("returned", "cudaGetDevice: invalid argument", 1),
       "gf1_bwd_report_alloc": ("returned", "std::bad_alloc", 1),
       "gf1_bwd_driver_version": ("RuntimeError", "cudaGetDeviceCount: CUDA driver version is insufficient for CUDA runtime "
                                  "version", 2),
       "gf1_timer_unwind": ("RuntimeError", "APAMQ-DF1 CUDA event completion failed", 2),
       "gf1_timer_normal": ("ok", None, 1),
       "gf1_bwdgemm_free": ("RuntimeError", "matmul backward: cublasSetWorkspace: an internal operation failed", 1),
       "gf1_bwdgemm_getdevice": ("RuntimeError", "matmul backward: cublasSetWorkspace: an internal operation failed", 1)}
GF2_REFUSED = {"gf2_fq_2p63": ("OverflowError", "causal_pv: first_query"), "gf2_fq_m2p63m1": ("OverflowError", "causal_pv: first_query"),
               "gf2_win_2p63": ("OverflowError", "causal_pv: window"), "gf2_win_m2p63m1": ("OverflowError", "causal_pv: window"),
               "gf2_rank9_weights": ("ValueError", "causal_pv: weights rank 9"), "gf2_rank9_value": ("ValueError", "causal_pv: value rank 9")}
GF2_ACCEPTED = ["gf2_accept_fq_2p63m1", "gf2_accept_fq_m2p63", "gf2_accept_win_2p63m1"]
GF8_UNWIND = ["rotate", "prepare", "append_tq", "append_int4", "prepare_and_restore_fails"]


@pytest.fixture(scope="session")
def f1_aux(tmp_path_factory):
    cxx = shutil.which("g++")
    if cxx is None or CUDA_INCLUDE is None:
        pytest.skip("no C++ compiler or no CUDA toolkit headers for the F1 row support")
    d = tmp_path_factory.mktemp("eng8af1_aux")
    (d / "aux.cpp").write_text(AUX_SRC)
    so = d / "eng8af1_aux.so"
    subprocess.run([cxx, "-std=c++17", "-O1", "-fPIC", "-shared", "-I" + CUDA_INCLUDE, "-o", str(so), str(d / "aux.cpp")],
                   check=True, timeout=120)
    return str(so)


def run_row_f1(stand_in, aux, row):
    env = dict(os.environ, LD_PRELOAD=aux + ":" + stand_in, TC_APA_SP="1", PYTHONDONTWRITEBYTECODE="1")
    if row.startswith("gf1_bwd_"):
        env["CUDA_VISIBLE_DEVICES"] = "99"  # ENG8P-F1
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


@pytest.mark.parametrize("row", sorted(GF1))
def test_gf1_slot_clean(stand_in, f1_aux, row):
    rec = run_row_f1(stand_in, f1_aux, row)
    c = rec["call"]
    kind, text, injected = GF1[row]
    assert c["counts"]["injected"] >= injected, c
    if kind == "returned":
        assert c["outcome"] == "ok" and rec["returned"]["status"] == "failed", rec
        assert rec["returned"]["checks"]["current-device"]["detail"] == text, rec
    elif kind == "ok":
        assert c["outcome"] == "ok", c
    else:
        assert c["outcome"] == "raised" and c["exc_type"] == kind and c["message"] == text, c
    assert c["slot_after"] == 0, c
    assert_clean_after(rec)


@pytest.mark.parametrize("row", sorted(GF2_REFUSED))
def test_gf2_refusal_before_cuda(stand_in, f1_aux, row):
    rec = run_row_f1(stand_in, f1_aux, row)
    c = rec["call"]
    exc, text = GF2_REFUSED[row]
    assert c["outcome"] == "raised" and c["exc_type"] == exc and c["message"].startswith(text), c
    assert c["counts"]["calls"] == 0, c


@pytest.mark.parametrize("row", GF2_ACCEPTED)
def test_gf2_extreme_accepted(stand_in, f1_aux, row):
    rec = run_row_f1(stand_in, f1_aux, row)
    c = rec["call"]
    assert c["outcome"] == "ok", c
    assert c["slot_after"] == 0, c


def gf3_firsts(chunk, keys):
    return ([-2 ** 63, -2 ** 63 + 1] + list(range(-chunk - 2, keys + 3)) +
            list(range(2 ** 63 - chunk - 1, 2 ** 63)))


@pytest.mark.parametrize("chunk", [1, 4])
@pytest.mark.parametrize("keys", [1, 6])
def test_gf3_causal_hi_exact(chunk, keys):
    from tensor_cuda import functional as F
    rows = 2 * chunk
    for first in gf3_firsts(chunk, keys):
        want = [min(max(first + r % chunk + 1, 0), keys) for r in range(rows)]
        assert F._causal_hi(first, rows, chunk, keys).tolist() == want, (first, chunk, keys)


@pytest.mark.parametrize("first", [2 ** 63 - 1, 2 ** 63 - 4, -2 ** 63, 0])
def test_gf3_causal_pv_hidden_bounds(stand_in, f1_aux, first):
    rec = run_row_f1(stand_in, f1_aux, f"gf3_hidden_{first}")
    cap = rec["capture"]
    assert cap["hi"] == cap["hi_reference"], cap


@pytest.mark.parametrize("lq", [1, 4])
def test_f02_sdpa_causal_rows_from_query(stand_in, f1_aux, lq):
    rec = run_row_f1(stand_in, f1_aux, f"f02_sdpa_lq{lq}")
    cap = rec["capture"]
    assert cap.get("keys") == [3], rec
    import numpy as np
    hidden = np.asarray(cap["hidden"], bool)
    got = np.broadcast_to(hidden, np.broadcast_shapes(hidden.shape, (4, 1))).reshape(4, 1).tolist()
    assert got == cap["hidden_reference"], cap


def test_gf8_alignment(stand_in):
    rec = run_row(stand_in, "gf8_alignment")
    assert rec["pointers"] and all(p["status"] == 0 for p in rec["pointers"]), rec
    assert all(p["mod256"] == 0 for p in rec["pointers"]), rec


@pytest.mark.parametrize("mode", GF8_UNWIND)
def test_gf8_guard_unwind_restores(stand_in, mode):
    rec = run_row(stand_in, "gf8_unwind_" + mode)
    c = rec["call"]
    assert c["counts"]["injected"] >= 1, c
    assert c["outcome"] == "raised" and c["message"].startswith("CUDA error at apa_spq1_"), c
    assert c["slot_after"] == 0, c
    restore_fails = mode.endswith("_and_restore_fails")
    assert c["counts"]["injected"] >= (2 if restore_fails else 1), c
    assert rec["current_device_after"] == (0 if restore_fails else 1), rec
    assert_clean_after(rec)


@pytest.mark.parametrize("row", ["gf8_pool_getdefault", "gf8_empty_getdefault"])
def test_gf8_default_pool_failure(stand_in, row):
    rec = run_row(stand_in, row)
    c = rec["call"]
    assert c["counts"]["injected"] >= 1, c
    assert c["outcome"] == "ok" and c["slot_after"] == 0, c
    assert_clean_after(rec)


def test_gf8_causal_pv_docstring_one_line():
    import ast
    import inspect
    from tensor_cuda import functional as F
    fn = ast.parse(inspect.getsource(F)).body
    node = next(n for n in fn if isinstance(n, ast.FunctionDef) and n.name == "causal_pv")
    doc = ast.get_docstring(node, clean=False)
    assert doc and len(doc.splitlines()) == 1, doc


def test_gf8_shim_dir_needs_a_value(tmp_path):
    probe = os.path.join(os.path.dirname(os.path.dirname(HERE)), "scripts", "eng6_probe.py")
    p = subprocess.run([sys.executable, "-B", "-P", probe, PKG_PARENT, str(tmp_path / "unused.json"), "--shim-dir"],
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 2, (p.returncode, p.stderr[-800:])
    assert p.stderr.startswith("usage: eng6_probe.py"), p.stderr[-800:]
    assert not (tmp_path / "unused.json").exists()


def test_tc_max_dims_mirror():
    import re
    from tensor_cuda import functional as F
    core = os.path.join(os.path.dirname(HERE), "include", "tc", "core.h")
    m = re.search(r"constexpr int TC_MAX_DIMS = (\d+);", open(core).read())
    assert m and int(m.group(1)) == F._TC_MAX_DIMS, (core, m and m.group(0))


AUX_BP_SRC = r'''// ENG8A-F2 row support: bp::sample's memory queries, answered on the host (no device).
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstring>
extern "C" {
cudaError_t cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
  *free_bytes = size_t(1) << 30;
  *total_bytes = size_t(2) << 30;
  return cudaSuccess;
}
cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t, cudaMemPoolAttr, void* value) {
  std::uint64_t zero = 0;
  std::memcpy(value, &zero, sizeof zero);
  return cudaSuccess;
}
}
'''

CHILD_F2 = r'''
import ctypes, json, os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
L = ctypes.CDLL(None)
for n in ("eng8_calls", "eng8_injected"):
    getattr(L, n).restype = ctypes.c_ulong
L.cudaPeekAtLastError.restype = ctypes.c_int
L.eng8_arm.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
row = sys.argv[2]
rec = {"row": row, "module": os.path.realpath(tc._C.__file__)}

def T(shape):
    return tc._C.tensor(np.random.default_rng(20261215).standard_normal(shape).astype(np.float32), "cuda", False)

def step(name, fn):
    L.eng8_reset()
    try:
        fn(); rec[name] = {"outcome": "ok"}
    except Exception as e:
        rec[name] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)[:400]}
    L.eng8_disarm()
    rec[name]["slot_after"] = L.cudaPeekAtLastError()
    rec[name]["counts"] = {"calls": L.eng8_calls(), "injected": L.eng8_injected()}

if row.startswith("gg1_"):
    arg, case = row[4:].split(":")
    val = {"bool": True, "float": 2.0, "timedelta_D": np.timedelta64(4, "D"), "timedelta_ns": np.timedelta64(4, "ns"),
           "str": "4", "huge_pos": 10 ** 5000, "huge_neg": -10 ** 5000, "digits40": 10 ** 40 - 1,
           "digits41": 10 ** 40}[case]
    w, v = T((1, 1, 8, 6)), T((1, 1, 6, 4))
    kw = dict(chunk_rows=4, first_query=0, window=0)
    kw[arg] = val
    step("call", lambda: tc.causal_pv(w, v, **kw))
elif row.startswith("gg2_"):
    tc._C.bp_configure(True)
    if row in ("gg2_unwind", "gg2_nested_normal_exit"):
        x = tc._C.tensor(np.ones((4,), np.float32), "cuda", True)
        seen = []
        def fn(t):
            seen.append(1)
            if len(seen) == 2:
                if row == "gg2_unwind":
                    L.eng8_arm(b"cudaEventDestroy", 0, 1)
                    raise ValueError("eng8af2 replay refusal")
                L.eng8_arm(b"cudaEventDestroy", 1, 1)
            return t + t
        s = tc.checkpoint(fn, x).sum()
        step("call", lambda: s.backward())
    elif row == "gg2_scope_normal":
        x = tc._C.tensor(np.ones((4,), np.float32), "cuda", True)
        s = (x + x).sum()
        L.eng8_arm(b"cudaEventDestroy", 1, 1)
        step("call", lambda: s.backward())
    elif row == "gg2_end":
        idx = tc._C.bp_begin("eng8af2")
        L.eng8_arm(b"cudaEventSynchronize", 1, 1)
        step("call", lambda: tc._C.bp_end(idx))
    elif row == "gg2_begin":
        L.eng8_arm(b"cudaEventCreate", 1, 1)
        step("call", lambda: tc._C.bp_begin("eng8af2"))
    rec["bp_rows_after"] = [r["name"] for r in tc._C.bp_rows()]
    step("configure_off", lambda: tc._C.bp_configure(False))
    step("after_upload_add", lambda: (lambda t: t + t)(T((4,))))
print("ENG8AF2ROW " + json.dumps(rec), flush=True)
'''


@pytest.fixture(scope="session")
def f2_aux(tmp_path_factory):
    cxx = shutil.which("g++")
    if cxx is None or CUDA_INCLUDE is None:
        pytest.skip("no C++ compiler or no CUDA toolkit headers for the F2 row support")
    d = tmp_path_factory.mktemp("eng8af2_aux")
    (d / "aux_bp.cpp").write_text(AUX_BP_SRC)
    so = d / "eng8af2_aux_bp.so"
    subprocess.run([cxx, "-std=c++17", "-O1", "-fPIC", "-shared", "-I" + CUDA_INCLUDE, "-o", str(so),
                    str(d / "aux_bp.cpp")], check=True, timeout=120)
    return str(so)


def run_row_f2(stand_in, aux, row, timing=False):
    env = dict(os.environ, LD_PRELOAD=aux + ":" + stand_in, TC_APA_SP="1", PYTHONDONTWRITEBYTECODE="1")
    if timing:
        env["TC_OP_TIMING"] = "1"
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD_F2, PKG_PARENT, row], env=env, capture_output=True,
                       text=True, timeout=300)
    lines = [l for l in p.stdout.splitlines() if l.startswith("ENG8AF2ROW ")]
    rec = json.loads(lines[-1][11:]) if lines else {"row": row, "child_error": p.returncode,
                                                    "stderr_tail": p.stderr[-2000:]}
    rec["child_exit"] = p.returncode
    rec["markers"] = sorted({l.strip() for l in p.stderr.splitlines() if "ENG8_MUTANT_LINE" in l})
    out = os.environ.get("ENG8A_ROW_RECORD_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, row.replace(":", "__") + ".json"), "w") as f:
            json.dump(rec, f, indent=1)
    assert "child_error" not in rec, rec
    return rec


def gg1_integer_types():
    import numpy as np
    found = {t for base in (np.signedinteger, np.unsignedinteger) for t in base.__subclasses__()}
    return sorted((t for t in found if t is not np.timedelta64), key=lambda t: t.__name__)


GG1_ARGS = ["chunk_rows", "first_query", "window"]


@pytest.mark.parametrize("arg", GG1_ARGS)
@pytest.mark.parametrize("dtype", [t.__name__ for t in gg1_integer_types()])
def test_gg1_integer_dtype_hi(monkeypatch, dtype, arg):
    import numpy as np
    from tensor_cuda import functional as F
    t = {x.__name__: x for x in gg1_integer_types()}[dtype]
    info = np.iinfo(t)
    cap = {}

    def fake(w, v, keys, hidden):
        cap["hidden"] = np.asarray(hidden).astype(bool).tolist()

    monkeypatch.setattr(F, "_pv_hiding", fake)
    checked = 0
    for chunk in (1, 4):
        for keys in (1, 6):
            rows = 2 * chunk
            monkeypatch.setattr(tc._C, "_nonfinite_value_keys", lambda ww, vv, keys=keys: list(range(keys)))
            w = tc.tensor(np.zeros((1, 1, rows, keys), np.float32), device="cpu")
            v = tc.tensor(np.zeros((1, 1, keys, 4), np.float32), device="cpu")
            windows = [0, 1, 3, min(int(info.max), 2 ** 63 - 1)] if arg == "window" else [0]
            for first in gf3_firsts(chunk, keys):
                for window in windows:
                    if arg == "first_query" and not info.min <= first <= info.max:
                        continue
                    kw = {"chunk_rows": chunk, "first_query": first, "window": window}
                    kw[arg] = t(kw[arg])
                    cap.clear()
                    tc.causal_pv(w, v, **kw)
                    hi = [min(max(first + r % chunk + 1, 0), keys) for r in range(rows)]
                    lo = [max(0, h - window) if window > 0 else 0 for h in hi]
                    want = [[not lo[r] <= j < hi[r] for j in range(keys)] for r in range(rows)]
                    assert cap.get("hidden") == want, (dtype, arg, chunk, keys, first, window, cap)
                    checked += 1
    assert checked > 0, (dtype, arg)


GG1_REFUSALS = {"bool": "TypeError", "float": "TypeError", "timedelta_D": "TypeError", "timedelta_ns": "TypeError",
                "str": "TypeError", "huge_pos": "range", "huge_neg": "range"}


@pytest.mark.parametrize("case", sorted(GG1_REFUSALS))
@pytest.mark.parametrize("arg", GG1_ARGS)
def test_gg1_refusal(stand_in, f2_aux, arg, case):
    import re
    rec = run_row_f2(stand_in, f2_aux, f"gg1_{arg}:{case}")
    c = rec["call"]
    assert c["outcome"] == "raised", c
    if GG1_REFUSALS[case] == "TypeError":
        assert c["exc_type"] == "TypeError" and c["message"].startswith(f"causal_pv: {arg} must be an int (got "), c
    elif arg == "chunk_rows":
        assert c["exc_type"] == "ValueError", c
        assert c["message"].startswith("causal_pv: causal PV row geometry: chunk_rows must be a positive divisor"), c
    else:
        assert c["exc_type"] == "OverflowError", c
        assert c["message"].startswith(f"causal_pv: {arg} must fit a signed 64-bit integer (got "), c
    if case.startswith("huge"):
        sign = "positive" if case == "huge_pos" else "negative"
        assert c["message"].endswith(f"(got a {sign} integer of {(10 ** 5000).bit_length()} bits)"), c
    assert not re.search(r"\d{41,}", c["message"]), c
    assert c["counts"]["calls"] == 0, c


@pytest.mark.parametrize("case", ["digits40", "digits41"])
def test_gg1_message_digit_boundary(stand_in, f2_aux, case):
    rec = run_row_f2(stand_in, f2_aux, f"gg1_first_query:{case}")
    c = rec["call"]
    assert c["outcome"] == "raised" and c["exc_type"] == "OverflowError", c
    tail = "9" * 40 + ")" if case == "digits40" else f"a positive integer of {(10 ** 40).bit_length()} bits)"
    assert c["message"] == "causal_pv: first_query must fit a signed 64-bit integer (got " + tail, c
    assert c["counts"]["calls"] == 0, c


GG2 = {"gg2_unwind": ("ValueError", "eng8af2 replay refusal"),
       "gg2_nested_normal_exit": ("RuntimeError", "invalid argument"),
       "gg2_scope_normal": ("RuntimeError", "invalid argument"),
       "gg2_end": ("RuntimeError", "invalid argument"),
       "gg2_begin": ("RuntimeError", "invalid argument")}


@pytest.mark.parametrize("row", sorted(GG2))
def test_gg2_bp_scope(stand_in, f2_aux, row):
    rec = run_row_f2(stand_in, f2_aux, row, timing=True)
    assert rec["child_exit"] == 0, rec
    c = rec["call"]
    exc, text = GG2[row]
    assert c["counts"]["injected"] >= 1, c
    assert c["outcome"] == "raised" and c["exc_type"] == exc and c["message"] == text, c
    assert c["slot_after"] == 0, c
    if row in ("gg2_unwind", "gg2_nested_normal_exit"):
        assert not {"checkpoint_replay", "vjp:checkpoint"} & set(rec["bp_rows_after"]), rec["bp_rows_after"]
        assert rec["configure_off"]["outcome"] == "ok", rec["configure_off"]
    assert rec["after_upload_add"]["outcome"] == "ok" and rec["after_upload_add"]["slot_after"] == 0, rec


# ENG8A-F3 GK1 (REV3-F02, REV3-F05). Prior art: LD_PRELOAD interposition with dlsym(RTLD_NEXT) forwarding (glibc);
# Python's operator.index protocol (PEP 357); scope guards (Alexandrescu and Marginean, 2000).
AUX_EV_SRC = r'''// ENG8A-F3 row support: count cudaEventCreate / cudaEventDestroy per created handle, then forward (RTLD_NEXT).
#define _GNU_SOURCE
#include <dlfcn.h>
#include <cuda_runtime_api.h>
#define EV_MAX 65536
static void* ev_handle[EV_MAX];
static int ev_calls[EV_MAX], ev_ok[EV_MAX], ev_n;
cudaError_t cudaEventCreate(cudaEvent_t* ev) {
  static cudaError_t (*next)(cudaEvent_t*);
  if (!next) next = (cudaError_t (*)(cudaEvent_t*))dlsym(RTLD_NEXT, "cudaEventCreate");
  cudaError_t e = next(ev);
  if (e == cudaSuccess && ev_n < EV_MAX) { ev_handle[ev_n] = (void*)*ev; ev_calls[ev_n] = 0; ev_ok[ev_n] = 0; ev_n++; }
  return e;
}
cudaError_t cudaEventDestroy(cudaEvent_t ev) {
  static cudaError_t (*next)(cudaEvent_t);
  if (!next) next = (cudaError_t (*)(cudaEvent_t))dlsym(RTLD_NEXT, "cudaEventDestroy");
  int i = ev_n - 1;
  while (i >= 0 && ev_handle[i] != (void*)ev) i--;
  if (i >= 0) ev_calls[i]++;
  cudaError_t e = next(ev);
  if (e == cudaSuccess && i >= 0) ev_ok[i]++;
  return e;
}
int eng8af3_ev_created(void) { return ev_n; }
int eng8af3_ev_calls(int i) { return (i >= 0 && i < ev_n) ? ev_calls[i] : -1; }
int eng8af3_ev_ok(int i) { return (i >= 0 && i < ev_n) ? ev_ok[i] : -1; }
'''

CHILD_F3 = r'''
import ctypes, json, os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
L = ctypes.CDLL(None)
for n in ("eng8_calls", "eng8_injected"):
    getattr(L, n).restype = ctypes.c_ulong
for n in ("eng8af3_ev_created", "eng8af3_ev_calls", "eng8af3_ev_ok"):
    getattr(L, n).restype = ctypes.c_int
L.eng8af3_ev_calls.argtypes = [ctypes.c_int]
L.eng8af3_ev_ok.argtypes = [ctypes.c_int]
L.cudaPeekAtLastError.restype = ctypes.c_int
L.eng8_arm.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
row = sys.argv[2]
rec = {"row": row, "module": os.path.realpath(tc._C.__file__)}

def T(shape):
    return tc._C.tensor(np.random.default_rng(20261215).standard_normal(shape).astype(np.float32), "cuda", False)

def step(name, fn):
    L.eng8_reset()
    try:
        fn(); rec[name] = {"outcome": "ok"}
    except Exception as e:
        rec[name] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)[:400],
                     "cause": None if e.__cause__ is None else type(e.__cause__).__name__}
    L.eng8_disarm()
    rec[name]["slot_after"] = L.cudaPeekAtLastError()
    rec[name]["counts"] = {"calls": L.eng8_calls(), "injected": L.eng8_injected()}

if row.startswith("gk1_index_"):
    arg, kind = row[len("gk1_index_"):].split(":")
    class Scalar(np.int64):
        pass
    if kind == "none":
        Scalar.__index__ = None
    else:
        def refuse(self):
            raise RuntimeError("eng8af3 index refusal")
        Scalar.__index__ = refuse
    w, v = T((1, 1, 8, 6)), T((1, 1, 6, 4))
    kw = dict(chunk_rows=4, first_query=0, window=0)
    kw[arg] = Scalar(4)
    step("call", lambda: tc.causal_pv(w, v, **kw))
elif row.startswith("gk1_drop_"):
    tc._C.bp_configure(True)
    x = tc._C.tensor(np.ones((4,), np.float32), "cuda", True)
    seen, child = [], {}
    def fn(t):
        seen.append(1)
        if len(seen) == 2:
            before = L.eng8af3_ev_created()
            child["token"] = tc._C.bp_begin("eng8af3_child")
            child["events"] = list(range(before, L.eng8af3_ev_created()))
            if row == "gk1_drop_after_failed_end":
                L.eng8_arm(b"cudaEventDestroy", 2, 1)
                try:
                    tc._C.bp_end(child["token"])
                    child["end"] = "ok"
                except Exception as e:
                    child["end"] = type(e).__name__ + ": " + str(e)
                child["slot_after_end"] = L.cudaPeekAtLastError()
            raise ValueError("eng8af3 replay refusal")
        return t + t
    s = tc.checkpoint(fn, x).sum()
    step("call", lambda: s.backward())
    rec["child"] = {k: v for k, v in child.items() if k != "events"}
    rec["child_events"] = [{"destroy_calls": L.eng8af3_ev_calls(i), "destroyed_ok": L.eng8af3_ev_ok(i)}
                           for i in child.get("events", [])]
    rec["bp_rows_after_unwind"] = [r["name"] for r in tc._C.bp_rows()]
    later = []
    for k in range(3):
        later.append(tc._C.bp_begin(f"eng8af3_later{k}"))
        if later[-1] == child.get("token"):
            break
    rec["later_tokens"] = later
    step("end_child_token", lambda: tc._C.bp_end(child["token"]))
    closed = later[:-1] if rec["end_child_token"]["outcome"] == "ok" else later
    step("close_later", lambda: [tc._C.bp_end(t) for t in reversed(closed)])
    rec["bp_rows_final"] = [r["name"] for r in tc._C.bp_rows()]
    step("configure_off", lambda: tc._C.bp_configure(False))
    step("after_upload_add", lambda: (lambda t: t + t)(T((4,))))
print("ENG8AF3ROW " + json.dumps(rec), flush=True)
'''


@pytest.fixture(scope="session")
def f3_aux(tmp_path_factory, f2_aux):
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None or CUDA_INCLUDE is None:
        pytest.skip("no C compiler or no CUDA toolkit headers for the F3 row support")
    d = tmp_path_factory.mktemp("eng8af3_aux")
    (d / "aux_ev.c").write_text(AUX_EV_SRC)
    so = d / "eng8af3_aux_ev.so"
    subprocess.run([cc, "-O1", "-fPIC", "-shared", "-I" + CUDA_INCLUDE, "-o", str(so), str(d / "aux_ev.c"), "-ldl"],
                   check=True, timeout=120)
    return str(so) + ":" + f2_aux


def run_row_f3(stand_in, aux, row, timing=False):
    env = dict(os.environ, LD_PRELOAD=aux + ":" + stand_in, TC_APA_SP="1", PYTHONDONTWRITEBYTECODE="1")
    if timing:
        env["TC_OP_TIMING"] = "1"
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD_F3, PKG_PARENT, row], env=env, capture_output=True,
                       text=True, timeout=300)
    lines = [l for l in p.stdout.splitlines() if l.startswith("ENG8AF3ROW ")]
    rec = json.loads(lines[-1][11:]) if lines else {"row": row, "child_error": p.returncode,
                                                    "stderr_tail": p.stderr[-2000:]}
    rec["child_exit"] = p.returncode
    rec["markers"] = sorted({l.strip() for l in p.stderr.splitlines() if "ENG8_MUTANT_LINE" in l})
    out = os.environ.get("ENG8A_ROW_RECORD_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, row.replace(":", "__") + ".json"), "w") as f:
            json.dump(rec, f, indent=1)
    assert "child_error" not in rec, rec
    return rec


@pytest.mark.parametrize("kind", ["none", "raises"])
@pytest.mark.parametrize("arg", GG1_ARGS)
def test_gk1_index_failure_named(stand_in, f3_aux, arg, kind):
    rec = run_row_f3(stand_in, f3_aux, f"gk1_index_{arg}:{kind}")
    c = rec["call"]
    assert c["outcome"] == "raised" and c["exc_type"] == "TypeError", c
    assert c["message"] == f"causal_pv: {arg} must be an int (got Scalar)", c
    assert c["cause"] == ("TypeError" if kind == "none" else "RuntimeError"), c
    assert c["counts"]["calls"] == 0, c


@pytest.mark.parametrize("row", ["gk1_drop_manual_child", "gk1_drop_after_failed_end"])
def test_gk1_bp_drop_live_child(stand_in, f3_aux, row):
    rec = run_row_f3(stand_in, f3_aux, row, timing=True)
    assert rec["child_exit"] == 0, rec
    c = rec["call"]
    assert c["outcome"] == "raised" and c["exc_type"] == "ValueError" and c["message"] == "eng8af3 replay refusal", c
    assert c["slot_after"] == 0, c
    ev = rec["child_events"]
    assert len(ev) == 2, rec
    if row == "gk1_drop_manual_child":
        assert ev == [{"destroy_calls": 1, "destroyed_ok": 1}] * 2, ev
    else:
        assert rec["child"]["end"] == "RuntimeError: invalid argument" and rec["child"]["slot_after_end"] == 0, rec["child"]
        assert ev == [{"destroy_calls": 1, "destroyed_ok": 1}, {"destroy_calls": 2, "destroyed_ok": 1}], ev
    assert not {"checkpoint_replay", "vjp:checkpoint", "eng8af3_child"} & set(rec["bp_rows_after_unwind"]), rec
    assert rec["child"]["token"] not in rec["later_tokens"], rec
    e = rec["end_child_token"]
    assert e["outcome"] == "raised" and e["message"] == "BP timer stack mismatch" and e["slot_after"] == 0, e
    assert rec["close_later"]["outcome"] == "ok", rec["close_later"]
    assert rec["bp_rows_final"][-3:] == ["eng8af3_later0", "eng8af3_later1", "eng8af3_later2"], rec["bp_rows_final"]
    assert rec["configure_off"]["outcome"] == "ok", rec["configure_off"]
    assert rec["after_upload_add"]["outcome"] == "ok" and rec["after_upload_add"]["slot_after"] == 0, rec


# ENG8A-F4 GL1 (REV4-F02, REV4-F03). Prior art: PyTorch's nan_to_num derivative (derivatives.yaml); CPython's
# type.__name__ getset descriptor; LD_PRELOAD interposition (this file's stand-in).
CHILD_F4 = r'''
import ctypes, json, os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
L = ctypes.CDLL(None)
for n in ("eng8_calls", "eng8_launch"):
    getattr(L, n).restype = ctypes.c_ulong
L.cudaPeekAtLastError.restype = ctypes.c_int
row = sys.argv[2]
rec = {"row": row, "module": os.path.realpath(tc._C.__file__)}

def step(name, fn):
    L.eng8_reset()
    try:
        fn(); rec[name] = {"outcome": "ok"}
    except Exception as e:
        rec[name] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)[:400],
                     "cause": None if e.__cause__ is None else type(e.__cause__).__name__}
    rec[name]["slot_after"] = L.cudaPeekAtLastError()
    rec[name]["counts"] = {"calls": L.eng8_calls(), "launch_dev0": L.eng8_launch(0)}

if row.startswith("gl1_rank_"):
    device, rank, numel = row[len("gl1_rank_"):].split(":")
    shape = [int(numel)] + [1] * (int(rank) - 1)
    x = tc.tensor(np.full(shape, 2.0, np.float32), device=device, requires_grad=True)
    y = x.nan_to_num()
    rec["x_shape"], rec["y_shape"] = list(x.shape), list(y.shape)
    step("backward", lambda: y.backward())
    g = x.grad
    rec["grad_shape"] = None if g is None else list(g.shape)
    rec["grad_dtype"] = None if g is None else str(g.numpy().dtype)
elif row.startswith("gl1_meta_"):
    arg, case = row[len("gl1_meta_"):].split(":")
    class Meta(type):
        @property
        def __name__(cls):
            raise RuntimeError("eng8af4 name lookup")
    class Weird(str):
        def __format__(self, spec):
            raise RuntimeError("eng8af4 name format")
        def __str__(self):
            raise RuntimeError("eng8af4 name str")
    if case == "index":
        class BadName(np.int64, metaclass=Meta):
            __index__ = None
        bad = BadName(4)
    elif case == "gate":
        class BadGate(metaclass=Meta):
            pass
        bad = BadGate()
    else:
        class Plain(np.int64):
            __index__ = None
        type.__dict__["__name__"].__set__(Plain, Weird("Renamed"))
        bad = Plain(4)
    w = tc._C.tensor(np.ones((1, 1, 8, 6), np.float32), "cuda", False)
    v = tc._C.tensor(np.ones((1, 1, 6, 4), np.float32), "cuda", False)
    kw = dict(chunk_rows=4, first_query=0, window=0)
    kw[arg] = bad
    step("call", lambda: tc.causal_pv(w, v, **kw))
print("ENG8AF4ROW " + json.dumps(rec), flush=True)
'''


def run_row_f4(stand_in, row):
    env = dict(os.environ, LD_PRELOAD=stand_in, TC_APA_SP="1", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD_F4, PKG_PARENT, row], env=env, capture_output=True,
                       text=True, timeout=300)
    lines = [l for l in p.stdout.splitlines() if l.startswith("ENG8AF4ROW ")]
    rec = json.loads(lines[-1][11:]) if lines else {"row": row, "child_error": p.returncode,
                                                    "stderr_tail": p.stderr[-2000:]}
    rec["child_exit"] = p.returncode
    rec["markers"] = sorted({l.strip() for l in p.stderr.splitlines() if "ENG8_MUTANT_LINE" in l})
    out = os.environ.get("ENG8A_ROW_RECORD_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, row.replace(":", "__") + ".json"), "w") as f:
            json.dump(rec, f, indent=1)
    assert "child_error" not in rec, rec
    return rec


@pytest.mark.parametrize("case", ["cpu:9:0", "cuda:9:0", "cuda:9:1", "cuda:10:1", "cuda:8:1"])
def test_gl1_nan_to_num_rank_served(stand_in, case):
    rec = run_row_f4(stand_in, "gl1_rank_" + case)
    assert rec["child_exit"] == 0, rec
    b = rec["backward"]
    assert b["outcome"] == "ok" and b["slot_after"] == 0, b
    assert rec["y_shape"] == rec["x_shape"] and rec["grad_shape"] == rec["x_shape"], rec
    assert rec["grad_dtype"] == "float32", rec


GL1_META = {"index": ("BadName", "TypeError"), "gate": ("BadGate", None), "strsub": ("Renamed", "TypeError")}


@pytest.mark.parametrize("case", sorted(GL1_META))
@pytest.mark.parametrize("arg", GG1_ARGS)
def test_gl1_type_name_refusal(stand_in, arg, case):
    rec = run_row_f4(stand_in, f"gl1_meta_{arg}:{case}")
    c = rec["call"]
    name, cause = GL1_META[case]
    assert c["outcome"] == "raised" and c["exc_type"] == "TypeError", c
    assert c["message"] == f"causal_pv: {arg} must be an int (got {name})", c
    assert c["cause"] == cause, c
    assert c["counts"]["calls"] == 0 and c["slot_after"] == 0, c


# ENG8A-F5 GM1 (REV5-F01). Prior art: PyTorch's GradMode (thread-local there; one global mode here); LD_PRELOAD
# interposition (this file's stand-in).
CHILD_F5 = r'''
import ctypes, json, os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
L = ctypes.CDLL(None)
for n in ("eng8_launch", "eng8_alloc"):
    getattr(L, n).restype = ctypes.c_ulong
L.cudaPeekAtLastError.restype = ctypes.c_int
hook, start, req = sys.argv[2].split(":")
rec = {"row": sys.argv[2], "module": os.path.realpath(tc._C.__file__)}
x = tc.tensor(np.array([1.0, np.nan, np.inf, -np.inf, 2.0], np.float32), device="cuda", requires_grad=req == "1")
tc._C.set_grad_enabled(start == "1")
if hook != "none":
    os.environ["ENG8AF5_HOOK"] = hook
L.eng8_reset()
try:
    y = x.nan_to_num()
finally:
    os.environ.pop("ENG8AF5_HOOK", None)
    mode_after = tc.is_grad_enabled()
    tc._C.set_grad_enabled(True)
rec["forward"] = {"launches": L.eng8_launch(0), "allocs": L.eng8_alloc(0), "mode_after": mode_after,
                  "y_requires_grad": y.requires_grad, "slot_after": L.cudaPeekAtLastError()}
print("ENG8AF5FWD " + json.dumps(rec), flush=True)
if y.requires_grad:
    L.eng8_reset()
    try:
        y.backward(); rec["backward"] = {"outcome": "ok"}
    except Exception as e:
        rec["backward"] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)[:400]}
    rec["backward"].update(slot_after=L.cudaPeekAtLastError(), launches=L.eng8_launch(0))
    g = x.grad
    rec["grad_shape"] = None if g is None else list(g.shape)
print("ENG8AF5ROW " + json.dumps(rec), flush=True)
'''


def run_row_f5(stand_in, row):
    env = dict(os.environ, LD_PRELOAD=stand_in, PYTHONDONTWRITEBYTECODE="1")
    env.pop("ENG8AF5_HOOK", None)
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD_F5, PKG_PARENT, row], env=env, capture_output=True,
                       text=True, timeout=300)
    full = [l for l in p.stdout.splitlines() if l.startswith("ENG8AF5ROW ")]
    fwd = [l for l in p.stdout.splitlines() if l.startswith("ENG8AF5FWD ")]
    if full:
        rec = json.loads(full[-1][11:])
    elif fwd:
        rec = json.loads(fwd[-1][11:])
        rec["backward"] = {"outcome": "child ended", "child_exit": p.returncode}
    else:
        rec = {"row": row, "child_error": p.returncode, "stderr_tail": p.stderr[-2000:]}
    rec["child_exit"] = p.returncode
    rec["hook_lines"] = [l.strip() for l in p.stderr.splitlines() if l.startswith("ENG8AF5_HOOK")]
    rec["markers"] = sorted({l.strip() for l in p.stderr.splitlines() if "ENG8_MUTANT_LINE" in l})
    rec["stderr_tail"] = p.stderr[-600:]
    out = os.environ.get("ENG8A_ROW_RECORD_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "gm1_" + row.replace(":", "__") + ".json"), "w") as f:
            json.dump(rec, f, indent=1)
    assert "child_error" not in rec, rec
    return rec


def gm1_mask_taken(fwd):
    counts = (fwd["launches"], fwd["allocs"])
    assert counts in ((1, 1), (2, 2)), fwd
    return counts == (2, 2)


def gm1_backward_ran(rec):
    assert rec["child_exit"] == 0, rec
    b = rec["backward"]
    assert b["outcome"] == "ok" and b["slot_after"] == 0 and b["launches"] >= 1, rec
    assert rec["grad_shape"] == [5], rec


GM1_REGISTERED = {"A1": True, "A0": False, "B1": False, "B0": True}


@pytest.mark.parametrize("hook", sorted(GM1_REGISTERED))
def test_gm1_hooked_toggle(stand_in, hook):
    start = hook[1] != "1"
    rec = run_row_f5(stand_in, f"{hook}:{int(start)}:1")
    f = rec["forward"]
    if f["mode_after"] == start:
        pytest.skip("no ENG8A-F5 hook in this build (grad mode unchanged by the call)")
    assert f["mode_after"] == (not start) and f["slot_after"] == 0, f
    assert f["y_requires_grad"] == GM1_REGISTERED[hook], f
    assert gm1_mask_taken(f) == f["y_requires_grad"], rec
    if f["y_requires_grad"]:
        gm1_backward_ran(rec)
    else:
        assert rec["child_exit"] == 0 and "backward" not in rec, rec


@pytest.mark.parametrize("req", ["grad", "nograd"])
@pytest.mark.parametrize("mode", ["on", "off"])
def test_gm1_one_decision(stand_in, mode, req):
    rec = run_row_f5(stand_in, f"none:{int(mode == 'on')}:{int(req == 'grad')}")
    f = rec["forward"]
    want = mode == "on" and req == "grad"
    assert f["mode_after"] == (mode == "on") and f["slot_after"] == 0, f
    assert f["y_requires_grad"] == want, f
    assert gm1_mask_taken(f) == want, rec
    if want:
        gm1_backward_ran(rec)
    else:
        assert rec["child_exit"] == 0 and "backward" not in rec, rec
