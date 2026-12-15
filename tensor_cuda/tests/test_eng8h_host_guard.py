"""ENG8-H CPU rows: a CUDA call that would receive the storage of a non-empty host tensor is refused first, naming the
primitive and the operand, with no launch, copy or cuBLAS call; empty operands are not checked; in-place entries leave
their CUDA operands' bytes and revisions unchanged; a refusal leaves the next launch working.

Each row runs in its own child interpreter on the tensor_cuda package this pytest process imported, with the GPU hidden
and the host-memory runtime stand-in tests/support/eng8h_fakert.c preloaded (CUDA-labelled tensors are host memory;
launches and cuBLAS calls are counted, not executed). ENG8H_ROW_RECORD_DIR, when set, receives each row as <row>.json.
The source rows apply scripts/eng8h_gh0_lint.py's statement rule to this package's sources when both are present.

Prior art: LD_PRELOAD interposition (ENG3/ENG5 counters, ENG8 S0/ENG8-A stand-in, this repo); library-level fault
injection (LFI, Marinescu and Candea, 2009; unverified -- lead to check).
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

import tensor_cuda as tc

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "support", "eng8h_fakert.c")
PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(tc.__file__)))
HIDDEN = os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "99")
CUDA_INCLUDE = next((d for d in ("/usr/local/cuda-12.6/include", "/usr/local/cuda/include")
                     if os.path.exists(os.path.join(d, "cuda_runtime_api.h"))), None)
REFUSAL = "{}: {} must be a CUDA tensor (got host storage)"

CHILD = r'''
import ctypes, hashlib, json, os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
L = ctypes.CDLL(None)
for n in ("eng8_launch", "eng8_calls", "eng8h_blas_calls", "eng8_alloc"):
    getattr(L, n).restype = ctypes.c_ulong
row = sys.argv[2]
rec = {"row": row, "module": os.path.realpath(tc._C.__file__)}
RNG = np.random.default_rng(20261214)
def H(shape, dtype="float32"):
    a = RNG.standard_normal(shape).astype(np.float32)
    t = tc._C.tensor(a, "cpu", False)
    return t if dtype == "float32" else t.astype(dtype)
def C(shape, dtype="float32"):
    return tc._C._core_to(H(shape, dtype), "cuda")
def I(values, device):
    t = tc._C.tensor(np.asarray(values, np.int64), "cpu", False)
    return t if device == "cpu" else tc._C._core_to(t, "cuda")
def state(t):
    h = tc._C._core_to(t, "cpu") if t.device != "cpu" else t
    a = np.ascontiguousarray(h.astype("float32").numpy() if h.dtype == "bfloat16" else h.numpy())
    return {"sha256": hashlib.sha256(a.tobytes()).hexdigest(), "revision": int(t.revision),
            "nonzero": int(np.count_nonzero(a)), "distinct": int(np.unique(a).size)}
def work():
    return {"launch": L.eng8_launch(0) + L.eng8_launch(1), "blas": L.eng8h_blas_calls(), "calls": L.eng8_calls()}
def step(name, fn, watch=()):
    before = [state(t) for t in watch]
    w0 = work()
    try:
        fn()
        out = {"outcome": "ok"}
    except Exception as e:
        out = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)}
    w1 = work()
    out["launches"] = w1["launch"] - w0["launch"]
    out["blas_calls"] = w1["blas"] - w0["blas"]
    out["watch_before"] = before
    out["watch_after"] = [state(t) for t in watch]
    rec[name] = out
def after():
    a = C((4,))
    step("after_add", lambda: a + a)
if row == "control":
    after()
elif row == "relu_host":
    a = H((2, 3)); step("call", lambda: a.relu())
elif row == "matmul_host":
    a, b = H((2, 3)), H((3, 2)); step("call", lambda: tc._C.matmul(a, b))
elif row == "add_b_host":
    a, b = C((2, 3)), H((2, 3)); step("call", lambda: a + b); after()
elif row == "add_a_host":
    a, b = H((2, 3)), C((2, 3)); step("call", lambda: a + b); after()
elif row == "where_cond_host":
    c, x, y = H((2, 3)), C((2, 3)), C((2, 3)); step("call", lambda: tc._C.where(c, x, y)); after()
elif row == "gather_index_host":
    a, ix = C((2, 3)), I([[0], [1]], "cpu"); step("call", lambda: a.gather(1, ix)); after()
elif row == "embedding_idx_host":
    w, ix = C((4, 3)), I([0, 2], "cpu"); step("call", lambda: tc._C.embedding(w, ix)); after()
elif row == "adam_grad_host":
    p, g, m, v = C((2, 3)), H((2, 3)), C((2, 3)), C((2, 3))
    step("call", lambda: tc._C.adam_step(p, g, m, v, 1e-3, 0.9, 0.999, 1e-8, 1, 0.0, False), watch=(p, m, v))
elif row == "adam_param_host":
    p, g, m, v = H((2, 3)), C((2, 3)), C((2, 3)), C((2, 3))
    step("call", lambda: tc._C.adam_step(p, g, m, v, 1e-3, 0.9, 0.999, 1e-8, 1, 0.0, False), watch=(g, m, v))
elif row == "axpy_other_host":
    p, o = C((2, 3)), H((2, 3)); step("call", lambda: tc._C.axpy_(p, o, 0.5), watch=(p,)); after()
elif row == "axpy_param_host":
    p, o = H((2, 3)), C((2, 3)); step("call", lambda: tc._C.axpy_(p, o, 0.5), watch=(o,)); after()
elif row == "scale_param_host":
    p = H((2, 3)); step("call", lambda: tc._C.scale_(p, 2.0))
elif row == "int4_empty_zeros_sentinel":
    K, N = 128, 2
    x = C((1, K), "float16")
    pk = tc._C._core_to(tc._C.tensor(np.zeros((N, K // 2), np.uint8), "cpu", False), "cuda")
    s = C((N, 1), "float16"); z = H((0,), "float16")
    step("call", lambda: tc._C.int4_linear_fused(x, pk, s, z, 128))
elif row == "blend_sink_empty_rank":
    bulk, rank, sinks = H((1, 1, 1, 0)), H((1, 1, 1, 0)), C((1,))
    step("call", lambda: tc._C.apa_blend_softmax_sink(bulk, rank, sinks, 1.0, 0, 0, 0))
elif row == "empty_host_relu":
    a = H((0, 3)); step("call", lambda: a.relu())
print(json.dumps(rec))
'''


@pytest.fixture(scope="module")
def stand_in(tmp_path_factory):
    cc = shutil.which("gcc") or shutil.which("cc")
    if not HIDDEN or cc is None or CUDA_INCLUDE is None:
        pytest.skip("stand-in rows run only with the GPU hidden, a C compiler and the CUDA headers")
    so = tmp_path_factory.mktemp("eng8h_fakert") / "eng8h_fakert.so"
    subprocess.run([cc, "-O1", "-fPIC", "-shared", "-I" + CUDA_INCLUDE, "-o", str(so), SRC], check=True, timeout=120)
    return str(so)


def run_row(stand_in, row):
    env = dict(os.environ, LD_PRELOAD=stand_in, TC_APA_SP="1", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, PKG_PARENT, row], env=env, capture_output=True,
                       text=True, timeout=300)
    assert p.returncode == 0, (row, p.returncode, p.stderr[-2000:])
    rec = json.loads(p.stdout.strip().splitlines()[-1])
    out = os.environ.get("ENG8H_ROW_RECORD_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, row + ".json"), "w") as f:
            json.dump(rec, f, indent=1)
    return rec


def refused(step, primitive, operand):
    assert step["outcome"] == "raised" and step["exc_type"] == "RuntimeError", step
    assert step["message"] == REFUSAL.format(primitive, operand), step
    assert step["launches"] == 0 and step["blas_calls"] == 0, step


def test_control_row(stand_in):
    rec = run_row(stand_in, "control")
    assert rec["after_add"]["outcome"] == "ok" and rec["after_add"]["launches"] == 1, rec


@pytest.mark.parametrize("row,primitive,operand", [
    ("relu_host", "ew_unary", "a"),
    ("matmul_host", "matmul", "a"),
    ("add_b_host", "ew_binary", "b"),
    ("add_a_host", "ew_binary", "a"),
    ("where_cond_host", "where", "c"),
    ("gather_index_host", "gather", "index"),
    ("embedding_idx_host", "embedding_fwd", "idx"),
    ("scale_param_host", "scale_", "param"),
])
def test_refused_naming_the_operand(stand_in, row, primitive, operand):
    rec = run_row(stand_in, row)
    refused(rec["call"], primitive, operand)
    if "after_add" in rec:
        assert rec["after_add"]["outcome"] == "ok" and rec["after_add"]["launches"] == 1, rec


@pytest.mark.parametrize("row,primitive,operand", [
    ("adam_grad_host", "adam_step", "grad"),
    ("adam_param_host", "adam_step", "param"),
    ("axpy_other_host", "axpy_", "other"),
    ("axpy_param_host", "axpy_", "param"),
])
def test_in_place_operands_unchanged(stand_in, row, primitive, operand):
    rec = run_row(stand_in, row)
    call = rec["call"]
    refused(call, primitive, operand)
    for b in call["watch_before"]:
        assert b["nonzero"] > 0 and b["distinct"] > 1, call
    assert call["watch_after"] == call["watch_before"], call


def test_empty_zeros_sentinel_is_not_checked(stand_in):
    call = run_row(stand_in, "int4_empty_zeros_sentinel")["call"]
    assert call["outcome"] == "ok" and call["launches"] >= 1, call


def test_zero_trip_rank_row_launches(stand_in):
    call = run_row(stand_in, "blend_sink_empty_rank")["call"]
    assert call["outcome"] == "ok", call


def test_empty_host_operand_makes_no_call(stand_in):
    call = run_row(stand_in, "empty_host_relu")["call"]
    assert call["outcome"] == "ok" and call["launches"] == 0, call


def _lint():
    root = os.path.dirname(os.path.dirname(HERE))
    script = os.path.join(root, "scripts", "eng8h_gh0_lint.py")
    if not os.path.exists(script) or not os.path.isdir(os.path.join(root, "tensor_cuda", "src")):
        pytest.skip("scripts/eng8h_gh0_lint.py or the sources are not beside this package")
    sys.path.insert(0, os.path.dirname(script))
    import eng8h_gh0_lint as lint
    rows = []
    for d, _, names in os.walk(os.path.join(root, "tensor_cuda", "src")):
        for n in sorted(names):
            if n.endswith((".cu", ".cpp", ".cuh")):
                rows += lint.lint_file(root, os.path.relpath(os.path.join(d, n), root))
    return rows


def test_source_every_statement_guarded():
    rows = _lint()
    bad = [r for r in rows if r["status"].startswith("FAIL")]
    assert not bad, bad[:5]
    assert sum(1 for r in rows if r["kind"] == "launch") == 201, len(rows)


CHILD_F1 = r'''
import ctypes, hashlib, json, os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
L = ctypes.CDLL(None)
KINDS = ("eng8h_blas_calls", "eng8h_memset_calls", "eng8h_copy_calls", "eng8h_attr_calls")
for n in ("eng8_launch",) + KINDS:
    getattr(L, n).restype = ctypes.c_ulong
row = sys.argv[2]
rec = {"row": row}
RNG = np.random.default_rng(20261215)
def A(values, dtype="float32", device="cpu", rg=False):
    t = tc._C.tensor(np.asarray(values, dtype=np.float32 if dtype in ("float32", "float16") else dtype), "cpu",
                     rg and device == "cpu")
    t = t.astype(dtype) if dtype == "float16" else t
    return tc._C._core_to(t, "cuda") if device == "cuda" else t
def H(shape, dtype="float32"):
    return A(RNG.standard_normal(shape), dtype)
def C(shape, dtype="float32"):
    return tc._C._core_to(H(shape, dtype), "cuda")
def U8(shape, device="cuda"):
    t = tc._C.tensor(RNG.integers(0, 255, size=shape).astype(np.uint8), "cpu", False)
    return tc._C._core_to(t, "cuda") if device == "cuda" else t
def state(t):
    if t is None:
        return None
    h = tc._C._core_to(t, "cpu") if t.device != "cpu" else t
    a = np.ascontiguousarray(h.numpy())
    return {"device": t.device, "shape": list(t.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
            "revision": int(t.revision), "nonzero": int(np.count_nonzero(a)), "distinct": int(np.unique(a).size)}
def work():
    return {"launches": L.eng8_launch(0) + L.eng8_launch(1), **{k[6:]: getattr(L, k)() for k in KINDS}}
def step(name, fn, watch=()):
    before, w0 = [state(t) for t in watch], work()
    try:
        fn()
        out = {"outcome": "ok"}
    except Exception as e:
        out = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)}
    w1 = work()
    out.update({k: w1[k] - w0[k] for k in w1})
    out["watch_before"], out["watch_after"] = before, [state(t) for t in watch]
    rec[name] = out
if row == "profile_rewind":
    K0, K1 = A([[[[1, 0], [3, 0]]]], device="cuda"), A([[[[2, 0], [3, 0]]]], device="cuda")
    ws = tc._C.apa_int4_workspace(K0, 0)
    ws.reset()
    q, qc, v = A([[[[1, 0]]]]), A([[[[1, 0]]]], device="cuda"), A([[[[1], [0]]]], device="cuda")
    rec["rows_before"] = int(ws.valid_rows)
    step("call", lambda: tc._C._apa_int4_profile_stages(q, K1, v, 1.0, 0.0, False, 0, 1, 1, ws))
    rec["rows_after"] = int(ws.valid_rows)
    step("next", lambda: tc._C.apa_selective_attention_int4_workspace(qc, K1, v, ws, 1.0, 0.0, False))
    ws2 = tc._C.apa_int4_workspace(K0, 0)
    ws2.reset()
    rec["fresh_rows_at_entry"] = int(ws2.valid_rows)
    step("fresh", lambda: tc._C.apa_selective_attention_int4_workspace(qc, K1, v, ws2, 1.0, 0.0, False))
elif row == "axpy_int64_host":
    p, o = A([1], "int64"), A([1], "int64"); step("call", lambda: tc._C.axpy_(p, o, 1.0))
elif row == "accum_rank9_second":
    x = A(np.ones((1,) * 9), rg=True)
    step("first", lambda: x.backward()); step("call", lambda: x.backward(), watch=(x.grad,))
elif row == "embedding_weight_host_idx_cuda":
    w, ix = H((2, 1)), A([0], "int64", "cuda"); step("call", lambda: tc._C.embedding(w, ix))
elif row == "embedding_bad_host_index":
    w, ix = C((2, 1)), A([5], "int64"); step("call", lambda: tc._C.embedding(w, ix))
elif row == "mxfp4_gemv_large_x_host":
    x, bl, sc = H((1, 16384)), U8((1, 512, 16)), U8((1, 512)); step("call", lambda: tc._C.mxfp4_linear(x, bl, sc))
elif row == "int4_gemv_large_x_host":
    x, pk, sc, z = H((1, 16384)), U8((2, 8192)), C((2, 128), "float16"), C((2, 128), "float16")
    step("call", lambda: tc._C.int4_linear_fused(x, pk, sc, z, 128))
elif row == "intn_gemv_large_x_host":
    x, pk, sc, z = H((1, 16384)), U8((2, 4096)), C((2, 128), "float16"), C((2, 128), "float16")
    step("call", lambda: tc._C.intn_linear_fused(x, pk, sc, z, 2, 16384))
elif row == "splitk_sinks_host":
    q, k, kq, v, s = C((1, 1, 1, 64)), C((1, 1, 4096, 64)), C((1, 1, 4096, 64)), C((1, 1, 4096, 64)), H((1,))
    step("call", lambda: tc._C.apa_selective_attention_sink(q, k, kq, v, s, 0.125, 1.0))
elif row == "masked_fill_mask_host":
    a, m = C((2, 3)), A([[1, 0, 1], [0, 1, 0]]); step("call", lambda: a.masked_fill(m, 0.0))
elif row == "masked_fill_int64_a_mask_host":
    a, m = A([[1, 2, 3]], "int64", "cuda"), A([[1, 0, 1]]); step("call", lambda: a.masked_fill(m, 0.0))
elif row == "cross_entropy_onehot_host":
    lg, oh = C((2, 3)), H((2, 3)); step("call", lambda: tc._C.cross_entropy(lg, oh))
elif row == "apa_bwd_dO_host":
    q, k, kq, v = (C((1, 1, n, 64), "float16") for n in (1, 2, 2, 2))
    dO, lse, thr = H((1, 1, 1, 64), "float16"), C((1, 1, 1)), C((1, 1, 1))
    step("call", lambda: tc._C.apa_selective_bwd(q, k, kq, v, dO, lse, thr, 0.125))
elif row == "backward_empty_leaf":
    a, b = A(np.zeros((0,)), rg=True), A([1.0], rg=True)
    step("call", lambda: (a + b).backward())
    rec["grads"] = [state(a.grad), state(b.grad)]
elif row == "backward_attach_vjp":
    x1, x2 = A([0.25], rg=True), A([0.5], rg=True)
    x2.backward()
    g2 = state(x2.grad)
    node = tc._C.attach_vjp(A([1.5]), [x1, x2], lambda *args: (args[0], args[0]), name="eng8hf1_pair")
    step("call", lambda: node.backward())
    rec["grads"] = [state(x1.grad), state(x2.grad)]
    rec["x2_grad_before"] = g2
elif row == "backward_host_leaf_served":
    y = A([0.5, -1.0, 2.0], rg=True); step("call", lambda: y.backward()); rec["grads"] = [state(y.grad)]
elif row == "scale_host_param_bytes":
    p = H((2, 3)); step("call", lambda: tc._C.scale_(p, 2.0), watch=(p,))
elif row == "matmul_a_cuda_b_host":
    a, b = C((2, 3)), H((3, 2)); step("call", lambda: tc._C.matmul(a, b))
elif row == "matmul_a_host_b_cuda":
    a, b = H((2, 3)), C((3, 2)); step("call", lambda: tc._C.matmul(a, b))
print(json.dumps(rec))
'''


def run_row_f1(stand_in, row, env=None):
    env = dict(os.environ, LD_PRELOAD=stand_in, TC_APA_SP="1", PYTHONDONTWRITEBYTECODE="1", **(env or {}))
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD_F1, PKG_PARENT, row], env=env, capture_output=True,
                       text=True, timeout=300)
    assert p.returncode == 0, (row, p.returncode, p.stderr[-2000:])
    rec = json.loads(p.stdout.strip().splitlines()[-1])
    out = os.environ.get("ENG8H_ROW_RECORD_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "f1_" + row + ".json"), "w") as f:
            json.dump(rec, f, indent=1)
    return rec


def refused_no_work(step, primitive, operand):
    assert step["outcome"] == "raised" and step["exc_type"] == "RuntimeError", step
    assert step["message"] == REFUSAL.format(primitive, operand), step
    assert all(step[k] == 0 for k in ("launches", "blas_calls", "memset_calls", "copy_calls", "attr_calls")), step


@pytest.mark.parametrize("row,primitive,operand,env", [
    ("embedding_weight_host_idx_cuda", "embedding_fwd", "weight", None),
    ("mxfp4_gemv_large_x_host", "mxfp4_linear", "x", None),
    ("int4_gemv_large_x_host", "int4_gemv", "x", None),
    ("intn_gemv_large_x_host", "intn_gemv", "x", None),
    ("splitk_sinks_host", "apa_selective_splitk_merge", "sinks", {"TC_APA_SELECTIVE_PATH": "2"}),
    ("masked_fill_mask_host", "where", "c", None),
    ("cross_entropy_onehot_host", "ew_binary", "a", None),
    ("apa_bwd_dO_host", "apa_selective_bwd", "dO", None),
])
def test_f1_refusal_before_any_cuda_call(stand_in, row, primitive, operand, env):
    refused_no_work(run_row_f1(stand_in, row, env)["call"], primitive, operand)


@pytest.mark.parametrize("row,message", [
    ("axpy_int64_host", "op supports float32/float16/bfloat16 only"),
    ("embedding_bad_host_index", "embedding: index out of range at position 0 (flat): value 5; weight has 2 rows, "
                                 "so indices must be in [0, 2)"),
    ("masked_fill_int64_a_mask_host", "op supports float32/float16/bfloat16 only"),
])
def test_f1_build_b_validation_first(stand_in, row, message):
    call = run_row_f1(stand_in, row)["call"]
    assert call["outcome"] == "raised" and call["message"] == message, call


def test_f1_accumulation_rank_error_first(stand_in):
    rec = run_row_f1(stand_in, "accum_rank9_second")
    assert rec["first"]["outcome"] == "ok", rec
    call = rec["call"]
    assert call["outcome"] == "raised" and call["message"].startswith("ew_binary: rank 9 exceeds TC_MAX_DIMS=8"), call
    assert call["watch_after"] == call["watch_before"], call


def test_f1_refused_profile_keeps_the_workspace(stand_in):
    rec = run_row_f1(stand_in, "profile_rewind")
    assert rec["call"]["outcome"] == "raised", rec  # ENG8H-F3 R-HH7
    assert rec["rows_after"] == rec["rows_before"] == rec["fresh_rows_at_entry"] == 0, rec
    nxt, fresh = rec["next"], rec["fresh"]
    assert nxt["outcome"] == fresh["outcome"] == "ok", rec
    assert {k: nxt[k] for k in ("launches", "memset_calls", "copy_calls")} == \
        {k: fresh[k] for k in ("launches", "memset_calls", "copy_calls")}, rec


@pytest.mark.parametrize("row", ["backward_empty_leaf", "backward_attach_vjp"])
def test_f1_refused_backward_leaves_every_leaf_grad(stand_in, row):
    rec = run_row_f1(stand_in, row)
    assert rec["call"]["outcome"] == "raised", rec
    assert " must be a CUDA tensor (got host storage)" in rec["call"]["message"], rec
    if row == "backward_empty_leaf":
        assert rec["grads"] == [None, None], rec
    else:
        assert rec["grads"] == [None, rec["x2_grad_before"]], rec


def test_f1_host_leaf_backward_is_served(stand_in):
    rec = run_row_f1(stand_in, "backward_host_leaf_served")
    assert rec["call"]["outcome"] == "ok" and rec["grads"][0]["nonzero"] == 3, rec


def test_f1_scale_host_param_unchanged(stand_in):
    call = run_row_f1(stand_in, "scale_host_param_bytes")["call"]
    refused_no_work(call, "scale_", "param")
    assert call["watch_before"][0]["nonzero"] > 0 and call["watch_before"][0]["distinct"] > 1, call
    assert call["watch_after"] == call["watch_before"], call


@pytest.mark.parametrize("row,named", [("matmul_a_cuda_b_host", "B [3, 2] on cpu"), ("matmul_a_host_b_cuda", "A [2, 3] on cpu")])
def test_f1_mixed_matmul_refused_before_cublas(stand_in, row, named):
    call = run_row_f1(stand_in, row)["call"]
    assert call["outcome"] == "raised" and call["message"].startswith("matmul refused: operands are on different devices"), call
    assert named in call["message"], call
    assert all(call[k] == 0 for k in ("launches", "blas_calls", "memset_calls", "copy_calls", "attr_calls")), call


CHILD_F2 = r'''
import ctypes, hashlib, json, os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
L = ctypes.CDLL(None)
KINDS = ("eng8h_blas_calls", "eng8h_memset_calls", "eng8h_copy_calls", "eng8h_attr_calls")
for n in ("eng8_launch",) + KINDS:
    getattr(L, n).restype = ctypes.c_ulong
row = sys.argv[2]
rec = {"row": row}
def A(values, device="cpu", rg=False):
    t = tc._C.tensor(np.asarray(values, dtype=np.float32), "cpu", rg and device == "cpu")
    t = tc._C._core_to(t, "cuda") if device == "cuda" else t
    if rg and device == "cuda":
        t.requires_grad = True
    return t
def E(shape):
    return A(np.zeros((0,)), "cuda").reshape(list(shape))
def state(t):
    if t is None:
        return None
    h = tc._C._core_to(t, "cpu") if t.device != "cpu" else t
    a = np.ascontiguousarray(h.numpy())
    return {"device": t.device, "shape": list(t.shape), "data_ptr": int(t.data_ptr()),
            "sha256": hashlib.sha256(a.tobytes()).hexdigest(), "revision": int(t.revision)}
def work():
    return {"launches": L.eng8_launch(0) + L.eng8_launch(1), **{k[6:]: getattr(L, k)() for k in KINDS}}
def step(name, fn, leaves=None):
    if leaves is not None:
        rec[name + "_grads_before"] = {k: state(t.grad) for k, t in leaves.items()}
    w0 = work()
    try:
        r = fn()
        out = {"outcome": "ok", "result": r if isinstance(r, list) else None}
    except Exception as e:
        out = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)}
    w1 = work()
    out.update({k: w1[k] - w0[k] for k in w1})
    rec[name] = out
    if leaves is not None:
        rec[name + "_grads_after"] = {k: state(t.grad) for k, t in leaves.items()}
if row in ("profile_empty_host_q", "profile_shape_error"):
    K0, K1 = A([[[[1, 0], [3, 0]]]], "cuda"), A([[[[2, 0], [3, 0]]]], "cuda")
    ws = tc._C.apa_int4_workspace(K0, 0)
    ws.reset()
    v, qc = A([[[[1], [0]]]], "cuda"), A([[[[1, 0]]]], "cuda")
    q = A(np.zeros((1, 1, 0, 2))) if row == "profile_empty_host_q" else A([[[[1, 0, 0]]]], "cuda")
    rec["rows_before"] = int(ws.valid_rows)
    step("call", lambda: tc._C._apa_int4_profile_stages(q, K1, v, 1.0, 0.0, False, 0, 1, 1, ws))
    rec["rows_after"] = int(ws.valid_rows)
    step("next", lambda: tc._C.apa_selective_attention_int4_workspace(qc, K1, v, ws, 1.0, 0.0, False))
    ws2 = tc._C.apa_int4_workspace(K0, 0)
    ws2.reset()
    step("fresh", lambda: tc._C.apa_selective_attention_int4_workspace(qc, K1, v, ws2, 1.0, 0.0, False))
elif row == "profile_all_host_zero_rows":
    ws = tc._C.apa_int4_workspace(A([[[[1, 0]]]], "cuda"), 2)
    q, k, v = A(np.zeros((1, 1, 0, 2))), A([[[[2, 0], [3, 0]]]]), A([[[[1], [0]]]])
    rec["rows_before"] = int(ws.valid_rows)
    step("call", lambda: list(tc._C._apa_int4_profile_stages(q, k, v, 1.0, 0.0, False, 0, 1, 1, ws)))
    rec["rows_after"] = int(ws.valid_rows)
elif row == "bwd_fills_only":
    q, dO, lse, thr = A(np.ones((1, 1, 0, 1)), "cuda"), A(np.ones((1, 1, 0, 1)), "cuda"), E((1, 1, 0)), E((1, 1, 0))
    k, kq, v = A([[[[0.5]]]]), A([[[[0.5]]]], "cuda"), A([[[[0.5]]]], "cuda")
    step("call", lambda: tc._C.apa_selective_bwd(q, k, kq, v, dO, lse, thr, 1.0))
elif row == "bwd_dk_overflow":
    q, k, kq = E((33554432, 1, 0, 256)), E((0, 1, 1073741824, 256)), E((0, 1, 1073741824, 256))
    v, dO, lse, thr = E((33554432, 1, 1073741824, 0)), E((33554432, 1, 0, 0)), E((33554432, 1, 0)), E((33554432, 1, 0))
    step("call", lambda: tc._C.apa_selective_bwd(q, k, kq, v, dO, lse, thr, 1.0))
elif row == "bwd_dk_overflow_host_lse":
    q, k, kq = A([[[[0.5]]]], "cuda"), E((0, 2147483647, 2147483647, 1)), E((0, 2147483647, 2147483647, 1))
    v, dO, lse, thr = E((1, 2147483647, 2147483647, 0)), E((1, 1, 1, 0)), A([[[0.5]]]), A([[[0.5]]], "cuda")
    step("call", lambda: tc._C.apa_selective_bwd(q, k, kq, v, dO, lse, thr, 1.0))
elif row == "xent_reduce_overflow":
    lg, oh = E((2305843009213693952, 0)), A([[1.0]])
    step("call", lambda: tc._C.cross_entropy(lg, oh))
elif row in ("accum_empty_cuda_contribution", "accum_host_broadcast"):
    b = A([1.0], rg=True)
    b.backward()
    a = A(np.zeros((0,)), "cuda" if row == "accum_empty_cuda_contribution" else "cpu", rg=True)
    step("call", lambda: (a + b).backward(), {"a": a, "b": b})
elif row in ("frozen_after_construction", "initially_frozen"):
    a, b = A(np.zeros((0,)), rg=row == "frozen_after_construction"), A([1.0], rg=True)
    y = a + b
    a.requires_grad = False
    step("call", lambda: y.backward(), {"a": a, "b": b})
elif row == "attach_frozen_after":
    x1, x2 = A([0.25], rg=True), A([0.5], rg=True)
    x2.backward()
    node = tc._C.attach_vjp(A([1.5]), [x1, x2], lambda dy, m: (dy, dy), name="eng8hf2_pair")
    x1.requires_grad = False
    step("call", lambda: node.backward(), {"x1": x1, "x2": x2})
elif row == "python_vjp_refusal":
    a, b = A([0.25], rg=True), A([0.5], rg=True)
    inner = tc._C.attach_vjp(A([2.0]), [b], lambda dy, m: (dy + dy,), name="eng8hf2_inner")
    root = tc._C.attach_vjp(A([3.0]), [a, inner], lambda dy, m: (dy, dy), name="eng8hf2_root")
    step("call", lambda: root.backward(), {"a": a, "b": b})
elif row in ("existing_grad_raise", "existing_grad_success"):
    a = A([0.25, 0.5], "cuda", rg=True)
    a.backward()
    h = a.grad
    rec["held_before"] = state(h)
    if row == "existing_grad_raise":
        def boom(dy, m):
            raise ValueError("eng8hf2 inner callback failure")
        b = A([0.75], "cuda", rg=True)
        inner = tc._C.attach_vjp(A([2.0], "cuda"), [b], boom, name="eng8hf2_boom")
        root = tc._C.attach_vjp(A([3.0, 4.0], "cuda"), [a, inner], lambda dy, m: (dy, dy[0:1]), name="eng8hf2_root2")
        step("call", lambda: root.backward(), {"a": a, "b": b})
    else:
        root = tc._C.attach_vjp(A([3.0, 4.0], "cuda"), [a], lambda dy, m: (dy,), name="eng8hf2_ok")
        step("call", lambda: root.backward(), {"a": a})
    rec["held_after"] = state(h)
print(json.dumps(rec))
'''
ACCUM_E = "accumulate_grad: grad must be a CUDA tensor (got host storage)"
OVERFLOW = "NDArray: byte size overflows int64 for shape {} and dtype float32 (nonzero extents count next to zero)"


def run_row_f2(stand_in, row):
    env = dict(os.environ, LD_PRELOAD=stand_in, TC_APA_SP="1", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD_F2, PKG_PARENT, row], env=env, capture_output=True,
                       text=True, timeout=300)
    assert p.returncode == 0, (row, p.returncode, p.stderr[-2000:])
    rec = json.loads(p.stdout.strip().splitlines()[-1])
    out = os.environ.get("ENG8H_ROW_RECORD_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "f2_" + row + ".json"), "w") as f:
            json.dump(rec, f, indent=1)
    return rec


def no_work(step):
    return all(step[k] == 0 for k in ("launches", "blas_calls", "memset_calls", "copy_calls", "attr_calls"))


@pytest.mark.parametrize("row", ["profile_empty_host_q", "profile_shape_error"])
def test_f2_failed_profile_restores_valid_rows(stand_in, row):
    rec = run_row_f2(stand_in, row)
    assert rec["call"]["outcome"] == "raised" and no_work(rec["call"]), rec
    assert rec["rows_after"] == rec["rows_before"] == 0, rec
    nxt, fresh = rec["next"], rec["fresh"]
    assert nxt["outcome"] == fresh["outcome"] == "ok", rec
    assert {k: nxt[k] for k in ("launches", "memset_calls", "copy_calls")} == \
        {k: fresh[k] for k in ("launches", "memset_calls", "copy_calls")}, rec


def test_f2_all_host_zero_row_profile_is_served(stand_in):
    rec = run_row_f2(stand_in, "profile_all_host_zero_rows")
    assert rec["call"]["outcome"] == "ok" and rec["call"]["result"] == [0.0, 0.0, 0.0, 0.0], rec
    assert rec["rows_before"] == rec["rows_after"] == 1 and no_work(rec["call"]), rec


def test_f2_fills_only_backward_is_served(stand_in):
    call = run_row_f2(stand_in, "bwd_fills_only")["call"]
    assert call["outcome"] == "ok" and call["memset_calls"] == 2 and call["launches"] == 0, call


@pytest.mark.parametrize("row,shape", [
    ("bwd_dk_overflow", "[33554432, 1, 1073741824, 256]"),
    ("bwd_dk_overflow_host_lse", "[1, 2147483647, 2147483647, 1]"),
    ("xent_reduce_overflow", "[2305843009213693952, 1]"),
])
def test_f2_build_b_constructor_error_first(stand_in, row, shape):
    call = run_row_f2(stand_in, row)["call"]
    assert call["outcome"] == "raised" and call["message"] == OVERFLOW.format(shape) and no_work(call), call


@pytest.mark.parametrize("row", ["accum_empty_cuda_contribution", "accum_host_broadcast"])
def test_f2_accumulation_refusal_is_build_e_message_before_any_call(stand_in, row):
    rec = run_row_f2(stand_in, row)
    call = rec["call"]
    assert call["outcome"] == "raised" and call["message"] == ACCUM_E and no_work(call), rec
    assert rec["call_grads_after"] == rec["call_grads_before"], rec


@pytest.mark.parametrize("row", ["frozen_after_construction", "initially_frozen", "attach_frozen_after",
                                 "python_vjp_refusal", "existing_grad_raise"])
def test_f2_failed_backward_restores_every_leaf_grad(stand_in, row):
    rec = run_row_f2(stand_in, row)
    assert rec["call"]["outcome"] == "raised", rec
    assert rec["call_grads_after"] == rec["call_grads_before"], rec
    if row == "existing_grad_raise":
        assert rec["held_after"] == rec["held_before"], rec


def test_f2_successful_accumulation_is_out_of_place(stand_in):
    rec = run_row_f2(stand_in, "existing_grad_success")
    assert rec["call"]["outcome"] == "ok", rec
    assert rec["call_grads_after"]["a"]["data_ptr"] != rec["held_before"]["data_ptr"], rec
    assert rec["held_after"] == rec["held_before"], rec


CHILD_F3 = r'''
import ctypes, hashlib, json, os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
L = ctypes.CDLL(None)
KINDS = ("eng8h_blas_calls", "eng8h_memset_calls", "eng8h_copy_calls", "eng8h_attr_calls")
for n in ("eng8_launch",) + KINDS:
    getattr(L, n).restype = ctypes.c_ulong
row = sys.argv[2]
rec = {"row": row}
def A(values, device="cpu", rg=False):
    t = tc._C.tensor(np.asarray(values, dtype=np.float32), "cpu", rg and device == "cpu")
    t = tc._C._core_to(t, "cuda") if device == "cuda" else t
    if rg and device == "cuda":
        t.requires_grad = True
    return t
def work():
    return {"launches": L.eng8_launch(0) + L.eng8_launch(1), **{k[6:]: getattr(L, k)() for k in KINDS}}
def step(name, fn):
    w0 = work()
    try:
        r = fn()
        out = {"outcome": "ok", "result": r if isinstance(r, list) else None}
    except Exception as e:
        out = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)}
    w1 = work()
    out.update({k: w1[k] - w0[k] for k in w1})
    rec[name] = out
def grads(**kw):
    return {k: (None if t.grad is None else int(t.grad.data_ptr())) for k, t in kw.items()}
def leaf():
    return A([1.0], rg=True)
def attach(a, b, second):
    return tc.attach_vjp(A([1.0]), [a, b], lambda dy, m: (dy, dy if second else None))
if row in ("profile_reset_zero_rows", "profile_uptodate"):
    K0, K1 = A([[[[1, 0], [3, 0]]]], "cuda"), A([[[[2, 0], [3, 0]]]], "cuda")
    ws = tc._C.apa_int4_workspace(K0, 0)
    if row == "profile_reset_zero_rows":
        ws.reset()
        q, k, v = A(np.zeros((1, 1, 0, 2))), A([[[[2, 0], [3, 0]]]]), A([[[[1], [0]]]])
        warmup, repeats = 0, 1
    else:
        K1 = K0
        q, k, v = A([[[[1, 0]]]], "cuda"), K0, A([[[[1], [0]]]], "cuda")
        warmup, repeats = 1, 2
    rec["rows_before"] = int(ws.valid_rows)
    step("call", lambda: list(tc._C._apa_int4_profile_stages(q, k, v, 1.0, 0.0, False, warmup, repeats, 1, ws)))
    rec["rows_after"] = int(ws.valid_rows)
    qc, vc = A([[[[1, 0]]]], "cuda"), A([[[[1], [0]]]], "cuda")
    step("next", lambda: tc._C.apa_selective_attention_int4_workspace(qc, K1, vc, ws, 1.0, 0.0, False))
    ws2 = tc._C.apa_int4_workspace(K0, 0)
    ws2.reset()
    step("fresh", lambda: tc._C.apa_selective_attention_int4_workspace(qc, K1, vc, ws2, 1.0, 0.0, False))
elif row in ("thaw_frozen_parent", "consumed_vjp_inactive_edge"):
    x = leaf()
    if row == "thaw_frozen_parent":
        p = x.reshape([1])
        y = attach(leaf(), p, True)
        p.requires_grad = False
        step("first", lambda: y.backward())
    else:
        p = tc.attach_vjp(A([1.0]), [x], lambda d, m: (d,), name="eng8hf3_old")
        step("first", lambda: p.backward())
        p.requires_grad = False
    a = leaf()
    z = attach(a, p, False)
    p.requires_grad = True
    rec["grads_before"] = grads(x=x, p=p, a=a)
    step("call", lambda: z.backward())
    rec["grads_after"] = grads(x=x, p=p, a=a)
elif row == "op_edge_frozen_at_forward":
    x = A([1.0], "cuda", rg=True)
    p = x.reshape([1])
    p.requires_grad = False
    b = A([2.0], "cuda", rg=True)
    y = p * b
    p.requires_grad = True
    step("call", lambda: y.backward())
    rec["grads_after"] = grads(x=x, p=p, b=b)
elif row.startswith("xent_"):
    _, lshape, oshape, dt = row.split("_")
    shp = lambda t: tuple(int(v) for v in t.split("x"))
    lg = tc._C._core_to(A(np.ones(shp(lshape))), "cuda")
    oh = A(np.ones(shp(oshape)))
    lg, oh = (lg, oh) if dt == "fp32" else (lg.astype("float16"), oh.astype("float16"))
    step("call", lambda: tc._C.cross_entropy(lg, oh))
print(json.dumps(rec))
'''


def run_row_f3(stand_in, row):
    env = dict(os.environ, LD_PRELOAD=stand_in, TC_APA_SP="1", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD_F3, PKG_PARENT, row], env=env, capture_output=True,
                       text=True, timeout=300)
    assert p.returncode == 0, (row, p.returncode, p.stderr[-2000:])
    rec = json.loads(p.stdout.strip().splitlines()[-1])
    out = os.environ.get("ENG8H_ROW_RECORD_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "f3_" + row + ".json"), "w") as f:
            json.dump(rec, f, indent=1)
    return rec


def test_f3_reset_zero_row_profile_never_advances(stand_in):
    rec = run_row_f3(stand_in, "profile_reset_zero_rows")
    assert rec["call"]["outcome"] == "ok" and rec["call"]["result"] == [0.0, 0.0, 0.0, 0.0], rec
    assert no_work(rec["call"]) and rec["rows_before"] == rec["rows_after"] == 0, rec
    nxt, fresh = rec["next"], rec["fresh"]
    assert nxt["outcome"] == fresh["outcome"] == "ok", rec
    assert {k: nxt[k] for k in ("launches", "memset_calls", "copy_calls")} == \
        {k: fresh[k] for k in ("launches", "memset_calls", "copy_calls")}, rec


def test_f3_up_to_date_profile_keeps_its_rows(stand_in):
    rec = run_row_f3(stand_in, "profile_uptodate")
    assert rec["call"]["outcome"] == "ok" and rec["call"]["result"] == [0.0, 0.0, 0.0, 0.0], rec
    assert rec["call"]["launches"] == 6 and rec["rows_before"] == rec["rows_after"] == 2, rec


@pytest.mark.parametrize("row", ["thaw_frozen_parent", "consumed_vjp_inactive_edge"])
def test_f3_edge_inactive_at_attachment_passes_nothing(stand_in, row):
    rec = run_row_f3(stand_in, row)
    assert rec["first"]["outcome"] == "ok" and rec["call"]["outcome"] == "ok", rec
    before, after = rec["grads_before"], rec["grads_after"]
    assert after["x"] == before["x"] and after["p"] == before["p"], rec
    assert before["a"] is None and after["a"] is not None, rec


def test_f3_op_edge_inactive_at_forward_passes_nothing(stand_in):
    rec = run_row_f3(stand_in, "op_edge_frozen_at_forward")
    assert rec["call"]["outcome"] == "ok", rec
    g = rec["grads_after"]
    assert g["x"] is None and g["p"] is not None and g["b"] is not None, rec


def _f3_gpu_case(mode):
    import numpy as np
    rng = np.random.default_rng(20261215)
    k1 = rng.standard_normal((1, 1, 4, 4)).astype(np.float32) * 2.0
    k0 = k1.copy()
    k0[:, :, :3, :] = -k1[:, :, :3, :]
    v = rng.standard_normal((1, 1, 4, 3)).astype(np.float32)
    q = rng.standard_normal((1, 1, 2, 4)).astype(np.float32)
    dev = lambda a: tc._C.tensor(a, "cuda", False)
    K0, K1, V, Q = dev(k0), dev(k1), dev(v), dev(q)
    run = lambda ws: tc._C._core_to(tc._C.apa_selective_attention_int4_workspace(Q, K1, V, ws, 0.5, 100.0, False),
                                    "cpu").numpy()
    ws = tc._C.apa_int4_workspace(K0, 0)
    ws.reset()
    if mode == "zero_rows":
        hq = tc._C.tensor(np.zeros((1, 1, 0, 4), np.float32), "cpu", False)
        tc._C._apa_int4_profile_stages(hq, tc._C.tensor(k1, "cpu", False), tc._C.tensor(v, "cpu", False), 0.5, 100.0,
                                       False, 0, 1, 1, ws)
    else:
        tc._C._apa_int4_profile_stages(Q, K1, V, 0.5, 100.0, False, 0, 1, 1, ws)
    rows_after = int(ws.valid_rows)
    out = run(ws)
    fresh = [run(tc._C.apa_int4_workspace(K1, 0)) for _ in range(2)]
    stale_ws = tc._C.apa_int4_workspace(K0, 0)
    stale_ws._rewind(3)
    return rows_after, out, fresh, run(stale_ws)


@pytest.mark.skipif(HIDDEN, reason="GPU-lane row: needs a visible GPU")
@pytest.mark.parametrize("mode", ["zero_rows", "with_rows"])
def test_f3_gpu_reset_profile_then_call_matches_a_fresh_workspace(mode):
    import numpy as np
    rows_after, out, fresh, stale = _f3_gpu_case(mode)
    assert rows_after == (0 if mode == "zero_rows" else 4), rows_after
    for a in (out, fresh[0], stale):
        assert a.shape == (1, 1, 2, 3) and np.count_nonzero(a) == a.size and np.unique(a).size > 1, a
    assert np.array_equal(fresh[0], fresh[1]), fresh
    assert not np.array_equal(stale, fresh[0]), (stale, fresh[0])
    assert np.array_equal(out, fresh[0]), (out, fresh[0])


@pytest.mark.parametrize("row", ["xent_2x0_2x0_fp32", "xent_2x0_2x0_fp16", "xent_2x1_1x0_fp32"])
def test_f3_cross_entropy_empty_host_onehot_refused_before_any_call(stand_in, row):
    call = run_row_f3(stand_in, row)["call"]
    assert call["outcome"] == "raised" and call["message"] == REFUSAL.format("reduce", "out") and no_work(call), call


def test_f3_cross_entropy_empty_host_onehot_broadcast_error_kept(stand_in):
    call = run_row_f3(stand_in, "xent_2x3_2x0_fp32")["call"]
    assert call["outcome"] == "raised" and call["message"].startswith("shapes not broadcastable: [2, 0] and [2, 3]"), call


CHILD_F4 = r'''
import ctypes, json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
L = ctypes.CDLL(None)
KINDS = ("eng8h_blas_calls", "eng8h_memset_calls", "eng8h_copy_calls", "eng8h_attr_calls")
for n in ("eng8_launch",) + KINDS:
    getattr(L, n).restype = ctypes.c_ulong
row = sys.argv[2]
def T(shape, dtype, device):
    if shape == "absurd":
        t = tc._C.tensor(np.zeros((0,), np.float32), "cpu", False).reshape([2 ** 60, 0])
    elif shape == "overflow":
        t = tc._C._core_to(tc._C.tensor(np.zeros((0,), np.float32), "cpu", False), "cuda")
        return t.reshape([2305843009213693952, 0])
    else:
        t = tc._C.tensor(np.ones(shape, np.float32), "cpu", False)
    t = t if dtype == "float32" else t.astype(dtype)
    return tc._C._core_to(t, "cuda") if device == "cuda" else t
ROWS = {
    "2x0_2x0_fp32": (((2, 0), "float32", "cuda"), ((2, 0), "float32", "cpu")),
    "2x0_2x0_fp16": (((2, 0), "float16", "cuda"), ((2, 0), "float16", "cpu")),
    "2x1_1x0_fp32": (((2, 1), "float32", "cuda"), ((1, 0), "float32", "cpu")),
    "0x3_0x3_fp32": (((0, 3), "float32", "cuda"), ((0, 3), "float32", "cpu")),
    "absurd_fp32": (((1, 0), "float32", "cuda"), ("absurd", "float32", "cpu")),
    "absurd_fp16": (((1, 0), "float16", "cuda"), ("absurd", "float16", "cpu")),
    "2x3_2x3_fp32": (((2, 3), "float32", "cuda"), ((2, 3), "float32", "cpu")),
    "2x3_2x0_fp32": (((2, 3), "float32", "cuda"), ((2, 0), "float32", "cpu")),
    "2x0_2x0_dtype": (((2, 0), "float32", "cuda"), ((2, 0), "float16", "cpu")),
    "rank0_logits": (((), "float32", "cuda"), ((0,), "float32", "cpu")),
    "logits_overflow": (("overflow", "float32", "cuda"), ((1, 0), "float32", "cpu")),
    "0x3_2x4_fp32": (((0, 3), "float32", "cuda"), ((2, 4), "float32", "cpu")),
    "cuda_2x1_2x3": (((2, 1), "float32", "cuda"), ((2, 3), "float32", "cuda")),
}
lg, oh = (T(*s) for s in ROWS[row])
def work():
    return {"launches": L.eng8_launch(0) + L.eng8_launch(1), **{k[6:]: getattr(L, k)() for k in KINDS}}
w0 = work()
try:
    tc._C.cross_entropy(lg, oh)
    out = {"outcome": "ok"}
except Exception as e:
    out = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)}
w1 = work()
out.update({k: w1[k] - w0[k] for k in w1})
print(json.dumps({"row": row, "call": out}))
'''


def run_row_f4(stand_in, row):
    env = dict(os.environ, LD_PRELOAD=stand_in, TC_APA_SP="1", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD_F4, PKG_PARENT, row], env=env, capture_output=True,
                       text=True, timeout=300)
    assert p.returncode == 0, (row, p.returncode, p.stderr[-2000:])
    rec = json.loads(p.stdout.strip().splitlines()[-1])
    out = os.environ.get("ENG8H_ROW_RECORD_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "f4_" + row + ".json"), "w") as f:
            json.dump(rec, f, indent=1)
    return rec


@pytest.mark.parametrize("row", ["2x0_2x0_fp32", "2x0_2x0_fp16", "2x1_1x0_fp32", "0x3_0x3_fp32", "absurd_fp32",
                                 "absurd_fp16", "2x3_2x3_fp32", "2x3_2x0_fp32", "2x0_2x0_dtype"])
def test_f4_cross_entropy_host_onehot_refused_before_any_call(stand_in, row):
    call = run_row_f4(stand_in, row)["call"]
    assert call["outcome"] == "raised" and call["exc_type"] == "RuntimeError", call
    assert call["message"] == REFUSAL.format("ew_binary", "a") and no_work(call), call


@pytest.mark.parametrize("row,exc_type,message", [
    ("rank0_logits", "IndexError", "reduce: axis -1 is out of bounds for array of dimension 0"),
    ("logits_overflow", "OverflowError", OVERFLOW.format("[2305843009213693952, 1]")),
    ("0x3_2x4_fp32", "RuntimeError", "shapes not broadcastable: [2, 4] and [0, 3]"),
])
def test_f4_cross_entropy_zero_cuda_validation_first(stand_in, row, exc_type, message):
    call = run_row_f4(stand_in, row)["call"]
    assert call["outcome"] == "raised" and call["exc_type"] == exc_type, call
    assert call["message"].startswith(message) and no_work(call), call


def test_f4_cross_entropy_all_cuda_served(stand_in):
    call = run_row_f4(stand_in, "cuda_2x1_2x3")["call"]
    assert call["outcome"] == "ok" and call["launches"] == 11, call


@pytest.mark.skipif(HIDDEN, reason="GPU-lane row: needs a visible GPU")
def test_f4_gpu_cross_entropy_host_onehot_refused():
    import numpy as np
    rng = np.random.default_rng(20261215)
    host = lambda a: tc._C.tensor(np.ascontiguousarray(a, np.float32), "cpu", False)
    cuda = lambda a: tc._C.tensor(np.ascontiguousarray(a, np.float32), "cuda", False)
    cases = [((2, 0), host(np.zeros((2, 0)))), ((2, 1), host(np.zeros((1, 0)))),
             ((1, 0), host(np.zeros((0,))).reshape([2 ** 60, 0])), ((2, 3), host(np.ones((2, 3)))),
             ((2, 3), host(np.zeros((2, 0))))]
    for dt in ("float32", "float16"):
        for shape, oh in cases:
            lg = tc._C._core_to(host(rng.standard_normal(shape)).astype(dt), "cuda") if dt == "float16" else \
                cuda(rng.standard_normal(shape))
            oh = oh if dt == "float32" else oh.astype(dt)
            with pytest.raises(RuntimeError) as e:
                tc._C.cross_entropy(lg, oh)
            assert str(e.value) == REFUSAL.format("ew_binary", "a"), (dt, shape, str(e.value))
    x = rng.standard_normal((4, 7)).astype(np.float32)
    y = np.eye(7, dtype=np.float32)[rng.integers(0, 7, 4)]
    assert np.count_nonzero(x) == x.size and np.unique(x).size > 1
    got = float(tc._C._core_to(tc._C.cross_entropy(cuda(x), cuda(y)), "cpu").numpy())
    z = x.astype(np.float64) - x.max(axis=-1, keepdims=True)
    want = float(-np.mean(np.sum(y * (z - np.log(np.exp(z).sum(axis=-1, keepdims=True))), axis=-1)))
    assert np.isfinite(got) and got != 0.0 and abs(got - want) <= 1e-5 * max(1.0, abs(want)), (got, want)
