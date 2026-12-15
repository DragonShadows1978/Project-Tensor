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
