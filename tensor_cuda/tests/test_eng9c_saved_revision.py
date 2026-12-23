"""ENG9-C rows: a backward refuses saved storage written after the forward, and completes otherwise."""
# Prior art: PyTorch's saved-tensor version check (Paszke et al., 2019; unverified -- lead to check); LD_PRELOAD
# interposition (this repo's ENG8 stand-in); differential rows across builds (McKeeman, 1998; unverified). No other
# prior art known to me.
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import tensor_cuda as tc

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "support", "eng8h_fakert.c")
PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(tc.__file__)))
HIDDEN = os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "99")
CUDA_INCLUDE = next((d for d in ("/usr/local/cuda-12.6/include", "/usr/local/cuda/include")
                     if os.path.exists(os.path.join(d, "cuda_runtime_api.h"))), None)
MARK = "ENG9C_MUTANT_LINE"

CHILD = r'''
import ctypes, json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
ROW = json.loads(sys.argv[2])
rec = {"row": ROW}
def arr(v, dt=np.float32):
    a = np.asarray(v, dtype=dt)
    assert a.size and np.count_nonzero(a) and len(np.unique(a)) > 1, "L19: row array nonzero and non-constant"
    return a
def F(v, rg=False, dt="float32"):
    return tc.tensor(arr(v), dtype=dt, requires_grad=rg)
def I(v, dt="int64"):
    return tc._C.tensor(arr(v, np.int64 if dt == "int64" else np.uint8), "cuda", False)
U = [0.25, 0.5, 0.75]
W = [1.5, -0.5, 2.5]
def unary(name, *args):
    def build():
        a = F(U, True)
        y = getattr(a, name)(*args)
        return y, {"a": a}, {"input 0": a, "output": y}
    return build
def binary(fn):
    def build():
        a, b = F(U, True), F(W, True)
        y = fn(a, b)
        return y, {"a": a, "b": b}, {"input 0": a, "input 1": b, "output": y}
    return build
def b_matmul():
    a = F([[0.25, 0.5, 0.75], [1.0, -1.5, 2.0]], True)
    b = F([[0.5, -0.25], [1.25, 0.75], [-1.0, 2.0]], True)
    y = tc._C.matmul(a, b)
    return y, {"a": a, "b": b}, {"input 0": a, "input 1": b}
def b_where():
    c, x, y = F([1.0, 0.0, 1.0]), F(U, True), F(W, True)
    out = tc.where(c, x, y)
    return out, {"x": x, "y": y}, {"aux cond": c, "input 0": x, "input 1": y}
def b_masked_fill():
    a, m = F(U, True), F([1.0, 0.0, 1.0])
    y = a.masked_fill(m, 0.0)
    return y, {"a": a}, {"aux mask": m, "input 0": a}
def b_gather():
    a, ix = F([[0.25, 0.5, 0.75], [1.0, -1.5, 2.0]], True), I([[2], [0]])
    y = a.gather(1, ix)
    return y, {"a": a}, {"aux index": ix, "input 0": a}
def b_topk():
    a = F([0.25, 2.0, -0.5, 1.25], True)
    y, ix = a.topk(2, True)
    return y, {"a": a}, {"aux idx": ix, "input 0": a}
def b_embedding():
    w, ix = F([[0.25, 0.5], [0.75, 1.0], [-1.5, 2.0]], True), I([2, 0])
    y = tc._C.embedding(w, ix)
    return y, {"w": w}, {"aux idx": ix, "input 0": w}
def b_int4(fused):
    def build():
        K, N, G = 128, 2, 128
        x = tc.tensor(arr(np.linspace(-1.0, 1.0, K)).reshape(1, K), dtype="float16", requires_grad=True)
        pk = I(np.arange(N * K // 2).reshape(N, K // 2) % 251 + 1, "uint8")
        s, z = F([[0.5], [0.25]], dt="float16"), F([[8.0], [7.0]], dt="float16")
        y = (tc.int4_linear_fused if fused else tc.int4_linear)(x, pk, s, z, G)
        return y, {"x": x}, {"aux packed": pk, "aux scales": s, "aux zeros": z, "input 0": x}
    return build
def b_intn(fused):
    def build():
        from tensor_cuda.quantization import quantize_affine_per_group
        bits, K, N, G = 2, 128, 4, 64
        w = (np.arange(N * K, dtype=np.float32).reshape(N, K) % 7 - 3) * 0.1
        q = quantize_affine_per_group(w, bits, G)
        x = tc.tensor(arr(np.linspace(-1.0, 1.0, K)).reshape(1, K), dtype="float16", requires_grad=True)
        pk = tc.tensor(q.packed, dtype="uint8")
        s, z = tc.tensor(q.scales, dtype="float16"), tc.tensor(q.zeros, dtype="float16")
        y = (tc.intn_linear_fused if fused else tc.intn_linear)(x, pk, s, z, bits, K, G)
        return y, {"x": x}, {"aux packed": pk, "aux scales": s, "aux zeros": z, "input 0": x}
    return build
def b_apa(variant, active="qkv"):
    def build():
        tc._C.bp_kernel_2_set_variant(variant)
        rng = np.random.default_rng(7)
        B, H, L, D = 1, 2, 5, 6
        dt = "bfloat16" if variant in ("g1", "g2") else "float32"
        mk = lambda: arr((rng.standard_normal((B, H, L, D)) * 0.1).astype(np.float32))
        q, k, v = (tc.tensor(mk(), dtype=dt, requires_grad=n in active) for n in "qkv")
        kq = tc.tensor(mk(), dtype=dt)
        y = tc.apa_selective_train(q, k, kq, v, 0.4, 0.0, True)
        return y, {"q": q, "k": k, "v": v}, {"input 0": q, "input 1": k, "aux kq": kq, "input 2": v, "output": y}
    return build
def b_nonreading(name):
    def build():
        a, b = F(U, True), F(W, True)
        a2 = F([[0.25, 0.5, 0.75], [1.0, -1.5, 2.0]], True)
        x4 = F(np.linspace(0.25, 4.0, 16).reshape(1, 1, 4, 4), True)
        if name == "add": return a + b, {"a": a, "b": b}, {"input 0": a, "input 1": b}
        if name == "sub": return a - b, {"a": a, "b": b}, {"input 0": a, "input 1": b}
        if name == "add_scalar": return a + 2.0, {"a": a}, {"input 0": a}
        if name == "mul_scalar": return a * 2.0, {"a": a}, {"input 0": a}
        if name == "neg": return -a, {"a": a}, {"input 0": a}
        if name == "nan_to_num": return a.nan_to_num(), {"a": a}, {"input 0": a}
        if name == "slice": return a.slice(0, 0, 2), {"a": a}, {"input 0": a}
        if name == "sum": return a.sum(), {"a": a}, {"input 0": a}
        if name == "reshape": return a.reshape([3, 1]), {"a": a}, {"input 0": a}
        if name == "transpose": return a2.transpose_last(), {"a": a2}, {"input 0": a2}
        if name == "cumsum": return a.cumsum(0), {"a": a}, {"input 0": a}
        if name == "flip": return a.flip([0]), {"a": a}, {"input 0": a}
        if name == "permute": return a2.permute([1, 0]), {"a": a2}, {"input 0": a2}
        if name == "expand":
            e = F([[0.25, 0.5, 0.75]], True)
            return e.expand([2, 3]), {"a": e}, {"input 0": e}
        if name == "cat": return tc.cat([a, b], 0), {"a": a, "b": b}, {"input 0": a, "input 1": b}
        if name == "cast": return a.astype("float16"), {"a": a}, {"input 0": a}
        if name == "im2col": return tc._C.im2col(x4, 2, 2, 2, 2, 0, 0), {"a": x4}, {"input 0": x4}
        if name == "col2im":
            cols = F(np.linspace(0.25, 4.0, 16).reshape(1, 4, 4), True)
            return tc._C.col2im(cols, 1, 1, 4, 4, 2, 2, 2, 2, 0, 0), {"a": cols}, {"input 0": cols}
        if name == "avg_pool2d": return tc._C.avg_pool2d(x4, 2, 2, 2, 2, 0, 0), {"a": x4}, {"input 0": x4}
        if name == "max_pool2d": return tc._C.max_pool2d(x4, 2, 2, 2, 2, 0, 0), {"a": x4}, {"input 0": x4}
        raise SystemExit("unknown non-reading op " + name)
    return build
BUILD = {
    "mul": binary(lambda a, b: a * b), "div": binary(lambda a, b: a / b),
    "maximum": binary(lambda a, b: a.maximum(b)), "minimum": binary(lambda a, b: a.minimum(b)),
    "matmul": b_matmul, "where": b_where, "masked_fill": b_masked_fill, "gather": b_gather, "topk": b_topk,
    "embedding": b_embedding, "int4_linear": b_int4(False), "int4_linear_fused": b_int4(True),
    "intn_linear": b_intn(False), "intn_linear_fused": b_intn(True),
    "apa_selective_train/variant": b_apa("f"), "apa_selective_train": b_apa("a"),
    "clamp": unary("clamp", 0.3, 0.7), "pow": unary("pow", 2.0),
    "max": unary("max", [0]), "min": unary("min", [0]), "prod": unary("prod", [0]),
}
for _n in ("exp", "log", "sqrt", "relu", "sigmoid", "tanh", "gelu", "gelu_exact", "silu", "abs", "sin", "cos", "tan",
           "asin", "acos", "atan", "sinh", "cosh", "log2", "log10", "reciprocal"):
    BUILD[_n] = unary(_n)
for _n in ("add", "sub", "add_scalar", "mul_scalar", "neg", "nan_to_num", "slice", "sum", "reshape", "transpose",
           "cumsum", "flip", "permute", "expand", "cat", "cast", "im2col", "col2im", "avg_pool2d", "max_pool2d"):
    BUILD["nr/" + _n] = b_nonreading(_n)
def write(t, how):
    if how == "scale":
        tc._C.scale_(t, 2.0)
    elif how == "fill":
        t.fill_(7.0)
    else:
        host = np.ascontiguousarray(t.numpy())
        ctypes.memmove(t.data_ptr(), host.ctypes.data, host.nbytes)
        t.mark_modified()
def view(t, kind):
    if kind == "detach":
        return t.detach()
    if kind == "reshape":
        return t.reshape([-1])
    return t
def handles(leaves):
    return {k: (None if t.grad is None else [int(t.grad.data_ptr()), list(t.grad.shape)]) for k, t in leaves.items()}
def attempt(fn):
    try:
        fn()
        rec["outcome"] = "completed"
    except Exception as e:
        rec["outcome"] = "raised"
        rec["error_type"] = type(e).__name__
        rec["message"] = str(e)
def scalar(y):
    s = y.sum() if len(y.shape) else y
    return s if str(s.dtype) == "float32" else s.astype("float32")
def main():
    kind = ROW["kind"]
    if kind in ("refuse", "unsaved", "nonreading"):
        c = F([0.75, -1.25, 2.0], True)
        (c * 2.0).sum().backward()
        y, leaves, slots = BUILD[ROW["op"]]()
        leaves = dict(leaves, c=c)
        target = slots[ROW["slot"]]
        r0 = int(target.revision)
        write(view(target, ROW.get("view", "")), ROW["how"])
        r1 = int(target.revision)
        rec.update(r0=r0, r1=r1, before=handles(leaves))
        loss = scalar(y) + c.sum()
        attempt(loss.backward)
        rec["after"] = handles(leaves)
        name = ROW["op"].split("/")[0]
        rec["expected_message"] = (f"{name} backward: saved tensor {ROW['slot']} was modified in place after the "
                                   f"forward (revision {r0}, now {r1})")
        return
    if kind == "rs7":
        a, b = F(U, ROW["a_active"]), F(W, True)
        y = a * b
        target = b if ROW["slot"] == "input 1" else a
        r0 = int(target.revision)
        write(target, "scale")
        r1 = int(target.revision)
        attempt(y.sum().backward)
        rec.update(r0=r0, r1=r1, grad={"a": a.grad is not None, "b": b.grad is not None})
        rec["expected_message"] = (f"mul backward: saved tensor {ROW['slot']} was modified in place after the "
                                   f"forward (revision {r0}, now {r1})")
        return
    if kind == "rs7_change":
        a, b = F(U, ROW["a_at_forward"]), F(W, True)
        y = a * b
        a.requires_grad = not ROW["a_at_forward"]
        rec["a_requires_grad_at_backward"] = bool(a.requires_grad)
        r0 = int(b.revision)
        write(b, "scale")
        r1 = int(b.revision)
        attempt(y.sum().backward)
        rec.update(r0=r0, r1=r1, grad={"a": a.grad is not None, "b": b.grad is not None})
        rec["expected_message"] = (f"mul backward: saved tensor input 1 was modified in place after the "
                                   f"forward (revision {r0}, now {r1})")
        return
    if kind == "apa":
        c = F([0.75, -1.25, 2.0], True)
        (c * 2.0).sum().backward()
        y, leaves, slots = b_apa(ROW["variant"], ROW["active"])()
        rec["variant"] = tc._C.bp_kernel_2_get_variant()
        leaves = dict(leaves, c=c)
        target = slots[ROW["slot"]]
        r0 = int(target.revision)
        write(target, "scale")
        r1 = int(target.revision)
        rec.update(r0=r0, r1=r1, before=handles(leaves))
        loss = scalar(y) + c.sum()
        attempt(loss.backward)
        rec["after"] = handles(leaves)
        rec["expected_message"] = (f"apa_selective_train backward: saved tensor {ROW['slot']} was modified in place "
                                   f"after the forward (revision {r0}, now {r1})")
        return
    if kind == "before_forward":
        a, b = F(U, True), F(W, True)
        write(b, "scale")
        y = a * b
        attempt(y.sum().backward)
        rec["grad"] = {"a": a.grad is not None, "b": b.grad is not None}
        return
    if kind == "after_backward":
        a, b = F(U, True), F(W, True)
        (a * b).sum().backward()
        write(b, "scale")
        attempt((a * b).sum().backward)
        rec["grad"] = {"a": a.grad is not None, "b": b.grad is not None}
        return
    if kind == "undefined_grad_node":
        a, b = F(U, True), F(W, True)
        y = a * b
        z = tc.attach_vjp(F([0.5, 1.0, -2.0]), [y], lambda dy, need: (None,), name="none_for_y")
        write(b, "scale")
        attempt(z.sum().backward)
        rec["grad"] = {"a": a.grad is not None, "b": b.grad is not None}
        return
    raise SystemExit("unknown row kind " + kind)
main()
print("ENG9CROW " + json.dumps(rec), flush=True)
'''

UNARY_IN = ["log", "relu", "gelu", "gelu_exact", "silu", "abs", "sin", "cos", "asin", "acos", "atan", "sinh", "cosh",
            "log2", "log10", "pow", "max", "min", "prod"]
UNARY_OUT = ["exp", "sqrt", "sigmoid", "tanh", "tan", "reciprocal"]
QUANT = ["int4_linear", "int4_linear_fused", "intn_linear", "intn_linear_fused"]
SLOTS = {"mul": ["input 0", "input 1"], "div": ["input 0", "input 1"], "maximum": ["input 0", "input 1"],
         "minimum": ["input 0", "input 1"], "matmul": ["input 0", "input 1"], "clamp": ["input 0"],
         "where": ["aux cond"], "masked_fill": ["aux mask"], "gather": ["aux index"], "topk": ["aux idx"],
         "embedding": ["aux idx"],
         "apa_selective_train/variant": ["input 0", "input 1", "aux kq", "input 2", "output"],
         "apa_selective_train": ["input 0", "input 1", "aux kq", "input 2"]}
SLOTS.update({op: ["input 0"] for op in UNARY_IN})
SLOTS.update({op: ["output"] for op in UNARY_OUT})
SLOTS.update({op: ["aux packed", "aux scales", "aux zeros"] for op in QUANT})
NON_FLOAT = {("gather", "aux index"), ("topk", "aux idx"), ("embedding", "aux idx")} | {
    (op, "aux packed") for op in QUANT}


def _rid(row):
    tail = "-".join(str(row[k]) for k in ("slot", "how", "view") if row.get(k))
    return f"{row['kind']}-{row.get('op', '')}-{tail}".replace(" ", "_").replace("/", "_").strip("-")


REFUSE = [{"kind": "refuse", "op": op, "slot": s, "how": "mark" if (op, s) in NON_FLOAT else "scale"}
          for op in SLOTS for s in SLOTS[op]]
REFUSE += [{"kind": "refuse", "op": "mul", "slot": "input 1", "how": "scale", "view": "detach"},
           {"kind": "refuse", "op": "mul", "slot": "input 1", "how": "mark", "view": "reshape"},
           {"kind": "refuse", "op": "exp", "slot": "output", "how": "scale", "view": "detach"},
           {"kind": "refuse", "op": "clamp", "slot": "input 0", "how": "mark", "view": "reshape"},
           {"kind": "refuse", "op": "where", "slot": "aux cond", "how": "scale", "view": "reshape"},
           {"kind": "refuse", "op": "apa_selective_train", "slot": "input 1", "how": "scale", "view": "detach"},
           {"kind": "refuse", "op": "mul", "slot": "input 0", "how": "mark"},
           {"kind": "refuse", "op": "exp", "slot": "output", "how": "mark"},
           {"kind": "refuse", "op": "where", "slot": "aux cond", "how": "mark"}]
NONREADING = ["add", "sub", "add_scalar", "mul_scalar", "neg", "nan_to_num", "slice", "sum", "reshape", "transpose",
              "cumsum", "flip", "permute", "expand", "cat", "cast", "im2col", "col2im", "avg_pool2d", "max_pool2d"]
CONTROLS = [{"kind": "nonreading", "op": "nr/" + op, "slot": s, "how": "scale"}
            for op in NONREADING for s in (["input 0", "input 1"] if op in ("add", "sub", "cat") else ["input 0"])]
CONTROLS += [{"kind": "unsaved", "op": op, "slot": "input 0", "how": "scale"} for op in UNARY_OUT + QUANT]
CONTROLS += [{"kind": "unsaved", "op": "where", "slot": s, "how": "scale"} for s in ("input 0", "input 1")]
CONTROLS += [{"kind": "unsaved", "op": op, "slot": "input 0", "how": "scale"}
             for op in ("masked_fill", "gather", "topk", "embedding")]
RS7 = [{"kind": "rs7", "a_active": False, "slot": "input 1"}, {"kind": "rs7", "a_active": False, "slot": "input 0"},
       {"kind": "rs7", "a_active": True, "slot": "input 1"}]
RS7_CHANGE = [{"kind": "rs7_change", "a_at_forward": True}, {"kind": "rs7_change", "a_at_forward": False}]
APA_VARIANTS = ["a", "b", "d", "f", "f_pass_a", "g1", "g2"]
APA_READS_OUT = ["d", "f", "g1", "g2"]
APA_LISTS = ["a", "b", "f"]


def _apa(variants, active, slots):
    return [{"kind": "apa", "variant": v, "active": active, "slot": s} for v in variants for s in slots]


APA_COMPLETE = (_apa(APA_VARIANTS, "v", ["input 2"]) + _apa(APA_READS_OUT, "v", ["output"])
                + _apa([v for v in APA_VARIANTS if v not in APA_READS_OUT], "qkv", ["output"]))
APA_REFUSE = (_apa(APA_VARIANTS, "q", ["input 2"]) + _apa(APA_READS_OUT, "q", ["output"])
              + _apa(APA_LISTS, "k", ["input 2"]) + _apa(["f"], "k", ["output"])
              + _apa(APA_LISTS, "v", ["input 0", "input 1", "aux kq"]))
OTHER = [{"kind": "before_forward"}, {"kind": "after_backward"}, {"kind": "undefined_grad_node"}]


def _id(row):
    if row["kind"] == "rs7":
        return f"rs7-a_{'active' if row['a_active'] else 'frozen'}-{row['slot'].replace(' ', '_')}"
    if row["kind"] == "rs7_change":
        return "rs7_change-a_" + ("active_then_frozen" if row["a_at_forward"] else "frozen_then_active")
    if row["kind"] == "apa":
        return f"apa-{row['variant']}-{row['active']}_active-{row['slot'].replace(' ', '_')}"
    return _rid(row)


@pytest.fixture(scope="module")
def stand_in(tmp_path_factory):
    cc = shutil.which("gcc") or shutil.which("cc")
    if not HIDDEN or cc is None or CUDA_INCLUDE is None:
        pytest.skip("stand-in rows run only with the GPU hidden, a C compiler and the CUDA headers")
    so = tmp_path_factory.mktemp("eng9c_fakert") / "eng8h_fakert.so"
    subprocess.run([cc, "-O1", "-fPIC", "-shared", "-I" + CUDA_INCLUDE, "-o", str(so), SRC], check=True, timeout=120)
    return str(so)


def run_row(row, preload):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("LD_PRELOAD", None)
    env["LD_PRELOAD"] = preload
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, PKG_PARENT, json.dumps(row)], env=env,
                       capture_output=True, text=True, timeout=300)
    markers = sorted({line.strip() for line in p.stderr.splitlines() if line.startswith(MARK)})
    lines = [line for line in p.stdout.splitlines() if line.startswith("ENG9CROW ")]
    rec = json.loads(lines[-1][9:]) if p.returncode == 0 and lines else None
    out = os.environ.get("ENG9C_ROW_RECORD_DIR")
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, _id(row) + ".json"), "w") as f:
            json.dump({"row": row, "exit": p.returncode, "markers": markers, "record": rec,
                       "stderr_tail": p.stderr[-1500:]}, f, indent=1)
    assert p.returncode == 0 and rec is not None, (row, p.returncode, p.stderr[-2000:])
    rec["markers"] = markers
    return rec


@pytest.mark.parametrize("row", REFUSE, ids=[_id(r) for r in REFUSE])
def test_write_to_a_saved_slot_refuses_with_the_ruled_text(stand_in, row):
    rec = run_row(row, stand_in)
    assert rec["r1"] != rec["r0"], rec
    assert rec["outcome"] == "raised" and rec["error_type"] == "RuntimeError", rec
    assert rec["message"] == rec["expected_message"], rec
    assert rec["after"] == rec["before"], rec
    assert rec["before"]["c"] is not None, rec
    assert all(v is None for k, v in rec["before"].items() if k != "c"), rec


@pytest.mark.parametrize("row", CONTROLS, ids=[_id(r) for r in CONTROLS])
def test_write_to_storage_no_closure_reads_completes(stand_in, row):
    rec = run_row(row, stand_in)
    assert rec["r1"] != rec["r0"], rec
    assert rec["outcome"] == "completed", rec
    assert rec["after"]["c"] is not None and rec["after"]["c"] != rec["before"]["c"], rec
    assert all(v is not None for v in rec["after"].values()), rec


@pytest.mark.parametrize("row", RS7, ids=[_id(r) for r in RS7])
def test_reader_rule_decided_at_the_forward(stand_in, row):
    rec = run_row(row, stand_in)
    assert rec["r1"] != rec["r0"], rec
    if not row["a_active"] and row["slot"] == "input 1":
        assert rec["outcome"] == "completed", rec
        assert rec["grad"] == {"a": False, "b": True}, rec
    else:
        assert rec["outcome"] == "raised" and rec["message"] == rec["expected_message"], rec
        assert rec["grad"] == {"a": False, "b": False}, rec


@pytest.mark.parametrize("row", RS7_CHANGE, ids=[_id(r) for r in RS7_CHANGE])
def test_requires_grad_change_after_the_forward_leaves_the_checked_slots(stand_in, row):
    rec = run_row(row, stand_in)
    assert rec["r1"] != rec["r0"], rec
    assert rec["a_requires_grad_at_backward"] is not row["a_at_forward"], rec
    if row["a_at_forward"]:
        assert rec["outcome"] == "raised" and rec["error_type"] == "RuntimeError", rec
        assert rec["message"] == rec["expected_message"], rec
        assert rec["grad"] == {"a": False, "b": False}, rec
    else:
        assert rec["outcome"] == "completed", rec
        assert rec["grad"] == {"a": False, "b": True}, rec


@pytest.mark.parametrize("row", APA_COMPLETE, ids=[_id(r) for r in APA_COMPLETE])
def test_apa_write_no_active_gradient_reads_completes(stand_in, row):
    rec = run_row(row, stand_in)
    assert rec["variant"] == row["variant"] and rec["r1"] != rec["r0"], rec
    assert rec["outcome"] == "completed", rec
    assert {k for k, v in rec["after"].items() if v is not None} == set(row["active"]) | {"c"}, rec
    assert rec["after"]["c"] != rec["before"]["c"], rec


@pytest.mark.parametrize("row", APA_REFUSE, ids=[_id(r) for r in APA_REFUSE])
def test_apa_write_an_active_gradient_reads_refuses(stand_in, row):
    rec = run_row(row, stand_in)
    assert rec["variant"] == row["variant"] and rec["r1"] != rec["r0"], rec
    assert rec["outcome"] == "raised" and rec["error_type"] == "RuntimeError", rec
    assert rec["message"] == rec["expected_message"], rec
    assert rec["after"] == rec["before"] and rec["before"]["c"] is not None, rec


@pytest.mark.parametrize("row", OTHER, ids=[_id(r) for r in OTHER])
def test_writes_outside_a_forward_backward_window_complete(stand_in, row):
    rec = run_row(row, stand_in)
    assert rec["outcome"] == "completed", rec
    want = {"a": False, "b": False} if row["kind"] == "undefined_grad_node" else {"a": True, "b": True}
    assert rec["grad"] == want, rec


def _gpu(values, rg=False):
    return tc.tensor(np.asarray(values, dtype=np.float32), requires_grad=rg)


@pytest.mark.skipif(HIDDEN, reason="GPU-lane row: needs a visible GPU")
@pytest.mark.parametrize("write", ["fill", "scale"])
def test_gpu_mul_refuses_and_keeps_prior_gradient_values(write):
    a, b = _gpu([0.25, 0.5, 0.75], True), _gpu([1.5, -0.5, 2.5], True)
    (a * b).sum().backward()
    prior = a.grad.numpy().copy()
    y = a * b
    if write == "fill":
        b.fill_(7.0)
    else:
        tc._C.scale_(b, 2.0)
    with pytest.raises(RuntimeError, match=r"^mul backward: saved tensor input 1 was modified in place after the "
                                           r"forward \(revision \d+, now \d+\)$"):
        y.sum().backward()
    assert a.grad.numpy().view(np.uint32).tolist() == prior.view(np.uint32).tolist()


@pytest.mark.skipif(HIDDEN, reason="GPU-lane row: needs a visible GPU")
def test_gpu_reader_rule_frozen_operand_write_completes_with_values():
    a, b = _gpu([0.25, 0.5, 0.75]), _gpu([1.5, -0.5, 2.5], True)
    y = a * b
    b.fill_(7.0)
    y.sum().backward()
    np.testing.assert_array_equal(b.grad.numpy(), np.asarray([0.25, 0.5, 0.75], np.float32))
