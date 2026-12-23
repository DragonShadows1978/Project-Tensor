"""ENG9A-F1 rows: requires_grad changes during a running backward take effect from the next backward call (R-F5)."""
# Prior art: LD_PRELOAD interposition (this repo's ENG8 stand-in); differential rows across builds (McKeeman, 1998;
# unverified -- lead to check). No other prior art known to me.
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
MARK = "ENG9AF1_MUTANT_LINE"

CHILD = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
row = sys.argv[2]
rec = {"row": row}
def H(v, rg=False):
    return tc._C.tensor(np.asarray(v, dtype=np.float32), "cpu", rg)
def D(v, rg=False):
    return tc.tensor(np.asarray(v, dtype=np.float32), requires_grad=rg)
M = H if row.startswith("h_") else D
def const(values):
    return lambda dy, need: (M(values),)
def flipper(target, value):
    def vjp(dy, need):
        target.requires_grad = value
        return (dy,)
    return vjp
def ones(dy, need):
    return tuple(dy if n else None for n in need)
def value(t):
    if t.grad is None or not row.startswith("h_"):
        return None
    return t.grad.numpy().tolist()
def run(fn, **kw):
    try:
        fn()
        rec["outcome"] = "ok"
    except Exception as e:
        rec["outcome"] = "raised"
        rec["message"] = type(e).__name__ + ": " + str(e)
    rec["grad"] = {k: t.grad is not None for k, t in kw.items()}
    rec["value"] = {k: value(t) for k, t in kw.items()}
    rec["requires_grad_after"] = {k: bool(t.requires_grad) for k, t in kw.items()}
def three_branch(rg_before_backward, flip_to):
    a, b = M([5.0, 6.0], True), M([7.0, 8.0], True)
    n_lo = tc.attach_vjp(M([0.5, 0.25]), [a], const([1.0, 2.0]), name="n_lo")
    n_flip = tc.attach_vjp(M([0.75, 0.125]), [b], flipper(a, flip_to), name="n_flip")
    n_hi = tc.attach_vjp(M([1.5, 2.5]), [a], const([10.0, 20.0]), name="n_hi")
    root = tc.attach_vjp(M([3.0, 4.0]), [n_lo, n_flip, n_hi], ones, name="root")
    a.requires_grad = rg_before_backward
    run(lambda: root.backward(), a=a, b=b)
def single_after(via_checkpoint, rg_before_backward, flip_to):
    a, b = M([5.0, 6.0], True), M([7.0, 8.0], True)
    if via_checkpoint:
        n_a = tc.checkpoint(lambda x: tc.attach_vjp(M([1.5, 2.5]), [x], const([10.0, 20.0]), name="inner"), a)
    else:
        n_a = tc.attach_vjp(M([1.5, 2.5]), [a], const([10.0, 20.0]), name="n_a")
    n_flip = tc.attach_vjp(M([0.75, 0.125]), [b], flipper(a, flip_to), name="n_flip")
    root = tc.attach_vjp(M([3.0, 4.0]), [n_a, n_flip], ones, name="root")
    a.requires_grad = rg_before_backward
    run(lambda: root.backward(), a=a, b=b)
def ckpt_two_branch(rg_before_backward, flip_to):
    a, b = M([5.0, 6.0], True), M([7.0, 8.0], True)
    n_ck = tc.checkpoint(lambda x: tc.attach_vjp(M([1.5, 2.5]), [x], const([10.0, 20.0]), name="inner"), a)
    n_flip = tc.attach_vjp(M([0.75, 0.125]), [b], flipper(a, flip_to), name="n_flip")
    n_lo = tc.attach_vjp(M([0.5, 0.25]), [a], const([1.0, 2.0]), name="n_lo")
    root = tc.attach_vjp(M([3.0, 4.0]), [n_ck, n_flip, n_lo], ones, name="root")
    a.requires_grad = rg_before_backward
    run(lambda: root.backward(), a=a, b=b)
if row in ("h_leaf_thaw_three_branch", "s_leaf_thaw_three_branch"):
    three_branch(False, True)
elif row == "s_leaf_freeze_three_branch":
    three_branch(True, False)
elif row == "h_vjp_freeze_single_branch":
    single_after(False, True, False)
elif row == "h_vjp_thaw_single_branch":
    single_after(False, False, True)
elif row == "h_ckpt_freeze_single_branch":
    single_after(True, True, False)
elif row == "h_ckpt_thaw_single_branch":
    single_after(True, False, True)
elif row == "s_ckpt_freeze_two_branch":
    ckpt_two_branch(True, False)
elif row == "s_ckpt_thaw_two_branch":
    ckpt_two_branch(False, True)
elif row == "s_nonleaf_thaw":
    x, b = M([1.0, 2.0, 3.0], True), M([4.0, 5.0, 6.0], True)
    p = x * 2.0
    y1 = (p * b).sum()
    p.requires_grad = False
    y2 = tc.attach_vjp(M([7.0, -8.0, 9.0]), [b], flipper(p, True), name="y2").sum()
    run(lambda: (y1 + y2).backward(), x=x, p=p, b=b)
elif row == "h_nested_snapshot":
    a, w, b = M([5.0, 6.0], True), M([0.5, 1.5], True), M([7.0, 8.0], True)
    seen = {"calls": 0}
    def inner_vjp(dy, need):
        a.requires_grad = False
        rec["inner_need"] = list(need)
        return (M([10.0, 20.0]), M([3.0, 4.0]) if need[1] else None)
    def fn(x):
        seen["calls"] += 1
        return tc.attach_vjp(M([1.5, 2.5]), [x, w], inner_vjp, name="inner")
    n_ck = tc.checkpoint(fn, a)
    n_flip = tc.attach_vjp(M([0.75, 0.125]), [b], flipper(w, True), name="n_flip")
    root = tc.attach_vjp(M([3.0, 4.0]), [n_ck, n_flip], ones, name="root")
    w.requires_grad = False
    run(lambda: root.backward(), a=a, w=w, b=b)
    rec["fn_calls"] = seen["calls"]
elif row == "s_mirror_also_used":
    a, b = M([1.0, 2.0, 3.0]), M([4.0, 5.0, 6.0], True)
    y = tc.checkpoint(lambda x, w: x * w, a, b)
    a.requires_grad = True
    z = tc.attach_vjp(M([7.0, -8.0, 9.0]), [a], lambda dy, need: (None,), name="z")
    run(lambda: (y + z).sum().backward(), a=a, b=b)
else:
    raise SystemExit("unknown row " + row)
print(json.dumps(rec), flush=True)
'''


@pytest.fixture(scope="module")
def stand_in(tmp_path_factory):
    cc = shutil.which("gcc") or shutil.which("cc")
    if not HIDDEN or cc is None or CUDA_INCLUDE is None:
        pytest.skip("stand-in rows run only with the GPU hidden, a C compiler and the CUDA headers")
    so = tmp_path_factory.mktemp("eng9af1_fakert") / "eng8h_fakert.so"
    subprocess.run([cc, "-O1", "-fPIC", "-shared", "-I" + CUDA_INCLUDE, "-o", str(so), SRC], check=True, timeout=120)
    return str(so)


def run_row(row, preload=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("LD_PRELOAD", None)
    if preload:
        env["LD_PRELOAD"] = preload
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, PKG_PARENT, row], env=env, capture_output=True,
                       text=True, timeout=300)
    markers = sorted({line.strip() for line in p.stderr.splitlines() if line.startswith(MARK)})
    out = os.environ.get("ENG9AF1_ROW_RECORD_DIR")
    rec = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 and p.stdout.strip() else None
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, row + ".json"), "w") as f:
            json.dump({"row": row, "exit": p.returncode, "preload": bool(preload), "markers": markers, "record": rec,
                       "stderr_tail": p.stderr[-1500:]}, f, indent=1)
    assert p.returncode == 0 and rec is not None, (row, p.returncode, p.stderr[-2000:])
    rec["markers"] = markers
    return rec


HOST = [
    ("h_leaf_thaw_three_branch", {"a": None, "b": [1.0, 1.0]}),
    ("h_vjp_freeze_single_branch", {"a": [10.0, 20.0], "b": [1.0, 1.0]}),
    ("h_vjp_thaw_single_branch", {"a": None, "b": [1.0, 1.0]}),
    ("h_ckpt_freeze_single_branch", {"a": [10.0, 20.0], "b": [1.0, 1.0]}),
    ("h_ckpt_thaw_single_branch", {"a": None, "b": [1.0, 1.0]}),
    ("h_nested_snapshot", {"a": [10.0, 20.0], "w": [3.0, 4.0], "b": [1.0, 1.0]}),
]
STAND_IN = [
    ("s_leaf_freeze_three_branch", {"a": True, "b": True}),
    ("s_leaf_thaw_three_branch", {"a": False, "b": True}),
    ("s_ckpt_freeze_two_branch", {"a": True, "b": True}),
    ("s_ckpt_thaw_two_branch", {"a": False, "b": True}),
    ("s_nonleaf_thaw", {"x": False, "p": False, "b": True}),
    ("s_mirror_also_used", {"a": False, "b": True}),
]


@pytest.mark.parametrize("row,want", HOST, ids=[r for r, _ in HOST])
def test_host_flag_change_in_a_running_backward_waits_for_the_next_call(row, want):
    rec = run_row(row)
    assert rec["outcome"] == "ok", rec
    assert rec["value"] == want, rec
    if row == "h_nested_snapshot":
        assert rec["fn_calls"] == 2 and rec["inner_need"] == [True, True], rec
        assert rec["requires_grad_after"] == {"a": False, "w": True, "b": True}, rec


@pytest.mark.parametrize("row,want", STAND_IN, ids=[r for r, _ in STAND_IN])
def test_stand_in_flag_change_in_a_running_backward_waits_for_the_next_call(stand_in, row, want):
    rec = run_row(row, stand_in)
    assert rec["outcome"] == "ok", rec
    assert rec["grad"] == want, rec


def _gpu(values, rg=False):
    return tc.tensor(np.asarray(values, dtype=np.float32), requires_grad=rg)


def _const(values):
    return lambda dy, need: (_gpu(values),)


def _flip(target, value):
    def vjp(dy, need):
        target.requires_grad = value
        return (dy,)
    return vjp


def _ones(dy, need):
    return tuple(dy if n else None for n in need)


GPU_ROWS = ["leaf_freeze_three_branch", "leaf_thaw_three_branch", "ckpt_freeze_two_branch", "ckpt_thaw_two_branch",
            "nested_snapshot", "mirror"]


@pytest.mark.skipif(HIDDEN, reason="GPU-lane row: needs a visible GPU")
@pytest.mark.parametrize("row", GPU_ROWS)
def test_gpu_flag_change_in_a_running_backward_gives_exact_values(row):
    a, b = _gpu([5.0, 6.0], True), _gpu([7.0, 8.0], True)
    if row in ("leaf_freeze_three_branch", "leaf_thaw_three_branch"):
        freeze = row == "leaf_freeze_three_branch"
        n_lo = tc.attach_vjp(_gpu([0.5, 0.25]), [a], _const([1.0, 2.0]), name="n_lo")
        n_flip = tc.attach_vjp(_gpu([0.75, 0.125]), [b], _flip(a, not freeze), name="n_flip")
        n_hi = tc.attach_vjp(_gpu([1.5, 2.5]), [a], _const([10.0, 20.0]), name="n_hi")
        root = tc.attach_vjp(_gpu([3.0, 4.0]), [n_lo, n_flip, n_hi], _ones, name="root")
        a.requires_grad = freeze
        root.backward()
    elif row in ("ckpt_freeze_two_branch", "ckpt_thaw_two_branch"):
        freeze = row == "ckpt_freeze_two_branch"
        n_ck = tc.checkpoint(lambda x: tc.attach_vjp(_gpu([1.5, 2.5]), [x], _const([10.0, 20.0]), name="inner"), a)
        n_flip = tc.attach_vjp(_gpu([0.75, 0.125]), [b], _flip(a, not freeze), name="n_flip")
        n_lo = tc.attach_vjp(_gpu([0.5, 0.25]), [a], _const([1.0, 2.0]), name="n_lo")
        root = tc.attach_vjp(_gpu([3.0, 4.0]), [n_ck, n_flip, n_lo], _ones, name="root")
        a.requires_grad = freeze
        root.backward()
    elif row == "nested_snapshot":
        w = _gpu([0.5, 1.5], True)

        def inner_vjp(dy, need):
            a.requires_grad = False
            return (_gpu([10.0, 20.0]), _gpu([3.0, 4.0]) if need[1] else None)

        n_ck = tc.checkpoint(lambda x: tc.attach_vjp(_gpu([1.5, 2.5]), [x, w], inner_vjp, name="inner"), a)
        n_flip = tc.attach_vjp(_gpu([0.75, 0.125]), [b], _flip(w, True), name="n_flip")
        root = tc.attach_vjp(_gpu([3.0, 4.0]), [n_ck, n_flip], _ones, name="root")
        w.requires_grad = False
        root.backward()
        np.testing.assert_array_equal(w.grad.numpy(), np.asarray([3.0, 4.0], np.float32))
    elif row == "mirror":
        a, b = _gpu([1.0, 2.0, 3.0]), _gpu([4.0, 5.0, 6.0], True)
        y = tc.checkpoint(lambda x, w: x * w, a, b)
        a.requires_grad = True
        y.sum().backward()
        assert a.grad is None
        np.testing.assert_array_equal(b.grad.numpy(), np.asarray([1.0, 2.0, 3.0], np.float32))
        return
    want = {"leaf_freeze_three_branch": [11.0, 22.0], "leaf_thaw_three_branch": None,
            "ckpt_freeze_two_branch": [11.0, 22.0], "ckpt_thaw_two_branch": None,
            "nested_snapshot": [10.0, 20.0]}[row]
    if want is None:
        assert a.grad is None
    else:
        np.testing.assert_array_equal(a.grad.numpy(), np.asarray(want, np.float32))
    np.testing.assert_array_equal(b.grad.numpy(), np.ones(2, np.float32))
