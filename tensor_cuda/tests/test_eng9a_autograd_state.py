"""ENG9-A rows: an operand receives a gradient only if its edge was active at the forward and it requires grad at backward;
grad mode is per thread and starts enabled on every thread.

Stand-in rows run each case in a child interpreter on this package with the GPU hidden and tests/support/eng8h_fakert.c
preloaded; ENG9A_ROW_RECORD_DIR, when set, receives each row as <row>.json with the child's ENG9A_MUTANT_LINE markers.
GPU-lane rows run the frozen cases in this process with a visible GPU and check the trained siblings' values.

Prior art: LD_PRELOAD interposition (this repo's ENG8 stand-in); barrier-forced thread interleavings (ordinary practice;
CHESS, Musuvathi et al., 2008, is related and not used; unverified -- lead to check).
"""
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
MARK = "ENG9A_MUTANT_LINE"

CHILD = r'''
import json, sys, threading
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
row = sys.argv[2]
rec = {"row": row, "grad_enabled_at_start": tc.is_grad_enabled()}
def T(values, rg=False):
    a = np.asarray(values, dtype=np.float32)
    assert a.size and np.count_nonzero(a) and np.unique(a).size > 1
    return tc.tensor(a, requires_grad=rg)
def defined(**kw):
    rec["grad"] = {k: t.grad is not None for k, t in kw.items()}
    rec["requires_grad"] = {k: bool(t.requires_grad) for k, t in kw.items()}
def run(fn, **kw):
    try:
        fn()
        rec["outcome"] = "ok"
    except Exception as e:
        rec["outcome"] = "raised"
        rec["message"] = type(e).__name__ + ": " + str(e)
    defined(**kw)
A3, B3, C3 = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, -8.0, 9.0]
if row == "add":
    a, b = T(A3), T(B3, True)
    run(lambda: (a + b).sum().backward(), a=a, b=b)
elif row == "mul":
    a, b = T(A3), T(B3, True)
    run(lambda: (a * b).sum().backward(), a=a, b=b)
elif row == "matmul_frozen_b":
    a, b = T([[1, 2, 3], [4, 5, 6]], True), T([[1, -1], [2, 3], [0.5, 4]])
    run(lambda: tc.matmul(a, b).sum().backward(), a=a, b=b)
elif row == "matmul_frozen_a":
    a, b = T([[1, 2, 3], [4, 5, 6]]), T([[1, -1], [2, 3], [0.5, 4]], True)
    run(lambda: tc.matmul(a, b).sum().backward(), a=a, b=b)
elif row == "where":
    c, x, y = T([1.0, 0.0, 1.0]), T(A3), T(B3, True)
    run(lambda: tc.where(c, x, y).sum().backward(), c=c, x=x, y=y)
elif row == "cat":
    a, b, c = T(A3), T(B3, True), T(C3, True)
    run(lambda: tc.cat([a, b, c], 0).sum().backward(), a=a, b=b, c=c)
elif row == "nonleaf_no_grad":
    a, b = T(A3, True), T(B3, True)
    with tc.no_grad():
        c = a * 2.0
    run(lambda: (c * b).sum().backward(), a=a, b=b, c=c)
elif row == "nonleaf_frozen_inputs":
    a, b = T(A3), T(B3, True)
    c = a * 2.0
    run(lambda: (c * b).sum().backward(), a=a, b=b, c=c)
elif row == "nonleaf_setter":
    x, b = T(A3, True), T(B3, True)
    p = x.reshape([3])
    p.requires_grad = False
    run(lambda: (p * b).sum().backward(), x=x, p=p, b=b)
elif row == "detach_view":
    x, b = T(A3, True), T(B3, True)
    d = x.detach()
    run(lambda: (d * b).sum().backward(), x=x, d=d, b=b)
elif row == "alias_trained":
    a = T(A3, True)
    y = a
    run(lambda: (a + y).sum().backward(), a=a)
elif row == "view_trained":
    x, b = T(A3, True), T(B3, True)
    p = x.reshape([3])
    run(lambda: (p * b).sum().backward(), x=x, p=p, b=b)
elif row == "flip_frozen_then_unfrozen":
    a, b = T(A3), T(B3, True)
    y = (a * b).sum()
    a.requires_grad = True
    run(lambda: y.backward(), a=a, b=b)
elif row == "flip_active_then_frozen":
    a, b = T(A3, True), T(B3, True)
    y = (a * b).sum()
    a.requires_grad = False
    run(lambda: y.backward(), a=a, b=b)
elif row == "flip_nonleaf_active_then_frozen":
    x, b = T(A3, True), T(B3, True)
    p = x * 2.0
    y = (p * b).sum()
    p.requires_grad = False
    run(lambda: y.backward(), x=x, p=p, b=b)
elif row == "attach_frozen_slot":
    a, b = T(A3), T(B3, True)
    seen = {}
    def vjp(dy, need):
        seen["need"] = list(need)
        return (None, dy)
    y = tc.attach_vjp(T(C3), [a, b], vjp, name="eng9a")
    run(lambda: y.sum().backward(), a=a, b=b)
    rec["need"] = seen.get("need")
elif row == "attach_active_then_frozen":
    a, b = T(A3, True), T(B3, True)
    seen = {}
    def vjp(dy, need):
        seen["need"] = list(need)
        return (dy, dy)
    y = tc.attach_vjp(T(C3), [a, b], vjp, name="eng9a")
    a.requires_grad = False
    run(lambda: y.sum().backward(), a=a, b=b)
    rec["need"] = seen.get("need")
elif row == "attach_frozen_then_unfrozen":
    a, b = T(A3), T(B3, True)
    seen = {}
    def vjp(dy, need):
        seen["need"] = list(need)
        return tuple(dy if n else None for n in need)
    y = tc.attach_vjp(T(C3), [a, b], vjp, name="eng9a")
    a.requires_grad = True
    run(lambda: y.sum().backward(), a=a, b=b)
    rec["need"] = seen.get("need")
elif row == "checkpoint_nested":
    a, d, c = T(A3, True), T(B3), T(C3, True)
    seen = {"calls": 0}
    def fn(x, w):
        seen["calls"] += 1
        return x * w
    y = tc.checkpoint(fn, a, d)
    run(lambda: (y * c).sum().backward(), a=a, d=d, c=c)
    rec["fn_calls"] = seen["calls"]
elif row == "checkpoint_input_frozen_after_forward":
    a, b = T(A3, True), T(B3, True)
    y = tc.checkpoint(lambda x, w: x * w, a, b)
    a.requires_grad = False
    run(lambda: y.sum().backward(), a=a, b=b)
elif row == "thread_no_grad_cross":
    bar = threading.Barrier(2, timeout=30)
    seen = {}
    def holder():
        with tc.no_grad():
            seen["holder_in_no_grad"] = tc.is_grad_enabled()
            bar.wait()
            bar.wait()
    def observer():
        bar.wait()
        seen["observer"] = tc.is_grad_enabled()
        seen["observer_op_requires_grad"] = (T(A3, True) * 2.0).requires_grad
        bar.wait()
    ts = [threading.Thread(target=holder), threading.Thread(target=observer)]
    for t in ts: t.start()
    for t in ts: t.join(60)
    rec.update(seen)
    rec["main_after"] = tc.is_grad_enabled()
elif row == "thread_lost_update":
    bar = threading.Barrier(2, timeout=30)
    seen = {}
    def holder():
        with tc.no_grad():
            bar.wait()
            bar.wait()
        bar.wait()
    def setter():
        bar.wait()
        tc._C.set_grad_enabled(False)
        seen["setter_after_own_set"] = tc.is_grad_enabled()
        bar.wait()
        bar.wait()
        seen["setter_after_other_thread_exit"] = tc.is_grad_enabled()
    ts = [threading.Thread(target=holder), threading.Thread(target=setter)]
    for t in ts: t.start()
    for t in ts: t.join(60)
    rec.update(seen)
    rec["main_after"] = tc.is_grad_enabled()
elif row == "thread_checkpoint_forward":
    bar = threading.Barrier(2, timeout=30)
    seen = {}
    def fn(t):
        bar.wait()
        bar.wait()
        return t * 2.0
    def holder():
        seen["checkpoint_out_requires_grad"] = tc.checkpoint(fn, T(A3, True)).requires_grad
    def observer():
        bar.wait()
        seen["observer"] = tc.is_grad_enabled()
        bar.wait()
    ts = [threading.Thread(target=holder), threading.Thread(target=observer)]
    for t in ts: t.start()
    for t in ts: t.join(60)
    rec.update(seen)
elif row == "thread_checkpoint_replay":
    bar = threading.Barrier(2, timeout=30)
    seen = {"replays": 0}
    def fn(t):
        if tc.is_grad_enabled():
            seen["replays"] += 1
            bar.wait()
            bar.wait()
        return t * 2.0
    a = T(A3, True)
    y = tc.checkpoint(fn, a).sum()
    entered = threading.Event()
    def runner():
        entered.wait(30)
        y.backward()
    def observer():
        with tc.no_grad():
            seen["observer_entering"] = tc.is_grad_enabled()
            entered.set()
            bar.wait()
            seen["observer"] = tc.is_grad_enabled()
            bar.wait()
    to, tr = threading.Thread(target=observer), threading.Thread(target=runner)
    to.start(); tr.start(); tr.join(60); to.join(60)
    rec.update(seen)
    rec["a_grad"] = a.grad is not None
elif row == "thread_fresh":
    seen = {}
    def fresh(key):
        seen[key] = tc.is_grad_enabled()
    t = threading.Thread(target=fresh, args=("plain",)); t.start(); t.join(60)
    with tc.no_grad():
        t = threading.Thread(target=fresh, args=("started_inside_main_no_grad",)); t.start(); t.join(60)
        seen["main_inside_no_grad"] = tc.is_grad_enabled()
    def setter():
        tc._C.set_grad_enabled(False)
        seen["setter_own"] = tc.is_grad_enabled()
    t = threading.Thread(target=setter); t.start(); t.join(60)
    seen["main_after_thread_set_false"] = tc.is_grad_enabled()
    rec.update(seen)
elif row == "callback_no_grad_inside_vjp":
    x = T(A3, True)
    seen = {}
    def vjp(dy, need):
        with tc.no_grad():
            seen["inside"] = tc.is_grad_enabled()
        seen["after_block"] = tc.is_grad_enabled()
        return (dy,)
    tc.attach_vjp(T(B3), [x], vjp).sum().backward()
    rec.update(seen)
    rec["after_vjp"] = tc.is_grad_enabled()
    rec["x_grad"] = x.grad is not None
else:
    raise SystemExit("unknown row " + row)
print(json.dumps(rec), flush=True)
'''


@pytest.fixture(scope="module")
def stand_in(tmp_path_factory):
    cc = shutil.which("gcc") or shutil.which("cc")
    if not HIDDEN or cc is None or CUDA_INCLUDE is None:
        pytest.skip("stand-in rows run only with the GPU hidden, a C compiler and the CUDA headers")
    so = tmp_path_factory.mktemp("eng9a_fakert") / "eng8h_fakert.so"
    subprocess.run([cc, "-O1", "-fPIC", "-shared", "-I" + CUDA_INCLUDE, "-o", str(so), SRC], check=True, timeout=120)
    return str(so)


def run_row(stand_in, row):
    env = dict(os.environ, LD_PRELOAD=stand_in, PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, PKG_PARENT, row], env=env, capture_output=True,
                       text=True, timeout=300)
    markers = sorted({line.strip() for line in p.stderr.splitlines() if line.startswith(MARK)})
    out = os.environ.get("ENG9A_ROW_RECORD_DIR")
    rec = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 and p.stdout.strip() else None
    if out:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, row + ".json"), "w") as f:
            json.dump({"row": row, "exit": p.returncode, "markers": markers, "record": rec,
                       "stderr_tail": p.stderr[-1500:]}, f, indent=1)
    assert p.returncode == 0 and rec is not None, (row, p.returncode, p.stderr[-2000:])
    rec["markers"] = markers
    return rec


FROZEN = [
    ("add", {"a": False, "b": True}),
    ("mul", {"a": False, "b": True}),
    ("matmul_frozen_b", {"a": True, "b": False}),
    ("matmul_frozen_a", {"a": False, "b": True}),
    ("where", {"c": False, "x": False, "y": True}),
    ("cat", {"a": False, "b": True, "c": True}),
    ("nonleaf_no_grad", {"a": False, "b": True, "c": False}),
    ("nonleaf_frozen_inputs", {"a": False, "b": True, "c": False}),
    ("nonleaf_setter", {"x": False, "p": False, "b": True}),
    ("detach_view", {"x": False, "d": False, "b": True}),
    ("alias_trained", {"a": True}),
    ("view_trained", {"x": True, "p": False, "b": True}),
]
FLIPS = [
    ("flip_frozen_then_unfrozen", {"a": False, "b": True}),
    ("flip_active_then_frozen", {"a": False, "b": True}),
    ("flip_nonleaf_active_then_frozen", {"x": False, "p": False, "b": True}),
    ("attach_frozen_slot", {"a": False, "b": True}),
    ("attach_active_then_frozen", {"a": False, "b": True}),
    ("attach_frozen_then_unfrozen", {"a": False, "b": True}),
    ("checkpoint_input_frozen_after_forward", {"a": False, "b": True}),
]


@pytest.mark.parametrize("row,want", FROZEN, ids=[r for r, _ in FROZEN])
def test_frozen_operand_gets_no_gradient(stand_in, row, want):
    rec = run_row(stand_in, row)
    assert rec["outcome"] == "ok", rec
    assert rec["grad"] == want, rec


@pytest.mark.parametrize("row,want", FLIPS, ids=[r for r, _ in FLIPS])
def test_gradient_needs_active_edge_and_requires_grad_at_backward(stand_in, row, want):
    rec = run_row(stand_in, row)
    assert rec["outcome"] == "ok", rec
    assert rec["grad"] == want, rec
    if row == "attach_frozen_slot":
        assert rec["need"] == [False, True], rec
    if row == "attach_active_then_frozen":
        assert rec["need"] == [True, True], rec
    if row == "attach_frozen_then_unfrozen":
        assert rec["need"] == [False, True], rec


def test_checkpoint_inside_graph_gives_inputs_their_gradients(stand_in):
    rec = run_row(stand_in, "checkpoint_nested")
    assert rec["outcome"] == "ok" and rec["fn_calls"] == 2, rec
    assert rec["grad"]["a"] is True and rec["grad"]["c"] is True, rec
    assert rec["grad"]["d"] is False, rec


def test_no_grad_on_one_thread_leaves_another_thread_recording(stand_in):
    rec = run_row(stand_in, "thread_no_grad_cross")
    assert rec["holder_in_no_grad"] is False, rec
    assert rec["observer"] is True and rec["observer_op_requires_grad"] is True, rec
    assert rec["main_after"] is True, rec


def test_a_thread_keeps_its_own_setting_when_another_leaves_no_grad(stand_in):
    rec = run_row(stand_in, "thread_lost_update")
    assert rec["setter_after_own_set"] is False and rec["setter_after_other_thread_exit"] is False, rec
    assert rec["main_after"] is True, rec


def test_checkpoint_forward_mode_is_invisible_to_other_threads(stand_in):
    rec = run_row(stand_in, "thread_checkpoint_forward")
    assert rec["observer"] is True and rec["checkpoint_out_requires_grad"] is True, rec


def test_checkpoint_replay_mode_is_invisible_to_other_threads(stand_in):
    rec = run_row(stand_in, "thread_checkpoint_replay")
    assert rec["observer_entering"] is False and rec["observer"] is False, rec
    assert rec["replays"] == 1 and rec["a_grad"] is True, rec


def test_every_new_thread_starts_with_grad_enabled(stand_in):
    rec = run_row(stand_in, "thread_fresh")
    assert rec["plain"] is True and rec["started_inside_main_no_grad"] is True, rec
    assert rec["main_inside_no_grad"] is False and rec["setter_own"] is False, rec
    assert rec["main_after_thread_set_false"] is True, rec


def test_no_grad_inside_a_vjp_leaves_the_thread_mode_unchanged(stand_in):
    rec = run_row(stand_in, "callback_no_grad_inside_vjp")
    assert rec["inside"] is False and rec["after_block"] is False, rec
    assert rec["after_vjp"] is True and rec["x_grad"] is True, rec


def _gpu(values, rg=False):
    return tc.tensor(np.asarray(values, dtype=np.float32), requires_grad=rg)


GPU_ROWS = ["add", "mul", "matmul_frozen_b", "where", "cat", "flip_active_then_frozen", "checkpoint_nested"]


@pytest.mark.skipif(HIDDEN, reason="GPU-lane row: needs a visible GPU")
@pytest.mark.parametrize("row", GPU_ROWS)
def test_gpu_frozen_operand_gets_no_gradient_and_siblings_are_exact(row):
    a3, b3, c3 = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, -8.0, 9.0]
    if row == "add":
        a, b = _gpu(a3), _gpu(b3, True)
        (a + b).sum().backward()
        assert a.grad is None
        np.testing.assert_array_equal(b.grad.numpy(), np.ones(3, np.float32))
    elif row == "mul":
        a, b = _gpu(a3), _gpu(b3, True)
        (a * b).sum().backward()
        assert a.grad is None
        np.testing.assert_array_equal(b.grad.numpy(), np.asarray(a3, np.float32))
    elif row == "matmul_frozen_b":
        an = np.asarray([[1, 2, 3], [4, 5, 6]], np.float32)
        bn = np.asarray([[1, -1], [2, 3], [0.5, 4]], np.float32)
        a, b = _gpu(an, True), _gpu(bn)
        tc.matmul(a, b).sum().backward()
        assert b.grad is None
        np.testing.assert_allclose(a.grad.numpy(), np.ones((2, 2), np.float32) @ bn.T, rtol=1e-6)
    elif row == "where":
        c, x, y = _gpu([1.0, 0.0, 1.0]), _gpu(a3), _gpu(b3, True)
        tc.where(c, x, y).sum().backward()
        assert x.grad is None and c.grad is None
        np.testing.assert_array_equal(y.grad.numpy(), np.asarray([0.0, 1.0, 0.0], np.float32))
    elif row == "cat":
        a, b, c = _gpu(a3), _gpu(b3, True), _gpu(c3, True)
        (tc.cat([a, b, c], 0) * _gpu(list(range(1, 10)))).sum().backward()
        assert a.grad is None
        np.testing.assert_array_equal(b.grad.numpy(), np.asarray([4, 5, 6], np.float32))
        np.testing.assert_array_equal(c.grad.numpy(), np.asarray([7, 8, 9], np.float32))
    elif row == "flip_active_then_frozen":
        a, b = _gpu(a3, True), _gpu(b3, True)
        y = (a * b).sum()
        a.requires_grad = False
        y.backward()
        assert a.grad is None
        np.testing.assert_array_equal(b.grad.numpy(), np.asarray(a3, np.float32))
    elif row == "checkpoint_nested":
        a, d, c = _gpu(a3, True), _gpu(b3), _gpu(c3, True)
        (tc.checkpoint(lambda x, w: x * w, a, d) * c).sum().backward()
        assert d.grad is None
        np.testing.assert_array_equal(a.grad.numpy(), np.asarray(b3, np.float32) * np.asarray(c3, np.float32))
        np.testing.assert_array_equal(c.grad.numpy(), np.asarray(a3, np.float32) * np.asarray(b3, np.float32))
