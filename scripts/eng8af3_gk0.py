"""ENG8A-F3 GK0: reproduce ENG8A-REV3's F01, F02 and F05 on a build's package, GPU hidden.

  python3 -B -P scripts/eng8af3_gk0.py <arm G|H> <out.json>

- f01_host: the R-G2 row (test_gg4_rg2_masked_pv_weights_grad, from tensor_cuda/tests/test_eng8a_gpu.py) executed on host
  arithmetic. The arm's own functional.py (_masked_pv, _pv_hiding) and the test's composed_rows reference run against a
  small numpy reverse-mode engine whose per-op backward rules transcribe tensor_cuda/src/ops.cpp (slice -> pad_into, cat
  -> split, matmul -> g @ B^T and A^T @ g, where -> where(c, g, 0) / where(c, 0, g), reshape, sum -> ones). nan_to_num's
  backward is the arm's rule, read from the arm's own ops.cpp text: "identity" (Build G, ops.cpp:251-255) or "isfinite"
  (R-K1: g where the input was finite, 0 elsewhere). Recorded: both value and weights gradients, the hidden-key values
  and uint32 bits, and whether the row's grads_equal assertion holds.
- f02_<arg>_<kind>: an np.int64 subclass whose __index__ is None ("none") or raises ("raises") in each causal_pv
  position, under the stand-in runtime (tests/support/eng8_fakert.c): exception type and text, CUDA call count, slot.
- f05_manual_child: TC_OP_TIMING=1, a checkpoint replay callback opens a manual bp timer (bp_begin) and raises; the
  unwinding scopes drop. An event-tracking interposer (AUX_EV) counts cudaEventCreate / cudaEventDestroy per created
  handle. Recorded: destroy calls and successes on the child's two events, the slot, then later timers opened until
  one reuses the child's token or three are open, and what bp_end(child token) does with a later timer on top.

Prior art: reverse-mode accumulation (Linnainmaa, 1970) for the host engine; PyTorch's nan_to_num derivative
(grad * isfinite(self), derivatives.yaml) for the "isfinite" rule; LD_PRELOAD interposition (ENG3/ENG5/ENG8 stand-ins,
this repo) and dlsym(RTLD_NEXT) forwarding (glibc) for AUX_EV; scripts/eng8af2_gg0.py (ENG8A-F2). No other prior art
known to me.
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = "/tmp/eng8af3_tmp/gk0"
FAKERT = os.path.join(ROOT, "tensor_cuda/tests/support/eng8_fakert.c")
INC = "/usr/local/cuda-12.6/include"
GPU_TEST = os.path.join(ROOT, "tensor_cuda/tests/test_eng8a_gpu.py")

AUX_BP = r'''// ENG8A-F2 row support: bp::sample's memory queries, answered on the host (no device).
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

AUX_EV = r'''// ENG8A-F3 row support: count cudaEventCreate / cudaEventDestroy per created handle, then forward (RTLD_NEXT).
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

CHILD = r'''
import ctypes, json, os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
L = ctypes.CDLL(None)
for n in ("eng8_calls", "eng8_injected"):
    getattr(L, n).restype = ctypes.c_ulong
L.cudaPeekAtLastError.restype = ctypes.c_int
case = sys.argv[2]
rec = {"case": case, "module": os.path.realpath(tc._C.__file__)}

def T(shape):
    return tc._C.tensor(np.random.default_rng(20261215).standard_normal(shape).astype(np.float32), "cuda", False)

def step(name, fn):
    L.eng8_reset()
    try:
        r = fn(); rec[name] = {"outcome": "ok", "returned": None if r is None else str(r)}
    except BaseException as e:
        rec[name] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)[:300],
                     "cause": None if e.__cause__ is None else type(e.__cause__).__name__}
    rec[name]["slot_after"] = L.cudaPeekAtLastError()
    rec[name]["calls"] = L.eng8_calls()

if case.startswith("f02_"):
    arg, kind = case[4:].rsplit("_", 1)
    class Scalar(np.int64):
        pass
    if kind == "none":
        Scalar.__index__ = None
    else:
        def bad(self):
            raise RuntimeError("eng8af3 index refusal")
        Scalar.__index__ = bad
    w, v = T((1, 1, 8, 6)), T((1, 1, 6, 4))
    kw = dict(chunk_rows=4, first_query=0, window=0)
    kw[arg] = Scalar(4)
    rec["passes_type_gate"] = isinstance(kw[arg], (int, np.integer)) and not isinstance(kw[arg], (bool, np.timedelta64))
    step("call", lambda: tc.causal_pv(w, v, **kw))
elif case == "f05_manual_child":
    for n in ("eng8af3_ev_created", "eng8af3_ev_calls", "eng8af3_ev_ok"):
        getattr(L, n).restype = ctypes.c_int
    L.eng8af3_ev_calls.argtypes = [ctypes.c_int]
    L.eng8af3_ev_ok.argtypes = [ctypes.c_int]
    tc._C.bp_configure(True)
    x = tc._C.tensor(np.ones((4,), np.float32), "cuda", True)
    seen, child = [], {}
    def fn(t):
        seen.append(1)
        if len(seen) == 2:
            before = L.eng8af3_ev_created()
            child["token"] = tc._C.bp_begin("eng8af3_child")
            child["events"] = list(range(before, L.eng8af3_ev_created()))
            raise ValueError("eng8af3 replay refusal")
        return t + t
    s = tc.checkpoint(fn, x).sum()
    step("call", lambda: s.backward())
    rec["child_token"] = child.get("token")
    rec["child_events"] = [{"created_index": i, "destroy_calls": L.eng8af3_ev_calls(i), "destroyed_ok": L.eng8af3_ev_ok(i)}
                           for i in child.get("events", [])]
    rec["bp_rows_after_unwind"] = [r["name"] for r in tc._C.bp_rows()]
    later = []
    for k in range(3):
        later.append(tc._C.bp_begin(f"eng8af3_later{k}"))
        if later[-1] == child.get("token"):
            break
    rec["later_tokens"] = later
    rec["later_reuses_child_token"] = child.get("token") in later
    step("end_child_token", lambda: tc._C.bp_end(child["token"]))
    rec["end_child_token"]["closed_a_later_timer"] = rec["end_child_token"]["outcome"] == "ok"
    still_open = later[:-1] if rec["end_child_token"]["outcome"] == "ok" else later
    step("close_later", lambda: [tc._C.bp_end(t) for t in reversed(still_open)])
    rec["bp_rows_final"] = [r["name"] for r in tc._C.bp_rows()]
    step("configure_off", lambda: tc._C.bp_configure(False))
print("ENG8AF3GK0 " + json.dumps(rec), flush=True)
'''

F02_CASES = [f"f02_{a}_{k}" for a in ("chunk_rows", "first_query", "window") for k in ("none", "raises")]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


class HT:
    """Host tensor with a reverse-mode tape (numpy float32)."""

    def __init__(self, data, requires_grad=False, parents=()):
        self.a = np.asarray(data, np.float32)
        self.requires_grad = bool(requires_grad)
        self.parents = list(parents)
        self.grad = None
        self.device = "cuda"

    @property
    def shape(self):
        return list(self.a.shape)

    @property
    def ndim(self):
        return self.a.ndim

    @property
    def dtype(self):
        return "float32"

    def numpy(self):
        return self.a.copy()

    def detach(self):
        return HT(self.a.copy())

    def _op(self, out, parents):
        live = [(p, fn) for p, fn in parents if p.requires_grad]
        return HT(out, bool(live), live)

    def slice(self, dim, start, length):
        d = dim % self.ndim
        idx = [slice(None)] * self.ndim
        idx[d] = slice(start, start + length)
        shape = self.a.shape

        def back(g):
            z = np.zeros(shape, np.float32)
            z[tuple(idx)] = g
            return z
        return self._op(self.a[tuple(idx)], [(self, back)])

    def reshape(self, shape):
        old = self.a.shape
        return self._op(self.a.reshape(shape), [(self, lambda g: g.reshape(old))])

    def sum(self):
        shape = self.a.shape
        return self._op(np.array(self.a.sum(dtype=np.float32), np.float32),
                        [(self, lambda g: np.broadcast_to(g, shape).astype(np.float32))])

    def nan_to_num(self, nan, pinf, ninf):
        out = np.where(np.isnan(self.a), nan, np.where(np.isposinf(self.a), pinf,
                                                       np.where(np.isneginf(self.a), ninf, self.a))).astype(np.float32)
        a = self.a
        if RULE["nan_to_num"] == "identity":
            back = lambda g: g
        else:
            back = lambda g: np.where(np.isfinite(a), g, np.float32(0)).astype(np.float32)
        return self._op(out, [(self, back)])

    def backward(self):
        order, seen = [], set()

        def visit(t):
            if id(t) in seen:
                return
            seen.add(id(t))
            for p, _ in t.parents:
                visit(p)
            order.append(t)
        visit(self)
        grads = {id(self): np.ones_like(self.a)}
        for t in reversed(order):
            g = grads.get(id(t))
            if g is None:
                continue
            if not t.parents:
                t.grad = HT(g if t.grad is None else t.grad.a + g)
                continue
            for p, fn in t.parents:
                gp = np.asarray(fn(g), np.float32)
                grads[id(p)] = gp if id(p) not in grads else (grads[id(p)] + gp).astype(np.float32)


RULE = {"nan_to_num": "identity"}


def _unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, n in enumerate(shape):
        if n == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g.astype(np.float32)


def host_tc():
    import types

    def cat(ts, dim=0):
        d = dim % ts[0].ndim
        sizes = np.cumsum([t.a.shape[d] for t in ts])[:-1]

        def mk(i):
            def back(g):
                return np.split(g, sizes, axis=d)[i]
            return back
        out = np.concatenate([t.a for t in ts], axis=d)
        live = [(t, mk(i)) for i, t in enumerate(ts) if t.requires_grad]
        return HT(out, bool(live), live)

    def matmul(a, b):
        out = np.matmul(a.a, b.a).astype(np.float32)
        live = []
        if a.requires_grad:
            live.append((a, lambda g: _unbroadcast(np.matmul(g, np.swapaxes(b.a, -1, -2)), a.a.shape)))
        if b.requires_grad:
            live.append((b, lambda g: _unbroadcast(np.matmul(np.swapaxes(a.a, -1, -2), g), b.a.shape)))
        return HT(out, bool(live), live)

    def where(c, x, y):
        cond = np.broadcast_to(c.a != 0, np.broadcast_shapes(c.a.shape, x.a.shape, y.a.shape))
        out = np.where(cond, x.a, y.a).astype(np.float32)
        live = []
        if x.requires_grad:
            live.append((x, lambda g: _unbroadcast(np.where(cond, g, np.float32(0)), x.a.shape)))
        if y.requires_grad:
            live.append((y, lambda g: _unbroadcast(np.where(cond, np.float32(0), g), y.a.shape)))
        return HT(out, bool(live), live)

    def tensor(a, device="cuda", dtype=None, requires_grad=False):
        return HT(np.asarray(a, np.float32), requires_grad)

    def nonfinite_value_keys(w, v):
        return [j for j in range(v.a.shape[-2]) if not np.isfinite(np.take(v.a, j, axis=-2)).all()]

    return types.SimpleNamespace(Tensor=HT, cat=cat, matmul=matmul, where=where, tensor=tensor,
                                 is_grad_enabled=lambda: True,
                                 _C=types.SimpleNamespace(_nonfinite_value_keys=nonfinite_value_keys))


def f01_host(arm, pkg):
    receipt = json.load(open(os.path.join(ROOT, BUILD_RECEIPT[arm])))
    ops_path = os.path.join(receipt["source_tree"], "src/ops.cpp")
    if sha(ops_path) != receipt["sources"]["tensor_cuda/src/ops.cpp"]:
        raise SystemExit(f"REFUSED: {ops_path} differs from the arm's build receipt")
    ops = open(ops_path).read()
    body = ops[ops.index("Tensor nan_to_num("):ops.index("Tensor reciprocal(")]
    rule = "identity" if "a.v->accumulate_grad(g);" in body else "isfinite" if "U_ISFINITE" in body else "unknown"
    RULE["nan_to_num"] = rule
    sys.path.insert(0, pkg)
    os.environ["CUDA_VISIBLE_DEVICES"] = "99"
    from tensor_cuda import functional as F
    assert os.path.realpath(F.__file__) == os.path.realpath(os.path.join(pkg, "tensor_cuda", "functional.py"))
    spec = importlib.util.spec_from_file_location("eng8af3_gpu_rows", GPU_TEST)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fake = host_tc()
    real_tc_F, real_tc_mod = F.tc, mod.tc
    got = {}
    real_masked = F._masked_pv

    def masked(w, v, m, c, r):
        out = real_masked(w, v, m, c, r)
        got["w"], got["v"] = w, v
        return out
    real_composed = mod.composed_rows

    def composed(w, v, h):
        out = real_composed(w, v, h)
        got["w_ref"], got["v_ref"] = w, v
        return out
    F.tc, mod.tc, F._masked_pv, mod.composed_rows = fake, fake, masked, composed
    try:
        try:
            mod.test_gg4_rg2_masked_pv_weights_grad()
            row = {"outcome": "passed"}
        except AssertionError as e:
            row = {"outcome": "assertion", "message": str(e)[:300]}
    finally:
        F.tc, mod.tc, F._masked_pv, mod.composed_rows = real_tc_F, real_tc_mod, real_masked, real_composed
    gv, rv = got["v"].grad.a, got["v_ref"].grad.a
    gw, rw = got["w"].grad.a, got["w_ref"].grad.a
    keys = {}
    for j in (2, 6):
        keys[str(j)] = {"value_grad_path": gv[0, 0, j].tolist(), "value_grad_reference": rv[0, 0, j].tolist(),
                        "bits_path": [hex(int(x)) for x in gv[0, 0, j].view(np.uint32)],
                        "bits_reference": [hex(int(x)) for x in rv[0, 0, j].view(np.uint32)],
                        "column_weights": got["w"].a[0, 0, :, j].tolist()}
    dv_diff = np.argwhere(gv.view(np.uint32) != rv.view(np.uint32))
    dw_diff = np.argwhere(gw.view(np.uint32) != rw.view(np.uint32))
    return {"nan_to_num_backward_rule": rule, "rule_source": "the arm's ops.cpp nan_to_num body", "row": row,
            "hidden_keys": keys, "value_grad_differing_keys": sorted({int(i[2]) for i in dv_diff}),
            "value_grad_differing_elements": int(len(dv_diff)), "weights_grad_differing_elements": int(len(dw_diff)),
            "weights_grad_path": gw.tolist(), "weights_grad_reference": rw.tolist(),
            "value_grad_path": gv.tolist(), "value_grad_reference": rv.tolist()}


BUILD_RECEIPT = {"G": "artifacts/eng8a_f2/build/BUILD_G.json", "H": "artifacts/eng8a_f3/build/BUILD_H.json"}


def compile_libs():
    os.makedirs(TMP, exist_ok=True)
    fake = os.path.join(TMP, "eng8_fakert.so")
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I" + INC, "-o", fake, FAKERT], check=True, timeout=120)
    libs = []
    for name, src, cc in (("aux_bp", AUX_BP, ["g++", "-std=c++17"]), ("aux_ev", AUX_EV, ["gcc"])):
        path = os.path.join(TMP, name + (".cpp" if cc[0] == "g++" else ".c"))
        with open(path, "w") as f:
            f.write(src)
        so = os.path.join(TMP, f"eng8af3_{name}.so")
        subprocess.run(cc + ["-O1", "-fPIC", "-shared", "-I" + INC, "-o", so, path, "-ldl"], check=True, timeout=120)
        libs.append(so)
    return fake, libs[0], libs[1]


def main():
    arm, out = sys.argv[1], sys.argv[2]
    pkg = os.path.join(ROOT, f"tensor_cuda/build-eng8a/{arm}/pkg")
    receipt = json.load(open(os.path.join(ROOT, BUILD_RECEIPT[arm])))
    so = os.path.join(pkg, "tensor_cuda", "_tensor_cuda.cpython-312-x86_64-linux-gnu.so")
    if sha(so) != receipt["module_sha256"]:
        raise SystemExit(f"REFUSED: {so} differs from its build receipt")
    fake, aux_bp, aux_ev = compile_libs()
    res = {"arm": arm, "pkg": pkg, "module_sha256": sha(so),
           "functional_sha256": sha(os.path.join(pkg, "tensor_cuda", "functional.py")),
           "fakert_source_sha256": sha(FAKERT), "aux_bp_source_sha256": hashlib.sha256(AUX_BP.encode()).hexdigest(),
           "aux_ev_source_sha256": hashlib.sha256(AUX_EV.encode()).hexdigest(),
           "child_sha256": hashlib.sha256(CHILD.encode()).hexdigest(), "gpu_test_sha256": sha(GPU_TEST), "cases": {}}
    for case in F02_CASES + ["f05_manual_child"]:
        env = dict(os.environ, LD_PRELOAD=":".join([aux_ev, aux_bp, fake]), CUDA_VISIBLE_DEVICES="99",
                   PYTHONDONTWRITEBYTECODE="1", TMPDIR="/tmp/eng8af3_tmp", TC_APA_SP="1")
        if case.startswith("f05_"):
            env["TC_OP_TIMING"] = "1"
        p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, pkg, case], env=env, capture_output=True, text=True,
                           timeout=300)
        lines = [l for l in p.stdout.splitlines() if l.startswith("ENG8AF3GK0 ")]
        rec = json.loads(lines[-1][11:]) if lines else {}
        rec["child_exit"] = p.returncode
        rec["child_record_present"] = bool(lines)
        rec["stderr_tail"] = p.stderr[-600:]
        res["cases"][case] = rec
        print(case, "exit", p.returncode, json.dumps({k: rec.get(k) for k in ("call", "child_events", "later_tokens",
                                                                             "child_token", "end_child_token")
                                                      if k in rec})[:400], flush=True)
    res["cases"]["f01_host"] = f01_host(arm, pkg)
    h = res["cases"]["f01_host"]
    print("f01_host rule", h["nan_to_num_backward_rule"], h["row"], "dV differing keys", h["value_grad_differing_keys"],
          {k: (v["value_grad_path"][0], v["value_grad_reference"][0]) for k, v in h["hidden_keys"].items()}, flush=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
