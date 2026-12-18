"""ENG8A-F4 copy of scripts/eng8af3_host_proof.py (lines gl0_H, gl1v_G, gl3_I and mut_mL1; the nan_to_num entry wrapper
extended to the GL3 rows and a fill_ entry wrapper added; a host engine with an aliasing store drives the GL3 rows end to
end under each backward rule; the verdict rows drive eng8af4_gpu_verdict.py). L79 host proof and L48 post-device drive,
GPU hidden.

  python3 -B -P scripts/eng8af4_host_proof.py      -> artifacts/eng8a_f4/HOST_PROOF.json

Rows:
- step rows: every GPU row a staged line runs (gl0_H on Build H; gl1v_G on Build G; gl3_I on Build I; mut_mL1 on the mL1
  package) is called directly from tensor_cuda/tests/test_eng8a_gpu.py in a child under the runtime stand-in, with the
  entry points wrapped to assert their preconditions before the call: Tensor.nan_to_num, Tensor.fill_ (the write goes
  through a detached alias sharing the nan_to_num input's storage), F._masked_pv, tc.causal_pv, scaled dot product
  attention, apa_gemm_selective_attention. Each row stops at its first GPU-only result (the stand-in runs no kernels),
  which is recorded.
- host_rows: the GL3 in-place and rank rows and F3's GK3 rows run end to end on this script's numpy reverse-mode engine,
  whose detach() shares storage with its source and whose fill_ writes it in place, with nan_to_num's backward as Build
  I's (mask taken at forward time), as Build H's / mL1's (isfinite of the storage read at backward time), as Build G's
  (identity) and as mL2's (forward mask, select refused above rank 8): every post-device assertion of those rows executes
  on constructed results.
- helper rows: the test module's bits(), informative() and dyadic() on constructed arrays.
- verdict rows: scripts/eng8af4_gpu_verdict.py on a constructed passing set and a constructed failing set.

Prior art: scripts/eng8af3_host_proof.py (ENG8A-F3; ENG5/ENG6/ENG8-A host proofs, this repo); reverse-mode accumulation
(Linnainmaa, 1970) for the host engine; PyTorch's nan_to_num derivative (derivatives.yaml) for the rules. No other prior
art known to me.
"""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = "/tmp/eng8af4_tmp/host_proof"
STANDIN_SRC = os.path.join(ROOT, "tensor_cuda/tests/support/eng8_fakert.c")
_STEP = open(os.path.join(ROOT, "scripts/eng8af4_gpu_step.py")).read()
_ROWS = {}
exec(_STEP[_STEP.index("GF4 = ("):_STEP.index("RECEIPT = {")], {}, _ROWS)
GF4, GA4, GA4_REC, GA5, RG2, NTN, INPLACE, HIGH, LINES = (
    _ROWS[k] for k in ("GF4", "GA4", "GA4_REC", "GA5", "RG2", "NTN", "INPLACE", "HIGH", "LINES"))

CHILD = r'''
import importlib.util, json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
from tensor_cuda import functional as F
spec = importlib.util.spec_from_file_location("gpu_rows", sys.argv[2])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
row = sys.argv[3]
rec = {"row": row, "entries": [], "patterns": []}
def check(name, ok, detail):
    rec["entries"].append({"entry": name, "preconditions_hold": bool(ok), "detail": detail})
    assert ok, (name, detail)
real_pv, real_sdpa, real_sel, real_hide, real_mpv = tc.causal_pv, F.scaled_dot_product_attention, tc.apa_gemm_selective_attention, F._pv_hiding, F._masked_pv
def mpv(w, v, attn_mask, is_causal, query_rows):
    pats = None
    if isinstance(attn_mask, tc.Tensor):
        ks = keys(w, v)
        m = np.asarray(attn_mask.numpy(), np.float32)
        if ks:
            hid = np.broadcast_to(m[..., ks] == -np.inf, tuple(w.shape[:-1]) + (len(ks),)).reshape(-1, len(ks))
            pats = int(np.unique(hid, axis=0).shape[0])
    rec["mask_host_patterns"] = pats
    ok = (not row.startswith("test_gg4_rg2") or (pats or 0) >= 2) and (w.ndim >= 2 and w.dtype == v.dtype and w.shape[-1] == v.shape[-2] and isinstance(query_rows, int)
          and (is_causal or query_rows == w.shape[-2]) and (not isinstance(attn_mask, tc.Tensor) or
          np.broadcast_shapes(tuple(attn_mask.shape), tuple(w.shape)) == tuple(w.shape)) and w.requires_grad == v.requires_grad)
    check("_masked_pv", ok, {"w": list(w.shape), "v": list(v.shape), "mask": None if not isinstance(attn_mask, tc.Tensor) else list(attn_mask.shape), "is_causal": is_causal, "query_rows": query_rows, "requires_grad": [w.requires_grad, v.requires_grad], "mask_host_patterns": pats})
    return real_mpv(w, v, attn_mask, is_causal, query_rows)
def pv(w, v, *, chunk_rows, first_query, window=0):
    ok = (w.ndim >= 2 and w.ndim <= 8 and v.ndim <= 8 and w.shape[-2] % chunk_rows == 0 and -2**63 <= first_query < 2**63
          and 0 <= window < 2**63 and w.dtype == v.dtype == "float32" and w.shape[-1] == v.shape[-2])
    check("causal_pv", ok, {"w": list(w.shape), "v": list(v.shape), "chunk_rows": chunk_rows, "first_query": str(first_query), "window": window})
    return real_pv(w, v, chunk_rows=chunk_rows, first_query=first_query, window=window)
def sdpa(q, k, v, attn_mask=None, is_causal=False, scale=None):
    L, S = q.shape[-2], k.shape[-2]
    ok = q.ndim == k.ndim == v.ndim == 4 and q.dtype == k.dtype == v.dtype and (not is_causal or S >= L)
    if attn_mask is not None:
        ok = ok and np.broadcast_shapes(tuple(attn_mask.shape), tuple(q.shape[:-2]) + (L, S)) is not None
    check("scaled_dot_product_attention", ok, {"q": list(q.shape), "k": list(k.shape), "mask": None if attn_mask is None else list(attn_mask.shape), "is_causal": is_causal})
    return real_sdpa(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale)
def sel(q, k, v, scale, zthr, is_causal=False, *, Lq=0, row0=0, window=0):
    L, S = q.shape[2], k.shape[2]
    full = Lq if Lq > 0 else L
    ok = q.dtype == k.dtype == v.dtype == "bfloat16" and q.shape[3] % 4 == 0 and (not is_causal or (S >= full and row0 >= 0 and row0 + L <= full))
    check("apa_gemm_selective_attention", ok, {"q": list(q.shape), "k": list(k.shape), "Lq": Lq, "row0": row0, "first": S - full + row0})
    return real_sel(q, k, v, scale, zthr, is_causal, Lq=Lq, row0=row0, window=window)
def keys(w, v):
    host = np.asarray(v.numpy(), np.float32)
    return [j for j in range(host.shape[-2]) if not np.isfinite(np.take(host, j, axis=-2)).all()]
def hide(w, v, ks, hidden):
    lead = tuple(w.shape[:-2]); rows = w.shape[-2]
    flat = np.broadcast_to(hidden, lead + (rows, len(ks))).reshape(-1, len(ks))
    rec["patterns"].append({"keys": list(ks), "distinct_patterns": int(np.unique(flat, axis=0).shape[0])})
    return real_hide(w, v, ks, hidden)
tc.causal_pv, F.scaled_dot_product_attention, tc.apa_gemm_selective_attention = pv, sdpa, sel
tc._C._nonfinite_value_keys, F._pv_hiding, F._masked_pv = keys, hide, mpv
real_ntn, real_fill = tc.Tensor.nan_to_num, tc.Tensor.fill_
def ntn(self, nan=0.0, pinf=1e30, ninf=-1e30):
    host = None
    if self.dtype in ("float32", "float16"):
        host = np.asarray(self.numpy(), np.float32)
    ok = self.dtype in ("float32", "float16", "bfloat16") and all(isinstance(x, float) for x in (nan, pinf, ninf))
    if row.startswith("test_gk3_"):
        ok = ok and self.requires_grad and self.ndim == 2 and (host is None or (
            np.isnan(host).any() and np.isposinf(host).any() and np.isneginf(host).any() and np.isfinite(host).any()))
    elif row.startswith("test_gl3_nan_to_num_grad_after_inplace_write"):
        ok = ok and self.requires_grad and self.ndim == 1 and (nan, pinf, ninf) == (0.0, 1e30, -1e30) and (
            host is None or (np.isnan(host).any() and np.isposinf(host).any() and np.isneginf(host).any()
                             and np.isfinite(host).any()))
        rec["ntn_input_ptr"] = self.data_ptr()
    elif row.startswith("test_gl3_nan_to_num_grad_high_rank"):
        one = row.endswith("[rank9_one]")
        ok = ok and self.requires_grad and self.dtype == "float32" and self.ndim == (10 if "rank10" in row else 9) and (
            np.isfinite(host).all() and host.size == 1 if one else
            np.isnan(host).any() and np.isposinf(host).any() and np.isfinite(host).any())
    else:
        ok = ok and (nan, pinf, ninf) == (0., 0., 0.) and (host is None or not np.isfinite(host).all())
    check("Tensor.nan_to_num", ok, {"dtype": self.dtype, "shape": list(self.shape), "requires_grad": self.requires_grad,
          "replacements": [nan, pinf, ninf], "host_input_checked": host is not None,
          "host_nonfinite": None if host is None else int((~np.isfinite(host)).sum())})
    return real_ntn(self, nan, pinf, ninf)
def fill(self, value):
    ok = (row.startswith("test_gl3_nan_to_num_grad_after_inplace_write") and not self.requires_grad
          and self.data_ptr() == rec.get("ntn_input_ptr") and (value == float("inf") or value == 3.0))
    check("Tensor.fill_ (detached alias of the nan_to_num input)", ok, {"value": value, "dtype": self.dtype,
          "shares_input_storage": self.data_ptr() == rec.get("ntn_input_ptr")})
    return real_fill(self, value)
tc.Tensor.nan_to_num = ntn
tc.Tensor.fill_ = fill
fn = getattr(mod, row.split("[")[0])
params = json.loads(sys.argv[4])
try:
    fn(**params); rec["stop"] = {"outcome": "completed"}
except AssertionError as e:
    rec["stop"] = {"outcome": "assertion", "message": str(e)[:300]}
except Exception as e:
    rec["stop"] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)[:300]}
rec["params"] = {k: str(v) for k, v in params.items()}
print("ENG8AF4HP " + json.dumps(rec), flush=True)
'''


def params_of(row):
    if "[" not in row:
        return {}
    name, raw = row[:-1].split("[", 1)
    if name == "test_gf4_f01_extreme_first_query":
        f, w = raw.rsplit("-", 1)
        return {"first": int(f), "window": int(w)}
    if name == "test_gf4_f02_causal_rows_from_query":
        lq, d = raw.split("-")
        return {"lq": int(lq), "dtype": d}
    if name == "test_gf4_cpp_causal_pv_first_bounds":
        return {"end": raw}
    if name == "test_ga4_finite_v_record":
        c, d = raw.rsplit("-", 1)
        return {"case": c, "dtype": d}
    if name == "test_ga5_causal_pv_rows":
        return {"window": int(raw)}
    if name == "test_gl3_nan_to_num_grad_after_inplace_write":
        w, d = raw.split("-")
        return {"write": w, "dtype": d}
    if name == "test_gl3_nan_to_num_grad_high_rank":
        return {"case": raw}
    return {"dtype": raw}


def build_standin():
    os.makedirs(TMP, exist_ok=True)
    so = os.path.join(TMP, "fakert.so")
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I/usr/local/cuda-12.6/include", "-o", so, STANDIN_SRC], check=True,
                   timeout=120)
    return so


def pkg_of(arm):
    if arm == "mL1":
        return json.load(open(os.path.join(ROOT, "artifacts/eng8a_f4/MUTANT_RESULTS.json")))["mutants"]["mL1"]["build"]["pkg"]
    return os.path.join(ROOT, f"tensor_cuda/build-eng8a/{arm}/pkg")


def step_rows(so):
    out = []
    test = os.path.join(ROOT, "tensor_cuda/tests/test_eng8a_gpu.py")
    plan = [(line, arm, r) for line, (arm, rows) in LINES.items() for r in rows]
    for line, arm, row in plan:
        env = dict(os.environ, LD_PRELOAD=so, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1", TMPDIR=TMP)
        env.pop("ENG8A_ROW_RECORD_DIR", None)
        p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, pkg_of(arm), test, row, json.dumps(params_of(row))],
                           env=env, capture_output=True, text=True, timeout=300)
        lines = [l for l in p.stdout.splitlines() if l.startswith("ENG8AF4HP ")]
        rec = json.loads(lines[-1][10:]) if lines else {"row": row, "child_error": p.returncode,
                                                        "stderr_tail": p.stderr[-1200:]}
        rec["line"], rec["arm"] = line, arm
        rec["entries_ok"] = bool(rec.get("entries")) and all(e["preconditions_hold"] for e in rec["entries"])
        out.append(rec)
        print(line, arm, row, rec.get("entries_ok"), (rec.get("stop") or {}).get("message", "")[:90], flush=True)
    return out


class HT:
    """Host tensor with a reverse-mode tape over a shared, writable store (numpy float32)."""

    RULE = "forward_mask"

    def __init__(self, data=None, requires_grad=False, parents=(), store=None):
        self.s = store if store is not None else {"a": np.array(data, np.float32)}
        self.requires_grad = bool(requires_grad)
        self.parents = list(parents)
        self.grad = None

    @property
    def a(self):
        return self.s["a"]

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
        return HT(store=self.s)

    def fill_(self, value):
        self.s["a"][...] = value
        return self

    def _op(self, out, parents):
        live = [(p, fn) for p, fn in parents if p.requires_grad]
        return HT(out, bool(live), live)

    def __mul__(self, other):
        x, o = self.a.copy(), other.a.copy()
        return self._op((x * o).astype(np.float32), [(self, lambda g: (g * o).astype(np.float32)),
                                                     (other, lambda g: (g * x).astype(np.float32))])

    def sum(self):
        shape = self.a.shape
        return self._op(np.array(self.a.sum(dtype=np.float32), np.float32),
                        [(self, lambda g: np.broadcast_to(g, shape).astype(np.float32))])

    def reshape(self, shape):
        old = self.a.shape
        return self._op(self.a.reshape(shape), [(self, lambda g: g.reshape(old))])

    def nan_to_num(self, nan=0.0, pinf=1e30, ninf=-1e30):
        a = self.a
        out = np.where(np.isnan(a), nan, np.where(np.isposinf(a), pinf, np.where(np.isneginf(a), ninf, a))).astype(np.float32)
        rule, store, mask, nd = HT.RULE, self.s, np.isfinite(a).copy(), a.ndim
        if rule == "identity":
            back = lambda g: g
        elif rule == "backward_read":
            back = lambda g: np.where(np.isfinite(store["a"]), g, np.float32(0)).astype(np.float32)
        else:
            def back(g):
                if rule == "rank_limited" and nd > 8:
                    raise RuntimeError(f"where: rank {nd} exceeds TC_MAX_DIMS=8")
                return np.where(mask, g, np.float32(0)).astype(np.float32)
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


class HostTC:
    Tensor = HT

    @staticmethod
    def tensor(a, device="cuda", dtype=None, requires_grad=False):
        return HT(np.asarray(a, np.float32), requires_grad)


def host_rows():
    import importlib.util
    sys.path.insert(0, os.path.join(ROOT, "tensor_cuda/build-eng8a/I/pkg"))
    os.environ["CUDA_VISIBLE_DEVICES"] = "99"
    spec = importlib.util.spec_from_file_location("gpu_rows_engine", os.path.join(ROOT, "tensor_cuda/tests/test_eng8a_gpu.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    real = (mod.tc, mod.save)
    saved, out = {}, {}
    mod.tc = HostTC
    mod.save = lambda name, t: saved.__setitem__(name, np.asarray(t.numpy(), np.float32).copy())
    rows = INPLACE + HIGH + NTN
    try:
        for rule in ("forward_mask", "backward_read", "identity", "rank_limited"):
            HT.RULE = rule
            for row in rows:
                fn = getattr(mod, row.split("[")[0])
                kw = {k: v for k, v in params_of(row).items()}
                try:
                    fn(**kw)
                    res = {"outcome": "passed"}
                except AssertionError as e:
                    res = {"outcome": "assertion", "message": str(e)[:200]}
                except RuntimeError as e:
                    res = {"outcome": "raised", "message": str(e)[:200]}
                out[f"{rule}:{row}"] = res
    finally:
        mod.tc, mod.save = real
    want = {}
    for row in rows:
        want[f"forward_mask:{row}"] = "passed"
        want[f"backward_read:{row}"] = "assertion" if row in INPLACE else "passed"
        want[f"identity:{row}"] = "passed" if row.endswith("[rank9_one]") else "assertion"
        want[f"rank_limited:{row}"] = "raised" if row in HIGH else "passed"
    bad = {k: out[k]["outcome"] for k, v in want.items() if out[k]["outcome"] != v}
    return {"rows": out, "records_saved": sorted(saved), "expected": want, "not_as_expected": bad,
            "as_expected": not bad,
            "rules": {"forward_mask": "Build I", "backward_read": "Build H and mL1", "identity": "Build G",
                      "rank_limited": "mL2"},
            "note": "host engine stores every dtype as float32; the operands, +inf and 3.0 are exact in float16 and bfloat16"}


def helper_rows():
    sys.path.insert(0, os.path.join(ROOT, "tensor_cuda/build-eng8a/I/pkg"))
    os.environ["CUDA_VISIBLE_DEVICES"] = "99"
    import importlib.util
    spec = importlib.util.spec_from_file_location("gpu_rows_host", os.path.join(ROOT, "tensor_cuda/tests/test_eng8a_gpu.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = {}
    a = np.arange(12, dtype=np.float32).reshape(1, 1, 3, 4)
    res["bits_equal_self"] = bool(np.array_equal(mod.bits(a), mod.bits(a.copy())))
    b = a.copy(); b[0, 0, 1, 2] = np.nextafter(b[0, 0, 1, 2], np.float32(99))
    res["bits_detect_one_ulp"] = not np.array_equal(mod.bits(a), mod.bits(b))
    res["bits_zero_is_positive_zero"] = bool(mod.bits(np.array([0.0], np.float32))[0] == 0 and
                                             mod.bits(np.array([-0.0], np.float32))[0] != 0)
    for name, arr, want in (("informative_ok", a + 1, True), ("informative_zero", np.zeros(4, np.float32), False),
                            ("informative_constant", np.full(4, 3, np.float32), False)):
        try:
            mod.informative(arr); got = True
        except AssertionError:
            got = False
        res[name] = got == want
    d = mod.dyadic(np.random.default_rng(1), (64,), 4)
    res["dyadic_exact"] = bool(np.all(d * 4 == np.round(d * 4)))
    res["all_ok"] = all(v for v in res.values())
    return res


def verdict_rows():
    rows = {}
    vals = np.arange(1, 9, dtype=np.float32).reshape(2, 4)
    names = ([f"gf4_cpp_{e}_finite" for e in ("largest", "smallest")] +
             [f"gf4_f01_{m}_w{w}_base" for m in ("max4", "max7", "min0") for w in (0, 3)] +
             [f"gf4_f02_finite_lq{lq}_{d}" for lq in (1, 4) for d in ("bfloat16", "float32")])
    ga = [f"ga4_finite_{c}_{t}" for c in ("band", "causal_mask", "negative") for t in ("float32", "bfloat16")] + ["ga5_finite"]
    finite8 = np.array([True, False, False, True, False, True, True, False])
    up8 = np.array([-0.25, 0.5, 0.75, -1.5, 1.25, 0.5, 0.875, 2.0], np.float32)
    up6 = {c: np.array([0.25, 1.0, -0.5, 0.75, 0.25, 1.125], np.float32).reshape([2] + [1] * n + [3])
           for c, n in (("rank9", 7), ("rank10", 8))}
    intended = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f4/INTENDED_CHANGES.json")))["gl3_gpu"]["changes"]
    gl3_rows = LINES["gl3_I"][1]
    for kind in ("passing", "failing"):
        d = os.path.join(TMP, "verdict_" + kind + "_" + str(os.getpid()))
        gpu, fgpu = os.path.join(d, "gpu"), os.path.join(d, "fgpu")
        ok = kind == "passing"

        def write(line, rows_pass, records=None, markers=None):
            os.makedirs(os.path.join(gpu, line, "records"), exist_ok=True)
            rs = [{"row": r, "exit": 0 if p else 1, "passed": p, "skipped": False,
                   "markers": (markers or {}).get(r, [])} for r, p in rows_pass]
            json.dump({"line": line, "rows": rs}, open(os.path.join(gpu, line, "RESULT.json"), "w"))
            for n, a in (records or {}).items():
                np.save(os.path.join(gpu, line, "records", n + ".npy"), a)
        i_in = np.where(finite8, up8, np.float32(0)).astype(np.float32)
        h_recs, i_recs, g_recs = {}, {n: vals for n in names + ga}, {}
        for t in ("float32", "float16", "bfloat16"):
            i_recs[f"gl3_inplace_to_inf_{t}_grad"] = i_in
            i_recs[f"gl3_inplace_to_finite_{t}_grad"] = i_in
            h_recs[f"gl3_inplace_to_inf_{t}_grad"] = np.zeros(8, np.float32) if ok else i_in
            h_recs[f"gl3_inplace_to_finite_{t}_grad"] = up8 if ok else i_in
        for c, u in up6.items():
            iu = u.copy().reshape(-1)
            iu[[1, 4]] = 0
            i_recs[f"gl3_rank_{c}_grad"] = iu.reshape(u.shape)
            g_recs[f"gl3_rank_{c}_grad"] = u if ok else iu.reshape(u.shape)
        write("gl0_H", [(r, not ok) for r in INPLACE], h_recs)
        write("gl1v_G", [(r, (r.endswith("[rank9_one]") and ok)) for r in HIGH], g_recs)
        write("gl3_I", [(r, ok) for r in gl3_rows], i_recs)
        for sub, ns in (("gf4_F", names), ("ga45_F", ga)):
            os.makedirs(os.path.join(fgpu, sub, "records"), exist_ok=True)
            for n in ns:
                np.save(os.path.join(fgpu, sub, "records", n + ".npy"), vals if ok else vals + 1)
        write("mut_mL1", [(r, not ok) for r in INPLACE], markers={r: ["ENG8_MUTANT_LINE mL1"] for r in INPLACE})
        base = {"tensor_cuda/tests/test_x.py::a": "passed"}
        new = dict(base)
        for c in intended:
            for t in c["test_ids"]:
                new[t] = c["expected"]
        if not ok:
            new["tensor_cuda/tests/test_x.py::a"] = "failed"
        sf = {"complete": True, "counts": {}, "collection_errors": {}, "outcomes": base}
        si = {"complete": True, "counts": {}, "collection_errors": {}, "outcomes": new}
        json.dump(sf, open(os.path.join(d, "sf.json"), "w")); json.dump(si, open(os.path.join(d, "si.json"), "w"))
        out = os.path.join(d, "GPU_VERDICT.json")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af4_gpu_verdict.py"), "--gpu-dir", gpu,
                            "--f-gpu-dir", fgpu, "--suite-f", os.path.join(d, "sf.json"), "--suite-i",
                            os.path.join(d, "si.json"), "--out", out], capture_output=True, text=True, timeout=300)
        v = json.load(open(out)) if os.path.exists(out) else {}
        got = {k: (x.get("verdict") if "verdict" in x else {m: y["verdict"] for m, y in x.items()})
               for k, x in v.items() if k != "inputs"}
        want_pass = {"GL0_H": "REPRODUCED", "GL3_rows_I": "PASS", "GL3_finite_I_vs_F": "PASS", "GL1_values_G_vs_I": "PASS",
                     "GL4_GPU_mutant": {"mL1": "KILLED"}, "GL3_suite": "PASS"}
        want_fail = {"GL0_H": "NOT REPRODUCED", "GL3_rows_I": "FAIL", "GL3_finite_I_vs_F": "FAIL",
                     "GL1_values_G_vs_I": "FAIL", "GL4_GPU_mutant": {"mL1": "SURVIVED"}, "GL3_suite": "STOP"}
        rows[kind] = {"exit": p.returncode, "verdicts": got, "expected": want_pass if ok else want_fail,
                      "as_expected": got == (want_pass if ok else want_fail), "stderr_tail": p.stderr[-600:]}
    return rows


def main():
    so = build_standin()
    res = {"method": __doc__, "env": {"CUDA_VISIBLE_DEVICES": "99", "stand_in": STANDIN_SRC}}
    res["step_rows"] = step_rows(so)
    res["host_rows"] = host_rows()
    res["helper_rows"] = helper_rows()
    res["verdict_rows"] = verdict_rows()
    res["summary"] = {"step_rows": len(res["step_rows"]),
                      "entries_ok": sum(1 for r in res["step_rows"] if r.get("entries_ok")),
                      "child_errors": [r["row"] for r in res["step_rows"] if "child_error" in r],
                      "host_rows_ok": res["host_rows"]["as_expected"],
                      "helpers_ok": res["helper_rows"]["all_ok"],
                      "verdict_driver_ok": all(v["as_expected"] for v in res["verdict_rows"].values())}
    with open(os.path.join(ROOT, "artifacts/eng8a_f4/HOST_PROOF.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["summary"]))


if __name__ == "__main__":
    main()
