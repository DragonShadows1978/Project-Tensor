"""ENG8A-F2 copy of scripts/eng8af1_host_proof.py (lines gg4_G and mut_mG5; a _masked_pv entry wrapper added; the
verdict rows drive eng8af2_gpu_verdict.py). ENG8A-F1 L79 host proof and L48 post-device drive, GPU hidden.

  python3 -B -P scripts/eng8af2_host_proof.py      -> artifacts/eng8a_f2/HOST_PROOF.json

Rows:
- step rows: every GPU row a staged line runs (gf4_F/gf4_E/mut_*: the 14 new rows; ga45_F: ENG8-A's 17 GA4/GA5 rows) is
  called directly from tensor_cuda/tests/test_eng8a_gpu.py in a child under the runtime stand-in, on Build F (and Build E
  for gf4_E), with the entry points wrapped to assert their preconditions before the call: tc.causal_pv, scaled dot
  product attention, apa_gemm_selective_attention. The non-finite key scan is emulated on the host from the uploaded value
  bytes (the stand-in runs no kernels), so the grouping path is reached; each row stops at its first GPU-only call (cuBLAS
  with no device), which is recorded.
- helper rows: the test module's bits(), informative(), nonfinite_rows(), zeroed() and dyadic() on constructed arrays.
- verdict rows: scripts/eng8af2_gpu_verdict.py on a constructed passing set and a constructed failing set.

Prior art: scripts/eng8a_host_proof.py (ENG8-A; ENG5/ENG6 host proofs, this repo). No other prior art known to me.
"""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = "/tmp/eng8af2_tmp/host_proof"
STANDIN_SRC = os.path.join(ROOT, "tensor_cuda/tests/support/eng8_fakert.c")
_STEP = open(os.path.join(ROOT, "scripts/eng8af2_gpu_step.py")).read()
_ROWS = {}
exec(_STEP[_STEP.index("GF4 = ("):_STEP.index("LINES = {")], {}, _ROWS)
GF4, GA4, GA4_REC, GA5, RG2 = _ROWS["GF4"], _ROWS["GA4"], _ROWS["GA4_REC"], _ROWS["GA5"], _ROWS["RG2"]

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
fn = getattr(mod, row.split("[")[0])
params = json.loads(sys.argv[4])
try:
    fn(**params); rec["stop"] = {"outcome": "completed"}
except AssertionError as e:
    rec["stop"] = {"outcome": "assertion", "message": str(e)[:300]}
except Exception as e:
    rec["stop"] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)[:300]}
rec["params"] = {k: str(v) for k, v in params.items()}
print("ENG8AF2HP " + json.dumps(rec), flush=True)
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
    return {"dtype": raw}


def build_standin():
    os.makedirs(TMP, exist_ok=True)
    so = os.path.join(TMP, "fakert.so")
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I/usr/local/cuda-12.6/include", "-o", so, STANDIN_SRC], check=True,
                   timeout=120)
    return so


def step_rows(so):
    out = []
    test = os.path.join(ROOT, "tensor_cuda/tests/test_eng8a_gpu.py")
    plan = [("G", r) for r in RG2 + GF4 + GA4 + GA4_REC + GA5] + [("mG5", r) for r in RG2]
    for arm, row in plan:
        pkg = "/tmp/eng8af2_mut/mG5/pkg" if arm == "mG5" else os.path.join(ROOT, f"tensor_cuda/build-eng8a/{arm}/pkg")
        env = dict(os.environ, LD_PRELOAD=so, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1", TMPDIR=TMP)
        env.pop("ENG8A_ROW_RECORD_DIR", None)
        p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, pkg, test, row, json.dumps(params_of(row))], env=env,
                           capture_output=True, text=True, timeout=300)
        lines = [l for l in p.stdout.splitlines() if l.startswith("ENG8AF2HP ")]
        rec = json.loads(lines[-1][10:]) if lines else {"row": row, "child_error": p.returncode,
                                                        "stderr_tail": p.stderr[-1200:]}
        rec["arm"] = arm
        rec["entries_ok"] = bool(rec.get("entries")) and all(e["preconditions_hold"] for e in rec["entries"])
        out.append(rec)
        print(arm, row, rec.get("entries_ok"), (rec.get("stop") or {}).get("message", "")[:90], rec.get("patterns"), flush=True)
    return out


def helper_rows():
    sys.path.insert(0, os.path.join(ROOT, "tensor_cuda/build-eng8a/G/pkg"))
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
    for name, arr, want in (("informative_ok", a + 1, True), ("informative_zero", np.zeros(4, np.float32), False),
                            ("informative_constant", np.full(4, 3, np.float32), False)):
        try:
            mod.informative(arr); got = True
        except AssertionError:
            got = False
        res[name] = got == want
    c = a.copy(); c[0, 0, 1, 0] = np.inf
    res["nonfinite_rows"] = mod.nonfinite_rows(c) == [False, True, False]
    res["zeroed"] = bool(np.all(mod.zeroed(c, [1])[..., 1, :] == 0) and np.isinf(c[0, 0, 1, 0]))
    d = mod.dyadic(np.random.default_rng(1), (64,), 4)
    res["dyadic_exact"] = bool(np.all(d * 4 == np.round(d * 4)))
    class H:
        def __init__(self, a):
            self.a = a

        def numpy(self):
            return self.a
    g = np.array([[1.0, np.inf, 0.5]], np.float32)
    mod.grads_equal([("same", H(g), H(g.copy()))])
    try:
        mod.grads_equal([("nan", H(np.where(np.isinf(g), np.nan, g).astype(np.float32)), H(g))]); got = False
    except AssertionError:
        got = True
    res["grads_equal_detects_nan_for_inf"] = got
    try:
        mod.grads_equal([("none", None, H(g))]); got = False
    except AssertionError:
        got = True
    res["grads_equal_refuses_missing_grad"] = got
    res["all_ok"] = all(v for v in res.values())
    return res


def verdict_rows():
    rows = {}
    vals = np.arange(1, 9, dtype=np.float32).reshape(2, 4)
    names = ([f"gf4_cpp_{e}_finite" for e in ("largest", "smallest")] +
             [f"gf4_f01_{m}_w{w}_base" for m in ("max4", "max7", "min0") for w in (0, 3)] +
             [f"gf4_f02_finite_lq{lq}_{d}" for lq in (1, 4) for d in ("bfloat16", "float32")])
    ga = [f"ga4_finite_{c}_{t}" for c in ("band", "causal_mask", "negative") for t in ("float32", "bfloat16")] + ["ga5_finite"]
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
        write("gg4_G", [(r, ok) for r in RG2 + GF4 + GA4 + GA4_REC + GA5], {n: vals for n in names + ga})
        for sub, ns in (("gf4_F", names), ("ga45_F", ga)):
            os.makedirs(os.path.join(fgpu, sub, "records"), exist_ok=True)
            for n in ns:
                np.save(os.path.join(fgpu, sub, "records", n + ".npy"), vals if ok else vals + 1)
        write("mut_mG5", [(r, not ok) for r in RG2], markers={r: ["ENG8_MUTANT_LINE mG5"] for r in RG2})
        sf = {"complete": True, "counts": {}, "collection_errors": {}, "outcomes": {"tensor_cuda/tests/test_x.py::a": "passed"}}
        sg = dict(sf, outcomes={"tensor_cuda/tests/test_x.py::a": "passed" if ok else "failed"})
        json.dump(sf, open(os.path.join(d, "sf.json"), "w")); json.dump(sg, open(os.path.join(d, "sg.json"), "w"))
        out = os.path.join(d, "GPU_VERDICT.json")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af2_gpu_verdict.py"), "--gpu-dir", gpu,
                            "--f-gpu-dir", fgpu, "--suite-f", os.path.join(d, "sf.json"), "--suite-g",
                            os.path.join(d, "sg.json"), "--out", out], capture_output=True, text=True, timeout=300)
        v = json.load(open(out)) if os.path.exists(out) else {}
        got = {k: (x.get("verdict") if "verdict" in x else {m: y["verdict"] for m, y in x.items()})
               for k, x in v.items() if k != "inputs"}
        want_pass = {"GG4_rows_G": "PASS", "GG4_finite_G_vs_F": "PASS", "GG5_GPU_mutant": {"mG5": "KILLED"},
                     "GG4_suite": "PASS"}
        want_fail = {"GG4_rows_G": "FAIL", "GG4_finite_G_vs_F": "FAIL", "GG5_GPU_mutant": {"mG5": "SURVIVED"},
                     "GG4_suite": "STOP"}
        rows[kind] = {"exit": p.returncode, "verdicts": got, "expected": want_pass if ok else want_fail,
                      "as_expected": got == (want_pass if ok else want_fail), "stderr_tail": p.stderr[-600:]}
    return rows


def main():
    so = build_standin()
    res = {"method": __doc__, "env": {"CUDA_VISIBLE_DEVICES": "99", "stand_in": STANDIN_SRC}}
    res["step_rows"] = step_rows(so)
    res["helper_rows"] = helper_rows()
    res["verdict_rows"] = verdict_rows()
    res["summary"] = {"step_rows": len(res["step_rows"]),
                      "entries_ok": sum(1 for r in res["step_rows"] if r.get("entries_ok")),
                      "child_errors": [r["row"] for r in res["step_rows"] if "child_error" in r],
                      "helpers_ok": res["helper_rows"]["all_ok"],
                      "verdict_driver_ok": all(v["as_expected"] for v in res["verdict_rows"].values())}
    with open(os.path.join(ROOT, "artifacts/eng8a_f2/HOST_PROOF.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["summary"]))


if __name__ == "__main__":
    main()
