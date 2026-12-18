"""ENG8-A L79 host proof and L48 post-device drive, GPU hidden (CUDA_VISIBLE_DEVICES=99), Build E.

  python3 -B -P scripts/eng8a_host_proof.py      -> artifacts/eng8a/HOST_PROOF.json

Rows:
- ga3 / ga4 / ga5: each line's operand preparation under the runtime stand-in, run up to the first GPU-only call
  (the first cuBLAS call fails with no device), asserting the entry preconditions the rows rely on.
- w1b: the host model (eng8a_w1b_host, CPU only) on the W1b fixture against a float64 dot within 1e-5 relative,
  and pair coverage (counts 9..64 -> warps beyond the first, in-row slots above 0).
- verdict: scripts/eng8a_gpu_verdict.py driven on constructed RESULT.json files (one passing set, one failing set).

Prior art: ENG5/ENG6 host proofs (this repo). No other prior art known to me.
"""
import ctypes
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "tensor_cuda/build-eng8a/E/pkg")
STANDIN_SRC = os.path.join(ROOT, "tensor_cuda/tests/support/eng8_fakert.c")
STANDIN = "/tmp/eng8a_tmp/host_proof_fakert.so"

CHILD = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
from tensor_cuda import functional as F
rec = {}
def dev(a, dt):
    return tc.tensor(np.asarray(a, np.float32), device="cuda", dtype=dt)
def until(name, fn):
    try:
        fn(); rec[name] = {"outcome": "ok"}
    except Exception as e:
        rec[name] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)[:200]}
kind = sys.argv[2]
if kind == "ga3":
    x = dev(np.ones(1), "float32")
    rec["x"] = {"shape": list(x.shape), "dtype": x.dtype, "device": x.device}
    until("expand_2^38", lambda: x.expand([2 ** 38]))
    until("next_upload_add", lambda: (lambda y: y + y)(dev(np.ones(4), "float32")))
elif kind == "ga4":
    rng = np.random.default_rng(20261214)
    q, k, v = (rng.standard_normal((1, 1, 4, 8)).astype(np.float32) for _ in range(3))
    v[..., 3, :] = np.inf
    m = np.zeros((4, 4), np.float32); m[np.triu_indices(4, 1, 4)] = -np.inf
    rec["mask_neginf_cells"] = int(np.isneginf(m).sum())
    rec["v_nonfinite_keys"] = [int(j) for j in np.flatnonzero(~np.isfinite(v).all(-1)[0, 0])]
    for dt in ("float32", "bfloat16"):
        until("sdpa_" + dt, lambda: F.scaled_dot_product_attention(dev(q, dt), dev(k, dt), dev(v, dt),
                                                                     attn_mask=dev(m, dt)))
elif kind == "ga5":
    rng = np.random.default_rng(20261214)
    b, r = (dev(rng.standard_normal((1, 2, 4, 12)), "float32") for _ in range(2))
    w = tc.apa_blend_softmax_sink(b, r, dev(rng.standard_normal(2), "float32"), 0.5, 8, 0, 3)
    rec["weights"] = {"shape": list(w.shape), "dtype": w.dtype}
    rec["first_query"] = 12 - 8 + 0
    vv = rng.standard_normal((1, 2, 12, 8)).astype(np.float32); vv[..., [0, 5, 10], :] = np.inf
    until("causal_pv", lambda: tc.causal_pv(w, dev(vv, "float32"), chunk_rows=4, first_query=4, window=3))
    until("refusal_check", lambda: tc.causal_pv(w, dev(vv, "float32"), chunk_rows=3, first_query=4))
print("ENG8AHP " + json.dumps(rec), flush=True)
'''


def child(kind):
    env = dict(os.environ, LD_PRELOAD=STANDIN, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, PKG, kind], env=env, capture_output=True, text=True,
                       timeout=300)
    lines = [l for l in p.stdout.splitlines() if l.startswith("ENG8AHP ")]
    return json.loads(lines[-1][8:]) if lines else {"child_error": p.returncode, "stderr": p.stderr[-800:]}


def w1b():
    lib = ctypes.CDLL(os.path.join(ROOT, "artifacts/eng8a/w1b/eng8a_w1b_probe.so"))
    lib.eng8a_w1b_host.restype = None
    rows, keys, d = 4, 64, 128
    counts = np.array([9, 17, 33, 64], np.int32)
    rng = np.random.default_rng(20261214)
    q = (rng.standard_normal((rows, d)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    k = (rng.standard_normal((rows * keys, d)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    idx = np.concatenate([r * keys + np.sort(rng.choice(keys, c, replace=False)) for r, c in enumerate(counts)]).astype(np.int32)
    ends = np.cumsum(counts).astype(np.int32)
    scale = np.float32(d ** -0.5)
    s = np.full(rows * keys, -7.0, np.float32)
    lib.eng8a_w1b_host(*(ctypes.c_void_p(a.ctypes.data) for a in (q, k, s, idx, ends)), rows, keys, d, len(idx),
                       ctypes.c_float(scale))
    f = lambda w: (w.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    exact = np.array([(f(q[r]) * f(k[r * keys + (i % keys)])).sum() * float(scale)
                      for r, c in enumerate(counts) for i in idx[(ends[r] - c):ends[r]]])
    got = s[idx].astype(np.float64)
    rel = float(np.max(np.abs(got - exact) / np.maximum(np.abs(exact), 1e-3)))
    warps = sorted({(p - (ends[r] - c)) % 8 for r, c in enumerate(counts) for p in range(ends[r] - c, ends[r])})
    slots = sorted({(p - (ends[r] - c)) // 8 for r, c in enumerate(counts) for p in range(ends[r] - c, ends[r])})
    return {"pairs": int(len(idx)), "max_rel_vs_float64": rel, "ok": rel < 1e-5,
            "untouched_all_sentinel": bool(np.all(np.delete(s, idx) == -7.0)), "warps_used": [int(x) for x in warps],
            "in_row_slots_used": [int(x) for x in slots]}


def verdict_drive():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import eng8a_gpu_verdict as V
    out = {}
    for case in ("pass", "fail"):
        d = f"/tmp/eng8a_tmp/verdict_{case}_{os.getpid()}"
        ok = case == "pass"
        def w(line, res):
            os.makedirs(os.path.join(d, line, "records"), exist_ok=True)
            json.dump(res, open(os.path.join(d, line, "RESULT.json"), "w"))
        w("ga3_B", {"record": {"oom": {"outcome": "raised"}, "next": {"outcome": "raised",
                                                                      "message": "CUDA error at from_host: out of memory"}}})
        w("ga3_E", {"record": {"oom": {"outcome": "raised"}, "next": {"outcome": "ok", "values": [2.0] * 4 if ok else [2.0, 2.0, 2.0, 0.0]}}})
        arr = np.arange(1, 9, dtype=np.float32).reshape(2, 4)
        for line in ("ga4_B", "ga4_E"):
            w(line, {"rows": [{"row": "test_ga4_band_mask_future_inf[float32]", "passed": line == "ga4_E"}]})
            for n in V.FINITE:
                np.save(os.path.join(d, line, "records", n + ".npy"), arr if (ok or line == "ga4_B") else arr + 1)
        w("ga5_E", {"rows": [{"row": "x", "passed": ok}]})
        w("w1b_E", {"rows": [{"row": "x", "passed": ok}]})
        for m in ("mA6", "mA7", "mA8", "mA12"):
            w(f"mut_{m}", {"rows": [{"row": "x", "passed": not ok, "markers": [f"ENG8_MUTANT_LINE {m}"]}]})
        v = V.verdict(d)
        out[case] = {k: (x.get("verdict") if isinstance(x, dict) and "verdict" in x else
                         {m: (y if isinstance(y, str) else y["verdict"]) for m, y in x.items()}) for k, x in v.items()}
    expect_pass = {"GA3": "PASS", "GA4": "PASS", "GA5_GPU": "PASS", "GA7_W1b": "PASS",
                   "GPU_mutants": {m: "KILLED" for m in ("mA6", "mA7", "mA8", "mA12")}}
    expect_fail = {"GA3": "FAIL", "GA4": "FAIL", "GA5_GPU": "FAIL", "GA7_W1b": "FAIL",
                   "GPU_mutants": {m: "SURVIVED" for m in ("mA6", "mA7", "mA8", "mA12")}}
    return {"constructed": out, "self_test": out["pass"] == expect_pass and out["fail"] == expect_fail}


def main():
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I/usr/local/cuda-12.6/include", "-o", STANDIN, STANDIN_SRC],
                   check=True, timeout=120)
    res = {"method": __doc__, "env": {"CUDA_VISIBLE_DEVICES": "99", "stand_in": STANDIN, "pkg": PKG}}
    res["ga3"], res["ga4"], res["ga5"] = child("ga3"), child("ga4"), child("ga5")
    res["w1b_host_model"] = w1b()
    res["verdict_drive"] = verdict_drive()
    with open(os.path.join(ROOT, "artifacts/eng8a/HOST_PROOF.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    main()
