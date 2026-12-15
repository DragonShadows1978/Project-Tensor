"""ENG8A-F4 GPU verdict, run after the lead's GPU lines (post-device only; no GPU use). Adapted from
scripts/eng8af3_gpu_verdict.py.

  python3 -B -P scripts/eng8af4_gpu_verdict.py [--gpu-dir D] [--f-gpu-dir D] [--suite-f P] [--suite-i P] [--out P]

Defaults: --gpu-dir artifacts/eng8a_f4/gpu, --f-gpu-dir artifacts/eng8a_f1/gpu (Build F's T22 lines),
--suite-f artifacts/eng8a_f1/suite/gpu_F/outcomes.json, --suite-i artifacts/eng8a_f4/suite/gpu_I/outcomes.json,
--out artifacts/eng8a_f4/GPU_VERDICT.json. Verdicts:
- GL0_H: every gl0_H row fails on Build H (REPRODUCED): after the +inf write H's gradient is 0 at every forward-time finite
  position, after the 3.0 write it is nonzero at every forward-time non-finite position; with gl3_I present, H's and I's
  records differ exactly at those positions;
- GL3_rows_I: every gl3_I row passes (44);
- GL3_finite_I_vs_F: gl3_I's finite-V records equal F's gf4_F and ga45_F records bitwise;
- GL1_values_G_vs_I: gl1v_G's rank9_one passes on G (gradient 1, as on I); G's rank9/rank10 gradient records equal I's at
  every finite position and differ only at the non-finite ones, where I's is 0 and G's is nonzero;
- GL4_mL1: a killing row fails with the marker;
- GL3_suite: scripts/eng8af4_compare.py gl3_gpu, gpu_F vs gpu_I.
Compared arrays are checked nonzero and non-constant first (L19; the finite positions for gradient records); bitwise =
uint32 views after dtype and shape checks.

Prior art: scripts/eng8af3_gpu_verdict.py (ENG8A-F3, this repo). No other prior art known to me.
"""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


GPU = arg("--gpu-dir", os.path.join(ROOT, "artifacts/eng8a_f4/gpu"))
FGPU = arg("--f-gpu-dir", os.path.join(ROOT, "artifacts/eng8a_f1/gpu"))
SUITE_F = arg("--suite-f", os.path.join(ROOT, "artifacts/eng8a_f1/suite/gpu_F/outcomes.json"))
SUITE_I = arg("--suite-i", os.path.join(ROOT, "artifacts/eng8a_f4/suite/gpu_I/outcomes.json"))
OUT = arg("--out", os.path.join(ROOT, "artifacts/eng8a_f4/GPU_VERDICT.json"))
DTYPES = ("float32", "float16", "bfloat16")
WRITES = ("to_inf", "to_finite")
INPLACE_FINITE = np.array([True, False, False, True, False, True, True, False])
RANK_NONFINITE_FLAT = (1, 4)
GF4_RECS = ([f"gf4_cpp_{e}_finite" for e in ("largest", "smallest")] +
            [f"gf4_f01_{m}_w{w}_base" for m in ("max4", "max7", "min0") for w in (0, 3)] +
            [f"gf4_f02_finite_lq{lq}_{d}" for lq in (1, 4) for d in ("bfloat16", "float32")])
GA_RECS = [f"ga4_finite_{c}_{d}" for c in ("band", "causal_mask", "negative") for d in ("float32", "bfloat16")] + ["ga5_finite"]
GL3_ROWS = 44


def result(line):
    p = os.path.join(GPU, line, "RESULT.json")
    return json.load(open(p)) if os.path.exists(p) else None


def failed(r):
    return not r["passed"] and not r["skipped"] and r["exit"] != 0


def informative(a):
    fin = a[np.isfinite(a)]
    return bool(fin.size and np.any(fin != 0) and np.unique(fin).size > 1)


def u32(a):
    return np.ascontiguousarray(a).view(np.uint32)


def bitwise(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return "dtype/shape differ"
    if not informative(b):
        return "reference not informative"
    return "equal" if np.array_equal(u32(a), u32(b)) else "DIFFER"


def load(d, n):
    p = os.path.join(d, n + ".npy")
    return np.load(p) if os.path.exists(p) else None


def compare(dir_a, dir_b, names):
    out = {}
    for n in names:
        a, b = load(dir_a, n), load(dir_b, n)
        out[n] = "missing" if a is None or b is None else bitwise(a, b)
    return out


def inplace_h(rh, ri):
    out = {}
    for w in WRITES:
        for d in DTYPES:
            n = f"gl3_inplace_{w}_{d}_grad"
            h = load(rh, n)
            if h is None or h.shape != INPLACE_FINITE.shape:
                out[n] = {"verdict": "missing"}
                continue
            if w == "to_inf":
                sig = bool(np.all(u32(h)[INPLACE_FINITE] == 0))
                where = INPLACE_FINITE
            else:
                sig = bool(np.all(u32(h)[~INPLACE_FINITE] != 0))
                where = ~INPLACE_FINITE
            row = {"H_signal": sig, "H_bits": [int(x) for x in u32(h)]}
            i = load(ri, n) if ri else None
            if i is not None and i.shape == h.shape:
                diff = u32(h) != u32(i)
                row["differ_exactly_at_written_positions"] = bool(np.array_equal(diff, where))
                row["I_informative_at_finite"] = informative(i[INPLACE_FINITE])
                ok = sig and row["differ_exactly_at_written_positions"] and row["I_informative_at_finite"]
            else:
                ok = sig
            row["verdict"] = "reproduced" if ok else "UNEXPECTED"
            out[n] = row
    return out


def rank_g_vs_i(rg, ri):
    out = {}
    for c in ("rank9", "rank10"):
        n = f"gl3_rank_{c}_grad"
        g, i = load(rg, n), load(ri, n)
        if g is None or i is None or g.shape != i.shape:
            out[n] = {"verdict": "missing"}
            continue
        nonfinite = np.zeros(g.size, bool)
        nonfinite[list(RANK_NONFINITE_FLAT)] = True
        nonfinite = nonfinite.reshape(g.shape)
        diff = u32(g) != u32(i)
        ok = bool(np.array_equal(diff, nonfinite) and np.all(u32(i)[nonfinite] == 0) and np.all(u32(g)[nonfinite] != 0)
                  and informative(i[~nonfinite]))
        out[n] = {"shape": list(g.shape), "differing_positions": int(diff.sum()),
                  "verdict": "equal at finite positions; I 0, G nonzero at non-finite" if ok else "UNEXPECTED"}
    return out


def main():
    v = {"inputs": {"gpu_dir": GPU, "f_gpu_dir": FGPU, "suite_f": SUITE_F, "suite_i": SUITE_I}}
    g0, g1, g3, m1 = result("gl0_H"), result("gl1v_G"), result("gl3_I"), result("mut_mL1")
    ri = os.path.join(GPU, "gl3_I", "records") if g3 else None
    if g0:
        rows = {r["row"]: failed(r) for r in g0["rows"]}
        recs = inplace_h(os.path.join(GPU, "gl0_H", "records"), ri)
        ok = len(rows) == 6 and all(rows.values()) and all(x["verdict"] == "reproduced" for x in recs.values())
        v["GL0_H"] = {"rows_failed": rows, "records": recs, "verdict": "REPRODUCED" if ok else "NOT REPRODUCED"}
    else:
        v["GL0_H"] = {"verdict": "NOT RUN"}
    if g3:
        rows = {r["row"]: r["passed"] for r in g3["rows"]}
        v["GL3_rows_I"] = {"rows": rows, "verdict": "PASS" if len(rows) == GL3_ROWS and all(rows.values()) else "FAIL"}
        cmp = compare(ri, os.path.join(FGPU, "gf4_F", "records"), GF4_RECS)
        cmp.update(compare(ri, os.path.join(FGPU, "ga45_F", "records"), GA_RECS))
        v["GL3_finite_I_vs_F"] = {"records": cmp, "verdict": "PASS" if all(x == "equal" for x in cmp.values()) else "FAIL"}
    else:
        v["GL3_rows_I"] = {"verdict": "NOT RUN"}
        v["GL3_finite_I_vs_F"] = {"verdict": "NOT RUN"}
    if g1 and g3:
        one = {r["row"]: r["passed"] for r in g1["rows"]}.get("test_gl3_nan_to_num_grad_high_rank[rank9_one]")
        one_i = {r["row"]: r["passed"] for r in g3["rows"]}.get("test_gl3_nan_to_num_grad_high_rank[rank9_one]")
        rk = rank_g_vs_i(os.path.join(GPU, "gl1v_G", "records"), ri)
        ok = bool(one) and bool(one_i) and all(x["verdict"].startswith("equal") for x in rk.values())
        v["GL1_values_G_vs_I"] = {"rank9_one_passed": {"G": one, "I": one_i}, "records": rk,
                                  "verdict": "PASS" if ok else "FAIL"}
    else:
        v["GL1_values_G_vs_I"] = {"verdict": "NOT RUN"}
    if m1:
        kills = [r["row"] for r in m1["rows"] if failed(r) and "ENG8_MUTANT_LINE mL1" in r["markers"]]
        v["GL4_GPU_mutant"] = {"mL1": {"killing_rows": kills, "rows": len(m1["rows"]),
                                       "verdict": "KILLED" if kills else "SURVIVED"}}
    else:
        v["GL4_GPU_mutant"] = {"mL1": {"verdict": "NOT RUN"}}
    if os.path.exists(SUITE_F) and os.path.exists(SUITE_I):
        out = os.path.join(os.path.dirname(OUT), "GL3_GPU_COMPARE.json")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af4_compare.py"), "gl3_gpu",
                            SUITE_F, SUITE_I, out], capture_output=True, text=True, timeout=300)
        v["GL3_suite"] = {"compare_exit": p.returncode, "summary": p.stdout.strip()[-400:],
                          "verdict": json.load(open(out))["verdict"] if os.path.exists(out) else "ERROR"}
    else:
        v["GL3_suite"] = {"verdict": "NOT RUN"}
    with open(OUT, "w") as f:
        json.dump(v, f, indent=1)
    print(json.dumps({k: x.get("verdict") if "verdict" in x else {m: y["verdict"] for m, y in x.items()}
                      for k, x in v.items() if k != "inputs"}))


if __name__ == "__main__":
    main()
