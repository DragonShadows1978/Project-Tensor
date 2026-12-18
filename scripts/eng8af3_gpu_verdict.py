"""ENG8A-F3 GPU verdict, run after the lead's GPU lines (post-device only; no GPU use). Adapted from
scripts/eng8af2_gpu_verdict.py.

  python3 -B -P scripts/eng8af3_gpu_verdict.py [--gpu-dir D] [--f-gpu-dir D] [--suite-f P] [--suite-h P] [--out P]

Defaults: --gpu-dir artifacts/eng8a_f3/gpu, --f-gpu-dir artifacts/eng8a_f1/gpu (Build F's T22 lines),
--suite-f artifacts/eng8a_f1/suite/gpu_F/outcomes.json, --suite-h artifacts/eng8a_f3/suite/gpu_H/outcomes.json,
--out artifacts/eng8a_f3/GPU_VERDICT.json. Verdicts:
- GK0_G: every gk0_G row fails on Build G (REPRODUCED), and each nan_to_num gradient record of G differs from H's only at
  positions where H's is +0.0 (the non-finite inputs) and is nonzero there;
- GK3_rows_H: every gk3_H row passes (35);
- GK3_forward_G_vs_H: the three nan_to_num forward records of gk0_G and gk3_H are bitwise equal;
- GK3_finite_H_vs_F: gk3_H's finite-V records equal F's gf4_F and ga45_F records bitwise;
- GK4_mK1: a killing row fails with the marker;
- GK3_suite: scripts/eng8af3_compare.py gk3_gpu, gpu_F vs gpu_H.
Compared arrays are checked nonzero and non-constant first (L19); bitwise = uint32 views after dtype and shape checks.

Prior art: scripts/eng8af2_gpu_verdict.py (ENG8A-F2, this repo). No other prior art known to me.
"""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


GPU = arg("--gpu-dir", os.path.join(ROOT, "artifacts/eng8a_f3/gpu"))
FGPU = arg("--f-gpu-dir", os.path.join(ROOT, "artifacts/eng8a_f1/gpu"))
SUITE_F = arg("--suite-f", os.path.join(ROOT, "artifacts/eng8a_f1/suite/gpu_F/outcomes.json"))
SUITE_H = arg("--suite-h", os.path.join(ROOT, "artifacts/eng8a_f3/suite/gpu_H/outcomes.json"))
OUT = arg("--out", os.path.join(ROOT, "artifacts/eng8a_f3/GPU_VERDICT.json"))
DTYPES = ("float32", "float16", "bfloat16")
GF4_RECS = ([f"gf4_cpp_{e}_finite" for e in ("largest", "smallest")] +
            [f"gf4_f01_{m}_w{w}_base" for m in ("max4", "max7", "min0") for w in (0, 3)] +
            [f"gf4_f02_finite_lq{lq}_{d}" for lq in (1, 4) for d in ("bfloat16", "float32")])
GA_RECS = [f"ga4_finite_{c}_{d}" for c in ("band", "causal_mask", "negative") for d in ("float32", "bfloat16")] + ["ga5_finite"]
GK3_ROWS = 35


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


def grad_g_vs_h(rg, rh):
    out = {}
    for d in DTYPES:
        g, h = load(rg, f"gk3_nan_to_num_grad_{d}"), load(rh, f"gk3_nan_to_num_grad_{d}")
        if g is None or h is None or g.shape != h.shape:
            out[d] = {"verdict": "missing"}
            continue
        diff = u32(g) != u32(h)
        zero_h = u32(h) == 0
        ok = bool(diff.any() and np.all(zero_h[diff]) and np.all(u32(g)[diff] != 0) and informative(h[~diff]))
        out[d] = {"differing_positions": int(diff.sum()), "H_zero_where_differ": bool(np.all(zero_h[diff])),
                  "G_nonzero_where_differ": bool(np.all(u32(g)[diff] != 0)),
                  "verdict": "identity on G, zero on H at the differing positions" if ok else "UNEXPECTED"}
    return out


def main():
    v = {"inputs": {"gpu_dir": GPU, "f_gpu_dir": FGPU, "suite_f": SUITE_F, "suite_h": SUITE_H}}
    g0, g3, m1 = result("gk0_G"), result("gk3_H"), result("mut_mK1")
    if g0:
        rows = {r["row"]: failed(r) for r in g0["rows"]}
        v["GK0_G"] = {"rows_failed": rows,
                      "verdict": "REPRODUCED" if len(rows) == 4 and all(rows.values()) else "NOT REPRODUCED"}
    else:
        v["GK0_G"] = {"verdict": "NOT RUN"}
    if g3:
        rows = {r["row"]: r["passed"] for r in g3["rows"]}
        v["GK3_rows_H"] = {"rows": rows, "verdict": "PASS" if len(rows) == GK3_ROWS and all(rows.values()) else "FAIL"}
        rh = os.path.join(GPU, "gk3_H", "records")
        cmp = compare(rh, os.path.join(FGPU, "gf4_F", "records"), GF4_RECS)
        cmp.update(compare(rh, os.path.join(FGPU, "ga45_F", "records"), GA_RECS))
        v["GK3_finite_H_vs_F"] = {"records": cmp, "verdict": "PASS" if all(x == "equal" for x in cmp.values()) else "FAIL"}
        if g0:
            rg = os.path.join(GPU, "gk0_G", "records")
            fwd = compare(rh, rg, [f"gk3_nan_to_num_fwd_{d}" for d in DTYPES])
            v["GK3_forward_G_vs_H"] = {"records": fwd,
                                       "verdict": "PASS" if all(x == "equal" for x in fwd.values()) else "FAIL"}
            gg = grad_g_vs_h(rg, rh)
            v["GK0_G"]["nan_to_num_grad_G_vs_H"] = gg
            if not all(x["verdict"].startswith("identity") for x in gg.values()):
                v["GK0_G"]["verdict"] = "NOT REPRODUCED"
        else:
            v["GK3_forward_G_vs_H"] = {"verdict": "NOT RUN"}
    else:
        v["GK3_rows_H"] = {"verdict": "NOT RUN"}
        v["GK3_finite_H_vs_F"] = {"verdict": "NOT RUN"}
        v["GK3_forward_G_vs_H"] = {"verdict": "NOT RUN"}
    if m1:
        kills = [r["row"] for r in m1["rows"] if failed(r) and "ENG8_MUTANT_LINE mK1" in r["markers"]]
        v["GK4_GPU_mutant"] = {"mK1": {"killing_rows": kills, "rows": len(m1["rows"]),
                                       "verdict": "KILLED" if kills else "SURVIVED"}}
    else:
        v["GK4_GPU_mutant"] = {"mK1": {"verdict": "NOT RUN"}}
    if os.path.exists(SUITE_F) and os.path.exists(SUITE_H):
        out = os.path.join(os.path.dirname(OUT), "GK3_GPU_COMPARE.json")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af3_compare.py"), "gk3_gpu",
                            SUITE_F, SUITE_H, out], capture_output=True, text=True, timeout=300)
        v["GK3_suite"] = {"compare_exit": p.returncode, "summary": p.stdout.strip()[-400:],
                          "verdict": json.load(open(out))["verdict"] if os.path.exists(out) else "ERROR"}
    else:
        v["GK3_suite"] = {"verdict": "NOT RUN"}
    with open(OUT, "w") as f:
        json.dump(v, f, indent=1)
    print(json.dumps({k: x.get("verdict") if "verdict" in x else {m: y["verdict"] for m, y in x.items()}
                      for k, x in v.items() if k != "inputs"}))


if __name__ == "__main__":
    main()
