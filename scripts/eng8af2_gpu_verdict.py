"""ENG8A-F2 GPU verdict, run after the lead's GPU lines (post-device only; no GPU use). Adapted from
scripts/eng8af1_gpu_verdict.py.

  python3 -B -P scripts/eng8af2_gpu_verdict.py [--gpu-dir D] [--f-gpu-dir D] [--suite-f P] [--suite-g P] [--out P]

Defaults: --gpu-dir artifacts/eng8a_f2/gpu, --f-gpu-dir artifacts/eng8a_f1/gpu (Build F's T22 lines),
--suite-f artifacts/eng8a_f1/suite/gpu_F/outcomes.json, --suite-g artifacts/eng8a_f2/suite/gpu_G/outcomes.json,
--out artifacts/eng8a_f2/GPU_VERDICT.json. Verdicts: GG4 rows (every gg4_G row passes), GG4 finite-V records (gg4_G's
records equal F's gf4_F and ga45_F records bitwise), GG5 mG5 (the killing row fails with the marker), GG4 suite
(scripts/eng8af2_compare.py, gpu_F vs gpu_G). Compared arrays are checked nonzero and non-constant first (L19); bitwise
= uint32 views after dtype and shape checks.

Prior art: scripts/eng8af1_gpu_verdict.py (ENG8A-F1, this repo). No other prior art known to me.
"""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


GPU = arg("--gpu-dir", os.path.join(ROOT, "artifacts/eng8a_f2/gpu"))
FGPU = arg("--f-gpu-dir", os.path.join(ROOT, "artifacts/eng8a_f1/gpu"))
SUITE_F = arg("--suite-f", os.path.join(ROOT, "artifacts/eng8a_f1/suite/gpu_F/outcomes.json"))
SUITE_G = arg("--suite-g", os.path.join(ROOT, "artifacts/eng8a_f2/suite/gpu_G/outcomes.json"))
OUT = arg("--out", os.path.join(ROOT, "artifacts/eng8a_f2/GPU_VERDICT.json"))
GF4_RECS = ([f"gf4_cpp_{e}_finite" for e in ("largest", "smallest")] +
            [f"gf4_f01_{m}_w{w}_base" for m in ("max4", "max7", "min0") for w in (0, 3)] +
            [f"gf4_f02_finite_lq{lq}_{d}" for lq in (1, 4) for d in ("bfloat16", "float32")])
GA_RECS = [f"ga4_finite_{c}_{d}" for c in ("band", "causal_mask", "negative") for d in ("float32", "bfloat16")] + ["ga5_finite"]


def result(line):
    p = os.path.join(GPU, line, "RESULT.json")
    return json.load(open(p)) if os.path.exists(p) else None


def failed(r):
    return not r["passed"] and not r["skipped"] and r["exit"] != 0


def informative(a):
    fin = a[np.isfinite(a)]
    return bool(fin.size and np.any(fin != 0) and np.unique(fin).size > 1)


def bitwise(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return "dtype/shape differ"
    if not informative(b):
        return "reference not informative"
    return "equal" if np.array_equal(np.ascontiguousarray(a).view(np.uint32), np.ascontiguousarray(b).view(np.uint32)) \
        else "DIFFER"


def compare(dir_g, dir_f, names):
    out = {}
    for n in names:
        pg, pf = os.path.join(dir_g, n + ".npy"), os.path.join(dir_f, n + ".npy")
        out[n] = bitwise(np.load(pg), np.load(pf)) if os.path.exists(pg) and os.path.exists(pf) else "missing"
    return out


def main():
    v = {"inputs": {"gpu_dir": GPU, "f_gpu_dir": FGPU, "suite_f": SUITE_F, "suite_g": SUITE_G}}
    g4, m5 = result("gg4_G"), result("mut_mG5")
    if g4:
        rows = {r["row"]: r["passed"] for r in g4["rows"]}
        v["GG4_rows_G"] = {"rows": rows, "verdict": "PASS" if len(rows) == 32 and all(rows.values()) else "FAIL"}
        rec = os.path.join(GPU, "gg4_G", "records")
        cmp = compare(rec, os.path.join(FGPU, "gf4_F", "records"), GF4_RECS)
        cmp.update(compare(rec, os.path.join(FGPU, "ga45_F", "records"), GA_RECS))
        v["GG4_finite_G_vs_F"] = {"records": cmp, "verdict": "PASS" if all(x == "equal" for x in cmp.values()) else "FAIL"}
    else:
        v["GG4_rows_G"] = v["GG4_finite_G_vs_F"] = {"verdict": "NOT RUN"}
    if m5:
        kills = [r["row"] for r in m5["rows"] if failed(r) and "ENG8_MUTANT_LINE mG5" in r["markers"]]
        v["GG5_GPU_mutant"] = {"mG5": {"killing_rows": kills, "verdict": "KILLED" if kills else "SURVIVED"}}
    else:
        v["GG5_GPU_mutant"] = {"mG5": {"verdict": "NOT RUN"}}
    if os.path.exists(SUITE_F) and os.path.exists(SUITE_G):
        out = os.path.join(os.path.dirname(OUT), "GG4_GPU_COMPARE.json")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af2_compare.py"), SUITE_F, SUITE_G,
                            out], capture_output=True, text=True, timeout=300)
        v["GG4_suite"] = {"compare_exit": p.returncode, "summary": p.stdout.strip()[-400:],
                          "verdict": json.load(open(out))["verdict"] if os.path.exists(out) else "ERROR"}
    else:
        v["GG4_suite"] = {"verdict": "NOT RUN"}
    with open(OUT, "w") as f:
        json.dump(v, f, indent=1)
    print(json.dumps({k: x.get("verdict") if "verdict" in x else {m: y["verdict"] for m, y in x.items()}
                      for k, x in v.items() if k != "inputs"}))


if __name__ == "__main__":
    main()
