"""ENG8A-F1 GPU verdict, run after the lead's GPU lines (post-device only; no GPU use).

  python3 -B -P scripts/eng8af1_gpu_verdict.py [--gpu-dir D] [--e-gpu-dir D] [--suite-e P] [--suite-f P] [--out P]

Defaults: --gpu-dir artifacts/eng8a_f1/gpu, --e-gpu-dir artifacts/eng8a/gpu (ENG8-A's recorded Build E lines),
--suite-e artifacts/eng8a/suite/gpu_E/outcomes.json, --suite-f artifacts/eng8a_f1/suite/gpu_F/outcomes.json,
--out artifacts/eng8a_f1/GPU_VERDICT.json. Verdicts: GF4 (gf4_F all rows pass; ga45_F all rows pass and its finite-V
records equal Build E's bitwise; gf4 finite records F vs E bitwise), GF0-F02 on device (gf4_E's 1-row-query F02 rows fail),
GPU mutants (killing row fails with the marker), GF6 (scripts/eng8af1_compare.py, gpu_E vs gpu_F). Compared arrays are
checked nonzero and non-constant first (L19); bitwise = uint32 views after dtype and shape checks.

Prior art: scripts/eng8a_gpu_verdict.py (ENG8-A, this repo). No other prior art known to me.
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


GPU = arg("--gpu-dir", os.path.join(ROOT, "artifacts/eng8a_f1/gpu"))
EGPU = arg("--e-gpu-dir", os.path.join(ROOT, "artifacts/eng8a/gpu"))
SUITE_E = arg("--suite-e", os.path.join(ROOT, "artifacts/eng8a/suite/gpu_E/outcomes.json"))
SUITE_F = arg("--suite-f", os.path.join(ROOT, "artifacts/eng8a_f1/suite/gpu_F/outcomes.json"))
OUT = arg("--out", os.path.join(ROOT, "artifacts/eng8a_f1/GPU_VERDICT.json"))
E_FAIL = {f"test_gf4_f01_extreme_first_query[{f}-{w}]" for f in (2 ** 63 - 1, 2 ** 63 - 4) for w in (0, 3)} | \
         {f"test_gf4_f02_causal_rows_from_query[1-{d}]" for d in ("float32", "bfloat16")}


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


def compare_dirs(dir_f, dir_e, names):
    out = {}
    for n in names:
        pf, pe = os.path.join(dir_f, n + ".npy"), os.path.join(dir_e, n + ".npy")
        out[n] = bitwise(np.load(pf), np.load(pe)) if os.path.exists(pf) and os.path.exists(pe) else "missing"
    return out


def main():
    v = {"inputs": {"gpu_dir": GPU, "e_gpu_dir": EGPU, "suite_e": SUITE_E, "suite_f": SUITE_F}}
    f4, e4, ga, m2, m6 = (result(n) for n in ("gf4_F", "gf4_E", "ga45_F", "mut_mF2", "mut_mF6"))
    if f4:
        rows = {r["row"]: r["passed"] for r in f4["rows"]}
        v["GF4_new_rows_F"] = {"rows": rows, "verdict": "PASS" if rows and all(rows.values()) else "FAIL"}
    else:
        v["GF4_new_rows_F"] = {"verdict": "NOT RUN"}
    if e4:
        fails = {r["row"] for r in e4["rows"] if failed(r)}
        passes = {r["row"] for r in e4["rows"] if r["passed"]}
        v["GF0_F02_device_on_E"] = {"rows_failed": sorted(fails & {x for x in E_FAIL if "f02" in x}),
                                    "verdict": "REPRODUCED" if {x for x in E_FAIL if "f02" in x} <= fails else "NOT REPRODUCED"}
        v["GF4_E_contrast"] = {"failed": sorted(fails), "passed": sorted(passes),
                               "verdict": "AS EXPECTED" if fails == E_FAIL and len(passes) == len(e4["rows"]) - len(E_FAIL)
                               else "UNEXPECTED"}
    else:
        v["GF0_F02_device_on_E"] = v["GF4_E_contrast"] = {"verdict": "NOT RUN"}
    if f4 and e4:
        names = sorted({os.path.basename(p)[:-4] for p in glob.glob(os.path.join(GPU, "gf4_F", "records", "*.npy"))})
        cmp = compare_dirs(os.path.join(GPU, "gf4_F", "records"), os.path.join(GPU, "gf4_E", "records"), names)
        must = [n for n in names if n.startswith(("gf4_f02_finite", "gf4_cpp_"))]
        v["GF4_finite_F_vs_E"] = {"records": cmp, "verdict": "PASS" if must and all(cmp[n] == "equal" for n in must)
                                  and all(x in ("equal", "missing") for x in cmp.values()) else "FAIL"}
    if ga:
        rows = {r["row"]: r["passed"] for r in ga["rows"]}
        rec_f = os.path.join(GPU, "ga45_F", "records")
        cmp = compare_dirs(rec_f, os.path.join(EGPU, "ga4_E", "records"),
                           [f"ga4_finite_{c}_{d}" for c in ("band", "causal_mask", "negative") for d in ("float32", "bfloat16")])
        cmp.update(compare_dirs(rec_f, os.path.join(EGPU, "ga5_E", "records"), ["ga5_finite"]))
        v["GF4_GA4_GA5_rerun_F"] = {"rows": rows, "records_vs_E": cmp,
                                    "verdict": "PASS" if rows and all(rows.values()) and all(x == "equal" for x in cmp.values())
                                    else "FAIL"}
    else:
        v["GF4_GA4_GA5_rerun_F"] = {"verdict": "NOT RUN"}
    muts = {}
    for mid, res in (("mF2", m2), ("mF6", m6)):
        if not res:
            muts[mid] = {"verdict": "NOT RUN"}
            continue
        kills = [r["row"] for r in res["rows"] if failed(r) and f"ENG8_MUTANT_LINE {mid}" in r["markers"]]
        muts[mid] = {"killing_rows": kills, "verdict": "KILLED" if kills else "SURVIVED"}
    v["GF7_GPU_mutants"] = muts
    if os.path.exists(SUITE_F) and os.path.exists(SUITE_E):
        out = os.path.join(os.path.dirname(OUT), "GF6_GPU_COMPARE.json")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af1_compare.py"), SUITE_E, SUITE_F,
                            out], capture_output=True, text=True, timeout=300)
        v["GF6"] = {"compare_exit": p.returncode, "summary": p.stdout.strip()[-400:],
                    "verdict": json.load(open(out))["verdict"] if os.path.exists(out) else "ERROR"}
    else:
        v["GF6"] = {"verdict": "NOT RUN"}
    with open(OUT, "w") as f:
        json.dump(v, f, indent=1)
    print(json.dumps({k: x.get("verdict") if isinstance(x, dict) and "verdict" in x else
                      {m: y["verdict"] for m, y in x.items()} if k == "GF7_GPU_mutants" else None
                      for k, x in v.items() if k != "inputs"}))


if __name__ == "__main__":
    main()
