"""ENG8A-F5 GPU verdict, run after the lead's GPU lines (post-device only; no GPU use). Adapted from
scripts/eng8af4_gpu_verdict.py.

  python3 -B -P scripts/eng8af5_gpu_verdict.py [--gpu-dir D] [--i-gpu-dir D] [--suite-f P] [--suite-j P] [--out P]

Defaults: --gpu-dir artifacts/eng8a_f5/gpu, --i-gpu-dir artifacts/eng8a_f4/gpu (Build I's T23 lines),
--suite-f artifacts/eng8a_f1/suite/gpu_F/outcomes.json, --suite-j artifacts/eng8a_f5/suite/gpu_J/outcomes.json,
--out artifacts/eng8a_f5/GPU_VERDICT.json. Verdicts:
- GM3_rows_J: every gm3_J row passes (12);
- GM3_records_J_vs_I: each of gm3_J's 14 records (F3's forward and gradient records, F4's in-place and rank gradient
  records) equals Build I's gl3_I record bitwise (R-M4); "NOT RUN" when I's records are absent;
- GM3_suite: scripts/eng8af5_compare.py gm3_gpu, gpu_F vs gpu_J.
Compared arrays are checked nonzero and non-constant first over their finite values (L19); bitwise = uint32 views after
dtype and shape checks.

Prior art: scripts/eng8af4_gpu_verdict.py (ENG8A-F4, this repo). No other prior art known to me.
"""
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


GPU = arg("--gpu-dir", os.path.join(ROOT, "artifacts/eng8a_f5/gpu"))
IGPU = arg("--i-gpu-dir", os.path.join(ROOT, "artifacts/eng8a_f4/gpu"))
SUITE_F = arg("--suite-f", os.path.join(ROOT, "artifacts/eng8a_f1/suite/gpu_F/outcomes.json"))
SUITE_J = arg("--suite-j", os.path.join(ROOT, "artifacts/eng8a_f5/suite/gpu_J/outcomes.json"))
OUT = arg("--out", os.path.join(ROOT, "artifacts/eng8a_f5/GPU_VERDICT.json"))
DTYPES = ("float32", "float16", "bfloat16")
RECS = ([f"gk3_nan_to_num_{k}_{d}" for k in ("fwd", "grad") for d in DTYPES] +
        [f"gl3_inplace_{w}_{d}_grad" for w in ("to_inf", "to_finite") for d in DTYPES] +
        [f"gl3_rank_{c}_grad" for c in ("rank9", "rank10")])
GM3_ROWS = 12


def result(d, line):
    p = os.path.join(d, line, "RESULT.json")
    return json.load(open(p)) if os.path.exists(p) else None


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


def main():
    v = {"inputs": {"gpu_dir": GPU, "i_gpu_dir": IGPU, "suite_f": SUITE_F, "suite_j": SUITE_J}}
    g3 = result(GPU, "gm3_J")
    gi = result(IGPU, "gl3_I")
    if g3:
        rows = {r["row"]: r["passed"] for r in g3["rows"]}
        v["GM3_rows_J"] = {"rows": rows, "verdict": "PASS" if len(rows) == GM3_ROWS and all(rows.values()) else "FAIL"}
        if gi:
            rj, ri = os.path.join(GPU, "gm3_J", "records"), os.path.join(IGPU, "gl3_I", "records")
            cmp = {}
            for n in RECS:
                a, b = load(rj, n), load(ri, n)
                cmp[n] = "missing" if a is None or b is None else bitwise(a, b)
            v["GM3_records_J_vs_I"] = {"records": cmp,
                                       "verdict": "PASS" if all(x == "equal" for x in cmp.values()) else "FAIL"}
        else:
            v["GM3_records_J_vs_I"] = {"verdict": "NOT RUN"}
    else:
        v["GM3_rows_J"] = {"verdict": "NOT RUN"}
        v["GM3_records_J_vs_I"] = {"verdict": "NOT RUN"}
    if os.path.exists(SUITE_F) and os.path.exists(SUITE_J):
        out = os.path.join(os.path.dirname(OUT), "GM3_GPU_COMPARE.json")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af5_compare.py"), "gm3_gpu",
                            SUITE_F, SUITE_J, out], capture_output=True, text=True, timeout=300)
        v["GM3_suite"] = {"compare_exit": p.returncode, "summary": p.stdout.strip()[-400:],
                          "verdict": json.load(open(out))["verdict"] if os.path.exists(out) else "ERROR"}
    else:
        v["GM3_suite"] = {"verdict": "NOT RUN"}
    with open(OUT, "w") as f:
        json.dump(v, f, indent=1)
    print(json.dumps({k: x["verdict"] for k, x in v.items() if k != "inputs"}))


if __name__ == "__main__":
    main()
