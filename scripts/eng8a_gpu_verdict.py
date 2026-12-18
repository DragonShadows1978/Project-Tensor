"""ENG8-A GPU verdicts after the lead's lines: GA3, GA4 (with Build B against Build E finite-V outputs, bitwise), GA5,
W1b and the GPU mutants. Reads artifacts/eng8a/gpu/<line>/RESULT.json (and records/*.npy); writes
artifacts/eng8a/GPU_VERDICT.json.

  python3 -B -P scripts/eng8a_gpu_verdict.py [<gpu dir> <out.json>]

Prior art: ENG5's eng5_gpu_verdict.py (this repo). No other prior art known to me.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FINITE = [f"ga4_finite_{c}_{d}" for d in ("float32", "bfloat16") for c in ("band", "causal_mask", "negative")]


def load(d, line):
    p = os.path.join(d, line, "RESULT.json")
    return json.load(open(p)) if os.path.exists(p) else None


def rows_pass(res, names=None):
    if not res:
        return None
    rows = [r for r in res["rows"] if names is None or r["row"] in names]
    return bool(rows) and all(r["passed"] for r in rows)


def informative(a):
    fin = a[np.isfinite(a)]
    return bool(fin.size and np.any(fin != 0) and np.unique(fin).size > 1)


def verdict(d):
    out = {}
    b3, e3 = load(d, "ga3_B"), load(d, "ga3_E")
    if b3 and e3 and b3.get("record") and e3.get("record"):
        bn, en = b3["record"]["next"], e3["record"]["next"]
        b_defect = bn["outcome"] == "raised" and "out of memory" in bn["message"].lower()
        e_ok = e3["record"]["oom"]["outcome"] == "raised" and en["outcome"] == "ok" and en["values"] == [2.0] * 4
        out["GA3"] = {"B_stale_oom_at_next_upload": b_defect, "B_next": bn, "E_next": en, "E_ok": e_ok,
                      "verdict": "PASS" if b_defect and e_ok else "FAIL"}
    else:
        out["GA3"] = {"verdict": "NOT RUN"}
    b4, e4 = load(d, "ga4_B"), load(d, "ga4_E")
    if b4 and e4:
        cmp = {}
        for name in FINITE:
            pb, pe = (os.path.join(d, l, "records", name + ".npy") for l in ("ga4_B", "ga4_E"))
            if not (os.path.exists(pb) and os.path.exists(pe)):
                cmp[name] = "missing"
                continue
            a, b = np.load(pb), np.load(pe)
            cmp[name] = ("equal" if a.dtype == b.dtype and a.shape == b.shape and informative(b) and
                         np.array_equal(a.view(np.uint32), b.view(np.uint32)) else "DIFFERENT")
        e_ok = rows_pass(e4)
        b_excl = {r["row"]: r["passed"] for r in b4["rows"] if "finite_v_record" not in r["row"]}
        out["GA4"] = {"E_all_rows_pass": e_ok, "finite_v_B_vs_E_bitwise": cmp,
                      "B_exclusion_rows_passed": b_excl,
                      "verdict": "PASS" if e_ok and all(v == "equal" for v in cmp.values()) else "FAIL"}
    else:
        out["GA4"] = {"verdict": "NOT RUN"}
    e5 = load(d, "ga5_E")
    out["GA5_GPU"] = {"verdict": "NOT RUN"} if not e5 else {
        "rows": {r["row"]: r["passed"] for r in e5["rows"]}, "verdict": "PASS" if rows_pass(e5) else "FAIL"}
    w = load(d, "w1b_E")
    out["GA7_W1b"] = {"verdict": "NOT RUN"} if not w else {"verdict": "PASS" if rows_pass(w) else "FAIL"}
    muts = {}
    for m in ("mA6", "mA7", "mA8", "mA12"):
        r = load(d, f"mut_{m}")
        if not r:
            muts[m] = "NOT RUN"
            continue
        killed = [x["row"] for x in r["rows"] if not x["passed"] and f"ENG8_MUTANT_LINE {m}" in x["markers"]]
        muts[m] = {"killing_rows": killed, "verdict": "KILLED" if killed else "SURVIVED"}
    out["GPU_mutants"] = muts
    c = load(d, "cost_BE")
    out["R_A8_cost_report"] = "NOT RUN" if not c else [{"arm": r["arm"], **(r["record"] or {})} for r in c["runs"]]
    return out


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "artifacts/eng8a/gpu")
    path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "artifacts/eng8a/GPU_VERDICT.json")
    v = verdict(d)
    with open(path, "w") as f:
        json.dump(v, f, indent=1)
    print(json.dumps({k: (x.get("verdict") if isinstance(x, dict) and "verdict" in x else x) for k, x in v.items()}))


if __name__ == "__main__":
    main()
