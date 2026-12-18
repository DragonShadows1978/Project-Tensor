"""ENG8H-F1 GPU verdicts from the staged lines' RESULT.json files -> artifacts/eng8h_f1/GPU_VERDICT.json.

  python3 -B -P scripts/eng8hf1_gpu_verdict.py

GH5 (gh5_F): PASS when every one of the 21 registered rows ran (probe exit 0, a row record), raised RuntimeError with
exactly its registered message, made 0 calls of eng8hf1_gates.WORK_F (launch, configuration push, fill, copy, cuBLAS,
cudaFuncSetAttribute) in the counted window, and every CUDA operand's bytes sha256 and revision equal their values at
creation, each first checked nonzero and non-constant at full width (L19; a one-element operand needs only to be
nonzero). A missing line or row is NOT RUN.
GH9 (cost_BEF): report only -- per arm the decode and GEMV medians and the F/E and F/B ratios of the per-arm means.
GH7 is scripts/eng8hf1_compare.py artifacts/eng8h/suite/gpu_E artifacts/eng8h_f1/suite/gpu_F ... --gate --lane gpu.

Prior art: no prior art known to me beyond receipt checks (ENG8-A/ENG8-H GPU verdict scripts, this repo).
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from eng8hf1_gates import work_f  # noqa: E402

N_ROWS = 21


def gh5(result):
    if result is None:
        return {"verdict": "NOT RUN"}
    rows, bad = [], []
    for r in result.get("rows", []):
        row = r.get("row")
        why = []
        if r.get("probe_exit") != 0 or row is None:
            why.append("no row record")
        else:
            if row.get("outcome") != "raised" or row.get("exc_type") != "RuntimeError":
                why.append(f"outcome {row.get('outcome')}")
            if row.get("message") != r["expected"]:
                why.append(f"message {row.get('message')!r}")
            if work_f(row):
                why.append(f"work calls {work_f(row)}")
            for name, s0 in (row.get("operands_before") or {}).items():
                s1 = (row.get("operands_after") or {}).get(name)
                if not (s0.get("nonzero", 0) > 0 and (s0.get("numel") == 1 or s0.get("nonconstant"))):
                    why.append(f"operand {name} zero or constant at creation (L19)")
                if s1 is None or s1["sha256"] != s0["sha256"] or s1["revision"] != s0["revision"]:
                    why.append(f"operand {name} changed")
        rows.append({"key": r["key"], "mode": r["mode"], "ok": not why, "why": why})
        bad += why
    n = len(result.get("rows", []))
    return {"verdict": "PASS" if n == N_ROWS and not bad else "FAIL", "rows": rows}


def gh9(result):
    if result is None:
        return {"verdict": "NOT RUN"}
    per = {}
    for r in result.get("runs", []):
        per.setdefault(r["arm"], []).append(r.get("record") or {})
    out = {"report_only": True, "runs": result.get("runs")}
    try:
        mean = {a: {k: sum(x[k] for x in v) / len(v) for k in ("decode_ms", "gemv_ms")} for a, v in per.items()}
        out.update(mean_ms=mean, F_over_E={k: mean["F"][k] / mean["E"][k] for k in ("decode_ms", "gemv_ms")},
                   F_over_B={k: mean["F"][k] / mean["B"][k] for k in ("decode_ms", "gemv_ms")})
    except (KeyError, ZeroDivisionError, TypeError):
        out["incomplete"] = True
    return out


def load(line):
    p = os.path.join(ROOT, "artifacts/eng8h_f1/gpu", line, "RESULT.json")
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    res = {"GH5": gh5(load("gh5_F")), "GH9": gh9(load("cost_BEF"))}
    with open(os.path.join(ROOT, "artifacts/eng8h_f1/GPU_VERDICT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("GH5", res["GH5"]["verdict"], "GH9", "report" if "mean_ms" in res["GH9"] else res["GH9"].get("verdict"))


if __name__ == "__main__":
    main()
