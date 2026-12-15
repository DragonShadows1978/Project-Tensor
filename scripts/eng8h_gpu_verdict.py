"""ENG8-H GPU verdicts from the staged lines' RESULT.json files -> artifacts/eng8h/GPU_VERDICT.json.

  python3 -B -P scripts/eng8h_gpu_verdict.py

GH5 (gh5_E): PASS when every registered row ran (probe exit 0, a row record), raised RuntimeError with exactly its
registered refusal, made 0 launch, copy, fill and cuBLAS calls in the counted window, and every CUDA operand's bytes
sha256 and revision equal their values at creation. A missing line or row is NOT RUN, never a pass.
GH9 (cost_BE): report only -- per arm the decode and GEMV medians and E/B ratios of the means of the two runs per arm.
GH7 is scripts/eng8h_compare.py gpu_B gpu_E artifacts/eng8h/GH7_GPU_COMPARE.json.

Prior art: no prior art known to me beyond receipt checks (ENG8-A's eng8a_gpu_verdict.py, this repo).
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = ("cudaLaunchKernel", "cudaMemcpy", "cudaMemcpyAsync", "cudaMemcpy2DAsync", "cudaMemset", "cudaMemsetAsync")


def work(row):
    c = row.get("cuda_calls_by_function", {})
    return {k: v for k, v in c.items() if k in WORK or (k.startswith("cublas") and k not in (
        "cublasGetStatusName", "cublasGetStatusString"))}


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
            if work(row):
                why.append(f"work calls {work(row)}")
            for name, s0 in (row.get("operands_before") or {}).items():
                s1 = (row.get("operands_after") or {}).get(name)
                if s1 is None or s1["sha256"] != s0["sha256"] or s1["revision"] != s0["revision"]:
                    why.append(f"operand {name} changed")
        rows.append({"key": r["key"], "mode": r["mode"], "ok": not why, "why": why})
        bad += why
    n = len(result.get("rows", []))
    return {"verdict": "PASS" if n == 19 and not bad else "FAIL", "rows": rows}


def gh9(result):
    if result is None:
        return {"verdict": "NOT RUN"}
    per = {}
    for r in result.get("runs", []):
        rec = r.get("record") or {}
        per.setdefault(r["arm"], []).append(rec)
    out = {"report_only": True, "runs": result.get("runs")}
    try:
        mean = {a: {k: sum(x[k] for x in v) / len(v) for k in ("decode_ms", "gemv_ms")} for a, v in per.items()}
        out.update(mean_ms=mean, E_over_B={k: mean["E"][k] / mean["B"][k] for k in ("decode_ms", "gemv_ms")})
    except (KeyError, ZeroDivisionError, TypeError):
        out["incomplete"] = True
    return out


def load(line):
    p = os.path.join(ROOT, "artifacts/eng8h/gpu", line, "RESULT.json")
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    res = {"GH5": gh5(load("gh5_E")), "GH9": gh9(load("cost_BE"))}
    with open(os.path.join(ROOT, "artifacts/eng8h/GPU_VERDICT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("GH5", res["GH5"]["verdict"], "GH9", "report" if "mean_ms" in res["GH9"] else res["GH9"].get("verdict"))


if __name__ == "__main__":
    main()
