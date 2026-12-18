"""ENG8-M1 r2 GPU verdicts (arm P2): scripts/eng8m1_gpu_verdict.py with the literals in artifacts/eng8m1/r2/COPIED_SCRIPTS.json changed (BASE, arm P2, receipts, scratch, labels). Round 1 text: ENG8-M1 M5 GPU verdicts: scripts/eng8hf4_gpu_verdict.py with the literals in artifacts/eng8m1/r2/COPIED_SCRIPTS.json changed (arm P lines, receipts). ENG8H-F4 text: GPU verdicts (scripts/eng8hf3_h2_gpu_verdict.py with lines and arms changed to H3, the cost summary
dropped and the xent_H3 verdict added) from the staged lines' RESULT.json files -> artifacts/eng8m1/r2/GPU_VERDICT.json.

  python3 -B -P scripts/eng8m1r2_gpu_verdict.py

GH5 (gh5_P2): PASS when every one of the 21 registered rows ran (probe exit 0, a row record), raised RuntimeError with
exactly its registered message, made 0 calls of eng8hf1_gates.WORK_F (launch, configuration push, fill, copy, cuBLAS,
cudaFuncSetAttribute) in the counted window, and every CUDA operand's bytes sha256 and revision equal their values at
creation, each first checked nonzero and non-constant at full width (L19; a one-element operand needs only to be
nonzero). A missing line or row is NOT RUN.
XENT (xent_P2): PASS when the child exited 0 and every XENT_CLASS row raised RuntimeError with exactly
"ew_binary: a must be a CUDA tensor (got host storage)" and 0 WORK_F calls; every XENT_FIRST row raised its registered
type with a message starting with its registered prefix and 0 WORK_F calls; every XENT_CONTROL row returned a finite
nonzero value within tolerance * max(1, |reference|) of the float64 reference, with both inputs nonzero and
non-constant at full width (L19); and the row counts equal the step's lists.
The suite reading is scripts/eng8m1r2_classify.py --lanes gpu against artifacts/eng8m1/r2/EXPECTED_P2.json.

Prior art: no prior art known to me beyond receipt checks (ENG8-A/ENG8-H/ENG8H-F1 to F3 GPU verdict scripts, this repo).
"""
import ast
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from eng8hf1_gates import work_f  # noqa: E402

N_ROWS = 21
STEP = os.path.join(ROOT, "scripts/eng8m1r2_gpu_step.py")


def step_lists():
    tree = ast.parse(open(STEP).read())
    keep = [n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id in
            ("REFUSAL", "OVERFLOW", "XENT_CLASS", "XENT_FIRST", "XENT_CONTROL", "GH5_ROWS")]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), STEP, "exec"), ns)
    return ns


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


def xent(result):
    if result is None:
        return {"verdict": "NOT RUN"}
    ns = step_lists()
    rec = result.get("record")
    if result.get("child_exit") != 0 or rec is None:
        return {"verdict": "FAIL", "why": ["no child record"], "stderr_tail": result.get("stderr_tail")}
    rows, bad = [], []
    for r in rec["class"]:
        why = []
        if r.get("outcome") != "raised" or r.get("exc_type") != "RuntimeError" or r.get("message") != ns["REFUSAL"]:
            why.append(f"outcome {r.get('outcome')} {r.get('exc_type')} {r.get('message')!r}")
        if work_f(r):
            why.append(f"work calls {work_f(r)}")
        rows.append({"group": "class", "name": r["name"], "ok": not why, "why": why})
    for r in rec["first"]:
        why = []
        if r.get("outcome") != "raised" or r.get("exc_type") != r["expected_type"] or \
                not (r.get("message") or "").startswith(r["expected_prefix"]):
            why.append(f"outcome {r.get('outcome')} {r.get('exc_type')} {r.get('message')!r}")
        if work_f(r):
            why.append(f"work calls {work_f(r)}")
        rows.append({"group": "first", "name": r["name"], "ok": not why, "why": why})
    for r in rec["control"]:
        why = []
        v, w = r.get("value"), r.get("reference")
        if r.get("outcome") != "ok" or v is None or not math.isfinite(v) or v == 0.0:
            why.append(f"value {v} outcome {r.get('outcome')} {r.get('message')!r}")
        elif abs(v - w) > r["tolerance"] * max(1.0, abs(w)):
            why.append(f"value {v} reference {w}")
        for k in ("logits", "onehot"):
            s = r.get(k) or {}
            if not (s.get("nonzero") == s.get("numel") and s.get("distinct", 0) > 1):
                why.append(f"{k} zero or constant (L19): {s}")
        rows.append({"group": "control", "name": r["name"], "ok": not why, "why": why, "value": v, "reference": w})
    bad = [r for r in rows if not r["ok"]]
    counts_ok = (len(rec["class"]), len(rec["first"]), len(rec["control"])) == \
        (len(ns["XENT_CLASS"]), len(ns["XENT_FIRST"]), len(ns["XENT_CONTROL"]))
    return {"verdict": "PASS" if counts_ok and not bad else "FAIL", "rows": rows, "counts_ok": counts_ok}


def load(line):
    p = os.path.join(ROOT, "artifacts/eng8m1/r2/gpu", line, "RESULT.json")
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    res = {"GH5": gh5(load("gh5_P2")), "XENT": xent(load("xent_P2"))}
    with open(os.path.join(ROOT, "artifacts/eng8m1/r2/GPU_VERDICT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("GH5", res["GH5"]["verdict"], "XENT", res["XENT"]["verdict"])


if __name__ == "__main__":
    main()
