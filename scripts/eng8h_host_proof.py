"""ENG8-H L79 host proof and L48 post-device drive, GPU hidden (CUDA_VISIBLE_DEVICES=99), Build E (and B for cost).

  python3 -B -P scripts/eng8h_host_proof.py      -> artifacts/eng8h/HOST_PROOF.json

Rows:
- gh5_standin: the 19 GH5 rows of scripts/eng8h_gpu_step.py through scripts/eng8h_probe.py on Build E under the
  runtime stand-in (operands made, the call refused); each must match its registered refusal with 0 work calls.
- gh5_gpu_lane_hidden: the same rows through the probe's gpu lane with the GPU hidden, which stops at the first
  GPU-only call (the first CUDA-labelled operand's allocation fails with no device).
- gh5_verdict: eng8h_gpu_verdict.gh5 driven on a RESULT.json constructed from the stand-in rows (must PASS) and on
  three constructed failing variants (wrong message, a recorded launch, a moved revision; each must FAIL).
- cost: the step's COST_CHILD on Builds B and E under the stand-in (timings meaningless; the record is produced), and
  eng8h_gpu_verdict.gh9 on a constructed result.
- interlock: the step's e_series_clean (loaded from its source without the lease check) on constructed gpu_E series:
  complete and clean -> allowed; incomplete -> refused; a failure carrying G's refusal text -> refused.

Prior art: ENG5/ENG6/ENG8-A host proofs (this repo). No other prior art known to me.
"""
import ast
import copy
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng8h_gpu_verdict as V  # noqa: E402

STEP = os.path.join(ROOT, "scripts/eng8h_gpu_step.py")


def step_names():
    tree = ast.parse(open(STEP).read())
    keep = [n for n in tree.body if isinstance(n, (ast.Assign, ast.FunctionDef)) and (
        (isinstance(n, ast.Assign) and n.targets[0].id in ("GH5_ROWS", "COST_CHILD", "REFUSAL_TEXT")) or
        (isinstance(n, ast.FunctionDef) and n.name == "e_series_clean"))]
    ns = {"glob": __import__("glob"), "json": json, "os": os}
    exec(compile(ast.Module(body=keep, type_ignores=[]), STEP, "exec"), ns)
    return ns


def probe_row(pkg, key, mode, lane):
    with tempfile.TemporaryDirectory(dir="/tmp/eng8h_tmp") as d:
        out = os.path.join(d, "r.json")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8h_probe.py"), pkg, out,
                            "--lane", lane, "--modes", mode, "--only", key], capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="99"))
        return p.returncode, (json.load(open(out))["rows"][0] if p.returncode == 0 else None), p.stderr[-400:]


def main():
    ns = step_names()
    pkg_e = os.path.join(ROOT, "tensor_cuda/build-eng8h/E/pkg")
    pkg_b = os.path.join(ROOT, "tensor_cuda/build-eng8h/B/pkg")
    res = {"method": __doc__, "env": {"CUDA_VISIBLE_DEVICES": "99"}}
    standin, hidden = [], []
    for key, mode, want in ns["GH5_ROWS"]:
        rc, row, err = probe_row(pkg_e, key, mode, "standin")
        standin.append({"key": key, "mode": mode, "expected": want, "probe_exit": rc, "row": row, "stderr_tail": err})
        rc2, row2, err2 = probe_row(pkg_e, key, mode, "gpu")
        hidden.append({"key": key, "mode": mode, "probe_exit": rc2,
                       "stopped_at": None if row2 is None else {k: row2.get(k) for k in ("outcome", "message")}})
    built = {"rows": standin}
    res["gh5_standin"] = V.gh5(built)
    res["gh5_gpu_lane_hidden"] = hidden
    variants = {}
    for name, fn in (("wrong_message", lambda r: r["row"].__setitem__("message", "CUDA error at x")),
                     ("recorded_launch", lambda r: r["row"]["cuda_calls_by_function"].__setitem__("cudaLaunchKernel", 1)),
                     ("moved_revision", lambda r: next(iter(r["row"]["operands_after"].values())).__setitem__(
                         "revision", 99))):
        bad = copy.deepcopy(built)
        target = next(r for r in bad["rows"] if r["row"] and r["row"].get("operands_after"))
        fn(target)
        variants[name] = V.gh5(bad)["verdict"]
    res["gh5_verdict"] = {"constructed_pass": V.gh5(built)["verdict"], "constructed_fail_variants": variants,
                          "missing_line": V.gh5(None)["verdict"],
                          "self_test_ok": V.gh5(built)["verdict"] == "PASS" and all(v == "FAIL" for v in variants.values())}
    fake = "/tmp/eng8h_shim/eng8h_fakert.so"
    cost = []
    for arm, pkg in (("B", pkg_b), ("E", pkg_e)):
        p = subprocess.run([sys.executable, "-B", "-P", "-c", ns["COST_CHILD"], pkg], capture_output=True, text=True,
                           timeout=600, env=dict(os.environ, CUDA_VISIBLE_DEVICES="99", LD_PRELOAD=fake,
                                                 PYTHONDONTWRITEBYTECODE="1"))
        ls = [x for x in p.stdout.splitlines() if x.startswith("ENG8HCOST ")]
        cost.append({"arm": arm, "exit": p.returncode, "record_present": bool(ls),
                     "record": json.loads(ls[-1][10:]) if ls else None, "stderr_tail": p.stderr[-400:]})
    res["cost_standin"] = cost
    res["gh9_constructed"] = V.gh9({"runs": [{"arm": a, "record": {"decode_ms": d, "gemv_ms": g}} for a, d, g in
                                             (("B", 1.0, 2.0), ("E", 1.1, 2.0), ("B", 1.0, 2.0), ("E", 1.1, 2.2))]})
    inter = {}
    for case in ("clean", "incomplete", "refusal_in_failure"):
        with tempfile.TemporaryDirectory(dir="/tmp/eng8h_tmp") as d:
            sd = os.path.join(d, "artifacts/eng8h/suite/gpu_E/part_1")
            os.makedirs(sd)
            json.dump({"complete": case != "incomplete"}, open(os.path.join(os.path.dirname(sd), "outcomes.json"), "w"))
            fails = {"t::x": "AssertionError: ew_unary: a " + ns["REFUSAL_TEXT"]} if case == "refusal_in_failure" else {}
            json.dump({"failures": fails}, open(os.path.join(sd, "outcomes.json"), "w"))
            ns["ROOT"] = d
            ok, why = ns["e_series_clean"]()
            inter[case] = {"allowed": ok, "detail": why}
    res["interlock"] = inter
    res["interlock_ok"] = inter["clean"]["allowed"] and not inter["incomplete"]["allowed"] and \
        not inter["refusal_in_failure"]["allowed"]
    with open(os.path.join(ROOT, "artifacts/eng8h/HOST_PROOF.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("gh5_standin", res["gh5_standin"]["verdict"], "verdict self-test", res["gh5_verdict"]["self_test_ok"],
          "cost records", [c["record_present"] for c in cost], "interlock", res["interlock_ok"])


if __name__ == "__main__":
    main()
