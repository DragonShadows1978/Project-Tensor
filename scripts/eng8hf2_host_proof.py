"""ENG8H-F2 L79 host proof and L48 post-device drive (copy of scripts/eng8hf1_host_proof.py, lines and arms changed),
GPU hidden (CUDA_VISIBLE_DEVICES=99), Build G (and F for cost).

  python3 -B -P scripts/eng8hf2_host_proof.py      -> artifacts/eng8h_f2/HOST_PROOF.json

Rows:
- gh5_standin: the 21 GH5 rows of scripts/eng8hf2_gpu_step.py through scripts/eng8h_probe.py on Build G under the
  runtime stand-in (operands made, the call refused); judged by eng8hf2_gpu_verdict.gh5 (must PASS).
- gh5_gpu_lane_hidden: the same rows through the probe's gpu lane with the GPU hidden, up to the first GPU-only call
  (the first CUDA-labelled operand's allocation fails with no device; an all-host row reaches the refusal).
- gh5_verdict: eng8hf2_gpu_verdict.gh5 on the stand-in result (PASS) and on three constructed failing variants (wrong
  message, a recorded launch, a moved revision; each FAIL), and on a missing line (NOT RUN).
- cost: the step's COST_CHILD on Builds F and G under the stand-in, interleaved F, G, F, G, F, G (kernels are not
  executed, so the backward cells' times are host time: their G - F difference is the CPU measure of R-HG5's snapshot
  cost, report only), and eng8hf2_gpu_verdict.gh9 on a constructed result.
- gh7_compare: eng8hf2_compare.py --gate --lane gpu on a constructed gpu_G series (Build F's gpu_F outcomes from T22
  plus the registered new IDs as skipped: PASS) and on one with an extra changed ID (FAIL).

Prior art: ENG5/ENG6/ENG8-A/ENG8-H/ENG8H-F1 host proofs (this repo). No other prior art known to me.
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
os.environ.setdefault("ENG8H_SCRATCH", "/tmp/eng8hf2")
import eng8hf2_gpu_verdict as V  # noqa: E402
import eng8h_probe as probe  # noqa: E402

STEP = os.path.join(ROOT, "scripts/eng8hf2_gpu_step.py")


def step_names():
    tree = ast.parse(open(STEP).read())
    keep = [n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id in ("GH5_ROWS", "COST_CHILD")]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), STEP, "exec"), ns)
    return ns


def probe_row(pkg, key, mode, lane):
    with tempfile.TemporaryDirectory(dir="/tmp/eng8hf2_tmp") as d:
        out = os.path.join(d, "r.json")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8h_probe.py"), pkg, out,
                            "--lane", lane, "--modes", mode, "--only", key], capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="99"))
        return p.returncode, (json.load(open(out))["rows"][0] if p.returncode == 0 else None), p.stderr[-400:]


def main():
    ns = step_names()
    pkg = {a: os.path.join(ROOT, f"tensor_cuda/build-eng8h/{a}/pkg") for a in "FG"}
    res = {"method": __doc__, "env": {"CUDA_VISIBLE_DEVICES": "99"}}
    standin, hidden = [], []
    for key, mode, want in ns["GH5_ROWS"]:
        rc, row, err = probe_row(pkg["G"], key, mode, "standin")
        standin.append({"key": key, "mode": mode, "expected": want, "probe_exit": rc, "row": row, "stderr_tail": err})
        rc2, row2, _ = probe_row(pkg["G"], key, mode, "gpu")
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
    _, _, fake = probe.build_shims()
    cost = []
    for arm in "FGFGFG":
        p = subprocess.run([sys.executable, "-B", "-P", "-c", ns["COST_CHILD"], pkg[arm]], capture_output=True,
                           text=True, timeout=600, env=dict(os.environ, CUDA_VISIBLE_DEVICES="99", LD_PRELOAD=fake,
                                                            PYTHONDONTWRITEBYTECODE="1"))
        ls = [x for x in p.stdout.splitlines() if x.startswith("ENG8HCOST ")]
        cost.append({"arm": arm, "exit": p.returncode, "record_present": bool(ls),
                     "record": json.loads(ls[-1][10:]) if ls else None, "stderr_tail": p.stderr[-400:]})
    res["cost_standin"] = cost
    res["cost_standin_summary"] = V.gh9({"runs": cost})
    res["gh9_constructed"] = V.gh9({"runs": [{"arm": a, "record": {"decode_ms": d, "gemv_ms": g, "bwd_decode_ms": b,
                                                                     "bwd_gemv_ms": c}} for a, d, g, b, c in
                                             (("F", 1.0, 2.0, 5.0, 1.0), ("G", 1.1, 2.0, 5.1, 1.1),
                                              ("F", 1.0, 2.0, 5.0, 1.0), ("G", 1.1, 2.2, 5.2, 1.0))]})
    e = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f1/suite/gpu_F/outcomes.json")))
    intended = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f2/INTENDED_CHANGES.json")))
    gpu_new = [i for c in intended["changes"] if "gpu" in c.get("lanes", []) for i in c["ids"]]
    cmp_rows = {}
    for case in ("registered_only", "extra_change"):
        with tempfile.TemporaryDirectory(dir="/tmp/eng8hf2_tmp") as d:
            fo = copy.deepcopy(e)
            fo["outcomes"].update({i: "skipped" for i in gpu_new})
            if case == "extra_change":
                k0 = next(k for k, v in fo["outcomes"].items() if v == "passed")
                fo["outcomes"][k0] = "failed"
            fo["counts"] = {}
            os.makedirs(os.path.join(d, "gpu_G"))
            json.dump(fo, open(os.path.join(d, "gpu_G", "outcomes.json"), "w"))
            out = os.path.join(d, "cmp.json")
            p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf2_compare.py"),
                                "artifacts/eng8h_f1/suite/gpu_F", os.path.join(d, "gpu_G"), out, "--gate", "--lane", "gpu"],
                               cwd=ROOT, capture_output=True, text=True, timeout=120)
            cmp_rows[case] = {"exit": p.returncode, "verdict": json.load(open(out))["verdict"]}
    res["gh7_compare"] = cmp_rows
    res["gh7_compare_ok"] = cmp_rows["registered_only"]["verdict"] == "PASS" and cmp_rows["extra_change"]["verdict"] == "FAIL"
    with open(os.path.join(ROOT, "artifacts/eng8h_f2/HOST_PROOF.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("gh5_standin", res["gh5_standin"]["verdict"], "verdict self-test", res["gh5_verdict"]["self_test_ok"],
          "cost records", [c["record_present"] for c in cost], "gh7 compare", res["gh7_compare_ok"])
    for r in res["gh5_standin"]["rows"]:
        if not r["ok"]:
            print("  ", r)


if __name__ == "__main__":
    main()
