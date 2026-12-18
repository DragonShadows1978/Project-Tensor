"""ENG8H-F3 A1-4 (Build H2; scripts/eng8hf3_host_proof.py with lines, arms and receipt names changed to H2). ENG8H-F3 text: L79 host proof and L48 post-device drive (copy of scripts/eng8hf2_host_proof.py, lines and arms changed, one
row added; ENG8H-F2 text: copy of scripts/eng8hf1_host_proof.py), GPU hidden (CUDA_VISIBLE_DEVICES=99), Build H (and F
for cost, G for the new row's comparison).

  python3 -B -P scripts/eng8hf3_h2_host_proof.py      -> artifacts/eng8h_f3/HOST_PROOF_H2.json

Rows:
- gh5_standin: the 21 GH5 rows of scripts/eng8hf3_h2_gpu_step.py through scripts/eng8h_probe.py on Build H under the
  runtime stand-in (operands made, the call refused); judged by eng8hf3_h2_gpu_verdict.gh5 (must PASS).
- gh5_standin_build_G: the same 21 rows on Build G (the order's L79 names Build G), judged the same way.
- gh5_gpu_lane_hidden: the same rows through the probe's gpu lane with the GPU hidden, up to the first GPU-only call
  (the first CUDA-labelled operand's allocation fails with no device; an all-host row reaches the refusal).
- gh5_verdict: eng8hf3_h2_gpu_verdict.gh5 on the stand-in result (PASS) and on three constructed failing variants (wrong
  message, a recorded launch, a moved revision; each FAIL), and on a missing line (NOT RUN).
- cost: the step's COST_CHILD on Builds F and H under the stand-in, interleaved F, H2, F, H2, F, H2 (kernels are not
  executed, so the backward cells' times are host time: their H - F difference is the CPU measure of the snapshot and
  edge-flag host cost, report only), and eng8hf3_h2_gpu_verdict.gh9 on a constructed result.
- f3_gpu_rows: the GPU suite's two new rows (test_f3_gpu_reset_profile_then_call_matches_a_fresh_workspace):
  their operand preparation and call chain (_f3_gpu_case) run on Builds H and G under the runtime stand-in with the GPU
  hidden, so every entry's validation is exercised up to the kernels (which the stand-in does not execute; valid_rows
  after the profile is recorded: H 0 / 4, G 3 / 4); and the test body's assertions driven on constructed results (a
  fresh-equal output: PASS; the stale output, a zero output, an output differing from fresh: each FAIL).
- gh7_compare: eng8hf3_compare.py --gate --lane gpu on a constructed gpu_H2 series (Build F's gpu_F outcomes from T22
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
os.environ["ENG8H_SCRATCH"] = "/tmp/eng8hf3"
import eng8hf3_h2_gpu_verdict as V  # noqa: E402
import eng8h_probe as probe  # noqa: E402

STEP = os.path.join(ROOT, "scripts/eng8hf3_h2_gpu_step.py")


def step_names():
    tree = ast.parse(open(STEP).read())
    keep = [n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id in ("GH5_ROWS", "COST_CHILD")]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), STEP, "exec"), ns)
    return ns


def probe_row(pkg, key, mode, lane):
    with tempfile.TemporaryDirectory(dir="/tmp/eng8hf3_tmp") as d:
        out = os.path.join(d, "r.json")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8h_probe.py"), pkg, out,
                            "--lane", lane, "--modes", mode, "--only", key], capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="99"))
        return p.returncode, (json.load(open(out))["rows"][0] if p.returncode == 0 else None), p.stderr[-400:]



F3_CHILD = r"""
import json, sys, types
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import numpy as np
import test_eng8h_host_guard as T
out = {}
for mode in ("zero_rows", "with_rows"):
    try:
        rows_after, o, fresh, stale = T._f3_gpu_case(mode)
        out[mode] = {"outcome": "ok", "rows_after": rows_after, "shapes": [list(o.shape), list(fresh[0].shape),
                     list(stale.shape)]}
    except Exception as e:
        out[mode] = {"outcome": "raised", "message": type(e).__name__ + ": " + str(e)[:300]}
rng = np.random.default_rng(1)
good = rng.standard_normal((1, 1, 2, 3)).astype(np.float32) + 0.5
stale = good + 1.0
cases = {"fresh_equal": (good.copy(), [good.copy(), good.copy()], stale),
         "stale_output": (stale.copy(), [good.copy(), good.copy()], stale),
         "zero_output": (np.zeros_like(good), [good.copy(), good.copy()], stale),
         "differs_from_fresh": (good * 2.0, [good.copy(), good.copy()], stale),
         "stale_equals_fresh": (good.copy(), [good.copy(), good.copy()], good.copy())}
drive = {}
for name, (o, fr, st) in cases.items():
    for mode in ("zero_rows", "with_rows"):
        T._f3_gpu_case = (lambda m, o=o, fr=fr, st=st: (0 if m == "zero_rows" else 4, o, fr, st))
        try:
            T.test_f3_gpu_reset_profile_then_call_matches_a_fresh_workspace.__wrapped__(mode) if hasattr(
                T.test_f3_gpu_reset_profile_then_call_matches_a_fresh_workspace, "__wrapped__") else \
                T.test_f3_gpu_reset_profile_then_call_matches_a_fresh_workspace(mode)
            drive[f"{name}/{mode}"] = "PASS"
        except AssertionError:
            drive[f"{name}/{mode}"] = "FAIL"
out["drive"] = drive
print("ENG8HF3ROWS " + json.dumps(out))
"""


def f3_rows(pkg, fake):
    res = {}
    for arm in ("H2", "G"):
        p = subprocess.run([sys.executable, "-B", "-P", "-c", F3_CHILD, pkg[arm], os.path.join(ROOT, "tensor_cuda/tests")],
                           capture_output=True, text=True, timeout=300, cwd="/tmp/eng8hf3_tmp",
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="99", LD_PRELOAD=fake, PYTHONDONTWRITEBYTECODE="1",
                                    TC_APA_SP="1"))
        ls = [x for x in p.stdout.splitlines() if x.startswith("ENG8HF3ROWS ")]
        res[arm] = {"exit": p.returncode, "record": json.loads(ls[-1][12:]) if ls else None, "stderr_tail": p.stderr[-600:]}
    h = (res["H2"]["record"] or {})
    want = {f"{n}/{m}": ("PASS" if n == "fresh_equal" else "FAIL") for n in ("fresh_equal", "stale_output", "zero_output",
            "differs_from_fresh", "stale_equals_fresh") for m in ("zero_rows", "with_rows")}
    res["drive_ok"] = h.get("drive") == want
    res["chain_ok"] = all(h.get(m, {}).get("outcome") == "ok" for m in ("zero_rows", "with_rows")) and \
        h["zero_rows"]["rows_after"] == 0 and h["with_rows"]["rows_after"] == 4
    res["expected_drive"] = want
    return res


def main():
    ns = step_names()
    pkg = {a: os.path.join(ROOT, f"tensor_cuda/build-eng8h/{a}/pkg") for a in ("F", "G", "H2")}
    res = {"method": __doc__, "env": {"CUDA_VISIBLE_DEVICES": "99"}}
    standin, hidden = [], []
    for key, mode, want in ns["GH5_ROWS"]:
        rc, row, err = probe_row(pkg["H2"], key, mode, "standin")
        standin.append({"key": key, "mode": mode, "expected": want, "probe_exit": rc, "row": row, "stderr_tail": err})
        rc2, row2, _ = probe_row(pkg["H2"], key, mode, "gpu")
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
    for arm in ("F", "H2", "F", "H2", "F", "H2"):
        p = subprocess.run([sys.executable, "-B", "-P", "-c", ns["COST_CHILD"], pkg[arm]], capture_output=True,
                           text=True, timeout=600, env=dict(os.environ, CUDA_VISIBLE_DEVICES="99", LD_PRELOAD=fake,
                                                            PYTHONDONTWRITEBYTECODE="1"))
        ls = [x for x in p.stdout.splitlines() if x.startswith("ENG8HCOST ")]
        cost.append({"arm": arm, "exit": p.returncode, "record_present": bool(ls),
                     "record": json.loads(ls[-1][10:]) if ls else None, "stderr_tail": p.stderr[-400:]})
    res["cost_standin"] = cost
    g_rows = []
    for key, mode, want in ns["GH5_ROWS"]:
        rc, row, err = probe_row(pkg["G"], key, mode, "standin")
        g_rows.append({"key": key, "mode": mode, "expected": want, "probe_exit": rc, "row": row, "stderr_tail": err})
    res["gh5_standin_build_G"] = V.gh5({"rows": g_rows})
    res["f3_gpu_rows"] = f3_rows(pkg, fake)
    res["cost_standin_summary"] = V.gh9({"runs": cost})
    res["gh9_constructed"] = V.gh9({"runs": [{"arm": a, "record": {"decode_ms": d, "gemv_ms": g, "bwd_decode_ms": b,
                                                                     "bwd_gemv_ms": c}} for a, d, g, b, c in
                                             (("F", 1.0, 2.0, 5.0, 1.0), ("H2", 1.1, 2.0, 5.1, 1.1),
                                              ("F", 1.0, 2.0, 5.0, 1.0), ("H2", 1.1, 2.2, 5.2, 1.0))]})
    e = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f1/suite/gpu_F/outcomes.json")))
    intended = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f3/INTENDED_CHANGES.json")))
    gpu_new = [i for c in intended["changes"] if "gpu" in c.get("lanes", []) for i in c["ids"]]
    cmp_rows = {}
    for case in ("registered_only", "extra_change"):
        with tempfile.TemporaryDirectory(dir="/tmp/eng8hf3_tmp") as d:
            fo = copy.deepcopy(e)
            fo["outcomes"].update({i: "skipped" for i in gpu_new})
            if case == "extra_change":
                k0 = next(k for k, v in fo["outcomes"].items() if v == "passed")
                fo["outcomes"][k0] = "failed"
            fo["counts"] = {}
            os.makedirs(os.path.join(d, "gpu_H2"))
            json.dump(fo, open(os.path.join(d, "gpu_H2", "outcomes.json"), "w"))
            out = os.path.join(d, "cmp.json")
            p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf3_compare.py"),
                                "artifacts/eng8h_f1/suite/gpu_F", os.path.join(d, "gpu_H2"), out, "--gate", "--lane", "gpu"],
                               cwd=ROOT, capture_output=True, text=True, timeout=120)
            cmp_rows[case] = {"exit": p.returncode, "verdict": json.load(open(out))["verdict"]}
    res["gh7_compare"] = cmp_rows
    res["gh7_compare_ok"] = cmp_rows["registered_only"]["verdict"] == "PASS" and cmp_rows["extra_change"]["verdict"] == "FAIL"
    with open(os.path.join(ROOT, "artifacts/eng8h_f3/HOST_PROOF_H2.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("gh5_standin", res["gh5_standin"]["verdict"], "on G", res["gh5_standin_build_G"]["verdict"], "verdict self-test", res["gh5_verdict"]["self_test_ok"],
          "cost records", [c["record_present"] for c in cost], "gh7 compare", res["gh7_compare_ok"],
          "f3 rows chain", res["f3_gpu_rows"]["chain_ok"], "drive", res["f3_gpu_rows"]["drive_ok"])
    for r in res["gh5_standin"]["rows"]:
        if not r["ok"]:
            print("  ", r)


if __name__ == "__main__":
    main()
