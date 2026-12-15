"""ENG8H-F4 L79 host proof and L48 post-device drive (scripts/eng8hf3_h2_host_proof.py with lines and arms changed to H3,
the cost and F3 rows dropped, and the xent_H3 and F4 GPU-lane rows added), GPU hidden (CUDA_VISIBLE_DEVICES=99).

  python3 -B -P scripts/eng8hf4_host_proof.py      -> artifacts/eng8h_f4/HOST_PROOF.json

Rows:
- gh5_standin / gh5_standin_build_G: the 21 GH5 rows of scripts/eng8hf4_gpu_step.py through scripts/eng8h_probe.py on
  Builds H3 and G under the runtime stand-in; judged by eng8hf4_gpu_verdict.gh5 (must PASS).
- gh5_gpu_lane_hidden: the same rows through the probe's gpu lane with the GPU hidden, up to the first GPU-only call.
- gh5_verdict: eng8hf4_gpu_verdict.gh5 on the stand-in result (PASS), on three constructed failing variants (each FAIL)
  and on a missing line (NOT RUN).
- xent_standin / xent_standin_build_G: the step's XENT_CHILD under the stand-in (with ENG3/ENG5 counters) on H3 and G:
  every operand made and every call reached (kernels are not executed, so control values are not results);
  xent_gpu_lane_hidden: XENT_CHILD with the counters only and the GPU hidden, up to the first GPU-only call.
- xent_verdict: eng8hf4_gpu_verdict.xent on H3's stand-in record with each control value replaced by its reference
  (constructed PASS), on five failing variants (wrong class message, a recorded launch, a control value off by 1 %, a
  constant control input, a missing first row; each FAIL), and on a missing line (NOT RUN).
- f4_gpu_row: the GPU suite's new row test_f4_gpu_cross_entropy_host_onehot_refused called directly on H3 under the
  stand-in (its refusal loop runs; its value check meets the stand-in's unexecuted kernel), then its assertions driven
  on constructed results by wrapping tc._C.cross_entropy for all-CUDA calls: the reference value (PASS); 0.0, the
  reference times 1.01, and a wrong refusal message (each FAIL).
- gh7_compare: eng8hf4_compare.py --gate --lane gpu on a constructed gpu_H3 series (Build F's gpu_F outcomes from T22
  plus every registered GPU-lane ID at its registered outcome: PASS) and on one with an extra changed ID (FAIL).

Prior art: ENG5/ENG6/ENG8-A/ENG8-H/ENG8H-F1 to F3 host proofs (this repo). No other prior art known to me.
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
os.environ["ENG8H_SCRATCH"] = "/tmp/eng8hf4"
import eng8hf4_gpu_verdict as V  # noqa: E402
import eng8h_probe as probe  # noqa: E402

STEP = os.path.join(ROOT, "scripts/eng8hf4_gpu_step.py")
TMP = "/tmp/eng8hf4_tmp"


def step_names():
    tree = ast.parse(open(STEP).read())
    keep = [n for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id in
            ("GH5_ROWS", "XENT_CHILD", "REFUSAL", "OVERFLOW", "XENT_CLASS", "XENT_FIRST", "XENT_CONTROL")]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), STEP, "exec"), ns)
    return ns


def probe_row(pkg, key, mode, lane):
    with tempfile.TemporaryDirectory(dir=TMP) as d:
        out = os.path.join(d, "r.json")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8h_probe.py"), pkg, out,
                            "--lane", lane, "--modes", mode, "--only", key], capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="99"))
        return p.returncode, (json.load(open(out))["rows"][0] if p.returncode == 0 else None), p.stderr[-400:]


def xent_child(ns, pkg, preload):
    cases = {"class": ns["XENT_CLASS"], "first": ns["XENT_FIRST"], "control": ns["XENT_CONTROL"]}
    p = subprocess.run([sys.executable, "-B", "-P", "-c", ns["XENT_CHILD"], pkg, json.dumps(cases)], capture_output=True,
                       text=True, timeout=300, cwd=TMP, env=dict(os.environ, CUDA_VISIBLE_DEVICES="99",
                                                                 LD_PRELOAD=preload, PYTHONDONTWRITEBYTECODE="1",
                                                                 TC_APA_SP="1"))
    ls = [x for x in p.stdout.splitlines() if x.startswith("ENG8HF4XENT ")]
    return {"child_exit": p.returncode, "record": json.loads(ls[-1][12:]) if ls else None,
            "stderr_tail": p.stderr[-800:]}


F4_CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import numpy as np
import tensor_cuda as tc
import test_eng8h_host_guard as T
real = tc._C.cross_entropy
out = {}
try:
    T.test_f4_gpu_cross_entropy_host_onehot_refused()
    out["direct"] = {"outcome": "PASS"}
except AssertionError as e:
    out["direct"] = {"outcome": "AssertionError", "message": str(e)[:300]}
except Exception as e:
    out["direct"] = {"outcome": type(e).__name__, "message": str(e)[:300]}
calls = {"refusal_window": 0, "all_cuda": 0}
def ref(lg, oh):
    x = np.asarray(tc._C._core_to(lg, "cpu").numpy(), np.float64)
    y = np.asarray(tc._C._core_to(oh, "cpu").numpy(), np.float64)
    z = x - x.max(axis=-1, keepdims=True)
    return float(-np.mean(np.sum(y * (z - np.log(np.exp(z).sum(axis=-1, keepdims=True))), axis=-1)))
def wrap(mode):
    def f(lg, oh):
        if lg.device != "cpu" and oh.device != "cpu":
            calls["all_cuda"] += 1
            v = {"reference": ref(lg, oh), "zero": 0.0, "off_1pct": ref(lg, oh) * 1.01}.get(mode, ref(lg, oh))
            return tc._C.tensor(np.asarray(v, np.float32), "cpu", False)
        calls["refusal_window"] += 1
        if mode == "wrong_message":
            raise RuntimeError("reduce: out must be a CUDA tensor (got host storage)")
        return real(lg, oh)
    return f
drive = {}
for mode in ("reference", "zero", "off_1pct", "wrong_message"):
    tc._C.cross_entropy = wrap(mode)
    try:
        T.test_f4_gpu_cross_entropy_host_onehot_refused()
        drive[mode] = "PASS"
    except AssertionError:
        drive[mode] = "FAIL"
    except Exception as e:
        drive[mode] = "FAIL " + type(e).__name__ + ": " + str(e)[:200]
tc._C.cross_entropy = real
out["drive"] = drive
out["calls"] = calls
print("ENG8HF4ROW " + json.dumps(out))
"""


def f4_row(pkg, fake):
    p = subprocess.run([sys.executable, "-B", "-P", "-c", F4_CHILD, pkg, os.path.join(ROOT, "tensor_cuda/tests")],
                       capture_output=True, text=True, timeout=300, cwd=TMP,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="99", LD_PRELOAD=fake, PYTHONDONTWRITEBYTECODE="1",
                                TC_APA_SP="1"))
    ls = [x for x in p.stdout.splitlines() if x.startswith("ENG8HF4ROW ")]
    rec = json.loads(ls[-1][11:]) if ls else None
    want = {"reference": "PASS", "zero": "FAIL", "off_1pct": "FAIL", "wrong_message": "FAIL"}
    return {"exit": p.returncode, "record": rec, "stderr_tail": p.stderr[-600:], "expected_drive": want,
            "drive_ok": bool(rec) and rec["drive"] == want}


def main():
    ns = step_names()
    pkg = {a: os.path.join(ROOT, f"tensor_cuda/build-eng8h/{a}/pkg") for a in ("G", "H3")}
    res = {"method": __doc__, "env": {"CUDA_VISIBLE_DEVICES": "99"}}
    standin, hidden, g_rows = [], [], []
    for key, mode, want in ns["GH5_ROWS"]:
        rc, row, err = probe_row(pkg["H3"], key, mode, "standin")
        standin.append({"key": key, "mode": mode, "expected": want, "probe_exit": rc, "row": row, "stderr_tail": err})
        rc2, row2, _ = probe_row(pkg["H3"], key, mode, "gpu")
        hidden.append({"key": key, "mode": mode, "probe_exit": rc2,
                       "stopped_at": None if row2 is None else {k: row2.get(k) for k in ("outcome", "message")}})
        rc3, row3, err3 = probe_row(pkg["G"], key, mode, "standin")
        g_rows.append({"key": key, "mode": mode, "expected": want, "probe_exit": rc3, "row": row3, "stderr_tail": err3})
    built = {"rows": standin}
    res["gh5_standin"] = V.gh5(built)
    res["gh5_standin_build_G"] = V.gh5({"rows": g_rows})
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
    eng3, eng5, fake = probe.build_shims()
    xs = xent_child(ns, pkg["H3"], f"{eng3}:{eng5}:{fake}")
    res["xent_standin"] = xs
    res["xent_standin_build_G"] = xent_child(ns, pkg["G"], f"{eng3}:{eng5}:{fake}")
    xh = xent_child(ns, pkg["H3"], f"{eng3}:{eng5}")
    res["xent_gpu_lane_hidden"] = {"child_exit": xh["child_exit"], "record_present": xh["record"] is not None,
                                   "stderr_tail": xh["stderr_tail"]}
    good = {"child_exit": 0, "record": copy.deepcopy(xs["record"])}
    for r in good["record"]["control"]:
        r["value"] = r["reference"]
    xv = {}
    for name, fn in (("wrong_class_message", lambda R: R["class"][0].__setitem__("message", "reduce: out must be a CUDA "
                                                                                 "tensor (got host storage)")),
                     ("class_launch", lambda R: R["class"][3]["cuda_calls_by_function"].__setitem__("cudaLaunchKernel", 1)),
                     ("control_off_1pct", lambda R: R["control"][0].__setitem__("value", R["control"][0]["reference"] * 1.01)),
                     ("control_constant_input", lambda R: R["control"][1]["logits"].__setitem__("distinct", 1)),
                     ("first_row_missing", lambda R: R["first"].pop())):
        bad = copy.deepcopy(good)
        fn(bad["record"])
        xv[name] = V.xent(bad)["verdict"]
    res["xent_verdict"] = {"standin_record_as_is": V.xent(xs)["verdict"],
                           "constructed_pass": V.xent(good)["verdict"], "constructed_fail_variants": xv,
                           "missing_line": V.xent(None)["verdict"],
                           "standin_class_and_first_rows_ok": all(r["ok"] for r in V.xent(good)["rows"]
                                                                  if r["group"] != "control"),
                           "self_test_ok": V.xent(good)["verdict"] == "PASS" and all(v == "FAIL" for v in xv.values())}
    res["f4_gpu_row"] = f4_row(pkg["H3"], fake)
    e = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f1/suite/gpu_F/outcomes.json")))
    intended = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f4/INTENDED_CHANGES.json")))
    gpu_new = {i: c.get("expected_outcome", "skipped") for c in intended["changes"] if "gpu" in c.get("lanes", [])
               for i in c["ids"]}
    cmp_rows = {}
    for case in ("registered_only", "extra_change"):
        with tempfile.TemporaryDirectory(dir=TMP) as d:
            fo = copy.deepcopy(e)
            fo["outcomes"].update(gpu_new)
            if case == "extra_change":
                k0 = next(k for k, v in fo["outcomes"].items() if v == "passed")
                fo["outcomes"][k0] = "failed"
            fo["counts"] = {}
            os.makedirs(os.path.join(d, "gpu_H3"))
            json.dump(fo, open(os.path.join(d, "gpu_H3", "outcomes.json"), "w"))
            out = os.path.join(d, "cmp.json")
            p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf4_compare.py"),
                                "artifacts/eng8h_f1/suite/gpu_F", os.path.join(d, "gpu_H3"), out, "--gate", "--lane", "gpu"],
                               cwd=ROOT, capture_output=True, text=True, timeout=120)
            cmp_rows[case] = {"exit": p.returncode, "verdict": json.load(open(out))["verdict"]}
    res["gh7_compare"] = cmp_rows
    res["gh7_compare_ok"] = cmp_rows["registered_only"]["verdict"] == "PASS" and cmp_rows["extra_change"]["verdict"] == "FAIL"
    dest = os.path.join(ROOT, "artifacts/eng8h_f4/HOST_PROOF.json")
    with open(dest, "w") as f:
        json.dump(res, f, indent=1)
    print("gh5_standin", res["gh5_standin"]["verdict"], "on G", res["gh5_standin_build_G"]["verdict"],
          "gh5 verdict self-test", res["gh5_verdict"]["self_test_ok"],
          "xent standin exit", xs["child_exit"], "G exit", res["xent_standin_build_G"]["child_exit"],
          "hidden", res["xent_gpu_lane_hidden"]["child_exit"], "xent verdict", res["xent_verdict"],
          "f4 row", res["f4_gpu_row"]["record"] and res["f4_gpu_row"]["record"]["direct"], "drive",
          res["f4_gpu_row"]["drive_ok"], "gh7 compare", res["gh7_compare_ok"])


if __name__ == "__main__":
    main()
