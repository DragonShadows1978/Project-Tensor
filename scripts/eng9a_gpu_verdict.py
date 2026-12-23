"""ENG9-A GPU verdict: reads the staged lines' RESULT.json files and the GPU suite series, writes
artifacts/eng9a/GPU_VERDICT.json. The lead runs it after the lines.

  python3 -B -P scripts/eng9a_gpu_verdict.py              all gates
  python3 -B -P scripts/eng9a_gpu_verdict.py --fixtures   drive ga3/ga6 on hand-made rows -> VERDICT_FIXTURES.json

Rules (registered in the order's gate table):
- GA3: on Build E every ID of test_checkpoint.py and test_bwd_r4_checkpoint_revision.py passed, and every
  test_gpu_* ID of test_eng9a_autograd_state.py passed; module sha256 equals BUILD_E.json.
- GA6 (each consumer): children exit 0; module sha256 of B, E, B2 equal their receipts; E against B: same names,
  0 mismatching elements on unsigned views after dtype and shape checks, every array nonzero and non-constant (L19);
  on E the frozen count with .grad defined is 0. B against B2 is reported as the run-to-run floor.
- GA5: scripts/eng9a_compare.py --gate --lane gpu over artifacts/eng9a/suite/gpu_B and gpu_E.
A missing RESULT.json is MISSING (never PASS).

Prior art: ENG8 GPU verdict scripts (this repo). No other prior art known to me.
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GA3_REQUIRED = ("tensor_cuda/tests/test_checkpoint.py::", "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py::",
                "tensor_cuda/tests/test_eng9a_autograd_state.py::test_gpu_")


def receipt_sha(arm, root=ROOT):
    return json.load(open(os.path.join(root, f"artifacts/eng9a/build/BUILD_{arm}.json")))["module_sha256"]


def load(line, root=ROOT):
    p = os.path.join(root, "artifacts/eng9a/gpu", line, "RESULT.json")
    return json.load(open(p)) if os.path.exists(p) else None


def ga3(res, sha_e):
    if res is None:
        return {"verdict": "MISSING"}
    e = res.get("arms", {}).get("E") or {}
    outs = e.get("outcomes") or {}
    req = {k: v for k, v in outs.items() if k.startswith(GA3_REQUIRED)}
    bad = {k: v for k, v in req.items() if v != "passed"}
    per_file = {p: sum(k.startswith(p) for k in req) for p in GA3_REQUIRED}
    reasons = []
    if e.get("module_sha256") != sha_e:
        reasons.append("Build E module sha256 differs from BUILD_E.json")
    if not all(per_file.values()):
        reasons.append(f"a required file reported no IDs: {per_file}")
    if bad:
        reasons.append(f"not passed: {bad}")
    b = (res.get("arms", {}).get("B") or {}).get("outcomes") or {}
    return {"verdict": "FAIL" if reasons else "PASS", "reasons": reasons, "required_ids": len(req),
            "per_file": per_file, "B_reference": {k: v for k, v in b.items() if k.startswith(GA3_REQUIRED)}}


def ga6(res, shas):
    if res is None:
        return {"verdict": "MISSING"}
    ch = res.get("children") or {}
    reasons = []
    for label, arm in (("B", "B"), ("E", "E"), ("B2", "B")):
        c = ch.get(label) or {}
        if c.get("exit") != 0 or not c.get("record"):
            reasons.append(f"child {label} exit {c.get('exit')}")
        if c.get("module_sha256") != shas[arm]:
            reasons.append(f"child {label} module sha256 differs from BUILD_{arm}.json")
    cmp_ = res.get("E_vs_B")
    if not cmp_:
        reasons.append("no E-against-B comparison")
    else:
        if not cmp_.get("names_equal"):
            reasons.append("array names differ")
        if cmp_.get("total_mismatches") != 0:
            reasons.append(f"{cmp_.get('total_mismatches')} mismatching elements")
        if cmp_.get("l19_failures"):
            reasons.append(f"L19 zero or constant arrays: {cmp_['l19_failures'][:10]}")
        if not cmp_.get("arrays"):
            reasons.append("no arrays compared")
    fe = ((ch.get("E") or {}).get("record") or {}).get("frozen") or {}
    if fe.get("grad_defined") != 0 or not fe.get("count"):
        reasons.append(f"frozen operands with .grad on E: {fe}")
    fb = ((ch.get("B") or {}).get("record") or {}).get("frozen") or {}
    floor = res.get("B_vs_B2") or {}
    return {"verdict": "FAIL" if reasons else "PASS", "reasons": reasons,
            "E_vs_B_mismatches": (cmp_ or {}).get("total_mismatches"), "arrays": (cmp_ or {}).get("arrays"),
            "B_vs_B2_mismatches": floor.get("total_mismatches"), "frozen_E": fe, "frozen_B": fb}


def ga5():
    out = os.path.join(ROOT, "artifacts/eng9a/GA5_COMPARE_gpu.json")
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9a_compare.py"),
                        "artifacts/eng9a/suite/gpu_B", "artifacts/eng9a/suite/gpu_E", out, "--gate", "--lane", "gpu"],
                       cwd=ROOT, capture_output=True, text=True)
    if not os.path.exists(out):
        return {"verdict": "MISSING", "stderr": p.stderr[-800:]}
    r = json.load(open(out))
    return {"verdict": r["verdict"], "compare": os.path.relpath(out, ROOT), "n_differences": r["n_differences"],
            "unexpected": len(r["unexpected_differences"])}


def fixtures():
    sha = {"B": "b" * 64, "E": "e" * 64}
    arr = {"names_equal": True, "total_mismatches": 0, "l19_failures": [], "arrays": 3}
    child = lambda arm, frozen: {"exit": 0, "module_sha256": sha[arm], "record": {"frozen": {"count": 4, "grad_defined": frozen}}}
    good6 = {"children": {"B": child("B", 4), "E": child("E", 0), "B2": child("B", 4)}, "E_vs_B": dict(arr),
             "B_vs_B2": dict(arr)}
    fail6 = json.loads(json.dumps(good6))
    fail6["E_vs_B"]["total_mismatches"] = 7
    wrong6 = json.loads(json.dumps(good6))
    wrong6["children"]["E"]["module_sha256"] = "0" * 64
    ids = {"tensor_cuda/tests/test_checkpoint.py::test_a": "passed",
           "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py::test_b": "passed",
           "tensor_cuda/tests/test_eng9a_autograd_state.py::test_gpu_c[add]": "passed"}
    good3 = {"arms": {"E": {"module_sha256": sha["E"], "outcomes": dict(ids)}, "B": {"outcomes": dict(ids)}}}
    fail3 = json.loads(json.dumps(good3))
    fail3["arms"]["E"]["outcomes"]["tensor_cuda/tests/test_checkpoint.py::test_a"] = "failed"
    wrong3 = json.loads(json.dumps(good3))
    wrong3["arms"]["E"]["module_sha256"] = "0" * 64
    rows = {
        "ga3_pass": (ga3(good3, sha["E"])["verdict"], "PASS"),
        "ga3_fail": (ga3(fail3, sha["E"])["verdict"], "FAIL"),
        "ga3_missing": (ga3(None, sha["E"])["verdict"], "MISSING"),
        "ga3_wrong_module": (ga3(wrong3, sha["E"])["verdict"], "FAIL"),
        "ga6_pass": (ga6(good6, sha)["verdict"], "PASS"),
        "ga6_fail": (ga6(fail6, sha)["verdict"], "FAIL"),
        "ga6_missing": (ga6(None, sha)["verdict"], "MISSING"),
        "ga6_wrong_module": (ga6(wrong6, sha)["verdict"], "FAIL"),
    }
    with tempfile.TemporaryDirectory(dir="/tmp/eng9a_tmp") as d:
        os.makedirs(os.path.join(d, "artifacts/eng9a/gpu/ga3_E"))
        json.dump(good3, open(os.path.join(d, "artifacts/eng9a/gpu/ga3_E/RESULT.json"), "w"))
        rows["load_present"] = ("PASS" if load("ga3_E", d) == good3 else "FAIL", "PASS")
        rows["load_absent_is_missing"] = (ga3(load("ga6_voice", d), sha["E"])["verdict"], "MISSING")
    out = {"rows": {k: {"got": g, "want": w, "ok": g == w} for k, (g, w) in rows.items()},
           "note": "hand-made rows in the RESULT.json format; approved only in this receipt"}
    out["verdict"] = "PASS" if all(r["ok"] for r in out["rows"].values()) else "FAIL"
    with open(os.path.join(ROOT, "artifacts/eng9a/VERDICT_FIXTURES.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("fixtures", out["verdict"], {k: v["ok"] for k, v in out["rows"].items()})
    return 0 if out["verdict"] == "PASS" else 1


def main():
    if "--fixtures" in sys.argv:
        return fixtures()
    shas = {"B": receipt_sha("B"), "E": receipt_sha("E")}
    res = {"GA3": ga3(load("ga3_E"), shas["E"]), "GA6_voice": ga6(load("ga6_voice"), shas),
           "GA6_grapa": ga6(load("ga6_grapa"), shas), "GA5": ga5()}
    with open(os.path.join(ROOT, "artifacts/eng9a/GPU_VERDICT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v["verdict"] for k, v in res.items()}))
    return 0 if all(v["verdict"] == "PASS" for v in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
