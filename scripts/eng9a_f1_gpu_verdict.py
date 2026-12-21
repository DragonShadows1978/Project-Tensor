"""ENG9A-F1 GF7 verdict: reads the staged lines' RESULT.json files and series gpu_F; writes artifacts/eng9a_f1/GPU_VERDICT.json."""
# Prior art: ENG8 and ENG9-A GPU verdict scripts (this repo). No other prior art known to me.
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GA3_REQUIRED = ("tensor_cuda/tests/test_checkpoint.py::", "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py::",
                "tensor_cuda/tests/test_eng9a_autograd_state.py::test_gpu_",
                "tensor_cuda/tests/test_eng9a_f1_snapshot.py::test_gpu_",
                "tensor_cuda/tests/test_eng9a_f1_snapshot.py::test_host_")
RECEIPTS = {"B": "artifacts/eng9a/build/BUILD_B.json", "F": "artifacts/eng9a_f1/build/BUILD_F.json"}


def receipt_sha(arm, root=ROOT):
    return json.load(open(os.path.join(root, RECEIPTS[arm])))["module_sha256"]


def load(line, root=ROOT):
    p = os.path.join(root, "artifacts/eng9a_f1/gpu", line, "RESULT.json")
    return json.load(open(p)) if os.path.exists(p) else None


def ga3(res, sha_e):
    if res is None:
        return {"verdict": "MISSING"}
    e = res.get("arms", {}).get("F") or {}
    outs = e.get("outcomes") or {}
    req = {k: v for k, v in outs.items() if k.startswith(GA3_REQUIRED)}
    bad = {k: v for k, v in req.items() if v != "passed"}
    per_file = {p: sum(k.startswith(p) for k in req) for p in GA3_REQUIRED}
    reasons = []
    if e.get("module_sha256") != sha_e:
        reasons.append("Build F module sha256 differs from BUILD_F.json")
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
    for label, arm in (("B", "B"), ("F", "F"), ("B2", "B")):
        c = ch.get(label) or {}
        if c.get("exit") != 0 or not c.get("record"):
            reasons.append(f"child {label} exit {c.get('exit')}")
        if c.get("module_sha256") != shas[arm]:
            reasons.append(f"child {label} module sha256 differs from BUILD_{arm}.json")
    cmp_ = res.get("F_vs_B")
    if not cmp_:
        reasons.append("no F-against-B comparison")
    else:
        if not cmp_.get("names_equal"):
            reasons.append("array names differ")
        if cmp_.get("total_mismatches") != 0:
            reasons.append(f"{cmp_.get('total_mismatches')} mismatching elements")
        if cmp_.get("l19_failures"):
            reasons.append(f"L19 zero or constant arrays: {cmp_['l19_failures'][:10]}")
        if not cmp_.get("arrays"):
            reasons.append("no arrays compared")
    fe = ((ch.get("F") or {}).get("record") or {}).get("frozen") or {}
    if fe.get("grad_defined") != 0 or not fe.get("count"):
        reasons.append(f"frozen operands with .grad on F: {fe}")
    fb = ((ch.get("B") or {}).get("record") or {}).get("frozen") or {}
    floor = res.get("B_vs_B2") or {}
    return {"verdict": "FAIL" if reasons else "PASS", "reasons": reasons,
            "F_vs_B_mismatches": (cmp_ or {}).get("total_mismatches"), "arrays": (cmp_ or {}).get("arrays"),
            "l19_class_counts": (cmp_ or {}).get("l19_class_counts"),
            "l19_per_array": {k: {s: [r.get(f"elements_{s}"), r.get(f"l19_class_{s}")] for s in ("a", "b")}
                              for k, r in ((cmp_ or {}).get("rows") or {}).items()},
            "B_vs_B2_mismatches": floor.get("total_mismatches"), "frozen_F": fe, "frozen_B": fb}


def ga5():
    out = os.path.join(ROOT, "artifacts/eng9a_f1/GF7_COMPARE_gpu.json")
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9a_f1_compare.py"),
                        "artifacts/eng9a/suite/gpu_B", "artifacts/eng9a_f1/suite/gpu_F", out, "--gate", "--lane", "gpu"],
                       cwd=ROOT, capture_output=True, text=True)
    if not os.path.exists(out):
        return {"verdict": "MISSING", "stderr": p.stderr[-800:]}
    r = json.load(open(out))
    return {"verdict": r["verdict"], "compare": os.path.relpath(out, ROOT), "n_differences": r["n_differences"],
            "unexpected": len(r["unexpected_differences"])}


def fixtures():
    sha = {"B": "b" * 64, "F": "f" * 64}
    arr = {"names_equal": True, "total_mismatches": 0, "l19_failures": [], "arrays": 3}
    child = lambda arm, frozen: {"exit": 0, "module_sha256": sha[arm], "record": {"frozen": {"count": 4, "grad_defined": frozen}}}
    good6 = {"children": {"B": child("B", 4), "F": child("F", 0), "B2": child("B", 4)}, "F_vs_B": dict(arr),
             "B_vs_B2": dict(arr)}
    fail6 = json.loads(json.dumps(good6))
    fail6["F_vs_B"]["total_mismatches"] = 7
    wrong6 = json.loads(json.dumps(good6))
    wrong6["children"]["F"]["module_sha256"] = "0" * 64
    l19_6 = json.loads(json.dumps(good6))
    l19_6["F_vs_B"]["l19_failures"] = ["w:a"]
    ids = {"tensor_cuda/tests/test_checkpoint.py::test_a": "passed",
           "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py::test_b": "passed",
           "tensor_cuda/tests/test_eng9a_autograd_state.py::test_gpu_c[add]": "passed",
           "tensor_cuda/tests/test_eng9a_f1_snapshot.py::test_gpu_d[mirror]": "passed",
           "tensor_cuda/tests/test_eng9a_f1_snapshot.py::test_host_e[h_nested_snapshot]": "passed"}
    good3 = {"arms": {"F": {"module_sha256": sha["F"], "outcomes": dict(ids)}, "B": {"outcomes": dict(ids)}}}
    fail3 = json.loads(json.dumps(good3))
    fail3["arms"]["F"]["outcomes"]["tensor_cuda/tests/test_eng9a_f1_snapshot.py::test_gpu_d[mirror]"] = "failed"
    wrong3 = json.loads(json.dumps(good3))
    wrong3["arms"]["F"]["module_sha256"] = "0" * 64
    nof1 = json.loads(json.dumps(good3))
    nof1["arms"]["F"]["outcomes"] = {k: v for k, v in ids.items() if "f1_snapshot" not in k}
    rows = {
        "ga3_pass": (ga3(good3, sha["F"])["verdict"], "PASS"),
        "ga3_fail": (ga3(fail3, sha["F"])["verdict"], "FAIL"),
        "ga3_missing": (ga3(None, sha["F"])["verdict"], "MISSING"),
        "ga3_wrong_module": (ga3(wrong3, sha["F"])["verdict"], "FAIL"),
        "ga3_f1_rows_absent": (ga3(nof1, sha["F"])["verdict"], "FAIL"),
        "ga6_pass": (ga6(good6, sha)["verdict"], "PASS"),
        "ga6_fail": (ga6(fail6, sha)["verdict"], "FAIL"),
        "ga6_missing": (ga6(None, sha)["verdict"], "MISSING"),
        "ga6_wrong_module": (ga6(wrong6, sha)["verdict"], "FAIL"),
        "ga6_l19_failure": (ga6(l19_6, sha)["verdict"], "FAIL"),
    }
    os.makedirs("/tmp/eng9af1_tmp", exist_ok=True)
    with tempfile.TemporaryDirectory(dir="/tmp/eng9af1_tmp") as d:
        os.makedirs(os.path.join(d, "artifacts/eng9a_f1/gpu/ga3_F"))
        json.dump(good3, open(os.path.join(d, "artifacts/eng9a_f1/gpu/ga3_F/RESULT.json"), "w"))
        rows["load_present"] = ("PASS" if load("ga3_F", d) == good3 else "FAIL", "PASS")
        rows["load_absent_is_missing"] = (ga3(load("ga6_voice_F", d), sha["F"])["verdict"], "MISSING")
    out = {"rows": {k: {"got": g, "want": w, "ok": g == w} for k, (g, w) in rows.items()},
           "note": "hand-made rows in the RESULT.json format; approved only in this receipt"}
    out["verdict"] = "PASS" if all(r["ok"] for r in out["rows"].values()) else "FAIL"
    with open(os.path.join(ROOT, "artifacts/eng9a_f1/VERDICT_FIXTURES.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("fixtures", out["verdict"], {k: v["ok"] for k, v in out["rows"].items()})
    return 0 if out["verdict"] == "PASS" else 1


def main():
    if "--fixtures" in sys.argv:
        return fixtures()
    shas = {"B": receipt_sha("B"), "F": receipt_sha("F")}
    res = {"ga3_F": ga3(load("ga3_F"), shas["F"]), "ga6_voice_F": ga6(load("ga6_voice_F"), shas),
           "ga6_grapa_F": ga6(load("ga6_grapa_F"), shas), "gpu_F": ga5()}
    with open(os.path.join(ROOT, "artifacts/eng9a_f1/GPU_VERDICT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v["verdict"] for k, v in res.items()}))
    return 0 if all(v["verdict"] == "PASS" for v in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
