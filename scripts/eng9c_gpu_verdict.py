"""ENG9-C GPU verdict: reads the staged lines' RESULT.json files and series gpu_C; writes artifacts/eng9c/GPU_VERDICT.json."""
# Prior art: ENG8, ENG9-A and ENG9A-F1 GPU verdict scripts (this repo). No other prior art known to me.
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GC4_REQUIRED = ("tensor_cuda/tests/test_checkpoint.py::", "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py::",
                "tensor_cuda/tests/test_bwd_r1_hook.py::test_gpu_actual_write_rejected",
                "tensor_cuda/tests/test_eng8a_gpu.py::test_gl3_nan_to_num_grad_after_inplace_write",
                "tensor_cuda/tests/test_eng9a_autograd_state.py::test_gpu_",
                "tensor_cuda/tests/test_eng9a_f1_snapshot.py::test_gpu_",
                "tensor_cuda/tests/test_eng9c_saved_revision.py::test_gpu_")
RECEIPTS = {"B": "artifacts/eng9c/build/BUILD_B.json", "C": "artifacts/eng9c/build/BUILD_C.json"}
MUL_TEXT = re.compile(r"^mul backward: saved tensor input 1 was modified in place after the forward "
                      r"\(revision (\d+), now (\d+)\)$")


def receipt_sha(arm, root=ROOT):
    return json.load(open(os.path.join(root, RECEIPTS[arm])))["module_sha256"]


def load(line, root=ROOT):
    p = os.path.join(root, "artifacts/eng9c/gpu", line, "RESULT.json")
    return json.load(open(p)) if os.path.exists(p) else None


def gc4(res, sha_c):
    if res is None:
        return {"verdict": "MISSING"}
    c = res.get("arms", {}).get("C") or {}
    outs = c.get("outcomes") or {}
    req = {k: v for k, v in outs.items() if k.startswith(GC4_REQUIRED)}
    bad = {k: v for k, v in req.items() if v != "passed"}
    per_file = {p: sum(k.startswith(p) for k in req) for p in GC4_REQUIRED}
    reasons = []
    if c.get("module_sha256") != sha_c:
        reasons.append("Build C module sha256 differs from BUILD_C.json")
    if not all(per_file.values()):
        reasons.append(f"a required file reported no IDs: {per_file}")
    if bad:
        reasons.append(f"not passed: {bad}")
    b = (res.get("arms", {}).get("B") or {}).get("outcomes") or {}
    other = {k: v for k, v in outs.items() if not k.startswith(GC4_REQUIRED) and v in ("failed", "error")}
    if other:
        reasons.append(f"other IDs in the line's files failed on C: {other}")
    return {"verdict": "FAIL" if reasons else "PASS", "reasons": reasons, "required_ids": len(req),
            "per_file": per_file, "B_reference": {k: v for k, v in b.items() if k.startswith(GC4_REQUIRED)}}


def gc7(res, shas):
    if res is None:
        return {"verdict": "MISSING"}
    ch = res.get("children") or {}
    reasons = []
    for arm in ("B", "C"):
        c = ch.get(arm) or {}
        if c.get("exit") != 0 or not c.get("record"):
            reasons.append(f"child {arm} exit {c.get('exit')}")
        if c.get("module_sha256") != shas[arm]:
            reasons.append(f"child {arm} module sha256 differs from BUILD_{arm}.json")
    rb = ((ch.get("B") or {}).get("record") or {})
    rc = ((ch.get("C") or {}).get("record") or {})
    fb, fc, pc = rb.get("fresh") or {}, rc.get("fresh") or {}, rc.get("prior") or {}
    if fb.get("outcome") != "completed" or fb.get("a_grad") != [7.0] * 4:
        reasons.append(f"B fresh: want completed with a.grad all 7, got {fb.get('outcome')} {fb.get('a_grad')}")
    if fc.get("outcome") != "raised" or not MUL_TEXT.match(fc.get("message") or "") or fc.get("a_grad") is not None:
        reasons.append(f"C fresh: want the ruled mul input 1 refusal and a.grad None, got {fc}")
    if pc.get("outcome") != "raised" or not MUL_TEXT.match(pc.get("message") or "") or \
            pc.get("a_grad_u32") != pc.get("prior_a_grad_u32") or pc.get("a_grad_u32") is None:
        reasons.append(f"C prior: want the refusal and a.grad bitwise equal to its prior values, got {pc}")
    return {"verdict": "FAIL" if reasons else "PASS", "reasons": reasons, "B": rb, "C": rc}


def gc8(res, shas):
    if res is None:
        return {"verdict": "MISSING"}
    ch = res.get("children") or {}
    reasons = []
    for label, arm in (("B", "B"), ("C", "C"), ("B2", "B")):
        c = ch.get(label) or {}
        if c.get("exit") != 0 or not c.get("record"):
            reasons.append(f"child {label} exit {c.get('exit')}")
        if c.get("module_sha256") != shas[arm]:
            reasons.append(f"child {label} module sha256 differs from BUILD_{arm}.json")
        if c.get("refusal_in_stderr"):
            reasons.append(f"child {label} raised a saved-tensor refusal")
    cmp_ = res.get("C_vs_B")
    if not cmp_:
        reasons.append("no C-against-B comparison")
    else:
        if not cmp_.get("names_equal"):
            reasons.append("array names differ")
        if cmp_.get("total_mismatches") != 0:
            reasons.append(f"{cmp_.get('total_mismatches')} mismatching elements")
        if cmp_.get("l19_failures"):
            reasons.append(f"L19 zero or constant arrays: {cmp_['l19_failures'][:10]}")
        if not cmp_.get("arrays"):
            reasons.append("no arrays compared")
    fc = ((ch.get("C") or {}).get("record") or {}).get("frozen") or {}
    fb = ((ch.get("B") or {}).get("record") or {}).get("frozen") or {}
    if fc.get("grad_defined") != 0 or not fc.get("count") or fc.get("grad_defined") != fb.get("grad_defined"):
        reasons.append(f"frozen operands with .grad on C (or differing from B): C {fc}, B {fb}")
    floor = res.get("B_vs_B2") or {}
    return {"verdict": "FAIL" if reasons else "PASS", "reasons": reasons,
            "C_vs_B_mismatches": (cmp_ or {}).get("total_mismatches"), "arrays": (cmp_ or {}).get("arrays"),
            "l19_class_counts": (cmp_ or {}).get("l19_class_counts"),
            "l19_per_array": {k: {s: [r.get(f"elements_{s}"), r.get(f"l19_class_{s}")] for s in ("a", "b")}
                              for k, r in ((cmp_ or {}).get("rows") or {}).items()},
            "B_vs_B2_mismatches": floor.get("total_mismatches"), "frozen_C": fc, "frozen_B": fb}


def gc9(res, shas):
    if res is None:
        return {"verdict": "MISSING"}
    reasons = []
    procs = res.get("processes") or []
    if len(procs) != 2 + 4 * 9:
        reasons.append(f"{len(procs)} processes, want 38")
    if any(p.get("exit") != 0 or not p.get("record") for p in procs):
        reasons.append("a process exited non-zero or printed no record")
    if any((p.get("record") or {}).get("module_sha256") != shas[p["arm"]] for p in procs if p.get("record")):
        reasons.append("a process loaded a module whose sha256 differs from its build receipt")
    for p in procs:
        for side in ("start", "end"):
            if "load1" not in (p.get(side) or {}) or "seat_processes" not in (p.get(side) or {}):
                reasons.append(f"process {p.get('role')} {p.get('arm')} lacks its {side} load or seat record")
                break
    if not res.get("complete") or res.get("median_C_over_B") is None or res.get("median_B2_over_B1") is None:
        reasons.append("pairs incomplete")
    return {"verdict": "FAIL" if reasons else "PASS (receipts complete; reported, no bar)", "reasons": reasons,
            "quiet": (res.get("quiet_gate") or {}).get("quiet"), "median_C_over_B": res.get("median_C_over_B"),
            "median_B2_over_B1": res.get("median_B2_over_B1"), "pairs_BC": res.get("pairs_BC"),
            "pairs_BB": res.get("pairs_BB")}


def gc6():
    out = os.path.join(ROOT, "artifacts/eng9c/GC6_COMPARE_gpu.json")
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9c_compare.py"),
                        "artifacts/eng9a_f1/suite/gpu_F", "artifacts/eng9c/suite/gpu_C", out, "--gate", "--lane", "gpu"],
                       cwd=ROOT, capture_output=True, text=True)
    if not os.path.exists(out):
        return {"verdict": "MISSING", "stderr": p.stderr[-800:]}
    r = json.load(open(out))
    return {"verdict": r["verdict"], "compare": os.path.relpath(out, ROOT), "n_differences": r["n_differences"],
            "unexpected": len(r["unexpected_differences"])}


def fixtures():
    sha = {"B": "b" * 64, "C": "c" * 64}
    arr = {"names_equal": True, "total_mismatches": 0, "l19_failures": [], "arrays": 3}
    child = lambda arm, frozen: {"exit": 0, "module_sha256": sha[arm], "refusal_in_stderr": False,
                                 "record": {"frozen": {"count": 4, "grad_defined": frozen}}}
    good8 = {"children": {"B": child("B", 0), "C": child("C", 0), "B2": child("B", 0)}, "C_vs_B": dict(arr),
             "B_vs_B2": dict(arr)}
    fail8 = json.loads(json.dumps(good8))
    fail8["C_vs_B"]["total_mismatches"] = 7
    wrong8 = json.loads(json.dumps(good8))
    wrong8["children"]["C"]["module_sha256"] = "0" * 64
    l19_8 = json.loads(json.dumps(good8))
    l19_8["C_vs_B"]["l19_failures"] = ["w:a"]
    refused8 = json.loads(json.dumps(good8))
    refused8["children"]["C"]["exit"] = 1
    refused8["children"]["C"]["refusal_in_stderr"] = True
    ids = {"tensor_cuda/tests/test_checkpoint.py::test_a": "passed",
           "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py::test_b": "passed",
           "tensor_cuda/tests/test_bwd_r1_hook.py::test_gpu_actual_write_rejected[engine]": "passed",
           "tensor_cuda/tests/test_eng8a_gpu.py::test_gl3_nan_to_num_grad_after_inplace_write[to_inf-float32]": "passed",
           "tensor_cuda/tests/test_eng9a_autograd_state.py::test_gpu_c[add]": "passed",
           "tensor_cuda/tests/test_eng9a_f1_snapshot.py::test_gpu_d[mirror]": "passed",
           "tensor_cuda/tests/test_eng9c_saved_revision.py::test_gpu_mul_refuses_and_keeps_prior_gradient_values[fill]":
               "passed"}
    good4 = {"arms": {"C": {"module_sha256": sha["C"], "outcomes": dict(ids)}, "B": {"outcomes": dict(ids)}}}
    fail4 = json.loads(json.dumps(good4))
    fail4["arms"]["C"]["outcomes"]["tensor_cuda/tests/test_eng9a_f1_snapshot.py::test_gpu_d[mirror]"] = "failed"
    wrong4 = json.loads(json.dumps(good4))
    wrong4["arms"]["C"]["module_sha256"] = "0" * 64
    nogl3 = json.loads(json.dumps(good4))
    nogl3["arms"]["C"]["outcomes"] = {k: v for k, v in ids.items() if "gl3" not in k}
    text = "mul backward: saved tensor input 1 was modified in place after the forward (revision 0, now 1)"
    prior = [1069547520, 3204448256, 1075838976, 3219128320]
    c7 = lambda arm, rec: {"exit": 0, "module_sha256": sha[arm], "record": rec}
    good7 = {"children": {
        "B": c7("B", {"fresh": {"outcome": "completed", "a_grad": [7.0] * 4}, "prior": {"outcome": "completed"}}),
        "C": c7("C", {"fresh": {"outcome": "raised", "message": text, "a_grad": None},
                      "prior": {"outcome": "raised", "message": text, "a_grad_u32": prior,
                                "prior_a_grad_u32": prior}})}}
    stale7 = json.loads(json.dumps(good7))
    stale7["children"]["C"]["record"]["fresh"] = {"outcome": "completed", "a_grad": [7.0] * 4}
    moved7 = json.loads(json.dumps(good7))
    moved7["children"]["C"]["record"]["prior"]["a_grad_u32"] = [0, 0, 0, 0]
    generic7 = json.loads(json.dumps(good7))
    generic7["children"]["C"]["record"]["fresh"]["message"] = "backward: modified"
    proc = lambda arm, role: {"arm": arm, "role": role, "exit": 0, "record": {"module_sha256": sha[arm], "total_s": 1.0},
                              "start": {"load1": 1.0, "seat_processes": []}, "end": {"load1": 1.0, "seat_processes": []}}
    good9 = {"processes": [proc("B", "warmup"), proc("C", "warmup")] + [proc(a, f"x{i}") for i in range(18) for a in
                                                                         ("B", "C")][:36],
             "complete": True, "median_C_over_B": 1.0, "median_B2_over_B1": 1.0, "quiet_gate": {"quiet": True}}
    short9 = json.loads(json.dumps(good9))
    short9["processes"] = short9["processes"][:20]
    wrong9 = json.loads(json.dumps(good9))
    wrong9["processes"][3]["record"]["module_sha256"] = "0" * 64
    rows = {
        "gc4_pass": (gc4(good4, sha["C"])["verdict"], "PASS"),
        "gc4_fail": (gc4(fail4, sha["C"])["verdict"], "FAIL"),
        "gc4_missing": (gc4(None, sha["C"])["verdict"], "MISSING"),
        "gc4_wrong_module": (gc4(wrong4, sha["C"])["verdict"], "FAIL"),
        "gc4_gl3_rows_absent": (gc4(nogl3, sha["C"])["verdict"], "FAIL"),
        "gc7_pass": (gc7(good7, sha)["verdict"], "PASS"),
        "gc7_C_stale_read": (gc7(stale7, sha)["verdict"], "FAIL"),
        "gc7_prior_moved": (gc7(moved7, sha)["verdict"], "FAIL"),
        "gc7_generic_text": (gc7(generic7, sha)["verdict"], "FAIL"),
        "gc7_missing": (gc7(None, sha)["verdict"], "MISSING"),
        "gc8_pass": (gc8(good8, sha)["verdict"], "PASS"),
        "gc8_fail": (gc8(fail8, sha)["verdict"], "FAIL"),
        "gc8_missing": (gc8(None, sha)["verdict"], "MISSING"),
        "gc8_wrong_module": (gc8(wrong8, sha)["verdict"], "FAIL"),
        "gc8_l19_failure": (gc8(l19_8, sha)["verdict"], "FAIL"),
        "gc8_refusal": (gc8(refused8, sha)["verdict"], "FAIL"),
        "gc9_pass": (gc9(good9, sha)["verdict"], "PASS (receipts complete; reported, no bar)"),
        "gc9_incomplete": (gc9(short9, sha)["verdict"], "FAIL"),
        "gc9_wrong_module": (gc9(wrong9, sha)["verdict"], "FAIL"),
        "gc9_missing": (gc9(None, sha)["verdict"], "MISSING"),
    }
    os.makedirs("/tmp/eng9c_tmp", exist_ok=True)
    with tempfile.TemporaryDirectory(dir="/tmp/eng9c_tmp") as d:
        os.makedirs(os.path.join(d, "artifacts/eng9c/gpu/gc4_C"))
        json.dump(good4, open(os.path.join(d, "artifacts/eng9c/gpu/gc4_C/RESULT.json"), "w"))
        rows["load_present"] = ("PASS" if load("gc4_C", d) == good4 else "FAIL", "PASS")
        rows["load_absent_is_missing"] = (gc8(load("gc8_voice", d), sha)["verdict"], "MISSING")
    out = {"rows": {k: {"got": g, "want": w, "ok": g == w} for k, (g, w) in rows.items()},
           "note": "hand-made rows in the RESULT.json format; approved only in this receipt"}
    out["verdict"] = "PASS" if all(r["ok"] for r in out["rows"].values()) else "FAIL"
    with open(os.path.join(ROOT, "artifacts/eng9c/VERDICT_FIXTURES.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("fixtures", out["verdict"], {k: v["ok"] for k, v in out["rows"].items()})
    return 0 if out["verdict"] == "PASS" else 1


def main():
    if "--fixtures" in sys.argv:
        return fixtures()
    shas = {"B": receipt_sha("B"), "C": receipt_sha("C")}
    res = {"gc4_C": gc4(load("gc4_C"), shas["C"]), "gc7_values": gc7(load("gc7_values"), shas),
           "gc8_voice": gc8(load("gc8_voice"), shas), "gc8_grapa": gc8(load("gc8_grapa"), shas),
           "gc9_cost": gc9(load("gc9_cost"), shas), "gpu_C": gc6()}
    with open(os.path.join(ROOT, "artifacts/eng9c/GPU_VERDICT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v["verdict"] for k, v in res.items()}))
    return 0 if all(v["verdict"].startswith("PASS") for v in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
