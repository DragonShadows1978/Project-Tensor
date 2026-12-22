"""ENG9C-F1 GPU verdict: reads the staged lines' RESULT.json files and series gpu_D; writes artifacts/eng9c_f1/GPU_VERDICT.json."""
# Prior art: ENG8, ENG9-A, ENG9A-F1 and ENG9-C GPU verdict scripts (this repo). No other prior art known to me.
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GF4_REQUIRED = ("tensor_cuda/tests/test_checkpoint.py::", "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py::",
                "tensor_cuda/tests/test_bwd_r1_hook.py::test_gpu_actual_write_rejected",
                "tensor_cuda/tests/test_eng8a_gpu.py::test_gl3_nan_to_num_grad_after_inplace_write",
                "tensor_cuda/tests/test_eng9a_autograd_state.py::test_gpu_",
                "tensor_cuda/tests/test_eng9a_f1_snapshot.py::test_gpu_",
                "tensor_cuda/tests/test_eng9c_saved_revision.py::test_gpu_")
RECEIPTS = {"B": "artifacts/eng9c/build/BUILD_B.json", "D": "artifacts/eng9c_f1/build/BUILD_D.json"}
C_GF4 = "artifacts/eng9c/gpu/gc4_C/RESULT.json"
VARIANTS = ["a", "b", "d", "f", "f_pass_a", "g1", "g2"]
OWNER_COMPUTED = ["f", "f_pass_a", "g1", "g2"]
TERMS = ("dQ", "dK", "dV")
LABEL = {"q": "input 0", "k": "input 1", "kq": "aux kq", "v": "input 2", "out": "output"}


def receipt_sha(arm, root=ROOT):
    return json.load(open(os.path.join(root, RECEIPTS[arm])))["module_sha256"]


def load(line, root=ROOT):
    p = os.path.join(root, "artifacts/eng9c_f1/gpu", line, "RESULT.json")
    return json.load(open(p)) if os.path.exists(p) else None


def readers():
    with open(os.path.join(ROOT, "artifacts/eng9c_f1/APA_READERS.json")) as f:
        return {v: r["declares"] for v, r in json.load(f)["variants"].items()}


def c_reference():
    with open(os.path.join(ROOT, C_GF4)) as f:
        return json.load(f)["arms"]["C"]["outcomes"]


def gf4(res, sha_d, ref):
    if res is None:
        return {"verdict": "MISSING"}
    d = res.get("arms", {}).get("D") or {}
    outs = d.get("outcomes") or {}
    req = {k: v for k, v in outs.items() if k.startswith(GF4_REQUIRED)}
    bad = {k: v for k, v in req.items() if v != "passed"}
    per_file = {p: sum(k.startswith(p) for k in req) for p in GF4_REQUIRED}
    reasons = []
    if d.get("module_sha256") != sha_d:
        reasons.append("Build D module sha256 differs from BUILD_D.json")
    if not all(per_file.values()):
        reasons.append(f"a required file reported no IDs: {per_file}")
    if bad:
        reasons.append(f"not passed: {bad}")
    other = {k: v for k, v in outs.items() if not k.startswith(GF4_REQUIRED) and v in ("failed", "error")}
    if other:
        reasons.append(f"other IDs in the line's files failed on D: {other}")
    moved = {k: [v, outs.get(k)] for k, v in ref.items() if outs.get(k) != v}
    if moved or not ref:
        reasons.append(f"IDs whose outcome differs from Build C's recorded gc4_C line: {moved}")
    return {"verdict": "FAIL" if reasons else "PASS", "reasons": reasons, "required_ids": len(req),
            "per_file": per_file, "C_reference_ids": len(ref)}


def cell_id(r):
    return f"{r['variant']}/{r['dtype']}/{r['shape']}/{r['active']}/{r['write']}"


def gf1_cells(silent):
    dts = lambda v: ["bfloat16"] if v in ("g1", "g2") else ["float32", "bfloat16"]
    shapes = lambda v: ["one_query_row"] + (["six_query_rows"] if v in OWNER_COMPUTED else [])
    want = {f"{v}/{dt}/{s}/v/v" for v in VARIANTS for dt in dts(v) for s in shapes(v)}
    want |= {f"{v}/{dt}/{s}/qkv/out" for v in silent for dt in dts(v) for s in shapes(v)}
    controls = {f"{v}/{dt}/one_query_row/qkv/{w}" for v in VARIANTS for dt in dts(v) for w in LABEL}
    return want, controls


def gf1(res, shas, decl):
    if res is None:
        return {"verdict": "MISSING"}
    ch = res.get("children") or {}
    reasons = []
    for arm in ("D", "B"):
        c = ch.get(arm) or {}
        if c.get("exit") != 0 or not c.get("record"):
            reasons.append(f"child {arm} exit {c.get('exit')}")
        if c.get("module_sha256") != shas[arm] or (c.get("record") or {}).get("module_sha256") != shas[arm]:
            reasons.append(f"child {arm} module sha256 differs from its build receipt")
    silent = [v for v in VARIANTS if "output" not in decl[v]]
    want, want_b = gf1_cells(silent)
    rows_d = {cell_id(r): r for r in ((ch.get("D") or {}).get("record") or {}).get("rows") or []}
    rows_b = {cell_id(r): r for r in ((ch.get("B") or {}).get("record") or {}).get("rows") or []}
    if want - set(rows_d) or want_b - set(rows_b):
        reasons.append(f"cells absent: {sorted(want - set(rows_d)) + sorted(want_b - set(rows_b))}")

    def usable(k, r):
        cmp_ = list((r.get("write_against_no_write") or {}).items()) + list((r.get("no_write_again") or {}).items())
        if r.get("outcome") != "completed" or not cmp_ or not r.get("frozen_grads_none"):
            reasons.append(f"{k}: outcome {r.get('outcome')} {r.get('error')}, frozen grads None {r.get('frozen_grads_none')}")
            return False
        if not all(x.get("comparable") for _, x in cmp_):
            reasons.append(f"{k}: a gradient is not comparable")
            return False
        if any(x["mismatches"] for x in r["no_write_again"].values()):
            reasons.append(f"{k}: two no-write runs differ")
            return False
        return True

    for k in sorted(want & set(rows_d)):
        r = rows_d[k]
        if not usable(k, r):
            continue
        for t, x in r["write_against_no_write"].items():
            if not x["l19_ok"]:
                reasons.append(f"{k}: {t} fails L19 {x['l19_class']}")
            if x["mismatches"]:
                reasons.append(f"{k}: {t} has {x['mismatches']} mismatching elements after the write")
    changed = {}
    for k in sorted(want_b & set(rows_b)):
        r = rows_b[k]
        if not usable(k, r):
            continue
        hit = [t for t in TERMS if r["write_against_no_write"][t]["mismatches"]]
        allowed = [TERMS[i] for i in decl[r["variant"]].get(LABEL[r["write"]], [])]
        changed[k] = {"changed": hit, "declared_readers": allowed}
        if set(hit) - set(allowed):
            reasons.append(f"B {k}: {sorted(set(hit) - set(allowed))} changed but is no declared reader")
        if "dQ" in allowed and r["write"] in ("v", "out") and "dQ" not in hit:
            reasons.append(f"B {k}: dQ did not change, so the compare shows no stale read")
    observed = {k: {t: x.get("mismatches") for t, x in (r.get("write_against_no_write") or {}).items()}
                for k, r in rows_d.items() if k not in want}
    return {"verdict": "FAIL" if reasons else "PASS", "reasons": reasons, "gated_cells": len(want),
            "control_cells_B": len(want_b), "B_changed_terms": changed,
            "declared_readers_not_changed_on_B": {k: sorted(set(c["declared_readers"]) - set(c["changed"]))
                                                  for k, c in changed.items() if set(c["declared_readers"]) - set(c["changed"])},
            "recorded_only_six_rows_atomics": observed}


def gf8(res, shas):
    if res is None:
        return {"verdict": "MISSING"}
    ch = res.get("children") or {}
    reasons = []
    for label, arm in (("B", "B"), ("D", "D"), ("B2", "B")):
        c = ch.get(label) or {}
        if c.get("exit") != 0 or not c.get("record"):
            reasons.append(f"child {label} exit {c.get('exit')}")
        if c.get("module_sha256") != shas[arm]:
            reasons.append(f"child {label} module sha256 differs from BUILD_{arm}.json")
        if c.get("refusal_in_stderr"):
            reasons.append(f"child {label} raised a saved-tensor refusal")
    cmp_ = res.get("D_vs_B")
    if not cmp_:
        reasons.append("no D-against-B comparison")
    else:
        if not cmp_.get("names_equal"):
            reasons.append("array names differ")
        if cmp_.get("total_mismatches") != 0:
            reasons.append(f"{cmp_.get('total_mismatches')} mismatching elements")
        if cmp_.get("l19_failures"):
            reasons.append(f"L19 zero or constant arrays: {cmp_['l19_failures'][:10]}")
        if not cmp_.get("arrays"):
            reasons.append("no arrays compared")
    fc = ((ch.get("D") or {}).get("record") or {}).get("frozen") or {}
    fb = ((ch.get("B") or {}).get("record") or {}).get("frozen") or {}
    if fc.get("grad_defined") != 0 or not fc.get("count") or fc.get("grad_defined") != fb.get("grad_defined"):
        reasons.append(f"frozen operands with .grad on D (or differing from B): D {fc}, B {fb}")
    floor = res.get("B_vs_B2") or {}
    return {"verdict": "FAIL" if reasons else "PASS", "reasons": reasons,
            "D_vs_B_mismatches": (cmp_ or {}).get("total_mismatches"), "arrays": (cmp_ or {}).get("arrays"),
            "l19_class_counts": (cmp_ or {}).get("l19_class_counts"),
            "l19_per_array": {k: {s: [r.get(f"elements_{s}"), r.get(f"l19_class_{s}")] for s in ("a", "b")}
                              for k, r in ((cmp_ or {}).get("rows") or {}).items()},
            "B_vs_B2_mismatches": floor.get("total_mismatches"), "frozen_D": fc, "frozen_B": fb}


def suite():
    out = os.path.join(ROOT, "artifacts/eng9c_f1/GPU_COMPARE.json")
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9c_f1_compare.py"),
                        "artifacts/eng9c/suite/gpu_C", "artifacts/eng9c_f1/suite/gpu_D", out, "--gate", "--lane", "gpu"],
                       cwd=ROOT, capture_output=True, text=True)
    if not os.path.exists(out):
        return {"verdict": "MISSING", "stderr": p.stderr[-800:]}
    r = json.load(open(out))
    return {"verdict": r["verdict"], "compare": os.path.relpath(out, ROOT), "n_differences": r["n_differences"],
            "unexpected": len(r["unexpected_differences"]), "message_differences": len(r["message_differences"])}


def fixtures():
    sha = {"B": "b" * 64, "D": "d" * 64}
    decl = readers()
    copy = lambda x: json.loads(json.dumps(x))
    arr = {"names_equal": True, "total_mismatches": 0, "l19_failures": [], "arrays": 3}
    child = lambda arm, frozen: {"exit": 0, "module_sha256": sha[arm], "refusal_in_stderr": False,
                                 "record": {"frozen": {"count": 4, "grad_defined": frozen}}}
    good8 = {"children": {"B": child("B", 0), "D": child("D", 0), "B2": child("B", 0)}, "D_vs_B": dict(arr),
             "B_vs_B2": dict(arr)}
    fail8, wrong8, l19_8, refused8 = (copy(good8) for _ in range(4))
    fail8["D_vs_B"]["total_mismatches"] = 7
    wrong8["children"]["D"]["module_sha256"] = "0" * 64
    l19_8["D_vs_B"]["l19_failures"] = ["w:a"]
    refused8["children"]["D"].update(exit=1, refusal_in_stderr=True)
    ref = {"tensor_cuda/tests/test_checkpoint.py::test_a": "passed",
           "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py::test_b": "passed",
           "tensor_cuda/tests/test_bwd_r1_hook.py::test_gpu_actual_write_rejected[engine]": "passed",
           "tensor_cuda/tests/test_eng8a_gpu.py::test_gl3_nan_to_num_grad_after_inplace_write[to_inf-float32]": "passed",
           "tensor_cuda/tests/test_eng9a_autograd_state.py::test_gpu_c[add]": "passed",
           "tensor_cuda/tests/test_eng9a_f1_snapshot.py::test_gpu_d[mirror]": "passed",
           "tensor_cuda/tests/test_eng9c_saved_revision.py::test_gpu_mul_refuses_and_keeps_prior_gradient_values[fill]":
               "passed"}
    good4 = {"arms": {"D": {"module_sha256": sha["D"], "outcomes": dict(ref)}}}
    fail4, wrong4, gone4 = (copy(good4) for _ in range(3))
    fail4["arms"]["D"]["outcomes"]["tensor_cuda/tests/test_eng9a_f1_snapshot.py::test_gpu_d[mirror]"] = "failed"
    wrong4["arms"]["D"]["module_sha256"] = "0" * 64
    gone4["arms"]["D"]["outcomes"].pop("tensor_cuda/tests/test_checkpoint.py::test_a")
    gone4["arms"]["D"]["outcomes"]["tensor_cuda/tests/test_checkpoint.py::test_z"] = "passed"

    def x(n):
        return {"comparable": True, "dtype": "<f4", "elements": 64, "mismatches": n, "l19_class": ["varying"] * 2,
                "l19_ok": True, "sha256": ["0", "0"]}

    def row(cid, hits):
        v, dt, s, act, w = cid.split("/")
        ts = [t for t, n in zip(TERMS, "qkv") if n in act]
        return {"variant": v, "dtype": dt, "shape": s, "active": act, "write": w, "outcome": "completed",
                "frozen_grads_none": True, "no_write_again": {t: x(0) for t in ts},
                "write_against_no_write": {t: x(9 if t in hits else 0) for t in ts}}

    want, want_b = gf1_cells([v for v in VARIANTS if "output" not in decl[v]])
    hits_b = lambda k: [TERMS[i] for i in decl[k.split("/")[0]].get(LABEL[k.split("/")[4]], [])]
    good1 = {"children": {
        "D": {"exit": 0, "module_sha256": sha["D"],
              "record": {"module_sha256": sha["D"], "rows": [row(k, []) for k in sorted(want)]}},
        "B": {"exit": 0, "module_sha256": sha["B"],
              "record": {"module_sha256": sha["B"], "rows": [row(k, hits_b(k)) for k in sorted(want_b)]}}}}
    at = lambda r, arm, cid: next(q for q in r["children"][arm]["record"]["rows"] if cell_id(q) == cid)
    moved1, refused1, floor1, l19_1, absent1, wrong1, extra1, blind1 = (copy(good1) for _ in range(8))
    at(moved1, "D", "g1/bfloat16/one_query_row/v/v")["write_against_no_write"]["dV"] = x(3)
    at(refused1, "D", "b/float32/one_query_row/qkv/out").update(outcome="raised", error="RuntimeError: saved tensor output")
    at(floor1, "D", "a/float32/one_query_row/v/v")["no_write_again"]["dV"] = x(1)
    at(l19_1, "D", "a/float32/one_query_row/v/v")["write_against_no_write"]["dV"].update(l19_ok=False, l19_class=["zero"] * 2)
    absent1["children"]["D"]["record"]["rows"].pop()
    wrong1["children"]["D"]["module_sha256"] = "0" * 64
    at(extra1, "B", "d/float32/one_query_row/qkv/out")["write_against_no_write"]["dV"] = x(5)
    at(blind1, "B", "f/float32/one_query_row/qkv/v")["write_against_no_write"]["dQ"] = x(0)
    v4 = lambda r: gf4(r, sha["D"], ref)["verdict"]
    v1 = lambda r: gf1(r, sha, decl)["verdict"]
    v8 = lambda r: gf8(r, sha)["verdict"]
    rows = {"gf1_pass": (v1(good1), "PASS"), "gf1_dV_moved": (v1(moved1), "FAIL"), "gf1_refused": (v1(refused1), "FAIL"),
            "gf1_no_write_runs_differ": (v1(floor1), "FAIL"), "gf1_l19_failure": (v1(l19_1), "FAIL"),
            "gf1_cell_absent": (v1(absent1), "FAIL"), "gf1_wrong_module": (v1(wrong1), "FAIL"),
            "gf1_B_undeclared_reader": (v1(extra1), "FAIL"), "gf1_B_blind_compare": (v1(blind1), "FAIL"),
            "gf1_missing": (v1(None), "MISSING"),
            "gf4_pass": (v4(good4), "PASS"), "gf4_fail": (v4(fail4), "FAIL"), "gf4_wrong_module": (v4(wrong4), "FAIL"),
            "gf4_id_gone": (v4(gone4), "FAIL"), "gf4_missing": (v4(None), "MISSING"),
            "gf8_pass": (v8(good8), "PASS"), "gf8_fail": (v8(fail8), "FAIL"), "gf8_wrong_module": (v8(wrong8), "FAIL"),
            "gf8_l19_failure": (v8(l19_8), "FAIL"), "gf8_refusal": (v8(refused8), "FAIL"), "gf8_missing": (v8(None), "MISSING")}
    os.makedirs("/mnt/ForgeRealm/tmp/eng9cf1_tmp", exist_ok=True)
    with tempfile.TemporaryDirectory(dir="/mnt/ForgeRealm/tmp/eng9cf1_tmp") as d:
        os.makedirs(os.path.join(d, "artifacts/eng9c_f1/gpu/gf4_D"))
        json.dump(good4, open(os.path.join(d, "artifacts/eng9c_f1/gpu/gf4_D/RESULT.json"), "w"))
        rows["load_present"] = ("PASS" if load("gf4_D", d) == good4 else "FAIL", "PASS")
        rows["load_absent_is_missing"] = (v8(load("gf8_voice", d)), "MISSING")
    out = {"rows": {k: {"got": g, "want": w, "ok": g == w} for k, (g, w) in rows.items()},
           "gf1_gated_cells": sorted(want), "gf1_control_cells_B": sorted(want_b),
           "note": "hand-made rows in the RESULT.json format; approved only in this receipt"}
    out["verdict"] = "PASS" if all(r["ok"] for r in out["rows"].values()) else "FAIL"
    with open(os.path.join(ROOT, "artifacts/eng9c_f1/VERDICT_FIXTURES.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("fixtures", out["verdict"], {k: v["ok"] for k, v in out["rows"].items()})
    return 0 if out["verdict"] == "PASS" else 1


def main():
    if "--fixtures" in sys.argv:
        return fixtures()
    shas = {arm: receipt_sha(arm) for arm in ("B", "D")}
    res = {"gf1_values": gf1(load("gf1_values"), shas, readers()), "gf4_D": gf4(load("gf4_D"), shas["D"], c_reference()),
           "gf8_voice": gf8(load("gf8_voice"), shas), "gf8_grapa": gf8(load("gf8_grapa"), shas), "gpu_D": suite()}
    with open(os.path.join(ROOT, "artifacts/eng9c_f1/GPU_VERDICT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v["verdict"] for k, v in res.items()}))
    return 0 if all(v["verdict"].startswith("PASS") for v in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
