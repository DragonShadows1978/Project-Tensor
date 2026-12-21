"""ENG9-B L79 host proof and L191 verdict fixtures, GPU hidden (CUDA_VISIBLE_DEVICES=99).

  python3 -B -P scripts/eng9b_host_proof.py proof       -> artifacts/eng9b/HOST_PROOF.json
  python3 -B -P scripts/eng9b_host_proof.py fixtures    -> artifacts/eng9b/VERDICT_FIXTURES.json

proof: scripts/eng9b_gpu_child.py gb3 on Builds B and E under the I2 runtime stand-in (eng9b_rows.py instruments):
the 3 steps (refusal, in-range causal, non-causal) x 3 apa_gemm_selective_* call sites at bf16 [1,1,1,4], plus the
wide pair, are prepared and run to the device boundary (no kernel executes, so values are not compared); and the int4
child on E and MT1 (the mutant's marker reaches stderr on the host). fixtures: eng9b_gpu_verdict.py on hand-made
receipt trees in the recorded format: a passing tree, a failing tree, a missing receipt and a wrong module sha256.

Prior art: ENG8-H/ENG8-M1 host proofs and fixture runs (this repo). No other prior art known to me.
"""
import copy
import datetime
import json
import os
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "artifacts/eng9b")
TRACE = "/tmp/eng9b_fakert/eng9b_trace.so"
ENTRIES = ("apa_gemm_selective_attention", "apa_gemm_selective_attention_cached", "apa_gemm_selective_debug")


def pkg(arm):
    return os.path.join(ROOT, json.load(open(os.path.join(OUT, "build", f"BUILD_{arm}.json")))["pkg"])


def child(mode, arm, out, extra):
    env = dict(os.environ, LD_PRELOAD=TRACE, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1",
               TMPDIR="/tmp/eng9b_tmp")
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9b_gpu_child.py"), mode, pkg(arm),
                        out, *extra], env=env, capture_output=True, text=True, timeout=300)
    rec = json.load(open(os.path.join(out, "CHILD.json"))) if os.path.exists(os.path.join(out, "CHILD.json")) else None
    return {"exit": p.returncode, "stderr_tail": p.stderr[-800:],
            "markers": sorted({l.strip() for l in p.stderr.splitlines() if "ENG9B_MUTANT_LINE" in l}), "record": rec}


def proof():
    base = "/tmp/eng9b_tmp/host_proof"
    if os.path.exists(base):
        os.rename(base, base + ".old_" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
    rows = {}
    for arm in ("B", "E"):
        r = child("gb3", arm, os.path.join(base, f"gb3_{arm}"), [arm])
        rec = r.pop("record") or {"rows": {}}
        r["rows"] = {k: {"outcome": v.get("outcome"), "message": v.get("message"),
                         "outputs": [(o["dtype"], o["shape"]) for o in v.get("outputs", [])]}
                     for k, v in rec["rows"].items()}
        rows[f"gb3_{arm}"] = r
    for arm in ("E", "MT1"):
        r = child("int4", arm, os.path.join(base, f"int4_{arm}"), [os.path.join(ROOT, "tensor_cuda/tests")])
        rec = r.pop("record") or {}
        r["output"] = rec.get("output")
        rows[f"int4_{arm}"] = r
    E = rows["gb3_E"]["rows"]
    steps = {e: {"refusal": E.get(f"{e}:refusal", {}).get("outcome") == "raised" and
                 E[f"{e}:refusal"]["message"].endswith(" invalid bottom-right causal Lq/row0 bounds"),
                 "in_range_causal_small": E.get(f"{e}:small:causal", {}).get("outcome") == "ok",
                 "noncausal_small": E.get(f"{e}:small:noncausal", {}).get("outcome") == "ok"} for e in ENTRIES}
    same_shapes = all(rows["gb3_B"]["rows"][k]["outputs"] == v["outputs"] for k, v in E.items() if k in rows["gb3_B"]["rows"])
    rec = {"method": __doc__, "instrument": json.load(open(os.path.join(OUT, "INSTRUMENTS.json")))["I2"]["so_sha256"],
           "steps_x_call_sites_bf16_1x1x1x4": steps, "all_steps_prepared": all(all(v.values()) for v in steps.values()),
           "B_E_output_dtypes_shapes_equal": same_shapes,
           "mT1_marker_on_host": "ENG9B_MUTANT_LINE mT1" in rows["int4_MT1"]["markers"], "rows": rows}
    json.dump(rec, open(os.path.join(OUT, "HOST_PROOF.json"), "w"), indent=1)
    print("host proof: steps prepared", rec["all_steps_prepared"], "shapes equal", same_shapes, "mT1 marker",
          rec["mT1_marker_on_host"])


def make_tree(root, kind):
    a = os.path.join(root, "artifacts/eng9b")
    os.makedirs(os.path.join(a, "build"))
    for arm in ("B", "E", "MT1", "SB", "SE"):
        shutil.copyfile(os.path.join(OUT, "build", f"BUILD_{arm}.json"), os.path.join(a, "build", f"BUILD_{arm}.json"))
    shutil.copyfile(os.path.join(OUT, "EXPECTED_CHANGES.json"), os.path.join(a, "EXPECTED_CHANGES.json"))
    sha = {arm: json.load(open(os.path.join(OUT, "build", f"BUILD_{arm}.json")))["module_sha256"]
           for arm in ("B", "E", "MT1", "SB", "SE")}
    g3 = os.path.join(a, "gpu/gb3")
    rng = np.random.default_rng(7)
    rows = {}
    for e in ENTRIES:
        for n in ("small:causal", "small:noncausal", "wide:causal", "wide:noncausal"):
            name = f"{e}:{n}"
            arr = rng.standard_normal(16).astype(np.float32)
            rows[name] = {"inputs": {"q": {"nonzero": 4, "distinct": 4}, "k": {"nonzero": 4, "distinct": 4},
                                     "v": {"nonzero": 4, "distinct": 4}},
                          "outcome": "ok", "arr": arr}
    for arm in ("B", "E"):
        os.makedirs(os.path.join(g3, arm))
        crow = {}
        for name, r in rows.items():
            f = name.replace(":", "__") + "__0"
            arr = r["arr"].copy()
            if kind == "fail" and arm == "E" and name.endswith("wide:causal"):
                arr[3] = np.nextafter(arr[3], np.float32(10))
            np.save(os.path.join(g3, arm, f + ".npy"), arr)
            crow[name] = {"inputs": r["inputs"], "outcome": "ok",
                          "outputs": [{"file": f + ".npy", "dtype": "float32", "shape": [16], "nonzero": 16,
                                       "distinct": 16}]}
        if arm == "E":
            for e in ENTRIES:
                crow[f"{e}:refusal"] = {"outcome": "raised",
                                        "message": e.replace("_cached", "") + " invalid bottom-right causal Lq/row0 bounds"}
        json.dump({"arm": arm, "rows": crow}, open(os.path.join(g3, arm, "CHILD.json"), "w"))
    res3 = {"line": "gb3", "children": {arm: {"exit": 0, "module_sha256": sha[arm], "stderr_tail": ""}
                                        for arm in ("B", "E")}}
    if kind == "wrong_sha":
        res3["children"]["E"]["module_sha256"] = "0" * 64
    if kind != "missing":
        json.dump(res3, open(os.path.join(g3, "RESULT.json"), "w"))
    g4 = os.path.join(a, "gpu/gb4")
    os.makedirs(g4)
    ok3 = lambda arm, m: {"arm": arm, "module_sha256": sha[arm], "exit": 0, "summary": ["3 passed in 1.00s"],
                          "failed_ids": [], "markers": m}
    rows4 = {"E_ported": ok3("E", []), "MT1_base": ok3("MT1", ["ENG9B_MUTANT_LINE mT1"]), "B_base": ok3("B", []),
             "MT1_ported": {"arm": "MT1", "module_sha256": sha["MT1"], "exit": 1, "summary": ["2 failed, 1 passed"],
                            "failed_ids": ["FAILED test_int4_linear.py::test_int4_dequant_matches_reference"],
                            "markers": ["ENG9B_MUTANT_LINE mT1"]}}
    if kind == "fail":
        rows4["MT1_ported"] = ok3("MT1", ["ENG9B_MUTANT_LINE mT1"])
    json.dump({"line": "gb4", "rows": rows4, "int4_children": {a2: {"exit": 0, "module_sha256": sha[a2], "markers": []}
                                                               for a2 in ("E", "MT1")}},
              open(os.path.join(g4, "RESULT.json"), "w"))
    for a2, mm in (("E", 0), ("MT1", 6963)):
        os.makedirs(os.path.join(g4, f"int4_{a2}"))
        json.dump({"output": {"nonzero": 16384, "distinct": 900}, "mismatches_vs_d1": mm,
                   "mismatches_vs_base_reference": 6963 - mm}, open(os.path.join(g4, f"int4_{a2}", "CHILD.json"), "w"))
    exp = json.load(open(os.path.join(OUT, "EXPECTED_CHANGES.json")))
    base_ids = {"tensor_cuda/tests/test_x.py::test_a": "passed", "tc_signal/tests/test_y.py::test_b": "passed"}
    base_ids.update({t: "passed" for t in exp["intended"]["same_ids_changed_file"]["ids"]})
    eids = dict(base_ids, **exp["intended"]["new_ids_E_only"]["expected_E_outcome_gpu"])
    if kind == "fail":
        eids["tensor_cuda/tests/test_x.py::test_a"] = "failed"
    for arm, ids, mods in (("B", base_ids, {"tensor_cuda": sha["B"], "tc_signal": sha["SB"]}),
                           ("E", eids, {"tensor_cuda": sha["E"], "tc_signal": sha["SE"]})):
        for series, keep in ((f"gpu_{arm}", lambda t: not t.startswith("tc_signal/")),
                             (f"gpu_tcs_{arm}", lambda t: t.startswith("tc_signal/"))):
            d = os.path.join(a, "suite", series)
            os.makedirs(d)
            json.dump({"complete": True, "counts": {}, "outcomes": {t: o for t, o in ids.items() if keep(t)},
                       "collection_errors": {}, "modules": mods, "l58_excluded_files": []},
                      open(os.path.join(d, "outcomes.json"), "w"))


def fixtures():
    base = "/tmp/eng9b_tmp/fixtures"
    if os.path.exists(base):
        os.rename(base, base + ".old_" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
    rows = {}
    for kind, want in (("pass", "PASS"), ("fail", "FAIL"), ("missing", "FAIL"), ("wrong_sha", "FAIL")):
        root = os.path.join(base, kind)
        make_tree(root, kind)
        os.makedirs(os.path.join(root, "scripts"))
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9b_gpu_verdict.py"), "--root",
                            root], capture_output=True, text=True, timeout=120)
        v = json.load(open(os.path.join(root, "artifacts/eng9b/GPU_VERDICT.json")))
        rows[kind] = {"want": want, "got": v["verdict"], "per_gate": {g: v[g]["verdict"] for g in ("GB3", "GB4", "GB8")},
                      "failed_checks": [c["check"] for g in ("GB3", "GB4") for c in v[g].get("checks", [])
                                        if not c["ok"]] + ([v["GB8"].get("reason")] if v["GB8"].get("reason") else []),
                      "exit": p.returncode, "ok": v["verdict"] == want}
    rec = {"method": __doc__, "rows": rows, "verdict": "PASS" if all(r["ok"] for r in rows.values()) else "FAIL",
           "note": "hand-made rows in the recorded format; approved only in this receipt"}
    json.dump(rec, open(os.path.join(OUT, "VERDICT_FIXTURES.json"), "w"), indent=1)
    print("fixtures", rec["verdict"], {k: (r["want"], r["got"]) for k, r in rows.items()})


if __name__ == "__main__":
    {"proof": proof, "fixtures": fixtures}[sys.argv[1]]()
