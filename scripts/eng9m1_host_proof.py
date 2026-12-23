"""ENG9-M1 L79 host proof: scripts/eng9c_f1_host_proof.py on arms P and B, plus the suite lines' collection and module checks and the classifier on constructed series (artifacts/eng9m1/COPIED_SCRIPTS.json)."""
# Prior art: the ENG8 and ENG9-A host proofs (this repo). No other prior art known to me.
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FR = "/mnt/ForgeRealm/tmp/eng9m1_"
STAND_IN = FR + "standin/eng8h_fakert.so"
FAKERT = os.path.join(ROOT, "tensor_cuda/tests/support/eng8h_fakert.c")
STUB_BIN = FR + "tmp/hostproof_bin"
HP = FR + "tmp/hostproof"
TREES = {"B": FR + "tree_B", "P": FR + "tree_P", "BF": FR + "tree_BF"}


def collect(arm, group):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1", TMPDIR=HP, PATH=STUB_BIN + os.pathsep + os.environ["PATH"],
               PYTHONPATH=os.pathsep.join(os.path.join(TREES[arm], p) for p in ("tensor_cuda", "tc_signal")))
    code = ("import sys; sys.path.insert(0, %r); import eng9m1_gpu_step as s; print('MODULE', s.tree_pkg(%r)[1])" % (os.path.join(ROOT, "scripts"), arm))
    if group == "tcs":
        code += "; import eng9m1_gpu_step_tcs as t; print('MODULE', *(t.pkg(a)[1] for a in ('P', 'SF')))"
    m = subprocess.run([sys.executable, "-B", "-P", "-c", code], env=env, capture_output=True, text=True, timeout=120)
    targets = {"core": ["tensor_cuda/tests", "tests"], "tcs": ["tc_signal/tests"]}[group]
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "--continue-on-collection-errors",
                        "--rootdir=" + TREES[arm], "--ignore=" + os.path.join(TREES[arm], "tensor_cuda/tests/test_terrain_render.py"),
                        *[os.path.join(TREES[arm], t) for t in targets]], cwd=TREES[arm], env=env, capture_output=True, text=True, timeout=900)
    ids = [l for l in p.stdout.splitlines() if "::" in l and not l.startswith(("ERROR", "FAILED"))]
    errs = sorted({l.split()[1] for l in p.stdout.splitlines() if l.startswith("ERROR ")})
    ok = m.returncode == 0 and bool(ids) and errs == (["tensor_cuda/tests/test_selector_accuracy.py"] if group == "core" else [])
    return {"arm": arm, "group": group, "module_check": m.stdout.split()[1:], "module_check_exit": m.returncode, "pytest_exit": p.returncode,
            "ids_collected": len(ids), "collection_errors": errs, "ok": ok, "terminal": "collected" if ok else "FAILED: " + (m.stderr + p.stdout)[-400:]}


def classify_fixtures():
    base = HP + "/classify"
    load = lambda p: json.load(open(os.path.join(ROOT, p)))
    rule = load("artifacts/eng9m1/EXPECTED_RULE.json")
    bf, tcs = load("artifacts/eng9c_f1/suite/gpu_D/outcomes.json"), load("artifacts/eng9b_f1/suite/gpu_tcs_F/outcomes.json")
    failures = {}
    for i in range(1, bf["parts"] + 1):
        failures.update(load(f"artifacts/eng9c_f1/suite/gpu_D/part_{i}/outcomes.json")["failures"])
    first = lambda o, want: next(k for k, v in sorted(o["outcomes"].items()) if v == want and "/test_eng" not in k)
    core_id, bad_id, tcs_id = first(bf, "passed"), first(bf, "failed"), first(tcs, "passed")
    rows = {}
    for name, want in (("pass", "PASS"), ("core_flip", "FAIL"), ("core_absent", "FAIL"), ("core_new_id", "FAIL"), ("tcs_flip", "FAIL"),
                       ("wrong_module", "FAIL"), ("incomplete", "FAIL"), ("collection_error", "FAIL"), ("message", "PASS")):
        root = os.path.join(base, name)
        core, sig = json.loads(json.dumps(bf)), json.loads(json.dumps(tcs))
        fails = dict(failures)
        if name == "core_flip":
            core["outcomes"][core_id] = "failed"
        if name == "core_absent":
            del core["outcomes"][core_id]
        if name == "core_new_id":
            core["outcomes"][core_id + "[constructed]"] = "passed"
        if name == "tcs_flip":
            sig["outcomes"][tcs_id] = "failed"
        if name == "incomplete":
            core["complete"] = False
        if name == "collection_error":
            core["collection_errors"]["tests/constructed.py"] = "constructed"
        if name == "message":
            fails[bad_id] = "constructed message"
        mods = dict(rule["P_modules"], **({"tensor_cuda": "0" * 64} if name == "wrong_module" else {}))
        for series, o, m, f in (("gpu_BF", bf, None, failures), ("gpu_P", core, mods, fails), ("gpu_tcs_P", sig, mods, tcs["failures"])):
            d = os.path.join(root, "artifacts/eng9m1/suite", series, "part_1")
            os.makedirs(d, exist_ok=True)
            json.dump({"CUDA_VISIBLE_DEVICES": None, "failures": f}, open(os.path.join(d, "outcomes.json"), "w"))
            json.dump(dict(o, modules=m or {"tensor_cuda": "constructed"}), open(os.path.join(os.path.dirname(d), "outcomes.json"), "w"))
        json.dump(rule, open(os.path.join(root, "artifacts/eng9m1/EXPECTED_RULE.json"), "w"))
        tool = [sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9m1_classify.py")]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="99")
        for old in ("EXPECTED_gpu.json",):
            if os.path.exists(os.path.join(root, "artifacts/eng9m1", old)):
                os.replace(os.path.join(root, "artifacts/eng9m1", old), os.path.join(root, "artifacts/eng9m1", old + ".old"))
        e = subprocess.run(tool + ["expect", "gpu", "--root", root], env=env, capture_output=True, text=True, timeout=120)
        c = subprocess.run(tool + ["classify", "gpu", "artifacts/eng9m1/M6.json", "--root", root], env=env, capture_output=True, text=True, timeout=120)
        r = json.load(open(os.path.join(root, "artifacts/eng9m1/M6.json"))) if e.returncode == 0 and c.returncode in (0, 1) else {"verdict": (e.stderr + c.stderr)[-400:]}
        m = len(r["lanes"]["gpu"]["core"]["class_M"]) if "lanes" in r else None
        rows[name] = {"want": want, "got": r["verdict"], "class_M": m, "ok": r["verdict"] == want and m == (1 if name == "message" else 0), "terminal": "verdict " + r["verdict"]}
    return {"note": "series gpu_BF and gpu_P are ENG9C-F1's gpu_D and gpu_tcs_P is B0's gpu_tcs_F, relabelled, with one constructed change per row; "
                    "they prove the reader, not arm P", "rows": rows, "verdict": "PASS" if all(r["ok"] for r in rows.values()) else "FAIL"}


def consumer(kind, arm, tcsig):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", LD_PRELOAD=STAND_IN, PYTHONDONTWRITEBYTECODE="1",
               TMPDIR=HP, NVIDIA_TF32_OVERRIDE="0", ENG8_FAKERT_OOM_BYTES=str(4 << 30))
    os.makedirs(HP, exist_ok=True)
    t0 = time.time()
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9c_f1_consumer.py"), kind,
                        os.path.join(TREES[arm], "tensor_cuda"), tcsig, HP + "/unused",
                        "--no-save"],
                       cwd=HP, env=env, capture_output=True, text=True, timeout=1200)
    wall = time.time() - t0
    ls = [x for x in p.stdout.splitlines() if x.startswith("ENG9A_CONSUMER ")]
    err = [x for x in p.stderr.strip().splitlines() if x.strip()]
    return {"kind": kind, "arm": arm, "exit": p.returncode, "wall_s": round(wall, 1),
            "record": json.loads(ls[-1][15:]) if ls else None,
            "first_unmet_need": None if p.returncode == 0 else next(
                (x for x in reversed(err) if x[:1] != " " and ("Error" in x or "Exception" in x)),
                err[-1] if err else "no stderr"),
            "stderr_tail": p.stderr[-2500:]}


def gf1_child(arm):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", LD_PRELOAD=STAND_IN, PYTHONDONTWRITEBYTECODE="1", TMPDIR=HP)
    t0 = time.time()
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9m1_gpu_child.py"), f"gf1_{arm}",
                        os.path.join(TREES[arm], "tensor_cuda")], cwd=HP, env=env, capture_output=True, text=True,
                       timeout=600)
    ls = [x for x in p.stdout.splitlines() if x.startswith("ENG9M1_CHILD ")]
    rec = json.loads(ls[-1][13:]) if ls else {"rows": []}
    rows = {f"{r['variant']}/{r['dtype']}/{r['shape']}/{r['active']}/{r['write']}": {
        "outcome": r["outcome"], "error": r.get("error"), "frozen_grads_none": r.get("frozen_grads_none"),
        "comparable": all(x.get("comparable") for x in (r.get("write_against_no_write") or {"": {}}).values())}
        for r in rec["rows"]}
    ok = p.returncode == 0 and bool(rows) and all(r["outcome"] == "completed" and r["comparable"] and
                                                  r["frozen_grads_none"] for r in rows.values())
    return {"arm": arm, "exit": p.returncode, "wall_s": round(time.time() - t0, 1), "module_sha256": rec.get("module_sha256"),
            "cells": len(rows), "rows": rows, "stderr_tail": p.stderr[-800:], "ok": ok,
            "note": "kernels are recorded, not executed, under the stand-in: outcomes, dtypes and shapes only, no values"}


def compare_fixtures():
    os.makedirs(STUB_BIN, exist_ok=True)
    stub = os.path.join(STUB_BIN, "forge-gpu-lease-check")
    open(stub, "w").write("#!/bin/sh\nexit 0\n")
    os.chmod(stub, 0o755)
    base = HP + "/cmp"
    rng = np.random.default_rng(7)
    a = rng.standard_normal((4, 5)).astype(np.float32)
    cases = {"equal": (a, a.copy(), 0, True), "one_element": (a, a.copy(), 1, True),
             "dtype": (a, a.astype(np.float64), 1, True), "constant": (np.ones((3,), np.float32),
                                                                     np.ones((3,), np.float32), 0, False),
             "single_nonzero": (np.full((1,), 0.25, np.float32), np.full((1,), 0.25, np.float32), 0, True),
             "single_zero": (np.zeros((1,), np.float32), np.zeros((1,), np.float32), 0, False),
             "many_zero": (np.zeros((4,), np.float32), np.zeros((4,), np.float32), 0, False)}
    cases["one_element"][1][2, 3] = np.nextafter(cases["one_element"][1][2, 3], np.float32(np.inf))
    for name, (x, y, _, _) in cases.items():
        for side, arr in (("a", x), ("b", y)):
            d = os.path.join(base, name, side)
            os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, "0.npy"), arr)
            json.dump({"g": "0.npy"}, open(os.path.join(d, "index.json"), "w"))
    code = ("import json, sys; sys.path.insert(0, %r); import eng9m1_gpu_step as s; "
            "print(json.dumps({n: s.compare_arrays(%r + '/' + n + '/a', %r + '/' + n + '/b') for n in %r}))"
            % (os.path.join(ROOT, "scripts"), base, base, list(cases)))
    env = dict(os.environ, PATH=STUB_BIN + os.pathsep + os.environ["PATH"], CUDA_VISIBLE_DEVICES="99")
    p = subprocess.run([sys.executable, "-B", "-P", "-c", code], capture_output=True, text=True, env=env, timeout=120)
    got = json.loads(p.stdout.strip().splitlines()[-1])
    rows = {}
    for name, (_, _, want_mism, want_l19) in cases.items():
        g = got[name]
        ok_l19 = (not g["l19_failures"]) == want_l19
        rows[name] = {"total_mismatches": g["total_mismatches"], "want_mismatches": want_mism,
                      "l19_failures": g["l19_failures"], "l19_class_counts": g["l19_class_counts"],
                      "ok": g["total_mismatches"] == want_mism and ok_l19}
    return {"stub": "lease-check stand-in that exits 0, used only here", "rows": rows,
            "verdict": "PASS" if all(r["ok"] for r in rows.values()) else "FAIL"}


def main():
    if not os.path.exists(STAND_IN):
        os.makedirs(os.path.dirname(STAND_IN), exist_ok=True)
        subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I/usr/local/cuda-12.6/include", "-o", STAND_IN, FAKERT],
                       check=True, timeout=120)
    os.makedirs(HP, exist_ok=True)
    res = {"stand_in": STAND_IN, "rows": []}
    for kind in ("grapa", "voice"):
        for arm in ("P", "B"):
            row = consumer(kind, arm, os.path.join(TREES[arm], "tc_signal") if kind == "voice" else "-")
            res["rows"].append(row)
            print(kind, arm, "exit", row["exit"], "wall", row["wall_s"], "unmet", row["first_unmet_need"], flush=True)
    res["gf1_values"] = {arm: gf1_child(arm) for arm in ("P", "B")}
    print("gf1 child", {a: (r["ok"], r["cells"], r["wall_s"]) for a, r in res["gf1_values"].items()}, flush=True)
    res["compare_arrays"] = compare_fixtures()
    print("compare_arrays", res["compare_arrays"]["verdict"])
    res["suite_lines"] = {f"{a}_{g}": collect(a, g) for a, g in (("BF", "core"), ("P", "core"), ("P", "tcs"))}
    print("collect", {k: (r["ok"], r["ids_collected"]) for k, r in res["suite_lines"].items()}, flush=True)
    res["classify"] = classify_fixtures()
    print("classify", res["classify"]["verdict"], {k: r["got"] for k, r in res["classify"]["rows"].items()})
    json.dump(res, open(os.path.join(ROOT, "artifacts/eng9m1/HOST_PROOF.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
