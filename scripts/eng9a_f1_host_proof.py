"""ENG9A-F1 L79 host proof: scripts/eng9a_host_proof.py on Builds F and B, with the step's R-F8 array comparison."""
# Prior art: the ENG8 and ENG9-A host proofs (this repo). No other prior art known to me.
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAND_IN = "/tmp/eng9af1_standin/eng8h_fakert.so"
FAKERT = os.path.join(ROOT, "tensor_cuda/tests/support/eng8h_fakert.c")
TCSIG_PKG = "/tmp/eng9af1_gpu/tcsig_pkg"
STUB_BIN = "/tmp/eng9af1_tmp/hostproof_bin"
TREES = {"B": "/tmp/eng9a_tree_B", "F": "/tmp/eng9af1_tree_F"}


def tcsig_pkg():
    rec = json.load(open(os.path.join(ROOT, "artifacts/eng9a/build/BUILD_TCSIG.json")))
    dst = os.path.join(TCSIG_PKG, "tc_signal")
    os.makedirs(dst, exist_ok=True)
    tree = "/tmp/eng9af1_tree_F/tc_signal/tc_signal"
    for n in sorted(os.listdir(tree)):
        if n.endswith(".py"):
            open(os.path.join(dst, n), "wb").write(open(os.path.join(tree, n), "rb").read())
    src = os.path.join(ROOT, rec["module_copy_rel"])
    open(os.path.join(dst, os.path.basename(src)), "wb").write(open(src, "rb").read())
    return TCSIG_PKG


def consumer(kind, arm, tcsig):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", LD_PRELOAD=STAND_IN, PYTHONDONTWRITEBYTECODE="1",
               TMPDIR="/tmp/eng9af1_tmp/hostproof", NVIDIA_TF32_OVERRIDE="0", ENG8_FAKERT_OOM_BYTES=str(4 << 30))
    os.makedirs("/tmp/eng9af1_tmp/hostproof", exist_ok=True)
    t0 = time.time()
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9a_consumer.py"), kind,
                        os.path.join(TREES[arm], "tensor_cuda"), tcsig, "/tmp/eng9af1_tmp/hostproof/unused",
                        "--no-save"],
                       cwd="/tmp/eng9af1_tmp/hostproof", env=env, capture_output=True, text=True, timeout=1200)
    wall = time.time() - t0
    ls = [x for x in p.stdout.splitlines() if x.startswith("ENG9A_CONSUMER ")]
    err = [x for x in p.stderr.strip().splitlines() if x.strip()]
    return {"kind": kind, "arm": arm, "exit": p.returncode, "wall_s": round(wall, 1),
            "record": json.loads(ls[-1][15:]) if ls else None,
            "first_unmet_need": None if p.returncode == 0 else next(
                (x for x in reversed(err) if x[:1] != " " and ("Error" in x or "Exception" in x)),
                err[-1] if err else "no stderr"),
            "stderr_tail": p.stderr[-2500:]}


def compare_fixtures():
    os.makedirs(STUB_BIN, exist_ok=True)
    stub = os.path.join(STUB_BIN, "forge-gpu-lease-check")
    open(stub, "w").write("#!/bin/sh\nexit 0\n")
    os.chmod(stub, 0o755)
    base = "/tmp/eng9af1_tmp/hostproof/cmp"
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
    code = ("import json, sys; sys.path.insert(0, %r); import eng9a_f1_gpu_step as s; "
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
    tcsig = tcsig_pkg()
    res = {"stand_in": STAND_IN, "rows": []}
    for kind in ("grapa", "voice"):
        for arm in ("F", "B"):
            row = consumer(kind, arm, tcsig if kind == "voice" else "-")
            res["rows"].append(row)
            print(kind, arm, "exit", row["exit"], "wall", row["wall_s"], "unmet", row["first_unmet_need"], flush=True)
    res["compare_arrays"] = compare_fixtures()
    print("compare_arrays", res["compare_arrays"]["verdict"])
    json.dump(res, open(os.path.join(ROOT, "artifacts/eng9a_f1/HOST_PROOF.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
