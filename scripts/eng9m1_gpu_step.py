"""ENG9-M1 GPU step: scripts/eng9c_f1_gpu_step.py with this check's arms and lines (artifacts/eng9m1/COPIED_SCRIPTS.json)."""
# Prior art: ENG5/ENG6/ENG8/ENG9-A/ENG9A-F1/ENG9-C GPU step scripts (this repo). No other prior art known to me.
import subprocess
if __name__ == "__main__" and subprocess.run(["forge-gpu-lease-check", "--require-held"]).returncode != 0:
    raise SystemExit("not inside a held forge-gpu-run lease")
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
RECEIPTS = {"B": "artifacts/eng9c/build/BUILD_B.json", "P": "artifacts/eng9m1/build/BUILD_P.json",
            "BF": "artifacts/eng9b/build/BUILD_E.json"}
FR = "/mnt/ForgeRealm/tmp/eng9m1_"
TREES = {"B": FR + "tree_B", "P": FR + "tree_P", "BF": FR + "tree_BF"}
TCSIG_RECEIPT = {"B": "artifacts/eng9c/build/BUILD_TCSIG.json", "P": "artifacts/eng9b_f1/build/BUILD_SF.json"}
UINT = {2: np.uint16, 4: np.uint32, 8: np.uint64, 1: np.uint8}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def tree_pkg(arm):
    rec = json.load(open(os.path.join(ROOT, RECEIPTS[arm])))
    tree = TREES[arm]
    got = sha(os.path.join(tree, "tensor_cuda/tensor_cuda", SO))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): {tree} module {got} differs from its receipt {rec['module_sha256']}")
    return tree, got


def tcsig_pkg(arm):
    rec = json.load(open(os.path.join(ROOT, TCSIG_RECEIPT[arm])))
    pkg = os.path.join(TREES[arm], "tc_signal")
    if sha(os.path.join(pkg, "tc_signal", SO.replace("tensor_cuda", "tc_signal"))) != rec["module_sha256"]:
        raise SystemExit("REFUSED (L103): tc_signal module differs from its receipt")
    return pkg, rec["module_sha256"]


def child(args, env, timeout):
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9m1_gpu_child.py"), *args],
                       cwd=FR + "gpu", env=env, capture_output=True, text=True, timeout=timeout)
    ls = [x for x in p.stdout.splitlines() if x.startswith("ENG9M1_CHILD ")]
    return p.returncode, (json.loads(ls[-1][13:]) if ls else None), p.stderr[-1500:]


def gf1(env):
    res = {"children": {}}
    for arm in ("P", "B"):
        tree, got = tree_pkg(arm)
        rc, rec, err = child([f"gf1_{arm}", os.path.join(tree, "tensor_cuda")], env, 120)
        res["children"][arm] = {"module_sha256": got, "exit": rc, "record": rec, "stderr_tail": err}
    return res


def l19_class(arr):
    flat = arr.reshape(-1)
    if flat.size == 0 or np.count_nonzero(flat) == 0:
        return "zero"
    return "varying" if np.unique(flat[:1 << 22]).size > 1 else "constant"


def l19_pass(n, cls):
    return cls != "zero" if n == 1 else cls == "varying"


def compare_arrays(da, db):
    ia, ib = json.load(open(os.path.join(da, "index.json"))), json.load(open(os.path.join(db, "index.json")))
    rows, mism, l19_bad = {}, 0, []
    for name in sorted(set(ia) | set(ib)):
        if name not in ia or name not in ib:
            rows[name] = {"present": [name in ia, name in ib]}
            mism += 1
            continue
        a, b = np.load(os.path.join(da, ia[name])), np.load(os.path.join(db, ib[name]))
        row = {"dtype": [a.dtype.str, b.dtype.str], "shape": [list(a.shape), list(b.shape)]}
        if a.dtype != b.dtype or a.shape != b.shape or a.dtype.itemsize not in UINT:
            row["comparable"] = False
            mism += 1
        else:
            ua = np.ascontiguousarray(a).view(UINT[a.dtype.itemsize])
            ub = np.ascontiguousarray(b).view(UINT[b.dtype.itemsize])
            n = int(np.count_nonzero(ua != ub))
            row.update(comparable=True, elements=int(a.size), mismatches=n)
            mism += n
        for side, arr in (("a", a), ("b", b)):
            cls = l19_class(arr)
            ok = l19_pass(int(arr.size), cls)
            row[f"elements_{side}"] = int(arr.size)
            row[f"l19_class_{side}"] = cls
            row[f"l19_{side}"] = ok
            if not ok:
                l19_bad.append(f"{name}:{side}")
        rows[name] = row
    classes = {}
    for r in rows.values():
        for side in ("a", "b"):
            if f"l19_class_{side}" in r:
                k = f"{'one' if r[f'elements_{side}'] == 1 else 'many'}:{r[f'l19_class_{side}']}"
                classes[k] = classes.get(k, 0) + 1
    return {"arrays": len(rows), "total_mismatches": mism, "l19_rule": "R-F8: one element nonzero; two or more "
            "nonzero and non-constant", "l19_failures": l19_bad, "l19_class_counts": classes,
            "names_equal": set(ia) == set(ib), "rows": rows}


def gf8(line, out, env):
    kind = line.split("_")[1]
    scratch = f"{FR}gpu/{line}"
    os.makedirs(scratch, exist_ok=True)
    res = {"children": {}, "tc_signal_sha256": {}}
    for label, arm in (("B", "B"), ("P", "P"), ("B2", "B")):
        tree, got = tree_pkg(arm)
        tcsig = "-"
        if kind == "voice":
            tcsig, res["tc_signal_sha256"][label] = tcsig_pkg(arm)
        d = os.path.join(scratch, label)
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9c_f1_consumer.py"), kind,
                            os.path.join(tree, "tensor_cuda"), tcsig, d], cwd=FR + "gpu", env=env,
                           capture_output=True, text=True, timeout=150)
        ls = [x for x in p.stdout.splitlines() if x.startswith("ENG9A_CONSUMER ")]
        rec = json.loads(ls[-1][15:]) if ls else None
        if rec:
            rec.pop("arrays", None)
        res["children"][label] = {"arm": arm, "module_sha256": got, "exit": p.returncode, "record": rec,
                                  "refusal_in_stderr": "was modified in place after the forward" in p.stderr,
                                  "stderr_tail": p.stderr[-1500:]}
    ok = all(c["exit"] == 0 and c["record"] for c in res["children"].values())
    res["P_vs_B"] = compare_arrays(os.path.join(scratch, "B"), os.path.join(scratch, "P")) if ok else None
    res["B_vs_B2"] = compare_arrays(os.path.join(scratch, "B"), os.path.join(scratch, "B2")) if ok else None
    return res


def main():
    line = sys.argv[1]
    if line.startswith("tcs_"):
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import eng9m1_gpu_step_tcs
        return eng9m1_gpu_step_tcs.main()
    out = os.path.join(ROOT, "artifacts/eng9m1/gpu", line)
    os.makedirs(out)
    res = {"line": line, "start": now(), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMPDIR=FR + "tmp/gpu", ENG9M1_FLOOR_ONCE="1",
               NVIDIA_TF32_OVERRIDE="0")
    for d in ("tmp/gpu", "gpu", "pt"):
        os.makedirs(FR + d, exist_ok=True)
    if line.startswith("gpu_"):
        arm = line.split("_")[1]
        module_sha = tree_pkg(arm)[1]
        try:
            rc = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9m1_suite.py"), "run",
                                 f"gpu_{arm}", arm, "--lane", "gpu", "--group", "core", "--budget", "200"], cwd=ROOT, timeout=470, env=env).returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            rc, timed_out = None, True
        res.update(kind="GPU suite part", module_sha256=module_sha, series=f"gpu_{arm}", runner_exit=rc, runner_timeout_470s=timed_out)
    elif line == "gf1_values_P":
        res.update(kind="GCF1 values", **gf1(env))
    elif line in ("gf8_voice_P", "gf8_grapa_P"):
        res.update(kind="consumer", **gf8(line, out, env))
    else:
        raise SystemExit(f"unknown line {line}")
    res["end"] = now()
    with open(os.path.join(out, "RESULT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("ENG9M1 gpu step", line, "done", flush=True)


if __name__ == "__main__":
    main()
