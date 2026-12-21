"""ENG9A-F1 GPU step: the command each staged line runs inside its lease (artifacts/eng9a_f1/GPU_LINES.json)."""
# Prior art: ENG5/ENG6/ENG8/ENG9-A GPU step scripts (this repo). No other prior art known to me.
import subprocess
if __name__ == "__main__" and subprocess.run(["forge-gpu-lease-check", "--require-held"]).returncode != 0:
    raise SystemExit("not inside a held forge-gpu-run lease")
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
GA3_FILES = ["tensor_cuda/tests/test_checkpoint.py", "tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py",
             "tensor_cuda/tests/test_eng9a_autograd_state.py", "tensor_cuda/tests/test_eng9a_f1_snapshot.py"]
RECEIPTS = {"B": "artifacts/eng9a/build/BUILD_B.json", "F": "artifacts/eng9a_f1/build/BUILD_F.json"}
TREES = {"B": "/tmp/eng9a_tree_B", "F": "/tmp/eng9af1_tree_F"}
TCSIG_RECEIPT = "artifacts/eng9a/build/BUILD_TCSIG.json"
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


def tcsig_pkg():
    rec = json.load(open(os.path.join(ROOT, TCSIG_RECEIPT)))
    src = os.path.join(ROOT, rec["module_copy_rel"])
    if sha(src) != rec["module_sha256"]:
        raise SystemExit("REFUSED (L103): tc_signal module differs from its receipt")
    pkg = "/tmp/eng9af1_gpu/tcsig_pkg"
    dst = os.path.join(pkg, "tc_signal")
    os.makedirs(dst, exist_ok=True)
    tree = "/tmp/eng9af1_tree_F/tc_signal/tc_signal"
    for n in sorted(os.listdir(tree)):
        if n.endswith(".py"):
            with open(os.path.join(tree, n), "rb") as a, open(os.path.join(dst, n), "wb") as b:
                b.write(a.read())
    with open(src, "rb") as a, open(os.path.join(dst, os.path.basename(src)), "wb") as b:
        b.write(a.read())
    return pkg, rec["module_sha256"]


def junit_outcomes(path):
    out = {}
    for case in ET.parse(path).getroot().iter("testcase"):
        cls, name = case.get("classname", ""), case.get("name", "")
        tid = cls.replace(".", "/") + ".py::" + name
        kinds = {c.tag for c in case}
        out[tid] = ("failed" if "failure" in kinds else "error" if "error" in kinds else
                    "skipped" if "skipped" in kinds else "passed")
    return out


def ga3(out, env):
    res = {"arms": {}}
    for arm in ("F", "B"):
        tree, got = tree_pkg(arm)
        junit = os.path.join(out, f"junit_{arm}.xml")
        e = dict(env, PYTHONPATH=os.path.join(tree, "tensor_cuda"))
        files = [f for f in GA3_FILES if os.path.exists(os.path.join(tree, f))]
        p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE",
                            "--rootdir=" + tree, f"--basetemp=/tmp/eng9af1_pt/ga3_{arm}", "--junitxml=" + junit,
                            *[os.path.join(tree, f) for f in files]], cwd=tree, env=e, capture_output=True,
                           text=True, timeout=240)
        res["arms"][arm] = {"module_sha256": got, "pytest_exit": p.returncode, "files": files,
                            "outcomes": junit_outcomes(junit) if os.path.exists(junit) else None,
                            "stdout_tail": p.stdout[-2500:]}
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


def ga6(line, out, env):
    kind = line.split("_")[1]
    scratch = f"/tmp/eng9af1_gpu/{line}"
    os.makedirs(scratch, exist_ok=True)
    tcsig = "-"
    res = {"children": {}}
    if kind == "voice":
        tcsig, res["tc_signal_sha256"] = tcsig_pkg()
    for label, arm in (("B", "B"), ("F", "F"), ("B2", "B")):
        tree, got = tree_pkg(arm)
        d = os.path.join(scratch, label)
        p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9a_consumer.py"), kind,
                            os.path.join(tree, "tensor_cuda"), tcsig, d], cwd="/tmp/eng9af1_gpu", env=env,
                           capture_output=True, text=True, timeout=150)
        ls = [x for x in p.stdout.splitlines() if x.startswith("ENG9A_CONSUMER ")]
        rec = json.loads(ls[-1][15:]) if ls else None
        if rec:
            rec.pop("arrays", None)
        res["children"][label] = {"arm": arm, "module_sha256": got, "exit": p.returncode, "record": rec,
                                  "stderr_tail": p.stderr[-1500:]}
    ok = all(c["exit"] == 0 and c["record"] for c in res["children"].values())
    res["F_vs_B"] = compare_arrays(os.path.join(scratch, "B"), os.path.join(scratch, "F")) if ok else None
    res["B_vs_B2"] = compare_arrays(os.path.join(scratch, "B"), os.path.join(scratch, "B2")) if ok else None
    return res


def main():
    line = sys.argv[1]
    out = os.path.join(ROOT, "artifacts/eng9a_f1/gpu", line)
    os.makedirs(out)
    res = {"line": line, "start": now(), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMPDIR="/tmp/eng9af1_tmp/gpu", ENG8H_FLOOR_ONCE="1",
               NVIDIA_TF32_OVERRIDE="0")
    os.makedirs("/tmp/eng9af1_tmp/gpu", exist_ok=True)
    os.makedirs("/tmp/eng9af1_gpu", exist_ok=True)
    if line.startswith("gpu_"):
        arm = line[4]
        try:
            rc = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9a_f1_suite.py"), "run",
                                 f"gpu_{arm}", arm, "--budget", "200"], cwd=ROOT, timeout=470, env=env).returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            rc, timed_out = None, True
        res.update(kind="GA5 suite part", series=f"gpu_{arm}", runner_exit=rc, runner_timeout_470s=timed_out)
    elif line == "ga3_F":
        res.update(kind="GF7 ga3_F GPU rows", **ga3(out, env))
    elif line in ("ga6_voice_F", "ga6_grapa_F"):
        res.update(kind="GF7 consumer", **ga6(line, out, env))
    else:
        raise SystemExit(f"unknown line {line}")
    res["end"] = now()
    with open(os.path.join(out, "RESULT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("ENG9AF1 gpu step", line, "done", flush=True)


if __name__ == "__main__":
    main()
