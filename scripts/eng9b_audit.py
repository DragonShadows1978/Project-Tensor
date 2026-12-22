"""ENG9-B receipts: L08 copy records, L191 name check, L189 clean-export run, GB10 write and scope audit.

  python3 -B -P scripts/eng9b_audit.py copied         -> artifacts/eng9b/COPIED.json
  python3 -B -P scripts/eng9b_audit.py names          -> artifacts/eng9b/NAME_CHECK.txt
  python3 -B -P scripts/eng9b_audit.py clean_export   -> artifacts/eng9b/GB7_CLEAN_EXPORT.json
  python3 -B -P scripts/eng9b_audit.py gb10           -> artifacts/eng9b/GB10.json, GB10_status.txt

Prior art: none (file hashing, a line diff, git status); no prior art known to me.
"""
import difflib
import fnmatch
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "artifacts/eng9b")
WRITABLE = ["tensor_cuda/src/gemm_apa.cu", "tensor_cuda/tests/test_int4_linear.py", "tensor_cuda/tests/int4_reference.py",
            "tensor_cuda/tensor_cuda/nn.py", "tc_signal/src/dlpack_operand.cpp", "tc_signal/src/dlpack_operand.h",
            "tc_signal/src/bindings.cpp", "tc_signal/tc_signal/__init__.py", "tensor_cuda/tests/test_eng9b_*.py",
            "tc_signal/tests/test_eng9b_exit.py", "scripts/eng9b_*.py", "artifacts/eng9b/*", "tensor_cuda/build-eng9b/*",
            "tc_signal/build-eng9b/*"]
NEW_TESTS = ["tensor_cuda/tests/test_eng9b_row0.py", "tensor_cuda/tests/test_eng9b_verdict_import.py",
             "tensor_cuda/tests/test_int4_linear.py", "tc_signal/tests/test_eng9b_exit.py"]
ADAPTED = {"scripts/eng9b_suite.py": "scripts/eng8m1r2_suite.py", "scripts/eng9b_gpu_line.py": "scripts/eng8m1r2_gpu_line.py",
           "scripts/eng9b_lease_side.py": "scripts/eng8m1r2_lease_side.py"}


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha(p):
    return sha_bytes(open(p, "rb").read())


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, check=True).stdout


def changed_lines(old, new):
    return [l for l in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
            if l[:1] in "+-" and l[:3] not in ("+++", "---")]


def copied():
    rows = []
    src_commit = git("rev-parse", "tx3-f1").decode().strip()
    for f in ("tensor_cuda/tests/test_int4_linear.py", "tensor_cuda/tests/int4_reference.py"):
        src = git("show", f"tx3-f1:{f}")
        now = open(os.path.join(ROOT, f), "rb").read()
        rows.append({"file": f, "source": f"tx3-f1:{f}", "source_commit": src_commit, "sha256_source": sha_bytes(src),
                     "sha256_tree": sha_bytes(now), "byte_identical": src == now,
                     "changed_lines": changed_lines(src.decode(), now.decode())})
    base = git("show", "b64eeb39d:tensor_cuda/tests/test_int4_linear.py")
    adapted = []
    for new, old in ADAPTED.items():
        a, b = open(os.path.join(ROOT, old)).read(), open(os.path.join(ROOT, new)).read()
        d = changed_lines(a, b)
        adapted.append({"file": new, "from": old, "sha256_from": sha(os.path.join(ROOT, old)),
                        "sha256_new": sha(os.path.join(ROOT, new)), "changed_line_count": len(d), "changed_lines": d})
    nn_old = git("show", "b64eeb39d:tensor_cuda/tensor_cuda/nn.py").decode()
    nn_new = open(os.path.join(ROOT, "tensor_cuda/tensor_cuda/nn.py")).read()
    import ast
    rec = {"L08_ports": rows, "replaced_base_file": {"file": "tensor_cuda/tests/test_int4_linear.py",
                                                     "sha256_b64eeb39d": sha_bytes(base)},
           "adapted_scripts": adapted,
           "stand_in_copy": json.load(open(os.path.join(OUT, "INSTRUMENTS.json")))["I2"],
           "nn_py_comment_removal": {"changed_lines": changed_lines(nn_old, nn_new),
                                     "ast_identical": ast.dump(ast.parse(nn_old)) == ast.dump(ast.parse(nn_new))}}
    json.dump(rec, open(os.path.join(OUT, "COPIED.json"), "w"), indent=1)
    print("copied", [(r["file"], r["byte_identical"]) for r in rows], "nn ast identical",
          rec["nn_py_comment_removal"]["ast_identical"], [(a["file"], a["changed_line_count"]) for a in adapted])


def names():
    lines = json.load(open(os.path.join(OUT, "GPU_LINES.json")))["lines"]
    tree = "/tmp/eng9b_tree_E"
    want = set()
    for l in lines.values():
        want |= set(re.findall(r"scripts/[\w./-]+\.py", l["command"]))
    want |= {"scripts/eng9b_gpu_child.py", "scripts/eng9b_suite.py", "scripts/eng9b_compare.py",
             "scripts/eng9b_gpu_verdict.py", "scripts/eng9b_gpu_line.py", "tensor_cuda/tests/test_int4_linear.py",
             "tensor_cuda/tests/int4_reference.py"}
    out = [f"ENG9-B L191 name check: every script and test path named by GPU_LINES.json and the step exists in E's "
           f"export ({tree}, TREE_E.json) with the worktree's bytes"]
    ok = True
    for p in sorted(want):
        a, b = os.path.join(tree, p), os.path.join(ROOT, p)
        good = os.path.exists(a) and sha(a) == sha(b)
        ok &= good
        out.append(f"{'OK ' if good else 'MISSING/DIFFERS'} {p} {sha(b) if os.path.exists(b) else '-'}")
    for arm in ("B", "E", "MT1", "SB", "SE"):
        r = json.load(open(os.path.join(OUT, "build", f"BUILD_{arm}.json")))
        p = os.path.join(ROOT, r["pkg"])
        good = os.path.isdir(p)
        ok &= good
        out.append(f"{'OK ' if good else 'MISSING'} build {arm} package {r['pkg']} module {r['module_sha256']}")
    out.append("VERDICT " + ("PASS" if ok else "FAIL"))
    open(os.path.join(OUT, "NAME_CHECK.txt"), "w").write("\n".join(out) + "\n")
    print(out[-1])


def clean_export():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import eng9b_compare
    e = eng9b_compare.merged("cpu99_E+cpu99tcs_E", os.path.join(OUT, "suite"))["outcomes"]
    pk = {a: os.path.join(ROOT, json.load(open(os.path.join(OUT, "build", f"BUILD_{a}.json")))["pkg"]) for a in ("E", "SE")}
    env = dict(os.environ, PYTHONPATH=pk["E"] + os.pathsep + pk["SE"], CUDA_VISIBLE_DEVICES="99",
               PYTHONDONTWRITEBYTECODE="1", TMPDIR="/tmp/eng9b_tmp/clean")
    os.makedirs("/tmp/eng9b_tmp/clean", exist_ok=True)
    junit = "/tmp/eng9b_tmp/clean/junit.xml"
    p = subprocess.run([sys.executable, "-B", "-P", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE",
                        "--rootdir", ROOT, "--basetemp=/tmp/eng9b_pt/clean_worktree", "--junitxml", junit,
                        *[os.path.join(ROOT, f) for f in NEW_TESTS]], cwd=ROOT, env=env, capture_output=True, text=True,
                       timeout=1500)
    import xml.etree.ElementTree as ET
    wt = {}
    for tcase in ET.parse(junit).getroot().iter("testcase"):
        cls, name = tcase.get("classname"), tcase.get("name")
        mod = cls.replace(".", "/") + ".py"
        out = "passed"
        for ch in tcase:
            if ch.tag in ("failure", "error"):
                out = "failed" if ch.tag == "failure" else "error"
            elif ch.tag == "skipped":
                out = "skipped"
        wt[f"{mod}::{name}"] = out
    rows = {}
    for k, v in wt.items():
        rows[k] = {"worktree": v, "export_tree_E": e.get(k)}
    sel = {k: v for k, v in e.items() if any(k.startswith(f + "::") for f in NEW_TESTS)}
    skips = []
    for f in NEW_TESTS:
        for i, l in enumerate(open(os.path.join(ROOT, f)).read().splitlines(), 1):
            if "skip" in l and ("pytest.skip" in l or "skipif" in l):
                skips.append(f"{f}:{i}: {l.strip()}")
    ok = set(wt) == set(sel) and all(r["worktree"] == r["export_tree_E"] for r in rows.values())
    rec = {"gate": "L189 GB7 clean-export run", "verdict": "PASS" if ok else "FAIL", "files": NEW_TESTS,
           "inputs": {"tracked_reference": "tensor_cuda/tests/int4_reference.py",
                      "lab_files": [f"artifacts/apa_sp4g/lab_test_test_apa_sp4g_a{i}.py" for i in (3, 4, 5, 6)],
                      "modules": {"E": json.load(open(os.path.join(OUT, "build/BUILD_E.json")))["module_sha256"],
                                  "SE": json.load(open(os.path.join(OUT, "build/BUILD_SE.json")))["module_sha256"]}},
           "rule": "per ID, the worktree run and the export run (tree E, series cpu99_E+cpu99tcs_E) have the same IDs and "
                   "equal outcomes; the two device tests of test_int4_linear.py fail in both on the CPU (no device)",
           "worktree_run_exit": p.returncode, "ids_worktree": len(wt), "ids_export": len(sel), "rows": rows,
           "skip_when_absent_sites": skips, "stdout_tail": p.stdout[-1500:]}
    json.dump(rec, open(os.path.join(OUT, "GB7_CLEAN_EXPORT.json"), "w"), indent=1)
    print("clean export", rec["verdict"], len(wt), len(sel), p.returncode)


def gb10():
    st = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--ignored", "--untracked-files=all"],
                        capture_output=True, text=True, check=True).stdout
    open(os.path.join(OUT, "GB10_status.txt"), "w").write(st)
    rows, bad = [], []
    for l in st.splitlines():
        code, path = l[:2], l[3:]
        allowed = any(fnmatch.fnmatch(path, w) for w in WRITABLE) or path.endswith(".pyc") or "/__pycache__/" in path
        rows.append({"status": code, "path": path, "in_writable_set": allowed})
        if not allowed:
            bad.append(l)
    rec = {"gate": "GB10", "verdict": "PASS" if not bad else "FAIL", "entries": len(rows), "outside_writable_set": bad,
           "writable_set": WRITABLE, "rows": rows}
    json.dump(rec, open(os.path.join(OUT, "GB10.json"), "w"), indent=1)
    print("GB10", rec["verdict"], len(rows), "entries", bad[:20])


if __name__ == "__main__":
    {"copied": copied, "names": names, "clean_export": clean_export, "gb10": gb10}[sys.argv[1]]()
