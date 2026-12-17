"""ENG8A-F3 GK4 mutant driver, copied from scripts/eng8af2_mutants.py with paths moved to this round (Build H, /tmp/eng8af3_*)
and the mutant table replaced by GK4's (mutants registered in artifacts/eng8a_f3/MUTANTS.json before any of them runs).

  python3 -B -P scripts/eng8af3_mutants.py register      write MUTANTS.json (refuses if it exists)
  python3 -B -P scripts/eng8af3_mutants.py build <id>    C++ mutants: patch a copy of Build H's sources, build, restore
  python3 -B -P scripts/eng8af3_mutants.py pkg <id>      Python mutants: Build H's package with the patched functional.py
  python3 -B -P scripts/eng8af3_mutants.py cpu <id>      run the CPU killing rows; write MUTANT_RESULTS.json's row

Sources: /tmp/eng8af3_mut/src (a copy of /tmp/eng8af3_src_H, Build H's tree); one configured build dir
/tmp/eng8af3_mut/build; each mutant's package under /tmp/eng8af3_mut/<id>/pkg. Every patch is an exact text replacement
whose old text occurs once; the source is restored from Build H's tree after each build and its sha256 re-checked. A kill
needs a registered killing row to fail AND "ENG8_MUTANT_LINE <id>" in that row's captured stderr (a child row's record
"markers", or the pytest report's captured stderr for an in-process row).

Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); scripts/eng8af2_mutants.py (ENG8A-F2; ENG5/ENG6/ENG8-A
drivers, this repo). No other prior art known to me.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MUT = "/tmp/eng8af3_mut"
SRC_G = "/tmp/eng8af3_src_H"
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
REG = os.path.join(ROOT, "artifacts/eng8a_f3/MUTANTS.json")
OUT = os.path.join(ROOT, "artifacts/eng8a_f3/MUTANT_RESULTS.json")
MARK = 'std::fprintf(stderr, "ENG8_MUTANT_LINE {}\\n");'
PYMARK = 'import sys as _eng8_sys; _eng8_sys.stderr.write("ENG8_MUTANT_LINE {}\\n")'
ST = "tensor_cuda/tests/test_eng8a_stand_in.py::"
GPU = "tensor_cuda/tests/test_eng8a_gpu.py::"
NTN = "    a.v->accumulate_grad(where_nd(ew_unary(ad, U_ISFINITE), g, z));\n"
WRAP = ("    for name, arg in named:\n"
        "        try:\n"
        "            converted.append(operator.index(arg))\n"
        "        except Exception as exc:\n"
        "            raise TypeError(f\"causal_pv: {name} must be an int (got {type(arg).__name__})\") from exc\n")
DESTROY = ("    if (rows[at].start) quiet(cudaEventDestroy(rows[at].start));\n"
           "    if (rows[at].stop) quiet(cudaEventDestroy(rows[at].stop));\n")

PATCHES = {
    "mK1": ("tensor_cuda/src/ops.cpp", [(NTN, "    " + MARK.format("mK1") + "\n    a.v->accumulate_grad(g);\n")]),
    "mK2": ("tensor_cuda/tensor_cuda/functional.py", [
        (WRAP, "    " + PYMARK.format("mK2") + "\n    for name, arg in named:\n        converted.append(operator.index(arg))\n")]),
    "mK3": ("tensor_cuda/include/tc/bp_op_timing.h", [
        (DESTROY, "    " + MARK.format("mK3") + "\n" + DESTROY.replace("if (rows[at].", "if (own && rows[at].")),
        ("#include <cstring>\n", "#include <cstring>\n#include <cstdio>\n")]),
}
REGISTRY = {
    "mK1": {"mutation": "nan_to_num's backward is identity again (the incoming gradient passed at every position)",
            "killing_assertions": [GPU + "test_gk3_nan_to_num_grad[float32]: bits(x.grad) == 0 at the NaN, +inf and -inf "
                                         "positions (fails: the upstream gradient appears there)",
                                   GPU + "test_gk3_nan_to_num_grad[float16]: as float32",
                                   GPU + "test_gk3_nan_to_num_grad[bfloat16]: as float32",
                                   GPU + "test_gg4_rg2_masked_pv_weights_grad: value gradient bitwise equal to the composed "
                                         "reference (fails: hidden keys 2 and 6 get every row's weight, 1.75 vs 0.25 and "
                                         "2.125 vs 1.5)"],
            "lane": "GPU (staged mut_mK1)"},
    "mK2": {"mutation": "causal_pv: the operator.index failure is not wrapped (the original exception escapes)",
            "killing_assertions": [ST + "test_gk1_index_failure_named[first_query-none]: TypeError with message exactly "
                                        "'causal_pv: first_query must be an int (got Scalar)' and __cause__ TypeError (fails: "
                                        "\"'NoneType' object is not callable\", no cause)"],
            "lane": "CPU"},
    "mK3": {"mutation": "bp::drop() does not destroy a popped live child's events (only the dropped scope's own)",
            "killing_assertions": [ST + "test_gk1_bp_drop_live_child[gk1_drop_manual_child]: each of the manual child's two "
                                        "events gets exactly one successful cudaEventDestroy (fails: 0 destroy calls)"],
            "lane": "CPU"},
}
CPU_ROWS = {m: [a.split(": ")[0] for a in REGISTRY[m]["killing_assertions"] if a.startswith(ST)] +
               ([REGISTRY[m]["added_cpu_assertion"].split(": ")[0]] if "added_cpu_assertion" in REGISTRY[m] else [])
            for m in REGISTRY}
ROW_OF = {"test_gk1_index_failure_named[first_query-none]": "gk1_index_first_query__none",
          "test_gk1_bp_drop_live_child[gk1_drop_manual_child]": "gk1_drop_manual_child"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def apply(text, pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"REFUSED: patch anchor occurs {text.count(old)} times: {old[:80]!r}")
        text = text.replace(old, new)
    return text


def record(mid, **kw):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {"mutants": {}}
    res["mutants"].setdefault(mid, {}).update(kw)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


def register():
    if os.path.exists(REG):
        raise SystemExit("REFUSED: MUTANTS.json exists (write-once)")
    for mid, (rel, pairs) in PATCHES.items():
        apply(open(os.path.join(SRC_G, rel)).read(), pairs)
    rows = [{"id": m, "file": PATCHES[m][0], **REGISTRY[m],
             "patch": [{"old": o, "new": n} for o, n in PATCHES[m][1]]} for m in REGISTRY]
    json.dump({"written_utc": now(), "rule": "KILLED = a registered killing assertion fails AND that row's captured stderr "
               "holds ENG8_MUTANT_LINE <id>. Killing assertions come from the order (GK4 table); added ones are listed as "
               "added. GPU-only kills are staged lines (mut_mK1).", "base": "Build H sources /tmp/eng8af3_src_H",
               "mutants": rows}, open(REG, "w"), indent=1)
    print("registered", list(REGISTRY))


def build(mid):
    rel, pairs = PATCHES[mid]
    src_root = os.path.join(MUT, "src")
    if not os.path.isdir(src_root):
        shutil.copytree(SRC_G, src_root, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    target, pristine = os.path.join(src_root, rel), os.path.join(SRC_G, rel)
    assert sha(target) == sha(pristine), "mutant source tree not at Build H before patching"
    with open(target, "w") as f:
        f.write(apply(open(pristine).read(), pairs))
    patched = sha(target)
    os.makedirs(os.path.join(MUT, mid), exist_ok=True)
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af3_build.py"), mid,
                        os.path.join(src_root, "tensor_cuda"), "--build-dir", os.path.join(MUT, "build"),
                        "--receipts", "artifacts/eng8a_f3/mutants/build"], capture_output=True, text=True, timeout=3500)
    shutil.copyfile(pristine, target)
    restored = sha(target) == sha(pristine)
    out = {"patched_file": rel, "patched_sha256": patched, "build_exit": p.returncode, "build_stdout": p.stdout[-600:],
           "source_restored_to_H": restored, "time": now()}
    if p.returncode == 0:
        b = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f3/mutants/build", f"BUILD_{mid}.json")))
        pkg_dir = os.path.join(MUT, mid, "pkg")
        shutil.copytree(os.path.join(ROOT, "tensor_cuda/build-eng8a/H/pkg/tensor_cuda"), os.path.join(pkg_dir, "tensor_cuda"),
                        ignore=shutil.ignore_patterns("*.so", "__pycache__"))
        shutil.copyfile(b["module_copy"], os.path.join(pkg_dir, "tensor_cuda", SO))
        out.update(module_sha256=b["module_sha256"], pkg=pkg_dir)
    assert restored
    record(mid, build=out)
    print(mid, "build exit", p.returncode, "restored", restored, out.get("module_sha256"))


def pkg(mid):
    rel, pairs = PATCHES[mid]
    dst = os.path.join(MUT, mid, "pkg")
    shutil.copytree(os.path.join(ROOT, "tensor_cuda/build-eng8a/H/pkg/tensor_cuda"), os.path.join(dst, "tensor_cuda"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    target = os.path.join(dst, "tensor_cuda", os.path.basename(rel))
    with open(target, "w") as f:
        f.write(apply(open(os.path.join(ROOT, "tensor_cuda/build-eng8a/H/pkg/tensor_cuda", os.path.basename(rel))).read(),
                      pairs))
    fb = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f3/build/BUILD_H.json")))
    assert sha(os.path.join(dst, "tensor_cuda", SO)) == fb["module_sha256"]
    record(mid, pkg={"pkg": dst, "patched_file": rel, "patched_sha256": sha(target), "module_sha256": fb["module_sha256"],
                     "time": now()})
    print(mid, "pkg", dst)


def cpu(mid):
    pkgdir = os.path.join(MUT, mid, "pkg")
    rows_dir = os.path.join(MUT, mid, "rows")
    env = dict(os.environ, PYTHONPATH=pkgdir, ENG8A_ROW_RECORD_DIR=rows_dir, TMPDIR="/tmp/eng8af3_tmp",
               CUDA_VISIBLE_DEVICES="99")
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "-rA",
                        f"--basetemp=/tmp/eng8af3_pt/mut_{mid}", "--rootdir=" + ROOT] +
                       [os.path.join(ROOT, r) for r in CPU_ROWS[mid]], cwd=ROOT, env=env, capture_output=True,
                       text=True, timeout=1500)
    with open(os.path.join(MUT, mid, "pytest.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr\n" + p.stderr)
    rows = []
    for tid in CPU_ROWS[mid]:
        name = tid.split("::", 1)[1]
        failed = any(l.startswith("FAILED") and name in l for l in p.stdout.splitlines())
        rec_path = os.path.join(rows_dir, ROW_OF.get(name, "-") + ".json")
        rec = json.load(open(rec_path)) if os.path.exists(rec_path) else {}
        if rec:
            marker = f"ENG8_MUTANT_LINE {mid}" in rec.get("markers", [])
        else:
            section = p.stdout.split(f"_ {name} _", 1)[-1].split("\n___", 1)[0] if f"_ {name} _" in p.stdout else ""
            marker = f"ENG8_MUTANT_LINE {mid}" in section
        rows.append({"test_id": tid, "failed": failed, "marker_in_row_stderr": marker, "call": rec.get("call"),
                     "capture": rec.get("capture")})
    killed = [r for r in rows if r["failed"] and r["marker_in_row_stderr"]]
    verdict = "KILLED" if killed else "SURVIVED"
    record(mid, cpu={"rows": rows, "pytest_exit": p.returncode, "pytest_tail": p.stdout[-1500:], "verdict": verdict,
                     "killing_rows": [r["test_id"] for r in killed], "time": now()})
    print(mid, verdict, [(r["test_id"].split("::")[1], r["failed"], r["marker_in_row_stderr"]) for r in rows])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "register":
        register()
    else:
        {"build": build, "pkg": pkg, "cpu": cpu}[cmd](sys.argv[2])
