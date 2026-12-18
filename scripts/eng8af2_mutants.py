"""ENG8A-F2 GG5 mutant driver, copied from scripts/eng8af1_mutants.py with paths moved to this round and the mutant table
replaced by GG5's (mutants registered in artifacts/eng8a_f2/MUTANTS.json before any of them runs).

  python3 -B -P scripts/eng8af2_mutants.py register      write MUTANTS.json (refuses if it exists)
  python3 -B -P scripts/eng8af2_mutants.py build <id>    C++ mutants: patch a copy of Build G's sources, build, restore
  python3 -B -P scripts/eng8af2_mutants.py pkg <id>      Python mutants: Build G's package with the patched functional.py
  python3 -B -P scripts/eng8af2_mutants.py cpu <id>      run the CPU killing rows; write MUTANT_RESULTS.json's row

Sources: /tmp/eng8af2_mut/src (a copy of /tmp/eng8af2_src_G, Build G's tree); one configured build dir
/tmp/eng8af2_mut/build; each mutant's package under /tmp/eng8af2_mut/<id>/pkg. Every patch is an exact text replacement
whose old text occurs once; the source is restored from Build G's tree after each build and its sha256 re-checked. A kill
needs a registered killing row to fail AND "ENG8_MUTANT_LINE <id>" in that row's captured stderr (a child row's record
"markers", or the pytest report's captured stderr for an in-process row).

Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); scripts/eng8a_mutants.py (ENG8-A; ENG5/ENG6 drivers,
this repo). No other prior art known to me.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MUT = "/tmp/eng8af2_mut"
SRC_G = "/tmp/eng8af2_src_G"
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
REG = os.path.join(ROOT, "artifacts/eng8a_f2/MUTANTS.json")
OUT = os.path.join(ROOT, "artifacts/eng8a_f2/MUTANT_RESULTS.json")
MARK = 'std::fprintf(stderr, "ENG8_MUTANT_LINE {}\\n");'
PYMARK = 'import sys as _eng8_sys; _eng8_sys.stderr.write("ENG8_MUTANT_LINE {}\\n")'
ST = "tensor_cuda/tests/test_eng8a_stand_in.py::"
GPU = "tensor_cuda/tests/test_eng8a_gpu.py::"
IDX = "    chunk_rows, first_query, window = (operator.index(arg) for arg in (chunk_rows, first_query, window))\n"
TD = "        if isinstance(arg, (bool, np.timedelta64)) or not isinstance(arg, (int, np.integer)):\n"
RNG = ('        if not -2 ** 63 <= arg < 2 ** 63:\n'
       '            raise OverflowError(f"causal_pv: {name} must fit a signed 64-bit integer (got {_int_text(arg)})")\n')
DTOR = "    if (std::uncaught_exceptions() > unwinding) drop(index);\n    else end(index);\n"
WHERE = "        group_weights = tc.where(select, weights, weights.detach()) if grad else weights\n"

PATCHES = {
    "mG1": ("tensor_cuda/tensor_cuda/functional.py", [(IDX, "    " + PYMARK.format("mG1") + "\n")]),
    "mG2": ("tensor_cuda/tensor_cuda/functional.py", [
        (TD, "        " + PYMARK.format("mG2") + "\n        if isinstance(arg, bool) or not isinstance(arg, (int, np.integer)):\n")]),
    "mG3": ("tensor_cuda/tensor_cuda/functional.py", [
        (RNG, "        " + PYMARK.format("mG3") + "\n" + RNG.replace("{_int_text(arg)}", "{arg}"))]),
    "mG4": ("tensor_cuda/include/tc/bp_op_timing.h", [
        (DTOR, "    " + MARK.format("mG4") + "\n    end(index);\n"),
        ("#include <cstring>\n", "#include <cstring>\n#include <cstdio>\n")]),
    "mG5": ("tensor_cuda/tensor_cuda/functional.py", [(WHERE, "        " + PYMARK.format("mG5") + "\n        group_weights = weights\n")]),
}
REGISTRY = {
    "mG1": {"mutation": "causal_pv: the operator.index conversion dropped (the caller's objects used again)",
            "killing_assertions": [ST + "test_gg1_integer_dtype_hi[uint8-chunk_rows]: the hidden pattern equals the Python-int "
                                        "reference (chunk_rows=np.uint8: -chunk_rows - 1 wraps in _causal_hi)"], "lane": "CPU"},
    "mG2": {"mutation": "causal_pv: np.timedelta64 admitted by the integer type gate again",
            "killing_assertions": [ST + "test_gg1_refusal[first_query-timedelta_D]: TypeError whose message starts "
                                        "'causal_pv: first_query must be an int (got ' (fails: operator.index raises an "
                                        "unnamed TypeError)"], "lane": "CPU"},
    "mG3": {"mutation": "causal_pv: the full value formatted in the signed 64-bit range message",
            "killing_assertions": [ST + "test_gg1_refusal[first_query-huge_pos]: OverflowError naming causal_pv and "
                                        "first_query (fails: formatting 10**5000 raises CPython's digit-limit ValueError)"],
            "lane": "CPU"},
    "mG4": {"mutation": "bp::Scope::~Scope calls end() during an unwind again (throws from the destructor)",
            "killing_assertions": [ST + "test_gg2_bp_scope[gg2_unwind]: the child exits 0 with the original ValueError "
                                        "propagated and slot 0 (fails: std::terminate, child exit -6)"], "lane": "CPU"},
    "mG5": {"mutation": "_pv_hiding uses weights for every pattern (no tc.where detach)",
            "killing_assertions": [GPU + "test_gg4_rg2_masked_pv_weights_grad: weights gradient bitwise equal to the "
                                         "composed reference (fails: 0*inf NaN from unselected patterns)"],
            "lane": "GPU (staged mut_mG5)"},
}
CPU_ROWS = {m: [a.split(": ")[0] for a in REGISTRY[m]["killing_assertions"] if a.startswith(ST)] +
               ([REGISTRY[m]["added_cpu_assertion"].split(": ")[0]] if "added_cpu_assertion" in REGISTRY[m] else [])
            for m in REGISTRY}
ROW_OF = {"test_gg1_refusal[first_query-timedelta_D]": "gg1_first_query__timedelta_D",
          "test_gg1_refusal[first_query-huge_pos]": "gg1_first_query__huge_pos",
          "test_gg2_bp_scope[gg2_unwind]": "gg2_unwind"}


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
               "holds ENG8_MUTANT_LINE <id>. Killing assertions come from the order (GG5 table); added ones are listed as "
               "added. GPU-only kills are staged lines (mut_mG5).", "base": "Build G sources /tmp/eng8af2_src_G",
               "mutants": rows}, open(REG, "w"), indent=1)
    print("registered", list(REGISTRY))


def build(mid):
    rel, pairs = PATCHES[mid]
    src_root = os.path.join(MUT, "src")
    if not os.path.isdir(src_root):
        shutil.copytree(SRC_G, src_root, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    target, pristine = os.path.join(src_root, rel), os.path.join(SRC_G, rel)
    assert sha(target) == sha(pristine), "mutant source tree not at Build G before patching"
    with open(target, "w") as f:
        f.write(apply(open(pristine).read(), pairs))
    patched = sha(target)
    os.makedirs(os.path.join(MUT, mid), exist_ok=True)
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af2_build.py"), mid,
                        os.path.join(src_root, "tensor_cuda"), "--build-dir", os.path.join(MUT, "build"),
                        "--receipts", "artifacts/eng8a_f2/mutants/build"], capture_output=True, text=True, timeout=3500)
    shutil.copyfile(pristine, target)
    restored = sha(target) == sha(pristine)
    out = {"patched_file": rel, "patched_sha256": patched, "build_exit": p.returncode, "build_stdout": p.stdout[-600:],
           "source_restored_to_G": restored, "time": now()}
    if p.returncode == 0:
        b = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f2/mutants/build", f"BUILD_{mid}.json")))
        pkg_dir = os.path.join(MUT, mid, "pkg")
        shutil.copytree(os.path.join(ROOT, "tensor_cuda/build-eng8a/G/pkg/tensor_cuda"), os.path.join(pkg_dir, "tensor_cuda"),
                        ignore=shutil.ignore_patterns("*.so", "__pycache__"))
        shutil.copyfile(b["module_copy"], os.path.join(pkg_dir, "tensor_cuda", SO))
        out.update(module_sha256=b["module_sha256"], pkg=pkg_dir)
    assert restored
    record(mid, build=out)
    print(mid, "build exit", p.returncode, "restored", restored, out.get("module_sha256"))


def pkg(mid):
    rel, pairs = PATCHES[mid]
    dst = os.path.join(MUT, mid, "pkg")
    shutil.copytree(os.path.join(ROOT, "tensor_cuda/build-eng8a/G/pkg/tensor_cuda"), os.path.join(dst, "tensor_cuda"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    target = os.path.join(dst, "tensor_cuda", os.path.basename(rel))
    with open(target, "w") as f:
        f.write(apply(open(os.path.join(ROOT, "tensor_cuda/build-eng8a/G/pkg/tensor_cuda", os.path.basename(rel))).read(),
                      pairs))
    fb = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f2/build/BUILD_G.json")))
    assert sha(os.path.join(dst, "tensor_cuda", SO)) == fb["module_sha256"]
    record(mid, pkg={"pkg": dst, "patched_file": rel, "patched_sha256": sha(target), "module_sha256": fb["module_sha256"],
                     "time": now()})
    print(mid, "pkg", dst)


def cpu(mid):
    pkgdir = os.path.join(MUT, mid, "pkg")
    rows_dir = os.path.join(MUT, mid, "rows")
    env = dict(os.environ, PYTHONPATH=pkgdir, ENG8A_ROW_RECORD_DIR=rows_dir, TMPDIR="/tmp/eng8af2_tmp",
               CUDA_VISIBLE_DEVICES="99")
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "-rA",
                        f"--basetemp=/tmp/eng8af2_pt/mut_{mid}", "--rootdir=" + ROOT] +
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
