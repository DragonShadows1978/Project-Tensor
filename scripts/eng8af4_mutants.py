"""ENG8A-F4 GL4 mutant driver, copied from scripts/eng8af3_mutants.py with paths moved to this round (Build I, /tmp/eng8af4_*)
and the mutant table replaced by GL4's (mutants registered in artifacts/eng8a_f4/MUTANTS.json before any of them runs).

  python3 -B -P scripts/eng8af4_mutants.py register      write MUTANTS.json (refuses if it exists)
  python3 -B -P scripts/eng8af4_mutants.py build <id>    C++ mutants: patch a copy of Build I's sources, build, restore
  python3 -B -P scripts/eng8af4_mutants.py pkg <id>      Python mutants: Build I's package with the patched functional.py
  python3 -B -P scripts/eng8af4_mutants.py cpu <id>      run the CPU killing rows; write MUTANT_RESULTS.json's row

Sources: /tmp/eng8af4_mut/src (a copy of /tmp/eng8af4_src_I, Build I's tree); one configured build dir
/tmp/eng8af4_mut/build; each mutant's package under /tmp/eng8af4_mut/<id>/pkg. Every patch is an exact text replacement
whose old text occurs once; the source is restored from Build I's tree after each build and its sha256 re-checked. A kill
needs a registered killing row to fail AND "ENG8_MUTANT_LINE <id>" in that row's captured stderr (a child row's record
"markers", or the pytest report's captured stderr for an in-process row).

Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); scripts/eng8af3_mutants.py (ENG8A-F3; ENG5/ENG6/ENG8-A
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
MUT = "/tmp/eng8af4_mut"
SRC_G = "/tmp/eng8af4_src_I"
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
REG = os.path.join(ROOT, "artifacts/eng8a_f4/MUTANTS.json")
OUT = os.path.join(ROOT, "artifacts/eng8a_f4/MUTANT_RESULTS.json")
MARK = 'std::fprintf(stderr, "ENG8_MUTANT_LINE {}\\n");'
PYMARK = 'import sys as _eng8_sys; _eng8_sys.stderr.write("ENG8_MUTANT_LINE {}\\n")'
ST = "tensor_cuda/tests/test_eng8a_stand_in.py::"
GPU = "tensor_cuda/tests/test_eng8a_gpu.py::"
NTN = "    a.v->accumulate_grad(where_nd(finite.reshape({finite.numel()}), g.reshape(flat), z).reshape(g.shape));\n"
NAME = "    return str.__str__(type.__dict__[\"__name__\"].__get__(type(arg)))\n"

PATCHES = {
    "mL1": ("tensor_cuda/src/ops.cpp", [(NTN, "    " + MARK.format("mL1") + "\n    a.v->accumulate_grad(where_nd("
                                              "ew_unary(a.data(), U_ISFINITE).reshape({g.numel()}), g.reshape(flat), z)"
                                              ".reshape(g.shape));\n")]),
    "mL2": ("tensor_cuda/src/ops.cpp", [(NTN, "    " + MARK.format("mL2") + "\n    a.v->accumulate_grad(where_nd(finite, g, "
                                              "z.reshape(g.shape)));\n")]),
    "mL3": ("tensor_cuda/tensor_cuda/functional.py", [(NAME, "    " + PYMARK.format("mL3") + "\n    return type(arg).__name__\n")]),
}
REGISTRY = {
    "mL1": {"mutation": "nan_to_num's backward reads the input's storage again (isfinite of a.data() at backward time, "
                        "still flattened)",
            "killing_assertions": [GPU + f"test_gl3_nan_to_num_grad_after_inplace_write[{w}-{d}]: bits(x.grad) equal to "
                                         "the upstream gradient at the forward-time finite positions and 0 elsewhere "
                                         + ("(fails: 0 at the finite positions, the write made every element +inf)"
                                            if w == "to_inf" else
                                            "(fails: the upstream gradient at the forward-time NaN/inf positions, the "
                                            "write made every element finite)")
                                   for w in ("to_inf", "to_finite") for d in ("float32", "float16", "bfloat16")],
            "lane": "GPU (staged mut_mL1)"},
    "mL2": {"mutation": "the select is rank-limited again (where_nd on the unflattened mask, gradient and zeros)",
            "killing_assertions": [ST + "test_gl1_nan_to_num_rank_served[cuda:9:1]: backward outcome ok with the gradient's "
                                        "shape equal to the input's (fails: 'where: rank 9 exceeds TC_MAX_DIMS=8')",
                                   ST + "test_gl1_nan_to_num_rank_served[cuda:9:0]: as cuda:9:1 (empty)",
                                   ST + "test_gl1_nan_to_num_rank_served[cpu:9:0]: as cuda:9:1 (empty, CPU device)"],
            "lane": "CPU"},
    "mL3": {"mutation": "the type name is read through the metaclass property again (type(arg).__name__)",
            "killing_assertions": [ST + "test_gl1_type_name_refusal[first_query-index]: TypeError with message exactly "
                                        "'causal_pv: first_query must be an int (got BadName)' and __cause__ TypeError "
                                        "(fails: RuntimeError 'eng8af4 name lookup')"],
            "lane": "CPU"},
}
CPU_ROWS = {m: [a.split(": ")[0] for a in REGISTRY[m]["killing_assertions"] if a.startswith(ST)] for m in REGISTRY}
ROW_OF = {"test_gl1_nan_to_num_rank_served[cuda:9:1]": "gl1_rank_cuda__9__1",
          "test_gl1_nan_to_num_rank_served[cuda:9:0]": "gl1_rank_cuda__9__0",
          "test_gl1_nan_to_num_rank_served[cpu:9:0]": "gl1_rank_cpu__9__0",
          "test_gl1_type_name_refusal[first_query-index]": "gl1_meta_first_query__index"}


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
               "holds ENG8_MUTANT_LINE <id>. Killing assertions come from the order (GL4 table); added ones are listed as "
               "added. GPU-only kills are staged lines (mut_mL1).", "base": "Build I sources /tmp/eng8af4_src_I",
               "mutants": rows}, open(REG, "w"), indent=1)
    print("registered", list(REGISTRY))


def build(mid):
    rel, pairs = PATCHES[mid]
    src_root = os.path.join(MUT, "src")
    if not os.path.isdir(src_root):
        shutil.copytree(SRC_G, src_root, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    target, pristine = os.path.join(src_root, rel), os.path.join(SRC_G, rel)
    assert sha(target) == sha(pristine), "mutant source tree not at Build I before patching"
    with open(target, "w") as f:
        f.write(apply(open(pristine).read(), pairs))
    patched = sha(target)
    os.makedirs(os.path.join(MUT, mid), exist_ok=True)
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af4_build.py"), mid,
                        os.path.join(src_root, "tensor_cuda"), "--build-dir", os.path.join(MUT, "build"),
                        "--receipts", "artifacts/eng8a_f4/mutants/build"], capture_output=True, text=True, timeout=3500)
    shutil.copyfile(pristine, target)
    restored = sha(target) == sha(pristine)
    out = {"patched_file": rel, "patched_sha256": patched, "build_exit": p.returncode, "build_stdout": p.stdout[-600:],
           "source_restored_to_I": restored, "time": now()}
    if p.returncode == 0:
        b = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f4/mutants/build", f"BUILD_{mid}.json")))
        pkg_dir = os.path.join(MUT, mid, "pkg")
        shutil.copytree(os.path.join(ROOT, "tensor_cuda/build-eng8a/I/pkg/tensor_cuda"), os.path.join(pkg_dir, "tensor_cuda"),
                        ignore=shutil.ignore_patterns("*.so", "__pycache__"))
        shutil.copyfile(b["module_copy"], os.path.join(pkg_dir, "tensor_cuda", SO))
        out.update(module_sha256=b["module_sha256"], pkg=pkg_dir)
    assert restored
    record(mid, build=out)
    print(mid, "build exit", p.returncode, "restored", restored, out.get("module_sha256"))


def pkg(mid):
    rel, pairs = PATCHES[mid]
    dst = os.path.join(MUT, mid, "pkg")
    shutil.copytree(os.path.join(ROOT, "tensor_cuda/build-eng8a/I/pkg/tensor_cuda"), os.path.join(dst, "tensor_cuda"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    target = os.path.join(dst, "tensor_cuda", os.path.basename(rel))
    with open(target, "w") as f:
        f.write(apply(open(os.path.join(ROOT, "tensor_cuda/build-eng8a/I/pkg/tensor_cuda", os.path.basename(rel))).read(),
                      pairs))
    fb = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f4/build/BUILD_I.json")))
    assert sha(os.path.join(dst, "tensor_cuda", SO)) == fb["module_sha256"]
    record(mid, pkg={"pkg": dst, "patched_file": rel, "patched_sha256": sha(target), "module_sha256": fb["module_sha256"],
                     "time": now()})
    print(mid, "pkg", dst)


def cpu(mid):
    pkgdir = os.path.join(MUT, mid, "pkg")
    rows_dir = os.path.join(MUT, mid, "rows")
    env = dict(os.environ, PYTHONPATH=pkgdir, ENG8A_ROW_RECORD_DIR=rows_dir, TMPDIR="/tmp/eng8af4_tmp",
               CUDA_VISIBLE_DEVICES="99")
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "-rA",
                        f"--basetemp=/tmp/eng8af4_pt/mut_{mid}", "--rootdir=" + ROOT] +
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
