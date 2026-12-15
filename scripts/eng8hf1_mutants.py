"""ENG8H-F1 GHF9 mutant driver (mutants registered in artifacts/eng8h_f1/MUTANTS.json before any of them ran).

  python3 -B -P scripts/eng8hf1_mutants.py build <id>      patch a copy of Build F's sources, build, restore, package
  python3 -B -P scripts/eng8hf1_mutants.py cpu <id>        run the registered killing row on the engine mutant
  python3 -B -P scripts/eng8hf1_mutants.py testcode <id>   run the registered constructed record on the test-code mutant

Engine mutants: /tmp/eng8hf1_mut/src (a copy of /tmp/eng8hf1_src_F), one configured build dir /tmp/eng8hf1_mut/build,
each package under /tmp/eng8hf1_mut/<id>/pkg. Every patch is an exact text replacement whose old text occurs once; the
source is restored from Build F's tree after each build and its sha256 re-checked. A kill needs the registered assertion
to fail on the mutant and "ENG8H_MUTANT_LINE <id>" in the killing row's captured stderr. No mutant runs on a GPU.

Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); the ENG8-H mutant driver (scripts/eng8h_mutants.py,
this repo), whose build-patch-restore form this copies. No other prior art known to me.
"""
import contextlib
import datetime
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
MUT = "/tmp/eng8hf1_mut"
SRC_F = "/tmp/eng8hf1_src_F"
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
OUT = os.path.join(ROOT, "artifacts/eng8h_f1/MUTANT_RESULTS.json")
K, O, A = "tensor_cuda/src/kernels.cu", "tensor_cuda/src/ops.cpp", "tensor_cuda/src/autograd.cpp"
MARK = 'std::fprintf(stderr, "ENG8H_MUTANT_LINE {}\\n");'
PROFILE_CHECK = ('  if (workspace && profile_append_rows > 0)  // ENG8H-F1 R-HF1\n'
                 '    require_cuda_storage("apa_int4_profile", {{"q", &q}, {"k", &k}, {"v", &v}, '
                 '{"workspace.codes", &workspace->codes}, {"workspace.scales", &workspace->scales}});\n')
AXPY = ('  if (other.numel() > 0)  // ENG8H-F1 R-HF2\n'
        '    DISPATCH_FLOAT(other.dtype, T, { require_cuda_storage("axpy_", {{"param", &param}, {"other", &other}}); });\n')
EMB = '  if (dev_idx && row == 0) require_cuda_storage("embedding_fwd", {{"idx", &idx}});  // ENG8H-F1 R-HF2 R-HF3\n'
MX = ('        require_cuda_storage(where, {{"x", &x}, {"blocks", &blocks}, {"scales", &scales}, {"out", &out}});  '
      '// ENG8H-F1 R-HF3\n')
MASK = ('  if (a.device().is_cuda() && a.data().numel() > 0 &&  // ENG8H-F1 R-HF3\n'
        '      (a.dtype() == DType::Float32 || a.dtype() == DType::Float16 || a.dtype() == DType::BFloat16))\n'
        '    tc::require_cuda_storage("where", {{"c", &mask.data()}});\n')
RESTORE = '    for (auto& leaf : leaf_grads) leaf.first->grad = leaf.second;  // ENG8H-F1 R-HF4\n'

PATCHES = {
    "mHF1": (K, [(PROFILE_CHECK, '  if (workspace && profile_append_rows > 0) { ' + MARK.format("mHF1") +
                  ' workspace->valid_rows = k.shape[2] - profile_append_rows; }\n' + PROFILE_CHECK)]),
    "mHF2": (K, [(AXPY, '  ' + MARK.format("mHF2") +
                  ' require_cuda_storage("axpy_", {{"param", &param}, {"other", &other}});\n')]),
    "mHF3": (K, [(EMB, '  if (dev_idx) { ' + MARK.format("mHF3") + ' (void)embedding_index_record("embedding"); }\n' +
                  EMB)]),
    "mHF4": (K, [(MX, '        ' + MARK.format("mHF4") + '\n')]),
    "mHF5": (O, [(MASK, '  ' + MARK.format("mHF5") + '\n')]),
    "mHF6": (A, [(RESTORE, '    ' + MARK.format("mHF6") + '\n'), ('#include <atomic>\n', '#include <atomic>\n#include <cstdio>\n')]),
}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def record(mid, **kw):
    res = json.load(open(OUT)) if os.path.exists(OUT) else {"registered": "artifacts/eng8h_f1/MUTANTS.json", "mutants": {}}
    res["mutants"].setdefault(mid, {}).update(kw)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)


def apply(text, pairs):
    for old, new in pairs:
        if text.count(old) != 1:
            raise SystemExit(f"REFUSED: patch anchor occurs {text.count(old)} times: {old[:80]!r}")
        text = text.replace(old, new)
    return text


def build(mid):
    src_root = os.path.join(MUT, "src")
    if not os.path.isdir(src_root):
        shutil.copytree(SRC_F, src_root, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    rel, pairs = PATCHES[mid]
    for f in (K, O, A):
        assert sha(os.path.join(src_root, f)) == sha(os.path.join(SRC_F, f)), f"mutant tree not at Build F: {f}"
    target, pristine = os.path.join(src_root, rel), os.path.join(SRC_F, rel)
    with open(target, "w") as f:
        f.write(apply(open(pristine).read(), pairs))
    patched = sha(target)
    snap = os.path.join(MUT, mid, "src_snapshot", rel)
    os.makedirs(os.path.dirname(snap), exist_ok=True)
    shutil.copyfile(target, snap)
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf1_build.py"), mid,
                        os.path.join(src_root, "tensor_cuda"), "--build-dir", os.path.join(MUT, "build"),
                        "--receipts", "artifacts/eng8h_f1/mutants/build"], capture_output=True, text=True, timeout=3500)
    shutil.copyfile(pristine, target)
    out = {"patched_file": rel, "patched_sha256": patched, "build_exit": p.returncode, "build_stdout": p.stdout[-400:],
           "source_restored_to_F": sha(target) == sha(pristine), "time": now()}
    if p.returncode == 0:
        b = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f1/mutants/build", f"BUILD_{mid}.json")))
        pkg = os.path.join(MUT, mid, "pkg")
        if os.path.exists(pkg):
            os.rename(pkg, pkg + "." + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
        shutil.copytree(os.path.join(ROOT, "tensor_cuda/build-eng8h/F/pkg/tensor_cuda"), os.path.join(pkg, "tensor_cuda"),
                        ignore=shutil.ignore_patterns("*.so", "__pycache__"))
        shutil.copyfile(b["module_copy"], os.path.join(pkg, "tensor_cuda", SO))
        out.update(module_sha256=b["module_sha256"], pkg=pkg)
    record(mid, build=out)
    print(mid, "build", p.returncode, out.get("module_sha256"))


def cpu(mid):
    import eng8hf1_gates as gf
    pkg = os.path.join(MUT, mid, "pkg")
    d = os.path.join(ROOT, "artifacts/eng8h_f1/mutants", mid)
    os.makedirs(d, exist_ok=True)
    errlog = os.path.join(d, "stderr.txt")
    open(errlog, "w").close()
    env = dict(os.environ, ENG8H_STDERR_LOG=errlog, ENG8H_SCRATCH=f"{MUT}/{mid}/probe", TMPDIR=f"{MUT}/{mid}/probe_tmp")
    os.makedirs(f"{MUT}/{mid}/probe_tmp", exist_ok=True)
    py = [sys.executable, "-B", "-P"]

    def rows(names):
        out = os.path.join(d, "rows.json")
        subprocess.run(py + [os.path.join(ROOT, "scripts/eng8hf1_rows.py"), pkg, out, "--rows", ",".join(names)],
                       env=env, check=True, timeout=1500, capture_output=True)
        return json.load(open(out))["rows"]

    def probe(key, mode):
        out = os.path.join(d, "probe_standin.json")
        subprocess.run(py + [os.path.join(ROOT, "scripts/eng8h_probe.py"), pkg, out, "--lane", "standin", "--modes",
                             mode, "--only", key], env=env, check=True, timeout=1500, capture_output=True)
        return json.load(open(out))["rows"]

    res = {"time": now(), "stderr_log": os.path.relpath(errlog, ROOT)}
    if mid == "mHF1":
        r = rows(["h01_profile"])["h01_profile"]
        res.update(row="GHF3 h01_profile", observed={k: r.get(k) for k in r if "valid_rows" in k},
                   assertion_holds=r["valid_rows_after"] == r["valid_rows_before"])
    elif mid == "mHF2":
        r = rows(["h02_axpy_int64_host"])["h02_axpy_int64_host"]["call"]
        b = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f1/repro/ROWS_B.json")))["rows"]["h02_axpy_int64_host"]["call"]
        res.update(row="GHF2 h02_axpy_int64_host", observed=r.get("message"), B=b.get("message"),
                   assertion_holds=r.get("message") == b.get("message"))
    elif mid in ("mHF3", "mHF5"):
        key, mode, name, op = {"mHF3": ("C.embedding", "mixed:0", "h04_emb_weight_host_idx_cuda", "weight"),
                               "mHF5": ("T.masked_fill", "mixed:1", "h06_masked_fill_mask_host", "c")}[mid]
        p = next(x for x in probe(key, "mixed") if x["mode"] == mode)
        r = rows([name])[name]["call"]
        per = {f"{key} {mode}": {"message": p.get("message"), "work": gf.work_f(p)},
               name: {"message": r.get("message"), "work": gf.work_f(r)}}
        holds = all(gf.refused(x) and not gf.work_f(x) and gf.GUARD.match(x["message"]).group(2) == op for x in (p, r))
        res.update(row=f"GHF1 {key} {mode} + {name}", observed=per, assertion_holds=holds)
    elif mid == "mHF4":
        r = rows(["h05_mxfp4_gemv_large_x_host"])["h05_mxfp4_gemv_large_x_host"]["call"]
        res.update(row="GHF1 h05_mxfp4_gemv_large_x_host", observed={"message": r.get("message"),
                                                                       "calls": r.get("cuda_calls_by_function")},
                   assertion_holds=gf.refused(r) and r["cuda_calls_by_function"].get("cudaFuncSetAttribute", 0) == 0)
    elif mid == "mHF6":
        r = rows(["h07_empty_leaf"])["h07_empty_leaf"]
        res.update(row="GHF4 h07_empty_leaf", observed={"message": r["call"].get("message"),
                                                         "grads_before": r["grads_before"],
                                                         "grads_after": r["grads_after"]},
                   assertion_holds=r["grads_after"] == r["grads_before"])
    marker = f"ENG8H_MUTANT_LINE {mid}" in open(errlog, errors="replace").read()
    res["marker_in_killing_row_stderr"] = marker
    res["verdict"] = "KILLED" if (not res["assertion_holds"] and marker) else (
        "SURVIVED" if res["assertion_holds"] else "NOT KILLED (no marker)")
    record(mid, cpu=res)
    print(mid, res["verdict"], "assertion holds:", res["assertion_holds"], "marker:", marker)


TEST_PATCHES = {
    "mHF7": ("tensor_cuda/tests/test_bwdf2_fixes.py",
             '        guarded = rid in REBASED_ROWS and r["raised"] == "RuntimeError" and any(  # ENG8-H R-H6, ENG8H-F1 R-HF7\n',
             '        sys.stderr.write("ENG8H_MUTANT_LINE mHF7\\n")\n'
             '        guarded = r["raised"] == "RuntimeError" and any(  # ENG8-H R-H6\n'),
    "mHF8": ("tensor_cuda/tests/test_eng6_operand_contracts.py",
             '    return bool(m) and type(e.get("cuda_calls")) is int and e["cuda_calls"] == 0 and bool(  # ENG8H-F1 R-HF8\n',
             '    sys.stderr.write("ENG8H_MUTANT_LINE mHF8\\n")\n'
             '    return bool(m) and e.get("cuda_calls", 0) <= b.get("cuda_calls", 0) and bool(\n'),
}


def testcode(mid):
    import eng8hf1_repro_tests as rt
    rel, old, new = TEST_PATCHES[mid]
    fixed = os.path.join(ROOT, rel)
    mdir = os.path.join(MUT, mid)
    os.makedirs(mdir, exist_ok=True)
    mutated = os.path.join(mdir, os.path.basename(rel))
    with open(mutated, "w") as f:
        f.write(apply(open(fixed).read(), [(old, new)]))
    res = {"time": now(), "fixed_file": rel, "fixed_sha256": sha(fixed), "mutant_file": mutated,
           "mutant_sha256": sha(mutated)}
    cases = []
    if mid == "mHF7":
        tests = os.path.join(ROOT, "tensor_cuda/tests")
        unreg = [x for x in rt.preflight_rows(tests) if not any(
            x[1] == r for r in rt.functions(fixed, {"REBASED_ROWS"})["REBASED_ROWS"])]
        for path, label in ((fixed, "fixed"), (mutated, "mutant")):
            fn = rt.functions(path, {"verdict", "REBASED_ROWS"}, {"sys": sys})["verdict"]
            for f, rid in unreg:
                src = open(os.path.join(tests, f)).read()
                m = re.search(r'\(\s*"' + re.escape(rid) + r'",\s*"[^"]*",\s*"preflight",\s*(?:"(?:[^"\\]|\\.)*",\s*){2}'
                              r'\[\s*"([^"]+)"', src)
                want = m.group(1)
                row = (rid, "", "preflight", "", "", [want], {}, None)
                rec = {"raised": "RuntimeError", "message": want[len("CUDA error at "):] +
                       ": a must be a CUDA tensor (got host storage)", "calls": 0, "by_function": {}}
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    v = fn(row, rec)
                cases.append({"build": label, "rid": rid, "record": rec["message"], "verdict": v, "accepted": v is None,
                              "marker": f"ENG8H_MUTANT_LINE {mid}" in err.getvalue()})
    else:
        brec = {r["key"]: r for r in json.load(open(os.path.join(ROOT, "artifacts/eng6/g1/B_cpu_probe_F3.json")))["rows"]}
        for path, label in ((fixed, "fixed"), (mutated, "mutant")):
            g = rt.functions(path, {"_guard_at_b_step", "HOST_LAUNCH"}, {"sys": sys})
            for key in sorted(g["HOST_LAUNCH"]):
                b = brec[key]
                op = re.match(r"CUDA error at (.+?): ", b["message"]).group(1)
                e = {"outcome": "raised", "exc_type": "RuntimeError", "cuda_calls": b["cuda_calls"],
                     "message": f"{op}: x must be a CUDA tensor (got host storage)"}
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    v = bool(g["_guard_at_b_step"](e, b))
                cases.append({"build": label, "key": key, "B_cuda_calls": b["cuda_calls"], "record_cuda_calls":
                              e["cuda_calls"], "accepted": v, "marker": f"ENG8H_MUTANT_LINE {mid}" in err.getvalue()})
    fixed_rejects = all(not c["accepted"] for c in cases if c["build"] == "fixed")
    mutant_accepts = [c for c in cases if c["build"] == "mutant" and c["accepted"]]
    marker = bool(mutant_accepts) and all(c["marker"] for c in mutant_accepts)
    res.update(cases=cases, fixed_rejects_every_record=fixed_rejects, mutant_accepts=len(mutant_accepts),
               marker_in_killing_row_stderr=marker,
               verdict="KILLED" if (fixed_rejects and mutant_accepts and marker) else "SURVIVED")
    record(mid, testcode=res)
    print(mid, res["verdict"], "fixed rejects:", fixed_rejects, "mutant accepts:", len(mutant_accepts), "marker:", marker)


if __name__ == "__main__":
    {"build": build, "cpu": cpu, "testcode": testcode}[sys.argv[1]](sys.argv[2])
