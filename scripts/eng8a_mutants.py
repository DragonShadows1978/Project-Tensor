"""ENG8-A GA10 mutant driver (mutants registered in artifacts/eng8a/MUTANTS.json before any of them ran).

  python3 -B -P scripts/eng8a_mutants.py build <id>      C++ mutants: patch a copy of Build E's sources, build, revert
  python3 -B -P scripts/eng8a_mutants.py pkg <id>        Python mutants: Build E's package with the patched .py file
  python3 -B -P scripts/eng8a_mutants.py cpu <id>        run the CPU killing rows; write MUTANT_RESULTS.json's row

Sources: /tmp/eng8a_mut/src (a copy of /tmp/eng8a_src_E, Build E's tree); one configured build dir
/tmp/eng8a_mut/build; each mutant's module and package under /tmp/eng8a_mut/<id>/. Every patch is an exact text
replacement whose old text occurs once; the source is restored from Build E's tree after each build and its sha256
re-checked (receipted). A kill needs a registered killing row to fail AND the row's captured stderr to hold
"ENG8_MUTANT_LINE <id>".

Prior art: mutation testing (DeMillo, Lipton and Sayward, 1978); ENG5/ENG6 mutant drivers (this repo). No other prior art
known to me.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MUT = "/tmp/eng8a_mut"
SRC_E = "/tmp/eng8a_src_E"
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
OUT = os.path.join(ROOT, "artifacts/eng8a/MUTANT_RESULTS.json")
MARK = 'std::fprintf(stderr, "ENG8_MUTANT_LINE {}\\n");'
PYMARK = 'import sys as _eng8_sys; _eng8_sys.stderr.write("ENG8_MUTANT_LINE {}\\n")'

PATCHES = {
    "mA1": ("tensor_cuda/src/apa_spo/packed_launcher.cuh", [
        (' const int N=(int)N64;\n CheckedDeviceGuard device(k.device.index,"apa_spq1_prepare");\n',
         ' const int N=(int)N64;\n ' + MARK.format("mA1") + '\n'),
        ('int64_t(S)*D);});\n cuda_check_last("apa_spq1_prepare");\n device.restore();\n',
         'int64_t(S)*D);});\n cuda_check_last("apa_spq1_prepare");\n')]),
    "mA2": ("tensor_cuda/src/apa_spo/packed_launcher.cuh", [
        ('int64_t(S)*D);});\n cuda_check_last("apa_spq1_prepare");\n device.restore();\n',
         'int64_t(S)*D);});\n cuda_check_last("apa_spq1_prepare");\n ' + MARK.format("mA2") + '\n')]),
    "mA3": ("tensor_cuda/src/kernels.cu", [
        ('  cudaGetLastError();\n  throw report;\n}\nvoid cuda_sync() {',
         '  ' + MARK.format("mA3") + '\n  throw report;\n}\nvoid cuda_sync() {')]),
    "mA4": ("tensor_cuda/src/kernels.cu", [
        ('                                cudaGetErrorString(e));\n      cudaGetLastError();\n      throw report;\n',
         '                                cudaGetErrorString(e));\n      ' + MARK.format("mA4") + '\n      throw report;\n')]),
    "mA5": ("tensor_cuda/src/matmul.cu", [
        ('    std::runtime_error report(std::string("causal PV: ") + cudaGetErrorString(status));\n    cudaGetLastError();\n',
         '    std::runtime_error report(std::string("causal PV: ") + cudaGetErrorString(status));\n    ' +
         MARK.format("mA5") + '\n'),
        ('#include <string>\n', '#include <string>\n#include <cstdio>\n')]),
    "mA10": ("tensor_cuda/src/gemm_apa.cu", [
        ('constexpr int kThreads = 256;\n', '#warning ENG8_MUTANT_LINE mA10\nconstexpr int kThreads = 250;\n')]),
    "mA11": ("tensor_cuda/src/kernels.cu", [
        ('          check_cuda_status(cudaFuncSetAttribute(int4_gemv_kernel<T>,\n'
         '                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,\n'
         '                                                 96 * 1024),\n'
         '                            "int4_linear_fused", "cudaFuncSetAttribute");\n',
         '          ' + MARK.format("mA11") + '\n'
         '          cudaFuncSetAttribute(int4_gemv_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);\n')]),
    "mA6": ("tensor_cuda/tensor_cuda/functional.py", [
        ('    if is_causal:\n        hidden = hidden | (np.asarray(keys)[None, :] > (S - L) + np.arange(L)[:, None])\n',
         '    ' + PYMARK.format("mA6") + '\n    hidden = np.zeros_like(hidden)\n'
         '    if is_causal:\n        hidden = hidden | (np.asarray(keys)[None, :] > (S - L) + np.arange(L)[:, None])\n')]),
    "mA7": ("tensor_cuda/tensor_cuda/functional.py", [
        ('                                 for k in keys], axis=-1) == -np.inf\n',
         '                                 for k in keys], axis=-1) < 0\n        ' + PYMARK.format("mA7") + '\n')]),
    "mA8": ("tensor_cuda/tensor_cuda/functional.py", [
        ('    hi = np.clip(int(first_query) + np.arange(rows) % chunk_rows + 1, 0, S)\n',
         '    ' + PYMARK.format("mA8") + '\n'
         '    hi = np.clip(int(first_query) - (S - chunk_rows) + np.arange(rows) % chunk_rows + 1, 0, S)\n')]),
    "mA12": ("tensor_cuda/tensor_cuda/functional.py", [
        ('    keys = tc._C._nonfinite_value_keys(weights, value)\n    if not keys:\n        return tc.matmul(weights, value)\n'
         '    S = weights.shape[-1]\n',
         '    ' + PYMARK.format("mA12") + '\n    weights, value = weights.detach(), value.detach()\n'
         '    keys = tc._C._nonfinite_value_keys(weights, value)\n    if not keys:\n        return tc.matmul(weights, value)\n'
         '    S = weights.shape[-1]\n')]),
    "mA9": ("scripts/eng6_probe.py", [
        ('    shim_dir = shim_dir or tempfile.mkdtemp(prefix="eng6_shim_")\n',
         '    sys.stderr.write("ENG8_MUTANT_LINE mA9\\n"); shim_dir = "/tmp/eng6_shim"\n')]),
}
CPU_ROWS = {
    "mA1": ["tensor_cuda/tests/test_eng8a_stand_in.py::test_ga1_operand_device[packed_prepare]"],
    "mA2": ["tensor_cuda/tests/test_eng8a_stand_in.py::test_ga1_operand_device[packed_prepare]",
            "tensor_cuda/tests/test_eng8a_stand_in.py::test_ga1_restore_failure_raised[packed_prepare]"],
    "mA3": ["tensor_cuda/tests/test_eng8a_stand_in.py::test_ga2_raise_class[ga2_to]"],
    "mA4": ["tensor_cuda/tests/test_eng8a_stand_in.py::test_ga2_raise_class[ga2_storage_oom]"],
    "mA5": ["tensor_cuda/tests/test_eng8a_stand_in.py::test_ga2_raise_class[ga2_pv_copy]"],
    "mA11": ["tensor_cuda/tests/test_eng8a_stand_in.py::test_ra3_func_set_attribute[ra3_funcattr_int4]"],
}
ROW_OF = {"test_ga1_operand_device[packed_prepare]": "ga1_packed_prepare",
          "test_ga1_restore_failure_raised[packed_prepare]": "ga1_packed_prepare_restore_fails",
          "test_ga2_raise_class[ga2_to]": "ga2_to", "test_ga2_raise_class[ga2_storage_oom]": "ga2_storage_oom",
          "test_ga2_raise_class[ga2_pv_copy]": "ga2_pv_copy",
          "test_ra3_func_set_attribute[ra3_funcattr_int4]": "ra3_funcattr_int4"}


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


def build(mid):
    rel, pairs = PATCHES[mid]
    src_root = os.path.join(MUT, "src")
    if not os.path.isdir(src_root):
        shutil.copytree(SRC_E, src_root, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    target = os.path.join(src_root, rel)
    pristine = os.path.join(SRC_E, rel)
    assert sha(target) == sha(pristine), "mutant source tree not at Build E before patching"
    with open(target, "w") as f:
        f.write(apply(open(pristine).read(), pairs))
    patched = sha(target)
    os.makedirs(os.path.join(MUT, mid), exist_ok=True)
    p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8a_build.py"), mid,
                        os.path.join(src_root, "tensor_cuda"), "--build-dir", os.path.join(MUT, "build"),
                        "--receipts", "artifacts/eng8a/mutants/build"], capture_output=True, text=True, timeout=3500)
    shutil.copyfile(pristine, target)
    restored = sha(target) == sha(pristine)
    log = os.path.join(ROOT, "artifacts/eng8a/mutants/build", f"build_receipts_build_{mid}.log")
    out = {"patched_file": rel, "patched_sha256": patched, "build_exit": p.returncode, "build_stdout": p.stdout[-600:],
           "source_restored_to_E": restored, "build_log": os.path.relpath(log, ROOT), "time": now()}
    if p.returncode == 0:
        b = json.load(open(os.path.join(ROOT, "artifacts/eng8a/mutants/build", f"BUILD_{mid}.json")))
        pkg = os.path.join(MUT, mid, "pkg")
        shutil.copytree(os.path.join(ROOT, "tensor_cuda/build-eng8a/E/pkg/tensor_cuda"), os.path.join(pkg, "tensor_cuda"),
                        ignore=shutil.ignore_patterns("*.so", "__pycache__"))
        shutil.copyfile(b["module_copy"], os.path.join(pkg, "tensor_cuda", SO))
        out.update(module_sha256=b["module_sha256"], pkg=pkg)
    if mid == "mA10":
        text = open(log, errors="replace").read()
        out.update(static_assert_text=("ENG7REV2-F04" in text and "static assertion failed" in text),
                   marker=("ENG8_MUTANT_LINE mA10" in text),
                   excerpt=[l for l in text.splitlines() if "static assert" in l or "ENG8_MUTANT_LINE" in l][:6])
        out["verdict"] = "KILLED" if p.returncode != 0 and out["static_assert_text"] and out["marker"] else "SURVIVED"
        out["killing_row"] = "GA7 compile-fail row (mA10 build of gemm_apa.cu)"
    assert restored
    record(mid, build=out)
    print(mid, "build exit", p.returncode, "restored", restored, out.get("verdict", ""))


def pkg(mid):
    rel, pairs = PATCHES[mid]
    dst = os.path.join(MUT, mid, "pkg")
    shutil.copytree(os.path.join(ROOT, "tensor_cuda/build-eng8a/E/pkg/tensor_cuda"), os.path.join(dst, "tensor_cuda"),
                    ignore=shutil.ignore_patterns("__pycache__"))
    target = os.path.join(dst, "tensor_cuda", os.path.basename(rel))
    with open(target, "w") as f:
        f.write(apply(open(os.path.join(ROOT, "tensor_cuda/build-eng8a/E/pkg/tensor_cuda", os.path.basename(rel))).read(),
                      pairs))
    e = json.load(open(os.path.join(ROOT, "artifacts/eng8a/build/BUILD_E.json")))
    assert sha(os.path.join(dst, "tensor_cuda", SO)) == e["module_sha256"]
    record(mid, pkg={"pkg": dst, "patched_file": rel, "patched_sha256": sha(target), "module_sha256": e["module_sha256"],
                     "time": now()})
    print(mid, "pkg", dst)


def cpu(mid):
    pkgdir = os.path.join(MUT, mid, "pkg")
    rows_dir = os.path.join(MUT, mid, "rows")
    env = dict(os.environ, PYTHONPATH=pkgdir, ENG8A_ROW_RECORD_DIR=rows_dir, TMPDIR="/tmp/eng8a_tmp",
               CUDA_VISIBLE_DEVICES="99")
    p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "-rA",
                        f"--basetemp=/tmp/eng8a_pt/mut_{mid}", "--rootdir=" + ROOT] +
                       [os.path.join(ROOT, r) for r in CPU_ROWS[mid]], cwd=ROOT, env=env, capture_output=True,
                       text=True, timeout=1500)
    rows = []
    for tid in CPU_ROWS[mid]:
        name = tid.split("::", 1)[1]
        failed = f"FAILED {tid}" in p.stdout or f"FAILED {os.path.join(ROOT, tid)}" in p.stdout or \
            any(l.startswith("FAILED") and name in l for l in p.stdout.splitlines())
        rec_path = os.path.join(rows_dir, ROW_OF[name] + ".json")
        rec = json.load(open(rec_path)) if os.path.exists(rec_path) else {}
        marker = f"ENG8_MUTANT_LINE {mid}" in rec.get("markers", [])
        rows.append({"test_id": tid, "failed": failed, "marker_in_row_stderr": marker,
                     "call": rec.get("call"), "current_device_after": rec.get("current_device_after")})
    killed = [r for r in rows if r["failed"] and r["marker_in_row_stderr"]]
    verdict = "KILLED" if killed else "SURVIVED"
    record(mid, cpu={"rows": rows, "pytest_exit": p.returncode, "pytest_tail": p.stdout[-1500:], "verdict": verdict,
                     "killing_rows": [r["test_id"] for r in killed], "time": now()})
    print(mid, verdict, [(r["test_id"].split("::")[1], r["failed"], r["marker_in_row_stderr"]) for r in rows])


if __name__ == "__main__":
    {"build": build, "pkg": pkg, "cpu": cpu}[sys.argv[1]](sys.argv[2])
