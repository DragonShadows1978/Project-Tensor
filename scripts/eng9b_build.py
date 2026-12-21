"""ENG9-B builds: tensor_cuda B/E/BU/EU/MN1/MN2/MN3/MT1 and tc_signal SB/SE/MS1/MS2, each from a git archive.

  python3 -B -P scripts/eng9b_build.py <arm> [<arm> ...]
  python3 -B -P scripts/eng9b_build.py check <arm>      verify the package copy against BUILD_<arm>.json

Prior art: S0-B's eng9s0b_build.sh and ENG8-H/M1 build drivers (this repo). No other prior art known to me.
"""
import datetime
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "b64eeb39d"
NVCC = "/usr/local/cuda-12.6/bin/nvcc"
PYBIND = "/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src"
RECEIPTS = os.path.join(ROOT, "artifacts/eng9b/build")
TMP = "/tmp/eng9b_tmp"
UBSAN = "-fsanitize=signed-integer-overflow"

TC_OVERLAY = ["tensor_cuda/src/gemm_apa.cu", "tensor_cuda/tensor_cuda/nn.py", "tensor_cuda/tests/test_int4_linear.py",
              "tensor_cuda/tests/int4_reference.py", "tensor_cuda/tests/test_eng9b_row0.py",
              "tensor_cuda/tests/test_eng9b_verdict_import.py"]
TS_OVERLAY = ["tc_signal/src/dlpack_operand.cpp", "tc_signal/src/dlpack_operand.h", "tc_signal/src/bindings.cpp",
              "tc_signal/tc_signal/__init__.py", "tc_signal/tests/test_eng9b_exit.py"]

M = "ENG9B_MUTANT_LINE"
MUTANTS = {
    "mN1": [("tensor_cuda/src/gemm_apa.cu", "row0 > full_lq - L)\n",
             f'(std::fprintf(stderr, "{M} mN1\\n"), row0 + L > full_lq))\n')],
    "mN2": [("tensor_cuda/src/gemm_apa.cu", "row0 > full_lq - L)\n",
             f'(std::fprintf(stderr, "{M} mN2\\n"), row0 >= full_lq - L))\n')],
    "mN3": [("tensor_cuda/src/gemm_apa.cu", "    const int64_t chunk_row0 = is_causal ? row0 + q0 : 0;\n",
             f'    std::fprintf(stderr, "{M} mN3\\n");\n    const int64_t chunk_row0 = row0 + q0;\n')],
    "mT1": [("tensor_cuda/src/kernels.cu", "  float w = (float)q * scale + zero;\n",
             "  float w = __half2float(__float2half((float)q * scale)) + zero;\n"),
            ("tensor_cuda/src/kernels.cu", "      int4_dequant_t_kernel<T><<<nblk(n), kT>>>(\n",
             f'      std::fprintf(stderr, "{M} mT1\\n");\n      int4_dequant_t_kernel<T><<<nblk(n), kT>>>(\n')],
    "mS1": [("tc_signal/src/dlpack_operand.cpp",
             "  if (st.prior_unreported != 0 && st.prior_error != code) return false;\n"
             "  if (d.query_failed && d.query_error != code) return false;\n"
             "  for (int i = 0; i < d.n; ++i)\n    if (d.rec[i].err != code) return false;\n  return true;\n",
             f'  std::fprintf(stderr, "{M} mS1\\n");\n  return true;\n')],
    "mS2": [("tc_signal/src/dlpack_operand.cpp",
             "  if (!g_in_exit_runner.load(std::memory_order_relaxed) || code == cudaSuccess ||\n"
             "      g_device_requested.load(std::memory_order_relaxed) || !st.q.empty())\n",
             "  if (code == cudaSuccess || !st.q.empty())\n"),
            ("tc_signal/src/bindings.cpp",
             "        const CallArgs c(\"synchronize\", a, k, {});\n        (void)c;\n        synchronize_and_release_all();\n",
             "        const CallArgs c(\"synchronize\", a, k, {});\n        (void)c;\n"
             f'        std::fprintf(stderr, "{M} mS2\\n");\n'
             "        exit_note_absent_device(absent_device_code());\n        synchronize_and_release_all();\n")],
}
ARMS = {
    "B": ("tensor_cuda", False, False, None), "E": ("tensor_cuda", True, False, None),
    "BU": ("tensor_cuda", False, True, None), "EU": ("tensor_cuda", True, True, None),
    "MN1": ("tensor_cuda", True, False, "mN1"), "MN2": ("tensor_cuda", True, False, "mN2"),
    "MN3": ("tensor_cuda", True, True, "mN3"), "MT1": ("tensor_cuda", True, False, "mT1"),
    "SB": ("tc_signal", False, False, None), "SE": ("tc_signal", True, False, None),
    "MS1": ("tc_signal", True, False, "mS1"), "MS2": ("tc_signal", True, False, "mS2"),
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def floors(step):
    for i in range(21):
        with open("/proc/meminfo") as f:
            avail = next(int(l.split()[1]) for l in f if l.startswith("MemAvailable"))
        free = shutil.disk_usage("/mnt/ForgeRealm").free
        rec = {"time": now(), "step": step, "mem_available_kB": avail, "forgerealm_free_B": free, "wait_steps": i}
        if avail >= 12 * 1024 * 1024 and free >= 40 * 10 ** 9:
            return rec
        if i < 20:
            time.sleep(60)
    with open(os.path.join(ROOT, "artifacts/eng9b/STOPPED.txt"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    raise SystemExit(f"STOP before {step}: floors missed after 20 min: {rec}")


def module_name(pkg):
    return "_tensor_cuda.cpython-312-x86_64-linux-gnu.so" if pkg == "tensor_cuda" else \
        "_tc_signal.cpython-312-x86_64-linux-gnu.so"


def prepare_source(arm):
    pkg, overlay, _, mut = ARMS[arm]
    src = f"/tmp/eng9b_src_{arm}"
    if os.path.exists(src):
        os.rename(src, src + ".old_" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
    os.makedirs(src)
    data = subprocess.run(["git", "-C", ROOT, "archive", BASE, pkg], capture_output=True, check=True).stdout
    tarfile.open(fileobj=io.BytesIO(data)).extractall(src, filter="data")
    over = []
    if overlay:
        for rel in (TC_OVERLAY if pkg == "tensor_cuda" else TS_OVERLAY):
            dst = os.path.join(src, rel)
            before = sha(dst) if os.path.exists(dst) else None
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(os.path.join(ROOT, rel), dst)
            over.append({"path": rel, "sha256_base": before, "sha256_overlay": sha(dst)})
    muts = []
    if mut:
        for rel, a, b in MUTANTS[mut]:
            p = os.path.join(src, rel)
            s = open(p).read()
            if s.count(a) != 1:
                raise SystemExit(f"mutant {mut}: anchor not unique in {rel}: {a!r}")
            pre = sha(p)
            open(p, "w").write(s.replace(a, b))
            muts.append({"path": rel, "before": a, "after": b, "sha256_before": pre, "sha256_after": sha(p)})
    return src, over, muts


def cmake_args(arm, src, bld):
    pkg, _, ub, _ = ARMS[arm]
    args = ["cmake", "-S", os.path.join(src, pkg), "-B", bld, "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CUDA_ARCHITECTURES=89", f"-DFETCHCONTENT_SOURCE_DIR_PYBIND11={PYBIND}",
            "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"]
    if ub:
        args += [f"-DCMAKE_CUDA_FLAGS=-Xcompiler={UBSAN}", f"-DCMAKE_CXX_FLAGS={UBSAN}",
                 f"-DCMAKE_MODULE_LINKER_FLAGS={UBSAN}", f"-DCMAKE_SHARED_LINKER_FLAGS={UBSAN}"]
    return args


def build(arm):
    pkg, overlay, ub, mut = ARMS[arm]
    fl = floors(f"build {arm}")
    src, over, muts = prepare_source(arm)
    bld = os.path.join(ROOT, pkg, "build-eng9b", arm)
    if os.path.exists(bld):
        os.rename(bld, bld + ".old_" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
    os.makedirs(bld)
    os.makedirs(TMP, exist_ok=True)
    scope = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G", "-p", "OOMPolicy=continue",
             "-p", "CPUWeight=50", f"--setenv=TMPDIR={TMP}", "--setenv=CUDA_VISIBLE_DEVICES=99",
             f"--setenv=CUDACXX={NVCC}", "nice", "-n", "19"]
    logs = os.path.join(RECEIPTS, "logs")
    os.makedirs(logs, exist_ok=True)
    t0 = now()
    conf = cmake_args(arm, src, bld)
    with open(os.path.join(logs, f"{arm}_configure.log"), "w") as f:
        rc1 = subprocess.run(["timeout", "600"] + scope + conf, stdout=f, stderr=subprocess.STDOUT).returncode
    rc2 = None
    if rc1 == 0:
        with open(os.path.join(logs, f"{arm}_build.log"), "w") as f:
            rc2 = subprocess.run(["timeout", "3000"] + scope + ["cmake", "--build", bld, "-j", "8"], stdout=f,
                                 stderr=subprocess.STDOUT).returncode
    t1 = now()
    so = os.path.join(src, pkg, pkg, module_name(pkg))
    rec = {"arm": arm, "package": pkg, "base": BASE, "base_commit": subprocess.run(
        ["git", "-C", ROOT, "rev-parse", BASE], capture_output=True, text=True).stdout.strip(),
           "source": src, "build_dir": os.path.relpath(bld, ROOT), "overlay": over, "mutant": mut, "mutation": muts,
           "ubsan": ub, "cmake_configure": conf, "configure_exit": rc1, "build_exit": rc2, "start": t0, "end": t1,
           "floors": fl}
    if rc2 == 0 and os.path.exists(so):
        pkgdir = os.path.join(bld, "pkg", pkg)
        shutil.copytree(os.path.join(src, pkg, pkg), pkgdir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        rec["module_sha256"] = sha(so)
        rec["pkg"] = os.path.relpath(os.path.join(bld, "pkg"), ROOT)
        rec["pkg_module_sha256"] = sha(os.path.join(pkgdir, module_name(pkg)))
        rec["pkg_files"] = {n: sha(os.path.join(pkgdir, n)) for n in sorted(os.listdir(pkgdir))
                            if os.path.isfile(os.path.join(pkgdir, n))}
        if ub:
            rec["ldd_ubsan"] = [l.strip() for l in subprocess.run(["ldd", so], capture_output=True, text=True)
                                .stdout.splitlines() if "ubsan" in l]
    os.makedirs(RECEIPTS, exist_ok=True)
    with open(os.path.join(RECEIPTS, f"BUILD_{arm}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(arm, "configure", rc1, "build", rc2, "module", rec.get("module_sha256"), t0, t1, flush=True)
    return 0 if rc2 == 0 else 1


def check(arm):
    rec = json.load(open(os.path.join(RECEIPTS, f"BUILD_{arm}.json")))
    p = os.path.join(ROOT, rec["pkg"], rec["package"], module_name(rec["package"]))
    got = sha(p)
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): {p} {got} != BUILD_{arm}.json {rec['module_sha256']}")
    return os.path.join(ROOT, rec["pkg"]), got


if __name__ == "__main__":
    if sys.argv[1] == "check":
        print(check(sys.argv[2]))
        sys.exit(0)
    sys.exit(max(build(a) for a in sys.argv[1:]))
