"""ENG9B-F1 builds: tc_signal SF, MF1, MF2 and MF3, each from a git archive of afc32d6ab plus this round's files.

  python3 -B -P scripts/eng9b_f1_build.py <arm> [<arm> ...]
  python3 -B -P scripts/eng9b_f1_build.py check <arm>      verify the package copy against its build receipt

Prior art: scripts/eng9b_build.py (round 1, copied and edited). No other prior art known to me.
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
BASE = "afc32d6ab"
NVCC = "/usr/local/cuda-12.6/bin/nvcc"
PYBIND = "/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src"
RECEIPTS = os.path.join(ROOT, "artifacts/eng9b_f1/build")
TMP = "/mnt/ForgeRealm/tmp/eng9bf1_tmp"

TS_OVERLAY = ["tc_signal/src/dlpack_operand.cpp", "tc_signal/src/dlpack_operand.h", "tc_signal/src/bindings.cpp",
              "tc_signal/src/lstm_bindings.cpp", "tc_signal/tc_signal/__init__.py",
              "tc_signal/tc_signal/_conv_backward.py", "tc_signal/tests/test_eng9b_f1_exit.py"]

M = "ENG9BF1_MUTANT_LINE"
MUTANTS = {
    "mBF1": [("tc_signal/src/dlpack_operand.cpp", "  if (!exit_release) mark_device_requested();\n",
              "  (void)exit_release;\n  const bool in_window = g_in_exit_runner.load(std::memory_order_relaxed);\n"
              "  if (!in_window) mark_device_requested();\n"),
             ("tc_signal/src/dlpack_operand.cpp", "  if (exit_release && exit_quiet_absent_device(st)) {\n",
              f'  if (in_window && exit_quiet_absent_device(st)) {{\n    std::fprintf(stderr, "{M} mBF1\\n");\n'),
             ("tc_signal/src/dlpack_operand.cpp", "void exit_synchronize_and_release_all() { release_all(true); }\n",
              "void exit_synchronize_and_release_all() { release_all(false); }\n")],
    "mBF2": [("tc_signal/src/bindings.cpp",
              "  const cudaError_t before = cudaPeekAtLastError();\n"
              "  if (before != cudaSuccess && before != cudaErrorNoDevice && before != cudaErrorInsufficientDriver) "
              "return cudaSuccess;\n  int n = 0, v = -1;\n  const cudaError_t e = cudaGetDeviceCount(&n);\n",
              "  int n = 0, v = -1;\n  const cudaError_t e = cudaGetDeviceCount(&n);\n"
              f'  std::fprintf(stderr, "{M} mBF2\\n");\n  const cudaError_t before = cudaPeekAtLastError();\n'
              "  if (before != cudaSuccess && before != cudaErrorNoDevice && before != cudaErrorInsufficientDriver) "
              "return cudaSuccess;\n")],
    "mBF3": [("tc_signal/src/bindings.cpp",
              '  m.def("_conv_backward_config", [](int device) {\n    mark_device_requested();\n',
              f'  m.def("_conv_backward_config", [](int device) {{\n    std::fprintf(stderr, "{M} mBF3\\n");\n')],
}
ARMS = {"SF": ("tc_signal", True, False, None), "MF1": ("tc_signal", True, False, "mBF1"),
        "MF2": ("tc_signal", True, False, "mBF2"), "MF3": ("tc_signal", True, False, "mBF3")}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def low():
    d = {"/mnt/ForgeRealm": 25 * 10 ** 9, "/mnt/ForgeRealm/tmp": 10 * 10 ** 9}
    return {p: shutil.disk_usage(p).free for p, v in d.items() if shutil.disk_usage(p).free < v}


def floors(step):
    for i in range(21):
        with open("/proc/meminfo") as f:
            avail = next(int(l.split()[1]) for l in f if l.startswith("MemAvailable"))
        free = shutil.disk_usage("/mnt/ForgeRealm").free
        rec = {"time": now(), "step": step, "mem_available_kB": avail, "forgerealm_free_B": free, "wait_steps": i}
        if avail >= 12 * 1024 * 1024 and not low():
            return rec
        if i < 20:
            time.sleep(60)
    with open(os.path.join(ROOT, "artifacts/eng9b_f1/STOPPED.txt"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    raise SystemExit(f"STOP before {step}: floors missed after 20 min: {rec}")


def module_name(pkg):
    return "_tensor_cuda.cpython-312-x86_64-linux-gnu.so" if pkg == "tensor_cuda" else \
        "_tc_signal.cpython-312-x86_64-linux-gnu.so"


def prepare_source(arm):
    pkg, overlay, _, mut = ARMS[arm]
    src = f"/mnt/ForgeRealm/tmp/eng9bf1_src_{arm}"
    if os.path.exists(src):
        os.rename(src, src + ".old_" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
    os.makedirs(src)
    data = subprocess.run(["git", "-C", ROOT, "archive", BASE, pkg], capture_output=True, check=True).stdout
    tarfile.open(fileobj=io.BytesIO(data)).extractall(src, filter="data")
    over = []
    if overlay:
        for rel in TS_OVERLAY:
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
    pkg = ARMS[arm][0]
    args = ["cmake", "-S", os.path.join(src, pkg), "-B", bld, "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CUDA_ARCHITECTURES=89", f"-DFETCHCONTENT_SOURCE_DIR_PYBIND11={PYBIND}",
            "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"]
    return args


def build(arm):
    pkg, overlay, _, mut = ARMS[arm]
    fl = floors(f"build {arm}")
    src, over, muts = prepare_source(arm)
    bld = os.path.join(ROOT, pkg, "build-eng9b-f1", arm)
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
           "cmake_configure": conf, "configure_exit": rc1, "build_exit": rc2, "start": t0, "end": t1,
           "floors": fl}
    if rc2 == 0 and os.path.exists(so):
        pkgdir = os.path.join(bld, "pkg", pkg)
        shutil.copytree(os.path.join(src, pkg, pkg), pkgdir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        rec["module_sha256"] = sha(so)
        rec["pkg"] = os.path.relpath(os.path.join(bld, "pkg"), ROOT)
        rec["pkg_module_sha256"] = sha(os.path.join(pkgdir, module_name(pkg)))
        rec["pkg_files"] = {n: sha(os.path.join(pkgdir, n)) for n in sorted(os.listdir(pkgdir))
                            if os.path.isfile(os.path.join(pkgdir, n))}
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
