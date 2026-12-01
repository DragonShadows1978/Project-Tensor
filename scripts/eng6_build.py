"""ENG6 build helper: configure and build one arm out of tree under tensor_cuda/build-eng6/<arm>, write its receipt.

  python3 -B -P scripts/eng6_build.py <arm> <source tree holding CMakeLists.txt> [--reconfigure] [--ubsan]

--ubsan (ENG6-F1 m13): host code built with -fsanitize=signed-integer-overflow -fno-sanitize-recover (GCC UBSan).

Copied from ENG5's scripts/eng5_build.py (tensor_fork_apa_wt_eng5), paths changed to eng6. Each step runs in its own
systemd scope (MemoryMax=12G, OOMPolicy=continue, CPUWeight=50, nice 19) and refuses to start with MemAvailable under
12 GB or /mnt/ForgeRealm free under 40 GB. Receipts: artifacts/eng6/build/build_receipts.json and BUILD_<arm>.json
(module sha256 and a sha256 map of src/, include/, tensor_cuda/).

Prior art: CMake out-of-tree builds; content-hash manifests; ENG3/ENG5 build helpers in this repo (copied).
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYB = "/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src"
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
SCOPE = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G", "-p", "OOMPolicy=continue",
         "-p", "CPUWeight=50", "--setenv=TMPDIR=/tmp/eng6_tmp", "--setenv=CUDACXX=/usr/local/cuda-12.6/bin/nvcc",
         "--setenv=CUDA_VISIBLE_DEVICES=", "nice", "-n", "19"]
RDIR = os.path.join(ROOT, "artifacts/eng6/build")
RECEIPTS = os.path.join(RDIR, "build_receipts.json")
SRC_ROOTS = ("src", "include", "tensor_cuda")
UB = "-fsanitize=signed-integer-overflow -fno-sanitize-recover=signed-integer-overflow"
UBSAN = ["-DCMAKE_CUDA_FLAGS=" + " ".join("-Xcompiler=" + f for f in UB.split()), "-DCMAKE_CXX_FLAGS=" + UB,
         "-DCMAKE_SHARED_LINKER_FLAGS=-fsanitize=signed-integer-overflow",
         "-DCMAKE_MODULE_LINKER_FLAGS=-fsanitize=signed-integer-overflow"]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def guard(step):
    with open("/proc/meminfo") as f:
        avail = next(int(l.split()[1]) for l in f if l.startswith("MemAvailable"))
    free = shutil.disk_usage("/mnt/ForgeRealm").free
    if avail < 12 * 1024 * 1024:
        raise SystemExit(f"STOP before {step}: MemAvailable {avail} kB < 12 GB")
    if free < 40 * 10 ** 9:
        raise SystemExit(f"STOP before {step}: /mnt/ForgeRealm free {free} B < 40 GB")
    return avail, free


def run(name, argv, bound):
    avail, free = guard(name)
    os.makedirs(RDIR, exist_ok=True)
    log_path = os.path.join(RDIR, f"build_receipts_{name}.log")
    start = now()
    with open(log_path, "ab") as log:
        log.write(f"\n=== {name} {start}\n".encode())
        log.flush()
        p = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        try:
            rc, to = p.wait(timeout=bound), False
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            rc, to = 124, True
    rows = json.load(open(RECEIPTS)) if os.path.exists(RECEIPTS) else []
    rows.append({"name": name, "command": argv, "bound_seconds": bound, "start": start, "end": now(), "exit": rc,
                 "timeout": to, "log": os.path.relpath(log_path, ROOT), "mem_available_kB_at_start": avail,
                 "disk_free_B_at_start": free, "cwd": ROOT,
                 "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "TMPDIR")}})
    with open(RECEIPTS, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"{name}: exit {rc} timeout {to}", flush=True)
    if rc != 0:
        raise SystemExit(rc)


def source_map(tree):
    files = {}
    for root in SRC_ROOTS:
        for d, dirs, names in os.walk(os.path.join(tree, root)):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__")
            for n in sorted(names):
                p = os.path.join(d, n)
                if n.endswith((".so", ".pyc")) or os.path.islink(p) or ".so." in n:
                    continue
                files["tensor_cuda/" + os.path.relpath(p, tree)] = sha(p)
    combined = hashlib.sha256("".join(f"{k}\t{v}\n" for k, v in sorted(files.items())).encode()).hexdigest()
    return files, combined


def main():
    arm, tree = sys.argv[1], os.path.abspath(sys.argv[2])
    build = os.path.join(ROOT, "tensor_cuda/build-eng6", arm)
    extra = UBSAN if "--ubsan" in sys.argv else []
    if "--reconfigure" in sys.argv or not os.path.exists(os.path.join(build, "CMakeCache.txt")):
        run(f"configure_{arm}", SCOPE + ["cmake", "-S", tree, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                                         "-DCMAKE_CUDA_ARCHITECTURES=89",
                                         f"-DFETCHCONTENT_SOURCE_DIR_PYBIND11={PYB}",
                                         "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"] + extra, 600)
    run(f"build_{arm}", SCOPE + ["cmake", "--build", build, "-j6"], 3000)
    built = os.path.join(tree, "tensor_cuda", SO)
    mod_dir = os.path.join(build, "module")
    os.makedirs(mod_dir, exist_ok=True)
    dst = os.path.join(mod_dir, SO)
    if os.path.exists(dst):
        os.replace(dst, dst + "." + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
    shutil.copy2(built, dst)
    files, combined = source_map(tree)
    rec = {"arm": arm, "time": now(), "source_tree": tree, "built_module": built, "module_copy": dst,
           "cmake_extra": extra,
           "module_sha256": sha(dst), "module_bytes": os.path.getsize(dst), "source_files": len(files),
           "source_map_sha256": combined, "sources": files}
    out = os.path.join(RDIR, f"BUILD_{arm}.json")
    if os.path.exists(out):
        os.replace(out, out[:-5] + "_" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S") + ".json")
    with open(out, "w") as f:
        json.dump(rec, f, indent=2)
    print("BUILT", arm, rec["module_sha256"], "sources", len(files), combined, flush=True)


if __name__ == "__main__":
    main()
