"""NARROW-F1 build helper (copy of scripts/narrowi1_build.py, literals changed): configure and build one arm out of tree from a copied source tree, write its receipt.

  python3 -B -P scripts/narrowi1_build.py <arm> <source tree holding CMakeLists.txt> <build dir> <receipt dir>

The module lands in <source tree>/tensor_cuda/ (the copy's package directory, never the worktree's) and is copied to
<build dir>/module/. Each step runs in its own systemd scope (MemoryMax=12G, OOMPolicy=continue, CPUWeight=50,
nice 19) and refuses to start with MemAvailable under 12 GB, /mnt/ForgeRealm under 25 GB free or / under 20 GB free
(writes artifacts/narrowf1/STOPPED.txt). Receipt: <receipt dir>/BUILD_<arm>.json with the module sha256 and a sha256
map of the arm's src/, include/ and tensor_cuda/.
Prior art: CMake out-of-tree builds; content-hash manifests; scripts/eng6_build.py and eng5_f2_build.py (this repo),
copied with paths, floors and the output location changed. No other prior art known to me.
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
         "-p", "CPUWeight=50", "--setenv=TMPDIR=/tmp/narrowf1_tmp", "--setenv=CUDACXX=/usr/local/cuda-12.6/bin/nvcc",
         "--setenv=CUDA_VISIBLE_DEVICES=99", "nice", "-n", "19"]
SRC_ROOTS = ("src", "include", "tensor_cuda")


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
    nv, rt = shutil.disk_usage("/mnt/ForgeRealm").free, shutil.disk_usage("/").free
    if nv < 25 * 10 ** 9 or rt < 20 * 10 ** 9:
        with open(os.path.join(ROOT, "artifacts/narrowf1/STOPPED.txt"), "a") as f:
            f.write(f"{now()} before {step}: /mnt/ForgeRealm free {nv} B, / free {rt} B (floors 25 GB / 20 GB)\n")
        raise SystemExit(f"STOP before {step}: disk floor")
    if avail < 12 * 1024 * 1024:
        raise SystemExit(f"STOP before {step}: MemAvailable {avail} kB < 12 GB")
    return avail, nv, rt


def run(rdir, name, argv, bound):
    avail, nv, rt = guard(name)
    log_path = os.path.join(rdir, f"build_{name}.log")
    start = now()
    with open(log_path, "ab") as log:
        log.write(f"\n=== {name} {start}\n$ {' '.join(argv)}\n".encode())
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
    row = {"name": name, "command": argv, "bound_seconds": bound, "start": start, "end": now(), "exit": rc,
           "timeout": to, "log": log_path, "mem_available_kB_at_start": avail, "nvme_free_B_at_start": nv,
           "root_free_B_at_start": rt}
    print(f"{name}: exit {rc} timeout {to}", flush=True)
    if rc != 0:
        raise SystemExit(rc)
    return row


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
    arm, tree, build, rdir = sys.argv[1], *(os.path.abspath(a) for a in sys.argv[2:5])
    if os.path.realpath(tree) == os.path.realpath(os.path.join(ROOT, "tensor_cuda")):
        raise SystemExit("REFUSED: never build into the worktree's package directory; pass a copied tree")
    os.makedirs(rdir, exist_ok=True)
    steps = [run(rdir, f"configure_{arm}", SCOPE + ["cmake", "-S", tree, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                                                      "-DCMAKE_CUDA_ARCHITECTURES=89",
                                                      f"-DFETCHCONTENT_SOURCE_DIR_PYBIND11={PYB}",
                                                      "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"], 600)]
    steps.append(run(rdir, f"build_{arm}", SCOPE + ["cmake", "--build", build, "-j6"], 3500))
    built = os.path.join(tree, "tensor_cuda", SO)
    mod_dir = os.path.join(build, "module")
    os.makedirs(mod_dir, exist_ok=True)
    dst = os.path.join(mod_dir, SO)
    shutil.copy2(built, dst)
    files, combined = source_map(tree)
    rec = {"arm": arm, "time": now(), "source_tree": tree, "package_parent": tree, "built_module": built,
           "module_copy": dst, "module_sha256": sha(dst), "built_module_sha256": sha(built),
           "module_bytes": os.path.getsize(dst), "source_files": len(files), "source_map_sha256": combined,
           "sources": files, "steps": steps}
    out = os.path.join(rdir, f"BUILD_{arm}.json")
    if os.path.exists(out):
        os.replace(out, out[:-5] + "_" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S") + ".json")
    with open(out, "w") as f:
        json.dump(rec, f, indent=2)
    print("BUILT", arm, rec["module_sha256"], "sources", len(files), combined, flush=True)


if __name__ == "__main__":
    main()
