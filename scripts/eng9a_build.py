"""ENG9-A build helper: scripts/eng8hf3_build.py with literals changed (TMPDIR /tmp/eng9a_tmp, receipts artifacts/eng9a/build, STOPPED artifacts/eng9a/STOPPED.txt, default build dir tensor_cuda/build-eng9a/<arm>, /mnt/ForgeRealm floor 40 GB, -j10). ENG8H-F3 text: scripts/eng8hf2_build.py with three literals changed (TMPDIR, receipts dir, STOPPED path); ENG8H-F2 text: scripts/eng8hf1_build.py with three literals changed (ENG8H-F1 text: scripts/eng8h_build.py with three literals changed) (TMPDIR, receipts dir, STOPPED path); ENG8-H text: copied from artifacts/eng8_s0/scripts/eng5_build.py (ENG5's scripts/eng5_build.py) with the
literals listed in artifacts/eng8h/COPIED_SCRIPTS.json changed: configure + build one arm of the engine out of tree,
each step in its own systemd scope (MemoryMax=12G, OOMPolicy=continue, CPUWeight=50, nice 19), then copy the module
beside the build and write a build receipt with the module sha256 and a sha256 map of the engine sources.

Usage (any cwd):
  python3 -B -P scripts/eng8h_build.py <arm> <source tree holding CMakeLists.txt> [--reconfigure]
      [--build-dir <dir>] [--receipts <dir>]
- Default build directory: tensor_cuda/build-eng8h/<arm>; mutants pass --build-dir /tmp/eng8h_mut/<id>/build.
- Floors (order L67/L164), checked before every step: MemAvailable >= 12 GB, /mnt/ForgeRealm free >= 25 GB,
  / free >= 20 GB. On a miss: wait 20 min in 60 s steps; still missing -> write artifacts/eng8h/STOPPED.txt and stop.
- Receipts: <receipts>/build_receipts.json (one row per step) and <receipts>/BUILD_<arm>.json.

Prior art: CMake out-of-tree builds; content-hash manifests (reproducible-builds practice); ENG3/ENG5 build helpers
(this repo), whose receipt fields this copies. No other prior art known to me.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYB = "/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src"
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
SCOPE = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G", "-p", "OOMPolicy=continue",
         "-p", "CPUWeight=50", "--setenv=TMPDIR=/tmp/eng9a_tmp", "--setenv=CUDACXX=/usr/local/cuda-12.6/bin/nvcc",
         "nice", "-n", "19"]


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


RDIR = os.path.join(ROOT, arg("--receipts", "artifacts/eng9a/build"))
RECEIPTS = os.path.join(RDIR, "build_receipts.json")
SRC_ROOTS = ("src", "include", "tensor_cuda")
FLOORS = {"/mnt/ForgeRealm": 40 * 10 ** 9, "/": 20 * 10 ** 9}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def floors_ok():
    with open("/proc/meminfo") as f:
        avail = next(int(l.split()[1]) for l in f if l.startswith("MemAvailable"))
    free = {p: shutil.disk_usage(p).free for p in FLOORS}
    miss = [f"MemAvailable {avail} kB < 12 GB"] if avail < 12 * 1024 * 1024 else []
    miss += [f"{p} free {free[p]} B < {FLOORS[p]} B" for p in FLOORS if free[p] < FLOORS[p]]
    return miss, avail, free


def guard(step):
    for _ in range(21):
        miss, avail, free = floors_ok()
        if not miss:
            return avail, free
        time.sleep(60)
    with open(os.path.join(ROOT, "artifacts/eng9a/STOPPED.txt"), "a") as f:
        f.write(f"{now()} STOP before {step}: {'; '.join(miss)}\n")
    raise SystemExit(f"STOP before {step}: {miss}")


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
    return rc


def source_map(tree):
    files = {}
    for root in SRC_ROOTS:
        for d, dirs, names in os.walk(os.path.join(tree, root)):
            dirs[:] = sorted(x for x in dirs if x != "__pycache__")
            for n in sorted(names):
                p = os.path.join(d, n)
                if n.endswith((".so", ".pyc")) or os.path.islink(p):
                    continue
                files["tensor_cuda/" + os.path.relpath(p, tree)] = sha(p)
    combined = hashlib.sha256("".join(f"{k}\t{v}\n" for k, v in sorted(files.items())).encode()).hexdigest()
    return files, combined


def main():
    arm, tree = sys.argv[1], os.path.abspath(sys.argv[2])
    build = os.path.abspath(arg("--build-dir", os.path.join(ROOT, "tensor_cuda/build-eng9a", arm)))
    if "--reconfigure" in sys.argv or not os.path.exists(os.path.join(build, "CMakeCache.txt")):
        rc = run(f"configure_{arm}", SCOPE + ["cmake", "-S", tree, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                                              "-DCMAKE_CUDA_ARCHITECTURES=89",
                                              f"-DFETCHCONTENT_SOURCE_DIR_PYBIND11={PYB}",
                                              "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"], 600)
        if rc:
            raise SystemExit(rc)
    rc = run(f"build_{arm}", SCOPE + ["cmake", "--build", build, "-j10"], 3000)
    if rc:
        raise SystemExit(rc)
    built = os.path.join(tree, "tensor_cuda", SO)
    mod_dir = os.path.join(build, "module")
    os.makedirs(mod_dir, exist_ok=True)
    dst = os.path.join(mod_dir, SO)
    if os.path.exists(dst):
        os.replace(dst, dst + "." + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
    shutil.copy2(built, dst)
    files, combined = source_map(tree)
    rec = {"arm": arm, "time": now(), "source_tree": tree, "build_dir": build, "built_module": built,
           "module_copy": dst, "module_sha256": sha(dst), "module_bytes": os.path.getsize(dst),
           "source_files": len(files), "source_map_sha256": combined, "sources": files}
    out = os.path.join(RDIR, f"BUILD_{arm}.json")
    if os.path.exists(out):
        os.replace(out, out[:-5] + "_" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S") + ".json")
    with open(out, "w") as f:
        json.dump(rec, f, indent=2)
    print("BUILT", arm, rec["module_sha256"], "sources", len(files), combined, flush=True)


if __name__ == "__main__":
    main()
