"""NARROW-F1 copy of NARROW-S0/NARROW-I1 wconv (TMPDIR literal changed): host translation (nvcc -cuda) of every <tree>/src/*.cu and g++ -Wconversion on it and on every .cpp.

  python3 -B -P artifacts/narrow_s0/narrows0_wconv.py <tensor_cuda tree> <ii dir> <log dir>

Recipe: eng6:scripts/eng6_ubsanops.py gen (ENG6-F3), the -Wconversion half only; no UBSan dump.
Prior art: GCC -Wconversion; nvcc -cuda host translation (NVIDIA). No prior art known to me for the wrapper.
"""
import json
import os
import shutil
import subprocess
import sys

NVCC = "/usr/local/cuda-12.6/bin/nvcc"
DEFS = ["-DAPA_EB2B_MUTANT=0", "-DAPA_FXTC1_VARIANT_DEFAULT=2", "-DTC_APA_EB2B=1", "-DTC_APA_EB3=1", "-DTC_APA_EB4=1",
        "-DTC_APA_PACKED=1", "-D_tensor_cuda_EXPORTS"]
INCS = ["-Iinclude", "-isystem", "/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src/include",
        "-isystem", "/usr/include/python3.12", "-isystem", "/usr/local/cuda-12.6/targets/x86_64-linux/include"]
SCOPE = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=12G", "-p", "OOMPolicy=continue", "-p",
         "CPUWeight=50", "--setenv=TMPDIR=/tmp/narrowf1_tmp", "nice", "-n", "19", "timeout", "1700"]


def guard():
    with open("/proc/meminfo") as f:
        avail = next(int(l.split()[1]) for l in f if l.startswith("MemAvailable"))
    if avail < 12 * 1024 * 1024:
        raise SystemExit(f"STOP: MemAvailable {avail} kB < 12 GB")
    if shutil.disk_usage("/mnt/ForgeRealm").free < 25 * 10 ** 9:
        raise SystemExit("STOP: /mnt/ForgeRealm free < 25 GB")


def run(argv, cwd, out):
    guard()
    with open(out, "ab") as f:
        f.write(("\n$ " + " ".join(argv) + "\n").encode())
        f.flush()
        return subprocess.run(SCOPE + argv, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, timeout=1800).returncode


def main():
    tree, iid, logd = (os.path.abspath(a) for a in sys.argv[1:4])
    src = os.path.join(tree, "src")
    rcs = {}
    for name in sorted(os.listdir(src)):
        if not name.endswith((".cu", ".cpp")):
            continue
        stem = name.rsplit(".", 1)[0]
        if name.endswith(".cu"):
            ii = os.path.join(iid, name + ".cpp.ii")
            rc = run([NVCC, "-cuda", "-std=c++17", "-O3"] + DEFS + INCS[:-2] +
                     ["--generate-code=arch=compute_89,code=[compute_89,sm_89]", "src/" + name, "-o", ii], tree,
                     os.path.join(logd, "host_translation.log"))
            inp, cwd, lang = ii, iid, []
        else:
            rc, inp, cwd, lang = 0, "src/" + name, tree, DEFS + INCS
        wlog = os.path.join(logd, stem + (".wconv.txt" if name.endswith(".cu") else ".cppw.txt"))
        guard()
        with open(wlog, "wb") as f:
            w = subprocess.run(SCOPE + ["g++", "-std=gnu++17", "-fsyntax-only", "-Wconversion", "-Wno-sign-conversion",
                                        "-Wno-float-conversion"] + lang + [inp], cwd=cwd, stdout=f,
                               stderr=subprocess.STDOUT, timeout=1800)
        rcs[name] = {"host_translation": rc, "wconversion": w.returncode,
                     "ii_bytes": os.path.getsize(inp) if name.endswith(".cu") and os.path.exists(inp) else None}
        print(name, rcs[name], flush=True)
    json.dump(rcs, open(os.path.join(logd, "gen_exits.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
