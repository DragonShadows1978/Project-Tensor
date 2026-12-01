"""Configure and build a registered ENG7 export on CPU."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RECEIPTS = ROOT / "artifacts/eng7/r3"
TMP = Path("/tmp/eng7_scratch/r3")
PYB = TMP / "pybind11"
DEPENDENCY = "/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src"
GIT = ["git", "--no-optional-locks"]


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def guard():
    while True:
        mem = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                   if line.startswith("MemAvailable:"))
        disk = {str(p): shutil.disk_usage(p).free for p in (ROOT, TMP)}
        if disk[str(TMP)] < 20 * 10**9 or mem < 12 * 2**30:
            raise SystemExit(f"resource floor: {mem=} {disk=}")
        if disk[str(ROOT)] >= 20 * 10**9:
            break
        print("NVMe floor, waiting", disk, flush=True)
        time.sleep(60)
    if os.environ["CUDA_VISIBLE_DEVICES"] != "" or not Path(os.environ["TMPDIR"]).is_relative_to(TMP.parent):
        raise SystemExit("wrong build environment")
    return {"MemAvailable": mem, "free_bytes": disk}


def archive(repo, rev, dest, *paths):
    dest.mkdir(parents=True)
    with subprocess.Popen([*GIT, "-C", repo, "archive", rev, *paths], stdout=subprocess.PIPE) as proc:
        subprocess.run(["tar", "-x", "-C", dest], stdin=proc.stdout, check=True)
        if proc.wait():
            raise RuntimeError(f"git archive failed: {rev}")


# ENG6 build receipts (2026), CMake (2000), Git archive (2006). ENG7 pins independent exports.
def main(arm, lead_commit=None):
    if arm not in {"B", "P", "M01", "M02", "M03", "M04", "M05", "L160"}:
        raise ValueError("unknown build")
    if (arm == "L160") != bool(lead_commit):
        raise ValueError("L160 requires the lead commit as its second argument")
    TMP.mkdir(parents=True, exist_ok=True)
    resources = guard()
    if not PYB.exists():
        archive(DEPENDENCY, "v2.12.0", PYB)
    ref = lead_commit or ("be1ef7b55" if arm == "B" else "cd9b1b66c")
    rev = subprocess.check_output(GIT + ["rev-parse", ref], cwd=ROOT, text=True).strip()
    committed = arm == "L160"
    if committed:
        arm += "_" + rev[:12]
    tree = TMP / arm
    if tree.exists():
        raise FileExistsError(tree)
    archive(ROOT, rev, tree, *([] if committed or arm in {"B", "P"} else ["tensor_cuda", "scripts/eng6_suite.py", "artifacts/apa_sp2", "artifacts/apa_p1d"]))
    patch = RECEIPTS / (("P" if committed else arm) + ".patch")
    if committed:
        registered = json.loads((RECEIPTS / "BUILD_P.json").read_text())
        for name, digest in registered["sources"].items():
            if sha(tree / name) != digest:
                raise ValueError("lead archive source drift: " + name)
        test = tree / "tensor_cuda/tests/test_eng7_px_visibility.py"
        if sha(test) != registered["g1_test_sha256"]:
            raise ValueError("lead archive G1 test drift")
    elif arm != "B":
        subprocess.run(["patch", "--batch", "--forward", "-p1", "-i", patch], cwd=tree, check=True)
    build = ROOT / "tensor_cuda/build-eng7/r3" / arm
    src = tree / "tensor_cuda"
    args = ["cmake", "-S", str(src), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CUDA_ARCHITECTURES=89", "-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc",
            "-DFETCHCONTENT_FULLY_DISCONNECTED=ON", f"-DFETCHCONTENT_SOURCE_DIR_PYBIND11={PYB}"]
    commands = [args, ["cmake", "--build", str(build), "-j4"]]
    sources = {str(p.relative_to(tree)): sha(p) for folder in ["src", "include", "tensor_cuda"]
               for p in sorted((src / folder).rglob("*")) if p.is_file() and p.suffix not in {".so", ".pyc"}}
    sources["tensor_cuda/CMakeLists.txt"] = sha(src / "CMakeLists.txt")
    with (RECEIPTS / f"build_{arm}.log").open("x") as log:
        for cmd in commands:
            resources = guard()
            with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True) as proc:
                while True:
                    try:
                        status = proc.wait(timeout=10)
                        break
                    except subprocess.TimeoutExpired:
                        if shutil.disk_usage(TMP).free < 20 * 10**9:
                            os.killpg(proc.pid, signal.SIGTERM)
                            raise SystemExit("registered /tmp floor reached during build")
                        if shutil.disk_usage(ROOT).free < 20 * 10**9:
                            os.killpg(proc.pid, signal.SIGSTOP)
                            while shutil.disk_usage(ROOT).free < 20 * 10**9:
                                if shutil.disk_usage(TMP).free < 20 * 10**9:
                                    os.killpg(proc.pid, signal.SIGCONT)
                                    os.killpg(proc.pid, signal.SIGTERM)
                                    raise SystemExit("registered /tmp floor while waiting")
                                time.sleep(10)
                            os.killpg(proc.pid, signal.SIGCONT)
                if status:
                    raise subprocess.CalledProcessError(status, cmd)
    module, = (src / "tensor_cuda").glob("_tensor_cuda.*.so")
    record = dict(arm=arm, revision=rev, patch_sha256=sha(patch) if arm != "B" else hashlib.sha256(b"").hexdigest(),
                  module=str(module), module_sha256=sha(module), export=str(tree), sources=sources,
                  commands=commands, resources=resources, dependency="pybind11 v2.12.0 3e9dfa2866941655c56877882565e7577de6fc7b")
    if arm != "B":
        record["g1_test_sha256"] = sha(tree / "tensor_cuda/tests/test_eng7_px_visibility.py")
    (RECEIPTS / f"BUILD_{arm}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(arm, record["module_sha256"], len(sources))


if __name__ == "__main__":
    main(*sys.argv[1:])
