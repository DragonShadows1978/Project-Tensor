"""Build the registered A4 exports and seal their source and binary hashes."""
import difflib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ART = Path(__file__).resolve().parent
ROOT = ART.parents[3]
SCRATCH = Path("/tmp/eng7_scratch/a4")
OLD = ART.parents[1] / "r3"
REV = "ba73f656b"
GEMM = "tensor_cuda/src/gemm_apa.cu"
REFINE = "tensor_cuda/src/gemm_apa_refine.cuh"
INIT = "tensor_cuda/tensor_cuda/__init__.py"
ARMS = ("P", "M01", "M02", "M03", "M04", "M05", "M05R")
sys.path.insert(0, str(ROOT / "scripts"))
import eng7_build as old
from eng7_patches import original, region

NVCC = "/usr/local/cuda-12.6/bin/nvcc"


def dump(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def historic(arm):
    rec = json.loads((OLD / f"BUILD_{arm}.json").read_text())
    tree = Path(rec["export"])
    for name, digest in rec["sources"].items():
        if old.sha(tree / name) != digest:
            raise ValueError(f"{arm} historical export drift: {name}")
    return rec


def mutate_refine(source):
    loop = "    for (int64_t d = lane; d < D; d += 32)"
    assert source.count(loop) == 1
    return source.replace(loop, """    const int first = pair % 2 != 0 && lane < 16 ? 15 - lane : lane;
    for (int64_t d = first; d < D; d += 32)""")


def register():
    old.guard()
    b = historic("B")
    if b["revision"] != "be1ef7b55195941ef6d585de1d1f1248fb5ddc4c" or old.sha(Path(b["module"])) != b["module_sha256"]:
        raise ValueError("Build B provenance")
    dump(ART / "BUILD_B.json", b)
    p = historic("P")
    changes = {path: (ROOT / path).read_text() for path in (GEMM, REFINE, INIT)}
    digests = {}
    mutants = {
        "M01": "Revert A01. Original encoder GW lines must read BLOCKER and four G1 cases fail.",
        "M02": "Revert A02. Original non-finite GW lines must read BLOCKER.",
        "M03": "Revert A03. Original BK4 GW line must read BLOCKER.",
        "M04": "Revert A04. Original legacy GW and registered mixed comparisons retain their old readings, and six G1 cases fail.",
        "M05": "Revert A05, keeping A02 PV. Queue and queue-key GW lines must read BLOCKER.",
        "M05R": "Reverse the lower 16 lane assignments in every 32-component stripe at odd compacted pair slots. W1 kernel must fail the bitwise test.",
    }
    # DeMillo, Lipton and Sayward (1978), mutation testing. Single-finding ENG7 arms.
    dump(ART / "MUTANTS_A4.json", mutants)
    for arm in ARMS:
        target = dict(changes)
        if arm in ("M01", "M02", "M03", "M04", "M05"):
            rec = historic(arm)
            for path, digest in rec["sources"].items():
                if digest == p["sources"].get(path):
                    continue
                source = (Path(rec["export"]) / path).read_text()
                if path == GEMM and arm == "M02":
                    start, end = "    NDArray outg = ", "    NDArray outchunk"
                    target[path] = target[path].replace(region(target[path], start, end), region(source, start, end), 1)
                elif path == GEMM and arm == "M05":
                    target[path] = source.replace(
                        "  float total = red[0];\n  red[tid] = sumsq;",
                        "  float total = red[0];\n  __syncthreads();\n  red[tid] = sumsq;").replace(
                        "  // The only device-to-host synchronization in an attention call. No compact\n"
                        "  // count is read before or between refine launches.\n", "")
                    target.pop(REFINE)
                elif path in changes:
                    raise ValueError(f"unhandled historical overlap {arm} {path}")
                else:
                    target[path] = source
        if arm == "M05R":
            target[REFINE] = mutate_refine(target[REFINE])
        output = []
        for path, after in target.items():
            before = "" if path == REFINE else original(REV, path)
            output.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                               "/dev/null" if path == REFINE else "a/" + path, "b/" + path))
        patch = ART / f"{arm}.patch"
        with patch.open("x") as f:
            f.writelines(output)
        digests[arm] = old.sha(patch)
    digests["intended_changes"] = old.sha(ART.parents[1] / "INTENDED_CHANGES.json")
    dump(ART / "PATCH_SHA256.json", digests)


def foreground(cmd, log):
    resources = old.guard()
    with subprocess.Popen(["timeout", "3500", *cmd], stdout=log, stderr=subprocess.STDOUT,
                          start_new_session=True) as proc:
        while True:
            try:
                code = proc.wait(timeout=10)
                break
            except subprocess.TimeoutExpired:
                if shutil.disk_usage(SCRATCH).free < 20 * 10**9:
                    os.killpg(proc.pid, signal.SIGTERM)
                    raise RuntimeError("registered /tmp floor reached")
                if shutil.disk_usage(ROOT).free < 20 * 10**9:
                    os.killpg(proc.pid, signal.SIGSTOP)
                    try:
                        while shutil.disk_usage(ROOT).free < 20 * 10**9:
                            if shutil.disk_usage(SCRATCH).free < 20 * 10**9:
                                os.killpg(proc.pid, signal.SIGTERM)
                                raise RuntimeError("registered /tmp floor while waiting")
                            time.sleep(30)
                    finally:
                        os.killpg(proc.pid, signal.SIGCONT)
        if code:
            raise subprocess.CalledProcessError(code, cmd)
    return resources


def build(arm, commit=None):
    if arm not in (*ARMS, "L160") or (arm == "L160") != bool(commit):
        raise ValueError("build arm")
    old.guard()
    revision = subprocess.check_output(old.GIT + ["rev-parse", commit or REV], text=True, cwd=ROOT).strip()
    name = arm + "_" + revision[:12] if commit else arm
    tree = SCRATCH / name
    old.archive(ROOT, revision, tree, *([] if arm in ("P", "L160") else ["tensor_cuda"]))
    patch = ART / f"{'P' if commit else arm}.patch"
    digest = old.sha(patch)
    if digest != json.loads((ART / "PATCH_SHA256.json").read_text())["P" if commit else arm]:
        raise ValueError("patch drift")
    if not commit:
        subprocess.run(["patch", "--batch", "--forward", "-p1", "-i", str(patch)], cwd=tree, check=True)
    src = tree / "tensor_cuda"
    sources = {str(p.relative_to(tree)): old.sha(p) for folder in ("src", "include", "tensor_cuda")
               for p in sorted((src / folder).rglob("*")) if p.is_file() and p.suffix not in {".so", ".pyc"}}
    sources["tensor_cuda/CMakeLists.txt"] = old.sha(src / "CMakeLists.txt")
    test_digest = old.sha(src / "tests/test_eng7_px_visibility.py")
    if arm in ("P", "L160"):
        expected = (json.loads((ART / "BUILD_P.json").read_text())["sources"] if commit else
                    {name: old.sha(ROOT / name) for name in sources})
        if expected != sources:
            raise ValueError("P source mismatch")
    if commit and test_digest != json.loads((ART / "BUILD_P.json").read_text())["g1_test_sha256"]:
        raise ValueError("archive G1 source mismatch")
    out = ROOT / "tensor_cuda/build-eng7/a4" / name
    commands = [
        ["cmake", "-S", str(src), "-B", str(out), "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_ARCHITECTURES=89",
         f"-DCMAKE_CUDA_COMPILER={NVCC}", "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
         f"-DFETCHCONTENT_SOURCE_DIR_PYBIND11={old.PYB}"],
        ["cmake", "--build", str(out), "-j4"],
    ]
    with (ART / f"build_{name}.log").open("x") as log:
        for cmd in commands:
            resources = foreground(cmd, log)
    module, = (src / "tensor_cuda").glob("_tensor_cuda.*.so")
    dump(ART / f"BUILD_{name}.json", dict(arm=name, revision=revision, patch_sha256=digest,
         module=str(module), module_sha256=old.sha(module), export=str(tree), sources=sources,
         commands=commands, resources=resources, g1_test_sha256=test_digest,
         dependency="pybind11 v2.12.0 3e9dfa2866941655c56877882565e7577de6fc7b"))
    print(name, old.sha(module), len(sources), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["register"]:
        register()
    else:
        build(*sys.argv[1:])
