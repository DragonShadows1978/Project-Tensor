"""Build isolated ENG-GDNC modules and verify their source and binary pins."""
# Project-Tensor ENG9-B (2026), archive overlays and offline CMake. FIPS 180-4
# (2015), SHA-256. External source unverified — lead to check. Local two-arm pins.
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts/gdnc_m0_f3"
TMP = Path(os.environ["TMPDIR"])
FLOORS = {"/": 40, "/mnt/ForgeRealm": 50}
BASE = "ccad5ba46c9497bc73e838e695f1ec6a663418ef"
E3_COMMIT = "087d9e131c800304a3a35884f318a4c4d3481f01"
KEEP = Path("/mnt/ForgeRealm/Project-Tensor/Fork/engine_keep/gdnc_b1f3_E3_93e3d27c/source")
E3_SHA = "93e3d27ce7b792fc75e535b1b32ac43868d534ae7e83e8df9b16fd81a5da6d9f"
MARK = "GDNC_M0F3_MUTANT_LINE memory_check"
NVCC = "/usr/local/cuda-12.6/bin/nvcc"
PYBIND = "/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src"
TREES = ("tensor_cuda/src", "tensor_cuda/include", "tensor_cuda/tensor_cuda")
PRODUCT = ("tensor_cuda/src/kernels.cu",)
ARMS = ("E4", "MU")


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save(path, value):
    with open(path, "x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=1, allow_nan=False, ensure_ascii=False)
        stream.write("\n")


def floors(job, folder=ART):
    for tick in range(11):
        df = subprocess.check_output(["df", "-h", *FLOORS], text=True)
        available = next(int(s.split()[1]) for s in Path("/proc/meminfo").read_text().splitlines()
                         if s.startswith("MemAvailable:"))
        free = {d: shutil.disk_usage(d).free for d in FLOORS}
        row = dict(job=job, time=now(), mem_available_KiB=available, free_bytes=free, df=df, steps=tick)
        with (folder / "FLOORS.jsonl").open("a") as stream:
            print(json.dumps(row), file=stream)
        if available >= 12 * 1024**2 and all(free[d] >= n * 1024**3 for d, n in FLOORS.items()):
            return row
        if tick != 10:
            time.sleep(60)
    raise SystemExit(f"STOP floor miss {row}")


def new_files():
    patterns = ("tensor_cuda/tests/test_gdnc_m0f3_*.py",
                "scripts/gdnc_m0f3_*.py")
    return sorted(os.path.relpath(p, ROOT) for pat in patterns for p in ROOT.glob(pat))


def archive(dst, name, paths, overlay, base=BASE):
    fl = floors("export " + name)
    dst.mkdir(parents=True, exist_ok=False)
    tar = TMP / (name + ".tar")
    if tar.exists():
        raise FileExistsError(tar)
    args = ["git", "--no-optional-locks", "archive", "--format=tar", "-o", str(tar), base, *paths]
    subprocess.run(args, cwd=ROOT, check=True)
    digest = sha(tar)
    subprocess.run(["tar", "-xf", str(tar), "-C", str(dst)], check=True)
    tar.unlink()
    copied = {}
    for rel in overlay:
        p = dst / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        before = sha(p) if p.exists() else None
        shutil.copyfile(ROOT / rel, p)
        if sha(ROOT / rel) != sha(p):
            raise RuntimeError(f"copy mismatch {p}")
        copied[rel] = dict(before=before, after=sha(p))
    return dict(base=base, path=str(dst), arguments=args, tar_sha256=digest, tar_dropped=not tar.exists(),
                overlay=copied, floors=fl)


def tree_map(src):
    return {os.path.relpath(p, src): sha(p) for root in TREES for p in sorted((src / root).rglob("*"))
            if p.is_file() and p.suffix not in (".so", ".pyc") and "__pycache__" not in p.parts}


def check(arm, src=None):
    art = ROOT / "artifacts/gdnc_b1_f3" if arm == "E3" else ART
    data = json.loads((art / f"BUILD_{arm}.json").read_text())
    if data["arm"] != arm or data["verdict"] != "PASS" or (data["base"] != BASE if arm != "E3" else data["module_sha256"] != E3_SHA):
        raise ValueError(f"invalid build receipt {arm}")
    if arm == "E3":
        data["source"], data["module"] = str(KEEP), str(KEEP / data["module_rel"])
    source = Path(data["source"]) if src is None else Path(src)
    module = source / data["module_rel"]
    if sha(module) != data["module_sha256"]:
        raise ValueError(f"L103 module SHA-256 mismatch {arm} {module}")
    if tree_map(source) != data["tree_sha256"]:
        raise ValueError(f"L103 source mismatch {arm} {source}")
    return data


def revert(src):
    path = src / PRODUCT[0]
    old = subprocess.check_output(["git", "--no-optional-locks", "show", f"{BASE}:{PRODUCT[0]}"], cwd=ROOT, text=True)
    anchor = "  if (status != cudaSuccess)\n    throw std::runtime_error(std::string(fn)"
    if old.count(anchor) != 1:
        raise ValueError("mutant anchor")
    marked = anchor.replace(")\n    throw", f') {{\n    std::fprintf(stderr, "{MARK}\\n");\n    throw')
    text = old.replace(anchor, marked)
    head, tail = text.split(marked, 1)
    line, rest = tail.split("\n", 1)
    path.write_text(head + marked + line + "\n  }\n" + rest)
    diff = subprocess.run(["diff", "-u", str(ROOT / PRODUCT[0]), str(path)], capture_output=True, text=True).stdout
    return dict(kind="R1 and R2 reverted to BASE, marker added to memory_check", marker=MARK, sha256=sha(path),
                diff_from_tip=[s for s in diff.splitlines() if s[:1] in "+-" and s[:3] not in ("+++", "---")])


def build(arm, attempt=""):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "99" or os.environ.get("TMPDIR") != str(TMP):
        raise SystemExit("invalid CPU environment")
    if arm not in ARMS: raise ValueError(arm)
    name = f"gdnc_m0f3_{arm}{attempt}"
    base = TMP / name
    base.mkdir()
    src, obj, tmp = base / "source", base / "build", base / "tmp"
    tmp.mkdir()
    paths = ["tensor_cuda/CMakeLists.txt", *TREES]
    overlay = [PRODUCT[0], *(p for p in new_files() if p.startswith("tensor_cuda/tests/"))]
    info = archive(src, name, paths, overlay)
    mutation = revert(src) if arm == "MU" else None
    sources = tree_map(src)
    conf = ["cmake", "-S", str(src / "tensor_cuda"), "-B", str(obj), "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CUDA_ARCHITECTURES=89", f"-DCMAKE_CUDA_COMPILER={NVCC}",
            f"-DFETCHCONTENT_SOURCE_DIR_PYBIND11={PYBIND}", "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"]
    conf.append("-DCMAKE_CUDA_FLAGS=-Xptxas=-v ")
    commands = [["timeout", "300s", "nice", "-n", "19", *conf],
                ["timeout", "3050s", "nice", "-n", "19", "cmake", "--build", str(obj), "-j", "4"]]
    fl = floors("build " + name)
    rec = dict(arm=arm, base=BASE, source=str(src), build_dir=str(obj), archive=info, mutation=mutation,
               tree_sha256=sources, cmake_sha256=sha(src / paths[0]), commands=commands,
               floors=fl, start=now(), runs=[], verdict="RED")
    for idx, cmd in enumerate(commands):
        log = base / ("configure.log" if idx == 0 else "build.log")
        with log.open("x") as stream:
            r = subprocess.run(cmd, cwd=base, env=dict(os.environ, TMPDIR=str(tmp), CUDACXX=NVCC),
                               stdout=stream, stderr=subprocess.STDOUT)
        rec["runs"].append(dict(exit=r.returncode, log=str(log), sha256=sha(log)))
        if r.returncode:
            print(log, r.returncode)
            break
    if r.returncode == 0:
        module, = (src / TREES[-1]).glob("_tensor_cuda*.so")
        rec.update(module=str(module), module_rel=os.path.relpath(module, src), module_sha256=sha(module),
                   sources_unchanged=sources == tree_map(src))
        if rec["sources_unchanged"]:
            rec["verdict"] = "PASS"
    rec["end"] = now()
    out = ART / (f"BUILD_{arm}.json" if rec["verdict"] == "PASS" else name + "_failure.json")
    save(out, rec)
    print(out, rec["verdict"], rec.get("module_sha256"), rec["end"], flush=True)
    if rec["verdict"] != "PASS":
        raise SystemExit(1)
    check(arm)


if __name__ == "__main__":
    build(*sys.argv[1:])
