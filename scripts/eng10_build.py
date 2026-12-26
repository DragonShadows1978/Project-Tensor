"""Build one isolated ENG10 arm or export a clean test tree."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng10_common as ec


# Git archive (2005), ENG9-M1 (2026) isolated source arms. ENG10 path-limited overlays.
def export(arm, dest, paths=(), overlay=()):
    dest.mkdir(parents=True)
    tar = dest.parent / (dest.name + ".tar")
    cmd = ["git", "--no-optional-locks", "archive", "--format=tar", "-o", str(tar), ec.BASE, *paths]
    subprocess.run(cmd, cwd=ec.ROOT, timeout=900, check=True)
    subprocess.run(["tar", "-xf", tar, "-C", dest], timeout=900, check=True)
    changed = {}
    if arm not in ("B", "BH", "S"):
        for rel in overlay:
            dst = dest / rel
            old = ec.sha(dst) if dst.exists() else None
            shutil.copyfile(ec.ROOT / rel, dst)
            changed[rel] = dict(base=old, tip=ec.sha(dst))
    return dict(argv=cmd, archive_sha256=ec.sha(tar), overlay=changed, root=str(dest))


def manifest(root, package):
    return {os.path.relpath(f, root): ec.sha(f) for sub in ("src", "include", package)
            for f in sorted((root / package / sub).rglob("*")) if f.is_file()
            and "__pycache__" not in f.parts and f.suffix not in (".pyc", ".so")}


def check_tree(tree, rec):
    files = manifest(tree, rec["package"])
    ec.require(files == rec["source_sha256"], "L103 source drift " + str(tree))


def build(arm):
    ec.check_cpu()
    target = ec.receipt_dir(arm) / f"BUILD_{arm}.json"
    ec.require(not target.exists(), f"sealed {arm}")
    root = Path(tempfile.mkdtemp(prefix=f"compile_{arm}_", dir=ec.TMP))
    src, obj = root / "source", root / "objects"
    package = "tc_signal" if arm == "S" else "tensor_cuda"
    paths = [package + "/" + x for x in ("src", "include", package, "CMakeLists.txt")]
    archive = export(arm, src, paths, ec.PRODUCT)
    before = manifest(src, package)
    if arm not in ("B", "BH"):
        ec.require(before == manifest(ec.ROOT, package), "source map differs from branch")
    flags = []
    changes = []
    if arm in ("BH", "EH"):
        flags.append("-DTC_APA_P1_TEST_HOOKS=1")
    if arm == "M":
        from eng10_mutants import instrument
        changes = instrument(src)
        flags.append("-DENG10_MUTANTS=1")
    module = src / package / package / ("_" + package + sysconfig.get_config_var("EXT_SUFFIX"))
    record = dict(arm=arm, base=ec.BASE, archive=archive, package=package, module=str(module),
                  branch_sha256=before, source_sha256=manifest(src, package), mutations=changes,
                  flags=flags, start=ec.now(), jobs=4, log_root=str(root), phases=[], verdict="FAIL")
    configure = ["cmake", "-S", str(src / package), "-B", str(obj), "-DCMAKE_BUILD_TYPE=Release",
                 "-DCMAKE_CUDA_ARCHITECTURES=89", "-DCMAKE_CUDA_COMPILER=" + ec.NVCC,
                 "-DFETCHCONTENT_FULLY_DISCONNECTED=ON", "-DFETCHCONTENT_SOURCE_DIR_PYBIND11=" + ec.PYBIND]
    for flag in flags:
        configure.extend([f"-DCMAKE_{lang}_FLAGS={flag}" for lang in ("CXX", "CUDA")])
    env = dict(os.environ, CUDACXX=ec.NVCC, TMPDIR=str(root))
    for name, limit, cmd in (("configure", 580, configure), ("compile", 2900, ["cmake", "--build", str(obj), "-j", "4"])):
        resources = ec.floor(f"{arm} {name}", build=True)
        log = root / (name + ".log")
        start = ec.now()
        argv = ["timeout", str(limit), "nice", "-n", "19", *cmd]
        print(arm, start, name, str(log), resources["mem_available_kib"], resources["df"], flush=True)
        with log.open("x") as f:
            rc = subprocess.run(argv, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=root).returncode
        record["phases"].append(dict(argv=argv, rc=rc, log=str(log), sha256=ec.sha(log), start=start,
                                      end=ec.now(), resources=resources))
        if rc:
            print(log.read_text()[-2200:], flush=True)
            break
    if not rc and module.is_file():
        record.update(module_sha256=ec.sha(module), module_bytes=module.stat().st_size, verdict="PASS")
        check_tree(src, record)
    record["end"] = ec.now()
    if record["verdict"] != "PASS":
        target = ec.ART / (root.name + "_FAIL.json")
    ec.write(target, record)
    print(arm, record["verdict"], record.get("module_sha256"), record["end"], flush=True)
    return int(record["verdict"] != "PASS")


def suite_export(arm):
    ec.check_cpu()
    ec.require(arm in ("B", "E"), "suite only for B/E")
    dest = ec.archive_dir(arm, "archive")
    extra = (*ec.PRODUCT, *ec.D_FILES, ec.NEW_TEST, *ec.scripts())
    record = export(arm, dest, overlay=extra)
    check_tree(dest, ec.build_record(arm))
    for name in (".git", "artifacts/bp_kernel_4/reference.npz", "artifacts/bp_kernel_2/reference.npz"):
        ec.require(not (dest / name).exists(), "unexpected archive member " + name)
    ec.require((dest / "artifacts/bp_kernel_3/baseline/kernels.cu").is_file(), "missing tracked baseline")
    record.update(arm=arm, base=ec.BASE, utc=ec.now(), module=str(ec.verify(arm)))
    ec.write(ec.receipt_dir(arm) / ("EXPORT_" + arm + ".json"), record)
    print(arm, dest, record["archive_sha256"], len(record["overlay"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=["B", "E", "M", "BH", "EH", "S"])
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    if args.export:
        suite_export(args.arm)
    else:
        sys.exit(build(args.arm))
