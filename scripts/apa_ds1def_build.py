"""Rebuild F1's registered exports in place with the r15 compiler pins."""
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
import tarfile

from apa_ds1def_common import ART, BUILD, F1_RUN1, HARNESS, NEW_BUILDS, PYBIND, ROOT, TMP, host_env, put, rails, read, sha


def run(cmd, log, cwd=ROOT, limit=1800):
    cmd = ["timeout", f"{limit}s", "nice", "-n", "19", *map(str, cmd)]
    print(shlex.join(cmd), file=log, flush=True)
    result = subprocess.run(cmd, cwd=cwd, env=host_env(), stdout=log, stderr=subprocess.STDOUT)
    print(f"exit={result.returncode}", file=log, flush=True)
    result.check_returncode()


def verify_sources(tree, tracked):
    for filename, digest in tracked.items():
        path = tree / filename
        actual = hashlib.sha256(os.readlink(path).encode()).hexdigest() if path.is_symlink() else sha(path)
        assert actual == digest, filename


def rebind_export(tree, previous, registration, log):
    tracked = dict(previous["source_sha256"])
    verify_sources(tree, tracked)
    archive = tree.parent / "source.tar"
    assert sha(archive) == previous["source_archive_sha256"]
    run(["git", "--no-optional-locks", "archive", "--format=tar", "-o", archive, registration["head"]], log)
    ruling = registration["ruling"]
    with tarfile.open(archive) as bundle:
        assert {m.name for m in bundle if m.isfile() or m.issym()} == tracked.keys() | {ruling}
    run(["tar", "-xf", archive, "-C", tree, ruling], log)
    tracked[ruling] = registration["ruling_sha256"]
    patch = ART / "ALLOCATOR.patch"
    assert sha(patch) == registration["resume_sha256"]
    command = ["patch", "--batch", "--forward", "--no-backup-if-mismatch", "-p1", "-i", patch]
    run([*command, "--dry-run"], log, cwd=tree)
    run(command, log, cwd=tree)
    for filename in registration["resume_files"]:
        tracked[filename] = registration["product_sha256"][filename]
    return tracked


def build(arm, registration, log):
    dest = BUILD / arm
    tree = dest / "export"
    name = f"BUILD_{arm}.json"
    before = F1_RUN1 / name
    assert sha(before) == registration["prior_build_maps"][name]
    previous = read(before)
    assert previous["commit"] == registration["prior_head"]
    for key in ("module", "interop", "signal"):
        if previous[key]:
            assert sha(ROOT / previous[key]) == previous[f"{key}_sha256"], (arm, key)
    seed = previous["fixture_seed"]
    assert sha(ROOT / seed["census"]) == seed["census_sha256"]
    for row in seed["copies"]:
        assert sha(ROOT / row["path"]) == row["sha256"], row["path"]
    tracked = rebind_export(tree, previous, registration, log)
    mem = rails(memory=True)
    print(f"MemAvailable_kib={mem}", file=log, flush=True)
    run(["cmake", "--build", dest / "cmake", "-j", "4"], log, limit=3599)

    module = ROOT / previous["module"]
    interop = ROOT / previous["interop"]
    run(["c++", "-std=c++17", "-shared", "-fPIC", "-O2",
         f"-I{sysconfig.get_path('include')}", f"-I{PYBIND / 'include'}",
         f"-I{tree / 'tensor_cuda/include'}", HARNESS / "apa_ab1_interop.cpp",
         "-o", interop, f"-Wl,-rpath,{module.parent}", module], log)
    verify_sources(tree, tracked)
    put(ART / name, dict(previous, commit=registration["head"], patch_sha256=registration["patch_sha256"],
         registration_patch_sha256=registration["patch_sha256"], resume_patch_sha256=registration["resume_sha256"],
         prior_build_map_sha256=sha(before), source_archive_sha256=sha(dest / "source.tar"), source_sha256=tracked,
         module_sha256=sha(module), interop_sha256=sha(interop)))
    print(arm, sha(module), flush=True)


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not Path(os.environ["TMPDIR"]).is_relative_to(TMP):
        raise RuntimeError("CPU-only environment required")
    plan = ART / "BUILD_PLAN.json"
    expected, name = (ART / "BUILD_PLAN.sha256").read_text().split()
    assert name == plan.name and sha(plan) == expected
    registration = read(plan)
    assert sha(ART / "PRODUCT.patch") == registration["patch_sha256"]
    for filename, digest in registration["build_scripts"].items():
        assert sha(ROOT / filename) == digest, filename
    args = sys.argv[1:] or NEW_BUILDS
    assert all(arm in NEW_BUILDS for arm in args)
    with (ART / ("BUILD_" + "_".join(args) + "_r3.log")).open("x") as log:
        if not (ART / "INSTRUMENT_BUILD.json").exists():
            path = F1_RUN1 / "INSTRUMENT_BUILD.json"
            record = read(path)
            assert sha(ROOT / record["module"]) == record["sha256"]
            assert sha(HARNESS / "cuda_trace.cpp") == record["source_sha256"]
            with (ART / path.name).open("xb") as output:
                output.write(path.read_bytes())
        for arm in args:
            rails(memory=True)
            build(arm, registration, log)
    if all((ART / f"BUILD_{arm}.json").is_file() for arm in NEW_BUILDS):
        put(ART / "FIXTURE_SEED.json", [read(ART / f"BUILD_{arm}.json")["fixture_seed"] for arm in NEW_BUILDS])


if __name__ == "__main__":
    main()
