"""Build registered exports in the foreground with the r15 compiler pins."""
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
import tarfile

from apa_ds1def_common import ARMS, ART, BASE, BUILD, CUDA, DS1, HARNESS, PYBIND, ROOT, TMP, host_env, put, rails, read, sha


def run(cmd, log, cwd=ROOT, limit=1800):
    cmd = ["timeout", f"{limit}s", "nice", "-n", "19", *map(str, cmd)]
    print(shlex.join(cmd), file=log, flush=True)
    result = subprocess.run(cmd, cwd=cwd, env=host_env(), stdout=log, stderr=subprocess.STDOUT)
    print(f"exit={result.returncode}", file=log, flush=True)
    result.check_returncode()


def unpack(commit, target, log, paths=()):
    target.mkdir()
    archive = target.parent / "source.tar"
    run(["git", "--no-optional-locks", "archive", "--format=tar", "-o", archive, commit, *paths], log)
    run(["tar", "-xf", archive, "-C", target], log)
    with tarfile.open(archive) as bundle:
        return {m.name: hashlib.sha256(m.linkname.encode()).hexdigest() if m.issym() else sha(target / m.name)
                for m in bundle if m.isfile() or m.issym()}


def mutate(arm, tree):
    from BUILD import mutation
    paths = {"MD1": "tensor_cuda/src/apa_spo/eb3.cuh", "MD4": "tensor_cuda/src/apa_spo/eb3.cuh",
             "MD5": "tensor_cuda/src/apa_spo/packed.cuh",
             "MD7": "tensor_cuda/tensor_cuda/apa_decode_session.py"}
    filename = paths[arm]
    if arm == "MD1":
        old = "OUT,ON?TLS:nullptr,k_row_stride,v_row_stride"
        new = "OUT,ON?TLS:nullptr,v_row_stride,k_row_stride"
    elif arm == "MD7":
        old = "return _spo2._session_decode(q, *self._kv, *self._workspace, rotation, codebook,"
        new = ("k, v = (tensor.slice(2, 0, self.visible_rows) for tensor in self._kv)\n"
               "        return _spo2._session_decode(q, k, v, *self._workspace, rotation, codebook,")
    else:
        old, new = mutation(arm)
    path = tree / filename
    text = path.read_text()
    assert text.count(old) == 1, (arm, old)
    path.write_text(text.replace(old, new))
    return dict(file=filename, before=old, after=new, source_sha256=sha(path))


def cmake(tree, source, out, log, *, packed=True, hooks=False):
    flags = "-DTC_APA_P1_TEST_HOOKS=1" if hooks else ""
    args = [f"-DCMAKE_CUDA_FLAGS={flags}", f"-DCMAKE_CXX_FLAGS={flags}"]
    if source == "tensor_cuda":
        args.append(f"-DTC_APA_PACKED={str(packed).upper()}")
    elif source == "tc_signal":
        args.extend(["-DCMAKE_CUDA_FLAGS=", "-DCMAKE_CXX_FLAGS="])
    run(["cmake", "-S", tree / source, "-B", out, "-G", "Unix Makefiles",
         "-DCMAKE_CUDA_ARCHITECTURES=89", "-DCMAKE_BUILD_TYPE=Release",
         f"-DCMAKE_CUDA_COMPILER={CUDA / 'bin/nvcc'}", f"-DCUDAToolkit_ROOT={CUDA}",
         f"-DPython_EXECUTABLE={sys.executable}",
         f"-DFETCHCONTENT_SOURCE_DIR_PYBIND11={PYBIND}", *args], log)
    mem = rails(memory=True)
    print(f"MemAvailable_kib={mem}", file=log, flush=True)
    run(["cmake", "--build", out, "-j", "4"], log, limit=3599)


def compile_instrument(log):
    dst = BUILD / "instrument-r2"
    dst.mkdir()
    target = dst / "cuda_trace.so"
    run(["c++", "-std=c++17", "-shared", "-fPIC", "-O2", f"-I{CUDA / 'include'}",
         HARNESS / "cuda_trace.cpp", "-o", target, f"-L{CUDA / 'lib64'}",
         "-Wl,--no-as-needed", "-lcudart", "-Wl,--as-needed", "-ldl",
         f"-Wl,-rpath,{CUDA / 'lib64'}"], log)
    put(ART / "INSTRUMENT_BUILD.json", dict(module=str(target.relative_to(ROOT)), sha256=sha(target),
                                           source_sha256=sha(HARNESS / "cuda_trace.cpp")))


def build(arm, registration, log):
    aux = arm in ("B_hooks", "P_hooks", "B_nopacked")
    rails(memory=True)
    dest = BUILD / arm
    dest.mkdir()
    tree = dest / "export"
    p = arm not in ("B", "B_hooks", "B_nopacked")
    commit = registration["head"] if p else BASE
    tracked = unpack(commit, tree, log, ("tensor_cuda",) if arm == "B_nopacked" else ())
    patch = ART / "PRODUCT.patch"
    assert sha(patch) == registration["patch_sha256"]
    if p:
        run(["patch", "--batch", "--forward", "--no-backup-if-mismatch", "-p1", "-i", patch], log, cwd=tree)
        for filename in registration["product_files"]:
            tracked[filename] = sha(tree / filename)
    mutant = mutate(arm, tree) if arm.startswith("MD") else None
    if mutant:
        tracked[mutant["file"]] = mutant["source_sha256"]
    cmake(tree, "tensor_cuda", dest / "cmake", log, packed=arm!="B_nopacked", hooks=arm.endswith("_hooks"))
    pattern = "_tensor_cuda" + sysconfig.get_config_var("EXT_SUFFIX")
    module = tree / "tensor_cuda/tensor_cuda" / pattern
    assert module.is_file()
    interop = dest / ("_apa_ab1_interop" + sysconfig.get_config_var("EXT_SUFFIX"))
    run(["c++", "-std=c++17", "-shared", "-fPIC", "-O2",
         f"-I{sysconfig.get_path('include')}", f"-I{PYBIND / 'include'}",
         f"-I{tree / 'tensor_cuda/include'}", HARNESS / "apa_ab1_interop.cpp",
         "-o", interop, f"-Wl,-rpath,{module.parent}", module], log)
    signal = None
    if arm in ("B", "P"):
        cmake(tree, "tc_signal", dest / "signal-build", log)
        signal = tree / "tc_signal/tc_signal" / pattern.replace("_tensor_cuda", "_tc_signal")
        assert signal.is_file()
        fixture = dest / "host"
        fixture.mkdir()
        run(["c++", "-std=c++17", "-shared", "-fPIC", "-O2",
             f"-I{sysconfig.get_path('include')}", f"-I{PYBIND / 'include'}",
             f"-I{tree / 'tensor_cuda/include'}", HARNESS / "host_operands.cpp",
             "-o", fixture / pattern.replace("_tensor_cuda", "_ds1def_host"),
             f"-Wl,-rpath,{module.parent}", module], log)
    assert all((tree / path).is_symlink() or sha(tree / path) == digest for path, digest in tracked.items())
    put(ART / f"BUILD_{arm}.json", dict(arm=arm, commit=commit, patch_sha256=registration["patch_sha256"] if p else None,
         registration_patch_sha256=registration["patch_sha256"],
         source_archive_sha256=sha(dest / "source.tar"), source_sha256=tracked, mutation=mutant,
         module=str(module.relative_to(ROOT)), module_sha256=sha(module),
         signal=str(signal.relative_to(ROOT)) if signal else None, signal_sha256=sha(signal) if signal else None,
         host_sha256=sha(fixture / pattern.replace("_tensor_cuda", "_ds1def_host")) if arm in ("B", "P") else None,
         interop=str(interop.relative_to(ROOT)), interop_sha256=sha(interop),
         packed=arm!="B_nopacked", hooks=arm.endswith("_hooks"), cuda="12.6", arch=89))
    print(arm, sha(module), flush=True)


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not Path(os.environ["TMPDIR"]).is_relative_to(TMP):
        raise RuntimeError("CPU-only environment required")
    registration = read(ART / "STAGED_MANIFEST.json")
    args = sys.argv[1:] or (*ARMS, "B_hooks", "P_hooks", "B_nopacked")
    assert all(arm in (*ARMS, "B_hooks", "P_hooks", "B_nopacked") for arm in args)
    BUILD.mkdir(exist_ok=True)
    sys.path.insert(0, str(HARNESS))
    with (ART / ("BUILD_" + "_".join(args) + "_r2.log")).open("x") as log:
        if not (ART / "INSTRUMENT_BUILD.json").exists():
            compile_instrument(log)
        for arm in args:
            build(arm, registration, log)


if __name__ == "__main__":
    main()
