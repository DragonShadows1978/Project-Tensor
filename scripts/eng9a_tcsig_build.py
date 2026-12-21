"""ENG9-A tc_signal build for the GA6 Voice line: the tc_signal sources of the E export (unchanged from f934e7061)
configured and built with scripts/eng9a_build.py's scoped runner; module copied to tensor_cuda/build-eng9a/tcsig/module/.

  python3 -B -P scripts/eng9a_tcsig_build.py      -> artifacts/eng9a/build/BUILD_TCSIG.json

Prior art: tc_signal/build.sh (this repo), whose cmake arguments this repeats. No other prior art known to me.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng9a_build as b  # noqa: E402

SRC = "/tmp/eng9a_src_E/tc_signal"
BUILD = os.path.join(ROOT, "tensor_cuda/build-eng9a/tcsig")


def main():
    if not os.path.exists(os.path.join(BUILD, "CMakeCache.txt")):
        rc = b.run("configure_tcsig", b.SCOPE + ["cmake", "-S", SRC, "-B", BUILD, "-DCMAKE_BUILD_TYPE=Release",
                                                 "-DCMAKE_CUDA_ARCHITECTURES=89",
                                                 f"-DFETCHCONTENT_SOURCE_DIR_PYBIND11={b.PYB}",
                                                 "-DFETCHCONTENT_FULLY_DISCONNECTED=ON"], 600)
        if rc:
            raise SystemExit(rc)
    rc = b.run("build_tcsig", b.SCOPE + ["cmake", "--build", BUILD, "-j10"], 1800)
    if rc:
        raise SystemExit(rc)
    built = glob.glob(os.path.join(SRC, "tc_signal", "_tc_signal*.so"))[0]
    mod = os.path.join(BUILD, "module")
    os.makedirs(mod, exist_ok=True)
    dst = os.path.join(mod, os.path.basename(built))
    shutil.copy2(built, dst)
    diff = subprocess.run(["git", "-C", ROOT, "diff", "--stat", "f934e7061", "HEAD", "--", "tc_signal"],
                          capture_output=True, text=True).stdout
    rec = {"source": SRC, "build_dir": BUILD, "module_copy_rel": os.path.relpath(dst, ROOT),
           "module_sha256": hashlib.sha256(open(dst, "rb").read()).hexdigest(),
           "tc_signal_diff_f934e7061_to_HEAD": diff or "none"}
    json.dump(rec, open(os.path.join(ROOT, "artifacts/eng9a/build/BUILD_TCSIG.json"), "w"), indent=1)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
