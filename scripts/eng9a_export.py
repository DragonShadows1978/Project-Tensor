"""ENG9-A source export: a git archive per arm under /tmp, never the live worktree.

  python3 -B -P scripts/eng9a_export.py B   git archive f934e7061 (tensor_cuda, tc_signal) -> /tmp/eng9a_src_B
  python3 -B -P scripts/eng9a_export.py E   git archive HEAD of the same paths, then this round's product and test files
                                            (OVERLAY, from the worktree) -> /tmp/eng9a_src_E
Writes artifacts/eng9a/build/EXPORT_<arm>.json (archive commit, overlay files and their sha256). Refuses an existing dir.

Prior art: git archive exports (this repo's ENG8 build receipts). No other prior art known to me.
"""
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATHS = ["tensor_cuda", "tc_signal"]
OVERLAY = ["tensor_cuda/src/autograd.cpp", "tensor_cuda/include/tc/autograd.h",
           "tensor_cuda/tests/test_eng8h_host_guard.py"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def overlay_files():
    tests = sorted(os.path.join("tensor_cuda/tests", n) for n in os.listdir(os.path.join(ROOT, "tensor_cuda/tests"))
                   if n.startswith("test_eng9a_") and n.endswith(".py"))
    return OVERLAY + tests


def main():
    arm = sys.argv[1]
    dst = f"/tmp/eng9a_src_{arm}"
    if os.path.exists(dst):
        raise SystemExit(f"REFUSED: {dst} exists")
    commit = "f934e7061" if arm == "B" else "HEAD"
    full = subprocess.run(["git", "-C", ROOT, "rev-parse", commit], capture_output=True, check=True, text=True).stdout.strip()
    data = subprocess.run(["git", "-C", ROOT, "archive", full, *PATHS], capture_output=True, check=True).stdout
    os.makedirs(dst)
    tarfile.open(fileobj=io.BytesIO(data)).extractall(dst, filter="data")
    over = {}
    if arm != "B":
        for rel in overlay_files():
            os.makedirs(os.path.dirname(os.path.join(dst, rel)), exist_ok=True)
            shutil.copyfile(os.path.join(ROOT, rel), os.path.join(dst, rel))
            over[rel] = sha(os.path.join(dst, rel))
    rec = {"arm": arm, "commit": full, "paths": PATHS, "dest": dst, "archive_sha256": hashlib.sha256(data).hexdigest(),
           "overlay": over}
    os.makedirs(os.path.join(ROOT, "artifacts/eng9a/build"), exist_ok=True)
    with open(os.path.join(ROOT, f"artifacts/eng9a/build/EXPORT_{arm}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
