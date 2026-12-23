"""ENG9A-F1 source export: git archive HEAD (tensor_cuda, tc_signal) plus OVERLAY -> /tmp/eng9af1_src_<arm>."""
# Prior art: git archive exports (this repo's ENG8 build receipts). No other prior art known to me.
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
OVERLAY = ["tensor_cuda/src/autograd.cpp", "tensor_cuda/include/tc/autograd.h", "tensor_cuda/src/bindings.cpp"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def overlay_files():
    tests = sorted(os.path.join("tensor_cuda/tests", n) for n in os.listdir(os.path.join(ROOT, "tensor_cuda/tests"))
                   if n.startswith(("test_eng9a_autograd_state", "test_eng9a_f1_")) and n.endswith(".py"))
    return OVERLAY + tests


def main():
    arm = sys.argv[1]
    dst = f"/tmp/eng9af1_src_{arm}"
    if os.path.exists(dst):
        raise SystemExit(f"REFUSED: {dst} exists")
    commit = "HEAD"
    full = subprocess.run(["git", "-C", ROOT, "rev-parse", commit], capture_output=True, check=True, text=True).stdout.strip()
    data = subprocess.run(["git", "-C", ROOT, "archive", full, *PATHS], capture_output=True, check=True).stdout
    os.makedirs(dst)
    tarfile.open(fileobj=io.BytesIO(data)).extractall(dst, filter="data")
    over = {}
    for rel in overlay_files():
        os.makedirs(os.path.dirname(os.path.join(dst, rel)), exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, rel), os.path.join(dst, rel))
        over[rel] = sha(os.path.join(dst, rel))
    rec = {"arm": arm, "commit": full, "paths": PATHS, "dest": dst, "archive_sha256": hashlib.sha256(data).hexdigest(),
           "overlay": over}
    os.makedirs(os.path.join(ROOT, "artifacts/eng9a_f1/build"), exist_ok=True)
    with open(os.path.join(ROOT, f"artifacts/eng9a_f1/build/EXPORT_{arm}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
