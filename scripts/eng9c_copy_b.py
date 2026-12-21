"""ENG9-C Build B: copy ENG9A-F1's Build F module after a sha256 check; record its source map against 761f71418."""
# Prior art: content-hash manifests (reproducible-builds practice); this repo's build receipts. No other prior art known to me.
import datetime
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from eng9c_build import SO, sha, source_map  # noqa: E402

S0Y = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y"
SRC = os.path.join(S0Y, "tensor_cuda/build-eng9a-f1/F/module", SO)
WANT = "6220d493c508026509a9f45ba9b26cc8dc75bebd1e8a6459e5eb17ce5e86556b"


def main():
    got = sha(SRC)
    if got != WANT:
        raise SystemExit(f"REFUSED: {SRC} sha256 {got} != registered {WANT}")
    tree = "/tmp/eng9c_src_B"
    if not os.path.isdir(tree):
        subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9c_export.py"), "B"], check=True)
    dst_dir = os.path.join(ROOT, "tensor_cuda/build-eng9c/B/module")
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, SO)
    shutil.copy2(SRC, dst)
    if sha(dst) != WANT:
        raise SystemExit("REFUSED: copy differs")
    files, combined = source_map(os.path.join(tree, "tensor_cuda"))
    f_rec = json.load(open(os.path.join(S0Y, "artifacts/eng9a_f1/build/BUILD_F.json")))
    diff = sorted(k for k in set(files) | set(f_rec["sources"]) if files.get(k) != f_rec["sources"].get(k))
    rec = {"arm": "B", "time": datetime.datetime.now(datetime.timezone.utc).isoformat(), "copied_from": SRC,
           "registered_sha256": WANT, "source_sha256": got, "source_tree": os.path.join(tree, "tensor_cuda"),
           "source_commit": "761f71418", "module_copy": dst, "module_sha256": sha(dst),
           "module_bytes": os.path.getsize(dst), "source_files": len(files), "source_map_sha256": combined,
           "build_F_source_map_sha256": f_rec["source_map_sha256"], "source_map_differences_vs_build_F": diff,
           "sources": files}
    os.makedirs(os.path.join(ROOT, "artifacts/eng9c/build"), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng9c/build/BUILD_B.json"), "w") as f:
        json.dump(rec, f, indent=2)
    print("B", rec["module_sha256"], "sources", len(files), combined, "diff vs F", diff)
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
