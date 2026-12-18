"""ENG8-H package assembly: <build dir>/pkg/tensor_cuda = the arm's package Python from its source tree plus the module
copy named in its build receipt, refused if the module's sha256 differs from the receipt (L103).

Usage (worktree root): python3 -B -P scripts/eng8h_pkg.py <BUILD_<arm>.json> [<dest pkg parent>]
Prints the package parent directory. Refuses if the destination exists.

Prior art: no prior art known to me beyond copying a built extension beside its package (ENG8-A's pkg directories).
"""
import hashlib
import json
import os
import shutil
import sys


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main():
    rec = json.load(open(sys.argv[1]))
    dest = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(rec["build_dir"], "pkg")
    if sha(rec["module_copy"]) != rec["module_sha256"]:
        raise SystemExit(f"module {rec['module_copy']} differs from its receipt")
    if os.path.exists(dest):
        raise SystemExit(f"{dest} exists")
    src_pkg = os.path.join(rec["source_tree"], "tensor_cuda")
    shutil.copytree(src_pkg, os.path.join(dest, "tensor_cuda"),
                    ignore=shutil.ignore_patterns("*.so", "__pycache__"))
    mod = os.path.join(dest, "tensor_cuda", os.path.basename(rec["module_copy"]))
    shutil.copy2(rec["module_copy"], mod)
    if sha(mod) != rec["module_sha256"]:
        raise SystemExit("copied module differs from its receipt")
    json.dump({"build_receipt": os.path.abspath(sys.argv[1]), "module_sha256": rec["module_sha256"],
               "source_map_sha256": rec["source_map_sha256"]},
              open(os.path.join(dest, "ENG8H_PKG.json"), "w"), indent=1)
    print(dest)


if __name__ == "__main__":
    main()
