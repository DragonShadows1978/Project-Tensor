"""ENG8A-F5 copy of scripts/eng8af4_tree.py (receipt paths moved to artifacts/eng8a_f5, ENG8AF5_TREE.json; pkg takes an optional --receipts <dir> for the hooked and mutant builds). ENG8A-F4 copy of scripts/eng8af3_tree.py (receipt paths moved to artifacts/eng8a_f4, ENG8AF4_TREE.json). ENG8A-F3 copy of scripts/eng8af2_tree.py (receipt paths moved to artifacts/eng8a_f3, ENG8AF3_TREE.json). ENG8A-F2 copy of scripts/eng8af1_tree.py (receipt paths moved to artifacts/eng8a_f2). ENG8A-F1 Build source tree and package.

  python3 -B -P scripts/eng8af1_tree.py tree <commit> <dest>      git archive <commit> tensor_cuda, then every tracked file
                                                                 under tensor_cuda/ that differs from <commit> and every
                                                                 untracked one there copied from the worktree
                                                                 (build-* dirs and caches skipped); <dest>/ENG8AF5_TREE.json
  python3 -B -P scripts/eng8af1_tree.py pkg <arm> <src> <pkgdir>  <src>/tensor_cuda/tensor_cuda/*.py (+ quantization/) and
                                                                 the arm's receipted module -> <pkgdir>/tensor_cuda
Refuses if the destination exists. Module sha256 must equal artifacts/eng8a_f4/build/BUILD_<arm>.json.

Prior art: git archive plus an overlay (ENG3/ENG5/ENG8-A E_src copies and scripts/eng8a_tree.py, this repo). No other
prior art known to me.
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
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
SKIP = ("tensor_cuda/build-",)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, check=True).stdout


def tree(commit, dest):
    os.makedirs(dest)
    tarfile.open(fileobj=io.BytesIO(git("archive", commit, "tensor_cuda"))).extractall(dest, filter="data")
    changed = git("diff", "--name-only", commit, "--", "tensor_cuda").decode().split()
    new = git("ls-files", "--others", "--exclude-standard", "--", "tensor_cuda").decode().split()
    over = []
    for rel in sorted(set(changed) | set(new)):
        if rel.startswith(SKIP) or "__pycache__" in rel or not os.path.exists(os.path.join(ROOT, rel)):
            continue
        dst = os.path.join(dest, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(ROOT, rel), dst)
        over.append({"path": rel, "sha256": sha(dst)})
    json.dump({"commit": commit, "overlaid": over}, open(os.path.join(dest, "ENG8AF5_TREE.json"), "w"), indent=1)
    print("tree", dest, "overlaid", [o["path"] for o in over])


def pkg(arm, src, dest, receipts="artifacts/eng8a_f5/build"):
    rec = json.load(open(os.path.join(ROOT, receipts, f"BUILD_{arm}.json")))
    if sha(rec["module_copy"]) != rec["module_sha256"]:
        raise SystemExit("REFUSED: module copy differs from its build receipt")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    out = os.path.join(dest, "tensor_cuda")
    shutil.copytree(os.path.join(src, "tensor_cuda", "tensor_cuda"), out,
                    ignore=shutil.ignore_patterns("*.so", "__pycache__", "*.pyc"))
    shutil.copyfile(rec["module_copy"], os.path.join(out, SO))
    files = {os.path.relpath(os.path.join(d, n), out): sha(os.path.join(d, n))
             for d, _, ns in os.walk(out) for n in sorted(ns)}
    json.dump({"arm": arm, "module_sha256": rec["module_sha256"], "files": files},
              open(os.path.join(ROOT, receipts, f"PKG_{arm}.json"), "w"), indent=1)
    print("pkg", out, rec["module_sha256"])


if __name__ == "__main__":
    if sys.argv[1] == "tree":
        tree(sys.argv[2], os.path.abspath(sys.argv[3]))
    else:
        pkg(sys.argv[2], os.path.abspath(sys.argv[3]), os.path.abspath(sys.argv[4]),
            sys.argv[sys.argv.index("--receipts") + 1] if "--receipts" in sys.argv else "artifacts/eng8a_f5/build")
