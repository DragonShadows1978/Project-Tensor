"""ENG8-A source tree for a build arm: `git archive <commit> <paths>` into <dest>, then (arm E only) every tracked file
under <paths> that differs from the commit and every new untracked file there copied from the worktree.

Usage (worktree root): python3 -B -P scripts/eng8a_tree.py <commit> <dest> <E|B> <path> [<path> ...]
Writes <dest>/ENG8A_TREE.json: the overlaid files with sha256. Refuses if <dest> exists.

Prior art: git archive plus an overlay (ENG3/ENG5 E_src copies, this repo). No other prior art known to me.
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
SKIP = ("tensor_cuda/build-", "artifacts/mx7brev2/")


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, check=True).stdout


def main():
    commit, dest, arm, paths = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3], sys.argv[4:]
    os.makedirs(dest)
    tarfile.open(fileobj=io.BytesIO(git("archive", commit, *paths))).extractall(dest, filter="data")
    over = []
    if arm == "E":
        changed = git("diff", "--name-only", commit, "--", *paths).decode().split()
        new = git("ls-files", "--others", "--exclude-standard", "--", *paths).decode().split()
        for rel in sorted(set(changed) | set(new)):
            if rel.startswith(SKIP) or "__pycache__" in rel:
                continue
            src, dst = os.path.join(ROOT, rel), os.path.join(dest, rel)
            if not os.path.exists(src):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
            over.append({"path": rel, "sha256": hashlib.sha256(open(dst, "rb").read()).hexdigest()})
    json.dump({"commit": commit, "arm": arm, "paths": paths, "overlaid": over}, open(os.path.join(dest, "ENG8A_TREE.json"), "w"),
              indent=1)
    print(arm, dest, "overlaid", len(over))


if __name__ == "__main__":
    main()
