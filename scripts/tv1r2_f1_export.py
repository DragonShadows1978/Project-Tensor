"""Export a commit with git archive, optionally apply a patch, and install declared build products."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
PRODUCTS = ROOT / "artifacts/tv1r2/f1/PRODUCTS_F1.json"


def digest(path):
    path = Path(path)
    if path.is_dir():
        lines = "".join(f"{p.relative_to(path)} {digest(p)}\n" for p in sorted(path.rglob("*")) if p.is_file())
        return hashlib.sha256(lines.encode()).hexdigest()
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def tracked(dest):
    names = []
    for base, dirs, files in os.walk(dest):
        names.extend(os.path.relpath(os.path.join(base, name), dest) for name in files)
    return sorted(names)


# Prior art: hermetic test inputs (Bazel sandboxed tests, 2015); git archive as the clean tree.
def make(commit, dest, patch, arm):
    dest = Path(dest)
    if dest.exists():
        raise SystemExit(f"TV1R2F1 export exists {dest}")
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", commit], capture_output=True, text=True,
                         check=True).stdout.strip()
    dest.mkdir(parents=True)
    archive = subprocess.Popen(["git", "-C", str(ROOT), "archive", sha], stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(dest)], stdin=archive.stdout, check=True)
    if archive.wait():
        raise SystemExit("TV1R2F1 git archive failed")
    record = dict(commit=sha, export=str(dest), patch=None, products={})
    if patch:
        with open(patch, "rb") as stream:
            applied = subprocess.run(["patch", "-p1", "--no-backup-if-mismatch", "-d", str(dest)], stdin=stream,
                                     capture_output=True, text=True)
        if applied.returncode:
            raise SystemExit(applied.stdout + applied.stderr)
        record["patch"] = dict(path=str(patch), sha256=digest(patch), output=applied.stdout)
    record["tree"] = tracked(dest)
    for name, spec in json.loads(PRODUCTS.read_text())[arm].items():
        source = ROOT / spec["source"]
        if digest(source) != spec["sha256"]:
            raise SystemExit(f"TV1R2F1 product SHA-256 mismatch {name}")
        target = Path(spec["target"]) if Path(spec["target"]).is_absolute() else dest / spec["target"]
        if target.exists() and Path(spec["target"]).is_absolute():
            if digest(target) != spec["sha256"]:
                raise SystemExit(f"TV1R2F1 product target differs {target}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise SystemExit(f"TV1R2F1 product would overwrite a tracked file {target}")
            if source.is_dir():
                shutil.copytree(source, target)
            else:
                shutil.copy2(source, target)
        record["products"][name] = dict(target=str(target), sha256=spec["sha256"], source=spec["source"])
    with open(f"{dest}.export.json", "x") as file:
        json.dump(record, file, indent=2)
        file.write("\n")
    print(json.dumps({k: v for k, v in record.items() if k != "tree"}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("commit")
    parser.add_argument("dest")
    parser.add_argument("--patch")
    parser.add_argument("--arm", choices=("before", "after"), required=True)
    args = parser.parse_args()
    return make(args.commit, args.dest, args.patch, args.arm)


if __name__ == "__main__":
    raise SystemExit(main())
