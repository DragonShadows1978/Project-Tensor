"""Export a commit with git archive, optionally apply a patch, and install declared build products."""

import argparse
import hashlib
import json
import os
import re
import stat
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("TV1R2_SOURCE_ROOT", ROOT))
DRIVER = "scripts/tv1r2_suite.py"
NONPACKED = ".tv1-products/nonpacked/_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
PRODUCTS = ROOT / "artifacts/tv1r2/f1/PRODUCTS_F1.json"


def digest(path):
    path = Path(path)
    if path.is_dir():
        lines = "".join(f"{p.relative_to(path)} {digest(p)}\n" for p in sorted(path.rglob("*")) if p.is_file())
        return hashlib.sha256(lines.encode()).hexdigest()
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


# Prior art: Git blob object identity (Git, 2005); F2 verifies the full-index patch postimages.
def expected_files(commit, patch):
    raw = subprocess.check_output(["git", "--no-optional-locks", "-C", str(REPO), "ls-tree", "-rz", commit])
    files = {}
    for entry in raw.split(b"\0")[:-1]:
        header, name = entry.split(b"\t", 1)
        mode, kind, oid = header.decode().split()
        if kind != "blob":
            raise ValueError(f"unsupported tree entry {name!r}")
        files[os.fsdecode(name)] = mode, oid
    if patch:
        for part in re.split(r"^diff --git ", Path(patch).read_text(), flags=re.M)[1:]:
            header = re.match(r"a/(\S+) b/(\S+)\nindex ([0-9a-f]{40})\.\.([0-9a-f]{40}) ([0-7]+)\n", part)
            if not header:
                raise ValueError("expected same-path full-index patch")
            old, new, before, after, mode = header.groups()
            if old != new or files.get(old) != (mode, before):
                raise ValueError(f"wrong patch base {old}")
            files[old] = mode, after
    return files


def check_tree(dest, commit, patch):
    files = expected_files(commit, patch)
    for name, (mode, oid) in files.items():
        path = dest / name
        if not path.exists() and not path.is_symlink():
            raise SystemExit(f"missing tracked file {name}")
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            data = os.fsencode(os.readlink(path))
            actual_mode = "120000"
        elif stat.S_ISREG(info.st_mode):
            data = path.read_bytes()
            actual_mode = "100755" if info.st_mode & 0o111 else "100644"
        else:
            raise SystemExit(f"wrong tracked file type {name}")
        obj = hashlib.sha1(f"blob {len(data)}\0".encode())
        obj.update(data)
        if actual_mode != mode or obj.hexdigest() != oid:
            raise SystemExit(f"tracked blob mismatch {name}")
    return sorted(files)


def product_specs(arm):
    specs = json.loads(PRODUCTS.read_text())[arm]
    if "nonpacked_engine" in specs:
        specs["nonpacked_engine"]["target"] = NONPACKED
    return specs


# Prior art: hermetic test inputs (Bazel sandboxed tests, 2015); git archive as the clean tree.
def make(commit, dest, patch, arm, driver=None):
    dest = Path(dest)
    if dest.exists():
        raise SystemExit(f"TV1R2F1 export exists {dest}")
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", commit], capture_output=True, text=True,
                         check=True).stdout.strip()
    dest.mkdir(parents=True)
    archive = subprocess.Popen(["git", "-C", str(REPO), "archive", sha], stdout=subprocess.PIPE)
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
    record["tree"] = check_tree(dest, sha, patch)
    if arm == "before":
        if not driver or (dest / DRIVER).exists():
            raise SystemExit("baseline requires a separately supplied suite driver")
        shutil.copyfile(driver, dest / DRIVER)
    record["driver_sha256"] = digest(dest / DRIVER)
    for name, spec in product_specs(arm).items():
        source = REPO / spec["source"]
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
    parser.add_argument("--driver", type=Path)
    args = parser.parse_args()
    return make(args.commit, args.dest, args.patch, args.arm, args.driver)


if __name__ == "__main__":
    raise SystemExit(main())
