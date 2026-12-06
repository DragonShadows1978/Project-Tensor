#!/bin/bash
set -euo pipefail
root=$PWD
receipts=$root/artifacts/ds1t1
scratch=/tmp/ds1t1_scratch
tree=$scratch/after
head=$(git --no-optional-locks rev-parse HEAD)
test "$head" = "$(sed -n '3p' "$receipts/START.log")"
mkdir "$tree"
git --no-optional-locks archive --format=tar "$head" > "$scratch/HEAD.tar"
tar -xf "$scratch/HEAD.tar" -C "$tree"
for file in tensor_cuda/tests/test_apa_ds1_pitched.py tensor_cuda/tests/test_apa_p1f1_cpu.py; do
    cp -- "$root/$file" "$tree/$file"
done
tar --sort=name --format=gnu --mtime=@0 --numeric-owner --owner=0 --group=0 -cf "$scratch/after-source.tar" -C "$tree" .
sha256sum "$scratch/HEAD.tar" "$scratch/after-source.tar" "$receipts/TESTS.diff" \
    "$tree/tensor_cuda/tests/test_apa_ds1_pitched.py" "$tree/tensor_cuda/tests/test_apa_p1f1_cpu.py"
python3 -B - "$root" "$tree" "$head" <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
import sys

root, tree = map(Path, sys.argv[1:3])
commit = sys.argv[3]
receipts = root / "artifacts/ds1t1"
promotion = json.loads((root / "artifacts/ds1merge/PRODUCTS.json").read_text())["after"]

def sha(p):
    if p.is_dir():
        manifest = "".join(f"{f.relative_to(p)} {sha(f)}\n" for f in sorted(p.rglob("*")) if f.is_file())
        return hashlib.sha256(manifest.encode()).hexdigest()
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

for key, product in promotion.items():
    source = root / product["source"]
    target = tree / product["target"]
    assert sha(source) == product["sha256"], source
    assert not target.exists(), target
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        shutil.copyfile(source, target)
    assert sha(target) == product["sha256"], target
    print(key, product["sha256"], source, target)

metadata = {
    "commit": commit,
    "export": str(tree),
    "patch": {"sha256": sha(receipts / "TESTS.diff")},
    "source_archive_sha256": sha(tree.parent / "after-source.tar"),
    "driver_sha256": sha(tree / "scripts/tv1r2_suite.py"),
    "products": promotion,
}
for path in (Path(str(tree) + ".export.json"), receipts / "EXPORT_AFTER.json"):
    with path.open("x") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")
PY
printf '%s\n' '104f1fd90b42de526823e7bcd8bd187072107cf8f4ab93c184186430fd264bfd  artifacts/ds1merge/r2/CPU_BEFORE.json' \
    '84e597d05fc03f1b3071482cc9ea2b1c9cec4b5f3879666cb4cf148f50f528ce  /tmp/ds1t1_scratch/after/artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json' \
    | sha256sum -c
