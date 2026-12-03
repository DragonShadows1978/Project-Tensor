"""Check candidate content receipts against completed r7 arms."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import BadZipFile, ZipFile


def read(path):
    return json.loads(path.read_text())


def copy_content(data):
    assert data["records"] and data["pointers"]
    for pointer in data["pointers"]:
        del pointer["base"]
    return data


def extract(path, step):
    if path.suffix == ".npz":
        # NumPy NPZ (van der Walt et al., 2011), hashed by array member as in A9.5.
        with ZipFile(path) as archive:
            names = archive.namelist()
            assert names and len(names) == len(set(names)) and all(name.endswith(".npy") for name in names)
            return {name: hashlib.sha256(archive.read(name)).hexdigest() for name in names}
    data = read(path)
    if step == "copy":
        return copy_content(data)
    if step == "speed":
        return data["token_sha256"]
    if path.name == "reference.json":
        del data["arms_sha256"]
        assert data["token_sha256"]
    if path.name == "result.json":
        assert data["reference_sha256"] and data["candidate_sha256"]
    return data


def expected(line, step, before):
    if step == "append-rows":
        status = read(before / "exit.json")
        assert status["exit"] == 0
        return [Path(f"{build}-{name}") for build, _ in status["arms"] for name in ("append.json", "rows.npz")]
    if step == "copy-memory":
        assert read(before / "memory.json")["outcome"] == "cudaMallocAsync failed: out of memory"
        return []
    if step.startswith("logit-"):
        kind = "logits_speed" if step == "logit-cell" else "logits"
        model, size = line["key"].split("/")
        name = {"q17": "Qwen3-1.7B", "q4": "Qwen3-4B"}[model]
        leaf = f"S{size}" if step == "logit-cell" else f"w{size}"
        folder = Path("gpu") / kind / name / leaf
        return [Path("B-logit-input.json"), Path("P-logit-input.json"), Path("P-logit-appends.json"),
                folder / "reference.json", folder / "result.json"]

    files = sorted(path.relative_to(before) for path in before.glob(
        "*-copy.json" if step == "copy" else "*-block.json"))
    receipt = before / "exit.json"
    if receipt.is_file():
        status = read(receipt)
        arms = status["arms"]
        if status["exit"] != 0 and line["key"].split("/")[:2] == ["q17", "32768"]:
            oom_arm = next(i for i, (_, role) in enumerate(arms) if role == "SP-tk8")
            build, role = arms[oom_arm]
            if (before / f"{build}-{role}.log").read_text().rstrip().endswith("failed: out of memory"):
                arms = arms[:oom_arm]
        elif status["exit"] != 0:
            arms = []
        files = sorted(set(files) | {Path(f"{build}-{role}-copy.json" if step == "copy" else f"{role}-block.json")
                                    for build, role in arms})
    return files


def digest(content):
    # NIST FIPS 180-4 (2015) SHA-256, on canonical Python JSON content.
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/apa_ds1port_impl/STAGED_MANIFEST.json"))
    parser.add_argument("--r7", type=Path, default=Path("artifacts/apa_ds1port_impl/gpu"))
    parser.add_argument("--candidate", type=Path, default=Path("artifacts/apa_ds1port_impl/gpu"))
    parser.add_argument("--candidate-suffix", choices=("r7", "r8", "r9", "r10"))
    args = parser.parse_args()
    manifest = read(args.manifest)
    if "a12" in manifest and args.candidate_suffix in (None, "r7", "r10"):
        suffix = args.candidate_suffix or "r10"
        labels = manifest["a12"]["content_lines"]
    else:
        suffix = args.candidate_suffix or ("r9" if "a11" in manifest else "r8")
        labels = (manifest["a11"]["content_lines"] if "a11" in manifest and suffix != "r8"
                  else manifest["a9"]["f_content_lines"])
    assert labels and manifest["a9"]["alternative"] == "C"
    rows = []
    empty = []
    for label in labels:
        line = manifest["lines"][label]
        before = args.r7 / f"{label}-r7"
        after = args.candidate / f"{label}-{suffix}"
        try:
            paths = expected(line, line["step"], before)
            if not paths:
                empty.append(label)
            for name in paths:
                a = digest(extract(before / name, line["step"]))
                b = digest(extract(after / name, line["step"]))
                rows.append(dict(line=label, receipt=str(name), r7=a, candidate=b, equal=a == b))
        except (OSError, ValueError, KeyError, TypeError, AssertionError, BadZipFile) as error:
            rows.append(dict(line=label, equal=False, error=f"{type(error).__name__}: {error}"))
    summary = dict(comparisons=len(rows), lines_without_completed_arms=empty, receipts=rows)
    print(json.dumps(summary, indent=1))
    return 0 if rows and all(row["equal"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
