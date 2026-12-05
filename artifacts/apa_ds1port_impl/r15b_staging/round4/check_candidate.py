import hashlib
import json
import sys
from pathlib import Path

# SHA-256 is from NIST FIPS 180-4 (2015). A15 R3.1/R4.1 specifies the pins and payload comparison.
PINS = {
    "STAGED_MANIFEST.json": "94f51906cefa5a47124a1f8c587b358a3c50fb6ff8e3ed9ce2a20967ee5f4dcc",
    "APPLIED.sha256": "353bd352283bd5f80bcd0d7d7085598b787e2a3e3732e752f91504b793d9f55c",
}


def digest(path):
    if path.is_symlink() or not path.is_file():
        return None
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(path, expected):
    observed = digest(path)
    return {"path": str(path), "expected": expected, "observed": observed,
            "match": observed == expected}


def check(staging):
    pins = [compare(staging / name, expected) for name, expected in PINS.items()]
    receipt = {"staging": str(staging), "pins": pins, "pass": False}
    if not all(item["match"] for item in pins):
        return receipt

    payload = staging / "payload"
    entries = [line.split(maxsplit=1) for line in (staging / "APPLIED.sha256").read_text().splitlines()]
    expected_paths = {path for _, path in entries}
    actual_paths = {
        path.relative_to(payload).as_posix()
        for path in payload.rglob("*") if path.is_symlink() or not path.is_dir()
    }
    records = [compare(payload / path, expected) for expected, path in entries]
    receipt.update({
        "payload_count": len(actual_paths),
        "payload_digests": records,
        "missing_paths": sorted(expected_paths - actual_paths),
        "unexpected_paths": sorted(actual_paths - expected_paths),
        "duplicate_paths": len(entries) - len(expected_paths),
    })
    receipt["pass"] = (
        expected_paths == actual_paths and len(entries) == len(expected_paths)
        and all(item["match"] for item in records)
    )
    return receipt


if __name__ == "__main__":
    stage = sys.argv[1]
    destination = Path(__file__).resolve().parent
    receipt = check(destination.parent)
    with (destination / f"R4_1_{stage}.json").open("x") as stream:
        json.dump({"stage": stage, **receipt}, stream, indent=2)
        stream.write("\n")
    print(f"R4.1 {stage} {'PASS' if receipt['pass'] else 'FAIL'} "
          f"({len(receipt['pins'])} pins, {receipt.get('payload_count', 0)} payload files)")
    sys.exit(0 if receipt["pass"] else 1)
