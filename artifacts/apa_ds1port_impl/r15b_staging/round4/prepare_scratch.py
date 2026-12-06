import argparse
import json
import shutil
from pathlib import Path

from check_candidate import digest

ART = Path("artifacts/apa_ds1port_impl")


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("live", type=Path)
    parser.add_argument("scratch_root", type=Path)
    args = parser.parse_args()

    output = Path(__file__).resolve().parent
    staging = output.parent
    payload = staging / "payload"
    root = args.scratch_root
    root.mkdir()
    manifest = read(payload / ART / "STAGED_MANIFEST.json")
    sources = read(payload / ART / "G0_SOURCES.json")

    # DS1PORT check_seal (Project-Tensor, 2026) defines the closure. Copy relative paths and preserve the sealed absolute input.
    payload_pins = {
        Path(path): expected
        for expected, path in (line.split(maxsplit=1) for line in (staging / "APPLIED.sha256").read_text().splitlines())
    }
    pins = dict(payload_pins)
    pins.update({ART / name: expected for name, expected in manifest["cpu_receipts"].items()})
    pins.update({Path(name): expected for name, expected in manifest["scripts"].items()})
    pins.update({Path(name): expected for name, expected in manifest["inputs"].items()})
    pins.update({Path(name): expected for name, expected in sources["auxiliary"].items()})
    pins[ART / sources["patch_file"]] = sources["patch"]
    for build in sources["builds"].values():
        record_path = ART / build["source_receipt"]
        record = read((payload if record_path in payload_pins else args.live) / record_path)
        module = Path(record["module"])
        pins[module] = build["module"]
        pins.update({module.parents[2] / name: expected for name, expected in record["source_sha256"].items()})

    assert all(pins[path] == expected for path, expected in payload_pins.items())
    with (output / "SCRATCH_COPY.jsonl").open("x") as receipt:
        for relative, expected in sorted(pins.items()):
            if relative.is_absolute():
                source = destination = relative
            else:
                source = (payload if relative in payload_pins else args.live) / relative
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
            observed = digest(destination)
            receipt.write(json.dumps({
                "path": str(relative), "source": str(source), "destination": str(destination),
                "expected": expected, "observed": observed,
            }) + "\n")
            assert observed == expected, destination

    print(f"Prepared {root}: {len(pins)} checked paths, including {len(payload_pins)} payload files")


if __name__ == "__main__":
    main()
