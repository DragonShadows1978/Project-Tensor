import argparse
from functools import partial
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

ART = Path("artifacts/apa_ds1port_impl")
SCORER = Path("scripts/apa_ds1port_score.py")
DEVICE = "NVIDIA GeForce RTX 4070 SUPER (synthetic)"
GEOMETRY = {
    "q17": {"NL": 28, "H": 16, "KVH": 8, "D": 128},
    "q4": {"NL": 36, "H": 32, "KVH": 8, "D": 128},
}
SPEED_CELLS = (
    ("q17", 2048), ("q17", 8192), ("q17", 32768), ("q4", 2048), ("q4", 8192),
)
SPEED_TIMES = {"FLASH": 2.0, "SP": 3.0, "SP-tk8": 2.5}
SPEED_MODE = """import json
from pathlib import Path
import sys
from apa_ds1port_score import score

print(json.dumps(score(Path(sys.argv[1]), suffix="-r15")))
"""


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def fixture_folder(fixture, line):
    name = Path(line["out"]).name
    assert name.endswith("-r15") and line["expected_live"] == 0
    return fixture / name


def tri_blocks(fixture, manifest, builds, *, promotion):
    # DS1PORT A14r2 and A15 G8 (2026) supply the tri schema and arm schedule.
    # The fixture uses binary-exact times and swaps adjacent P times within each cell.
    registration = manifest["compact_timing"]
    orders = registration["tri_arm_orders"]
    count = registration["tri_blocks"]
    assert count == 36 and len(registration["repeats"]) == 10
    assert len(orders) == 6
    arms = (("P", ""),) if promotion else (("B", "A1"), ("B", "A2"))
    expected_blocks = {}
    for cell_index, (cell, repeats) in enumerate(registration["repeats"].items()):
        entry, model, length = cell.split("/")
        blocks = []
        for block in range(1, count + 1):
            label = f"compact-tri-{cell.replace('/', '-')}-{block:02d}"
            folder = fixture_folder(fixture, manifest["lines"][label])
            if not promotion:
                folder.mkdir()
                write(folder / "exit.json", {
                    "line": label, "exit": 0, "arms": orders[(block - 1) % len(orders)],
                })
            b_time = 1.0 + cell_index + block / 64
            adjacent_block = block + (1 if block % 2 else -1)
            p_time = 1.0 + cell_index + adjacent_block / 64
            block_times = [b_time, b_time, p_time] if promotion else [b_time, b_time]
            blocks.append(block_times)
            for arm_index, (build, role) in enumerate(arms):
                name = "-".join(filter(None, (build, role, "compact-block.json")))
                time = p_time if promotion else b_time
                sub_loops = registration["sub_loops"]
                write(folder / name, {
                    "entry": entry, "model": model, "length": int(length), "block": block,
                    "geometry": GEOMETRY[model], "input_sha256": hashlib.sha256(cell.encode()).hexdigest(),
                    "device": DEVICE, "module": builds[build]["module"], "role": role,
                    "pid": 1000 + cell_index * 108 + (block - 1) * 3 + (2 if promotion else arm_index),
                    "steps": repeats, "warmup": repeats, "warmup_calls": repeats,
                    "warmup_ms": registration["warmup_min_ms"],
                    "sub_ms": [time * repeats / sub_loops] * sub_loops, "ms_per_call": time,
                })
        expected_blocks[cell] = blocks
    return expected_blocks


def speed_blocks(fixture, manifest):
    # DS1PORT A15 G8 (2026) supplies the one-cell test. Use the sealed FLASH/SP/SP-tk8 schedule.
    model, length = SPEED_CELLS[0]
    permutations = list(itertools.permutations(SPEED_TIMES))
    token_sha256 = hashlib.sha256(b"A15 round 4 synthetic speed tokens").hexdigest()
    for block in range(1, 13):
        label = f"speed-{model}-{length}-{block:02d}"
        folder = fixture_folder(fixture, manifest["lines"][label])
        folder.mkdir()
        roles = permutations[(block - 1) % len(permutations)]
        write(folder / "exit.json", {
            "line": label, "exit": 0, "arms": [
                ["B" if role == "FLASH" else "P", role] for role in roles
            ],
        })
        for role, ms_per_token in SPEED_TIMES.items():
            write(folder / f"{role}-block.json", {
                "steps": 64, "warmup": 8, "attention_ms": [ms_per_token / 2] * 32,
                "token_sha256": token_sha256, "device": DEVICE, "ms_per_token": ms_per_token,
            })


def invoke(root, receipt, name, arguments):
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(root / "scripts"),
    )
    env.pop("PYTHONOPTIMIZE", None)
    command = [sys.executable, "-B", "-P", *map(str, arguments)]
    result = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True, timeout=300)
    receipt["runs"][name] = {
        "argv": command, "exit": result.returncode, "stdout": result.stdout, "stderr": result.stderr,
    }
    if result.returncode != 0:
        raise RuntimeError(f"{name} exited {result.returncode}: {result.stderr}")
    return result


def check_tri(results, expected, ratio_key):
    assert results.keys() == expected.keys()
    for cell, blocks in expected.items():
        score = results[cell]
        assert score["status"] == "pass" and score[ratio_key] == 1.0, (cell, score)
        assert score["blocks"] == blocks, cell


def check_speed(results):
    scored = f"{SPEED_CELLS[0][0]}/{SPEED_CELLS[0][1]}"
    assert set(results) == {f"{model}/{length}" for model, length in SPEED_CELLS}
    active = results[scored]
    assert active["status"] == "pass" and active["roles"] == list(SPEED_TIMES), active
    assert active["ratios"] == active["upper95"] == [1.5, 1.25], active
    for model, length in SPEED_CELLS[1:]:
        cell = f"{model}/{length}"
        assert results[cell] == {
            "status": "unscored",
            "missing": [f"speed-{model}-{length}-{block:02d}-r15" for block in range(1, 13)],
        }, cell


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = Path(__file__).resolve().parent
    fixture = root / ART / "g8_fixture"
    manifest = read(root / ART / "STAGED_MANIFEST.json")
    builds = read(root / ART / "G0_SOURCES.json")["builds"]
    receipt = {
        "gate": "G8", "pass": False, "evidence_class": "synthetic scorer test",
        "cwd": str(root), "fixture": str(fixture), "fixture_generator": Path(__file__).name,
        "scorer_sha256": hashlib.sha256((root / SCORER).read_bytes()).hexdigest(),
        "tri_module_sha256": {arm: builds[arm]["module"] for arm in ("B", "P")},
        "speed_suffix": "-r15", "speed_reads_module_digest": False, "runs": {},
    }
    run = partial(invoke, root, receipt)
    try:
        fixture.mkdir()
        null_out = root / "g8-null-output"
        expected_null = tri_blocks(fixture, manifest, builds, promotion=False)
        receipt["fixture_counts_before_null"] = {
            "tri_cells": len(expected_null), "tri_blocks": sum(map(len, expected_null.values())),
            "p_records": len(list(fixture.glob("*/P-compact-block.json"))),
        }
        assert receipt["fixture_counts_before_null"]["p_records"] == 0
        run("tri_null", [SCORER, fixture, null_out, "--compact-tri-null"])
        receipt["tri_null"] = read(null_out / "compact-tri-null.json")
        check_tri(receipt["tri_null"], expected_null, "ratio_A2_A1")

        tri_out = root / "g8-tri-output"
        expected_tri = tri_blocks(fixture, manifest, builds, promotion=True)
        run("tri_pb", [SCORER, fixture, tri_out, "--compact-tri"])
        receipt["tri_pb"] = read(tri_out / "compact-tri.json")
        check_tri(receipt["tri_pb"], expected_tri, "ratio_P_B")
        receipt["tri_p_records_scored"] = sum(map(len, expected_tri.values()))

        speed_blocks(fixture, manifest)
        speed = run("speed", ["-c", SPEED_MODE, fixture])
        receipt["speed"] = json.loads(speed.stdout)
        check_speed(receipt["speed"])
        receipt["pass"] = True
    except Exception as error:
        receipt["failure"] = repr(error)
        raise
    finally:
        write(output / "G8_SCORER_SYNTH.json", receipt)

    print("G8 PASS: 10 tri-null cells, 10 P/B cells, 360 P records, "
          "and one 12-block speed cell with SP/flash 1.500")


if __name__ == "__main__":
    main()
