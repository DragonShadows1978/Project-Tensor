import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from check_candidate import PINS, digest

MANIFEST = Path("artifacts/apa_ds1port_impl/STAGED_MANIFEST.json")
EXPECTED_STEPS = {
    "status": 1, "identity": 1, "distinct": 1, "prefix": 1, "recovery": 1,
    "append-rows": 1, "compact": 1, "logit-cell": 5, "logit-window": 20, "copy": 5,
    "copy-memory": 1, "sptk8-memory": 4, "speed": 60, "compact-timing": 360,
}
PREFIX = "forge-gpu-run: DRY RUN "


def argument(argv, option):
    return argv[argv.index(option) + 1]


def selected_lines(root):
    path = root / MANIFEST
    assert digest(path) == PINS[path.name], path
    manifest = json.loads(path.read_text())
    # A15 and R4.3 (Project-Tensor, 2026) supply the suffix and exact step census.
    selected = {
        label: line for label, line in manifest["lines"].items() if line["out"].endswith("-r15")
    }
    assert len(selected) == 462 and Counter(line["step"] for line in selected.values()) == EXPECTED_STEPS
    assert len({line["out"] for line in selected.values()}) == len(selected)
    for label, line in selected.items():
        argv = line["argv"]
        assert argv[0] == "forge-gpu-run" and line["expected_dry"] == 78, label
        assert argument(argv[argv.index("--") + 1:], "--out") == line["out"], label
        assert not (line["mutant"] or line.get("not_runnable") or line.get("live_blocker")), label
        if line["step"] == "compact-timing":
            assert line["key"].endswith("/tri"), label
    return selected


def dry_run(label, line, root, env, tool):
    # System-Claude GW3/L79 (2026) supplies the exit-78 JSON contract before lease or worker launch.
    argv = line["argv"]
    result = subprocess.run(argv, cwd=root, env=env, text=True, capture_output=True, timeout=30)
    record = {
        "line": label, "step": line["step"], "argv": argv, "command": shlex.join(argv), "tool": tool,
        "expected_exit": line["expected_dry"], "exit": result.returncode,
        "stdout": result.stdout, "stderr": result.stderr, "passed": False,
    }
    output = result.stdout.splitlines()
    if len(output) != 1 or not output[0].startswith(PREFIX):
        return record
    try:
        reported = json.loads(output[0][len(PREFIX):])
    except json.JSONDecodeError:
        return record
    expected_command = argv[argv.index("--") + 1:]
    record.update({
        "reported_argv": reported.get("argv"), "reported": reported,
        "passed": (
            result.returncode == line["expected_dry"] == 78
            and reported.get("argv") == expected_command
            and reported.get("label") == argument(argv, "--label")
            and reported.get("min") == float(argument(argv, "--min"))
            and reported.get("max") == float(argument(argv, "--max"))
        ),
    })
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = Path(__file__).resolve().parent
    tool = shutil.which("forge-gpu-run")
    assert tool is not None
    selected = selected_lines(root)
    env = dict(
        os.environ, FORGE_GPU_DRY_RUN="1", CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
        FORGE_GPU_RUN_LOG=str(root.parent / "forge-gpu-run.log"),
    )
    summary = {
        "gate": "dry runs", "pass": False, "cwd": str(root), "tool": tool,
        "environment": {"FORGE_GPU_DRY_RUN": "1", "CUDA_VISIBLE_DEVICES": ""},
        "expected": len(selected), "passed": 0,
    }
    exits = Counter()
    steps = Counter()
    window_states = Counter()
    would_start = Counter()
    try:
        with (output / "DRY_RUNS.jsonl").open("x") as stream:
            for label, line in selected.items():
                try:
                    record = dry_run(label, line, root, env, tool)
                except (OSError, subprocess.TimeoutExpired) as error:
                    summary["failed_line"] = label
                    raise RuntimeError(f"{label}: {error}") from error
                stream.write(json.dumps(record) + "\n")
                exits[record["exit"]] += 1
                if not record["passed"]:
                    summary["failed_line"] = label
                    raise RuntimeError(f"{label}: exit {record['exit']}, "
                                       f"stdout={record['stdout']!r}, stderr={record['stderr']!r}")
                summary["passed"] += 1
                steps[record["step"]] += 1
                window_states[record["reported"]["state"]] += 1
                would_start[str(record["reported"]["would_start"]).lower()] += 1
        summary["pass"] = summary["passed"] == 462
    except Exception as error:
        summary["failure"] = repr(error)
        raise
    finally:
        summary.update({"exits": exits, "steps": steps, "window_states": window_states,
                        "would_start": would_start})
        with (output / "DRY_RUNS_SUMMARY.json").open("x") as stream:
            json.dump(summary, stream, indent=2)
            stream.write("\n")

    print(f"Dry runs PASS: {summary['passed']}/{len(selected)} exit 78 with exact sealed argv")


if __name__ == "__main__":
    sys.exit(main())
