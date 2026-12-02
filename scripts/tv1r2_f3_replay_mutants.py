"""Replay REV3 P10 with the exported G1 scorer and registry."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shlex
import subprocess
import sys


# Prior art: DeMillo, Lipton and Sayward (1978), mutation testing; REV3 P10 (2026), module-level pin.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("export", type=Path)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("version", choices=("F2", "F3"))
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    export = args.export.resolve()
    command = [sys.executable, "-B", "-P", str(export / "scripts/tv1r2_f1_mutants.py"), str(export),
               str(args.scratch.resolve()), str(args.out.resolve()), "--source-root", str(args.source_root.resolve())]
    print("$", shlex.join(command), flush=True)
    code = subprocess.run(command, cwd=export, check=False).returncode
    result = json.loads(args.out.read_bytes())
    rows = [r for r in result["results"] if r["name"] == "lstm-manifest-unpinned"]
    counts = Counter((r["status"], r["exit"], r["outcome"], r["reached"], r["expected_assertion"]) for r in rows)
    print("P10", result["commit"], result["export"], "exit", code, "killed", result["killed"], "/", result["total"])
    print("LSTM", counts)
    expected = ("killed", 4, "failed", True, True) if args.version == "F3" else ("failed-gate", 4, None, False, True)
    assert result["total"] == 49 and result["killed"] == (49 if args.version == "F3" else 37)
    assert code == int(args.version == "F2") and counts == {expected: 12}
    assert all("test_lstm.py:170: in _fixture_cases" in r["trace"] for r in rows)


if __name__ == "__main__":
    main()
