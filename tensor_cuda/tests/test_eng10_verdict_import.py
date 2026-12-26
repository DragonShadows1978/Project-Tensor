"""ENG10 script import coverage."""
import ast
from pathlib import Path
import subprocess
import sys


# ENG9-C L191 (2026), import each driver under isolated path handling.
def test_import():
    directory = Path(__file__).resolve().parents[2] / "scripts"
    paths = sorted(directory.glob("eng10_*.py"))
    required = {"common", "build", "mutants", "suite", "gpu_line", "gpu_step", "gpu_rows",
                "gpu_verdict", "host_proof", "cpu"}
    assert {"eng10_" + name for name in required} <= {p.stem for p in paths}
    for path in paths:
        ast.parse(path.read_bytes(), filename=str(path))
    code = ("import importlib, sys; sys.path.insert(0, sys.argv[1]); "
            "[importlib.import_module(name) for name in sys.argv[2:]]")
    p = subprocess.run([sys.executable, "-B", "-P", "-c", code, str(directory), *(p.stem for p in paths)],
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
