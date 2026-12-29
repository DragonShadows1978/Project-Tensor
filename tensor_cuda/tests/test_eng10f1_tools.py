"""ENG10-F1 step ticket and single-ID suite rows."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
LINE = "f1_E_signal3_r1"
LAUNCH = "python3 -B -P scripts/eng10_gpu_line.py run " + LINE
PY = [sys.executable, "-B", "-P"]


# Stand-in executables first on PATH (POSIX execvp, 1988).
@pytest.fixture
def step(tmp_path):
    poison = tmp_path / "poison/tensor_cuda"
    poison.mkdir(parents=True)
    (poison / "__init__.py").write_text("import sys\nprint('POISONED IMPORT', file=sys.stderr)\nraise ImportError\n")
    shim = tmp_path / "bin/forge-gpu-lease-check"
    shim.parent.mkdir()

    def run(lease_rc, ticket=None, argv=("scripts/eng10_gpu_step.py", LINE)):
        shim.write_text(f"#!/bin/sh\necho LEASE CHECKED >&2\nexit {lease_rc}\n")
        shim.chmod(0o755)
        env = {k: v for k, v in os.environ.items() if k != "ENG10_PREFLIGHT"}
        env.update(PATH=f"{shim.parent}:{env['PATH']}", PYTHONPATH=str(poison.parent))
        if ticket is not None:
            env["ENG10_PREFLIGHT"] = str(ticket)
        p = subprocess.run([*PY, *argv], cwd=SCRIPTS.parent, env=env, capture_output=True, text=True, timeout=120)
        assert "POISONED IMPORT" not in p.stderr, "the step imported the engine"
        return p
    return run


def refusal(p, reason):
    message, = [s for s in p.stderr.splitlines() if s != "LEASE CHECKED"]
    return p.returncode == 1 and message.endswith(LAUNCH) and f"no valid ENG10_PREFLIGHT ticket ({reason})" in message


def test_step_without_ticket_refuses(step):
    p = step(0)
    assert refusal(p, "not set"), p.stderr
    assert p.stderr.startswith("LEASE CHECKED\n")


def test_step_checks_the_lease_first(step):
    p = step(1)
    assert p.returncode == 3 and p.stderr == "LEASE CHECKED\n"


# The bad tickets sit under a stand-in for the staging root.
@pytest.mark.parametrize("name,content,reason", [
    ("other.json", "{}", "not a lead preflight path"), ("preflight.json", None, "FileNotFoundError"),
    ("preflight.json", "{", "JSONDecodeError"), ("preflight.json", "[]", "not for this line"),
    ("preflight.json", json.dumps(dict(line="g2")), "not for this line")],
    ids=["name", "absent", "truncated", "list", "other_line"])
def test_step_with_invalid_ticket_refuses(step, tmp_path, name, content, reason):
    if content is not None:
        (tmp_path / name).write_text(content)
    code = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import eng10_common as ec; "
            "ec.TMP = Path(sys.argv[2]).resolve(); import eng10_gpu_step as s; s.main(sys.argv[3])")
    p = step(0, tmp_path / name, ("-c", code, str(SCRIPTS), str(tmp_path), LINE))
    assert refusal(p, reason), p.stderr


SUITE = """
import json, sys
sys.path.insert(0, sys.argv[1])
import eng10_suite as suite
import pytest
target, only = sys.argv[2:]
log = suite.PerID()
rc = int(pytest.main(["-q", "-p", "no:cacheprovider", "--rootdir", ".", only or target], plugins=[log]))
print("SUITE " + json.dumps([suite.completed(rc, log, [only or target], only or None), log.ids]))
"""


@pytest.mark.parametrize("only,complete,ids", [
    ("test_toy.py::test_one[1]", True, {"test_toy.py::test_one[1]": "passed"}),
    ("test_toy.py::test_absent", False, {}),
    ("test_toy.py::test_one", False, {"test_toy.py::test_one[1]": "passed", "test_toy.py::test_one[2]": "passed"}),
    ("", True, {"test_toy.py::test_one[1]": "passed", "test_toy.py::test_one[2]": "passed",
                "test_toy.py::test_two": "failed"})], ids=["one", "missing", "not_an_id", "whole_file"])
def test_suite_completeness(tmp_path, only, complete, ids):
    (tmp_path / "test_toy.py").write_text(
        "import pytest\n@pytest.mark.parametrize('n', [1, 2])\ndef test_one(n):\n    pass\n"
        "def test_two():\n    assert False\n")
    p = subprocess.run([*PY, "-c", SUITE, str(SCRIPTS), "test_toy.py", only], cwd=tmp_path, capture_output=True,
                       text=True, timeout=120)
    result, = [s for s in p.stdout.splitlines() if s.startswith("SUITE ")]
    assert json.loads(result[6:]) == [complete, ids], p.stdout + p.stderr
