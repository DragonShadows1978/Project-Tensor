"""ENG10-F2 used-ticket, dlpack hold limit and round verdict rows."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import pytest

TESTS = Path(__file__).resolve().parent
SCRIPTS = TESTS.parents[1] / "scripts"
LINE = "f2_E_signal3_r1"
LAUNCH = "python3 -B -P scripts/eng10_gpu_line.py run " + LINE

STEP = """
import json, os, runpy, sys
from pathlib import Path
scripts, home, line, fault = sys.argv[1:]
sys.path.insert(0, scripts)
import eng10_common as ec
import eng10_gpu_line as lines
import eng10_suite as suite
spec = lines.f2_specs()[line]
ec.TMP = ec.ROOT = Path(home)
suite.ROUNDS[suite.F2]["art"] = ec.TMP / "art"
lines.definition = lambda name: (None, spec)
def preflight(name):
    ec.require(not fault, fault)
    return dict(line=name, modules={}, plan_sha256="0")
lines.preflight = preflight
sys.argv = ["eng10_gpu_step.py", line]
runpy.run_path(os.path.join(scripts, "eng10_gpu_step.py"), run_name="__main__")
"""
WORKER = "import json, sys\nopen(sys.argv[sys.argv.index('--out') + 1], 'x').write(json.dumps({'stub': True}))\n"


# Stand-in executables first on PATH (POSIX execvp, 1988).
@pytest.fixture
def step(tmp_path, record_property):
    home = tmp_path.resolve()
    ticket = home / "lead/preflight.json"
    for path, text in ((home / "poison/tensor_cuda/__init__.py",
                        "import sys\nprint('POISONED IMPORT', file=sys.stderr)\nraise ImportError\n"),
                       (home / "bin/forge-gpu-lease-check", "#!/bin/sh\necho LEASE CHECKED >&2\nexit 0\n"),
                       (home / "scripts/eng10_suite.py", WORKER),
                       (ticket, json.dumps(dict(line=LINE, modules={}, plan_sha256="0")))):
        path.parent.mkdir(parents=True)
        path.write_text(text)
    (home / "bin/forge-gpu-lease-check").chmod(0o755)

    def listing():
        return sorted(os.path.relpath(p, home) for d in ("lead", "art") for p in (home / d).rglob("*") if p.is_file())

    def run(fault=""):
        env = dict(os.environ, PATH=f"{home}/bin:{os.environ['PATH']}", PYTHONPATH=str(home / "poison"),
                   ENG10_PREFLIGHT=str(ticket))
        before = listing()
        p = subprocess.run([sys.executable, "-B", "-P", "-c", STEP, str(SCRIPTS), str(home), LINE, fault],
                           cwd=home, env=env, capture_output=True, text=True, timeout=120)
        seen = dict(rc=p.returncode, stderr=p.stderr.splitlines(), before=before, after=listing())
        record_property("observed", json.dumps(seen).replace(str(home), "TREE"))
        return seen
    run.home = home
    return run


def refusal(seen, reason):
    message = f"eng10_gpu_step: no valid ENG10_PREFLIGHT ticket ({reason}), launch this line with: {LAUNCH}"
    return seen["rc"] == 1 and seen["stderr"] == ["LEASE CHECKED", message] and seen["before"] == seen["after"]


@pytest.mark.parametrize("path,found", [
    ("lead/launch.json", "launch.json"), ("lead/lease_started.json", "lease_started.json"),
    ("lead/RESULT.json", "RESULT.json"), ("lead/data_0.json", "data_0.json"),
    (f"art/gpu/{LINE}/RESULT.json", "a result for this line")],
    ids=["launch", "lease_started", "result", "worker_result", "line_result"])
def test_step_refuses_a_used_ticket(step, path, found):
    (step.home / path).parent.mkdir(parents=True, exist_ok=True)
    (step.home / path).write_text("{}")
    seen = step()
    assert refusal(seen, "already used, found " + found), seen


def test_step_accepts_a_fresh_ticket(step):
    seen = step()
    assert seen["rc"] == 0 and seen["stderr"] == ["LEASE CHECKED"], seen
    assert set(seen["after"]) - set(seen["before"]) == {
        "lead/data_0.json", "lead/lease_started.json", "lead/stderr_0.log", "lead/stdout_0.log",
        f"art/gpu/{LINE}/RESULT.json"}


def test_step_refuses_a_failed_preflight_in_one_line(step):
    seen = step("L103 export\ndrift")
    assert refusal(seen, "preflight L103 export drift"), seen


# LD_PRELOAD interposition (ld.so(8)), as the shims of test_dlpack.py. Answers only the device calls of an empty import.
DEVICE = """
int cudaGetDevice(int* d) { *d = 0; return 0; }
int cudaSetDevice(int d) { return 0; }
int cudaStreamSynchronize(void* s) { return 0; }
"""


def test_stuck_dlpack_hold_reports_its_limit(tmp_path, record_property):
    text = (TESTS / "test_dlpack.py").read_text()
    condition = 'def closed():\n    return C_._dlpack_release_stats()["closing"]\n'
    assert text.count(condition) == 1
    copy = tmp_path / "stuck_dlpack.py"
    copy.write_text(text.replace(condition, "def closed():\n    return False\n"))
    (tmp_path / "device.c").write_text(DEVICE)
    shim = tmp_path / "device.so"
    subprocess.run(["gcc", "-shared", "-fPIC", "-o", str(shim), str(tmp_path / "device.c")], check=True, timeout=60)
    spec = importlib.util.spec_from_file_location(copy.stem, copy)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    start = time.monotonic()
    with pytest.raises((AssertionError, subprocess.TimeoutExpired)) as failure:
        module._run_fix7_core_exit("knob", "default", LD_PRELOAD=str(shim))
    record_property("observed", json.dumps(dict(
        failure=failure.type.__name__, message=str(failure.value).replace(str(tmp_path), "TREE")[:2000],
        seconds=round(time.monotonic() - start, 1), timeout_s=module._SUBPROC_TIMEOUT, hold_limit_s=module.HOLD_LIMIT_S)))
    assert failure.type is AssertionError, "TimeoutExpired in place of HOLD LIMIT"
    assert f"HOLD LIMIT: closed was not met within {module.HOLD_LIMIT_S} s" in str(failure.value)


def held_runs(path):
    tree = ast.parse(path.read_text())
    values = {n.targets[0].id: n.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    number = {k: v.value for k, v in values.items() if isinstance(v, ast.Constant)}

    def script(node):
        if isinstance(node, ast.BinOp):
            return script(node.left) + script(node.right)
        if isinstance(node, ast.Name):
            return ("<HOLD>" if node.id == "_HOLD" else script(values[node.id])) if node.id in values else ""
        return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""
    held = {k: script(v) for k, v in values.items() if "<HOLD>" in script(v)}
    rows = []
    for call in ast.walk(tree):
        if not (isinstance(call, ast.Call) and ast.unparse(call.func) == "subprocess.run"):
            continue
        for name in {n.id for n in ast.walk(call) if isinstance(n, ast.Name)} & held.keys():
            text = held[name]
            limit = next(k.value for k in call.keywords if k.arg == "timeout")
            waits = [float(s) for s in re.findall(r"- t0 > ([\d.]+)", text)] * len(re.findall(r"(?<!def )_wait_for\(", text))
            waits += [float(s) for s in re.findall(r"(?:\.wait|\.?\bsleep)\(([\d.]+)\)", text) if float(s) >= 1]
            timeout = number[limit.id] if isinstance(limit, ast.Name) else limit.value
            rows.append(dict(script=name, line=call.lineno, timeout_s=timeout, hold_limit_s=number["HOLD_LIMIT_S"],
                             other_steps_s=sum(waits), margin_s=timeout - number["HOLD_LIMIT_S"]))
    return held, sorted(rows, key=lambda r: r["line"])


def test_dlpack_held_timeouts_outlast_the_hold(record_property):
    held, rows = held_runs(TESTS / "test_dlpack.py")
    record_property("observed", json.dumps(dict(scripts=sorted(held), rows=rows)))
    assert {r["script"] for r in rows} == set(held) and len(held) == 3
    assert all(r["margin_s"] > r["other_steps_s"] > 0 and r["hold_limit_s"] == 60 for r in rows), rows


@pytest.fixture(params=["f1", "f2", "f3"])
def round_verdict(request, tmp_path, monkeypatch, record_property):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import eng10_common as ec
    import eng10_gpu_line as lines
    import eng10_gpu_verdict as verdict
    import eng10_suite as suite
    prefix = request.param + "_"
    monkeypatch.setitem(suite.ROUNDS[prefix], "art", tmp_path)
    monkeypatch.setitem(lines.PLANS, prefix, tmp_path / "GPU_LINES.json")
    monkeypatch.setattr(lines, "definition", lambda name: (dict(modules={}), None))
    monkeypatch.setattr(verdict, "f1_reference", dict)
    ec.write(tmp_path / "GPU_LINES.json", {})
    ec.write(tmp_path / "EXPECTED_CHANGES.json", {})

    def run():
        out = []
        try:
            rc = getattr(verdict, request.param + "_main")()
        except Exception as exc:
            rc = f"{type(exc).__name__} {exc}"
        for path in sorted(tmp_path.glob("GPU_[CV]*.json")):
            out.append([path.name, ec.read(path)["verdict"], ec.read(path)["lines"]])
        run.log.append(dict(rc=rc, files=out))
        record_property("observed", json.dumps(run.log))
        return rc, out
    run.log, run.verdict, run.path = [], verdict, lines.result_path(prefix + "E_dlpack_r1")
    run.path.parent.mkdir(parents=True)
    return run


@pytest.mark.parametrize("text,why", [
    ('{"line": ', "JSONDecodeError"), ("", "JSONDecodeError"), ("[]", ""), (b"\xff\xfe\x00", "UnicodeDecodeError")],
    ids=["truncated", "empty", "list", "bytes"])
def test_round_verdict_records_a_malformed_receipt(round_verdict, text, why):
    round_verdict.path.write_bytes(text if isinstance(text, bytes) else text.encode())
    rc, files = round_verdict()
    assert rc == 1 and len(files) == 1, (rc, files)
    name, verdict, rows = files[0]
    row = rows[round_verdict.path.parent.name]
    assert name.startswith("GPU_CHECK_") and verdict == "INCOMPLETE_OR_RED", files
    assert row["verdict"] == "INVALID" and row["why"].startswith(why) and row["why"] != "missing RESULT.json", row


def test_round_verdict_compares_with_an_existing_verdict(round_verdict, monkeypatch):
    monkeypatch.setattr(round_verdict.verdict, "round_verdict", lambda *a: dict(verdict="PASS"))
    assert round_verdict()[0] == 0
    assert round_verdict()[0] == 0
    target = round_verdict.path.parents[2] / "GPU_VERDICT.json"
    stored = json.loads(target.read_text())
    stored["bar"] = dict(verdict="FAIL")
    target.write_text(json.dumps(stored))
    assert round_verdict()[0] == "Invalid existing verdict differs"
    assert json.loads(target.read_text()) == stored
