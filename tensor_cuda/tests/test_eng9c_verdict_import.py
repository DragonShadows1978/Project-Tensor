"""ENG9-C L191: every scripts/eng9c_*.py parses and imports under python3 -B -P; the GPU step refuses outside a lease."""
# Prior art: no prior art known to me.
import ast
import glob
import os
import subprocess
import sys

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts")
REQUIRED = {"eng9c_gpu_line.py", "eng9c_gpu_step.py", "eng9c_gpu_child.py", "eng9c_gpu_verdict.py", "eng9c_suite.py",
            "eng9c_compare.py", "eng9c_lease_side.py", "eng9c_host_proof.py", "eng9c_name_check.py",
            "eng9c_consumer.py", "eng9c_census.py"}
ARGV_SCRIPTS = {"eng9c_s0a_probe_autograd.py", "eng9c_s0a_run_probes.py"}
LEASE = "not inside a held forge-gpu-run lease"


def test_import():
    paths = sorted(glob.glob(os.path.join(SCRIPTS, "eng9c_*.py")))
    names = {os.path.basename(p) for p in paths}
    assert REQUIRED <= names, sorted(REQUIRED - names)
    failed = {}
    for path in paths:
        name = os.path.basename(path)
        with open(path) as f:
            ast.parse(f.read(), path)
        if name in ARGV_SCRIPTS:
            continue
        code = f"import sys; sys.path.insert(0, {SCRIPTS!r}); import {name[:-3]}"
        p = subprocess.run([sys.executable, "-B", "-P", "-c", code], capture_output=True, text=True, timeout=120,
                           cwd=SCRIPTS)
        if p.returncode != 0:
            failed[name] = p.stderr[-400:]
    assert not failed, failed


def test_step_checks_the_lease_before_anything_else():
    path = os.path.join(SCRIPTS, "eng9c_gpu_step.py")
    body = ast.parse(open(path).read()).body
    stmts = [s for s in body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    assert isinstance(stmts[0], ast.Import) and [a.name for a in stmts[0].names] == ["subprocess"]
    check = ast.unparse(stmts[1])
    assert "forge-gpu-lease-check" in check and "--require-held" in check and "SystemExit" in check, check
    found = any(os.access(os.path.join(d, "forge-gpu-lease-check"), os.X_OK)
                for d in os.environ.get("PATH", "").split(os.pathsep) if d)
    if found and subprocess.run(["forge-gpu-lease-check", "--require-held"], capture_output=True).returncode == 0:
        return
    p = subprocess.run([sys.executable, "-B", "-P", path, "gc7_values"], capture_output=True, text=True, timeout=120)
    assert p.returncode != 0, p.stderr[-400:]
    assert (LEASE in p.stderr) if found else ("FileNotFoundError" in p.stderr), p.stderr[-400:]
