"""ENG9-A L191: every scripts/eng9a_*.py parses and imports under python3 -B -P (the GPU step only inside a lease;
the two byte-for-byte S0-A probe copies run at import and are parsed only)."""
import ast
import glob
import os
import subprocess
import sys

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "scripts")
LEASE_GATED = {"eng9a_gpu_step.py"}
PARSE_ONLY = {"eng9a_s0a_probe_autograd.py", "eng9a_s0a_run_probes.py"}
REQUIRED = {"eng9a_gpu_line.py", "eng9a_gpu_step.py", "eng9a_gpu_verdict.py", "eng9a_consumer.py",
            "eng9a_suite.py", "eng9a_compare.py"}
LEASE = "not inside a held forge-gpu-run lease"


def test_import():
    paths = sorted(glob.glob(os.path.join(SCRIPTS, "eng9a_*.py")))
    names = {os.path.basename(p) for p in paths}
    assert REQUIRED <= names, sorted(REQUIRED - names)
    failed = {}
    for path in paths:
        name = os.path.basename(path)
        with open(path) as f:
            ast.parse(f.read(), path)
        if name in PARSE_ONLY:
            continue
        code = f"import sys; sys.path.insert(0, {SCRIPTS!r}); import {name[:-3]}"
        p = subprocess.run([sys.executable, "-B", "-P", "-c", code], capture_output=True, text=True, timeout=120,
                           cwd=SCRIPTS)
        if name in LEASE_GATED:
            if p.returncode != 0 and LEASE not in p.stderr:
                failed[name] = p.stderr[-400:]
        elif p.returncode != 0:
            failed[name] = p.stderr[-400:]
    assert not failed, failed
