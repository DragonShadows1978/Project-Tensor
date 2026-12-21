"""ENG9-B L191: every scripts/eng9b_*.py parses, and imports under python3 -B -P (the GPU step only inside a lease)."""
import ast
import glob
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LEASE_GATED = {"eng9b_gpu_step.py"}


def test_import():
    paths = sorted(glob.glob(os.path.join(ROOT, "scripts", "eng9b_*.py")))
    assert paths, "no scripts/eng9b_*.py found"
    check = shutil.which("forge-gpu-lease-check")
    held = check is not None and subprocess.run([check, "--require-held"], capture_output=True).returncode == 0
    for p in paths:
        ast.parse(open(p).read(), p)
        name = os.path.basename(p)[:-3]
        r = subprocess.run([sys.executable, "-B", "-P", "-c", f"import sys; sys.path.insert(0, {os.path.dirname(p)!r}); "
                            f"import {name}"], capture_output=True, text=True, timeout=120,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        if os.path.basename(p) in LEASE_GATED and not held:
            assert r.returncode != 0 and "not inside a held forge-gpu-run lease" in r.stderr, (p, r.returncode, r.stderr)
        else:
            assert r.returncode == 0, (p, r.returncode, r.stderr[-2000:])
