"""ENG9B-F1 L191: every scripts/eng9b_f1_*.py imports under python3 -B -P, and the GPU step refuses outside a lease."""
import glob
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_import():
    paths = sorted(glob.glob(os.path.join(ROOT, "scripts", "eng9b_f1_*.py")))
    assert os.path.join(ROOT, "scripts", "eng9b_f1_gpu_step.py") in paths, paths
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for p in paths:
        name = os.path.basename(p)[:-3]
        r = subprocess.run([sys.executable, "-B", "-P", "-c", f"import sys; sys.path.insert(0, {os.path.dirname(p)!r}); "
                            f"import {name}; assert not {{'torch', 'tensor_cuda', 'tc_signal'}} & set(sys.modules)"],
                           capture_output=True, text=True, timeout=120, env=env)
        assert r.returncode == 0, (p, r.returncode, r.stderr[-2000:])
    check = shutil.which("forge-gpu-lease-check")
    if check is None or subprocess.run([check, "--require-held"], capture_output=True).returncode != 0:
        r = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts", "eng9b_f1_gpu_step.py"), "none"],
                           capture_output=True, text=True, timeout=120, env=env)
        assert r.returncode != 0 and "not inside a held forge-gpu-run lease" in r.stderr, (r.returncode, r.stderr)
