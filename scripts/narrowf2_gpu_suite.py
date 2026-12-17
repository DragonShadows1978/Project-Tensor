import subprocess
if subprocess.run(["forge-gpu-lease-check"]).returncode != 0: raise SystemExit("not inside a forge-gpu-run lease")
"""NARROW-F2 K5 suite chunk (copy of scripts/narrowf1_gpu_suite.py, literals changed): one chunk of production's
suite in an arm's mirror (scripts/narrowf2_suite.py run) with a
330 s test budget, inside a forge-gpu-run lease; a complete series exits at once.

  python3 -B -P scripts/narrowf2_gpu_suite.py <series> <arm B|G>

Prior art: scripts/eng6_suite.py --budget chunking (this repo). No other prior art known to me.
"""
import os  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import narrowf2_suite  # noqa: E402

if os.environ.get("CUDA_VISIBLE_DEVICES") in ("99", ""):
    raise SystemExit(7)
sys.exit(narrowf2_suite.run(sys.argv[1], sys.argv[2], 330))
