import subprocess
if subprocess.run(["forge-gpu-lease-check"]).returncode != 0: raise SystemExit("not inside a forge-gpu-run lease")
"""NARROW-F3 GPU suite chunk: <series> <arm U>, 330 s budget, in the arm's mirror (copy of narrowf2_gpu_suite.py)."""
# Prior art: scripts/eng6_suite.py --budget chunking (this repo). No other prior art known to me.
import os  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import narrowf3_suite  # noqa: E402

if os.environ.get("CUDA_VISIBLE_DEVICES") in ("99", ""):
    raise SystemExit(7)
sys.exit(narrowf3_suite.run(sys.argv[1], sys.argv[2], 330))
