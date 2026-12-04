"""Lead K3 GPU check for APA-OKT1: inside a Tensor block, run scripts/apa_okt1_engine_check.py under forge-gpu-run with the installed production engine (2ae7d04f) on PYTHONPATH; output to a write-once receipt."""
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tensor_blocks

W = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_okt1"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "okt1_k3_gpu.json")
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "okt1_k3_gpu.log")
tensor_blocks.wait_for_window("okt1-k3")
env = dict(os.environ, PYTHONPATH="/mnt/ForgeRealm/Project-Tensor/tensor_cuda", PYTHONDONTWRITEBYTECODE="1")
for v in ("FORGE_GPU_DRY_RUN", "FORGE_GPU_RUN_LOG", "CUDA_VISIBLE_DEVICES"):
    env.pop(v, None)
start = time.strftime("%Y-%m-%dT%H:%M:%S%z")
with open(OUT, "x") as out, open(LOG, "x") as log:
    rc = subprocess.run(["forge-gpu-run", "--min", "60", "--max", "900", "--label", "okt1-k3", "--", "timeout", "840s",
                         "python3", "-B", "scripts/apa_okt1_engine_check.py"], cwd=W, env=env, stdout=out, stderr=log,
                        stdin=subprocess.DEVNULL).returncode
print(json.dumps(dict(k3_rc=rc, start=start, end=time.strftime("%Y-%m-%dT%H:%M:%S%z"), out=OUT, log=LOG)), flush=True)
