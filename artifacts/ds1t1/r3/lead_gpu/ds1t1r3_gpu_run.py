"""Lead run of DS1PORT-T1 round 3's six staged GPU lines (artifacts/ds1t1/r3/GPU_LINES.json) as written from the ds1merge worktree root, after w1 attempt 2's chain exits, only while block T13 admits a line (never into T14); each child's output to its own log file; then each line's registered CPU judge."""
import json
import os
import shlex
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tensor_blocks

WT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge"
AFTER = int(sys.argv[1])
LOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ds1t1r3_gpu_logs")
T13_END = [b["end_epoch"] for b in json.load(open(tensor_blocks.BLOCKS))["tensor_blocks"] if b["label"] == "T13"][0]


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


while os.path.exists(f"/proc/{AFTER}") and open(f"/proc/{AFTER}/stat").read().split()[2] != "Z":
    time.sleep(60)
print(json.dumps(dict(w1_chain_gone=AFTER, at=now())), flush=True)
os.makedirs(LOGS, exist_ok=True)
env = {k: v for k, v in os.environ.items() if k not in ("FORGE_GPU_DRY_RUN", "FORGE_GPU_RUN_LOG", "CUDA_VISIBLE_DEVICES")}
for line in json.load(open(os.path.join(WT, "artifacts/ds1t1/r3/GPU_LINES.json")))["lines"]:
    if time.time() > T13_END - tensor_blocks.MARGIN:
        print(json.dumps(dict(stop="T13 window closed; remaining T1 lines left for a later block", line=line["id"])), flush=True)
        break
    tensor_blocks.wait_for_window(line["id"])
    start = now()
    with open(os.path.join(LOGS, f"{line['id']}.log"), "x") as out:
        rc = subprocess.run(["timeout", "900s", *shlex.split(line["command"])], cwd=WT, env=env, stdout=out,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
    with open(os.path.join(LOGS, f"{line['id']}.judge.log"), "x") as out:
        jrc = subprocess.run(["python3", "-B", "-P", "artifacts/ds1t1/r3/ds1t1_gpu.py", "judge", line["id"].removeprefix("ds1t1-")],
                             cwd=WT, env=dict(env, CUDA_VISIBLE_DEVICES=""), stdout=out, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL).returncode
    print(json.dumps(dict(line=line["id"], start=start, end=now(), rc=rc, judge_rc=jrc)), flush=True)
