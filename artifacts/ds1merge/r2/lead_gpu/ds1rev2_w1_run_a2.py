"""Lead run of REV2's staged witness w1, attempt 2: as written from the ds1merge worktree root with TC_APA_SP=1 added to its environment (attempt 1 was refused by the engine's experimental gate), after M3 attempt 2 exits, only while block T13 still admits a line; child output to its own log file."""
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
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ds1rev2_w1.attempt2.child.log")


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


while os.path.exists(f"/proc/{AFTER}") and open(f"/proc/{AFTER}/stat").read().split()[2] != "Z":
    time.sleep(30)
print(json.dumps(dict(m3_runner_gone=AFTER, at=now())), flush=True)
line = json.load(open(os.path.join(WT, "artifacts/ds1portrev2/GPU_LINES.json")))["lines"][0]
t13 = [b for b in json.load(open(tensor_blocks.BLOCKS))["tensor_blocks"] if b["label"] == "T13"][0]
if time.time() > t13["end_epoch"] - tensor_blocks.MARGIN:
    print(json.dumps(dict(skipped="T13 window closed; w1 attempt 2 left for a later block", at=now())), flush=True)
    sys.exit(0)
tensor_blocks.wait_for_window(line["id"])
env = {k: v for k, v in os.environ.items() if k not in ("FORGE_GPU_DRY_RUN", "FORGE_GPU_RUN_LOG", "CUDA_VISIBLE_DEVICES")}
env["TC_APA_SP"] = "1"
start = now()
with open(LOG, "x") as out:
    rc = subprocess.run(["timeout", "900s", *shlex.split(line["command"])], cwd=WT, env=env, stdout=out,
                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
print(json.dumps(dict(line=line["id"], start=start, end=now(), rc=rc, log=LOG)), flush=True)
