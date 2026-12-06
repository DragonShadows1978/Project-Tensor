"""Start the DS1 r15 lead runner only after T13's lead GPU work has exited and block T14 has begun (GPU_BLOCKS.json re-read every 5 min), so r15's timing lines never share a block with T13's suite lines."""
import json
import os
import sys
import time

AFTER = int(sys.argv[1])
SEAL = sys.argv[2]
BLOCKS = "/mnt/ForgeRealm/GraftRepository/Fork/gpu_blocks/GPU_BLOCKS.json"
HERE = os.path.dirname(os.path.abspath(__file__))


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


while os.path.exists(f"/proc/{AFTER}") and open(f"/proc/{AFTER}/stat").read().split()[2] != "Z":
    time.sleep(30)
print(json.dumps(dict(t13_work_gone=AFTER, at=now())), flush=True)
while True:
    blocks = {b["label"]: b for b in json.load(open(BLOCKS))["tensor_blocks"]}
    if "T14" in blocks and blocks["T14"]["start_epoch"] <= time.time():
        break
    time.sleep(300)
print(json.dumps(dict(t14_started=blocks["T14"]["start"], at=now())), flush=True)
os.execv(sys.executable, [sys.executable, "-B", os.path.join(HERE, "ds1_lead_lines_r15.py"), SEAL])
