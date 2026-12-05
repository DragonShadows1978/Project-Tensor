"""Resume the DS1 r14 runner once a Tensor block lies ahead and GRAPA's GPU window covers its start; finished lines are skipped by their exit.json."""
import json, os, sys, time
from datetime import datetime
HERE = os.path.dirname(os.path.abspath(__file__))
BLOCKS = "/mnt/ForgeRealm/GraftRepository/Fork/gpu_blocks/GPU_BLOCKS.json"
WINDOW = "/mnt/ForgeRealm/grapa_run9/GPU_WINDOW"
MARGIN = 1200
SEAL = "abc42a92c31efa3015231d931e4c890c59f3e67d4d3df6f7d0c856bb12bcd0a6"
def window_end():
    try:
        kind, iso = open(WINDOW).read().split()[:2]
        return datetime.fromisoformat(iso).timestamp() if kind == "open-until" else 0
    except Exception:
        return 0
told = None
while True:
    now = time.time()
    blocks = [b for b in json.load(open(BLOCKS))["tensor_blocks"] if b["end_epoch"] - MARGIN > now]
    w = window_end()
    ok = [b for b in blocks if w >= max(now, b["start_epoch"]) + MARGIN]
    state = (tuple(b["label"] for b in blocks), w)
    if state != told:
        print(json.dumps(dict(waiting=[b["label"] for b in blocks], window_end=w, ready=[b["label"] for b in ok],
                              at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))), flush=True)
        told = state
    if ok:
        os.chdir(HERE)
        os.execvp("python3", ["python3", "-u", os.path.join(HERE, "ds1_lead_lines_r14.py"), SEAL])
    time.sleep(300)
