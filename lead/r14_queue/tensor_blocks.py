"""Gate for Tensor GPU lines: start a line only inside an agreed Tensor block with at least MARGIN seconds left (GRM's schedule, GPU_BLOCKS.json, re-read on every check); otherwise wait for the next block."""
import json
import time

BLOCKS = "/mnt/ForgeRealm/GraftRepository/Fork/gpu_blocks/GPU_BLOCKS.json"
MARGIN = 1200


def wait_for_window(label=""):
    told = None
    while True:
        now = time.time()
        blocks = json.load(open(BLOCKS))["tensor_blocks"]
        inside = [b for b in blocks if b["start_epoch"] <= now < b["end_epoch"] - MARGIN]
        if inside:
            if told:
                print(json.dumps(dict(block_resume=inside[0]["label"], line=label,
                                      at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))), flush=True)
            return inside[0]["label"]
        upcoming = [b for b in blocks if b["start_epoch"] > now]
        if not upcoming:
            raise SystemExit("no Tensor GPU block left")
        nxt = min(upcoming, key=lambda b: b["start_epoch"])
        if told != nxt["label"]:
            print(json.dumps(dict(block_wait=nxt["label"], until=nxt["start"], line=label,
                                  at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))), flush=True)
            told = nxt["label"]
        time.sleep(min(300, max(5, nxt["start_epoch"] - now)))
