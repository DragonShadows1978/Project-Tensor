"""Record the A3 disk floors before a write-heavy step."""
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import time

ART = Path(__file__).resolve().parents[1] / 'artifacts/apa_ds1port_impl'
FLOOR = 20_000_000_000


def check(step):
    # Project-Tensor A3.1 (2026) supplies the polling interval, deadline and floor.
    deadline = time.monotonic() + 3 * 3600
    while True:
        nvme = shutil.disk_usage('/mnt/ForgeRealm').free
        tmp = shutil.disk_usage('/tmp').free
        left = deadline - time.monotonic()
        state = ('stop-tmp' if tmp < FLOOR else 'ready' if nvme >= FLOOR else
                 'stop-nvme' if left <= 0 else 'wait')
        delay = min(300, left) if state == 'wait' else 0
        row = dict(utc=datetime.now(timezone.utc).isoformat(), step=step, nvme_bytes=nvme,
                   tmp_bytes=tmp, floor_bytes=FLOOR, action=state, wait_seconds=delay)
        with (ART / 'DISK_R5.jsonl').open('a') as log:
            log.write(json.dumps(row) + '\n')
        if state == 'ready':
            return
        if state != 'wait':
            raise SystemExit(state)
        time.sleep(delay)


if __name__ == '__main__':
    check(sys.argv[1])
