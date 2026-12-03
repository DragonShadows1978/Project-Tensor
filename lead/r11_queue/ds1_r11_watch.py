"""Poll the r11 runner log every 60 s; exit when the runner ends (SUMMARY_R11 or STOP, or its PID is gone) or a line misses exit 1."""
import json
import os
import sys
import time

LOG, PID = sys.argv[1], int(sys.argv[2])
while True:
    text = open(LOG).read()
    rows = []
    for raw in text.splitlines():
        try:
            r = json.loads(raw)
        except ValueError:
            continue
        if "rc" in r:
            rows.append(r)
    bad = [r for r in rows if r["rc"] != 1]
    done = "SUMMARY_R11" in text or "STOP:" in text or not os.path.exists(f"/proc/{PID}")
    if bad or done:
        break
    time.sleep(60)
print(time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rows", len(rows), "missed", len(bad), "done", done)
for r in rows:
    print(r["line"], r["attempt"], r["rc"], r["start"], r["end"], r["ran"])
