"""Poll the r10 runner log until all 25 a12.first logit lines are logged or one misses its registered exit; then print them."""
import json
import sys
import time

LOG = sys.argv[1]
while True:
    rows = []
    for raw in open(LOG):
        try:
            r = json.loads(raw)
        except ValueError:
            continue
        if str(r.get("line", "")).startswith("logit") and ("rc" in r or "skipped" in r):
            rows.append(r)
    bad = [r for r in rows if "rc" in r and r["rc"] != r.get("expected")]
    if len(rows) >= 25 or bad:
        break
    time.sleep(60)
print(time.strftime("%Y-%m-%dT%H:%M:%S%z"), "logged", len(rows), "missed", len(bad))
for r in rows:
    print(r["line"], r.get("rc"), r.get("expected"), r.get("start"), r.get("end"))
