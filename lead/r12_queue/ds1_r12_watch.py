"""Poll the r12 runner log every 60 s; exit at the null score, at SUMMARY_R12 or STOP, when the runner PID is gone, or on a line whose rc differs from its expected exit."""
import json
import os
import sys
import time

LOG, PID, SEEN = sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else ""
while True:
    text = open(LOG).read()
    rows = []
    for raw in text.splitlines():
        try:
            r = json.loads(raw)
        except ValueError:
            continue
        rows.append(r)
    bad = [r for r in rows if "rc" in r and r.get("ran") and r["rc"] != r.get("expected")]
    scores = [r for r in rows if "score" in r]
    done = "SUMMARY_R12" in text or "STOP" in text
    alive = os.path.exists(f"/proc/{PID}")
    new_score = [s for s in scores if s["score"] not in SEEN.split(",")]
    if bad or done or not alive or new_score:
        lines = [r for r in rows if "rc" in r]
        print(time.strftime("%FT%T%z"), "lines", len(lines), "bad", len(bad), "done", done, "alive", alive)
        for r in bad:
            print("BAD", r["line"], r["rc"], r.get("expected"))
        for s in scores:
            print("SCORE", s["score"], s["rc"], s["out"])
        for raw in text.splitlines():
            if raw.startswith("STOP") or raw.startswith("SUMMARY_R12") or raw.startswith('{"band"'):
                print(raw[:1500])
        break
    time.sleep(60)
