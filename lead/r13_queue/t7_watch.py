"""Poll the 2215 chain log every 60 s; exit on events not in the seen list: K3 done, a score line, STOP, SUMMARY_R13, a line whose rc differs from its expected exit, or the chain PID gone."""
import json
import os
import sys
import time

LOG, PID, SEEN = sys.argv[1], int(sys.argv[2]), set(filter(None, (sys.argv[3] if len(sys.argv) > 3 else "").split(",")))
while True:
    text = open(LOG).read()
    events = []
    rows = []
    for raw in text.splitlines():
        if raw.startswith("k3 chain step"):
            events.append("k3")
        elif raw.startswith("STOP") or raw.startswith("SUMMARY_R13"):
            events.append(raw.split()[0])
        try:
            r = json.loads(raw)
        except ValueError:
            continue
        if "score" in r:
            events.append("score" + r["score"])
        if "rc" in r:
            rows.append(r)
            if r.get("ran") and r["rc"] != r.get("expected"):
                events.append("bad:" + r["line"])
        if "k3_rc" in r:
            events.append("k3")
    new = [e for e in events if e not in SEEN]
    alive = os.path.exists(f"/proc/{PID}")
    if new or not alive:
        print(time.strftime("%FT%T%z"), "new", new, "alive", alive, "lines", len(rows),
              "flagged", sum(1 for r in rows if r.get("quiet") is False))
        for raw in text.splitlines():
            if raw.startswith(("STOP", "SUMMARY_R13", "k3 chain", '{"k3_rc"', '{"score"', '{"band"')):
                print(raw[:1500])
        break
    time.sleep(60)
