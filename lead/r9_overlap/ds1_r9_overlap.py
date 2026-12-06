"""List the r9 timed lines (speed, compact-timing) whose run interval overlaps another CPU job's interval; write lead/r9_overlap/RERUN_TIMED.json in the ds1port worktree. usage: ds1_r9_overlap.py <runner-log> <out>"""
import json
import sys
from datetime import datetime

WT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port"
JOBS = [dict(job="ENG7-M1 Codex seat, run 20261202T203133Z-288967 (sentinel started_at and finished_at)",
             start="2026-12-02T15:31:33-0500", end="2026-12-02T16:23:29-0500"),
        dict(job="lead L160 replay of ENG7-M1's CPU comparison (archive extraction to comparison receipt)",
             start="2026-12-02T16:24:00-0500", end="2026-12-02T16:27:00-0500")]
TIMED = {"speed", "compact-timing"}
t = lambda s: datetime.strptime(s, "%Y-%m-%dT%H:%M:%S%z")
m = json.load(open(f"{WT}/artifacts/apa_ds1port_impl/STAGED_MANIFEST.json"))
rows = [json.loads(l) for l in open(sys.argv[1]) if l.startswith('{"line"') and '"start"' in l]
out = []
for r in rows:
    if m["lines"][r["line"]]["step"] not in TIMED:
        continue
    hits = [j["job"] for j in JOBS if t(r["start"]) < t(j["end"]) and t(j["start"]) < t(r["end"])]
    if hits:
        out.append(dict(line=r["line"], attempt=r["attempt"], start=r["start"], end=r["end"], overlaps=hits))
json.dump(dict(rule="an r9 timed line re-runs in r10 when its run interval overlaps a listed CPU job",
               jobs=JOBS, timed_lines_run=sum(m["lines"][r["line"]]["step"] in TIMED for r in rows),
               rerun=out), open(sys.argv[2], "x"), indent=1)
print(len(out), "of", sum(m["lines"][r["line"]]["step"] in TIMED for r in rows), "timed lines overlap")
