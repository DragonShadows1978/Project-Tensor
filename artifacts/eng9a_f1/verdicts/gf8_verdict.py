"""ENG9A-F1 GF8 verdict: GF8_WRITE_AUDIT.json re-read; an outside path last written before dispatch is pre-existing."""
# Prior art: no prior art known to me.
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
A = os.path.join(ROOT, "artifacts/eng9a_f1")
r = json.load(open(os.path.join(A, "GF8_WRITE_AUDIT.json")))
rows = []
for x in r["outside_writable_set"]:
    full = os.path.join(ROOT, x["path"])
    newest = max((os.path.getmtime(os.path.join(d, n)) for d, _, ns in os.walk(full) for n in ns),
                 default=os.path.getmtime(full)) if os.path.isdir(full) else os.path.getmtime(full)
    rows.append({**x, "newest_mtime": newest, "written_before_dispatch": newest < r["dispatch_epoch"]})
bad = [x for x in rows if not x["written_before_dispatch"]]
out = {"source": "artifacts/eng9a_f1/GF8_WRITE_AUDIT.json", "rows_total": len(r["rows"]),
       "outside_rows": rows, "pre_existing_files_modified_after_dispatch": r["pre_existing_files_modified_after_dispatch"],
       "note": "scripts/eng9a_f1_gates.py's pre-existing list named logs/eng9a_gpu_* but not logs/eng9a_rev1_r1.log "
               "(the review seat's log); this re-reads each outside path's mtime against the dispatch time",
       "verdict": "PASS" if not bad and not r["pre_existing_files_modified_after_dispatch"]
       and not r["pre_existing_rows_tracked_and_modified"] else "FAIL"}
json.dump(out, open(os.path.join(A, "GF8_VERDICT.json"), "w"), indent=1)
print("GF8", out["verdict"], [(x["path"], x["written_before_dispatch"]) for x in rows])
