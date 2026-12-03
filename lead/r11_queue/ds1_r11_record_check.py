"""Lead content check of the r11 GPU records: A13 kill rule per line, mutation equals its BUILD record, no exception or crash text in arm logs."""
import glob
import json
import os
import re
import sys

W = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port"
G = os.path.join(W, "artifacts/apa_ds1port_impl/gpu")
CRASH = re.compile(r"Traceback|Exception|Segmentation|SIGSEGV|core dumped|illegal memory|out of bounds")
out, problems = {}, []
for d in sorted(glob.glob(os.path.join(G, "*-r11"))):
    line = os.path.basename(d)[:-4]
    m = json.load(open(os.path.join(d, "mutation-mismatch.json")))
    build = json.load(open(os.path.join(W, "artifacts/apa_ds1port_impl", f"BUILD_{m['mutant']}.json")))
    row = {"mutant": m["mutant"], "mutation_equals_build": m["mutation"] == build["mutation"],
           "arm_codes": [a["returncode"] for a in json.load(open(os.path.join(d, "arm_codes.json")))["arms"]],
           "folder_exit": json.load(open(os.path.join(d, "exit.json")))["exit"],
           "log_crash_hits": sum(len(CRASH.findall(open(p, errors="replace").read())) for p in glob.glob(os.path.join(d, "*.log")))}
    if "fields" in m:
        f, b = list(m["fields"]), list(m["b_compact_false"])
        row.update(kind="distinct", killed=len(f), killed_s257=sum(x.startswith("B2_H4_KV1_S257") for x in f),
                   b_compact_false=len(b), b_compact_false_not_killed=sum(x not in f for x in b))
        ok = row["killed_s257"] >= 1 and row["b_compact_false_not_killed"] == 0
    elif "differences" in m:
        row.update(kind="append-rows", comparison=m["comparison"], differing_fields=len(m["differences"]),
                   fields=[x["field"] for x in m["differences"]])
        ok = row["differing_fields"] >= 1
    else:
        row.update(kind="logit", comparison=m["comparison"], key=m["key"])
        ok = m["comparison"] == "full-width teacher-forced logits"
    ok = ok and row["mutation_equals_build"] and row["arm_codes"] == [0, 1] and row["folder_exit"] == 1 and row["log_crash_hits"] == 0
    row["ok"] = ok
    if not ok:
        problems.append(line)
    out[line] = row
summary = {"n": len(out), "ok": sum(r["ok"] for r in out.values()), "problems": problems,
           "kinds": {k: sum(r["kind"] == k for r in out.values()) for k in ("distinct", "append-rows", "logit")}}
with open(sys.argv[1], "x") as fh:
    json.dump({"summary": summary, "lines": out}, fh, indent=1)
print(json.dumps(summary))
