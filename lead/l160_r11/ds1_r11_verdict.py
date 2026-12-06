"""Lead verdict for the DS1 r11 GPU lines: each of the 31 re-run lines must exit 1 (runner rc and folder exit) with mutation-mismatch.json; arm_codes.json recorded."""
import hashlib
import json
import os
import sys

WT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port"
MAN = os.path.join(WT, "artifacts/apa_ds1port_impl/STAGED_MANIFEST.json")
SEAL, RUNLOG, OUT = sys.argv[1:4]

raw = open(MAN, "rb").read()
assert hashlib.sha256(raw).hexdigest() == SEAL
m = json.loads(raw)
lines, groups = m["lines"], m["a13"]
runs = {}
for l in open(RUNLOG):
    l = l.strip()
    if l.startswith("{"):
        try:
            d = json.loads(l)
        except ValueError:
            continue
        if "rc" in d:
            runs.setdefault(d["line"], []).append(d)
rows = []
for k in groups["first"] + groups["logit"]:
    e = lines[k]
    out = os.path.join(WT, e["out"])
    fx = json.load(open(os.path.join(out, "exit.json")))["exit"] if os.path.exists(os.path.join(out, "exit.json")) else None
    last = (runs.get(k) or [None])[-1]
    rc = last["rc"] if last else None
    mm = os.path.join(out, "mutation-mismatch.json")
    ac = os.path.join(out, "arm_codes.json")
    row = dict(line=k, group="first" if k in groups["first"] else "logit", rc=rc, folder_exit=fx,
               expected=e.get("expected_live"), attempts=len(runs.get(k, [])),
               mutation_mismatch=json.load(open(mm)) if os.path.exists(mm) else None,
               arm_codes=json.load(open(ac))["arms"] if os.path.exists(ac) else None)
    row["ok"] = rc == 1 and fx == 1 and row["mutation_mismatch"] is not None and e.get("expected_live") == 1
    rows.append(row)
summary = dict(seal=SEAL, n=len(rows), ok=sum(r["ok"] for r in rows),
               first_ok=sum(r["ok"] for r in rows if r["group"] == "first"),
               logit_ok=sum(r["ok"] for r in rows if r["group"] == "logit"),
               problems=[r["line"] for r in rows if not r["ok"]], rows=rows)
json.dump(summary, open(OUT, "x"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=1))
for r in rows:
    print(r["line"], r["rc"], r["folder_exit"], "mm" if r["mutation_mismatch"] else "-", r["arm_codes"], r["ok"])
