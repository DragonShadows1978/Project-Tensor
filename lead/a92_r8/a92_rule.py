"""Apply the sealed A9.2 rule (orders/APA_DS1PORT_I1_A9_SPTK8_32K_MEMORY.md) to the four A9.1 probe receipts. C: in every probe that hit a failing allocation, torch memory_reserved - memory_allocated at that allocation >= requested_bytes - device free bytes. R: any failing probe where that does not hold. No failing probe: C. A diagnostic_error or a missing receipt leaves the rule undecided."""
import json
import os
import sys

WT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port"
m = json.load(open(os.path.join(WT, "artifacts/apa_ds1port_impl/STAGED_MANIFEST.json")))
rows, verdict = [], "C"
for k in m["a9"]["first"]:
    p = os.path.join(WT, m["lines"][k]["out"], "memory.json")
    if not os.path.exists(p):
        rows.append(dict(probe=k, outcome="missing"))
        verdict = "undecided"
        continue
    r = json.load(open(p))
    row = dict(probe=k, outcome=r["outcome"], build=r.get("build"), samples=len(r["samples"]))
    if r["outcome"] == "allocation_failed":
        f = r["failure"]
        s = r["samples"][f["sample"]]
        slack = s["torch_memory_reserved"] - s["torch_memory_allocated"]
        short = f["requested_bytes"] - s["free_bytes"]
        row.update(call=f["call"], requested=f["requested_bytes"], free=s["free_bytes"],
                   torch_reserved=s["torch_memory_reserved"], torch_allocated=s["torch_memory_allocated"],
                   slack=slack, shortfall=short, cache_nbytes=s.get("cache_nbytes"), c_holds=slack >= short)
        if not row["c_holds"] and verdict == "C":
            verdict = "R"
    elif r["outcome"] == "prefill_complete":
        end = r["samples"][-1]
        row.update(end_free=end["free_bytes"], end_torch_reserved=end["torch_memory_reserved"],
                   end_torch_allocated=end["torch_memory_allocated"],
                   peak_torch_reserved=max(x["torch_max_memory_reserved"] for x in r["samples"]))
    else:
        verdict = "undecided"
        row.update(error=r.get("error"))
    rows.append(row)
out = dict(rule="A9.2", verdict=verdict, rows=rows)
json.dump(out, open(sys.argv[1], "x"), indent=1)
for row in rows:
    print(json.dumps(row))
print("A9.2 verdict:", verdict)
