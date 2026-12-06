"""Apply the sealed A11.4 rule (orders/APA_DS1PORT_I1_A11_PREFILL_SOURCE_HOLD.md) to the four r9 probe receipts. Residual = total - free - torch reserved - sum of store bytes; rise = residual at the last sample minus residual at arm start. G_ACTS: all four prefill_complete and every rise <= 300,000,000 bytes. RESIDENCY: a probe fails and every rise <= the bound. DIAGNOSE: any rise > the bound. UNDECIDED: a missing receipt, a diagnostic_error, or a sample without the needed fields."""
import json
import os
import sys

WT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port"
BOUND = 300_000_000


def store(sample):
    cb = sample.get("cache_nbytes")
    if not isinstance(cb, list) or not cb:
        return None
    return sum(sum(d.values()) for d in cb)


def residual(sample):
    s = store(sample)
    keys = ("total_bytes", "free_bytes", "torch_memory_reserved")
    if s is None or any(not isinstance(sample.get(k), int) for k in keys):
        return None
    return sample["total_bytes"] - sample["free_bytes"] - sample["torch_memory_reserved"] - s


def evaluate(manifest):
    assert manifest["a11"]["residual_rise_max_bytes"] == BOUND
    rows = []
    for k in manifest["a11"]["first"]:
        p = os.path.join(WT, manifest["lines"][k]["out"], "memory.json")
        if not os.path.exists(p):
            rows.append(dict(probe=k, outcome="missing", rise=None))
            continue
        r = json.load(open(p))
        first, last = r["samples"][0], r["samples"][-1]
        a, b = residual(first), residual(last)
        rows.append(dict(probe=k, outcome=r["outcome"], samples=len(r["samples"]), first_phase=first.get("phase"),
                         last_phase=last.get("phase"), residual_start=a, residual_end=b,
                         rise=None if a is None or b is None else b - a, store_start=store(first),
                         store_end=store(last), torch_reserved_end=last.get("torch_memory_reserved"),
                         free_end=last.get("free_bytes"), failure=r.get("failure")))
    if any(x["rise"] is None or x["outcome"] not in ("prefill_complete", "allocation_failed") for x in rows):
        verdict = "UNDECIDED"
    elif any(x["rise"] > BOUND for x in rows):
        verdict = "DIAGNOSE"
    elif all(x["outcome"] == "prefill_complete" for x in rows):
        verdict = "G_ACTS"
    else:
        verdict = "RESIDENCY"
    return dict(rule="A11.4", bound=BOUND, verdict=verdict, rows=rows)


if __name__ == "__main__":
    m = json.load(open(os.path.join(WT, "artifacts/apa_ds1port_impl/STAGED_MANIFEST.json")))
    out = evaluate(m)
    json.dump(out, open(sys.argv[1], "x"), indent=1)
    for row in out["rows"]:
        print(json.dumps({k: v for k, v in row.items() if k != "failure"}))
    print("A11.4 verdict:", out["verdict"])
