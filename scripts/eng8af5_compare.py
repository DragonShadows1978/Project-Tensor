"""ENG8A-F5 copy of scripts/eng8af4_compare.py (registration path artifacts/eng8a_f5, sections gm2_cpu / gm3_gpu). ENG8A-F4 copy of scripts/eng8af3_compare.py (registration path artifacts/eng8a_f4, sections gl2_cpu / gl3_gpu). ENG8A-F3 per-ID compare, adapted from scripts/eng8af2_compare.py: a baseline series' outcomes against a new build's
(outcomes only, L09). Every difference must be an exact test ID listed in the named section of
artifacts/eng8a_f5/INTENDED_CHANGES.json (kind new_id: absent in the baseline, the new outcome equal to 'expected';
kind existing_changed: baseline and new outcomes equal to 'before' and 'after'). Any other difference, a listed ID whose
outcome differs from its registration, an incomplete series or differing collection errors is a STOP.

  python3 -B -P scripts/eng8af5_compare.py <section gm2_cpu|gm3_gpu> <baseline outcomes.json> <new outcomes.json> <out.json>

Prior art: scripts/eng8af2_compare.py (ENG8A-F2; ENG3/ENG5 compares, this repo), with registered expected outcomes per
listed ID. No other prior art known to me.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def norm(tid):
    if tid.startswith(("tensor_cuda/tests/", "tests/")):
        return tid
    for marker in ("tensor_cuda/tests/", "tests/"):
        i = tid.find("/" + marker)
        if i >= 0:
            return tid[i + 1:]
    return tid


def main():
    section, pb, pn, out = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    ob, on = json.load(open(pb)), json.load(open(pn))
    reg = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f5/INTENDED_CHANGES.json")))[section]["changes"]
    listed = {}
    for c in reg:
        for t in c["test_ids"]:
            listed[t] = c
    b = {norm(k): v for k, v in ob["outcomes"].items()}
    n = {norm(k): v for k, v in on["outcomes"].items()}
    diffs = []
    for t in sorted(set(b) | set(n)):
        if b.get(t) == n.get(t):
            continue
        c = listed.get(t)
        if c is None:
            ok = False
        elif c["kind"] == "new_id":
            ok = t not in b and n.get(t) == c["expected"]
        else:
            ok = b.get(t) == c["before"] and n.get(t) == c["after"]
        diffs.append({"id": t, "baseline": b.get(t), "new": n.get(t), "intended": ok,
                      "ruling": None if c is None else c["ruling"]})
    seen = {d["id"] for d in diffs}
    not_as_registered = sorted(t for t, c in listed.items() if t not in seen and c["kind"] == "new_id"
                               and n.get(t) != c["expected"])
    unexpected = [d for d in diffs if not d["intended"]]
    coll = {"baseline": sorted(norm(k) for k in ob["collection_errors"]),
            "new": sorted(norm(k) for k in on["collection_errors"])}
    ok = (ob.get("complete", True) and on.get("complete", True) and not unexpected and not not_as_registered
          and coll["baseline"] == coll["new"])
    counts = {}
    for t in listed:
        counts[str(n.get(t))] = counts.get(str(n.get(t)), 0) + 1
    rec = {"section": section, "baseline": pb, "new": pn, "baseline_counts": ob["counts"], "new_counts": on["counts"],
           "ids_baseline": len(b), "ids_new": len(n), "complete": {"baseline": ob.get("complete"), "new": on.get("complete")},
           "collection_errors": coll, "differences": len(diffs), "intended_differences": len(diffs) - len(unexpected),
           "unexpected_differences": unexpected, "listed_ids": len(listed), "listed_ids_outcomes_new": counts,
           "listed_ids_not_as_registered": not_as_registered,
           "existing_ids_changed": [d for d in diffs if d["baseline"] is not None], "per_id": diffs,
           "tree_writes_by_tests": {"baseline": ob.get("tree_writes_by_tests"), "new": on.get("tree_writes_by_tests")},
           "verdict": "PASS" if ok else "STOP"}
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print("compare", section, rec["verdict"], "ids", len(b), len(n), "differences", len(diffs), "unexpected",
          len(unexpected), "listed outcomes", counts)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
