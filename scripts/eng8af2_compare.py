"""ENG8A-F2 copy of scripts/eng8af1_compare.py (INTENDED_CHANGES path moved to artifacts/eng8a_f2; labels E/F mean the baseline and the new build: here F and G). ENG8A-F1 GF5/GF6 per-ID compare: Build E's recorded outcomes against Build F's (outcomes only, L09). Every difference
must be an exact test ID listed in artifacts/eng8a_f2/INTENDED_CHANGES.json; any other difference (a changed outcome of an
existing ID, a missing ID) is a STOP. Collection errors must match.

  python3 -B -P scripts/eng8af1_compare.py <E outcomes.json> <F outcomes.json> <out.json>

Prior art: scripts/eng8a_compare.py (ENG8-A; ENG3/ENG5 compares, this repo), with exact-ID matching instead of file
prefixes. No other prior art known to me.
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
    pe, pf, out = sys.argv[1], sys.argv[2], sys.argv[3]
    oe, of = json.load(open(pe)), json.load(open(pf))
    intended = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f2/INTENDED_CHANGES.json")))
    listed = {t for c in intended["changes"] for t in c["test_ids"]}
    e = {norm(k): v for k, v in oe["outcomes"].items()}
    f = {norm(k): v for k, v in of["outcomes"].items()}
    diffs = [{"id": t, "E": e.get(t), "F": f.get(t), "intended": t in listed and t not in e}
             for t in sorted(set(e) | set(f)) if e.get(t) != f.get(t)]
    unexpected = [d for d in diffs if not d["intended"]]
    coll = {"E": sorted(norm(k) for k in oe["collection_errors"]), "F": sorted(norm(k) for k in of["collection_errors"])}
    new_f = {t: f.get(t) for t in sorted(listed)}
    counts_new = {}
    for v in new_f.values():
        counts_new[v] = counts_new.get(v, 0) + 1
    ok = oe.get("complete", True) and of.get("complete", True) and not unexpected and coll["E"] == coll["F"]
    rec = {"E": pe, "F": pf, "E_counts": oe["counts"], "F_counts": of["counts"], "ids_E": len(e), "ids_F": len(f),
           "complete": {"E": oe.get("complete"), "F": of.get("complete")}, "collection_errors": coll,
           "differences": len(diffs), "intended_differences": len(diffs) - len(unexpected),
           "unexpected_differences": unexpected, "listed_new_ids": len(listed), "listed_new_ids_outcomes_F": counts_new,
           "listed_new_ids_absent_in_F": sorted(t for t, v in new_f.items() if v is None),
           "existing_ids_changed": [d for d in diffs if d["E"] is not None],
           "tree_writes_by_tests": {"E": oe.get("tree_writes_by_tests"), "F": of.get("tree_writes_by_tests")},
           "verdict": "PASS" if ok else "STOP"}
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print("compare E vs F", rec["verdict"], "ids", len(e), len(f), "differences", len(diffs), "unexpected",
          len(unexpected), "new F outcomes", counts_new)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
