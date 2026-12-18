"""ENG8-A GA8/GA9 compare, copied from ENG5's scripts/eng5_g4_compare.py with the changes in COPIED_SCRIPTS.json: per
test ID, Build B's outcome against Build E's (outcomes only; logs and timings never compared, L09). Every difference
must match a row of artifacts/eng8a/INTENDED_CHANGES.json (an exact ID, or an ID under a listed file prefix), else FAIL.

Usage: python3 -B -P scripts/eng8a_compare.py <series_B> <series_E> <out.json>
       (series dirs under artifacts/eng8a/suite/, each holding the merged outcomes.json of scripts/eng8a_suite.py)

Prior art: no prior art known to me beyond a keyed diff of two outcome maps (ENG3/ENG5 compares, this repo).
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
    sb, se, out = sys.argv[1], sys.argv[2], sys.argv[3]
    ob = json.load(open(os.path.join(ROOT, "artifacts/eng8a/suite", sb, "outcomes.json")))
    oe = json.load(open(os.path.join(ROOT, "artifacts/eng8a/suite", se, "outcomes.json")))
    intended = json.load(open(os.path.join(ROOT, "artifacts/eng8a/INTENDED_CHANGES.json")))
    ids = {t for c in intended["changes"] for t in c.get("test_ids", [])}
    prefixes = [c["id_prefix"] for c in intended["changes"] if c.get("id_prefix") and
                c.get("kind", "").startswith("new test file")]
    b = {norm(k): v for k, v in ob["outcomes"].items()}
    e = {norm(k): v for k, v in oe["outcomes"].items()}
    diffs = []
    for tid in sorted(set(b) | set(e)):
        if b.get(tid) != e.get(tid):
            ok = tid in ids or any(tid.startswith(p) for p in prefixes)
            diffs.append({"id": tid, "B": b.get(tid), "E": e.get(tid), "intended": ok})
    coll = {"B": sorted(norm(k) for k in ob["collection_errors"]), "E": sorted(norm(k) for k in oe["collection_errors"])}
    unexpected = [d for d in diffs if not d["intended"]]
    ok = ob.get("complete", True) and oe.get("complete", True) and not unexpected and coll["B"] == coll["E"]
    new_e = {k: v for k, v in e.items() if any(k.startswith(p) for p in prefixes)}
    counts_new = {}
    for v in new_e.values():
        counts_new[v] = counts_new.get(v, 0) + 1
    rec = {"B": sb, "E": se, "B_counts": ob["counts"], "E_counts": oe["counts"], "ids_B": len(b), "ids_E": len(e),
           "complete": {"B": ob.get("complete"), "E": oe.get("complete")}, "collection_errors": coll,
           "differences": len(diffs), "intended_differences": len(diffs) - len(unexpected),
           "unexpected_differences": unexpected, "new_test_ids_in_E": len(new_e), "new_test_outcomes_E": counts_new,
           "new_test_ids_not_passed_or_skipped": sorted(k for k, v in new_e.items() if v not in ("passed", "skipped")),
           "tree_writes_by_tests": {"B": ob.get("tree_writes_by_tests"), "E": oe.get("tree_writes_by_tests")},
           "verdict": "PASS" if ok else "FAIL"}
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    print("compare", sb, "vs", se, rec["verdict"], "ids", len(b), len(e), "differences", len(diffs), "unexpected",
          len(unexpected), "new in E", counts_new)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
