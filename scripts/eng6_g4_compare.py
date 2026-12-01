"""ENG6 G4 compare (copied from ENG5's scripts/eng5_g4_compare.py, paths changed): per test ID, Build B's outcome
against Build E's (L09: outcomes per ID; logs and timings never compared). Every difference must be an existing-test
edit listed in artifacts/eng6/INTENDED_CHANGES.json or INTENDED_CHANGES_F1.json (written before the after-runs), else G4 fails.

  python3 -B -P scripts/eng6_g4_compare.py <B outcomes.json> <E outcomes.json> <out.json>

Prior art: no prior art known to me beyond a keyed diff of two outcome maps (ENG3/ENG5 compare scripts, this repo).
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    pb, pe, out = sys.argv[1], sys.argv[2], sys.argv[3]
    ob, oe = json.load(open(pb)), json.load(open(pe))
    listed = set()
    for name in ("INTENDED_CHANGES.json", "INTENDED_CHANGES_F1.json", "INTENDED_CHANGES_F1A1.json",
                 "INTENDED_CHANGES_F2.json"):
        intended = json.load(open(os.path.join(ROOT, "artifacts/eng6", name)))
        edits = intended.get("existing_test_edits")
        if isinstance(edits, list):
            listed |= {t for c in edits for t in c.get("test_ids", [])}
    b, e = ob["outcomes"], oe["outcomes"]
    diffs = [{"id": t, "B": b.get(t), "E": e.get(t), "intended": t in listed}
             for t in sorted(set(b) | set(e)) if b.get(t) != e.get(t)]
    coll = {"B": sorted(ob["collection_errors"]), "E": sorted(oe["collection_errors"])}
    unexpected = [d for d in diffs if not d["intended"]]
    ok = ob.get("complete", True) and oe.get("complete", True) and not unexpected and coll["B"] == coll["E"]
    rec = {"B": pb, "E": pe, "B_counts": ob["counts"], "E_counts": oe["counts"], "ids_B": len(b), "ids_E": len(e),
           "complete": {"B": ob.get("complete"), "E": oe.get("complete")}, "collection_errors": coll,
           "differences": diffs, "unexpected_differences": unexpected,
           "worktree_writes_by_tests": {"B": ob.get("worktree_writes_by_tests"),
                                        "E": oe.get("worktree_writes_by_tests")},
           "verdict": "PASS" if ok else "FAIL"}
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    print("G4", rec["verdict"], "ids", len(b), len(e), "differences", len(diffs), "unexpected", len(unexpected))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
