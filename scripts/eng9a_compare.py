"""ENG9-A GA4/GA5 compare: scripts/eng8m1r2_compare.py with the registration literal changed to artifacts/eng9a/EXPECTED_CHANGES.json and one rule added (a registered ID that carries an expected outcome for the lane must show it on the second series). ENG8-M1 r2 text: plain compare (arm P2): scripts/eng8m1_compare.py with the literals in artifacts/eng8m1/r2/COPIED_SCRIPTS.json changed (BASE, arm P2, receipts, scratch, labels). Round 1 text: ENG8-M1 M4 plain compare: scripts/eng8hf4_compare.py with the registration literal changed to artifacts/eng8m1/r2/INTENDED_CHANGES.json (absent; used here without --gate). ENG8H-F4 text: GHI3 compare (copy of scripts/eng8hf3_compare.py, registration file literal changed; ENG8H-F3 text: copy of scripts/eng8hf2_compare.py, registration file literal changed; ENG8H-F2 text: copy of scripts/eng8hf1_compare.py, registration file literal changed): per test ID, Build F (first argument) against Build G (second) (outcomes only; logs and timings never
compared, L09). Every difference must be an ID registered in artifacts/eng8h_f3/INTENDED_CHANGES.json (exact IDs,
taken from the observed after-run of F, L186), else FAIL. Without --gate the compare only lists the differences.

Usage: python3 -B -P scripts/eng8hf1_compare.py <E series dir> <F series dir> <out.json> [--gate] [--lane <name>]
       (series dirs hold the merged outcomes.json of scripts/eng8h_suite.py / scripts/eng8hf1_suite.py)

Prior art: a keyed diff of two outcome maps (ENG3/ENG5/ENG8-H compares, this repo); no other prior art known to me.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from eng8h_compare import norm  # noqa: E402


def main():
    de, df, out = sys.argv[1], sys.argv[2], sys.argv[3]
    gate = "--gate" in sys.argv
    lane = sys.argv[sys.argv.index("--lane") + 1] if "--lane" in sys.argv else None
    oe = json.load(open(os.path.join(ROOT, de, "outcomes.json")))
    of = json.load(open(os.path.join(ROOT, df, "outcomes.json")))
    reg = set()
    want = {}
    ipath = os.path.join(ROOT, "artifacts/eng9a/EXPECTED_CHANGES.json")
    if gate:
        intended = json.load(open(ipath))
        for c in intended["changes"]:
            if lane is None or lane in c.get("lanes", [lane]):
                reg |= set(c["ids"])
                want.update(c.get("expected", {}).get(lane or "", {}))
    e = {norm(k): v for k, v in oe["outcomes"].items()}
    f = {norm(k): v for k, v in of["outcomes"].items()}
    diffs = [{"id": t, "E": e.get(t), "F": f.get(t), "registered": t in reg} for t in sorted(set(e) | set(f))
             if e.get(t) != f.get(t)]
    coll = {"E": sorted(norm(k) for k in oe["collection_errors"]), "F": sorted(norm(k) for k in of["collection_errors"])}
    unexpected = [d for d in diffs if not d["registered"]]
    wrong = [{"id": t, "want": w, "F": f.get(t)} for t, w in sorted(want.items()) if f.get(t) != w]
    ok = oe.get("complete", True) and of.get("complete", True) and not unexpected and coll["E"] == coll["F"] and not wrong
    rec = {"E": de, "F": df, "lane": lane, "E_counts": oe["counts"], "F_counts": of["counts"], "ids_E": len(e),
           "ids_F": len(f), "complete": {"E": oe.get("complete"), "F": of.get("complete")}, "collection_errors": coll,
           "differences": diffs, "n_differences": len(diffs), "unexpected_differences": unexpected,
           "registered_outcome_mismatches": wrong, "registered_outcomes_checked": len(want),
           "tree_writes_by_tests": {"E": oe.get("tree_writes_by_tests"), "F": of.get("tree_writes_by_tests")},
           "mode": "gate" if gate else "observation", "verdict": ("PASS" if ok else "FAIL") if gate else "observed"}
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print("compare", de, "vs", df, rec["verdict"], "ids", len(e), len(f), "differences", len(diffs), "unexpected",
          len(unexpected), "collection errors equal", coll["E"] == coll["F"])
    for d in diffs[:60]:
        print("  ", d["id"], d["E"], "->", d["F"])
    return 0 if (ok or not gate) else 1


if __name__ == "__main__":
    sys.exit(main())
