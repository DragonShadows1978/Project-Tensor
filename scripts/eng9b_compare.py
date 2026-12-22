"""ENG9-B GB7/GB8 compare: per test ID, series of arm B against series of arm E, against EXPECTED_CHANGES.json.

  python3 -B -P scripts/eng9b_compare.py <B series[+series]> <E series[+series]> <lane: cpu99|gpu> <out.json>

Series joined by + are merged per arm first (the core and tcs groups of scripts/eng9b_suite.py).

A difference is an ID whose outcome differs or which exists in one series only. Allowed: the registered new E-only
IDs with their registered E outcome for the lane, and nothing else; the registered same-ID files must keep equal
outcomes. Both series must be complete, with equal collection errors and the same L58 exclusions.

Prior art: a keyed diff of two outcome maps (ENG3/ENG5/ENG8-H/ENG8-M1 compares, this repo). No other prior art known
to me.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUITE = os.path.join(ROOT, "artifacts/eng9b/suite")


def compare(b, e, lane, expected):
    nb, ne = b["outcomes"], e["outcomes"]
    inten = expected["intended"]
    new = inten["new_ids_E_only"]
    want_new = new["expected_E_outcome_cpu99" if lane == "cpu99" else "expected_E_outcome_gpu"]
    diffs, unexpected = [], []
    for t in sorted(set(nb) | set(ne)):
        if nb.get(t) == ne.get(t):
            continue
        row = {"id": t, "B": nb.get(t), "E": ne.get(t)}
        row["registered"] = t not in nb and t in want_new and ne.get(t) == want_new[t]
        diffs.append(row)
        if not row["registered"]:
            unexpected.append(row)
    missing_new = sorted(t for t in want_new if t not in ne)
    coll_eq = sorted(b["collection_errors"]) == sorted(e["collection_errors"])
    excl_eq = b.get("l58_excluded_files") == e.get("l58_excluded_files")
    same_ids = {t: (nb.get(t), ne.get(t)) for t in inten["same_ids_changed_file"]["ids"]}
    ok = (b.get("complete") and e.get("complete") and not unexpected and not missing_new and coll_eq and excl_eq and
          all(x == y and x is not None for x, y in same_ids.values()))
    return {"lane": lane, "verdict": "PASS" if ok else "FAIL", "ids_B": len(nb), "ids_E": len(ne),
            "counts_B": b["counts"], "counts_E": e["counts"], "complete": {"B": b.get("complete"), "E": e.get("complete")},
            "modules": {"B": b.get("modules"), "E": e.get("modules")}, "collection_errors_equal": coll_eq,
            "collection_errors": sorted(b["collection_errors"]), "l58_exclusions_equal": excl_eq,
            "l58_excluded_files": b.get("l58_excluded_files"), "differences": diffs, "n_differences": len(diffs),
            "unexpected_differences": unexpected, "registered_new_missing_on_E": missing_new,
            "same_id_changed_file_outcomes": same_ids,
            "tree_writes_by_tests": {"B": b.get("tree_writes_by_tests"), "E": e.get("tree_writes_by_tests")}}


def merged(names, suite=SUITE):
    parts = [json.load(open(os.path.join(suite, n, "outcomes.json"))) for n in names.split("+")]
    out = {"outcomes": {}, "collection_errors": {}, "counts": {}, "complete": all(p.get("complete") for p in parts),
           "modules": parts[0].get("modules"), "l58_excluded_files": [], "tree_writes_by_tests": []}
    for p in parts:
        out["outcomes"].update(p["outcomes"])
        out["collection_errors"].update(p["collection_errors"])
        out["l58_excluded_files"] += p.get("l58_excluded_files") or []
        out["tree_writes_by_tests"] += p.get("tree_writes_by_tests") or []
        if p.get("modules") != out["modules"]:
            out["modules"] = {"mixed": [q.get("modules") for q in parts]}
    for v in out["outcomes"].values():
        out["counts"][v] = out["counts"].get(v, 0) + 1
    return out


def main():
    sb, se, lane, out = sys.argv[1:5]
    b, e = merged(sb), merged(se)
    exp = json.load(open(os.path.join(ROOT, "artifacts/eng9b/EXPECTED_CHANGES.json")))
    rec = dict(compare(b, e, lane, exp), B_series=sb, E_series=se)
    json.dump(rec, open(out, "w"), indent=1)
    print("compare", sb, "vs", se, rec["verdict"], "ids", rec["ids_B"], rec["ids_E"], "differences",
          rec["n_differences"], "unexpected", len(rec["unexpected_differences"]), "missing new",
          rec["registered_new_missing_on_E"])
    for d in rec["unexpected_differences"][:40]:
        print("  UNEXPECTED", d["id"], d["B"], "->", d["E"])
    return 0 if rec["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
