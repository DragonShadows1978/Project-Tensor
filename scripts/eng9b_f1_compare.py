"""ENG9B-F1 GBF6/GBF8 compare: per test ID, arm E's series against arm F's, against EXPECTED_CHANGES.json.

  python3 -B -P scripts/eng9b_f1_compare.py <E series[+series]> <F series[+series]> <lane: cpu99|gpu> <out.json>

Outcomes, and for shared IDs the failure message: pytest's E lines and the failing location (run dirs, addresses and
times normalised; reported only on lane gpu).
Allowed: the registered new F-only IDs with their registered outcome for the lane, and the registered additional L58
exclusion.

Prior art: scripts/eng9b_compare.py (round 1, copied and edited). No other prior art known to me.
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUITE = os.path.join(ROOT, "artifacts/eng9b_f1/suite")


def message(text):
    lines = (text or "").strip().splitlines()
    text = "\n".join([l for l in lines if l.startswith("E ")] + lines[-1:]) if len(lines) > 1 else (text or "")
    text = re.sub(r"[\w/.]*eng9b(f1)?_(tree_[A-Z]\d?|pt/\w+|tmp\b)", "<run dir>", text)
    text = re.sub(r"0x[0-9a-fA-F]+|\b\d+\.\d+s\b|/tmp/tmp\w+|\bpid \d+", "<volatile>", text)
    return text


def compare(b, e, lane, expected, groups=("core", "tcs")):
    nb, ne = b["outcomes"], e["outcomes"]
    inten = expected["intended"]
    scope = lambda t: ("tcs" if t.startswith("tc_signal/") else "core") in groups
    want_new = {t: o for t, o in inten["new_ids_F_only"]["expected_F_outcome_" + lane].items() if scope(t)}
    diffs, unexpected = [], []
    for t in sorted(set(nb) | set(ne)):
        if nb.get(t) == ne.get(t):
            continue
        row = {"id": t, "E": nb.get(t), "F": ne.get(t)}
        row["registered"] = t not in nb and t in want_new and ne.get(t) == want_new[t]
        diffs.append(row)
        if not row["registered"]:
            unexpected.append(row)
    missing_new = sorted(t for t in want_new if t not in ne)
    coll_eq = sorted(b["collection_errors"]) == sorted(e["collection_errors"])
    more = inten["l58_excluded_on_F_only"] if lane == "cpu99" else []
    excl_eq = set(b["l58_excluded_files"]) | set(more) == set(e["l58_excluded_files"])
    same_ids = {t: (nb.get(t), ne.get(t)) for t in inten["same_ids_changed_input"]["ids"] if scope(t)}
    has_e = sum(1 for t in b["failures"] if re.search(r"^E ", b["failures"][t] or "", re.M))
    messages = [{"id": t, "E": b["failures"].get(t), "F": e["failures"].get(t)} for t in sorted(set(nb) & set(ne))
                if message(b["failures"].get(t)) != message(e["failures"].get(t))]
    ok = ((lane == "gpu" or not messages) and b.get("complete") and e.get("complete") and not unexpected and
          not missing_new and coll_eq and excl_eq and all(x == y and x is not None for x, y in same_ids.values()))
    return {"lane": lane, "verdict": "PASS" if ok else "FAIL", "ids_E": len(nb), "ids_F": len(ne),
            "counts_E": b["counts"], "counts_F": e["counts"], "complete": {"E": b.get("complete"), "F": e.get("complete")},
            "modules": {"E": b.get("modules"), "F": e.get("modules")}, "collection_errors_equal": coll_eq,
            "collection_errors": sorted(b["collection_errors"]), "l58_exclusions_as_registered": excl_eq,
            "l58_excluded_files": sorted(set(e["l58_excluded_files"])), "differences": diffs, "n_differences": len(diffs),
            "unexpected_differences": unexpected, "failure_message_differences": messages,
            "failure_messages_compared": len(set(b["failures"]) & set(ne)), "with_E_lines": has_e, "registered_new_missing_on_F": missing_new,
            "same_id_changed_input_outcomes": same_ids,
            "tree_writes_by_tests": {"E": b.get("tree_writes_by_tests"), "F": e.get("tree_writes_by_tests")}}


def merged(names, suite=SUITE):
    parts = [json.load(open(os.path.join(suite, n, "outcomes.json"))) for n in names.split("+")]
    out = {"outcomes": {}, "collection_errors": {}, "failures": {}, "counts": {}, "complete": all(p.get("complete") for p in parts),
           "modules": parts[0].get("modules"), "l58_excluded_files": [], "tree_writes_by_tests": []}
    for p in parts:
        out["outcomes"].update(p["outcomes"])
        out["collection_errors"].update(p["collection_errors"])
        out["failures"].update(p.get("failures") or {})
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
    exp = json.load(open(os.path.join(ROOT, "artifacts/eng9b_f1/EXPECTED_CHANGES.json")))
    rec = dict(compare(b, e, lane, exp), E_series=sb, F_series=se)
    json.dump(rec, open(out, "w"), indent=1)
    print("compare", sb, "vs", se, rec["verdict"], "ids", rec["ids_E"], rec["ids_F"], "differences",
          rec["n_differences"], "unexpected", len(rec["unexpected_differences"]), "message differences", len(rec["failure_message_differences"]), "missing new",
          rec["registered_new_missing_on_F"])
    for d in rec["unexpected_differences"][:40]:
        print("  UNEXPECTED", d["id"], d["E"], "->", d["F"])
    return 0 if rec["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
