"""ENG8-M1 r2 classifier (arm P2): scripts/eng8m1_classify.py with the literals in artifacts/eng8m1/r2/COPIED_SCRIPTS.json changed (BASE, arm P2, receipts, scratch, labels). Round 1 text: ENG8-M1 M4/M5 classifier: P's suite series per test ID against artifacts/eng8m1/r2/EXPECTED_P2.json.

  python3 -B -P scripts/eng8m1r2_classify.py [--lanes 99,empty] [--out <path>]
      lanes 99 and empty read artifacts/eng8m1/r2/suite/cpu99_P2 and cpuempty_P2 -> artifacts/eng8m1/r2/M4_CPU_CLASSIFY.json
      lane gpu reads artifacts/eng8m1/r2/suite/gpu_P2 -> artifacts/eng8m1/r2/M5_GPU_CLASSIFY.json

Reads only EXPECTED_P2.json and each series' merged outcomes.json. Exit 0 on PASS, 1 otherwise.

Prior art: a keyed diff of two outcome maps (scripts/eng8hf4_compare.py and scripts/eng8af3_compare.py, this repo);
no other prior art known to me.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERIES = {"99": "artifacts/eng8m1/r2/suite/cpu99_P2", "empty": "artifacts/eng8m1/r2/suite/cpuempty_P2",
          "gpu": "artifacts/eng8m1/r2/suite/gpu_P2"}
E3_ALLOWED = ("passed", "skipped")


def norm(tid):
    if tid.startswith(("tensor_cuda/tests/", "tests/")):
        return tid
    for marker in ("tensor_cuda/tests/", "tests/"):
        i = tid.find("/" + marker)
        if i >= 0:
            return tid[i + 1:]
    return tid


def lane_result(exp, lane, series_dir):
    path = os.path.join(ROOT, series_dir, "outcomes.json")
    if not os.path.exists(path):
        return {"series": series_dir, "present": False, "verdict": "NOT RUN"}
    o = json.load(open(path))
    got = {norm(k): v for k, v in o["outcomes"].items()}
    want = exp["expected"][lane]
    class_r = exp["class_R"][lane]
    retired = set(exp["E1_retired_absent"])
    e3_files = set(exp["ownership"]["narrowi1_E3"])
    e2_files = set(exp["ownership"]["eng8a_E2"])
    owned = e3_files | e2_files | set(exp["ownership"]["eng8h"])
    diffs, only_p, only_exp, r_rows, e3_rule, e5 = [], [], [], [], [], []
    counts = {}
    for tid in sorted(set(got) | set(want)):
        f = tid.split("::")[0]
        g = got.get(tid)
        if tid in class_r:
            r_rows.append({"id": tid, "P": g, **class_r[tid]})
            counts["class_R"] = counts.get("class_R", 0) + 1
            continue
        if tid in retired:
            diffs.append({"id": tid, "rule": "E1", "expected": "absent", "P": g})
            continue
        if tid in want:
            w = want[tid]
            if g is None:
                only_exp.append({"id": tid, "rule": w["rule"], "expected": w["expect"]})
            elif g != w["expect"]:
                diffs.append({"id": tid, "rule": w["rule"], "expected": w["expect"], "P": g, "source": w["source"]})
            else:
                counts[w["rule"]] = counts.get(w["rule"], 0) + 1
            continue
        if f in e3_files:
            row = {"id": tid, "rule": "E3 (new ID)", "P": g}
            e3_rule.append(row)
            if g in E3_ALLOWED:
                counts["E3 (new ID) " + g] = counts.get("E3 (new ID) " + g, 0) + 1
            else:
                diffs.append(dict(row, expected="passed or skipped (E3)"))
            continue
        if f not in owned:
            e5.append({"id": tid, "P": g})
            if g == "passed":
                counts["E5 passed"] = counts.get("E5 passed", 0) + 1
            else:
                diffs.append({"id": tid, "rule": "E5", "expected": "passed", "P": g})
            continue
        only_p.append({"id": tid, "P": g, "file_owner": "eng8a" if f in e2_files else "eng8h"})
    counts["E1 retired absent"] = sum(1 for t in retired if t not in got)
    coll_p = sorted(norm(k) for k in o["collection_errors"])
    coll_ok = coll_p == exp["collection_errors"][lane]
    complete = bool(o.get("complete"))
    unexpected = len(diffs) + len(only_p) + len(only_exp)
    ok = complete and unexpected == 0 and coll_ok
    return {"series": series_dir, "present": True, "complete": complete, "parts": o.get("parts"),
            "P_counts": o["counts"], "P_ids": len(got), "expected_exact_ids": len(want),
            "matched_counts_by_rule": counts,
            "collection_errors": {"P": coll_p, "expected": exp["collection_errors"][lane], "equal": coll_ok},
            "tree_writes_by_tests": o.get("tree_writes_by_tests"),
            "differences": diffs, "present_in_P_only": only_p, "present_in_expectation_only": only_exp,
            "n_unexpected": unexpected, "class_R": r_rows, "E3_new_id_rows": e3_rule, "E5_rows": e5,
            "verdict": "PASS" if ok else "FAIL"}


def main():
    lanes = (sys.argv[sys.argv.index("--lanes") + 1] if "--lanes" in sys.argv else "99,empty").split(",")
    default = "M5_GPU_CLASSIFY.json" if lanes == ["gpu"] else "M4_CPU_CLASSIFY.json"
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(ROOT, "artifacts/eng8m1/r2/", default)
    exp = json.load(open(os.path.join(ROOT, "artifacts/eng8m1/r2/EXPECTED_P2.json")))
    res = {"expected": "artifacts/eng8m1/r2/EXPECTED_P2.json", "expected_written_utc": exp["written_utc"],
           "pass_rule": "each series complete; every ID outside class R has its expectation's outcome (E1 absent, "
                        "E2/E4 exact, E3 new IDs passed or skipped, E5 passed); no ID on one side only; collection "
                        "errors equal H3's",
           "lanes": {l: lane_result(exp, l, SERIES[l]) for l in lanes}}
    res["verdict"] = "PASS" if all(v["verdict"] == "PASS" for v in res["lanes"].values()) else "FAIL"
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    for l, v in res["lanes"].items():
        if not v["present"]:
            print("lane", l, "NOT RUN")
            continue
        print("lane", l, v["verdict"], "complete", v["complete"], "P ids", v["P_ids"], "unexpected", v["n_unexpected"],
              "(differences", len(v["differences"]), "P only", len(v["present_in_P_only"]), "expectation only",
              len(v["present_in_expectation_only"]), ") class R", len(v["class_R"]), "collection equal",
              v["collection_errors"]["equal"])
    print("verdict", res["verdict"])
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
