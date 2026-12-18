"""ENG8-M1 r2 M4 E3 reading: skip messages of narrowi1-file IDs (junit.xml) against EXPECTED_P2's conditions; f3_models rows exactly."""
import collections
import glob
import json
import os
import sys
import xml.etree.ElementTree as ET

ROOT = sys.argv[1]
exp = json.load(open(os.path.join(ROOT, "artifacts/eng8m1/r2/EXPECTED_P2.json")))
E3 = set(exp["ownership"]["narrowi1_E3"])
F3 = "tensor_cuda/tests/test_narrow_f3_models.py"
ALLOWED = {
    "module": ["NARROW-F1 rows run with CUDA_VISIBLE_DEVICES=99 and NARROWF1_PACKAGE_PARENT",
               "NARROW-I1 rows run with CUDA_VISIBLE_DEVICES=99 and NARROWI1_PACKAGE_PARENT"],
    "copied_tree": ["Build B's copied tree is absent", "Build F's copied tree is absent"],
}
out = {"rule": "a skipped narrowi1-file ID passes E3 when its junit skip message is one of its file's written conditions "
               "(module-level skipif reason, a 'copied tree is absent' skip, or a record's verdict_reason); the 78 "
               "test_narrow_f3_models.py IDs must equal EXPECTED_P2's exact ID set, each with its exact outcome and skip reason",
       "lanes": {}}
for lane, s in (("99", "cpu99_P2"), ("empty", "cpuempty_P2")):
    rows, by = {}, collections.Counter()
    f3_seen = {}
    for p in sorted(glob.glob(os.path.join(ROOT, f"artifacts/eng8m1/r2/suite/{s}/part_*/junit.xml"))):
        for tc in ET.parse(p).getroot().iter("testcase"):
            tid = tc.get("classname").replace(".", "/") + ".py::" + tc.get("name")
            f = tid.split("::")[0]
            sk = tc.find("skipped")
            if f == F3:
                bad = tc.find("failure") is not None or tc.find("error") is not None
                msg = sk.get("message", "") if sk is not None else None
                text = None if msg is None else (msg.split(": ", 1)[1] if msg.startswith("Skipped: ") else msg)
                f3_seen[tid] = ("skipped" if sk is not None else "failed" if bad else "passed", text)
            if sk is None or f not in E3 or f == F3:
                continue
            msg = sk.get("message", "")
            text = msg.split(": ", 1)[1] if msg.startswith("Skipped: ") else msg
            conds = exp["E3_skip_conditions"][f]
            kind = None
            if text in ALLOWED["module"] and any("module-level skipif" in c[1] for c in conds):
                kind = "module-level skipif (" + next(c[0] for c in conds if "module-level" in c[1]) + ")"
            elif text in ALLOWED["copied_tree"] and any(text in c[1] for c in conds):
                kind = "copied tree absent (" + next(c[0] for c in conds if text in c[1]) + ")"
            elif any("verdict_reason" in c[1] for c in conds):
                kind = "verdict_reason (unverified text: " + text[:120] + ")"
            rows[tid] = {"message": text, "condition": kind, "ok": kind is not None and not kind.startswith("verdict_reason")}
            by[(f.split("/")[-1], kind)] += 1
    want = {k: v for k, v in exp["expected"][lane].items() if k.startswith(F3 + "::")}
    f3_bad = []
    for tid in sorted(set(want) | set(f3_seen)):
        w, g = want.get(tid), f3_seen.get(tid)
        if w is None or g is None or g[0] != w["expect"] or (w["expect"] == "skipped" and g[1] != w["skip_reason"]):
            f3_bad.append({"id": tid, "expected": None if w is None else [w["expect"], w["skip_reason"]], "observed": g})
    bad = {k: v for k, v in rows.items() if not v["ok"]}
    out["lanes"][lane] = {"skipped_e3_ids_other_files": len(rows),
                          "by_file_and_condition": {f"{a} | {b}": n for (a, b), n in sorted(by.items(), key=str)},
                          "not_matched": bad,
                          "f3_models": {"expected_ids": len(want), "observed_ids": len(f3_seen),
                                        "observed_by_outcome_and_reason": {f"{k[0]} | {k[1]}": n for k, n in sorted(collections.Counter(f3_seen.values()).items(), key=str)},
                                        "mismatches": f3_bad},
                          "verdict": "PASS" if not bad and not f3_bad else "CHECK", "rows": rows}
    print(lane, len(rows), "other-file skips not matched", len(bad), "| f3_models expected", len(want), "observed", len(f3_seen), "mismatches", len(f3_bad))
    for k, n in sorted(by.items(), key=str):
        print("  ", n, k)
    print("   f3:", out["lanes"][lane]["f3_models"]["observed_by_outcome_and_reason"])
json.dump(out, open(os.path.join(ROOT, "artifacts/eng8m1/r2/M4_E3_SKIP_REASONS.json"), "w"), indent=1)
