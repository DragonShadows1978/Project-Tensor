"""ENG8-M1 M4 E3 reading: skip messages of narrowi1-file IDs from the series' junit.xml against EXPECTED_P's conditions."""
import collections
import glob
import json
import os
import sys
import xml.etree.ElementTree as ET

ROOT = sys.argv[1]
exp = json.load(open(os.path.join(ROOT, "artifacts/eng8m1/EXPECTED_P.json")))
E3 = set(exp["ownership"]["narrowi1_E3"])
ALLOWED = {
    "module": ["NARROW-F1 rows run with CUDA_VISIBLE_DEVICES=99 and NARROWF1_PACKAGE_PARENT",
               "NARROW-I1 rows run with CUDA_VISIBLE_DEVICES=99 and NARROWI1_PACKAGE_PARENT"],
    "copied_tree": ["Build B's copied tree is absent", "Build F's copied tree is absent"],
}
out = {"rule": "a skipped narrowi1-file ID passes E3 when its junit skip message is one of its file's written conditions "
               "(module-level skipif reason, a 'copied tree is absent' skip, or a record's verdict_reason)", "lanes": {}}
for lane, s in (("99", "cpu99_P"), ("empty", "cpuempty_P")):
    rows, by = {}, collections.Counter()
    for p in sorted(glob.glob(os.path.join(ROOT, f"artifacts/eng8m1/suite/{s}/part_*/junit.xml"))):
        for tc in ET.parse(p).getroot().iter("testcase"):
            sk = tc.find("skipped")
            if sk is None:
                continue
            tid = tc.get("classname").replace(".", "/") + ".py::" + tc.get("name")
            f = tid.split("::")[0]
            if f not in E3:
                continue
            msg = sk.get("message", "")
            text = msg.split(": ", 1)[1] if msg.startswith("Skipped: ") else msg
            conds = E3_C = exp["E3_skip_conditions"][f]
            kind = None
            if text in ALLOWED["module"] and any("module-level skipif" in c[1] for c in conds):
                kind = "module-level skipif (" + next(c[0] for c in conds if "module-level" in c[1]) + ")"
            elif text in ALLOWED["copied_tree"] and any(text in c[1] for c in conds):
                kind = "copied tree absent (" + next(c[0] for c in conds if text in c[1]) + ")"
            elif any("verdict_reason" in c[1] for c in conds):
                kind = "verdict_reason (unverified text: " + text[:120] + ")"
            rows[tid] = {"message": text, "condition": kind, "ok": kind is not None and not kind.startswith("verdict_reason")}
            by[(f.split("/")[-1], kind)] += 1
    bad = {k: v for k, v in rows.items() if not v["ok"]}
    out["lanes"][lane] = {"skipped_e3_ids": len(rows), "by_file_and_condition": {f"{a} | {b}": n for (a, b), n in sorted(by.items(), key=str)},
                          "not_matched": bad, "verdict": "PASS" if not bad else "CHECK", "rows": rows}
    print(lane, len(rows), "not matched", len(bad))
    for k, n in sorted(by.items(), key=str):
        print("  ", n, k)
json.dump(out, open(os.path.join(ROOT, "artifacts/eng8m1/M4_E3_SKIP_REASONS.json"), "w"), indent=1)
