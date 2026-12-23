"""ENG9-M1 M5: the export trees and the skip reason of every skipped ID in the lane-owned files -> artifacts/eng9m1/CLEAN_EXPORT.json."""
# Prior art: none known to me (a reading of pytest's junit records).
import collections
import datetime
import html
import json
import os
import re
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
S = os.path.join(ROOT, "artifacts/eng9m1/suite")
ENV = ("NARROWF1_PACKAGE_PARENT", "NARROWI1_PACKAGE_PARENT", "TC_APA2_FULL_SHAPES", "BWDF1_PKG_PARENT", "TC_BWD_R3_BP1_FIXTURES")


def main():
    rule = json.load(open(os.path.join(ROOT, "artifacts/eng9m1/EXPECTED_RULE.json")))
    owned = [f for fs in rule["ownership"].values() for f in fs]
    trees = {a: json.load(open(f"{S}/TREE_{a}.json")) for a in ("P", "BF")}
    out = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "trees": {a: {"commit": t["commit"], "overlay": t["overlay"], "files": t["files"], "manifest_sha256": t["manifest_sha256"],
                         "paths": t["paths"], "artifact_dirs": t["artifact_dirs"]} for a, t in trees.items()}, "arms": {}, "unresolved": []}
    reasons = {}
    for arm in ("P", "BF"):
        for lane in ("cpu99", "cpuempty"):
            for series in (f"{lane}_{arm}", f"{lane}tcs_{arm}"):
                o = json.load(open(f"{S}/{series}/outcomes.json"))
                skipped = {t for t, v in o["outcomes"].items() if v == "skipped" and t.split("::")[0] in owned}
                got = {}
                for i in range(1, o["parts"] + 1):
                    for c in ET.parse(f"{S}/{series}/part_{i}/junit.xml").getroot().iter("testcase"):
                        k = c.find("skipped")
                        tid = c.get("classname", "").replace(".", "/") + ".py::" + c.get("name", "")
                        if k is not None and tid in skipped:
                            got[tid] = (html.unescape(k.get("message") or ""), (k.text or "").split(": ")[0])
                for t in sorted(skipped):
                    if t not in got:
                        out["unresolved"].append([series, t])
                        continue
                    msg, loc = got[t]
                    m = re.search(r"/eng9m1_tree_[A-Z]+/(.+?):(\d+)$", loc)
                    where = f"{m.group(1)}:{m.group(2)}" if m else loc
                    f, line = (m.group(1), int(m.group(2))) if m else (None, 0)
                    src = open(os.path.join(f"/mnt/ForgeRealm/tmp/eng9m1_tree_{arm}", f)).read().splitlines() if f else []
                    cond = [f"{f}:{n}: {l.strip()}" for n, l in enumerate(src, 1) if msg and (msg in l or msg[:40] in l)]
                    r = reasons.setdefault(f"{msg} @ {where}", {"reason": msg, "raised_at": where, "raised_at_text": src[line - 1].strip() if src else None,
                                                                "reason_text_at": cond, "ids": collections.defaultdict(list)})
                    r["ids"][series].append(t)
    out["reasons"] = list(reasons.values())
    out["skipped_ids_per_series"] = {s: sum(len(r["ids"].get(s, [])) for r in reasons.values()) for a in ("P", "BF") for l in ("cpu99", "cpuempty")
                                     for s in (f"{l}_{a}", f"{l}tcs_{a}")}
    out["lane_variables_in_this_environment"] = {k: os.environ.get(k) for k in ENV}
    ok = not out["unresolved"] and all(not t["overlay"] for t in trees.values()) and all(r["reason_text_at"] for r in out["reasons"])
    out["verdict"] = "PASS" if ok else "FAIL"
    json.dump(out, open(os.path.join(ROOT, "artifacts/eng9m1/CLEAN_EXPORT.json"), "w"), indent=1)
    print(out["verdict"], out["skipped_ids_per_series"], "unresolved", len(out["unresolved"]))
    for r in out["reasons"]:
        print(" ", {k: len(v) for k, v in r["ids"].items()}, "|", r["reason"][:120], "|", r["raised_at"], "|", r["raised_at_text"][:80], "|", [x.split(": ")[0] for x in r["reason_text_at"]])


if __name__ == "__main__":
    main()
