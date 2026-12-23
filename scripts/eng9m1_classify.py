"""ENG9-M1 classifier: apply artifacts/eng9m1/EXPECTED_RULE.json to the suite series, per test ID.

  python3 -B -P scripts/eng9m1_classify.py expect <lane>[,<lane>]            -> artifacts/eng9m1/EXPECTED_<lane>.json (write-once)
  python3 -B -P scripts/eng9m1_classify.py classify <lane>[,<lane>] <out>    [--groups core,tcs]
      [--root <dir>]   read the rule, the EXPECTED files and the arm P and BF series under <dir> (constructed series)

Lanes cpu99, cpuempty, gpu. 'expect' reads the rule, series D, BF and B0 and the named records, never series P.
Prior art: a keyed diff of two outcome maps (ENG8-M1's classifier, this repo); three-way merge's rule that a change on
one side only is taken and a change on both is a conflict (diff3, Randy Smith 1988, unverified; lead to check: "diff3
three-way merge"). No other prior art known to me.
"""
import datetime
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from eng9m1_compare import NORMAL, same_tail  # noqa: E402

BASE = ROOT
OUT = "artifacts/eng9m1"
BAD = ("failed", "error")


def path(p):
    q = os.path.join(BASE, p)
    return q if p.startswith(OUT + "/") else os.path.join(ROOT, p)


def norm(tid):
    for m in ("tensor_cuda/tests/", "tc_signal/tests/", "tests/"):
        if tid.startswith(m):
            return tid
    for m in ("tensor_cuda/tests/", "tc_signal/tests/", "tests/"):
        i = tid.find("/" + m)
        if i >= 0:
            return tid[i + 1:]
    return tid


def series(p):
    f = path(os.path.join(p, "outcomes.json"))
    if not os.path.exists(f):
        raise SystemExit(f"series {p} has no outcomes.json")
    o = json.load(open(f))
    msg, env, i = {}, set(), 1
    while os.path.exists(q := path(os.path.join(p, f"part_{i}", "outcomes.json"))):
        r = json.load(open(q))
        env.add(r.get("CUDA_VISIBLE_DEVICES"))
        for k, v in r["failures"].items():
            for pat, rep in NORMAL:
                v = pat.sub(rep, v)
            msg[norm(k)] = v
        i += 1
    ids = {norm(k): v for k, v in o["outcomes"].items()}
    assert len(ids) == len(o["outcomes"]), p
    return {"path": p, "ids": ids, "messages": msg, "complete": o.get("complete"), "counts": o["counts"],
            "collection_errors": sorted(norm(k) for k in o["collection_errors"]),
            "modules": o.get("modules") or {"tensor_cuda": r.get("module_sha256")}, "env": sorted(env, key=str),
            "sha256": hashlib.sha256(open(f, "rb").read()).hexdigest(), "tree_writes": o.get("tree_writes_by_tests")}


def dig(d, dotted):
    for k in dotted.split("."):
        d = d[int(k)] if isinstance(d, list) else d.get(k)
        if d is None:
            return None
    return d


def listings(rule, lane):
    cache, out = {}, {}
    for e in rule["records"]:
        if e["lanes"] and lane not in e["lanes"]:
            continue
        rec = cache.setdefault(e["record"], json.load(open(path(e["record"]))))
        field = e["expected"].replace("{lane}", lane) if e["expected"] else None
        exp = (dig(rec, field) if field else None) or {}
        for i in dig(rec, e["ids"]):
            out.setdefault(norm(i), []).append({"side": e["side"], "record": e["record"], "ids_field": e["ids"],
                                                "expected_field": field if i in exp else None, "expected": exp.get(i)})
    return out


def expect_core(rule, lane, d, b):
    owner = {f: o for o, fs in rule["ownership"].items() for f in fs}
    lst = listings(rule, lane)
    want, class_r, split = {}, {}, {}
    for t in sorted(set(d["ids"]) | set(b["ids"])):
        o = owner.get(t.split("::")[0])
        vd, vb = d["ids"].get(t), b["ids"].get(t)
        if o:
            v, r, s = (vd, "E1", "D") if o == "A+C" else (vb, "E2", "BF")
            if v is not None:
                want[t] = {"expect": v, "rule": r, "from": [s]}
        elif vd is None or vb is None:
            class_r[t] = {"rule": "E4", "D": vd, "BF": vb, "listed_by": lst.get(t, [])}
        elif vd == vb:
            want[t] = {"expect": vd, "rule": "E3 agree", "from": ["D", "BF"]}
        else:
            l = lst.get(t, [])
            sides = {x["side"] for x in l}
            if len(sides) != 1:
                class_r[t] = {"rule": "E3 split, listed by " + ("both sides" if sides else "neither side"), "D": vd, "BF": vb, "listed_by": l}
                continue
            s = "D" if sides == {"A+C"} else "BF"
            v = vd if s == "D" else vb
            stated = [x for x in l if x["expected"] is not None]
            if any(x["expected"] != v for x in stated):
                class_r[t] = {"rule": "E3 split, the record's stated outcome differs from the lane's run", "D": vd, "BF": vb, "listed_by": l}
                continue
            want[t] = {"expect": v, "rule": "E3 split", "from": [s]}
            split[t] = {"D": vd, "BF": vb, "expect": v, "supplied_by": s, "listed_by": l}
    return want, class_r, split


def count(want):
    c = {}
    for w in want.values():
        c.setdefault(w["rule"], {}).setdefault(w["expect"], 0)
        c[w["rule"]][w["expect"]] += 1
    return c


def expect(lanes):
    rpath = path(OUT + "/EXPECTED_RULE.json")
    rule = json.load(open(rpath))
    for lane in lanes:
        sc, st = rule["series"]["core"][lane], rule["series"]["tcs"][lane]
        d, b, ref = series(sc["D"]), series(sc["BF"]), series(st["REF"])
        want, class_r, split = expect_core(rule, lane, d, b)
        rec = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "lane": lane,
               "rule_sha256": hashlib.sha256(open(rpath, "rb").read()).hexdigest(),
               "P_series_present_when_written": {g: os.path.exists(path(rule["series"][g][lane]["P"] + "/outcomes.json")) for g in ("core", "tcs")},
               "references": {k: {x: s[x] for x in ("path", "sha256", "complete", "counts", "modules", "env", "collection_errors")}
                              for k, s in (("D", d), ("BF", b), ("tcs REF", ref))},
               "core": {"counts": count(want), "expected": want, "class_R": class_r, "E3_split": split,
                        "collection_errors": sorted(set(d["collection_errors"]) & set(b["collection_errors"])),
                        "collection_errors_D_and_BF_equal": d["collection_errors"] == b["collection_errors"]},
               "tcs": {"expected": {t: {"expect": v, "rule": "E5", "from": ["REF"]} for t, v in ref["ids"].items()},
                       "class_R": {}, "E3_split": {}, "collection_errors": ref["collection_errors"]}}
        rec["tcs"]["counts"] = count(rec["tcs"]["expected"])
        if not all(s["complete"] for s in (d, b, ref)):
            raise SystemExit(f"a reference series of lane {lane} is not complete")
        with open(path(f"{OUT}/EXPECTED_{lane}.json"), "x") as f:
            json.dump(rec, f, indent=1)
        print("expect", lane, "core", rec["core"]["counts"], "class R", len(class_r), "split", len(split), "tcs", rec["tcs"]["counts"],
              "collection", rec["core"]["collection_errors"])
        for t, r in class_r.items():
            print("  R", t, r["rule"], "D", r["D"], "BF", r["BF"])


def classify(lane, group, rule):
    exp = json.load(open(path(f"{OUT}/EXPECTED_{lane}.json")))
    s = rule["series"][group][lane]
    e = exp[group]
    if not os.path.exists(path(s["P"] + "/outcomes.json")):
        return {"series": s["P"], "verdict": "NOT RUN"}
    p = series(s["P"])
    refs = {k: series(s[k]) for k in s if k != "P"}
    diffs, only_p, only_exp, rrows, class_m, matched, compared = [], [], [], [], [], {}, 0
    for t in sorted(set(p["ids"]) | set(e["expected"]) | set(e["class_R"])):
        g = p["ids"].get(t)
        if t in e["class_R"]:
            rrows.append({"id": t, "P": g, **e["class_R"][t], "message_P": p["messages"].get(t),
                          "messages": {k: r["messages"].get(t) for k, r in refs.items()}})
            continue
        w = e["expected"].get(t)
        if w is None:
            only_p.append({"id": t, "P": g})
        elif g is None:
            only_exp.append({"id": t, "rule": w["rule"], "expected": w["expect"]})
        elif g != w["expect"]:
            diffs.append({"id": t, "rule": w["rule"], "from": w["from"], "expected": w["expect"], "P": g, "message_P": p["messages"].get(t)})
        else:
            matched[w["rule"]] = matched.get(w["rule"], 0) + 1
            if g in BAD:
                compared += 1
                eq = {k: same_tail(refs[k]["messages"].get(t), p["messages"].get(t)) for k in w["from"]}
                if not all(eq.values()):
                    class_m.append({"id": t, "outcome": g, "rule": w["rule"], "message_equal_to": eq, "P": p["messages"].get(t),
                                    **{k: refs[k]["messages"].get(t) for k in w["from"]}})
    coll = p["collection_errors"] == e["collection_errors"]
    mods = p["modules"] == rule["P_modules"]
    env = p["env"] == [rule["lane_env"][lane]]
    n = len(diffs) + len(only_p) + len(only_exp)
    return {"series": s["P"], "series_sha256": p["sha256"], "complete": p["complete"], "P_ids": len(p["ids"]), "P_counts": p["counts"],
            "expected_ids": len(e["expected"]), "expected_counts_by_rule": e["counts"], "matched_by_rule": matched,
            "collection_errors": {"P": p["collection_errors"], "expected": e["collection_errors"], "equal": coll},
            "modules_P": p["modules"], "modules_are_P_and_SF": mods, "CUDA_VISIBLE_DEVICES": p["env"], "lane_env_ok": env,
            "tree_writes_by_tests": p["tree_writes"], "n_unexpected": n, "differences": diffs, "present_in_P_only": only_p,
            "present_in_expectation_only": only_exp, "class_R": rrows, "failures_compared_by_message": compared, "class_M": class_m,
            "verdict": "PASS" if p["complete"] and not n and coll and mods and env else "FAIL"}


def main():
    global BASE
    a = sys.argv
    if "--root" in a:
        BASE = os.path.abspath(a[a.index("--root") + 1])
    lanes = a[2].split(",")
    if a[1] == "expect":
        return expect(lanes)
    groups = (a[a.index("--groups") + 1] if "--groups" in a else "core,tcs").split(",")
    rpath = path(OUT + "/EXPECTED_RULE.json")
    rule = json.load(open(rpath))
    res = {"rule_sha256": hashlib.sha256(open(rpath, "rb").read()).hexdigest(), "pass_rule": rule["pass_rule"],
           "lanes": {l: {g: classify(l, g, rule) for g in groups} for l in lanes}}
    rows = [(l, g, v) for l, gs in res["lanes"].items() for g, v in gs.items()]
    res["verdict"] = "PASS" if all(v["verdict"] == "PASS" for _, _, v in rows) else "FAIL"
    with open(path(a[3]), "w") as f:
        json.dump(res, f, indent=1)
    for l, g, v in rows:
        print("lane", l, g, v["verdict"], *(() if v["verdict"] == "NOT RUN" else
              ("ids", v["P_ids"], "matched", v["matched_by_rule"], "unexpected", v["n_unexpected"], "class R", len(v["class_R"]),
               "class M", len(v["class_M"]), "of", v["failures_compared_by_message"], "collection equal", v["collection_errors"]["equal"])))
        for d in (v.get("differences") or [])[:40]:
            print("   DIFF", d["id"], d["rule"], d["expected"], "->", d["P"])
    print("verdict", res["verdict"])
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
