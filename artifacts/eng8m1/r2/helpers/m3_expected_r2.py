"""ENG8-M1 r2 M3: EXPECTED_P2.json from records only (round 1 helper with the r2 changes: f3_models E3 exact rule, E2 premise citations) (H3 and J series, the eight intended-changes records, test sources)."""
import datetime
import json
import os
import sys

ROOT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "artifacts/eng8m1/r2/EXPECTED_P2.json")
LANES = ("99", "empty", "gpu")
H3 = {"99": "artifacts/eng8h_f4/suite/cpu99_H3", "empty": "artifacts/eng8h_f4/suite/cpuempty_H3",
      "gpu": "artifacts/eng8h_f4/suite/gpu_H3"}
J = {"99": "artifacts/eng8a_f5/suite/cpu99_J", "empty": "artifacts/eng8a_f5/suite/cpu99_J",
     "gpu": "artifacts/eng8a_f5/suite/gpu_J"}
EIGHT = ["eng8a_f1", "eng8a_f2", "eng8a_f3", "eng8a_f4", "eng8a_f5", "narrowf1", "narrowf2", "narrowf3"]
T = "tensor_cuda/tests/"
OWN_E2 = [T + "test_eng8a_gpu.py", T + "test_eng8a_stand_in.py"]
OWN_E3 = [T + n for n in ("test_narrow_f1_models.py", "test_narrow_f1_refusals.py", "test_narrow_f2_models.py",
                         "test_narrow_f2_refusals.py", "test_narrow_f2_row0.py", "test_narrow_f3_counter.py",
                         "test_narrow_f3_models.py", "test_narrow_f3_refusals.py", "test_narrow_i1_models.py",
                         "test_narrow_i1_refusals.py")]
OWN_H = [T + n for n in ("test_bwdf1_zero_extent.py", "test_bwdf2_fixes.py", "test_eng4_matmul.py",
                        "test_eng6_operand_contracts.py", "test_eng8h_host_guard.py")]
SUPPORT = {"eng8a": [T + "support/eng8_fakert.c"], "eng8h": [T + "support/eng8h_fakert.c"]}
RETIRED = [T + "test_eng8h_host_guard.py::" + n for n in (
    "test_f3_cross_entropy_empty_host_onehot_refused_before_any_call[xent_2x0_2x0_fp32]",
    "test_f3_cross_entropy_empty_host_onehot_refused_before_any_call[xent_2x0_2x0_fp16]",
    "test_f3_cross_entropy_empty_host_onehot_refused_before_any_call[xent_2x1_1x0_fp32]",
    "test_f3_cross_entropy_empty_host_onehot_broadcast_error_kept")]
COND_MODULE = "module-level skipif: CUDA_VISIBLE_DEVICES != '99' or the package-parent variable unset"
E3_CONDITIONS = {
    T + "test_narrow_f1_models.py": [["test_narrow_f1_models.py:41", "pytest.skip(\"Build B's copied tree is absent\")"]],
    T + "test_narrow_f1_refusals.py": [["test_narrow_f1_refusals.py:26-27", COND_MODULE + " (NARROWF1_PACKAGE_PARENT); "
                                        "reason 'NARROW-F1 rows run with CUDA_VISIBLE_DEVICES=99 and NARROWF1_PACKAGE_PARENT'"],
                                       ["test_narrow_f1_refusals.py:66", "pytest.skip(rec['verdict_reason']) when a record's verdict is NOT RUN"]],
    T + "test_narrow_f2_models.py": [],
    T + "test_narrow_f2_refusals.py": [["test_narrow_f2_refusals.py:26-27", COND_MODULE + " (NARROWF1_PACKAGE_PARENT); "
                                        "reason 'NARROW-F1 rows run with CUDA_VISIBLE_DEVICES=99 and NARROWF1_PACKAGE_PARENT'"],
                                       ["test_narrow_f2_refusals.py:66", "pytest.skip(rec['verdict_reason']) when a record's verdict is NOT RUN"]],
    T + "test_narrow_f2_row0.py": [["test_narrow_f2_row0.py:67", "pytest.skip(\"Build F's copied tree is absent\")"]],
    T + "test_narrow_f3_counter.py": [["test_narrow_f3_counter.py:78", "pytest.skip(\"Build B's copied tree is absent\")"]],
    T + "test_narrow_f3_models.py": [["test_narrow_f3_models.py:35-36", "pytest.skip(\"Build G's copied tree is absent\") in skip_if_arm_absent (arm G rows), at 1c4594080"],
                                     ["test_narrow_f3_models.py:90-91", "pytest.skip(\"arm U's sources are not selected (NARROWF3_PACKAGE_PARENT unset)\") (the two U-form substitution rows), at 1c4594080"]],
    T + "test_narrow_f3_refusals.py": [["test_narrow_f3_refusals.py:19-20", COND_MODULE + " (NARROWF1_PACKAGE_PARENT); "
                                        "reason 'NARROW-F1 rows run with CUDA_VISIBLE_DEVICES=99 and NARROWF1_PACKAGE_PARENT'"],
                                       ["test_narrow_f3_refusals.py:59", "pytest.skip(rec['verdict_reason']) when a record's verdict is NOT RUN"]],
    T + "test_narrow_i1_models.py": [],
    T + "test_narrow_i1_refusals.py": [["test_narrow_i1_refusals.py:23-24", COND_MODULE + " (NARROWI1_PACKAGE_PARENT); "
                                        "reason 'NARROW-I1 rows run with CUDA_VISIBLE_DEVICES=99 and NARROWI1_PACKAGE_PARENT'"]],
}
SOURCE_NOTES = {}
G_REASON = "Build G's copied tree is absent"
U_REASON = "arm U's sources are not selected (NARROWF3_PACKAGE_PARENT unset)"
U_SUBST = ("test_a1_rev2_substitution_fails_on_each_form[gm4_blend_lo_minus_tid-U]", "test_a1_rev2_substitution_fails_on_each_form[gm5_blend_bound_lo-U]")
F3 = T + "test_narrow_f3_models.py"
F1B = "artifacts/eng8p_f1/F1b.xml"


def norm(tid):
    if tid.startswith(("tensor_cuda/tests/", "tests/")):
        return tid
    for marker in ("tensor_cuda/tests/", "tests/"):
        i = tid.find("/" + marker)
        if i >= 0:
            return tid[i + 1:]
    return tid


def series(d):
    o = json.load(open(os.path.join(ROOT, d, "outcomes.json")))
    return o, {norm(k): v for k, v in o["outcomes"].items()}


def fileof(tid):
    return tid.split("::")[0]


def word(s):
    return s.split()[0].strip("(),;:") if isinstance(s, str) and s.strip() else None


def record_entries():
    """Every (record, entry path, ids, after-outcome per lane or None, field) found in the eight records."""
    out = []
    for name in EIGHT:
        path = f"artifacts/{name}/INTENDED_CHANGES.json"
        r = json.load(open(os.path.join(ROOT, path)))
        if name in ("eng8a_f1", "eng8a_f2"):
            eno = r["expected_new_outcomes"]
            for i, c in enumerate(r["changes"]):
                base = os.path.basename(c["file"])
                after = {"99": word(eno["CPU lane 99"].get(f"{base} new IDs")),
                         "empty": None, "gpu": word(eno["GPU"].get(f"{base} new IDs"))}
                out.append({"record": path, "entry": f"changes[{i}]", "ids": c["test_ids"], "after": after,
                            "field": f"expected_new_outcomes['CPU lane 99'|'GPU']['{base} new IDs'] (lane empty not stated)"})
        elif name.startswith("eng8a_f"):
            for sec, v in r.items():
                if not isinstance(v, dict) or "changes" not in v:
                    continue
                lane = "gpu" if sec.endswith("_gpu") else "99"
                for i, c in enumerate(v["changes"]):
                    after = {l: None for l in LANES}
                    after[lane] = word(c.get("expected"))
                    out.append({"record": path, "entry": f"{sec}.changes[{i}] (kind {c.get('kind')})", "ids": c["test_ids"],
                                "after": after, "field": f"{sec}.changes[{i}].expected (lane {lane})"})
        elif name in ("narrowf1", "narrowf2"):
            out.append({"record": path, "entry": "new_test_ids", "ids": r["new_test_ids"],
                        "after": {l: None for l in LANES}, "field": "none: new_test_ids lists IDs without an outcome"})
        elif name == "narrowf3":
            for i, c in enumerate(r["existing_test_ids_changed"]):
                out.append({"record": path, "entry": f"existing_test_ids_changed[{i}]", "ids": [c["id"]],
                            "after": {l: word(c["after_A1_2_rebase"]) for l in LANES},
                            "field": "after_A1_2_rebase (the accepted tip carries the A1-2 rebase: "
                                     "tensor_cuda/tests/test_narrow_i1_models.py:40-41 '# NARROW-F3 A1-2' and the read of "
                                     "artifacts/narrowf3/G5_II.json; the other after field, after_R_L2_path, names the "
                                     "intermediate R-L2 path)",
                            "other_after_fields": {k: v for k, v in c.items() if k.startswith("after_") and k != "after_A1_2_rebase"},
                            "before": c["before"]})
            out.append({"record": path, "entry": "new_test_ids", "ids": r["new_test_ids"],
                        "after": {l: None for l in LANES}, "field": "none: new_test_ids lists IDs without an outcome"})
    return out


def main():
    h3, h3o, jo, jx = {}, {}, {}, {}
    for l in LANES:
        h3[l], h3o[l] = series(H3[l])
        jx[l], jo[l] = series(J[l])
    premise = {"rule": "E2 premise: every eng8a-file ID present in H3 has the same outcome in cpu99_H3 and cpuempty_H3",
               "ids": 0, "mismatches": [], "missing_in_empty": [], "counts": {}}
    for k, v in h3o["99"].items():
        if fileof(k) in OWN_E2:
            premise["ids"] += 1
            premise["counts"][v] = premise["counts"].get(v, 0) + 1
            if k not in h3o["empty"]:
                premise["missing_in_empty"].append(k)
            elif h3o["empty"][k] != v:
                premise["mismatches"].append([k, v, h3o["empty"][k]])
    premise["holds"] = not premise["mismatches"] and not premise["missing_in_empty"]
    entries = record_entries()
    exp = {l: {} for l in LANES}
    overrides, conflicts, class_r, catalogue = [], [], {l: {} for l in LANES}, []
    for l in LANES:
        for k, v in h3o[l].items():
            f = fileof(k)
            if k in RETIRED or f in OWN_E2:
                continue
            if f in OWN_E3:
                exp[l][k] = {"expect": v, "rule": "E3 (H3 ran it; H3 outcome)", "source": H3[l]}
            else:
                exp[l][k] = {"expect": v, "rule": "E4 (H3 outcome)" + (" eng8h-owned file" if f in OWN_H else ""),
                             "source": H3[l]}
        for k, v in jo[l].items():
            if fileof(k) in OWN_E2:
                exp[l][k] = {"expect": v, "rule": "E2 (Build J)", "source": J[l]}
    for e in entries:
        applied = {"E2_governed": 0, "E3_new_ids_rule": 0, "E4_or_E3_h3_override": 0, "class_R": 0}
        for tid in e["ids"]:
            t = norm(tid)
            f = fileof(t)
            for l in LANES:
                if f in OWN_E2:
                    applied["E2_governed"] += 1
                    continue
                in_h3 = t in h3o[l]
                if f in OWN_E3 and not in_h3:
                    applied["E3_new_ids_rule"] += 1
                    continue
                after = e["after"].get(l)
                if after is None:
                    applied["class_R"] += 1
                    class_r[l][t] = {"record": e["record"], "entry": e["entry"], "field": e["field"],
                                     "h3_outcome": h3o[l].get(t)}
                    exp[l].pop(t, None)
                    continue
                prev = next((o for o in overrides if o["id"] == t and o["lane"] == l), None)
                if prev and prev["after"] != after and prev["record"].split("/")[1][:5] != e["record"].split("/")[1][:5]:
                    conflicts.append({"id": t, "lane": l, "a": prev, "b": {"record": e["record"], "after": after}})
                ov = {"id": t, "lane": l, "record": e["record"], "entry": e["entry"], "field": e["field"], "after": after,
                      "h3_outcome": h3o[l].get(t)}
                overrides = [o for o in overrides if not (o["id"] == t and o["lane"] == l)] + [ov]
                exp[l][t] = {"expect": after, "rule": "E4 override" if f not in OWN_E3 else "E3 (H3 ran it) record override",
                             "source": f"{e['record']} {e['entry']} {e['field'].split(' (')[0]}"}
                applied["E4_or_E3_h3_override"] += 1
        catalogue.append({"record": e["record"], "entry": e["entry"], "n_ids": len(e["ids"]),
                          "files": sorted({fileof(norm(x)) for x in e["ids"]}), "field": e["field"],
                          "after_by_lane": e["after"], "applied_id_lane_pairs": applied,
                          **({"other_after_fields": e["other_after_fields"], "before": e["before"]} if "before" in e else {})})
    import xml.etree.ElementTree as ET

    def xml_ids(path):
        out = {}
        for tc in ET.parse(os.path.join(ROOT, path)).getroot().iter("testcase"):
            tid = tc.get("classname").replace(".", "/") + ".py::" + tc.get("name")
            sk = tc.find("skipped")
            bad = tc.find("failure") is not None or tc.find("error") is not None
            out[tid] = ("skipped" if sk is not None else "failed" if bad else "passed", sk.get("message") if sk is not None else None)
        return out
    f1b = xml_ids(F1B)
    f3_rows, f3_check = {}, []
    for tid, (o, msg) in sorted(f1b.items()):
        name = tid.split("::", 1)[1]
        if not name.endswith(("-G]", "-U]")) or fileof(tid) != F3:
            raise SystemExit(f"f3_models ID outside the -G/-U rule: {tid}")
        if name.endswith("-G]"):
            want, why = "skipped", G_REASON
        elif name in U_SUBST:
            want, why = "skipped", U_REASON
        else:
            want, why = "passed", None
        f3_rows[tid] = {"expect": want, "skip_reason": why}
        f3_check.append([tid, want, o, msg == why if want == "skipped" else msg is None, ])
    f3_disagree = [r for r in f3_check if r[1] != r[2] or r[3] is not True]
    for l in LANES:
        for tid, v in f3_rows.items():
            assert tid not in h3o[l]
            exp[l][tid] = {"expect": v["expect"], "rule": "E3 (f3_models, ENG8P-F1 rule)",
                           "source": "orders/ENG8_MERGE_CHECK_M1_R2.md E3; ID set and cross-check: " + F1B, "skip_reason": v["skip_reason"]}
    f3_summary = {"ids": len(f3_rows), "by_outcome": {k: sum(1 for v in f3_rows.values() if v["expect"] == k) for k in ("passed", "skipped")},
                  "G_rows_skipped": sum(1 for t in f3_rows if t.endswith("-G]")), "U_substitution_rows_skipped": sum(1 for t in f3_rows if t.split("::")[1] in U_SUBST),
                  "other_U_rows_passed": sum(1 for t, v in f3_rows.items() if t.endswith("-U]") and t.split("::")[1] not in U_SUBST),
                  "cross_check_against_F1b_disagreements": f3_disagree, "ID_set_source": F1B, "skip_reasons": {"G": G_REASON, "U": U_REASON}}
    # E2 premises (r2): ENG8P-F1 F1d and round 1's lane-empty run of test_eng8a_gpu.py, both against cpu99_J
    e2_prem = {"rule": "lane empty takes cpu99_J: (a) ENG8P-F1 F1d: all 170 test_eng8a_stand_in.py IDs equal J in both lanes (F1d_99.xml, F1d_empty.xml, F1d_compare.txt); "
                       "(b) ENG8-M1 round 1's lane-empty run (suite/cpuempty_P) of test_eng8a_gpu.py equals J"}
    for lane, path in (("99", "artifacts/eng8p_f1/F1d_99.xml"), ("empty", "artifacts/eng8p_f1/F1d_empty.xml")):
        xr = {k: v[0] for k, v in xml_ids(path).items()}
        jref = {k: v for k, v in jo["99"].items() if fileof(k) == T + "test_eng8a_stand_in.py"}
        e2_prem[f"F1d_{lane}"] = {"receipt": path, "ids_in_run": len(xr), "ids_in_J": len(jref), "missing": sorted(set(jref) - set(xr)),
                                  "extra": sorted(set(xr) - set(jref)), "outcome_diffs": sorted(k for k in jref if k in xr and xr[k] != jref[k])}
    r1 = json.load(open(os.path.join(ROOT, "artifacts/eng8m1/suite/cpuempty_P/outcomes.json")))
    r1o = {norm(k): v for k, v in r1["outcomes"].items()}
    jg = {k: v for k, v in jo["99"].items() if fileof(k) == T + "test_eng8a_gpu.py"}
    e2_prem["round1_empty_test_eng8a_gpu"] = {"receipt": "artifacts/eng8m1/suite/cpuempty_P/outcomes.json (round 1, read-only)", "ids_in_J": len(jg),
                                              "missing": sorted(set(jg) - set(r1o)), "outcome_diffs": sorted(k for k in jg if k in r1o and r1o[k] != jg[k])}
    e2_prem["holds"] = all(not (e2_prem[x]["missing"] or e2_prem[x]["outcome_diffs"] or e2_prem[x].get("extra")) for x in ("F1d_99", "F1d_empty", "round1_empty_test_eng8a_gpu"))
    try:
        r1c = json.load(open(os.path.join(ROOT, "artifacts/eng8m1/EXPECTED_P.json")))["counts"]
    except Exception:
        r1c = None
    rec = {
        "written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "order": "orders/ENG8_MERGE_CHECK_M1_R2.md M3 (written before P2's first suite run; amends orders/ENG8_MERGE_CHECK_M1.md M3)",
        "id_form": "pytest node IDs relative to the suite tree root (norm() of scripts/eng8h_compare.py)",
        "lanes": {"99": "CUDA_VISIBLE_DEVICES=99", "empty": "CUDA_VISIBLE_DEVICES empty", "gpu": "GPU visible (staged lines)"},
        "references": {"H3": H3, "J": J, "intended_records": [f"artifacts/{n}/INTENDED_CHANGES.json" for n in EIGHT], "ENG8P_F1": "artifacts/eng8p_f1/ (F1b.xml, F1d_99.xml, F1d_empty.xml, F1d_compare.txt)"},
        "ownership": {"eng8a_E2": OWN_E2, "narrowi1_E3": OWN_E3, "eng8h": OWN_H, "support_files_no_ids": SUPPORT},
        "E1_retired_absent": RETIRED,
        "E2_premise": premise, "E2_premise_r2": e2_prem, "E3_f3_models": f3_summary, "round1_counts": r1c,
        "E3_rule": "an ID of a narrowi1-owned file that H3 did not run is expected 'passed', or 'skipped' with a reason "
                   "that is one of that file's own written skip conditions (listed below with file:line); an ID H3 ran "
                   "keeps H3's outcome unless a narrowi1 record lists it with an after-outcome",
        "E3_skip_conditions": E3_CONDITIONS,
        "E3_source_notes": SOURCE_NOTES,
        "E3_reading": "outcomes.json carries no skip reason: the classifier checks outcome in {passed, skipped}; skip "
                      "reasons of E3 skips are read separately from the series' junit.xml against the conditions above",
        "E4_rule": "every other ID: H3's outcome in the same lane, unless a later lane round's intended record lists the "
                   "same ID with an after-outcome (latest round wins); an entry without a stated after-outcome -> class R",
        "E4_overrides": overrides,
        "E4_conflicts": conflicts,
        "record_catalogue": catalogue,
        "class_R": class_r,
        "E5_rule": "an ID in a file no lane owns and that H3 did not run is expected 'passed'",
        "collection_errors": {l: sorted(norm(k) for k in h3[l]["collection_errors"]) for l in LANES},
        "expected": exp,
        "counts": {l: {"exact_ids": len(exp[l]),
                       "by_rule": {r: sum(1 for v in exp[l].values() if v["rule"] == r)
                                   for r in sorted({v["rule"] for v in exp[l].values()})},
                       "class_R": len(class_r[l])} for l in LANES},
    }
    if os.path.exists(OUT):
        raise SystemExit("EXPECTED_P2.json exists (write-once)")
    with open(OUT, "x") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec["counts"], indent=1))
    print("E2 premise r2 holds", e2_prem["holds"], "f3", f3_summary["by_outcome"], "disagree", len(f3_disagree))
    print("premise", premise["ids"], premise["counts"], premise["holds"], "overrides", len(overrides), "conflicts",
          len(conflicts), "class R", {l: len(class_r[l]) for l in LANES})
    for c in catalogue:
        print(c["record"], c["entry"], c["n_ids"], c["applied_id_lane_pairs"])


if __name__ == "__main__":
    main()
