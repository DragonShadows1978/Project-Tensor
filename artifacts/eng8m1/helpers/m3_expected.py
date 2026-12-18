"""ENG8-M1 M3: EXPECTED_P.json from records only (H3 and J series, the eight intended-changes records, test sources)."""
import datetime
import json
import os
import sys

ROOT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "artifacts/eng8m1/EXPECTED_P.json")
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
    T + "test_narrow_f3_models.py": [],
    T + "test_narrow_f3_refusals.py": [["test_narrow_f3_refusals.py:19-20", COND_MODULE + " (NARROWF1_PACKAGE_PARENT); "
                                        "reason 'NARROW-F1 rows run with CUDA_VISIBLE_DEVICES=99 and NARROWF1_PACKAGE_PARENT'"],
                                       ["test_narrow_f3_refusals.py:59", "pytest.skip(rec['verdict_reason']) when a record's verdict is NOT RUN"]],
    T + "test_narrow_i1_models.py": [],
    T + "test_narrow_i1_refusals.py": [["test_narrow_i1_refusals.py:23-24", COND_MODULE + " (NARROWI1_PACKAGE_PARENT); "
                                        "reason 'NARROW-I1 rows run with CUDA_VISIBLE_DEVICES=99 and NARROWI1_PACKAGE_PARENT'"]],
}
SOURCE_NOTES = {
    T + "test_narrow_f3_models.py": "source reading (not a prediction from P): TREES['G'] = tensor_cuda/build-narrowf2/G/src_root"
                                   "/tensor_cuda (test_narrow_f3_models.py:17), read by src_of (:27) without a skip; that "
                                   "tree is untracked (git ls-tree b966fce66: 0 files), so it is absent from a clean export",
}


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
    rec = {
        "written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "order": "orders/ENG8_MERGE_CHECK_M1.md M3 (written before P's first suite run)",
        "id_form": "pytest node IDs relative to the suite tree root (norm() of scripts/eng8h_compare.py)",
        "lanes": {"99": "CUDA_VISIBLE_DEVICES=99", "empty": "CUDA_VISIBLE_DEVICES empty", "gpu": "GPU visible (staged lines)"},
        "references": {"H3": H3, "J": J, "intended_records": [f"artifacts/{n}/INTENDED_CHANGES.json" for n in EIGHT]},
        "ownership": {"eng8a_E2": OWN_E2, "narrowi1_E3": OWN_E3, "eng8h": OWN_H, "support_files_no_ids": SUPPORT},
        "E1_retired_absent": RETIRED,
        "E2_premise": premise,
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
        raise SystemExit("EXPECTED_P.json exists (write-once)")
    with open(OUT, "x") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec["counts"], indent=1))
    print("premise", premise["ids"], premise["counts"], premise["holds"], "overrides", len(overrides), "conflicts",
          len(conflicts), "class R", {l: len(class_r[l]) for l in LANES})
    for c in catalogue:
        print(c["record"], c["entry"], c["n_ids"], c["applied_id_lane_pairs"])


if __name__ == "__main__":
    main()
