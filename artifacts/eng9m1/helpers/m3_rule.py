"""ENG9-M1 M3: write the expectation rule before any P or BF suite run -> artifacts/eng9m1/EXPECTED_RULE.json."""
# Prior art: none known to me (a registration written before the gated runs).
import datetime
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
AC = [f"artifacts/{d}/EXPECTED_CHANGES.json" for d in ("eng9a", "eng9a_f1", "eng9c", "eng9c_f1")]
M, C, CF, BF = "artifacts/eng9m1/suite/", "artifacts/eng9c/suite/", "artifacts/eng9c_f1/suite/", "artifacts/eng9b_f1/suite/"
RULES = {
    "E1": "core group: every ID of an A+C-owned file expects D's outcome in the lane",
    "E2": "core group: every ID of a B-owned file expects BF's outcome in the lane",
    "E3 agree": "every other ID on which D and BF give the same outcome in the lane expects that outcome",
    "E3 split": "every other ID on which D and BF differ: if the intended records of exactly one side list the ID for the lane, that "
                "side's recorded run supplies the outcome (A+C: D, B: BF); if a listing record also states an outcome for the lane and it "
                "differs from that run, the ID goes to class R",
    "E4": "an ID outside the owned files that only one of D and BF has goes to class R",
    "E5": "tcs group: every ID expects BF's outcome in the lane; lane gpu expects B0's (artifacts/eng9b_f1/suite/gpu_tcs_F)",
    "class R": "E4 IDs, and split IDs listed by both sides or by neither: reported for the lead's ruling, neither a pass nor a stop",
    "class M": "an ID failing on both sides whose normalised failure message (scripts/eng9m1_compare.py NORMAL and same_tail) differs from "
               "a series that gave its expectation: listed for the lead, not an outcome difference",
    "unexpected": "an ID with another outcome than its expectation, or present on one side only (P without an expectation, or an "
                  "expectation P does not have)"}


def main():
    own = json.load(open(os.path.join(ROOT, "artifacts/eng9m1/M0_PREMISES.json")))["ownership"]
    recs = []
    for p in AC:
        for i, c in enumerate(json.load(open(os.path.join(ROOT, p)))["changes"]):
            recs.append({"record": p, "side": "A+C", "ids": f"changes.{i}.ids", "expected": f"changes.{i}.expected.{{lane}}",
                         "lanes": c.get("lanes")})
    b, f = "artifacts/eng9b/EXPECTED_CHANGES.json", "artifacts/eng9b_f1/EXPECTED_CHANGES.json"
    recs += [{"record": b, "side": "B", "ids": "intended.new_ids_E_only.ids", "expected": "intended.new_ids_E_only.expected_E_outcome_{lane}", "lanes": None},
             {"record": b, "side": "B", "ids": "intended.same_ids_changed_file.ids", "expected": None, "lanes": None},
             {"record": f, "side": "B", "ids": "intended.new_ids_F_only.expected_F_outcome_cpu99", "expected": "intended.new_ids_F_only.expected_F_outcome_{lane}", "lanes": None},
             {"record": f, "side": "B", "ids": "intended.new_ids_F_only.expected_F_outcome_gpu", "expected": "intended.new_ids_F_only.expected_F_outcome_{lane}", "lanes": None},
             {"record": f, "side": "B", "ids": "intended.same_ids_changed_input.ids", "expected": None, "lanes": None}]
    sha = lambda p: json.load(open(os.path.join(ROOT, p)))["module_sha256"]
    suite = os.path.join(ROOT, "artifacts/eng9m1/suite")
    rec = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "suite_receipts_present_when_written": sorted(os.listdir(suite)) if os.path.isdir(suite) else [],
           "rules": RULES,
           "pass_rule": "per lane and group: the series is complete; every ID outside class R has its expected outcome; no ID on one side "
                        "only; the collection errors equal those D and BF both show; the series ran modules P and SF under the lane's "
                        "CUDA_VISIBLE_DEVICES",
           "ownership": {o: sorted(p for p, v in own.items() if v["owner"] == o) for o in ("A+C", "B")},
           "series": {"core": {l: {"D": f"{CF}{l}_D", "BF": f"{M}{l}_BF", "P": f"{M}{l}_P"} for l in ("cpu99", "cpuempty", "gpu")},
                      "tcs": {**{l: {"REF": f"{M}{l}tcs_BF", "P": f"{M}{l}tcs_P"} for l in ("cpu99", "cpuempty")},
                              "gpu": {"REF": BF + "gpu_tcs_F", "P": M + "gpu_tcs_P"}}},
           "lane_env": {"cpu99": "99", "cpuempty": "", "gpu": None},
           "records": recs, "P_modules": {"tensor_cuda": sha("artifacts/eng9m1/build/BUILD_P.json"),
                                          "tc_signal": sha("artifacts/eng9b_f1/build/BUILD_SF.json")},
           "collection_errors_expected": ["tensor_cuda/tests/test_selector_accuracy.py"],
           "classifier": "scripts/eng9m1_classify.py"}
    with open(os.path.join(ROOT, "artifacts/eng9m1/EXPECTED_RULE.json"), "x") as fh:
        json.dump(rec, fh, indent=1)
    print("rule written", rec["written_utc"], "suite dirs", rec["suite_receipts_present_when_written"], "records", len(recs), rec["P_modules"])


if __name__ == "__main__":
    main()
