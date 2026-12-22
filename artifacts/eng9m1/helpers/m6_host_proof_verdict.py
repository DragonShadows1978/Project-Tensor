"""ENG9-M1 M6: the host-proof verdict, scripts/eng9c_f1_host_proof_verdict.py's rule plus the suite-line and classifier rows -> HOST_PROOF_VERDICT.json."""
# Prior art: scripts/eng9c_f1_host_proof_verdict.py (this repo). No other prior art known to me.
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    d = json.load(open(os.path.join(ROOT, "artifacts/eng9m1/HOST_PROOF.json")))
    rows = {}
    for r in d["rows"]:
        rec = r["record"] or {}
        need = None
        if r["exit"]:
            lines = [l for l in r["stderr_tail"].splitlines() if l[:1] != " " and "Error:" in l]
            need = lines[0] if lines else r["first_unmet_need"]
        rows[f"{r['kind']}_{r['arm']}"] = {"exit": r["exit"], "params": rec.get("params"), "frozen": rec.get("frozen"), "first_unmet_need": need,
                                           "refusal_raised": "was modified in place after the forward" in r["stderr_tail"],
                                           "terminal": "completed" if r["exit"] == 0 else "stand-in limit: " + str(need)[:160]}
    g = {a: rows[f"grapa_{a}"] for a in ("B", "P")}
    n = {}
    for s in ("cpu99_BF", "cpu99_P", "cpu99tcs_P"):
        o = json.load(open(os.path.join(ROOT, f"artifacts/eng9m1/suite/{s}/outcomes.json")))["outcomes"]
        n[s] = sum(not k.endswith("::<module skipped>") for k in o)
    collected = {k: v["ids_collected"] for k, v in d["suite_lines"].items()}
    checks = {"grapa completes on P and B with equal params and frozen counts": all(v["exit"] == 0 and v["params"]["missing_count"] == 0 and
              v["frozen"]["grad_defined"] == 0 for v in g.values()) and g["B"]["params"] == g["P"]["params"] and g["B"]["frozen"] == g["P"]["frozen"],
              "no saved-tensor refusal on any row": not any(v["refusal_raised"] for v in rows.values()),
              "voice stops at the same need on P and B": rows["voice_P"]["first_unmet_need"] == rows["voice_B"]["first_unmet_need"],
              "gf1 children complete": all(r["ok"] for r in d["gf1_values"].values()),
              "compare_arrays": d["compare_arrays"]["verdict"] == "PASS", "classifier on constructed series": d["classify"]["verdict"] == "PASS",
              "suite lines collect and pass the module check": all(r["ok"] for r in d["suite_lines"].values()),
              "collected IDs equal the CPU series' test IDs": collected == {"BF_core": n["cpu99_BF"], "P_core": n["cpu99_P"], "P_tcs": n["cpu99tcs_P"]}}
    res = {"rows": rows, "gf1_values": {a: {k: r[k] for k in ("ok", "exit", "cells", "module_sha256")} for a, r in d["gf1_values"].items()},
           "collected": collected, "cpu_series_test_ids": n, "checks": checks, "verdict": "PASS" if all(checks.values()) else "FAIL"}
    json.dump(res, open(os.path.join(ROOT, "artifacts/eng9m1/HOST_PROOF_VERDICT.json"), "w"), indent=1)
    print(res["verdict"], json.dumps(checks, indent=1), {k: (v["exit"], v["first_unmet_need"], v["params"], v["frozen"]) for k, v in rows.items()}, collected, n)


if __name__ == "__main__":
    main()
