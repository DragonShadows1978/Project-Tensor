"""ENG9-A A1-3: read HOST_PROOF.json; take each failed child's first unmet need from its traceback's exception line
(the helper took the last stderr line, which is tc_signal's at-exit message); check the GRAPA rows' definedness."""
import json, os, re
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
h = json.load(open(os.path.join(ROOT, "artifacts/eng9a/HOST_PROOF.json")))
rows = {}
for r in h["rows"]:
    key = f'{r["kind"]}_{r["arm"]}'
    exc = [l for l in r["stderr_tail"].splitlines() if re.match(r"^[A-Za-z_.]+(Error|Exception): ", l)]
    tb = [l.strip() for l in r["stderr_tail"].splitlines() if l.strip().startswith("File ")]
    rec = r["record"] or {}
    rows[key] = {"exit": r["exit"], "wall_s": r["wall_s"], "first_unmet_need": exc[0] if exc else None,
                 "raised_at": tb[-1] if tb else None, "frozen": rec.get("frozen"), "params": rec.get("params"),
                 "module_sha256": (rec.get("module") or {}).get("sha256")}
builds = {a: json.load(open(os.path.join(ROOT, f"artifacts/eng9a/build/BUILD_{a}.json")))["module_sha256"] for a in "BE"}
ge, gb = rows["grapa_E"], rows["grapa_B"]
checks = {
    "grapa_E_exit0_all_params_have_grad": ge["exit"] == 0 and ge["params"]["missing_count"] == 0 and ge["params"]["count"] > 0,
    "grapa_E_frozen_none_defined": ge["frozen"]["grad_defined"] == 0 and ge["frozen"]["count"] == 4,
    "grapa_B_frozen_defined_base_behaviour": gb["exit"] == 0 and gb["frozen"]["grad_defined"] > 0,
    "grapa_modules_match_receipts": ge["module_sha256"] == builds["E"] and gb["module_sha256"] == builds["B"],
    "voice_first_unmet_need_recorded": all(rows[k]["first_unmet_need"] for k in ("voice_E", "voice_B")),
    "compare_arrays_fixtures": h["compare_arrays"]["verdict"] == "PASS",
}
out = {"source": "artifacts/eng9a/HOST_PROOF.json", "rows": rows, "checks": checks,
       "verdict": "PASS" if all(checks.values()) else "FAIL",
       "scope_of_proof": "stand-in: kernels recorded, not run; definedness and host plumbing only, never values. Voice "
                         "stops before its first gradient op on the CPU host (first unmet need recorded); its run time "
                         "is not measurable here, so ga6_voice keeps its staged budget (--min 180, timeout 470).",
       "evaluator_source": open(os.path.abspath(__file__)).read()}
json.dump(out, open(os.path.join(ROOT, "artifacts/eng9a/HOST_PROOF_VERDICT.json"), "w"), indent=1)
print(out["verdict"], checks, {k: (v["exit"], v["first_unmet_need"], v["raised_at"]) for k, v in rows.items() if k.startswith("voice")}, gb["frozen"])
