"""ENG9C-F1 host-proof verdict: reads HOST_PROOF.json; the first unmet need is the first exception line of each failed child."""
# Prior art: none known to me.
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    d = json.load(open(os.path.join(ROOT, "artifacts/eng9c_f1/HOST_PROOF.json")))
    rows = {}
    for r in d["rows"]:
        rec = r["record"] or {}
        need = None
        if r["exit"]:
            lines = [l for l in r["stderr_tail"].splitlines() if l[:1] != " " and "Error:" in l]
            need = lines[0] if lines else r["first_unmet_need"]
        rows[f"{r['kind']}_{r['arm']}"] = {"exit": r["exit"], "params": rec.get("params"), "frozen": rec.get("frozen"),
                                           "first_unmet_need": need,
                                           "refusal_raised": "was modified in place after the forward" in r["stderr_tail"]}
    g = {a: rows[f"grapa_{a}"] for a in ("B", "D")}
    ok = all(v["exit"] == 0 and v["params"]["missing_count"] == 0 and v["frozen"]["grad_defined"] == 0
             and not v["refusal_raised"] for v in g.values()) and g["B"]["params"] == g["D"]["params"] and \
        g["B"]["frozen"] == g["D"]["frozen"] and d["compare_arrays"]["verdict"] == "PASS" and all(r["ok"] for r in d["gf1_values"].values()) and \
        not any(v["refusal_raised"] for v in rows.values())
    res = {"rows": rows, "gf1_values": {a: {k: r[k] for k in ("ok", "exit", "cells", "module_sha256")} for a, r in d["gf1_values"].items()}, "compare_arrays": d["compare_arrays"]["verdict"],
           "voice": "the stand-in cannot serve the Voice step (first unmet need recorded per arm); it runs only on the "
                    "GPU line gf8_voice",
           "verdict": "PASS" if ok else "FAIL"}
    json.dump(res, open(os.path.join(ROOT, "artifacts/eng9c_f1/HOST_PROOF_VERDICT.json"), "w"), indent=1)
    print(res["verdict"], {k: (v["exit"], v["first_unmet_need"]) for k, v in rows.items()})


if __name__ == "__main__":
    main()
