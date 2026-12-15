"""ENG8H-F3 GHH2: GHG1's rows re-run on Build H give Build G's results, except the rows registered in
artifacts/eng8h_f3/GHH2_EXPECTED.json before the run.

Usage (worktree root): python3 -B -P scripts/eng8hf3_ghh2.py <out.json> [--arm H2]
(--arm H2: Build H2 and its own tree against G, registration GHH2_EXPECTED_A1.json, no registered lint change; F3's
R-HH6 lint rows are also compared with G's, t_pp_column0_backward PASS -> FAIL being R-HH6's ruled change.)
Inputs: artifacts/eng8h_f3/ghh2/F2ROWS_{G,G_rep,H}.json (scripts/eng8hf3_rows.py --set f2) and
ghh2/F2LINT_H_lint_on_{eng8hf3_src_H,eng8hf2_src_G}.json (scripts/eng8hf3_lint_rows.py --set f2); F2's reference
rows artifacts/eng8h_f2/repro/ROWS_{B,E}.json and its G lint rows artifacts/eng8h_f2/LINT_ROWS_G.json (read only).

Engine rows: every leaf field of every row, flattened by path; a path whose value differs between G and G_rep is
volatile and excluded (listed); every other path must be equal between G and H. Verdicts: F2's ghg1() on G and on H.

Prior art: receipt-diffing gate scripts (ENG3/ENG5/ENG8-H/ENG8H-F1/F2, this repo); no other prior art known to me.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng8hf2_gates as gates  # noqa: E402

D = "artifacts/eng8h_f3/ghh2/"


def flat(x, p=""):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(flat(v, f"{p}/{k}"))
        return out
    if isinstance(x, list):
        out = {f"{p}#len": len(x)}
        for i, v in enumerate(x):
            out.update(flat(v, f"{p}[{i}]"))
        return out
    return {p: x}


def main():
    out = sys.argv[1]
    load = lambda n: json.load(open(os.path.join(ROOT, n)))["rows"]
    arm = sys.argv[sys.argv.index("--arm") + 1] if "--arm" in sys.argv else "H"
    G, GR, H = load(D + "F2ROWS_G.json"), load(D + "F2ROWS_G_rep.json"), load(D + f"F2ROWS_{arm}.json")
    RB, RE = load("artifacts/eng8h_f2/repro/ROWS_B.json"), load("artifacts/eng8h_f2/repro/ROWS_E.json")
    rows, volatile, diffs = {}, {}, []
    for n in G:
        fg, fr, fh = flat(G[n]), flat(GR[n]), flat(H.get(n, {}))
        vol = sorted(k for k in set(fg) | set(fr) if fg.get(k) != fr.get(k))
        d = sorted(k for k in set(fg) | set(fh) if k not in vol and fg.get(k) != fh.get(k))
        volatile[n] = {k: [fg.get(k), fr.get(k)] for k in vol}
        rows[n] = {"compared_fields": len([k for k in fg if k not in vol]), "volatile_fields": len(vol),
                   "differences": {k: {"G": fg.get(k), "H": fh.get(k)} for k in d}, "equal": not d}
        if d:
            diffs.append(n)
    LG = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f2/LINT_ROWS_G.json")))
    LHH = json.load(open(os.path.join(ROOT, D + (f"F2LINT_{arm}_lint_on_eng8hf3_src_{arm}.json"))))
    LHG = json.load(open(os.path.join(ROOT, D + "F2LINT_H_lint_on_eng8hf2_src_G.json"))) if arm == "H" else LHH
    vg = gates.ghg1(RB, RE, G, LG)
    vh = gates.ghg1(RB, RE, H, LHH)
    vhg = gates.ghg1(RB, RE, H, LHG)
    per = lambda v: {(f, r["row"]): r["pass"] for f, rs in v["rows"].items() for r in rs}
    pg, ph, phg = per(vg), per(vh), per(vhg)
    verdict_diffs = [{"finding": f, "row": r, "G": pg[(f, r)], "H_on_H_tree": ph.get((f, r)),
                      "H_lint_on_G_tree": phg.get((f, r))} for (f, r) in pg if pg[(f, r)] != ph.get((f, r))]
    reg = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f3/" + ("GHH2_EXPECTED.json" if arm == "H" else
                                                                     "GHH2_EXPECTED_A1.json"))))
    registered = {"control_unchanged"} if arm == "H" else set()
    unregistered = [d for d in verdict_diffs if d["row"] not in registered]
    lint_cases = {c: {"G_tree_G_lint": LG["cases"][c]["verdict"], "H_tree_H_lint": LHH["cases"][c]["verdict"],
                      "G_tree_H_lint": LHG["cases"][c]["verdict"],
                      "H_tree_failures_beyond_G": [f for f in LHH["cases"][c]["failures"]
                                                   if f not in LG["cases"][c]["failures"]]}
                  for c in LG["cases"]}
    f3_lint = {}
    if arm != "H":
        LG3 = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f3/repro/LINT_R3_06_G.json")))["cases"]
        LX3 = json.load(open(os.path.join(ROOT, f"artifacts/eng8h_f3/LINT_ROWS_{arm}.json")))["cases"]
        for c in ("t_pp_column0_backward", "t_control_unchanged"):
            want = "FAIL" if c == "t_pp_column0_backward" else LG3[c]["verdict"]
            f3_lint[c] = {"G": LG3[c]["verdict"], arm: LX3[c]["verdict"], "expected": want,
                          "failures": LX3[c]["failures"], "ok": LX3[c]["verdict"] == want and (
                              c != "t_pp_column0_backward" or [f.get("line") for f in LX3[c]["failures"]] ==
                              ["++v->data.offset;"])}
        unregistered += [{"f3_lint_row": c, **v} for c, v in f3_lint.items() if not v["ok"]]
    ok = not diffs and not unregistered
    res = {"order": "orders/ENG8H_F3_REV3_FIXES.md GHH2", "registration": "artifacts/eng8h_f3/GHH2_EXPECTED.json",
           "registered_utc": reg["registered_utc"], "engine_rows": len(G), "engine_rows_differing": diffs,
           "engine_rows_detail": rows, "volatile_fields": volatile,
           "ghg1_verdict_G": vg["verdict"], "ghg1_failing_rows_G": vg["failing_rows"],
           "ghg1_verdict_H_on_H_tree": vh["verdict"], "ghg1_failing_rows_H_on_H_tree": vh["failing_rows"],
           "ghg1_verdict_H_lint_on_G_tree": vhg["verdict"], "ghg1_failing_rows_H_lint_on_G_tree": vhg["failing_rows"],
           "verdict_differences_G_vs_H": verdict_diffs, "unregistered_differences": unregistered,
           "lint_cases": lint_cases, "f3_lint_rows": f3_lint, "arm": arm, "verdict": "PASS" if ok else "FAIL"}
    json.dump(res, open(out, "w"), indent=1)
    print("engine rows", len(G), "differing", diffs, "volatile fields", sum(len(v) for v in volatile.values()))
    print("ghg1 G", vg["verdict"], vg["failing_rows"], "| H on H tree", vh["verdict"], vh["failing_rows"],
          "| H lint on G tree", vhg["verdict"], vhg["failing_rows"])
    print("unregistered", unregistered)
    print("GHH2", res["verdict"])


if __name__ == "__main__":
    main()
