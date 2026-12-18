"""ENG8H-F3 CPU gate verdicts GHH0 (reproduction on Build G) and GHH1 (R-HH1's, R-HH2's and R-HH6's rows on Build H, or
on a mutant build) from scripts/eng8hf3_rows.py and scripts/eng8hf3_lint_rows.py receipts.

Usage (worktree root):
  python3 -B -P scripts/eng8hf3_gates.py ghh0 <rows G> <G lint rows> <out.json>
  python3 -B -P scripts/eng8hf3_gates.py ghh1 <rows G> <rows X> <X lint rows> <out.json>

Each GHH1 row checks the required result of its ruling (orders/ENG8H_F3_REV3_FIXES.md R-HH1, R-HH2, R-HH6; and,
when the receipt carries them, orders/ENG8H_F3_A1_LINT_XENT.md A1-2's rows: refused with G's message and no work
call); the controls must equal Build G's row (A1-2's controls: outcome, type, message and call sequence).

Prior art: receipt-diffing gate scripts (ENG3/ENG5/ENG8-H/ENG8H-F1/F2, this repo); no other prior art known to me.
"""
import json
import sys

WORK = {"cudaLaunchKernel", "__cudaPushCallConfiguration", "cudaMemcpy", "cudaMemcpyAsync", "cudaMemcpy2DAsync",
        "cudaMemset", "cudaMemsetAsync", "cudaFuncSetAttribute"}


A1_MSG = "reduce: out must be a CUDA tensor (got host storage)"


def work(c):
    calls = (c or {}).get("cuda_calls_by_function") or {}
    return {k: v for k, v in calls.items() if v and (k in WORK or (k.startswith("cublas") and "Status" not in k))}


def packed_rows(ranges):
    rows = set()
    for r in ranges:
        rows |= set(range(r["row0"], r["row0"] + r["nrows"]))
    return rows


def no_ptr(g):
    return {k: (None if v is None else {kk: vv for kk, vv in v.items() if kk != "data_ptr"}) for k, v in g.items()}


def ghh0(RG, LG):
    out = {}
    r = RG["r3_01_review_reset_zero_row_profile"]
    out["R3-01"] = {"reproduced": r["valid_rows_after"] > r["valid_rows_before"] and
                    r["next"]["pack_ranges"] != r["fresh"]["pack_ranges"],
                    "signal": {"profile_outcome": r["call"]["outcome"],
                               "valid_rows": [r["valid_rows_before"], r["valid_rows_after"]],
                               "next_pack_ranges": r["next"]["pack_ranges"],
                               "fresh_pack_ranges": r["fresh"]["pack_ranges"]}}
    t, c = RG["r3_02_thaw_frozen_parent"], RG["r3_02_consumed_vjp_inactive_edge"]
    out["R3-02"] = {"reproduced": t["second"] == "ok" and t["after_second"]["x"] is not None and
                    t["before_second"]["x"] is None and c["second"].startswith("RuntimeError") and
                    "callback already consumed" in c["second"],
                    "signal": {"thaw": {"second": t["second"], "x_before": t["before_second"]["x"],
                                        "x_after": t["after_second"]["x"], "p_before": t["before_second"]["p"],
                                        "p_after": t["after_second"]["p"]},
                               "consumed": {"second": c["second"], "before": c["before_second"],
                                            "after": c["after_second"]}}}
    a, tr = LG["cases"]["p_added_pp_column0"], LG["cases"]["t_pp_column0_backward"]
    out["R3-06"] = {"reproduced": a["observed"] == [] and tr["verdict"] == "PASS",
                    "signal": {"parser_input": a["diff_text"], "parser_observed": a["observed"],
                               "tree_lint_verdict": tr["verdict"], "lint": LG["lint"]}}
    return {"findings": out, "verdict": "PASS" if all(x["reproduced"] for x in out.values()) else "NOT ALL REPRODUCED"}


def ghh1(RG, RX, LX):
    rows = {}

    def put(fid, name, ok, **kw):
        rows.setdefault(fid, []).append({"row": name, "pass": bool(ok), **kw})

    r = RX["r3_01_review_reset_zero_row_profile"]
    put("R-HH1", "r3_01_review_reset_zero_row_profile",
        r["call"]["outcome"] == "ok" and not work(r["call"]) and r["valid_rows_after"] == r["valid_rows_before"] == 0
        and r["next_valid_rows_at_entry"] == r["fresh_valid_rows_at_entry"] and
        r["next"]["outcome"] == r["fresh"]["outcome"] == "ok" and r["next"]["sequence"] == r["fresh"]["sequence"] and
        r["next"]["pack_ranges"] == r["fresh"]["pack_ranges"] and
        r["next"].get("result") == r["fresh"].get("result") and r["next_valid_rows_after"] == r["fresh_valid_rows_after"],
        valid_rows=[r["valid_rows_before"], r["valid_rows_after"]], next_pack=r["next"]["pack_ranges"],
        fresh_pack=r["fresh"]["pack_ranges"], next_sequence=r["next"]["sequence"],
        fresh_sequence=r["fresh"]["sequence"], result_rule="under the stand-in a kernel writes nothing, so the "
        "result compared is the call sequence, every pack range, the output summary and valid_rows")
    for n, s in (("r3_01b_reset_profile_with_rows", 2), ("r3_01c_partial_profile_with_rows", 3)):
        r = RX[n]
        ranges = r["call"]["pack_ranges"]
        ok = r["call"]["outcome"] == "ok" and ranges and all(
            packed_rows([x]) >= set(range(r["valid_rows_before"], s)) for x in ranges) and r["valid_rows_after"] == s
        if "next" in r:
            ok = ok and r["next"]["outcome"] == "ok" and r["next"]["pack_ranges"] == [] and \
                r["next_valid_rows_at_entry"] == s
        put("R-HH1", n, ok, valid_rows=[r["valid_rows_before"], r["valid_rows_after"]], pack_ranges=ranges,
            rule=f"each impl call of the profile packs every row in [valid_rows at entry, S={s}) (re-packed), so no "
                 "row is marked valid that the call did not pack")
    for n in ("r3_01d_uptodate_profile", "r3_01e_uptodate_zero_row_profile", "r3_01f_r2_02_input"):
        r, g = RX[n], RG[n]
        put("R-HH1", n, r["call"]["outcome"] == g["call"]["outcome"] == "ok" and
            r["call"].get("result") == g["call"].get("result") and r["valid_rows_after"] == g["valid_rows_after"] and
            r["call"]["sequence"] == g["call"]["sequence"] and r["call"]["pack_ranges"] == g["call"]["pack_ranges"],
            stage_ms=r["call"].get("result"), G_stage_ms=g["call"].get("result"),
            valid_rows=[r["valid_rows_before"], r["valid_rows_after"]], G_valid_rows_after=g["valid_rows_after"],
            pack_ranges=r["call"]["pack_ranges"])
    t = RX["r3_02_thaw_frozen_parent"]
    b, a = t["before_second"], t["after_second"]
    put("R-HH2", "r3_02_thaw_frozen_parent", t["first"] == "ok" and t["second"] == "ok" and a["x"] is None and
        a["p"] == b["p"] and a["a0"] == b["a0"] and b["a"] is None and a["a"] == {"values": [1.0],
                                                                                    "data_ptr": a["a"]["data_ptr"]},
        before=b, after=a, rule="p (re-enabled) gets nothing through the edge inactive at attachment: p.grad and "
                                "x.grad unchanged; a gets dy")
    c = RX["r3_02_consumed_vjp_inactive_edge"]
    b, a = c["before_second"], c["after_second"]
    put("R-HH2", "r3_02_consumed_vjp_inactive_edge", c["consume"] == "ok" and c["second"] == "ok" and
        a["x"] == b["x"] and a["p"] == b["p"] and b["a"] is None and a["a"] is not None and
        a["a"]["values"] == [1.0], before=b, after=a, second=c["second"],
        rule="the consumed VJP reached only through an inactive edge is not called")
    o = RX["r3_02c_op_edge_frozen_at_forward"]
    put("R-HH2", "r3_02c_op_edge_frozen_at_forward", o["second"] == "ok" and o["after"]["x"] is None and
        o["after"]["p"] is not None and o["after"]["b"] is not None, before=o["before"], after=o["after"],
        rule="an op edge built with p frozen is not traversed after p is re-enabled (Build F's traversal)")
    for n in ("r3_02d_active_edge_control", "r3_02e_frozen_after_attach_control", "r3_02f_op_edge_active_control"):
        x, g = RX[n], RG[n]
        put("R-HH2 controls", n, x["second"] == g["second"] == "ok" and no_ptr(x["after"]) == no_ptr(g["after"]) and
            {k: v is None for k, v in x["after"].items()} == {k: v is None for k, v in g["after"].items()},
            after=x["after"], G_after=g["after"])
    a1 = [n for n in RX if n.startswith("a1_xent_")]
    for n in a1:
        x, g = RX[n], RG[n]
        if RX[n]["finding"] == "A1-2":
            put("A1-2", n, x["call"]["outcome"] == "raised" and x["call"].get("message") == A1_MSG and
                not work(x["call"]) and not [y for y in x["call"]["sequence"] if y.startswith("launch")],
                message=x["call"].get("message"), sequence=x["call"]["sequence"], G_sequence=g["call"]["sequence"])
        else:
            put("A1-2 controls", n, all(x["call"].get(k) == g["call"].get(k) for k in ("outcome", "exc_type", "message",
                                                                                         "sequence")),
                message=x["call"].get("message"), sequence=x["call"]["sequence"], G_sequence=g["call"]["sequence"])
    cs = LX["cases"]
    for n in ("p_added_pp_column0", "p_added_pp_indented", "p_headers_then_pp", "p_removed_mm_column0"):
        put("R-HH6", n, cs[n]["verdict"] == "PASS", observed=cs[n]["observed"], expected=cs[n]["expected"])
    tr = cs["t_pp_column0_backward"]
    put("R-HH6", "t_pp_column0_backward", tr["verdict"] == "FAIL" and any(
        f.get("line") == "++v->data.offset;" and f.get("function") == "Tensor::backward" for f in tr["failures"]),
        failures=tr["failures"])
    put("R-HH6", "t_control_unchanged", cs["t_control_unchanged"]["verdict"] == "PASS")
    fails = [(f, r["row"]) for f, rs in rows.items() for r in rs if not r["pass"]]
    return {"rows": rows, "failing_rows": fails, "verdict": "PASS" if not fails else "FAIL"}


def main():
    mode = sys.argv[1]
    if mode == "ghh0":
        RG = json.load(open(sys.argv[2]))["rows"]
        L = json.load(open(sys.argv[3]))
        res, dest = ghh0(RG, L), sys.argv[4]
        res["inputs"] = sys.argv[2:4]
    else:
        RG, RX = (json.load(open(p))["rows"] for p in sys.argv[2:4])
        L = json.load(open(sys.argv[4]))
        res, dest = ghh1(RG, RX, L), sys.argv[5]
        res["inputs"] = sys.argv[2:5]
    json.dump(res, open(dest, "w"), indent=1)
    if mode == "ghh0":
        for k, v in res["findings"].items():
            print(k, "REPRODUCED" if v["reproduced"] else "NOT REPRODUCED")
    else:
        for k, v in res["rows"].items():
            print(k, [(r["row"], r["pass"]) for r in v])
    print(mode.upper(), res["verdict"])


if __name__ == "__main__":
    main()
