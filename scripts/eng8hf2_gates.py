"""ENG8H-F2 CPU gate verdicts GHG0 (reproduction on Build F) and GHG1 (the new rows on Build G, or on a mutant build)
from scripts/eng8hf2_rows.py receipts and scripts/eng8hf2_lint_rows.py receipts.

Usage (worktree root):
  python3 -B -P scripts/eng8hf2_gates.py ghg0 <rows B> <rows E> <rows F> <F lint rows> <out.json>
  python3 -B -P scripts/eng8hf2_gates.py ghg1 <rows B> <rows E> <rows X> <X lint rows> <out.json>

Work calls (WORK): a launch and its configuration push, a fill or memset, a copy, a cuBLAS / cuBLASLt call and
cudaFuncSetAttribute; R-H1's allowances (a timer, a fresh output allocation, cudaGetDevice) and error-slot reads are
not work. Each GHG1 row checks the required result of its ruling (orders/ENG8H_F2_REV2_FIXES.md R-HG1 to R-HG7).

Prior art: receipt-diffing gate scripts (ENG3/ENG5/ENG8-H/ENG8H-F1, this repo); no other prior art known to me.
"""
import json
import sys

WORK = {"cudaLaunchKernel", "__cudaPushCallConfiguration", "cudaMemcpy", "cudaMemcpyAsync", "cudaMemcpy2DAsync",
        "cudaMemset", "cudaMemsetAsync", "cudaFuncSetAttribute"}
E_MSG = "accumulate_grad: grad must be a CUDA tensor (got host storage)"


def work(c):
    calls = (c or {}).get("cuda_calls_by_function") or {}
    return {k: v for k, v in calls.items() if v and (k in WORK or (k.startswith("cublas") and "Status" not in k))}


def msg(c):
    c = c or {}
    return (c.get("outcome"), c.get("exc_type"), c.get("message"))


def grads_equal(r):
    return r.get("grads_before") is not None and r.get("grads_before") == r.get("grads_after")


def ghg0(RB, RE, RF, LF):
    out = {}

    def rep(fid, ok, signal):
        out[fid] = {"reproduced": bool(ok), "signal": signal}

    r = RF["r2_01_profile_empty_host_q"]
    rep("R2-01", r["valid_rows_after"] != r["valid_rows_before"] and
        r["next_valid_rows_at_entry"] != r["fresh_valid_rows_at_entry"],
        {"F_message": r["call"].get("message"), "valid_rows": [r["valid_rows_before"], r["valid_rows_after"]],
         "next_entry": r["next_valid_rows_at_entry"], "fresh_entry": r["fresh_valid_rows_at_entry"]})
    b, f = RB["r2_02_profile_all_host_zero_rows"], RF["r2_02_profile_all_host_zero_rows"]
    rep("R2-02", b["call"]["outcome"] == "ok" and RE["r2_02_profile_all_host_zero_rows"]["call"]["outcome"] == "ok"
        and f["call"]["outcome"] == "raised",
        {"B": msg(b["call"]), "E": msg(RE["r2_02_profile_all_host_zero_rows"]["call"]), "F": msg(f["call"])})
    b, f = RB["r2_03_bwd_fills_only"], RF["r2_03_bwd_fills_only"]
    rep("R2-03", b["call"]["outcome"] == "ok" and f["call"]["outcome"] == "raised",
        {"B": msg(b["call"]), "B_sequence": b["call"]["sequence"], "F": msg(f["call"])})
    for fid, n in (("R2-04", "r2_04_bwd_dk_overflow"), ("R2-05", "r2_05_xent_reduce_overflow")):
        rep(fid, msg(RB[n]["call"]) != msg(RF[n]["call"]),
            {"B": RB[n]["call"].get("message"), "E": RE[n]["call"].get("message"), "F": RF[n]["call"].get("message"),
             "also": {"r2_04b_bwd_dk_overflow_host_lse": {"B": RB["r2_04b_bwd_dk_overflow_host_lse"]["call"].get(
                 "message"), "F": RF["r2_04b_bwd_dk_overflow_host_lse"]["call"].get("message")}} if fid == "R2-04"
             else {}})
    r, e = RF["r2_06_accum_empty_cuda_contribution"], RE["r2_06_accum_empty_cuda_contribution"]
    rep("R2-06", bool(work(r["call"])) and r["call"].get("message") != e["call"].get("message"),
        {"F": r["call"].get("message"), "F_sequence_before_refusal": r["call"]["sequence"],
         "E": e["call"].get("message"), "E_sequence": e["call"]["sequence"]})
    r, e = RF["r2_07_accum_host_broadcast"], RE["r2_07_accum_host_broadcast"]
    rep("R2-07", r["call"].get("message") != e["call"].get("message"),
        {"F": r["call"].get("message"), "E": e["call"].get("message")})
    sig = {n: {"before": RF[n]["grads_before"], "after": RF[n]["grads_after"]}
           for n in ("r2_08a_frozen_after_construction", "r2_08b_initially_frozen", "r2_08c_attach_frozen_after")}
    rep("R2-08", all(not grads_equal(RF[n]) for n in sig), sig)
    r = RF["r2_09_python_vjp_refusal"]
    rep("R2-09", not grads_equal(r), {"F_message": r["call"].get("message"), "before": r["grads_before"],
                                      "after": r["grads_after"]})
    a, v = RF["r2_10_intn_gemv_k16385_g5"], RF["r2_10_bwd_variant_f"]
    rep("R2-10", "cudaFuncSetAttribute" in a["call"]["sequence"] and
        sum(1 for x in v["call"]["sequence"] if x.startswith("launch")) == 2,
        {"intn_K16385_group5_sequence": a["call"]["sequence"], "variant_f_sequence": v["call"]["sequence"],
         "F1_census_claim": "artifacts/eng8h_f1/MULTI_CALL_CENSUS.json: GEMV path selection 'M == 1, group % 8 == 0, "
                            "K % 8 == 0, ...' for intn ('as int4_linear_fused'); C.apa_selective_bwd_variant 'dk, dv "
                            "zero fills, one launch'"})
    c = LF["cases"]["stray_throw_backward"]
    rep("R2-11", c["verdict"] == "PASS", {"lint": LF["lint"], "case": c})
    return {"findings": out, "verdict": "PASS" if all(x["reproduced"] for x in out.values()) else "NOT ALL REPRODUCED"}


def ghg1(RB, RE, RX, LX):
    rows = {}

    def put(fid, name, ok, **kw):
        rows.setdefault(fid, []).append({"row": name, "pass": bool(ok), **kw})

    for n in ("r2_01_profile_empty_host_q", "r2_01b_profile_shape_error", "r2_01c_profile_full_ws_device_mismatch"):
        r = RX[n]
        ok = r["call"]["outcome"] == "raised" and not work(r["call"]) and r["valid_rows_after"] == r["valid_rows_before"]
        if "next" in r:
            ok = ok and r["next_valid_rows_at_entry"] == r["fresh_valid_rows_at_entry"] and \
                r["next"]["outcome"] == r["fresh"]["outcome"] == "ok" and \
                r["next"]["sequence"] == r["fresh"]["sequence"]
        put("R2-01", n, ok, message=r["call"].get("message"),
            valid_rows=[r["valid_rows_before"], r["valid_rows_after"]],
            next_entry=r.get("next_valid_rows_at_entry"), fresh_entry=r.get("fresh_valid_rows_at_entry"),
            next_sequence=r.get("next", {}).get("sequence"), fresh_sequence=r.get("fresh", {}).get("sequence"))
    n = "r2_02_profile_all_host_zero_rows"
    r, b = RX[n], RB[n]
    put("R2-02", n, r["call"]["outcome"] == "ok" == b["call"]["outcome"] and r["call"].get("result") ==
        b["call"].get("result") and r["valid_rows_after"] == r["valid_rows_before"] and
        r["call"]["sequence"] == b["call"]["sequence"], outcome=r["call"]["outcome"], result=r["call"].get("result"),
        B_result=b["call"].get("result"), valid_rows=[r["valid_rows_before"], r["valid_rows_after"]])
    n = "r2_03_bwd_fills_only"
    r, b = RX[n], RB[n]
    put("R2-03", n, r["call"]["outcome"] == "ok" == b["call"]["outcome"] and r["call"]["sequence"] ==
        b["call"]["sequence"] and r["call"].get("result") == b["call"].get("result"),
        sequence=r["call"]["sequence"], B_sequence=b["call"]["sequence"])
    n = "r2_03b_bwd_rows_host_k"
    r = RX[n]
    put("R2-03", n, r["call"]["outcome"] == "raised" and not work(r["call"]) and
        r["call"].get("message") == "apa_selective_bwd: k must be a CUDA tensor (got host storage)",
        message=r["call"].get("message"), sequence=r["call"]["sequence"])
    for fid, names in (("R2-04", ("r2_04_bwd_dk_overflow", "r2_04b_bwd_dk_overflow_host_lse")),
                       ("R2-05", ("r2_05_xent_reduce_overflow",))):
        for n in names:
            put(fid, n, msg(RX[n]["call"]) == msg(RB[n]["call"]) and not work(RX[n]["call"]),
                message=RX[n]["call"].get("message"), B_message=RB[n]["call"].get("message"))
    n = "r2_05b_xent_last_zero_host_onehot"
    put("R2-05", n, RX[n]["call"]["outcome"] == "raised" and not work(RX[n]["call"]),
        message=RX[n]["call"].get("message"), sequence=RX[n]["call"]["sequence"])
    for fid, n in (("R2-06", "r2_06_accum_empty_cuda_contribution"), ("R2-07", "r2_07_accum_host_broadcast")):
        r = RX[n]
        put(fid, n, r["call"].get("message") == E_MSG == RE[n]["call"].get("message") and not work(r["call"]) and
            grads_equal(r), message=r["call"].get("message"), E_message=RE[n]["call"].get("message"),
            sequence=r["call"]["sequence"], grads_before=r["grads_before"], grads_after=r["grads_after"])
    for fid, names in (("R2-08", ("r2_08a_frozen_after_construction", "r2_08b_initially_frozen",
                                  "r2_08c_attach_frozen_after")),
                       ("R2-09", ("r2_09_python_vjp_refusal",)),
                       ("R-HG5 bytes", ("r2_hg5_existing_grad_bytes",))):
        for n in names:
            r = RX[n]
            ok = r["call"]["outcome"] == "raised" and grads_equal(r)
            if n == "r2_hg5_existing_grad_bytes":
                ok = ok and r["held_handle_after"] == r["held_handle_before"]
            put(fid, n, ok, message=r["call"].get("message"), exc_type=r["call"].get("exc_type"),
                grads_before=r["grads_before"], grads_after=r["grads_after"])
    r = RX["r2_hg5_success_out_of_place"]
    put("R-HG5 bytes", "r2_hg5_success_out_of_place", r["call"]["outcome"] == "ok" and
        r["grad_after"]["data_ptr"] != r["held_handle_before"]["data_ptr"] and
        r["held_handle_after"] == r["held_handle_before"],
        note="accumulation into an existing gradient allocates a new array (ew_binary's output): restoring the "
             "reference restores the bytes; the held handle's bytes and revision are unchanged")
    for n in ("r2_hg5_served_host_leaf", "r2_07b_accum_host_g_cuda_grad"):
        put("controls", n, RX[n]["call"]["outcome"] == "ok" == RB[n]["call"]["outcome"],
            outcome=RX[n]["call"]["outcome"])
    cs = LX["cases"]
    other = cs["allowlisted_throw_in_backward"]
    put("R2-11", "stray_throw_backward", cs["stray_throw_backward"]["verdict"] == "FAIL",
        failures=cs["stray_throw_backward"]["failures"])
    put("R2-11", "allowlisted_throw_in_backward", other["verdict"] == "FAIL" and len(other["failures"]) == 1 and
        other["failures"][0].get("function") == "Tensor::backward", failures=other["failures"])
    put("R2-11", "allowlisted_line_count_exceeded", cs["allowlisted_line_count_exceeded"]["verdict"] == "FAIL",
        failures=cs["allowlisted_line_count_exceeded"]["failures"])
    put("R2-11", "control_unchanged", cs["control_unchanged"]["verdict"] == "PASS")
    fails = [(f, r["row"]) for f, rs in rows.items() for r in rs if not r["pass"]]
    return {"rows": rows, "failing_rows": fails, "verdict": "PASS" if not fails else "FAIL"}


def main():
    mode = sys.argv[1]
    RB, RE, RX = (json.load(open(p))["rows"] for p in sys.argv[2:5])
    L = json.load(open(sys.argv[5]))
    res = ghg0(RB, RE, RX, L) if mode == "ghg0" else ghg1(RB, RE, RX, L)
    res["inputs"] = sys.argv[2:6]
    json.dump(res, open(sys.argv[6], "w"), indent=1)
    if mode == "ghg0":
        for k, v in res["findings"].items():
            print(k, "REPRODUCED" if v["reproduced"] else "NOT REPRODUCED")
    else:
        for k, v in res["rows"].items():
            print(k, [(r["row"], r["pass"]) for r in v])
    print(mode.upper(), res["verdict"])


if __name__ == "__main__":
    main()
