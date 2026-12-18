"""ENG8H-F4 CPU gate verdicts GHI0 (reproduction of R4-01, R4-02, R4-04 on Build H2, with Build G and the
reproduction build as references) and GHI1 (R-HI1's cross_entropy rows and R-HI3's lint rows on Build H3, or on a
mutant build) from scripts/eng8hf4_rows.py and scripts/eng8hf4_lint_rows.py receipts.

Usage (worktree root):
  python3 -B -P scripts/eng8hf4_gates.py ghi0 <rows H2> <rows G> <rows repro> <H2 lint rows> <out.json>
  python3 -B -P scripts/eng8hf4_gates.py expect <rows H2> <out.json>
  python3 -B -P scripts/eng8hf4_gates.py ghi1 <expected.json> <rows H2> <rows X> <X lint rows> <out.json>

"expect" registers, from Build H2's rows alone, what each GHI1 row must show on H3: every class row (CUDA logits, host
onehot) the ruled refusal with no work call, unless H2 raised a validation error (not a storage refusal) with no work
call before it (Build B's zero-CUDA validation keeps precedence, R-HF2); every logits-first and control row H2's
outcome, type, message and call sequence.

Prior art: receipt-diffing gate scripts (ENG3/ENG5/ENG8-H/ENG8H-F1 to F3, this repo); no other prior art known to me.
"""
import datetime
import json
import os
import sys

WORK = {"cudaLaunchKernel", "__cudaPushCallConfiguration", "cudaMemcpy", "cudaMemcpyAsync", "cudaMemcpy2DAsync",
        "cudaMemset", "cudaMemsetAsync", "cudaFuncSetAttribute"}
ALLOWED_BEFORE = {"cudaMalloc", "cudaMallocAsync", "cudaDeviceGetDefaultMemPool", "cudaMemPoolSetAttribute"}
REFUSAL = "ew_binary: a must be a CUDA tensor (got host storage)"
KEYS = ("outcome", "exc_type", "message", "sequence", "result")


def work(c):
    calls = (c or {}).get("cuda_calls_by_function") or {}
    return {k: v for k, v in calls.items() if v and (k in WORK or (k.startswith("cublas") and "Status" not in k))}


def is_storage_refusal(c):
    return "must be a CUDA tensor (got host storage)" in (c.get("message") or "")


def ghi0(RH, RG, RR, LH):
    out = {}
    rows = {}
    for n in ("c06_absurd_view_fp32", "c07_absurd_view_fp16"):
        h, g = RH[n]["call"], RG[n]["call"]
        rows[n] = {"H2": {k: h.get(k) for k in ("outcome", "exc_type", "message", "sequence", "big_mallocs")},
                   "G": {k: g.get(k) for k in ("outcome", "exc_type", "message", "sequence", "big_mallocs",
                                               "big_malloc_max_bytes")}}
    out["R4-01"] = {"reproduced": all(
        r["G"]["exc_type"] == "MemoryError" and r["G"]["big_mallocs"] >= 1 and
        r["H2"]["message"] == "reduce: out must be a CUDA tensor (got host storage)" and r["H2"]["big_mallocs"] == 0
        for r in rows.values()), "signal": rows,
        "host_reasoning": "Build G: mul returns the empty host [2**60, 0] product; sum over the last axis constructs a "
                          "host [2**60] output before its storage check, so std::malloc(2**62) (FP32; 2**61 FP16) "
                          "returns null and Storage throws std::bad_alloc -> MemoryError. Build H2: A1-2's probe "
                          "passes, the one-element host surrogate arms 'reduce: out', and the first guarded call refuses."}
    inj, ctl = RR["r4_02_injected_probe_bad_alloc"]["call"], RR["c01_2x0_2x0_fp32"]["call"]
    out["R4-02"] = {"reproduced": inj["outcome"] == "raised" and bool(work(inj)) and not work(ctl) and
                    is_storage_refusal(inj),
                    "signal": {"injected": {k: inj.get(k) for k in ("message", "sequence")}, "injected_work": work(inj),
                               "control_same_build": {k: ctl.get(k) for k in ("message", "sequence")}}}
    c = LH["cases"]
    out["R4-04"] = {"reproduced": c["t_ff_comment_backward"]["verdict"] == "PASS" and
                    c["t_no_separator_control"]["verdict"] == "FAIL" and
                    c["p_ff_added"]["observed"] != c["p_ff_added"]["expected"],
                    "signal": {"parser_input": c["p_ff_added"]["diff_text"], "parser_observed": c["p_ff_added"]["observed"],
                               "ff_tree_verdict": c["t_ff_comment_backward"]["verdict"],
                               "control_tree_verdict": c["t_no_separator_control"]["verdict"],
                               "control_failures": c["t_no_separator_control"]["failures"],
                               "other_separators_tree": {k: c[k]["verdict"] for k in c if k.startswith("t_") and
                                                         k.endswith("_comment_backward")},
                               "lint": LH["lint"]}}
    return {"findings": out, "verdict": "PASS" if all(x["reproduced"] for x in out.values()) else "NOT ALL REPRODUCED"}


def expect(RH):
    ex = {}
    for n, r in RH.items():
        c = r["call"]
        if r["group"] == "class":
            keep = c["outcome"] == "raised" and not is_storage_refusal(c) and not work(c)
            ex[n] = {"expect": "H2" if keep else "ruled_refusal",
                     "why": ("H2 raised a validation error with no work call before it (R-HF2 precedence)" if keep else
                             "CUDA logits with a host onehot: refused naming ew_binary and a at the first guarded call"),
                     "H2": {k: c.get(k) for k in ("outcome", "exc_type", "message")}, "H2_work": work(c)}
        else:
            ex[n] = {"expect": "H2", "why": r["group"], "H2": {k: c.get(k) for k in ("outcome", "exc_type", "message")}}
    return ex


def ghi1(EX, RH, RX, LX):
    rows = {}

    def put(group, name, ok, **kw):
        rows.setdefault(group, []).append({"row": name, "pass": bool(ok), **kw})

    for n, e in EX.items():
        x, h = RX[n]["call"], RH[n]["call"]
        if e["expect"] == "ruled_refusal":
            seq = x.get("sequence", [])
            put("R-HI1 class", n, x["outcome"] == "raised" and x.get("exc_type") == "RuntimeError" and
                x.get("message") == REFUSAL and not work(x) and set(seq) <= ALLOWED_BEFORE and x["big_mallocs"] == 0,
                message=x.get("message"), sequence=seq, work=work(x), big_mallocs=x["big_mallocs"],
                H2={k: h.get(k) for k in ("exc_type", "message")}, H2_work=work(h))
        else:
            put("R-HI1 kept (" + RX[n]["group"] + ")", n, all(x.get(k) == h.get(k) for k in KEYS),
                message=x.get("message"), sequence=x.get("sequence"), H2_sequence=h.get("sequence"))
    cs = LX["cases"]
    for n, c in cs.items():
        if n.startswith("p_"):
            put("R-HI3 parser", n, c["verdict"] == "PASS", observed=c["observed"], expected=c["expected"])
    for n in ("t_ff_comment_backward", "t_vt_comment_backward", "t_cr_comment_backward", "t_ls_comment_backward",
              "t_no_separator_control", "t_pp_column0_backward"):
        want = "++v->data.offset;" if n == "t_pp_column0_backward" else "  ++v->data.offset;"
        put("R-HI3 tree", n, cs[n]["verdict"] == "FAIL" and any(
            f.get("line") == want and f.get("function") == "Tensor::backward" and f["class"] == "FAIL_unclassified"
            for f in cs[n]["failures"]), failures=cs[n]["failures"])
    put("R-HI3 tree", "t_control_unchanged", cs["t_control_unchanged"]["verdict"] == "PASS",
        failures=cs["t_control_unchanged"]["failures"])
    fails = [(g, r["row"]) for g, rs in rows.items() for r in rs if not r["pass"]]
    return {"rows": rows, "failing_rows": fails, "verdict": "PASS" if not fails else "FAIL"}


def main():
    mode = sys.argv[1]
    load = lambda p: json.load(open(p))["rows"]
    if mode == "ghi0":
        res, dest = ghi0(load(sys.argv[2]), load(sys.argv[3]), load(sys.argv[4]), json.load(open(sys.argv[5]))), sys.argv[6]
        res["inputs"] = sys.argv[2:6]
    elif mode == "expect":
        dest = sys.argv[3]
        if os.path.exists(dest):
            raise SystemExit(f"{dest} exists")
        res = {"registered_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "from": sys.argv[2],
               "rule": __doc__.split("\n\n")[2], "refusal": REFUSAL,
               "allowed_before_refusal": sorted(ALLOWED_BEFORE), "rows": expect(load(sys.argv[2]))}
    else:
        EX = json.load(open(sys.argv[2]))["rows"]
        res, dest = ghi1(EX, load(sys.argv[3]), load(sys.argv[4]), json.load(open(sys.argv[5]))), sys.argv[6]
        res["inputs"] = sys.argv[2:6]
    json.dump(res, open(dest, "w"), indent=1)
    if mode == "ghi0":
        for k, v in res["findings"].items():
            print(k, "REPRODUCED" if v["reproduced"] else "NOT REPRODUCED")
    elif mode == "expect":
        for k, v in res["rows"].items():
            print(k, v["expect"])
    else:
        for k, v in res["rows"].items():
            print(k, [(r["row"], r["pass"]) for r in v])
    print(mode.upper(), res.get("verdict", "REGISTERED"))


if __name__ == "__main__":
    main()
