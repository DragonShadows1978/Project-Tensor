"""ENG8-H CPU gate verdicts GH1-GH4 from the probe receipts of one Build B and one Build E (or a mutant in E's place).

Usage (worktree root): python3 -B -P scripts/eng8h_gates.py <B probe prefix> <E probe prefix> <out.json>
  where <prefix>_hidden.json, <prefix>_standin.json and <prefix>_special.json exist (scripts/eng8h_probe.py,
  scripts/eng8h_special.py).

GH1 (hidden lane, host mode): every compute entry whose Build B row made a work call (launch, copy, fill or cuBLAS)
  raises on E with G's refusal and 0 work calls; a compute entry whose B row made no work call is held to B exactly
  (L10), and is shown refused in the stand-in lane's host row where the stand-in lets it reach a CUDA call; every NO,
  HOST and REF row equals B (outcome, exception type, message, per-function counts, result).
GH2 (stand-in lane, mixed:<i>): per compute entry and operand position, E either raises G's refusal naming that
  operand (through ALIAS where the primitive's parameter name differs from the catalogue's) where B recorded a work
  call, or B raised its own refusal and E equals B exactly (outcome, message, per-function counts). A row in which B
  returned (the stand-in recorded the launch) and E did not refuse naming the operand fails. The follow-up rows (followup:<i>) require the
  all-CUDA-labelled call after the refusal to succeed and the row's push/pop call-configuration counts to balance.
GH3 (both lanes, empty, emptylast, emptyop:<i>, emptyoplast:<i>, and the special rev3f02_s0 / rev1f02_* rows): every row
  in which B made no work call equals B exactly (outcome, exception type, message, per-function counts, result sha256);
  the named special rows equal B exactly whatever B called (outcome, message, per-function counts, and the result's
  sha256 where the result is a host tensor: a stand-in launch is not executed, so a CUDA-labelled result's bytes are
  not compared).
GH4 (stand-in lane, mixed:<i> of the in-place entries, plus accum_host_second and workspace_q_host): after a refusal
  every CUDA-labelled operand's bytes sha256 and revision equal their values at creation, each first checked nonzero
  and non-constant (L19).

Prior art: no prior art known to me beyond receipt-diffing (ENG3/ENG5 gate scripts, this repo).
"""
import json
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import eng8h_catalogue as cat  # noqa: E402

GUARD = re.compile(r"^(.*): (\S+) must be a CUDA tensor \(got host storage\)$")
WORK = ("cudaLaunchKernel", "cudaMemcpy", "cudaMemcpyAsync", "cudaMemcpy2DAsync", "cudaMemset", "cudaMemsetAsync")
ALIAS = {  # (entry, catalogue operand) -> the primitive's parameter name that receives it
    ("C.avg_pool2d", "a"): "x", ("C.im2col", "a"): "x", ("C.max_pool2d", "a"): "x",
    ("C.cross_entropy", "logits"): "a", ("C.cross_entropy", "onehot"): "a",
    ("C.kv_int4_pack", "x"): "a", ("C.mse_loss", "pred"): "a", ("C.mse_loss", "target"): "b",
    ("C.where", "cond"): "c", ("T.__getitem__", "t"): "a", ("T.masked_fill", "a"): "x", ("T.masked_fill", "mask"): "c",
    ("C.col2im", "cols"): "cols",
}
IN_PLACE = ["C.adam_step", "C.radam_step", "C.adagrad_step", "C.rmsprop_step", "C.lion_step", "C.sgd_step", "C.axpy_",
            "C.scale_"]


def work(r):
    c = r.get("cuda_calls_by_function", {})
    return {k: v for k, v in c.items() if k in WORK or (k.startswith("cublas") and k not in (
        "cublasGetStatusName", "cublasGetStatusString"))}


def host_result(r):
    """The result summary with the bytes sha256 kept only for host results (a stand-in launch is not executed)."""
    if isinstance(r, list):
        return [host_result(x) for x in r]
    if isinstance(r, dict) and r.get("device", "cpu") != "cpu":
        return {k: v for k, v in r.items() if k != "sha256"}
    return r


def same(b, e, keys=("outcome", "exc_type", "message", "cuda_calls_by_function", "result")):
    return all(b.get(k) == e.get(k) for k in keys)


def load(prefix, lane):
    rows = json.load(open(f"{prefix}_{lane}.json"))["rows"]
    return {(r["key"], r["mode"]): r for r in rows}


def main():
    bp, ep, out = sys.argv[1], sys.argv[2], sys.argv[3]
    Bh, Eh, Bs, Es = load(bp, "hidden"), load(ep, "hidden"), load(bp, "standin"), load(ep, "standin")
    Bx = json.load(open(f"{bp}_special.json"))["rows"]
    Ex = json.load(open(f"{ep}_special.json"))["rows"]
    res = {"B": bp, "E": ep}

    gh1 = {"refused": [], "held_to_B": [], "unchanged_other": 0, "fail": []}
    for k, row in cat.ROWS.items():
        if row["call"] is None:
            continue
        b, e = Bh[(k, "host")], Eh[(k, "host")]
        if row["cls"] == cat.COMP:
            m = GUARD.match(e.get("message", "")) if e["outcome"] == "raised" else None
            if work(b):
                if m and not work(e) and e.get("exc_type") == "RuntimeError":
                    gh1["refused"].append({"entry": k, "message": e["message"]})
                else:
                    gh1["fail"].append({"entry": k, "why": "B made a work call; E not refused with 0 work calls",
                                        "E": {x: e.get(x) for x in ("outcome", "message", "cuda_calls_by_function")}})
            else:
                es = Es.get((k, "host"))
                ok = same(b, e)
                gh1["held_to_B"].append({"entry": k, "equal_to_B": ok, "B_message": b.get("message"),
                                         "standin_host_row_E": None if es is None else
                                         {x: es.get(x) for x in ("outcome", "message")},
                                         "standin_host_row_E_work": None if es is None else work(es)})
                if not ok:
                    gh1["fail"].append({"entry": k, "why": "B made no work call; E differs from B"})
        else:
            if same(b, e):
                gh1["unchanged_other"] += 1
            else:
                gh1["fail"].append({"entry": k, "class": row["cls"], "why": "differs from B",
                                    "B": {x: b.get(x) for x in ("outcome", "message", "cuda_calls_by_function")},
                                    "E": {x: e.get(x) for x in ("outcome", "message", "cuda_calls_by_function")}})
    gh1["verdict"] = "PASS" if not gh1["fail"] else "FAIL"
    gh1["counts"] = {"compute_refused": len(gh1["refused"]), "compute_held_to_B": len(gh1["held_to_B"]),
                     "no_host_ref_unchanged": gh1["unchanged_other"]}
    res["GH1"] = gh1

    gh2 = {"guard_refusal_named": 0, "equal_to_B": 0, "equal_to_B_rows": [], "fail": [], "followup_fail": [],
           "followup_rows": 0}
    for (k, m), e in sorted(Es.items()):
        if not m.startswith("mixed:") or cat.ROWS[k]["cls"] != cat.COMP:
            continue
        i = int(m.split(":")[1])
        op = cat.ROWS[k]["ops"][i]
        want = ALIAS.get((k, op), op)
        b = Bs[(k, m)]
        g = GUARD.match(e.get("message", "")) if e["outcome"] == "raised" else None
        if g and g.group(2) == want and work(b):
            gh2["guard_refusal_named"] += 1
        elif b["outcome"] == "raised" and same(b, e, ("outcome", "exc_type", "message", "cuda_calls_by_function")):
            gh2["equal_to_B"] += 1
            gh2["equal_to_B_rows"].append({"entry": k, "operand": op, "B_outcome": b["outcome"],
                                           "message": b.get("message"), "B_work": work(b)})
        else:
            gh2["fail"].append({"entry": k, "operand": op, "want": want,
                                "E": {x: e.get(x) for x in ("outcome", "message", "cuda_calls_by_function")},
                                "B": {x: b.get(x) for x in ("outcome", "message")}, "B_work": work(b)})
    for (k, m), e in sorted(Es.items()):
        if not m.startswith("followup:") or cat.ROWS[k]["cls"] != cat.COMP:
            continue
        gh2["followup_rows"] += 1
        first = e.get("first", {})
        refused = first.get("outcome") == "raised" and GUARD.match(first.get("message") or "")
        if refused and (e["outcome"] != "ok" or e.get("push_minus_pop_row") != 0):
            gh2["followup_fail"].append({"entry": k, "mode": m, "second": e["outcome"], "message": e.get("message"),
                                         "push_minus_pop_row": e.get("push_minus_pop_row")})
    gh2["verdict"] = "PASS" if not gh2["fail"] and not gh2["followup_fail"] else "FAIL"
    res["GH2"] = gh2

    gh3 = {"rows_B_no_work": 0, "equal": 0, "fail": [], "named": {}, "rows_B_work": 0, "B_work_E_refused": 0}
    for lane, B, E in (("hidden", Bh, Eh), ("standin", Bs, Es)):
        for (k, m), e in sorted(E.items()):
            if not (m in ("empty", "emptylast") or m.startswith(("emptyop:", "emptyoplast:"))):
                continue
            b = B[(k, m)]
            if work(b):
                gh3["rows_B_work"] += 1
                if e["outcome"] == "raised" and GUARD.match(e.get("message", "")):
                    gh3["B_work_E_refused"] += 1
                continue
            gh3["rows_B_no_work"] += 1
            if same(b, e):
                gh3["equal"] += 1
            else:
                gh3["fail"].append({"lane": lane, "entry": k, "mode": m,
                                    "B": {x: b.get(x) for x in ("outcome", "message", "cuda_calls_by_function")},
                                    "E": {x: e.get(x) for x in ("outcome", "message", "cuda_calls_by_function")}})
    for r in ["rev3f02_s0"] + [x for x in Bx if x.startswith("rev1f02_")]:
        ok = same(Bx[r], Ex[r], ("outcome", "exc_type", "message", "cuda_calls_by_function")) and \
            host_result(Bx[r].get("result")) == host_result(Ex[r].get("result"))
        gh3["named"][r] = {"equal_to_B": ok, "outcome": Ex[r].get("outcome"), "E_work": work(Ex[r])}
        if not ok:
            gh3["fail"].append({"special": r, "B": Bx[r].get("outcome"), "E": Ex[r].get("outcome"),
                                "E_message": Ex[r].get("message")})
    gh3["verdict"] = "PASS" if not gh3["fail"] else "FAIL"
    res["GH3"] = gh3

    gh4 = {"rows": [], "fail": []}

    def check(name, before, after, refused):
        row = {"row": name, "refused": bool(refused), "operands": {}}
        bad = []
        for op, s0 in before.items():
            s1 = after.get(op)
            usable = s0["nonzero"] > 0 and s0.get("nonconstant", s0.get("distinct", 0) > 1)
            row["operands"][op] = {"bytes_equal": s1 is not None and s1["sha256"] == s0["sha256"],
                                   "revision_equal": s1 is not None and s1["revision"] == s0["revision"],
                                   "nonzero_nonconstant_before": usable}
            if not usable or s1 is None or s1["sha256"] != s0["sha256"] or s1["revision"] != s0["revision"]:
                bad.append(op)
        if not refused:
            bad.append("<not refused>")
        row["bad"] = bad
        gh4["rows"].append(row)
        if bad:
            gh4["fail"].append(row)

    for k in IN_PLACE:
        for i in range(len(cat.ROWS[k]["ops"])):
            e = Es.get((k, f"mixed:{i}"))
            if e is None or not e.get("operands_before"):
                continue
            check(f"{k} mixed:{i}", e["operands_before"], e.get("operands_after", {}),
                  e["outcome"] == "raised" and GUARD.match(e.get("message", "")))
    a = Ex["accum_host_second"]
    check("accum_host_second (host leaf: the caller-owned grad)", a.get("watch_before", {}), a.get("watch_after", {}),
          a.get("outcome") == "raised" and GUARD.match(a.get("message", "")))
    w = Ex["workspace_q_host"]
    gh4["workspace_q_host"] = {"outcome": w.get("outcome"), "message": w.get("message"),
                               "valid_rows_before": w.get("workspace_rows_before"),
                               "valid_rows_after": w.get("workspace_rows_after"), "work": work(w)}
    if w.get("workspace_rows_before") != w.get("workspace_rows_after") or work(w):
        gh4["fail"].append({"row": "workspace_q_host", "why": "workspace counter or work call changed"})
    gh4["verdict"] = "PASS" if not gh4["fail"] else "FAIL"
    gh4["contrast_B"] = []
    for k in IN_PLACE:
        for i in range(len(cat.ROWS[k]["ops"])):
            b = Bs.get((k, f"mixed:{i}"))
            if b and b.get("operands_before"):
                moved = [op for op, s0 in b["operands_before"].items()
                         if b["operands_after"].get(op, {}).get("revision") != s0["revision"]]
                gh4["contrast_B"].append({"row": f"{k} mixed:{i}", "B_revisions_moved": moved, "B_work": work(b)})
    res["GH4"] = gh4
    json.dump(res, open(out, "w"), indent=1)
    for g in ("GH1", "GH2", "GH3", "GH4"):
        x = res[g]
        print(g, x["verdict"], {k: v for k, v in x.items() if isinstance(v, int)}, "fails", len(x["fail"]))


if __name__ == "__main__":
    main()
