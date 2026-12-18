"""ENG8H-F1 CPU gate verdicts GHF1-GHF5 (and GH3 re-run, supplementary) from probe receipts and F1 rows.

Usage (worktree root):
  python3 -B -P scripts/eng8hf1_gates.py <B probe prefix> <E probe prefix> <F probe prefix> <B rows> <E rows> <F rows>
      <PRECEDENCE_CENSUS.json> <out.json>
  where <prefix>_hidden.json, <prefix>_standin.json and <prefix>_special.json exist (scripts/eng8h_probe.py,
  scripts/eng8h_special.py) and <rows> are scripts/eng8hf1_rows.py receipts.

GHF1: GH1 (hidden lane, host rows) and GH2 (stand-in, every mixed:<i> and followup:<i>) on F, with the stricter count:
  a refusal records 0 calls of WORK_F (launch and its configuration push, fill / memset, copy, cuBLAS / cuBLASLt,
  cudaFuncSetAttribute; scratch initialisation is a fill or a copy) before it. R-H1's allowances (a timer, a fresh output
  allocation, cudaGetDevice) and error-slot reads are not counted. Plus every F1 row of group 'variant' that F refuses.
  A compute entry whose B host row made no work call is held to B exactly; NO, HOST and REF rows equal B.
GHF2: each census row's input raises Build B's outcome, exception type and message on F byte for byte.
GHF3: the profiler row (R-HF1): F refuses, valid_rows unchanged, 0 WORK_F calls in the refused call (the only writers
  of the workspace's codes and scales are launches), and the next ordinary call enters with the valid_rows and makes the
  per-function calls of a workspace that never saw the refused call.
GHF4: the two backward rows (R-HF4): F refuses, and every leaf's .grad after equals before (None stays None).
GHF5: GH4 re-run on F (in-place mixed rows, accum_host_second, workspace_q_host) plus the scale_ row read on its host
  operand (R-HF9): refusal; bytes sha256 and revision unchanged; each operand first checked nonzero and non-constant.

Prior art: receipt-diffing gate scripts (ENG3/ENG5/ENG8-H, this repo); no other prior art known to me.
"""
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import eng8h_catalogue as cat  # noqa: E402
import eng8h_gates as g8  # noqa: E402

GUARD = g8.GUARD
WORK_F = {"cudaLaunchKernel", "__cudaPushCallConfiguration", "cudaMemcpy", "cudaMemcpyAsync", "cudaMemcpy2DAsync",
          "cudaMemset", "cudaMemsetAsync", "cudaFuncSetAttribute"}


def work_f(r):
    c = (r or {}).get("cuda_calls_by_function") or {}
    return {k: v for k, v in c.items() if v and (k in WORK_F or (k.startswith("cublas") and k not in (
        "cublasGetStatusName", "cublasGetStatusString")))}


def refused(r):
    return r is not None and r.get("outcome") == "raised" and r.get("exc_type") == "RuntimeError" and \
        bool(GUARD.match(r.get("message") or ""))


def load(prefix, lane):
    return {(r["key"], r["mode"]): r for r in json.load(open(f"{prefix}_{lane}.json"))["rows"]}


def gate1(Bh, Fh, Bs, Fs, RB, RE, RF):
    g = {"gh1_refused": 0, "gh1_held_to_B": 0, "gh1_no_host_ref_equal": 0, "gh2_refused_named": 0,
         "gh2_equal_to_B": 0, "followup_rows": 0, "variant_refused": 0, "fail": [], "variant_rows": {}}
    for k, row in cat.ROWS.items():
        if row["call"] is None:
            continue
        b, f = Bh[(k, "host")], Fh[(k, "host")]
        if row["cls"] == cat.COMP:
            if g8.work(b) or work_f(b):
                if refused(f) and not work_f(f):
                    g["gh1_refused"] += 1
                else:
                    g["fail"].append({"gate": "GH1", "entry": k, "F": {x: f.get(x) for x in ("outcome", "message")},
                                      "F_work": work_f(f)})
            elif g8.same(b, f):
                g["gh1_held_to_B"] += 1
            else:
                g["fail"].append({"gate": "GH1", "entry": k, "why": "B made no work call; F differs from B"})
        elif g8.same(b, f):
            g["gh1_no_host_ref_equal"] += 1
        else:
            g["fail"].append({"gate": "GH1", "entry": k, "class": row["cls"], "why": "differs from B"})
    for (k, m), f in sorted(Fs.items()):
        if cat.ROWS[k]["cls"] != cat.COMP:
            continue
        if m.startswith("mixed:"):
            op = cat.ROWS[k]["ops"][int(m.split(":")[1])]
            want = g8.ALIAS.get((k, op), op)
            b = Bs[(k, m)]
            gm = GUARD.match(f.get("message") or "") if f["outcome"] == "raised" else None
            if gm and gm.group(2) == want and (g8.work(b) or work_f(b)) and not work_f(f):
                g["gh2_refused_named"] += 1
            elif b["outcome"] == "raised" and g8.same(b, f, ("outcome", "exc_type", "message", "cuda_calls_by_function")):
                g["gh2_equal_to_B"] += 1
            else:
                g["fail"].append({"gate": "GH2", "entry": k, "mode": m, "want": want,
                                  "F": {x: f.get(x) for x in ("outcome", "message")}, "F_work": work_f(f),
                                  "B": {x: b.get(x) for x in ("outcome", "message")}})
        elif m.startswith("followup:"):
            g["followup_rows"] += 1
            first = f.get("first", {})
            if refused(first) and work_f(first):
                g["fail"].append({"gate": "GH2 followup first", "entry": k, "mode": m, "first_work": work_f(first)})
            if refused(first) and (f["outcome"] != "ok" or f.get("push_minus_pop_row") != 0):
                g["fail"].append({"gate": "GH2 followup", "entry": k, "mode": m, "second": f["outcome"]})
    for lane_rows in (Fs, Fh):
        for (k, m), f in lane_rows.items():
            if refused(f) and work_f(f):
                g["fail"].append({"gate": "any refusal", "entry": k, "mode": m, "F_work": work_f(f)})
    for n, r in RF.items():
        for key in ("call", "next", "fresh", "first", "seed_x2"):
            c = r.get(key)
            if c and refused(c) and work_f(c):
                g["fail"].append({"gate": "F1 row", "row": n, "step": key, "F_work": work_f(c)})
        if r.get("group") == "variant":
            c, b = r.get("call", {}), RB.get(n, {}).get("call", {})
            ok = refused(c) and not work_f(c)
            g["variant_rows"][n] = {"F": {x: c.get(x) for x in ("outcome", "message")}, "F_work": work_f(c),
                                    "E_work": work_f(RE.get(n, {}).get("call")), "B_outcome": b.get("outcome"),
                                    "B_work": work_f(b), "pass": ok}
            if ok:
                g["variant_refused"] += 1
            else:
                g["fail"].append({"gate": "variant", "row": n})
    g["verdict"] = "PASS" if not g["fail"] else "FAIL"
    return g


def gate5(Fs, Fx, RF):
    g = {"rows": [], "fail": []}

    def check(name, before, after, is_refused):
        bad, ops = [], {}
        for op, s0 in before.items():
            s1 = after.get(op)
            usable = s0["nonzero"] > 0 and s0.get("nonconstant", s0.get("distinct", 0) > 1)
            ops[op] = {"bytes_equal": s1 is not None and s1["sha256"] == s0["sha256"],
                       "revision_equal": s1 is not None and s1["revision"] == s0["revision"],
                       "device": s0.get("device"), "nonzero_nonconstant_before": usable}
            if not usable or not ops[op]["bytes_equal"] or not ops[op]["revision_equal"]:
                bad.append(op)
        if not before:
            bad.append("<no operand snapshot>")
        if not is_refused:
            bad.append("<not refused>")
        g["rows"].append({"row": name, "refused": bool(is_refused), "operands": ops, "bad": bad})
        if bad:
            g["fail"].append(name)

    for k in g8.IN_PLACE:
        for i in range(len(cat.ROWS[k]["ops"])):
            f = Fs.get((k, f"mixed:{i}"))
            if f is None or not f.get("operands_before"):
                continue
            check(f"{k} mixed:{i}", f["operands_before"], f.get("operands_after", {}), refused(f) and not work_f(f))
    a = Fx["accum_host_second"]
    check("accum_host_second", a.get("watch_before", {}), a.get("watch_after", {}), refused(a))
    s = RF["gh4_scale_param_host"]["call"]
    check("C.scale_ host param (R-HF9)", s["watch_before"], s["watch_after"], refused(s) and not work_f(s))
    w = Fx["workspace_q_host"]
    g["workspace_q_host"] = {"outcome": w.get("outcome"), "message": w.get("message"),
                             "valid_rows_before": w.get("workspace_rows_before"),
                             "valid_rows_after": w.get("workspace_rows_after"), "work": work_f(w)}
    if w.get("workspace_rows_before") != w.get("workspace_rows_after") or work_f(w):
        g["fail"].append("workspace_q_host")
    g["verdict"] = "PASS" if not g["fail"] else "FAIL"
    return g


def main():
    bp, ep, fp, brow, erow, frow, census_path, out = sys.argv[1:9]
    Bh, Bs, Fh, Fs = load(bp, "hidden"), load(bp, "standin"), load(fp, "hidden"), load(fp, "standin")
    Bx = json.load(open(f"{bp}_special.json"))["rows"]
    Fx = json.load(open(f"{fp}_special.json"))["rows"]
    RB, RE, RF = (json.load(open(p))["rows"] for p in (brow, erow, frow))
    res = {"B": bp, "E": ep, "F": fp, "rows_B": brow, "rows_E": erow, "rows_F": frow,
           "WORK_F": sorted(WORK_F) + ["cublas* (except the two status-string getters)"]}
    res["GHF1"] = gate1(Bh, Fh, Bs, Fs, RB, RE, RF)

    census = json.load(open(census_path))
    g2 = {"rows": [], "fail": []}
    for c in census["rows"]:
        n = c["input_row"]
        b, f = RB[n].get("call", {}), RF[n].get("call", {})
        ok = all(b.get(x) == f.get(x) for x in ("outcome", "exc_type", "message"))
        g2["rows"].append({"row": n, "check": c["check"], "B_message": b.get("message"), "F_message": f.get("message"),
                           "E_message": RE[n].get("call", {}).get("message"), "equal_byte_for_byte": ok})
        if not ok:
            g2["fail"].append(n)
    g2["no_host_ref_rows_equal_to_B"] = res["GHF1"]["gh1_no_host_ref_equal"]
    g2["no_host_ref_rows_differing"] = [x for x in res["GHF1"]["fail"] if x.get("class")]
    g2["verdict"] = "PASS" if not g2["fail"] and not g2["no_host_ref_rows_differing"] else "FAIL"
    res["GHF2"] = g2

    p, pe = RF["h01_profile"], RE["h01_profile"]
    g3 = {"F": {k: p.get(k) for k in p if "valid_rows" in k}, "E": {k: pe.get(k) for k in pe if "valid_rows" in k},
          "F_refused": refused(p["call"]), "F_message": p["call"].get("message"),
          "F_refused_call_work": work_f(p["call"]),
          "F_next_calls": p["next"]["cuda_calls_by_function"], "F_fresh_calls": p["fresh"]["cuda_calls_by_function"],
          "E_reproduces_H01": pe["valid_rows_after"] != pe["valid_rows_before"]}
    ok3 = (g3["F_refused"] and not g3["F_refused_call_work"] and p["valid_rows_after"] == p["valid_rows_before"] and
           p["next_valid_rows_at_entry"] == p["fresh_valid_rows_at_entry"] and
           p["next"]["outcome"] == p["fresh"]["outcome"] == "ok" and g3["F_next_calls"] == g3["F_fresh_calls"])
    g3["verdict"] = "PASS" if ok3 else "FAIL"
    res["GHF3"] = g3

    g4 = {"rows": {}, "controls": {}}
    ok4 = True
    for n in ("h07_empty_leaf", "h07_attach_vjp"):
        r = RF[n]
        row_ok = refused(r["call"]) and r["grads_after"] == r["grads_before"]
        g4["rows"][n] = {"F_message": r["call"].get("message"), "grads_before": r["grads_before"],
                         "grads_after": r["grads_after"], "E_grads_after": RE[n]["grads_after"], "pass": row_ok}
        ok4 = ok4 and row_ok
    for n in ("h07_host_leaf_served", "h07_attach_vjp_served"):
        b, f = RB[n], RF[n]
        c_ok = f["call"]["outcome"] == b["call"]["outcome"] == "ok" and f.get("grad_after") == b.get("grad_after")
        g4["controls"][n] = {"B": b["call"]["outcome"], "F": f["call"]["outcome"], "grad_equal_to_B": c_ok}
        ok4 = ok4 and c_ok
    g4["verdict"] = "PASS" if ok4 else "FAIL"
    res["GHF4"] = g4
    res["GHF5"] = gate5(Fs, Fx, RF)

    g3s = {"rows_B_no_work": 0, "equal": 0, "fail": []}
    for lane, B, F in (("hidden", Bh, Fh), ("standin", Bs, Fs)):
        for (k, m), f in sorted(F.items()):
            if not (m in ("empty", "emptylast") or m.startswith(("emptyop:", "emptyoplast:"))):
                continue
            b = B[(k, m)]
            if g8.work(b) or work_f(b):
                continue
            g3s["rows_B_no_work"] += 1
            if g8.same(b, f):
                g3s["equal"] += 1
            else:
                g3s["fail"].append({"lane": lane, "entry": k, "mode": m})
    for r in ["rev3f02_s0"] + [x for x in Bx if x.startswith("rev1f02_")]:
        ok = g8.same(Bx[r], Fx[r], ("outcome", "exc_type", "message", "cuda_calls_by_function")) and \
            g8.host_result(Bx[r].get("result")) == g8.host_result(Fx[r].get("result"))
        if not ok:
            g3s["fail"].append({"special": r})
    g3s["verdict"] = "PASS" if not g3s["fail"] else "FAIL"
    res["GH3_rerun_supplementary"] = g3s

    json.dump(res, open(out, "w"), indent=1)
    for name in ("GHF1", "GHF2", "GHF3", "GHF4", "GHF5", "GH3_rerun_supplementary"):
        x = res[name]
        print(name, x["verdict"], {k: v for k, v in x.items() if isinstance(v, int)}, "fails", len(x.get("fail", [])))
        for f in x.get("fail", [])[:8]:
            print("   ", json.dumps(f)[:300])


if __name__ == "__main__":
    main()
