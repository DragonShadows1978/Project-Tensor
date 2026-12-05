"""ENG6 post-device code: verdicts of the staged GPU lines and the G2 Build B / Build E comparison (CPU only).

  python3 -B -P scripts/eng6_gpu_verdict.py g2compare <dir g2_B> <dir g2_E> <out.json>
  python3 -B -P scripts/eng6_gpu_verdict.py line <line> <dir>          (re-judge a finished line's STEP.json)
  python3 -B -P scripts/eng6_gpu_verdict.py selftest <out.json>        (L48: every rule on constructed results)
  python3 -B -P scripts/eng6_gpu_verdict.py selftest_f1 <out.json>     (ENG6-F1: the F07 rules, K = 0 rules, kills)
  python3 -B -P scripts/eng6_gpu_verdict.py g2fcompare <dir g2f_B> <dir g2f_X> <out.json> [<mutant arm>]
  python3 -B -P scripts/eng6_gpu_verdict.py selftest_f2 <out.json>     (ENG6-F2: F04's rules, the Q6 record rules, m17)
  python3 -B -P scripts/eng6_gpu_verdict.py rejudge_f1 <out.json>      (ENG6-F2 F04: every recorded g3f_* STEP.json)

G3 rules (Build E must pass all; a mutant line is KILLED when its rule fails): idx_refused (each device-index row is
refused naming its position and value, with exactly one kernel launch -- the index check -- and the guard tensors
unchanged), control_accepted (a valid index returns, two launches), backward_refused (E3), free_counted (each
injection fired once and _storage_free_stats reads failures 1 with the injected error's name), later_entry_clean (the
entry after the failed free returns), sticky_kept (after a real trap the later calls keep failing). Build B lines are
RECORDED. g3r_<arm> (ENG6 A1) uses the same rules; g3r_m09 is KILLED by backward_refused only when its backward row
printed m09's marker.

Prior art: no prior art known to me beyond byte-wise output comparison (differential testing, McKeeman 1998,
unverified -- lead to check). edit_index: the engine's data_ptr / mark_modified external-write contract; PyTorch's
saved-tensor version counter refuses such an edit instead. m09's reach marker: the reachability condition of mutation
analysis (RIP model, Offutt and others -- unverified, lead to check).
"""
import json
import os
import sys

import numpy as np

V_G3, N_G3 = 50, 17
POS = {"first": 0, "middle": N_G3 // 2, "last": N_G3 - 1}
VAL = {"minus1": -1, "V": V_G3, "V_plus_1000": V_G3 + 1000}
KILL_RULE = {"m05": "idx_refused", "m06": "free_counted", "m07": "later_entry_clean", "m09": "backward_refused"}
BACKWARD_ROW = "backward_inplace_V_plus_1000_middle"


def g3_rules(rows):
    res = {}
    bad = []
    for name, r in rows.items():
        if name.startswith("idx_") and name != "idx_valid_control":
            _, rest = name.split("_", 1)
            vname, pname = rest.rsplit("_", 1)
            pos, val = POS[pname], VAL[vname]
            ok = (r.get("outcome") == "raised" and r.get("exc_type") == "RuntimeError"
                  and r.get("message", "").startswith(f"embedding: index out of range at position {pos} ")
                  and f"value {val};" in r.get("message", "") and r.get("launches") == 1
                  and r.get("guards_unchanged") is True)
            if not ok:
                bad.append(name)
    res["idx_refused"] = {"ok": not bad, "failing_rows": bad}
    c = rows.get("idx_valid_control", {})
    res["control_accepted"] = {"ok": c.get("outcome") == "returned" and c.get("launches") == 2
                               and c.get("guards_unchanged") is True, "row": c.get("outcome")}
    b = rows.get("backward_inplace_V_plus_1000_middle", {})
    res["backward_refused"] = {"ok": b.get("outcome") == "raised" and b.get("message", "").startswith(
        f"embedding backward: index out of range at position {N_G3 // 2} ") and f"value {V_G3 + 1000};"
        in b.get("message", ""), "message": b.get("message")}
    fc, lc = [], []
    for name in ("free_cudaFree", "free_cudaFreeAsync"):
        r = rows.get(name, {})
        st = r.get("stats")
        if not (r.get("fired") == 1 and isinstance(st, dict) and st.get("failures") == 1
                and st.get("last_error") == r.get("injected_name")):
            fc.append(name)
        if (r.get("later_entry") or {}).get("outcome") != "returned":
            lc.append(name)
    res["free_counted"] = {"ok": not fc, "failing_rows": fc}
    res["later_entry_clean"] = {"ok": not lc, "failing_rows": lc}
    s = rows.get("sticky_trap", {})
    st = s.get("stats")
    res["sticky_kept"] = {"ok": (s.get("driver_steps") or {}).get("cuCtxSynchronize", 0) != 0
                          and isinstance(st, dict) and st.get("failures", 0) >= 1
                          and len(s.get("later_calls") or []) == 2
                          and all(x.get("outcome") == "raised" for x in s["later_calls"])}
    return res


KILL_RULE_F1 = {"m06f": "free_counted", "m07f": "later_entry_clean", "m11": "idx_refused",
                "m12": "backward_refused"}
REACH_F1 = {"m11": "idx_", "m12": "backward_inplace_"}
BACKWARD_ROWS = {f"backward_inplace_{v}_middle": VAL[v] for v in VAL}
STICKY_CODE, STICKY_NAME, STICKY_TEXT = 719, "cudaErrorLaunchFailure", "unspecified launch failure"
INJECT_CODE = 101
LATER_LABEL = "CUDA error at ew_binary: "


def injection_real(r, n):
    codes, slots = r.get("codes") or [], r.get("slots") or []
    return (r.get("missing") == 0 and r.get("fired") == n and len(codes) == n and codes == slots
            and codes[0] == INJECT_CODE and all(c != 0 for c in codes) and len(set(codes)) == n)


def g3f_rules(rows):
    """ENG6-F1 G3 rules (F07): each rule checks what its name claims."""
    res, bad = {}, []
    for name, r in rows.items():
        if name.startswith("idx_") and name != "idx_valid_control":
            vname, pname = name.split("_", 1)[1].rsplit("_", 1)
            pos, val = POS[pname], VAL[vname]
            if not (r.get("outcome") == "raised" and r.get("exc_type") == "RuntimeError"
                    and r.get("message", "").startswith(f"embedding: index out of range at position {pos} ")
                    and f"value {val};" in r.get("message", "") and r.get("launches") == 1
                    and r.get("guards_unchanged") is True):
                bad.append(name)
    n_idx = sum(1 for n in rows if n.startswith("idx_") and n != "idx_valid_control")
    res["idx_refused"] = {"ok": n_idx == 9 and not bad, "rows": n_idx, "failing_rows": bad}
    c = rows.get("idx_valid_control", {})
    res["control_accepted"] = {"ok": c.get("outcome") == "returned" and c.get("launches") == 1
                               and c.get("guards_unchanged") is True and c.get("values_ok") is True}
    bb = []
    for name, val in BACKWARD_ROWS.items():
        r = rows.get(name, {})
        if not (r.get("outcome") == "raised" and r.get("exc_type") == "RuntimeError"
                and r.get("message", "").startswith(f"embedding backward: index out of range at position {N_G3 // 2} ")
                and f"value {val};" in r.get("message", "") and (r.get("edit") or {}).get("grad_enabled") is False
                and (r.get("edit") or {}).get("value_after") == val
                and r.get("guards_unchanged") is True and r.get("decoys_unchanged") is True):
            bb.append(name)
    res["backward_refused"] = {"ok": not bb, "failing_rows": bb}
    bc = rows.get("backward_control", {})
    res["backward_control"] = {"ok": bc.get("outcome") == "returned" and bc.get("grad_ok") is True
                               and bc.get("guards_unchanged") is True and bc.get("decoys_unchanged") is True}
    fc, lc = [], []
    for name in ("free_cudaFree", "free_cudaFreeAsync"):
        r = rows.get(name, {})
        st = r.get("stats")
        if not (injection_real(r, 1) and isinstance(st, dict) and st.get("failures") == 1
                and st.get("last_error") == (r.get("names") or [None])[0]):
            fc.append(name)
        le = r.get("later_entry") or {}
        if not (le.get("outcome") == "returned" and le.get("all_two") is True and r.get("slot_after_free") == 0):
            lc.append(name)
    r2 = rows.get("free_two_failures", {})
    st2 = r2.get("stats")
    if not (injection_real(r2, 2) and isinstance(st2, dict) and st2.get("failures") == 2
            and st2.get("last_error") == (r2.get("names") or [None, None])[-1]):
        fc.append("free_two_failures")
    le2 = r2.get("later_entry") or {}
    if not (le2.get("outcome") == "returned" and le2.get("all_two") is True and r2.get("slot_after_free") == 0):
        lc.append("free_two_failures")
    res["free_counted"] = {"ok": not fc, "failing_rows": fc}
    res["later_entry_clean"] = {"ok": not lc, "failing_rows": lc}
    s = rows.get("sticky_trap", {})
    steps, st = s.get("driver_steps") or {}, s.get("stats")
    res["sticky_kept"] = {"ok": all(steps.get(k) == 0 for k in ("cuCtxGetCurrent", "cuModuleLoadData",
                                                                  "cuModuleGetFunction", "cuLaunchKernel"))
                          and steps.get("cuCtxSynchronize") == STICKY_CODE
                          and isinstance(st, dict) and st.get("failures") == 1 and st.get("last_error") == STICKY_NAME
                          and len(s.get("later_calls") or []) == 2
                          and all(x.get("outcome") == "raised" and STICKY_TEXT in x.get("message", "")
                                  for x in s["later_calls"])}
    return res


REC_SEQS = {"refused_then_accepted": [[[3, V_G3 + 7]], [], []],
            "second_refusal_own_position": [[[3, -1]], [[12, V_G3 + 1000]], [[5, 99], [2, -3]], [[1, V_G3]], []]}
THREADS = {"t0": [2, -5], "t1": [11, V_G3 + 3], "late": [6, V_G3 + 40]}
THREAD_ITERS = {"t0": 20, "t1": 20, "late": 2}
COUNT_CALLS = 10
RECORD_FREE = ("cudaFree", "cudaFreeAsync", "cudaMemset", "cudaMemsetAsync")


def refusal_names(c, bad, entry="embedding"):
    p, v = min(bad)
    m = c.get("message", "")
    return (c.get("outcome") == "raised" and m.startswith(f"{entry}: index out of range at position {p} ")
            and f"value {v};" in m)


def g3g_rules(rows):
    """ENG6-F2 G3 rules: the g3f rules (F04's later_entry_clean), output guards, and the Q6 record rules."""
    res = g3f_rules(rows)
    idx_rows = [n for n in rows if n.startswith("idx_")]
    ob = [n for n in idx_rows if rows[n].get("out_decoys_unchanged") is not True]
    c = rows.get("idx_valid_control", {})
    placed = c.get("out_ptr") is not None and c.get("out_ptr") in (c.get("out_hole_ptrs") or [])
    res["output_guarded"] = {"ok": len(idx_rows) == 10 and not ob and placed, "failing_rows": ob,
                             "control_output_in_a_guarded_hole": placed}
    bad = []
    for mode, seq in REC_SEQS.items():
        calls = rows.get(f"record_{mode}", {}).get("calls") or []
        if len(calls) != len(seq):
            bad.append(f"record_{mode}: {len(calls)} calls")
            continue
        for i, (cl, b) in enumerate(zip(calls, seq)):
            ok = refusal_names(cl, b) if b else (cl.get("outcome") == "returned" and cl.get("values_ok") is True)
            if not ok:
                bad.append(f"record_{mode}[{i}]")
    bw = rows.get("record_backward_after_refusal", {}).get("calls") or []
    want = [lambda x: refusal_names(x, [[4, -2]]),
            lambda x: x.get("outcome") == "returned" and x.get("grad_ok") is True,
            lambda x: refusal_names(x, [[N_G3 // 2, V_G3 + 1000]], "embedding backward"),
            lambda x: x.get("outcome") == "returned" and x.get("grad_ok") is True,
            lambda x: x.get("outcome") == "returned" and x.get("values_ok") is True]
    if len(bw) != len(want) or not all(f(x) for f, x in zip(want, bw)):
        bad.append("record_backward_after_refusal")
    res["record_reset"] = {"ok": not bad, "failing": bad}
    th = rows.get("record_two_threads", {}).get("threads") or {}
    tb = [t for t, n in THREAD_ITERS.items() if (th.get(t) or {}).get("calls") != 2 * n or (th.get(t) or {}).get(
        "n_fail") != 0]
    res["threads_isolated"] = {"ok": not tb and len({(th.get(t) or {}).get("thread_ident") for t in ("t0", "t1")}) == 2,
                               "failing_threads": tb}
    cb = []
    for mode, alloc, other in (("raw", "cudaMalloc", "cudaMallocAsync"), ("pooled", "cudaMallocAsync", "cudaMalloc")):
        r = rows.get(f"record_counts_{mode}", {})
        a, rf = r.get("accepted_delta") or {}, r.get("refused_delta") or {}
        if not (r.get("n_calls") == COUNT_CALLS and a.get(alloc) == COUNT_CALLS and a.get(other, 0) == 0
                and all(a.get(k, 0) == 0 for k in RECORD_FREE) and a.get("cudaMemcpy") == COUNT_CALLS
                and r.get("refused") is True and rf.get("cudaMemsetAsync") == 1 and rf.get("cudaMemcpy") == 2):
            cb.append(f"record_counts_{mode}")
    res["no_record_alloc"] = {"ok": not cb, "failing_rows": cb}
    return res


def g3f_b_rules(rows):
    """Build B's side under F07: a real injection whose error a later entry reports under its own name."""
    res, mis = {}, []
    for name in ("free_cudaFree", "free_cudaFreeAsync"):
        r = rows.get(name, {})
        le = r.get("later_entry") or {}
        if not (injection_real(r, 1) and r.get("stats") == "absent" and r.get("slot_after_free") == INJECT_CODE
                and le.get("outcome") == "raised" and le.get("exc_type") == "RuntimeError"
                and le.get("message") == LATER_LABEL + (r.get("strings") or [""])[0]):
            mis.append(name)
    res["b_later_entry_misattributed"] = {"ok": not mis, "failing_rows": mis}
    s = rows.get("sticky_trap", {})
    steps = s.get("driver_steps") or {}
    res["b_sticky_kept"] = {"ok": all(steps.get(k) == 0 for k in ("cuCtxGetCurrent", "cuModuleLoadData",
                                                                    "cuModuleGetFunction", "cuLaunchKernel"))
                            and steps.get("cuCtxSynchronize") == STICKY_CODE and s.get("stats") == "absent"
                            and len(s.get("later_calls") or []) == 2
                            and all(x.get("outcome") == "raised" and STICKY_TEXT in x.get("message", "")
                                    for x in s["later_calls"])}
    return res


def k0_rules(ref, x):
    """G2 K = 0 rules: ref = Build B's g2k0 records, x = the judged build's."""
    res = {"k0_dequant_empty": [], "k0_linear_equal_B": [], "fused_k0_equals_two_stage": []}
    for dt in ("float32", "float16", "bfloat16"):
        b, e = ref.get(f"k0_dequant_{dt}", {}), x.get(f"k0_dequant_{dt}", {})
        if not (b.get("outcome") == e.get("outcome") == "returned" and b.get("shape") == e.get("shape") == [0, 5]
                and b.get("dtype") == e.get("dtype") and e.get("nbytes") == 0):
            res["k0_dequant_empty"].append(f"k0_dequant_{dt}")
        for suf, shape in (("", [3, 5]), ("_m1", [1, 8])):
            lb, le = ref.get(f"k0_linear{suf}_{dt}", {}), x.get(f"k0_linear{suf}_{dt}", {})
            if not (lb.get("outcome") == le.get("outcome") == "returned" and lb.get("shape") == le.get("shape") == shape
                    and lb.get("dtype") == le.get("dtype") and lb.get("nbytes") == le.get("nbytes") > 0
                    and lb.get("hex") == le.get("hex") and le.get("all_zero") is True):
                res["k0_linear_equal_B"].append(f"k0_linear{suf}_{dt}")
            f = x.get(f"k0_fused{suf}_{dt}", {})
            if not (f.get("outcome") == "returned" and f.get("shape") == le.get("shape") == shape
                    and f.get("dtype") == le.get("dtype") and f.get("nbytes") == lb.get("nbytes")
                    and f.get("hex") == lb.get("hex") and f.get("all_zero") is True):
                res["fused_k0_equals_two_stage"].append(f"k0_fused{suf}_{dt}")
    return {k: {"ok": not v, "failing": v} for k, v in res.items()}


def g2f_compare(dir_b, dir_x):
    """G2 (F1): ENG6's cases bitwise against Build B, plus the K = 0 rules."""
    sb, sx = json.load(open(os.path.join(dir_b, "STEP.json"))), json.load(open(os.path.join(dir_x, "STEP.json")))
    main = compare_cases(sb["child"]["cases"], sx["child"]["cases"], np.load(os.path.join(dir_b, "outputs.npz")),
                         np.load(os.path.join(dir_x, "outputs.npz")))
    k0 = k0_rules(sb.get("k0", {}), sx.get("k0", {}))
    markers = sorted({m for r in sx.get("k0", {}).values() for m in r.get("mutant_markers", [])})
    return {"main_verdict": main["verdict"], "main": main, "k0": k0, "k0_markers": markers,
            "verdict": "PASS" if main["verdict"] == "PASS" and all(v["ok"] for v in k0.values()) else "FAIL"}


def g2f_mutant_verdict(cmp_res, arm):
    """m10 is KILLED when fused_k0_equals_two_stage fails and a fused K = 0 child printed its marker."""
    failed = not cmp_res["k0"]["fused_k0_equals_two_stage"]["ok"]
    reached = f"ENG6_MUTANT_LINE {arm}" in cmp_res["k0_markers"]
    return "KILLED" if failed and reached else ("NOT_REACHED" if failed else "SURVIVED")


def g7g_summary(reps):
    by = {}
    for r in reps:
        for shape, us in (r.get("us_per_call") or {}).items():
            by.setdefault(shape, {}).setdefault(r["repeat"], {})[r["arm"]] = us
    out = {}
    for shape, per in by.items():
        full = [p for p in per.values() if all(a in p for a in ("B", "EF1", "EF3"))]
        if not full:
            continue

        def med(xs):
            xs = sorted(xs)
            return xs[len(xs) // 2]
        out[shape] = {"repeats": len(full), "median_B_us": med(p["B"] for p in full),
                      "median_EF1_us": med(p["EF1"] for p in full), "median_EF3_us": med(p["EF3"] for p in full),
                      "median_added_us_EF3_vs_B": med(p["EF3"] - p["B"] for p in full),
                      "median_added_us_EF1_vs_B": med(p["EF1"] - p["B"] for p in full),
                      "median_saved_us_EF3_vs_EF1": med(p["EF1"] - p["EF3"] for p in full)}
    return {"g7g": out}


def line_verdict(line, rec, d):
    kind = line.split("_")[0]
    if kind == "g3g":
        arm = line.split("_", 1)[1]
        rows = rec.get("rows", {})
        rules = g3g_rules(rows)
        out = {"line": line, "rules": rules,
               "mutant_markers": sorted({m for r in rows.values() for m in r.get("mutant_markers", [])}),
               "record_counts": {n: {k: r.get(k) for k in ("accepted_delta", "drop_delta", "refused_delta")}
                                 for n, r in rows.items() if n.startswith("record_counts")}}
        if arm == "E":
            out["verdict"] = "PASS" if all(x["ok"] for x in rules.values()) else "FAIL"
        elif arm == "B":
            out["b_rules"] = g3f_b_rules(rows)
            out["verdict"] = "RECORDED" if all(x["ok"] for x in out["b_rules"].values()) else "FAIL"
        else:
            killed = not rules["record_reset"]["ok"]
            reached = any(f"ENG6_MUTANT_LINE {arm}" in r.get("mutant_markers", [])
                          for n, r in rows.items() if n.startswith("record_"))
            out["reached_mutated_line"] = reached
            out["verdict"] = "KILLED" if killed and reached else ("NOT_REACHED" if killed else "SURVIVED")
        return out
    if kind in ("g2g", "g2h"):
        k0 = rec.get("k0", {})
        return {"line": line, "verdict": "RECORDED (judged by g2fcompare)",
                "n_cases": len((rec.get("child") or {}).get("cases", {})), "n_k0": len(k0)}
    if kind in ("g4g", "g4h"):
        return {"line": line, "verdict": "RECORDED (judged by eng6_g4_compare.py)", "suite": rec.get("suite")}
    if kind == "g7g":
        return dict(g7g_summary(rec.get("repeats", [])), line=line, verdict="REPORTED")
    if kind == "g3f":
        arm = line.split("_", 1)[1]
        rows = rec.get("rows", {})
        rules = g3f_rules(rows)
        out = {"line": line, "rules": rules,
               "mutant_markers": sorted({m for r in rows.values() for m in r.get("mutant_markers", [])})}
        if arm == "E":
            out["verdict"] = "PASS" if all(x["ok"] for x in rules.values()) else "FAIL"
        elif arm == "B":
            out["b_rules"] = g3f_b_rules(rows)
            out["verdict"] = "RECORDED" if all(x["ok"] for x in out["b_rules"].values()) else "FAIL"
        else:
            killed = not rules[KILL_RULE_F1[arm]]["ok"]
            out["verdict"] = "KILLED" if killed else "SURVIVED"
            if arm in REACH_F1:
                reached = any(f"ENG6_MUTANT_LINE {arm}" in r.get("mutant_markers", [])
                              for n, r in rows.items() if n.startswith(REACH_F1[arm]))
                out["reached_mutated_line"] = reached
                if killed and not reached:
                    out["verdict"] = "NOT_REACHED"
        return out
    if kind == "g2f":
        k0 = rec.get("k0", {})
        return {"line": line, "verdict": "RECORDED (judged by g2fcompare)",
                "n_cases": len((rec.get("child") or {}).get("cases", {})), "n_k0": len(k0),
                "k0_outcomes": {n: r.get("outcome") for n, r in k0.items()}}
    if kind == "g4f":
        return {"line": line, "verdict": "RECORDED (judged by eng6_g4_compare.py)", "suite": rec.get("suite")}
    if kind == "g7f":
        return dict(g7_summary(rec.get("repeats", [])), line=line, verdict="REPORTED")
    if kind in ("g3", "g3r"):
        arm = line.split("_", 1)[1]
        rules = g3_rules(rec.get("rows", {}))
        if arm == "E":
            v = "PASS" if all(x["ok"] for x in rules.values()) else "FAIL"
        elif arm in KILL_RULE:
            v = "KILLED" if not rules[KILL_RULE[arm]]["ok"] else "SURVIVED"
        else:
            v = "RECORDED"
        out = {"line": line, "verdict": v, "rules": rules,
               "mutant_markers": sorted({m for r in rec.get("rows", {}).values() for m in r.get("mutant_markers", [])})}
        if kind == "g3r" and arm == "m09":
            brow = rec.get("rows", {}).get(BACKWARD_ROW) or {}
            reached = f"ENG6_MUTANT_LINE {arm}" in brow.get("mutant_markers", [])
            out["backward_row_reached_m09_site"] = reached
            if v == "KILLED" and not reached:
                out["verdict"] = "NOT_REACHED"
        return out
    if kind == "g2":
        cases = (rec.get("child") or {}).get("cases", {})
        return {"line": line, "verdict": "RECORDED (judged by g2compare)", "n_cases": len(cases),
                "n_returned": sum(c.get("outcome") == "returned" for c in cases.values())}
    if kind == "g4":
        return {"line": line, "verdict": "RECORDED (judged by eng6_g4_compare.py)", "suite": rec.get("suite")}
    if kind == "g7":
        return dict(g7_summary(rec.get("repeats", [])), line=line, verdict="REPORTED")
    return {"line": line, "verdict": "UNKNOWN"}


def g7_summary(reps):
    by = {}
    for r in reps:
        for shape, us in (r.get("us_per_call") or {}).items():
            by.setdefault(shape, {}).setdefault(r["repeat"], {})[r["arm"]] = us
    out = {}
    for shape, per in by.items():
        pairs = [(p["B"], p["E"]) for p in per.values() if "B" in p and "E" in p]
        if not pairs:
            continue
        b = sorted(x for x, _ in pairs)
        e = sorted(y for _, y in pairs)
        diff = sorted(y - x for x, y in pairs)
        out[shape] = {"pairs": len(pairs), "median_B_us": b[len(b) // 2], "median_E_us": e[len(e) // 2],
                      "median_added_us_per_call": diff[len(diff) // 2], "added_us_all": diff}
    return {"g7": out}


def edit_index(C, idx, pos, value):
    """In-place edit of int64 idx at flat position pos (write_rows, else an 8-byte write at data_ptr); its record."""
    import ctypes
    on_cuda = str(idx.device).startswith("cuda:")
    if not on_cuda and str(idx.device) != "cpu":
        raise RuntimeError(f"edit_index: unknown device {idx.device!r}")
    rec = {"grad_enabled": bool(C.is_grad_enabled()), "device": str(idx.device)}
    try:
        C.write_rows(idx, C.tensor(np.array([[value]], np.int64), "cuda" if on_cuda else "cpu", False), pos)
        rec["write_rows"] = "returned"
    except Exception as e:  # noqa: BLE001
        rec["write_rows"] = f"{type(e).__name__}: {e}"
        dst = ctypes.c_void_p(idx.data_ptr() + 8 * pos)
        v = ctypes.c_int64(value)
        if on_cuda:
            rt = ctypes.CDLL("libcudart.so.12", mode=os.RTLD_NOLOAD | os.RTLD_GLOBAL)
            rt.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            rec["cudaMemcpy"] = int(rt.cudaMemcpy(dst, ctypes.byref(v), 8, 1))
            if rec["cudaMemcpy"] != 0:
                raise RuntimeError(f"edit_index: cudaMemcpy returned {rec['cudaMemcpy']}")
        else:
            ctypes.memmove(dst, ctypes.byref(v), 8)
        idx.mark_modified()
        rec["direct_write"] = "data_ptr"
    rec["value_after"] = int(np.asarray(idx.numpy()).ravel()[pos])
    rec["revision_after"] = int(idx.revision)
    return rec


def edit_index_selftest(pkg_parent):
    """L48: edit_index then the backward on host tensors (CUDA hidden): weight [V, 0] float32, idx [N, 1] int64."""
    sys.path.insert(0, pkg_parent)
    import tensor_cuda as tc
    C = tc._C
    steps, recs = [], {}
    for edit in (False, True):
        w = C.tensor(np.zeros((V_G3, 0), np.float32), "cpu", True)
        idx = C.tensor((np.arange(N_G3, dtype=np.int64) % V_G3).reshape(N_G3, 1), "cpu", False)
        y = tc.embedding(w, idx)
        r = {}
        if edit:
            with tc.no_grad():
                r["edit"] = edit_index(C, idx, N_G3 // 2, V_G3 + 1000)
        try:
            y.backward()
            r.update(outcome="returned", grad_shape=list(w.grad.shape))
        except Exception as e:  # noqa: BLE001
            r.update(outcome="raised", exc_type=type(e).__name__, message=str(e))
        recs["edited" if edit else "unedited"] = r
    e = recs["edited"]
    steps.append(("edit_index on a host int64 idx under no_grad: grad mode off, write_rows refused, value written",
                  e["edit"]["grad_enabled"] is False and e["edit"]["write_rows"] != "returned"
                  and e["edit"]["value_after"] == V_G3 + 1000))
    steps.append(("host backward after the edit -> backward_refused's message",
                  g3_rules({BACKWARD_ROW: e})["backward_refused"]["ok"]))
    steps.append(("host backward without the edit returns", recs["unedited"]["outcome"] == "returned"))
    return steps, recs


def readback_bytes(t):
    """Device or host tensor -> (numpy array, its raw bytes); bfloat16 is widened to float32 exactly first."""
    if t.dtype == "bfloat16":
        t = t.astype("float32")
    a = np.ascontiguousarray(t.numpy())
    return a, a.view(np.uint8).tobytes()


def readback_selftest(pkg_parent):
    """L48: readback_bytes on host tensors of each output dtype, smallest shapes included (CUDA hidden)."""
    sys.path.insert(0, pkg_parent)
    import tensor_cuda as tc
    steps = []
    src = np.array([1.5, -2.25, 3.0, 0.125], np.float32)
    for dt in ("float32", "float16", "bfloat16"):
        for shape in ((1,), (4,), (2, 2)):
            base = src[:int(np.prod(shape))].reshape(shape)
            t = tc._C.tensor(base.copy(order="C"), "cpu", False)
            if dt != "float32":
                t = t.astype(dt)
            a, b = readback_bytes(t)
            want = base.astype(np.float16) if dt == "float16" else base
            steps.append((f"readback {dt} {list(shape)}", a.shape == shape and b == want.copy(order="C").tobytes()))
    return steps


def nonconstant(raw, itemsize):
    a = np.frombuffer(raw, dtype={1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[itemsize])
    return bool(a.size > 1 and a.any() and (a != a[0]).any())


def g2compare(dir_b, dir_e):
    sb = json.load(open(os.path.join(dir_b, "STEP.json")))["child"]["cases"]
    se = json.load(open(os.path.join(dir_e, "STEP.json")))["child"]["cases"]
    nb = np.load(os.path.join(dir_b, "outputs.npz"))
    ne = np.load(os.path.join(dir_e, "outputs.npz"))
    return compare_cases(sb, se, nb, ne)


def compare_cases(sb, se, nb, ne):
    rows, fails = {}, []
    for name in sorted(set(sb) | set(se)):
        b, e = sb.get(name, {}), se.get(name, {})
        r = {"B": b.get("outcome"), "E": e.get("outcome")}
        if b.get("outcome") == "raised" and e.get("outcome") == "raised" and b.get("message") == e.get("message"):
            r.update(ok=True, not_accepted_by_B=True, message=b.get("message"))
            rows[name] = r
            continue
        ok = b.get("outcome") == "returned" and e.get("outcome") == "returned"
        if ok:
            ok = all(b.get(k) == e.get(k) for k in ("shape", "dtype", "nbytes", "view_dtype"))
            item = np.dtype(e["view_dtype"]).itemsize
            rb, re_ = bytes(nb[name]), bytes(ne[name])
            r["B_nonconstant"] = nonconstant(rb, item)
            r["E_nonconstant"] = nonconstant(re_, item)
            r["bitwise_equal"] = rb == re_
            ok = ok and r["B_nonconstant"] and r["E_nonconstant"] and r["bitwise_equal"]
        r["ok"] = ok
        if not ok:
            fails.append(name)
        rows[name] = r
    compared = sorted(n for n, r in rows.items() if "bitwise_equal" in r)
    f32_skipped = sorted(n for n, r in rows.items() if "float32" in n and n not in compared)
    return {"verdict": "PASS" if compared and not fails and not f32_skipped else "FAIL", "n_cases": len(rows),
            "n_compared_bitwise": len(compared), "float32_cases_not_compared": f32_skipped, "failing": fails,
            "cases": rows}


def selftest():
    steps = []
    good = {f"idx_{v}_{p}": {"outcome": "raised", "exc_type": "RuntimeError", "launches": 1, "guards_unchanged": True,
                             "message": f"embedding: index out of range at position {POS[p]} (flat): value {VAL[v]}; "
                                        f"weight has {V_G3} rows, so indices must be in [0, {V_G3})"}
            for v in VAL for p in POS}
    good["idx_valid_control"] = {"outcome": "returned", "launches": 2, "guards_unchanged": True}
    good["backward_inplace_V_plus_1000_middle"] = {
        "outcome": "raised", "message": f"embedding backward: index out of range at position {N_G3 // 2} (flat): "
                                        f"value {V_G3 + 1000}; weight has {V_G3} rows"}
    for n in ("free_cudaFree", "free_cudaFreeAsync"):
        good[n] = {"fired": 1, "injected_name": "cudaErrorInvalidDevice", "later_entry": {"outcome": "returned"},
                   "stats": {"failures": 1, "last_error": "cudaErrorInvalidDevice"}}
    good["sticky_trap"] = {"driver_steps": {"cuCtxSynchronize": 719}, "stats": {"failures": 1, "last_error": "x"},
                           "later_calls": [{"outcome": "raised"}, {"outcome": "raised"}]}
    steps.append(("g3_E all rules pass on a constructed passing set",
                  line_verdict("g3_E", {"rows": good}, None)["verdict"] == "PASS"))
    m05 = json.loads(json.dumps(good))
    m05["idx_V_last"] = {"outcome": "returned", "launches": 1, "guards_unchanged": True}
    steps.append(("g3_m05 KILLED when one index row is not refused",
                  line_verdict("g3_m05", {"rows": m05}, None)["verdict"] == "KILLED"))
    steps.append(("g3_m05 SURVIVED on the passing set", line_verdict("g3_m05", {"rows": good}, None)["verdict"] ==
                  "SURVIVED"))
    m06 = json.loads(json.dumps(good))
    m06["free_cudaFree"]["stats"] = {"failures": 0, "last_error": None}
    steps.append(("g3_m06 KILLED when the counter reads 0", line_verdict("g3_m06", {"rows": m06}, None)["verdict"] ==
                  "KILLED"))
    m07 = json.loads(json.dumps(good))
    m07["free_cudaFreeAsync"]["later_entry"] = {"outcome": "raised", "message": "CUDA error at ew_binary: invalid"}
    steps.append(("g3_m07 KILLED when the later entry raises", line_verdict("g3_m07", {"rows": m07},
                                                                             None)["verdict"] == "KILLED"))
    wrongpos = json.loads(json.dumps(good))
    wrongpos["idx_minus1_middle"]["message"] = wrongpos["idx_minus1_first"]["message"]
    steps.append(("g3_E FAIL when a message names the wrong position",
                  line_verdict("g3_E", {"rows": wrongpos}, None)["verdict"] == "FAIL"))
    two = json.loads(json.dumps(good))
    two["idx_V_first"]["launches"] = 2
    steps.append(("g3_E FAIL when a refused row launched the gather", line_verdict("g3_E", {"rows": two},
                                                                                    None)["verdict"] == "FAIL"))
    absent = json.loads(json.dumps(good))
    absent["free_cudaFree"]["stats"] = "absent"
    steps.append(("g3_E FAIL when _storage_free_stats is absent (Build B)",
                  line_verdict("g3_E", {"rows": absent}, None)["verdict"] == "FAIL"))
    steps.append(("g3_E FAIL on an empty row set", line_verdict("g3_E", {"rows": {}}, None)["verdict"] == "FAIL"))
    steps.append(("g3r_E all rules pass on the passing set", line_verdict("g3r_E", {"rows": good}, None)["verdict"] ==
                  "PASS"))
    steps.append(("g3r_B RECORDED", line_verdict("g3r_B", {"rows": good}, None)["verdict"] == "RECORDED"))
    for arm, bad in (("m05", m05), ("m06", m06), ("m07", m07)):
        steps.append((f"g3r_{arm} KILLED by its own rule", line_verdict(f"g3r_{arm}", {"rows": bad}, None)["verdict"]
                      == "KILLED"))
    died = json.loads(json.dumps(good))
    died[BACKWARD_ROW] = {"outcome": "child_died", "returncode": 1, "mutant_markers": [],
                          "stderr_tail": "RuntimeError: op supports float32/float16/bfloat16 only"}
    steps.append(("g3r_E FAIL when the backward row's child dies before the backward",
                  line_verdict("g3r_E", {"rows": died}, None)["verdict"] == "FAIL"))
    steps.append(("g3r_m09 NOT_REACHED when the backward row died without m09's marker",
                  line_verdict("g3r_m09", {"rows": died}, None)["verdict"] == "NOT_REACHED"))
    m09 = json.loads(json.dumps(good))
    m09[BACKWARD_ROW] = {"outcome": "returned", "mutant_markers": ["ENG6_MUTANT_LINE m09"]}
    steps.append(("g3r_m09 KILLED when the backward returns after printing m09's marker",
                  line_verdict("g3r_m09", {"rows": m09}, None)["verdict"] == "KILLED"))
    m09b = json.loads(json.dumps(good))
    m09b[BACKWARD_ROW] = {"outcome": "raised", "message": "CUDA error at embedding_bwd: an illegal memory access",
                          "mutant_markers": ["ENG6_MUTANT_LINE m09"]}
    steps.append(("g3r_m09 KILLED when the unchecked scatter raises a CUDA error after m09's marker",
                  line_verdict("g3r_m09", {"rows": m09b}, None)["verdict"] == "KILLED"))
    m09c = json.loads(json.dumps(good))
    m09c[BACKWARD_ROW]["mutant_markers"] = ["ENG6_MUTANT_LINE m09"]
    steps.append(("g3r_m09 SURVIVED when the backward is still refused",
                  line_verdict("g3r_m09", {"rows": m09c}, None)["verdict"] == "SURVIVED"))
    wrongval = json.loads(json.dumps(good))
    wrongval[BACKWARD_ROW]["message"] = wrongval[BACKWARD_ROW]["message"].replace("value 1050;", "value 50;")
    steps.append(("g3r_E FAIL when the backward names another value",
                  line_verdict("g3r_E", {"rows": wrongval}, None)["verdict"] == "FAIL"))
    fwdmsg = json.loads(json.dumps(good))
    fwdmsg[BACKWARD_ROW]["message"] = fwdmsg[BACKWARD_ROW]["message"].replace("embedding backward:", "embedding:")
    steps.append(("g3r_E FAIL when the refusal is the forward's message",
                  line_verdict("g3r_E", {"rows": fwdmsg}, None)["verdict"] == "FAIL"))
    rng = np.random.default_rng(1)
    for dt, item in (("float32", 4), ("float16", 2), ("bfloat16-as-float32", 4), ("uint8", 1)):
        for n in (1, 2, 37):
            a = rng.integers(1, 200, size=n * item).astype(np.uint8)
            if n > 1:
                a[:item] = 1
                a[item:2 * item] = 2
            case = {"outcome": "returned", "shape": [n], "dtype": dt, "nbytes": len(a),
                    "view_dtype": {1: "uint8", 2: "float16", 4: "float32"}[item]}
            same = compare_cases({"c": case}, {"c": case}, {"c": a}, {"c": a})
            steps.append((f"g2 {dt} n={n}: identical bytes -> {'PASS' if n > 1 else 'FAIL (one element is constant)'}",
                          same["verdict"] == ("PASS" if n > 1 else "FAIL")))
            if n > 1:
                b2 = a.copy()
                b2[-1] ^= 1
                diff = compare_cases({"c": case}, {"c": case}, {"c": a}, {"c": b2})
                steps.append((f"g2 {dt} n={n}: one flipped bit -> FAIL", diff["verdict"] == "FAIL"))
    zero = np.zeros(16, np.uint8)
    zc = {"outcome": "returned", "shape": [4], "dtype": "float32", "nbytes": 16, "view_dtype": "float32"}
    steps.append(("g2 all-zero output -> FAIL (L19)", compare_cases({"c": zc}, {"c": zc}, {"c": zero},
                                                                    {"c": zero})["verdict"] == "FAIL"))
    rz = {"outcome": "raised", "message": "op supports float32/float16/bfloat16 only"}
    ok_case = {"outcome": "returned", "shape": [4], "dtype": "float32", "nbytes": 16, "view_dtype": "float32"}
    good4 = np.arange(16, dtype=np.uint8) + 1
    steps.append(("g2 a case both builds refuse identically is skipped, the rest compared -> PASS",
                  compare_cases({"x_float16": rz, "y_float32": ok_case}, {"x_float16": rz, "y_float32": ok_case},
                                {"y_float32": good4}, {"y_float32": good4})["verdict"] == "PASS"))
    steps.append(("g2 a float32 case both builds refuse -> FAIL (never vacuous)",
                  compare_cases({"x_float32": rz}, {"x_float32": rz}, {}, {})["verdict"] == "FAIL"))
    steps.append(("g2 raised on one side -> FAIL", compare_cases({"c": zc}, {"c": {"outcome": "raised"}},
                                                                 {"c": zero}, {})["verdict"] == "FAIL"))
    g7 = g7_summary([{"repeat": i, "arm": a, "us_per_call": {"s": 10.0 + (5.0 if a == "E" else 0.0) + i}}
                     for i in range(5) for a in ("B", "E")])
    steps.append(("g7 paired median added time = 5.0 us", g7["g7"]["s"]["median_added_us_per_call"] == 5.0))
    return {"steps": [{"step": s, "ok": bool(ok)} for s, ok in steps], "all_ok": all(ok for _, ok in steps)}


def selftest_f1():
    """L48 for the F1 rules: every tightened rule on constructed passing and failing sets."""
    steps = []
    msg = "embedding: index out of range at position {p} (flat): value {v}; weight has 50 rows, so indices must be in [0, 50)"
    good = {f"idx_{v}_{p}": {"outcome": "raised", "exc_type": "RuntimeError", "launches": 1, "guards_unchanged": True,
                             "message": msg.format(p=POS[p], v=VAL[v])} for v in VAL for p in POS}
    good["idx_valid_control"] = {"outcome": "returned", "launches": 1, "guards_unchanged": True, "values_ok": True}
    for name, val in BACKWARD_ROWS.items():
        good[name] = {"outcome": "raised", "exc_type": "RuntimeError", "guards_unchanged": True,
                      "decoys_unchanged": True, "edit": {"grad_enabled": False, "value_after": val},
                      "message": f"embedding backward: index out of range at position 8 (flat): value {val}; weight "
                                 f"has 50 rows, so indices must be in [0, 50)"}
    good["backward_control"] = {"outcome": "returned", "grad_ok": True, "guards_unchanged": True,
                                "decoys_unchanged": True}
    for n in ("free_cudaFree", "free_cudaFreeAsync"):
        good[n] = {"fired": 1, "missing": 0, "codes": [101], "slots": [101], "names": ["cudaErrorInvalidDevice"],
                   "strings": ["invalid device ordinal"], "slot_after_free": 0,
                   "later_entry": {"outcome": "returned", "all_two": True},
                   "stats": {"failures": 1, "last_error": "cudaErrorInvalidDevice"}}
    good["free_two_failures"] = {"fired": 2, "missing": 0, "codes": [101, 21], "slots": [101, 21],
                                 "names": ["cudaErrorInvalidDevice", "cudaErrorInvalidMemcpyDirection"],
                                 "slot_after_free": 0, "later_entry": {"outcome": "returned", "all_two": True},
                                 "stats": {"failures": 2, "last_error": "cudaErrorInvalidMemcpyDirection"}}
    good["sticky_trap"] = {"driver_steps": {"cuCtxGetCurrent": 0, "cuModuleLoadData": 0, "cuModuleGetFunction": 0,
                                            "cuLaunchKernel": 0, "cuCtxSynchronize": 719},
                           "stats": {"failures": 1, "last_error": "cudaErrorLaunchFailure"},
                           "later_calls": [{"outcome": "raised", "message": "cudaMalloc failed: unspecified launch "
                                                                             "failure"}] * 2}

    def v(line, rows):
        return line_verdict(line, {"rows": rows}, None)["verdict"]

    def mod(f):
        r = json.loads(json.dumps(good))
        f(r)
        return r
    steps.append(("g3f_E PASS on the constructed passing set", v("g3f_E", good) == "PASS"))
    steps.append(("g3f_E FAIL on an empty row set", v("g3f_E", {}) == "FAIL"))
    for label, f in (
            ("a trap-setup step nonzero (cuModuleLoadData 218)",
             lambda r: r["sticky_trap"]["driver_steps"].__setitem__("cuModuleLoadData", 218)),
            ("cuLaunchKernel nonzero", lambda r: r["sticky_trap"]["driver_steps"].__setitem__("cuLaunchKernel", 1)),
            ("sync returns another nonzero code (700)",
             lambda r: r["sticky_trap"]["driver_steps"].__setitem__("cuCtxSynchronize", 700)),
            ("free diagnostic names another error",
             lambda r: r["sticky_trap"]["stats"].__setitem__("last_error", "cudaErrorIllegalAddress")),
            ("free diagnostic counts 2", lambda r: r["sticky_trap"]["stats"].__setitem__("failures", 2)),
            ("a later call raises another error",
             lambda r: r["sticky_trap"].__setitem__("later_calls", [{"outcome": "raised", "message": "x"},
                                                                    {"outcome": "raised", "message": "cudaMalloc "
                                                                     "failed: unspecified launch failure"}])),
            ("a later call returns", lambda r: r["sticky_trap"].__setitem__("later_calls", [
                {"outcome": "raised", "message": "unspecified launch failure"}, {"outcome": "returned"}]))):
        steps.append((f"sticky_kept fails when {label}", v("g3f_E", mod(f)) == "FAIL"
                      and not g3f_rules(mod(f))["sticky_kept"]["ok"]))
    for label, f in (
            ("the injector found no real symbol (missing 1, fired 0)",
             lambda r: r["free_cudaFree"].update(missing=1, fired=0, codes=[], slots=[])),
            ("the returned code bypasses the slot (slot 0)", lambda r: r["free_cudaFree"].update(slots=[0])),
            ("a fallback code 101 with no slot reading", lambda r: r["free_cudaFreeAsync"].update(slots=[-1])),
            ("the injected error is another code", lambda r: r["free_cudaFree"].update(codes=[1], slots=[1])),
            ("the counter reads 0", lambda r: r["free_cudaFree"].__setitem__("stats", {"failures": 0,
                                                                                       "last_error": None})),
            ("two failures counted as 1", lambda r: r["free_two_failures"]["stats"].__setitem__("failures", 1)),
            ("two failures name the first error last",
             lambda r: r["free_two_failures"]["stats"].__setitem__("last_error", "cudaErrorInvalidDevice"))):
        steps.append((f"free_counted fails when {label}", not g3f_rules(mod(f))["free_counted"]["ok"]))
    for label, f in (
            ("the later entry returns a wrong value",
             lambda r: r["free_cudaFree"].__setitem__("later_entry", {"outcome": "returned", "all_two": False})),
            ("the later entry raises", lambda r: r["free_cudaFreeAsync"].__setitem__(
                "later_entry", {"outcome": "raised", "message": "CUDA error at ew_binary: invalid device ordinal"})),
            ("the slot still holds the error after the free",
             lambda r: r["free_cudaFree"].__setitem__("slot_after_free", 101))):
        steps.append((f"later_entry_clean fails when {label}", not g3f_rules(mod(f))["later_entry_clean"]["ok"]))
    for label, f in (
            ("a forward row is not refused", lambda r: r.__setitem__("idx_V_last", {"outcome": "returned",
                                                                                     "launches": 1})),
            ("a refused row launched twice", lambda r: r["idx_V_first"].__setitem__("launches", 2)),
            ("a weight guard changed", lambda r: r["idx_minus1_middle"].__setitem__("guards_unchanged", False))):
        steps.append((f"idx_refused fails when {label}", not g3f_rules(mod(f))["idx_refused"]["ok"]))
    steps.append(("control_accepted fails when the control output differs",
                  not g3f_rules(mod(lambda r: r["idx_valid_control"].__setitem__("values_ok", False)))[
                      "control_accepted"]["ok"]))
    for label, f in (
            ("a backward row returns", lambda r: r.__setitem__("backward_inplace_V_middle", {"outcome": "returned"})),
            ("a gradient decoy changed",
             lambda r: r["backward_inplace_minus1_middle"].__setitem__("decoys_unchanged", False)),
            ("a weight guard changed in the backward",
             lambda r: r["backward_inplace_V_plus_1000_middle"].__setitem__("guards_unchanged", False)),
            ("the edit ran with grad on", lambda r: r["backward_inplace_V_middle"]["edit"].__setitem__(
                "grad_enabled", True))):
        steps.append((f"backward_refused fails when {label}", not g3f_rules(mod(f))["backward_refused"]["ok"]))
    steps.append(("backward_control fails when the gradient differs",
                  not g3f_rules(mod(lambda r: r["backward_control"].__setitem__("grad_ok", False)))[
                      "backward_control"]["ok"]))
    bgood = mod(lambda r: [r[n].update(stats="absent", slot_after_free=101, later_entry={
        "outcome": "raised", "exc_type": "RuntimeError", "message": "CUDA error at ew_binary: invalid device ordinal"})
        for n in ("free_cudaFree", "free_cudaFreeAsync")] + [r["sticky_trap"].__setitem__("stats", "absent")])
    steps.append(("g3f_B RECORDED when B's later entry reports the injected error under its own name",
                  v("g3f_B", bgood) == "RECORDED"))
    steps.append(("g3f_B FAIL when B's later entry names another label",
                  v("g3f_B", mod(lambda r: [r[n].update(stats="absent", slot_after_free=101, later_entry={
                      "outcome": "raised", "exc_type": "RuntimeError",
                      "message": "CUDA error at embedding_fwd: invalid device ordinal"})
                      for n in ("free_cudaFree", "free_cudaFreeAsync")] + [
                      r["sticky_trap"].__setitem__("stats", "absent")])) == "FAIL"))
    steps.append(("g3f_B FAIL when B's later entry returns", v("g3f_B", mod(lambda r: r["sticky_trap"].__setitem__(
        "stats", "absent"))) == "FAIL"))
    m06 = mod(lambda r: r["free_cudaFree"].__setitem__("stats", {"failures": 0, "last_error": None}))
    steps.append(("g3f_m06f KILLED by free_counted", v("g3f_m06f", m06) == "KILLED"))
    steps.append(("g3f_m06f SURVIVED on the passing set", v("g3f_m06f", good) == "SURVIVED"))
    m07 = mod(lambda r: r["free_cudaFree"].update(slot_after_free=101, later_entry={"outcome": "raised"}))
    steps.append(("g3f_m07f KILLED by later_entry_clean", v("g3f_m07f", m07) == "KILLED"))
    m11 = mod(lambda r: r.__setitem__("idx_V_plus_1000_last", {"outcome": "returned", "launches": 1,
                                                               "mutant_markers": ["ENG6_MUTANT_LINE m11"]}))
    steps.append(("g3f_m11 KILLED when an idx row returns and shows m11's marker", v("g3f_m11", m11) == "KILLED"))
    m11n = mod(lambda r: r.__setitem__("idx_V_plus_1000_last", {"outcome": "returned", "launches": 1}))
    steps.append(("g3f_m11 NOT_REACHED without m11's marker", v("g3f_m11", m11n) == "NOT_REACHED"))
    m12 = mod(lambda r: r.__setitem__("backward_inplace_V_middle", {
        "outcome": "returned", "mutant_markers": ["ENG6_MUTANT_LINE m12"], "decoys_unchanged": False}))
    steps.append(("g3f_m12 KILLED when a backward row returns and shows m12's marker", v("g3f_m12", m12) == "KILLED"))
    steps.append(("g3f_m12 SURVIVED on the passing set", v("g3f_m12", good) == "SURVIVED"))
    z = "00" * 60
    k0 = {}
    for dt in ("float32", "float16", "bfloat16"):
        k0[f"k0_dequant_{dt}"] = {"outcome": "returned", "shape": [0, 5], "dtype": dt, "nbytes": 0, "hex": ""}
        for suf, shape, nb in (("", [3, 5], 60), ("_m1", [1, 8], 32)):
            rec = {"outcome": "returned", "shape": shape, "dtype": dt, "nbytes": nb, "hex": "00" * nb,
                   "all_zero": True}
            k0[f"k0_linear{suf}_{dt}"] = dict(rec)
            k0[f"k0_fused{suf}_{dt}"] = dict(rec)
    kb = json.loads(json.dumps(k0))
    for dt in ("float32", "float16", "bfloat16"):
        kb[f"k0_fused_{dt}"] = {"outcome": "returned", "shape": [3, 5], "dtype": dt, "nbytes": 60,
                                "hex": "5a" * 60, "all_zero": False}
    steps.append(("K = 0 rules pass when E equals B's two-stage zeros and B's fused is unwritten",
                  all(x["ok"] for x in k0_rules(kb, k0).values())))
    kx = json.loads(json.dumps(k0))
    kx["k0_fused_m1_float16"].update(hex="5a" * 32, all_zero=False)
    r = k0_rules(kb, kx)
    steps.append(("fused_k0_equals_two_stage fails on an unwritten (poisoned) fused output",
                  not r["fused_k0_equals_two_stage"]["ok"] and r["k0_linear_equal_B"]["ok"]))
    kd = json.loads(json.dumps(k0))
    kd["k0_fused_float32"] = {"outcome": "child_died"}
    steps.append(("fused_k0_equals_two_stage fails when the fused K = 0 child dies",
                  not k0_rules(kb, kd)["fused_k0_equals_two_stage"]["ok"]))
    kl = json.loads(json.dumps(k0))
    kl["k0_linear_bfloat16"]["hex"] = "01" + z[2:]
    steps.append(("k0_linear_equal_B fails when the two-stage bytes differ from B's",
                  not k0_rules(kb, kl)["k0_linear_equal_B"]["ok"]))
    kq = json.loads(json.dumps(k0))
    kq["k0_dequant_float32"]["shape"] = [5, 0]
    steps.append(("k0_dequant_empty fails on a [N, 0] result", not k0_rules(kb, kq)["k0_dequant_empty"]["ok"]))
    cm = {"k0": k0_rules(kb, kx), "k0_markers": ["ENG6_MUTANT_LINE m10"]}
    steps.append(("g2f_m10 KILLED when the fused K = 0 rule fails with m10's marker",
                  g2f_mutant_verdict(cm, "m10") == "KILLED"))
    steps.append(("g2f_m10 SURVIVED when the rule holds",
                  g2f_mutant_verdict({"k0": k0_rules(kb, k0), "k0_markers": ["ENG6_MUTANT_LINE m10"]}, "m10")
                  == "SURVIVED"))
    return {"steps": [{"step": s_, "ok": bool(ok)} for s_, ok in steps], "all_ok": all(ok for _, ok in steps)}


def selftest_f2():
    """L48 for the F2 rules on constructed passing and failing sets."""
    import copy
    steps = []
    good = f2_good_rows()

    def v(line, rows):
        return line_verdict(line, {"rows": rows}, None)["verdict"]

    def mod(f):
        r = copy.deepcopy(good)
        f(r)
        return r
    steps.append(("g3g_E PASS on the constructed passing set", v("g3g_E", good) == "PASS"))
    steps.append(("g3g_E FAIL on an empty row set", v("g3g_E", {}) == "FAIL"))
    for label, f, rule in (
            ("free_two_failures' later entry raises (F04)", lambda r: r["free_two_failures"].__setitem__(
                "later_entry", {"outcome": "raised", "message": "CUDA error at ew_binary: x"}), "later_entry_clean"),
            ("free_two_failures' slot still holds the second error (F04)",
             lambda r: r["free_two_failures"].__setitem__("slot_after_free", 21), "later_entry_clean"),
            ("an output decoy changed on a refused row", lambda r: r["idx_V_middle"].__setitem__(
                "out_decoys_unchanged", False), "output_guarded"),
            ("the control output is not in a guarded hole", lambda r: r["idx_valid_control"].__setitem__(
                "out_ptr", 12345), "output_guarded"),
            ("the accepted call after a refusal is refused (stale record)",
             lambda r: r["record_refused_then_accepted"]["calls"].__setitem__(1, {
                 "outcome": "raised", "message": "embedding: index out of range at position 3 (flat): value 57; x"}),
             "record_reset"),
            ("a second refusal names the first refusal's position and value",
             lambda r: r["record_second_refusal_own_position"]["calls"].__setitem__(1, {
                 "outcome": "raised", "message": "embedding: index out of range at position 3 (flat): value -1; x"}),
             "record_reset"),
            ("a two-bad-index call names the later position", lambda r: r["record_second_refusal_own_position"][
                "calls"].__setitem__(2, {"outcome": "raised", "message":
                                         "embedding: index out of range at position 5 (flat): value 99; x"}),
             "record_reset"),
            ("the backward after a refusal is refused", lambda r: r["record_backward_after_refusal"][
                "calls"].__setitem__(1, {"outcome": "raised", "backward": True, "message": "x"}), "record_reset"),
            ("a thread saw a failure", lambda r: r["record_two_threads"]["threads"]["t1"].__setitem__("n_fail", 1),
             "threads_isolated"),
            ("the late thread did not run", lambda r: r["record_two_threads"]["threads"].pop("late"),
             "threads_isolated"),
            ("an accepted call freed a record (cudaFree)", lambda r: r["record_counts_raw"][
                "accepted_delta"].__setitem__("cudaFree", 10), "no_record_alloc"),
            ("an accepted call memset a record", lambda r: r["record_counts_pooled"]["accepted_delta"].__setitem__(
                "cudaMemsetAsync", 10), "no_record_alloc"),
            ("accepted calls allocated twice per call (F1's design)", lambda r: r["record_counts_raw"][
                "accepted_delta"].__setitem__("cudaMalloc", 20), "no_record_alloc"),
            ("the refused call did not reset the record", lambda r: r["record_counts_raw"][
                "refused_delta"].pop("cudaMemsetAsync"), "no_record_alloc")):
        steps.append((f"{rule} fails when {label}", not g3g_rules(mod(f))[rule]["ok"] and v("g3g_E", mod(f)) == "FAIL"))
    m17 = mod(lambda r: [r["record_refused_then_accepted"]["calls"].__setitem__(1, {
        "outcome": "raised", "message": "embedding: index out of range at position 3 (flat): value 57; x"}),
        r["record_refused_then_accepted"].__setitem__("mutant_markers", ["ENG6_MUTANT_LINE m17"])])
    steps.append(("g3g_m17 KILLED when record_reset fails with m17's marker", v("g3g_m17", m17) == "KILLED"))
    m17n = mod(lambda r: r["record_refused_then_accepted"]["calls"].__setitem__(1, {"outcome": "raised"}))
    steps.append(("g3g_m17 NOT_REACHED without the marker", v("g3g_m17", m17n) == "NOT_REACHED"))
    steps.append(("g3g_m17 SURVIVED on the passing set", v("g3g_m17", good) == "SURVIVED"))
    steps.append(("g3f_E (F1 rules plus F04) still PASS on F1's constructed set",
                  all(x["ok"] for x in g3f_rules(good).values())))
    reps = [{"repeat": i, "arm": a, "us_per_call": {"s": {"B": 10.0, "EF1": 25.0, "EF3": 14.0}[a] + i}}
            for i in range(5) for a in ("B", "EF1", "EF3")]
    g = g7g_summary(reps)["g7g"]["s"]
    steps.append(("g7g medians: EF3 - B = 4, EF1 - B = 15, EF1 - EF3 = 11",
                  (g["median_added_us_EF3_vs_B"], g["median_added_us_EF1_vs_B"], g["median_saved_us_EF3_vs_EF1"])
                  == (4.0, 15.0, 11.0)))
    return {"steps": [{"step": s_, "ok": bool(ok)} for s_, ok in steps], "all_ok": all(ok for _, ok in steps)}


def f2_good_rows():
    msg = "embedding: index out of range at position {p} (flat): value {v}; weight has 50 rows, so indices must be in [0, 50)"
    holes = [1000 + 2 * i for i in range(32)]
    good = {f"idx_{v}_{p}": {"outcome": "raised", "exc_type": "RuntimeError", "launches": 1, "guards_unchanged": True,
                             "out_decoys_unchanged": True, "out_hole_ptrs": holes,
                             "message": msg.format(p=POS[p], v=VAL[v])} for v in VAL for p in POS}
    good["idx_valid_control"] = {"outcome": "returned", "launches": 1, "guards_unchanged": True, "values_ok": True,
                                 "out_decoys_unchanged": True, "out_hole_ptrs": holes, "out_ptr": holes[-1]}
    for name, val in BACKWARD_ROWS.items():
        good[name] = {"outcome": "raised", "exc_type": "RuntimeError", "guards_unchanged": True,
                      "decoys_unchanged": True, "edit": {"grad_enabled": False, "value_after": val},
                      "message": f"embedding backward: index out of range at position 8 (flat): value {val}; weight "
                                 f"has 50 rows, so indices must be in [0, 50)"}
    good["backward_control"] = {"outcome": "returned", "grad_ok": True, "guards_unchanged": True,
                                "decoys_unchanged": True}
    for n in ("free_cudaFree", "free_cudaFreeAsync"):
        good[n] = {"fired": 1, "missing": 0, "codes": [101], "slots": [101], "names": ["cudaErrorInvalidDevice"],
                   "strings": ["invalid device ordinal"], "slot_after_free": 0,
                   "later_entry": {"outcome": "returned", "all_two": True},
                   "stats": {"failures": 1, "last_error": "cudaErrorInvalidDevice"}}
    good["free_two_failures"] = {"fired": 2, "missing": 0, "codes": [101, 21], "slots": [101, 21],
                                 "names": ["cudaErrorInvalidDevice", "cudaErrorInvalidMemcpyDirection"],
                                 "slot_after_free": 0, "later_entry": {"outcome": "returned", "all_two": True},
                                 "stats": {"failures": 2, "last_error": "cudaErrorInvalidMemcpyDirection"}}
    good["sticky_trap"] = {"driver_steps": {"cuCtxGetCurrent": 0, "cuModuleLoadData": 0, "cuModuleGetFunction": 0,
                                            "cuLaunchKernel": 0, "cuCtxSynchronize": 719},
                           "stats": {"failures": 1, "last_error": "cudaErrorLaunchFailure"},
                           "later_calls": [{"outcome": "raised", "message": "cudaMalloc failed: unspecified launch "
                                                                             "failure"}] * 2}
    for mode, seq in REC_SEQS.items():
        good[f"record_{mode}"] = {"calls": [
            {"outcome": "raised", "message": msg.format(p=min(b)[0], v=min(b)[1])} if b else
            {"outcome": "returned", "values_ok": True} for b in seq]}
    good["record_backward_after_refusal"] = {"calls": [
        {"outcome": "raised", "message": msg.format(p=4, v=-2)},
        {"outcome": "returned", "backward": True, "grad_ok": True},
        {"outcome": "raised", "backward": True, "message": "embedding backward: index out of range at position 8 "
                                                           "(flat): value 1050; weight has 50 rows"},
        {"outcome": "returned", "backward": True, "grad_ok": True},
        {"outcome": "returned", "values_ok": True}]}
    good["record_two_threads"] = {"threads": {t: {"calls": 2 * n, "n_fail": 0, "thread_ident": i + 1}
                                              for i, (t, n) in enumerate(THREAD_ITERS.items())}}
    for mode, alloc in (("raw", "cudaMalloc"), ("pooled", "cudaMallocAsync")):
        good[f"record_counts_{mode}"] = {"n_calls": 10, "refused": True,
                                         "accepted_delta": {alloc: 10, "cudaMemcpy": 10, "cudaLaunchKernel": 10},
                                         "refused_delta": {alloc: 1, "cudaMemcpy": 2, "cudaMemsetAsync": 1}}
    return good


def rejudge_f1():
    gdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts", "eng6", "gpu")
    out = {}
    for name in sorted(os.listdir(gdir)):
        if not name.startswith("g3f_"):
            continue
        d = os.path.join(gdir, name)
        rec = json.load(open(os.path.join(d, "STEP.json")))
        old = json.load(open(os.path.join(d, "VERDICT.json")))
        new = line_verdict(name, rec, d)
        out[name] = {"recorded_verdict": old.get("verdict"), "new_verdict": new.get("verdict"),
                     "changed": old.get("verdict") != new.get("verdict"),
                     "rules_changed": {k: [old.get("rules", {}).get(k, {}).get("ok"), x["ok"]]
                                       for k, x in new.get("rules", {}).items()
                                       if old.get("rules", {}).get(k, {}).get("ok") != x["ok"]},
                     "later_entry_clean_now": new.get("rules", {}).get("later_entry_clean"),
                     "free_two_failures_row": {k: rec.get("rows", {}).get("free_two_failures", {}).get(k)
                                               for k in ("slot_after_free", "later_entry")}}
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "selftest_f2":
        res = selftest_f2()
        json.dump(res, open(sys.argv[2], "w"), indent=1)
        print("selftest_f2", res["all_ok"], sum(x["ok"] for x in res["steps"]), "/", len(res["steps"]))
        sys.exit(0 if res["all_ok"] else 1)
    if cmd == "rejudge_f1":
        res = rejudge_f1()
        json.dump(res, open(sys.argv[2], "w"), indent=1)
        print(json.dumps({k: [v["recorded_verdict"], v["new_verdict"], v["rules_changed"]] for k, v in res.items()}))
        sys.exit(0)
    if cmd == "selftest_f1":
        res = selftest_f1()
        json.dump(res, open(sys.argv[2], "w"), indent=1)
        print("selftest_f1", res["all_ok"], sum(x["ok"] for x in res["steps"]), "/", len(res["steps"]))
        sys.exit(0 if res["all_ok"] else 1)
    if cmd == "g2fcompare":
        res = g2f_compare(sys.argv[2], sys.argv[3])
        if len(sys.argv) > 5:
            res["mutant_verdict"] = g2f_mutant_verdict(res, sys.argv[5])
        json.dump(res, open(sys.argv[4], "w"), indent=1)
        print("G2F", res["verdict"], res.get("mutant_verdict", ""), {k: v["ok"] for k, v in res["k0"].items()})
        sys.exit(0)
    if cmd == "g2compare":
        res = g2compare(sys.argv[2], sys.argv[3])
        json.dump(res, open(sys.argv[4], "w"), indent=1)
        print("G2", res["verdict"], res["n_cases"], res["failing"])
    elif cmd == "line":
        d = sys.argv[3]
        rec = json.load(open(os.path.join(d, "STEP.json")))
        print(json.dumps(line_verdict(sys.argv[2], rec, d), indent=1)[:3000])
    elif cmd == "selftest":
        res = selftest()
        if len(sys.argv) > 3:
            rb = readback_selftest(sys.argv[3])
            res["steps"] += [{"step": s, "ok": bool(ok)} for s, ok in rb]
            if "--edit-index" in sys.argv:
                es, res["edit_index_records"] = edit_index_selftest(sys.argv[3])
                res["steps"] += [{"step": s, "ok": bool(ok)} for s, ok in es]
            res["all_ok"] = all(s["ok"] for s in res["steps"])
        json.dump(res, open(sys.argv[2], "w"), indent=1)
        print("selftest", res["all_ok"], sum(s["ok"] for s in res["steps"]), "/", len(res["steps"]))
        sys.exit(0 if res["all_ok"] else 1)
