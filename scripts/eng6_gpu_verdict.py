"""ENG6 post-device code: verdicts of the staged GPU lines and the G2 Build B / Build E comparison (CPU only).

  python3 -B -P scripts/eng6_gpu_verdict.py g2compare <dir g2_B> <dir g2_E> <out.json>
  python3 -B -P scripts/eng6_gpu_verdict.py line <line> <dir>          (re-judge a finished line's STEP.json)
  python3 -B -P scripts/eng6_gpu_verdict.py selftest <out.json>        (L48: every rule on constructed results)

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


def line_verdict(line, rec, d):
    kind = line.split("_")[0]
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


if __name__ == "__main__":
    cmd = sys.argv[1]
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
