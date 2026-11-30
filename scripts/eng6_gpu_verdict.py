"""ENG6 post-device code: verdicts of the staged GPU lines and the G2 Build B / Build E comparison (CPU only).

  python3 -B -P scripts/eng6_gpu_verdict.py g2compare <dir g2_B> <dir g2_E> <out.json>
  python3 -B -P scripts/eng6_gpu_verdict.py line <line> <dir>          (re-judge a finished line's STEP.json)
  python3 -B -P scripts/eng6_gpu_verdict.py selftest <out.json>        (L48: every rule on constructed results)

G3 rules (Build E must pass all; a mutant line is KILLED when its rule fails): idx_refused (each device-index row is
refused naming its position and value, with exactly one kernel launch -- the index check -- and the guard tensors
unchanged), control_accepted (a valid index returns, two launches), backward_refused (E3), free_counted (each
injection fired once and _storage_free_stats reads failures 1 with the injected error's name), later_entry_clean (the
entry after the failed free returns), sticky_kept (after a real trap the later calls keep failing). Build B lines are
RECORDED.

Prior art: no prior art known to me beyond byte-wise output comparison (differential testing, McKeeman 1998,
unverified -- lead to check).
"""
import json
import os
import sys

import numpy as np

V_G3, N_G3 = 50, 17
POS = {"first": 0, "middle": N_G3 // 2, "last": N_G3 - 1}
VAL = {"minus1": -1, "V": V_G3, "V_plus_1000": V_G3 + 1000}
KILL_RULE = {"m05": "idx_refused", "m06": "free_counted", "m07": "later_entry_clean"}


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
    if kind == "g3":
        arm = line.split("_", 1)[1]
        rules = g3_rules(rec.get("rows", {}))
        if arm == "E":
            v = "PASS" if all(x["ok"] for x in rules.values()) else "FAIL"
        elif arm in KILL_RULE:
            v = "KILLED" if not rules[KILL_RULE[arm]]["ok"] else "SURVIVED"
        else:
            v = "RECORDED"
        markers = sorted({m for r in rec.get("rows", {}).values() for m in r.get("mutant_markers", [])})
        return {"line": line, "verdict": v, "rules": rules, "mutant_markers": markers}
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
            res["all_ok"] = all(s["ok"] for s in res["steps"])
        json.dump(res, open(sys.argv[2], "w"), indent=1)
        print("selftest", res["all_ok"], sum(s["ok"] for s in res["steps"]), "/", len(res["steps"]))
        sys.exit(0 if res["all_ok"] else 1)
