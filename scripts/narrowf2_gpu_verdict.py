"""NARROW-F2 K5 post-device verdicts (copy of scripts/narrowf1_gpu_verdict.py, literals changed: G is the fixed arm in
place of F; the row0 line added), driven by the GPU step on the arms' records and, before staging, on constructed
records (L48: `python3 -B -P scripts/narrowf2_gpu_verdict.py drive <out.json>`).

Refusal lines (d1, d6c, d8c, d10c, d6b, d7): G raises RuntimeError with the CPU row's exact message and makes 0 CUDA
calls; B returns, the host reference is nonzero, and B's sampled values differ from it (L19). B's effect class: every
sample 1.0 = "codebook[0]" (d1), every sample 0.0 = "zero", every sample the poison 7.25 = "unwritten", otherwise
"wrong (other)". d8a: G refuses as above; B raises the launch error "invalid configuration argument" ("invalid
launch"). d12: every big-argument call on G is refused with 0 CUDA calls; on B its outcome equals the narrowed value's
(same message, or the same output digests, each nonzero and non-constant). r6b_device: both of G's calls refused.
n2: G refuses D2 with 0 allocation calls; the mutant makes >= 1 allocation call and its stderr carries "NARROWI1 n2".
cost_blend, cost_gemm: every tag's output digest is equal on B, E and G, each nonzero and non-constant; the timings
(median microseconds per call, G / E) are reported, never compared.
row0 (R-G1): on G every call returns, its zero/nonzero pattern equals the exact model's mask and each value is within
1e-6 of the exact softmax over the unmasked columns (and the sink); F's values on the calls it computes without
overflow (beyond, in_range) are bitwise equal to G's; mutant g1 (saturation dropped) is killed when one of its
overflow calls (max, max_2, min) differs from the reference and its stderr carries "NARROWF2 g1".
Prior art: none known to me beyond differential testing of two builds (McKeeman, 1998; unverified, lead to check).
"""
import json
import sys

POISON = 7.25
REFUSAL_LINES = {"d1": "codebook[0]", "d6c": "zero", "d8c": "zero", "d10c": "zero", "d8a": "invalid launch",
                 "d6b": "unwritten", "d7": "unwritten"}
INVALID_LAUNCH = "invalid configuration argument"
COST_LINES = ("cost_blend", "cost_gemm")


def refused(c):
    return (c.get("outcome") == "raised" and c.get("exc_type") == "RuntimeError"
            and c.get("message") == c.get("expect_message") and c.get("cuda_calls") == 0)


def b_effect(c):
    if c.get("outcome") == "raised" and INVALID_LAUNCH in (c.get("message") or ""):
        return "invalid launch"
    vals = c.get("values") or []
    if not vals:
        return None
    if all(v == 1.0 for v in vals) and c.get("tag") == "D1":
        return "codebook[0]"
    if all(v == 0.0 for v in vals):
        return "zero"
    if all(v == POISON for v in vals):
        return "unwritten"
    return "wrong (other)"


def line_verdict(line, recs):
    v = {"line": line, "checks": {}}
    if any(r.get("child_failed") for r in recs.values()):
        v["status"] = "FAIL"
        v["reason"] = "a child did not report"
        return v
    if line in REFUSAL_LINES:
        e = recs["G"]["calls"][0]
        b = recs["B"]["calls"][0]
        ref = b.get("reference") or []
        v["checks"]["G_refused_0_calls"] = refused(e)
        if REFUSAL_LINES[line] == "invalid launch":
            v["checks"]["B_raised_invalid_launch"] = (b.get("outcome") == "raised" and
                                                      INVALID_LAUNCH in (b.get("message") or ""))
        else:
            v["checks"]["B_returned"] = b.get("outcome") == "returned"
            v["checks"]["reference_nonzero"] = bool(ref) and all(x != 0 for x in ref)
            v["checks"]["B_differs_from_reference"] = b.get("values") is not None and b.get("values") != ref
        v["B_values"], v["reference"] = b.get("values"), ref
        v["B_effect"] = b_effect(b)
        v["predicted_B_effect"] = REFUSAL_LINES[line]
        v["B_effect_as_predicted"] = v["B_effect"] == REFUSAL_LINES[line]
    elif line == "d12":
        e = {c["tag"]: c for c in recs["G"]["calls"]}
        b = {c["tag"]: c for c in recs["B"]["calls"]}
        for tag, c in e.items():
            if tag.endswith("_big"):
                v["checks"][f"G_{tag}_refused"] = refused(c)
                bb, bs = b.get(tag), b.get(tag[:-4] + "_small")
                same = bb is not None and bs is not None and bb.get("outcome") == bs.get("outcome") and (
                    (bb["outcome"] == "raised" and bb.get("message") == bs.get("message")) or
                    (bb["outcome"] == "returned" and bb.get("digests") == bs.get("digests") and
                     all(d["nonzero"] and d["nonconstant"] for d in bb.get("digests") or [])))
                v["checks"][f"B_{tag}_runs_as_narrowed"] = same
    elif line == "r6b_device":
        calls = recs["G"]["calls"]
        v["checks"]["G_two_calls"] = len(calls) == 2
        for c in calls:
            v["checks"][f"G_{c['tag']}_refused_0_calls"] = refused(c)
    elif line in COST_LINES:
        arms = {a: {c["tag"]: c for c in recs[a]["calls"]} for a in ("B", "E", "G")}
        v["timing_us_median"], v["G_over_E"] = {}, {}
        for tag, f in arms["G"].items():
            ds = [arms[a].get(tag, {}).get("digests") for a in ("B", "E", "G")]
            v["checks"][f"{tag}_B_E_G_bitwise_equal"] = bool(ds[0]) and ds[0] == ds[1] == ds[2] and all(
                d["nonzero"] and d["nonconstant"] for d in ds[2])
            t = {a: arms[a].get(tag, {}).get("median_us") for a in ("B", "E", "G")}
            v["timing_us_median"][tag] = t
            v["G_over_E"][tag] = round(t["G"] / t["E"], 4) if t["E"] and t["G"] else None
        v["timing_note"] = "reported only (no bar): median of the per-repeat mean microseconds per call"
    elif line == "n2":
        e, m = recs["G"]["calls"][0], recs["n2"]["calls"][0]
        v["checks"]["G_refused_0_calls"] = refused(e)
        v["checks"]["G_0_alloc_calls"] = e.get("alloc_calls") == 0
        v["checks"]["n2_alloc_calls_ge_1"] = (m.get("alloc_calls") or 0) >= 1
        v["checks"]["n2_marker"] = "NARROWI1 n2" in (recs["n2"].get("markers") or [])
        v["mutant_n2"] = "killed" if v["checks"]["n2_alloc_calls_ge_1"] and v["checks"]["n2_marker"] else "SURVIVED"
    elif line == "row0":
        g = {c["tag"]: c for c in recs["G"]["calls"]}
        f = {c["tag"]: c for c in recs.get("F", {}).get("calls", [])}
        m = {c["tag"]: c for c in recs.get("g1", {}).get("calls", [])}
        v["G_values"], v["F_values"], v["g1_values"] = {}, {}, {}
        def matches(c):
            ref, vals = c.get("reference") or [], c.get("values")
            return (c.get("outcome") == "returned" and vals is not None and len(vals) == len(ref) and
                    all((x == 0.0) == (r == 0.0) and abs(x - r) <= 1e-6 for x, r in zip(vals, ref)))
        for tag, c in g.items():
            vals = c.get("values")
            v["checks"][f"G_{tag}_exact_model"] = matches(c)
            v["G_values"][tag] = vals
            if tag.endswith(("_beyond", "_in_range")):
                fv = f.get(tag, {}).get("values")
                v["checks"][f"F_equals_G_{tag}"] = fv is not None and fv == vals and any(x != 0.0 for x in vals or [])
            v["F_values"][tag] = f.get(tag, {}).get("values")
            v["g1_values"][tag] = m.get(tag, {}).get("values")
        diff = [t for t in m if t.endswith(("_max", "_max_2", "_min")) and not matches(m[t])]
        v["g1_overflow_calls_differing"] = diff
        v["checks"]["g1_differs_on_an_overflow_call"] = bool(diff)
        v["checks"]["g1_marker"] = "NARROWF2 g1" in (recs.get("g1", {}).get("markers") or [])
        v["mutant_g1"] = "killed" if diff and v["checks"]["g1_marker"] else "SURVIVED"
    else:
        v["status"] = "FAIL"
        v["reason"] = "unknown line"
        return v
    v["status"] = "PASS" if v["checks"] and all(v["checks"].values()) else "FAIL"
    return v


def constructed():
    msg = "int4_linear_fused: K = x.shape[-1] = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused"
    e_ok = {"tag": "D6C", "outcome": "raised", "exc_type": "RuntimeError", "message": msg, "expect_message": msg,
            "cuda_calls": 0, "alloc_calls": 0}
    b_zero = {"tag": "D6C", "outcome": "returned", "values": [0.0], "reference": [1.0], "expect_message": msg,
              "cuda_calls": 7, "alloc_calls": 1}
    cases = []
    cases.append(("d6c B zero, F refused", "d6c", {"B": {"calls": [b_zero]}, "G": {"calls": [e_ok]}}, "PASS"))
    cases.append(("d6c B correct", "d6c", {"B": {"calls": [dict(b_zero, values=[1.0])]}, "G": {"calls": [e_ok]}},
                  "FAIL"))
    cases.append(("d6c F not refused", "d6c", {"B": {"calls": [b_zero]},
                                              "G": {"calls": [dict(e_ok, outcome="returned")]}}, "FAIL"))
    cases.append(("d6c F refused after a CUDA call", "d6c", {"B": {"calls": [b_zero]},
                                                            "G": {"calls": [dict(e_ok, cuda_calls=1)]}}, "FAIL"))
    cases.append(("d6c reference zero", "d6c", {"B": {"calls": [dict(b_zero, reference=[0.0], values=[3.0])]},
                                                "G": {"calls": [e_ok]}}, "FAIL"))
    d1m = "apa_quantize_gather: boundaries.numel() = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused"
    cases.append(("d1 codebook[0]", "d1", {"B": {"calls": [{"tag": "D1", "outcome": "returned", "values": [1.0] * 8,
                                                             "reference": [2.0] * 8}]},
                                          "G": {"calls": [dict(e_ok, tag="D1", message=d1m, expect_message=d1m)]}},
                  "PASS"))
    cases.append(("d8a invalid launch", "d8a",
                  {"B": {"calls": [{"tag": "D8A", "outcome": "raised", "exc_type": "RuntimeError",
                                    "message": "CUDA error at intn_linear_fused: invalid configuration argument"}]},
                   "G": {"calls": [e_ok]}}, "PASS"))
    cases.append(("d8a returned (the superseded unwritten prediction)", "d8a",
                  {"B": {"calls": [{"tag": "D8A", "outcome": "returned", "values": [POISON] * 4,
                                    "reference": [1.0] * 4}]}, "G": {"calls": [e_ok]}}, "FAIL"))
    r6 = [dict(e_ok, tag="R6b_device"), dict(e_ok, tag="R6b_device_codebook")]
    cases.append(("r6b both refused", "r6b_device", {"G": {"calls": r6}}, "PASS"))
    cases.append(("r6b codebook not refused", "r6b_device",
                  {"G": {"calls": [r6[0], dict(r6[1], outcome="returned")]}}, "FAIL"))
    cases.append(("r6b one call only", "r6b_device", {"G": {"calls": r6[:1]}}, "FAIL"))
    cd = [{"shape": [1, 32, 1, 8192], "dtype": "float16", "sha256": "c" * 64, "nonzero": True, "nonconstant": True}]
    cb = {"tag": "blend_bounded", "outcome": "returned", "digests": cd, "median_us": 10.0}
    cases.append(("cost identical", "cost_blend", {a: {"calls": [cb]} for a in ("B", "E", "G")}, "PASS"))
    cases.append(("cost F differs", "cost_blend", {"B": {"calls": [cb]}, "E": {"calls": [cb]},
                                                   "G": {"calls": [dict(cb, digests=[dict(cd[0], sha256="d" * 64)])]}},
                  "FAIL"))
    cases.append(("cost constant output", "cost_gemm",
                  {a: {"calls": [dict(cb, digests=[dict(cd[0], nonconstant=False)])]} for a in ("B", "E", "G")},
                  "FAIL"))
    d12_e = [{"tag": "bs_Lq_big", "outcome": "raised", "exc_type": "RuntimeError", "message": "m", "expect_message": "m",
              "cuda_calls": 0}]
    dg = [{"shape": [1, 1, 8, 16], "dtype": "float16", "sha256": "a" * 64, "nonzero": True, "nonconstant": True}]
    d12_b = [{"tag": "bs_Lq_big", "outcome": "returned", "digests": dg},
             {"tag": "bs_Lq_small", "outcome": "returned", "digests": dg}]
    cases.append(("d12 narrowed", "d12", {"B": {"calls": d12_b}, "G": {"calls": d12_e}}, "PASS"))
    cases.append(("d12 B differs", "d12", {"B": {"calls": [d12_b[0], dict(d12_b[1], digests=[dict(dg[0], sha256="b" * 64)])]},
                                          "G": {"calls": d12_e}}, "FAIL"))
    cases.append(("d12 constant output", "d12", {"B": {"calls": [dict(d12_b[0], digests=[dict(dg[0], nonconstant=False)]),
                                                                dict(d12_b[1], digests=[dict(dg[0], nonconstant=False)])]},
                                                "G": {"calls": d12_e}}, "FAIL"))
    n2m = {"tag": "D2_device", "outcome": "raised", "exc_type": "RuntimeError", "message": "x", "expect_message": "y",
           "cuda_calls": 3, "alloc_calls": 1}
    n2e = dict(e_ok, tag="D2_device")
    cases.append(("n2 killed", "n2", {"G": {"calls": [n2e]}, "n2": {"calls": [n2m], "markers": ["NARROWI1 n2"]}}, "PASS"))
    cases.append(("n2 survives", "n2", {"G": {"calls": [n2e]}, "n2": {"calls": [dict(n2m, alloc_calls=0)],
                                                                      "markers": ["NARROWI1 n2"]}}, "FAIL"))
    cases.append(("n2 no marker", "n2", {"G": {"calls": [n2e]}, "n2": {"calls": [n2m], "markers": []}}, "FAIL"))
    cases.append(("child failed", "d7", {"B": {"child_failed": True}, "G": {"calls": [e_ok]}}, "FAIL"))
    def rc(tag, vals, ref):
        return {"tag": tag, "outcome": "returned", "values": vals, "reference": ref, "cuda_calls": 4}
    third = 1.0 / 3.0
    g_ok = [rc("blend_max", [1.0], [1.0]), rc("sink_max_2", [0.33333334, 0.33333334, 0.33333334, 0.33333334],
                                                [third] * 4),
            rc("blend_min", [0.0], [0.0]), rc("blend_beyond", [1.0], [1.0]), rc("sink_in_range", [0.5], [0.5])]
    g1_wrap = [rc("blend_max", [0.0], [1.0]), rc("sink_max_2", [0.0] * 4, [third] * 4), rc("blend_min", [1.0], [0.0]),
               rc("blend_beyond", [1.0], [1.0]), rc("sink_in_range", [0.5], [0.5])]
    f_same = [dict(c) for c in g1_wrap]
    base = {"G": {"calls": g_ok}, "F": {"calls": f_same}, "g1": {"calls": g1_wrap, "markers": ["NARROWF2 g1"]}}
    cases.append(("row0 G exact, F equal where defined, g1 killed", "row0", base, "PASS"))
    cases.append(("row0 G masked wrongly", "row0", dict(base, G={"calls": [rc("blend_max", [0.0], [1.0])] + g_ok[1:]}),
                  "FAIL"))
    cases.append(("row0 G off by 1e-3", "row0", dict(base, G={"calls": [rc("blend_max", [0.999], [1.0])] + g_ok[1:]}),
                  "FAIL"))
    cases.append(("row0 F differs where defined", "row0",
                  dict(base, F={"calls": f_same[:3] + [rc("blend_beyond", [0.75], [1.0]), f_same[4]]}), "FAIL"))
    cases.append(("row0 g1 survives", "row0", dict(base, g1={"calls": g_ok, "markers": ["NARROWF2 g1"]}), "FAIL"))
    cases.append(("row0 g1 no marker", "row0", dict(base, g1={"calls": g1_wrap, "markers": []}), "FAIL"))
    return cases


def drive(out):
    rows = []
    for name, line, recs, want in constructed():
        got = line_verdict(line, recs)["status"]
        rows.append({"case": name, "line": line, "expected": want, "got": got, "ok": got == want})
    res = {"rows": rows, "all_ok": all(r["ok"] for r in rows),
           "r8_not_run": "exercised by the step's R-8 branch under the lease-side bwrap run (no device: nvidia-smi "
                         "fails, VERDICT 'not run (R-8)', exit 3); see artifacts/narrowf2/LEASE_SIDE.json"}
    json.dump(res, open(out, "w"), indent=1)
    for r in rows:
        print(r)
    print("all_ok", res["all_ok"])
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    if sys.argv[1] == "drive":
        sys.exit(drive(sys.argv[2]))
