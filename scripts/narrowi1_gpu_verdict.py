"""NARROW-I1 G6 post-device verdicts: one function per line kind, driven by the GPU step on the arms' records and,
before staging, on constructed records (L48: `python3 -B -P scripts/narrowi1_gpu_verdict.py drive <out.json>`).

Refusal lines (d1, d6c, d8c, d10c, d8a, d6b, d7): E raises RuntimeError with the CPU row's exact message and makes 0
CUDA calls; B returns, the host reference is nonzero, and B's sampled values differ from it (L19). B's effect class:
every sample 1.0 = "codebook[0]" (d1), every sample 0.0 = "zero", every sample the poison 7.25 = "unwritten",
otherwise "wrong (other)". d12: every big-argument call on E is refused with 0 CUDA calls; on B its outcome equals
the narrowed value's (same message, or the same output digests, each nonzero and non-constant). r6b_device: E's
refusal. n2: E refuses D2 with 0 allocation calls; the mutant makes >= 1 allocation call and its stderr carries
"NARROWI1 n2" (killed).
Prior art: none known to me beyond differential testing of two builds (McKeeman, 1998; unverified, lead to check).
"""
import json
import sys

POISON = 7.25
REFUSAL_LINES = {"d1": "codebook[0]", "d6c": "zero", "d8c": "zero", "d10c": "zero", "d8a": "unwritten",
                 "d6b": "unwritten", "d7": "unwritten"}


def refused(c):
    return (c.get("outcome") == "raised" and c.get("exc_type") == "RuntimeError"
            and c.get("message") == c.get("expect_message") and c.get("cuda_calls") == 0)


def b_effect(c):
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
        e = recs["E"]["calls"][0]
        b = recs["B"]["calls"][0]
        ref = b.get("reference") or []
        v["checks"]["E_refused_0_calls"] = refused(e)
        v["checks"]["B_returned"] = b.get("outcome") == "returned"
        v["checks"]["reference_nonzero"] = bool(ref) and all(x != 0 for x in ref)
        v["checks"]["B_differs_from_reference"] = b.get("values") is not None and b.get("values") != ref
        v["B_values"], v["reference"] = b.get("values"), ref
        v["B_effect"] = b_effect(b)
        v["predicted_B_effect"] = REFUSAL_LINES[line]
        v["B_effect_as_predicted"] = v["B_effect"] == REFUSAL_LINES[line]
    elif line == "d12":
        e = {c["tag"]: c for c in recs["E"]["calls"]}
        b = {c["tag"]: c for c in recs["B"]["calls"]}
        for tag, c in e.items():
            if tag.endswith("_big"):
                v["checks"][f"E_{tag}_refused"] = refused(c)
                bb, bs = b.get(tag), b.get(tag[:-4] + "_small")
                same = bb is not None and bs is not None and bb.get("outcome") == bs.get("outcome") and (
                    (bb["outcome"] == "raised" and bb.get("message") == bs.get("message")) or
                    (bb["outcome"] == "returned" and bb.get("digests") == bs.get("digests") and
                     all(d["nonzero"] and d["nonconstant"] for d in bb.get("digests") or [])))
                v["checks"][f"B_{tag}_runs_as_narrowed"] = same
    elif line == "r6b_device":
        v["checks"]["E_refused_0_calls"] = refused(recs["E"]["calls"][0])
    elif line == "n2":
        e, m = recs["E"]["calls"][0], recs["n2"]["calls"][0]
        v["checks"]["E_refused_0_calls"] = refused(e)
        v["checks"]["E_0_alloc_calls"] = e.get("alloc_calls") == 0
        v["checks"]["n2_alloc_calls_ge_1"] = (m.get("alloc_calls") or 0) >= 1
        v["checks"]["n2_marker"] = "NARROWI1 n2" in (recs["n2"].get("markers") or [])
        v["mutant_n2"] = "killed" if v["checks"]["n2_alloc_calls_ge_1"] and v["checks"]["n2_marker"] else "SURVIVED"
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
    cases.append(("d6c B zero, E refused", "d6c", {"B": {"calls": [b_zero]}, "E": {"calls": [e_ok]}}, "PASS"))
    cases.append(("d6c B correct", "d6c", {"B": {"calls": [dict(b_zero, values=[1.0])]}, "E": {"calls": [e_ok]}},
                  "FAIL"))
    cases.append(("d6c E not refused", "d6c", {"B": {"calls": [b_zero]},
                                              "E": {"calls": [dict(e_ok, outcome="returned")]}}, "FAIL"))
    cases.append(("d6c E refused after a CUDA call", "d6c", {"B": {"calls": [b_zero]},
                                                            "E": {"calls": [dict(e_ok, cuda_calls=1)]}}, "FAIL"))
    cases.append(("d6c reference zero", "d6c", {"B": {"calls": [dict(b_zero, reference=[0.0], values=[3.0])]},
                                                "E": {"calls": [e_ok]}}, "FAIL"))
    d1m = "apa_quantize_gather: boundaries.numel() = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused"
    cases.append(("d1 codebook[0]", "d1", {"B": {"calls": [{"tag": "D1", "outcome": "returned", "values": [1.0] * 8,
                                                             "reference": [2.0] * 8}]},
                                          "E": {"calls": [dict(e_ok, tag="D1", message=d1m, expect_message=d1m)]}},
                  "PASS"))
    cases.append(("d8a unwritten (poison)", "d8a",
                  {"B": {"calls": [{"tag": "D8A", "outcome": "returned", "values": [POISON] * 4,
                                    "reference": [1.0] * 4}]}, "E": {"calls": [e_ok]}}, "PASS"))
    d12_e = [{"tag": "bs_Lq_big", "outcome": "raised", "exc_type": "RuntimeError", "message": "m", "expect_message": "m",
              "cuda_calls": 0}]
    dg = [{"shape": [1, 1, 8, 16], "dtype": "float16", "sha256": "a" * 64, "nonzero": True, "nonconstant": True}]
    d12_b = [{"tag": "bs_Lq_big", "outcome": "returned", "digests": dg},
             {"tag": "bs_Lq_small", "outcome": "returned", "digests": dg}]
    cases.append(("d12 narrowed", "d12", {"B": {"calls": d12_b}, "E": {"calls": d12_e}}, "PASS"))
    cases.append(("d12 B differs", "d12", {"B": {"calls": [d12_b[0], dict(d12_b[1], digests=[dict(dg[0], sha256="b" * 64)])]},
                                          "E": {"calls": d12_e}}, "FAIL"))
    cases.append(("d12 constant output", "d12", {"B": {"calls": [dict(d12_b[0], digests=[dict(dg[0], nonconstant=False)]),
                                                                dict(d12_b[1], digests=[dict(dg[0], nonconstant=False)])]},
                                                "E": {"calls": d12_e}}, "FAIL"))
    n2m = {"tag": "D2_device", "outcome": "raised", "exc_type": "RuntimeError", "message": "x", "expect_message": "y",
           "cuda_calls": 3, "alloc_calls": 1}
    n2e = dict(e_ok, tag="D2_device")
    cases.append(("n2 killed", "n2", {"E": {"calls": [n2e]}, "n2": {"calls": [n2m], "markers": ["NARROWI1 n2"]}}, "PASS"))
    cases.append(("n2 survives", "n2", {"E": {"calls": [n2e]}, "n2": {"calls": [dict(n2m, alloc_calls=0)],
                                                                      "markers": ["NARROWI1 n2"]}}, "FAIL"))
    cases.append(("n2 no marker", "n2", {"E": {"calls": [n2e]}, "n2": {"calls": [n2m], "markers": []}}, "FAIL"))
    cases.append(("child failed", "d7", {"B": {"child_failed": True}, "E": {"calls": [e_ok]}}, "FAIL"))
    return cases


def drive(out):
    rows = []
    for name, line, recs, want in constructed():
        got = line_verdict(line, recs)["status"]
        rows.append({"case": name, "line": line, "expected": want, "got": got, "ok": got == want})
    res = {"rows": rows, "all_ok": all(r["ok"] for r in rows),
           "r8_not_run": "exercised by the step's R-8 branch under the lease-side bwrap run (no device: nvidia-smi "
                         "fails, VERDICT 'not run (R-8)', exit 3); see LEASE_SIDE.json"}
    json.dump(res, open(out, "w"), indent=1)
    for r in rows:
        print(r)
    print("all_ok", res["all_ok"])
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    if sys.argv[1] == "drive":
        sys.exit(drive(sys.argv[2]))
