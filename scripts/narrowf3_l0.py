"""NARROW-F3 L0: re-find every cite of the order at a8ff126a8 (usage: narrowf3_l0.py <out.json>)."""
# Prior art: scripts/narrowf2_k0.py (this repo), copied in shape. No other prior art known to me.
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REV = "a8ff126a8"
K = "tensor_cuda/src/kernels.cu"
G2 = "artifacts/narrowf2/gpu"


def show(path):
    r = subprocess.run(["git", "show", f"{REV}:{path}"], cwd=ROOT, capture_output=True, timeout=120)
    return r.stdout.decode() if r.returncode == 0 else None


def jshow(path):
    t = show(path)
    return json.loads(t) if t is not None else None


def commit(c):
    r = subprocess.run(["git", "cat-file", "-t", c], cwd=ROOT, capture_output=True, text=True, timeout=60)
    return r.stdout.strip() == "commit"


def text_cite(cite, path, a, b, rx):
    t = show(path)
    if t is None:
        return {"cite": cite, "file": path, "found": False, "why": "file absent at base"}
    lines = t.split("\n")
    hits = [i + 1 for i, ln in enumerate(lines) if re.search(rx, ln)]
    inside = [h for h in hits if a <= h <= b]
    return {"cite": cite, "file": path, "range": [a, b], "regex": rx, "lines": inside or hits[:5],
            "found": bool(inside), "moved": bool(hits) and not inside}


def rows():
    out = []
    add = out.append
    for c, why in (("913705aff", "NARROW-F2 seat receipts"), ("3d5f1472e", "T21a GPU receipts"),
                   ("0db594976", "lead ledger: closing ruling on the model findings")):
        add({"cite": f"commit {c} ({why})", "found": commit(c),
             "note": None if commit(c) else "not in this worktree's object store; the production repository is off "
                                            "limits, so it is not searched there"})
    add({"cite": "mechanism doc orders/NARROW_F2_REV2_FIXES.md", "found": show("orders/NARROW_F2_REV2_FIXES.md")
         is not None})
    cases = show("scripts/narrowf2_gpu_cases.py") or ""
    add({"cite": "R-L1 / L99: narrowf2_gpu_cases.prepare has no n2 branch",
         "found": cases != "" and not re.search(r'line\s*==\s*"n2"|"n2"', cases),
         "n2_mentions": len(re.findall(r'"n2"', cases))})
    for arm in ("G", "n2"):
        rec = jshow(f"{G2}/n2/{arm}.json")
        add({"cite": f"L55 / L99: {G2}/n2/{arm}.json has calls: []", "found": rec is not None and rec.get("calls") == [],
             "returncode": rec and rec.get("returncode"), "markers": rec and rec.get("markers")})
    add({"cite": f"L55: {G2}/n2/VERDICT.json absent (the verdict raised on the empty record)",
         "found": show(f"{G2}/n2/VERDICT.json") is None})
    add(text_cite("R-L2: NARROW-I1's G5 model reads artifacts/narrowf1/gpu", "scripts/narrowi1_models.py", 1, 400,
                  r'"artifacts/narrowf1/gpu"'))
    status = {}
    for ln in ("d1", "d6c", "d8c", "d10c", "d8a", "d6b", "d7", "d12", "r6b_device", "row0", "cost_blend", "cost_gemm"):
        v = jshow(f"{G2}/{ln}/VERDICT.json")
        status[ln] = (v or {}).get("status"), (v or {}).get("seconds")
    g4 = {}
    for a in ("B", "G"):
        for k in range(1, 11):
            st = jshow(f"{G2}/g4_{a}_{k:02d}/STEP.json")
            g4[f"g4_{a}_{k:02d}"] = (st or {}).get("suite_exit")
    cmp_ = jshow("artifacts/narrowf2/K5_GPU_SUITE_COMPARE.json") or {}
    passed = sum(1 for s in status.values() if s[0] == "PASS") + sum(1 for e in g4.values() if e == 0)
    add({"cite": "Follows: T21a 32 of 33 lines passed; suite per ID B = G over 6,193 IDs; n2 failed",
         "found": passed == 32 and cmp_.get("ids") == 6193 and cmp_.get("verdict") == "PASS" and not cmp_.get(
             "differences"), "case_lines": status, "suite_chunk_exits": g4, "lines_passed": passed,
         "suite_compare": {k: cmp_.get(k) for k in ("B", "E", "ids", "verdict")}})
    for ln, want in (("d6b", ("zero", "unwritten")), ("d7", ("zero", "unwritten"))):
        v = jshow(f"{G2}/{ln}/VERDICT.json") or {}
        add({"cite": f"R-L2: {ln} observed zero where unwritten was predicted",
             "found": (v.get("B_effect"), v.get("predicted_B_effect")) == want,
             "observed": v.get("B_effect"), "predicted": v.get("predicted_B_effect")})
    med = {a: {c["tag"]: c["median_us"] for c in jshow(f"{G2}/cost_blend/{a}.json")["calls"]} for a in "BEG"}
    ratios = {t: med["G"][t] / med["E"][t] for t in med["G"]}
    raw = {dt: [min(r for t, r in ratios.items() if t.startswith(dt)), max(r for t, r in ratios.items()
                                                                           if t.startswith(dt))]
           for dt in ("float32", "bfloat16", "float16")}
    rng = {dt: [round(x, 4) for x in v] for dt, v in raw.items()}
    add({"cite": "Why 3 / L99: cost_blend G/E float32 1.09-1.25, bf16 1.06-1.13, fp16 about 1.0-1.07 (L15: "
                 "0.995-1.073)", "ratios": {t: round(r, 4) for t, r in ratios.items()}, "ranges": rng,
         "cells": len(ratios),
         "found": len(ratios) == 15 and [round(x, 2) for x in raw["float32"]] == [1.09, 1.25]
         and [round(x, 2) for x in raw["bfloat16"]] == [1.06, 1.13]
         and round(raw["float16"][0], 3) == 0.995 and round(raw["float16"][1], 3) == 1.073})
    gm = {a: {c["tag"]: c["median_us"] for c in jshow(f"{G2}/cost_gemm/{a}.json")["calls"]} for a in "EG"}
    gr = [gm["G"][t] / gm["E"][t] for t in gm["G"]]
    add({"cite": "R-L3: int4/intn tile counters cost 0.92-0.99x", "range": [round(min(gr), 4), round(max(gr), 4)],
         "found": [round(min(gr), 2), round(max(gr), 2)] == [0.92, 0.99]})
    for arm, rec, pre in (("G", "artifacts/narrowf2/build/BUILD_G.json", "56ce6349"),
                          ("E", "artifacts/narrowi1/build/BUILD_E.json", "f58503bb"),
                          ("B", "artifacts/narrowi1/build/BUILD_B.json", "fdc883d2")):
        j = jshow(rec) or json.load(open(os.path.join(ROOT, rec)))
        add({"cite": f"Builds: {arm} module {pre}...", "receipt": rec, "module_sha256": j["module_sha256"],
             "found": j["module_sha256"].startswith(pre)})
    t = show(K) or ""
    hits = [i + 1 for i, ln in enumerate(t.split("\n")) if "int64_t j" in ln]
    blend = [h for h in hits if 4380 <= h <= 4640]
    add({"cite": 'L82: grep -n "int64_t j" kernels.cu; the 12 blend loops (NARROW-F1 R-F3)', "all_hits": hits,
         "blend_hits": blend, "found": len(blend) == 12})
    k3 = jshow("artifacts/narrowf2/K3_REFUSALS_F_G.json") or {}
    add({"cite": "R-L3: F1's 111 refusal rows", "found": k3.get("rows_G") == 111 and k3.get("verdict") == "PASS",
         "rows_G": k3.get("rows_G")})
    cen = show("artifacts/narrowf2/ROW0_CENSUS.json") or ""
    add({"cite": "L118: consumers mistral7b_tc.py:283,298 and gpt_oss20b_tc.py:492 (F2's census)",
         "found": all(s in cen for s in ("mistral7b_tc.py:283", "298", "gpt_oss20b_tc.py:492"))})
    gl = jshow("artifacts/narrowf2/GPU_LINES.json") or {}
    n2 = [x for x in gl.get("lines", []) if x["line"] == "n2"]
    add({"cite": "L82 / R-L1: the n2 line entry in artifacts/narrowf2/GPU_LINES.json (device bulk/rank [1, 2^31])",
         "found": bool(n2) and "[1, 2^31]" in n2[0]["description"], "entry": n2[0] if n2 else None})
    add({"cite": "L4: F2's gpu_G suite series", "found": show("artifacts/narrowf2/suite/gpu_G/outcomes.json") is not None
         or os.path.isdir(os.path.join(ROOT, "artifacts/narrowf2/suite/gpu_G"))})
    add({"cite": "L08: F2's build script scripts/narrowf2_build.py", "found": show("scripts/narrowf2_build.py") is not
         None})
    return out


def main():
    rs = rows()
    res = {"base": REV, "rows": rs, "found": sum(r["found"] for r in rs), "total": len(rs),
           "not_found": [r["cite"] for r in rs if not r["found"]]}
    with open(sys.argv[1], "w") as f:
        json.dump(res, f, indent=1)
    for r in rs:
        print("FOUND" if r["found"] else "NOT FOUND", r["cite"])
    print(res["found"], "of", res["total"])


if __name__ == "__main__":
    main()
