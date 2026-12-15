"""ENG8H-F2 GHG2: F1's gate inputs re-run on Build G compared with Build F's receipts, row by row, under the classes
registered in artifacts/eng8h_f2/GHG2_EXPECTED.json (written before the comparison).

Usage (worktree root): python3 -B -P scripts/eng8hf2_ghg2.py <out.json>

Inputs: artifacts/eng8h_f1/probe/F_{hidden,standin,special}.json and artifacts/eng8h_f1/repro/ROWS_F.json (Build F);
artifacts/eng8h_f2/probe/G_{hidden,standin,special}.json and F1ROWS_G.json (Build G) and the repeat runs G_rep_* /
F1ROWS_G_rep.json (and a third stand-in run G_rep2_standin.json), which are the determinism control: a field that differs between G and G_rep (the stand-in does not
execute kernels, so bytes it never writes are whatever malloc returned) is volatile and not compared; its sha-free
structure (shape, dtype, device) still is.

Prior art: receipt-diffing gates (ENG3/ENG5/ENG8-H, this repo); no other prior art known to me.
"""
import json
import re
import sys

F1 = "artifacts/eng8h_f1/"
F2 = "artifacts/eng8h_f2/"
ALLOC = {"cudaMalloc", "cudaMallocAsync", "cudaFree", "cudaFreeAsync", "cudaDeviceGetDefaultMemPool",
         "cudaMemPoolSetAttribute", "cudaMemPoolGetAttribute", "cudaMemPoolTrimTo", "cudaMemGetInfo", "cudaGetDevice"}
REFUSAL = re.compile(r"^(.+?): (\S+) must be a CUDA tensor \(got host storage\)$")


def flat(x, pre=""):
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            out.update(flat(v, f"{pre}.{k}" if pre else str(k)))
    elif isinstance(x, list):
        if not x:
            out[pre] = []
        for i, v in enumerate(x):
            out.update(flat(v, f"{pre}[{i}]"))
    else:
        out[pre] = x
    return out


def deferred_message(m):
    return bool(m) and (m.startswith(("apa_selective_bwd: ", "accumulate_grad: ")) or
                        m == "ew_binary: a must be a CUDA tensor (got host storage)")


VOLATILE_RECEIPT = F2 + "probe/VOLATILE_EVIDENCE.json"


def classify(key, f, g, grep, extra_volatile=()):
    ff, gf, rf = flat(f), flat(g), flat(grep)
    diffs, volatile = [], []
    for p in sorted(set(ff) | set(gf)):
        if p.endswith(("lane", "stderr_markers")) or p in ("package_parent",):
            continue
        if ff.get(p) == gf.get(p):
            continue
        if (gf.get(p) != rf.get(p) or (key, p) in extra_volatile) and (p.endswith("sha256") or ".sha256" in p):
            volatile.append(p)
            continue
        diffs.append(p)
    if not diffs:
        return None, volatile
    msgs = [p for p in diffs if p.endswith("message")]
    calls = [p for p in diffs if "cuda_calls_by_function" in p or p.endswith("cuda_calls")]
    rest = [p for p in diffs if p not in msgs and p not in calls]
    alloc_only = all(p.endswith("cuda_calls") or p.rsplit(".", 1)[-1] in ALLOC for p in calls)
    classes, bad = [], []
    for p in msgs:
        fm, gm = ff.get(p), gf.get(p)
        if fm and fm.startswith("apa_int4_profile: ") and gm and not gm.startswith("apa_int4_profile: "):
            classes.append("profiler_restore")
        elif fm and REFUSAL.match(fm) and gm and gm.startswith("accumulate_grad: "):
            classes.append("accumulation_message_E")
        else:
            bad.append(p)
    if calls:
        gmsgs = [v for q, v in gf.items() if q.endswith("message")]
        if alloc_only and any(deferred_message(m) for m in gmsgs):
            classes.append("allocation_only")
        else:
            bad += calls
    for p in rest:
        if "grads_after" in p or p.startswith("grads") or "grad_after" in p:
            classes.append("backward_restore?")
        else:
            bad.append(p)
    if "backward_restore?" in classes:
        ok = g.get("grads_after") == g.get("grads_before") if "grads_before" in g else False
        classes = [c for c in classes if c != "backward_restore?"] + (["backward_restore"] if ok else [])
        if not ok:
            bad += [p for p in rest if "grad" in p]
    if "profiler_restore" in classes:
        vb, va = g.get("valid_rows_before", g.get("workspace_rows_before")), g.get("valid_rows_after",
                                                                               g.get("workspace_rows_after"))
        if vb is not None and vb != va:
            bad.append("valid_rows changed")
    return {"key": key, "diff_paths": diffs, "classes": sorted(set(classes)), "unexplained": bad,
            "F": {p: ff.get(p) for p in diffs}, "G": {p: gf.get(p) for p in diffs}}, volatile


def main():
    out = sys.argv[1]
    res = {"registration": F2 + "GHG2_EXPECTED.json", "rows_compared": 0, "volatile_fields": 0, "differences": [],
           "unexplained": []}
    ev = json.load(open(VOLATILE_RECEIPT))
    extra = {(r["row"], r["path"]) for r in ev["volatile"]}
    res["volatile_evidence"] = VOLATILE_RECEIPT
    for lane in ("hidden", "standin"):
        Fr = {(r["key"], r["mode"]): r for r in json.load(open(f"{F1}probe/F_{lane}.json"))["rows"]}
        Gr = {(r["key"], r["mode"]): r for r in json.load(open(f"{F2}probe/G_{lane}.json"))["rows"]}
        Rr = {(r["key"], r["mode"]): r for r in json.load(open(f"{F2}probe/G_rep_{lane}.json"))["rows"]}
        if lane == "standin":
            R2 = {(r["key"], r["mode"]): r for r in json.load(open(f"{F2}probe/G_rep2_{lane}.json"))["rows"]}
            for k in Gr:
                for p, v in flat(R2.get(k, {})).items():
                    if (p.endswith("sha256") or ".sha256" in p) and v != flat(Gr[k]).get(p):
                        extra = extra | {(f"{lane} {k[0]} {k[1]}", p)}
        if set(Fr) != set(Gr):
            res["unexplained"].append({"lane": lane, "row_set_differs": sorted(map(str, set(Fr) ^ set(Gr)))})
        for k in sorted(Fr):
            res["rows_compared"] += 1
            d, vol = classify(f"{lane} {k[0]} {k[1]}", Fr[k], Gr.get(k, {}), Rr.get(k, {}), extra)
            res["volatile_fields"] += len(vol)
            if d:
                res["differences"].append(d)
    for name, fp, gp, rp in (("special", f"{F1}probe/F_special.json", f"{F2}probe/G_special.json",
                              f"{F2}probe/G_rep_special.json"),
                             ("f1rows", f"{F1}repro/ROWS_F.json", f"{F2}probe/F1ROWS_G.json",
                              f"{F2}probe/F1ROWS_G_rep.json")):
        Fr, Gr, Rr = (json.load(open(p))["rows"] for p in (fp, gp, rp))
        only_g = sorted(set(Gr) - set(Fr))
        if set(Fr) - set(Gr):
            res["unexplained"].append({"set": name, "rows_missing_on_G": sorted(set(Fr) - set(Gr))})
        if only_g:
            res.setdefault("rows_not_in_F_gate_receipts", {})[name] = only_g
        for k in sorted(Fr):
            res["rows_compared"] += 1
            d, vol = classify(f"{name} {k}", Fr[k], Gr.get(k, {}), Rr.get(k, {}))
            res["volatile_fields"] += len(vol)
            if d:
                res["differences"].append(d)
    rf = json.load(open(f"{F1}repro/RESIDUAL_PROFILE_F.json"))["rows"]["h01_profile_validation_residual"]
    rg = json.load(open(f"{F2}probe/F1ROWS_G.json"))["rows"]["h01_profile_validation_residual"]
    res["eng8h_res1_residual_row"] = {
        "note": "not a GHF1-GHF6 gate row (F1 measured it separately, RESIDUAL_PROFILE_F.json); R-HG1 names ENG8H-RES1",
        "F": {k: rf.get(k) for k in ("valid_rows_before", "valid_rows_after")} | {"message": rf["call"]["message"]},
        "G": {k: rg.get(k) for k in ("valid_rows_before", "valid_rows_after")} | {"message": rg["call"]["message"]}}
    lf, lg = json.load(open(f"{F1}GH0_LINT_F.json")), json.load(open(f"{F2}GH0_LINT_G.json"))
    keyf = [(r["kind"], r["status"], r.get("operands"), r.get("guard_operands"), r["statement"]) for r in lf["rows"]]
    keyg = [(r["kind"], r["status"], r.get("operands"), r.get("guard_operands"), r["statement"]) for r in lg["rows"]]
    res["lint_rows"] = {"F": len(keyf), "G": len(keyg), "equal_except_line_numbers": keyf == keyg,
                        "G_verdict": lg["verdict"]}
    res["rows_compared"] += len(keyf)
    if keyf != keyg:
        res["unexplained"].append({"lint": [i for i, (a, b) in enumerate(zip(keyf, keyg)) if a != b][:20]})
    for d in res["differences"]:
        if d["unexplained"] or not d["classes"]:
            res["unexplained"].append(d)
    counts = {}
    for d in res["differences"]:
        for c in d["classes"]:
            counts[c] = counts.get(c, 0) + 1
    res["class_counts"] = counts
    res["verdict"] = "PASS" if not res["unexplained"] else "FAIL"
    json.dump(res, open(out, "w"), indent=1)
    print(res["verdict"], "rows", res["rows_compared"], "differences", len(res["differences"]), counts,
          "unexplained", len(res["unexplained"]), "volatile", res["volatile_fields"], res["lint_rows"])
    for d in res["unexplained"][:30]:
        print("  ", json.dumps(d)[:400])


if __name__ == "__main__":
    main()
