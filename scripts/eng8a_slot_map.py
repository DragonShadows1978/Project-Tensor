"""ENG8-A: map every raises_slot_kept and ignored site of the base slot census (SLOT_CENSUS_B.json, 85 + 12) to how
Build E handles it: a raise helper that now consumes after building its report (by the helper named in the call's
text), an inline consume at the site in E's census (raises_consumes / raises_then_consumes_in_window /
consumes_no_raise), or unchanged (listed). Sites are matched in order per (file, call).

Usage: python3 -B -P scripts/eng8a_slot_map.py      -> artifacts/eng8a/SLOT_MAP.json
Prior art: no prior art known to me beyond the S0 census rule it reuses.
"""
import collections
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HELPERS = {"check_cuda_status": "kernels.cu check_cuda_status", "check_cuda": "gemm_apa.cu check_cuda",
           "pv_check": "matmul.cu pv_check", "check_backward_cuda": "ops.cpp check_backward_cuda",
           "validate_cuda_memset": "paint_raster.cu validate_cuda_memset", "event_check": "kernels.cu bk2 event_check",
           "check": "kernels.cu bk3 check lambda"}


def main():
    b = json.load(open(os.path.join(ROOT, "artifacts/eng8a/SLOT_CENSUS_B.json")))
    e = json.load(open(os.path.join(ROOT, "artifacts/eng8a/SLOT_CENSUS_E.json")))
    seq = collections.defaultdict(list)
    for r in e["rows"]:
        seq[(r["site"].rsplit(":", 1)[0], r["call"])].append(r)
    used = collections.Counter()
    rows = []
    for r in b["rows"]:
        key = (r["site"].rsplit(":", 1)[0], r["call"])
        er = seq[key][used[key]] if used[key] < len(seq[key]) else None
        used[key] += 1
        if r["class"] not in ("raises_slot_kept", "ignored"):
            continue
        helper = None
        for h in sorted(HELPERS, key=len, reverse=True):
            if re.search(r"\b" + h + r"\s*\(", r["text"] + " " + (er["text"] if er else "")):
                helper = h
                break
        if helper is None and r["site"].startswith("tensor_cuda/src/matmul.cu:79"):
            helper = "zeros_checked"
        if helper is None and r["site"].startswith("tensor_cuda/src/paint_raster.cu"):
            helper = "validate_cuda_memset"
        e_class = er["class"] if er else None
        if e_class in ("raises_consumes", "raises_then_consumes_in_window", "consumes_no_raise"):
            how = "inline consume at the site (E census class %s)" % e_class
        elif helper:
            how = "helper %s consumes after building its report" % HELPERS.get(helper, helper)
        elif e_class == "assigned":
            how = "E checks the status at the site (census: assigned)"
        else:
            how = "UNCHANGED"
        rows.append({"base_site": r["site"], "call": r["call"], "base_class": r["class"],
                     "E_site": er["site"] if er else None, "E_class": e_class, "E_text": er["text"] if er else None,
                     "resolution": how})
    counts = collections.Counter(("UNCHANGED" if x["resolution"] == "UNCHANGED" else "handled") for x in rows)
    res = {"base_counts": b["counts"], "E_counts": e["counts"], "rows": rows, "summary": dict(counts),
           "unchanged": [x for x in rows if x["resolution"] == "UNCHANGED"]}
    json.dump(res, open(os.path.join(ROOT, "artifacts/eng8a/SLOT_MAP.json"), "w"), indent=1)
    print(res["base_counts"], res["E_counts"], res["summary"])
    for x in res["unchanged"]:
        print("UNCHANGED", x["base_site"], x["call"], x["E_text"])


if __name__ == "__main__":
    main()
