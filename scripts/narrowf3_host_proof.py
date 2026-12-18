"""NARROW-F3 L79 host proof: each staged line's preparation per arm module, GPU hidden (copy of narrowf2_host_proof)."""
# Prior art: none known to me (L79 is this house's rule).
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = {"G": os.path.join(ROOT, "tensor_cuda/build-narrowf2/G/src_root/tensor_cuda"),
       "n2": "/tmp/narrowi1_mut/n2/src_root/tensor_cuda",
       "B": os.path.join(ROOT, "tensor_cuda/build-narrowi1/B/src_root/tensor_cuda"),
       "E": os.path.join(ROOT, "tensor_cuda/build-narrowi1/E/src_root/tensor_cuda"),
       "U": os.path.join(ROOT, "tensor_cuda/build-narrowf3/U/src_root/tensor_cuda")}
SCALED = 1 << 16
LINES = {"n2": ["G", "n2"], "cost_ab": ["B", "E", "G", "U"], "u_row0": ["G", "U"], "u_d12": ["G", "U"]}
GPU_ONLY = ("CUDA error", "no CUDA-capable device", "requires one CUDA device", "cudaGetDevice",
            "cudaMalloc", "CUDA driver")


def child(line, arm):
    sys.path.insert(0, PKG[arm])
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import numpy as np
    import tensor_cuda as tc
    import narrowi1_rows as rows
    import narrowf3_gpu_cases as cases
    import narrowf3_gpu_line as gl
    case = gl.case_of().get(line, line)
    row = {"line": line, "case": case, "arm": arm, "scaled_extent": SCALED, "package": PKG[arm],
           "module": os.path.realpath(tc._C.__file__)}
    try:
        specs = cases.prepare(case, arm, tc, np, rows, dev="cpu", n31=SCALED)
        row["prepare"] = "completed on host"
    except Exception as e:  # noqa: BLE001
        row["prepare"] = "stopped"
        row["prepare_stop"] = f"{type(e).__name__}: {e}"
        row["stopped_at_gpu_only_call"] = any(s in str(e) for s in GPU_ONLY)
        row["ok"] = row["stopped_at_gpu_only_call"]
        return row
    sites = []
    for s in specs:
        facts = s["facts"].get("contract", {})
        bools = {k: v for k, v in facts.items() if isinstance(v, bool)}
        r = {"tag": s["tag"], "contract": {k: (v if isinstance(v, (bool, int, str)) else str(v))
                                           for k, v in facts.items()},
             "contract_holds": all(bools.values())}
        sys.stderr.flush()
        try:
            s["fn"]()
            r["call"] = "returned"
        except Exception as e:  # noqa: BLE001
            r["call"] = f"{type(e).__name__}: {e}"
        r["stopped_at_gpu_only_call"] = r["call"] != "returned" and any(x in r["call"] for x in GPU_ONLY)
        r["narrowi1_refusal"] = ("the range this entry computes in int; refused" in r["call"] or
                                 "(got a rank-0 tensor); refused" in r["call"] or "dtype mismatch" in r["call"])
        if case == "d12" and s["tag"].endswith("_big"):
            r["expected"] = "the binding's NARROW-I1 refusal (the unscaled scalar), before any engine call"
            r["ok"] = r["contract_holds"] and r["call"] == "RuntimeError: " + s["expect_msg"]
        else:
            r["ok"] = r["contract_holds"] and r["stopped_at_gpu_only_call"] and not r["narrowi1_refusal"]
        sites.append(r)
    row["call_sites"] = sites
    row["ok"] = bool(sites) and all(x["ok"] for x in sites)
    if not sites:
        row["no_call_sites"] = "prepare returned no call for this line (R-L1: a line without a case)"
    return row


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "99":
        raise SystemExit("REFUSED: CUDA_VISIBLE_DEVICES must be 99")
    if sys.argv[1] == "--child":
        print("NARROWF3_HOST_ROW " + json.dumps(child(sys.argv[2], sys.argv[3])), flush=True)
        return
    import subprocess
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import narrowf3_case_check as cc
    import narrowf3_gpu_line as gl
    check = gl.case_check(list(LINES))
    out = []
    for line, arms in LINES.items():
        for arm in arms:
            p = subprocess.run([sys.executable, "-B", "-P", os.path.abspath(__file__), "--child", line, arm],
                               capture_output=True, text=True, timeout=600)
            row = next((json.loads(x[len("NARROWF3_HOST_ROW "):]) for x in p.stdout.splitlines()
                        if x.startswith("NARROWF3_HOST_ROW ")), None)
            row = row or {"line": line, "arm": arm, "ok": False, "child_failed": p.returncode,
                          "stderr_tail": p.stderr[-1500:]}
            row["child_exit"] = p.returncode
            row["stderr_markers"] = sorted({x.strip() for x in p.stderr.splitlines()
                                            if x.startswith(("NARROWI1 ", "NARROWF1 ", "NARROWF2 ", "NARROWF3 "))})
            out.append(row)
    res = {"rows": out, "case_check": check, "all_ok": check["ok"] and all(r["ok"] for r in out)}
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    for r in out:
        print(r["line"], r["arm"], r["ok"], r.get("prepare"), r.get("module"), r["stderr_markers"],
              [(x["tag"], x["call"][:90], x["contract_holds"]) for x in r.get("call_sites", [])])
    print("all_ok", res["all_ok"])


if __name__ == "__main__":
    main()
