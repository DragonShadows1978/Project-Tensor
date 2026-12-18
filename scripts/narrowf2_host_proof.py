"""NARROW-F2 L79 host proof (copy of scripts/narrowf1_host_proof.py, literals changed: Build G, the row0 line): each
staged line's operand preparation (scripts/narrowf2_gpu_cases.py prepare, the code the step runs) on Build G
with the GPU hidden, at the line's geometry scaled to 2^16 for the 2^31 extent (the smallest power of two that keeps
the registered code path: tile for int4/intn/mxfp4 at M = 1 needs K * 2 > 96 KiB), up to the first GPU-only call.

  python3 -B -P scripts/narrowf2_host_proof.py <out.json>

Per line and arm: the preparation's outcome, each call site's contract facts (all must hold), and the call's outcome
on host operands, which must stop at a GPU-only call (a CUDA error, or the entry's existing device refusal), never at
a NARROW-I1 or NARROW-F1 refusal (the scaled values are in range). The cost lines' cases use their host geometry
(blend [1, 2, 1, 256], GEMM M = 4, K = 256, N = 32), which keeps the same code paths (bounded and legacy blend; tile
GEMM, M != 1). row0 runs at its own (small) geometry.
Prior art: none known to me (L79 is this house's rule).
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E_PKG = os.path.join(ROOT, "tensor_cuda/build-narrowf2/G/src_root/tensor_cuda")
SCALED = 1 << 16
LINES = {"d1": ["B", "G"], "d6c": ["B", "G"], "d8c": ["B", "G"], "d10c": ["B", "G"], "d8a": ["B", "G"],
         "d6b": ["B", "G"], "d7": ["B", "G"], "d12": ["B", "G"], "r6b_device": ["G"], "n2": ["G", "n2"],
         "cost_blend": ["E", "G", "B"], "cost_gemm": ["E", "G", "B"], "row0": ["G", "F", "g1"]}
GPU_ONLY = ("CUDA error", "no CUDA-capable device", "requires one CUDA device", "cudaGetDevice",
            "cudaMalloc", "CUDA driver")


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "99":
        raise SystemExit("REFUSED: CUDA_VISIBLE_DEVICES must be 99")
    sys.path.insert(0, E_PKG)
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import numpy as np
    import tensor_cuda as tc
    import narrowi1_rows as rows
    import narrowf2_gpu_cases as cases
    out = []
    for line, arms in LINES.items():
        for arm in arms:
            row = {"line": line, "arm": arm, "scaled_extent": SCALED, "package": E_PKG}
            try:
                specs = cases.prepare(line, arm, tc, np, rows, dev="cpu", n31=SCALED)
                row["prepare"] = "completed on host"
            except Exception as e:  # noqa: BLE001
                row["prepare"] = "stopped"
                row["prepare_stop"] = f"{type(e).__name__}: {e}"
                row["stopped_at_gpu_only_call"] = any(s in str(e) for s in GPU_ONLY)
                row["ok"] = row["stopped_at_gpu_only_call"]
                out.append(row)
                continue
            sites = []
            for s in specs:
                facts = s["facts"].get("contract", {})
                bools = {k: v for k, v in facts.items() if isinstance(v, bool)}
                r = {"tag": s["tag"], "contract": {k: (v if isinstance(v, (bool, int, str)) else str(v))
                                                   for k, v in facts.items()},
                     "contract_holds": all(bools.values())}
                try:
                    s["fn"]()
                    r["call"] = "returned"
                except Exception as e:  # noqa: BLE001
                    r["call"] = f"{type(e).__name__}: {e}"
                r["stopped_at_gpu_only_call"] = r["call"] != "returned" and any(x in r["call"] for x in GPU_ONLY)
                r["narrowi1_refusal"] = ("the range this entry computes in int; refused" in r["call"] or
                                         "(got a rank-0 tensor); refused" in r["call"] or "dtype mismatch" in r["call"])
                if line == "d12" and s["tag"].endswith("_big"):
                    r["expected"] = "the binding's NARROW-I1 refusal (the unscaled scalar), before any engine call"
                    r["ok"] = r["contract_holds"] and r["call"] == "RuntimeError: " + s["expect_msg"]
                else:
                    r["ok"] = r["contract_holds"] and r["stopped_at_gpu_only_call"] and not r["narrowi1_refusal"]
                sites.append(r)
            row["call_sites"] = sites
            row["ok"] = all(x["ok"] for x in sites)
            out.append(row)
    res = {"rows": out, "all_ok": all(r["ok"] for r in out), "module": os.path.realpath(tc._C.__file__)}
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    for r in out:
        print(r["line"], r["arm"], r["ok"], r.get("prepare"), r.get("prepare_stop", "")[:100],
              [(x["tag"], x["call"][:70], x["contract_holds"]) for x in r.get("call_sites", [])][:3])
    print("all_ok", res["all_ok"])


if __name__ == "__main__":
    main()
