"""ENG8H-F1 censuses: PRECEDENCE_CENSUS.json (R-HF2) and MULTI_CALL_CENSUS.json (R-HF3) from the hand-read notes below
and the stand-in receipts of Build F (every-operand-CUDA rows give each entry's calls; mixed rows give the refusal
evidence).

Usage (worktree root): python3 -B -P scripts/eng8hf1_census.py <F standin probe json> <F rows json> <out dir>

Prior art: call-site censuses (ENG3/ENG5/ENG8 S0, this repo); no other prior art known to me.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eng8h_catalogue as cat  # noqa: E402
import eng8hf1_gates as gf  # noqa: E402

PRECEDENCE = [
    dict(check="axpy_ hoist {param, other} (ENG8-H R-H5, kernels.cu axpy_)", ruling="R-HF2 (H02)",
         B_first_zero_cuda_raise="axpy_'s own shape checks, then ew_scalar's DISPATCH_FLOAT on other.dtype: "
                                 "'op supports float32/float16/bfloat16 only' (B's first CUDA call is ew_scalar's launch)",
         E_order="hoist before ew_scalar: refusal replaced the dtype error",
         F_order="hoist inside DISPATCH_FLOAT(other.dtype) when other is non-empty, directly before ew_scalar's "
                 "allocation and launch (empty other: no call receives a non-empty operand)",
         input_rows=["h02_axpy_int64_host", "p_axpy_other_int64_cuda_param_host", "p_axpy_shape_host"]),
    dict(check="accumulate_grad hoist {grad, g} (ENG8-H R-H5, autograd.cpp Variable::accumulate_grad)",
         ruling="R-HF2 (H03), R-HF3",
         B_first_zero_cuda_raise="host g: reduce_to's host clone (no CUDA), then ew_binary's dtype-mismatch, rank "
                                 "(H03: 'ew_binary: rank 9 exceeds TC_MAX_DIMS=8 ...'), broadcast and readable-"
                                 "operand checks; CUDA g: none for equal shapes (the clone's copy is the first call), "
                                 "reduce_impl's rank check and dtype dispatch for differing shapes",
         E_order="hoist before reduce_to whenever grad is defined and non-empty",
         F_order="host g: no hoist; ew_binary's own guard after its validation. CUDA g: hoist before reduce_to only "
                 "where reduce_to's first call is the next CUDA call with no validation between (equal shapes, or "
                 "rank <= 8 and a float dtype)",
         input_rows=["h03_accum_rank9_second"],
         note="the CUDA-g case (a CUDA seed into a host leaf's host gradient) has no Python producing path: "
              "Tensor.backward takes no seed in Python and _core_to is the only device move (not differentiable); "
              "C++ Tensor::backward(seed) reaches it"),
    dict(check="embedding_fwd record path (ENG8-H guard adjacent to the launch; the index record initialised first)",
         ruling="R-HF2, R-HF3 (H04)",
         B_first_zero_cuda_raise="rank-0 weight, idx dtype, V == 0, the host index range check (a host read of host "
                                 "storage, keeps its place), then (CUDA idx) the record init, then the weight dtype "
                                 "dispatch",
         E_order="guard at the launch, after the record init (cudaMemsetAsync before a weight refusal)",
         F_order="CUDA idx: the launch's check before the record init, inside DISPATCH_FLOAT(weight.dtype) for "
                 "row > 0 (the dispatch keeps B's dtype message); host idx: no record, the launch's guard is first",
         input_rows=["h04_emb_weight_cuda_idx_host_bad", "p_emb_weight_int64_host_idx_cuda",
                     "p_emb_weight_int64_cuda_idx_host", "p_emb_idx_int32_host"]),
    dict(check="int4 workspace append hoist {q, k, v, workspace.codes, workspace.scales} (ENG8-H R-H5)",
         ruling="R-HF2 census", B_first_zero_cuda_raise="impl's rank/dtype/device/geometry checks and the workspace "
         "geometry/dtype/device check precede the hoist; after it B's first call is the append pack launch (or, with "
         "nothing to append, the main launch after TC_APA_SELECTIVE_PATH validation)",
         E_order="hoist after the workspace checks", F_order="unchanged",
         input_rows=[], note="unreachable for a refusal: the device checks before it require q, k, v and the "
         "workspace on one device and the workspace is CUDA (apa_int4_workspace requires CUDA K), so the hoist "
         "never refuses; it cannot pre-empt a later validation"),
    dict(check="masked_fill hoist {where: c} (ENG8H-F1 R-HF3, ops.cpp)", ruling="R-HF3",
         B_first_zero_cuda_raise="the broadcast and rank checks before the fill, then full's DISPATCH_FLOAT on a's "
                                 "dtype (CUDA a); where_nd's validations come after B's first call (full's launch)",
         E_order="where's guard, after full's launch", F_order="after the broadcast/rank checks; only when a is CUDA, "
         "non-empty and float (full's launch is then the next CUDA call)",
         input_rows=["p_maskfill_a_int64_cuda_mask_host", "p_maskfill_bcast_mask_host"]),
    dict(check="cross_entropy hoist {ew_binary: a = onehot} (ENG8H-F1 R-HF3, ops.cpp)", ruling="R-HF3",
         B_first_zero_cuda_raise="log_softmax's first reduce_max on logits: rank check, axis check (rank 0), "
                                 "launch-grid check (last extent > 1 and more than INT_MAX rows), dtype dispatch",
         E_order="ew_binary's guard in mul(onehot, ls), after six launches",
         F_order="before log_softmax, only when logits is CUDA, rank 1..8, float and reduce_max will launch",
         input_rows=["p_xent_rank0_logits_cuda_onehot_host", "p_xent_int64_logits_cuda_onehot_host",
                     "p_xent_rank9_logits_cuda_onehot_host"]),
    dict(check="apa_selective_bwd hoist {q, k, kq, v, dO, lse, thr} (ENG8H-F1 R-HF3)", ruling="R-HF3",
         B_first_zero_cuda_raise="check_attention_int_extents and the q/k/kq/v/dO shape checks before the dk/dv "
                                 "zero fills", E_order="launch guard after the two zero fills",
         F_order="after the shape checks, only when q is CUDA and dk or dv is non-empty (the fill is then the next "
                 "CUDA call)", input_rows=["p_apabwd_vshape_k_host"]),
    dict(check="split-K union (stats + split + merge checks before the stats launch; ENG8H-F1 R-HF3)", ruling="R-HF3",
         B_first_zero_cuda_raise="the entry's shape/sinks/rows/head_dim checks and TC_APA_SELECTIVE_PATH=2's L==1 "
                                 "check, the dispatch's part-count check, DISPATCH_FLOAT",
         E_order="per-launch guards", F_order="inside the launch lambda, before the stats launch",
         input_rows=["p_splitk_L2_sinks_host"]),
    dict(check="large-GEMV checks before cudaFuncSetAttribute (int4_gemv, intn_gemv, mxfp4; ENG8H-F1 R-HF3)",
         ruling="R-HF3", B_first_zero_cuda_raise="the entry's validations and DISPATCH_FLOAT(x.dtype), the launch-grid "
         "check", E_order="guard at the launch, after the attribute call", F_order="inside the dispatch, after the "
         "shared-memory size test, before the attribute call", input_rows=["p_gemv_x_int64"]),
]
R_HF1_OVERRIDE = dict(
    check="_apa_int4_profile_stages check {q, k, v, workspace.codes, workspace.scales} before the rewind (R-HF1)",
    ruling="R-HF1 (H01, BLOCKING): 'before its first rewind and before any CUDA call'",
    B_first_zero_cuda_raise="impl's 'apa_selective_int4 device mismatch' (and other impl validations), reached only "
                            "after the profiler's rewind of valid_rows",
    F_order="before the rewind, only when a rewind happens (workspace and profile_append_rows > 0)",
    input_row="p_profile_q_host_ws",
    note="R-HF1 places this check ahead of B's validation by ruling; it is listed here, not as a GHF2 row. With a "
         "workspace, every host-operand profile call is refused here; B and E raised 'apa_selective_int4 device "
         "mismatch' after the rewind (the H01 path).")
ADJACENT = ("every other ENG8-H guard is the statement directly before its CUDA statement (GH0_LINT_F.json rows): no "
            "B validation sits between a guard and its call; a guard inside DISPATCH_FLOAT follows the dispatch's "
            "dtype check")

NOTES = {
    "C.embedding": ("host idx: idx range read on the host, out allocation, launch; CUDA idx: record init (cudaGetDevice, "
                    "cudaMalloc on a cold thread, cudaMemsetAsync when dirty), launch, readback copy",
                    "before the record init (R-HF2/R-HF3)"),
    "T.masked_fill": ("full (fill launch on a fresh tensor), where launch", "before full (R-HF3)"),
    "C.cross_entropy": ("log_softmax (reduce_max, sub, exp, sum, log, sub), mul, sum, mean, mul_scalar",
                        "before log_softmax for onehot (R-HF3); logits is received by the first launch"),
    "C.apa_selective_bwd": ("dk, dv zero fills (cudaMemset), one launch", "before the zero fills (R-HF3)"),
    "C.apa_selective_bwd_variant": ("dk, dv zero fills, one launch", "none needed: BP-KERNEL-1's same-device check "
                                    "precedes the fills"),
    "C.axpy_": ("ew_scalar launch, ew_binary launch, in-place copy", "before ew_scalar's launch, inside its dtype "
                "dispatch (R-HF2); the copy keeps its own guard"),
    "C.int4_linear": ("int4_dequant launch, matmul cuBLAS", "none needed: matmul's same-device check precedes cuBLAS"),
    "C.intn_linear": ("intn_dequant launch, matmul cuBLAS", "as int4_linear"),
    "C._apa_int4_profile_stages": ("per repeat: rewind, append pack launch, attention launches (timers)",
                                   "before the first rewind when a rewind happens (R-HF1)"),
}
VARIANTS = [
    dict(entry="C.apa_selective_attention / C.apa_selective_attention_sink, split-K path",
         path_selection="TC_APA_SELECTIVE_PATH=2 with L == 1, or the split-K heuristic (decode rows, long S)",
         call_order="stats launch {q, kq, thr_ws}, split launch {q, k, kq, v, thr_ws, parts}, merge launch {sinks, "
                    "parts, out}", union_check="before the stats launch (R-HF3)",
         evidence_rows=["h06_splitk_sinks_host", "h06_splitk_v_host", "h06_splitk_plain_k_host"]),
    dict(entry="C.apa_selective_attention_int4 / _workspace, split-K path",
         path_selection="TC_APA_SELECTIVE_PATH or the decode heuristic", call_order="pack (or append) launch, stats "
         "partials/reduce or monolithic stats, split, merge", union_check="none needed: impl's device checks put q, k, "
         "v, codes and scales on one device before the first call", evidence_rows=[]),
    dict(entry="C.int4_linear_fused GEMV path (M == 1)", path_selection="M == 1, group % 8 == 0, K % 8 == 0, "
         "K * sizeof(T) <= 96 KiB", call_order="cudaFuncSetAttribute when K * sizeof(T) > 48 KiB, GEMV launch",
         union_check="before the attribute call (R-HF3)", evidence_rows=["h05_int4_gemv_large_x_host"]),
    dict(entry="C.intn_linear_fused GEMV path", path_selection="as int4_linear_fused",
         call_order="cudaFuncSetAttribute above 48 KiB, GEMV launch", union_check="before the attribute call (R-HF3)",
         evidence_rows=["h05_intn_gemv_large_x_host"]),
    dict(entry="C.mxfp4_linear / C.mxfp4_linear_expert GEMV path", path_selection="M == 1 and K * sizeof(T) <= 96 KiB",
         call_order="cudaFuncSetAttribute above 48 KiB, GEMV launch", union_check="before the attribute call (R-HF3)",
         evidence_rows=["h05_mxfp4_gemv_large_x_host", "h05_mxfp4_gemv_large_blocks_host"]),
    dict(entry="C.embedding, CUDA idx (record path)", path_selection="idx on CUDA",
         call_order="cudaGetDevice, record cudaMalloc (cold thread), record cudaMemsetAsync (dirty), launch, readback",
         union_check="before the record init (R-HF2/R-HF3)", evidence_rows=["h04_emb_weight_host_idx_cuda"]),
    dict(entry="embedding backward (T.backward through ops::embedding)", path_selection="nidx > 0 and (CUDA idx or "
         "rows > 0)", call_order="gWf zero fill, record init (CUDA idx), launch, astype",
         union_check="no change: a host idx or host grad with the other on CUDA has no producing path (the forward "
                     "refuses the mixed pair first; a zero-width host weight leaves grad empty)", evidence_rows=[]),
    dict(entry="T.backward (Tensor::backward_impl)", path_selection="the host-side DFS over the graph (order)",
         call_order="seed accumulation, then each node's VJP (any primitives) and accumulations into parents/leaves",
         union_check="R-HF4: a refusal raised anywhere in the pass restores every leaf's .grad from the snapshot taken "
                     "by the host-side pass before the seed accumulation (see the report: the literal pre-check "
                     "cannot hold with R-HF2 and R-HF11)",
         evidence_rows=["h07_empty_leaf", "h07_attach_vjp", "h07_host_leaf_served", "h07_attach_vjp_served"]),
    dict(entry="Variable::accumulate_grad", path_selection="grad defined and non-empty; g on CUDA; equal shapes "
         "(clone) or differing (reduce)", call_order="reduce_to (clone copy or reduce launch), ew_binary launch",
         union_check="before reduce_to for CUDA g (R-HF3); host g: the per-call guards after B's validation (R-HF2)",
         evidence_rows=["h03_accum_rank9_second"]),
    dict(entry="C._apa_int4_profile_stages with a workspace", path_selection="workspace and profile_append_rows > 0",
         call_order="rewind (host state), then per warmup/repeat impl calls (timers, append, attention)",
         union_check="before the first rewind (R-HF1)", evidence_rows=["h01_profile"]),
]


def main():
    fprobe, frows, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
    rows = json.load(open(fprobe))["rows"]
    R = json.load(open(frows))["rows"]
    prec = {"order": "orders/ENG8H_F1_REV1_FIXES.md R-HF2", "rows": [], "r_hf1_override": R_HF1_OVERRIDE,
            "adjacent_guards": ADJACENT, "checks": PRECEDENCE}
    for c in PRECEDENCE:
        for n in c["input_rows"]:
            prec["rows"].append({"check": c["check"], "input_row": n, "note": R[n]["note"]})
    json.dump(prec, open(os.path.join(outdir, "PRECEDENCE_CENSUS.json"), "w"), indent=1)

    by = {}
    for r in rows:
        by.setdefault(r["key"], {})[r["mode"]] = r
    multi = []
    for k, modes in by.items():
        c = modes.get("cuda")
        if c is None:
            continue
        w = gf.work_f(c)
        calls = {x: v for x, v in w.items() if x != "__cudaPushCallConfiguration"}
        if sum(calls.values()) <= 1:
            continue
        mixed = {m: {"outcome": r["outcome"], "message": (r.get("message") or "")[:160], "work_before": gf.work_f(r),
                     "storage_refusal": gf.refused(r)}
                 for m, r in modes.items() if m.startswith("mixed:")}
        note = NOTES.get(k, ("per-function counts of the every-operand-CUDA row (order not recorded by the counter)",
                             "none needed: every single-host mixed row is refused with 0 work calls or raises B's own "
                             "validation (evidence below)"))
        multi.append({"entry": k, "class": cat.ROWS[k]["cls"], "calls_all_cuda_F": calls, "call_order": note[0],
                      "union_check": note[1], "mixed_rows_F": mixed,
                      "every_mixed_refusal_zero_work": all(not v["work_before"] for v in mixed.values()
                                                           if v["storage_refusal"])})
    out = {"order": "orders/ENG8H_F1_REV1_FIXES.md R-HF3", "observed_from": fprobe,
           "work_kinds": sorted(gf.WORK_F) + ["cublas*"], "observed_entries": multi, "path_variants": VARIANTS}
    for v in VARIANTS:
        v["evidence_F"] = {n: {"outcome": R[n].get("call", {}).get("outcome"),
                               "message": R[n].get("call", {}).get("message"),
                               "work_before": gf.work_f(R[n].get("call"))} for n in v["evidence_rows"] if n in R}
    json.dump(out, open(os.path.join(outdir, "MULTI_CALL_CENSUS.json"), "w"), indent=1)
    print("precedence rows", len(prec["rows"]), "multi-call observed", len(multi), "variants", len(VARIANTS),
          "observed with a nonzero-work refusal", [m["entry"] for m in multi if not m["every_mixed_refusal_zero_work"]])


if __name__ == "__main__":
    main()
