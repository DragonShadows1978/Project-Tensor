"""ENG8H-F2 censuses (GHG3): PRECEDENCE_CENSUS.json (R-HG3: every hoisted check with the allocation-constructor
validations Build B makes before its first CUDA call, and the input rows compared with Build B byte for byte) and
MULTI_CALL_CENSUS.json (R-HG6: every multi-call path with its calls in order, observed under the sequence-logging
stand-in as call sequences).

Usage (worktree root): python3 -B -P scripts/eng8hf2_census.py <out dir>
Inputs: artifacts/eng8h_f2/census/SEQ_{F,G}.json (scripts/eng8hf2_seqprobe.py), artifacts/eng8h_f2/ROWS_G.json and
repro/ROWS_{B,E,F}.json (scripts/eng8hf2_rows.py), artifacts/eng8h_f1/repro/ROWS_B.json and
artifacts/eng8h_f2/probe/F1ROWS_G.json (F1's precedence rows on B and G).

Prior art: call-site censuses (ENG3/ENG5/ENG8 S0/ENG8H-F1, this repo); no other prior art known to me.
"""
import json
import os
import sys

F1, F2 = "artifacts/eng8h_f1/", "artifacts/eng8h_f2/"
WORK = {"cudaMemcpy", "cudaMemcpyAsync", "cudaMemcpy2DAsync", "cudaMemset", "cudaMemsetAsync", "cudaFuncSetAttribute"}


def is_work(x):
    return x.startswith("launch ") or x in WORK or (x.startswith("cublas") and "Status" not in x and
                                                     x not in ("cublasGetVersion_v2",))


def work_seq(s):
    return [x for x in s if is_work(x)]


DEFERRED = "runs at the entry's first require_cuda_storage call, so after every validation, including allocation-" \
           "constructor validation, that Build B makes before its first CUDA call (DeferredStorageCheck, R-HG3/R-HG4)"
CHECKS = [
    dict(check="axpy_ {param, other}", site="kernels.cu axpy_ (ENG8-H R-H5; F1 R-HF2)", g_mechanism="hoist, unchanged",
         condition="other.numel() > 0, inside DISPATCH_FLOAT(other.dtype)",
         b_zero_cuda_validations="axpy_'s shape refusals; ew_scalar's dtype dispatch",
         allocation_constructors="ew_scalar's output NDArray(other.shape, other.dtype), after the check: other is "
                                 "non-empty, so its own allocation already passed the same byte bound; the constructor "
                                 "cannot raise",
         input_rows=["h02_axpy_int64_host", "p_axpy_other_int64_cuda_param_host", "p_axpy_shape_host"]),
    dict(check="accumulate_grad {grad, g}", site="autograd.cpp Variable::accumulate_grad",
         g_mechanism="deferred check (R-HG4): " + DEFERRED, condition="grad.defined() && grad.numel() > 0 (Build E's)",
         b_zero_cuda_validations="reduce_to: clone's output constructor, or reduce_impl's rank, axis, reduced-count, "
                                 "output constructor, launch-grid and dtype checks; reshape's count check; ew_binary's "
                                 "dtype, rank (H03), broadcast, readable-operand and output constructor checks",
         allocation_constructors="clone's NDArray(g.shape), reduce_impl's NDArray(keep_shape), ew_binary's "
                                 "NDArray(out_shape): each runs before the first guarded call it precedes",
         input_rows=["h03_accum_rank9_second"],
         e_message_rows=["r2_06_accum_empty_cuda_contribution", "r2_07_accum_host_broadcast"]),
    dict(check="embedding_fwd {weight, idx, out} / {idx}", site="kernels.cu embedding_forward (F1 R-HF2/R-HF3)",
         g_mechanism="hoist, unchanged", condition="dev_idx; row == 0 -> {idx}; row != 0 -> inside "
                                                   "DISPATCH_FLOAT(weight.dtype)",
         b_zero_cuda_validations="rank-0 weight, idx dtype, V == 0, host index range read",
         allocation_constructors="NDArray out(os): before the check",
         input_rows=["h04_emb_weight_cuda_idx_host_bad", "p_emb_weight_int64_host_idx_cuda",
                     "p_emb_weight_int64_cuda_idx_host", "p_emb_idx_int32_host"]),
    dict(check="int4 workspace append {q, k, v, workspace.codes, workspace.scales}",
         site="kernels.cu apa_selective_attention_int4_impl (ENG8-H R-H5)", g_mechanism="hoist, unchanged",
         condition="workspace", b_zero_cuda_validations="impl's rank, dtype, device, geometry and workspace checks",
         allocation_constructors="NDArray out (before); none between the check and the append launch",
         input_rows=[], note="cannot refuse: the device checks before it put q, k, v and the CUDA workspace on one "
                             "device"),
    dict(check="masked_fill {where: c}", site="ops.cpp masked_fill (F1 R-HF3)", g_mechanism="hoist, unchanged",
         condition="a CUDA, non-empty and float",
         b_zero_cuda_validations="broadcast and rank checks; full's dtype dispatch",
         allocation_constructors="full's NDArray(a.shape, a.dtype), after the check: a is non-empty, so the "
                                 "constructor cannot raise; where_nd's output constructor follows full's launch (B's "
                                 "first CUDA call)",
         input_rows=["p_maskfill_a_int64_cuda_mask_host", "p_maskfill_bcast_mask_host"]),
    dict(check="cross_entropy {ew_binary: a = onehot}", site="ops.cpp cross_entropy",
         g_mechanism="deferred check (R-HG2/R-HG3): " + DEFERRED,
         condition="logits CUDA, rank >= 1 and every extent but the last non-zero (zero rows: no call on the path "
                   "fires it)",
         b_zero_cuda_validations="reduce_max on logits: rank, axis, reduced-count, output constructor [rows.., 1] "
                                 "(R2-05), launch-grid, dtype",
         allocation_constructors="reduce_max's NDArray(keep_shape): before its guard, so before the check",
         input_rows=["p_xent_rank0_logits_cuda_onehot_host", "p_xent_int64_logits_cuda_onehot_host",
                     "p_xent_rank9_logits_cuda_onehot_host"], f2_rows=["r2_05_xent_reduce_overflow"]),
    dict(check="apa_selective_bwd {q, k, kq, v, dO, lse, thr}", site="kernels.cu apa_selective_bwd",
         g_mechanism="deferred check (R-HG2/R-HG3): " + DEFERRED,
         condition="B * H * L > 0 (zero rows: the path makes only the dk/dv fills into fresh outputs, no operand "
                   "check, R2-03)",
         b_zero_cuda_validations="check_attention_int_extents, the q/k/kq/v/dO shape checks",
         allocation_constructors="dq's NDArray (before), dk's and dv's NDArray::zeros constructors (R2-04): each "
                                 "before its fill's guard, so before the check",
         input_rows=["p_apabwd_vshape_k_host"], f2_rows=["r2_04_bwd_dk_overflow", "r2_04b_bwd_dk_overflow_host_lse"]),
    dict(check="split-K {stats, split, merge operands}", site="kernels.cu apa_selective_splitk_dispatch (F1 R-HF3)",
         g_mechanism="hoist, unchanged", condition="inside the launch lambda (rows > 0)",
         b_zero_cuda_validations="the entry's shape, sinks, rows and head-dim checks, the L == 1 override check, the "
                                 "part-count check, DISPATCH_FLOAT",
         allocation_constructors="out, thr_ws, part_m, part_l, part_acc: all before the check",
         input_rows=["p_splitk_L2_sinks_host"]),
    dict(check="large GEMV {x, packed/blocks, scales, zeros, out}", site="kernels.cu int4_linear_fused, "
         "intn_linear_fused, mxfp4_linear_launch (F1 R-HF3)", g_mechanism="hoist, unchanged",
         condition="inside the dtype dispatch and the shared-memory test, before cudaFuncSetAttribute",
         b_zero_cuda_validations="the entry's weight, x and range validations, the launch-grid check, DISPATCH_FLOAT",
         allocation_constructors="NDArray out: before the check", input_rows=["p_gemv_x_int64"]),
]

PATHS = [
    ("v_splitk_forced_sink_cuda", "C.apa_selective_attention_sink, split-K",
     "TC_APA_SELECTIVE_PATH=2 with L == 1 (or the decode heuristic); rows == 0 returns before any call",
     "stats, split and merge checks before the stats launch (F1 R-HF3)"),
    ("v_splitk_forced_plain_cuda", "C.apa_selective_attention, split-K", "as above, no sinks", "as above"),
    ("v_splitk_heuristic_plain_cuda", "C.apa_selective_attention, heuristic", "no override, rows=1, S=4096, L=1",
     "as above"),
    ("v_splitk_forced_sink_host_sinks", "C.apa_selective_attention_sink, split-K, host sinks", "as above",
     "refused before the stats launch"),
    ("v_int4_attention_splitk_cuda", "C.apa_selective_attention_int4, split-K", "TC_APA_SELECTIVE_PATH=2, L == 1",
     "none needed: impl's device checks put q, k, v and the call-local codes on one device first"),
    ("v_int4_gemv_k16384_cuda", "C.int4_linear_fused GEMV, attribute path",
     "M == 1, group_size % 8 == 0, K % 8 == 0, K * sizeof(T) <= 96 KiB; cudaFuncSetAttribute above 48 KiB",
     "before cudaFuncSetAttribute (F1 R-HF3)"),
    ("v_int4_gemv_k128_cuda", "C.int4_linear_fused GEMV, no attribute call", "as above with K * sizeof(T) <= 48 KiB",
     "the launch's own guard"),
    ("v_intn_gemv_k16384_g128_cuda", "C.intn_linear_fused GEMV, attribute path",
     "M == 1 and K * sizeof(T) <= 96 KiB, no divisibility condition (R2-10 correction); cudaFuncSetAttribute "
     "above 48 KiB", "before cudaFuncSetAttribute (F1 R-HF3)"),
    ("r2_10_intn_gemv_k16385_g5", "C.intn_linear_fused GEMV, K=16385, group 5 (R2-10)",
     "M == 1, K * 4 = 65540 bytes: the GEMV path and the attribute call, though neither K nor the group is a "
     "multiple of 8", "before cudaFuncSetAttribute"),
    ("r2_10_intn_gemv_k16385_g5_x_host", "C.intn_linear_fused GEMV, K=16385, group 5, host x", "as above",
     "refused before cudaFuncSetAttribute"),
    ("v_mxfp4_gemv_k16384_cuda", "C.mxfp4_linear GEMV, attribute path",
     "M == 1 and K * sizeof(T) <= 96 KiB; cudaFuncSetAttribute above 48 KiB", "before cudaFuncSetAttribute"),
    ("v_mxfp4_gemv_k16384_x_host", "C.mxfp4_linear GEMV, host x", "as above", "refused before cudaFuncSetAttribute"),
    ("v_embedding_cuda_idx", "C.embedding, CUDA idx (record path)",
     "idx on CUDA: record (cudaGetDevice, cudaMalloc on a cold thread, cudaMemsetAsync when dirty), launch, readback",
     "before the record init (F1 R-HF2/R-HF3)"),
    ("v_embedding_cuda_idx_weight_host", "C.embedding, CUDA idx, host weight", "as above",
     "refused before the record init"),
    ("v_embedding_backward_cuda", "T.backward through embedding", "nidx > 0 and (CUDA idx or rows > 0)",
     "per-call guards; embedding_backward has no Python producing path for a mixed pair (the forward refuses it)"),
    ("v_bwd_variant_a_cuda", "C.apa_selective_bwd_variant 'a'", "variant a dispatches to apa_selective_bwd",
     "BP-KERNEL-1's same-CUDA-device check precedes every call"),
    ("v_bwd_variant_b_cuda", "C.apa_selective_bwd_variant 'b'", "bk1 path", "as above"),
    ("v_bwd_variant_c_cuda", "C.apa_selective_bwd_variant 'c'", "bk1 path", "as above"),
    ("v_bwd_variant_d_cuda", "C.apa_selective_bwd_variant 'd'", "bk1 path", "as above"),
    ("v_bwd_variant_f_cuda", "C.apa_selective_bwd_variant 'f' (R2-10)", "bk2 path: two launches", "as above"),
    ("v_bwd_variant_f_pass_a_cuda", "C.apa_selective_bwd_variant 'f_pass_a'", "bk2 path: two launches", "as above"),
    ("v_bwd_variant_g1_cuda", "C.apa_selective_bwd_variant 'g1'", "bk3 path (BF16, D/VD <= 128): two launches",
     "as above"),
    ("v_bwd_variant_g2_cuda", "C.apa_selective_bwd_variant 'g2'", "bk3 path: two launches", "as above"),
    ("v_bwd_rows_cuda", "C.apa_selective_bwd, rows > 0", "B * H * L > 0: dk, dv fills, then the launch",
     "deferred check at dk's fill guard (R-HG2/R-HG3)"),
    ("v_bwd_fills_only_cuda", "C.apa_selective_bwd, rows == 0 (R2-03)", "B * H * L == 0: the two fills only",
     "no operand check (R-HG2)"),
    ("r2_03_bwd_fills_only", "C.apa_selective_bwd, rows == 0, host k (R2-03)", "as above",
     "served as Build B served it"),
    ("v_accum_first_cuda", "Variable::accumulate_grad, first contribution", "grad undefined: reduce_to's clone",
     "no check (Build E's condition: grad defined and non-empty)"),
    ("v_accum_equal_cuda", "Variable::accumulate_grad, equal shapes", "clone copy, then ew_binary's add launch",
     "deferred check at the clone's guard (R-HG4)"),
    ("v_accum_broadcast_cuda", "Variable::accumulate_grad, broadcast contribution", "reduce launch, then ew_binary",
     "deferred check at the reduce's guard (R-HG4)"),
    ("r2_06_accum_empty_cuda_contribution", "Variable::accumulate_grad, empty CUDA contribution into a host grad "
     "(R2-06)", "reduce of [0] to [1] (one output element, a launch), then ew_binary",
     "refused at the reduce's guard, before its launch, with Build E's message (R-HG4)"),
    ("r2_07_accum_host_broadcast", "Variable::accumulate_grad, host broadcast (R2-07)", "as R2-06 on the host",
     "refused at the reduce's guard with Build E's message (R-HG4)"),
    ("v_accum_broadcast_host_grad", "a non-empty CUDA contribution into a host leaf", "no Python producing path",
     "the mixed-device forward refuses first"),
    ("v_profile_ws_cuda", "C._apa_int4_profile_stages with a workspace",
     "per warmup and repeat: rewind (host state), append pack launch, attention launch, stage timers",
     "no pre-check (R-HG1): valid_rows saved before the first rewind and restored on any exception"),
]


def load_rows(p):
    return json.load(open(p))["rows"]


def main():
    outdir = sys.argv[1]
    SB, SF, SG = None, load_rows(F2 + "census/SEQ_F.json"), load_rows(F2 + "census/SEQ_G.json")
    SFk = {(r["key"], r["mode"]): r for r in SF}
    by = {}
    for r in SG:
        by.setdefault(r["key"], {})[r["mode"]] = r
    entries = []
    for k, modes in sorted(by.items()):
        c = modes.get("cuda")
        if c is None or len(work_seq(c["sequence"])) <= 1:
            continue
        mixed = {}
        for m, r in sorted(modes.items()):
            if not m.startswith("mixed:"):
                continue
            mixed[m] = {"outcome": r["outcome"], "message": r.get("message"),
                        "sequence_before_outcome": r["sequence"], "work_before": work_seq(r["sequence"]),
                        "storage_refusal": (r.get("message") or "").endswith("must be a CUDA tensor (got host storage)")}
        entries.append({"entry": k, "operands": c.get("operands"), "all_cuda_outcome": c["outcome"],
                        "all_cuda_sequence": c["sequence"], "all_cuda_work_order": work_seq(c["sequence"]),
                        "F_all_cuda_sequence_equal": SFk.get((k, "cuda"), {}).get("sequence") == c["sequence"],
                        "mixed": mixed,
                        "every_storage_refusal_zero_work": all(not v["work_before"] for v in mixed.values()
                                                               if v["storage_refusal"])})
    RG = load_rows(F2 + "ROWS_G.json")
    RF = load_rows(F2 + "repro/ROWS_F.json")
    variants = []
    for name, entry, sel, check in PATHS:
        r = RG[name]
        c = r["call"]
        variants.append({"entry": entry, "row": name, "env": r.get("env"), "path_selection": sel,
                         "check_placement": check, "outcome": c["outcome"], "message": c.get("message"),
                         "sequence": c["sequence"], "work_order": work_seq(c["sequence"]),
                         "F_sequence": RF.get(name, {}).get("call", {}).get("sequence")})
    bad = [e["entry"] for e in entries if not e["every_storage_refusal_zero_work"]]
    bad += [v["row"] for v in variants if (v["message"] or "").endswith("(got host storage)") and v["work_order"]]
    multi = {"order": "orders/ENG8H_F2_REV2_FIXES.md R-HG6", "method": "call sequences observed under the "
             "sequence-logging stand-in (scripts/eng8hf2_seqprobe.py over every catalogued entry, all CUDA and every "
             "mixed:<i>; scripts/eng8hf2_rows.py path rows); work = launches (kernel named), fills, copies, cuBLAS, "
             "cudaFuncSetAttribute",
             "observed_entries": entries, "observed_multi_call_entries": len(entries), "path_variants": variants,
             "refusals_after_work": bad, "verdict": "PASS" if not bad else "FAIL"}
    json.dump(multi, open(os.path.join(outdir, "MULTI_CALL_CENSUS.json"), "w"), indent=1)

    B1, G1 = load_rows(F1 + "repro/ROWS_B.json"), load_rows(F2 + "probe/F1ROWS_G.json")
    RB, RE = load_rows(F2 + "repro/ROWS_B.json"), load_rows(F2 + "repro/ROWS_E.json")
    prec_rows, fails = [], []
    for c in CHECKS:
        for n in c.get("input_rows", []):
            b, g = B1[n]["call"], G1[n]["call"]
            ok = all(b.get(x) == g.get(x) for x in ("outcome", "exc_type", "message"))
            prec_rows.append({"check": c["check"], "row": n, "reference": "B", "B_message": b.get("message"),
                              "G_message": g.get("message"), "equal_byte_for_byte": ok})
            if not ok:
                fails.append(n)
        for n in c.get("f2_rows", []):
            b, g = RB[n]["call"], RG[n]["call"]
            ok = all(b.get(x) == g.get(x) for x in ("outcome", "exc_type", "message"))
            prec_rows.append({"check": c["check"], "row": n, "reference": "B", "B_message": b.get("message"),
                              "G_message": g.get("message"), "equal_byte_for_byte": ok})
            if not ok:
                fails.append(n)
        for n in c.get("e_message_rows", []):
            e, g = RE[n]["call"], RG[n]["call"]
            ok = e.get("message") == g.get("message") and not work_seq(g["sequence"])
            prec_rows.append({"check": c["check"], "row": n, "reference": "E (R-HG4)", "E_message": e.get("message"),
                              "G_message": g.get("message"), "G_work_before": work_seq(g["sequence"]),
                              "equal_byte_for_byte": ok})
            if not ok:
                fails.append(n)
    prec = {"order": "orders/ENG8H_F2_REV2_FIXES.md R-HG3 (and R-HG4's message)", "checks": CHECKS,
            "rows": prec_rows, "profiler": "R-HG1 removed R-HF1's pre-check: _apa_int4_profile_stages has no hoisted "
            "check; impl's own validations and per-call guards apply, and valid_rows is restored on any exception",
            "adjacent_guards": "every other guard is the statement directly before its CUDA statement "
                               "(artifacts/eng8h_f2/GH0_LINT_G.json)", "failing_rows": fails,
            "verdict": "PASS" if not fails else "FAIL"}
    json.dump(prec, open(os.path.join(outdir, "PRECEDENCE_CENSUS.json"), "w"), indent=1)
    print("MULTI_CALL", multi["verdict"], "entries", len(entries), "variants", len(variants), "bad", bad,
          "F seq equal", sum(e["F_all_cuda_sequence_equal"] for e in entries))
    print("PRECEDENCE", prec["verdict"], "rows", len(prec_rows), "fails", fails)


if __name__ == "__main__":
    main()
