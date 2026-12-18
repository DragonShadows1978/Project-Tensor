# ENG8H-F2 seat report (Claude Opus 5.5 Agent seat): report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order orders/ENG8H_F2_REV2_FIXES.md (00c5ca710)).

I fixed all eleven confirm-review findings (R2-01 to R2-11) on Build G, and every CPU gate the order makes the seat responsible for passes. The GPU lines are staged with clean dry runs, but they have not run, so the round is not accepted yet. Two things need your eye before that:

- **An existing F1 test now fails on purpose.** `test_f1_refused_profile_keeps_the_workspace` asserts R-HF1's pre-check refusal, which R-HG1 removes. L38 forbids editing it, so it is registered as an intended change.
- **`from_op` now keeps every parent, not just trainable ones.** This lets backward's snapshot reach leaves that were frozen from the start but are still written by closures (R2-08's variant). Results do not change, but eight inference-only ops whose backward only throws now hold their frozen inputs alive for as long as the output's graph lives. Details under Deviations 3.

## Gates
- **GHG0: PASS.** All eleven findings reproduced on Build F (`artifacts/eng8h_f2/GHG0_REPRO.json`).
- **GHG1: PASS.** Every row of R2-01 to R2-11, plus the R-HG5 bytes rows and the controls, gives its ruling's required result (`GHG1_ROWS.json`). Self-test with F in G's place: every main finding row fails (`GHG1_SELFTEST_F_AS_G.json`).
- **GHG2: PASS.** `GHG2_COMPARE.json` compares 4,621 rows. The 19 differences all fall in classes registered before the comparison (`GHG2_EXPECTED.json`, 13:35:49 UTC): 15 allocation-only, 2 accumulation messages returning to E's, 2 profiler restores. 0 unexplained; 696 hash fields excluded as volatile, with evidence.
  - F1's gate logic re-run with G in F's place (`GHF_GATES_ON_G.json`): GHF1, GHF2, GHF4, GHF5 and GH3 PASS. GHF3 FAILs only on its "refused by R-HF1's check" criterion, which this order removes (registered). Its other criteria hold: valid_rows stays 0 → 0, and the next call matches a fresh workspace's.
  - GHF6 on G: the lint passes, and every guard-to-statement offset equals F's, row for row (`GHF6_ON_G.json`).
- **GHG3: PASS.** `PRECEDENCE_CENSUS.json`: 21 rows, all equal to B byte for byte (or E's message, for R-HG4). `MULTI_CALL_CENSUS.json`: 46 multi-call entries plus 33 path variants, with no storage refusal after a work call.
- **GHG4: PASS in both lanes.** 16 differing IDs per lane, all registered; 0 unexpected.
- **GHG5: STAGED.** 8 lines, each dry run exits 78.
- **GHG6: PASS.** 7 of 7 mutants killed, each with its marker in the killing row's stderr.
- **GHG7: PASS.** `GHG7_SCOPE.json`: no file in a read-only path is newer than the order commit; the modified tracked files are exactly the writable set.

## Diff summary per ruling
Product: 4 files, +67/−23 (`artifacts/eng8h_f2/source_G.diff`, sha256 bbe25968…).

| Ruling | Change |
|---|---|
| R-HG1 | R-HF1's pre-check removed. A scope guard (`ValidRowsRestore`) saves `valid_rows`, the only field the rewind changes, before the first rewind. It restores it on any exception (checked with `std::uncaught_exceptions()`), then the exception propagates unchanged. This also fixes ENG8H-RES1: the shape-error profile call now leaves valid_rows 0 → 0 (it was 0 → 1 on F). |
| R-HG2, R-HG3 | New `DeferredStorageCheck` (core.h, kernels.cu): its operand check runs inside the entry's first `require_cuda_storage` call. Every work call on these paths is guarded, so the check lands after all of B's zero-CUDA validation (constructor validation included) and before the first work call. **apa_selective_bwd:** armed only when B·H·L > 0, so the fills-only path is served as B served it; the dk/dv constructors now validate first (R2-04). **cross_entropy:** armed when the logits are CUDA, rank ≥ 1, and every extent but the last is non-zero, so reduce_max's output constructor validates first (R2-05). |
| R-HG4 | accumulate_grad arms the deferred check with Build E's operand list `{grad, g}`, under E's condition (grad defined and non-empty). The refusal therefore comes after every zero-CUDA validation (H03's rank error first) and before the first launch, reduce_to's included. The message is E's: `accumulate_grad: grad …` (or `g …`). F1's CUDA-g hoist is removed. |
| R-HG5 | Before the first accumulation, backward snapshots the `.grad` of every node reachable through all parent edges that the backward pass will not clear itself (leaves, and frozen nodes it skips). On any exception it restores them all, clears intermediates as before, and rethrows. `from_op` now keeps every defined parent (the DFS still skips frozen ones), so initially-frozen leaves are reachable. **In place or not:** accumulation is out of place (`ew_binary` writes a new output; a first contribution is `reduce_to`'s clone), so restoring the reference restores the bytes. Tested both ways: on a failure, data_ptr and bytes come back; on success, the data_ptr changes and a held handle's bytes and revision stay put. |
| R-HG6 | The census is re-taken as ordered call sequences under a sequence-logging copy of the stand-in. Kernels are named through `__cudaRegisterFunction`, because the module is stripped. The INTn GEMV selection is corrected (no divisibility condition), and the attention-backward variants plus the R2-03 and R2-06 paths are added. |
| R-HG7 | The lint allows non-guard lines by (file, enclosing function, text) with a count. A changed line must name the removed line it replaces. F1's text-only tables are gone. |
| R-HG8 | The only message change is R-HG4's return to E's text. Failure-path restore is the only result change. |

Tests: `test_eng8h_host_guard.py` gains 15 F2 IDs, append-only (0 removed lines; `test_change_G.diff`, sha256 7157966a…). Lint: `lint_change_G.diff`, sha256 0b0fa704….

## Module sha256
| Build | sha256 |
|---|---|
| B | 3521b5d0e9dc40a59071ee635321e6d58ad0af464678a25e7ad37d020473e6f7 |
| E | bfb67d16f9b7c09d0b9ca6b44f13bf229415e542ce561a8176e42d09e5724dd6 |
| F | 6a849045bfd09b7f11f415506a5668a0633c741af62b628116ea3489ce33adef |
| **G (final)** | **850df7abb2e482276a22b1a3b04d9e8ed30c5884da317e8991b79a75c38c0281** (source map 70254ccd1aaf23b6ba34eaa2c3c57c569e7078e846b6f862196f1ba905ca6cbd) |
| G v1 (superseded by a comment move; all receipts re-taken) | 25f4daaf61f548fe8b49994cee4851c62e812cf6e0c9b3fe4c378bd0fa418862 |
| mHG1 | 997a69146fc769c26ab237f412063139c528f4f8472ae6807f030309d437d6c8 |
| mHG2 | 4e6a0bedc2948dbcab0ae04e6224fbc1ed4a2340f08aa0028f4cfba6518e952d |
| mHG3 | ca4199b156eb441019b432c13d3c4544b65345351032528a8ea9be4195c8e44c |
| mHG4 | a0a1aacd476642b8e6d340bef9e9b25a467d17592be2a24cca0099f08bd19b01 |
| mHG5 | 8e45a1341552f9dfbd855d486ce0ace2c0c924d30deb6b96e1ddceeeabea22ca |
| mHG6 | 2e064aecc064e76a1be0d19ee60e1d9ba12e98fa6a22fe3c5c13f48fd220c785 |

## GHG0 reproduction receipts
Receipts: `artifacts/eng8h_f2/repro/ROWS_{B,E,F}.json` and `LINT_R2_11_F.json`, all taken on Build F before any edit.
- **R2-01:** F raised `apa_selective_int4 device mismatch` and valid_rows went 0 → 1. The next call entered at row 1; a fresh workspace enters at 0.
- **R2-02:** B and E served the call; F raised `apa_int4_profile: k must be a CUDA tensor (got host storage)`.
- **R2-03:** B served it with cudaMalloc, cudaMemset, cudaMalloc, cudaMemset; F refused `k`.
- **R2-04:** B and E raised `NDArray: byte size overflows int64 for shape [33554432, 1, 1073741824, 256] and dtype float32 (nonzero extents count next to zero)`; F raised `numel_of: the element count of a shape overflows int64`. A variant with a host `lse`: B gave the overflow for `[1, 2147483647, 2147483647, 1]`, F gave `apa_selective_bwd: lse must be …`.
- **R2-05:** B and E raised the overflow for `[2305843009213693952, 1]`; F raised `ew_binary: a must be …`.
- **R2-06:** F made calls up to the reduce launch, then raised `ew_binary: a …`. E raised `accumulate_grad: grad …` with no calls.
- **R2-07:** F raised `reduce: out must be …`; E raised `accumulate_grad: grad …`.
- **R2-08:** F left `a.grad` defined (`[0]`) after a failed backward in both the frozen-after and initially-frozen variants; in the attach_vjp variant it left `x1.grad` `[1]` (None before).
- **R2-09:** F left `a.grad` as `[1]` (None before).
- **R2-10:** on F, INTn with K=16385 and group 5 calls cudaFuncSetAttribute then launches intn_gemv_kernel. F1's census said this path needs K and group divisible by 8. Variant f makes two launches (bk1, then bk2_kv); F1's census listed one launch.
- **R2-11:** F's lint passes a tree with a stray `throw;` just inside `Tensor::backward()`.

## Censuses
**PRECEDENCE_CENSUS.json (R-HG3).** Each hoisted check, with the allocation constructors B runs before its first CUDA call:

| Check | How G orders it | Allocation constructors |
|---|---|---|
| axpy_ | hoist, unchanged | ew_scalar's output: after the check, but it cannot raise (other is non-empty) |
| accumulate_grad | deferred | the clone, reduce and ew_binary output constructors all run first |
| embedding_fwd | hoist, unchanged | the output is built before the check |
| int4 workspace | hoist, unchanged | cannot refuse |
| masked_fill | hoist, unchanged | full's constructor cannot raise (a is non-empty) |
| cross_entropy | deferred | reduce_max's output first |
| apa_selective_bwd | deferred | dq, dk and dv first |
| split-K | hoist, unchanged | out, thr_ws and the parts are built first |
| large GEMV | hoist, unchanged | out first |

All 21 rows match their reference byte for byte: h02_axpy_int64_host, p_axpy_other_int64_cuda_param_host, p_axpy_shape_host, h03_accum_rank9_second, r2_06 and r2_07 (against E), h04_emb_weight_cuda_idx_host_bad, p_emb_weight_int64_host_idx_cuda, p_emb_weight_int64_cuda_idx_host, p_emb_idx_int32_host, p_maskfill_a_int64_cuda_mask_host, p_maskfill_bcast_mask_host, p_xent_rank0/int64/rank9 (each with a host onehot), r2_05_xent_reduce_overflow, p_apabwd_vshape_k_host, r2_04_bwd_dk_overflow, r2_04b_bwd_dk_overflow_host_lse, p_splitk_L2_sinks_host, p_gemv_x_int64.

**MULTI_CALL_CENSUS.json (R-HG6).** 46 observed multi-call entries. Each records its ordered all-CUDA sequence (identical on F and G for all 46) and every mixed row's sequence before its outcome. Every storage refusal comes with zero work calls.

The entries: C._apa_int4_profile_stages, C._masked_nonfinite_keys, C._nonfinite_value_keys, C.apa_gemm_selective_attention, C.apa_gemm_selective_debug, C.apa_int4_sdpa_noncausal, C.apa_selective_attention_int4, C.apa_selective_attention_sp, C.apa_selective_attention_sp_d1, C.apa_selective_attention_sp_epsilon, C.apa_selective_bwd, C.apa_selective_bwd_variant, C.apa_spo2_dump, C.arena_row_pair_transaction, C.axpy_, C.cat, C.col2im, C.cross_entropy, C.embedding, C.evict_row_pairs, C.export_row_pair, C.export_row_pairs, C.inpaint_island_passes, C.int4_linear, C.intn_linear, C.kv_int4_pack, C.mse_loss, C.raster_triangle_winners, C.raster_winner_scatter_min, C.rasterize_clip, C.stack, C.swap_row_pairs_with_rope, S._session_append, S.packed_append_pitched, S.run, T.__matmul__, T.expand, T.log_softmax, T.masked_fill, T.max, T.mean, T.min, T.prod, T.softmax, T.std, T.var.

The 33 path variants, in call order:
- **split-K (forced sink, forced plain, heuristic):** stats > split > merge. With host sinks it is refused with no calls.
- **int4 split-K:** pack > int4_stats > int4_split > merge.
- **int4 GEMV, K=16384:** cudaFuncSetAttribute > gemv. With K=128 the GEMV launches without the attribute call.
- **INTn GEMV:** K=16384 group 128 and K=16385 group 5 both run cudaFuncSetAttribute > gemv. The selection is `M == 1 && K*sizeof(T) <= 96 KiB`, with no divisibility condition (the R2-10 correction). With host x it is refused with no calls.
- **mxfp4 GEMV:** attribute > gemv; with host x it is refused with no calls.
- **embedding, CUDA idx:** record memsetAsync > embed_fwd > readback memcpy. With a host weight it is refused with no calls. Backward through embedding has its own sequence.
- **apa_selective_bwd_variant:** a is memset, memset, then the bwd kernel. b and d are memset, memset, bk1, then two copies; c is memset, memset, bk1. f and f_pass_a are bk1 then bk2_kv. g1 and g2 (bf16) are two bk3 launches.
- **apa_selective_bwd:** with rows > 0 it is memset, memset, then the kernel. With rows == 0 it is the two memsets only, all-CUDA or with host k (R2-03).
- **accumulate_grad:** a first contribution is a clone copy. Equal shapes are clone, then add. A broadcast contribution is reduce, then add. R2-06 and R2-07 are refused before any call. A non-empty CUDA contribution into a host leaf has no Python producing path, because the mixed-device forward refuses first.
- **Profiler with a workspace:** (append pack > attention) once per warmup and repeat.

## GHG1 rows (G)
Every row PASS (`artifacts/eng8h_f2/GHG1_ROWS.json`).
- **R2-01:** the empty-host-q call gives `apa_selective_int4 device mismatch`, valid_rows [0, 0], and the next call enters at 0 like the fresh one, with identical sequences. The ENG8H-RES1 shape-error call gives [0, 0]. With a full workspace and warmup 1, [2, 2].
- **R2-02:** served, stage_ms [0.0, 0.0, 0.0, 0.0] (equal to B), valid_rows [1, 1].
- **R2-03:** served, with B's sequence (cudaMalloc, cudaMemset ×2). Control: host k with one row is refused before the fills (only cudaMalloc ×2).
- **R2-04:** both rows give B's overflow message.
- **R2-05:** B's overflow message. The zero-extent variant (logits [2, 0], host onehot) is still refused with no work calls (Deviations 2).
- **R2-06:** `accumulate_grad: grad must be a CUDA tensor (got host storage)` with only allocator calls before it; grads unchanged.
- **R2-07:** E's message, an empty call sequence, grads unchanged.
- **R2-08:** every leaf's reference and bytes are unchanged in all three variants.
- **R2-09:** same.
- **R-HG5 bytes:** a ValueError raised inside a VJP restores a's data_ptr and bytes, and the held handle is unchanged. The success control writes a new data_ptr.
- **R2-11:** the stray `throw;` FAILs on G's lint. An allowlisted throw statement placed in `Tensor::backward` FAILs (wrong file and function). One extra `todo.pop_back();` FAILs on count. The unchanged tree PASSes.

## GHG2 and GHG3 rows
See the gate lines above, `artifacts/eng8h_f2/GHG2_COMPARE.json` and the two census files.

## GHG4 per-ID result and intended changes
| Lane | F (passed / failed / skipped) | G (passed / failed / skipped) | Differences | Unexpected | Collection error |
|---|---|---|---|---|---|
| 99 | 3123 / 2451 / 780 | 3137 / 2452 / 780 | 16 | 0 | the same one (`test_selector_accuracy.py`) |
| empty | 3436 / 2247 / 671 | 3450 / 2248 / 671 | 16 | 0 | the same one |

No tree writes in either lane. `INTENDED_CHANGES.json` was written at 14:26:12 UTC, before the gate:
- **15 new F2 IDs, expected passed.** On F, 14 of the 15 fail.
- **`test_f1_refused_profile_keeps_the_workspace`: passed → failed** (R-HG1 replaces R-HF1).
- **A GPU-lane entry:** the same 15 IDs, expected skipped.

## Mutant table (`MUTANTS.json` registered 14:23:02 UTC, before any mutant ran)
| Mutant | Killing row | Observed on the mutant | Result |
|---|---|---|---|
| mHG1: restore dropped | R2-01 | valid_rows 0 → 1; next call enters at 1, fresh at 0 | KILLED, marker present |
| mHG2: bwd check unconditional | R2-03 | refusal after one cudaMalloc instead of B's fills | KILLED, marker present |
| mHG3: check before dk's constructor | R2-04 (r2_04b) | `apa_selective_bwd: lse must be …` instead of the overflow | KILLED, marker present |
| mHG4: check after reduce_to | R2-06 | a reduce_kernel launch before the refusal | KILLED, marker present |
| mHG5: rollback only on HostStorageRefusal | R2-09 | a.grad left `[1]` | KILLED, marker present |
| mHG6: snapshot only active leaves | R2-08 (all 3 rows) | frozen leaf's grad left written | KILLED, marker present |
| mHG7: lint allowlist by text only | R2-11 constructed rows | allowlisted throw and count case both PASS on the mutant, FAIL on the fixed lint | KILLED, marker present |

## Staged GPU lines (`artifacts/eng8h_f2/GPU_LINES.json`)
| Line | --min / timeout | Dry-run exit | Budget ≥ min | Governor or lease record |
|---|---|---|---|---|
| gh5_G | 180 / 300 s | 78 | yes (540 ≥ 180) | none |
| cost_FG | 180 / 300 s | 78 | yes | none |
| gpu_G_01 … gpu_G_06 | 480 / 500 s each | 78 each | yes (540 ≥ 480) | none |

- **Host proof** (`HOST_PROOF.json`): the gh5 stand-in rows PASS (21/21). The verdict self-test gives PASS, FAIL ×3 and NOT RUN, as it should. The cost child produced a record in all 6 runs (F, G interleaved). The compare self-test gives PASS / FAIL.
- **Lease side** (`LEASE_SIDE.json`): gh5_G, cost_FG and gpu_G_01 all exit 0 under bwrap with no NVIDIA device nodes.
- **After the lines run:** `python3 -B -P scripts/eng8hf2_gpu_verdict.py`, then `python3 -B -P scripts/eng8hf2_compare.py artifacts/eng8h_f1/suite/gpu_F artifacts/eng8h_f2/suite/gpu_G artifacts/eng8h_f2/GHG5_GPU_COMPARE.json --gate --lane gpu`.
- **R-HG5 snapshot cost on CPU** (report only; under the stand-in kernels don't run, so this is host time):
  - GEMV-cell backward: G 0.0229 ms vs F 0.0216 ms, +1.3 µs.
  - Decode-cell backward: G 3.50 ms vs F 3.79 ms; the −0.30 ms difference is noise from the stand-in's buffer allocations.
  - The GPU number comes from cost_FG.

## CHANGELOG entry
```
## 2026-12-15 — ENG8H-F2 (orders/ENG8H_F2_REV2_FIXES.md), commit:
- DeferredStorageCheck (core.h, kernels.cu): an entry's storage check that runs at its first require_cuda_storage
  call, after the validation (allocation constructors included) Build B makes before its first CUDA call (R-HG3, R-HG4).
- apa_selective_attention_int4_profile: R-HF1's pre-check removed; valid_rows is saved before the first rewind and
  restored on any exception, the exception propagating unchanged (R-HG1; ENG8H-REV2 R2-01, R2-02; ENG8H-RES1).
- apa_selective_bwd: the storage check is deferred and armed only when B*H*L > 0, so a zero-row call (fills only) is
  served as Build B served it, and dk's and dv's constructor errors come first (R-HG2, R-HG3; R2-03, R2-04).
- cross_entropy: the onehot check is deferred, so reduce_max's output-constructor error comes first (R-HG2, R-HG3; R2-05).
- Variable::accumulate_grad: the check is Build E's ({grad, g}, armed when grad is defined and non-empty), deferred to
  the first guarded call; it follows B's zero-CUDA validation and precedes reduce_to's launch. Message:
  "accumulate_grad: grad must be a CUDA tensor (got host storage)", replacing F1's "ew_binary: a" (R-HG4; R2-06, R2-07).
- Tensor::backward is transactional: before its first accumulation it snapshots the gradient of every node reachable
  through all parent edges that the pass does not clear itself; on any exception (a Python VJP's included) it restores
  them and rethrows. Tensor::from_op keeps every defined parent (frozen parents too). Behaviour change: Build E left
  partial leaf gradients on a failed backward (R-HG5; R2-08, R2-09).
- Tests: test_eng8h_host_guard.py gains 15 F2 rows. scripts/eng8h_gh0_lint.py allows non-guard product lines by file,
  enclosing function and count (R-HG7; R2-11).
- test_eng8h_host_guard.py::test_f1_refused_profile_keeps_the_workspace (R-HF1's refusal) fails by ruling R-HG1.
```

## Deviations
1. **Mechanism choice, for you to check.** R-HG2 to R-HG4 place the check but don't prescribe a mechanism; I used the deferred check described above for accumulate_grad, cross_entropy and apa_selective_bwd. It relies on every work call on those three paths being guarded, which `GH0_LINT_G.json` and the sequence census confirm.
2. **What "exactly the calls made" means here.**
   - The arming conditions cover host-side path selection and zero-extent short-circuits.
   - Inputs that fail a check Build B makes only after its first CUDA call still get the storage refusal first. This is F1's accepted deviation 4, unchanged.
   - cross_entropy with rows > 0 and a zero last extent is still refused. B serves it by writing a later fresh output on the host, and E refuses it after two launches (repro row r2_05b).
3. **R-HG5 reachability.** `from_op` keeping every parent changes no backward results: the DFS order is unchanged because it still skips frozen parents. For 61 of the 69 `from_op` sites, the closures already captured every parent, so object lifetimes are unchanged too. The exception is 8 inference-only ops whose backward only throws (causal_softmax, fused_sdpa_noncausal, apa_int4_sdpa_noncausal, rms_norm, rope_apply, w8a16_matmul, mxfp4_linear, mxfp4_linear_expert): with a trainable input, their outputs now also hold their frozen inputs.
4. **attach_vjp docstring not changed.** `bindings.cpp` still says "Clear leaf gradients … before retrying". That advice is now unnecessary but not wrong, and `test_bwd_r1_review.py` asserts the text, so editing it would change an existing test's outcome.
5. **HostStorageRefusal is kept.** Nothing catches it specifically any more.
6. **GHG2 slips, both handled.**
   - The first G probe re-run happened before `GHG2_EXPECTED.json` was written. Those outputs were moved unread to `/tmp/eng8hf2_scratch/probe_pre_registration/`, and the runs were repeated after registration.
   - Volatile fields: the stand-in never writes some output bytes, so their hashes vary run to run. Those fields are excluded using three G runs plus repeat-run evidence (`probe/VOLATILE_EVIDENCE.json`). A one-repeat control missed two of them at first.
7. **GHF3 on G fails by design**, on the R-HF1 refusal criterion only (registered).
8. **Lint case replaced before registration.** The first "other function" lint case could not isolate the function rule, because it also added unlisted lines. It was replaced by `allowlisted_throw_in_backward` before `MUTANTS.json` was written and before any mutant ran. The review's exact input (a stray `throw;`) is not in any allowlist, so mHG7 is killed by the two constructed cases rather than by that input. mHG3's kill comes from r2_04b; the review's all-CUDA R2-04 input cannot distinguish it.
9. **L56(a) slips, each re-run.** dladdr could not name kernels in the stripped module (switched to the host-stub registration map); the c++filt shortening; a missing pytest basetemp parent in the first lane-99 run (moved to `/tmp/eng8hf2_scratch/cpu99_G.slip1_no_basetemp_parent`); two anchor misses while deriving the GPU line script.
10. **Background waits.** Two commands exceeded the tool's 600 s foreground limit (the empty-lane suite and the dry runs), and the harness moved them to the background. I used their results only after the completion notices; nothing is still running.
11. **Rebuild.** G was rebuilt once (25f4daaf → 850df7ab) to keep the ENG8-H prior-art comment directly above `require_cuda_storage`. Every G receipt was re-taken on the final module.
12. **Cost line arms.** GH9's line is cost_FG, with arms F and G (F is the reference). It adds two backward cells, on GH9's decode and GEMV shapes, for R-HG5's snapshot cost.

## Files written
Everything below is under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/`.
- **Product:** `tensor_cuda/include/tc/core.h`, `tensor_cuda/src/{kernels.cu, ops.cpp, autograd.cpp}`. `bindings.cpp` is unchanged.
- **Test:** `tensor_cuda/tests/test_eng8h_host_guard.py` (new rows only).
- **Lint:** `scripts/eng8h_gh0_lint.py` (R-HG7).
- **New scripts:** `scripts/eng8hf2_{rows, seqprobe, gates, ghg2, census, lint_rows, mutants, operand_census, build, suite, compare, gpu_step, gpu_line, gpu_verdict, host_proof, lease_side}.py`. Diffs of the copied ones are in `artifacts/eng8h_f2/copied/`.
- **Receipts** in `artifacts/eng8h_f2/`:
  - LEDGER.txt, preflight_L01.txt, L58_CENSUS.txt;
  - GHG0_REPRO.json, GHG1_ROWS.json, GHG1_SELFTEST_F_AS_G.json;
  - GHG2_EXPECTED.json, GHG2_COMPARE.json, GHF_GATES_ON_G.json, GHF6_ON_G.json;
  - PRECEDENCE_CENSUS.json, MULTI_CALL_CENSUS.json, GH0_LINT_G.json, LINT_ROWS_G.json, ROWS_G.json;
  - INTENDED_CHANGES.json, GHG4_CPU{99,EMPTY}_{OBSERVED,COMPARE}.json;
  - MUTANTS.json, MUTANT_RESULTS.json;
  - GPU_LINES.json, gpu_dry/, HOST_PROOF.json, LEASE_SIDE.json;
  - OPERAND_CENSUS_F2.json, GHG7_SCOPE.json, source_G.diff, test_change_G.diff, lint_change_G.diff;
  - build/, mutants/, probe/, census/, repro/, suite/, copied/. `artifacts/eng8h_f2/gpu/` and `suite/gpu_G/` exist but are empty; the lease-side run creates them, and the preflight checks only the per-line dirs.
- **Build and logs:** `tensor_cuda/build-eng8h/G/` (the v1 package moved aside to `pkg.v1`); `logs/eng8hf2_*`.
- **Scratch in /tmp, nothing deleted:** `/tmp/eng8hf2_{tmp, scratch, shim, gpu_shim, gpu_tmp, lint, mut (271 MB), pt (301 MB), src_G, src_G.v1, tree_G (657 MB)}`. The gpu_G lines need `/tmp/eng8hf2_tree_G`; the preflight rebuilds it if it is missing, and refuses if an overlay file has changed.

## Prior art
- **Scope guards and RAII** (Stroustrup; Alexandrescu and Marginean, 2000). Taken: arm and disarm by object lifetime, restore on unwind. Mine: the restored field (valid_rows), and running a check at the scope's first guarded call. For that deferred check I know of no prior art.
- **Exception-safety guarantees** (Abrahams, 1998). Taken: the strong guarantee, restoring state on failure. Mine: the snapshot set (every reachable node the pass does not clear).
- **PyTorch c10 device checks.** Taken: refuse before the device step and name the operand. Unverified; lead to check "c10 TORCH_CHECK is_cuda".
- **pybind11 `error_already_set`.** A Python exception crossing the binding is a C++ exception, which `catch (...)` restores and rethrows unchanged.
- **Mutation testing** (DeMillo, Lipton and Sayward, 1978), in the build-patch-restore form of ENG8-H and ENG8H-F1.
- **Call tracing by LD_PRELOAD** (ltrace-style), and CUDA's `__cudaRegisterFunction` host-stub-to-kernel-name registration. Unverified; lead to check "__cudaRegisterFunction hostFun deviceName".
- **Lint by file, enclosing function and count:** no prior art known to me beyond AST-matcher lints such as clang-tidy (unverified for this use).
