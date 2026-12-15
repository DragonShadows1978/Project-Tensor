# ENG8-H (after Amendment A1): report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order c3b3c3741 + A1 8ba9dcdf2).

# ENG8-H round report: the seat's part passes; the GPU gates are staged, not run

Under Amendment A1, every CPU gate now passes:
- **GH6:** 0 unexpected differences in both lanes, lane 99 and `CUDA_VISIBLE_DEVICES` empty.
- **GH8:** all 6 mutants killed.
- **GH0–GH4, GH10:** pass. Their earlier receipts stand because no product line changed (the product diff's sha256 is still 44cb8fde…).

GH5, GH7 and GH9 are staged: 58 lines, every dry run exited 78. None of them has run, so the round is not accepted until your GPU lines pass. The first report is filed as `artifacts/eng8h/REPORT_r1_STOP.md`. This report covers the resume after the GH6 STOP.

## Gates
- **GH0: PASS** (`GH0_LINT.json`).
  - 145 statements guarded: 126 launches, 12 copies/fills, 5 cuBLAS/cuBLASLt, 2 cub.
  - 2 hand-mapped: `ops.cpp` BackwardGemm, guarded at its one call site.
  - 7 engine-internal buffers that are not tensor storage.
  - 92 statements excluded by the order.
  - 0 guards in a launch argument list.
  - Every added product line is a guard (141), helper (10) or one of the 3 accepted declaration changes.
  - Self-test: the lint fails all 145 statements on Build B's tree.
- **GH1: PASS** (`GH_CPU_GATES.json`).
  - 123 compute entries refused with 0 work calls; 70 NO/HOST/REF rows equal to B.
  - The 2 static-only entries follow the accounting A1-4 accepted:
    - `_apa_int4_profile_stages` is refused under the stand-in;
    - `apa_selective_attention_int4_workspace` cannot reach a CUDA call with host operands on any build, and is unchanged.
- **GH2: PASS.**
  - 201 mixed rows refused, naming the host operand.
  - 31 rows are Build B's own refusals, equal on E.
  - 232 follow-up rows show no failure.
- **GH3: PASS.** All 2486 empty-mode rows where B made no work call are equal to B; the REV3 F02 and REV1 F02 named rows are equal too.
- **GH4: PASS.** In-place operands' bytes and revisions are unchanged after each refusal. This covers the accumulation row and the workspace counter. B moves the revisions on the same rows.
- **GH5: STAGED** (`gh5_E`).
- **GH6: PASS in both lanes.**
  - Lane 99 (`GH6_CPU99_COMPARE.json`): B 3087 passed / 2451 failed / 780 skipped; E 3104 / 2451 / 780; 17 differences, all new `test_eng8h_host_guard.py` IDs; 0 unexpected.
  - Empty lane (`GH6_CPUEMPTY_COMPARE.json`): B 3400 / 2247 / 671; E 3417 / 2247 / 671; 17 differences, all new IDs; 0 unexpected.
  - Both lanes: the same collection error (`test_selector_accuracy.py`) and no tree writes.
  - The first-round results are kept as `GH6_CPU99_COMPARE_r1.json` and `GH6_CPUEMPTY_COMPARE_r1_STOP.json`.
- **GH7: STAGED** (`gpu_E_01`–`28`, then `gpu_B_01`–`28`).
- **GH8: PASS.** 6 of 6 killed, each with its marker in the killing row's stderr (table below).
- **GH9: STAGED** (`cost_BE`).
- **GH10: PASS.**
  - Writes stayed in the writable set; `test_eng6_operand_contracts.py` was edited only under A1-2.
  - No GPU use, no git writes, nothing deleted outside /tmp. Moved items are listed under Deviations.

## R-H6 list as taken (A1-2)
The observed run is `suite/cpuempty_E_r2` (Build E, after the A1-3 fix) against `cpuempty_B` (`RH6_OBSERVED_EMPTY_COMPARE.json`). It showed 39 differences: 17 new IDs plus 22 others.

- **Rebased file:** `tensor_cuda/tests/test_eng6_operand_contracts.py::test_g1_admitted_unchanged[…]`.
- **The 22 IDs:**
  - apa_selective_attention-f3_splitk_parts_65535_admitted
  - apa_selective_attention_sink-f3_splitk_parts_65535_admitted
  - avg_pool2d-admitted
  - col2im-admitted
  - embedding-admitted
  - embedding-admitted_rank1_weight
  - fused_sdpa_noncausal-f3_Lq_intmax_heavy
  - gated_delta_step-admitted
  - im2col-admitted
  - int4_dequant-admitted
  - int4_dequant-admitted_gs_eq_K
  - int4_dequant-admitted_symmetric
  - int4_linear-admitted
  - int4_linear-admitted_gs_eq_K
  - int4_linear-admitted_symmetric
  - int4_linear_fused-admitted
  - int4_linear_fused-admitted_gs_eq_K
  - int4_linear_fused-admitted_symmetric
  - kv_int4_pack-admitted
  - kv_int4_unpack-admitted
  - max_pool2d-admitted
  - mxfp4_linear-admitted
- **Reason, the same for every ID:**
  - Each passed on B and failed on E only at the `message` field.
  - ENG6's recorded B row reads "CUDA error at <op>: no CUDA-capable device is detected", from a host launch.
  - E raises "<op>: <operand> must be a CUDA tensor (got host storage)" with the same `<op>`.
- **No differing ID fell outside G's refusal class.**
- **Registration:** in `INTENDED_CHANGES.json` → `amendment_A1`, written at 03:44:59 UTC, before the edit and before the after-runs.
- **The rebase:** for these 22 keys only, outcome, exception type and result stay equal to B. The message must be G's refusal with B's `<op>` as a prefix, and E's CUDA call count must be no higher than B's. Every other key keeps full equality.
- **A1-3 fix:**
  - `test_bwdf2_fixes.py` verdict: `re.escape(op) + r"\w*: …"`.
  - `test_bwdf1_zero_extent.py` z3: `reduce\w*`.
  - `test_eng4_matmul.py`: `matmul: …` (B's own check allows no suffix there).
  - `h1c-mean-rank1` and `h1c-mean-rank2` now pass.
- **First-round R-H6 IDs:** the 26 IDs registered earlier are unchanged and still show no outcome difference.

## Rulings
- **R-H1:** guard helper `require_cuda_storage`. One statement directly before each storage-receiving CUDA call; conditional where the launch is conditional; inside the `TC_WHERE_LAUNCH` macro body. Evidence: GH0, GH1, GH2.
- **R-H2:** empty operands are not checked. Evidence: GH3. Successors are listed below.
- **R-H3:** no cross-device checks.
- **R-H4:** the message is "<primitive>: <operand> must be a CUDA tensor (got host storage)", where the primitive is B's `cuda_check_last` name.
- **R-H5:** hoists in `axpy_`, `accumulate_grad` and the int4 workspace append. Evidence: GH4, `R_H5_CENSUS.json`.
- **R-H6:**
  - first round: 3 files rebased;
  - A1: the prefix fix, plus `test_eng6_operand_contracts.py` (22 IDs);
  - evidence: GH6 passes in both lanes.
- **R-H7:** cuBLAS, cuBLASLt, cub and copy sites are guarded. Evidence: GH0.
- **R-H8:** the CPU stand-in copy is `eng8h_fakert.c`. No mutant is staged on a GPU. GH5 runs on Build E only. A Build B GPU suite line refuses to start unless E's GPU series is complete and none of its failures carries G's refusal text.
- **R-H9:** `cost_BE` is staged. It runs the decode cell (`apa_selective_attention`, L=1, S=4096, bf16) and the GEMV cell (`int4_linear_fused`, M=1, N=K=4096) as B, E, B, E children. Report only.

## GH0 lint summary
- 201 launch rows (126 guarded, 75 excluded by the order).
- 9 product files touched: `core.h`, `kernels.cu`, `conv.cu`, `matmul.cu`, `gemm_apa.cu`, `ops.cpp`, `autograd.cpp`, `apa_sp1_1.cuh`, `apa_sp2.cuh`.
- The two `.cuh` files are outside the first six. They are included into `kernels.cu` and hold 6 launch statements that GH0 requires guarded.

## R-H5 census
| Entry | Hoisted guard | Placement / note |
|---|---|---|
| `axpy_` | {param, other} | before `ew_scalar` |
| `Variable::accumulate_grad` | {grad, g} | only when grad is defined and non-empty |
| int4 workspace append | {q, k, v, `workspace.codes`, `workspace.scales`} | before the append |
| 6 optimizers, `scale_` | per-launch guard | single launch, so the per-launch guard is the hoist |
| `fill_`, `write_rows` | none needed | already class REF |

## Diff summary
- **Product:** 9 files, +154/−22, unchanged since round 1 (`source.diff`, 44cb8fde…).
- **Tests** (`test_change.diff`, 9e57a847…):
  - `test_bwdf2_fixes.py` +7/−2
  - `test_bwdf1_zero_extent.py` +2/−1
  - `test_eng4_matmul.py` +2/−1
  - `test_eng6_operand_contracts.py` +20/−0
  - new: `test_eng8h_host_guard.py` and `support/eng8h_fakert.c`

## Module sha256
| Build | sha256 |
|---|---|
| B | 3521b5d0e9dc40a59071ee635321e6d58ad0af464678a25e7ad37d020473e6f7 |
| E1 (trial) | c22c852b0c38e5762f35cad2df708137ddb45fa7df45d4a4f8ff533b24fa2ee1 |
| E | bfb67d16f9b7c09d0b9ca6b44f13bf229415e542ce561a8176e42d09e5724dd6 (source map 68b0187b…1234) |
| mH1 | 1f3bb7e15181512d04f4fc61cb10bbf5f95402f688da105329ffb204b549bba5 |
| mH2 | b5151f3b50dcae2a3c835cca4b1964ec187240aba56b49576bb30a3dfde1af30 |
| mH3 | e77df917f7d1f11688325638b8c7b9580e68435b80b65232d7b48449d0a30891 |
| mH4 | c533cc1dbc91cb5fb6c17f79874e662bea4419d4650d66f04c1e53e1d64370bd |
| mH5 | 91d02539913fac05ed83edffb9935d0e78b610d23cb64f0cd2a63371f01c92fb |
| mH6 | 7b8de718a27a2339d4440b6e1c0efd62c4e731ac838f88b9bd736d28b5b2562a |

## Mutant table
`MUTANTS.json` was registered before any mutant ran; results are in `MUTANT_RESULTS.json`.

| Mutant | Killing row | Observed on the mutant | Result |
|---|---|---|---|
| mH1 | GH1 `T.relu` | cudaLaunchKernel 1, "CUDA error at ew_unary" | KILLED, marker present |
| mH2 | GH2 `C.add` mixed:1 | not refused; launch recorded | KILLED, marker present |
| mH3 | GH1 `T.relu` | refusal after cudaLaunchKernel 1 | KILLED, marker present |
| mH4 | GH3 `rev3f02_s0` | refused naming bulk; B returns | KILLED, marker present |
| mH5 | GH4 `adam_step` mixed:0..3 | not refused, revisions moved; bytes unchanged (predicted under the stand-in) | KILLED, marker present |
| mH6 | GH2 follow-up `T.relu` | push − pop = 1; the follow-up call itself succeeds; the GH0 lint also flags it | KILLED, marker present |

No mutant is staged on a GPU.

## Staged GPU lines
`GPU_LINES.json` holds 58 lines. Every dry run exited 78 with budget ≥ min and no governor or lease record (`gpu_dry/`).

| Line | Gate | --min | Timeout | Peak host bytes | Dry-run exit |
|---|---|---|---|---|---|
| gh5_E | GH5 | 180 | 300s | 3 GiB | 78 |
| cost_BE | GH9 | 180 | 300s | 3 GiB | 78 |
| gpu_E_01 … gpu_E_28 | GH7 | 480 | 500s | 6 GiB | 78 each |
| gpu_B_01 … gpu_B_28 | GH7 | 480 | 500s | 6 GiB | 78 each |

- **How to run:** `python3 -B -P scripts/eng8h_gpu_line.py run <line>`.
- **Order:** gh5_E and cost_BE first. Then `gpu_E_*` until series gpu_E completes, then `gpu_B_*`. A `gpu_B` line refuses unless gpu_E is complete and free of G's refusal text. Lines staged after a series completes print "already complete".
- **Shards:** each `gpu_*` line runs one 200 s part.
- **Afterwards:** `scripts/eng8h_gpu_verdict.py`, then `scripts/eng8h_compare.py gpu_B gpu_E artifacts/eng8h/GH7_GPU_COMPARE.json`.
- **HOST_PROOF.json:**
  - the 19 GH5 rows pass under the stand-in;
  - the gpu lane with the GPU hidden stops at the first CUDA allocation;
  - the verdict self-test passes (the constructed pass set passes; 3 constructed fail variants fail);
  - COST_CHILD produces records on B and E;
  - the interlock refuses an incomplete series and one with a refusal in a failure, and allows a clean one.
- **LEASE_SIDE.json** (bwrap, no NVIDIA nodes, the host-only lease-check stand-in, tmpfs over the sealed outputs):
  - gh5_E: exit 0 with RESULT.json;
  - cost_BE: exit 0;
  - gpu_B_01: exit 1, refused by the interlock (gpu_E absent under the tmpfs);
  - gpu_E_01: exit 0, runner_exit 0, 304 s end to end. Three earlier attempts are kept under `.attempt<k>` keys (Deviation 4).

## Successors (R-H2)
These are recorded, not re-measured (`SUCCESSORS_R_H2.json`):
- **SUCC-1:** REV3 F01, empty `lse`/`thr` read by the APA backward kernel.
- **SUCC-2:** REV1 F14, `int4_dequant` with all operands empty and output [32,1].
- **SUCC-3:** REV1 F14, permute of a [2,0] tensor with axes [0,0].
- **SUCC-4:** 137 empty-operand launches in GH3 are not classified per kernel.

## CHANGELOG entry
```
## 2026-12-14/15 — ENG8-H (orders/ENG8H_HOST_OPERAND_GUARD.md, amendment orders/ENG8H_A1_RH6_RETAKE.md), commit:
- require_cuda_storage(primitive, {{name, &tensor}, ...}) (core.h, kernels.cu): raises "<primitive>: <operand> must be a
  CUDA tensor (got host storage)" for the first listed operand with numel() > 0 not on CUDA (R-H1, R-H4; HOST-COMPUTE-HMM).
- A guard statement directly before every kernel launch, cuBLAS/cuBLASLt GEMM, cub scan and tensor cudaMemcpy/cudaMemset in
  kernels.cu, conv.cu, matmul.cu, gemm_apa.cu, apa_sp1_1.cuh, apa_sp2.cuh, and before matmul_backward's BackwardGemm call
  (ops.cpp); empty operands unchecked (R-H2); packed apa_spo, paint, terrain and dda unchanged (already refuse host operands).
- Hoisted union checks before the first CUDA call in axpy_, Variable::accumulate_grad and the int4 workspace append (R-H5).
- Accepted interpretations (A1-4): mxfp4_linear_launch takes blocks and scales so its guard sees the tensors behind the raw
  pointers; NDArray::to guards only the device side of its host/device copy; of the 125 compute entries,
  _apa_int4_profile_stages (timer refuses first with no device; refused by the guard under the stand-in) and
  apa_selective_attention_int4_workspace (no host-operand call reaches CUDA on any build) are held to Build B; two
  behaviour changes on calls that made a CUDA call on host storage: embedding with a host idx and a CUDA weight, and
  apa_blend_softmax_sink with a non-empty host rank, are now refused.
- Tests (R-H6, completed by A1-2 from the observed empty-lane run): test_bwdf2_fixes.py verdict, test_bwdf1_zero_extent.py
  z3, test_eng4_matmul.py G1 controls and 22 test_eng6_operand_contracts.py admitted rows accept the guard's refusal at
  Build B's host-launch step (primitive matched by prefix); new tests/test_eng8h_host_guard.py and tests/support/eng8h_fakert.c.
```

## Deviations
1. **Round 1** (see `REPORT_r1_STOP.md`): the R-H6 verdict defect and the incomplete re-take caused the STOP; both are fixed under A1.
2. **Commands moved to the background.** Two commands passed the tool's 600 s cap and the harness moved them to the background: round 1's `cpu99_B_r2` suite and A1's loop of 58 dry runs. No other CPU work ran meanwhile, and both were awaited to completion.
3. **Suite trees replaced twice.** `/tmp/eng8h_tree_E` was moved to `_r1` and `_r2`, and `TREE_E.json` to `TREE_E_r1.json` and `TREE_E_r2.json`, because the tests changed. The final tree manifest is `TREE_E.json` (18fc6837…).
4. **GPU shard budget lowered from 360 to 200 s; 28 shards per arm.** Lease-side attempts for `gpu_E_01`:
   - attempt 1 hit the suite memory floor (MemAvailable 12.10 GB < 12 GiB). Its `STOPPED.txt` line was renamed to `LEASE_SIDE_gpu_E_01_attempt1_floor_STOPPED.txt`; it is not a round STOP.
   - attempts 2 and 3 overran the step's 470 s, because the runner's tree hashing takes about 100–180 s at load average 25–30.
   - Repairs: the step records a runner timeout instead of raising; the suite runner renames an incomplete part folder; the part budget is 200 s.
   - Attempt 4 passed.
   - **Unmeasured:** the real GPU suite length. If 28 shards do not finish a series, further lines simply continue it.
5. **Script repairs under L56(b):** `eng8h_lease_side.py` 1 of 3 (row key). In A1, the probe gained the `gpu` lane and stderr capture, and the suite runner gained the A1 overlay and the part-folder rename (`COPIED_SCRIPTS.json`).
6. **Round-1 deviations 2, 3 and 11** are now accepted interpretations (A1-4), in the CHANGELOG entry.
7. **Moves inside the writable set:**
   - `suite/cpuempty_E/part_2` → `part_2.attempt1_outer_timeout`
   - the two round-1 GH6 compares → `_r1` and `_r1_STOP` names
   - the first dry-run receipts → `/tmp/eng8h_tmp/old_dry/gpu_dry_r1`

## Files written
All paths are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/`.
- **Product:** `tensor_cuda/include/tc/core.h`, `tensor_cuda/src/{kernels.cu, conv.cu, matmul.cu, gemm_apa.cu, ops.cpp, autograd.cpp, apa_sp1_1.cuh, apa_sp2.cuh}`
- **Tests:**
  - edited: `tensor_cuda/tests/{test_bwdf2_fixes.py, test_bwdf1_zero_extent.py, test_eng4_matmul.py, test_eng6_operand_contracts.py}`
  - new: `tensor_cuda/tests/test_eng8h_host_guard.py`, `tensor_cuda/tests/support/eng8h_fakert.c`
- **Scripts:** `scripts/eng8h_{build, tree, launch_census, catalogue, catalogue_eng5, probe, special, gates, gh0_lint, pkg, suite, compare, mutants, gpu_step, gpu_line, gpu_verdict, host_proof, lease_side}.py`
- **Receipts in `artifacts/eng8h/`:**
  - `LEDGER.txt`, `preflight_L01.txt`, `L58_CENSUS.txt`, `L82_GREP_B.txt`, `LAUNCH_CENSUS_B.json`, `LAUNCH_CENSUS_MOVES.json`
  - `COPIED_SCRIPTS.json`, `copied/` (11 diffs)
  - `INTENDED_CHANGES.json`, `MUTANTS.json`, `MUTANT_RESULTS.json`, `mutants/`
  - `GH0_LINT.json`, `GH0_LINT_SELFTEST_B.json`, `GH_CPU_GATES.json`, `GATES_SELFTEST_B_AS_E.json`
  - `GH6_CPU99_COMPARE.json`, `GH6_CPUEMPTY_COMPARE.json`, `GH6_CPU99_COMPARE_r1.json`, `GH6_CPUEMPTY_COMPARE_r1_STOP.json`, `RH6_OBSERVED_EMPTY_COMPARE.json`
  - `probe/`, `suite/` (series `cpu99_B`, `cpu99_B_r2`, `cpu99_E`, `cpu99_E_r3`, `cpuempty_B`, `cpuempty_E`, `cpuempty_E_r2`, `cpuempty_E_r3`, the empty `gpu_B`/`gpu_E`, and the `TREE_*.json` receipts)
  - `R_H5_CENSUS.json`, `SUCCESSORS_R_H2.json`, `OPERAND_CENSUS.txt`, `OPERAND_CENSUS_A1_ENG6.json`
  - `GPU_LINES.json`, `gpu_dry/` (58), the empty `gpu/`, `HOST_PROOF.json`, `LEASE_SIDE.json`, `LEASE_SIDE_gpu_E_01_attempt1_floor_STOPPED.txt`
  - `source.diff`, `test_change.diff`, `build/` (`BUILD_B`, `BUILD_E1`, `BUILD_E` and logs)
- **Builds:** `tensor_cuda/build-eng8h/{B, E1, E}`
- **Logs:** `logs/eng8h_suite_*.log`
- **Scratch in /tmp:**
  - `/tmp/eng8h_{src_B, src_E1, src_E, tmp, shim, trial, pt, tree_B, tree_E, tree_E_r1, tree_E_r2, mut, gpu_shim, gpu_tmp}`
  - The staged GPU lines need `/tmp/eng8h_tree_{B,E}`; preflight rebuilds them if missing.
  - The `/tmp/eng8h_mut` builds (275 MB) are not needed by any line.

## Prior art
- **Guard rule:** PyTorch ATen device checks (TensorIterator / `check_same_device`) — refuse before the device step and name the operand. Unverified; lead to check "ATen TensorIterator check_same_device". Ours: the guard sits directly before each call that receives tensor storage, and empty operands are not checked. No prior art known to me for making "never refuses a no-CUDA call" hold by placement.
- **Runtime behaviour relied on:** NVIDIA HMM documentation.
- **Stand-in, cuBLAS stand-ins and counters:** LD_PRELOAD interposition (ENG3/ENG5 counters, the S0/ENG8-A stand-in, this repo). LFI, Marinescu and Candea (2009); unverified, lead to check "CUDA runtime mock LD_PRELOAD fake device".
- **Mutants:** mutation testing, DeMillo, Lipton and Sayward (1978).
- **GH0 lint:** grep-style call-site inventories (S0/ENG5, this repo). clang-tidy AST matchers are unverified for this use; lead to check. No prior art known to me for the guard-adjacency rule.
- **Lease side:** bubblewrap namespaces.
- **Probe, suite, GPU-line and gate scripts:** ENG5/ENG8-A copies, per `COPIED_SCRIPTS.json`. Otherwise no prior art known to me.

## Lead notes

- **Checked on disk:**
  - Build B `3521b5d0…`, E1 `c22c852b…` and E `bfb67d16…`.
  - The working-tree product diff hashes to `source.diff` (`44cb8fde…`), unchanged since round 1.
  - `GH6_CPU99_COMPARE.json` and `GH6_CPUEMPTY_COMPARE.json`: verdict PASS, 17 differences each, all new IDs, none unexpected.
  - `GH_CPU_GATES.json`: GH1 to GH4 PASS.
  - `MUTANT_RESULTS.json`: mH1 to mH6 KILLED.
  - `GPU_LINES.json` `6c38a178…`, 58 lines.
- **The R-H6 re-take followed A1-2:** 22 IDs, all in G's refusal class at B's host-launch step, registered before the edit.
- **GPU:** 58 lines, about 7.8 h worst case (2 case lines, then 28 E shards and 28 B shards). They need a GRM block of their own, beside ENG8-A's T21b. B's GPU series is interlocked behind E's.
- **Next:** a cross-model review. The diff spans 9 engine files plus the LD_PRELOAD stand-in tests, so it goes to Gemini via agy, one seat per five-hour window.
