# ENG8-H r1 (STOP at GH6): report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order c3b3c3741).

# ENG8-H report: RED. I stopped at a GH6 failure, after GH0–GH4 passed

**Verdict.** GH0, GH1, GH2, GH3, GH4 and GH10 pass. GH6 fails in the empty lane (`CUDA_VISIBLE_DEVICES` empty), which is the only lane where the R-H6 tests run: 24 unexpected per-ID differences. The same compare passes in lane 99. L56 puts a gate FAIL on the STOP list, so I stopped there.

Not done after the STOP: no mutant was built or run (only `MUTANTS.json` is registered). GH5, GH7 and GH9 are not staged, and there are no dry runs, `HOST_PROOF.json` or `LEASE_SIDE.json`. Time used: 20:03 to 22:25 EST, of the 16-hour ceiling.

The two causes, both mine:
- **(a) A defect in my R-H6 test edit.** The rebased `verdict()` in `test_bwdf2_fixes.py` matches the guard's primitive name exactly. Build B's check is a prefix match: "CUDA error at reduce" also accepts "CUDA error at reduce_lastdim". So `test_bwdf4_hardening.py::test_cpu_g1_row[h1c-mean-rank1]` and `[h1c-mean-rank2]` fail on E with "reduce_lastdim: a must be a CUDA tensor (got host storage)". I did not re-run the rebased files against E before the after-run.
- **(b) An incomplete R-H6 re-take.** `test_eng6_operand_contracts.py::test_g1_admitted_unchanged[...]` (22 IDs) compares E with ENG6's recorded Build B rows. Those "admitted" rows are host launches recorded as "CUDA error at <op>: no CUDA-capable device", which is R-H6's class. The file is not in R-H6's list, and my collection covered only the listed files, so it was never registered.

**Minimal fixes (stated, not implemented):**
- In the verdict, match the primitive by prefix, the way Build B's check does: `re.escape(op) + r"\w*: \S+ must be a CUDA tensor \(got host storage\)"`.
- Rebase the 22 admitted rows of `test_eng6_operand_contracts.py` to accept G's refusal at the same step. This needs your ruling to add the file to R-H6, and a registration in `INTENDED_CHANGES.json`.
- Before the next after-run, re-take the R-H6 class by running the whole empty-lane suite on E.

**How I read the lane (for your ruling).** GH6 names no lane. ENG8-A gated lane 99 and treated the empty lane as supplementary. Under that reading GH6 passes and the STOP was not required. I treated the empty lane as gated because the R-H6 rebases are only exercised there.

## Gates
- **GH0: PASS** (`GH0_LINT.json`).
  - 145 statements guarded: 126 launches, 12 tensor copies/fills, 5 cuBLAS/cuBLASLt GEMMs and 2 cub scans.
  - 2 hand-mapped: `ops.cpp:736,743` `BackwardGemm::run` receives raw pointers. Its one caller, `matmul_backward`, guards a, b and out directly before `.run(...)`.
  - 7 copies of engine-internal buffers that are not tensor storage (embedding index record, `g_refine_dev`).
  - 92 excluded by the order (75 launches, 17 copies in `apa_spo/*.cuh`, paint, terrain, dda).
  - 0 guards inside a launch argument list.
  - Diff lint: every added line is a guard (122 new lines, 19 inserted into existing one-line statements), the helper (8 definition lines, 2 declaration lines), or one of 3 listed declaration changes (Deviation 2).
  - Self-test: the same lint on Build B's tree fails all 145 statements and both hand maps (`GH0_LINT_SELFTEST_B.json`).
- **GH1: PASS** (`GH_CPU_GATES.json`).
  - 123 compute entries raise G's refusal with 0 launch, copy, fill and cuBLAS calls.
  - 70 NO/HOST/REF rows are equal to B in outcome, message, per-function counts and result.
  - The 2 survey-known static-only entries are held to B, because B makes no work call on them:
    - `_apa_int4_profile_stages`: "APAMQ-DF1 cudaEventCreate failed" with no device. Under the stand-in, E refuses it with "apa_selective_int4_pack: k must be a CUDA tensor (got host storage)" and 0 work calls.
    - `apa_selective_attention_int4_workspace`: no all-host call reaches any CUDA call on any build. `workspace=None` is refused by the binding; a CUDA workspace with host q is refused by B's own device check. So "125 refuse" cannot literally hold for this entry. I recorded this as a registered case (L35) rather than a RED.
  - Self-test with B in E's place fails 123 rows.
- **GH2: PASS.**
  - 201 mixed rows: E refuses naming that operand, through a hand alias table where the primitive's parameter name differs, while B recorded the launch.
  - 31 rows: Build B's own pre-existing refusal, which E equals exactly.
  - 232 follow-up rows: after each guard refusal, the all-CUDA-labelled call succeeds and push/pop counts balance (0 failures).
  - Self-test with B in E's place fails 199 rows.
- **GH3: PASS.**
  - 2486 empty-mode rows across both lanes in which B made no work call; all equal to B (outcome, exception type, message, counts, result sha256).
  - The named rows are equal to B: REV3 F02 zero-trip rank row `rev3f02_s0`, and REV1 F02 empty-zeros sentinel for `int4_linear_fused`, `int4_linear`, `int4_dequant`, `intn_linear_fused`, `intn_linear` and `intn_dequant`. Under the stand-in a launch is not executed, so a CUDA-labelled result's bytes are not compared.
  - For information: 270 rows where B did make work calls; E refuses 133 of them, because a non-empty host operand was received.
- **GH4: PASS.**
  - Every in-place mixed row (adam, radam, adagrad, rmsprop, lion, sgd, axpy_) is refused, and each CUDA-labelled operand's bytes sha256 and revision are unchanged. Each operand was first checked nonzero and non-constant (L19).
  - `accum_host_second`: refused "accumulate_grad: grad must be a CUDA tensor (got host storage)" with 0 CUDA calls, and the grad unchanged.
  - `workspace_q_host`: `valid_rows` stays 8 → 8, with no work call.
  - Contrast: B bumps the revisions on every such row.
- **GH5: NOT STAGED** (stopped).
- **GH6: FAIL.**
  - Lane 99 (`GH6_CPU99_COMPARE.json`): PASS. B 3087 passed / 2451 failed / 780 skipped; E 3104 / 2451 / 780; 17 differences, all new `test_eng8h_host_guard.py` IDs (passed); 0 unexpected.
  - Empty lane (`GH6_CPUEMPTY_COMPARE.json`): FAIL. B 3400 / 2247 / 671; E 3393 / 2271 / 671; 41 differences, of which 17 are intended and 24 unexpected (listed above).
  - Both lanes: the same single collection error (`test_selector_accuracy.py`), and no tree writes.
- **GH7: NOT STAGED** (stopped).
- **GH8: NOT RUN.** `MUTANTS.json` was written at 02:19:32 UTC, before any mutant; no mutant was built.
- **GH9: NOT STAGED** (stopped).
- **GH10: PASS.**
  - Writes went only to the writable set and `/tmp/eng8h_*`.
  - No GPU use: `CUDA_VISIBLE_DEVICES` was 99, or empty for the empty lane.
  - No git writes; nothing deleted. One killed suite part was renamed inside `artifacts/eng8h/suite/`.

## Rulings
- **R-H1:** helper `require_cuda_storage(primitive, {{name, &t}, ...})`, declared in `core.h` and defined in `kernels.cu`. It refuses the first listed operand with `numel() > 0` that is not on CUDA, and skips null operands. It sits as a statement directly before every launch, cuBLAS, cub, copy and fill. Where a launch is conditional, the guard repeats the launch's own condition. In `TC_WHERE_LAUNCH` it sits inside the macro body. The guard is never in an argument list. Evidence: GH0, GH1, GH2.
- **R-H2:** empty operands are not checked. Evidence: GH3. Successors are in `SUCCESSORS_R_H2.json`.
- **R-H3:** there are no cross-device checks.
- **R-H4:** the message is "<primitive>: <operand> must be a CUDA tensor (got host storage)". The primitive name is the launch's own `cuda_check_last` name, so it matches Build B's "CUDA error at <primitive>".
- **R-H5:** hoists in `axpy_`, `Variable::accumulate_grad` and the int4 workspace append. The census is below.
- **R-H6:** three test files edited. `test_bwdf1_copy_ops.py` was not changed, because its rows use only empty operands. The edit is defective, and the re-take was incomplete (GH6).
- **R-H7:** cuBLAS sites are guarded: `matmul.cu` forward, `gemm_apa.cu` cuBLASLt and the BF16 GEMM, and `ops.cpp` backward (hand-mapped). Copy sites are guarded too.
- **R-H8:** the stand-in copy is `tests/support/eng8h_fakert.c`, with cuBLAS stand-ins added. Only Build B ran with host operands, and only on the CPU under the stand-in.
- **R-H9:** not staged.

**R-H5 census** (`R_H5_CENSUS.json`):
- `axpy_`: hoist over {param, other} before `ew_scalar`.
- `accumulate_grad`: hoist over {grad, g}, only when grad is defined and non-empty.
- int4 workspace branch of `apa_selective_attention_int4_impl`: hoist over {q, k, v, `workspace.codes`, `workspace.scales`} before the append.
- The six optimizers and `scale_` each have one launch, so the guard at that launch is the union check.
- `fill_` and `write_rows` are already class REF.

## Diff summary
- **Product:** 9 files, +154/−22 (`source.diff`, sha256 44cb8fde…). Files: `core.h`, `kernels.cu`, `conv.cu`, `matmul.cu`, `gemm_apa.cu`, `ops.cpp`, `autograd.cpp`, plus `apa_sp1_1.cuh` and `apa_sp2.cuh`.
  - The last two are outside the first six. They are included into `kernels.cu` and hold 6 launch statements that GH0 requires guarded.
- **Tests** (`test_change.diff`, c993016c…):
  - 3 edited: `test_bwdf2_fixes.py` +7/−2, `test_bwdf1_zero_extent.py` +2/−1, `test_eng4_matmul.py` +2/−1.
  - New: `test_eng8h_host_guard.py` (219 lines) and `support/eng8h_fakert.c` (189 lines).
- **Role counts (L90):** product 9, test 5, harness 12 scripts plus the stand-in.

## Module sha256
- **B:** 3521b5d0e9dc40a59071ee635321e6d58ad0af464678a25e7ad37d020473e6f7 (source map 5b2f0f33…cb3a)
- **E1 (trial):** c22c852b0c38e5762f35cad2df708137ddb45fa7df45d4a4f8ff533b24fa2ee1 (source map 68b0187b…1234)
- **E:** bfb67d16f9b7c09d0b9ca6b44f13bf229415e542ce561a8176e42d09e5724dd6 (source map 68b0187b…1234, equal to E1)

## Mutant table
| Mutant | Registered killing row | Result |
|---|---|---|
| mH1 | GH1 `T.relu`, work calls 0 | NOT RUN |
| mH2 | GH2 `C.add` mixed:1, refused naming b | NOT RUN |
| mH3 | GH1 `T.relu`, no launch before the refusal | NOT RUN |
| mH4 | GH3 `rev3f02_s0` equal to B | NOT RUN |
| mH5 | GH4 `adam_step` mixed rows (bytes and revisions) | NOT RUN |
| mH6 | GH2 follow-up `T.relu`, call succeeds and push/pop balance | NOT RUN |

## Staged GPU lines
None. All are not staged because of the STOP.

## Successors (R-H2)
These are recorded, not re-measured this round (`SUCCESSORS_R_H2.json`):
- **SUCC-1** (REV3 F01): empty `lse`/`thr` read by the APA backward kernel.
- **SUCC-2** (REV1 F14): `int4_dequant` with all operands empty and output [32,1].
- **SUCC-3** (REV1 F14): permute of a [2,0] tensor with axes [0,0], if duplicate axes are still accepted at this base.
- **SUCC-4:** the 137 empty-operand launches in GH3 are not classified per kernel.
- REV1 F05 is now covered: a non-empty host `sinks` is refused.

## CHANGELOG entry
```
## 2026-12-14 — ENG8-H (orders/ENG8H_HOST_OPERAND_GUARD.md), commit:
- require_cuda_storage(primitive, {{name, &tensor}, ...}) (core.h, kernels.cu): raises "<primitive>: <operand> must be a
  CUDA tensor (got host storage)" for the first listed operand with numel() > 0 not on CUDA (R-H1, R-H4; HOST-COMPUTE-HMM).
- A guard statement directly before every kernel launch, cuBLAS/cuBLASLt GEMM, cub scan and tensor cudaMemcpy/cudaMemset in
  kernels.cu, conv.cu, matmul.cu, gemm_apa.cu, apa_sp1_1.cuh, apa_sp2.cuh, plus matmul_backward's BackwardGemm call (ops.cpp),
  listing every tensor whose storage the call receives; empty operands unchecked (R-H2); packed apa_spo, paint, terrain and
  dda unchanged (already refuse host operands).
- Hoisted union checks before the first CUDA call in axpy_, Variable::accumulate_grad and the int4 workspace append (R-H5).
- mxfp4_linear_launch takes blocks and scales so its guard covers them.
- NDArray::to guards only the device-side operand of its host<->device copy.
- Tests: test_bwdf2_fixes.py verdict, test_bwdf1_zero_extent.py z3 and test_eng4_matmul.py G1 controls accept the refusal
  (R-H6; incomplete, see the ENG8-H report); new tests/test_eng8h_host_guard.py and tests/support/eng8h_fakert.c.
```

## Deviations
1. **R-H6 defect and re-take gap.** These caused the GH6 FAIL, as above.
2. **Non-guard product lines.** `mxfp4_linear_launch` gained `blocks` and `scales` parameters, and its 2 call sites pass them. These are the only non-guard lines. Without them the guard cannot see the tensors behind `blocks_ptr`/`scales_ptr`, and a caller-side guard would refuse B's zero-work calls.
3. **Interpretation of the copy guards.**
   - `NDArray::to` guards only the device side of its H2D/D2H copy. Guarding both sides would refuse every `.to()`.
   - `from_host`, `to_host`, `zeros` and `clone` guard their CUDA-branch operands.
   - Conditional guards repeat the guarded statement's own `if (cond)`.
4. **mH5 premise.** At this base `adam_step` has one launch, so its hoist is its per-launch guard. mH5 is registered as dropping that guard, with GH4's bytes-and-revision assertion. Under the stand-in the bytes half alone cannot see a launch that is not executed.
5. **GH1 accounting** for the two static-only entries, as in the GH1 line.
6. **Accidental background run.** The `cpu99_B_r2` suite ran past the tool's 600 s cap and was moved to the background. I started no other CPU work, read its result at completion, and split every later suite run into budgeted parts.
7. **Slips under L56(a):**
   - `/tmp/eng8h_pt` was missing, so the first `cpu99_B` run had 2008 basetemp errors; re-run as `cpu99_B_r2`.
   - One empty-lane E part hit my own 580 s outer timeout (rc 124); its folder is kept as `part_2.attempt1_outer_timeout`.
8. **Script repairs under L56(b):** `eng8h_special.py` 3 of 3 (accumulation row and counted window). In `eng8h_gates.py`, two rule changes were made before any mutant: GH3 named rows compare host bytes only, and GH2 "equal to B" is admitted only where B raised its own refusal.
9. **Census timing (L118).** `OPERAND_CENSUS.txt` was taken after the after-run. It matches S0: 6 GRM torch `safe_open` sites, and no host engine tensor passed into compute.
10. **Empty lane used.** I ran with `CUDA_VISIBLE_DEVICES` empty because the R-H6 tests skip in lane 99. The GPU is hidden either way.
11. **Behaviour changes on calls that make a CUDA call** (allowed by R-H1):
    - embedding with a host `idx` and CUDA weight is now refused (B launched on host index storage);
    - REV3 F02's S=1 window row with a non-empty host `rank` is now refused.

## Files written
All paths are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/`.
- **Product:** `tensor_cuda/include/tc/core.h`, `tensor_cuda/src/{kernels.cu, conv.cu, matmul.cu, gemm_apa.cu, ops.cpp, autograd.cpp, apa_sp1_1.cuh, apa_sp2.cuh}`
- **Tests:**
  - edited: `tensor_cuda/tests/{test_bwdf2_fixes.py, test_bwdf1_zero_extent.py, test_eng4_matmul.py}`
  - new: `tensor_cuda/tests/test_eng8h_host_guard.py`, `tensor_cuda/tests/support/eng8h_fakert.c`
- **Scripts:** `scripts/eng8h_{build, tree, launch_census, catalogue, catalogue_eng5, probe, special, gates, gh0_lint, pkg, suite, compare}.py`
- **Receipts in `artifacts/eng8h/`:**
  - `LEDGER.txt`, `preflight_L01.txt`, `L58_CENSUS.txt`, `L82_GREP_B.txt`, `LAUNCH_CENSUS_B.json`, `LAUNCH_CENSUS_MOVES.json`
  - `COPIED_SCRIPTS.json` and `copied/*.diff` (8 diffs)
  - `INTENDED_CHANGES.json`, `MUTANTS.json`
  - `GH0_LINT.json`, `GH0_LINT_SELFTEST_B.json`, `GH_CPU_GATES.json`, `GATES_SELFTEST_B_AS_E.json`
  - `GH6_CPU99_COMPARE.json`, `GH6_CPUEMPTY_COMPARE.json`
  - `probe/{B,E}_{hidden,standin,special}.json`, `probe/B_hidden_host.json`
  - `suite/{TREE_B, TREE_E}.json` and the series `cpu99_B`, `cpu99_B_r2`, `cpu99_E`, `cpuempty_B`, `cpuempty_E`
  - `R_H5_CENSUS.json`, `SUCCESSORS_R_H2.json`, `OPERAND_CENSUS.txt`, `source.diff`, `test_change.diff`, `build/`
- **Builds:** `tensor_cuda/build-eng8h/{B, E1, E}` (194 MB, including `pkg/`)
- **Logs:** `logs/eng8h_suite_*.log` (11 files)
- **Scratch left in place:** `/tmp/eng8h_{src_B, src_E1, src_E, tmp, shim, trial, pt, tree_B, tree_E}`

## Prior art
- **Guard rule:** PyTorch ATen device checks (TensorIterator / `check_same_device`) — refuse before the device step and name the operand. Unverified; lead to check "ATen TensorIterator check_same_device". Ours: the placement directly before each call that receives storage, with empty operands unchecked. No prior art known to me for making "never refuses a no-CUDA call" hold by placement.
- **Runtime behaviour relied on:** NVIDIA HMM documentation.
- **Stand-in, cuBLAS stand-ins and counters:** LD_PRELOAD interposition (ENG3/ENG5 counters, the S0/ENG8-A stand-in, this repo). LFI, Marinescu and Candea (2009); unverified, lead to check "CUDA runtime mock LD_PRELOAD fake device".
- **Mutants:** mutation testing, DeMillo, Lipton and Sayward (1978).
- **GH0 lint:** grep-style call-site inventories (S0/ENG5, this repo). clang-tidy AST matchers are unverified for this use; lead to check. No prior art known to me for the guard-adjacency rule.
- **Probe and suite scripts:** ENG5/ENG8-A copies, per `COPIED_SCRIPTS.json`.
- **Gate and comparison scripts:** no prior art known to me.
