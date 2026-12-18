# ENG8H-F3 seat report, round 2 under Amendment 1 (Claude Opus 5.5 Agent seat): report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order orders/ENG8H_F3_REV3_FIXES.md (31e286188) with orders/ENG8H_F3_A1_LINT_XENT.md (1f0955ac3)).

# ENG8H-F3 seat report, round 2 under Amendment 1 (Claude Opus 5.5 Agent seat)

**The seat's part passes on Build H2.** GHH0 to GHH4, GHH6 and GHH7 pass, and GHH5 is restaged for H2 with clean dry runs. The round is not ACCEPTED until you run the 8 GPU lines.

Amendment 1 fixed both reds from round 1:
- **GHH2 (A1-1):** the lint's allowlist now carries F3's lines. All lint rows give G's results on H2's own tree.
- **GHH3 (A1-2):** cross_entropy with CUDA logits and an empty host onehot is now refused before any CUDA call. The message is still G's.

One call for you: A1-1 says to add rows for "exactly the F3 product lines the seat listed". A1-2 then added 11 new lines in `ops.cpp`. I gave those lines allowlist rows too, under ruling `ENG8H-F3_A1-2_xent_late_host_out`. Without them, the lint would fail on H2 again. Every row is still for an F3 line; please confirm that reading.

## Gates (H2 unless noted)
| Gate | Verdict | Receipt |
|---|---|---|
| GHH0 | **PASS** (on Build G, unchanged from round 1): R3-01, R3-02 and R3-06 reproduced | `GHH0_REPRO.json` |
| GHH1 | **PASS**: 28 rows (round 1's 18, plus 4 A1-2 class rows and 6 controls) | `GHH1_ROWS_H2.json` |
| GHH2 | **PASS**: GHG1's 51 engine rows equal G's; F2's 4 lint cases on H2's own tree match G's verdict and failure list exactly; F3's lint rows hold as ruled | `GHH2_COMPARE_H2.json` (registered first: `GHH2_EXPECTED_A1.json`, 17:21:49) |
| GHH3 | **PASS**: every row has its full ordered sequence; no storage refusal comes after a work call | `MULTI_CALL_CENSUS_H2.json` |
| GHH4 | **PASS** in both lanes: 12 registered differences each, 0 unexpected | `GHH4_CPU{99,EMPTY}_COMPARE_H2.json` |
| GHH5 | **STAGED**: 8 lines, every dry run exits 78 | `GPU_LINES_H2.json`, `gpu_dry_H2/` |
| GHH6 | **PASS**: mHH1, mHH2, mHH3 and mHH4 all killed, each with its marker | `MUTANT_RESULTS_H2.json` (registered first: `MUTANTS_H2.json`, 17:29:15) |
| GHH7 | **PASS**: all 422 files written since the base order commit are in the writable set. The only other new file is your committed `orders/ENG8H_F3_A1_LINT_XENT.md`. HEAD is 1f0955ac3. | `GHH7_SCOPE_H2.json` |

Build H's receipts are kept unchanged (round 1: GHH2 FAIL, GHH3 FAIL, the rest as reported).

## Diff summary per ruling
Product changes against the order commit: 4 files, +22/−3 (`source_H2.diff`, sha256 c69522ba…).

| Ruling | Change |
|---|---|
| R-HH1 | `kernels.cu`: the rewind sets `valid_rows = std::min(restore.saved, S − append_rows)`. R-HG1's restore on an exception stays. |
| R-HH2 (A1-3: accepted as implemented) | New field `Variable::parent_active` records, at `from_op`, whether each parent required grad when the edge was built. Backward's DFS follows an edge only if it was active then and the parent requires grad now. The parent list is unchanged, so R-HG5's snapshot still reaches frozen parents. |
| R-HH3, R-HH4 | Ruled; no code change. |
| R-HH6 | Lint `diff_body()` reads the hunk-header line counts, so only file headers are skipped. `added_lines_with_lines` and the new `removed_lines` use it. |
| R-HH7 | One assertion in `test_f1_refused_profile_keeps_the_workspace`, registered first in `R_HH7_REGISTRATION.json`. |
| **A1-1** | Lint allowlist: 20 keys covering 21 lines.<br>• R-HH1: 1 line.<br>• R-HH2: 8 lines.<br>• A1-2: 12 lines (11 keys; `}` counts 2).<br>Each row carries file, function, count, and the removed line it replaces, if any. F2's now-unused `Tensor::from_op` row is removed. Lint sha256 is 587a34c2… before and 2510b529… after; the diff is `A1_1_allowlist.diff` (sha256 e7e804b7…). GH0 lint on H2's tree: PASS; the statement rule is unchanged (145 guarded, 201 launches). |
| **A1-2** | `ops.cpp`, `cross_entropy` only (`A1_2_ops.diff`, sha256 0ad45cfd…). When the logits are CUDA and the onehot is an empty host tensor:<br>• first, `ew_binary`'s own validation runs on the empty onehot against the logits as a probe. It allocates only an empty host output and makes no CUDA call.<br>• if the probe passes, a `DeferredStorageCheck` on a one-element host reduction output is armed. It refuses at the path's first `require_cuda_storage` call, so every check that runs before the first CUDA call still comes first.<br>• if the probe fails, the path is G's and so is the error (broadcast or dtype). |
| R-HH8 | No message changes. Result changes are only R-HH1's and R-HH2's corrections, plus A1-2's earlier placement of a refusal G already raised. |

**A1-2 message choice:** G's message, `reduce: out must be a CUDA tensor (got host storage)`. Registered in `A1_2_MESSAGE_CHOICE.json` at 17:21:49, before any after-run.

Tests: `test_change_H2.diff` (sha256 3350c7fd…), with 1 removed line (R-HH7's). There are 11 new IDs:
- 5 stand-in rows for R-HH1 and R-HH2;
- 2 GPU-lane rows for R-HH1;
- 4 A1-2 rows: three class rows (refused, no work) and one broadcast-error control.

Full lint diff: `lint_change_H2.diff` (sha256 375a95a4…).

## Module sha256
| Build | sha256 |
|---|---|
| B | 3521b5d0e9dc40a59071ee635321e6d58ad0af464678a25e7ad37d020473e6f7 |
| E | bfb67d16f9b7c09d0b9ca6b44f13bf229415e542ce561a8176e42d09e5724dd6 |
| F | 6a849045bfd09b7f11f415506a5668a0633c741af62b628116ea3489ce33adef |
| G | 850df7abb2e482276a22b1a3b04d9e8ed30c5884da317e8991b79a75c38c0281 |
| H (round 1, kept) | d4b7e7578feaa26b8bb510d96181ba77b1097552fc598a569d4eb661ed1cd7d5 |
| **H2** | **cbcc2b7f6364f86a96f412273ce41eb7779a683d388dfc6af182523829f5f42c** (source map d4c0a825e1ea55156d27d544d4756c720721c6a450253d8ceae4320a37e9cd79) |
| H mutants (round 1) | mHH1 6d48892f…, mHH2 8d8fa9be… |
| H2 mutants | mHH1 232b46ae53aa48c4e70438c42cb6383f226adc4eb0cbb83d2acf580446069d06<br>mHH2 f72880c12fc9956d445628064e39923546ab8d37b7e6e30eb6f3b3994450e688<br>mHH4 96a84cb2cf60b5d919c0ee38de3b0ad89dcb5afa9976b33fd953021bb787ac2a |

## GHH0 reproduction receipts (Build G, before any edit)
Receipts: `repro/ROWS_G.json`, `repro/LINT_R3_06_G.json`.
- **R3-01:** the review's input is served.
  - valid_rows goes **0 → 1**.
  - The next call packs `row0 1, nrows 1`; a fresh workspace packs `row0 0, nrows 2`.
- **R3-02:**
  - Thaw case: the second backward returns `ok`, and x.grad goes **None → [1.0]**.
  - Consumed case: `RuntimeError attach_vjp(old): callback already consumed`.
- **R3-06:** G's parser returns `[]` for `+++v->data.offset;`. A tree with that stray line PASSes G's lint.
- **A1-2 class on G** (`repro/ROWS_G_A1.json`): refused `reduce: out …` after two pool-attribute calls and three launches (`reduce_kernel`, `reduce_kernel`, `unary_kernel`).

## Census (`MULTI_CALL_CENSUS_H2.json`)
- **Catalogue and F2 path rows:**
  - 46 catalogue multi-call entries; their all-CUDA sequences equal G's.
  - F2's 33 path variants equal G's.
  - Catalogue sequences, all CUDA and every mixed mode, are identical on G, H and H2 (689 rows each).
- **REV3's three sequences:**
  - Profiler with an up-to-date workspace, append_rows 0 and split-K: `stats_splitk > stats_reduce > split > merge`.
  - cross_entropy [2,1], all CUDA: 11 launches.
  - Variant b in FP16: `memset, memset, bk1, cast, cast`.

  Every host placement in all three is refused with no work.
- **Sweep:** 155 configurations, including 13 cross_entropy logits/onehot shape pairs and a dtype mismatch, plus 568 rows with one operand on the host.
  - 49 distinct all-CUDA work sequences, 35 of them not in F2's census.
  - G against H2 (`census/SWEEP_G_A1_vs_H2.json`): **no outcome or message differs in any of the 723 rows.**
  - Sequences differ only in:
    - the 10 A1-2 class rows: [2,0], [2,1]×[1,0], [0]×[0], [1,0]×[1,0] and [3,0]×[1,0], each in FP32 and FP16, now with no work;
    - R-HH2's op-edge thaw row.
  - Pack ranges differ only in R-HH1's 6 reset profiler configurations.

## GHH1 rows (H2)
- **R-HH1, the review input:** valid_rows 0 → 0. The next call packs `row0 0, nrows 2`, equal to a fresh workspace.
- **R-HH1, reset then profiled with rows:** both packs are `row0 0, nrows 2`.
- **R-HH1, partial workspace:** both packs are `row0 1, nrows 2`.
- **R-HH1, up-to-date controls:** stage times and valid_rows equal G's.
- **R-HH2:**
  - Thaw: x.grad stays None and p.grad is unchanged.
  - The consumed VJP is not called.
  - The op edge built frozen is not traversed.
  - The 3 controls equal G.
- **R-HH6:** 4 parser rows PASS. On H2's tree the stray line FAILs and the control PASSes.
- **A1-2 class rows:** 2x0 FP32, 2x0 FP16, rank-1 empty, and 2x1×1x0 are each refused with G's message, no launch and no work.
- **A1-2 controls:** 0x3, the broadcast error, the dtype mismatch, rank-0 logits, a non-empty host onehot, and all-CUDA 2x0 are each equal to G (outcome, type, message and sequence).

## GHH4 per-ID result and intended changes (H2)
| Lane | G (passed / failed / skipped) | H2 (passed / failed / skipped) | Differences | Unexpected |
|---|---|---|---|---|
| 99 | 3137 / 2452 / 780 | 3147 / 2451 / 782 | 12 | 0 |
| empty | 3450 / 2248 / 671 | 3460 / 2247 / 673 | 12 | 0 |

Both lanes have the same single collection error (`test_selector_accuracy.py`) and no tree writes.

`INTENDED_CHANGES.json` registrations:
- **H's entries:** written 16:14:52. A byte copy is kept as `INTENDED_CHANGES_H.json`.
  - 5 stand-in IDs → passed;
  - 2 GPU-lane IDs → skipped;
  - R-HH7's row: failed → passed;
  - GPU-lane entries for F (T22) against H2: F2's 15 IDs and the 5 F3 stand-in IDs skip; the 2 GPU rows must pass.
- **A1 entries:** written 18:01:47, before the H2 gate.
  - the 4 A1-2 IDs → passed in lanes 99 and empty;
  - the same 4 → skipped in the GPU lane.

## Mutant table (H2; `MUTANTS_H2.json` registered 17:29:15 UTC, before any mutant)
| Mutant | Killing row | Observed on the mutant | Result |
|---|---|---|---|
| mHH1: the rewind assigns S − append_rows | R3-01 review row | valid_rows 0 → 1; next call packs row0 1 | KILLED, marker present |
| mHH2: traversal by the current flag | R3-02 thaw and consumed rows | x receives [1.0]; "callback already consumed" | KILLED, marker present |
| mHH3: the parser drops `+++` lines | R-HH6 parser and tree rows (H2's tree) | `[]`; the stray line PASSes | KILLED, marker present |
| mHH4: A1-2's check removed | A1-2 [2,0] rows, FP32 and FP16 | three launches before `reduce: out …` | KILLED, marker present |

## Staged GPU lines for H2 (`GPU_LINES_H2.json`)
| Line | --min / timeout | Dry-run exit | Budget ≥ min | Governor or lease record |
|---|---|---|---|---|
| gh5_H2 | 180 / 300 s | 78 | yes | none |
| cost_FH2 | 180 / 300 s | 78 | yes | none |
| gpu_H2_01 … gpu_H2_06 | 480 / 500 s each | 78 each | yes (540 ≥ 480) | none |

- **Host proof** (`HOST_PROOF_H2.json`):
  - GH5's 21 stand-in rows pass on H2 and on G, and the verdict self-test passes.
  - The cost child produces a record in all 6 runs (F and H2 interleaved).
  - The GPU rows' call chain runs on H2; valid_rows after the profile is 0 / 4.
  - Their assertions on constructed results: the fresh-equal case PASSes, and the 4 failing variants each FAIL.
  - The compare self-test gives PASS / FAIL.
- **Lease side** (`LEASE_SIDE_H2.json`): all 8 paths exit 0 under bwrap with no NVIDIA device nodes.
- **After the lines run:**
  1. `python3 -B -P scripts/eng8hf3_h2_gpu_verdict.py`
  2. `python3 -B -P scripts/eng8hf3_compare.py artifacts/eng8h_f1/suite/gpu_F artifacts/eng8h_f3/suite/gpu_H2 artifacts/eng8h_f3/GHH5_GPU_COMPARE_H2.json --gate --lane gpu`
- **Superseded:** round 1's H lines (`GPU_LINES.json`) are superseded by H2's. Do not run them.

## CHANGELOG entry
```
## 2026-12-15 — ENG8H-F3 (orders/ENG8H_F3_REV3_FIXES.md; Amendment 1 orders/ENG8H_F3_A1_LINT_XENT.md), commit:
- apa_selective_attention_int4_profile: each rewind sets valid_rows to min(its value at the call's entry,
  S - append_rows), so a profile call never marks valid a row it did not pack during the call; R-HG1's restore on an
  exception stays (R-HH1; ENG8H-REV3 R3-01).
- Variable::parent_active (autograd.h) records, per parent edge, whether the parent required grad when the edge was
  built (Tensor::from_op, which attach_vjp uses); Tensor::backward follows an edge only if it was active then and the
  parent requires grad now. A parent re-enabled after its edge was built receives nothing through that edge, and a
  consumed attach_vjp node reached only through such an edge is not called. Frozen parents stay in the parent list
  for R-HG5's snapshot (R-HH2; R3-02; A1-3: traversal only. Op closures accumulating into an operand frozen when the
  op ran are the separate item ENG-FROZEN-ACCUM).
- cross_entropy: with CUDA logits and an empty host onehot whose product with the logits passes ew_binary's
  validation, the refusal "reduce: out must be a CUDA tensor (got host storage)" (Build G's message) now comes at the
  path's first guarded CUDA call instead of after the log-softmax launches; no other input changes outcome (A1-2).
- R-HH3 (R3-03), ruled, no code change: R-HG5's rollback covers the engine's own writes during backward (accumulation
  and replacement of .grad, clearing intermediates); an in-place write that a user's VJP callback makes to a tensor it
  holds (for example x.grad.fill_(7)) is the callback's own action and is not rolled back.
- R-HH4 (R3-04), ruled, no code change: an output allocation before the refusal matches Build B; the allocator's
  error for a 64 GiB dk is accepted under R-HG3.
- scripts/eng8h_gh0_lint.py: the diff parser reads hunk-header line counts, so only file-header lines are headers; an
  added line whose text starts with "++" (and a removed line starting with "--") is checked like any other (R-HH6;
  R3-06). The allowlist gains F3's product lines (R-HH1, R-HH2, A1-2) by file, function, count and replaced line, and
  F2's from_op row that F3 made unused is removed (A1-1).
- Tests: test_eng8h_host_guard.py gains 11 F3 IDs (5 stand-in rows for R-HH1/R-HH2; 2 GPU-lane rows comparing a
  reset-then-profiled workspace's output with a fresh workspace's, bitwise; 4 cross_entropy rows for A1-2);
  test_f1_refused_profile_keeps_the_workspace is rebased to assert that a refused or failed profile call leaves
  valid_rows unchanged (R-HH7; ENG8H-TODO1).
```

## Deviations
1. **A1-2's allowlist rows** (see the call for you at the top).
2. **A1-2 uses a one-element host array as the deferred operand.** `require_cuda_storage` skips empty operands, so the empty onehot itself cannot trigger the refusal. The array stands for the host reduction output G refuses, and it keeps G's message. The `ew_binary` probe is wrapped in a try/catch that swallows its exception. A failing probe leaves G's path, so the same exception is raised later by the real `mul`, at G's place (verified by the broadcast and dtype controls).
3. **Round-1 deviations stand.** Round 1's report is filed at `REPORT_r1_RED.md`. They include:
   - GHH2's unregistered lint row on H (now superseded by A1-1);
   - the GPU rows' own geometry;
   - all 6 suite shards run on the lease side;
   - the L56 slips.
4. **New L56 slips, each re-run:**
   - (a) The scope script flagged the H2 build directory (named by A1-4) and your amendment order file. Both are now named in the receipt.
   - (a) Round 1's lease-side orphan did not recur; every H2 shard ran under a 590 s outer bound.
5. **Copied scripts for H2.** `scripts/eng8hf3_h2_*.py` are literal copies of the H scripts with lines, arms and receipt names changed; diffs are in `copied/`. Their docstring bodies still describe H; the header line says so.
6. **GHH0 was not re-run.** It is the reproduction on G, which A1 does not change. G's A1-2 rows were taken separately (`repro/ROWS_G_A1.json`) as the reference for GHH1's controls.

## Files written
All paths below are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/`.
- **Product:** `tensor_cuda/src/{kernels.cu, autograd.cpp, ops.cpp}`, `tensor_cuda/include/tc/autograd.h`
- **Test:** `tensor_cuda/tests/test_eng8h_host_guard.py`
- **Lint:** `scripts/eng8h_gh0_lint.py`
- **Scripts:**
  - `scripts/eng8hf3_{rows, lint_rows, gates, ghh2, mutants, census, seqprobe, build, suite, compare, gpu_step, gpu_line, gpu_verdict, host_proof, lease_side, operand_census, scope}.py`
  - `scripts/eng8hf3_h2_{gpu_step, gpu_line, gpu_verdict, lease_side, host_proof}.py`
- **Receipts in `artifacts/eng8h_f3/`:**
  - **Round 1 (kept):** LEDGER.txt (both rounds), preflight_L01.txt, L58_CENSUS.txt, repro/, GHH0_REPRO.json, ROWS_H.json, LINT_ROWS_H*.json, GHH1_ROWS.json, GHH1_SELFTEST_G_AS_H.json, GHH2_EXPECTED.json, GHH2_COMPARE.json, ghh2/, census/, MULTI_CALL_CENSUS.json, R_HH7_REGISTRATION.json, INTENDED_CHANGES_H.json, GHH4_CPU{99,EMPTY}_{OBSERVED,COMPARE}.json, suite/, MUTANTS.json, MUTANT_RESULTS.json, mutants/, GPU_LINES.json, gpu_dry/, HOST_PROOF.json, LEASE_SIDE.json, GH0_LINT_H.json, OPERAND_CENSUS_F3.json, GHH7_SCOPE.json, source_H.diff, test_change_H.diff, lint_change_H.diff, build/, copied/
  - **Amendment 1:**
    - registrations and diffs: A1_2_MESSAGE_CHOICE.json, GHH2_EXPECTED_A1.json, A1_1_allowlist.diff, A1_2_ops.diff
    - H2 gate receipts: ROWS_H2.json, LINT_ROWS_H2.json, GH0_LINT_H2.json, GHH1_ROWS_H2.json, GHH2_COMPARE_H2.json, MULTI_CALL_CENSUS_H2.json, GHH4_CPU{99,EMPTY}_{OBSERVED,COMPARE}_H2.json, MUTANTS_H2.json, MUTANT_RESULTS_H2.json, GHH7_SCOPE_H2.json
    - GPU staging: GPU_LINES_H2.json, gpu_dry_H2/, HOST_PROOF_H2.json, LEASE_SIDE_H2.json
    - other: INTENDED_CHANGES.json (A1 entries appended), OPERAND_CENSUS_F3_H2.json, source_H2.diff, test_change_H2.diff, lint_change_H2.diff
    - directories: ghh2/F2ROWS_H2.json, ghh2/F2LINT_H2_*.json, census/{SEQ_H2, SWEEP_H2, SWEEP_G_A1, SWEEP_G_A1_vs_H2}.json, census/xent_2x0/, mutants_H2/, suite/{cpu99_H2, cpuempty_H2}/, build/BUILD_H2.json
  - **Empty directories** made by the lease-side runs: `gpu/`, `suite/gpu_H/`, `suite/gpu_H2/`.
- **Builds:** `tensor_cuda/build-eng8h/H/`, `tensor_cuda/build-eng8h/H2/`
- **Logs:** `logs/eng8hf3_*`
- **Scratch in /tmp:** `/tmp/eng8hf3_{tree_H, tree_H2, src_H, src_H2, mut, pt, lint, scratch, shim, tmp, gpu_shim, gpu_tmp}`. Nothing was deleted, except my two git-ignored `.pyc` files (round 1, Python-cache exemption). The gpu_H2 lines need `/tmp/eng8hf3_tree_H2`.

## Prior art
- **Scope guards and RAII** (Stroustrup; Alexandrescu and Marginean, 2000), and **exception safety** (Abrahams, 1998). Taken: R-HG1's restore, kept; and A1-2's reuse of `DeferredStorageCheck`. Mine: A1-2's class and its validation probe; no prior art known to me for those.
- **R-HH1's rule, min(entry value, S − append_rows):** no prior art known to me.
- **R-HH2, edge activity fixed at construction:** PyTorch autograd fixes a node's next edges at forward (`collect_next_edges`). Taken: the edge set is decided at construction. Mine: the per-edge flag beside R-HG5's snapshot. Unverified; lead to check "PyTorch collect_next_edges".
- **R-HH6:** unified-diff hunk-header line counts (GNU diffutils).
- **A1-1, allowlist by file, function and count:** F2's R-HG7 table extended; no other prior art known to me beyond AST-matcher lints such as clang-tidy (unverified for this use).
- **Mutation testing** (DeMillo, Lipton and Sayward, 1978).
- **Call tracing:** LD_PRELOAD interposition (ltrace-style) and CUDA's `__cudaRegisterFunction` registration. Unverified; lead to check "__cudaRegisterFunction hostFun deviceName".
- **Census sweep:** one-factor input sweeps as in all-pairs test design. Unverified; lead to check "all-pairs testing".
- **PyTorch c10's device checks and pybind11's `error_already_set`:** not used by this round's changes.
