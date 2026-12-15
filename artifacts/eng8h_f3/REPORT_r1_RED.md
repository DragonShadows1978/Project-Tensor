# ENG8H-F3 seat report r1, RED (Claude Opus 5.5 Agent seat): report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order orders/ENG8H_F3_REV3_FIXES.md (31e286188)).

# ENG8H-F3 seat report (Claude Opus 5.5 Agent seat)

**RED: the seat's part does not pass.** Two registered gates failed:
- **GHH2 FAIL:** the lint's allowlist does not cover this round's own product lines.
- **GHH3 FAIL:** a cross_entropy refusal arrives after three launches. This predates this round.

Both blocking findings are fixed on Build H, and every other gate passes:
- **R3-01 fixed:** the profiler's rewind never advances.
- **R3-02 fixed:** each edge keeps the activity it had when it was built.
- **GHH0, GHH1, GHH4, GHH6 and GHH7 pass.** GHH5 is staged and its dry runs are clean.

## Gates
- **GHH0: PASS.** R3-01, R3-02 and R3-06 all reproduce on Build G (`artifacts/eng8h_f3/GHH0_REPRO.json`).
- **GHH1: PASS.** 18 rows pass on H (`GHH1_ROWS.json`). The self-test with G in H's place fails every finding row, and the controls pass (`GHH1_SELFTEST_G_AS_H.json`).
- **GHH2: FAIL** (`GHH2_COMPARE.json`; registration `GHH2_EXPECTED.json` at 15:22:36 UTC).
  - Engine rows: all 51 of GHG1's rows give G's results on H. 25 volatile fields are excluded: data_ptr values, and hashes of bytes the stand-in never writes.
  - Lint rows run with H's lint on H's own tree: two differ from G.
    - `control_unchanged`: was registered.
    - `allowlisted_throw_in_backward`: was **not registered**. F2's check wants exactly one failure, and the failure list now also carries F3's lines.
  - The cause is the same for both. F3's product lines are not in the lint's allowlist, and the order limits lint edits to R-HH6.
  - With H's lint on G's tree, all four lint rows give G's results.
- **GHH3: FAIL** (`MULTI_CALL_CENSUS.json`). Every row carries its full ordered sequence. One class fails the "no storage refusal after a work call" rule:
  - Input: CUDA logits [2,0] with an empty host onehot [2,0], in FP32 and FP16.
  - Result: refused `reduce: out must be a CUDA tensor (got host storage)` after `reduce_kernel, reduce_kernel, unary_kernel`.
  - E, F and G behave identically, and Build B served the call (`census/xent_2x0/SWEEP_{B,E,F}.json`).
  - It predates ENG8-H's F rounds and F3 does not touch it. R-HH8 forbids a result change here, so this needs your ruling.
- **GHH4: PASS** in both lanes, with 8 registered differences per lane and 0 unexpected (`GHH4_CPU99_COMPARE.json`, `GHH4_CPUEMPTY_COMPARE.json`).
- **GHH5: STAGED.** 8 lines; each dry run exits 78.
- **GHH6: PASS.** 3 of 3 mutants killed, each with its marker in the killing row's stderr.
- **GHH7: PASS** (`GHH7_SCOPE.json`). 224 files were written since the order commit, all inside the writable set. HEAD is still the order commit. The first run failed on two stray `.pyc` files (Deviation 9).

## Lead decisions needed
1. **GH0 lint allowlist.** The lint's diff rule fails on H on exactly F3's lines (`GH0_LINT_H.json`). The statement rule is unchanged: 145 guarded, 201 launches. These are the allowlist rows the lines would need, as (file, function, normalized line):
   - `kernels.cu`, `apa_selective_attention_int4_profile`: `workspace->valid_rows = std::min(restore.saved, k.shape[2] - profile_append_rows);`, replacing `workspace->valid_rows = k.shape[2] - profile_append_rows;`
   - `autograd.h`, `<type Variable>`: `std::vector<bool> parent_active;`
   - `autograd.cpp`, `Tensor::from_op`:
     - the two prior-art comment lines;
     - `if (p.v) {`
     - `v->parents.push_back(p.v);`, replacing B's `if (p.v && p.v->requires_grad) v->parents.push_back(p.v);` (F2's row `if (p.v) v->parents.push_back(p.v);` is now unused);
     - `v->parent_active.push_back(p.v->requires_grad);`
     - `}`
   - `autograd.cpp`, `Tensor::backward_impl`: `if (p && top.first->parent_active[top.second - 1] && p->requires_grad && !visited.count(p)) {`, replacing `if (p && p->requires_grad && !visited.count(p)) {`
2. **The cross_entropy class under GHH3.** It cannot be fixed inside this order (R-HH8).
3. **How I read "Frozen parents ... receive nothing" (R-HH2).** I implemented it as: backward never traverses an edge that was inactive when built. Op closures still accumulate into an operand that was frozen at construction, for example `a + b` with `a` frozen (R2-08b). That has been the behaviour from Build B through G, and changing it would be a result change R-HH8 forbids. If you meant closures too, that is a separate change across the op closures.

## Diff summary per ruling
Product: 3 files, +10/−3 (`artifacts/eng8h_f3/source_H.diff`, sha256 03e18893…).

| Ruling | Change |
|---|---|
| R-HH1 | `kernels.cu`, inside `rewind_append`: `valid_rows = std::min(restore.saved, S - append_rows)`. `restore.saved` is the value at the call's entry. R-HG1's restore on an exception is unchanged. |
| R-HH2 | `autograd.h`: new field `Variable::parent_active`. `autograd.cpp`: `from_op` records each parent's `requires_grad` beside it. This happens at forward, and at `attach_vjp`, which uses `from_op`. Backward's DFS follows an edge only if it was active when built **and** the parent requires grad now, which is Build F's traversal. The parent list is unchanged, so R-HG5's snapshot still reaches frozen parents. |
| R-HH3, R-HH4 | No code change; ruled. R-HH3 is noted in the CHANGELOG entry. |
| R-HH5 | Census in `MULTI_CALL_CENSUS.json`. |
| R-HH6 | `scripts/eng8h_gh0_lint.py`: new `diff_body()` reads the hunk-header line counts, so only file headers outside a hunk count as headers. `added_lines_with_lines` and a new `removed_lines` both use it, so a removed `--` line is also fixed. `lint_change_H.diff` sha256 bcf5cae9…. |
| R-HH7 | One line of `test_f1_refused_profile_keeps_the_workspace` (line 386): `refused_no_work(...,"apa_int4_profile","q")` becomes `assert rec["call"]["outcome"] == "raised"`. Registered first in `R_HH7_REGISTRATION.json` (15:16:09). |
| Tests | 7 new IDs: 5 stand-in rows and 2 GPU-lane rows. The GPU rows profile a reset workspace, then check its output equals a fresh workspace's bitwise and that a stale workspace's output differs. The only removed line is R-HH7's (`test_change_H.diff`, sha256 4e2ed21b…). |
| R-HH8 | No message changes. The only result changes on G-handled inputs are R-HH1's and R-HH2's corrections. |

## Module sha256
| Build | sha256 |
|---|---|
| B | 3521b5d0e9dc40a59071ee635321e6d58ad0af464678a25e7ad37d020473e6f7 |
| E | bfb67d16f9b7c09d0b9ca6b44f13bf229415e542ce561a8176e42d09e5724dd6 |
| F | 6a849045bfd09b7f11f415506a5668a0633c741af62b628116ea3489ce33adef |
| G | 850df7abb2e482276a22b1a3b04d9e8ed30c5884da317e8991b79a75c38c0281 |
| **H** | **d4b7e7578feaa26b8bb510d96181ba77b1097552fc598a569d4eb661ed1cd7d5** (source map de9cfc862d44b8de9ef5d6a610ec1ab343bd9aa806da63337270d34194c7df5b) |
| mHH1 | 6d48892fb7e4255af1433e5ca8f4b5a9bb484e525c5f826ad40603c4a99dce72 |
| mHH2 | 8d8fa9bea3832b6088ba6a9aa7171d2faeb18dab7e1d78540f2e265ea5d76591 |

## GHH0 reproduction receipts (Build G)
Receipts: `repro/ROWS_G.json`, `repro/LINT_R3_06_G.json`.
- **R3-01.** The review's exact input is served:
  - valid_rows goes **0 → 1**;
  - the next call packs `row0 1, nrows 1`, while a fresh workspace packs `row0 0, nrows 2`.

  New sequence-logging stand-in records the pack range of every pack launch. A partial workspace (entry valid_rows 1, S=3) packs `row0 2` only.
- **R3-02.**
  - Thaw case: the second backward returns `ok`, and x.grad goes **None → [1.0]**, the stale gradient through p.
  - Consumed case: `RuntimeError attach_vjp(old): callback already consumed`.
  - The op-edge variant (a mul built while p was frozen) also leaks x.grad.
- **R3-06.** G's parser returns `[]` for `@@ -201,0 +202 @@\n+++v->data.offset;`. A tree with an unindented `++v->data.offset;` inside `Tensor::backward()` passes G's lint. A removed `--i;` line is also dropped.

## Census (R-HH5, `MULTI_CALL_CENSUS.json`)
- **Catalogue entries.** The 46 multi-call entries are re-taken on H. They are the same names as F2's, with all-CUDA sequences equal to G's, and every storage refusal comes with zero work. Catalogue sequences on G and H, all CUDA and every mixed mode, are identical (689 rows each), and also equal F2's SEQ_G.
- **F2's 33 path variants.** On H, every sequence equals G's.
- **REV3's three sequences, on H and equal to G:**
  - Profiler, up-to-date workspace, append_rows 0, `TC_APA_SELECTIVE_PATH=2` and `TC_APAMQ_DF_V4=1`: `stats_splitk > stats_reduce > split > merge`, no pack. Each of q, k, v on the host is refused `apa_selective_int4 device mismatch` with no work.
  - cross_entropy, CUDA FP32 [2,1]: `reduce, binary, unary, reduce, unary, binary, binary, reduce, reduce_lastdim, scalar, scalar`. A host logits or onehot is refused with no work.
  - Variant b, FP16, D=VD=64: `memset, memset, bk1, cast, cast`. Every operand on the host is refused by `BP-KERNEL-1` with no work.
- **Fresh sweep.** 142 configurations plus 542 one-operand-on-host rows. They cover the profiler (3 env × 3 workspace states × append 0/1 × warmup 0/1 × L 1/0), workspace calls, `apa_selective_bwd` (3 dtypes × rows 1/0), variants (8 × 3 dtypes), cross_entropy (6 shapes × 2 dtypes), accumulate_grad (4 paths × 2 dtypes) and backward edges (attach and op, frozen at build or never, re-enabled or not).
  - 45 distinct all-CUDA work sequences; 32 are not in F2's census: profiler 15, workspace call 6, cross_entropy 5, attach edges 2, op edges 2, a variant 1, empty contribution 1.
  - Differences from G are only R-HH1's pack ranges (6 reset, append-1 profiler configurations) and R-HH2's op-edge thaw configuration.
  - 63 storage refusals in the mixed rows; the only one after work is the cross_entropy [2,0] class above.

## GHH1 rows (Build H)
| Row | Result |
|---|---|
| R-HH1 review input | valid_rows 0 → 0. The next call packs `row0 0, nrows 2`, equal to the fresh workspace; sequence, output summary and valid_rows also equal. PASS |
| R-HH1 reset, profiled with rows (warmup 1, repeats 1) | Both packs `row0 0, nrows 2`, so every row is re-packed; valid_rows 0 → 2. PASS |
| R-HH1 partial (entry 1, S 3, repeats 2) | Both packs `row0 1, nrows 2`; valid_rows 1 → 3. PASS |
| R-HH1 up-to-date (warmup 1, repeats 2) | stage_ms [0, 0, 0, 0] and valid_rows 2 → 2, as G; packs `row0 1, nrows 1` ×3, as G. PASS |
| R-HH1 up-to-date, zero rows | valid_rows 2 → 1, as G. PASS |
| R-HH1 R2-02 input | valid_rows 1 → 1, as G. PASS |
| R-HH2 thaw | x.grad stays None. p.grad is unchanged, same pointer and [1.0]. a gets [1.0]. PASS |
| R-HH2 consumed VJP behind an inactive edge | Backward returns `ok`, the VJP is not called, x.grad is unchanged, a gets [1.0]. PASS |
| R-HH2 op edge built frozen, then re-enabled | x.grad None; p and b receive grads (Build F's traversal). PASS |
| R-HH2 controls (3) | Equal to G. PASS |
| R-HH6 parser (4) | `[[202,"++v->data.offset;"]]`; the indented control; headers then `++i;` gives `[[10,"  x = 2;"],[11,"++i;"]]`; removed `--i;` is kept. PASS |
| R-HH6 tree | The stray `++v->data.offset;` now FAILs, naming `Tensor::backward`; the control passes. PASS |

GHH2 and GHH3 rows are given under Gates.

## GHH4 per-ID result and intended changes
| Lane | G (passed / failed / skipped) | H (passed / failed / skipped) | Differences | Unexpected | Collection error |
|---|---|---|---|---|---|
| 99 | 3137 / 2452 / 780 | 3143 / 2451 / 782 | 8 | 0 | same (`test_selector_accuracy.py`) |
| empty | 3450 / 2248 / 671 | 3456 / 2247 / 673 | 8 | 0 | same |

No tree writes in either lane. `INTENDED_CHANGES.json` was written at 16:14:52 UTC, before the gate:
- **5 new stand-in IDs → passed** (R-HH1, R-HH2). On G, 4 of them fail.
- **2 new GPU-lane IDs → skipped** in the CPU lanes.
- **`test_f1_refused_profile_keeps_the_workspace`: failed → passed** (R-HH7).
- **For the GPU lane (F's T22 run against H):** F2's 15 stand-in IDs and the 5 F3 stand-in IDs skip; the 2 GPU-lane rows must pass.

## Mutant table (`MUTANTS.json` registered 15:26:30 UTC, before any mutant)
| Mutant | Killing row | Observed on the mutant | Result |
|---|---|---|---|
| mHH1: rewind assigns S − append_rows | R3-01 review row | valid_rows 0 → 1; next call packs row0 1 while fresh packs row0 0 | KILLED, marker present |
| mHH2: traversal by the current flag | R3-02 thaw and consumed rows | x receives [1.0]; "callback already consumed" | KILLED (both rows), marker present |
| mHH3: parser drops `+++` lines | R-HH6 parser and tree rows | `[]`; the tree lint PASSes | KILLED (both rows), marker present |

## Staged GPU lines (`artifacts/eng8h_f3/GPU_LINES.json`)
| Line | --min / timeout | Dry-run exit | Budget ≥ min | Governor or lease record |
|---|---|---|---|---|
| gh5_H | 180 / 300 s | 78 | yes (540 ≥ 180) | none |
| cost_FH | 180 / 300 s | 78 | yes | none |
| gpu_H_01 … gpu_H_06 | 480 / 500 s each | 78 each | yes (540 ≥ 480) | none |

- **Host proof** (`HOST_PROOF.json`):
  - GH5's stand-in rows pass on H and on G (21/21 each), and the verdict self-test behaves as it should.
  - The cost child produces a record in all 6 runs (F and H interleaved).
  - The new GPU rows' call chain runs under the stand-in: valid_rows after the profile is 0 / 4 on H and 3 / 4 on G.
  - Their assertions, driven on constructed results: fresh-equal PASSes; stale, zero, differing and stale-equals-fresh each FAIL.
  - The compare self-test gives PASS / FAIL.
- **Lease side** (`LEASE_SIDE.json`): gh5_H, cost_FH and gpu_H_01 … gpu_H_06 all exit 0 under bwrap with no NVIDIA nodes.
- **After the lines run:** `python3 -B -P scripts/eng8hf3_gpu_verdict.py`, then `python3 -B -P scripts/eng8hf3_compare.py artifacts/eng8h_f1/suite/gpu_F artifacts/eng8h_f3/suite/gpu_H artifacts/eng8h_f3/GHH5_GPU_COMPARE.json --gate --lane gpu`.

## CHANGELOG entry
```
## 2026-12-15 — ENG8H-F3 (orders/ENG8H_F3_REV3_FIXES.md), commit:
- apa_selective_attention_int4_profile: each rewind sets valid_rows to min(its value at the call's entry,
  S - append_rows), so a profile call never marks valid a row it did not pack during the call; R-HG1's restore on an
  exception stays (R-HH1; ENG8H-REV3 R3-01).
- Variable::parent_active (autograd.h) records, per parent edge, whether the parent required grad when the edge was
  built (Tensor::from_op, which attach_vjp uses); Tensor::backward follows an edge only if it was active then and the
  parent requires grad now. A parent re-enabled after its edge was built receives nothing through that edge, and a
  consumed attach_vjp node reached only through such an edge is not called. Frozen parents stay in the parent list
  for R-HG5's snapshot (R-HH2; R3-02).
- R-HH3 (R3-03), ruled, no code change: R-HG5's rollback covers the engine's own writes during backward (accumulation
  and replacement of .grad, clearing intermediates); an in-place write that a user's VJP callback makes to a tensor it
  holds (for example x.grad.fill_(7)) is the callback's own action and is not rolled back.
- R-HH4 (R3-04), ruled, no code change: an output allocation before the refusal matches Build B; the allocator's
  error for a 64 GiB dk is accepted under R-HG3.
- scripts/eng8h_gh0_lint.py: the diff parser reads hunk-header line counts, so only file-header lines are headers; an
  added line whose text starts with "++" (and a removed line starting with "--") is checked like any other (R-HH6;
  R3-06).
- Tests: test_eng8h_host_guard.py gains 7 F3 IDs (5 stand-in rows; 2 GPU-lane rows comparing a reset-then-profiled
  workspace's output with a fresh workspace's, bitwise); test_f1_refused_profile_keeps_the_workspace is rebased to
  assert that a refused or failed profile call leaves valid_rows unchanged (R-HH7; ENG8H-TODO1).
```

## Deviations
1. **GHH2 registration slip.** `GHH2_EXPECTED.json` registered `control_unchanged` but not `allowlisted_throw_in_backward`, which has the same cause. I did not register it after seeing the result, so GHH2 is reported FAIL.
2. **GHH3** fails on a class that predates this round (see Gates and the lead decisions).
3. **R-HH2's "receive nothing"** is implemented as traversal only (lead decision 3).
4. **Comparisons under the stand-in.** Kernels don't run there, so "equals a fresh workspace's result" compares the call sequence, every pack range, the output summary and valid_rows. The bitwise output check is in the two staged GPU-lane rows. They use S=4, D=4, VD=3, L=2, zthr=100 instead of the review's 1-element input, so they meet L19 (nonzero, non-constant) and a stale pack provably changes the output.
5. **L79 host proof "on Build G".** I ran the GH5 stand-in rows on both H (the staged build) and G.
6. **Lease side.** I ran all 6 suite shards, not one.
7. **L56(b) repairs, one each:**
   - `eng8hf3_mutants.py` opened the mutant copy for writing before reading it. That truncated `/tmp/eng8hf3_mut/src/.../kernels.cu` before any build; fixed.
   - `eng8hf3_census.py`: refusals during graph setup killed the child; they are now recorded. The first outputs are in `/tmp/eng8hf3_scratch/census_v1/`.
8. **L56(a) slips, each re-run:**
   - two op-edge rows used host tensors for a mul;
   - a lint scratch-tag collision;
   - the empty-lane part 1 hit my 580 s timeout (rc 124; the part was moved aside, then re-run in 4 parts);
   - gpu_H_06's lease-side driver hit my 290 s timeout. Its bwrap child, which I had started, kept running under its own 500 s bound and overlapped the re-run for about 4 minutes. It wrote only to its tmpfs and `/tmp`.
9. **Stray bytecode.** Two git-ignored `.pyc` files in `scripts/__pycache__` came from a one-off listing I ran without `-B`. I removed them under the Python-cache exemption and re-ran GHH7.
10. **Cost line.** It is F2's as staged (forward cells plus two backward cells), now with arms F and H.
11. **R-HH6 scope.** The second example in the review's report (a tagged guard line with interior statements) is not R3-06 and is not changed.

## Files written
All paths below are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/`.
- **Product:**
  - `tensor_cuda/src/kernels.cu`
  - `tensor_cuda/src/autograd.cpp`
  - `tensor_cuda/include/tc/autograd.h`
- **Test:** `tensor_cuda/tests/test_eng8h_host_guard.py`
- **Lint:** `scripts/eng8h_gh0_lint.py`
- **New scripts:** `scripts/eng8hf3_{rows, lint_rows, gates, ghh2, mutants, census, seqprobe, build, suite, compare, gpu_step, gpu_line, gpu_verdict, host_proof, lease_side, operand_census, scope}.py`. Diffs of the copied ones are in `artifacts/eng8h_f3/copied/`.
- **Receipts in `artifacts/eng8h_f3/`:**
  - LEDGER.txt, preflight_L01.txt, L58_CENSUS.txt
  - repro/, GHH0_REPRO.json, ROWS_H.json, LINT_ROWS_H.json, LINT_ROWS_H_on_H_tree.json, GHH1_ROWS.json, GHH1_SELFTEST_G_AS_H.json
  - GHH2_EXPECTED.json, ghh2/, GHH2_COMPARE.json
  - census/, MULTI_CALL_CENSUS.json
  - R_HH7_REGISTRATION.json, INTENDED_CHANGES.json, GHH4_CPU{99,EMPTY}_{OBSERVED,COMPARE}.json, suite/
  - MUTANTS.json, MUTANT_RESULTS.json, mutants/
  - GPU_LINES.json, gpu_dry/, HOST_PROOF.json, LEASE_SIDE.json
  - GH0_LINT_H.json, OPERAND_CENSUS_F3.json, GHH7_SCOPE.json
  - source_H.diff, test_change_H.diff, lint_change_H.diff, build/

  `gpu/` and `suite/gpu_H/` exist but are empty (made by the lease-side runs).
- **Build:** `tensor_cuda/build-eng8h/H/`
- **Logs:** `logs/eng8hf3_*`
- **Scratch in /tmp, nothing deleted:**
  - `/tmp/eng8hf3_tree_H` (657 MB): the gpu_H lines need it, and the preflight checks it.
  - `/tmp/eng8hf3_src_H` (22 MB)
  - `/tmp/eng8hf3_mut` (124 MB)
  - `/tmp/eng8hf3_pt` (300 MB)
  - `/tmp/eng8hf3_lint` (24 MB)
  - `/tmp/eng8hf3_{scratch, shim, tmp, gpu_shim, gpu_tmp}`

## Prior art
- **Scope guards and RAII** (Stroustrup; Alexandrescu and Marginean, 2000), and **exception safety** (Abrahams, 1998): R-HG1's restore is kept unchanged.
- **R-HH1's rule, min(entry value, S − append_rows):** no prior art known to me.
- **R-HH2, edge activity fixed when the edge is built:** PyTorch autograd fixes a node's next edges at forward (`collect_next_edges`). Taken: the edge set is decided at construction. Mine: the per-edge flag on TensorCUDA's parent list beside R-HG5's snapshot. Unverified; lead to check "PyTorch collect_next_edges".
- **R-HH6:** unified-diff hunk-header line counts (GNU diffutils).
- **Mutation testing** (DeMillo, Lipton and Sayward, 1978), in the build-patch-restore form of earlier rounds.
- **Call and pack-range tracing:** LD_PRELOAD interposition (ltrace-style) and CUDA's `__cudaRegisterFunction` registration. Unverified; lead to check "__cudaRegisterFunction hostFun deviceName".
- **Census sweep:** one-factor input sweeps as in all-pairs test design. Unverified; lead to check "all-pairs testing".
- **PyTorch c10's device checks and pybind11's `error_already_set`:** not used by this round's changes.
