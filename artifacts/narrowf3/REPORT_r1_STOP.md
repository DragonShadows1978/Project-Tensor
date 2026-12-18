# NARROW-F3 r1 (STOP at L3): report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order a8ff126a8).

RED: I stopped at L3. Arm U fails one of its required correctness gates: NARROW-F2's models do not pass on U. Per L56 a gate FAIL is a STOP, so Build U, the refusal rows, the CPU suite, SASS, R-L4 on U, cost_ab and the conditional U lines were not done. The n2 line is staged and its dry run exits 78. G5 (ii) is evaluated: 4 reproduced, 2 not reproduced.

**Why L3 fails.** F2's blend model only recognises counters declared `int` or `int64_t` (`narrowf1_models.py:229`), so any unsigned counter fails to match. Two of REV2's substitution tests (gm4, gm5) also search for the int64 loop text. 26 test IDs pass on G and fail on U, all for these reasons. Both files are read-only in this order, so this clause cannot hold for any arm U as written.
- A diagnostic run (not a gate) added `unsigned` to the model's type list in memory only. U then gives 336 of 336 blend rows in range (`l3/F2_BLEND_MODEL_DIAGNOSTIC.json`).
- The new exact model passes U on all 12 loops and kills u1 and u2.
- Two ways to unblock U, for you to choose:
  - (a) grant an edit to `BLEND_LOOP` and U-form strings for gm4/gm5;
  - (b) rule that L3's exact model replaces F2's blend model for U.
- I do not decide the A/B. As the gate stands, U has not passed every correctness gate.

**R-L2 side effect.** Pointing the model at `artifacts/narrowf2/gpu` makes two existing tests fail on any tree: `test_narrow_i1_models.py::test_g5_model_gpu_fit[D6b]` and `[D7]`. They assert "provisional or reproduced", and D6b/D7 are not reproduced. Per L38 I did not change them.

## Gates
| Gate | Result | Receipt (under `artifacts/narrowf3/`) |
|---|---|---|
| L0 | **PASS**, with one cite unverifiable: 22 of 23 found at a8ff126a8. Ledger commit `0db594976` is not in this worktree's object store, and the production repo is off limits. | `L0_CITES.json` |
| L1 | **PASS.** The n2 case is built. The host proof reaches the first CUDA call on both arms (the launch's "no CUDA-capable device"), and n2's marker prints. The host check fails on any staged line without a case; control: it reports n2 NO CASE on F2's files. | `HOST_PROOF.json`, `CASE_CHECK*.json` |
| L2 | **PASS** (evaluated once). Status "NOT reproduced" for D6b and D7. | `G5_II.json`, `G5_MODELS_G.json` |
| L3 | **FAIL.** Exact model: PASS. F2's models: **FAIL** (26 IDs differ, G pass → U fail). 111 refusal rows, CPU suite and SASS: not run (STOP). | `l3/COUNTER_MODEL_U.json`, `l3/COUNTER_TESTS_{U,G}.xml`, `l3/F2_MODELS_{U,G}.xml`, `l3/F2_MODELS_COMPARE.json` |
| L4 | **STAGED for n2 only** (dry run 78). cost_ab and the conditional lines are NOT STAGED (STOP). | `GPU_LINES.json` (04914ba0…), `gpu_dry/n2.json`, `LEASE_SIDE.json` |
| L5 | **PASS**, 3 of 3 killed. `MUTANTS.json` written 06:37:19Z; first mutant run 06:40:59Z. | `MUTANTS.json` (e89242b4…), `MUTANT_RESULTS.json`, `mutants/runs.json` |
| L6 | **PASS.** Writes only in the writable set (`git status --ignored`). HEAD unchanged at a8ff126a8. No GPU use: only `--status`, the dry run, and bwrap with no NVIDIA nodes. Nothing deleted. | |

## Rulings: change and evidence
- **R-L1:**
  - `scripts/narrowf3_gpu_cases.py` adds the `n2` branch: device bulk and rank, float16 `[1, 2^31]`, through `apa_blend_softmax`, with D2's expected message.
  - `scripts/narrowf3_case_check.py` reads `prepare`'s branches with Python's `ast` module. The line runner runs it before stage, dry and run, and refuses any line without a case.
  - The verdict now FAILs any arm with no recorded call. On the constructed cases it returns the expected result in every case, including 3 new n2 cases.
  - n2 is re-staged as one line.
- **R-L2:** `narrowi1_models.py` changes in 2 lines, the path only (`fcdf5505 → 414a6560`, `NARROWI1_MODELS_N1.diff`). Every prediction is unchanged from the base-commit model, and every VERDICT.json read is the committed blob.
- **R-L3:**
  - Arm U is written: 12 loops and 2 masks.
  - Exact model: 12 of 12 sites PASS. 149 states per bounded site and 19 per unbounded site, all 256 threads each, with the union equal to the registered interval. Proof rows P1–P4 hold, by interval arithmetic over S ≤ INT_MAX and every reachable lo/hi.
  - Max counter: INT_MAX + 255 < 2^32.
  - The same tests pass on G's source. Build B's int loops fail at INT_MAX (control).
  - F2's models FAIL, as above. The rule is written as data in `GPU_LINES.json` `rule_R_L3`.
- **R-L4:** not evaluated on U (STOP).

## G5 (ii)
| Case | Predicted | Observed | Result |
|---|---|---|---|
| D6c | zero | zero | reproduced |
| D8c | zero | zero | reproduced |
| D10c | zero | zero | reproduced |
| D6b | unwritten | zero | **not reproduced** |
| D7 | unwritten | zero | **not reproduced** |
| D8a | invalid launch | invalid launch | reproduced |

For D8a, NARROW-I1's receipt said "unwritten". NARROW-F1 R-F7 replaced that prediction before any GPU run, and the base model predicts "invalid launch".

## Arm U diff (`NARROWF3_SOURCE.diff`, 8ada84d4…; kernels.cu c648f071 → 37d8768f)
```
-    for (int64_t j = (int64_t)lo + tid; j < hi; j += nt) {          (x4)
+    for (unsigned j = (unsigned)lo + tid; j < (unsigned)hi; j += nt) {
-    for (int64_t j = tid; j < S; j += nt) {                         (x8)
+    for (unsigned j = tid; j < (unsigned)S; j += nt) {
-      if (j < lo || j >= hi) { st<T>(orow, j, 0.0f); continue; }   (x2)
+      if (j < (unsigned)lo || j >= (unsigned)hi) { st<T>(orow, j, 0.0f); continue; }
-// NARROW-F1 R-F3. Prior art: CERT C INT32-C. Taken: a 64-bit column counter.   (x2, replaced by the 2-line NARROW-F3 citation)
```
**`kernels.cu` now holds this unbuilt, unadopted arm U.** Reverting it or keeping it is your call.

## Module sha256
- G: 56ce63497c940982c836bc9151d4071af699978b29cae05b8c9b0818e8a16516
- E: f58503bbcceb547dd162b29433f5bc3914c242fb9f31458022cb2b402bf1bf52
- B: fdc883d22ea4167dcd814976bbbd7fbbe1c3ccfa9c40111b199f7a741eac0999
- n2: c0968ea9e11352cc190a3645a79594a29b2c4051ae5affada2045e02c0b21156
- U: not built (STOP).

## Mutant table
| Mutant | Mutation | Killing row | Verdict |
|---|---|---|---|
| u1 | `for (int j = lo + tid; j < hi; …)` at kernel2 #0 | `test_l3_kill_row_s_int_max[apa_blend_softmax_kernel2#0]`: signed overflow 2^31 | killed, marker in the row |
| u2 | `(int)j < hi` at kernel2 #0 | `test_l3_kill_row_lo0_hiS[apa_blend_softmax_kernel2#0]`: out-of-range conversion at j ≥ 2^31 | killed, marker in the row |
| nc | n2 branch renamed in a copy of the cases module | the case check, row n2: has_case false, marker present | killed |

## Staged lines
| Line | Command | Dry-run exit |
|---|---|---|
| n2 | `forge-gpu-run --min 180 --max 540 --label narrowf3-n2 -- timeout 420s python3 -B -P scripts/narrowf3_gpu_step.py n2` | 78 |
| cost_ab | — | NOT STAGED (STOP) |
| conditional U lines (row0 on U, d12 on U, bounded-blend case lines, 10 suite chunks) | — | NOT STAGED (conditional; STOP) |

- **n2 lease side:** exit 3 (R-8 not run), and nothing is left on disk.
- **Run with:** `python3 -B -P scripts/narrowf3_gpu_line.py run n2`.

## CHANGELOG entry
```
## 2026-12-15 — NARROW-F3 (orders/NARROW_F3_N2_G5_COUNTER_AB.md), commit:
- R-L3 arm U (not adopted; the round stopped at L3): the 12 column loops of apa_blend_softmax_kernel2 and
  apa_blend_softmax_sink_kernel use unsigned 32-bit counters, with lo, hi and S converted to unsigned before each
  comparison. Adoption follows R-L3's sealed rule; Build F2's int64 counters stay until then.
- Lab: the n2 GPU case, and a host check that refuses to stage a line without a case (R-L1). NARROW-I1's G5 (ii)
  reads artifacts/narrowf2/gpu (R-L2).
```

## Deviations
1. **L01 nvcc version:** PATH `nvcc` is 12.0.140. The order's 12.6.85 is `/usr/local/cuda-12.6`, and both are recorded. No build ran.
2. **Repair 1 of 3:** `narrowf3_l0.py`. It had a wrong line range for the G5 path, and it rounded already-rounded ratios (1.125 → 1.12).
3. **Slip:** a verdict-edit helper asserted on a no-op replacement and wrote nothing. The drive file was rewritten after the real edit.
4. **Lease side:** `grep -c nvidia` printed 1. The match is an empty `/dev/nvidia-caps` directory that nvidia-smi creates inside bwrap's private /dev. No device node was present, and nvidia-smi exited 9 (`LEASE_SIDE_DEV.txt`). F2's deviation 8 may have the same cause.
5. **n2 device bytes:** raised from F2's 8 GiB + 64 MiB to 12 GiB + 64 MiB, to cover the mutant's 4 GiB output allocation. R-8 now needs 12.5 GiB free.
6. **Host proof modules:** it ran on each n2 arm's own module (G and n2), not Build U, which was not built.
7. **R-L2 test failures:** the two existing test failures under R-L2 (above).
8. **Unverified cite:** `0db594976` (L0).
9. **Stale bytecode:** `scripts/__pycache__/narrowf3_mutants.cpython-312.pyc`, left by an import without `-B`. It is an exempt cache file and was left in place.
10. **Scripts not copied:** build, suite and gpu_suite were not copied, because of the STOP.
11. **No scopes used:** no job exceeded 1 GB (max RSS 16 MB), so none ran in its own scope.
12. **Work order:** n2 was staged before L3, since it does not depend on U.

**L08 literals changed (sha before → after):**
- `gpu_cases` 24d06de0 → 2e82ff89: one-line docstring, plus the n2 branch.
- `gpu_step` 48578ac2 → 9dbc18a3:
  - one-line docstring;
  - LINES holds n2 only, with device bytes 3×4 GiB + 64 MiB;
  - imports narrowf3 cases and verdict;
  - record prefix `NARROWF3_GPU_RECORD`;
  - output under `artifacts/narrowf3/gpu`;
  - shim path `/tmp/narrowf3_tmp`;
  - marker prefix list adds `NARROWF3 `.
- `gpu_verdict` 5b254908 → d3285694: one-line docstring, a no-call guard, 3 new n2 constructed cases, and the LEASE_SIDE path.
- `gpu_line` 99372e86 → 363729d4:
  - one-line docstring;
  - ART, SCRIPTS, CASES and RULE_RL3;
  - DESC holds n2 only;
  - the case check in prelease and stage;
  - label, step and write-once paths changed to narrowf3;
  - stage record fields;
  - `/tmp/narrowf3_tmp` paths, stand-in text, and `/usr/bin/grep`.
- `host_proof` 42779f12 → 8d43a287: per-arm child process, PKG per arm, n2 only, at least 1 call site required, and the case check included.

## Files written (W = `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1`)
- **Product:** W/tensor_cuda/src/kernels.cu (arm U)
- **Model:** W/scripts/narrowi1_models.py (N1 path)
- **Test (new):** W/tensor_cuda/tests/test_narrow_f3_counter.py
- **Scripts (new):** W/scripts/narrowf3_l0.py, narrowf3_case_check.py, narrowf3_gpu_cases.py, narrowf3_gpu_step.py, narrowf3_gpu_verdict.py, narrowf3_gpu_line.py, narrowf3_host_proof.py, narrowf3_g5.py, narrowf3_counter_model.py, narrowf3_mutants.py
- **Artifacts:** W/artifacts/narrowf3/ (all of it). Its `*.json` files are git-ignored, so the commit needs `git status --ignored`.
- **Scratch in /tmp, nothing deleted:** /tmp/narrowf3_tmp (540 KB), /tmp/narrowf3_mut (1 MB)

## Ledger (EST, 2026-12-15)
| Time | Step |
|---|---|
| 01:24 | Read the order and rules |
| 01:27 | L01, L58 |
| 01:29–01:31 | L0 (with repair 1) |
| 01:31–01:35 | L1: case, check, host proof, stage, dry run, lease side |
| 01:35 | L2 |
| 01:36 | Arm U edit |
| 01:37 | MUTANTS.json |
| 01:38–01:39 | Exact model and tests on U and G |
| 01:40–01:41 | Mutants |
| 01:41 | F2's models on U: FAIL → STOP |
| 01:42 | Scope check |

- MemAvailable was at least 25.9 GB at every start.
- Free space stayed at 70–71 GB on / and 56 GB on /mnt/ForgeRealm.

## Prior art
- **CERT C INT31-C and INT32-C; C17 6.3.1.1, 6.3.1.3, 6.3.1.8 and 6.5:**
  - used for: the counter type and the exact-conversion rules in the model;
  - mine: the per-loop form of arm U.
- **CUDA C++ Best Practices Guide, "Loop counters signed vs. unsigned":**
  - used for: the unsigned counter form;
  - mine: the exactness argument (max counter = INT_MAX + 255 < 2^32);
  - unverified, lead to check: "CUDA Best Practices loop counters signed unsigned".
- **Interval arithmetic (Moore, 1966):** the P1–P3 proof rows. Unverified, lead to check: "Moore 1966 interval analysis".
- **Mutation testing (DeMillo, Lipton and Sayward, 1978):** L5.
- **This repo's prior rounds:** F2's K0, line, step, verdict and host-proof scripts, copied in shape.
- **No prior art known to me for:**
  - the segment check (evaluating the condition at type and bound thresholds);
  - the AST case check.
