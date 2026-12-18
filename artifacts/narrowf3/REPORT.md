# NARROW-F3 (after Amendment A1): report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order a8ff126a8 + A1 d98e2f67b).

The seat's part now passes. Gates L0–L3, L5 and L6 pass, and L4 is staged: 14 GPU lines, every dry run exits 78. I did not decide the A/B; you apply R-L3's rule to cost_ab's receipts.

Two things need your ruling:
- **The n2 operands.** Under A1-3's 2 × 4 GiB + 64 MiB with two separate tensors, the line would fail. The mutant prints its marker only after its 4 GiB output allocation succeeds, so an out-of-memory failure there means no marker, and the verdict, which still requires it, records SURVIVED. I passed the bulk tensor as rank too. That uses 4 GiB plus the mutant's 4 GiB output, which matches A1-3's need exactly, and the marker can print. If you want two separate tensors, R-L1's "prints its marker" clause has to be relaxed.
- **Two existing test IDs still fail on U's source.** `test_narrow_f2_models.py::test_k2_rev2_substitution_fails_its_model[gm4…]` and `[gm5…]` assert `src.count(<int64 loop text>) == 1`, and that text is not in U. The substitutions themselves live in that test file, which A1 does not let me edit. I put the U-form strings in `narrowf1_models.py` (`REV2_SUBS_U`) and run gm4/gm5 in both forms from the new `test_narrow_f3_models.py`. Both fail their model on both arms, as A1-1 requires.

## Gates
| Gate | Result | Receipt (under `artifacts/narrowf3/`) |
|---|---|---|
| L0 | **PASS**. 22 of 23 cites re-found; `0db594976` accepted as cited by you (A1). | `L0_CITES.json` |
| L1 | **PASS**. n2 has a case. The host proof reaches the first CUDA call on G and n2, and n2's marker prints. The host check covers every staged line (14 of 14). Control: it reports n2 with no case on F2's files. | `HOST_PROOF.json` (all_ok), `CASE_CHECK*.json` |
| L2 | **PASS**. Evaluated once; table below. | `G5_II.json`, `G5_MODELS_G.json` |
| L3 | **PASS** (residual: the two gm4/gm5 test IDs above) | see the next table |
| L4 | **STAGED**. 14 lines, every dry run exits 78. Lease side: 5 distinct paths, each exits 3 (R-8 not run) and leaves nothing on disk. | `GPU_LINES.json` (88a81599…), `gpu_dry/`, `LEASE_SIDE.json`, `GPU_VERDICT_DRIVE.json` (all_ok) |
| L5 | **PASS**, 3 of 3 killed. `MUTANTS.json` written 06:37:19Z; first mutant ran 06:40:59Z. | `MUTANTS.json` (e89242b4…), `MUTANT_RESULTS.json` |
| L6 | **PASS**. Writes only in the writable set plus A1's two files. HEAD d98e2f67b. No GPU use: `--status`, dry runs, and bwrap runs only. Nothing deleted. | |

**L3 on U, piece by piece:**
| Check | Result | Receipt |
|---|---|---|
| Exact counter model | 12 of 12 sites pass on U and on G. P1–P4 hold over S ≤ INT_MAX and every reachable lo/hi; the largest counter value is INT_MAX + 255. Build B's int loops fail at INT_MAX (control). | `l3/COUNTER_MODEL_U.json`, `l3/COUNTER_TESTS_{U,G}.xml` |
| F2's models, extended by A1-1 | G: 158 of 158 pass. U: 156 of 158; the 2 failures are the gm4/gm5 search assertions above. `test_narrow_f3_models.py`: 78 of 78; gm4 and gm5 fail their model on both forms. | `l3/A1_MODELS_{U,G}.xml`, `l3/A1_F3_MODELS.xml`, `l3/A1_MODELS_SUMMARY.json` |
| F1's 111 refusal rows | 111 of 111 pass on U. Against F2's G records, 0 differences in outcome, exception type, message, CUDA calls, verdict and result shapes. | `L3_REFUSALS_G_U.json` |
| CPU suite per test ID, G against U | 6,188 IDs, 0 differences. Each arm: 1390 passed, 2156 failed, 1968 error, 674 skipped. Same collection error (`test_selector_accuracy.py`). Also 0 differences against F2's `cpu_G`. | `L3_CPU_COMPARE.json`, `L3_CPU_COMPARE_F2G_U.json` |
| SASS, G against U | 827 functions identical. The 12 blend instantiations differ. One function exists only in G: `__cuda_sm20_div_u64__1`, a second, text-identical copy of the 64-bit unsigned division helper. Its only extra call sites are in the blend kernels: kernel2 and sink `<float, true>` each have 6 relocated calls in G and 4 in U. No other function's call count changes. | `SASS_G_U.json`, `SASS_G_U_DIV_HELPER.json` |

## Rulings: change and evidence
- **R-L1:** the n2 case, the host check (stage, dry run and run all refuse a line without a case), and a verdict that FAILs any arm with no recorded call. n2 is re-staged.
- **R-L2:** the model's path now points at `artifacts/narrowf2/gpu` (`fcdf5505 → 414a6560`). Predictions are unchanged from the base model, and every VERDICT.json read is the committed file.
- **R-L3:** arm U is written and passes L3. The rule is written as data in `GPU_LINES.json` `rule_R_L3`. cost_ab's verdict outputs the median U/E and U/G over the 15 cells against 1.03 and 0.97, labelled for you to apply.
- **R-L4:**
  - **Model:** over 258,048 thread-states, U visits the same indices in the same order as G, with 0 differences and no events (`R_L4_SEQUENCES_G_U.json`).
  - **CPU:** the suite and the refusal rows give identical results on U and G.
  - **GPU:** cost_ab checks B = E = G = U bitwise on all 15 cells in every repeat. u_row0 and u_d12 check U = G bitwise, if U is adopted.
- **A1-1:** `narrowf1_models.py` `ba02829e → aab32b11` (`NARROWF1_MODELS_A1_1.diff`):
  - line 229 `(int|int64_t)` → `(int|int64_t|unsigned)`;
  - `REV2_SUBS_U` added (U-form gm4 and gm5), under a `# NARROW-F3 A1-1` tag.
- **A1-2:** `test_narrow_i1_models.py` `2e18768f → eba7ea7b` (`TEST_NARROW_I1_MODELS_A1_2.diff`):
  - `test_g5_model_gpu_fit` asserts status, observed effect and predicted effect equal to `G5_II.json`;
  - `import json` added.

  `INTENDED_CHANGES.json` (566a1d6c…) registered the 2 IDs and 112 new IDs before the gate. On both trees the test now passes.
- **A1-3:** R-8 need back to 2 × 4 GiB + 64 MiB; rank is the bulk tensor (above). n2 is re-staged, dry run 78, lease-side need 9,193,914,368 B.
- **A1-4:** done in order: L3, then R-L4, then L4. Arm U stays in `kernels.cu`.

## G5 (ii)
| Case | Predicted | Observed | Result |
|---|---|---|---|
| D6c | zero | zero | reproduced |
| D8c | zero | zero | reproduced |
| D10c | zero | zero | reproduced |
| D6b | unwritten | zero | **not reproduced** |
| D7 | unwritten | zero | **not reproduced** |
| D8a | invalid launch | invalid launch | reproduced (NARROW-I1 predicted "unwritten"; F1 R-F7 replaced that before any GPU run) |

## Arm U diff (`NARROWF3_SOURCE.diff`, 8ada84d4…; kernels.cu c648f071 → 37d8768f)
```
-    for (int64_t j = (int64_t)lo + tid; j < hi; j += nt) {          (x4)
+    for (unsigned j = (unsigned)lo + tid; j < (unsigned)hi; j += nt) {
-    for (int64_t j = tid; j < S; j += nt) {                         (x8)
+    for (unsigned j = tid; j < (unsigned)S; j += nt) {
-      if (j < lo || j >= hi) { st<T>(orow, j, 0.0f); continue; }   (x2)
+      if (j < (unsigned)lo || j >= (unsigned)hi) { st<T>(orow, j, 0.0f); continue; }
 (x2) the 1-line NARROW-F1 R-F3 citation replaced by the 2-line NARROW-F3 R-L3 citation
```
- **U's correctness evidence:** the L3 table above.
- **U's build:** source map 520083e5…; it differs from G's only in `tensor_cuda/src/kernels.cu`.

## Module sha256
- G: 56ce63497c940982c836bc9151d4071af699978b29cae05b8c9b0818e8a16516
- E: f58503bbcceb547dd162b29433f5bc3914c242fb9f31458022cb2b402bf1bf52
- B: fdc883d22ea4167dcd814976bbbd7fbbe1c3ccfa9c40111b199f7a741eac0999
- n2: c0968ea9e11352cc190a3645a79594a29b2c4051ae5affada2045e02c0b21156
- **U: 53fcec3415c8d02022f282216ba503b7d4396e6b3d24529f017e8751beceaecb** (`build/BUILD_U.json`, bafe9672…)

## Mutant table
| Mutant | Mutation | Killing row | Verdict |
|---|---|---|---|
| u1 | `for (int j = lo + tid; j < hi; …)` at kernel2 #0 | `test_l3_kill_row_s_int_max[apa_blend_softmax_kernel2#0]` (signed overflow at 2^31) | killed, marker in the row |
| u2 | `(int)j < hi` at kernel2 #0 | `test_l3_kill_row_lo0_hiS[apa_blend_softmax_kernel2#0]` (out-of-range conversion at j ≥ 2^31) | killed, marker in the row |
| nc | n2 branch renamed in a copy of the cases module | case check, row n2: has_case false, marker present | killed |

## Staged lines
Each line runs `forge-gpu-run --min <m> --max 540 --label narrowf3-<line> -- timeout <t>s python3 -B -P scripts/narrowf3_gpu_step.py <line>`. Launch it with `python3 -B -P scripts/narrowf3_gpu_line.py run <line>`.

| Line | Arms | --min / inner timeout | R-8 device bytes | Dry-run exit |
|---|---|---|---|---|
| n2 | G, n2 | 180 / 420 s | 2 × 4 GiB + 64 MiB | 78 |
| cost_ab | B, E, G, U: 9 repeats, fixed order per repeat | 240 / 420 s | 256 MiB | 78 |
| u_row0 (**conditional**) | G, U | 120 / 420 s | 64 MiB | 78 |
| u_d12 (**conditional**) | G, U | 120 / 420 s | 64 MiB | 78 |
| u4_U_01 … u4_U_10 (**conditional**) | U, series `gpu_U` | 480 / 500 s | 4 GiB | 78 each |

- **Run order:** n2, cost_ab. Only if the rule adopts U: u_row0, u_d12, then u4_U_01 onward.
- **After the u4 lines:** `python3 -B -P scripts/narrowf3_suite.py compare artifacts/narrowf2/suite/gpu_G gpu_U artifacts/narrowf3/L4_GPU_SUITE_G_U.json`.
- **U mirror:** `/tmp/narrowf3_suite/U` (1.8 GB) exists and checks clean against U's receipt.

## CHANGELOG entry
```
## 2026-12-15 — NARROW-F3 (orders/NARROW_F3_N2_G5_COUNTER_AB.md, amended by orders/NARROW_F3_A1_MODELS_N2.md), commit:
- R-L3 arm U (adoption pending the sealed cost rule): the 12 column loops of apa_blend_softmax_kernel2 and
  apa_blend_softmax_sink_kernel use unsigned 32-bit counters, with lo, hi and S converted to unsigned before each
  comparison. Build F2's int64 counters stay unless R-L3's rule adopts U and U's identity and suite lines pass.
- Lab: the n2 GPU case and a host check that refuses to stage a line without a case (R-L1); NARROW-I1's G5 (ii)
  reads artifacts/narrowf2/gpu and its GPU-fit test asserts the recorded evaluation (R-L2, A1-2); the F2 blend
  model reads an unsigned counter, and REV2's gm4/gm5 have unsigned-form substitutions (A1-1).
```

## Deviations
1. **n2 operands:** rank is the bulk tensor (see the top).
2. **Two test IDs still fail on U** in `test_narrow_f2_models.py` (gm4/gm5 search assertions); the file is not editable under A1.
3. **Where A1-1's U-form strings live:** in `narrowf1_models.py` as data (`REV2_SUBS_U`), read by the new `test_narrow_f3_models.py`. The substitutions table itself is in the read-only test file.
4. **SASS:** one function exists only in G, a helper copy whose only extra call sites are in the blend kernels (above).
5. **cost_ab:** 9 repeats (at least 7 required). Digests are compared in every repeat. The verdict's PASS covers identity and completeness only.
6. **CPU suite G:** rerun fresh in F2's G mirror (2 budget chunks) instead of reusing F2's series. It was also compared with F2's `cpu_G`: 0 differences.
7. **Changed literals in this round's copies:**
   - build: the TMPDIR path, STOPPED.txt now under `artifacts/narrowf3`, and the root floor raised from 20 to 48 GB;
   - probe: the shim path, STOPPED path, a `NARROWF3 ` marker prefix, and the root floor raised to 48 GB;
   - suite: mirrors `{G: /tmp/narrowf2_suite, U: /tmp/narrowf3_suite}`, receipts and modules for G and U, the F3 test files excluded, `artifacts/narrowf3/suite`, `/tmp/narrowf3_tmp`, and compare accepts series paths;
   - sass and gpu_suite: one-line docstrings, plus the narrowf3 import;
   - the refusal-test copy: one-line docstring, imports `narrowf3_probe`.
8. **Changes to the earlier F3 copies:**
   - step: U in PKG, `CASE_OF`, cost_ab, u_row0, u_d12, u4 lines, the interleaved runner, and the `narrowf3_gpu_suite` call;
   - verdict: `ab_verdict`, u_row0 and u_d12 branches, and 11 new constructed cases;
   - runner: the new lines, conditional flags, the case mapping read from the step, and an extended SCRIPTS list;
   - host proof: per-arm modules for B, E, G, U and n2, plus the d12 rule.
9. **Earlier slips and environment notes, still standing:**
   - nvcc on PATH is 12.0; 12.6.85 was used for the build;
   - L0 repair 1 of 3;
   - a verdict-edit slip in round 1;
   - lease-side `grep -c nvidia` prints 1 because nvidia-smi creates an empty `/dev/nvidia-caps` directory, with no device node.
10. **Order tags** moved onto their own lines.
11. **Superseded but kept:** the round-1 files `l3/F2_MODELS_{U,G}.xml`, `l3/F2_MODELS_COMPARE.json` and `l3/F2_BLEND_MODEL_DIAGNOSTIC.json`.
12. **Leftover cache:** `scripts/__pycache__/narrowf3_mutants.cpython-312.pyc`, from an import without `-B`. It is an exempt cache file and was left in place.

## Files written (W = `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1`)
- **Product:** W/tensor_cuda/src/kernels.cu (arm U)
- **Models and tests:**
  - W/scripts/narrowi1_models.py (N1 path)
  - W/scripts/narrowf1_models.py (A1-1)
  - W/tensor_cuda/tests/test_narrow_i1_models.py (A1-2)
  - new: W/tensor_cuda/tests/test_narrow_f3_counter.py, test_narrow_f3_models.py, test_narrow_f3_refusals.py
- **Scripts (new):** W/scripts/narrowf3_{l0,case_check,gpu_cases,gpu_step,gpu_verdict,gpu_line,gpu_suite,host_proof,g5,counter_model,mutants,build,probe,sass,suite}.py
- **Build U:** W/tensor_cuda/build-narrowf3/ (68 MB)
- **Artifacts:** W/artifacts/narrowf3/, all of it. Its `*.json` files are git-ignored, so the commit needs `git status --ignored`.
- **Logs:** W/logs/narrowf3_l3_cpu_G_1.log, narrowf3_l3_cpu_G_2.log, narrowf3_l3_cpu_U_1.log
- **Left in /tmp (nothing deleted):** /tmp/narrowf3_suite (1.8 GB, the U mirror the u4 lines need), /tmp/narrowf3_tmp (476 MB), /tmp/narrowf3_mut (1 MB)

## Ledger (EST, 2026-12-15, resume)
| Time | Step |
|---|---|
| 01:45 | Read A1 |
| 01:46–01:49 | A1-1 edit, F3 models test, INTENDED_CHANGES.json, A1-2 edit, model gate |
| 01:49 | A1-3 n2 |
| 01:50–01:54 | Build U |
| 01:55–01:58 | SASS and attribution |
| 01:59–02:00 | 111 refusal rows |
| 02:01–02:14 | CPU suite: G (2 chunks), then U |
| 02:15 | Suite compare |
| 02:15–02:18 | Step, verdict and runner extensions; host proof; stage; 14 dry runs; lease side; R-L4 |

- MemAvailable was at least 21.2 GB at every start.
- Free space stayed at least 64 GB on / and at least 50 GB on /mnt/ForgeRealm.
- At most one CPU-busy process of mine ran at a time. The build, the refusal rows and the suite each ran in their own scope.

## Prior art
- **CERT C INT31-C and INT32-C; C17 6.3.1.x and 6.5:**
  - used for: the counter type and the exact-conversion rules;
  - mine: the per-loop form of arm U.
- **CUDA C++ Best Practices Guide, "Loop counters signed vs. unsigned":**
  - used for: the counter choice;
  - unverified, lead to check: "CUDA Best Practices loop counters signed unsigned".
- **Compiler fact, from my reading of the SASS:** 64-bit loop arithmetic calls a software u64 division helper on this target. Unverified; lead to check: "__cuda_sm20_div_u64 64-bit loop trip count".
- **Interval arithmetic (Moore, 1966):** proof rows P1–P3. Unverified; lead to check.
- **Mutation testing (DeMillo, Lipton and Sayward, 1978):** L5 and A1-1's gm4/gm5.
- **Interleaved A/B timing:** the house rule (HOUSE_RULES §4), not literature. No prior art known to me for the per-repeat process order.
- **This repo:** F2's build, probe, suite, SASS, step, verdict, line and host-proof scripts, copied in shape.
- **No prior art known to me for:**
  - the segment check in the counter model;
  - the AST case check;
  - the relocation-count attribution of the helper.

2156 failed, 1390 passed, 674 skipped, 1969 errors in 312.32s (0:05:12)

## Lead notes

- **Checked on disk:**
  - Build U `53fcec34…aecb`; `GPU_LINES.json` `88a81599…`.
  - The working-tree `kernels.cu` (`37d8768f…`) carries exactly the `NARROWF3_SOURCE.diff` lines (the +/- lines compared).
  - `L3_CPU_COMPARE.json`: PASS, no differences.
  - `L3_REFUSALS_G_U.json`: 111 PASS, 0 differences.
  - `SASS_G_U.json`: 827 identical; only the blend instantiations differ.
  - `R_L4_SEQUENCES_G_U.json`: pass.
  - `G5_II.json`: D6b and D7 recorded "NOT reproduced"; every verdict file read is the committed one.
- **Arm U is not committed into the branch's product source.** `kernels.cu` with arm U stays in the worktree, since Build U and the staged lines were built from it. The branch head keeps F2's int64 counters (G) until R-L3's rule decides. If G stays, the worktree file is restored to the committed G form. If U is adopted, `kernels.cu` is committed then.
- **Lead rulings on the seat's two points:**
  - **n2 with rank set to the bulk tensor: accepted.** Shapes and dtypes match. The mutant's marker comes after its output allocation, so two separate 4 GiB operands would leave no room for the marker on a 12,282 MiB device. The kill still reads G's 0 allocation calls against the mutant's at least one call plus its marker.
  - **`test_narrow_f2_models.py`'s gm4 and gm5 search assertions: rebased only if U is adopted.** On the U tree they assert the old loop text. `test_narrow_f3_models.py` already runs gm4 and gm5 in both forms and catches them. If R-L3 adopts U, the adoption step rebases those two IDs to the form present, registered then, under L186.
- **Next:** in GRM's T21b, alongside ENG8-A, the n2 line and `cost_ab` run first. R-L3's rule is then applied to `cost_ab`. U's conditional identity and suite lines run only if U is adopted.
