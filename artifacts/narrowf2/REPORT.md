# NARROW-F2: report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order 249624df3).

NARROW-F2 report (Claude Opus 5.5, high effort; order `orders/NARROW_F2_REV2_FIXES.md` at 249624df3)

The seat's part passes. K0 to K4, K6 (8 of 8 mutants killed on the CPU) and K7 pass. K5 is staged: 33 GPU lines (F1's 32 re-staged on Build G, plus `row0`), and every dry run exits 78. The round is accepted only when your GPU lines pass in T21a, in place of F1's.

Two things need your decision:
- **N1 is fixed as ruled, but G5 (ii) can no longer leave "provisional".** The docstring now names `artifacts/narrowf1/gpu`, which is where `gpu_compare` reads. The re-staged lines write to `artifacts/narrowf2/gpu` instead. N1 allowed one fix, so the code path is unchanged.
- **The host machine code changed in more places than the clamp, as far as I can tell.** The SASS is identical, 840/840. The module is stripped, though, and the normalised host `.text` disassembly differs in about 4,272 lines across several regions. Without symbols I cannot attribute those lines to functions. At source level the only host change is the saturation (the diff below).

## Gates

| Gate | Result | Receipt (under `artifacts/narrowf2/`) |
|---|---|---|
| K0 re-locate | **PASS**. 37/37 REV2 cites and L99 readings found at their cited lines at 249624df3. 0 moved. | `K0_CITES.json` |
| K1 exact row0 model | **PASS**. On G, both entries: 12,415 sample rows, 0 failing, 4/4 proof rows hold. REV2's operands give G = exact: (INT64_MAX,1,1,0)→hi 1; (INT64_MAX,2,2,1)→hi 2; (INT64_MIN,1,3,0)→hi 0. On F, 880 rows fail per entry, and REV2's operands reproduce the wrap: hi 0, 0 and 1, each with a signed-overflow event. | `K1_ROW0_G.json`, `K1_ROW0_F.json`, `k12/models_G.xml` |
| K2 models | **PASS**. 124/124 on G's source, across `test_narrow_f2_row0`, `test_narrow_f2_models`, and the existing `test_narrow_i1_models` and `test_narrow_f1_models` (byte-identical to base). Each of REV2's six substitutions makes its model fail; see the outcomes below. | `K2_MODELS_I1_G.json`, `K2_MODELS_F1_G.json`, `K2_SUBSTITUTIONS.json` |
| K3 refusals and suite | **PASS**. F1's 111 refusal rows pass on G, with outcome, exception type, message, CUDA calls and shape equal to F1's F records (0 differences). CPU suite F against G: 6,188 IDs, 0 differences. Each arm: 1390 passed, 2156 failed, 1968 error, 674 skipped. Both have the same collection error (`test_selector_accuracy.py`). | `K3_REFUSALS_F_G.json`, `k3/G/junit.xml`, `K3_CPU_COMPARE.json`, `INTENDED_CHANGES.json` (168 new IDs, written before the G run) |
| K4 SASS | **PASS**. 840/840 functions identical, F against G, after build-key normalisation. Host change: source diff only. | `SASS_F_G.json`, `NARROWF2_SOURCE.diff`, `HOST_SYMBOLS_F_G.json`, `HOST_DISASM_F_G.diff` |
| K5 GPU | **STAGED**. 33 lines, every dry run exits 78. Lease side: every line exits 3 (R-8 not run) and leaves nothing on disk. Host proof `all_ok` true. Verdict drive: 27/27 constructed cases as expected. | `GPU_LINES.json` (588fb926…), `gpu_dry/`, `LEASE_SIDE.json`, `LEASE_SIDE_DEV.txt`, `HOST_PROOF.json`, `GPU_VERDICT_DRIVE.json` |
| K6 mutants | **PASS**. 8/8 killed, each with its marker in the killing row. `MUTANTS.json` (624e41ff…) was written at 04:23:28Z, before any registered mutant run. | `MUTANTS.json`, `MUTANT_RESULTS.json` |
| K7 scope | **PASS**. Writes only in the writable set (checked with `git status --ignored`). HEAD unchanged at 249624df3. No GPU use: only `--status`, dry runs, and bwrap runs with no NVIDIA nodes. Nothing deleted. | |

K2, each REV2 substitution and how its model fails:
- **gm1** (D8c with group_size 1): the target is not the first refusal at 4294967295 and 4294967301.
- **gm2** (D4 checks K): the operand's own check refuses at 2147483647.
- **gm3** (D2 returns bulk before the guard): the return is taken at every S above INT_MAX.
- **gm4** (`lo - tid`): `index outside [0, S)` with j_first = −255.
- **gm5** (`j < lo`): the loop interval differs from the registered [hi−1, hi).
- **gm6** (`lo = mid`): the search does not converge within the step cap of 31.

## Rulings: change and evidence

- **R-G1.**
  - `kernels.cu` adds `constexpr int64_t kBlendRow0Bound = int64_t(1) << 33;`.
  - Both host entries run `row0 = std::clamp<int64_t>(row0, -kBlendRow0Bound, kBlendRow0Bound);`, after the existing checks and before `if (rows > 0)`.
  - No new refusal. The device code is unchanged (K4).
  - The K1 proof rows cover every row0:
    - for row0 ≥ 2^33, min(valid_hi − S) = 2^33 − INT_MAX + 1 > 0, so hi = S, as exact arithmetic gives;
    - for row0 ≤ −2^33, max(valid_hi) = −2^33 + 2^32 − 3 < 0, so hi = 0;
    - |valid_hi| ≤ 2^33 + 2^32 − 1, so no int64 overflow;
    - the clamp is the identity inside the bound.
  - The tightest bound that works is asymmetric: INT_MAX on the positive side and 2^32 − 3 on the negative side. That is why g1b (±2^31) fails only on negative row0.
  - The census shows every consumer row0 is in range.
- **R-G2.** `narrowi1_models.run_model`:
  - Every realizable row whose int32 value differs from its int64 value must have its target as the first refusal. No earlier check may refuse, and no earlier `if (cond) return/throw` may be taken. A return whose condition the model cannot evaluate is a FAIL. A throw on tensor metadata is recorded as a precondition the operands satisfy by construction.
  - Rows that fit in int must reach the target, and the target must pass.
  - Each model needs at least one refusing row that reaches the target.
  - Impossible inputs are skipped with a reason and recorded as not reached: odd K for int4, K not divisible by group_size, and K with no int group_size.
  - Operands:
    - D4 and D8e now use K = 2v with group_size 2.
    - D6c and D8c use `gs_for_k`. For K = 2^31 and 2^32 it keeps the old 2^30, so the GPU-line operands are unchanged. 4294967295 and 4294967301 → 3. INT_MAX → INT_MAX.
    - D6c gains a passing-side row at INT_MAX − 1, and D10c one at INT_MAX − 31.
  - `test_narrow_f2_models.py::test_k2_k_and_g_rows_use_group_size_above_one` pins the group_size > 1 rows.
- **R-G3.** `narrowf1_models.blend_rows`:
  - The start and bound are parsed from source as expressions (`j < ([^;]+)`) and evaluated. An unknown identifier is a FAIL.
  - Every visited j must lie in [0, S).
  - For each state (S, lo, hi), the union of all 256 threads' indices must equal the registered interval in `BLEND_INTERVALS`: [lo, hi) for loops #0 and #2, and [0, S) for the others.
  - The existing per-thread rows and their fields are kept, so `test_f2_rev1b_recorded_values` still passes on B.
- **R-G4.** `narrowf1_models.gather_rows`:
  - `lo = …` and `hi = …` are parsed from the `if (ld<T>(boundaries, mid) < x)` line and evaluated.
  - Each probe must lie in [0, nb).
  - The search must converge within `nb.bit_length()` steps, which is the binary-search bound, and end at the expected index.
  - It runs on three paths (right, left, split) and adds nb ∈ {1, 2, 3}.
- **N1.** `narrowi1_models.py:10` now reads `artifacts/narrowf1/gpu/<line>/VERDICT.json`. That is the one fix.
- **R-G5.**
  - Bitwise identity: K3 shows 0 per-ID differences, and refusal messages are equal. The staged `row0` line checks F = G bitwise at row0 = 2^40 and 0, and `cost_blend` checks B = E = G.
  - SASS identical, 840/840.
  - Lines re-staged on G with the pins resealed. GPU_LINES `modules`: G 56ce6349…, F d7bb57d9…, g1 7d8b5ed6…, plus the existing B, E and n2.

## row0 census

Receipts: `ROW0_CENSUS.json` and `ROW0_CENSUS_GREP.txt`. The L82 grep, plus rg over GRM `core/` and GRAPA `grapa/`, `scripts/`, `tests/`, `scratch_cc42/` and `scratch_cc57/`.

- **Package:**
  - The `__init__.py:1342-1359` and `1362-1375` wrappers pass the caller's row0 through. The bindings at `bindings.cpp:2658-2678` pass the int64 row0 unchanged; they check only Lq and window.
  - No other package caller exists.
  - The non-narrow tests use the default row0 of 0. `test_eng7` calls the kernel templates directly with row0 = 0.
- **GRM:**
  - `mistral7b_tc.py:283` and `:298` pass row0 = i, with i stepping through `range(0, L, blk)` and L = q.shape[2] (:264).
  - `gpt_oss20b_tc.py:492` passes row0 = i, with L = query.shape[2] (:479).
  - In both, 0 ≤ i < L ≤ 2^33 for any q that can exist, so the clamp is the identity there and their results are unchanged (by reading). Lines :463, :466, :469 and :759 are text only.
- **GRAPA:** `grapa/attention.py:16` is a docstring mention. There are no calls.
- **L89 evasion:** no bounded-blend caller routes row0 through another entry.
- **Out of scope:** the GEMM-attention row0 at `gemm_apa.cu:102` (REV2 Q3) is a separate inherited overflow. It is registered as a successor and not changed here.

## Diff summary

- **Product** (`NARROWF2_SOURCE.diff`, eb9ebb17…): 1 file, `kernels.cu`, +6 lines. That is a 2-line prior-art citation, the constant, a blank line, and two clamp lines with the bare tag `// NARROW-F2 R-G1`. `bindings.cpp` is unchanged.
- **Models:**
  - `narrowi1_models.py`: 81b65d7d → fcdf5505.
  - `narrowf1_models.py`: a9562858 → ba02829e.
  - Together: +218/−38.
- **Tests:** `test_narrow_i1_models.py` (2e18768f) and `test_narrow_f1_models.py` (fbda3826) are unchanged.

## Module sha256s

| Build | sha256 |
|---|---|
| B | fdc883d22ea4167dcd814976bbbd7fbbe1c3ccfa9c40111b199f7a741eac0999 |
| E | f58503bbcceb547dd162b29433f5bc3914c242fb9f31458022cb2b402bf1bf52 |
| F | d7bb57d9479b2fae411c48a9b5411c1676b7129302fec75c18af861919fa77f0 (not rebuilt) |
| G | 56ce63497c940982c836bc9151d4071af699978b29cae05b8c9b0818e8a16516 (source map 3eab4323…, 49 files, 18,894,368 B) |
| g1 | 7d8b5ed6846e675849abdfd2c08fef775dbb49aef0eac6473e0ffaff09ea3c21 (source map a8f0c488…) |
| n2 (NARROW-I1's, read only) | c0968ea9e11352cc190a3645a79594a29b2c4051ae5affada2045e02c0b21156 |

## Mutant table

| Mutant | Mutation | Killing row | Verdict |
|---|---|---|---|
| g1 | saturation dropped (both entries; `fprintf` marker); built | `test_narrow_f2_row0.py::test_k1_rev2_row0[0-apa_blend_softmax]`; row0 GPU line arm g1 staged | killed (8 of 16 tests fail) |
| g1b | bound ±2^31 (blend entry) | `test_k1_row0_between_2p31_and_bound[0-apa_blend_softmax]` | killed (3 of 16) |
| gm1 | D8c with group_size 1 (models copy) | `test_narrow_f2_models.py::test_k2_model_target_is_first_refusal[D8c]` | killed |
| gm2 | D4 checks K | `…first_refusal[D4]` | killed |
| gm3 | `if (S > 2147483647) return bulk;` before the guard | `…first_refusal[D2]` | killed |
| gm4 | `(int64_t)lo - tid` | `test_k2_site_interval_and_search[apa_blend_softmax_kernel2#0]` | killed |
| gm5 | `j < lo` | same | killed |
| gm6 | `lo = mid` | `test_k2_site_interval_and_search[apa_qg_kernel:mid]` | killed |

## Staged GPU lines

Run each line with `python3 -B -P scripts/narrowf2_gpu_line.py run <line>`, in the order listed in `GPU_LINES.json`. Every line uses `--max 540`.

| Line | Arms | --min | inner timeout | Dry-run exit |
|---|---|---|---|---|
| row0 (new; G against the exact model, F = G where F is defined, g1 killed) | G, F, g1 | 120 | 420 s | 78 |
| d1, d6c, d8c, d10c, d8a, d6b, d7 | B, G | 180 | 420 s | 78 each |
| d12 | B, G | 120 | 420 s | 78 |
| r6b_device | G | 120 | 420 s | 78 |
| n2 | G, n2 | 180 | 420 s | 78 |
| cost_blend, cost_gemm | E, G, B | 240 | 420 s | 78 each |
| g4_B_01..10, g4_G_01..10 | B or G | 480 | 500 s | 78 each |

After the lines: `python3 -B -P scripts/narrowf2_suite.py compare gpu_B gpu_G artifacts/narrowf2/K5_GPU_SUITE_COMPARE.json`.

## CHANGELOG entry

```
## 2026-12-14 — NARROW-F2 (orders/NARROW_F2_REV2_FIXES.md), commit:
- apa_blend_softmax and apa_blend_softmax_sink saturate row0 to [-2^33, 2^33] on the host before launch (R-G1, REV2
  R2-B1). The clamped causal endpoints (hi, lo) equal exact integer arithmetic for every int64 row0, since S and Lq are
  at most INT_MAX. No new refusal; the kernels' device code is unchanged.
- Lab models: every model row must reach its target check as the first refusal, with group_size > 1 for the K and G
  models and impossible inputs skipped with a reason (R-G2); the blend model checks each loop's index interval from the
  parsed start and bound (R-G3); the gather model evaluates the parsed update expressions and requires convergence
  within the binary-search step bound (R-G4); the G5 docstring names the verdict directory it reads (N1).
```

## Deviations

1. **L56(b) repairs, 3 of 3 used:**
   - `narrowf2_sass.py`: the normalisation was extended to `_cu_<8 hex>_<digits>`. The first run showed 14 gemm_apa/paint_raster names that existed only on one side, each keyed per build.
   - `narrowf2_gpu_verdict.py`: g1's comparison used exact equality on 1/3. The drive caught it, and it now uses the same 1e-6 rule as G.
   - `narrowf2_gpu_cases.py`: a boolean contract fact was always false (`overflow_on_F`). The host proof caught it, and it is now a string fact.
2. **Slips before any gate receipt:**
   - the gm3 search string in `test_narrow_f2_models.py`;
   - a no-op row-recording condition in `narrowf2_row0_model.py`.
3. **In-memory substitutions ran before `MUTANTS.json` was written,** as development checks of the models. Every registered mutant run is after 04:23:28Z.
4. **A grep was moved to the background.** The first consumer grep over the whole GRAPA root passed 120 s, and the harness moved it to the background. I stopped my own task and re-ran scoped `rg` searches.
5. **Host disassembly differs beyond the clamp.** See K4: the module is stripped, so the hunks cannot be attributed to functions.
6. **N1 path:** see above. G5 (ii) stays provisional for the new lines unless the path moves.
7. **The n2 line reads `/tmp/narrowi1_mut/n2`,** a sha check only, as F1 did.
8. **Lease-side environment.** The lease side ran with CUDA_VISIBLE_DEVICES unset; that is the seat's default, nothing was removed. bwrap's /dev has 0 NVIDIA nodes (`LEASE_SIDE_DEV.txt`). The receipt's in-script `grep -c` printed 1 because a PATH grep wrapper was used.
9. **Tag placement.** The bare tags end the clamp lines, in F1's form. I read "never in mid-line" as allowing this.
10. **D4 and D8e `effect_on_B` changed.** These info fields follow the new group_size 2 operands. No GPU_FIT operand changed.
11. **The F suite ran in 2 budget chunks and G in 1.** The comparison is per ID, so the chunking does not affect it.
12. **row0 depends on undefined behaviour in g1.** If g1's undefined-behaviour build happens to produce the exact values, that line FAILs, as registered.
13. **Extra marker in gm6's record.** Its killing record also holds `NARROWF2 gm6while`, an artefact of concatenating two source lines. `NARROWF2 gm6` is present.

## Files written (W = `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1`)

- **Product:** W/tensor_cuda/src/kernels.cu
- **Models:** W/scripts/narrowi1_models.py, W/scripts/narrowf1_models.py
- **Tests (new):** W/tensor_cuda/tests/test_narrow_f2_row0.py, W/tensor_cuda/tests/test_narrow_f2_models.py, W/tensor_cuda/tests/test_narrow_f2_refusals.py
  - `test_narrow_f2_refusals.py` is a copy of `test_narrow_f1_refusals.py` (81d9de51 → 8a93e328).
- **Lab, L08 copies** (sha before → after):
  - build 3c1add91 → a0e56f27
  - sass 0dd468a4 → 567fcba6
  - suite b5b45f3d → 173b5c15
  - probe fd3ad7d9 → 41c7fed3
  - gpu_line d06e329a → 99372e86
  - gpu_step f69172f0 → 48578ac2
  - gpu_cases ad5dff16 → 24d06de0
  - gpu_verdict 5a190388 → 5b254908
  - gpu_suite 1e12feb9 → 4b72eae7
  - host_proof 2d6e26d6 → 42779f12
- **Lab, new:** W/scripts/narrowf2_k0.py, W/scripts/narrowf2_mutants.py, W/scripts/narrowf2_row0_model.py
- **Artifacts:** W/artifacts/narrowf2/ (all of it). Most `*.json` files there are git-ignored, so the commit needs `git status --ignored`.
- **Build G:** W/tensor_cuda/build-narrowf2/ (68 MB)
- **Logs:** W/logs/narrowf2_k3_cpu_F.log, W/logs/narrowf2_k3_cpu_G.log
- **Left in /tmp (nothing deleted):**
  - /tmp/narrowf2_mut (88 MB);
  - /tmp/narrowf2_suite (5.1 GB; mirrors B, F and G, rebuilt from the receipts if lost);
  - /tmp/narrowf2_tmp (24 MB).

## Ledger (EST, 2026-12-14)

| Time | Step |
|---|---|
| 22:31 | Read the order, rules and REV2 |
| 22:38 | L01, L58 |
| 22:39 | K0 |
| 22:40 | Product edit |
| 22:40–22:46 | Build G |
| 22:47–22:50 | K4 |
| 22:50–23:00 | K1 model, model edits, K1/K2 tests |
| 23:00 | K3 refusals |
| 23:01–23:21 | K3 suite F, then G |
| 23:23 | `MUTANTS.json` |
| 23:24 | Mutant runs |
| 23:25–23:31 | g1 build |
| 23:32–23:39 | GPU scripts, host proof, stage, dry runs, lease side |
| 23:40 | Census |

- MemAvailable was at least 19.4 GB at every start.
- Free space stayed at or above 80 GB on /mnt/ForgeRealm and 46 GB on /.
- At most one CPU-busy process of mine ran at a time.

## Prior art

- **CERT C INT32-C** (no signed overflow) and **saturating arithmetic** (C23 `ckd_add`, GCC/Clang `__builtin_add_overflow`): taken for R-G1, the idea of saturating the operand before the endpoint arithmetic. The 2^33 bound and its every-row0 proof are mine. No other prior art known to me.
- **C17 6.3.1.8 / 6.5** (conversions, signed overflow): the evaluator rules reused from F1.
- **Bloch (2006):** the binary-search midpoint. The step bound `nb.bit_length()` is the standard bound for binary search. A source for it is unverified; lead to check the search term "binary search worst-case comparisons floor(log2 n)+1".
- **Mutation testing** (DeMillo, Lipton and Sayward, 1978): K6 and K2's substitutions.
- **Differential testing of builds** (McKeeman, 1998): unverified, lead to check.
- **This repo's prior rounds:** F1's model evaluator, probe, suite runner, mutant runner, ENG3's CUDA call counter, and cuobjdump per-function SASS comparison (with nvcc build-key normalisation as in DS1DEF F2).
- **No prior art known to me for:**
  - the early-exit analysis in the R-G2 model;
  - the per-state interval-union check in the R-G3 model.

2156 failed, 1390 passed, 674 skipped, 1969 errors in 487.97s (0:08:07)

## Lead notes

- **Checked on disk:**
  - Build G `56ce6349…6516`.
  - The working-tree engine diff hashes to `NARROWF2_SOURCE.diff` (`eb9ebb17…`): one constant and two clamp lines in `kernels.cu`.
  - `GPU_LINES.json` `588fb926…` and `MUTANTS.json` `624e41ff…`.
  - `K3_CPU_COMPARE.json`: PASS with no differences.
  - `K3_REFUSALS_F_G.json`: 111 PASS, 0 differences.
  - `SASS_F_G.json`: 840 identical, none differing.
  - `MUTANT_RESULTS.json`: 8 killed.
  - `K1_ROW0_G.json`: pass.
- **Host disassembly (deviation 5).**
  - With symbols stripped, the about 4,272 differing host `.text` lines cannot be attributed to functions.
  - The source diff is the clamp only. SASS is identical, so the device code has no change.
  - The lead reads the host shift as layout movement after the inserted host lines, the same class as DS1DEF F2's 20 moved `lea` references.
  - The confirm review reads the source diff.
- **N1 path (deviation 6).** NARROW-I1's G5 (ii) model compares against `artifacts/narrowf1/gpu`, but the re-staged lines write to `artifacts/narrowf2/gpu`.
  - G5 (ii) therefore stays provisional for these lines until that one lab path is pointed at `narrowf2`.
  - This is a lab-script change for a seat, folded into the next round on this lane; it is not a product item.
  - The GPU lines' own verdicts (`narrowf2_gpu_verdict.py`) gate the round, not G5 (ii).
- **Successor registered.** The GEMM-attention `row0` at `gemm_apa.cu:102` is a separate inherited overflow (REV2 Q3), outside NARROW's entries.
- **Next:**
  - GRM's T21a runs these 33 lines in place of F1's 32.
  - A Codex confirm review reads F2's diff only.
