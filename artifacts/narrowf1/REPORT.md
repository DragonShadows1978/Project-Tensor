# NARROW-F1: report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order 987411c1d).

NARROW-F1 report (Claude Opus 5.5, high effort; order `orders/NARROW_F1_REV1B_FIXES.md` at 987411c1d)

The seat's part passes. F0 to F5, F7 (all 8 mutants killed on the CPU) and F8 pass. F6 is staged: 32 GPU lines, every dry run exits 78. The round is accepted only once your GPU lines pass; they replace NARROW-I1's 30 lines in T21a.

Two things need your attention:
- **f7 was split and is killed on the CPU, not by the GPU line.** It became f7a and f7b, one per device comparison. R-F8 allows a CPU row when one can be built without a GPU, and one can: zero-element tensors labelled `cuda:0` hold no memory.
- **F's module gains a second 64-bit division helper (Deviation 9).** The two float32 blend kernel variants also change code shape. The cost line measures this.

## Gates

| Gate | Result | Receipt (under `artifacts/narrowf1/`) |
|---|---|---|
| F0 re-locate | **PASS**. 52/52 REV1B cites and L99 readings found at their cited lines at bd6367061; 0 moved. NARROW-I1's G1 census re-run on this base: 528 sites, 0 DR / 440 GU / 88 HM / 0 UC, row for row equal to `census_E_final`. B3 and B4 line arithmetic re-checked by the F2 model on B's source: lo+tid = 2147483648 at lo = 2147483646, tid = 2; j = 2147483392 + 256; k0 = 2147483632 + 16; gather sum 2415919105 wraps to mid −939524096 | `F0_CITES.json`, `census_F0_base/G1_RESULT.json`, `F2_MODELS_B.json` |
| F1 refusal rows | **PASS**. Build F: 111/111 (the 14 F1 rows, plus NARROW-I1's 97-row catalogue including the 2 new R-F8 rows), each refusal with its exact message and 0 CUDA calls. Build E: 109 pass and 2 rank-0 rows not run. Build B: 12 pass, 2 not run | `f1/{F,E,B}/junit.xml`, `f1/*/rows/` |
| F2 arithmetic models | **PASS**. On F, all 15 gated sites are in range over the sample plus REV1B's operands (36/36 tests). On B, every overflow site overflows on REV1B's operands, and REV1B's recorded values are reproduced exactly. On E's source, 15 tests fail as expected | `F2_MODELS_{F,E,B}.json`, `f2/*.xml` |
| F3 census on F | **PASS**. 528 sites: 0 DR / 440 GU / 88 HM / 0 UC. No new unclassified row, and no class change against E. The only changes are citation line shifts from inserted lines | `census_F3/G1_RESULT.json` |
| F4 CPU suite, E against F | **PASS**. 6,188 IDs, 0 differences; each arm 1390 passed / 2156 failed / 1968 error / 674 skipped; same collection error | `F4_CPU_COMPARE.json`, `INTENDED_CHANGES.json` |
| F5 models and rows | **PASS**. T1: all 3 in-memory mutations caught (the committed model passed all 3). T2: every D8d input is divisible and reaches the bytes check. T3: D6a, D8a and D10a predict "invalid launch". The rows file now has 97 rows (2 device rows), and the cached rows list 3616 bytes | `F5_MODELS_ROWS.json`, `f5/test_narrow_i1_models_F.xml` (31/31) |
| F6 GPU | **STAGED**. 32 lines, dry runs all exit 78; lease side all exit 3 (R-8 "not run"), nothing left on disk | `GPU_LINES.json`, `gpu_dry/`, `LEASE_SIDE.json`, `HOST_PROOF.json`, `GPU_VERDICT_DRIVE.json` |
| F7 mutants | **PASS**: 8/8 killed on the CPU, each with its marker in the killing row. No GPU-only mutant remains | `MUTANTS.json` (5b07904f…, written 02:03:41Z before any mutant ran), `MUTANT_RESULTS.json` |
| F8 scope | **PASS**. Writes only in the writable set (git status checked); HEAD unchanged; no GPU use (only `--status`, dry runs, and bwrap runs with no device nodes); nothing deleted | |

## Rulings: change and evidence

- **R-F1 (rank-0).**
  - Census over the touched entries (`OPCENSUS_base.json`, `OPCENSUS_F.json`): the only unguarded reads were `Tensor.sort` (`t.shape().back()`) and `apa_blend_softmax` (`bulk.shape[nd-1]`).
  - Already guarded:
    - sink: ndim≠4 refusal comes first;
    - int4: `validate_int4_x`;
    - intn: `x.ndim()<1`;
    - mxfp4: validators plus `x.ndim()<1`;
    - the three GEMM-attention entries: rank-4 `validate`.
  - `apa_quantize_gather` reads no last axis. A rank-0 rotated is one element with a defined B result, so refusing it would be forbidden. No change there; row `RF1_gather_rank0` shows it reaches the device on F, E and B.
  - Added refusals:
    - `Tensor.sort: t must have rank >= 1 (got a rank-0 tensor); refused`
    - `apa_blend_softmax: bulk must have rank >= 1 (got a rank-0 tensor); refused`
  - Both refuse on F with 0 calls and are not run on E or B.
- **R-F2.** `int mid = lo + (hi - lo) / 2;`.
  - F2 shows no overflow at any sampled nb.
  - At every step, mid equals the reference ⌊(lo+hi)/2⌋, so the index sequence is identical wherever B is defined.
- **R-F3.** All 12 column loops in the two blend kernels use an `int64_t j`; the bounded init is `(int64_t)lo + tid`. Nothing else is widened, and no accepted operand is refused. F2 shows all 12 loops in range.
- **R-F4.** The int4 and intn tile loops use `int64_t k0`, and `kx`/`kw` are `(int)k0 + threadIdx.{x,y}`. k0 ≤ 2147483632, so that cast is exact and kx, kw keep B's int and unsigned arithmetic. mxfp4 is unchanged: K is a multiple of 32, and F2's info row shows no overflow.
- **R-F5.** `if (rank.dtype != bulk.dtype) throw "apa_blend_softmax: dtype mismatch"`, before the rank-0 check and any allocation. Rows RF5 (both directions) refuse on F with 0 calls; E and B reach the launch, matching REV1B B5. GRM's two blend callers form bulk and rank from the same query block against compute-dtype keys, so they are unaffected.
- **R-F6.**
  - int4: M is computed and the M and N refusals run before the `K == 0` return.
  - intn: K ≤ 0 is refused in its validator, and its only early return follows the checks.
  - mxfp4: the M/N checks already precede its K = 0 handling.
  - Rows: RF6_int4_k0_N and RF6_int4_k0_M are refused on F. E and B returned (0, 2147483648) and (2147483648, 0), as REV1B P1 recorded. The INT_MAX pairs and the [2,3] zero fill are unchanged on F, E and B.
- **R-F7.** `narrowi1_models.py`:
  - **T1:** the target check itself must refuse, as an unconditional top-level statement before `NDArray out`.
  - **T2:** D8d inputs come from `intn_bytes3_ops`, which finds a divisible K with G ≤ INT_MAX; `REACH_REQUIRED = {D8d}`.
  - **T3:** `tile_effect` predicts "invalid launch" when ⌈M/16⌉ > 65535.
  - `gpu_compare` now reads `artifacts/narrowf1/gpu/`.
  - The d8a line's B expectation is now "raises `invalid configuration argument`".
  - `test_narrow_i1_models.py` gains 7 tests. On F all 31 pass; on B's source 22 fail.
- **R-F8.**
  - Rows `R6b_device_boundaries` and `R6b_device_codebook` refuse on F and E with 0 calls.
  - They kill f7a and f7b, which otherwise reach the codebook-size refusal instead.
  - r6b_device is re-staged with both calls.
- **N1.** The cached gsa rows add the k_codes and k_scales shapes, taking the bytes from 3072 to 3616 (REV1B P6's figure). That is the one fix.
- **R-F9 (identity).**
  - F4: 0 differences over 6,188 IDs.
  - F2: index sequences are identical where B is defined.
  - SASS, E against F (`SASS_E_F.json`): 545 matched functions identical. The 18 differing are exactly the int4 and intn tile kernels (3 dtypes each) and both blend kernels (6 each). `apa_qg_kernel` also differs in its float variant: 48 to 56 instructions; the other two are equal in length.
  - The staged cost lines check B = E = F bitwise on 21 calls across 3 dtypes.

## Census summary

- **L82 grep:** 21 hits at base.
- **Reads:** 2 unguarded rank-0 reads (sort, blend), now 0. The other flags from my heuristic are either inside string literals or guarded inside a called validator, classified by reading.
- **Early returns:** 1 return ahead of the M/N refusals (int4:4894), now 0.
- **Index loops:** 1 midpoint, 12 blend loops, int4/intn k0, kx and kw, mxfp4 (info).
- **Callers and consumers:**
  - package: `__init__.py` wrappers, and `quant.py:126`;
  - GRM product: `mistral7b_tc.py:137,141,283,298`, `gpt_oss20b_tc.py:492,1020,1027,1042,1044`, `gemma4_tc.py:129,591,676`, `qwen38_tc.py:1353`;
  - GRAPA: `codebooks.py:80`;
  - Voice: 0.
- **Roles (L90):** product 2, test 3 (2 new, 1 changed), harness 21 (19 new, 2 edited), consumer 0 written.

## Diff summary

2 files, +32/−20 (`NARROWF1_SOURCE.diff` 3347df55…):
- **bindings.cpp:** the sort rank-0 refusal.
- **kernels.cu:**
  - the gather midpoint;
  - 12 blend counters widened;
  - 2 tile counters widened, with kx and kw casts;
  - blend dtype and rank-0 refusals;
  - int4's M/N checks moved ahead of `K == 0`;
  - 5 prior-art citation lines and bare tags.

## Module sha256s

| Build | sha256 |
|---|---|
| B | fdc883d22ea4167dcd814976bbbd7fbbe1c3ccfa9c40111b199f7a741eac0999 |
| E | f58503bbcceb547dd162b29433f5bc3914c242fb9f31458022cb2b402bf1bf52 |
| F | d7bb57d9479b2fae411c48a9b5411c1676b7129302fec75c18af861919fa77f0 (source map 4d692143…, 49 files) |
| f1 | d6cdbafcb3810131443a0ac62674222037ceeaf7d3fe587d6aae687f0edb639f |
| f5 | 0f70f843389723f5bffd6eccd1817a3680653e79bd5f6586ba393ec72e249aa0 |
| f6 | 23172fc119d32db1e397bf018d7d4930ae548bc6c4f15d48c3a26d018cb29a4a |
| f7a | 4feb832bba291b23ba7a05d436b1cbe46547bb2bc4db7cfc5cb30fe57c0a2062 |
| f7b | ae2edbc54583a4d183efb0740108a49ea3a473268ab755a652e20f207ba22950 |
| n2 (NARROW-I1's, read only) | c0968ea9e11352cc190a3645a79594a29b2c4051ae5affada2045e02c0b21156 |

## Mutant table

| Mutant | Mutation | Killing test | Verdict |
|---|---|---|---|
| f1 | sort rank-0 refusal dropped | `test_f1_row[RF1_sort_rank0]` | killed (child SIGSEGV rc −11 after its marker; this is REV1B B1's read) |
| f2 | midpoint back to `(lo + hi) >> 1` | `test_f2_site_in_range[apa_qg_kernel:mid]` | killed |
| f3 | blend index back to 32 bits | `test_f2_site_in_range[apa_blend_softmax_kernel2#0]` | killed |
| f4 | tile counter back to 32 bits | `test_f2_site_in_range[int4_gemm_fused_kernel:k0]` | killed |
| f5 | dtype check dropped | `test_f1_row[RF5_blend_f32_f16]` | killed |
| f6 | M/N after the `K == 0` return | `test_f1_row[RF6_int4_k0_N]` | killed |
| f7a | boundaries device comparison dropped | `test_i1_catalogue[R6b_device_boundaries]` | killed |
| f7b | codebook device comparison dropped | `test_i1_catalogue[R6b_device_codebook]` | killed |

## Staged GPU lines

Run each with `python3 -B -P scripts/narrowf1_gpu_line.py run <line>`, in the order given in `GPU_LINES.json` (8fb1968c…). Every line uses `--max 540`.

| Line | Arms | --min | inner timeout | Dry-run exit |
|---|---|---|---|---|
| d1, d6c, d8c, d10c, d6b, d7 | B, F | 180 | 420 s | 78 each |
| d8a (B expected: invalid launch) | B, F | 180 | 420 s | 78 |
| d12 | B, F | 120 | 420 s | 78 |
| r6b_device (2 calls) | F | 120 | 420 s | 78 |
| n2 | F, n2 | 180 | 420 s | 78 |
| cost_blend (R-F3, reported only) | E, F, B | 240 | 420 s | 78 |
| cost_gemm (R-F4, reported only) | E, F, B | 240 | 420 s | 78 |
| g4_B_01..10, g4_F_01..10 | B or F | 480 | 500 s | 78 each |

After the lines: `python3 -B -P scripts/narrowf1_suite.py compare gpu_B gpu_F artifacts/narrowf1/F6_GPU_SUITE_COMPARE.json`.

## CHANGELOG entry

```
## 2026-12-14 — NARROW-F1 (orders/NARROW_F1_REV1B_FIXES.md), commit:
- Tensor.sort and apa_blend_softmax refuse a rank-0 operand before reading its last axis (R-F1).
- apa_quantize_gather's binary search computes its midpoint as lo + (hi - lo) / 2 (R-F2).
- apa_blend_softmax and apa_blend_softmax_sink kernels use 64-bit column counters; int4 and intn tile GEMM kernels
  use a 64-bit k-tile counter (R-F3, R-F4). No accepted operand is refused; results are unchanged where the old
  arithmetic did not overflow.
- apa_blend_softmax refuses a rank whose dtype differs from bulk's ("apa_blend_softmax: dtype mismatch") (R-F5).
- int4_linear_fused refuses M or N above INT_MAX before its K == 0 zero fill (R-F6).
```

## Deviations

1. **One command was moved to the background.** The E suite run passed the tool's 10-minute foreground limit. While it ran I only wrote files; no other CPU-busy process of mine ran.
2. **L56(b) repairs (exceptions in my own scripts):**
   - `narrowf1_opcensus.py`: wrong signature strings, 1 repair;
   - `narrowf1_models.py`: cast parser KeyError, 1 repair.

   Two logic bugs were fixed before any gate receipt:
   - the comment stripping in the T1 unconditional test, caught by a false D4 FAIL on F;
   - the cost-case contract encoding, caught by the host proof.
3. **f7 is f7a and f7b, killed by CPU rows (R-F8's alternative).** No GPU mutant line is staged.
4. **f2 to f4 are source-only.** They are model-killed and not built; their mutated text is B's or E's compiled form.
5. **The F4 runner excludes the `test_narrow_*` files**, extending NARROW-I1's own exclusion. Their 156 new IDs are listed in `INTENDED_CHANGES.json` and run in F1, F2 and F5.
6. **`test_narrow_i1_refusals.py` is unchanged and was not run.** Its probe writes `/tmp/narrowi1_tmp`. Its catalogue was run through `test_narrow_f1_refusals.py::test_i1_catalogue` with the copied probe.
7. **Lease-side runs used the default environment**, with CUDA_VISIBLE_DEVICES unset (as NARROW-I1 Deviation 12); no NVIDIA nodes were present in bwrap.
8. **Message choices:** R-F5's message takes the sink's form, which names the entry but not the operand. The two rank-0 messages are my wording.
9. **SASS finding:**
   - F's module contains a second `__cuda_sm20_div_u64` helper.
   - The float32 blend kernels change shape: unbounded 680 → 296 instructions; bounded gains 2 CALLs, consistent with a 64-bit trip-count division.
   - The cost lines (fp16, fp32 and bf16) will show the cost.
   - If it matters, an unsigned 32-bit counter is an overflow-free alternative. Not implemented, since the ruling names 64-bit.
10. **Existing comments in kernels.cu and bindings.cpp were not leaned.** The order limits engine edits to the ruled changes.
11. **The n2 line uses NARROW-I1's module** at `/tmp/narrowi1_mut/n2` (read only), now with F as its base arm.
12. **F4 compare JSON keys:** keys "B"/"E" hold series cpu_E and cpu_F respectively (the copied runner's labels).

## Files written (W = `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1`)

- **Product:** W/tensor_cuda/src/kernels.cu, W/tensor_cuda/src/bindings.cpp
- **Tests:**
  - new: W/tensor_cuda/tests/test_narrow_f1_refusals.py, W/tensor_cuda/tests/test_narrow_f1_models.py
  - edited: W/tensor_cuda/tests/test_narrow_i1_models.py (ada71486 → 2e18768f)
- **Lab, edited:** W/scripts/narrowi1_rows.py (789f584c → 9847f044), W/scripts/narrowi1_models.py (286342dd → 81b65d7d)
- **Lab, new:** W/scripts/narrowf1_{build,census,census_after,wconv,suite,probe,gpu_line,gpu_step,gpu_cases,gpu_verdict,gpu_suite,host_proof}.py
  - These are L08 copies; changed literals are in the diffs against the narrowi1 originals.
  - Copy pairs, sha256 before → after:
    - build 7540e328 → 3c1add91
    - census 234c8878 → 20cb8e83
    - wconv 27a30d0e → 7162e638
    - census_after a290dbb0 → c9effceb
    - suite 5d7e38ed → b5b45f3d
    - probe 4f75fa64 → fd3ad7d9
    - gpu_line 03fa1eb0 → d06e329a
    - gpu_step d0676d47 → f69172f0
    - gpu_cases df22f506 → ad5dff16
    - gpu_verdict cc6dd59d → 5a190388
    - gpu_suite cf8931bf → 1e12feb9
    - host_proof 4dc68ce2 → 2d6e26d6
- **Lab, new and original:** W/scripts/narrowf1_{f0,f5,models,mutants,opcensus,rows,sass}.py
- **Artifacts:** everything under W/artifacts/narrowf1/. Most `*.json` files are git-ignored, so the commit needs `git status --ignored`.
- **Build F:** W/tensor_cuda/build-narrowf1/F/ (68 MB)
- **Logs:** W/logs/narrowf1_f4_cpu_{E,F}.log
- **Left in /tmp (nothing deleted):**
  - /tmp/narrowf1_mut (347 MB);
  - /tmp/narrowf1_suite (4.9 GB; the B and F mirrors are rebuilt by the runner if lost);
  - /tmp/narrowf1_census (223 MB);
  - /tmp/narrowf1_tmp.

## Ledger (EST, 2026-12-14)

| Time | Step |
|---|---|
| 20:09 | Read the order, rules and review |
| 20:18 | L01 and L58 |
| 20:19–20:24 | F0 |
| 20:26 | Product edits |
| 20:29–20:35 | Build F |
| 20:36–20:45 | F2, the rows and models edits, F1 |
| 20:45–20:50 | F5, F3 |
| 20:51 | `INTENDED_CHANGES.json` |
| 20:52–21:13 | F4 |
| 21:03 | `MUTANTS.json` |
| 21:13–21:51 | Mutants |
| 21:52–22:13 | GPU staging, host proof, SASS, re-stage, dry runs, lease side |

MemAvailable stayed between 17.5 and 21.4 GB. Free space never fell below 52 GB on /mnt/ForgeRealm or 54 GB on /.

## Prior art

- **CERT C INT31-C and INT32-C** (range check; no signed overflow): taken for R-F1, R-F3 and R-F4.
- **Bloch (2006), "Nearly All Binary Searches and Mergesorts are Broken":** the midpoint form, taken whole for R-F2.
- **CUDA C++ Programming Guide grid limit** (grid.y ≤ 65535; kernels.cu kMaxGridY): the T3 predictions.
- **C17 6.3.1.8 / 6.5** (conversions, signed overflow): the F2 evaluator's rules. The evaluator itself: no prior art known to me.
- **Mutation testing** (DeMillo, Lipton and Sayward, 1978): F7.
- **Boundary-value analysis** (Myers, 1979): the pair rows.
- **This repo's prior rounds:**
  - ENG3's LD_PRELOAD counter;
  - ENG6's `check_int_value`;
  - difflib Ratcliff/Obershelp (1988) in the copied census;
  - cuobjdump per-function SASS comparison, as in earlier ENG rounds.
- **Differential testing of builds** (McKeeman, 1998): unverified, lead to check.
- **No prior art known to me for:** the zero-element `cuda:0` tensors used as the R-F8 CPU row, and the divisible-K search for D8d.

Verbatim suite line (Build F, F4):

2156 failed, 1390 passed, 674 skipped, 1969 errors in 479.17s (0:07:59)

## Lead notes

- **Checked on disk:**
  - Build F `d7bb57d9…77f0` (`tensor_cuda/build-narrowf1/F/build/module/`);
  - the working-tree engine diff hashes to `NARROWF1_SOURCE.diff` (`3347df55…`);
  - `MUTANTS.json` `5b07904f…` and `GPU_LINES.json` `8fb1968c…`;
  - `F4_CPU_COMPARE.json` verdict PASS with no differences;
  - `census_F3/G1_RESULT.json` PASS (88 harmless, 440 guarded, 0 reachable);
  - `F5_MODELS_ROWS.json` PASS;
  - `MUTANT_RESULTS.json`: 8 killed.
- **f7 was killed on the CPU** by zero-element `cuda:0`-labelled tensors. R-F8 allowed this alternative, and no GPU mutant line remains.
- **Deviation 9 (SASS shape) is a cost question, not a correctness one.** The float32 blend kernels gained a 64-bit division helper, and their instruction counts changed. The report-only cost lines `cost_blend` and `cost_gemm` (E, F, B, three dtypes) measure it in T21a.
  - These kernels are on GRM's decode path (`mistral7b_tc.py:283,298`, `gpt_oss20b_tc.py:492`).
  - If the cost is material, the seat's named alternative is an unsigned 32-bit counter, which is also overflow-free. It would go to an A/B, not into this round.
- **Re-merge needed:** ENG8-H's base (`ed595ee10`) merged `narrowi1` before this round, so its branch needs a re-merge of `narrowi1` after its own round.
- **Next:**
  - GRM's T21a runs these 32 lines in place of NARROW-I1's 30.
  - Then a Codex confirm review, with the same "not opened" list as REV1B, plus `test_narrow_f1_refusals.py` and `narrowf1_probe.py`.
