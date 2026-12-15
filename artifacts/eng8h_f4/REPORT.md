# ENG8H-F4: report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order 9761507c5).

The seat's part of ENG8H-F4 passes on Build H3: GHI0, GHI1, GHI2, GHI3, GHI5 and GHI6 pass, and GHI4 is staged with all 8 dry runs exiting 78. The round is not accepted until you run the 8 GPU lines.

Two things need your decision:
- **Four existing tests now fail, as R-HI1 requires.** They are ENG8H-F3's A1-2 rows, and they check for A1-2's old outcomes. L38 does not let me edit them, so I registered them in `INTENDED_CHANGES.json` as passed → failed. Someone needs to order them rebased or retired.
- **R-HI1 changes more messages than its "Message changes" bullet lists.** Two further groups change, as the class bullet ("a host onehot of any extents") requires:
  - an empty host onehot that cannot broadcast with the logits, or has the wrong dtype: H2 gave the broadcast or dtype error after 3 or 6 launches;
  - zero-prefix logits with a non-empty host onehot (for example [0,3] with [1,3]): H2 gave "reduce: out …" with no work.

  Both now give "ew_binary: a must be a CUDA tensor (got host storage)", and the CHANGELOG entry records them. Where Build B raised its error with no CUDA call before it (logits [0,3] with onehot [2,4]), B's broadcast error still comes first.

## Gates
| Gate | Verdict | Receipt (`artifacts/eng8h_f4/`) |
|---|---|---|
| GHI0 | **PASS**: R4-01, R4-02 and R4-04 all reproduced (on H2, with G and the reproduction build as references) | `GHI0_REPRO.json`, `repro/` |
| GHI1 | **PASS**: 16 class rows, 7 logits-first rows, 11 controls, 14 parser rows and 7 lint tree rows | `GHI1_ROWS.json` (expectations registered first in `GHI1_EXPECTED.json`, 19:00 UTC, from H2's rows only) |
| GHI2 | **PASS** | `MULTI_CALL_CENSUS.json` |
| GHI3 | **PASS** in both lanes: 18 registered differences each, 0 unexpected | `GHI3_CPU{99,EMPTY}_COMPARE.json` (`INTENDED_CHANGES.json` written 19:35:54 UTC, before the gate) |
| GHI4 | **STAGED**: 8 lines, every dry run exits 78 | `GPU_LINES.json`, `gpu_dry/`, `HOST_PROOF.json`, `LEASE_SIDE.json` |
| GHI5 | **PASS**: mHI1 and mHI2 both killed, each with its marker | `MUTANTS.json` (registered 19:13:32 UTC, before any mutant), `MUTANT_RESULTS.json` |
| GHI6 | **PASS** (details below) | `GHI6_SCOPE.json`, `SOURCE_MAPS.json` |

GHI6 details:
- All 264 files written since the order commit are in the writable set, apart from 56 files at your T25 paths.
- HEAD has moved from the order commit to your commit `3a920b9ff`, which touches only `artifacts/eng8h_f3/`.
- No file in the earlier rounds' /tmp trees (`/tmp/eng8h_*`, `/tmp/eng8hf1_*`, `/tmp/eng8hf2_*`) changed.
- There are no git writes and no stash.

## Diff summary
Product: 3 files, +8/−18 (`source.diff`, sha256 078c9d5e…).
- **`ops.cpp`, `cross_entropy`:**
  - A1-2's probe, its swallowed exception and its one-element surrogate are removed (12 lines).
  - F2's deferred check is now armed whenever the logits are on CUDA, and it covers an empty onehot: `lg.device.is_cuda(), true);  // ENG8H-F4 R-HI1`.
- **`core.h`:** the `DeferredStorageCheck` constructor gains `bool include_empty = false`, and the class gains a member `bool include_empty;`.
- **`kernels.cu`:**
  - the constructor stores `include_empty`;
  - the deferred check now reads `if (op.second && (op.second->numel() > 0 || d->include_empty) && !op.second->device.is_cuda())`, with a prior-art comment at the site;
  - every other user keeps the default, and the direct check (R-H2's empty exemption) is unchanged.

Lint (`lint_change.diff`, sha256 a7cb9d07…; lint sha256 2510b529… → fc936392…):
- **R-HI3:** `diff_body` splits lines on `"\n"` only.
- **R-HI3:** `diff_lint` decodes diff's output bytes itself. Python's text mode would otherwise turn every CR into a line break before the parser sees it.
- **R-HI4:** 8 allowlist rows for R-HI1's lines; A1-2's 11 keys (12 lines) removed.
- **GH0 lint on H3's tree: PASS.** 145 guarded statements, 201 launches; every allowlist key is used exactly up to its count (99 keys, 102 lines).

Tests (`test_change.diff`, sha256 65ad0325…, 0 removed lines): 14 new IDs.
- 9 class rows that must be refused with no work.
- 3 rows where the earlier validation error must come first: rank-0 logits, the reduce output's byte-size overflow, and the [0,3]/[2,4] broadcast error.
- 1 all-CUDA row that is served.
- 1 GPU-lane row.

## Module sha256 and source-map comparison
| Build | module sha256 | source map |
|---|---|---|
| H2 (reference) | cbcc2b7f6364f86a96f412273ce41eb7779a683d388dfc6af182523829f5f42c | d4c0a825… |
| **H3** | **01b4f8cd6c89ac640b2292e0ae4cb85711bc8f4293afd7ebdfd81c2700d65f2a** | 59924f60ac7af4ac5ece27602e7b963f95ade7bfee15b5bebd47f3bb52306703 |
| reproduction build (`/tmp/eng8hf4_repro/build`) | cb055373f8c55577b4c9dcab8e3f65bfcd715379421375f3585fe101aed2128e | 3f1ab6d6… |
| mHI1 (`/tmp/eng8hf4_mut/build`) | 1128aa4cf8d7b1b702b841d24e04c24660a171b821f1a454a21c737d571e94b8 | 40311d13… |

`SOURCE_MAPS.json`: **PASS**. The reproduction build never reaches H3.
- Reproduction build vs H2: only `ops.cpp` differs (one injected test-only line, `repro/R4_02_injection.diff`).
- H3 vs H2: `core.h`, `kernels.cu` and `ops.cpp` differ.
- H3 vs mHI1: only `kernels.cu` differs.
- H3's sources equal the worktree's.

## Reproduction receipts (GHI0)
- **R4-01, the absurd view** (CUDA logits [1,0]; host onehot = empty host [0] reshaped to [2**60, 0]), observed with a stand-in row plus a malloc logger:
  - Build G: `MemoryError std::bad_alloc` after reduce_kernel, reduce_kernel and unary_kernel launches. The logger records one malloc of 4,611,686,018,427,387,904 bytes (2**62) in FP32; it does the same for the FP16 row.
  - Build H2: "reduce: out must be a CUDA tensor (got host storage)", with no large malloc and no work call.
  - Host reasoning: on G, the last-axis sum builds a host [2**60] output before its storage check. On H2, A1-2's probe passes and the one-element surrogate refuses first.
- **R4-02**, on the reproduction build with an injected `bad_alloc` in the probe:
  - [2,0]/[2,0] FP32 runs three launches (reduce_kernel ×2, unary_kernel), then "reduce: out …".
  - Without the injection, the same build makes no work call before the refusal.
- **R4-04**, on H2's lint:
  - The form-feed parser row returns only line 2; the next line is lost.
  - The form-feed tree row PASSes and hides `  ++v->data.offset;`. Its control, without the form feed, FAILs and names that line.
  - Vertical tab, CR and the Unicode line separator hide the line the same way.

## Census (GHI2, `MULTI_CALL_CENSUS.json`): PASS
- **Coverage:**
  - 46 catalogue multi-call entries; all 689 catalogue rows equal H2's.
  - 33 path variants.
  - 391 sweep configurations: F3's 155, REV4's 3, and 233 cross_entropy broadcast pairs over 13 shapes, with FP16 for the rank-2 pairs.
  - 1,041 rows with one operand on the host.
- **No storage refusal comes after a work call**, and every row records its full sequence. Of the 522 cross_entropy one-host-operand rows, 461 are refusals, none with work.
- **58 distinct all-CUDA work sequences, 8 of them new against F3's census.** REV4's three sequences:
  - [2,1]/[2,3]: reduce, binary, unary, reduce, unary, binary, binary, reduce_lastdim, reduce_lastdim, scalar, scalar.
  - [1,3]/[0,3]: reduce_lastdim, binary, unary, reduce_lastdim, unary, binary, reduce, scalar, scalar.
  - Profile with no workspace, split-K: apa_int4_pack_kernel, apa_selective_int4_stats_splitk_kernel, apa_selective_int4_stats_reduce_kernel, apa_selective_int4_split_kernel, apa_selective_merge_kernel.
  - Every host placement in these three is refused with no work.
- **Against H2, exactly 120 rows differ.** All are cross_entropy with a host onehot, and each is now "ew_binary: a …" with no work. On H2, 81 of them gave "reduce: out …" with no work, and 39 gave a broadcast or dtype error after launches. Every other outcome, message, sequence and `valid_rows` value equals H2's.

## GHI1 rows (H3)
All 16 class rows raise RuntimeError "ew_binary: a must be a CUDA tensor (got host storage)" with zero work calls and no large malloc. "0 CUDA calls" is read as R-HF3's zero work calls: the only calls before the refusal are R-H1's allowed allocations, and c05 and c12 make no call at all.

| Row | Calls before the refusal | H2 outcome |
|---|---|---|
| c01 [2,0]/[2,0] FP32 | pool setup + cudaMalloc | "reduce: out …" |
| c02 [2,0]/[2,0] FP16 | pool setup + cudaMalloc | "reduce: out …" |
| c03 [2,1]/[1,0] | cudaMalloc | "reduce: out …" |
| c04 [0]/[0] | pool setup + cudaMalloc | "reduce: out …" |
| c05 [0,3]/[0,3] | none | "reduce: out …" |
| c06 absurd view FP32 | pool setup + cudaMalloc | "reduce: out …" |
| c07 absurd view FP16 | pool setup + cudaMalloc | "reduce: out …" |
| c08 [2,3]/[2,3] FP32 | cudaMalloc | "ew_binary: a …" |
| c09 [2,3]/[2,3] FP16 | cudaMalloc | "ew_binary: a …" |
| c10 [2,3]/[2,0] | cudaMalloc | broadcast error after 6 launches |
| c11 [2,0]/[2,0], onehot FP16 | pool setup + cudaMalloc | dtype error after 3 launches |
| c12 [0,3]/[1,3] | none | "reduce: out …" |
| c13 [1,3]/[0,3] | cudaMalloc | "reduce: out …" |
| c14 [2,3]/[1,3] | cudaMalloc | "ew_binary: a …" |
| c15 [2,1]/[2,3] | cudaMalloc | "ew_binary: a …" |
| c16 [1,0]/[2,0] FP16 | pool setup + cudaMalloc | "reduce: out …" |

- **Logits-first rows, 7/7 equal H2** (outcome, type, message and sequence): rank-0 logits give the axis IndexError (two rows); int64 logits give "op supports float32/float16/bfloat16 only" (two rows); [0,3]/[2,4] gives the broadcast error with no work; the reduce-output overflow gives the OverflowError (two rows).
- **Non-class controls, 11/11 equal H2:** all-CUDA [2,3], [2,0], [2,1]/[2,3], [1,3]/[0,3] and FP16; host logits; an all-CUDA dtype mismatch; and an all-CUDA broadcast error.
- **Lint rows on H3:**
  - Parser: 14/14 PASS (9 line-break characters, the form-feed removal row and F3's 4 rows).
  - Tree: the FF, VT, CR and LS rows each FAIL and name `  ++v->data.offset;` in `Tensor::backward`; the no-separator row and F3's column-0 row also FAIL; the unchanged tree PASSes.

## GHI3 per-ID result and intended changes
| Lane | H2 (passed / failed / skipped) | H3 (passed / failed / skipped) | IDs | Differences | Unexpected |
|---|---|---|---|---|---|
| 99 | 3147 / 2451 / 782 | 3156 / 2455 / 783 | 6380 → 6394 | 18 | 0 |
| empty | 3460 / 2247 / 673 | 3469 / 2251 / 674 | 6380 → 6394 | 18 | 0 |

Both lanes have the same single collection error (`test_selector_accuracy.py`) and no tree writes.

Registered in `INTENDED_CHANGES.json` (lanes 99 and empty):
- 4 IDs passed → failed (R-HI1 replaces A1-2): `test_f3_cross_entropy_empty_host_onehot_refused_before_any_call[xent_2x0_2x0_fp32|xent_2x0_2x0_fp16|xent_2x1_1x0_fp32]` and `test_f3_cross_entropy_empty_host_onehot_broadcast_error_kept`.
- 13 new F4 stand-in IDs → passed.
- 1 new GPU-lane ID → skipped.

GPU lane (F from T22 against H3): F3's 26 GPU entries are carried over, the 13 F4 stand-in IDs skip, and `test_f4_gpu_cross_entropy_host_onehot_refused` must pass.

## Mutant table (`MUTANTS.json` registered 19:13:32 UTC)
| Mutant | Mutation | Killing row | Observed on the mutant | Result |
|---|---|---|---|---|
| mHI1 (1128aa4c…) | the deferred check ignores `include_empty`, so an empty host onehot is skipped again | GHI1 c01/c02, the [2,0] rows | reduce_kernel ×2 and unary_kernel launch, then "reduce: out …" | **KILLED**, marker present (11 class rows fail) |
| mHI2 (patched copy 11709168…) | the lint parser uses `splitlines()` again | GHI1 p_ff_added and t_ff_comment_backward | the parser returns one line; the FF tree PASSes | **KILLED**, marker present (14 lint rows fail) |

## Staged GPU lines (`GPU_LINES.json`)
| Line | Command | Dry-run exit | Budget ≥ min | Governor or lease record |
|---|---|---|---|---|
| gh5_H3 | `forge-gpu-run --min 180 --max 540 --label eng8hf4-gh5_H3 -- timeout 300s python3 -B -P scripts/eng8hf4_gpu_step.py gh5_H3` | 78 | yes | none |
| xent_H3 | same form, `--min 180`, `timeout 300s`, `xent_H3` | 78 | yes | none |
| gpu_H3_01 … gpu_H3_06 | same form, `--min 480`, `timeout 500s`, `gpu_H3_<nn>` | 78 each | yes (540 ≥ 480) | none |

- **Host proof:**
  - GH5's 21 stand-in rows pass on H3 and on G.
  - The GH5 verdict self-test passes.
  - XENT_CHILD runs under the stand-in on H3 and G, and with the GPU hidden it stops at the first `_core_to`.
  - The xent verdict self-test passes: the constructed PASS case passes, and 5 failing variants each FAIL.
  - The new GPU test row, driven on constructed results: the reference passes; zero, +1 % and a wrong message each FAIL.
  - The compare self-test gives PASS / FAIL.
- **Lease side:** all 8 paths exit 0 under bwrap with no NVIDIA device nodes.
- **After the lines run:**
  1. `python3 -B -P scripts/eng8hf4_gpu_verdict.py`
  2. `python3 -B -P scripts/eng8hf4_compare.py artifacts/eng8h_f1/suite/gpu_F artifacts/eng8h_f4/suite/gpu_H3 artifacts/eng8h_f4/GHI4_GPU_COMPARE.json --gate --lane gpu`

## CHANGELOG entry
```
## 2026-12-15 — ENG8H-F4 (orders/ENG8H_F4_REV4_FIXES.md), commit:
- cross_entropy: with CUDA logits and a host onehot of any extents (empty included), the call is refused
  "ew_binary: a must be a CUDA tensor (got host storage)" at the path's first guarded CUDA call; validation that
  Build B makes before its first CUDA call (the logits' own checks and reduce_max's output constructor, and a
  broadcast error reached with no CUDA call) still comes first (R-HI1; ENG8H-REV4 R4-01, R4-02). A1-2's validation
  probe, its swallowed exception and its one-element host surrogate are removed; F2's deferred check is armed for
  every CUDA logits operand and also refuses an empty host onehot. A1-2 is replaced by R-HI1.
- DeferredStorageCheck gains include_empty (default false): a check built with it refuses an empty host operand.
  Its other users keep the default; the empty-operand exemption elsewhere (R-H2) does not change.
- Message changes, by ruling (R-HI1): the empty-onehot class ("reduce: out must be a CUDA tensor (got host
  storage)" on Builds E to H2, zero-prefix logits such as [0,3] included), R4-01's absurd view (a host allocation
  error, MemoryError, on Build G), and host onehots whose broadcast or dtype error Builds B to H2 raised only after
  the log-softmax launches now all give "ew_binary: a must be a CUDA tensor (got host storage)". Every other
  cross_entropy input keeps H2's outcome and message.
- scripts/eng8h_gh0_lint.py: the diff parser splits lines on "\n" only and reads diff's output without newline
  translation, so FF, VT, CR, FS, GS, RS, NEL and the Unicode line and paragraph separators stay inside a line and
  hunk counts hold across them (R-HI3; R4-04). The allowlist takes R-HI1's eight lines; A1-2's rows are removed
  (R-HI4).
- MULTI_CALL_CENSUS completed with REV4's R4-03 sequences and a cross_entropy broadcast-shape sweep (R-HI2).
- Tests: test_eng8h_host_guard.py gains 14 F4 IDs (9 class rows, 3 validation-first rows, 1 all-CUDA row, 1 GPU-lane
  row). ENG8H-F3's four A1-2 rows (test_f3_cross_entropy_empty_host_onehot_*) assert A1-2's outcomes and fail
  by ruling; existing rows are not edited (L38).
```

## Deviations
1. **Four F3 tests now fail by ruling** (see the top of this report).
2. **Extra message changes inside R-HI1's class** (see the top of this report).
3. **F2's allowlist rows that R-HI1's lines replace were replaced in place.** These are core.h `bool armed);`, kernels.cu `bool armed)`, the initialiser list, and cross_entropy's two arming lines, which became one. The shared count-2 row for the old deferred-check line became count 1. I read "R-HI1's allowlist rows" as covering these replacements; please confirm.
4. **The lint's diff output is now decoded from bytes, an R-HI3 change beyond the split line.** Without it, Python would still turn CR into a line break before the parser sees it. No engine source contains CR, FF or VT, so real trees are unaffected. Not changed: `function_of_lines` still reads files with universal newlines, so a lone CR in a source file would shift its line-to-function map.
5. **Slips under L56(a), each re-run:**
   - the pytest basetemp parent was missing for the first control row;
   - the `logits_overflow` test row first reshaped a host tensor;
   - a gate command was piped to `head` (BrokenPipe after the receipt was written);
   - the scope check first flagged your commit `3a920b9ff`; it now lists lead commits that touch only T25 paths.
6. **Script repairs under L56(b), one each:**
   - `eng8hf4_rows.py`: the int64 rows were built with `astype`;
   - `eng8hf4_mutants.py`: the mutant file was opened for writing before it was read, truncating the copy; nothing was built from it;
   - `eng8hf4_gpu_step.py`: `np.ascontiguousarray` turned the rank-0 logits into [1].
7. **Census references and staged lines:** H2's reference for the f3 group is F3's own `census/SWEEP_H2.json`, not re-taken; group r4 was run on H2 fresh. No cost line is staged, because this order does not list one.

## Files written
All paths are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/`.
- **Product:** `tensor_cuda/src/ops.cpp`, `tensor_cuda/src/kernels.cu`, `tensor_cuda/include/tc/core.h`
- **Test:** `tensor_cuda/tests/test_eng8h_host_guard.py` (new rows only)
- **Lint:** `scripts/eng8h_gh0_lint.py`
- **Scripts:** `scripts/eng8hf4_{rows, build, lint_rows, gates, mutants, suite, compare, census, gpu_step, gpu_verdict, gpu_line, host_proof, lease_side, operand_census, scope}.py`. Literal-copy diffs are in `artifacts/eng8h_f4/copied/`.
- **Receipts in `artifacts/eng8h_f4/`:**
  - LEDGER.txt, preflight_L01.txt, L58_CENSUS.txt
  - GHI0_REPRO.json, GHI1_EXPECTED.json, GHI1_ROWS.json, ROWS_H3.json, LINT_ROWS_H3.json, GH0_LINT_H3.json
  - GHI3_CPU{99,EMPTY}_{OBSERVED,COMPARE}.json, INTENDED_CHANGES.json
  - MULTI_CALL_CENSUS.json, MUTANTS.json, MUTANT_RESULTS.json
  - GPU_LINES.json, HOST_PROOF.json, LEASE_SIDE.json, OPERAND_CENSUS.json, SOURCE_MAPS.json, GHI6_SCOPE.json
  - source.diff, test_change.diff, lint_change.diff
  - directories: repro/, census/, mutants/, build/, copied/, gpu_dry/, suite/{TREE_H3.json, cpu99_H3, cpuempty_H3}
  - empty directories made by the lease-side runs: gpu/, suite/gpu_H3/
- **Build:** `tensor_cuda/build-eng8h/H3/`
- **Logs:** `logs/eng8hf4_*`
- **Scratch in /tmp:** `/tmp/eng8hf4_{src_H3, tree_H3, repro, mut, lint, shim, gpu_shim, gpu_tmp, pt, tmp, scratch}`. Nothing was deleted. The superseded first outputs were moved to `/tmp/eng8hf4_scratch/`.
- **Not touched:** `artifacts/eng8h_f3/`, `/tmp/eng8hf3_*` and `build-eng8h/H2/`. No GPU was used, and there were no git writes.

## Prior art
- **R-HI1, refusing a host operand before the device step:** PyTorch c10/ATen device checks (TORCH_CHECK on a tensor's device). I took the idea of refusing before the device step and naming the operand. My part is that one deferred check refuses an empty operand. Unverified — lead to check "TORCH_CHECK device c10".
- **The deferred check itself:** scope guards and RAII (Alexandrescu and Marginean, 2000), unchanged from F2.
- **R-HI3:** Python's `str.splitlines` line-boundary set (Python docs, "str.splitlines") against `str.split("\n")`, and GNU diffutils' unified hunk-header line counts. Unverified — lead to check "Python str.splitlines form feed".
- **GHI5:** mutation testing (DeMillo, Lipton and Sayward, 1978).
- **GHI0's allocation logger and the call tracing:** LD_PRELOAD interposition (ltrace-style) and glibc's `__libc_malloc` replacement. Unverified — lead to check "glibc replacing malloc __libc_malloc".
- **GHI2's broadcast sweep:** one-factor and all-pairs input sweeps. Unverified — lead to check "all-pairs testing".
- No prior art known to me for the class definition or the census assembly.
