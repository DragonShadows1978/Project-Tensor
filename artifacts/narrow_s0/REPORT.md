# NARROW S0: report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order fc5fc2474).

# NARROW S0 report (Claude Opus 5.5, high effort)

**Verdict: the survey is done.** It found 528 narrowing sites at production main 6b5c257a5, with 0 unclassified:

- 32 `defect_reachable`:
  - 22 are operand-extent sites in 8 public entries.
  - 10 are scalar-argument sites (`Lq` and `window` in the bindings). Whether these are in scope is your call (ruling R-2).
- 408 `guarded_upstream`.
- 88 `harmless`. 11 of these are scanner false positives: the scanner reads `sizeof(unsigned)` and some declarations as casts.

No reachable defect is stopped by an ENG6 refusal. Each has the same root: the entry checks a launch grid or a row count, but never the extent it then narrows to an `int` kernel argument. No consumer passes extents near any of these sites.

## Deliverables
| File | sha256 |
|---|---|
| `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/docs/NARROW_S0_SURVEY.md` | ca0a5dd0e6d40d1c8fd55402027b52add8c38f5202bacffc7714fb24b196cfb3 |
| `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/artifacts/narrow_s0/NARROW_CENSUS.json` | f6225331c9fbfc4bb6c91ede6779c2c5feb562a9a7d8b663247d2e23ca55600f |
| `artifacts/narrow_s0/DEFECTS.json` (producing paths, L55 values) | 4186b8fa3010894c5dd1270f4fee6c458b617c1a3d7718f37b6e03425d68c756 |

## Scanner copies and reproduction (L01, L08)
- **Instruments** (`PREFLIGHT_L01.txt`): Python 3.12.3, gcc/g++ 13.3.0, nvcc 12.6.85 (the one used; `/usr/bin/nvcc` is 12.0), cmake 3.28.3.
- **Copies.** Three scripts were copied byte for byte with `git show eng6:`. `eng6_divscan.py` is included because the scanner imports it. 0 literals were changed in the copies.

| Script | sha256 |
|---|---|
| eng6_narrowscan.py | bc7ee8dc… |
| eng6_narrow_census.py | 154082e7… |
| eng6_divscan.py | 1f5eec95… |

- **Reproduction of ENG6-F2:**
  - The copied scanner, run on the F1-A1 tree (211c8d8fd) with F2's own wconv logs, gives a site list equal to F2's 375.
  - The copied census script, run on F2's input, gives a byte-identical `NARROW_CENSUS_F2.json` (7b20f8b5…).
- **Run at this base:**
  - nvcc -cuda and g++ -Wconversion: 14 of 14 files exit 0.
  - The unchanged scanner finds 407 sites.
  - The header-inclusive wrapper finds 528: those 407 plus 121 explicit casts in headers and test-support files.
  - The one changed literal lives in the wrapper, not the copy: the `WARN` prefix `^(src/` became `^((?:src|include)/`.

## Count per class and per file (DR / GU / HM)
| File | DR | GU | HM | File | DR | GU | HM |
|---|---|---|---|---|---|---|---|
| kernels.cu | 21 | 161 | 45 | packed_launcher.cuh | 0 | 41 | 2 |
| bindings.cpp | 11 | 0 | 4 | eb3.cuh | 0 | 29 | 8 |
| matmul.cu | 0 | 27 | 5 | eb4.cuh | 0 | 26 | 2 |
| gemm_apa.cu | 0 | 18 | 7 | spq4.cuh / spq6.cuh | 0 | 17 / 16 | 0 |
| ops.cpp | 0 | 5 | 2 | launcher.cuh | 0 | 15 | 0 |
| conv.cu | 0 | 6 | 1 | apa_sp2.cuh | 0 | 12 | 0 |
| paint_bake.cu | 0 | 10 | 0 | packed_prefill.cuh | 0 | 10 | 0 |
| paint_raster.cu | 0 | 2 | 4 | eb2b.cuh | 0 | 9 | 0 |
| paint_inpaint.cu | 0 | 1 | 0 | apa_sp1_1.cuh | 0 | 2 | 0 |
| terrain.cu | 0 | 0 | 2 | core.h, ops.h | 0 | 0 | 1 each |
| terrain_objects.cu | 0 | 1 | 1 | tests/support/eng6_free_inject.c | 0 | 0 | 2 |
| dda.cu | 0 | 0 | 1 | | | | |

**Per role (L90):** product 335, header 191, harness 2. The harness sites are false positives and are not for the fix round.

## Diff against ENG6-F2's 375 sites
Source records: ENG6-F2's rows carry the site, col, kind, narrowing, operand, text, class and reason. The comparison only checks that each row's text matches the F1-A1 line (375 of 375 do), and whether that line survives seven line-mapped merges.

**Present: 370.**

**Gone: 5.**
- gemm_apa.cu:438: removed by ENG7.
- gemm_apa.cu:746: moved by ENG7, same text, now at gemm_apa.cu:705.
- kernels.cu:8287 (both columns): the line was rewritten by ENG6-F3; the same casts are now at kernels.cu:8378.
- kernels.cu:9413: removed by ENG6-F2.

**New: 158.**

| Where the new sites come from | Sites |
|---|---|
| Header lines already present at F1-A1, never scanned before | 103 |
| Harness lines, never scanned before | 2 |
| ENG6-F3 | 16 |
| ENG7 | 12 |
| DS1 | 23 |
| DS1DEF | 2 (eb3.cuh:1034, ops.h:339) |

None of the new sites is a reachable defect.

## The three recorded residuals
| Residual | Status at this base |
|---|---|
| 78 kernel or library arguments | All 78 present: 49 guarded upstream, 7 harmless, 22 reachable defects. ENG6-F2 counted the `Tensor.sort` row inside these 78. |
| `Tensor.sort` | Present at bindings.cpp:2046:46; reachable defect (D11). |
| 63 implicit header narrowings | All 63 present and guarded upstream by APA-P1-F2/F3's checks. DS1 adds 9 more, also guarded upstream. |

## Every reachable defect, with its smallest operand
Fit rule: operands plus outputs must total at most 11 GiB to run on the 12 GB GPU. That threshold is my assumption; please check it against the device's free memory.

| ID | Site | Smallest operand | Bytes | Witness |
|---|---|---|---|---|
| D1 | kernels.cu:2141:12 `apa_quantize_gather` nb | boundaries [2^31] | 8.0 GiB | GPU |
| D2 | kernels.cu:4478:46, 4483:46 `apa_blend_softmax` S | bulk and rank [1, 2^31] | 12 GiB | CPU model |
| D3 | kernels.cu:4634:29, 4639:29 `apa_blend_softmax_sink` S | [1,1,1,2^31] | 12 GiB | CPU model |
| D4 | kernels.cu:4874:11 int4 G | group_size 1, K = 2^31 | 9.0 GiB | GPU (G alone needs a CPU model) |
| D5 | kernels.cu:4902:46 int4 GEMV N | N = 2^31 | 16 GiB | CPU model |
| D6a, D6b, D6c | kernels.cu:4922:42 / :50 / :58 int4 tile M / N / K | as listed in DEFECTS.json | 12 / 10 / 5.0 GiB | CPU model / GPU (tight) / GPU |
| D7 | kernels.cu:5349:46 intn GEMV N | N = 2^31 | 10 GiB | GPU (tight) |
| D8a | kernels.cu:5369:42 intn tile M | M = 2^31 | 8 GiB | GPU |
| D8b | kernels.cu:5369:50 intn tile N | N = 2^31, M = 2 | 14 GiB | CPU model |
| D8c | kernels.cu:5369:58 intn tile K | K = 2^31 | 4.5 GiB | GPU |
| D8d | kernels.cu:5369:66 intn tile bytes | K = 5726623062 | 12.7 GiB | CPU model |
| D8e | kernels.cu:5370:27 intn tile G | K = 2^31, group_size 1 | 8.5 GiB | GPU |
| D9 | kernels.cu:5599:46 mxfp4 GEMV N | N = 2^31 | 38 GiB | CPU model |
| D10a, D10b, D10c, D10d | kernels.cu:5619:42 / :50 / :58 / :66 mxfp4 tile M / N / K / G | as listed in DEFECTS.json | 132 / 42 / 5.1 / 160 GiB | only K (D10c) fits a GPU line |
| D11 | bindings.cpp:2046:46 `Tensor.sort` | last extent 2^32 | 4 GiB, host | CPU row |
| D12 | bindings.cpp:2540, 2552, 2574, 2644, 2653 (Lq and window) | small tensors | — | GPU line now; CPU row once fixed |

What the defects do on the current build:
- **Silent wrong results:** most of these entries return normally with an unwritten output, an output of 0, or every element mapped to codebook[0].
- **D11 (`Tensor.sort`):** a last extent of 2^32 returns an empty `(..., 0)` result with no error. A last extent of 2^31 raises an error that names a k the caller never passed.
- **D12:** an `Lq` of 2^32 + 5 reaches the engine as 5, and the call runs with a different causal geometry.

**Consumers** (grep only):
- Voice engine and GRM: no calls of these entries.
- GRAPA: one product call, `grapa/codebooks.py:80`, which passes `apa_quantize_gather` boundaries of `(1 << bits) - 1` entries.

**Two findings outside the narrowing definition**, to route to this round or ENG8 (R-6):
- `apa_blend_softmax` never checks rank's shape against bulk's.
- `apa_quantize_gather` checks neither the codebook size nor the dtypes and devices of boundaries and codebook.

## Draft order NARROW-I1, in brief
- **Fix rule:**
  - Each reachable extent is refused at the entry, before the output allocation and before any CUDA call, using ENG6's `check_int_value` (kernels.cu:103). Nothing is clamped, and no value at or below INT_MAX is ever refused.
  - D12 is refused in the bindings.
  - Guarded and harmless sites stay unchanged.
- **Witnesses:**
  - About 14 host-operand CPU refusal rows inside the 12 G scope.
  - Boundary pairs at INT_MAX and INT_MAX + 1 for each refused operand.
  - About 10 GPU lines comparing the current build B with the fixed build E; each is smoked as a dry run that exits 78 with module checks.
  - CPU arithmetic models for the 10 paths that don't fit the device.
- **Mutants:** n1 to n20, each with a mutant-only marker at the mutated line and a named killing row.
- **Cost forecast** (reasoning, not measured):
  - About 60 to 90 changed product lines.
  - About 23 builds.
  - One seat round of about 4 to 6 hours, plus a GPU window of about 1 hour.
  - A blind review, then one or two fix rounds.
- **Rulings for you:**

| Ruling | Question | My recommendation |
|---|---|---|
| R-1 | Refuse or widen the kernels' `int` arguments | Refuse |
| R-2 | Are the scalar arguments (D12) in scope? | Yes |
| R-3 | `Tensor.sort`: refuse or widen k | Refuse |
| R-4 | Gate the census as a standing check | — |
| R-5 | Fix the scanner's false positives | — |
| R-6 | Take the two outside findings here or route them to ENG8 | — |
| R-7 | Exception type | RuntimeError, as ENG6 |
| R-8 | The 11 GiB fit rule | — |

The full L-row registration checklist is in section 5 of the survey.

## Deviations
1. `eng6_divscan.py` was copied as well, because the scanner imports it.
2. The census script is keyed by F1-A1 line numbers, so I did not run it on this base's scan. It reproduces F2 exactly, and `narrows0_census.py` does the classification at this base.
3. Source types for explicit casts are a heuristic.
4. "Round introduced" means the first step in the merge chain where the line appears.
5. The bash write guard refused one of my query commands (a heredoc with a redirect). I re-did it with the Write tool; no file was affected (L56(a)). L56(b): 0 repairs.
6. The `*.json` and `*.log` receipts are git-ignored; they are listed below.
7. L164: MemAvailable was 23.4 GB and disk free 43.2 GB at the build (stop line 35 GB). Disk free was 38.2 GB at the end.

## Files written
All are under the worktree `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`. No tracked file was modified.

- **Survey:** `docs/NARROW_S0_SURVEY.md`.
- **Scripts and copies in `artifacts/narrow_s0/`:**
  - `PREFLIGHT_L01.txt`
  - `eng6_copy/{eng6_narrowscan.py, eng6_narrow_census.py, eng6_divscan.py}`
  - `narrows0_{wconv,scan,lineage,census,defects}.py`
  - `wconv/*.txt`: 15 logs.
- **Git-ignored receipts in `artifacts/narrow_s0/`:**
  - `NARROW_CENSUS.json`, `DEFECTS.json`, `LINEAGE.json`
  - `narrow_scan_base{,_headers}.{json,log}`
  - `narrows0_{census,defects,lineage}.log`
  - `repro/{NARROW_CENSUS_F2_rerun.json, scan_F1A1_rerun.json}`
  - `wconv/gen_exits.json`, `wconv/host_translation.log`
- **Build output:** `tensor_cuda/build-narrows0/ii/*.cpp.ii` (10 files, 112 MB).
- **Scratch left in place** (nothing deleted): `/tmp/narrows0_eng6`, `/tmp/narrows0_tmp`.

## CHANGELOG entry
None. No product code changed.

## Prior art
- **CERT C INT31-C:** range-check before a narrowing conversion. I took the rule; the census of this base is new.
- **GCC `-Wconversion`** (Clang's `-Wshorten-64-to-32` is the analogue): the implicit-narrowing input, taken unchanged from ENG6-F2.
- **ENG6-F2's scanner and classes:** reused byte for byte. New here: header and harness casts, the S0 classes, and carrying citations forward to this base.
- **difflib's SequenceMatcher** (Ratcliff/Obershelp, 1988), as ENG6-F3 used it, for the line maps. No prior art known to me for the seven-merge chain.
- **ISO C++20 [conv.integral]:** the modular before-and-after values.
- **Clang `-fsanitize=implicit-integer-truncation`** (Clang 7, 2018): proposed as a possible dynamic witness, not used. Unverified, lead to check: "nvcc -ccbin clang implicit-integer-truncation".
- **Mutation testing** (DeMillo, Lipton and Sayward, 1978) and **reach markers** after Offutt's RIP model. Unverified, lead to check: "RIP reachability infection propagation Offutt".

## Lead notes

- sha256 of the survey (ca0a5dd0…), `NARROW_CENSUS.json` (f6225331…) and `DEFECTS.json` (4186b8fa…) re-computed by the lead: equal to the report.
- Held back from git: the seat's `*.log` files under `artifacts/narrow_s0/` (house held-back type) and the build tree `tensor_cuda/build-narrows0/` (preprocessed sources, 112 MB); both stay in this worktree.
