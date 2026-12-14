# NARROW S0: integer narrowings left in the engine at production main 6b5c257a5

Order: `orders/NARROW_S0_SURVEY.md` (fc5fc2474, branch `s0-1214`). Seat: Claude Opus 5.5, high effort. Survey only:
no product code, test or GPU work. Every `file:line` below is at `6b5c257a5` (the worktree HEAD f37f9ca21 adds only
`orders/`; `git diff --stat 6b5c257a5 HEAD` lists three order files). Paths are relative to `tensor_cuda/src/` unless
they start with `tensor_cuda/`, `artifacts/` or `include/`.

## Verdict

- **528 narrowing sites at this base, 0 unclassified.**
  - 32 `defect_reachable`: 22 operand-extent sites in 8 public entries, plus 10 scalar-argument sites (D12) whose
    scope needs a lead ruling.
  - 408 `guarded_upstream`.
  - 88 `harmless`. 11 of these are scanner false positives (`sizeof(unsigned)` and declarations read as casts).
- **ENG6's recorded residuals were re-taken, not relabelled.** All 78 kernel/library-argument sites and all 63
  implicit header sites are still present.
  - Of the 78: 49 are guarded upstream, 7 are harmless and 22 are reachable defects. The `Tensor.sort` row is one of
    those 22, because ENG6-F2 counted it inside the 78.
  - All 63 header sites are guarded upstream, by APA-P1-F2/F3's extent checks.
  - `Tensor.sort` (bindings.cpp:2046) is a reachable defect.
- **Every reachable defect has the same root.** An entry checks a launch grid or a row count, but never the extent
  it then narrows to an `int` kernel argument. None is stopped by an ENG6 refusal.
- **Consumers.** No consumer passes extents near any reachable site. The only consumer call of these entries is
  GRAPA `grapa/codebooks.py:80` (`apa_quantize_gather`, boundaries of `(1 << bits) - 1` entries).
- **Witnesses** (under an 11 GiB fit rule):
  - 11 of the 21 producing paths fit within 11 GiB: 10 as GPU lines and D11 as a 4 GiB host row.
  - The other 10 need a CPU arithmetic model.
  - Most fixed-build refusals can also be shown as host-operand CPU rows inside the 12 G scope.

## 1. The census, re-taken

### Scripts (L08)

ENG6's scripts were copied byte for byte from branch `eng6` with `git show` into `artifacts/narrow_s0/eng6_copy/`.

| Script | blob | sha256 (git show = copy) |
|---|---|---|
| eng6_narrowscan.py | 8054cc9e3 | bc7ee8dcb2f17b0d2ce8381a6f9e33d6c8b05f85cea6b194fe5dc8d3c060b2af |
| eng6_narrow_census.py | 749a6af04 | 154082e7df74babac495f657845642ec72608cda955eb83247783e5c6cc2d756 |
| eng6_divscan.py (imported by the scanner) | c1840299c | 1f5eec95f576cf224682c9ac6eb1c1372d7001ad0a12a81e61203de15248660f |

**Changed literals in the copies: none.** The copies are byte-identical, and every change for this base lives in new
wrapper scripts:

| Wrapper | Purpose and changed literal |
|---|---|
| `narrows0_scan.py` (adf747b3…) | Imports the unchanged scanner and widens the `WARN` pattern prefix from `^(src/` to `^((?:src\|include)/`. Changed literal, before and after; the copy's own sha256 is unchanged. It also adds explicit casts in `src/*.cuh`, `src/apa_spo/*.cuh`, `include/tc/*.h` and `tests/support/*.c`, the function of each implicit site, a source type and a role. |
| `narrows0_wconv.py` (a039b745…) | The -Wconversion half of `eng6:scripts/eng6_ubsanops.py gen`, with the same DEFS, INCS and flags. Output goes to `tensor_cuda/build-narrows0/ii` and `artifacts/narrow_s0/wconv/`, and the scope is MemoryMax=12G. |
| `narrows0_lineage.py` (c9a6117c…) | Carries F2 rows through the merged rounds. |
| `narrows0_census.py` (40d0c56d…) | Classes for this base. |
| `narrows0_defects.py` (a9b3958c…) | Producing paths and L55 values. |

The census script is keyed by F1-A1 line numbers (its `K`, `OTHER`, `FIXED_AT`, `ALIAS` and `ROWS_G1` literals), so it
cannot classify this base by line number. Instead, the copy was checked by reproducing ENG6-F2 exactly, with no
literal changed:

| Re-run | Result |
|---|---|
| Copied scanner on `git archive 211c8d8fd` (F1-A1) with F2's own wconv logs | 375 sites, the `sites` list equal to `eng6:artifacts/eng6/f2/narrow_scan_F1A1.json` (`artifacts/narrow_s0/repro/scan_F1A1_rerun.json`) |
| Copied census script, run from `/tmp/narrows0_eng6/scripts` with its `ROOT` resolving to an extract of `eng6:artifacts/eng6/suite_src/EF3` | `NARROW_CENSUS_F2_rerun.json` byte-identical to `NARROW_CENSUS_F2.json` (sha256 7b20f8b5…) |

### Run at this base

- **Host translation.** `nvcc -cuda` (CUDA 12.6.85, compute_89) on every `.cu`, plus `g++ -fsyntax-only -Wconversion
  -Wno-sign-conversion -Wno-float-conversion` (GCC 13.3.0).
  - All 14 files exit 0 on both steps (`artifacts/narrow_s0/wconv/gen_exits.json`).
  - The test-support C files gave 0 warnings (`wconv/harness_c.wconvc.txt`).
- **Unchanged scanner** (`narrow_scan_base.json`): 407 sites, of which 267 are explicit and 140 implicit (72 of the
  implicit ones in included headers).
- **Wrapper scan, headers included** (`narrow_scan_base_headers.json`): 528 sites. That is the same 407 plus 121
  explicit header and harness casts (checked: the 407 keys are a subset; all 121 extras are explicit non-.cu/.cpp).
- **Census** (`NARROW_CENSUS.json`). Each row records:
  - the site (`file:line`, col), kind, role and expression;
  - the source type (a heuristic, see Deviations), target type, class and reason with cited lines;
  - the ENG6 site and class, and the round that introduced the line.

### Counts

| Class | Sites |
|---|---|
| defect_reachable | 32 |
| guarded_upstream | 408 |
| harmless | 88 (11 scanner false positives) |
| unclassified | 0 |

**Per role (L90):**

| Role | Sites | Classes |
|---|---|---|
| product (`src/*.cu`, `*.cpp`) | 335 | 32 DR, 231 GU, 72 HM |
| header (`.cuh`, `include/tc/*.h`) | 191 | 177 GU, 14 HM |
| harness (`tests/support/*.c`) | 2 | 2 HM, both false positives; not for the fix round |

**Per file** (DR / GU / HM; 0 unclassified everywhere):

| File | DR | GU | HM | File | DR | GU | HM |
|---|---|---|---|---|---|---|---|
| kernels.cu | 21 | 161 | 45 | apa_spo/packed_launcher.cuh | 0 | 41 | 2 |
| bindings.cpp | 11 | 0 | 4 | apa_spo/eb3.cuh | 0 | 29 | 8 |
| matmul.cu | 0 | 27 | 5 | apa_spo/eb4.cuh | 0 | 26 | 2 |
| gemm_apa.cu | 0 | 18 | 7 | apa_spo/spq4.cuh | 0 | 17 | 0 |
| ops.cpp | 0 | 5 | 2 | apa_spo/spq6.cuh | 0 | 16 | 0 |
| conv.cu | 0 | 6 | 1 | apa_spo/launcher.cuh | 0 | 15 | 0 |
| paint_bake.cu | 0 | 10 | 0 | apa_sp2.cuh | 0 | 12 | 0 |
| paint_raster.cu | 0 | 2 | 4 | apa_spo/packed_prefill.cuh | 0 | 10 | 0 |
| paint_inpaint.cu | 0 | 1 | 0 | apa_spo/eb2b.cuh | 0 | 9 | 0 |
| terrain.cu | 0 | 0 | 2 | apa_sp1_1.cuh | 0 | 2 | 0 |
| terrain_objects.cu | 0 | 1 | 1 | include/tc/core.h | 0 | 0 | 1 |
| dda.cu | 0 | 0 | 1 | include/tc/ops.h | 0 | 0 | 1 |
| tests/support/eng6_free_inject.c | 0 | 0 | 2 | | | | |

## 2. Classes and the comparison with ENG6-F2

### How classes were assigned

- **Carried rows.** 207 rows keep their ENG6 class, mapped as follows:
  - `guarded` and ENG6-fixed `defect` become `guarded_upstream`;
  - `cannot_overflow` and "not an extent" become `harmless`;
  - "already 32-bit" becomes `guarded_upstream` (its caller's check).
- **Citations and fix anchors.**
  - Every citation in a carried reason was remapped to this base through the line-map chain; 0 citations failed to
    carry.
  - Every ENG6 fix anchor (`guarded since EF3 by …`) was found again by text at this base; 0 anchors are missing.
    Examples: `check_int_value("reduce", …)` at kernels.cu:1587, and conv.cu:135 and :160.
- **Rule-based rows.** The other 321 rows (residuals, headers and new sites) take a rule in `narrows0_census.py`
  that cites the stopping check or the bound at this base. Each cited line was read at this base.

### L55: one site per class (values in Python integers, `narrows0_defects.py`)

| Class | Site | Expression | Operand | Before | After narrowing |
|---|---|---|---|---|---|
| defect_reachable | kernels.cu:2141:12 | `(int)boundaries.numel()` | boundaries [2^31] | 2147483648 | -2147483648 (nothing stops it) |
| guarded_upstream | kernels.cu:3078:13 | `(int)k.shape[1]` | k.shape[1] = 2^31 | 2147483648 | would be -2147483648, but `check_attention_int_extents` at kernels.cu:3073 refuses first |
| harmless | kernels.cu:686:37 | `static_cast<int>((n + 255) / 256)` | n = 12·2^30 (the whole device as 1-byte elements) | 50331648 | 50331648 (a change needs n ≥ 2^39 − 255 = 549755813633: 2147483648 → −2147483648) |
| unclassified | — | — | — | — | none |

### Diff against ENG6-F2's 375 sites (L81)

Source records: ENG6-F2 `NARROW_CENSUS_F2.json` rows carry `site` (an F1-A1 `file:line`), `col`, `kind`,
`narrowing`, `operand`, `text`, `class` and `check_or_reason`. The comparison asserts two things only:

- each row's `text` equals the F1-A1 line (375/375, read from commit 211c8d8fd);
- whether that line survives the difflib line maps of the chain F1-A1 → ENG6-F2 16dc96c2b → ENG6-F3 1f0e52713 → ENG6
  merge d92d6108b → TV1 ed346be0a → ENG7 2ae7d04ff → DS1 6010c96ec → DS1DEF 6b5c257a5, with the same kind and column.

**Present at this base: 370 of 375.**

**Gone: 5 of 375.** Three of them reappear with identical casts on a rewritten line:

| ENG6-F2 site | Removed by | Now |
|---|---|---|
| gemm_apa.cu:438:28 `gather_selected_bf16<<<(unsigned)…` | ENG7 merge (the gather path was rewritten) | gone |
| gemm_apa.cu:746:9 `(unsigned)((matrix_elems + kThreads - 1) / kThreads)` | ENG7 merge | same text at gemm_apa.cu:705:11 (harmless: matrix_elems ≤ rows·S ≤ INT_MAX, gemm_apa.cu:116-117) |
| kernels.cu:8287:7 and :18 `(int)rows, (int)sequence` | ENG6-F3 (`apa_int4_decode_plan` gained the entry name) | kernels.cu:8378:31 and :42 (guarded, kernels.cu:8374-8376) |
| kernels.cu:9413:7 `(int)v.shape[1] != H` | ENG6-F2 (replaced by `check_int_extent("gated_delta_step", "v", …)`, kernels.cu:9504) | gone |

**New: 158 sites at this base not in ENG6-F2's census.** The round is the first chain step at which the line appears.

| Round | Role / kind | Sites | Classes | Where |
|---|---|---|---|---|
| present at F1-A1, never scanned (explicit casts in headers) | header explicit | 103 | 92 GU, 11 HM | eb3.cuh, eb4.cuh, spq4.cuh, spq6.cuh, packed_prefill.cuh, launcher.cuh, packed_launcher.cuh:181/:239, apa_sp1_1.cuh:162, core.h:129 |
| present at F1-A1, never scanned | harness | 2 | 2 HM (false positives) | tests/support/eng6_free_inject.c:23, :64 |
| ENG6-F3 | product explicit | 16 | 9 GU, 7 HM | kernels.cu:2539, 2924, 2932, 2936, 2939, 2940, 3087, 3404, 3779, 3832, 4107, 4342, 8121, 8378×2, 8471 |
| ENG7 merge | product | 12 | 7 GU, 5 HM | matmul.cu:286, 293, 303×2, 304, 310, 348, 350×2, 351×2; gemm_apa.cu:705 (moved) |
| DS1 merge | header | 23 | 21 GU, 2 HM | eb3.cuh:1072-1081 (×6 `(int)VD`), eb4.cuh:810-812 (×6 `(int)VD`, `(int)NB`), packed_launcher.cuh:211 (×4), :325 (×5), :314/:317 (false positives) |
| DS1DEF merge | header | 2 | 1 GU, 1 HM | eb3.cuh:1034:95 `(int)(B*KVH)` (guarded, eb3.cuh:946); include/tc/ops.h:339 (a declaration) |

**No new site from ENG7, DS1 or DS1DEF is a reachable defect.**

- DS1's and DS1DEF's pitched and session paths run inside `apa_eb3_run` / `apa_eb4_run` and the pitched pack. Those
  keep every P1-F3 check, and the pitched paths re-check S at eb3.cuh:988-989 and eb4.cuh:744.
- `ApaDecodeSession` (`apa_session_decode`, eb3.cuh:1173-1182) adds its own refusal of `k.shape[2]`, `v.shape[2] >
  INT_MAX` and `visible <= 0`, then calls `apa_eb3_run` with `session=true`. The extent checks there run
  unconditionally (eb3.cuh:924).
- ENG7's causal-PV code (matmul.cu:280-351) takes `plan.k` and `plan.n` only after `matmul_operand_plan` has refused
  M, N, K > INT_MAX (matmul.cu:115-117).

## 3. The three recorded residuals

| Residual (ENG6-F2 count) | Present at this base | Class here |
|---|---|---|
| Kernel or library arguments narrowed from extents (78, including the sort row) | 78 of 78 | 49 GU, 7 HM, 22 DR |
| `Tensor.sort` topk `k` (1; inside the 78 in F2's census) | yes, bindings.cpp:2046:46 | DR (D11) |
| Implicit narrowings in included `.cuh` headers (63) | 63 of 63, plus 9 new implicit header sites from DS1 (packed_launcher.cuh:211, :325) | 63 GU (+9 GU) |

### The 78, by site

**Guarded upstream (49):**

| Sites | What stops them |
|---|---|
| matmul.cu:220-239 (20) | `matmul_operand_plan` refuses M, N, K > INT_MAX (matmul.cu:115-117) and batch > INT_MAX (:136-138) |
| ops.cpp:837 (5) | the same plan; the caller throws on every issue (ops.cpp:806-816) |
| kernels.cu:5113-5114 (4) | w8a16 refuses M, N, K > INT_MAX at kernels.cu:5097-5099 |
| kernels.cu:8153-8154 (5) | the workspace callers bound S, capacity and D (kernels.cu:8314-8318, :8199-8206, :8227-8228) |
| kernels.cu:4478:60 and 4483:60 (Lchunk) | Lchunk ≤ rows, refused above INT_MAX at :4469 |
| kernels.cu:4634:13/21 and 4639:13/21 (H, L) | they divide rows, refused at :4625 |
| paint_bake.cu:356-488 (8) | :315-318 and :401-404 |
| terrain_objects.cu:388 | ≤ 16 objects (:366-369) |

**Harmless (7).** The GEMV `K` and `G` arguments at kernels.cu:4902:54, 4903, 5349:54/62, 5350, 5599:54/62. The
GEMV branch launches only when K·sizeof(T) ≤ 96 KiB, so K ≤ 49152.

**Defect reachable (22):** listed in section 4 as D1-D11.

## 4. Producing paths (`artifacts/narrow_s0/DEFECTS.json`)

**Fit rule (assumption, lead to check against the device's free memory).** A GPU witness is possible when the
operands plus the entry's outputs total at most 11 GiB. All values below narrow 2^31 → −2^31 unless noted.

**ENG6's refusals stop none of these.** In every case ENG6 checked the launch grid or the row count, not the
narrowed extent.

| ID | Entry (binding) | Site(s) | Smallest operand | Device bytes | Witness | Effect on the current build |
|---|---|---|---|---|---|---|
| D1 | `apa_quantize_gather` (bindings.cpp:2353) | kernels.cu:2141:12 | boundaries fp16 [2^31], codebook fp16 [2^31+1] | 8.0 GiB | GPU | the binary search never runs; every output is codebook[0] |
| D2 | `apa_blend_softmax` (:2640) | kernels.cu:4478:46, 4483:46 (S) | bulk and rank fp16 [1, 2^31] | 12.0 GiB with output | CPU model; fixed-build refusal row with 8 GiB host operands | rows never written (uninitialised output returned); S = 2^32+s reads stride-s rows |
| D3 | `apa_blend_softmax_sink` (:2648) | kernels.cu:4634:29, 4639:29 (S) | bulk and rank fp16 [1,1,1,2^31] (rank shape enforced, :4617) | 12.0 GiB | as D2 | as D2 |
| D4 | `int4_linear_fused` tile (:2362) | kernels.cu:4874:11 (G) | group_size 1, K = 2^31 | 9.0 GiB | GPU reaches it; a G-only effect needs a CPU model (masked by D6c at this size) | wrong scale index |
| D5 | `int4_linear_fused` GEMV | kernels.cu:4902:46 (N) | N = 2^31, K = 8, group_size 8 | 16.0 GiB | CPU model | output never written |
| D6a | `int4_linear_fused` tile | kernels.cu:4922:42 (M) | M = 2^31, K = 2 | 12.0 GiB | CPU model; refusal row 8 GiB host | output never written |
| D6b | `int4_linear_fused` tile | kernels.cu:4922:50 (N) | N = 2^31, K = 2, group_size 2 | 10.0 GiB | GPU (tight) | output never written |
| D6c | `int4_linear_fused` tile | kernels.cu:4922:58 (K) | K = 2^31, group_size 2^30, M = N = 1 | 5.0 GiB | GPU | the k loop never runs; output 0 |
| D7 | `intn_linear_fused` GEMV (:2372) | kernels.cu:5349:46 (N) | N = 2^31, K = 1, bits 2 | 10.0 GiB | GPU (tight) | output never written |
| D8a | `intn_linear_fused` tile | kernels.cu:5369:42 (M) | M = 2^31, K = 1 | 8.0 GiB | GPU | output never written |
| D8b | `intn_linear_fused` tile | kernels.cu:5369:50 (N) | N = 2^31, M = 2, K = 1 | 14.0 GiB | CPU model; refusal row 6 GiB host | output never written |
| D8c | `intn_linear_fused` tile | kernels.cu:5369:58 (K) | K = 2^31, bits 2, group_size 2^30 | 4.5 GiB | GPU | output 0 |
| D8d | `intn_linear_fused` tile | kernels.cu:5369:66 (bytes) | K = 5726623062 (bits 3) | 12.7 GiB | CPU model | wrong row stride (masked by D8c) |
| D8e | `intn_linear_fused` tile | kernels.cu:5370:27 (G) | group_size 1, K = 2^31 | 8.5 GiB | GPU reaches it; G-only effect needs a CPU model | wrong scale index |
| D9 | `mxfp4_linear(_expert)` GEMV (:2376, :2378) | kernels.cu:5599:46 (N) | N = 2^31, G = 1 | 38 GiB | CPU model | output never written |
| D10a | mxfp4 tile | kernels.cu:5619:42 (M) | M = 2^31, K = 32 | 132 GiB | CPU model | output never written |
| D10b | mxfp4 tile | kernels.cu:5619:50 (N) | N = 2^31, M = 2 | 42 GiB | CPU model | output never written |
| D10c | mxfp4 tile | kernels.cu:5619:58 (K) | G = 2^26 (K = 2^31) | 5.1 GiB | GPU | output 0 |
| D10d | mxfp4 tile | kernels.cu:5619:66 (G) | G = 2^31 | 160 GiB | CPU model | masked by K |
| D11 | `Tensor.sort` (:2045-2046) | bindings.cpp:2046:46 | last extent 2^32 → k = 0 (2^31 → k = −2^31) | 4 GiB, host | CPU row (the `k == 0` return precedes any launch, kernels.cu:6239); lead to check that a 2^32-element host uint8 tensor can be built publicly | 2^32: empty `(…, 0)` result with no error; 2^31: refused, naming a k the caller never passed (kernels.cu:6233-6235) |
| D12 | `apa_gemm_selective_attention`, `_cached`, `_debug`, `apa_blend_softmax`, `_sink` (:2534, :2545, :2569, :2640, :2648) | bindings.cpp:2540, 2552, 2574, 2644, 2653, col Lq and window (10 sites) | Lq = 2^32 + 5 narrows to 5; 2^31 narrows to −2^31 (the legacy Lq ≤ 0 path) | small tensors | GPU line on the current build; CPU refusal row once fixed (the check is in the binding) | the call runs with another causal geometry and returns normally. **Scalar, not an extent: lead ruling R-2** |

### Consumers (grep only; product paths, excluding `artifacts/`, `WorkTree/` and `Fork/`)

- **Project-Voice engine and GRM:** 0 calls of any D1-D12 entry. Every `.sort(` hit is numpy or a Python list.
- **GRAPA:**
  - `grapa/codebooks.py:80` calls `apa_quantize_gather` with boundaries of `(1 << self.bits) - 1` entries, many
    orders of magnitude below 2^31.
  - `grapa/attention.py:16` names `apa_blend_softmax` in a comment.
  - Every other hit is under `artifacts/` (copied mutation trees) or `tests/`.
  - No consumer passes an extent or an Lq near 2^31.

### Findings outside the narrowing definition (not classified, registered successors)

- **(a)** `apa_blend_softmax` never checks rank's shape against bulk's: kernels.cu:4452-4490 has no check. A smaller
  rank is read out of bounds. The sink variant checks it at :4617.
- **(b)** `apa_quantize_gather` (kernels.cu:2138-2151) checks neither the codebook size (`nb + 1` entries are read)
  nor the dtypes and devices of boundaries and codebook.
- **(c)** ENG6-F3's product and ceiling census (UBSan instrumentation points) was not re-taken at this base. The new
  ENG7, DS1 and DS1DEF code is covered here for narrowings only.

## 5. Draft order for the implementing round (NARROW-I1)

**Title.** NARROW-I1: refuse the extents and scalars that reach an `int` narrowing unchecked (D1-D12).

**Seat.** Claude (a Codex seat risks the content filter on the heavy host rows and CUDA-call counters; see the
memory notes on fault-injection harnesses).

**Base.** Production main at dispatch. The census is re-run first, and the seat stops if any `defect_reachable` row
has moved or any `unclassified` row appears.

### Fix rule per class

| Class | Rule |
|---|---|
| defect_reachable (extent) | **Refuse at entry**, before the output allocation and before any CUDA call. Use ENG6's `check_int_value` / `check_int_extent` (kernels.cu:103, :108), naming the entry, the operand or axis, and the value. Nothing is clamped or rerouted. A value ≤ INT_MAX never fires a refusal (ENG6's R1). |
| defect_reachable (scalar, D12) | Refuse `Lq` and `window` outside [INT_MIN, INT_MAX] in the five bindings before the engine call, naming the argument. **Lead ruling R-2.** |
| guarded_upstream | No change. Each row cites its check. The census is the regression check (R-4). |
| harmless | No change. The 11 false positives may be fixed in the scanner's lexer (R-5, optional). |

**Fix sites:**

| ID | Fix |
|---|---|
| D1 | `apa_quantize_gather`: boundaries.numel() ≤ INT_MAX (≤ INT_MAX − 1 if the codebook check from finding (b) is added: R-6). |
| D2, D3 | S ≤ INT_MAX, moved before `NDArray out(…)` (kernels.cu:4463, :4622). |
| D4-D6 | `int4_linear_fused`: M, N, K and G ≤ INT_MAX before `NDArray out` (kernels.cu:4875). |
| D7, D8 | `intn_linear_fused`: M, N, K, G and bytes ≤ INT_MAX before `NDArray out` (kernels.cu:5329). |
| D9, D10 | `mxfp4_linear_launch`: M, N, K and G ≤ INT_MAX before `NDArray out` (kernels.cu:5579). Both mxfp4 entries share it. |
| D11 | `Tensor.sort`: refuse a last extent > INT_MAX in the binding. Widening topk's `k` to int64 is the alternative (R-3). |

### Witnesses

| Kind | Rows |
|---|---|
| CPU refusal rows, host operands, 12 G scope, 0 CUDA calls (ENG3's counter) | D1 (8 GiB), D2/D3 (bulk + rank 8 GiB, refusal before `out`), D6a (x 8 GiB), D6b, D6c, D7, D8a, D8b (6 GiB), D8c, D8e, D10c, D11 (uint8 [2^32], 4 GiB), D12 (tiny) |
| Boundary pairs, one per refused operand | value INT_MAX accepted (reaches the next check or the device: on host operands, the existing device refusal or the CUDA-call counter shows ≥ 1 call), INT_MAX + 1 refused |
| GPU lines, current build B vs fixed E | B shows the wrong result, E refuses: D1 (expect codebook[last], B gives codebook[0]), D6c, D8c and D10c (B returns 0, reference x·W ≠ 0), D8a (B leaves the output unwritten, so the line compares B's output on sampled rows with a host reference), D6b and D7 (10 GiB: run only if the line's free-memory pre-check passes), D12 (small) |
| CPU arithmetic models | Python models of each kernel's index arithmetic under int32 wrap: D2, D3, D4 G-only, D5, D6a, D8b, D8d, D8e G-only, D9, D10a, D10b, D10d. Each asserts (i) the fixed entry's refusal predicate is true for every operand value whose narrowed value differs from its int64 value, over a registered sample including 2^31 − 1, 2^31, 2^32 − 1, 2^32 and 2^32 + 5; and (ii) the model reproduces the observed B behaviour on the GPU-fit cases (D6c, D8c, D10c) before it is trusted for the rest. |

**GPU line smoke (L02).** Each line gets a dry run with `FORGE_GPU_DRY_RUN=1` (exit 78) before the lease, with module
sha256 checks in the runner, as ENG6's `eng6_gpu_line.py dry`. The post-device verdict code is driven on constructed
records. Free memory is checked on the device inside the line, with a registered stop below the line's bytes plus
512 MiB.

### Mutants (L41)

Each mutant writes a mutant-only marker at the mutated line (`fprintf(stderr, "NARROWI1 <id>\n")`, as ENG6's reach
markers), and the verdict needs that marker in the killing row's captured stderr. That proves the killing test runs
the mutated line.

| Mutant | Change | Killing assertion |
|---|---|---|
| n1 | drop D1's refusal | D1 CPU row: refusal text naming `apa_quantize_gather` and 2147483648; 0 CUDA calls |
| n2 | D2's S refusal after the output allocation | D2 GPU or CPU row: 0 device allocations on refusal (ENG3 counter, GPU line) |
| n3 | drop D2's S refusal | D2 refusal row |
| n4 | D3: compare against INT_MAX + 1 (off by one) | the D3 boundary pair (INT_MAX + 1 must be refused) |
| n5-n8 | drop the int4 M, N, K, G refusals, one each | the matching int4 row |
| n9-n13 | drop the intn M, N, K, G, bytes refusals, one each | the matching intn row (bytes: the CPU model row asserting the predicate covers K = 5726623062) |
| n14-n17 | drop the mxfp4 M, N, K, G refusals | the matching mxfp4 row (M, N, G: model rows) |
| n18 | `>=` for `>` in a shared refusal | the boundary row at exactly INT_MAX (must pass) |
| n19 | drop the sort refusal | the D11 row: refusal, not an empty result |
| n20 | drop the Lq refusal (R-2) | the D12 row with Lq = 2^32 + 5 |

### Cost forecast (reasoning, not measured)

- **Code.** About 60-90 changed product lines (kernels.cu and bindings.cpp), plus about 25 CPU rows (about 12 heavy,
  4-8 GiB host each, run in the 12 G scope), about 10 GPU lines (4.5-10 GiB, 1-3 minutes each) and about 12 model
  rows.
- **Builds.** About 23 (B, E, E_ubsan control and 20 mutants). ENG5's whole tree with arms and mutants was 989 MB.
- **Seat time.** One implementation round of about 4-6 hours, one GPU window of about 1 hour, then a cross-model
  blind review. ENG6 needed three fix rounds after its first review (F1-F3); this round is narrower (one rule, one
  helper), so expect one or two.

### Registration checklist for the lead to finish

- **L01:** python3, gcc/g++ 13.3, nvcc 12.6.85, cmake 3.28.3, `compute-sanitizer` not used; each run with `--version`
  and one no-op.
- **L02:** each GPU line dry run exit 78 and module check before the lease, as above.
- **L08:** the census scripts are reused from `artifacts/narrow_s0/`, hashes as section 1.
- **L16:** the cheapest passing round refuses only the GPU-fit sites. It is excluded because every `defect_reachable`
  row in `NARROW_CENSUS.json` must carry a refusal line at E and a killing row or model.
- **L41:** mutants and markers as above.
- **L55:** the value table per refused operand (before and after).
- **L58:** probes import the engine; record the module sha256 per arm.
- **L67:** disk floor at the build, with the stop line set at sealing.
- **L81:** comparisons name the record fields.
- **L90:** roles from the census.
- **L99:** re-take the census at dispatch.
- **L114 / L164:** heavy rows and builds in their own `systemd-run --user --scope -p MemoryMax=12G`; on a memory miss,
  wait 20 minutes in 60-second steps, then STOP.
- **L118:** census every test and gate that calls the five changed entries (int4/intn/mxfp4 linears, blend softmax,
  quantize gather, sort) before amending any of them.
- **L127:** the final message is the report.

### Rulings the lead must make (each marked in this draft)

| Ruling | Question | Recommendation |
|---|---|---|
| R-1 | refuse or widen the kernels' `int` arguments | refuse: widening changes the SASS of every accepted call, and no consumer is near the limits |
| R-2 | are scalar arguments (D12) in scope? | yes, a binding check costs nothing at run time |
| R-3 | `Tensor.sort`: refuse or widen k | refuse |
| R-4 | gate the census (re-run the scanner and classifier; fail on any new `unclassified` or `defect_reachable` row) as a standing check | |
| R-5 | fix the scanner's `sizeof(T)` false positives | |
| R-6 | take findings (a)-(b) in this round or route them to ENG8 | |
| R-7 | exception type | RuntimeError through `check_int_value`, as ENG6, not the APA helpers' ValueError |
| R-8 | the 11 GiB fit rule | |

## 6. Prior art

| What | Taken | New here |
|---|---|---|
| CERT C INT31-C ("ensure that integer conversions do not result in lost or misinterpreted data"; CERT C Coding Standard, 2016 ed.) | the rule: range-check before narrowing, refuse rather than wrap | the per-site census at this base |
| GCC `-Wconversion` (GCC manual); Clang's `-Wshorten-64-to-32` is the analogue | the implicit-narrowing census input, unchanged from ENG6-F2 | — |
| ENG6-F2's scanner and class table (eng6:scripts/eng6_narrowscan.py, eng6_narrow_census.py; reuses eng6_divscan.py lexing) | the scanner byte for byte; its classes as the carried basis | header and harness explicit casts, the S0 classes, citation carry-over |
| difflib `SequenceMatcher` (Ratcliff/Obershelp pattern matching, 1988), as ENG6-F3's line map | line maps across the merged rounds | the chain over seven merges and the round attribution; no prior art known to me for the chain |
| ISO C++20 [conv.integral] (modular narrowing; implementation-defined before C++20, modular on GCC) | the before/after arithmetic in DEFECTS.json | — |
| Clang `-fsanitize=implicit-conversion` / `implicit-integer-truncation` (Clang 7, 2018) | not used (GCC has no equivalent) | proposed as a possible dynamic witness if the host compiler can be Clang; unverified, lead to check: "nvcc -ccbin clang implicit-integer-truncation" |
| Mutation testing (DeMillo, Lipton and Sayward, 1978); reach markers after the RIP model (Offutt; unverified, lead to check: "RIP reachability infection propagation Offutt") | the mutant and marker design of the draft | — |
| Hoare-style precondition refusal before any side effect, as in this engine's `numel_of` and ENG6's `check_int_value` | the fix rule | — |

## 7. Deviations

1. **`eng6_divscan.py` was also copied** (byte-identical), because the scanner imports it. The order names two
   scripts.
2. **The census script was not run on this base's scan.** Its literals are keyed by F1-A1 line numbers, so a run
   would classify by stale lines. It was run unchanged on its own F2 input instead (byte-identical output), and the
   base classification is `narrows0_census.py`.
3. **Source types for explicit casts are a heuristic**:
   - `int64_t` for `.shape[` and `numel()` operands;
   - `size_t` for `.size()`;
   - otherwise a lexical lookup of declarations in the enclosing function, else "unknown".

   Implicit sites carry GCC's reported type.
4. **"Round introduced" is the first chain step at which the line appears.** The 105 header and harness sites labelled
   "present at F1-A1" existed but were never scanned (explicit casts outside ENG6's glob).
5. **The bash write guard refused one heredoc-with-redirect command** (a query script). Re-done with the Write tool;
   no file was affected (L56(a)).
6. **Git-ignored receipts.** `*.json` and `*.log` receipts under `artifacts/narrow_s0/` are git-ignored (14 files,
   listed in the final report); a commit needs `git status --ignored`.
7. **L56(b):** 0 repairs. **L164:** MemAvailable was 23.4 GB at the build; disk free was 43.2 GB at the build (stop
   line 35 GB) and 38.2 GB after.

## 8. Ledger

- 15:29 read the order, HOUSE_RULES and AGENTS.md; `date` 2026-12-14 15:29 EST.
- 15:30 L01 versions (`artifacts/narrow_s0/PREFLIGHT_L01.txt`); copied the three ENG6 scripts; sha256 equal.
- 15:30-15:34 host translation and -Wconversion: 14/14 files exit 0; .ii files in `tensor_cuda/build-narrows0/ii`
  (112 MB).
- Unchanged scanner: 407 sites. Wrapper: 528.
- Lineage: 375/375 F2 texts match at F1-A1; 370 present, 5 gone, 158 new. Deterministic on re-run (cmp equal).
- Census: 528 rows, 32 DR, 408 GU, 88 HM, 0 UC; 0 missing fix anchors; 0 uncarried citations.
- Reproduction: the copied scanner on F1-A1 gives a `sites` list equal to F2's; the copied census gives output
  byte-identical to F2's.
- DEFECTS.json: 21 producing paths. GPU-fit: D1, D4, D6b, D6c, D7, D8a, D8c, D8e, D10c, D11 (host), D12.
- Consumer grep: Voice and GRM 0; GRAPA product 1 call (`codebooks.py:80`).
- Prior art: section 6 (also in each script's docstring).
