# ENG6-F3 report (Claude Opus 5.5, high effort)

**Verdict: my part passes.**
- G1 passes on EF4: 154 of 154.
- GU passes: the reviewer's probe, unchanged, gives **0 UBSan runtime reports** on all 17 witnesses on EF4_ubsan. The EF3_ubsan control gives the 9 reports the reviewer saw.
- G4's CPU half passes: 5,919 test IDs on each build, 0 differences.
- Both mutants are killed under UBSan, and the EF4_ubsan control passes 18 of 18.
- G6 passes.
- All 22 GPU lines are staged, and each dry run exited 78.

**One point needs your ruling:** two of GU's 17 witnesses end at the device, not in a refusal or an empty result. Details are under GU and Deviation 1.

Worktree root W = `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6`. Line numbers below are EF4 lines.

## Each finding's fix
- **ENG6R3-F01, ceilings after narrowing.**
  - New helper `ceil_div_nonneg` (kernels.cu:151) computes `x / k + (x % k != 0)` in int64. It gives the same value as `(x + k - 1) / k` for every x ≥ 0, without forming the sum.
  - Split-K dispatch (:3021):
    - `checked_split_parts` (:2534-2540) refuses a part count above 65535, naming the entry.
    - The callers pass the entry name and `rows` (:3111, :3424).
    - The refusal runs before any allocation.
  - The four reclassified sites:
    - fused_sdpa_noncausal's q-tile count (:8202);
    - apa_int4_sdpa_noncausal (:8552);
    - apa_selective_int4's fixed and wave layouts (:2924, :2932, :2936, :2937-2940). The partition width is checked against INT_MAX (:2938). apa_selective_int4 also refuses split and stats part counts above 65535 (:7433-7434);
    - bk3's grid (:4342).
  - Their census class is corrected to defect.
- **ENG6R3-F02.**
  - `saturating_extent_product` is now zero-first (:111-118).
  - `rows` comes from the validated `rows64` in all four entries: :3082/3087, :3399/3404, :3774/3779, :3827/3832.
- **ENG6R3-F03.**
  - `intn_packed_bytes` checks `K * bits` and then `+ 7` with `__builtin_add_overflow` (:5211-5218).
  - kv_int4_pack uses the new zero-first `checked_extent_product` (:5824, helper :133).
  - axis_split builds `outer` and `inner` through `numel_of` (:6226-6227).
  - apa_selective_attention_int4_impl gets `rows64` from the saturating product (:8277).
  - conv.cu checks `C * kh * kw` (:171-175).
- **ENG6R3-F04.** New G1 row `mxfp4_linear_expert-f3_expert_offset_overflow`. It refuses with "expert offset expert_idx * N = 2 * 4611686018427387904 overflows int64" and 0 CUDA calls.
- **New census defects, fixed:**
  - bk2's launch grid `B*KVH*S` is now checked (`check_kv_rows`, :145; used at :4107 and :4132);
  - flatten's merged extent product is checked (ops.cpp:1312-1318).

## Census (`W/artifacts/eng6/NARROW_CENSUS_F3.json`)
**How it was found.** The two new patterns come from GCC's own UBSan instrumentation points (`scripts/eng6_ubsanops.py`: `-fsanitize=signed-integer-overflow -fdump-tree-ubsan-lineno` on the host translation of every .cu and .cpp). `scripts/eng6_narrowscan.py --f3` merges them with F2's narrowing scan and a lexical product scan. F2's 375 rows carry over to EF3 through a line map, with 0 unmapped.

1,690 rows, 0 unclassified, **27 defect sites, each with an EF4 fix line** (0 without).

| Pattern | Defect | Guarded | Cannot overflow | Outside |
|---|---|---|---|---|
| Ceiling | 17 | 6 | 89 | 27 (.cuh headers) |
| Product (compiler) | 25 | 39 | 61 | 173 (.cuh headers) |
| Product (lexical only) | 2 | 3 | 5 | 869 (not a signed multiply) |
| Narrowing | 5 (the REV3 reclassifications) | 156 | 16 | 63 headers + 78 arguments + 49 not extents + 7 already 32-bit |

**Re-census of EF4** (`f3/CENSUS_DELTA_EF4_F3.json`):
- The scanned files drop from 237 UBSan sites to 196.
- No site remains on any EF3 defect line, apart from bk1's guarded `B*H*L` pairs, which share the `DISPATCH_FLOAT` line (:4118) with the removed bk2 pairs.
- All 4 sites on changed lines are bounded.

## Gate receipts
- **G1: PASS.** `W/artifacts/eng6/g1/G1_EF4_F3.xml`: tests 154, failures 0, errors 0.
  - Rows: `g1/EF4_cpu_probe_F3.json` (EF4 module a27ad205…) and `g1/B_cpu_probe_F3.json` (Build B, 152 rows).
  - The F2 rows match F2's Build B record except the values of six unwritten Build B outputs, as F1-A1 found.
- **GU: PASS.** Verbatim per witness (`W/artifacts/eng6/f3/GU_EF3_control_F3.json` and `GU_EF4_F3.json`; probe sha256 579b828c…, unchanged). EF3_ubsan gave **9 reports**; EF4_ubsan gave **0**.

| Witness | EF3_ubsan | EF4_ubsan |
|---|---|---|
| defect_F01_…_splitk (×2) | `kernels.cu:2994:21: runtime error: signed integer overflow: 2147481601 + 2048 cannot be represented in type 'int'` | `RuntimeError: apa_selective_attention[_sink]: split-K part count ceil(S / 2048) = 1048576 exceeds the CUDA grid y-dimension limit 65535; refused` |
| defect_F02_…rows_L0 | `:3058:15: … 65536 * 65536 … 'int'` | `RETURNED [65536, 65536, 0, 1]` (= B) |
| defect_F02_…fwd_train | `:3748:15: … 65536 * 65536 …` | `RETURNED [65536, 65536, 0, 1] [65536, 65536, 0] [65536, 65536, 0]` (= B) |
| defect_F03_intn | `:5179:12: … 3074457345618258688 * 3 … 'long int'` | `RuntimeError: intn_dequant: packed bits K * bits = 3074457345618258688 * 3 overflows int64; refused` |
| defect_F03_kv_int4_pack | `:5786:19: … 1099511627776 * 1073741824 …` | `OverflowError: NDArray: byte size overflows int64 …` (= B) |
| defect_F03_int4_rows64 | `:8237:29: … 4611686018427387904 * 2 …` | `RuntimeError: apa_selective_int4 shape exceeds CUDA launch range` (= B) |
| defect_F03_argmax | `:6188:40: … 1073741824 * 1099511627776 …` | `OverflowError: numel_of: the element count of a shape overflows int64` |
| defect_F01_fused_sdpa Lq=INT_MAX | `:8162:29: … 2147483647 + 64 …` | `CUDA error at fused_sdpa_noncausal[qtile]: no CUDA-capable device is detected` (admitted value, as on B) |
| 8 fix_* witnesses | no report | no report, same outputs |

- **G4 CPU: PASS.** `W/artifacts/eng6/G4_CPU_COMPARE_F3.json`.
  - Both builds give `{'skipped': 555, 'passed': 3174, 'failed': 2175, 'error': 15}`, with 0 differences and l128 ok.
  - Build B's own result changed on one ID between F2's session and this one (`test_apa_sp4g_a5.py::test_a5_full_cached_fork_capture_saves_metadata_and_merge`). It passes on both builds here.
- **G6: PASS.** Writes were limited to W and /tmp/eng6_*. No GPU use, no git writes (only archive, show, diff and status), nothing deleted outside /tmp.
- **Intended changes:** `W/artifacts/eng6/INTENDED_CHANGES_F3.json` has 14 rows and 3 classes with no CPU row. It was written at 11:36:54, before any EF4 run.

## Mutant table
| Mutant | Module | Result |
|---|---|---|
| m18_ceil_int32 | edf5e84a… | **KILLED**: G1 2/2 with the marker; GU 2 reports (`kernels.cu:3022:85: … 2147481601 + 2048 …`) |
| m19_product_unchecked | 13c80d8d… | **KILLED**: G1 1/1; GU 1 report (`kernels.cu:5213:15: … 3074457345618258688 * 3 …`) |
| EF4_ubsan (control) | 1b6a53d6… | control passed 18/18, 0 reports |

## Staged GPU lines (`W/artifacts/eng6/GPU_LINES_F3.json`)
- **Lines:** g2h_B, g2h_E, g4h_B_01..10 and g4h_E_01..10, run with `python3 -B -P scripts/eng6_gpu_line.py run <line>`. Forge commands:
  - `forge-gpu-run --min 60 --max 540 --label eng6-g2h_B -- timeout 420s python3 -B -P scripts/eng6_gpu_step.py g2h_B`
  - `--min 480 … timeout 500s` for the g4h lines.
- **Dry runs:** each of the 22 exited 78, with module checks ok.
- **Post-device code driven on F2's recorded data:** g2fcompare PASS; g4 compare PASS; line_verdict tested on constructed records.
- **G3 and G7 are not re-run.** The embedding path is byte-identical between EF3 and EF4 (`f3/EMBEDDING_UNTOUCHED_F3.txt`): 0 diff lines mention embed, and the function bodies compare equal.

## Census of consumers (L118 and the operand census)
- **Grep:** `f3/CONSUMERS_F3.txt` finds Voice 37, GRAPA 485 and GRM 324 hits. These are superset matches; most are numpy or torch `argmax`/`cumsum`.
- **Consumer shapes:** no consumer shape reaches a changed refusal (extents near INT_MAX, or zero-element views with huge extents). This is reasoning, not a measured check.
- **Re-run:** G1, GU, G4 CPU, the mutants, and the census.
- **Staged:** g2h and g4h.
- **Not re-run:** G3, G7 and m01–m17, because their sites did not change. F2's lines no longer match their recorded script hashes; those lines had finished.

## Deviations
1. **GU wording (needs your ruling).** Two witnesses end at the device, not in a refusal or an empty result:
   - `fix_gds_boundary_int_max_ok` is the reviewer's own admitted-value check.
   - `fused_sdpa Lq=INT_MAX`: EF4 now computes its tile count exactly, so the shape is admitted.
   Build B ends the same way on both.
2. The new census patterns are compiler-driven (`eng6_ubsanops.py`) and merged by narrowscan `--f3`. The product pattern also covers 64-bit unchecked products.
3. axis_split refuses with numel_of's OverflowError, Build B's exception type, not a message naming the entry.
4. Existing comments in the touched files were not stripped, to keep the confirm review's diff to the fixes.
5. **No G1 row** where no CPU path reaches the site or the operands exceed the 12 G scope:
   - bk2 (8 GiB or more of operands);
   - bk3 (16 GiB or more);
   - the int4 sdpa q-tile count, and the apa_selective_int4 split checks (the pack launch comes first).
6. **L56(a), my own slips:**
   - A `-dumpbase=` flag made GCC write 9.9 GB of extra dumps; they were in /tmp and were removed.
   - One wait matched its own shell through pgrep and sat out its 540 s bound.
   - The first EF4_ubsan control run used a wrong test ID; it was moved to `mutants/superseded_F3/` and re-run.
7. **L56(b):** 2 of 3 repairs used, for two JSON-append tail asserts.
8. **Scratch left:** `/tmp/eng6_f3` (536 MB), `/tmp/eng6_src_{EF4_ubsan,m18_ceil_int32,m19_product_unchecked}`, `/tmp/eng6_tmp`.

## Files written (L160: `git status --porcelain -uall` new entries, plus ignored files)
- **Commit, tracked modified:**
  - Product: `tensor_cuda/src/{kernels.cu,conv.cu,ops.cpp}`.
  - Tests: `tensor_cuda/tests/test_eng6_operand_contracts.py`.
  - Scripts: `scripts/eng6_{gpu_line,gpu_step,gpu_verdict,mutants,narrowscan,probe,rows,suite}.py`.
  - Receipts: `artifacts/eng6/{LEDGER.md,MUTANTS.json,MUTANT_RESULTS.json,build/build_receipts.json}`.
- **Commit, new files:**
  - Scripts: `scripts/eng6_{gu,ubsanops,narrow_census_f3,census_delta_f3}.py`.
  - Suite sources: `artifacts/eng6/suite_src/EF4/*` (7 files) and `suite_src/B/tensor_cuda__src__ops.cpp`.
  - Top-level receipts: `artifacts/eng6/{INTENDED_CHANGES_F3.json,NARROW_CENSUS_F3.json,G4_CPU_COMPARE_F3.json,GPU_LINES_F3.json}`.
  - Under `artifacts/eng6/f3/`:
    - `{probe_f2_overflow_witnesses.py,PROBE_SHA256_F3.txt,preflight_L01_F3.txt,source_F3.diff,CONSUMERS_F3.txt,EMBEDDING_UNTOUCHED_F3.txt}`;
    - `{GU_EF3_control,GU_EF4,GU_m18,GU_m19}_F3.json`;
    - `{ubsan_ops_EF3_F3,ubsan_ops_EF4_F3,narrow_scan_EF3_F3,CENSUS_DELTA_EF4_F3,G2H_DRIVE_F3_on_F2_data,G4H_DRIVE_F3_on_F2_data,LINE_VERDICT_DRIVE_F3}.json`;
    - `wconv_EF3/*` (14 logs and `gen_exits.json`).
  - G1: `artifacts/eng6/g1/{B_cpu_probe_F3.json,EF4_cpu_probe_F3.json,G1_EF4_F3.xml}`.
  - G4: `artifacts/eng6/g4/{cpuh_B,cpuh_EF4}/{outcomes.json,progress.json,part_1/outcomes.json}`.
  - Mutants: `artifacts/eng6/mutants/{m18_ceil_int32,m19_product_unchecked,EF4_ubsan}{.json,.xml,_rows.json}` and `mutants/superseded_F3/*` (3 files).
  - Dry runs: `artifacts/eng6/gpu_dry/{g2h_B,g2h_E,g4h_B_01..10,g4h_E_01..10}.json`.
  - Builds: `artifacts/eng6/build/BUILD_{EF4,EF4_ubsan,m18_ceil_int32,m19_product_unchecked}.json` and their 8 configure and build logs.
- **Scratch, not committed** (as in earlier rounds):
  - `artifacts/eng6/g4/{cpuh_B,cpuh_EF4}/part_1/junit.xml`;
  - `tensor_cuda/build-eng6/{EF4,EF4_ubsan,m18_ceil_int32,m19_product_unchecked}/` (Makefile, cmake_install.cmake, pkg/*, module);
  - `tensor_cuda/tensor_cuda/_tensor_cuda…so` (EF4's module, ignored);
  - `logs/eng6_*_F3*.log` (15 files).

Python scripts I wrote, all run as `-B -P`; none shares a standard-library module name: eng6_gu.py, eng6_ubsanops.py, eng6_narrow_census_f3.py and eng6_census_delta_f3.py.

**Module sha256s:**

| Build | sha256 |
|---|---|
| EF4 | a27ad205a50137b3d4a43595f69ddf4b96bdf78e16a04e0dcc1df79bf28729e0 |
| EF4_ubsan | 1b6a53d6b27960cce08ebaf2ec45532df657f79acaa53cb3b62a3b194c6a0a03 |
| m18 | edf5e84ae60a127762944ffb717d5c269c194b6259067dcda415849f12b25141 |
| m19 | 13c80d8de0135770f5489afc8d442c6397a3ae69365721d5f3242909bfab1137 |
| B | a02d74742227556996a0430f3b88c8b90dba3047f937af17e0a789400c222ac2 |

## Prior art
- **F01:**
  - Remainder-form ceiling division (Warren, *Hacker's Delight*, 2nd ed., 2012), already used in this engine's fill_grid_blocks.
  - CUDA's grid y limit of 65535.
  - Taken: both. Mine: where they are applied.
- **F02, F03 and the census fixes:**
  - Zero-first checked products, as in this engine's numel_of.
  - GCC `__builtin_mul_overflow` and `__builtin_add_overflow` (GCC 5, 2015); CERT C INT32-C.
- **Census:**
  - GCC UBSan (GCC 4.9, 2014) with `-fdump-tree-ubsan-lineno`.
  - Using a sanitizer's instrumentation points as a static census: no prior art known to me. Unverified, lead to check: "static enumeration of sanitizer instrumentation sites".
- **GU:** differential testing of two builds (McKeeman, 1998). Unverified, lead to check.
- **Mutants:** mutation testing (DeMillo, Lipton and Sayward, 1978).

## CHANGELOG entry (tensor_cuda/CHANGELOG.md)
```
## 2026-12-01 — ENG6-F3 (orders/ENG6_F3_REVIEW3_HARDENING.md), commit:
- Ceilings on extents narrowed to int are computed in int64 in remainder form: the split-K dispatch, apa_selective_int4's
  fixed and wave layouts (and _apa_int4_decode_plan), the q-tile counts of fused_sdpa_noncausal and
  apa_int4_sdpa_noncausal, apa_selective_bwd_bk3's grid. A split-K or split-stats part count above 65535 (grid y) is
  refused before allocation naming the entry; a wave partition width above 2147483647 is refused (ENG6R3-F01).
- saturating_extent_product is zero-first; the four apa_selective_* entries take rows from the validated int64
  product; apa_selective_splitk_dispatch receives rows and the entry name (ENG6R3-F02).
- Zero-first checked int64 products: intn_packed_bytes (K * bits, + 7), kv_int4_pack rows, apa_selective_attention_int4
  rows64, axis_split (argmax/argmin/cumsum), im2col's C * kh * kw (ENG6R3-F03).
- Census defects (NARROW_CENSUS_F3): apa_selective_bwd_bk2's launch grid B * KVH * S refused above 2147483647;
  flatten's merged extent product checked.
- G1 row for mxfp4_linear_expert's expert-offset guard (ENG6R3-F04).
```

---

## Lead notes (2026-12-01 07:3x EST)

Filed verbatim from the seat's final message (L127). Lead check on disk (scratchpad `eng6_f3_verify.py`, counts from
its output):
- **GU:** the copy's sha256 equals the reviewer's probe (`579b828ce6020ecd…`). EF3_ubsan: 9 reports in the UBSan slot,
  9 `runtime error` lines in the verbatim output. EF4_ubsan: 0 and 0. 17 of 17 witnesses on both; `CUDA_VISIBLE_DEVICES`
  empty.
- **G1:** `G1_EF4_F3.xml` tests 154, failures 0, errors 0, skipped 0.
- **G4 CPU:** 5,919 IDs on each build, counts equal, complete on both, 0 differences, 0 unexpected.
- **Census:** 1,690 rows, 0 unclassified, 27 defect sites, 0 without an EF4 fix.
- **Intended changes:** 14 rows, written 11:36:54Z, before the EF4 runs.
- **Dry runs:** 22 of 22 exit 78, no module-check failures.
- **Mutants:** m18 and m19 killed (G1 rows fail with UBSan reports); EF4_ubsan control 18 passed.

**Ruling on deviation 1 (GU wording).** The order's "every witness ends in a refusal or the empty result Build B gives"
was the lead's wording, written for the defect witnesses. It missed the reviewer's admitted-value witnesses. The
governing rules are R1 and F2's "a refusal never fires for a value at or below INT_MAX". For
`fix_gds_boundary_int_max_ok` and `fused_sdpa_noncausal` at Lq = INT_MAX, a refusal would break R1; reaching the device,
as Build B does, is the right end. The hard bar (0 UBSan reports on all 17) holds. Accepted; lead registration-wording
fault, ledgered. The confirm review is asked whether the device side of the Lq = INT_MAX q-tile path stays in range
(kernel-argument narrowing itself stays with ENG-NARROW-RESIDUALS).

**Deviation 5 (no G1 row where no CPU path reaches the site):** within the order ("where a CPU path reaches the site").
The confirm review reads bk2, bk3, the int4 sdpa q-tile count and the apa_selective_int4 split checks.

**Deviation 4 (existing comments kept):** accepted for the confirm review's narrow diff; the lean pass on the touched
files goes in the merge preparation with a parse-identity check.

**Commit (L160):** the seat's list, plus 5 files it copied with their old mtimes (the probe copy and 4 suite-source
files). Held back as in earlier rounds: build-eng6 trees, modules, `logs/`, junit scratch and the 8 build/configure logs.
Next: the 22 GPU lines, then the lead's G1 and G4 CPU re-run on a git archive of this commit, then the confirm review of
F3's diff (Gemini, after the 09:23 pool reset).
