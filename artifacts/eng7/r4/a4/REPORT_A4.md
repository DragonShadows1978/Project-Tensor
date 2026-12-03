# ENG7-PX Amendment 4

**Registered CPU seat acceptance passed.** P passed all 12 G1 tests. G4 CPU matched ENG6 Build B on 5,867 recorded IDs. G6 and all 198 H1 site checks passed. Build P and six mutants compiled. All 54 staged lines returned 78 with `would_start=true`. Device verdicts and timing, the lead's L160 archive rerun, and the narrow confirm review remain pending. [CPU parity](G4_P_CPU_COMPARE.json) · [H1](HARNESS_HOST_CHECK_A4.json) · [G6](G6_STATUS_A4.txt) · [Device manifest](GPU_LINES_A4.json)

## Product and census

| Finding | Change and evidence |
|---|---|
| F01, F02 | The sparse compactor calls the engine FP32 dot helper after it fills the row's selected-index slice. Each pair uses Q at its row and K at the grouped KV head and selected key. The slot determines which warp gets the pair. It never enters the arithmetic. The dense branch's atomic cursor feeds telemetry, and dense exact scores are addressed by matrix coordinate. Dense compaction, dense GEMM and blend, branch admission, and the predicate match the registered source byte for byte. [Compaction and dispatch](../../../../tensor_cuda/src/gemm_apa.cu#L373) · [Reduction](../../../../tensor_cuda/src/gemm_apa_refine.cuh#L12) · [Dense census verification](G6_STATUS_A4.txt) |
| F03 | The existing sparse compaction CTA refines its row's slice, `[row ? row_ends[row-1] : 0, row_ends[row])`. Empty slices do no dot work. There are no standalone sparse refine launches, gather buffers, scatter launches or selection-count readbacks. The final call-counter readback remains at line 744. The host reasoning bound is one warp dot per selected pair, with the existing compaction work. [Dispatch](../../../../tensor_cuda/src/gemm_apa.cu#L688) · [Readback](../../../../tensor_cuda/src/gemm_apa.cu#L744) |
| F06 | Removed the obsolete clamping and sole-sync comments. The stats docstring now records that `overflow_calls` counts calls with a chunk above nominal capacity and `dropped` is zero. [Stats docstring](../../../../tensor_cuda/tensor_cuda/__init__.py#L1314) |
| F07 | Added a block barrier between reading the total from `red[0]` and publishing per-thread sums of squares to the same shared array. [Barrier](../../../../tensor_cuda/src/gemm_apa.cu#L305) |
| F08 | Registered A01's fused-route eligibility for mask-free, non-causal encoder calls with `TC_FUSED_SDPA_NONCAUSAL=1`. Also registered the allowed A05 low-bit changes in selected scores and affected SB2 output rows, W2, W3 and the G2 bound before the A4 gates. [Intended changes](../../INTENDED_CHANGES.json) |

The operand census covers every definition and call of `refine_pairs`, `compact_row_keys`, `count_refinements` and `scale_stats_count`. The refine helper has one product caller and one caller in the test-only extension. The three other symbols each have one launch in `gemm_apa.cu`. The dense branch review also covers the dense compactor, exact GEMM and blend. [File and line census](OPERAND_CENSUS_A4.txt)

## Gates and evidence

| Gate | Evidence |
|---|---|
| G1 | P passed 12 of 12. M01 failed the four registered cases and passed eight. M04 failed the six registered cases and passed six. [P](G1_P_CPU.json) · [M01](G1_M01_CPU.json) · [M04](G1_M04_CPU.json) |
| G4 CPU | P and pinned Build B each produced 3,032 passes, 2,253 failures, 567 skips and 15 errors. Pytest returned 1 on P and the comparison passed with no per-ID deltas or source drift. Three collection failures matched by test file. `test_selector_accuracy.py` raised `ValueError: invalid literal for int() with base 10: '/tmp/eng7_scratch/a4/harness/BUILD_P.json'`. `test_bp_kernel_3.py` and `test_bp_kernel_4.py` raised `FileNotFoundError: [Errno 2] No such file or directory: '/mnt/ForgeRealm/GRAPA-Native-LLM/scripts/bp_census_1.py'` in the CPU namespace. These three files have no per-ID parity coverage. [P receipt](G4_P_CPU.json) · [Comparison](G4_P_CPU_COMPARE.json) |
| H1 | Passed 198 checks. The host entry prepared the W1 engine operands, verified the expected count and slot changes, exercised the A3 mixed and suite preparation, checked lease executables and mapped input results to their producers. In a private device namespace it imported the pinned P package and both CUDA witness libraries. The host entry ran the W2/W3 operand generator and arithmetic reference, and checked the sparse G2 comparator against positive and negative controls. [H1 receipt](HARNESS_HOST_CHECK_A4.json) |
| W1 engine | D=64 and 96 use target head 1, row 639. D=128 uses head 1, row 633. At each D a later query changes counts in the same head, another query shifts the target's slots from a different head, and the head-0 last-row perturbation crosses the old launch split. Host replay gives target start slots 262040 → 261633 at D=64/96 and 259812 → 259405 at D=128. The GPU line independently checks actual debug counts and call telemetry, then compares the target output words at the real SB2 entry. [Engine witness](witnesses.py#L120) · [Host fixture receipt](HARNESS_HOST_CHECK_A4.json) |
| W1 kernel | At each D, the staged line runs counts 1, 7, 257, 65536, 131072 and 262144. It also rotates slots by 12345 and checks a same-count repeat. It compiles the product helper into a test-only library with independent Q/K rows per pair. [Probe](refine_probe.cu) · [Witness](witnesses.py#L224) · [Build receipt](BUILD_WITNESSES.json) |
| W2, W3 | At D=64/96/128 the same reviewed generator, seed 20261201, produces 262,144 pairs with truncation to BF16 words and scale `float32(0.08838834764831845)`. W2 compares every FP32 word with the fixed-order C++ host reference. W3 runs the review's BF16 cuBLAS strided batched call form in the same line, computes both errors against scaled FP64 dots of those BF16 inputs, and requires engine max absolute error ≤ 2× the cuBLAS maximum at each D. It reports both means and both maxima. [Host reference](refine_host.cpp#L11) · [Host receipt](W2_HOST_REFERENCE.json) · [Device comparator](witnesses.py#L224) |
| G2 | On the original finite sparse fixtures at lengths 37 and 74, both arms prove a single sparse chunk with a nonzero selected count at or below its nominal cap. Rows come from the native debug selection mask. Each element must satisfy `abs(P-B) <= max(1 BF16 ULP at B, 2^-16 * max(1, abs(B)))`. Every different word, including a zero sign, requires a selected pair in that row. Dense SB2 at lengths 523 and 531 uses full-word equality. Other routes retain their prior bitwise oracle. [Comparator](paired.py#L105) · [Registration](../../INTENDED_CHANGES.json) |
| GW, G5 | The P control runs first. All six SB2 GW lines retain their registered verdicts, including queue and queue-key `NO_CONTENT_DIFFERENCE`. M05 keeps A02 PV and restores A05's old chunk-wide allocation and sparse refine. Both queue GW lines must return `BLOCKER`. M05R permutes lanes on odd compacted slots and changes only the refine header relative to P. Its W1 comparator must return `PLACEMENT_DEPENDENT` at all three D. The host permutation replay changed 67,442, 94,849 and 112,936 words, respectively. This last evidence is CPU arithmetic. [Mutant registration](MUTANTS_A4.json) · [M05R amendment](M05R_AMENDMENT.json) · [Manifest](GPU_LINES_A4.json) |

The standalone W2 host rerun matched all input, FP32 reference, and FP64 reference hashes from H1. Host absolute errors against FP64 were:

| D | Max | Mean |
|---:|---:|---:|
| 64 | 2.9590899082e-6 | 2.0026724172e-7 |
| 96 | 3.4310112831e-6 | 2.7671491621e-7 |
| 128 | 4.4652870486e-6 | 3.4625263794e-7 |

These figures measure the host reference. W2 device equality and the W3 cuBLAS comparison need the leased runs. [Standalone host receipt](W2_HOST_REFERENCE.json)

## L118, costs and lead rerun

The 54 staged lines include 43 lines re-staged from the A3 manifest and 11 additions. Every line's prior ID, gate, arms, registered verdict, dry exit, prerequisite list and result path is in the TSV. The device manifest supplies the exact launcher and command. The previous receipts cover the other 170 A3-manifest lines. [L118 line list](L118_RESTAGED.tsv) · [Commands and dry output](GPU_LINES_A4.json)

- **GW.** Seven P lines including the positive control, 24 earlier mutant GW lines including their controls, and six M04 mixed lines. Results land in `a4/device/<arm>/gpu/<operand>/` and line receipts in `a4/device/lines/<ID>/`. M04's mixed steps read the accepted Build B mixed results from round 3 and their own new positive control.
- **G2 and G4 GPU.** Sparse and dense B/P comparisons write under `a4/device/lines/<ID>/`. The two A3-style suite lines resume under `/tmp/eng7_scratch/a4/G4_device_<arm>/`, report under `a4/device/<arm>/G4.json` and compare P with the completed B result.
- **W1–W3 and M05R.** Five lines write under `a4/device/lines/<ID>/`. The kernel, host reference and review cuBLAS call are compiled outside the package. Each line checks its lease before engine or CUDA import.
- **Cost.** Eight lines use B/P/P/B order, one warmup and three measured calls per visit. Six use PX1's SB2 base shapes (63 for GEMM, cached and non-finite, 3 for queue and queue-key, 515 for dense). Two use D=128, H=2 and square causal shapes at zthr 2 (`L=S=2390`, 5,714,490 valid pairs in one sparse chunk) and zthr 3 (`L=S=9815`, nine sparse query chunks under the existing budget). Timings include upload and output copy and are due from the lead. [Cost geometry](COST_GEOMETRY.json) · [Timing harness](paired.py)

The product patch is relative to A4 registration `ba73f656b`. Its SHA-256 is `9e3f9f8e3bfa1e07ad8f76474ffffec7e297d7499b588ec0ac5da56f48551984`. The P native module SHA-256 is `9a19affa32a73f712371e62c6eb0353fc23d3af87b70e3c7cb352dcb16938d26`. Build B is the preserved ENG6 archive at `be1ef7b55195941ef6d585de1d1f1248fb5ddc4c`. P and all six mutants were rebuilt from archives. The product and witness source maps, patch hashes, and binaries were verified. Only the PX1 registry's package path and module SHA-256 pin differ from the sealed witness inputs. [Patch](P.patch) · [All patch hashes](PATCH_SHA256.json) · [P build](BUILD_P.json) · [All builds in the manifest](GPU_LINES_A4.json) · [Witness bindings](WITNESS_BINDINGS.json)

For L160 from the worktree root, export `CUDA_VISIBLE_DEVICES=` and `TMPDIR=/tmp/eng7_scratch`. The archive build verifies the 49 P source hashes and the G1 test hash before compiling. Run G1 and G4 against the resulting archive arm:

```sh
timeout 3600 nice -n 19 python3 -B -P artifacts/eng7/r4/a4/build_a4.py L160 <lead-commit>
timeout 1800 nice -n 19 python3 -B -P artifacts/eng7/r4/a4/a4.py cpu L160_<12-char-commit> G1
timeout 1800 nice -n 19 python3 -B -P artifacts/eng7/r4/a4/a4.py cpu L160_<12-char-commit> G4
```

From that archive's root, run:

```sh
timeout 1800 nice -n 19 python3 -B -P artifacts/eng7/r4/a4/a4.py host reference /tmp/eng7_scratch/W2_L160.json
```

Compare each D's `q_sha256`, `k_sha256`, `reference_sha256` and `fp64_sha256` with the [host receipt](W2_HOST_REFERENCE.json).

## Deviations and residuals

The preflight separate refine CTA was fused into the required compaction CTA before builds. The retained initial patch, early H1 failure, and original M05R binary provenance are under `preflight/` or in the A4 scratch inventory. Three script repairs fixed the `-P` import path, H1's duplicated `site` receipt field, and M05R's symmetric D=64 permutation. A separate M01 scratch packaging correction added the immutable `eng6_suite.py` bytes to both G1 mutant exports after `ModuleNotFoundError: No module named 'eng6_suite'`. The initial read-only reconnaissance used the tool bound in place of shell timeouts. All builds, CPU gates and dry runs used a shell timeout and hid CUDA. The initial cross-filesystem move reported `Invalid cross-device link`; the original files were preserved by same-filesystem move. [Ledger](../LEDGER_A4.md) · [File dispositions](FILES_A4.tsv) · [Scratch inventory](SCRATCH_PATHS_A4.tsv.gz) · [Git status](GIT_STATUS_A4.txt)

**Not claimed fixed:** F04 and F05 remain registered successors. F09 was optional. A4 device acceptance, GPU timings, L160 and confirm review remain lead gates.

## Prior art

- **He and Thinking Machines Lab (2025), “Defeating Nondeterminism in LLM Inference.”** The article supplies the batch-invariance objective. A4 applies it through warp-owned dots with fixed lane arithmetic inside SB2's existing compaction CTA. **Unverified — lead to check** “Thinking Machines Defeating Nondeterminism in LLM Inference batch invariance”.
- **NVIDIA cuBLAS 12.6 (2024), “Results reproducibility,” and CUDA C Programming Guide 12.6 (2024).** cuBLAS supplies reproducibility context and the registered W3 comparison call. CUDA supplies shared synchronization and shuffle intrinsics. A4 fixes the precise operations and score mapping. **Unverified — lead to check** “cuBLAS results reproducibility batch count” and “CUDA warp shuffle down shared memory synchronization”.
- **Blelloch (1990), prefix sums; IEEE 754 (2008), fusedMultiplyAdd; DeMillo, Lipton and Sayward (1978), mutation testing.** Existing SB2 prefix sums supply the row slices. A4's host reference reconstructs its FP32 lane order, and the slot-permutation mutant checks W1's ability to detect a placement-dependent sum. **Unverified — lead to check** “Blelloch prefix sums 1990”, “IEEE 754 fusedMultiplyAdd rounding” and “DeMillo Lipton Sayward 1978 mutation testing”.

## CHANGELOG

2026-12-01, ENG7-PX A4, commit pending lead review. Sparse SB2 refines every selected BF16 Q/K pair in the row-compaction CTA. Lane `l` starts at positive FP32 zero and applies round-to-nearest FP32 FMA for components `l, l+32, l+64, … < D`. The warp adds partials in shuffle-down order 16, 8, 4, 2, 1 with round-to-nearest FP32 addition. Lane 0 multiplies once by the FP32 attention scale with round-to-nearest and writes the selected score. Refinement iterates only over the row's selected slice. Stats report calls above nominal capacity with zero dropped pairs. The stats reduction synchronizes before reusing shared storage.
