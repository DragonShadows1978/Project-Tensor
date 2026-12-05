# ENG7-PX Amendment 2 — CPU seat PASS, device acceptance pending

All six A02 fixtures gave **NO_CONTENT_DIFFERENCE on P** and **BLOCKER on M02** in the host replay. Each B and M02 fixture changed 64 output words across the 32 inspected rows. P changed zero words. G1 passed 12/12. G4 CPU matched B on all 5,867 recorded IDs. All seven exports compiled, and all 213 staged device commands returned dry-run exit 78. The six native GPU verdicts and the cost of the finiteness check await a device lease. [A02 host replay](r3/A02_HOST.json) · [G1](r3/G1_P.json) · [G4 comparison](r3/G4_CPU_COMPARE.json) · [Dry runs](r3/GPU_LINES.json)

## A02 at the three callers

The fused causal-softmax SDPA product at `functional.py:208`, the other causal SDPA product at `functional.py:229`, and composed causal APA at `quant.py:331` use the same value-product helper at `functional.py:151`. The new native binding at `bindings.cpp:2102` uses the existing matmul operand plan and the exponent-bit scan shared with SB2. The scan at `matmul.cu:344` returns only exceptional key positions that at least one query can mask. A single bottom-right decode row has no such key. Invalid or empty operand plans fall through to the original matmul entry. [Amendment patch](r3/P.patch)

When the scan finds no such key, the helper passes the original tensors to the original `tc.matmul`. When it finds one, the query row where that key becomes visible starts a new group. Each group keeps its visible V prefix, substitutes zero for non-finite entries in its future suffix, and runs the same full-shape GEMM. The helper takes the group's output rows in their original order. Visible infinities and NaNs continue into the dot, including a zero weight multiplying a visible infinity. A causal product can issue one full GEMM per distinct visibility group. The finite path pays for a device scan and a synchronous flag readback. Gradient-enabled calls retain the tensor graph. The registered gates cover forward behavior. [Product source diff](r3/P.patch) · [Source and generic GEMM hashes](r3/SOURCE_CHECKS.json)

| Evidence | B | P | M02 |
|---|---:|---:|---:|
| PX1 dense non-finite suffix, float32 / float16 / bfloat16, host replay | 3 BLOCKER | 3 NO_CONTENT_DIFFERENCE | 3 BLOCKER |
| PX1 composed APA non-finite suffix, same dtypes, host replay | 3 BLOCKER | 3 NO_CONTENT_DIFFERENCE | 3 BLOCKER |
| Full 63-row base/rerun self differences on those fixtures | 0 words | 0 words | 0 words |
| Finite base, rerun and four extensions on the same six fixtures, B versus P | 356,352 words compared | 0 differences | — |

The host replay loads each export's Python callers, the sealed PX1 workload and its full-width comparator. It executes P's exported key-marking and visibility code in a one-lane host adapter. NumPy supplies the remaining arithmetic with fp32 GEMM and rounding to the route's storage dtype. Each arm detected the positive control first. The original six saved PX1 **device** array sets independently replayed as BLOCKER. Current native GPU execution, cuBLAS arithmetic and GPU timing remain unmeasured. [Host observations and array hashes](r3/A02_HOST.json) · [Cross-arm finite word checks](r3/SOURCE_CHECKS.json)

Additional rectangular host controls exercised both SDPA branches and composed APA in all three dtypes with batch 2, two heads, four queries, six keys and five value channels. In each call, 70 unaffected words matched the finite run exactly and ten visible words had the expected infinity or NaN. The standalone dot of [1, 0] with [3, +Inf] produced NaN. The same words gave 3 for the causal row masking the second key and NaN for the row that could see it. The same controls are staged for the device. [Host controls](r3/A02_HOST.json) · [Device control implementation](../../scripts/eng7_a02.py)

## Five findings

| Finding | Product location and change | Evidence on this seat |
|---|---|---|
| A01 | `tensor_cuda/tensor_cuda/nn.py:358` passes the encoder attention mask and causal flag by keyword. | Four call-boundary cases passed on P and failed on M01. |
| A02 | The three public call sites above and SB2's bounded product at `tensor_cuda/src/gemm_apa.cu:813` exclude masked exceptional V. | Six host P/M02 flips at the public callers. SB2's device witness and M02 reversal are staged. |
| A03 | `tensor_cuda/src/kernels.cu:9733` detects exceptional BK4 tiles. Line 9782 selects the row's visible tile entries before WMMA. | P and M03 compiled. Device witness, finite parity and cost are staged. |
| A04 | `tensor_cuda/src/kernels.cu:4421` and line 4566 exclude sentinel keys from both legacy normalizers. Lines 4445 and 4603 write exact zero weights. | Six all-sentinel P lines checked 404,736 host words. Six mixed P lines passed the original comparator. |
| A05 | `tensor_cuda/src/gemm_apa.cu:769` scans per-row refinement counts. Line 378 compacts selected keys into reserved row slices. | P and M05 compiled. Queue displacement, below-cap parity, statistics and cost are staged. |

The registered intended-change list predates the after-runs. A04's B and M04 host replays each produced six all-sentinel BLOCKERs. The mixed visible-logit reversion changed words in four float32/bfloat16 lines. Both mixed float16 comparisons remained equal, and both matching float16 all-sentinel lines killed the revert. [Intended changes](INTENDED_CHANGES.json) · [New-export A04 replay](r3/A04_HOST.json) · [Round-2 mechanism and negative controls](r2/A04_HOST.json)

## Exports, census and gates

B is a fresh archive of ENG6 `be1ef7b55195941ef6d585de1d1f1248fb5ddc4c`. P and the five single-finding mutants are fresh exports of amendment registration `cd9b1b66c755f6f3a5078350491e298129a5eb23` with their individual patches applied inside the exports. P's patch SHA-256 is `ef2f6f17c5c492991bf01df4c671f54442cb5a3926a1ed2d88a70ea28ab0fd10`. Its module SHA-256 is `b864931878452990d39c3aa1491a0d077e6b0267c1613b7c0085e0748a49268b`. Each receipt pins the module, patch and all 48 source/configuration files. Independent checks matched all 48 P entries to the worktree, confirmed byte identity of the ordinary GEMM body on every arm, and matched M02's entire source map to the earlier bypass export. [B build](r3/BUILD_B.json) · [P build](r3/BUILD_P.json) · [M02 build](r3/BUILD_M02.json) · [Every arm and patch hash](r3/SOURCE_CHECKS.json) · [Mutant registration](r3/MUTANTS.jsonl)

The caller census covers the worktree, production revision `7a21f68e` and grep of the three registered consumer roots. Within the TensorCUDA Python package, `nn.py:336` calls SDPA and `__init__.py:1555` exports composed APA by alias. All three new product calls to the shared helper appear in the census. Entries carry role and file:line. The search also retains declarations, imports, callback references, archived copies and other libraries' same-name functions. Voice had zero A02 symbol hits. Static references describe possible callers. PX1's traced consumer scope remains as registered. [A02 references by role and location](r3/A02_CALLERS.tsv) · [All findings and roots](r3/CALLERS.json) · [Gate, test ID and staged-line index](r3/GATE_COVERAGE.json)

| Gate | Result |
|---|---|
| G1 | P passed 12/12. M01 failed the four encoder cases. M04 failed the six sentinel cases and passed the other six. [P](r3/G1_P.json) · [M01](r3/G1_M01.json) · [M04](r3/G1_M04.json) |
| G4 CPU | Zero differences and zero source drift across 5,867 recorded IDs. Each arm had 3,032 passes, 2,253 failures, 567 skips and 15 errors. Both pytest runs exited 1. [Comparison](r3/G4_CPU_COMPARE.json) · [B per ID](r3/G4_B_CPU.json) · [P per ID](r3/G4_P_CPU.json) |
| GW and mutants | 98 original P lines including four controls, positive first. Seven B controls/baselines, 24 mutant controls/witnesses and 18 mixed A04 lines. All 147 dry exits were 78. |
| G2 | 27 finite comparisons and four signed-zero comparisons. For the three A02 callers, a difference in any word, including the sign of zero, fails. Dense SDPA, eager SDPA, fused causal-softmax and composed APA at both refinement settings run in all three dtypes. All 31 dry exits were 78. |
| G4 GPU | Two per-ID series staged, dry exits 78. The P series compares its completed results with B. |
| Cost and A02 controls | 27 route timing lines, three finiteness timing lines and three rectangular visibility/IEEE controls. All 33 dry exits were 78. |
| G6 | Five product paths in the amendment patch, all authorized. No GPU execution, git writes, tracked deletions or DELETE_ME moves. [Porcelain](r3/G6_STATUS.txt) · [Commit/scratch dispositions including ignored receipts](r3/FILES.tsv) |

Three modules failed collection on both CPU arms. `test_selector_accuracy.py` attempted to parse the suite driver's receipt path as an integer. `test_bp_kernel_3.py` and `test_bp_kernel_4.py` attempted to read a consumer script outside the isolated namespace. These modules have no per-test parity result. [Full collection errors](r3/G4_P_CPU.json)

The original PX1 witness SHA-256 is `ed92f9740710aa91d7cde2bae88ddfabb55e054125b992457d1f946939942863`. Its registry SHA-256 before binding is `252568ac991534a084ddf4c23e429fc59d22ec857754ddded91b89f967d09be9`. Each arm's registry changes only the package path and module hash pin. All 213 dry runs used the real dispatcher. Their individual commands, expected readings, exits and output are in the manifest. [Original copy map](COPY_DEPS.json) · [Seven binding diffs](r3/WITNESS_BINDINGS.json) · [Staged manifest](r3/GPU_LINES.json)

## Finiteness-check cost

The three staged IDs are `eng7-cost-finiteness-float32`, `eng7-cost-finiteness-float16` and `eng7-cost-finiteness-bfloat16`. They time P's synchronous native scan on resident finite V and compare completed P@V against B in B/P/P/B order. V is shaped [1, 2, S, 64]. The lengths are 63 and 1015 plus each PX1 extension of 1, 9, 12 and 64. Each arm visit uses one warmup and seven measured calls per shape. The result records raw nanoseconds, P scan median, both product medians and the absolute and percentage product delta. The original route timings retain upload and output-copy costs. **Measured GPU cost is pending.** [Timing implementation](../../scripts/eng7_a02.py) · [Commands and dry exits](r3/GPU_LINES.json)

## Deviations and remaining acceptance

One of three script repairs was used. The first supplemental B host replay stopped before scoring with `TypeError: install.<locals>.<lambda>() got multiple values for argument 'name'`. Correcting the dtype adapter's argument name allowed the original inputs and comparator to run. The prior adapter and partial fixtures remain in round-3 scratch. The initial read-only discovery commands used the exec tool's bound and omitted the shell timeout and explicit empty CUDA environment. They made no engine or device calls. Every build, CPU gate and dry run used a shell timeout and hid CUDA. [Append-only ledger](LEDGER.md)

Native device acceptance, measured costs, the lead's L160 archive rerun and blind review remain pending. The lead archive build entry is `scripts/eng7_build.py L160 <commit>`. It checks the archived product sources and G1 test against this P receipt before compiling. The worktree inventory distinguishes deliverables from pre-existing round-2 scratch, round-3 CMake files and the dispatch transcript. The compressed scratch inventory lists the round-3 export and gate files individually. [File dispositions](r3/FILES.tsv) · [Scratch paths](r3/SCRATCH_PATHS.tsv.gz)

## Prior art

- Project-Tensor's decoder layer (2026) supplies the A01 keyword call form. FlashAttention (Dao et al., 2022) supplies predicate masking, and FlashAttention-2 (Dao, 2023) supplies bottom-right visibility. A2 reuses ENG7 SB2's exceptional-key scan and full-shape GEMM grouping for the Python tensor callers.
- IEEE 754 (2008) supplies the exceptional-value and signed-zero rules. PX1-R1 (2026) supplies the seeded suffix fixtures and full-width comparator. SPD1 and ENG7 A04 (2026) supply the host tensor and one-lane kernel replay precedents. A2 adds the caller replay, direct scan timings and rectangular IEEE controls.
- Milakov and Gimelshein (2018) supply the A04 online normalizer. Blelloch (1990) supplies prefix-sum compaction for A05. ENG7 uses row-reserved slices in SB2's existing storage.
- DeMillo, Lipton and Sayward (1978) supply mutation testing. ENG6 (2026) supplies the build receipts and per-ID pytest outcome hooks. External bibliography unverified — lead to check “FlashAttention bottom right causal masking”, “IEEE 754 invalid operation zero infinity”, “online normalizer 2018”, “Blelloch prefix sums 1990” and “mutation testing 1978”.

## CHANGELOG

2026-12-01, ENG7-PX Amendment 2, commit pending lead review. Dense SDPA and composed APA now exclude causally masked non-finite values from P@V and retain the original GEMM for finite V. These callers share SB2's exceptional-key scan.
