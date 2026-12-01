# ENG7-PX Amendment 1 — RED, A02 incomplete

A04 passed the amended **host** checks on both legacy routes in all three dtypes. All seven builds compiled and all 207 device commands returned dry-run exit 78. Six of the 98 original PX1 lines on Build P still call the original dense or composed P@V. ENG7 is **not ready for round acceptance**.

The three outstanding calls are in `tensor_cuda/tensor_cuda/functional.py` at lines 177 and 200 and `tensor_cuda/tensor_cuda/quant.py` at line 331. Both files are outside the order's writable set. The scope request for those call sites is outstanding. B, P and M02 have identical wrapper and generic GEMM function hashes. The CPU arithmetic control supplies identical weights [1, 0] and values [3, +Inf] to two applications. The ordinary dot gives NaN. Explicitly excluding the second key gives 3. A global change to zero times infinity would change ordinary GEMM. The six outstanding lines are `nonfinite_*` and `quant-nonfinite_*` for float32, float16 and bfloat16. **Not claimed fixed.** [Caller evidence](r2/A02_CALLS.json)

## Product patch

| Finding | Exported implementation | Evidence |
|---|---|---|
| A01 | The encoder names both `attn_mask` and `is_causal` in its attention call at `tensor_cuda/tensor_cuda/nn.py:358`. | Four CPU call-boundary cases pass. Reverting the call fails all four. |
| A02 | SB2 passes its causal row offset and window to `causal_pv` at `tensor_cuda/src/gemm_apa.cu:813`. The native implementation at `tensor_cuda/src/matmul.cu:285` groups rows by which exceptional value keys they can see, selects zero for excluded exceptional values and uses the original cuBLAS dot. The finite branch uses the original operands. | Compiled. SB2 device witness, finite parity, signed zeros and cost await the device. The other two public routes remain open. |
| A03 | BK4 checks tiles for exceptional values at `tensor_cuda/src/kernels.cu:9736`. The row-specific tile at line 9782 selects V before the existing WMMA multiply. | Compiled. BK4 device witness, finite parity and cost are staged. |
| A04 | Both prebiased kernels skip sentinel terms in the normalizer at `tensor_cuda/src/kernels.cu:4421` and line 4566, and write their weights as exact zero at lines 4445 and 4603. The original statistics predicates are at lines 4393 and 4525. | Host execution of both kernel bodies, frozen PX1 comparisons, zero checks and M04 reversion. |
| A05 | Sparse SB2 scans the per-row counts at `tensor_cuda/src/gemm_apa.cu:769`. Each row fills its reserved slice in key order at line 378. The original skinny BF16 GEMM refines these pairs in bounded batches. | Compiled. Queue displacement, below-cap parity, statistics and timing are staged. |

[Product and G1 patch](r2/P.patch) · [Patch hashes](r2/PATCH_SHA256.json) · [Intended changes, registered before any after-run](INTENDED_CHANGES.json) · [Static operand and caller census](r2/CALLERS.json)

The patch SHA-256 is `b4ef232a1245a3546ec691f4399465dec45cf4fd71fe7143f716af9268ca0197`. Build B is an archive of `be1ef7b55195941ef6d585de1d1f1248fb5ddc4c`. P and the five single-finding reversions use registration `423ec3b5f978e82e2e7ed3cdcb653c4792b1e5d6`. Each build receipt has the actual module hash, patch hash and all 48 product/configuration file hashes. The two A04 kernels also passed a token comparison against the old kernels with just the registered normalizer and numerator edits applied before preprocessing. [All seven verified builds](r2/SOURCE_CHECKS.json) · [Append-only mutant registry](r2/MUTANTS.jsonl)

## A04 acceptance

The new oracle is `scripts/eng7_a04.py:15`. Its device entry takes the eligibility decision from the registered arm and fixture ID. The saved files must contain the expected unsigned words for every row, head and channel in base, rerun, suffix and lengths +1, +9, +12 and +64. Either zero sign passes the numeric check. A sign difference between the full base and rerun fails the self-pair check.

| Host replay | Build B | Build P | M04 |
|---|---|---|---|
| All-sentinel, six lines | 6 BLOCKER | 6 ALL_SENTINEL_ZERO | 6 BLOCKER |
| Ordinary visible logits, float32 and bfloat16, both routes | 4 BLOCKER | 4 NO_CONTENT_DIFFERENCE | 4 BLOCKER |
| Ordinary visible logits, float16, both routes | 2 NO_CONTENT_DIFFERENCE | 2 NO_CONTENT_DIFFERENCE | 2 NO_CONTENT_DIFFERENCE |

P's six all-sentinel host lines checked **404,736 words in 42 arrays**. The checker rejected a last-word subnormal, infinity, NaN, unequal signed-zero self-pair, wrong arm and wrong line. A negative zero in a suffix passed. The six historical PX1 device array sets also replayed as BLOCKER in the original comparator.

The mixed witness at `scripts/eng7_a04.py:44` gives ordinary visible keys logits in [-2, 2] and future keys −10000. A dedicated value channel isolates small leaked weights. All six mixed P operands were nonconstant under the unchanged comparator. For each route and dtype, the staged B and M04 lines measure the same operand. In the host FP16 replay, the largest possible masked weight for these logits is bounded by exp(−88), about 6.05 × 10⁻³⁹, before storage. It rounds to zero in FP16. Neither mixed FP16 line killed the revert. Both matching all-sentinel FP16 lines killed it. The mixed cases remain in the manifest. Under L41, their reversion requirement applies where B exhibits a bit difference.

The host replay executes the exported C++ kernel bodies with a one-lane adapter, storage rounding and host float32 P@V. GPU reduction order, fast exponentiation, subnormal flushing and cuBLAS can affect the observed device result. No new device verdict is claimed. [Per-array words, hashes, controls and paired comparisons](r2/A04_HOST.json) · [Round-1 frozen comparator receipt](A04_COMPARATOR.json)

## Gates and dry runs

| Gate or line family | Result |
|---|---|
| G1, P | 12/12 passed. Four encoder cases and eight prebiased host cases. [Receipt](r2/G1_P.json) |
| G1, M01 and M04 | M01 failed 4/12, all encoder cases. M04 failed 6/12, all sentinel cases. Both no-sentinel M04 cases passed. [M01](r2/G1_M01.json) · [M04](r2/G1_M04.json) |
| G4 CPU | **Differential PASS** on 5,867 recorded IDs. Each export had 3,032 passes, 2,253 failures, 567 skips and 15 errors. Three modules also failed collection on both exports. Zero per-ID differences and zero source drift. [Comparison](r2/G4_CPU_COMPARE.json) · [B](r2/G4_B_CPU.json) · [P](r2/G4_P_CPU.json) |
| GW, original P lines | 98 dry exits of 78. P positive control first, all four controls retained, 92 original scorings and six A1.1 scorings. |
| B controls and all-sentinel baselines | 7 dry exits of 78. |
| Mutant controls and original witnesses | 24 dry exits of 78 across five compiled mutants. Only M01 and M04 have CPU kill receipts. |
| A1.2 mixed | 18 dry exits of 78 across B, P and M04. |
| G2 finite and signed zero | 31 dry exits of 78. The four signed-zero lines retain full output words and report sign changes. Sparse below-cap samples check the engine counters. |
| G4 GPU | 2 dry exits of 78. The B and P series resume on exit 75 and retain per-ID results between leases. |
| Cost | 27 dry exits of 78. The registered B/P/P/B workload includes input upload and output copy. Device timing deltas are pending. |
| G6 | Workspace inspection found only writable-set changes and build scratch. No GPU execution, git writes, tracked deletions or DELETE_ME moves. [Disposition of every workspace file](r2/FILES.tsv) · [Porcelain status](r2/G6_STATUS.txt) |

[Complete staged commands, exit codes, stdout, stderr and build pins](r2/GPU_LINES.json) · [Gate and test ID index](r2/GATE_COVERAGE.json) · [Original witness copy map](COPY_DEPS.json) · [Seven module binding diffs](r2/WITNESS_BINDINGS.json)

The real dry dispatcher ran once per line. Exit 78 occurs before device access. The P module SHA-256 is `645ec3f4b4edfc883aa6e90ea5f264c808205a545b7cce16b9058b657bd9a102`. The sealed PX1 witness remains `ed92f9740710aa91d7cde2bae88ddfabb55e054125b992457d1f946939942863`. Only the module's package path and hash pin change in each bound registry. The isolated export provides the registry's original root layout. The dense-public input table was staged from the archive's matching lead copy, checked against its registered SHA-256.

The G4 selection was production's test modules, including terrain. The fork-only ENG6 module and ENG7's G1 module are outside that selection. G4 ran on scratch exports with CUDA hidden, a private device tree and inaccessible external project mounts. The three uncollected modules were `test_selector_accuracy.py`, `test_bp_kernel_3.py` and `test_bp_kernel_4.py`. The former interpreted the suite driver's argument as an integer. The latter two tried to read an external consumer script. Those modules have no per-test parity result.

## Deviations and delivery state

One of three script repairs was used. The first G1 run passed the four encoder cases and hit eight setup errors with `undefined symbol: __expf`. The adapter now maps the device intrinsic to host `expf`. The original receipt and patches are retained in `r2/pre_host_adapter/`. The first G4 namespace omitted a usable private `/dev/null` and stopped before collection. The repeated B and P commands used the same private device setup. Read-only lookup and output-capture slips are recorded in the ledger. [Ledger](LEDGER.md)

The patch, scripts, tests and evidence are commit candidates for lead review. CMake trees, the dispatcher transcript and `/tmp/eng7_scratch` are scratch. The compressed inventory lists the scratch filenames individually. Existing round-1 material stays attributable to the earlier dispatch. [Workspace inventory](r2/FILES.tsv) · [Scratch paths](r2/SCRATCH_PATHS.tsv.gz)

A caller-level completion of A02 requires a writable-set decision for `functional.py` and `quant.py`. The native binding and autograd path must preserve the existing matmul operand contract. Lead device execution, L160 on the lead's commit and blind review remain pending. The build helper accepts `L160 <lead-commit>` to build a fresh archive after checking its product sources and G1 test against this P receipt.

## Prior art

- Project-Tensor's decoder layer (2026) supplies the keyword dispatch used by A01.
- FlashAttention, Dao et al. (2022), supplies predicate masking. Milakov and Gimelshein (2018) supply the online softmax normalizer. ENG7 applies selection to exceptional V operands and omits prebiased sentinel terms from the existing normalizer.
- Blelloch (1990), *Prefix Sums and Their Applications*, supplies prefix-sum stream compaction. ENG7 reserves row slices and reuses SB2's INT32 accumulator storage.
- IEEE 754 (2008) supplies the signed-zero encodings. PX1-R1 (2026) supplies the stored-word comparator and suffix perturbation. Amendment 1 supplies the full-array zero criterion and mixed witness requirement.
- DeMillo, Lipton and Sayward (1978) supply mutation testing. ENG6 (2026) supplies build receipts and pytest outcome hooks. ENG7 adds clean arm exports and finding-specific source reversions. External literature details unverified — lead to check “FlashAttention causal masking 2022”, “online normalizer 2018”, “Blelloch prefix sums 1990” and “mutation testing 1978”.

## CHANGELOG

2026-12-01, ENG7-PX A1, commit pending lead review. Pass the encoder causal flag and attention mask by keyword. Select masked exceptional values in SB2 and BK4 forward. Exclude prebiased sentinel keys from both legacy blend normalizers and their output weights. Reserve sparse refinement slots per row. Dense SDPA and composed APA causal P@V remain open.
