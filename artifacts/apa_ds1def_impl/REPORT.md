# APA-DS1DEF-I1 implementation report

**RED at G7.** Two production tests passed on Build B and failed on Build P because the EB3 refactor moved the source locations those tests inspect. The registered stop applies. The engine patch, export builds, host refusal receipts, SASS census and GPU command manifest are retained. GPU evidence, root default collection, L160 lead replay and blind review remain unscored. [Exact failures](G7_STOP.json) · [Per-ID comparator](g7-suites-comparison.json)

## Session API

```python
ApaDecodeSession(capacity, *, batch, heads, kv_heads, device="cuda",
                 v_capacity=None, packed_capacity=None)
session.seed_prefill(k, v)
session.append(k_new, v_new)
out = session.decode(q)
```

K and V are compact BF16 TensorCUDA inputs in `[B, KVH, N, 128]`. Q and output are `[B, H, 1, 128]`. The constructor owns the fixed K, V and TQ4 storage. The optional V and packed capacities default to the K capacity. The read-only `capacity` is the smallest backing capacity and `visible_rows` is the committed prefix length. The creating producer thread uses the session device's legacy default stream. AB-1 prefill runs on the caller's route. [Constructor](../../tensor_cuda/tensor_cuda/apa_decode_session.py#L42) · [Handoff and decode](../../tensor_cuda/tensor_cuda/apa_decode_session.py#L149)

## Rulings

| Ruling | Implementation and evidence |
| --- | --- |
| R1 | The package exports one session class. It owns K/V, codes/norms, the committed length and bindings. Caller census had zero session or pitched-entry matches in the three consumer roots. [Export](../../tensor_cuda/tensor_cuda/__init__.py#L1931) · [Ownership](../../tensor_cuda/tensor_cuda/apa_decode_session.py#L65) · [Census](CALLERS.txt) |
| R2 | A typed private native call fixes BF16 CUDA D128/VD128, L=1, divisible G in 2–8, variant 0, row carry, delta 8.1 and D128 scaling. Existing bindings retain their original signature and flag-off behavior in the CPU probes. The session does not set an environment variable. [Bindings](../../tensor_cuda/src/bindings.cpp#L3143) · [EB3 profile](../../tensor_cuda/src/apa_spo/eb3.cuh#L1170) · [G1 CPU](G1_CPU_COMPARE.json) |
| R3 | Seed uses the checked pitched producer to copy K and V once and prepare TQ4 directly from the seeded backing. The staged non-finite witness compares full-width outputs, mask, bulk, prefix, K/V and codes/norms against compact EB3. [Producer](../../tensor_cuda/src/apa_spo/packed_launcher.cuh#L273) · [Fixture](../../scripts/apa_ds1def_harness/session_gpu.py#L51) |
| R4 | Constructor argument checks precede native calls. Operations check producer, lifecycle, operands, capacity where applicable, bindings and alignment or aliasing before dispatch. The native current-device check occurs after host descriptor validation. Detecting a wrong current device itself requires `cudaGetDevice`. The CPU probes observed zero intercepted CUDA calls for the registered host refusals. The legacy EB3 source shape changed and failed G7. [Order](STAGED_MANIFEST.json) · [Host checks](../../tensor_cuda/tensor_cuda/apa_decode_session.py#L99) · [Device query](../../tensor_cuda/src/apa_spo/packed_launcher.cuh#L61) |
| R5 | Append accepts a full-capacity fill and publishes the new length and bindings after the checked native call returns. Session scratch uses the stream-ordered allocator. EB3 uses the existing ticket map and lock per device. A staged lifecycle witness injects a failure on the V copy, observes unchanged visible state, then retries and checks the one-past-capacity refusal. Two-device witness unscored on this machine under A5.4. [Publish](../../tensor_cuda/tensor_cuda/apa_decode_session.py#L90) · [Ticket map](../../tensor_cuda/src/apa_spo/eb3.cuh#L828) · [Lifecycle](../../scripts/apa_ds1def_harness/session_gpu.py#L151) |
| R6 | The session supplies the committed length and the true K/V pitches to EB3. It has no API for a mask, window, sink, reorder or committed-row edit. [Decode](../../tensor_cuda/tensor_cuda/apa_decode_session.py#L157) · [Pitches](../../tensor_cuda/src/apa_spo/eb3.cuh#L1170) |
| R7 | The r15 AB-1 harness was copied in 23 files and hash-checked before edits. The added SESSION arm seeds after AB-1 prefill and uses session append/decode on engaged layers. Layer 0 uses the retained strided FLASH cache. G4 records per-layer storage, launch pointers, observed copies, successful new-row writes and prefill seed bytes. [Copy map](HARNESS_COPY_MAP.json) · [Final map](HARNESS_FINAL_MAP.json) · [Session layer](../../scripts/apa_ds1def_harness/apa_ab1_arms.py#L396) · [Copy census](../../scripts/apa_ds1def_harness/session_gpu.py#L234) |
| R8 | MD1 swaps the EB3 K/V launch pitches, MD4 substitutes K capacity for the code stride, MD5 applies the DS1 prepare address mutation in its export, and MD7 materializes compact K/V before decode. Each mutant has its own build receipt. EB4 remains a legacy control. [Mutation builder](../../scripts/apa_ds1def_build.py#L33) · [Mutation judge](../../scripts/apa_ds1def_step.py#L225) |
| R9 | SASS census selected G6 timing on 10 cells. Legacy EB3 source conformance independently failed G7. See the separate results below. [SASS](R9_FINAL.json) · [Host hunks](R9_CENSUS.json) |
| R10 | Staged Qwen3-1.7B and Qwen3-4B quality lines use the ten 256-token AB-1 decode windows per model. They record exact compact/session logits, pooled KL(FLASH‖session) divided by KL(F32‖FLASH), with a maximum of 1.5, and top-1 and dPPL. [Logits](../../scripts/apa_ds1def_harness/session_gpu.py#L210) · [Metrics](../../scripts/apa_ds1def_step.py#L62) · [Scorer](../../scripts/apa_ds1def_cpu.py#L225) |
| R11 | Staged speed uses 12 blocks per cell, the six FLASH/SESSION/compact EB3 orders twice, 64 timed tokens after eight warmups, 50,000 paired resamples and seed 20261130. Upper95 SESSION/FLASH must be below 2.0 per cell. The 1.10x point estimate, prefill, attention, peak memory and quiet status are report fields. Qwen3-4B/32768 is a known nonfit. [Scorer](../../scripts/apa_ds1def_score.py#L9) · [Block runner](../../scripts/apa_ds1def_harness/session_gpu.py#L234) |

## G0 export, staging and catalogue evidence

The sealed draft and design matched the registered hashes. The B pin was `6010c96ec745b22b053490e8310542dfd9a6c174` and the P export pin was `6b5726c3ebd5f91f5b9c4304e0af5d3b750317e8`. The baseline census found 12 guards and the AB-1 report reproduced the specified SP and FLASH-floor rows. Both Qwen tokenizers reproduced the pinned Wikitext-2 token file, SHA256 `4cb80dd90a8c4c00537924059001b86f72f7e97b407c2dff3fab076683927b7f`. [Ledger](LEDGER.md) · [Fixtures](FIXTURES.json)

Product patch SHA256 is `a976a95f99b562ae70eecbb986b340c3704cafa0b63d6f98bcb66cb31ce2f76e`. Frozen manifest SHA256 is `16dd9437e045393f42cb33404afa4bc55b0860f18002367e67be9ee6a72a13a0`. The baseline export map contains 45,805 files. P and the mutant exports each contain 45,818. These are archive-member counts, including tests and documentation. The product delta is exactly the six authorized files. [Patch](PRODUCT.patch) · [Manifest](STAGED_MANIFEST.json) · [Per-build source and module maps](G0_SOURCES.json)

| Build | Module SHA256 |
| --- | --- |
| B | `544c1e569621845444a8a4d5205cefd97135b5b36f5c6abd8f41b96b392f0082` |
| P | `57c53c86b7acfbff5b32ba0383cf60d985953386e0b6308906759437c8e673f9` |
| MD1 | `f65a630f520b454d33a6a1c187718b13cdeef7912949593c4141dca180c2a2c4` |
| MD4 | `d10e9af0e2d02a9372bdfccfac782d0f196c4f17ee59ea1a4bdfa3fcd3e8a288` |
| MD5 | `eb70c305c4ef26e0021ce3d0e6384d178a16b193c345cc35cc9ba8908b752e3a` |
| MD7 | `c3df01e6f6496a795f1879df6220ca0b8e8409cf47ed984231eddba1845b576f` |
| B_hooks | `0aeb66bde418b09880c6e2cbd649ad39ab73c0a9f850474b881efd9a98a313d5` |
| P_hooks | `31620dd8dc99b7ffd2c033694ce3a90d4fcf7366c781b07e4b3eb10970fa0219` |
| B_nopacked | `2e4496c35a642b1e5350a0e1f7d4d0622ac3c8e39d1157cde4399ed4ecc5b578` |

All six registered builds and three auxiliary builds exited 0 using CUDA 12.6, sm89 and at most four build jobs. Every one of the 985 exact argv dry runs returned 78 and left its live output absent. The scorer returned 1.500 for the synthetic SESSION/FLASH cell and reproduced all five r15 score rows from actual r15 block records. These are CPU build, wrapper and scorer results. [Build tool versions](INSTRUMENTS.log) · [Dry-run stdout and exits](G0_DRY_RUN.log) · [Scorer](G0_SCORER_SYNTH.json)

**Catalogue deviation.** The frozen manifest reused the DS1 seat's 6,232-ID CPU list. The two current exports collected the same 6,348 IDs, with 166 current IDs absent from the frozen list and 50 historical IDs absent from the current run. The per-ID comparison used the complete actual lists. G0's current-CPU-catalogue registration criterion remains unmet. [Catalogue evidence](G7_CPU_CATALOGUE.json)

## CPU gate commands and outcomes

All commands below used `CUDA_VISIBLE_DEVICES=`, `TMPDIR=/tmp/ds1def_impl_scratch`, `PYTHONPATH=./scripts`, one OpenBLAS and OMP thread, and `nice -n 19`. The pytest children used an 8,000,000,000-byte address-space limit. Their working directory was the corresponding build export. Logs retain the exact pytest child argv and raw phases.

| Gate | Driver after those environment settings | Exit and result |
| --- | --- | --- |
| G0 dry | `timeout 1790s nice -n 19 python3 -B -P scripts/apa_ds1def_cpu.py dry` | 0. All 985 wrapper exits were 78. |
| G0 scorer | `timeout 1790s nice -n 19 python3 -B -P scripts/apa_ds1def_cpu.py scorer` | 0. Synthetic ratio and r15 replay matched. |
| R9 | `timeout 1790s nice -n 19 python3 -B -P scripts/apa_ds1def_cpu.py census` | 0. Both `cuobjdump -sass` commands exited 0. G6 selects timing. |
| G1/G3 CPU | `timeout 1790s nice -n 19 python3 -B -P scripts/apa_ds1def_cpu.py host` | 0 on the repaired instrument. G1 B and P each passed 48 tests, compared with zero differences. G3 P passed 15 tests. |
| G7 CPU | `timeout 1790s nice -n 19 python3 -B -P scripts/apa_ds1def_cpu.py suite` | 1. Both pytest arms exited 1. The IDs and all 18,745 phase positions matched. Two previously passing B calls failed on P. Root collection was not reached. |

G1 ran `test_apa_ds1def_host.py -k test_existing_flag_off` against both exports with `TC_APA_SP` unset and 0. G3 ran `-k 'not test_existing_flag_off'` against P. The CPU-only metadata descriptor reached native legacy guards without allocating CUDA storage. The CUDA interposer counted zero calls in each judged refusal. [G1 B](g1-refusals-r1-B.log) · [G1 P](g1-refusals-r1-P.log) · [G3 P](g3-refusals-P.log)

G7 executed `tensor_cuda/tests tc_signal/tests`. Raw pytest totals were 3,356 passed, 2,141 failed and 865 skipped for B and 3,354 passed, 2,143 failed and 865 skipped for P, including collection skips. The comparator reports four field differences across two call phases and no other deltas under its registered rendering normalization. [B](g7-suites-B.log) · [P](g7-suites-P.log) · [Comparator](g7-suites-comparison.json)

- `test_r4_refusals_precede_the_first_launch_in_source` passed on B. P raised `ValueError: substring not found` on `run.index("if(timeline && G!=2 && G!=4)")`. The first textual `apa_eb3_run(` now begins at the compact wrapper, after the shared validation and launch body. [Test](../../tensor_cuda/tests/test_apa_p1f2_cpu.py#L426) · [P wrapper](../../tensor_cuda/src/apa_spo/eb3.cuh#L1157)
- `test_r3p_every_packed_attention_entry_checks_named_extents_first[apa_eb3]` passed on B. P raised an assertion because the first line of the located function is `return apa_eb3_run_impl<false>(...)` instead of `apa_spo_require_attention_extents("apa_eb3",{{"q",&q},{"k",&k},{"v",&v}});`. [Test](../../tensor_cuda/tests/test_apa_p1f3_cpu.py#L158) · [P validation body](../../tensor_cuda/src/apa_spo/eb3.cuh#L920)

## R9 census and G6 path

The two raw dumps cover 839 sm89 functions per module. The supplementary M4 name reconciliation uses the existing dumps and the registered internal-linkage and build-ID categories. It rewrote 552 path-hash tokens and 28 translation-unit build-ID tokens per module. All 839 functions paired. 826 have identical SASS and 13 have changed SASS. The changed functions are four EB3 bulk kernels and nine EB3 select kernels. For example, a `bulk_copy` instruction changed from `STS [R9+0x480], R10` to `STS [R9+0x80], R10` at relative offset 0x0570. These operand encodings remain in the comparison. [First dump census](R9_CENSUS.json) · [Final per-function census](R9_FINAL.json)

G6 selects the r15 timing path. The staged timing manifest has one three-arm line for each of 36 blocks per compact EB3/EB4 cell, with A1/A2 judged first and upper95(P/B) at most 1.05 required in every cell. No G6 timing verdict is available. [Timing scorer](../../scripts/apa_ds1def_score.py#L173) · [Conditional commands](STAGED_LINES.tsv)

The host hunk census consists of the package export and new session module, the three private declarations and four bindings, EB3's shared-launcher specialization, fixed-profile native call and allocation branch, and the packed launcher's session device, allocation, prepare and append code. The original pybind dispatch for legacy entries is byte-identical. The source placement of the legacy EB3 launcher changed, as demonstrated by the G7 failures. [Exact hunks](PRODUCT.patch) · [Caller paths](CALLERS.txt)

## Staged lines

All literal argv, dry exits, worker exits and judge exits are in [STAGED_LINES.tsv](STAGED_LINES.tsv). Every script invocation checks the held GPU lease before engine or CUDA imports. The first intended real line is `ds1def-pitch-01` after lead disposition of the stop. Each line has its own output directory. The device witness under A5.4 has no line or expected exit. [Lease admission](../../scripts/apa_ds1def_step.py#L35)

| Line family | Lines | Dry exit | Live worker and judge |
| --- | ---: | ---: | --- |
| `identity-01…03` | 3 | 78 | Workers 0, judge 0 |
| `pitch-01…10`, `pitch-distinct`, `pitch-nonfinite`, model cells and model windows | 37 | 78 | Workers 0, judge 0 |
| `pitch-md1`, `pitch-md4`, `pitch-md5` | 3 | 78 | Control worker 0, mutant worker 1, judge 0 |
| `contract-01…04` | 4 | 78 | Workers 0, judge 0 |
| `copy-MODEL-S` | 5 | 78 | Workers 0, judge 0 |
| `copy-md7` | 1 | 78 | Mutant worker 1, judge 0 |
| `speed-MODEL-S-BB` | 60 | 78 | Workers 0, judge 0 |
| `cost-PATH-MODEL-S-BB` | 360 | 78 | Workers 0, judge 0 |
| `suite-ARM-SS` | 492 | 78 | Shard workers 0, B/P outcomes compared by CPU judge |
| `quality-MODEL-WW` | 20 | 78 | Workers 0, judge 0 |

**Non-finite report table plan.** The G2 non-finite line records the fixture, batch, head, session class, same-dtype dense SDPA class and difference flag for each row. Classes are finite, NaN and Inf, with NaN taking precedence for a row containing both. Inputs include visible NaN and Inf, a computed norm overflow and a raw +Inf norm. The fixture plants poison in the uncommitted suffix and compares the visible state to compact EB3. Compact EB3 bitwise identity is the gate. Dense class differences form the `divergences` list for lead ruling. [Fixture and table writer](../../scripts/apa_ds1def_harness/session_gpu.py#L127)

## Deviations and remaining evidence

- `forge-gpu-run --version` returned 64 with `unrecognized arguments: --version`. The real wrapper then ran all 985 dry commands and returned the registered exit 78. [Instrument versions](INSTRUMENTS.log) · [Dry run](G0_DRY_RUN.json)
- The first build driver raised `NameError: name 'include' is not defined`. The second failed to compile the trace interposer with `error: 'decltype' cannot resolve address of overloaded function`. Neither attempt reached an engine build. Separate amendments preserve both attempts and the repaired hashes. [Amendment 01](STAGED_AMENDMENT_01.json) · [Amendment 02](STAGED_AMENDMENT_02.json)
- The first G1 baseline probe omitted the SP2 threshold scale argument. It returned `TypeError: apa_sp2_baseline_thresholds(): incompatible function arguments.` before reaching the guard in two cases. The same refusal expectations passed on B and P after the tool-slip repair in fresh paths. [Initial probe](g1-refusals-B.log) · [Amendment 03](STAGED_AMENDMENT_03.json)
- The approved legacy-source tests exposed a P-only regression. The stop leaves the product patch as built. The extra G7 root collection and every live GPU gate are unscored. The staged identity lines carry DS1 compact/EB coverage and the production GPU suite catalogue. Separate full-width GPU comparisons for all retained dense, blend, GEMM and training routes remain incomplete. The G4 copy observer covers Tensor slicing, selected Torch copy operations and intercepted CUDA copies. The complete Torch concat, repeat and conversion census remains incomplete. [Stop receipt](G7_STOP.json) · [Copy observer](../../scripts/apa_ds1def_harness/session_gpu.py#L281)
- No consumer edits, GPU execution, git writes or explicit deletions occurred. The two-device witness and lead replay remain unscored. No speed, quality, mutation-kill or real zero-prefix-byte claim is made from these builds and dry runs.

## Prior art

- BLAS leading dimensions (Dongarra et al., 1988/1990), cuBLAS leading dimensions and NumPy ndarray strides (Harris et al., 2020) supply the separation of logical extent and physical pitch. DS1 and P1-S3 (Project-Tensor, 2026) supply the existing pitched CUDA launchers, exact-source revision binding and per-device tickets. The new work is the session's capacity owner and fixed-profile dispatch.
- FlashAttention cache decode (Dao, 2023), PagedAttention (Kwon et al., 2023) and Transformers StaticCache (introduction year unverified) supply bounded append-in-place precedents. PyTorch version counters (Paszke et al., 2019) supply the revision-check precedent. CUDA 11.2 stream-ordered allocation supplies the scratch allocation primitive. The new scope is a joint K/V/TQ4 prefix publish on the legacy stream.
- AB-1 (Project-Tensor, 2026), BLASST (Yuan et al., 2025) and TurboQuant (Zandieh et al., 2025) are inherited numerical sources. Efron and Tibshirani (1993) supply paired bootstrap resampling. DeMillo, Lipton and Sayward (1978) supply mutation testing. The new work exercises the session route using the registered DS1 cells and AB-1 quality windows.
- Unverified — lead to check. Search terms: flash_attn_with_kvcache cache_seqlens, Transformers StaticCache introduction, PagedAttention Kwon 2023, cuBLAS leading dimension, NumPy strides Harris 2020, CUDA 11.2 stream-ordered allocator, BLASST arXiv 2512.12087, TurboQuant arXiv 2504.19874.

## CHANGELOG entry

**2026-12-06 — APA-DS1DEF-I1 (commit pending lead).** Add the engine-owned BF16 D128 EB3 decode session with fixed K/V and TQ4 capacities, checked seed/append publication, and the flag-free AB-1 row-carry profile under R1–R6. Add AB-1 session, copy and mutation staging under R7–R11. G7 stopped at two existing EB3 source-contract test failures.

## Files and retained scratch

The product patch covers `tensor_cuda/tensor_cuda/apa_decode_session.py`, `tensor_cuda/tensor_cuda/__init__.py`, `tensor_cuda/include/tc/ops.h`, `tensor_cuda/src/bindings.cpp`, `tensor_cuda/src/apa_spo/eb3.cuh` and `tensor_cuda/src/apa_spo/packed_launcher.cuh`. The new test is `tensor_cuda/tests/test_apa_ds1def_host.py`. The build, registration, suite, score and step scripts use the `scripts/apa_ds1def_` prefix. The harness copy and three new witnesses are under `scripts/apa_ds1def_harness/`. All receipts and raw outputs are in this artifact directory. The nine isolated build trees and attempted instrument folders remain under `tensor_cuda/build-ds1def/`. CPU runner and wrapper scratch remain under `/tmp/ds1def_impl_scratch/`. [Every retained workspace file by path](FILES_WRITTEN.txt.gz) · [Raw Git porcelain after the stop](GIT_STATUS_PORCELAIN.txt.gz)
