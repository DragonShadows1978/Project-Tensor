# APA-DS1DEF-I1 round 2

**PASS for the CPU seat.** G0, the CPU parts of G1 and G3, R9 and G7 CPU parity passed their registered comparisons. The two source assertions that failed in round 1 pass in both exports. R9 paired 839 existing sm89 functions with identical SASS, selecting the G6 census. All 625 staged commands returned dry-run exit 78. Live GPU results, lead archive replay and blind review remain unscored.

## EB3 entry and session API

The first definition at [eb3.cuh:920](../../../tensor_cuda/src/apa_spo/eb3.cuh#L920) is the legacy validation and launch body. The named-extents check is its first code line. The timeline refusal is at [eb3.cuh:963](../../../tensor_cuda/src/apa_spo/eb3.cuh#L963) and the arena construction at [eb3.cuh:1007](../../../tensor_cuda/src/apa_spo/eb3.cuh#L1007), ahead of all launches. The compact and pitched wrappers retain their public signatures and forward the same arguments. The private native session entry at [eb3.cuh:1166](../../../tensor_cuda/src/apa_spo/eb3.cuh#L1166) alone passes the trailing runtime selector. It fixes the session profile, skips the legacy environment hooks, checks the current device and retains the session's stream-ordered scratch. The launch body has a single instantiation. [Round 2 patch](PRODUCT.patch) · [Cumulative patch from B](PRODUCT_FROM_B.patch) · [Native caller census](CALLERS.txt)

```python
session = ApaDecodeSession(capacity, batch=batch, heads=heads, kv_heads=kv_heads)
session.seed_prefill(k, v)
session.append(k_new, v_new)
out = session.decode(q)
```

The constructor takes keyword-only geometry, optional `device="cuda"`, `v_capacity=None` and `packed_capacity=None`. The session owns fixed K, V, codes and norms. It accepts compact BF16 K/V shaped `[B, KVH, N, 128]` and queries shaped `[B, H, 1, 128]`, with `2 <= H/KVH <= 8` and integral grouping. The visible prefix is append-only. Output shape equals query shape. The optional V and packed capacities default to K capacity and the smallest capacity limits the visible length. The creating producer uses the device's legacy default stream. [Session class](../../../tensor_cuda/tensor_cuda/apa_decode_session.py#L33) · [Package export](../../../tensor_cuda/tensor_cuda/__init__.py#L1931)

| Ruling | Implementation and evidence |
| --- | --- |
| R1 / R2 | One package export and typed private native session calls. Admission fixes BF16 D128/VD128, L=1, variant 0, row carry, delta 8.1 and D128 scaling. G1 observed unchanged legacy flag-off refusals in both exports. [Bindings](../../../tensor_cuda/src/bindings.cpp#L3143) · [G1](G1_CPU_COMPARE.json) |
| R3 / R6 | Seed takes compact post-RoPE K/V once and prepares TQ4 from the capacity backing. Decode passes the committed span and actual pitches. Caller runs prefill attention. [Seed and decode API](../../../tensor_cuda/tensor_cuda/apa_decode_session.py#L149) · [Packed producer](../../../tensor_cuda/src/apa_spo/packed_launcher.cuh#L273) |
| R4 / R5 / R2.6 | Ordered host checks precede dispatch. The native current-device refusal uses `cudaGetDevice`. The 15 registered G3 CPU refusals observe zero intercepted CUDA calls. Append publishes only after native enqueue checks return. The pending staged lifecycle line covers failure on V copy, retry, exact fill and one-row overflow. [Device check](../../../tensor_cuda/src/apa_spo/packed_launcher.cuh#L61) · [Commit](../../../tensor_cuda/tensor_cuda/apa_decode_session.py#L127) · [G3](G3_CPU_SUMMARY.json) · [Lifecycle](../../../scripts/apa_ds1def_harness/session_gpu.py#L151) |
| R7 / R8 | The AB-1 harness seeds the session at the prefill boundary and uses the session on engaged layers. Layer 0 uses the retained strided FLASH cache. MD1 swaps K and V pitches, MD4 uses K capacity for the code stride, MD5 changes the last visible prepare row address, and MD7 materializes compact K/V. Kill verdicts are pending live execution. [AB-1 session layer](../../../scripts/apa_ds1def_harness/apa_ab1_arms.py#L396) · [Mutant build maps](G0_SOURCES.json) |
| R9 / R2.2 | 839 equal SASS functions, zero changed, added or missing. The census replaces 360 G6 timing commands. The host census retains the separate EB3 launcher and packed launcher hunks. [R9](R9_FINAL.json) |
| R10 / R11 | Staged quality uses ten 256-token AB-1 windows per model and the registered 1.5x pooled KL-floor bar plus bitwise compact/session logits. Top-1 and dPPL are report fields. Staged speed uses the five registered cells, 12 blocks in six role orders twice, 64 timed tokens, eight warmups and 50,000 paired draws with seed 20261130. The SESSION/FLASH upper95 bar is under 2.0 in each cell. The 1.10x point value is a report field and Qwen3-4B at 32768 remains a known nonfit. [Logits](../../../scripts/apa_ds1def_harness/session_gpu.py#L210) · [Scorer](../../../scripts/apa_ds1def_score.py#L9) |
| R2.1 / R2.7 | Both former failures and all 13 cases in the five source-reader files pass on B and P. The ordered CPU gate and stage results are below. [Source readers and line numbers](SOURCE_READERS.json) · [Exact outcomes](G7_SOURCE_READER_OUTCOMES.json) |
| R2.3 / R2.4 / R2.5 | G0 freezes the current CPU IDs. Device identity lines execute each changed route on both exports. The shared prefix observer covers the specified Torch, TensorCUDA and native-copy paths. [Catalogue](G0_CPU_CATALOGUE.json) · [Route and test list](G1_ROUTES.json) · [Observer coverage](G4_COPY_COVERAGE.json) |

## Commands, exits and comparisons

CPU drivers used empty `CUDA_VISIBLE_DEVICES`, `TMPDIR=/tmp/ds1def_impl_r2_scratch`, `PYTHONPATH=./scripts`, `python3 -B -P` and `nice -n 19`. Pytest children used an 8,000,000,000-byte address-space limit and the corresponding B/P export as cwd. The child logs retain literal commands and raw output.

| Gate | Driver | Exit and receipt |
| --- | --- | --- |
| Build plan and reuse | `timeout 30m nice -n 19 python3 -B -P scripts/apa_ds1def_register.py build-plan` | 0. Checked eight modules across B, B_hooks and B_nopacked against round 1's referenced build maps. Verified them again after G7. [Build plan](BUILD_PLAN.json) · [SHA256 re-check](G0_BASELINE_SHA256.json) |
| G0 builds | `timeout 60m nice -n 19 python3 -B -P scripts/apa_ds1def_build.py P` then the same driver with `P_hooks MD1 MD4 MD5 MD7` | 0 and 0. Six new CUDA 12.6 sm89 builds at up to four compile jobs. The export pin is `8d44ed600f1a36b0e0efd9cbccd7b20418b8077c`. The baseline pin is `6010c96ec745b22b053490e8310542dfd9a6c174`. [P log](BUILD_P_r2.log) · [Other builds](BUILD_P_hooks_MD1_MD4_MD5_MD7_r2.log) · [Source maps and module hashes](G0_SOURCES.json) |
| R9 | `timeout 30m nice -n 19 python3 -B -P scripts/apa_ds1def_cpu.py census`, then the same driver with `reconcile` | 0 and 0. Each pinned `cuobjdump -sass` call exited 0. Final comparison used the same dumps, with 552 path-hash and 28 TU-ID substitutions per arm. Every relative instruction offset, opcode and control word remained in the comparator. [First census](R9_CENSUS.json) · [Reconciliation](R9_AMENDMENT_01.json) · [Per-function verdict](R9_FINAL.json) |
| G0 catalogue | Same CPU driver with `catalogue` | 0. B/P raw exit 0 for TensorCUDA/tc_signal collection and 2 for default-root collection. Frozen ordered IDs per arm and lane are 6,348 and 6,782. [Catalogue](G0_CPU_CATALOGUE.json) |
| G0 seal | `timeout 30m nice -n 19 python3 -B -P scripts/apa_ds1def_register.py` | 0. 625 literal commands and expected exits. Wikitext-2 fixture regeneration matched both tokenizer outputs. [SHA256 seal](STAGED_MANIFEST.sha256) · [Fixtures](FIXTURES.json) |
| G0 dry / scorer | Same CPU driver with `dry` and then `scorer` | 0 and 0. 625 dry exits at 78, with no live output paths. Synthetic SESSION/FLASH ratio and upper95 were both 1.500. All five r15 rescored rows matched. [Dry stdout](G0_DRY_RUN.log) · [Per-line receipts](G0_DRY_RUN.json) · [Scorer](G0_SCORER_SYNTH.json) |
| G1 and G3 CPU | Same CPU driver with `host` | 0. G1 B and P raw exit 0, 48 passed each, zero differences. G3 P raw exit 0, 15 passed. [G1 B](g1-refusals-B.log) · [G1 P](g1-refusals-P.log) · [G3 P](g3-refusals-P.log) |
| G7 CPU | Same CPU driver with `suite` | 0. All 6,348 suite IDs and 18,745 phase records match. Raw pytest exit 1 per arm, with 3,356 passes, 2,141 failures and 865 skips including 14 collection skips. The 6,782 root IDs and 108 collection records match, with 92 errors and exit 2 per arm. [Suite comparison](g7-suites-comparison.json) · [Root comparison](g7-root-comparison.json) · [Suite B](g7-suites-B.log) · [Suite P](g7-suites-P.log) · [Root B](g7-root-B.log) · [Root P](g7-root-P.log) |

G7 is a parity verdict. The shared no-device failure includes `RuntimeError: cudaMalloc failed: no CUDA-capable device is detected`. The shared root errors include `ModuleNotFoundError: No module named 'apa_sp1_reference'` and `import file mismatch:` from old artifact trees. The G1/G3 child logs also show shared tc_signal exit-hook no-device diagnostics after the refusal observations. The production parity run retains round 1's standalone selector-benchmark exclusion. The carried session-specific host test runs separately in G1/G3. The G7 comparator retains the registered rendering normalization for paths, function addresses and `shutdown_wait_us` in one DLPack reason. Raw logs retain the original text.

## Staged device lines and coverage

[STAGED_LINES.tsv](STAGED_LINES.tsv) contains the full argv list and expected worker/judge exits. [G0_DRY_RUN.json](G0_DRY_RUN.json) supplies the actual dry-run exit and stdout for every row. The first intended live line remains `ds1def-pitch-01`. Each line has a distinct round 2 output directory and checks the held lease before engine or CUDA imports.

| Family | Lines | Expected live exits |
| --- | ---: | --- |
| G1 identity | 3 | Both workers 0, judge 0 |
| G2 geometry, distinct/non-finite, model cells and model windows | 37 | Workers 0, judge 0 |
| G2 MD1, MD4 and MD5 | 3 | Reference 0, mutant 1, judge 0 |
| G3 contracts | 4 | Workers 0, judge 0 |
| G4 compact control and session copy census | 5 | Workers 0, judge 0 |
| G4 MD7 | 1 | Mutant 1, judge 0 |
| G5 speed | 60 | Workers 0, judge 0, CPU score pending |
| G6 cost | 0 | R9 selects census |
| G7 GPU suite | 492 | Shard worker 0, CPU per-ID comparison pending |
| G8 quality | 20 | Workers 0, judge 0, CPU score pending |

**Device identity.** The three G1 lines cover compact EB3 and compact SPQ1 prepare/pack, pitched EB3 and pitched prepare/pack, and packed append with distinct K/V/code capacities, K/V writes and packed-state histories. The retained routes covered through R9 and the staged G7 per-ID lane are dense and sink attention, INT4 workspace/stateless and noncausal INT4, cached/uncached GEMM, exact and quantized blend, composed quantization, training/backward, experimental SP/ordered r2 and PF2, SPQ4/SPQ6, EB2b, EB4 and the retained diagnostics outside EB3. [Route list](G1_ROUTES.json) · [Test references](G1_ROUTE_TEST_REFERENCES.txt) · [Identity worker](../../../scripts/apa_ds1def_harness/legacy_identity.py#L11)

**Copy observer.** The common observer uses storage identities and offsets/strides to attribute old-prefix bytes to cache and KV head. Its Torch mode covers cat, stack, repeat, repeat_interleave, materializing expand, clone, contiguous, dtype/device conversion and indexed/sliced copies. It also records TensorCUDA slices and runtime CUDA copy spans, with separate accounting for layer 0, non-prefix rows and seed bytes. B's actual compact path must show positive prefix bytes on every engaged layer at every scored step. MD7 must show positive bytes and non-owned launch pointers. A CPU-only observer preflight matched all 16 expected counts. The live controls and zero-byte verdict remain pending. [Coverage list](G4_COPY_COVERAGE.json) · [CPU preflight](G4_OBSERVER_CPU_PREFLIGHT.json) · [Observer source](../../../scripts/apa_ds1def_harness/prefix_copies.py#L28)

**Non-finite report plan.** The staged R3 line compares full-width session and compact EB3 results for visible NaN/Inf, overflowed norms, raw +Inf norms and poisoned invisible suffixes. It records fixture, batch, head, session class, dense same-dtype SDPA class and difference flag. NaN takes precedence when a row contains both NaN and Inf. Dense class differences go in the lead's divergence table. [Fixture and result writer](../../../scripts/apa_ds1def_harness/session_gpu.py#L51)

## Deviations and remaining evidence

- `forge-gpu-run --version` exited 64 with `unrecognized arguments: --version`. The wrapper itself produced all registered dry exits. The first build-plan invocation also exited before opening a receipt because Python safe-path mode could not import `apa_ds1def_common`. The corrected invocation set `PYTHONPATH=./scripts`. [Versions](INSTRUMENTS.log) · [Ledger](LEDGER.md)
- The first R9 comparison left 14 unmatched compiler symbol spellings in each module. The before/after raw dumps are preserved and their hashes matched on reconciliation. The amended normalizer recognizes the additional TU-ID spelling in each of those two translation units. [Amendment](R9_AMENDMENT_01.json)
- Staged review found that a last-row prepare can yield a single FP32 norm. A hash amendment guards the inherited nonconstancy assertion by size and keeps the singleton in the full-width comparison. The manifest, command lines, worker/judge exits and dry receipts retain their original hashes. [Staged amendment](STAGED_AMENDMENT_01.json)
- All live GPU evidence is unscored, including mutation kills and positive controls, device identity, speed and quality. The two-device witness remains unavailable under A5.4. Lead archive replay and blind review remain pending. The audited diff has zero existing test or order changes, zero changed declarations of device functions, and no writes detected in reused build or round 1 receipt files. [Audit](FINAL_AUDIT.json)

## Prior art

Project-Tensor DS1 and P1-S3 (2026) supply the checked pitched operands and per-device tickets. AB-1 (2026) supplies the EB3 row-carry profile. NVIDIA CUDA 11.2 (2020) supplies the existing stream-ordered scratch allocator. Round 2's native change is the local runtime dispatch between existing legacy behavior and the private session profile. No prior art known to me for that particular adaptation.

DS1 M4 (2026) supplies per-function SASS comparison and non-code name normalization. DS1 A4 (2026) and IEEE 754 (1985) supply the full-width staged identity method. PyTorch (Paszke et al., 2019) supplies operator dispatch, and NumPy (Harris et al., 2020) supplies strided-array precedent. The added observer projects layer prefix and head identity through observed layout and selection operations. Unverified — lead to check search terms `PyTorch TorchDispatchMode aten _to_copy repeat_interleave lowering`. Efron and Tibshirani (1993) supply the inherited paired bootstrap.

## CHANGELOG entry for lead merge

2026-12-06 · APA-DS1DEF-I1 round 2 · Restore the legacy EB3 launcher shape and route the private decode session through a trailing runtime selector. Freeze the current CPU catalogue and stage changed-route identity and Torch-prefix copy coverage under rulings R2.1–R2.7. Registered commit `8d44ed600`. Round 2 patch SHA256 `ee505d0617051951f87979199ad7aff7e75d9814d367674b6bafa6561b749390`. Lead merge commit pending.

## Files written

The only round 2 product edit is `tensor_cuda/src/apa_spo/eb3.cuh`. Harness edits are `scripts/apa_ds1def_{build,common,compare,cpu,register,step}.py`, `scripts/apa_ds1def_harness/{port_runtime,session_gpu}.py`, and the new `legacy_identity.py` and `prefix_copies.py` in that harness. All receipts are under this directory, all new build outputs under `tensor_cuda/build-ds1def/r2/`, and seat scratch under `/tmp/ds1def_impl_r2_scratch/`. [Complete write inventory](FILES_WRITTEN.txt.gz) · [Scoped git porcelain](GIT_STATUS_PORCELAIN.txt.gz) · [Ledger](LEDGER.md)
