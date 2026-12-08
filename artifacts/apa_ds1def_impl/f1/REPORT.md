# APA-DS1DEF-F1 report

**RED. F1.6 needs a writable-scope amendment.** The candidate passed the executed CPU gates and all 673 GPU dry runs. Its session scratch allocator still has the original single async allocation attempt. The drain, trim and retry sequence F1.6 requires sharing is inline in the read-only [Storage constructor](../../../tensor_cuda/src/kernels.cu#L240). That constructor selects async versus raw allocation using a process-global flag. Preserving the session's asynchronous path and legacy behavior requires a narrow host-side extraction in that file. Authorization was requested. This seal verifies the candidate and is held from GPU qualification for F1.6.

## Fixes

| Order | Result and route |
|---|---|
| F1.1 | The session test compiles the production ENG3 counter and preloads it inside the test subprocesses. The ordinary production run invokes no external harness; all 95 session IDs passed on export P. The B-derived legacy rows use production TensorCUDA operands and the DLPack importer for cases that require CUDA metadata. [Test](../../../tensor_cuda/tests/test_apa_ds1def_host.py#L19) · [Plain P log](MUTANT_BASELINE.log) · [G7 CPU runner](../../../scripts/apa_ds1def_cpu.py#L118) |
| F1.2 | All 13 REV1 mutants and three additional single-line refusal mutants were killed by their named tests. The additions cover missing packed support, the new scale check, and the device ordinal limit. Both selector-skipped guards were checked on the native compact/pitched entries and both public wrappers in default builds. The hooks binding has the intentional compile-time exclusion for the early-counter refusal. [Mutation registration](MUTANT_REGISTRATION.json) · [Mutation verdicts](MUTANTS.json) · [Legacy environment tests](../../../tensor_cuda/tests/test_apa_ds1def_host.py#L227) |
| F1.3 | The positive control calls the actual runtime with CUDA hidden and asserts a count of at least one from the same ENG3 counter. The test's current-device fixture supplies metadata to the production DLPack importer. Its use for that purpose is separate from the positive runtime control. [Counter test](../../../tensor_cuda/tests/test_apa_ds1def_host.py#L379) · [G3](G3_CPU_SUMMARY.json) |
| F1.4 | Removed the duplicate generation check. Publication records the visible length, monotonic generation and tensor identity/revisions together. The GPU lifecycle fixture checks no publication after injected failure and one generation advance after a successful retry. [Publication](../../../tensor_cuda/tensor_cuda/apa_decode_session.py#L100) · [Lifecycle](../../../scripts/apa_ds1def_harness/session_gpu.py#L163) |
| F1.5 | The property is `visible_capacity` and returns the minimum of K, V and packed rows. The constructor keeps `capacity` for K. [Property](../../../tensor_cuda/tensor_cuda/apa_decode_session.py#L88) · [Reader census](CALLERS.txt) |
| F1.6 | **Unfinished.** The registered writable files expose no reusable drain/trim/retry helper. The allocator retry itself spans `kernels.cu:245–259`. Its async call and existing Storage path remain distinguishable in native source. [Current scratch allocation](../../../tensor_cuda/src/apa_spo/packed_launcher.cuh#L91) · [Storage retry](../../../tensor_cuda/src/kernels.cu#L245) |
| F1.7 | Session scratch, output, exact backing and tables use a session-owned Storage deleter. Pooled frees select the allocating device and invoke the existing Storage destructor before restoring the caller's device. Device failures use the existing diagnostics. The two-device witness remains unscored. [Deleter](../../../tensor_cuda/src/apa_spo/packed_launcher.cuh#L69) · [Session allocation bindings](../../../tensor_cuda/src/bindings.cpp#L3143) |
| F1.8 | The session eligibility checks use all visible code and norm bytes. The existing contiguous rotation prefetch uses the first head's visible span when the packed prefix has pitch. The existing bulk prefetch addresses visible V across heads. Legacy callers use the original physical code and norm sizes and R2.1's source order. [Budget](../../../tensor_cuda/src/apa_spo/eb3.cuh#L1037) · [R9](R9_FINAL.json) |
| F1.9 | The required keyword `scale` rounds to float32 and must match `0x3db504f3`. It is checked after device syntax and before the packed/current-device checks. The new refusal has the requested prefix. Both fixture paths and the AB-1 layer pass the scale explicitly. [Constructor](../../../tensor_cuda/tensor_cuda/apa_decode_session.py#L44) · [AB-1 layer](../../../scripts/apa_ds1def_harness/apa_ab1_arms.py#L405) |
| F1.10 | `gpu-suite` scores GPU receipts. The lease prelude only runs `forge-gpu-lease-check --require-held`. The builder SHA-checks the SPQ3 captures against each export's census. The A2 shard derivation matches the previous 246 shards exactly. [GPU scorer](../../../scripts/apa_ds1def_cpu.py#L280) · [Lease check](../../../scripts/apa_ds1def_step.py#L38) · [Fixture copies](FIXTURE_SEED.json) · [Suite derivation](GPU_SUITE_DERIVATION.json) |
| F1.11 | The four requested capacity cells fit the conservative VRAM projection. Each has 12 blocks in the matching G5 order. Across all three roles the capacity is registered per line and checked in the scorer. The existing five cells keep their stop-row capacity. [Sizing](VRAM_CHECK.json) · [Worker](../../../scripts/apa_ds1def_harness/session_gpu.py#L233) · [Scorer](../../../scripts/apa_ds1def_score.py#L23) |

## CPU gates and seal

Commands and driver exits are in [GATE_COMMANDS.tsv](GATE_COMMANDS.tsv).

| Gate | Candidate evidence |
|---|---|
| G0 | All six r3 builds exited 0. B, B_hooks and B_nopacked matched their round 1 module digests. The patch, source archive records, full source maps and module hashes are indexed in [G0_SOURCES.json](G0_SOURCES.json). The registration hash for `PRODUCT.patch` is `c580d0a4a848091576b3159aef60061c53b2bad569b18ea564c781a93717d334`. |
| G0 scorer | All nine synthetic cells reported 1.500. The r15 replay exactly matched the saved score. [Scorer receipt](G0_SCORER_SYNTH.json) |
| G0 dry and seal | The integrity check accepted 673 lines. Every dry run exited 78, with a minimum observed budget surplus of 40 seconds. The seal is `f86ff3db1e2053c5adde8fc71423d6316592a2b317398ed5117d9d6bcaa01aad`. The line comparison checked 625 retained rows and 48 added speed rows. The aggregate measured estimate was 22,779 seconds and the aggregate timeout was 323,908 seconds. The largest timeout was 1,026 seconds on the q17/32768 group. Thirteen retained rails increased (nine pitch, one mutant, three quality). [Seal](STAGED_MANIFEST.sha256) · [Exact commands](STAGED_LINES.tsv) · [Observed exits](STAGED_OBSERVED.tsv) · [Timing bases](ESTIMATES.json) |
| G1 CPU | B and P each passed 56 cases. Zero differences in exact per-ID refusal results. [G1 comparator](G1_CPU_COMPARE.json) |
| G3 CPU | All 39 cases passed, including scale, current-device query and counter control. A separate P replay reached 108 preparation boundaries or collections. For the metric worker it used the recorded T16 operand as input up to the Torch device transfer. [G3 summary](G3_CPU_SUMMARY.json) · [Operand preparation](CPU_OPERAND_PREP.json) |
| R9 | 839 sm89 functions had identical normalized SASS, with zero changed, added or removed functions. The registered cost route selects the census. [R9 receipt](R9_FINAL.json) |
| G7 CPU | 6,348 shared suite IDs matched, and the 95 P-only tests passed all three phases. Both arms had raw pytest exit 1, 2,141 failures and 851 per-test skips, plus 14 collection skips. B had 3,356 passing tests and P had 3,451. Root collections matched the shared 6,782 IDs and their 108 collection records, with raw exit 2 in both arms and 6,877 IDs collected on P. [Suite comparison](g7-suites-comparison.json) · [Root comparison](g7-root-comparison.json) |
| F1.2 | Plain P baseline exited 0 with 95 passes. All 16 mutation runs exited 1 at their registered killing test. The P source digest matched before and after. [Baseline](MUTANT_BASELINE.log) · [Mutants and diffs](MUTANTS.json) |

### F1.11 VRAM projection

The per-role maxima came from the 12 corresponding T16 observations. I added the per-row cache growth for the full model and a full additional layer for the SESSION handoff. The conservative planning ceiling was 12,000,000,000 bytes. These are estimates from the prior decode samples. The new capacity cells are staged for timing and memory measurement.

| Model / visible start | Shared requested and registered capacity | Largest projected role peak |
|---|---:|---:|
| q17 / 2048 | 32,768 | 9,133,601,024 B |
| q17 / 8192 | 32,768 | 9,374,707,968 B |
| q4 / 2048 | 16,384 | 11,496,900,864 B |
| q4 / 8192 | 16,384 | 11,839,195,392 B |

The T16 estimate pairs each recorded lease end with the filesystem start of the successful attempt log. New lines take the matching original block's estimate. The prior sealed timeout is the registered lower bound. [Sizing inputs and role values](VRAM_CHECK.json) · [Per-line estimates](ESTIMATES.json)

## Deviations and scope

- The first preflight used plain CPU tensors for four packed legacy entries that inspect CUDA metadata before the flag guard. Eight rows failed. The production DLPack importer supplied those descriptors on the fresh-path replay, which passed all 56 cases. The registered CPU results came from the rebuilt exports. [Preflight](PREFLIGHT_LEGACY.log) · [Replay](PREFLIGHT_LEGACY_REPLAY.log)
- A preliminary baseline probe misstated its total as 12 instead of 13 after matching each listed digest. The registered baseline procedure reads the maps and matched all module digests. [Baseline recheck](G0_BASELINE_SHA256.json)
- F1.6 is pending because `kernels.cu` is read-only under the order. The candidate seal does not establish F1 acceptance. GPU timing, numerical comparisons, the GPU suite, and lease-side host proof remain for the lead. No GPU was used in the seat. [Order writable scope](../../../orders/APA_DS1DEF_F1_FIXES.md) · [Candidate source census](G0_SOURCES.json)
- R2 A2's effective legacy identity script pin was carried over in amendment 04. The old and new patch, source maps, module digests, script pins, receipts, token pin and seal binding are enumerated in the audit. [Pin changes](PIN_DIFF.json) · [Pin readers](PIN_LOCATORS_BEFORE_AFTER.txt) · [Amendment 04](STAGED_AMENDMENT_04.json)

## Prior art

- ENG3 (Project-Tensor, 2026) and glibc loader interposition supply the CUDA-call counter. The tests apply it to this session and the legacy refusals. DLPack (dmlc, 2017) supplies the capsule ABI. The CPU tests use it with host-backed operands and a scoped device-query fixture.
- DeMillo, Lipton and Sayward (1978) supply mutation testing. Meszaros (2007) supplies the recording test double. REV1 supplied the 13 original mutations. This round adds refusal, lifecycle and dispatch witnesses.
- CUDA 11.2 (2020) supplies the stream-ordered allocator. PyTorch CUDAGuard (Paszke et al., 2019) supplies switch-and-restore. This round applies device selection at pooled Storage teardown for sessions. Unverified, lead to check `CUDA 11.2 stream-ordered allocator CUDAGuard device restore`.
- EB3 (Project-Tensor, 2026) supplies the cross-kernel prefetch budget, after Mowry, Lam and Gupta (1992). This round uses visible packed bytes for the session and limits the existing contiguous prefetch to an in-range prefix. Unverified, lead to check `Mowry Lam Gupta 1992 software prefetch`.
- DS1DEF DESIGN (2026) supplies the BF16/TQ4 layout. This round uses the observed T16 peaks plus the capacity growth and the handoff layer. Forge GPU Window GW3 (2026) supplies admission rails and Efron and Tibshirani (1993) supply the inherited paired bootstrap. The new cells preserve its block design.

## CHANGELOG entry

**2026-12-07 · APA-DS1DEF-F1 · candidate, commit pending lead review.** Run the decode session's production host suite with the ENG3 counter, pin legacy EB3's environment refusals, and register the review's single-line mutants. Bind session pooled frees to their allocating device, remove the redundant generation guard, expose `visible_capacity`, require the registered float32 scale, and size the EB3 budget over visible rows. Add capacity-matched speed cells, seed the relative contract fixtures, and re-seal the measured T16 rails for the candidate. REV1's allocator retry remains pending the writable scope needed for F1.6.

## Files

The six edited product files, 11 harness files, receipts, six build exports and scratch paths are indexed in [FILES_WRITTEN.txt.gz](FILES_WRITTEN.txt.gz). The product patch and its hash are in [PRODUCT.patch](PRODUCT.patch) and [PRODUCT.sha256](PRODUCT.sha256). Build r3 occupied 18 GiB on the final inventory. The generated exports and the scratch paths remain in place. There were no Git writes or filesystem deletions.
