# APA-DS1DEF-F1 ruling 1 report

**PASS for all registered CPU gates.** F1.6 now applies Storage's allocation recovery sequence to session scratch. The resumed seal is `f6878c654fcdebd83edb5da62bf73f80129b7ef686df9c58a6014c2df54dbc19`. The 40 GiB disk stop fired after the registered gates and before a planned independent receipt reconciliation. GPU qualification remains with the lead. [Seal](STAGED_MANIFEST.sha256) · [Gate commands and exits](GATE_COMMANDS.tsv) · [Disk stop](DISK_STOP.txt)

## F1.6 implementation and witnesses

When the initial `cudaMallocAsync` returns `cudaErrorMemoryAllocation`, `apa_session_empty` clears the sticky error, checks the default-stream drain, calls `empty_cache()`, then retries once. The shared status helper raises on a failed drain before trim or retry. The status check after the branch retains the existing allocation error form. The protected-file digest check passed for `kernels.cu` and `core.h`. [Session allocator](../../../../tensor_cuda/src/apa_spo/packed_launcher.cuh#L91) · [Storage sequence](../../../../tensor_cuda/src/kernels.cu#L240) · [Shared status helper](../../../../tensor_cuda/src/kernels.cu#L165) · [Allocator and test diff](ALLOCATOR.patch) · [Protected digests](PROTECTED_SHA256.txt)

| Caller | Operand and route |
|---|---|
| EB3 session arena | Async byte scratch sized by `total`. [Source](../../../../tensor_cuda/src/apa_spo/eb3.cuh#L1007) |
| EB3 session output | Async output with shape `{B,H,1,VD}`. [Source](../../../../tensor_cuda/src/apa_spo/eb3.cuh#L1008) |
| Session pitched append | Async FP32 scratch via the session specialization. [Source](../../../../tensor_cuda/src/apa_spo/packed_launcher.cuh#L206) |
| `apa_session_allocate` | Exact backing, packed workspace and table allocation through the `scratch=false` route to Storage. [Source](../../../../tensor_cuda/src/apa_spo/packed_launcher.cuh#L114) |

The CPU test `test_session_allocator_oom_retry` checks the four statements in order, exactly two async allocation call sites in the allocator, and the final checked status. The 96-test plain P baseline exited 0. U4 deletes the retry. U5 deletes the checked drain. Each isolated source copy failed at `AssertionError: ordered OOM recovery steps` in that test, with pytest exit 1. All 16 earlier mutants were killed again. [Structural test](../../../../tensor_cuda/tests/test_apa_ds1def_host.py#L57) · [Registration](MUTANT_REGISTRATION.json) · [Baseline](MUTANT_BASELINE.log) · [U4](MUTANT_U4.log) · [U5](MUTANT_U5.log) · [All mutants](MUTANTS.json)

**L35 unscored.** R1.2 excludes the GPU OOM witness. The Codex filter has stopped forced-allocation fault injection before, and the host offers no deterministic real-VRAM trigger. The source test and mutation results establish the control structure under CPU verification. The two-device witness also remains unscored under F1. [Ruling](../../../../orders/APA_DS1DEF_F1_RULING1.md)

## Gate results

Every registered driver below exited 0. The individual build, pytest, mutation and dry-run commands and their raw exits are recorded in the linked receipts.

| Gate | Result and receipt |
|---|---|
| G0 sources and builds | P, P_hooks, MD1, MD4, MD5 and MD7 rebuilt in place under `tensor_cuda/build-ds1def/r3/` with the existing sm89 CUDA 12.6 configuration. The full source maps tie each export to ruling HEAD `6ae9a9376`. B, B_hooks and B_nopacked module sets matched the checks against baseline `6010c96e`. [Source maps](G0_SOURCES.json) · [Build log](BUILD_P_P_hooks_MD1_MD4_MD5_MD7_r3.log) · [B digest recheck](G0_BASELINE_SHA256.json) |
| G0 catalogue and scorer | Both exports collected the two CPU lanes. All nine synthetic speed cells returned 1.500, and the r15 score replay matched its saved reference. [CPU catalogue](G0_CPU_CATALOGUE.json) · [Scorer](G0_SCORER_SYNTH.json) |
| G0 rails, dry runs and seal | All 673 dry runs exited 78 with a minimum budget surplus of 40 seconds. The seal check accepted all 673 lines. Per-line T16 estimates and all 246 GPU suite shards match run 1. The line commands point to the resume output directory. [Staged lines](STAGED_LINES.tsv) · [Observed exits](STAGED_OBSERVED.tsv) · [Line comparison](LINE_DERIVATION.json) · [Seal check](G0_SEAL_CHECK.log) |
| G1 CPU | B and P each passed 56 cases, with zero per-ID differences. [Comparison](G1_CPU_COMPARE.json) |
| G3 CPU | P passed all 40 cases, including the added allocator test. The exported P preparation replay reached 108 CPU boundaries or collections. [G3 summary](G3_CPU_SUMMARY.json) · [Operand preparation](CPU_OPERAND_PREP.json) |
| R9 | 839 identical normalized sm89 functions, with zero changed, added or removed. The result selects the census route. [SASS census](R9_FINAL.json) |
| G7 CPU | 6,348 shared suite IDs matched and all 96 P-only session tests passed. Both raw suite exits were 1, each with 2,141 failures and 865 skips including collection skips. B had 3,356 passes and P had 3,452. Root collection matched 6,782 shared IDs and included the 96 P-only IDs, with raw exits 2 and 2. The registered comparator exited 0. [Suite](g7-suites-comparison.json) · [Root](g7-root-comparison.json) |
| F1.2 and R1.2 | 18 of 18 registered mutations killed, each with pytest exit 1. [Mutation verdicts](MUTANTS.json) |

## F1 routes retained in the resumed candidate

| Fix | Route and evidence |
|---|---|
| F1.1 | The production test uses the ENG3 counter from the export and requires no caller preload. [Counter fixture](../../../../tensor_cuda/tests/test_apa_ds1def_host.py#L20) · [Plain run](MUTANT_BASELINE.log) |
| F1.2–F1.3 | The tests pin legacy environment refusals, preserve the counter's positive control, and cover the registered mutations. [Tests](../../../../tensor_cuda/tests/test_apa_ds1def_host.py) · [Mutation results](MUTANTS.json) |
| F1.4–F1.5 | The redundant generation guard was removed. Publication retains the bound identities, revisions, visible rows and generation. The minimum capacity property is `visible_capacity`. [Session implementation](../../../../tensor_cuda/tensor_cuda/apa_decode_session.py#L88) · [Readers](CALLERS.txt) |
| F1.6–F1.7 | Session scratch has the checked recovery above. The session Storage deleter selects the allocating device for a pooled free. [Allocator and deleter](../../../../tensor_cuda/src/apa_spo/packed_launcher.cuh#L69) |
| F1.8 | Session budgeting uses visible rows for the L2 decision. Legacy entry source and the generated sm89 SASS were compared under the registered census. [Budget](../../../../tensor_cuda/src/apa_spo/eb3.cuh#L1037) · [Census](R9_FINAL.json) |
| F1.9 | Required `scale` rounds to the registered float32 bits `0x3db504f3`. [Validation](../../../../tensor_cuda/tensor_cuda/apa_decode_session.py#L44) |
| F1.10 | The GPU suite scorer has its own action. The step uses the held-lease prelude, relative captures were digest-checked and the A2 GPU shard derivation was replayed. [CPU/GPU driver](../../../../scripts/apa_ds1def_cpu.py#L280) · [Lease prelude](../../../../scripts/apa_ds1def_step.py#L38) · [Fixture checks](FIXTURE_SEED.json) · [Shard derivation](GPU_SUITE_DERIVATION.json) |
| F1.11 | Four consumer-capacity cells were staged with 12 blocks each. All roles use the same capacity within each cell. [VRAM projection](VRAM_CHECK.json) · [Staged commands](STAGED_LINES.tsv) |

| Model / visible start | Registered capacity | Largest projected role peak |
|---|---:|---:|
| q17 / 2048 | 32,768 | 9,133,601,024 B |
| q17 / 8192 | 32,768 | 9,374,707,968 B |
| q4 / 2048 | 16,384 | 11,496,900,864 B |
| q4 / 8192 | 16,384 | 11,839,195,392 B |

The VRAM figures are projections from T16 peaks, full-model capacity growth and one additional session handoff layer. Each fits the registered planning ceiling of 12,000,000,000 bytes. The five original cell commands retain their run 1 capacities. [Sizing inputs](VRAM_CHECK.json) · [T16 timing estimates](ESTIMATES.json)

## Deviations and files

- One of two L56 repairs was used. The wrapper initially raised `ModuleNotFoundError: No module named 'apa_ds1def_common'` before collecting results. The driver import path was added, and capacity registration replayed into a fresh log with exit 0. [Initial log](CAPACITY.log) · [Replay](CAPACITY_REPLAY.log)
- The final rail check raised `RuntimeError: disk stop: fewer than 40 GiB available at /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def`. It preceded the planned independent receipt reconciliation, after every registered gate returned. The reporting comparisons use existing receipts. The earlier protected-file and run 1 receipt checks passed. [Stop record](DISK_STOP.txt) · [Ledger](LEDGER.md)
- The incremental rebuilds use the sealed F1 run 1 exports, refreshed HEAD archives, and a two-file overlay verified against the registered resulting source maps. P tc_signal, the instrumentation library and the seeded captures were reused by digest. Run 1 receipt files were preserved and the r3 build outputs now correspond to the resumed seal. [Build plan](BUILD_PLAN.json) · [Source maps](G0_SOURCES.json) · [Run 1 receipt digests](RUN1_RECEIPTS.sha256)
- L167 old and new pins are recorded for the product patches, every map and module, input tokens, receipts, scripts, head, both manifest files and amendment 05. GPU timing, numerical comparisons, suite execution and lease-side host proof are pending the lead. The seat ran with CUDA visibility empty and used the GPU wrapper only in dry-run mode. [Pin pairs](PIN_DIFF.json) · [Pin readers](PIN_LOCATORS_BEFORE_AFTER.txt) · [Amendment 05](STAGED_AMENDMENT_05.json)
- The edited source, generated receipts, overwritten r3 outputs and retained scratch are listed in the file inventory. Git writes, explicit deletions and DELETE_ME moves were zero. [File inventory](FILES_WRITTEN.txt.gz)

## Prior art

- Project-Tensor Storage / ENG5-F1 (2026) supplies the clear, checked drain, trim and retry order and the shared helpers. R1.1 applies that sequence to the session's separate async allocator and retains its error label. CUDA 11.2 (NVIDIA, 2020) supplies the inherited stream-ordered allocator. [Storage](../../../../tensor_cuda/src/kernels.cu#L240) · [Session source citation](../../../../tensor_cuda/src/apa_spo/packed_launcher.cuh#L101)
- Project-Tensor P1-F2 (2026) supplies the precedent of asserting native source order. DeMillo, Lipton and Sayward (1978) supply single-fault mutation testing. R1.2 adds the allocator witness and two named line deletions. External details are unverified — lead to check `CUDA 11.2 stream ordered allocator` and `DeMillo Lipton Sayward 1978 mutation testing`. [P1-F2 witness](../../../../tensor_cuda/tests/test_apa_p1f2_cpu.py#L426) · [Mutation definition](../../../../scripts/apa_ds1def_mutants.py#L40)

## CHANGELOG entry

**2026-12-07 · APA-DS1DEF-F1 ruling 1 · implementation commit pending lead review (ruling `6ae9a9376`).** Apply Storage's clear, checked default-stream drain, trim and single-retry sequence to the decode session's async scratch allocator using the shared helpers. Add the CPU source-order witness and its two single-line mutants. Rebuild the six r3 arms in place and re-seal the registered GPU commands.
