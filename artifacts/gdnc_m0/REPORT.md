# ENG-GDNC-M0 — RED

The allocator readout is implemented, both CPU builds passed, all three mutants were killed, and all five GPU lines are staged. **Three registered checks remain RED.**

- **S1** — an inherited design test was absent from the pre-run registration. All 7,699 baseline IDs matched.
- **L79** — L5’s conservative host-time estimate exceeds its registered 120-second minimum.
- **K9** — the initial worktree already contained an ignored file outside the named exceptions. Every write made during this order is within scope.

No GPU work ran. The training-memory fit claims remain arithmetic.

All receipt paths below are relative to `artifacts/gdnc_m0/`.

## Gate results

| Gate | Verdict | Receipt |
|---|---|---|
| P0 | PASS | `P0.json`, `NAME_CHECK.txt` |
| K1 | PASS | `K1.json`, `BUILD_B.json`, `BUILD_E.json` |
| S1 null pair | PASS | `S1_NULL.json` |
| S1 B vs E | **RED** | `S1.json`, `S1_B.json`, `S1_E.json` |
| T1 | PASS, 2 tests | `T1.json` |
| M | PASS, 3/3 killed | `MUTANTS.json` |
| Verdict fixtures | PASS | `VERDICT_FIXTURES.json` |
| GPU dry runs | PASS, 5/5 | `DRY_RUNS.json`, `gpu_dry/` |
| Lease-side preparation | PASS, 5/5 | `LEASE_SIDE.json` |
| Host proof | **RED on L5** | `HOST_PROOF.json` |
| K9 absolute listing | **RED** | `K9.json` |
| K9 write delta | PASS | `K9.json`, `WRITE_LIST.txt` |
| Checksums | PASS, 60 entries verified | `SHA256SUMS` |

G0, G-R1, S2, G-A1/A2, G-B0/B1/B2 and G-C1/C2 remain staged and unmeasured.

### S1 attribution

The two B runs produced identical outcome maps.

| Outcome | B | E |
|---|---:|---:|
| Passed | 2,509 | 2,512 |
| Failed | 2,448 | 2,448 |
| Error | 1,477 | 1,477 |
| Skipped | 1,265 | 1,265 |
| Total | 7,699 | 7,702 |

The two registered additions passed. The unexpected third addition was:

`tensor_cuda/tests/test_gdnc_reference.py::test_g1`

It comes from the existing GDNC design changes between production main and the order commit. I missed it when sealing `EXPECTED_CHANGES.json`. The registration remains unchanged. There were zero changed baseline outcomes and no retry candidates.

**Not claimed fixed.**

## Build records

| Build | Source | Module SHA-256 |
|---|---|---|
| B | `9994ebc458e92305cdabc0b147b3425b502105db` | `966c542f45fb8acd0809f72c4a780f52d7b1f7135a08d03db9b9e73001a8a36b` |
| E | `7afda7cb7fb8f7ad9a294bf3045a0b58857e7cf6` with authorized overlay | `f0b309258063c99ea6a46bd43db2cca8c30e6539dc176775648811033bebd1e7` |

Both isolated builds passed their source-map checks. Exactly four product files differ. The rebuilt B module differs from the installed `fc0970e9` pin. The GRM package pin checks remain intact.

## Mutants

| Mutant | Killing row | Control → mutated | Verdict |
|---|---|---|---|
| mV1 | G-A2, 0.8B, L386, C128 | PASS → FAIL | Killed |
| mV2 | G-C1 prediction, 4B, L2400, dense replay | Over → fit | Killed |
| mV3 | G-B2, 10 MiB leak | FAIL → PASS | Killed |

Each patched copy emitted its registered stderr marker. The unmodified verdict script retained its SHA-256. Mutant code remains under `$TMPDIR` only.

The mV2 constructed prediction was 12,029,407,236 bytes, with the first crossing at Work D. This is fixture evidence.

## GPU handoff

[GPU_LINES.json](artifacts/gdnc_m0/GPU_LINES.json) contains the sealed commands, lead invocation, verdict commands, module pins and lease-busy retry instructions.

| Line | Work | Dry rc | Host seconds | L79 estimate | Peak host bytes |
|---|---|---:|---:|---:|---:|
| L1 | G-R1 and S2 | 78 | 1.076 | 3.227 s | 199,147,520 |
| L2 | A, 24 processes | 78 | 15.195 | 45.584 s | 586,506,240 |
| L3 | A4-gptq-128 | 78 | 9.775 | 64.325 s | 950,996,992 |
| L4 | M3H4-gptq | 78 | 6.414 | 54.243 s | 902,950,912 |
| L5 | 4B-A4-gptq-128 | 78 | 40.626 | **156.879 s** | 3,205,353,472 |

Each line has `--min 120 --max 600` and an inner 110-second timeout. All dry-run budgets were 600 seconds. The five inner timeouts total 550 seconds, or 9 minutes 10 seconds.

**L5 remains RED under L79.** Its host loader occupied 38.401 seconds. Tripling the complete rehearsal and adding the 35-second package allowance gives 156.879 seconds. Separating the loader gives a diagnostic estimate of 41.674 seconds. The registered conservative result stands.

All five lease-side jobs returned zero with absent device nodes. The host proof prepared 24 core cases, 36 block cases and 72 inventory rows. All host memory bounds passed.

The lead should resolve the L5 timing disposition before card execution. L1 calibration precedes the probe lines.

## GRM archive and loader

The read-only archive is from GRM fork commit `293a0c0a`, under `$TMPDIR/grm`. All three package manifest hashes matched the supplied pins.

The archive’s 18 imported files were checked against P0. The principal pins are:

| Archived file | SHA-256 |
|---|---|
| `core/qwen35_tc.py` | `dc6d7e6520ad7505be688143c3153654d215bb139fae8ddb19f2ce48fbbade16` |
| `core/mistral7b_tc.py` | `49430e5920508d740a2f8be7b6ba0caadd0442c7798454cf6fa2a808204bf1c4` |
| `scripts/q09/engine.py` | `733413564ed166a6d22ca3f7f6c9dee8f63a3144ad29f54925b33588b5e3a732` |
| `scripts/q09/common.py` | `6f302100f588fc75c835905df17343896e809890c1767ad51dba2893104230da` |
| `scripts/ldr2/lean_loader.py` | `e22510e596e8e0d2ad647fa96cf4eb0ce9f6e6e3c3e41699e641604fd3ad4993` |
| `scripts/ldr2/st.py` | `470e5794bfbacbe2ee9dc687ebcafc4a4315bdcd52014a399a8981b740a8740c` |
| `scripts/ldr1/package_loader.py` | `a3d22a656df2d2930330ae3e6860f036130e9523668588ae2e6641b727d65c3d` |
| `scripts/pkg1/package.py` | `534ed0d22c4598f1b02471b02dd1177fd7ea3999c3b18b2894af7100de800c99` |

The complete imported-file SHA-256 map is in [P0.json](artifacts/gdnc_m0/P0.json), key `grm`. The supplied equivalence to GRM main `ddfc8f79` was not independently re-exported.

The exercised loader path includes:

- `scripts/q09/engine.py:72` — `port()`.
- `scripts/ldr2/lean_loader.py:103` — `load_lean()`, including `check_modules`, `chat_assets`, `retained` and `widen`.
- `scripts/pkg1/package.py:160` — `check()`.
- `scripts/ldr2/st.py:25` — `read()`.
- `scripts/ldr1/package_loader.py:17,29` — `packed_linear()` and `load_packed()`.
- `scripts/q09/engine.py:81` — `readback()`.

The loader’s excluded-runtime guard passed on every package. CPU rehearsals used host array views for transfers and readback. Actual device loading remains unverified.

### Flag and attention findings

| Flag | Archived source | Probe setting |
|---|---|---|
| `BlockTC.COMPUTE_DTYPE` | `core/qwen35_tc.py:149-151` | fp32 compute casts |
| `LinearTC.DTYPE` | `core/mistral7b_tc.py:158-168` | Retained loaded storage setting |
| `QuantLinearTC.FUSED_DECODE` | `core/mistral7b_tc.py:130-145` | False |
| `RMSNormTC.USE_FUSED` | `core/mistral7b_tc.py:208-213` | False |

The archived full-attention block defaults to APA blend at `core/qwen35_tc.py:394-406` and `core/mistral7b_tc.py:295-300`. The engine binding constructs detached blend weights at `bindings.cpp:2672-2679` in E. This is a source finding. Probe B records actual gradient cuts and the block-output grad flag during the eventual card run.

## Deviations and residuals

- P0 found two substring hits for `reset_peak_memory_stats`. The whole-name census found no API clash.
- The inherited GDNC reference test was omitted from the S1 registration. The RED receipt is preserved.
- `LinearTC.DTYPE` controls storage and remains as loaded, following R3’s exception.
- Probe C releases Work before the separate Head90 reservation. `DESIGN.md:79,205` includes Head90 within the workspace maximum.
- Source review corrected the first-stage missing-padding attribution. Both stage records are retained, with identical device argv. See `STAGING_NOTE.md` and `first_stage/`.
- K9’s sole unexpected absolute entry was `!! artifacts/gdnc_d1_f1/G1.json`, present at launch. It was left untouched.
- No files were moved to `DELETE_ME`. Export tar files were dropped under the authorized scratch exception.

## Files written

The observed, exhaustive 61-file worktree list is [WRITE_LIST.txt](artifacts/gdnc_m0/WRITE_LIST.txt). The original and final status listings are in [K9.json](artifacts/gdnc_m0/K9.json).

**Engine edits**

- `tensor_cuda/include/tc/core.h`
- `tensor_cuda/src/bindings.cpp`
- `tensor_cuda/src/kernels.cu`
- `tensor_cuda/tensor_cuda/__init__.py`

**New test**

- `tensor_cuda/tests/test_gdnc_m0_memory_stats.py`

**New scripts**

- `scripts/gdnc_m0_build.py`
- `scripts/gdnc_m0_core.py`
- `scripts/gdnc_m0_formulas.py`
- `scripts/gdnc_m0_gpu_line.py`
- `scripts/gdnc_m0_gpu_step.py`
- `scripts/gdnc_m0_gpu_verdict.py`
- `scripts/gdnc_m0_layer.py`
- `scripts/gdnc_m0_proof.py`
- `scripts/gdnc_m0_suite.py`

**Evidence**

All remaining writes are under `artifacts/gdnc_m0/`, including the complete gate records, initial-copy hashes, changed-line listing, both staging rounds, ledger, registration, audit and checksum manifest.

The artifact directory totals 3,173,091 bytes. Retained builds, suite exports, archived GRM code, probe drivers, fixture copies, proof runs and temporary preparation scripts are inventoried in `K9.json` under `/mnt/ForgeRealm/tmp/gdnc_m0`.

No git writes, installation, promotion, documentation edits or backward kernels.

## Changelog

**2026-12-31 · ENG-GDNC-M0 · uncommitted**

Added synchronized device-memory and default-pool counter readout, high-water reset, repeated no-device refusal tests, isolated builds, and staged core, live-block and inventory memory probes. Implements the GDNC-D1-F1 requirement to measure training-memory assumptions before backward-kernel development. No allocator or execution default changed.

## Prior art

**Unverified — lead to check.** Search by the following titles and identifiers.

- NVIDIA CUDA 11.2 (2020), `cudaMallocAsync`, `cudaMemPoolGetAttribute`, `cudaMemPoolSetAttribute`. Adopted stream-ordered pool counters and reset semantics. Local work provides synchronized engine access and phased readings.
- Chen et al., *Training Deep Nets with Sublinear Memory Cost* (2016). Adopted replay/checkpoint accounting through the existing design.
- Hu et al., *LoRA* (2021). Adopted adapter-factor accounting through the existing design. The local variant removes adapter projection terms for probe B.
- *Gated Delta Networks* (2024), ENG-DNPF1 and ENG-GDNC-D1-F1 (2026). Adopted the recurrence, seeded operands, entry-state geometry, workspace arithmetic and house execution pattern.
- Mutation testing (1978), pytest JUnit reporting (2004), FIPS 180-4 (2015). Adopted fault injection, outcome comparison and SHA-256 provenance.

Local contributions are the readout integration, measurement lifetimes, no-adapter accounting, staged dispatch and registered verdict implementation. No algorithmic novelty claim.

**Final disposition — RED. Card measurements remain outstanding.**
