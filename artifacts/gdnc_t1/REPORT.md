# ENG-GDNC-T1 — PASS, CPU and staging

All four completion conditions passed. **T0 and T1 are staged for the lead. No GPU work was run.**

The whole-step device memory, training seconds, gradient liveness and replay comparison remain unmeasured. No fit or tuning-quality claim follows from this rehearsal.

Order commit `270785c989a37d5ff0fd75e822c25a1ff2e49aeb`, branch `gdnc-b1`.

## Gate results

All receipt paths below are under `artifacts/gdnc_t1/`.

| Gate | Verdict | Receipt |
|---|---|---|
| P0 — preflight, relocation, census, pins | PASS | [P0.json](artifacts/gdnc_t1/P0.json) |
| H — all nine real-package preparations | PASS | [HOST_PROOF.json](artifacts/gdnc_t1/HOST_PROOF.json) |
| L79 — sealed inner commands, absent devices | PASS | [LEASE_SIDE.json](artifacts/gdnc_t1/LEASE_SIDE.json) |
| GPU command staging | PASS, nine dry runs returned 78 | [GPU_LINES.json](artifacts/gdnc_t1/GPU_LINES.json) |
| mT1–mT3 and constructed returns | PASS | [VERDICT_FIXTURES.json](artifacts/gdnc_t1/VERDICT_FIXTURES.json) |
| L08 — copied sources and changed lines | PASS | [L08.diff](artifacts/gdnc_t1/L08.diff) |
| K9 — writable set | PASS | [K9.json](artifacts/gdnc_t1/K9.json) |
| Integrity | All 15 listed digests verified | [SHA256SUMS](artifacts/gdnc_t1/SHA256SUMS) |

## Host proof and card staging

One fresh process per row. Host bounds include the driver and the highest serial child RSS observed through that row.

| Line | L | Host bound, bytes | Estimated step, s | `--min` / timeout, s | Dry rc |
|---|---:|---:|---:|---:|---:|
| T0 | 129 | 947,855,360 | 0.030 | 120 / 110 | 78 |
| T1_08_386 | 386 | 947,986,432 | 0.537 | 120 / 110 | 78 |
| T1_08_1000 | 1,000 | 947,986,432 | 0.947 | 120 / 110 | 78 |
| T1_08_1601 | 1,601 | 971,644,928 | 1.517 | 120 / 110 | 78 |
| T1_08_2400 | 2,400 | 1,035,448,320 | 2.274 | 120 / 110 | 78 |
| T1_4_386 | 386 | 3,203,088,384 | 1.432 | 150 / 140 | 78 |
| T1_4_1000 | 1,000 | 3,203,088,384 | 2.526 | 150 / 140 | 78 |
| T1_4_1601 | 1,601 | 3,203,219,456 | 4.045 | 180 / 170 | 78 |
| T1_4_2400 | 2,400 | 3,203,350,528 | 6.063 | 180 / 170 | 78 |

**Card budget** amounts to 1,260 seconds of summed minimums and 1,170 seconds of inner timeouts. Every line has `--max 600 --margin 120`. Every dry run reported a 600-second available budget.

The estimates use B1-F3 `gpu_run1/RESULTS.md:21`, with 7.46 ms at 386 and 31.58 ms at 2,400. I scaled other lengths linearly and doubled the 4B layer allowance for its doubled value-head count. Package allowances are 15 and 35 seconds. The estimates include the ordered step multipliers, four steps, tripling and rounding.

The largest host bound was **3,203,350,528 bytes**. Every 4B memory-floor check cleared on its first reading. The 4B host preparations took approximately 40–42 seconds, exceeding the package-load allowance used in the estimate. Device load time remains open.

The manifest contains each exact `argv`, lead command, verdict command, preflight pins and dry-run receipt. The lead should execute its `lead` and `verdict` entries in order under the specified 8G scope.

## Implementation and port census

The harness is [scripts/gdnc_t1_step.py](scripts/gdnc_t1_step.py).

Both archived packages passed their manifest checks. All 18 imported archive files matched the M0 hashes. The imported E3 module matched `93e3d27ce7b792fc75e535b1b32ac43868d534ae7e83e8df9b16fd81a5da6d9f`.

The host preparation established the following target census.

| Row | DeltaNet layers | Full layers | Adapter factors | Sum of adapter input and output widths |
|---|---:|---:|---:|---:|
| T0 | 3 | 1 | 50 | 106,496 |
| 0.8B | 18 | 6 | 300 | 638,976 |
| 4B | 24 | 8 | 400 | 1,904,640 |

The complete-model width sums agree with `DESIGN.md:187`.

### Process-local patches

| Archived source | Probe action |
|---|---|
| `core/qwen35_tc.py:149–151` | Set `BlockTC.COMPUTE_DTYPE` to fp32. |
| `core/mistral7b_tc.py:130–145,208–213` | Disable fused decode and fused RMSNorm. |
| `core/mistral7b_tc.py:158–168` | Retain loaded `LinearTC.DTYPE`, observed as `bfloat16`. |
| `core/qwen35_tc.py:456–466` | Regenerate rotary tables under the fp32 compute flag. |
| `core/qwen35_tc.py:318,394,408–410` | Select `standard` and count actual dense causal calls. |
| `core/qwen35_tc.py:268–271` | Dispatch zero-start training calls to E3 chunked DeltaNet. Retain ordinary prefill during the no-grad forward. |
| `core/mistral7b_tc.py:76,129–146` | Wrap targeted `QuantLinearTC` instances with additive rank-16 adapters. |
| `core/qwen35_tc.py:227–228,306,339,344,348,413,421` | Apply the specified DeltaNet, full-attention and MLP projection targets. |
| `core/qwen35_tc.py:434–442,491–494` | Drive blocks individually, discard caches, then apply final norm and the head at the 90 predicting positions. |

**Final state finding.** The port returns the DeltaNet state at `core/qwen35_tc.py:307`. The block passes it through at lines 439 and 442. The training harness consumes only the hidden output. No subsequent training computation reads that state, so the chunked branch returns `(readout, None)`.

P0 found six direct Python calls of `gated_delta_prefill` across the archive. The archived production port call is line 271.

### Loader functions

Direct loader entry points are `scripts/q09/engine.py:72` (`port`), `scripts/ldr2/lean_loader.py:103` (`load_lean`) and line 18 (`check_modules`).

The exercised path includes `lean_loader.py:27,43,54`, `scripts/ldr2/st.py:25`, `scripts/ldr1/package_loader.py:17,29`, `scripts/ldr1/host_embedding.py:9,14`, `scripts/pkg1/package.py:160`, `scripts/q09/precomputed_port.py:8,50,92`, and `scripts/q09/engine.py:81,99`.

P0 records the command, return code, hit count and function-local imports. The lean loader's prohibited-module checks passed on all nine host preparations.

## Verdict fixtures

| Fixture | Result |
|---|---|
| mT1 | Caught — `gradient 0.mlp.gate_proj.A` |
| mT2 | Caught — `chunked` |
| mT3 | Caught — `module` |

The constructed successful rows of both sizes passed. The busy-load case retained `not timed`, the allocation-failure case retained its error and completed-step count, and the retry fixture exercised the `_r2` companion path.

Additional constructed returns exercised the worker's post-step calculations. T0 recovered unequal loss bytes and the injected whole-factor error of 0.5 across all 50 factors. These are fixture results only.

## Deviations and residuals

- The supplied GRM archive path is a symlink. The first host rehearsal stopped with `RuntimeError: port identity`. I resolved the archive root before comparison, retained the hash checks, resealed and reran all nine rows successfully.
- The initial census tool incorrectly required zero local imports. It was corrected to check an explicit allowlist of the required imports.
- The normal distributions use the mathematical variance convention for `N(0, 1/in)` and `N(0, 1e-3)`. The seed is `20261231`, with separate token and factor streams.
- The quiet-load poll runs before each lease, with another load check immediately before warm-up. Both must qualify for timing. This keeps the five-minute polling allowance outside the shorter inner timeouts.
- The first K9 comparison mixed absolute and relative paths and counted the already-created T1 ledger as preexisting. The corrected comparison passed against all 72 earlier exceptions.
- An exploratory CPU arithmetic call returned `RuntimeError: ew_binary: a must be a CUDA tensor (got host storage)`. Host preparation was verified at its supported boundary. Device arithmetic remains untested.
- No loader write was observed. No GPU command ran beyond dry-run mode. No install, product change, adapter export, git write or deletion occurred.

The complete execution record is [LEDGER.md](artifacts/gdnc_t1/LEDGER.md).

## Files written

K9 observed exactly 16 new worktree files, including ignored receipts.

**Scripts**

- `scripts/gdnc_t1_core.py`
- `scripts/gdnc_t1_fixtures.py`
- `scripts/gdnc_t1_job.py`
- `scripts/gdnc_t1_line.py`
- `scripts/gdnc_t1_proof.py`
- `scripts/gdnc_t1_step.py`
- `scripts/gdnc_t1_verdict.py`

**Artifacts under `artifacts/gdnc_t1/`**

- `P0.json`
- `HOST_PROOF.json`
- `LEASE_SIDE.json`
- `VERDICT_FIXTURES.json`
- `GPU_LINES.json`
- `L08.diff`
- `K9.json`
- `LEDGER.md`
- `SHA256SUMS`

Scratch was left under `$TMPDIR`, comprising `census.py`, `post.py`, the initial and corrected staging and lease directories, and the fixture companion files. `K9.json` enumerates all 47 scratch files individually. The artifact directory occupied 604 KiB and scratch occupied 1.3 MiB.

## Changelog

2026-12-31 · ENG-GDNC-T1 · Order commit `270785c9`.

Added the isolated E3 whole-step probe for the two real GRM packages, rank-16 adapters, dense attention, answer-only loss, layer replay and AdamW. Added the T0 plain-graph comparison, phased memory readings, timing gate, allocation-failure handling, verdict fixtures and sealed lead commands. GRM requested whole-step evidence before the owner's install decision. Implementation remains uncommitted.

## Prior art

**Unverified — lead to check.** Search by title and year.

- Chen et al., *Training Deep Nets with Sublinear Memory Cost* (2016) — checkpointing and layer replay.
- Hu et al., *LoRA* (2021) — additive low-rank adapter factors.
- Loshchilov and Hutter, *Decoupled Weight Decay Regularization* (2019) — engine AdamW.
- Linnainmaa (1970), reverse accumulation — propagation of incoming gradients through replayed blocks.
- *Gated Delta Networks* (2024), via ENG-GDNC-B1-F3 (2026) — existing chunked readout and backward.
- GRM Q09/LDR2 and ENG-GDNC-M0 (2026) — archived loading, pool accounting and lease rehearsal.
- NVIDIA CUDA 11.2 (2020), memory pool attributes — high-water readings.
- Mutation testing (1978) and FIPS 180-4 (2015) — constructed fault checks and digest pins.

The local contribution is the ordered integration and measurement harness. No algorithmic novelty is claimed.

**Stopped at the registered CPU/staging boundary.** T0 and T1 remain with the lead.
