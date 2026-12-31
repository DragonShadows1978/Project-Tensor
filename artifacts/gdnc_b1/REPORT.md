# ENG-GDNC-B1 — RED

The chunked forward and analytic backward are implemented. All four modules compiled, T1 passed, and all eight GPU lines are staged with successful dry runs.

**S1 remains RED.** The existing source-guard test requires exactly 201 launch statements. The new implementation raises that count to 216. All new launches have adjacent storage guards. The existing assertion remains unchanged.

No GPU work, installation, promotion, or tuning was performed.

## Gate verdicts

All receipt paths below are relative to `artifacts/gdnc_b1/`.

| Gate | Verdict | Receipt |
|---|---|---|
| P0 | PASS | `P0.json`, `READERS.json`, `L124.json` |
| K1 | PASS | `K1.json`, `BUILD_*.json` |
| T1 | PASS — 26/26 | `T1.json` |
| S1 null | PASS — 7,702 IDs identical | `S1_NULL.json` |
| S1 | **RED — one unresolved difference** | `S1.json`, `DIAGNOSIS.json` |
| R3 | Complete — zero unexplained bytes | `R3.json` |
| Host preparation | PASS | `HOST_PROOF.json` |
| Lease-side replay | PASS | `LEASE_SIDE.json` |
| Verdict fixtures | PASS — 16 constructed cases | `VERDICT_FIXTURES.json` |
| Broker dry runs | PASS — eight rc 78 | `DRY_RUNS.json` |
| G1, G2, G3, G4, G7, P5, S2, M | Staged, unexecuted | `GPU_LINES.json` |
| K9 | PASS — no unexpected paths | `K9.json` |
| Checksums | PASS | `SHA256SUMS` |

### S1 failure

The final comparison used fresh B2 and E3 archives.

| Outcome | B2 | E3 |
|---|---:|---:|
| Passed | 2,511 | 2,536 |
| Failed | 2,449 | 2,450 |
| Errors | 1,477 | 1,477 |
| Skipped | 1,265 | 1,265 |
| Total | 7,702 | 7,728 |

The 26 additions are registered refusal tests. The sole existing-ID difference is `tensor_cuda/tests/test_eng8h_host_guard.py::test_source_every_statement_guarded`.

All three retries returned:

```text
AssertionError: 262
assert 216 == 201
```

The independent source census found 102 launch statements in baseline `kernels.cu` and 117 in E, with zero unguarded statements in either final source.

**Not claimed fixed.** Resolving the fixed-count assertion requires a lead ruling outside this order’s writable set.

## Implementation

Added `tc.gated_delta_chunked(q, k, v, a, b, A_neg, dt_bias)` with:

- fp32 gated WY forward and panel triangular solves.
- C = 128 by default and C = 64 through the comparison build.
- Zero initial state, grouped key heads and partial-chunk handling.
- One `attach_vjp` node with the seven raw inputs and entry bank.
- Analytic reverse replay with boundary adjoint propagation and gradients for q, k, v, a and b.
- Frozen-operand, shape, dtype, host-storage and device-mismatch refusals.

The existing step and prefill implementations were left unchanged. Their bitwise parity awaits G7.

## Build receipts

| Build | Module SHA-256 |
|---|---|
| B | `b21859aeb1cc1e6a1c96fd230bbd9fa5daf9ad115fce7069d5496745e7fb3476` |
| E | `bee6aa4c8438a8beb4e232c2c9b6f69f54e9ddc063864cc21447e9d584dae9db` |
| E64 | `94344e158e218ea095d42a491ab553b5bba2dc2818e814a4b5e43670dffadcff` |
| M | `4189d3cb8d8e85be61fc7dc24b7227e78f172af17cc96e57440fe93ab9290104` |

Each `BUILD_*.json` includes the source-tree hashes, archive provenance, build commands and compiler log pins.

### Kernel resources

sm_89 compiler and linked-module resource reports are in `K1.json` and the `*_ptxas.txt` files.

| Kernel | Registers E / E64 / M | Shared bytes E / E64 / M |
|---|---:|---:|
| prepare | 40 / 40 / 40 | 16 / 16 / 16 |
| gates | 24 / 24 / 24 | 512 / 256 / 512 |
| product | 40 / 40 / 40 | 4096 / 4096 / 4096 |
| factors forward | 29 / 29 / 29 | 0 |
| factors reverse | 28 / 28 / 28 | 0 |
| features RHS | 24 / 24 / 24 | 0 |
| features readout | 26 / 26 / 24 | 0 |
| features adjoint | 16 / 16 / 16 | 0 |
| features value | 26 / 26 / 26 | 0 |
| solve | 40 / 40 / 40 | 3136 / 3136 / 3136 |
| reduce_rows | 40 / 40 / 40 | 16 / 16 / 16 |
| reverse_scan | 40 / 40 / 40 | 16 / 16 / 16 |
| chain | 24 / 24 / 24 | 0 |
| pull_norm | 40 / 40 / 40 | 16 / 16 / 16 |

Every listed kernel entry reports zero spill stores and loads. The separately compiled `sum128` device helper reports **8 bytes each of spill stores and loads**.

The existing prefill and step entries report 78 and 56 registers respectively, zero shared bytes and zero spills across all four builds.

No occupancy or performance claim follows from compilation.

## GPU staging

Exact argv, lead commands, verdict commands and retry rules are recorded in [GPU_LINES.json](artifacts/gdnc_b1/GPU_LINES.json).

| Line | Coverage | Host seconds | Min / timeout | Dry rc |
|---|---|---:|---:|---:|
| G12_128 | 324 accuracy rows | 62.647 | 210 / 200 s | 78 |
| G12_64 | 274 accuracy rows | 45.042 | 150 / 140 s | 78 |
| G3 | Six memory rows | 18.341 | 120 / 110 s | 78 |
| G4 | Two autograd rows | 15.393 | 120 / 110 s | 78 |
| G7 | Twelve shape-length-state rows | 16.314 | 120 / 110 s | 78 |
| S2 | Five test files | 14.646 | 120 / 110 s | 78 |
| P5 | Two timing rows | 14.888 | 120 / 110 s | 78 |
| M | Six mutants and controls | 17.814 | 120 / 110 s | 78 |

**Total minimum lease budget is 1,080 seconds, or 18 minutes.** Inner timeouts total 1,000 seconds. Each line specifies `--max 600 --margin 120`.

The float64 reference cache contains 349 distinct cases and occupies 4,708,815,838 bytes. It uses the registered seeded draws rounded to fp32, widened to float64, and evaluated through segmented recurrent forward and backward.

The largest measured host RSS bound was 2,110,607,360 bytes across the sealed replays. All lines stayed below the 6 GB ceiling.

Receipts include `REFERENCES.json`, `COVERAGE.json`, `HOST_PROOF.json`, `LEASE_SIDE.json`, `VERDICT_FIXTURES.json`, and `gpu_dry/*.json`.

## Mutants

All mutations exist exclusively in the isolated M archive. The registered rows and markers are recorded in [MUTANTS.json](artifacts/gdnc_b1/MUTANTS.json).

| Mutant | Killing row | Status |
|---|---|---|
| mK1 — diagonal retained | G1, small equal-head shape, L=2, out | Staged |
| mK2 — boundary adjoint dropped | G2, 0.8B, L=129, dq | **Staged, expected survivor** |
| mK3 — modulo head mapping | G1, 4B, L=1, out | Staged |
| mK4 — missing sigmoid derivative | G2, small grouped shape, L=7, db | Staged |
| mK5 — untransposed backward solve | G2, small equal-head shape, L=7, dv | Staged |
| mK6 — exit stored as entry | G2, 0.8B, L=257, dk | Staged |

**mK2 registration finding.** The design gives

\[
dQ=(r\odot T)X^\mathsf{T}+(D\odot dP)K,\qquad dP=TU^\mathsf{T}.
\]

Neither expression depends on the incoming state adjoint G. Dropping G at a boundary therefore leaves the query derivative unchanged under the specified equations.

The registered dq target remains intact. Other gradients are recorded for diagnosis. No mutant kill is claimed before device execution.

## R3 — dense-block census

The excess comes from the **fp32 block input `x`**, shape `(1,L,1024)`.

M0 takes its initial allocator reading before allocating this leaf. Its formula covers the block’s internal tensors. The intervening allocation accounts for the entire measured difference.

| Bytes | L=386 | L=2,400 |
|---|---:|---:|
| Rblock0 | 36,376,640 | 226,176,000 |
| D0 | 98,408,384 | 1,694,592,000 |
| Mask | 595,988 | 23,040,004 |
| Formula total | 135,381,012 | 1,943,808,004 |
| Measured retained | 136,962,068 | 1,953,638,404 |
| Omitted input, `4LX` | **1,581,056** | **9,830,400** |
| Unexplained residual | **0** | **0** |

The same reconciliation gives zero residual at 600, 1,000 and 1,601 tokens.

Evidence comes from `scripts/gdnc_m0_layer.py:168-203`, `scripts/gdnc_m0_gpu_verdict.py:81-85`, the archived GRM attention route at `core/qwen35_tc.py:406-413`, and M0 L3’s `BC.json` and `VERDICT.json`. The complete tensor inventory is in [R3.json](artifacts/gdnc_b1/R3.json).

The whole-row replay formula already budgets saved layer inputs. This finding supplies no additional whole-row fit certification.

## Deviations and residuals

- Initial T1 used an independent value width as a mismatch. Corrected the new fixture to disagree on sequence length. The original failure is preserved in `T1_attempt1.json`.
- Initial S1 found missing adjacent launch guards. Added the checks, rebuilt all three affected modules, and repeated the comparison. The fixed launch-count assertion remains RED. Original receipts are under `first/`.
- The external ARMA-CENSUS1 citation was located through the local design. Its separate source archive was outside the authorized read set.
- The initial rules-only shell inherited unset device visibility. Subsequent CPU work used `CUDA_VISIBLE_DEVICES=99`.
- An early lookup of the previous proof script preceded its risk scan. The subsequent scan found no match.
- No existing assertion was changed. No GPU execution, Git write, installation, or GRM write occurred.
- Scratch remains under `$TMPDIR`. Unpacked tar files were dropped under the explicit exception.

## Files written

K9 observed **81 worktree files** within the writable set. The complete individual list is in [K9.json](artifacts/gdnc_b1/K9.json).

**Product**
- `tensor_cuda/include/tc/core.h`
- `tensor_cuda/src/bindings.cpp`
- `tensor_cuda/src/kernels.cu`
- `tensor_cuda/tensor_cuda/__init__.py`

**Test**
- `tensor_cuda/tests/test_gdnc_b1_refusals.py`

**Scripts**
- `scripts/gdnc_b1_build.py`
- `scripts/gdnc_b1_core.py`
- `scripts/gdnc_b1_gpu_line.py`
- `scripts/gdnc_b1_gpu_rows.py`
- `scripts/gdnc_b1_gpu_step.py`
- `scripts/gdnc_b1_gpu_verdict.py`
- `scripts/gdnc_b1_mutate.py`
- `scripts/gdnc_b1_proof.py`
- `scripts/gdnc_b1_reference.py`
- `scripts/gdnc_b1_suite.py`

**Evidence**

All remaining files are under `artifacts/gdnc_b1/`, including the original and final build receipts, suite maps, comparator diagnostics, dry-run receipts, registration, ledger, amendment, copy hashes, changed-line inventory, and checksums.

- [Complete worktree inventory](artifacts/gdnc_b1/K9.json)
- [Scratch inventory](artifacts/gdnc_b1/SCRATCH.txt.gz)
- [Every changed harness line](artifacts/gdnc_b1/L08.diff)
- [Verified SHA256SUMS](artifacts/gdnc_b1/SHA256SUMS)

The artifact directory occupied 8,412,831 bytes at sealing.

## Changelog

**2026-12-31 · ENG-GDNC-B1 · order commit `3d1c82a5c` · implementation uncommitted**

Added an opt-in fp32 chunked Gated DeltaNet training operation for zero-state rows, with grouped heads, entry-state replay, analytic gradients for five operands, frozen gate constants, and a C=64 comparison build. Added CPU refusal tests, isolated build records, float64 reference preparation, and staged device gates for GRM’s engine-tuning work.

The existing launch-count assertion remains unresolved. Device correctness and integration await the lead’s runs.

## Prior art

Unverified — lead to check by title or system name.

- Yang, Kautz and Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule* (2024) — recurrence.
- Yang et al., *Parallelizing Linear Transformers with the Delta Rule over Sequence Length* (2024) — WY formulation and chunking.
- flash-linear-attention (2024) — chunked precedent by name only.
- *Training Deep Nets with Sublinear Memory Cost* (2016) — checkpoint replay.
- NVIDIA CUDA Programming Guide (2024) and CUDA 11.2 allocator API (2020) — tiled products and pool counters.
- ENG-GDNC-D1 and D1-F1 (2026) — equations, analytic reverse pass, launch proposal, reference draws and memory budgets.
- ENG8-H, ENG9-B, CARRY-I1, ENG-DNPF1 and ENG-GDNC-M0 (2026) — storage checks, archive isolation, comparisons, fixtures and lease proofs.
- Mutation testing (1978), FIPS 180-4 (2015), and pytest (2004) — fault injection, hashes and outcome reporting.

Local work comprises the CUDA implementation, workspace layout, engine attachment, registered row handling and evidence checks. No outside implementation was copied.

**Final disposition — RED pending S1 resolution. GPU staging is complete.**
