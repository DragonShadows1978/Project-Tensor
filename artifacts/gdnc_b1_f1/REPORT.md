# ENG-GDNC-B1-F1 — CPU gates PASS, card dispatch BLOCKED

R1 and R2 are applied. All six CPU doubles meet their registered selection rules. S1 has zero baseline differences. K9 passes.

**The lead must resolve the B1 runner’s manifest and output-path checks before the card run.** The exact requested M argv passed its dry run, but B1’s existing preflight rejects the changed harness pin. No device work was performed.

## Gate verdicts

All receipt paths below are relative to `artifacts/gdnc_b1_f1/`.

| Gate | Verdict | Receipt |
|---|---|---|
| P0 | PASS | `P0.json` |
| R1 | PASS | `R1.json` |
| D1 | PASS | `DOUBLES.json` |
| M dry run | PASS, rc 78 | `GPU_LINES.json`, `DRY_RUN.json` |
| M verdict fixtures | PASS | `VERDICT_FIXTURES.json` |
| M host preparation | PASS, direct dispatch | `VERDICT_FIXTURES.json` |
| M runner integration | BLOCKED | `GPU_LINES.json` |
| S1 | PASS | `S1.json`, `S1_B.json`, `S1_E.json` |
| K9 | PASS | `K9.json` |

All entries in `SHA256SUMS` verified.

## R1 — launch census

Independent census command, rc 0.

```bash
git --no-optional-locks diff --no-ext-diff -U0 8a1bc85fe 19c010c83 -- tensor_cuda/src
```

Counted `<<<` occurrences on added lines using the diff hunk offsets.

| Measurement | B | E | Increase |
|---|---:|---:|---:|
| Full source lint | 201 | 216 | 15 |
| `kernels.cu` lint | 102 | 117 | 15 |
| Independent diff census | | | 15 |

Zero launches were removed. Both lint runs found zero failures.

The sixteenth listed site, `tensor_cuda/src/kernels.cu:10247`, is a guarded `cudaMemsetAsync` that zeroes initial state or adjoint storage. The lint classifies it as `copy`.

The program replaced exactly one line at 219 after census agreement.

- Before SHA-256 `648fdb7acc72b56a1f7887da373bd8874256755c1525e1aa03ed57daba7559e2`
- After SHA-256 `d36a343245aeaea3ebf90906d79ffcede939f2f8d56ade464574c210e75eddb8`

## D1 — mutant ratios and selection

Ratios are whole-tensor normalized maximum errors divided by the registered bars. Bold identifies the selected tensor. Full precision, input hashes, null comparisons and patch-to-reference locations are in `DOUBLES.json`.

| Mutant | Case | out | dq | dk | dv | da | db |
|---|---|---:|---:|---:|---:|---:|---:|
| mK1 | (1,2,0) | **679.71** | 416.87 | 318.64 | 285.99 | 127.70 | 142.85 |
| mK2 | (3,129,0) | 0 | 0 | 186.84 | **212.46** | 62.14 | 89.04 |
| mK3 | (4,1,0) | **4509.31** | 1484.04 | 1544.84 | 1337.72 | 0 | 576.49 |
| mK4 | (0,7,0) | 0 | 0 | 0 | 0 | 0 | **1511.86** |
| mK5 | (1,7,0) | 0 | 0 | 125.82 | **339.86** | 33.91 | 100.19 |
| mK6 | (3,257,0) | 0 | 612.45 | **155.22** | 0 | 166.38 | 61.63 |

Every null ratio was exactly zero. All selected ratios exceeded 10.

Only mK2 changed, from `dq` to `dv` at its original case. Its fallback was unnecessary. The other five registered targets stand.

The sealed order commit `19c010c83` is dated `2026-12-31T03:26:19-05:00`. The doubles were recorded at `Thu Dec 31 03:29:47 EST 2026`, before any device result from this seat.

## M — staged line

```bash
forge-gpu-run --min 120 --max 600 --margin 120 --label gdnc_b1-M -- timeout 110s nice -n 19 python3 -B -P scripts/gdnc_b1_gpu_step.py M /mnt/ForgeRealm/tmp/gdnc_b1/f1/gpu/M
```

Executed with `FORGE_GPU_DRY_RUN=1` from the worktree root. **rc 78**, `would_start=true`.

The host preparation exercised 349 geometries, both controls and each selected mutant case. Direct CPU dispatch took 19.391 seconds. The original B1 host proof remains 17.814 seconds.

All six constructed kills passed. Each constructed survivor was rejected with its own `survived ['mK…']` terminal label. The missing-marker fixture was rejected with `marker mK2`.

### Dispatch blocker

The isolated B1 preflight with F1’s changed rows produced the following error.

```text
changed line, build, source or registration
```

- `scripts/gdnc_b1_gpu_line.py:20,83-87` reads B1’s original manifest and checks the shared script pins.
- `scripts/gdnc_b1_gpu_line.py:25` and `scripts/gdnc_b1_gpu_step.py:107-109` restrict output to the original GPU directory.

The runner files are outside the writable set. Host preparation therefore exercised the existing CPU boundary and dispatch directly. The previous lease-side receipt does not establish that F1 can pass through the runner entry point.

The lead needs to authorize the manifest and directory-routing correction before dispatch. Device mutant kills remain unmeasured.

## S1 — clean archive comparison

| Outcome | B | E |
|---|---:|---:|
| JUnit IDs | 7,702 | 7,728 |
| Passed | 2,511 | 2,537 |
| Failed | 2,449 | 2,449 |
| Error | 1,477 | 1,477 |
| Skipped | 1,265 | 1,265 |
| pytest exit | 1 | 1 |

All 7,702 baseline outcomes matched. The 26 additions belong to the registered refusal tests. Zero unexpected additions, zero unresolved differences and zero retries.

`test_source_every_statement_guarded` passed on both arms.

Both modules matched their complete registered SHA-256 pins. E’s 49-file product map matched `BUILD_E.json` exactly. The live product map also matched. Receipts are `TREE_B.json`, `TREE_E.json` and `FLOORS.jsonl`.

The existing suite failures and errors remain. S1 passes its registered differential criterion.

## Deviations

- B1’s `DIAGNOSIS.json` records the narrower `kernels.cu` counts. I independently reproduced the full-source counts before editing.
- The lead filed B1’s report during this round, advancing HEAD to `3367b5005`. Its only change from the order commit was `artifacts/gdnc_b1/REPORT.md`.
- `gdnc_b1_gpu_verdict.py:181` clears a marker in a fixture. It contains no hardcoded mK2 target or case, so it remains unchanged.
- The M runner integration limitation is recorded above. The dry run and constructed verdict checks passed independently.

No product changes, git writes, GPU execution or edits to the component changelog.

## Files written

Observed worktree writes from `K9.json`:

- `tensor_cuda/tests/test_eng8h_host_guard.py`
- `scripts/gdnc_b1_gpu_rows.py`
- `scripts/gdnc_b1f1_double.py`

Under `artifacts/gdnc_b1_f1/`:

```text
DOUBLES.json
DRY_RUN.json
FLOORS.jsonl
GPU_LINES.json
K9.json
L08.diff
LEDGER.md
P0.json
R1.json
S1.json
S1_B.json
S1_E.json
SHA256SUMS
TREE_B.json
TREE_E.json
VERDICT_FIXTURES.json
```

The artifact directory occupies 1.8 MB.

The complete retained scratch inventory is `/mnt/ForgeRealm/tmp/gdnc_b1/f1/FILES.txt`. It includes the isolated harness, census, host preparations, pytest XML, logs and temporary test outputs. The exported tars and both fresh suite copies were dropped within the authorized scratch directory.

## Changelog

**2026-12-31 · ENG-GDNC-B1-F1 · order `19c010c83`**

Updated the source-guard test’s launch-count pin from 201 to 216 after independent confirmation of the 15 added launches. Added float64 reference doubles for the six B1 faults. Changed mK2’s registered observation from `dq` to `dv` because the query adjoint does not consume the incoming chunk-state adjoint. Retained all other registered cases and targets.

## Prior art

- Mutation testing (1978) supplied the seeded-fault method.
- ENG-GDNC-D1 and D1-F1 (2026) supplied the chunk equations, reverse pass and error metric.
- ENG-GDNC-B1 (2026) supplied the mutant patches, seeded draws, archive isolation and verdict fixtures.
- ENG8-H (2026) supplied the source lint.
- pytest (2004) supplied the JUnit outcome reporting mechanism.

The local work implements the reference faults, applies the sealed selection rule and records the comparison evidence. No novelty claim.

External citations **unverified — lead to check**. Search terms are `mutation testing 1978` and `pytest JUnit XML 2004`.
