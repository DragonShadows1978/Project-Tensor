# ENG-GDNC-M0-F1 — RED · STOP L56

**The required package loader needs two files prohibited by the order’s closed-file rule.** The filename-only screen of `A4-gptq-128` returned `tokenizer.json` and `vocab.json`.

GRM’s archived loader requires both through `scripts/pkg1/package.py:22-25,107-108,160-166` and opens the tokenizer at `scripts/ldr2/lean_loader.py:38,103-109`.

The screen guard terminated with `AssertionError`. I stopped under L56 without loading either flagged file.

Evidence is in [F0.json](artifacts/gdnc_m0_f1/F0.json#L227) and [LEDGER.md](artifacts/gdnc_m0_f1/LEDGER.md#L9).

## Gate verdicts

| Gate | Verdict | Receipt |
|---|---|---|
| F0 | **INCOMPLETE** — preflight passed, both module hashes matched, initial frozen snapshot recorded | [F0.json](artifacts/gdnc_m0_f1/F0.json) |
| H1 | UNRUN | No new `HOST_PROOF.json` |
| D1 | UNRUN | No new `DRY_RUNS.json` or `LEASE_SIDE.json` |
| V1 | UNRUN | No new `VERDICT_FIXTURES.json` |
| M′ | UNRUN | No new `MUTANTS.json` |
| K9′ | UNRUN | [Observed write list](artifacts/gdnc_m0_f1/WRITE_LIST.txt) only |

S1 was excluded as ordered. Its original RED disposition remains unchanged.

## Card-line limits

The partial implementation derives the minimum from tripled host wall time plus the package allowance, rounds upward to the registered interval, and derives both inner and worker timeouts from that minimum.

| Line | New estimate | New `--min` | Inner timeout |
|---|---:|---:|---:|
| L1 | Unmeasured | Unsealed | Unsealed |
| L2 | Unmeasured | Unsealed | Unsealed |
| L3 | Unmeasured | Unsealed | Unsealed |
| L4 | Unmeasured | Unsealed | Unsealed |
| L5 | Unmeasured | Unsealed | Unsealed |

**Not claimed fixed.** The original [L5 estimate](artifacts/gdnc_m0/HOST_PROOF.json#L8169) remains 156.879 seconds against its original 120-second minimum.

The existing `GPU_LINES.json` predates the script edits and must not be used as an F1 seal.

## Attention routes

The partial implementation prepares these route assignments at every registered length.

| Route | `attention_mode` | Formula |
|---|---|---|
| A | `apa_selective`, as loaded | Rblock0 + A0 |
| D | `standard`, scoped override | Rblock0 + D0 + Mask |

The edited probe records post-call mode and distinguishes the actual attention traces. These changes remain unverified.

**Backward finding:** The blend cuts score gradients. GRM `core/mistral7b_tc.py:295-300` passes the two score tensors into the blend binding. `tensor_cuda/src/bindings.cpp:2672-2679` constructs the returned weights with gradient tracking disabled. This is a source finding only. No backward ran.

## Mutants

| Mutant | Registered target | Verdict |
|---|---|---|
| mV1 | G-A2, floor instead of ceiling | UNRUN |
| mV2 | G-C1 prediction omits residual | UNRUN |
| mV3 | G-B2 uses post-load baseline | UNRUN |
| mV4 | G-B1 judges A against dense formula | UNIMPLEMENTED / UNRUN |

No F1 mutant kills are claimed.

## Deviations and residuals

- Three frozen S1 outcome files also matched the closed-file screen. Their initial SHA-256 entries were inherited from the committed manifest, with Git blob, clean-status and filesystem identity checks. The final comparison was not performed.
- The package-screen conflict requires a separate lead amendment before continuation.
- The partial edits have not passed execution gates.
- No engine, test, build, GRM archive or original artifact was changed. No GPU work, git writes, deletes or `DELETE_ME` moves occurred.

## Files written

The complete worktree inventory is [WRITE_LIST.txt](artifacts/gdnc_m0_f1/WRITE_LIST.txt).

**Edited scripts**

- `scripts/gdnc_m0_formulas.py`
- `scripts/gdnc_m0_gpu_line.py`
- `scripts/gdnc_m0_gpu_step.py`
- `scripts/gdnc_m0_gpu_verdict.py`
- `scripts/gdnc_m0_layer.py`
- `scripts/gdnc_m0_proof.py`

**New records**

- `artifacts/gdnc_m0_f1/F0.json`
- `artifacts/gdnc_m0_f1/LEDGER.md`
- `artifacts/gdnc_m0_f1/WRITE_LIST.txt`

**Retained scratch** under `$TMPDIR/f1/`

- `before.json`, `f0.py`
- `driver/gdnc_m0_{build,core,formulas,gpu_line,gpu_step,gpu_verdict,layer,proof,suite}.py`

Individual scratch paths are recorded in [F0.json](artifacts/gdnc_m0_f1/F0.json#L253).

## Changelog

2026-12-31 — ENG-GDNC-M0-F1 — Partial implementation of estimate-derived line budgets, nested worker limits, paired full-attention probes and route-specific verdicts under R1 and R2. Stopped under L56 before host execution. R3 audit and validation remain pending. Uncommitted.

## Prior art

**Unverified — lead to check.** Search terms and contributions are recorded in [LEDGER.md](artifacts/gdnc_m0_f1/LEDGER.md#L7).

- ENG-GDNC-M0 and ENG-DNPF1 (2026) supplied host rehearsal, dispatch and receipt conventions.
- ENG-GDNC-D1-F1 and GRM Qwen35_TC (2026) supplied memory arithmetic and attention dispatch.
- Python `unittest.mock.patch` (2012) supplied scoped overrides.
- Mutation testing (1978), Git index (2005) and FIPS 180-4 (2015) supplied verification and provenance techniques.

The local contribution is the partial implementation of the registered budget and paired-route changes. No novelty claim.

**Final disposition — RED, stopped under L56. No card line was run.**
