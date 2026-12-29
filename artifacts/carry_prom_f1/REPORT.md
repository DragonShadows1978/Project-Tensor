# CARRY-PROM-F1 — PASS

**K0–K4 passed.** Both minor findings and the comment nit are fixed. All 106 targeted CPU tests passed in both locations. All three mutants were killed. The existing suites retained identical outcomes across 3,651 IDs.

Baseline `4280a43d9`, branch `carry-prom`. No GPU work, builds, git writes or CHANGELOG edits.

## Changes

| File and line | Before | After |
|---|---|---|
| `tensor_cuda/tensor_cuda/apa_packed.py:144` | Ineligibility query checked dense carry | Returns the reason directly |
| `tensor_cuda/tensor_cuda/apa_sp2.py:84,98–101` | Query could preempt explicit packed refusal | Explicit packed refusal precedes the fallback carry check |
| `tensor_cuda/tensor_cuda/apa_sp2.py:123–149` | Dense carry preceded the enable switch | Switch, carry, packed-table mismatch, then existing dense validation |
| `tensor_cuda/src/apa_spo/packed_prefill.cuh:5–6` | Described whole-row carry only | States caller-selected row or partition carry |
| `tensor_cuda/tests/test_carry_prom_f1.py:1–67` | Absent | Four parameterized tests covering 14 cases |

Full before/after SHA-256 values are in [EDITS.json](artifacts/carry_prom_f1/EDITS.json). The header change passed a comment-only comparison.

## K0 — Caller census

Command as run, with the L74 exclusions supplied through `RIPGREP_CONFIG_PATH`:

```bash
rg -n "packed_ineligible_reason|_check_dense_carry" tensor_cuda
```

**8 baseline hits, 12 after** including three new test references.

| Baseline location | Fate |
|---|---|
| `apa_packed.py:99` | Dense guard definition retained |
| `apa_packed.py:118` | Explicit and environment dense checks retained |
| `apa_packed.py:130` | Eligibility query retained |
| `apa_packed.py:144` | Guard moved to `apa_sp2.py:101` |
| `apa_sp2.py:83` | Query import retained, guard import added at 84 |
| `apa_sp2.py:92` | Sole production query caller retained |
| `apa_sp2.py:122` | Attention guard import moved to 139 |
| `apa_sp2.py:127` | Attention guard moved to 143, after the switch |

New test references at lines 21–23 install the guard spy and exercise the query.

The registered L12 refusal grep found zero inherited hits and three new test hits. `rg -n "golden" tensor_cuda/tests/test_carry*.py` found zero before and after.

Complete refusal ordering and hit dispositions are in [K0.md](artifacts/carry_prom_f1/K0.md).

## Gate results

All receipt paths below are relative to `artifacts/carry_prom_f1/`.

| Gate | Verdict | Receipt |
|---|---|---|
| K0 | PASS — eight baseline hits accounted for | [K0.md](artifacts/carry_prom_f1/K0.md) |
| K1 | PASS — 106/106 in each location, zero skips | [K1.json](artifacts/carry_prom_f1/K1.json) |
| K2 | PASS — 3/3 mutants killed | [K2.json](artifacts/carry_prom_f1/K2.json) |
| K3 | PASS — zero added, missing or changed existing outcomes | [K3_CLEAN_EXPORT.json](artifacts/carry_prom_f1/K3_CLEAN_EXPORT.json) |
| K4 | PASS — permitted writes only, clean diff check | [K4.json](artifacts/carry_prom_f1/K4.json) |

The pre-fix reproduction recorded seven failures and seven passes in [repro.json](artifacts/carry_prom_f1/repro.json).

### K2 — Mutants

| Mutant | Injected defect | Marker hits | Failed rows | Verdict |
|---|---|---:|---:|---|
| mF1 | Carry guard restored inside query | 10 | 5 | Killed |
| mF2 | Carry guard ahead of switch | 4 | 2 | Killed |
| mF3 | Fallback guard removed | 4 | 4 | Killed |

Each emitted `CARRYPROMF1_MUTANT_LINE <id>`. Every failure matched its expected row. All mutant copies were restored and hash-verified.

### K3 — Existing suite parity

| Suite | IDs | Passed | Failed | Skipped | Errors | Differences |
|---|---:|---:|---:|---:|---:|---:|
| Core | 3,599 | 1,360 | 2,026 | 212 | 1 | 0 |
| Signal | 52 | 0 | 45 | 7 | 0 | 0 |

Both fresh baseline and candidate reports reproduced round one's tracked report blob IDs after historical path normalization.

**Inherited failures remain unresolved.** The collection error remains:

```text
RuntimeError: cudaMalloc failed: no CUDA-capable device is detected
```

K3 establishes CPU outcome parity. GPU numerics and performance remain outside this order.

## Deviations

- The named mechanism document `orders/CARRY_PROM_DEFAULT.md` matched the mandatory L74 exclusion filter and remained closed. I checked the mechanism against `docs/APA.md:122–134`, permitted round-one receipts, review findings and live entry points.
- The historical core per-ID JSON also matched L74. I left it closed, ran a fresh baseline, compared complete per-ID outcomes, and verified historical report identity against the tracked Git blob ID.
- No gate retries, helper exceptions or threshold changes.

## Write inventory

Observed through `git --no-optional-locks status --porcelain --ignored -uall`.

The four product and test files listed under Changes, plus these files under `artifacts/carry_prom_f1/`:

```text
EDITS.json
EXPORT.json
FLOORS.jsonl
K0.md
K1.json
K1_export.json
K1_worktree.json
K2.json
K3_CLEAN_EXPORT.json
K3_after_core.json
K3_after_signal.json
K3_before_core.json
K3_before_signal.json
K4.json
LEDGER.md
MUTANTS.json
mF1.json
mF2.json
mF3.json
repro.json
```

The JSON receipts are git-ignored and included in the audit. The four pre-existing ignored log paths remain untouched.

Scratch retained under `$TMPDIR/f1/`, approximately 2.5 GB. The complete scratch file inventory is `$TMPDIR/f1/inventory.txt`. The temporary archive tar was dropped after extraction as ordered.

## CHANGELOG entry

**2026-12-29 — CARRY-PROM-F1 — commit pending lead integration.** Applied R-F1 through R-F3. Packed eligibility reports reasons independently of dense carry selection. Dense attention checks the experimental enable switch before the carry selector. Corrected the packed prefill carry description and added exact CPU refusal tests. Existing routes and defaults retained.

## Prior art

- Project-Tensor APA-P1-D, CARRY-I1, CARRY-I1-F1 and CARRY-PROM (2026) supplied the existing storage policy, guards, recording fixtures and suite comparison machinery. This order changes guard placement and adds refusal assertions.
- *xUnit Test Patterns* (2007), recording doubles and spies. Mutation testing (1978), seeded defects. pytest (2004), report hooks. Git (2005), blob identity verification.
- External references **unverified — lead to check**. Search terms `xUnit Test Patterns test spy`, `mutation testing 1978`, `pytest report hooks`, `Git objects blob format`.

No new attention algorithm was introduced.
