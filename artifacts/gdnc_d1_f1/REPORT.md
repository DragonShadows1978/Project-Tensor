<!-- Final report of ENG-GDNC-D1-F1 run 20261230T082143Z-331896 (codex gpt-6.3-astra, effort high), filed verbatim by the lead from logs/eng_gdnc_d1_f1_r1.log lines 3810-4078. Sealed-before-run (L59): order commit d4f9d0474 at 08:21:40Z, shim start record 08:21:43Z (run id). -->

# ENG-GDNC-D1-F1 — PASS

All registered CPU gates passed. The revised [DESIGN.md](artifacts/gdnc_d1_f1/DESIGN.md) and receipts are complete. All 17 original D1 artifacts remain byte-for-byte unchanged.

**At GRM’s 2,400-token planning limit, both sizes fit the arithmetic budget with layer replay and rank 16.** The 0.8B estimates are 4.304 GiB dense and 2.808 GiB selective. The 4B estimates are 10.924 GiB dense and 7.295 GiB selective.

The 4B dense estimate leaves only **270,592,764 bytes** below the decimal 12 GB limit. Device allocation, allocator overhead and residual memory remain unmeasured.

No kernel, build, card measurement, product edit or git write was made.

## Gate results

All receipt paths below are under `artifacts/gdnc_d1_f1/`.

| Gate | Verdict | Evidence |
|---|---|---|
| F0 | PASS | [F0.json](artifacts/gdnc_d1_f1/F0.json) — preflight, source hashes, configs, order timestamp and 17 matching before/after hashes |
| G1a | PASS | [G1.json](artifacts/gdnc_d1_f1/G1.json) — 780 comparisons, maximum relative error 1.710e-14 |
| G1b | PASS | G1.json — 960 comparisons, maximum 1.446e-15 |
| G1c | PASS | G1.json — 3,840 comparisons, maximum 1.390e-12, including 90 structural-zero checks |
| G1 floor | PASS | [FLOOR.json](artifacts/gdnc_d1_f1/FLOOR.json) — 125,472 entries, maximum allowance fraction 0.015943 |
| G1d | PASS | G1.json — 83,648 entry comparisons, maximum allowance fraction 0.002120 |
| G1e | PASS | G1.json — 167,296 entry comparisons, maximum allowance fraction 0.002123 |
| G1f | PASS | G1.json — zero forbidden direct calls |
| G1 repeat | PASS | [REPEAT.json](artifacts/gdnc_d1_f1/REPEAT.json) — identical complete G1 and floor receipt bytes |
| G2′ | PASS | [M1.json](artifacts/gdnc_d1_f1/M1.json) — exact saved-state byte agreement on all 24 rows |
| G3′ | PASS | [G3.json](artifacts/gdnc_d1_f1/G3.json) — 384 cells and 24 verdict lines checked against [MEMORY.json](artifacts/gdnc_d1_f1/MEMORY.json) |
| D′ | PASS | [D.json](artifacts/gdnc_d1_f1/D.json) — eight ordered sections, exact serving quote, five training gradients and inherited census |
| G4′ | PASS | [MUTANTS.json](artifacts/gdnc_d1_f1/MUTANTS.json) — all six named mutants killed |
| K9 | PASS | [K9.json](artifacts/gdnc_d1_f1/K9.json) — 19 writable files observed, zero unexpected paths |

The order commit is `d4f9d04743659694328567acdec2e0de2cb77390`, timestamp **2026-12-30T03:21:40-05:00**, equivalent to **08:21:40Z**. The lead supplies the shim start record at filing, as registered.

All 18 entries in [SHA256SUMS](artifacts/gdnc_d1_f1/SHA256SUMS) verified successfully.

## Registration findings

The revised floor passed on fresh seed 5. Its worst entry consumed approximately 1.59% of the permitted step disagreement. The maximum rounding bound was `6.483724439741934e-9`, below `1e-7`.

At L=1 from zero state, both analytic backward implementations returned exact zeros for `a`, `A_neg` and `dt_bias`. Their finite differences met the numerical bar. Every other registered gradient passed the finite and nonzero checks.

The absolute-only rule applied to 55,164 recurrent and 110,328 chunked entry comparisons. `G1.json` records the signals and affected flat indices per row.

The proposed fp32 tolerances remain unchanged. G1a–c maxima match D1. The finite-difference maxima moved under the new seed and signal rule. These results establish agreement on the registered float64 draws. D1’s historical RED verdict remains intact.

## Memory tables

Copied from [DESIGN.md §3](artifacts/gdnc_d1_f1/DESIGN.md), generated from [MEMORY.json](artifacts/gdnc_d1_f1/MEMORY.json).

All values are GiB. The comparison uses unrounded bytes against 12×10⁹ bytes. B=1, C=128, fp32 adapters and activations, rank 16, alpha 32, AdamW state on adapters only. GRM’s projection targets and 90 answer positions come from mail `20261230-022929`.

F means arithmetic (formula), M means measured (receipt). D means dense composed attention and A means `apa_selective_train`. The last four columns are totals.

Work already includes the peak across layer and head phases. The two head columns show alternative workspace amounts. To model the whole-row head, replace Work by the maximum of Work and the whole-row head. Rank 64 is a sensitivity calculation with its own activation and workspace costs.

### 0.8B · keep all

| Tokens | Weights | LoRA16 | LoRA64 sensitivity | State | Other Δ | Dense | APA | Rest | Head90 | if the head runs over the whole row | Work D | Work A | D16 | A16 | D64 sensitivity | A64 sensitivity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 386 | 0.332 F | 0.152 F | 0.609 F | 0.070 F | 3.266 F | 0.657 F | 0.439 F | 1.388 F | 1.201 F | 2.024 F | 1.201 F | 1.201 F | 7.067 F | 6.849 F | 7.534 F | 7.316 F |
| 600 | 0.332 F | 0.152 F | 0.609 F | 0.088 F | 5.076 F | 1.182 F | 0.682 F | 2.156 F | 1.202 F | 2.622 F | 1.202 F | 1.202 F | 10.190 F | 9.689 F | 10.663 F | 10.162 F |
| 1,000 | 0.332 F | 0.152 F | 0.609 F | 0.141 F | 8.458 F | 2.473 F | 1.137 F | 3.593 F | 1.205 F | 3.738 F | 1.205 F | 1.205 F | 16.354 F | 15.018 F | 16.838 F | 15.502 F |
| 1,601 | 0.332 F | 0.152 F | 0.609 F | 0.229 F | 13.540 F | 5.167 F | 1.820 F | 5.751 F | 1.210 F | 5.415 F | 1.210 F | 1.210 F | 26.381 F | 23.034 F | 26.881 F | 23.534 F |
| 2,400 | 0.332 F | 0.152 F | 0.609 F | 0.334 F | 20.295 F | 10.153 F | 2.729 F | 8.620 F | 1.216 F | 7.644 F | 1.493 F | 1.216 F | 41.380 F | 33.679 F | 41.902 F | 34.201 F |
| 6,000 | 0.332 F | 0.152 F | 0.609 F | 0.826 F | 50.735 F | 52.500 F | 6.822 F | 21.548 F | 1.243 F | 17.690 F | 7.559 F | 1.330 F | 133.653 F | 81.747 F | 134.271 F | 82.364 F |

386 tokens — fits in 12 GB (arithmetic, to be measured)

600 tokens — fits in 12 GB (arithmetic, to be measured)

1,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

1,601 tokens — does not fit in 12 GB (arithmetic, to be measured)

2,400 tokens — does not fit in 12 GB (arithmetic, to be measured)

6,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

### 0.8B · layer replay

| Tokens | Weights | LoRA16 | LoRA64 sensitivity | State | Other Δ | Dense | APA | Rest | Head90 | if the head runs over the whole row | Work D | Work A | D16 | A16 | D64 sensitivity | A64 sensitivity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 386 | 0.332 F | 0.152 F | 0.609 F | 0.000 F | 0.000 F | 0.001 F | 0.000 F | 0.043 F | 1.201 F | 2.024 F | 1.201 F | 1.201 F | 1.729 F | 1.729 F | 2.186 F | 2.186 F |
| 600 | 0.332 F | 0.152 F | 0.609 F | 0.000 F | 0.000 F | 0.001 F | 0.000 F | 0.066 F | 1.202 F | 2.622 F | 1.202 F | 1.202 F | 1.754 F | 1.753 F | 2.211 F | 2.210 F |
| 1,000 | 0.332 F | 0.152 F | 0.609 F | 0.000 F | 0.000 F | 0.004 F | 0.000 F | 0.109 F | 1.205 F | 3.738 F | 1.205 F | 1.205 F | 1.803 F | 1.799 F | 2.260 F | 2.256 F |
| 1,601 | 0.332 F | 0.152 F | 0.609 F | 0.000 F | 0.000 F | 0.010 F | 0.000 F | 0.173 F | 1.210 F | 5.415 F | 1.873 F | 1.394 F | 2.540 F | 2.051 F | 2.999 F | 2.510 F |
| 2,400 | 0.332 F | 0.152 F | 0.609 F | 0.000 F | 0.000 F | 0.021 F | 0.000 F | 0.258 F | 1.216 F | 7.644 F | 3.539 F | 2.065 F | 4.304 F | 2.808 F | 4.764 F | 3.267 F |
| 6,000 | 0.332 F | 0.152 F | 0.609 F | 0.000 F | 0.000 F | 0.134 F | 0.000 F | 0.644 F | 1.243 F | 17.690 F | 17.181 F | 5.089 F | 18.444 F | 6.217 F | 18.908 F | 6.681 F |

386 tokens — fits in 12 GB (arithmetic, to be measured)

600 tokens — fits in 12 GB (arithmetic, to be measured)

1,000 tokens — fits in 12 GB (arithmetic, to be measured)

1,601 tokens — fits in 12 GB (arithmetic, to be measured)

2,400 tokens — fits in 12 GB (arithmetic, to be measured)

6,000 tokens — fits in 12 GB only with A16, A64 (arithmetic, to be measured)

### 4B · keep all

| Tokens | Weights | LoRA16 | LoRA64 sensitivity | State | Other Δ | Dense | APA | Rest | Head90 | if the head runs over the whole row | Work D | Work A | D16 | A16 | D64 sensitivity | A64 sensitivity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 386 | 2.515 M | 0.454 F | 1.816 F | 0.188 F | 6.356 F | 1.767 F | 1.186 F | 4.708 F | 2.627 F | 3.454 F | 2.627 F | 2.627 F | 18.613 F | 18.033 F | 19.990 F | 19.409 F |
| 600 | 2.515 M | 0.454 F | 1.816 F | 0.234 F | 9.877 F | 3.175 F | 1.843 F | 7.316 F | 2.631 F | 4.056 F | 2.631 F | 2.631 F | 26.203 F | 24.871 F | 27.587 F | 26.255 F |
| 1,000 | 2.515 M | 0.454 F | 1.816 F | 0.375 F | 16.460 F | 6.628 F | 3.072 F | 12.193 F | 2.639 F | 5.182 F | 2.639 F | 2.639 F | 41.263 F | 37.707 F | 42.661 F | 39.105 F |
| 1,601 | 2.515 M | 0.454 F | 1.816 F | 0.609 F | 26.349 F | 13.827 F | 4.919 F | 19.519 F | 2.650 F | 6.872 F | 2.650 F | 2.650 F | 65.924 F | 57.016 F | 67.344 F | 58.435 F |
| 2,400 | 2.515 M | 0.454 F | 1.816 F | 0.891 F | 39.497 F | 27.136 F | 7.373 F | 29.260 F | 2.665 F | 9.120 F | 2.807 F | 2.665 F | 102.559 F | 82.655 F | 104.007 F | 84.103 F |
| 6,000 | 2.515 M | 0.454 F | 1.816 F | 2.203 F | 98.735 F | 140.018 F | 18.434 F | 73.148 F | 2.734 F | 19.248 F | 14.610 F | 2.734 F | 331.684 F | 198.223 F | 333.261 F | 199.800 F |

386 tokens — does not fit in 12 GB (arithmetic, to be measured)

600 tokens — does not fit in 12 GB (arithmetic, to be measured)

1,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

1,601 tokens — does not fit in 12 GB (arithmetic, to be measured)

2,400 tokens — does not fit in 12 GB (arithmetic, to be measured)

6,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

### 4B · layer replay

| Tokens | Weights | LoRA16 | LoRA64 sensitivity | State | Other Δ | Dense | APA | Rest | Head90 | if the head runs over the whole row | Work D | Work A | D16 | A16 | D64 sensitivity | A64 sensitivity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 386 | 2.515 M | 0.454 F | 1.816 F | 0.000 F | 0.000 F | 0.001 F | 0.000 F | 0.134 F | 2.627 F | 3.454 F | 2.627 F | 2.627 F | 5.731 F | 5.730 F | 7.093 F | 7.092 F |
| 600 | 2.515 M | 0.454 F | 1.816 F | 0.000 F | 0.000 F | 0.001 F | 0.000 F | 0.208 F | 2.631 F | 4.056 F | 2.631 F | 2.631 F | 5.809 F | 5.808 F | 7.171 F | 7.170 F |
| 1,000 | 2.515 M | 0.454 F | 1.816 F | 0.000 F | 0.000 F | 0.004 F | 0.000 F | 0.345 F | 2.639 F | 5.182 F | 2.639 F | 2.639 F | 5.956 F | 5.953 F | 7.319 F | 7.315 F |
| 1,601 | 2.515 M | 0.454 F | 1.816 F | 0.000 F | 0.000 F | 0.010 F | 0.000 F | 0.552 F | 2.650 F | 6.872 F | 3.780 F | 2.650 F | 7.309 F | 6.170 F | 8.674 F | 7.533 F |
| 2,400 | 2.515 M | 0.454 F | 1.816 F | 0.000 F | 0.000 F | 0.021 F | 0.000 F | 0.826 F | 2.665 F | 9.120 F | 7.108 F | 3.501 F | 10.924 F | 7.295 F | 12.289 F | 8.660 F |
| 6,000 | 2.515 M | 0.454 F | 1.816 F | 0.000 F | 0.000 F | 0.134 F | 0.000 F | 2.063 F | 2.734 F | 19.248 F | 34.375 F | 8.545 F | 39.540 F | 13.577 F | 40.910 F | 14.946 F |

386 tokens — fits in 12 GB (arithmetic, to be measured)

600 tokens — fits in 12 GB (arithmetic, to be measured)

1,000 tokens — fits in 12 GB (arithmetic, to be measured)

1,601 tokens — fits in 12 GB (arithmetic, to be measured)

2,400 tokens — fits in 12 GB only with D16, A16, A64 (arithmetic, to be measured)

6,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

## Measurement findings

[M1.json](artifacts/gdnc_d1_f1/M1.json) records every saved array, resource check and CPU peak.

C=128 remains the design choice. It halves boundary storage relative to C=64 on five of the six lengths. At 386 tokens it reduces seven boundaries to four.

| Size | Tokens | C=64 saved state, fp32 bytes | C=128 saved state, fp32 bytes |
|---|---:|---:|---:|
| 0.8B | 386 | 7,340,032 | 4,194,304 |
| 0.8B | 600 | 10,485,760 | 5,242,880 |
| 0.8B | 1,000 | 16,777,216 | 8,388,608 |
| 0.8B | 1,601 | 27,262,976 | 13,631,488 |
| 0.8B | 2,400 | 39,845,888 | 19,922,944 |
| 0.8B | 6,000 | 98,566,144 | 49,283,072 |
| 4B | 386 | 14,680,064 | 8,388,608 |
| 4B | 600 | 20,971,520 | 10,485,760 |
| 4B | 1,000 | 33,554,432 | 16,777,216 |
| 4B | 1,601 | 54,525,952 | 27,262,976 |
| 4B | 2,400 | 79,691,776 | 39,845,888 |
| 4B | 6,000 | 197,132,288 | 98,566,144 |

The largest observed CPU peak was **1,635,833,226 bytes**, on 4B at L=6,000 and C=64. The fp32 saved-state figures above are half the measured float64 bytes.

The kernel design returns gradients for **q, k, v, a and b only**. The reference retains `A_neg`, `dt_bias` and initial-state gradients for checking.

## Mutants

[MUTANTS.json](artifacts/gdnc_d1_f1/MUTANTS.json) records each clean baseline, patch, source hash, killing comparison and scratch cleanup.

| Mutant | Killing row | Observed failure | Verdict |
|---|---|---:|---|
| mR1 — missing decay | G1b, L=17, C=4, seed 0 | 1.669 relative error | KILLED |
| mR2 — missing beta derivative | G1d, `b`, L=7, seed 5 | 991,281× allowed error | KILLED |
| mR3 — exit instead of entry | G1c, L=33, C=16, seed 0 | 0.209 relative error | KILLED |
| mR4 — missing norm projection | G1d, `q`, `k`, L=7, seed 5 | 89,697× and 133,749× allowed error | KILLED |
| mR5 — lost partial chunk | G1b, L=17, C=16, seed 0 | 0.283 relative error | KILLED |
| mR6 — spurious decay gradient | G1c, `a`, L=1, C=4, zero state | `1e-3` against exact zero | KILLED |

The mR6 decision explicitly requires rejection by the structural-zero rule.

## Serving-route number

GRM's deciding number, sealed before any tuning: `GraftRepository/docs/GRM_AB_TUNED_VS_4B.md` with AM1 to AM4. Measured on the serving route (GRM's engine, from the package, on the lean play path, in the compressed format the dev set picks), on Frontier's closed three quarters, seeds 1 to 3, the frozen prompt. The tuned arm holds when it meets the bars of B1, E2, A1 and E1; is out of character in at most 1 answer in 100 raw and none behind the guard; and is not below the untuned 0.8B in the same format in D and C2. Nothing measured on the training route decides anything.

## Deviations and limitations

- The original `orders/ENG_GDNC_D1.md` matched the prohibited-file screen and remained unopened. The inherited checks were established from the permitted D1 scripts, reference, receipts, ledger and report, together with the F1 registration.
- G1a exercised all 78 cases returned by the existing base generator on each outer pass. Its internal draws remain fixed, as in D1.
- The five sealed GRM documents agree with the requested decision quote. Additional details include pooling the raw out-of-character rate across seeds, reporting guard replacements, the final persona commit `87ec6f574` in AM4, and AM4’s speech-only restrictions applying to the teacher filter and guard. The requested quote remains unchanged.
- The memory calculation reserves one full loss temporary alongside logits and their gradient on the projected positions. Rank-64 activation costs are recomputed separately. These planning choices are documented in DESIGN.md.
- The 4B weight measurement is GRM’s supplied 2.7 decimal GB figure from mail `20261230-011252`. Its scope and rounding remain subject to confirmation.
- The lead’s shim timestamp remains a filing responsibility under R1. No dispatch log was opened.

The functional CPU design checks are complete. Operational work remains for the engine training route, layer replay, answer-position gathering and gradient scattering, optimizer integration, actual backward, device residual measurement and serving evaluation.

The first card measurement is specified in DESIGN.md §4. Its residual is device total minus free bytes, engine-pool reserved bytes and weights, recorded at start, each length step and end.

## Files written

Observed worktree inventory — [WRITE_LIST.txt](artifacts/gdnc_d1_f1/WRITE_LIST.txt).

**Edited source files**

- `tensor_cuda/tests/test_gdnc_reference.py`
- `scripts/gdnc_d1_check.py`
- `scripts/gdnc_d1_memory.py`
- `scripts/gdnc_d1_mutants.py`
- `scripts/gdnc_d1_tables.py`

The analytic reference and original census script remain unchanged.

**New files under `artifacts/gdnc_d1_f1/`**

- `F0.json`
- `G1.json`
- `FLOOR.json`
- `REPEAT.json`
- `M1.json`
- `MEMORY.json`
- `G3.json`
- `D.json`
- `MUTANTS.json`
- `K9.json`
- `DESIGN.md`
- `LEDGER.md`
- `WRITE_LIST.txt`
- `SHA256SUMS`

**Retained scratch**

- `$TMPDIR/before.sha256`
- `$TMPDIR/after.sha256`

Six temporary patched `gdnc_reference.py` copies were created under `$TMPDIR` and cleared under the registered L196 exception. Their paths and hashes are recorded in MUTANTS.json.

The artifact directory occupies 9,228,189 bytes, below the registered 20 MB limit.

## Changelog

**2026-12-30 · ENG-GDNC-D1-F1 · commit pending lead filing**

Implemented the registered per-entry finite-difference floor, structural-zero checks and seed-5 validation. Added per-entry signal reporting, complete receipt reproducibility checks and the sixth mutant. Extended CPU memory measurements to GRM’s lengths. Updated adapter, answer-only head, five-gradient and rank-sensitivity accounting. Revised all eight design sections where required and incorporated GRM’s sealed serving decision.

## Prior art

**Unverified — lead to check.** Search by the following titles and years.

- *Gated Delta Networks: Improving Mamba2 with Delta Rule* (2024) — decay-first recurrence.
- *Parallelizing Linear Transformers with the Delta Rule over Sequence Length* (2024) — WY chunking.
- `flash-linear-attention` (2024) — chunked kernel precedent by name.
- *Training Deep Nets with Sublinear Memory Cost* (2016) — checkpointing and replay.
- Hu et al., *LoRA* (2021) — low-rank adapter factors and storage.
- *Decoupled Weight Decay Regularization* (2017) — AdamW moment storage.
- Mutation testing (1978) — registered fault injection.
- Classical central differences (17th century) — numerical derivative checks.
- NVIDIA Ada tuning guide (2022) — resource terminology.
- ENG-DNPF1, ARMA-CENSUS1 and ENG-GDNC-D1 (2026) — local engine conventions, operation census, analytic references, test grid and memory budgets.

F1’s local contribution is the implementation of the revised registration, structural-zero mutant, GRM-specific storage accounting and receipt verification.

**Final disposition — PASS for ENG-GDNC-D1-F1’s registered CPU scope. Device fit and serving quality remain open.**

