<!-- Final report of ENG-GDNC-D1 run 20261230T073339Z-213523 (codex gpt-6.3-astra, effort high), filed verbatim by the lead from logs/eng_gdnc_d1_r1.log lines 4713-4938. -->

# ENG-GDNC-D1 — RED

The float64 reference, analytic backward, CPU memory measurements, engine census and [design](artifacts/gdnc_d1/DESIGN.md) are written. **Every numerical comparison met its error tolerance.** The registered nonzero requirement and finite-difference floor failed. P0 also lacks the dispatch timestamp.

**4B at 6,000 tokens does not fit in 12 GB** under the design's arithmetic, even with layer replay, selective attention and rank 16. The estimate is 13.679 GiB. The 0.8B estimate under those conditions is 6.296 GiB. Both await device measurement.

No CUDA kernel, build, card measurement, product edit or git write was made.

## Gate results

All receipt paths below are under `artifacts/gdnc_d1/`.

| Gate | Verdict | Evidence |
|---|---|---|
| P0 | INCOMPLETE | [P0.json](artifacts/gdnc_d1/P0.json) — versions, source pins, configs and reader census passed. L59 unavailable. |
| G1a | PASS | [G1.json](artifacts/gdnc_d1/G1.json) — 780 comparisons, maximum relative error 1.710e-14 |
| G1b | PASS | G1.json — 960 comparisons, maximum 1.446e-15 |
| G1c | RED | G1.json — 3,840 comparisons, maximum 1.390e-12, zero numerical failures, 90 nonzero-check failures |
| G1 floor | RED | [FLOOR.json](artifacts/gdnc_d1/FLOOR.json) — 15 failures involving `A_neg` |
| G1d | RED | G1.json — registration fault. All 83,648 diagnostic entry comparisons met their numerical bar. |
| G1e | RED | G1.json — all 167,296 diagnostic entry comparisons met their numerical bar. 36 nonzero-check failures. |
| G1f | PASS | G1.json — zero forbidden direct calls |
| G1 repeat | PASS | G1.json — identical array and row hashes across both runs |
| G2 | PASS | [M1.json](artifacts/gdnc_d1/M1.json) — exact saved-state byte agreement on all eight rows |
| M2 | COMPLETE | [M2_SAVED.json](artifacts/gdnc_d1/M2_SAVED.json) — 247 census sites mapped to 70 operations and helpers |
| G3 | PASS | [G3.json](artifacts/gdnc_d1/G3.json) — 112 cells and eight verdict lines checked |
| G4 | PASS | [MUTANTS.json](artifacts/gdnc_d1/MUTANTS.json) — five named mutants killed |
| D | PASS | [D.json](artifacts/gdnc_d1/D.json) — eight ordered headings and analytic backward terms checked |
| K9 | PASS | [K9.json](artifacts/gdnc_d1/K9.json) — 29 files observed, zero unexpected paths under the recorded fallback |

### Why G1 is RED

The largest finite-difference step disagreement was **2.532640763774907e-7**, above the registered `1e-7` floor. The largest rounding bound was `7.284728307693228e-9`. All 15 offending rows involved `A_neg` across the recurrent and chunked layouts.

The worst diagnostic finite-difference error consumed approximately 4.3% of its permitted entrywise tolerance. The registered floor still takes precedence.

The nonzero failures have an exact mathematical explanation. With `L=1` and zero initial state, the decay multiplies zero. Consequently, the derivatives with respect to `a`, `A_neg` and `dt_bias` are identically zero. Every observed nonzero failure was confined to those inputs and that condition.

Both full test invocations exited with `AssertionError`. The initial receipt is preserved in [G1_initial.json](artifacts/gdnc_d1/G1_initial.json). No acceptance bar was changed.

## Memory measurements

I selected **C=128**. Compared with C=64, it halves the measured boundary storage at both lengths.

The following are one-layer measurements from M1.json. The fp32 columns are half the measured float64 bytes.

| Size | Tokens | C | Saved state, fp32 bytes | Other saved, fp32 bytes | Forward peak, bytes | Backward peak, bytes |
|---|---:|---:|---:|---:|---:|---:|
| 0.8B | 1,000 | 64 | 16,777,216 | 24,704,128 | 110,423,177 | 196,264,300 |
| 0.8B | 1,000 | 128 | 8,388,608 | 24,704,128 | 114,136,295 | 211,545,552 |
| 0.8B | 6,000 | 64 | 98,566,144 | 148,224,128 | 603,067,690 | 1,017,815,917 |
| 0.8B | 6,000 | 128 | 49,283,072 | 148,224,128 | 524,894,067 | 951,283,542 |
| 4B | 1,000 | 64 | 33,554,432 | 33,024,256 | 188,056,078 | 320,457,604 |
| 4B | 1,000 | 128 | 16,777,216 | 33,024,256 | 195,492,378 | 342,769,231 |
| 4B | 6,000 | 64 | 197,132,288 | 198,144,256 | 1,009,492,016 | 1,635,834,090 |
| 4B | 6,000 | 128 | 98,566,144 | 198,144,256 | 853,160,051 | 1,494,536,459 |

The largest observed CPU peak was **1,635,834,090 bytes**.

Across all DeltaNet layers at 6,000 tokens, the C=128 boundary term is 0.826 GiB for 0.8B and 2.203 GiB for 4B. The earlier under-one-GiB estimate applies only to the smaller model's boundary term.

## Memory tables

Source — [MEMORY.json](artifacts/gdnc_d1/MEMORY.json) and [DESIGN.md](artifacts/gdnc_d1/DESIGN.md), section 3.

All values are GiB. D denotes dense composed attention and A denotes `apa_selective_train`. Suffixes 16 and 64 designate assumed LoRA ranks. The last four columns are totals.

For readability, **F** abbreviates the design's “arithmetic (formula)” label and **M** abbreviates “measured (receipt)”. The 4B weight measurement is GRM, mail 20261230-011252.

### 0.8B · keep all

| Tokens | Weights | LoRA16 | LoRA64 | State | Other Δ | Dense | APA | Rest | Work D | Work A | D16 | D64 | A16 | A64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,000 | 0.332 F | 0.221 F | 0.883 F | 0.141 F | 8.480 F | 2.477 F | 1.141 F | 3.606 F | 1.607 F | 1.607 F | 16.864 F | 17.527 F | 15.529 F | 16.191 F |
| 6,000 | 0.332 F | 0.221 F | 0.883 F | 0.826 F | 50.870 F | 52.526 F | 6.848 F | 21.625 F | 7.559 F | 1.646 F | 133.960 F | 134.622 F | 82.368 F | 83.030 F |

1,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

6,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

### 0.8B · layer replay

| Tokens | Weights | LoRA16 | LoRA64 | State | Other Δ | Dense | APA | Rest | Work D | Work A | D16 | D64 | A16 | A64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,000 | 0.332 F | 0.221 F | 0.883 F | 0.000 F | 0.000 F | 0.004 F | 0.000 F | 0.109 F | 1.607 F | 1.607 F | 2.273 F | 2.935 F | 2.269 F | 2.931 F |
| 6,000 | 0.332 F | 0.221 F | 0.883 F | 0.000 F | 0.000 F | 0.134 F | 0.000 F | 0.644 F | 17.189 F | 5.100 F | 18.520 F | 19.182 F | 6.296 F | 6.959 F |

1,000 tokens — fits in 12 GB (arithmetic, to be measured)

6,000 tokens — fits in 12 GB only with A16, A64 (arithmetic, to be measured)

### 4B · keep all

| Tokens | Weights | LoRA16 | LoRA64 | State | Other Δ | Dense | APA | Rest | Work D | Work A | D16 | D64 | A16 | A64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,000 | 2.515 M | 0.544 F | 2.174 F | 0.375 F | 16.495 F | 6.634 F | 3.078 F | 12.210 F | 3.042 F | 3.042 F | 41.814 F | 43.445 F | 38.258 F | 39.889 F |
| 6,000 | 2.515 M | 0.544 F | 2.174 F | 2.203 F | 98.950 F | 140.052 F | 18.468 F | 73.251 F | 14.610 F | 3.137 F | 332.125 F | 333.756 F | 199.067 F | 200.698 F |

1,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

6,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

### 4B · layer replay

| Tokens | Weights | LoRA16 | LoRA64 | State | Other Δ | Dense | APA | Rest | Work D | Work A | D16 | D64 | A16 | A64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1,000 | 2.515 M | 0.544 F | 2.174 F | 0.000 F | 0.000 F | 0.004 F | 0.000 F | 0.345 F | 3.042 F | 3.042 F | 6.449 F | 8.079 F | 6.445 F | 8.076 F |
| 6,000 | 2.515 M | 0.544 F | 2.174 F | 0.000 F | 0.000 F | 0.134 F | 0.000 F | 2.063 F | 34.382 F | 8.558 F | 39.637 F | 41.268 F | 13.679 F | 15.309 F |

1,000 tokens — fits in 12 GB (arithmetic, to be measured)

6,000 tokens — does not fit in 12 GB (arithmetic, to be measured)

### Fit assumptions and limitations

The tables assume fp32 activations, adapters on every linear projection including the head, layer replay where stated, and a vocabulary head processed in 128-token tiles. The current port requires integration work to meet those assumptions.

The existing full-sequence vocabulary output and its gradient alone require 11,919,360,000 bytes at 6,000 tokens, from `8 × L × vocab_size`. With those full arrays, even the smaller replay case exceeds 12 GB.

Allocator fragmentation, external allocations and library-private workspace remain unmeasured. The current worst stated consumer length is 6,000 tokens.

## Mutants

[MUTANTS.json](artifacts/gdnc_d1/MUTANTS.json) records the clean baselines, patches and individual outcomes.

| Mutant | Killing row | Observed failure | Verdict |
|---|---|---:|---|
| mR1 — missing decay | G1b, L=17, C=4 | 1.669 relative error | KILLED |
| mR2 — missing beta derivative | G1d, `b` | 602,444× allowed error | KILLED |
| mR3 — exit instead of entry | G1c, L=33, C=16 | 0.209 relative error | KILLED |
| mR4 — missing norm projection | G1d, `q`, `k` | 68,345× and 197,517× allowed error | KILLED |
| mR5 — lost partial chunk | G1b, L=17, C=16 | 0.283 relative error | KILLED |

Each targeted clean numerical row passed before loading its mutant. The global G1 registration fault remains RED.

## First card measurement

[DESIGN.md §4](artifacts/gdnc_d1/DESIGN.md) specifies the allocation and forward probe before implementing the backward kernel.

It uses the existing ENG-DNPF1 forward, reserves the measured boundary inventory and proposed backward buffers, and measures engine-pool high-water marks at both sizes, both lengths and both chunk lengths. The probe checks the core saved arrays against M1 within five percent, then checks the full modeled inventory against the relevant unrounded table total and device capacity.

The design also specifies the residual measurement, proposed fp32 tolerances, kernel launch grids and resource budgets.

### Serving-route number

pending GRM; the lead fills this in

## Deviations

- **P0/L59.** The dispatch log matched the prohibited-file filter. I left it unopened. The order commit and timestamp are recorded in P0.json. The shim start stamp remains unavailable.
- **G1a.** The base `cases()` returns 78 cases. The order states 74. I ran all 78 on every outer seed, preserving the base's fixed internal draws.
- **G1 registration.** The floor and mathematically unavoidable zero-gradient failures remain recorded. The second full invocation added diagnostic reporting after the floor fault, preserved the initial receipt and required identical floor bytes.
- **G4 scratch.** The configured temporary filesystem had 14 GB available, below the 25 GB clone floor. I used the worktree scratch fallback and retained the copies.
- **Screening slip.** The first mutation runner contained the literal screening expression and failed its own pre-execution filter. I moved it unopened to `scratch/gdnc_d1/screened_unrun.py`. The replacement received the expression from the shell. The screened file was excluded from hashing.
- **G3.** The first run failed on JSON column ordering. I preserved `G3_initial.json`, corrected generator ordering and reran the unchanged checker successfully.

Full execution record — [LEDGER.md](artifacts/gdnc_d1/LEDGER.md).

## Files written

Observed inventory — [WRITE_LIST.txt](artifacts/gdnc_d1/WRITE_LIST.txt). All listed checksums in [SHA256SUMS](artifacts/gdnc_d1/SHA256SUMS) verified successfully.

**Reference and tests**

- `tensor_cuda/tests/gdnc_reference.py`
- `tensor_cuda/tests/test_gdnc_reference.py`

**Scripts**

- `scripts/gdnc_d1_census.py`
- `scripts/gdnc_d1_check.py`
- `scripts/gdnc_d1_memory.py`
- `scripts/gdnc_d1_mutants.py`
- `scripts/gdnc_d1_tables.py`

**Under `artifacts/gdnc_d1/`**

- `DESIGN.md`
- `LEDGER.md`
- `P0.json`
- `FLOOR.json`
- `G1_initial.json`
- `G1.json`
- `M1.json`
- `M2_SAVED.json`
- `MEMORY.json`
- `G3_initial.json`
- `G3.json`
- `MUTANTS.json`
- `D.json`
- `K9.json`
- `WRITE_LIST.txt`
- `SHA256SUMS`

**Retained scratch**

- `scratch/gdnc_d1/mR1/gdnc_reference.py`
- `scratch/gdnc_d1/mR2/gdnc_reference.py`
- `scratch/gdnc_d1/mR3/gdnc_reference.py`
- `scratch/gdnc_d1/mR4/gdnc_reference.py`
- `scratch/gdnc_d1/mR5/gdnc_reference.py`
- `scratch/gdnc_d1/screened_unrun.py`

## Changelog

**2026-12-30 · ENG-GDNC-D1 · commit pending lead filing**

Added NumPy float64 recurrent and chunked Gated DeltaNet forward and analytic backward references, registered numerical and mutation tests, CPU saved-array measurements, engine backward storage census and a two-size training memory design. Recorded the finite-difference registration fault, structural zero-gradient conflict, proposed kernel budgets and first device measurement required before implementation.

## Prior art

Unverified — lead to check. Search by the following titles and project names.

- Yang, Kautz and Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule* (2024) — decay-first recurrence.
- Yang, Wang, Zhang, Shen and Kim, *Parallelizing Linear Transformers with the Delta Rule over Sequence Length* (2024) — WY chunking.
- flash-linear-attention (2024) — chunked kernel precedent, by name only.
- Chen, Xu, Zhang and Guestrin, *Training Deep Nets with Sublinear Memory Cost* (2016) — boundary checkpointing and replay.
- Hu et al., *LoRA* (2021), and Loshchilov and Hutter, *Decoupled Weight Decay Regularization* (2017) — adapter and optimizer storage.
- DeMillo, Lipton and Sayward (1978) — mutation testing. Newton and Gregory, classical finite differences — numerical derivative checks.
- NVIDIA Ada tuning guide (2022) — resource terminology.
- ENG-DNPF1 and ARMA-CENSUS1 (2026) — engine conventions and call-site inventory.

The gated triangular formulation, independently derived reverse pass, NumPy implementation, batched perturbation checks, storage accounting and proposed launch and memory budgets are local work. No outside implementation was copied.

**Final disposition — RED.** The functional design and CPU evidence are available for review. The registration faults, missing dispatch stamp, device fit and serving evaluation remain open.

