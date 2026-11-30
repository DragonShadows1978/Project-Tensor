# APA-DS1PORT-D report

**RED for direct application.** The pristine production export at `7a21f68e` compiled and linked with exit 0. The DS1 patch failed with exit 1 in both dry and actual runs. The hunk map, contract design, caller census and draft registration are complete. The port and its GPU gates remain unscored.

## W1. Hunk map

**49 hunks across 11 files. Applies 22, conflicts 19, present 8, obsolete 0.** L99 matched +381/−110, merge base `fd32b6dc5`, and 17 packed source files on main, eight touched by DS1. Source and history are pinned in HUNK_MAP.json. Every conflict is listed below. Line numbers mark the start of the mapped context.

| File | Hunk | DS1 line → main line | Main commit |
|---|---:|---|---|
| `eb3.cuh` | 5 | 326 → 413 | `a2182a4e` |
| `eb3.cuh` | 9 | 750 → 910 | `a2182a4e` |
| `eb3.cuh` | 10 | 762 → 922 | `a2182a4e` |
| `eb3.cuh` | 15 | 876 → 1058 | `a2182a4e` |
| `eb4.cuh` | 4 | 272 → 266 | `a2182a4e` |
| `eb4.cuh` | 8 | 677 → 679 | `a2182a4e` |
| `eb4.cuh` | 9 | 690 → 692 | `a2182a4e` |
| `eb4.cuh` | 12 | 790 → 803 | `a2182a4e` |
| `packed.cuh` | 1 | 28 → 114 | `4e731153` |
| `packed_launcher.cuh` | 2 | 59 → 5 | `a2182a4e` |
| `packed_launcher.cuh` | 3 | 85 → 36 | `a2182a4e` |
| `bindings.cpp` | 1 | 988 → 2992 | `a2182a4e` |
| `bindings.cpp` | 3 | 1024 → 3038 | `4e731153` |
| `bindings.cpp` | 4 | 1034 → 3067 | `a2182a4e` |
| `bindings.cpp` | 5 | 1061 → 3098 | `a2182a4e` |
| `__init__.py` | 3 | 1373 → 1695 | `a2182a4e` |
| `__init__.py` | 4 | 1451 → 1769 | `a2182a4e` |
| `__init__.py` | 5 | 1467 → 1781 | `a2182a4e` |
| `__init__.py` | 6 | 1486 → 1798 | `a2182a4e` |

## W2. Contract meeting points

- **ENG5 host boundary.** DS1's early `valid_rows` refusal and main's existing rank-four host or malformed-operand diagnostic cannot both be first. Main already has packed operand refusals. This pin carries ENG5-S's nine returned-status checks while the separate general ENG5 host-guard lane is absent. The status checks and ENG3's CPU-only paths can coexist with host-only pitch validation.
- **P1-S3 tickets.** Per-device tickets, the submit lock and ordered in-place cache reuse can coexist on each operand device's legacy default stream with one serialized producer per cache. DS1's process-global ownership cannot replace main's. The lock covers EB3/EB4 ticket submissions. The cache writer and Python prefix publication are outside it. `valid_rows` asserts enqueue order and supplies no completion fence.
- **PF2 non-finite decode.** Changing K addressing can preserve the canonical quiet-NaN norm and score clause. Substituting DS1's whole prepare body would lose main's canonical norm bits, including finite K with an overflowing squared norm.
- **BWD and launcher checks.** Checked pitch/offset arithmetic can coexist with BWD's operand and cache-write checks. DS1's launcher prologue cannot replace main's existing named extent, capacity, grid and narrowing guards wholesale.
- **P1 exact-K and compact API.** Main binds source object, revision and generation and infers visibility from shape. A pitched cache can be larger than its visible prefix. The binding transition needs a lead ruling. The unconditional DS1 `valid_rows` requirement, its `row` carry default and its older EB2b signature conflict with main's compact contract. Main's public governor uses compact SPQ4 r2 at decode. Same-arm EB3/EB4 comparisons are required to establish DS1's pitch effect.

## W3. Caller census

**51 product call edges** (35 C++/CUDA and 16 Python), **41 existing test call edges, 90 validation-script call edges and 0 direct sites in the three consumer roots**. Another 24 C++ kernel-address references are recorded separately. Under ruling 2, existing compact caller signatures and outcomes must remain usable. Thirteen internal launches or prefetch calls require coordinated pitch forwarding.

A literal DS1 guard would break the production governor's raw `packed_run` call at `apa_packed.py:547`, and the native hook calls at `bindings.cpp:3007–3008`. It would change outcomes for raw append/decode probes and exact-tie tests that omit rows. A literal Python transplant would drop exact-K checks and change implicit carry and EB2b keyword handling. CALLERS.json flags **16 product, 21 test and 74 validation-script edges** with those compatibility risks, including forwarding paths and existing negative probes. These are source findings. No caller breaks were executed.

## W4. Trial apply and compile

| Step | Exit | Evidence |
|---|---:|---|
| Archive and extract main | 0 | `logs/apa_ds1port_patch_dry.log` |
| Patch dry run | 1 | 22 exact successes, 4 fuzzy successes, 20 failures, 3 ignored |
| Pristine main configure | 0 | `logs/apa_ds1port_compile_main.log` |
| Pristine main compile/link | 0 | CUDA 12.6.85, Release, sm_89, `-j4`. Module SHA-256 `d09f7a976d7c5453fcee0a9e8cc15f38316d9624ab57fbaa6b191f91af9c9522` |
| Actual patch | 1 | Same 49 hunk outcomes. `logs/apa_ds1port_patch_actual.log` |
| Patched compile | NOT RUN | Clean application was required |

One fuzzy hunk put the constructor's `capacity = _apa_ds1_integer(...)` line inside `append`, where `capacity` is undefined. The scratch tree preserves that result and the patch rejects.

## W5. Draft gate list

- G0. Scope, reproducible B/P and hooks builds, provenance and exact staged dry-runs.
- G1. Build B vs Build P compact-default bitwise and refusal identity.
- G2. Original DS1 and A6 distinct-capacity identity, plus MD1–MD5 killed by comparison.
- G3. A6/A7/A7b `valid_rows`, capacity, ordering, operand and P1-S3 ticket checks.
- G4. 25 same-arm model-logit records, B compact vs P pitched, bitwise.
- G5. Zero K/V/VI/VS prefix bytes per measured decode step with a positive control.
- G6. Whole-model SP/FLASH latency on the five DS1 cells, upper one-sided 95% bound <2.0× per cell, report ≤1.10× and SP-tk8 timings.
- G7. ENG5-S status checks, inherited packed host refusals and ENG3 CPU paths.
- G8. Production suite parity per ID on CPU and GPU.

## Deviations

The early progress update counted 18 rejections. Both full GNU patch receipts record 20. A scratch assertion initially assumed 48 hunks, and a helper-edit command failed Python quoting before writing. Both were corrected and rerun. A searched A5 report path was absent. The design uses the actual A5 runner and staged lines plus the A6/A7 receipts. The authorized compile used the cached pybind11 2.12.0 dependency read-only and explicitly selected the production port's CUDA 12.6 compiler. No GPU command, git write, repository product edit, manual deletion or file move occurred.

## Files written

- `artifacts/apa_ds1port/{INSTRUMENTS.log,HUNK_MAP.json,CONTRACTS.md,CALLERS.json,REGISTRATION_DRAFT.md,LEDGER.md,REPORT.md}`
- `logs/apa_ds1port_{preflight,patch_dry,compile_main,patch_actual,consumers,scratch_files}.log`
- Scratch left in `/tmp/ds1port_tree/`, `/tmp/ds1port_build/` and `/tmp/ds1port_scratch/`. The scratch file manifest lists every retained archive, build, patch and analysis file.

## Prior art

BLAS leading dimensions (Dongarra et al., 1988/1990, LAPACK 1992), NumPy strides (Harris et al., 2020), cuBLAS leading dimensions (CUDA 12.6, 2024), and vLLM PagedAttention (Kwon et al., 2023) are precedents for separating logical length from physical layout. The port maps that existing DS1 convention into main. CUDA legacy stream ordering and C++ RAII are inherited from P1-S3. DeMillo et al. (1978) is the mutation-testing precedent. Efron and Tibshirani (1993) is the draft's paired-block percentile bootstrap precedent. Python difflib's Ratcliff and Obershelp (1988) adaptation helped align candidate context before checking the pinned lines. Unverified — lead to check: BLAS leading dimension, NumPy strides, vLLM PagedAttention, CUDA legacy default stream, DeMillo mutation testing, paired bootstrap ratio of means, Ratcliff Obershelp gestalt pattern matching. No prior art known to me for this exact port census.
