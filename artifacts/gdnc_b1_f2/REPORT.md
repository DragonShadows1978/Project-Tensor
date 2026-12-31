# ENG-GDNC-B1-F2 — CPU gates PASS, GPU lines staged

R1–R4 are implemented. P0, K1, T1, D1, S1 and K9 pass. All eight GPU lines passed preflight and returned dry-run rc 78. The combined minimum card budget is **18 minutes 30 seconds**.

**Device validation remains pending.** No GPU work, installation, promotion or git writes were performed.

All receipt paths below are relative to `artifacts/gdnc_b1_f2/` unless otherwise indicated.

## Gate verdicts

| Gate | Verdict | Receipt |
|---|---|---|
| P0 | PASS | `P0.json` |
| K1 | PASS, four modules verified | `K1.json`, `BUILD_*.json` |
| T1 | PASS, 27 tests | `T1.json` |
| D1 | PASS, seven doubles, zero nulls | `DOUBLES.json` |
| S1 | PASS, zero baseline differences | `S1.json`, `S1_B.json`, `S1_E2.json` |
| Verdict fixtures | PASS, 24 constructed cases | `VERDICT_FIXTURES.json` |
| Host preparation | PASS, all eight lines | `HOST_PROOF.json` |
| Lease-side replay | PASS, all eight lines | `LEASE_SIDE.json` |
| GPU preflight and dry runs | PASS, eight rc 78 | `GPU_LINES.json`, `DRY_RUNS.json`, `gpu_dry/` |
| K9 | PASS, zero unexpected paths | `K9.json` |

All 73 entries in `SHA256SUMS` verified.

### P0 census

The order commit is `a804796d7`, dated `2026-12-31T05:06:04-05:00`. All four version preflights returned rc 0. The complete commands, relocations and hit locations are in `P0.json`.

| Census | rc | Hits |
|---|---:|---:|
| `s.p`, `s.r`, `s.w` | 0 | 16 |
| D, M, P, scale, residual and launch consumers | 0 | 14 |
| `gdnc_inputs` | 0 | 5 |
| `eng8h_gh0_lint` | 0 | 25 |
| Combined GDNC binding and operation census | 0 | 23 |

Forward and backward replay share `gates`, `factors<false>`, RHS preparation and the forward solve. The backward also consumes the resulting factors through the transpose solve, reverse factors, row reductions, reverse scan and feature/state products.

The GDNC launch-site count remains 15. The existing pin remains 216. R5 required no edit.

### S1 comparison

| Outcome | B | E2 |
|---|---:|---:|
| Passed | 2,511 | 2,538 |
| Failed | 2,449 | 2,449 |
| Errors | 1,477 | 1,477 |
| Skipped | 1,265 | 1,265 |
| Total IDs | 7,702 | 7,729 |

Both pytest processes exited 1. All 7,702 baseline outcomes matched, with 27 registered additions and no retries. The comparison gate passes. The underlying suites retain their matching failures and errors.

## Implementation

### R1 — direct segment sums

Each gate thread owns one column of D. It accumulates the token log-decays in fp64, records `r` at its own token, resets the accumulator, and forms subsequent decays directly from the intervening segment. It writes `w` from the final segment and supplies D to both factor constructions.

This removes subtraction of large cumulative prefixes. No gate is capped or clamped.

For finite, same-sign fp32 log-decays, the ordinary fp64 summation error bound over 128 terms is approximately `1.41e-14` relative before conversion to fp32. The final conversion supplies fp32 rounding at the segment’s own magnitude. This is numerical reasoning, recorded in `CHANGES.json`. Device accuracy awaits G1 and G2.

| Cost | B1 | E2 |
|---|---:|---:|
| Gate registers/thread | 24 | 28 |
| Gate shared bytes, C=128 | 512 | 512 |
| GDNC launch sites | 15 | 15 |
| Forward workspace row vectors | 6 | 5 |
| Backward workspace row vectors | 8 | 7 |

Workspace decreases by 512 bytes per full chunk/head at C=128 and 256 bytes at C=64. The new gate loop performs 16,384 widened additions per full C=128 chunk/head and 4,096 at C=64.

The time cost remains unmeasured. P5 is staged against B1’s recorded medians of 7.14 ms and 29.39 ms.

### R2–R4

- **R2:** The internal input helper checks frozen flags only at forward entry. Backward retains the seven-input check and uses the forward-recorded active slots. Public signatures and forward refusal wording remain unchanged.
- **R3:** `gdnc::run` explicitly calls `guard.restore()` after the launch loops and before returning. T1 checks the success path in source.
- **R4:** The sigmoid derivative uses the complementary sigmoid factor `1.f/(1.f+expf(b))`.

The saved set, defaults, chunk lengths and existing operations remain unchanged.

## Design amendment

Proposed text for `artifacts/gdnc_d1_f1/DESIGN.md`. The design file was left untouched.

### Chunked forward

> Keep p as the mathematical cumulative sum. Evaluate each lower-triangular log-ratio directly as the sum of g from j+1 through i, with the empty segment equal to zero. Evaluate r from the segment beginning at the chunk entry and w from the final row of D. Accumulate these segments in fp64 from fp32 token gates, round each result to fp32 and apply expf. The definitions of M, E, U, P, Y and Sfinal are unchanged.

### The kernels

> Prepare β and g in the gates kernel. Assign each valid column of D to one thread in the head block. Accumulate through the column index to form r, reset the segment sum, and emit the remaining column and w. Form M and P from the stored D. Replay the same preparation in backward. Remove the global prefix vector from scratch. The remaining products, solves, reductions and state transfers retain their fp32 arithmetic.

## Mutants

D1 measures the registered float64 fault doubles. Ratios are whole-tensor error divided by the corresponding tolerance. All null ratios were zero.

| Mutant | Fault | Case, L, seed | Tensor | Ratio |
|---|---|---|---|---:|
| mK1 | Include diagonal in M | 1, 2, 0 | out | 679.71 |
| mK2 | Clear boundary adjoint | 3, 129, 0 | dv | 212.46 |
| mK3 | Modulo key grouping | 4, 1, 0 | out | 4,509.31 |
| mK4 | Omit sigmoid chain | 0, 7, 0 | db | 1,511.86 |
| mK5 | Use forward adjoint solve | 1, 7, 0 | dv | 339.86 |
| mK6 | Save exit in place of entry | 3, 257, 0 | dk | 155.22 |
| mK7 | Restore single fp32 prefix | X1, 128, 0 | out | 83.50 |

The six F1 targets remain unchanged. X1’s output had the largest mK7 ratio. Patch and reference locations are recorded per mutant in `MUTANTS.json` and `DOUBLES.json`.

All seven device kills, markers and unset-control comparisons remain pending. The runner requires both G12 lines to pass before M.

## Builds

### Module SHA-256

| Build | SHA-256 |
|---|---|
| B | `b21859aeb1cc1e6a1c96fd230bbd9fa5daf9ad115fce7069d5496745e7fb3476` |
| E2 | `de979b2475d2b72a74ae6a4d4767418029f6dfa0f5750955a99bb7808cf8f3bb` |
| E2_64 | `fc6d80a229f7d520747c0ca7041274d2d21e99a1f57cda3e5c0f82959fa38293` |
| M2 | `7069243f5e165e00f70b9e2a615353e71506f8655a2325f6389a02ed77cc1908` |

B was reused read-only. Each build has a 49-file source map. E2 and E2_64 match across the three source trees. M2 differs only in its isolated `kernels.cu`.

### Compiler resources

Each cell gives registers per thread and static shared bytes. B predates these kernels.

| Kernel | E2 | E2_64 | M2 |
|---|---:|---:|---:|
| prepare | 40 / 0 | 40 / 0 | 40 / 0 |
| gates | 28 / 512 | 28 / 256 | 28 / 512 |
| product | 40 / 4,096 | 40 / 4,096 | 40 / 4,096 |
| factors forward | 28 / 0 | 28 / 0 | 25 / 0 |
| factors reverse | 28 / 0 | 28 / 0 | 28 / 0 |
| features RHS | 24 / 0 | 24 / 0 | 24 / 0 |
| features Readout | 26 / 0 | 26 / 0 | 24 / 0 |
| features Adjoint | 16 / 0 | 16 / 0 | 16 / 0 |
| features Value | 26 / 0 | 26 / 0 | 26 / 0 |
| solve | 40 / 3,136 | 40 / 3,136 | 40 / 3,136 |
| reduce_rows | 40 / 0 | 40 / 0 | 40 / 0 |
| reverse_scan | 40 / 0 | 40 / 0 | 40 / 0 |
| chain | 24 / 0 | 24 / 0 | 24 / 0 |
| pull_norm | 40 / 0 | 40 / 0 | 40 / 0 |

Every listed entry kernel reports zero stack and spill bytes. The separate `sum128` device helper reports an 8-byte stack frame, 8-byte spill stores and 8-byte spill loads in all three builds.

Receipts are `CHANGES.json`, the build records and `gdnc_b1f2_*_ptxas.txt`.

## GPU staging

The final manifest is `GPU_LINES.json`. Each entry contains the exact forge argv, lead invocation, verdict invocation and module pins.

| Line | Host seconds | Minimum | Inner timeout | Dry rc |
|---|---:|---:|---:|---:|
| G12_128 | 69.173 | 210 s | 200 s | 78 |
| G12_64 | 55.027 | 180 s | 170 s | 78 |
| G3 | 20.887 | 120 s | 110 s | 78 |
| G4 | 18.841 | 120 s | 110 s | 78 |
| G7 | 17.652 | 120 s | 110 s | 78 |
| S2 | 15.673 | 120 s | 110 s | 78 |
| P5 | 15.937 | 120 s | 110 s | 78 |
| M | 17.647 | 120 s | 110 s | 78 |
| **Total** | | **1,110 s** | **1,030 s** | |

Every line uses `--max 600 --margin 120`.

- G12_128 contains 350 rows. G12_64 contains 300.
- The union contains 375 geometries, including 26 new strong-gate rows.
- New reference arrays occupy 386,637,084 bytes.
- Every host and lease-side proof prepared the full geometry union.
- Maximum measured host peak bound was 2,110,382,080 bytes.
- G4 includes the unflipped null pair followed by the two flag changes, with the registered G2 fallback.
- P5 retains the quiet-load check and records both B1 medians alongside the eventual E2 results.

The lease-side checks used absent device nodes and CPU tensors. The verdict fixtures used constructed returns at the three registered sizes.

**G1, G2, G3, G4, G7, S2, P5 and M are staged only.** Device accuracy, memory, autograd, existing-operation parity, mutant kills and timing remain unverified.

## Deviations and retained failures

- Initial rules-only inspection found visibility unset. Subsequent shells explicitly used `CUDA_VISIBLE_DEVICES=99`.
- An argumentless build-script invocation raised `TypeError: build() missing 1 required positional argument: 'arm'` before entering a build.
- `T1_r1.json` retains `AssertionError: assert 3 == 1`. The guard test counted two lambda returns.
- `T1_r2.json` retains `assert 3 == 2`. The corrected recognizer also matched the matrix-product lambda. Restricting it to single-return lambdas resolved the issue. The fresh third run passed all 27 tests.
- The first G4 verdict fixture raised `NameError: name 'n' is not defined`. I corrected the length lookup and repeated staging, host measurement, dry runs and fixtures. Superseded receipts remain in `first_stage/`.

No existing assertion was weakened. The two restricted binding ranges and other closed code were kept out of context. Binding changes used a programmatic edit with line and structure checks.

No failed device restore was exercised. No engine integration, tuning quality, device-fit or performance claim follows from this work.

## Files written

The exhaustive observed worktree inventory is `K9.json`, including ignored receipts. It contains 74 authorized paths, 68 pre-existing exceptions and zero unexpected paths.

**Product and test**

- `tensor_cuda/src/kernels.cu`
- `tensor_cuda/src/bindings.cpp`
- `tensor_cuda/tests/test_gdnc_b1f2_guard.py`

**Scripts**, under `scripts/` with prefix `gdnc_b1f2_`

- `build.py`, `core.py`, `double.py`, `reference.py`, `suite.py`
- `gpu_line.py`, `gpu_rows.py`, `gpu_step.py`, `gpu_verdict.py`
- `mutate.py`, `proof.py`

**Receipts**, under `artifacts/gdnc_b1_f2/`

- `P0.json`, `K1.json`, `K9.json`, `CHANGES.json`, `EXPECTED_CHANGES.json`
- `BUILD_{B,E2,E2_64,M2}.json`
- `gdnc_b1f2_{E2,E2_64,M2}_ptxas.txt`
- `T1.json`, `T1_r1.json`, `T1_r2.json`
- `S1.json`, `S1_B.json`, `S1_E2.json`, `SUITE_DROP.json`
- `TREE_{B,E2,E2g,E2t,E2t2,E2t3,ref}.json`
- `REFERENCES.json`, `DOUBLES.json`, `MUTANTS.json`
- `GPU_LINES.json`, `DRY_RUNS.json`, `HOST_PROOF.json`, `LEASE_SIDE.json`, `VERDICT_FIXTURES.json`
- `gpu_dry/{G12_128,G12_64,G3,G4,G7,S2,P5,M}.json`
- `first_stage/{DRY_RUNS,GPU_LINES,HOST_PROOF,TREE_E2g,VERDICT_FIXTURES}.json` and its eight `gpu_dry/` receipts
- `FLOORS.jsonl`, `L08.diff`, `LEDGER.md`, `SCRATCH.txt.gz`, `SHA256SUMS`

The artifact directory occupies 3,483,755 bytes. `SCRATCH.txt.gz` lists all 21,608 retained scratch files under the designated `$TMPDIR`, including builds, reference arrays, proof outputs, suite logs and the staged S2 archive.

Unpacked tars and completed suite copies were dropped under the order’s scratch exception. Nothing was moved to `DELETE_ME`.

## Changelog

**2026-12-31 · ENG-GDNC-B1-F2 · commit pending lead filing**

Changed chunked Gated DeltaNet training to evaluate within-chunk log-decays using widened segment sums in forward and backward replay, following the review’s precision finding. Restricted frozen gate-projection checks to forward entry, added explicit success-path device restoration, and evaluated the sigmoid derivative using its complementary factor. Retained signatures, saved operands, chunk defaults and launch count. Added the source guard check, strong-gate reference rows, flag-change autograd checks and the seventh mutation.

## Prior art

**Unverified — lead to check.** No network access was used.

- **Higham (1993), *The Accuracy of Floating Point Summation*.** Recursive summation and its error bound. The local implementation assigns independent widened segment accumulators to decay columns. Search `Higham 1993 accuracy floating point summation`.
- **ENG-GDNC-B1-REV1 (2026).** The review proposed direct segment sums. F2 supplies the column loop, workspace reduction and shared replay implementation.
- **Gated Delta Networks (2024)** and **Parallelizing Linear Transformers with the Delta Rule over Sequence Length (2024)**. Inherited recurrence and chunked WY equations. The existing B1 citations remain in place.
- **ENG-GDNC-D1/D1-F1 and B1 (2026).** Inherited analytic adjoint, replay, panel solves, tiling, reference draws and acceptance metrics.
- **DeMillo, Lipton and Sayward (1978), mutation testing.** Inherited seeded-fault methodology, with B1-F1’s tensor selection and the registered F2 prefix fault. Search `mutation testing 1978`.
- **Engine `fill_` and B1-REV1 (2026).** Existing device-restoration precedent and frozen-slot ruling. No prior art known to me for the particular source recognizer.

**Stop condition reached.** The CPU work and staging are complete. The lead owns the card run and report filing.
