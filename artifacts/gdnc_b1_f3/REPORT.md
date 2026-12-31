# ENG-GDNC-B1-F3 — CPU PASS, GPU staged

Both production fixes are implemented. P0, K1, T1, D1, S1 and K9 passed. All eight GPU lines passed preflight, dry run and CPU-side lease replay.

**No GPU work was run.** Device accuracy, mutant kills, memory, autograd, compatibility and timing remain for the lead.

Order commit `7a0a0c23bfa872bdc879581eca1b0e0a42b44ce5`. Implementation uncommitted.

All receipt paths below are relative to `artifacts/gdnc_b1_f3/` unless otherwise specified.

## 1. Gate verdicts

| Gate | Verdict | Evidence |
|---|---|---|
| P0 | PASS | `P0.json` |
| K1 | PASS | `K1.json`, `BUILD_*.json`, compiler reports |
| T1 | PASS — 28 tests | `T1.json` |
| D1 | PASS — 8 selected faults, all nulls zero | `DOUBLES.json`, `MUTANTS.json` |
| S1 | PASS — zero baseline ID differences | `S1.json`, `S1_B.json`, `S1_E3.json` |
| Host preparation | PASS — 407 geometries per line | `HOST_PROOF.json` |
| Lease-side replay | PASS — 8 lines | `LEASE_SIDE.json` |
| Verdict fixtures | PASS — 32 constructed cases and perturbations | `VERDICT_FIXTURES.json` |
| Dry runs | PASS — 8 exits of 78 | `DRY_RUNS.json`, `gpu_dry/` |
| K9 | PASS — zero unexpected paths | `K9.json` |
| G1, G2, G3, G4, G7, S2, P5, M | STAGED | `GPU_LINES.json` |

`SHA256SUMS` verified successfully. `git diff --check` passed.

### S1 qualification

Both complete CPU suite processes returned pytest exit 1. The registered comparison passed.

| Outcome | B | E3 |
|---|---:|---:|
| Passed | 2,511 | 2,539 |
| Failed | 2,449 | 2,449 |
| Error | 1,477 | 1,477 |
| Skipped | 1,265 | 1,265 |
| Total | 7,702 | 7,730 |

All 7,702 baseline IDs retained their outcomes. The 28 registered additions passed. No retry was needed.

The underlying suite failures remain. The S1 verdict establishes outcome preservation under CPU visibility 99.

## 2. Production fixes

### R1 — scratch lifetime

`tensor_cuda/src/kernels.cu:10212–10334`

The launcher now places `carry` and `workspace` inside a scope ending immediately before `guard.restore()`.

| Local ownership | Treatment |
|---|---|
| `result` | Returned outputs, gradients and optional saved bank |
| `carry` | Scoped temporary, destroyed before restoration |
| `workspace` | Scoped temporary, destroyed before restoration |
| Input aliases, pointer lists, chunk and plane views | Non-owning |

The error path retains normal reverse destruction order. No additional allocation, launch or synchronization was introduced.

The new source test checks the declaration census, allocation census, nested scopes and restore position. The original F2 guard test passes unchanged.

**Not claimed fixed by device observation:** the two-GPU pooled release path. T1 establishes the requested source-level lifetime ordering.

### R2 — gate adjoint precision

`tensor_cuda/src/kernels.cu:9912–9934,10096–10145,10234–10240`

- Generalized `sum128` to preserve its input accumulation type.
- Widened `dp`, `tail`, endpoint subtraction, terminal state-dot accumulation and the reverse running sum to fp64.
- Retained fp32 pair products and `dRatio` storage.
- Stored `dp` and `tail` as two fp64 vectors at the aligned workspace base.
- Converted the completed gate adjoint to fp32 before the existing sigmoid chain.
- Retained fp32 `db` accumulation and F2's segment computation.

The launch census remains **15 sites**. R3 required no pin edit.

### Cost

For `c = min(C,L)` and `d = max(K,V)`, backward workspace per batch head is now

```text
4 × (10c² + 10cd + 9c) bytes
```

F2 used `7c` in the final term.

| Chunk capacity | Additional bytes per batch head |
|---|---:|
| 64 | 512 |
| 128 | 1,024 |

Forward workspace, carry and the saved set are unchanged.

Both affected kernels retain 40 registers per thread and zero reported entry-kernel spills. Runtime cost is pending P5. The registered B1 comparison medians are 7.14 ms at L=386 and 29.39 ms at L=2,400, from `artifacts/gdnc_b1/gpu_run1/RESULTS.md:20`.

Evidence is in `CHANGES.json` and the compiler reports.

### Proposed design amendment

> Evaluate the gate adjoint with fp32 pair terms and widened accumulation. Form the row-minus-column endpoint contributions, entry-state contributions and tail contributions in fp64 accumulation. Retain both endpoint and tail vectors in fp64 through the reverse running sum. Convert the completed gate adjoint to fp32 for the existing gate derivative chain. Other gradient reductions retain their specified arithmetic. Reserve two additional fp32 words per valid scratch row and batch head relative to F2. The forward and replay segment computation remains unchanged.

The design document was left untouched.

## 3. Builds

Every build record contains the module SHA-256 and the three required source-tree maps. The E3 and E3_64 maps match. M3 differs from E3 only in its scratch `kernels.cu`.

| Build | Module SHA-256 |
|---|---|
| B | `b21859aeb1cc1e6a1c96fd230bbd9fa5daf9ad115fce7069d5496745e7fb3476` |
| E3 | `93e3d27ce7b792fc75e535b1b32ac43868d534ae7e83e8df9b16fd81a5da6d9f` |
| E3_64 | `9a983ab9bc45dceba8c97d0ea071f6524ac8c87dff4f125784f42876fb0e644d` |
| M3 | `9bcf988121f2f05a8e69fdda0054edb0f7759d38e05ca1d2a29cdb5bd1686372` |

B was reused read-only. The other builds used isolated archives with the registered overlays, CUDA 12.6 and architecture 89.

### Compiler resources

Registers per thread, compiler-reported static shared memory in bytes, and barriers per entry.

| Kernel | E3 regs | E3_64 regs | M3 regs | Shared bytes | Barriers |
|---|---:|---:|---:|---:|---:|
| `prepare` | 40 | 40 | 40 | 0 | 1 |
| `gates` | 28 | 28 | 28 | 512 / 256 / 512 | 1 |
| `product` | 40 | 40 | 40 | 4,096 | 1 |
| `solve` | 40 | 40 | 40 | 3,136 | 1 |
| `factors<false>` | 28 | 28 | 25 | 0 | 0 |
| `factors<true>` | 28 | 28 | 28 | 0 | 0 |
| `features<RHS>` | 24 | 24 | 24 | 0 | 0 |
| `features<Readout>` | 26 | 26 | 24 | 0 | 0 |
| `features<Adjoint>` | 16 | 16 | 16 | 0 | 0 |
| `features<Value>` | 26 | 26 | 26 | 0 | 0 |
| `reduce_rows` | 40 | 40 | 40 | 0 | 1 |
| `reverse_scan` | 40 | 40 | 40 | 0 | 1 |
| `chain` | 24 | 24 | 24 | 0 | 0 |
| `pull_norm` | 40 | 40 | 40 | 0 | 1 |
| `reduce_rows32` | — | — | 40 | 0 | 1 |
| `reverse_scan32` | — | — | 40 | 0 | 1 |

All listed entries report zero stack frame, spill stores and spill loads. Constant memory is 736 bytes per entry except `product` at 448 and `solve` at 377.

Full records are in `CHANGES.json`, `BUILD_E3.json`, `BUILD_E3_64.json`, `BUILD_M3.json` and the three `*_ptxas.txt` files.

## 4. Mutant table

D1 ratios are the whole-tensor normalized error divided by that tensor's registered bar. Each selected case uses seed 0.

| Fault | Registered fault | Shape index | L | Tensor | Ratio |
|---|---|---:|---:|---|---:|
| mK1 | Diagonal included in M | 1 | 2 | out | 679.7141 |
| mK2 | Clear boundary G | 3 | 129 | dv | 212.4639 |
| mK3 | Modulo key grouping | 4 | 1 | out | 4,509.3054 |
| mK4 | Omit sigmoid chain | 0 | 7 | db | 1,511.8583 |
| mK5 | Forward solve for adjoint | 1 | 7 | dv | 339.8596 |
| mK6 | Overwrite entry states | 3 | 257 | dk | 155.2186 |
| mK7 | fp32 prefix differences | 5, X1 | 128 | out | 83.5014 |
| mK8 | fp32 gate reductions and scan | 12, Y2 | 257 | da | 12.5574 |

mK1 through mK7 retained F2's rows and tensors.

**mK8 selected the first qualifying row.** The ordered search produced the following `da` ratios.

| Grid | L | Seed | Ratio |
|---|---:|---:|---:|
| Y1 | 128 | 0 | 0.9288 |
| Y1 | 128 | 1 | 1.9299 |
| Y1 | 257 | 0 | 0.2377 |
| Y1 | 257 | 1 | 0.6897 |
| Y2 | 128 | 0 | 3.1564 |
| Y2 | 128 | 1 | 7.8351 |
| Y2 | 257 | 0 | **12.5574** |

The factor-three fallback was unused. Every null double produced zero.

The mK8 double follows the per-lane subtraction, shuffle reduction tree, tail adjustment and descending scan. Its surrounding reference factors, solves, matrix products and final chain remain float64. It does not reproduce device FMA contraction, device exponentiation, underflow behavior or intermediate fp32 product rounding.

`DOUBLES.json` records the command-generated date, per-case ratios and source locations. `MUTANTS.json` records each patch, reference location, target and required marker.

**Device kills remain unmeasured.** M3 carries the mutations exclusively in its scratch archive. The staged M line requires both G12 verdicts and the unset-variable control comparison.

## 5. GPU handoff

The authoritative commands, sealed arguments, lead invocations and verdict commands are in `GPU_LINES.json`.

| Line | CPU preparation | Minimum | Inner timeout | Dry rc |
|---|---:|---:|---:|---:|
| G12_128 | 76.595 s | 240 s | 230 s | 78 |
| G12_64 | 56.917 s | 180 s | 170 s | 78 |
| G3 | 21.952 s | 120 s | 110 s | 78 |
| G4 | 17.048 s | 120 s | 110 s | 78 |
| G7 | 20.214 s | 120 s | 110 s | 78 |
| S2 | 19.405 s | 120 s | 110 s | 78 |
| P5 | 19.835 s | 120 s | 110 s | 78 |
| M | 23.196 s | 120 s | 110 s | 78 |

Every line has `--max 600` and margin 120.

- **Total minimum budget:** 1,140 seconds, or 19 minutes.
- **Total inner timeouts:** 1,060 seconds.
- **Largest host memory bound:** 2,110,693,376 bytes.
- **G12 coverage:** 382 rows at C=128 and 332 at C=64.
- **Reference union:** 407 cases, including 32 new Y cases.
- **New reference storage:** 4,892,608 bytes.

The new references were generated from seeded fp32 inputs widened to float64 through the CPU recurrence. Earlier caches were verified read-only.

Both the timing preparation and sealed lease-side replay exercised every G1 geometry on every line. Verdict fixtures covered the smallest shape at L=1, X1 and Y1 at L=128, and the 4B shape at L=6,000.

The lead should use each manifest entry's `lead` command followed by its `verdict` command. M requires both G12 lines to pass. P5 retains the registered quiet-load rule.

## 6. Deviations and limits

- A post-K1 reporting command initially stopped with `AssertionError` at inline line 34. It assumed every historical F2 function report described a spill-free entry kernel. F2 separately reported `sum128(float)` with 8 bytes each of stack frame, spill stores and spill loads. The corrected resource summary preserves those values. No build or product change followed from that reporting error.
- No acceptance bar, registered row or existing assertion changed.
- No launch-count edit was needed.
- No device, two-GPU, GRM integration, tuning-quality, promotion or installation claim is made.
- The design and component changelog remain for the lead.

## 7. Write inventory

`K9.json` records all 56 observed writable paths, including ignored receipts, with zero unexpected paths.

### Product and test

- `tensor_cuda/src/kernels.cu`
- `tensor_cuda/tests/test_gdnc_b1f3_scratch.py`

### Scripts

Under `scripts/`, all with prefix `gdnc_b1f3_` and suffix `.py`:

- `build`, `core`, `double`
- `gpu_line`, `gpu_rows`, `gpu_step`, `gpu_verdict`
- `mutate`, `proof`, `reference`, `suite`

All eleven were copied byte for byte before editing. `P0.json` records the original hashes. `L08.diff` lists every changed line.

### Receipts

Under `artifacts/gdnc_b1_f3/`:

- `BUILD_{B,E3,E3_64,M3}.json`
- `CHANGES.json`, `DOUBLES.json`, `DRY_RUNS.json`, `EXPECTED_CHANGES.json`
- `FLOORS.jsonl`, `GPU_LINES.json`, `HOST_PROOF.json`
- `K1.json`, `K9.json`, `L08.diff`, `LEASE_SIDE.json`, `LEDGER.md`
- `MUTANTS.json`, `P0.json`, `REFERENCES.json`
- `S1.json`, `S1_B.json`, `S1_E3.json`
- `SCRATCH.txt.gz`, `SHA256SUMS`, `SUITE_DROP.json`, `T1.json`
- `TREE_{B,E3,E3g,E3t,ref}.json`
- `VERDICT_FIXTURES.json`
- `gdnc_b1f3_{E3,E3_64,M3}_ptxas.txt`
- `gpu_dry/{G12_128,G12_64,G3,G4,G7,S2,P5,M}.json`

The receipt directory occupies 3,446,870 bytes.

`SCRATCH.txt.gz` inventories 21,544 retained scratch files or links under the designated `$TMPDIR`, including builds, reference arrays, proof outputs, suite logs and the staged S2 archive. Unpacked tars and completed CPU suite copies were dropped under the order's explicit scratch exception. Nothing was moved to `DELETE_ME`.

## Changelog

**2026-12-31 · ENG-GDNC-B1-F3 · implementation pending lead commit**

Changed chunked Gated DeltaNet training to release pooled carry and workspace arrays before restoring the caller's device, following the confirm review's device-lifetime finding. Widened gate-adjoint reductions, intermediate vectors and reverse accumulation to fp64 while retaining fp32 pair terms. Preserved signatures, saved operands, refusals, chunk lengths, defaults and launch count. Added the scratch-lifetime source check, strong-gate Y reference grid and eighth registered mutation.

## Prior art

**Outside citations unverified — lead to check.** No network access was used.

- **CUDA 11.2 stream-ordered memory allocator (2020)** and engine `apa_session_release`, `tensor_cuda/src/apa_spo/packed_launcher.cuh:69` (2026). Stream-ordered release and scoped ownership precedent. F3 applies that ordering to the two launcher temporaries. Search `CUDA 11.2 cudaFreeAsync stream ordered memory allocator`.
- **Higham, *The Accuracy of Floating Point Summation* (1993).** Wider summation and recursive-sum error analysis. B1-REV2 supplied the gate-adjoint precision finding. F3 implements the typed block reduction, widened workspace vectors and reverse scan. Search `Higham 1993 accuracy floating point summation`.
- **Gated Delta Networks: Improving Mamba2 with Delta Rule (2024)** and **Parallelizing Linear Transformers with the Delta Rule over Sequence Length (2024)**. Inherited recurrence and chunked WY equations. **flash-linear-attention (2024)** supplied a chunked precedent by name.
- **Training Deep Nets with Sublinear Memory Cost (2016)** and **NVIDIA CUDA Programming Guide (2024)**. Inherited checkpoint replay and tiled product conventions.
- **ENG-GDNC-D1, D1-F1, B1, B1-F1 and B1-F2 (2026).** Analytic adjoint, panel solves, reference draws, segment arithmetic, source guards, fault selection and acceptance metrics.
- **ENG8-H, ENG9-B, CARRY-I1, ENG-DNPF1 and ENG-GDNC-M0 (2026).** Storage checks, archive isolation, comparison methods, fixtures and lease proofs.
- **Mutation testing (1978), FIPS 180-4 (2015), pytest (2004).** Seeded faults, SHA-256 pins and per-ID outcome reporting. Search by system name and year.

No prior art known to me for this specific scratch-scope recognizer or the order's particular Y-grid selection.

**Stop condition reached.** CPU work and GPU staging are complete. The lead owns the card run and report filing.
