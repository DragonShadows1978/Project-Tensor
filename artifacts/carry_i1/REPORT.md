# CARRY-I1 — RED

Both opt-in packed carry arms are implemented. All four builds passed, the CPU rule oracle passed, and all 21 GPU lines are staged with dry-run exit 78.

**The blocking failure is cached dense attention.** Six new dispatch tests reached `dense_epsilon` when refusal was required. The dispatch point at `tensor_cuda/tensor_cuda/apa_sp2.py:121–130` bypasses every authorized product file. I requested permission for a narrow guard there and left the file unchanged.

**Not claimed fixed.** K2 and K6 remain RED. K9 passes the seat-write audit but fails its literal ignored-file requirement because of two pre-existing shim logs.

All receipt paths below are relative to [artifacts/carry_i1/](artifacts/carry_i1/).

## Product changes

| Ruling | Implementation |
|---|---|
| R-C1 | [apa_packed.py:501–511](tensor_cuda/tensor_cuda/apa_packed.py#L501) reads and validates `TC_APA_SP_CARRY` after the enable check on every packed attention call. Lines 99–118 and 130–144 refuse non-default carry during dense storage selection and fallback. Cached dense keys remain uncovered. |
| R-C2 | [apa_packed.py:535–542](tensor_cuda/tensor_cuda/apa_packed.py#L535) passes `carry="row"` for arm B decode and records `spq4_packed_r2_tq4_row`. Prefill retains its existing call. |
| R-C3 | [apa_packed.py:530–534](tensor_cuda/tensor_cuda/apa_packed.py#L530) adds `carry="partition"` only for arm C prefill and records `spq_packed_prefill_tq4_partition`. |
| R-C3 native | [bindings.cpp:3116–3125](tensor_cuda/src/bindings.cpp#L3116) exposes the keyword with default `"row"`. [packed_prefill.cuh:85–88](tensor_cuda/src/apa_spo/packed_prefill.cuh#L85) resets only `bulk_max` at positive absolute multiples of 2048, before either dot order. Lines 197–204 validate carry ahead of allocation. Lines 245–260 and 281–285 forward it. |
| R-C4 | All 12 unset, empty and `split` recording-double controls equal B. Existing CPU test outcomes match. GPU bitwise comparisons remain staged. |
| R-C5 | `PACKED_BACKEND`, the quantize label, dense computation, sessions, EB entries, D1, baseline, existing tests, documentation and CHANGELOG remain unchanged. |
| R-C6 | Added code-site prior-art citations and kept the new product logic lean. |

The minimal outstanding change requires authorization to import `_check_dense_carry` at `apa_sp2.py:121–122` and invoke it immediately after the packed return, before line 127. `_dense_sp` can remain unchanged.

## Gate results

| Gate | Verdict | Evidence |
|---|---|---|
| K0 | PASS within permitted reads | [K0_CENSUS.json](artifacts/carry_i1/K0_CENSUS.json), [K0_DIRECT.json](artifacts/carry_i1/K0_DIRECT.json), `L01.txt`, `READ_SCOPE.json` |
| K1 | PASS | [K1.json](artifacts/carry_i1/K1.json), `BUILD_{B,E,H,M}.json`, `L103_REFUSALS.json` |
| K2 | **RED** — 20 passed, 6 failed | [K2.json](artifacts/carry_i1/K2.json), [K2_COMPARE.json](artifacts/carry_i1/K2_COMPARE.json), `K2_B.json` |
| K3 | PASS — 18 passed, no skips | [K3.json](artifacts/carry_i1/K3.json) |
| K4 | STAGED | [K4.json](artifacts/carry_i1/K4.json) |
| K5 | STAGED | [K5.json](artifacts/carry_i1/K5.json) |
| K6 | **RED** — zero existing-ID differences, six new failures | [K6.json](artifacts/carry_i1/K6.json), `K6_CLEAN_EXPORT.json`, [EXPECTED_CHANGES.json](artifacts/carry_i1/EXPECTED_CHANGES.json) |
| K7 | STAGED | [K7.json](artifacts/carry_i1/K7.json) |
| K8 | CPU PASS, device STAGED | [K8.json](artifacts/carry_i1/K8.json), `K8_CPU.json`, [MUTANTS.json](artifacts/carry_i1/MUTANTS.json) |
| K9 | Seat-write scope PASS, literal status RED | [K9.json](artifacts/carry_i1/K9.json) |

### K0 census

The checkout is `carry-i1` at `ff970d446`, whose only change from `165fa419c` is the order. The pinned product sources match production `0e3fecfe0`.

All 21 CARRY-S0 sites and 39 source SHA pins relocated. The census records 31 option/ruling pins with zero relocation misses.

| Symbol | Files | Matching lines |
|---|---:|---:|
| `packed_attention` | 10 | 16 |
| `packed_run` | 30 | 73 |
| `packed_prefill` | 31 | 63 |
| `PACKED_BACKEND` | 5 | 9 |
| `spq4_packed_r2_tq4_partition` | 1 | 1 |
| `spq_packed_prefill_tq4_row` | 5 | 5 |
| `_record_route` | 2 | 8 |
| `last_route` | 12 | 32 |
| `TC_APA_SP` | 54 | 95 |
| `TC_APA_SP_STORAGE` | 13 | 26 |
| `TC_APA_SPQ1_REFERENCE` | 4 | 6 |

The separate AST census found 16 direct Python `packed_prefill` calls in nine admitted files. `READ_SCOPE.json` records the prohibited and filtered paths. The census is limited to admitted reads.

L01 passed with nvcc 12.6.85, GCC 13.3, CMake 3.28.3, Python 3.12.3, NumPy 2.4.2 and ripgrep 16.0.0.

### K1 build identities

All four builds used isolated archive sources, Release, sm_89, offline pybind11 and `-j 4`. Each source map contains 49 files and remained unchanged through compilation.

| Build | Module SHA-256 |
|---|---|
| B | `73401fbcc15143840d9d67432f90dd840392c93bd07534b7193ebecc65aee83b` |
| E | `f839953f84cc505a394ca8c8e2b12e3a06ba817ad820edc4283a7851fb73739d` |
| M | `3ba52c1f4fa3e934b1e9824165cf06f57b1c9042f16cbe272a3fc1b21daf1837` |
| H | `0461d367cb14c9800cd10a125a2c56e86eae3edbdf42473b96d8ad8895a641eb` |

All 12 substitutions of another build's actual module failed the preflight SHA check.

The supplemental [HOST_NATIVE.json](artifacts/carry_i1/HOST_NATIVE.json) records 66 expected CPU-tensor binding outcomes. All 36 invalid carry calls raised `ValueError` before the device check. All 30 valid or omitted-carry controls reached the existing CPU-device refusal.

### K2 and K3

[K2 dispatch tests](tensor_cuda/tests/test_carry_i1_dispatch.py#L65) recorded complete arguments and routes for both lengths, both storage representations and all six selector states. All packed rows and nine fresh dense-storage refusal checks passed.

The failing IDs were `test_dispatch[dense-{row,partition,invalid}-{1,3}]`. Each produced the same assertion.

```text
AssertionError: selector refusal must precede native calls
```

The recording double observed `dense_epsilon` and the dense attention route.

The [NumPy reference](tensor_cuda/tests/carry_i1_reference.py#L16) reuses the SP1 and SP1.1 scans. [K3 tests](tensor_cuda/tests/test_carry_i1_rule.py#L27) passed all seven registered lengths for both invariant rules, the short-prefix control and PX1.

| Captured witness | Bulk | Row threshold | Partition threshold | Selection |
|---|---:|---:|---:|---|
| SP4 L00 KV6 Q25, p=j=2048 | 6.3901372 | 6.7267933 | 0.0417447 | Partition only |
| SP4 L07 KV0 Q1, p=2328, j=1889 | 4.1968632 | 4.1968632 | 4.1968632 | Both |

The capture hashes matched the pinned SPQ3 inventory. Neither capture skipped. The sole absent-folder skip is [test_carry_i1_rule.py:74–75](tensor_cuda/tests/test_carry_i1_rule.py#L74).

### K6 per-ID comparison

`EXPECTED_CHANGES.json` registered all 44 new IDs before the first E test run.

| Outcome | B | E |
|---|---:|---:|
| Passed | 1,213 | 1,251 |
| Failed | 2,077 | 2,083 |
| Skipped | 219 | 219 |
| Collection errors | 1 | 1 |
| Total outcomes | 3,510 | 3,554 |

**Zero existing-ID changes, zero lost IDs, zero unexpected additions.** No L124 retry was needed. Both builds passed all 40 P1-D policy tests and all 30 P1-F2 CPU tests.

The existing failures remain visible. The selector-accuracy collection error was `RuntimeError: cudaMalloc failed: no CUDA-capable device is detected`. The signal group retained 45 failures involving `_tc_signal` and seven skips.

The clean export reproduced the worktree's 38 passing and six failing new tests. The six failures make the registered aggregate comparison RED.

## Mutants

| Mutant | Killing row | Result |
|---|---|---|
| mS1 | K2 `test_dispatch[packed-unset-1]` | KILLED, marker once |
| mS2 | K2 `test_each_call_and_enable_precedence`, fresh dense partition refusal | KILLED, marker once |
| mB1 | K2 `test_dispatch[packed-row-1]` | KILLED, marker once |
| mB1 | K4 B first and last, visible 2049 | STAGED |
| mC1 | K4 C first, visible 2049 | STAGED |
| mC2 | K4 C last, chunk beginning at absolute 2042 | STAGED |
| mC3 | K4 C sequential D64/VD64/G1 | STAGED |
| mC4 | K4 C mass, p=4095, E ≥ 0.5 and mutant < 0.5 | STAGED |

The mS2 kill covers fresh storage selection. Cached dense attention remains RED in E. The mC4 separation is unmeasured and retained for the lead.

## GPU staging

[GPU_LINES.json](artifacts/carry_i1/GPU_LINES.json) contains all sealed commands, preflight commands and verdict commands. [DRY_RUNS.json](artifacts/carry_i1/DRY_RUNS.json) records every exit.

| Lines | Count | Minimum / maximum | Inner timeout | Dry exit |
|---|---:|---:|---:|---:|
| `K45_{2047,2048,2049,2050,4096,4097,8192,witness}` | 8 | 180 / 540 | 115 s | 78 each |
| `K8_{mB1,mC1,mC2,mC3,mC4}` | 5 | 180 / 540 | 115 s | 78 each |
| `K7_01` through `K7_08` | 8 | 480 / 540 | 450 s | 78 each |

K4/K5 cover 224 seeded shapes and four controls, including both launcher orders, sinks, all requested groupings, raw defaults, hooks-oracle checks and silent M comparisons. K7 covers 51 existing APA files and the two additions.

The common step and its worker entry enforce the held-lease check at [carry_i1_gpu_step.py:1–2](scripts/carry_i1_gpu_step.py#L1).

| Evidence | Result |
|---|---|
| [VERDICT_FIXTURES.json](artifacts/carry_i1/VERDICT_FIXTURES.json) | All 21 lines accepted the pass fixture and rejected fail, missing and wrong-SHA fixtures |
| [NAME_CHECK.txt](artifacts/carry_i1/NAME_CHECK.txt) | 67 export paths verified |
| [HOST_PROOF.json](artifacts/carry_i1/HOST_PROOF.json) | All 228 unique operand cases prepared |
| [LEASE_SIDE.json](artifacts/carry_i1/LEASE_SIDE.json) | All 21 device-absent steps reached their checks. Thirteen stopped at allocation, seven suite groups matched, and K7_05 reproduced the six dense failures |

No GPU execution, quality A/B, speed measurement or promotion occurred.

## Deviations and write audit

- The dense attention dispatch file is outside the writable list. The unresolved guard is recorded in `K2_COMPARE.json`.
- E used the pinned git archive with SHA-checked product and new-file overlays because git writes were forbidden.
- The initial B suite launcher leaked its helper argument into a benchmark and omitted three archive operand groups. The initial receipts were retained. Fresh `_r1` exports corrected the launcher and archive contents before comparison without changing assertions or rulings.
- An inspection pipeline encountered a broken pipe. Its paths were rechecked directly.
- K9 observed pre-existing ignored `logs/carry_i1_r1.log` and `logs/carry_i1_r2.log`. The expected pre-existing `scratch/` entry was absent. Neither log was edited by the seat.
- The public PX1 control uses epsilon 1 because the pinned public margin exceeds delta 1. The separate raw control preserves the exact bulk-3, delta-1 example.
- No resource floor was missed. No git writes or worktree deletions occurred.

**Files written.** [K9.json](artifacts/carry_i1/K9.json) enumerates all 86 worktree files, including ignored receipts, and pins the other 85 files by SHA-256. The final verification matched every hash. The artifact directory totals 4,384,547 bytes.

The complete grouped write list is below.

- The three product files listed under Product changes.
- `tensor_cuda/tests/{carry_i1_reference,test_carry_i1_dispatch,test_carry_i1_rule}.py`
- `scripts/carry_i1_{build,gpu_line,gpu_rows,gpu_step,gpu_verdict,host,mutate,suite}.py`
- `artifacts/carry_i1/BUILD_{B,E,H,M}.json`
- `artifacts/carry_i1/{COPIED_SCRIPTS,DRY_RUNS,EXPECTED_CHANGES,GPU_LINES,HOST_NATIVE,HOST_PROOF,K0_CENSUS,K0_DIRECT,K1,K2,K2_B,K2_COMPARE,K3,K4,K5,K6,K6_CLEAN_EXPORT,K7,K8,K8_CPU,K8_mB1,K8_mS1,K8_mS2,K9}.json`
- `artifacts/carry_i1/K6_B_{core,signal}.json` and `K6_{B,E}_r1_{core,signal}.json`
- `artifacts/carry_i1/{L08_ORIGINALS,L103_REFUSALS,L58_GUARD,LEAD_RUN_ADDED,LEASE_SIDE,MUTANTS,READ_SCOPE,TREE_B,TREE_B_r1,TREE_E_r1,VERDICT_FIXTURES}.json`
- `artifacts/carry_i1/{FLOORS.jsonl,L01.txt,L124_CENSUS.txt,L58_CENSUS.txt,LEDGER.md,NAME_CHECK.txt}`
- `artifacts/carry_i1/gpu_dry/<line>.json` for all 21 named lines.

Retained scratch includes `/tmp/carryi1_{B,E,H,M}` and `$TMPDIR/{suite_B,suite_B_r1,suite_E_r1,pytest,runs,lease_side,device,initial.status,safe.txt,carry_i1_audit.py,carry_i1_evidence.py,carry_i1_k0.py,carry_i1_native.py}`. Temporary export tars were dropped as ordered.

## CHANGELOG entry

**2026-12-26 · CARRY-I1 · commit pending lead review.** Add opt-in `TC_APA_SP_CARRY=row|partition` to public packed SP attention for the PX1 call-split investigation. Preserve the shipped split convention and quantize label. Add the packed prefill carry keyword, absolute 2048-key SP maximum resets, dispatch and oracle tests, and staged device identity and default comparisons. Cached dense refusal remains outstanding under R-C1.

## Prior art

- **BLASST, 2025, arXiv 2512.12087** — running-maximum refinement threshold.
- **Flash-Decoding, 2023** — split-KV partitions. Project-Tensor SP1.1 supplies the inherited width of 2048.
- **Thinking Machines Lab, 2025, *Defeating Nondeterminism in LLM Inference*** — batch-invariant kernel motivation.
- **TurboQuant, 2025, arXiv 2504.19874** — inherited rotated quantization used by the capture and host controls.
- **Project-Tensor SP1, SP1.1, P1-D, PF2, PX1, SPQ3 and CARRY-S0, 2026** — existing scans, recording doubles, arithmetic conventions and captured witnesses. ENG9-B and ENG9-M1 supply the archive and staging patterns.
- **Mutation testing, 1978, xUnit Test Patterns, 2007, NumPy, 2020, IEEE 754, 2008, and FIPS 180-4, 2015** — fault injection, recording doubles, typed comparisons and SHA-256 provenance.

External literature **unverified — lead to check** using the titles and identifiers above. The local contribution is the selector wiring, common prefill reset and paired call-split evidence matrix. No prior art known to me for this exact gate matrix.

