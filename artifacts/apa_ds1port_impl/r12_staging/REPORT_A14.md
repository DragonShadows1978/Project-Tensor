**PASS. r12 is staged.** G1–G4, G6, H1, and H2 passed. The lead’s apply, L160 verification, and GPU acceptance run are pending. The GPU run starts with the A/A null. P/B proceeds only after all ten null cells and the sanity band pass, under the original **1.05** bar. [APPLY_R12.md](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/APPLY_R12.md)

## Payload

The four-file patch replayed at fuzz zero to the exact staged bytes. [PORT_A14.patch](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/PORT_A14.patch)

| File | Changed code |
|---|---|
| `compact_timing.py` | Time-based warmup and eight synchronized sub-loops at line 19. Block records at line 44. [Payload](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/payload/scripts/apa_ds1port_harness/compact_timing.py:19) |
| `apa_ds1port_step.py` | Worker role plumbing at line 108, r12 suffix at line 153, arm dispatch at line 175. [Payload](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/payload/scripts/apa_ds1port_step.py:175) |
| `apa_ds1port_score.py` | Record validation, reciprocal null bounds, and block diagnostics at line 48. CLI modes at line 129. [Payload](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/payload/scripts/apa_ds1port_score.py:48) |
| `apa_ds1port_seal.py` | r11-pinned reseal at line 399 and `--reseal-r12` at line 465. [Payload](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/payload/scripts/apa_ds1port_seal.py:399) |

## Host gates

**G1 loop.** The `eb3/q17/32768` stand-in warmed up for **1,001.507 ms** over 2,816 calls. It timed 1,024 calls in eight sub-loops of 45.655, 44.840, 45.216, 45.631, 45.658, 45.761, 45.581, and 45.506 ms. The recorded **0.355320905 ms/call** equaled `sum(sub_ms)/1024` exactly. [G1.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/G1.json)

**G1 estimator.** All ten cells matched the r7 JSON and the r11 estimator by exact float equality. The table displays six decimals.

| Cell | P/B | Upper 95% |
|---|---:|---:|
| eb3/q17/2048 | 1.024530 | 1.061816 |
| eb3/q17/8192 | 1.063625 | 1.117427 |
| eb3/q17/32768 | 0.991758 | 1.015846 |
| eb3/q4/2048 | 0.961524 | 1.049658 |
| eb3/q4/8192 | 1.076566 | 1.141526 |
| eb4/q17/2048 | 0.959016 | 1.020397 |
| eb4/q17/8192 | 1.071234 | 1.175218 |
| eb4/q17/32768 | 1.026900 | 1.052258 |
| eb4/q4/2048 | 1.017421 | 1.094508 |
| eb4/q4/8192 | 0.981250 | 1.053578 |

**G1 scorer.** All six registered cases produced the expected result. The supplemental `--compact` replay reproduced the ten r7 scores and returned exit 1 after the identical-arm stand-in null passed. [P/B replay](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/G1_PB.json)

| Case | Result |
|---|---|
| Identical A1 and A2 timings | Pass, both bounds 1.000000 |
| A2 10% slower | Fail on A2/A1, upper bound 1.100000 |
| 64 steps | `compact-null-eb3-q17-2048-01/A2: steps 64 != 8192` |
| 999 ms warmup | `compact-null-eb3-q17-2048-01/A2: warmup_ms 999.0 < 1000` |
| Shared PID | `compact-null-eb3-q17-2048-01: A1 and A2 share pid 101` |
| A2 10% faster | Fail on A1/A2, upper bound 1.111111 |

**G2.** `CELLS`, `ENTRIES`, `MODELS`, and `operands()` passed AST equality. The entry call matched in source and AST. All 240 r7 block records matched the pinned H1 operand digests. [G2.json](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/G2.json)

**H1.** All 25 step rows and 51 slice rows passed. The ten compact rows equal the pinned record, and the full result equals the r11 host receipt. [H1 receipt](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/H1.json)

**H2.** All 480 worker launches reached `RuntimeError: No CUDA GPUs are available` with the NVIDIA device nodes absent. The row receipt lists every line and its two worker stops. [H2 rows](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/H2_ROWS.tsv)

| Step | Lane | Passed | Failed |
|---|---|---:|---:|
| `compact-timing` | New A/A | 120 | 0 |
| `compact-timing` | P/B rerun | 120 | 0 |

## Seal and live integrity

**G4.** `--check-seal` and `--verify-only` passed. All 240 dry runs returned 78 with matching argv. The carried list verified 380 runnable receipts at their registered exits and records the existing one-device exclusion. [New lines](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/NEW.tsv) · [Reruns](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/RERUN.tsv) · [Carried](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/CARRIED.tsv) · [Dry runs](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/DRY_RUNS.jsonl)

| Seal file | SHA-256 |
|---|---|
| r12 staged manifest | `9b677c35bdf48733efd4f6ded015a90c39445448ffc1b6186d0e79bd8e623f6a` |
| r12 staged sidecar | `3abcb745a7f100bb340728eb88d003e0cee55075747f79a1234e51193004f376` |
| Live r11 manifest, before and after | `8e107cf5fae96ca8c2632452bd01837fa5cd262cff10d2ea9b43412fcfab1fd4` |
| Live r11 sidecar, before and after | `cff91faa852252abeb1fce2445f6658a3c5250bce5930b5f18fc79ef554d4510` |

**G3/G6.** HEAD stayed at `428fdabbd0c500660edbd05e0105b65be76327f3`. The tracked diff contained only the pre-existing `COPY_DEPS.json` change, whose bytes matched its seal pin. All 981 live pins, 986,779 build-tree files, and 10,674 `gpu/` files matched by SHA-256. GPU uses, builds, Git writes, and deletions totaled zero. The porcelain inventory lists all 42 created files, including ignored receipts. Full tree inventories are in `/tmp/apa-ds1-a14.TN4cvZ00`. [Integrity audit](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/STATUS_AUDIT.txt) · [File inventory](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/L160_FILES.txt)

**Deviations.** L01 versions went into staging under A14’s write boundary. A truncated status display was replaced by a full scratch capture, and an auxiliary Ruby probe found Ruby absent. The first H1 summarizer asserted coverage of the entire manifest step set and hit the pre-existing `sptk8-memory` difference. I regenerated the summary against the registered H1 receipt. The first supplemental P/B launcher stopped at `art: unbound variable` before invoking the scorer and passed on retry. The payload and registered gates were unaffected. [Ledger](/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/artifacts/apa_ds1port_impl/r12_staging/LEDGER_A14.md)

## Prior art

Project-Tensor DS1PORT A6.1 (2026) supplies the synchronized metric and arm alternation. A12.5 and A13.5 supply the reseal pattern. Efron and Tibshirani (1993) supply the existing paired bootstrap. Schuirmann (1987) supplies the two one-sided equivalence pattern, which A14 applies to reciprocal bootstrap bounds. External bibliography unverified — lead to check `Efron Tibshirani 1993 Introduction to the Bootstrap` and `Schuirmann 1987 two one-sided tests average bioavailability`.

## CHANGELOG entry

**2026-12-03, APA-DS1PORT-I1 A14.** Re-register compact timing with a 1 s minimum warmup, per-cell repeat counts, and eight synchronized sub-loops. Seal 120 Build B A/A null lines before the 120 P/B reruns and retain the 1.05 P/B bound. Stage r12 with passing host gates and dry runs. Commit pending lead apply.
