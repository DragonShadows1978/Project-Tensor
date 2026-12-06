# APA-DS1PORT-I1 A14 round 2 report

**RED. r13 is staged and held under A14 L56(b).** G1–G4 and G6 passed. H2 failed in all 360 rows and H1 was not reached. The live r12 seal is still `9b677c35bdf48733efd4f6ded015a90c39445448ffc1b6186d0e79bd8e623f6a`. Lead L160 and GPU acceptance are pending. DS1PORT-COMPACT-TIMING remains an acknowledged defect with r7 as its defect record. [Ledger](LEDGER_A14R2.md), [Apply handoff](APPLY_R13.md)

## H2 failure

Every first worker's lease check at `port_runtime.boot()` exited 3 after the arm had entered the compact timing worker. The lease stand-in printed `H2 lease refused: GPU visibility or host marker check failed`. The exception was `subprocess.CalledProcessError: Command '['forge-gpu-lease-check', '--require-held']' returned non-zero exit status 3.` All 360 parent processes exited 2, each after one worker launch. Zero workers reached the registered no-device stop. The new tri worker calls `nvidia-smi` for its start snapshot before `boot()`. The trace establishes the refusal and leaves the changed lease predicate undetermined. The earlier G1 diagnostic stand-in exercised the missing-executable case. L56(b) ended the gate sequence before H1. [H2 summary](H2_SUMMARY.tsv), [All 360 H2 rows](H2_ROWS.tsv), [Worker log](H2_FIRST_WORKER.log), [H2 trace](H2.json)

## Staged payload

| Staged code | Change |
| --- | --- |
| [compact_timing.py](payload/scripts/apa_ds1port_harness/compact_timing.py#L46) | Tri worker accepts blocks through 36 and records start and end CPU, load average and clock diagnostics |
| [apa_ds1port_step.py](payload/scripts/apa_ds1port_step.py#L153) | Accepts r13 folders and dispatches all three arms in the sealed order |
| [apa_ds1port_score.py](payload/scripts/apa_ds1port_score.py#L174) | Scores 36 pairs in either direction for the null, refuses every P read if any null cell is incomplete or fails, then checks all 108 records per cell and scores P against the mean of the two B arms |
| [apa_ds1port_seal.py](payload/scripts/apa_ds1port_seal.py#L448) | Verifies the r12 manifest hash, changes four script pins, adds 360 lines, and marks the r12 P/B lines superseded |
| [quiet_gate.py](lead/quiet_gate.py) | Staged lead-runner helper checks seat activity and load, then flags delayed lines without dropping them |

The staged r13 manifest SHA-256 is `bec81287a6419808b4e4fff3017b6815b3f10f066d2860923062764c2c963328`. Its sidecar SHA-256 is `849f8f9b1fdbc8873b08503bbd095b6c6ce2ba19fba00eeb16a828e4d988a3cf`. Zero-fuzz patch replay matched all four payload files. The lead quiet helper is outside the four script pins and passed host stand-ins for the load boundary, three unit suffixes, shim detection, and the 15-minute fallback. The helper treats a failed quiet observation as a busy observation for the same wait and flag rule. [Manifest](STAGED_MANIFEST.json), [Sidecar](STAGED_MANIFEST.sha256), [Patch](PORT_A14R2.patch), [Patch replay](PATCH_REPLAY.log), [Quiet gate stand-ins](QUIET_GATE_HOST.json)

## Host evidence

- **G1.** Exact float equality for both estimators and the r7 score in all ten cells. Identical triples passed with P/B 1.0. A2 at +10% failed the A2/A1 bound, and A2 at −10% failed the reciprocal bound. P at +10% passed its null and failed P/B in all ten cells. The refusals were `warmup_ms 999 < 1000` and `A1 and A2 share pid 1003`. Every cell with 35 blocks was unscored. A last-cell null failure refused P/B with P files absent. All six step orders launched three distinct stand-in processes. The diagnostic run on block 36 produced the eight registered timed sub-loops and both CPU/load snapshots with null clocks. [G1.json](G1.json)
- **G2.** The ASTs of `CELLS`, `ENTRIES`, `MODELS`, `operands()`, `measure()` and the entry call all equal r12. All 240 carried B/null records agree with the pinned H1 compact operands. [G2.json](G2.json)
- **G3/G6.** Dispatch HEAD and final HEAD were `273f1e1b643b52c7e22134beb7bcb04ca0c47a31`. The live 981-path seal inventory and 998,173 regular build and GPU file digests match at start and end, as do the symlink inventories. The existing `COPY_DEPS.json` modification is the only tracked diff. No GPU timing, product edit, build, Git write or live deletion occurred. Scratch receipts remain under the path in `SCRATCH.txt`. [Status audit](STATUS_AUDIT.txt), [Live before](LIVE_BEFORE.sha256), [Live after](LIVE_AFTER.sha256), [Staged files](L160_FILES.txt), [Scratch path](SCRATCH.txt)
- **G4.** Scratch `--check-seal` and `--verify-only` passed. All 360 new lines returned dry exit 78. All 500 runnable carried receipts matched their exit and folder, including 120 historical r12 null lines. One one-device exclusion carries. The 120 r12 P/B lines are marked superseded. [G4.json](G4.json), [Applied digests](APPLIED.sha256), [New](NEW.tsv), [Superseded](SUPERSEDED.tsv), [Carried](CARRIED.tsv), [Dry exits](DRY_RUNS.jsonl)
- **Censuses.** L118 found 27 rows and L167 found 66. [L118](L118_CENSUS.tsv), [L167](L167_GREP.txt)
- **Deviation.** The first dry preflight saw an output folder created by the preceding G1 stand-in and raised `AssertionError` despite a genuine exit 78. It passed in a fresh scratch GPU mount under L56(a). L01 versions were kept in r13 staging. [First dry log](DRY_FIRST_ATTEMPT.log), [Final dry log](DRY.log), [L01](preflight_L01_A5.txt)

## Prior art

Efron and Tibshirani (1993) supply the paired bootstrap, and Schuirmann (1987) supplies the two one-sided equivalence pattern. A14 uses reciprocal bootstrap ratio bounds. A14 round 2 keeps that estimator, resamples 36 same-line B/B blocks, and averages the two B times per block for P/B. Bibliography unverified — lead to check `Efron Tibshirani 1993 Introduction to the Bootstrap` and `Schuirmann 1987 two one-sided tests average bioavailability`.

Project-Tensor DS1PORT's whole-model speed gate and A14.5 (2026) supply the permutation and re-seal precedents. Round 2 specifies the three roles, balanced repetitions and supersession. The r9 and r12 scheduling receipts (2026) supply the interference precedent. The registered quiet check adds the seat, load and wait criteria using procfs and systemd. The timing diagnostics use Linux procfs and NVIDIA `nvidia-smi`.

## Changelog entry

2026-12-03 — APA-DS1PORT-I1 A14 round 2 (`273f1e1b6`, registration). Stage r13 with 36 three-arm compact-timing blocks per cell in all six arm orders, same-line A/A and P/B scoring, telemetry, r12 P/B supersession and the lead quiet gate. A6.1 retains its 1.05 bound. H2 RED under L56(b). Lead application pending.
