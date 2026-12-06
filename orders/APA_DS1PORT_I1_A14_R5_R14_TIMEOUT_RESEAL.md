# APA-DS1PORT-I1 Amendment 14, round 5: lead ruling after r13's rule-5 stop (two 32K lines hit the 210 s line timeout under outside load; the A/A null was valid in all 6 complete cells); re-seal the same 360 three-arm lines as r14 with a 600 s line timeout and a 900 s lease ceiling, P still blind (Codex; no GPU)

Amends: `orders/APA_DS1PORT_I1_A14_R2_TRI_ARM_INSTRUMENT.md` (`273f1e1b6`), with rounds 3 (`731d872c9`) and 4
(`ba636ebf2`). The live tree is r13 as the lead applied it (`952247376`, seal
`6a169942e0aa234d1e2a20dacd3b3fdbc961c29dc8b0d736a50b2dd9866d7da3`). The lead's L160 is `e4939886b`, and r13's stopped-run
receipts are `cb5d5369f` (base for G3: record HEAD when you start). This file is the lead's ruling, and it is otherwise
A14 round 2 unchanged. It is registered before round 5 starts and is immutable. **A6.1's bar is unchanged: the upper
bound of P/B is at most 1.05 in every cell.**

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`,
limited to the new folder `artifacts/apa_ds1port_impl/r14_staging/` and scratch under `/tmp`, with the same limits as
A14: staged payload only, no product edit, no build, no GPU, and the live seal files, every file they hash, the live
build trees and `gpu/` untouched.

## Why (r13's run, `lead/r13_queue/`)

- **The stop.** 231 lines ran at exit 0 from 2215 to 0155 (2026-12-03 to 12-04). At 0616 and 0619,
  `compact-tri-eb4-q17-32768-16` and `-17` hit the line's `timeout 210s` (rc 124; forge-gpu-run rows `ran 124`). The
  1-minute load at those line starts was 11.1 and 16.5, from other projects' test suites, and no Tensor work was
  running. Earlier 32K lines took about 45 s at load near 5, and line 18 took 156 s at load about 15. A14r2.3 rule 5
  requires exit 0 on every line, so the lead stopped its runner between lines. Result: 232 lines at exit 0, 2 failed
  and 126 not run. No P record was opened.
- **The instrument held.** The registered scorer's `--compact-tri-null`, run as a lead diagnostic on the records present
  (`COMPACT_TRI_NULL_R13_DIAG.json`; it returns before any P record is read), is valid in all 6 complete cells. Upper
  bounds of A2/A1 and A1/A2 run 1.000 to 1.036, against the 1.05 bar. r12's two-arm null failed in 6 of 10 cells.
- **The fault is the line timeout.** 210 s left about 1.3 times the slowest measured exit-0 line (156 s) under the load
  this machine sees from other sessions. Lead registration fault: A14r2 set the timeout without measuring 32K lines
  under load.
- **Load from System-Claude.** System-Claude's lesson suites ran 0608 to 0626 (its mail, BOARD206). Its suites now run
  at nice 19 and ionice idle, and it will hold them during r14 when the lead mails the window.

## Lead ruling

- **r14 = r13's 360 three-arm lines, re-sealed.** In each line's argv, change exactly three things:
  - `timeout 210s` -> `timeout 600s`;
  - forge-gpu-run's `--max 540` -> `--max 900` (`--min 90` and the label unchanged);
  - the output folder suffix `-r13` -> `-r14`, in `out` and in `--out`.
  The labels, keys, steps, `expected_live` (0) and `expected_dry` (78) are unchanged. The scorer finds lines by label,
  so it needs no change.
- **Unchanged:**
  - `compact_timing.py`, `apa_ds1port_score.py` and the manifest's `compact_timing` registration;
  - the arms, the six orders, the 36 blocks and the bar;
  - the quiet gate (round 4) and the order of reading (A14r2.3);
  - rule 5: a line that misses exit 0 still stops the run.
- **r13's records stay receipts.** Its P records stay unopened (held by sha256 in `HELD_BACK_R13_GPU.tsv`), and r14
  measures every line fresh. r13's manifest is the committed record of r13. Its 360 tri entries are replaced in place by
  r14's, under the same labels.
- **Needed script changes** (the only ones allowed):
  - `apa_ds1port_step.py`: the out-name rule (`:153`) also strips `-r14`;
  - `apa_ds1port_seal.py`: a `reseal_r14(previous_path)` that asserts the r13 manifest's sha256 above and applies the
    three argv changes to the 360 tri lines. The CLI gains `--reseal-r14 R13_MANIFEST`, and the usage line lists it.
  The `scripts` pins of those two files change with them. No other pin may change.

## Work

1. Stage under `r14_staging/`: `PORT_A14R5.patch`, the payload, manifest, sidecar, `APPLIED.sha256`,
   `LIVE_BEFORE.sha256`, `CHANGED.tsv` (the 360 lines with old and new argv), `CARRIED.tsv`, `DRY_RUNS.jsonl` (the 360
   dry runs) and `APPLY_R14.md`. Do not execute `APPLY_R14.md`.
2. Run the gates.

## Gates

- **G1, the structural diff.** Load the r13 and r14 manifests as JSON.
  - For each of the 360 tri labels, the only differences are the three argv values above, `out` and `--out`.
  - Every other line, and every key outside `lines` except the two changed `scripts` pins and the manifest's own seal
    digest, is equal as a JSON value.
  - Print the diff summary: counts per changed field, and zero elsewhere.
- **G2, unchanged scripts:** `compact_timing.py` and `apa_ds1port_score.py` have the same sha256 as their r13 pins.
- **G3, G4, H1, H2, G6:** as A14, for r14. H2 runs over the 360 r14 lines, and H1's compact rows equal the pinned
  record.
- **Dry runs:** all 360 r14 lines dry-run to exit 78, and each dry-run argv shows `--max 900` and `timeout 600s`.

**Registered acceptance.** Your part passes when G1 to G4, G6, H1, H2 and the dry runs pass. The round is accepted when:
- the lead applies r14 and its L160 passes;
- the r14 GPU run meets A14r2.3, with round 4's quiet gate, as registered.

## Mechanism & scope

- **Measures:** as A14 round 2.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A6_REVIEW_FINDINGS.md`
- **Exercises:** the r14 re-seal, the step's out-name rule, the dry runs, H1 and H2.
- **Does not cover:** as A14 round 2; also any change to the timed measurement. The timeout bounds the whole line,
  including the arms' start-up, while the timed loop and its warmup are unchanged.
- **Operand census:** as A14 (`operands()` unchanged; G2 and G1 show no other change).
- **Lead premises (L99), checked before sealing:**
  - the r13 manifest's sha256 (lead `sha256sum` of `artifacts/apa_ds1port_impl/STAGED_MANIFEST.json`, quoted above);
  - the tri line argv (lead read of `lines['compact-tri-eb3-q17-2048-01']`: `forge-gpu-run --min 90 --max 540 ...
    timeout 210s ... --out ...-r13`);
  - `reseal_r13` writes that argv (`apa_ds1port_seal.py:478-481`);
  - the step's out-name rule (`apa_ds1port_step.py:153`);
  - forge-gpu-run's `--max` is the job's own ceiling, so the run time is min(window left, max) minus a 30 s margin
    (`/mnt/ForgeRealm/SystemOps/docs/GPU_WINDOW.md:20-22`). `--max 900` therefore covers a 600 s line timeout;
  - r13's line times and loads (`lead/r13_queue/RUNNER_R13.jsonl` and `FORGE_ROWS_LINES_16_18.tsv`).
- **Baseline isolation:** as A14 round 2 (main `7a21f68e` is Build B; no rebuild).
- **Required evidence:**
  - `PORT_A14R5.patch`;
  - G1's diff summary;
  - G2's hashes;
  - H1 and H2 receipts;
  - the r14 manifest, sidecar and `APPLY_R14.md`;
  - `CHANGED.tsv` and `CARRIED.tsv`;
  - the 360 dry-run exits;
  - live seal hashes before and after;
  - the report.
- **Forbidden configuration:**
  - as A14 round 2;
  - any change other than the three argv values and the two script changes above;
  - opening any r13 P record.

## Registration checklist (order-lint)

- **L16:** the cheapest pass is to lengthen the timeout and, in passing, change something that makes lines faster or
  the null easier (warmup, blocks, arms, the scorer). Excluded: G1's structural diff allows only the three argv values,
  and G2 pins the instrument and scorer.
- **L36 (timing):** as A14 round 2. r13's diagnostic null upper bounds were 1.000 to 1.036 in 6 complete cells.
- **L42:** 360 lines at about 45 s to 160 s each (r13: about 55 s typical, 156 s at load 15) is about 5.5 to 8 hours.
  They span the lead's GPU blocks through the runner's block gate. The 600 s cap applies only to a stalled line.
- **L56:** as A14.
- **L59:** the registration is this file's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_a14r5.log`.
- **L67, L74, L76, L114, L118, L126, L160, L162, L164, L165:** as A14. L118's census grep is unchanged; record your own
  count.
- **L105:** as A14 round 2.
- **L125:** as A14 (`apa_ds1port_step.py` lease check before any CUDA import).
- **L167:** the three scripts' records, with the round-2 grep extended by the re-seal and argv tokens:
  `grep -n -E "compact_timing|compact-timing|apa_ds1port_score|apa_ds1port_step|apa_ds1port_seal|'scripts'|\['scripts'\]|upper95_max|arm_orders|reseal_r13|-r13|210s|'--max'" scripts/apa_ds1port_seal.py scripts/apa_ds1port_step.py scripts/apa_ds1port_score.py`
  -> 92 records at the live r13 seal (seal 66, step 10, score 16).
  - **Changed:** the `scripts` pins of `apa_ds1port_step.py` and `apa_ds1port_seal.py`; the 360 tri entries in
    `lines` (three argv values and `out`); `STAGED_MANIFEST.sha256`.
  - **Unchanged:** `compact_timing`; every other line; `G0_SOURCES.json`; every `cpu_receipts` entry; the older
    re-seal functions, which do not run.
- **L170:** quiet gate = round 4's rule, unchanged: a hard wait (60-second steps, up to 15 minutes) until no Tensor
  seat process and no running unit matching `*-seat*`, `*-l160-*` or `*-lead-*`; recorded 1-minute load at line start
  and end, seats and units seen, GPU clocks before and after the line, and each arm's CPU and load; flagged lines
  (Tensor work still present, or start load above 4.0) run with `quiet: false`, are kept in scoring, never dropped,
  and their count is reported with the verdict.
- **L124:** the exception covers the timing class: every one of the 360 lines gets the 600 s timeout and the 900 s
  ceiling, not only lines 16 and 17. Rule 5 is unchanged, so a line that still misses exit 0 stops the run.
- **L99:** premises under Mechanism & scope ("Lead premises (L99)").
- **L09:** identity here is:
  - G1's structural diff: equality of JSON values in the r13 and r14 manifests outside the allowed fields;
  - G2's sha256 equality of the two unchanged scripts;
  - H1's compact rows equal to the pinned record;
  - G3's and G6's per-file sha256 of the named files, as A14.
  No stdout or stderr identity. clock files: none compared (the block records carry clock-derived ms by design and are
  not compared for identity). per-run ids: none in the compared files. Null pair: the r13 manifest against itself
  under G1's diff -> zero differences.
- **L01, L11, L21, L45, L48, L52, L79:** as answered in A14 and its round 2. The instruments, the compare rules,
  the dry-run stop before the lease (exit 78) and the supervised exits are unchanged; only the argv values above move.
- **All other lessons:** as answered in A14 and its rounds 2 to 4, unchanged.

## Rules

As A14. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. Lean code. Prior Art
Directive. Ceiling: 3 hours.

## Done

As A14, for r14, with `PORT_A14R5.patch`, G1's diff summary and the dry-run argv check.
