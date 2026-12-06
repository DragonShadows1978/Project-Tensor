# APA-DS1PORT-I1 Amendment 14, round 4: lead ruling on the quiet gate before the r13 GPU run (the gate waits only on Tensor's own seats and lead CPU jobs; the machine's load from other sessions is recorded and flagged, not waited on)

Amends: `orders/APA_DS1PORT_I1_A14_R2_TRI_ARM_INSTRUMENT.md` (`273f1e1b6`), A14r2.3 step 1, and the L170 answer in
`orders/APA_DS1PORT_I1_A14_R3_DIAGNOSTICS_RULING.md` (`731d872c9`). Written at 2140, before any r13 line has run (the
r13 runner waits for the 2215 block). This file is registered before the run and is immutable. Nothing else in A14
changes: the 360 three-arm lines, 36 blocks, the two-sided null, the 1.05 P/B bar, the order of reading, and keeping
flagged lines.

## Why (a lead registration fault)

- A14r2.3 gated each line on "1-minute load at most 4.0, waiting up to 15 minutes". I set 4.0 without measuring the
  machine's normal load.
- **Measured at 2135:** load averages 13.33 / 19.86 / 20.12 (1, 5 and 15 minutes). The top processes are other
  sessions' test suites: unittest and pytest runs in other projects, and a `bfs` scan. No Tensor process is among them.
- At that load the gate would hold every line for the full 15 minutes: 360 lines times about 15.7 minutes is about 94
  hours. The run could not finish.
- L170's purpose is to keep **the lead's own** CPU-heavy work off the machine during timing lines, and to record other
  load. Other sessions' load is not Tensor's to control. A14's three-arm, 36-block design, with the A/A pair measured
  in the same lease as each P/B pair, is what absorbs between-process noise from it.

## Lead ruling

- **The quiet gate, before each line:**
  - **Hard wait:** no Tensor seat process (a `codex-shim.sh` whose working directory is under
    `/mnt/ForgeRealm/Project-Tensor`; other projects' seats are recorded as load) and no running Tensor seat or lead
    CPU job unit (systemd user units matching `*-seat*`, `*-l160-*` or `*-lead-*`). Wait in 60-second steps up to 15 minutes. If the
    condition still fails, run the line with `quiet: false`.
  - **Recorded, not waited on:** the 1-minute load at line start and end, and the seats and units seen. A line also
    gets `quiet: false` when its start load is above 4.0, so the flag marks both kinds of non-quiet conditions.
- **Flagged lines** are kept in scoring, never dropped. The verdict reports their count, and the null and P/B scores
  over all lines are the registered result.
- **Unchanged:** everything else in A14 and its rounds 2 and 3.

## Mechanism & scope

- **Measures:** as A14 round 2.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A6_REVIEW_FINDINGS.md`
- **Exercises:** the lead runner's gate only (`ds1_lead_lines_r13.py`, a lead tool outside the seal).
- **Does not cover:** other sessions' load (recorded only), as A14 round 2.
- **Operand census:** n/a (no operand changes).
- **Baseline isolation:** as A14.
- **Lead premises (L99):** the 2135 load and process listing (lead command `cat /proc/loadavg; ps -eo ...
  --sort=-pcpu`, quoted above).
- **Required evidence:** the runner's per-line records (`quiet`, start and end load, seats and units seen); the
  flagged-line count in the verdict.
- **Forbidden configuration:**
  - dropping or re-running a line because of load;
  - any change to the instrument, the lines, the scorer or the bar.

## Registration checklist (order-lint)

- **L16:** the cheapest pass is to run while the lead's own seat loads the machine. Excluded: the hard wait on Tensor
  seats and lead jobs.
- **L59:** the registration is this file's commit; the runner change is committed with it, and the start record is the
  runner's first line in `ds1_gpu_r13`'s log.
- **L99:** premises under Mechanism & scope.
- **L170:** quiet gate = wait (60-second steps, up to 15 minutes) until no Tensor seat process (shim cwd under
  Project-Tensor) and no running unit
  matching `*-seat*`, `*-l160-*` or `*-lead-*`, then run; recorded 1-minute load at line start and end, seats and
  units seen, GPU clocks before and after the line, plus each arm's CPU and load; flagged lines (Tensor work still
  present after the wait, or start load above 4.0) run with `quiet: false`, are kept in the scoring, never dropped, and
  their count is reported with the verdict.
- **All other lessons:** as answered in A14 and its rounds 2 and 3, unchanged.

## Rules

As A14. This ruling changes a lead tool only. No seat runs under it, and the lead writes nothing in any seat's writable
set.

## Done

The lead's r13 verdict reports the count of `quiet: false` lines, with the start and end loads per line, beside the null
and P/B scores.
