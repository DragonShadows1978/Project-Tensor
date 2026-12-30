# ENG-DNPF1 timing lines, run 2 (SC's quiet window)

Plan `artifacts/dnpf1/GPU_LINES.json` (unchanged); build E b972de1c. Lead runner `lead_run/dnpf1_p5_runner.sh.txt`: the staged lead and verdict commands for P5_0 and P5_1, each started only after twelve 10-second load samples under 18 in a row (SC's rule for the night) with the talk-room lock free; load before and after logged. GRM paused its teacher for the gap. 04:28:41 to 04:43:33 local. Run 1's refused P5 outputs were moved to `$TMPDIR/gpu/run1_refused_P5/` first (the line runner will not overwrite an output); this run's refused P5_1 output is in `$TMPDIR/gpu/run2_refused_P5_1/` and copied here under `P5_1_refused/`.

**P5_0 (0.8B shape, one DeltaNet layer), PASS.** Medians of 31 timed calls, in ms (`P5_0/RESULT.json`); load 6.6 at start and 9.0 at end; `quiet: false` (other projects' Codex seats running):

| L | op | chained steps | composed loop | op / composed (bar 0.1) | op / chained (bar 0.5) | A/A (op / op2) |
|---|---|---|---|---|---|---|
| 207 | 0.552 | 5.619 | 90.192 | 0.0061 | 0.098 | 0.92 |
| 512 | 1.106 | 32.756 | 216.395 | 0.0051 | 0.034 | 1.00 |
| 1,517 | 3.656 | 48.420 | 709.754 | 0.0052 | 0.076 | 0.96 |

The `projected_saving_ms` field (18 x (composed - op), 1,614 ms at L = 207) uses this order's composed loop, which is not GRM's loop and is slower per token than GRM's real prefill as TALK-PROF1 measured it (about 2.7 ms per prompt token for the whole model). It is not a talk number and is not quoted. The talk's seconds come from the joint TALK-PROF1 line with GRM's port.

**P5_1 (4B shape), RED: refused as registered.** `ValueError: load >= 24` at the moment of timing: the 1-minute load was 3 to 5 for three minutes of the registered quiet wait, then rose to 30.6 in the last minute (another project's build). The registered wait (up to 5 minutes for no Codex seat of any project and load at most 8) cannot end early while other projects run seats. To be re-run in another gap.
