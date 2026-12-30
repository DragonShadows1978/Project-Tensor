# ENG-DNPF1 GPU lines, run 1 (lead runner, GRM block T51)

Plan `artifacts/dnpf1/GPU_LINES.json` as staged by the seat; modules B 6304c605, E b972de1c, mutant 8960594f. The lead runner (`lead_run/dnpf1_runner.sh.txt`) ran the staged lead and verdict commands in the order P13, P2, P4, M, S2_1, S2_2, S2_3, P5_0, P5_1 (timing lines last), inside a MemoryMax=8G scope, 02:34:55 to 02:52:02 local. The host was loaded throughout (1-minute load 21 to 32; 8 or more Codex seats of other projects running), so every line carries `quiet: false`.

| Line | Covers | Verdict | Cause |
|---|---|---|---|
| P13 | op bitwise to chained steps, chunk chain, functional contract, refusals | PASS | |
| P2 | step on build E bitwise to build B | PASS | |
| P4 | float64 accuracy, op against the composed loop | RED | 12 of 74 rows fail the bar on the per-element relative metric (below) |
| M | unset control and device mutants mP1-mP5 | PASS | |
| S2_1 | step, operand contracts, new tests, APA | PASS | |
| S2_2 | APA suites | PASS | |
| S2_3 | APA suites | RED | inner timeout 110 s hit (rc 124): arm B finished (357 passed), arm E was cut at load about 30 |
| P5_0 | timing, 0.8B shape | RED | refused by its registered load gate: `ValueError: load >= 24` |
| P5_1 | timing, 4B shape | RED | refused by its registered load gate: `ValueError: load >= 24` |

**P4.** The order asked for the max absolute and the max relative error of `out` and `new_state` and set the bar "the op's error is at most 2 x the composed loop's error + 1e-6" on every row. The verdict applies it to both metrics. The relative metric is per element, `max(|x - y| / max(|y|, tiny))`, so a reference entry near zero dominates it. On the 12 failing rows the absolute errors are of the same size for both sides (for example row 0_3_0: state_abs 1.117e-07 for the op and for the composed loop, state_rel 0.168 against 0.075). The order registered no definedness rule for the ratio: a lead registration fault. As registered, P4 is RED.

**S2_3.** The staged inner timeout came from CPU-side time estimates on a quieter host; at load about 30 the E arm needed more than 110 s.

**P5.** Both lines did what was registered: no timing at a 1-minute load of 24 or more.
