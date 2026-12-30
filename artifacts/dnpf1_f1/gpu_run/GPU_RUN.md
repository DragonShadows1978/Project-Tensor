# ENG-DNPF1-F1 GPU lines (lead runner, GRM pause after the teacher's note check)

Plan `artifacts/dnpf1_f1/GPU_LINES.json`; build E b972de1c and build B 6304c605 (run 1's modules). Lead runner `lead_run/dnpf1f1_runner.sh.txt` (staged lead and verdict commands; waits while the talk-room lock is held; it was free throughout), scope MemoryMax=8G, 03:38:43 to 03:41:27 local. 1-minute load 19 to 22; every line `quiet: false` (other projects' Codex seats running).

| Line | Covers | Verdict |
|---|---|---|
| P4F | accuracy, normwise, fresh draws, device null | PASS, 74 of 74 rows |
| S2_3A | first five APA test files of S2_3, arms B and E | PASS |
| S2_3B | last five APA test files of S2_3, arms B and E | PASS |

**P4F numbers** (from `P4F/RESULT.json`): the device null (the composed loop at B = 1 against the same row inside a B = 2 batch) is 0 on every row for both outputs, so the bar's floor term is the rounding term 4 x 2^-24 = 2.38e-7. Largest normwise error of the op: `out` 4.6e-7 (composed loop 8.9e-7), `new_state` 2.2e-7 (composed 2.4e-7). The op's error is at most the composed loop's on 63 of 74 rows for `out` and 48 of 74 for `new_state`; the largest ratio, 3.0 on `out`, is on a row where both errors sit under the rounding floor.

Run 1's P4 and S2_3 keep their RED verdicts (`artifacts/dnpf1/gpu_run1/GPU_RUN1.md`). Still to run: P5_0 and P5_1 (timing), which need a 1-minute load under 24.
