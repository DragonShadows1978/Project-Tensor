# Second joint gap, identity lines (lead runner)

GRM go at 07:30 (port1 HEAD 6916f195, tree clean; teacher paused 07:29:46). Lead runner `lead_run/gap2_runner.sh.txt`, scope MemoryMax=8G, 07:30:25 to 07:32:48 for the identity lines; host load 33 to 35 throughout (identity lines need no quiet host).

| Line | Covers | Verdict |
|---|---|---|
| G1 | E'' (fc0970e9) against E (b972de1c), bit for bit, all 78 identity rows | PASS |
| G2 | `gated_delta_step` on E'' against B (6304c605), bit for bit, 14 rows | PASS |
| G3 | 60 refusal rows on E'' | PASS |
| G4 | 16 mixed host/CUDA calls: the step's message equals B's, the prefill's names the operand | PASS |
| G5 | batch 3 and 10 on the 0.8B and 4B layouts, L = 1, 33, 207, 512: E'' against chained E'' steps and against E, bit for bit; inputs unchanged | PASS |

The timed lines (P5_1F, TALK-PROF2 and TALK-PROF3 before and after) wait for SC's load rule (1-minute load under 18 for two minutes). With the load at 33 to 35, the lead stopped the runner in that gate at 07:33 (no line running) and handed the card back to GRM so the paused teacher could go on. They run in a later gap.
