# ENG-GDNC-B1-F3 card run (lead run, GRM block T56)

Lines ran from 07:21:04 to 07:28:11 local on 2026-12-31, on the manifest at `087d9e131`, with modules B `b21859ae`,
E3 `93e3d27c`, E3_64 `9a983ab9` and M3 `9bcf9881`. The talk-room lock was free before every line. Load was 19.9 to 23.0
at the line starts; the speed line waited for quiet and started at load 17.7. The runner and its logs are under
`runner/`; per-line receipts are under each line's folder. Device arrays (`*.npz`) are held back, with their sha256s
in `NPZ_HELD_BACK.sha256`.

All eight registered verdicts PASS (`runner/after_all.log.txt`). The lead recomputed the numbers below from the
RESULT.json files.

| Line | Bar | Result |
|---|---|---|
| G12_128 (C = 128, 382 rows, 19 shapes including the strong-gate rows X1 to X5, R and Y1 to Y8) | out <= 3e-4, dq/dk/dv <= 1e-3, da/db <= 2e-3 | worst error / bar: out 0.0038, dq 0.0006, dk 0.0010, dv 0.0011, da 0.0005, db 0.0006; all finite |
| G12_64 (C = 64, 332 rows) | same | worst error / bar: out 0.0038, dq 0.0006, dk 0.0010, dv 0.0011, da 0.0005, db 0.0006 |
| G3 memory | B1's bars | retained equals S + out to the byte on all six rows; backward peak 0.716 to 0.929 of the budget; released 0 |
| G4 autograd | bitwise | B1's rows bitwise; the null pair and both flag-change rows bitwise |
| G7 existing ops | bitwise B vs E3 | 12 of 12 rows |
| S2 GPU test files | 0 failures | 77 collected, 77 passed |
| M mutants | each killed on its row, with its marker | mK1 680, mK2 212, mK3 4,509, mK4 1,512, mK5 340, mK6 155, mK7 84, mK8 10.9 times the bar; unset M3 equals E3 |
| P5 speed (no bar) | timed only under load 18 | one 0.8B layer, forward plus backward: 7.46 ms at L = 386 and 31.58 ms at L = 2,400 (B1: 7.14 and 29.39), load 17.7 to 16.3 |

On the strong-gate rows, the worst error over the bar on any tensor at either chunk length is 0.0038 (out) and
0.0011 (gradients). The review rows had reached 1.3e-3 to 3.3e-1 for the output, and the a gradient up to 3.3e-3,
before the F2 and F3 fixes.
