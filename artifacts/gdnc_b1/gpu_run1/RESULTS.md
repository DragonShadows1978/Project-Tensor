# ENG-GDNC-B1 card run 1 (lead run, GRM block T54)

Lines ran 04:50:05 to 04:51:53 local on 2026-12-31, on the manifest re-sealed at `88d8a9fa2`, with modules
B `b21859ae`, E `bee6aa4c`, E64 `94344e15` and M `4189d3cb`. The talk-room lock was free before every line. Load
12.7 to 15.1 at the line starts. Runner and its logs are under `runner/`; per-line receipts under each line's folder.
Device arrays (`*.npz`) are held back; their sha256s are in `NPZ_HELD_BACK.sha256`.

All eight registered verdicts PASS (`runner/after_all.log.txt`). The numbers below were recomputed by the lead from
the RESULT.json files.

| Line | Bar | Result |
|---|---|---|
| G12_128 (C = 128, 324 rows) | out <= 3e-4, dq/dk/dv <= 1e-3, da/db <= 2e-3 | worst error / bar: out 0.0142, dq 0.0045, dk 0.0055, dv 0.0048, da 0.0048, db 0.0031; all finite; da exactly 0 at L = 1 |
| G12_64 (C = 64, 274 rows) | same | worst error / bar: out 0.0101, dq 0.0026, dk 0.0020, dv 0.0023, da 0.0023, db 0.0011 |
| G3 memory | retained <= 1.05 x formula; backward peak <= 1.05 x budget; release within 1 MiB | retained equals S + out to the byte on all six rows; backward peak 0.716 to 0.929 of the budget; released 0 |
| G4 autograd | leaves' grads bitwise the VJP's return | 5 of 5 bitwise at L = 33 and 386; frozen operands refused; no node and nothing kept without grad |
| G7 existing ops | bitwise B vs E | 12 of 12 rows bitwise (step and prefill, both shapes, zero and seeded states) |
| S2 GPU test files | 0 failures | 75 collected, 75 passed |
| M mutants | each killed on its row, with its marker | mK1 out 680 x bar, mK2 dv 212, mK3 out 4,509, mK4 db 1,512, mK5 dv 340, mK6 dk 155; unset M equals E on all six rows |
| P5 speed (no bar) | timed only under load 18 | forward plus backward, one 0.8B layer: L = 386 median 7.14 ms, L = 2,400 median 29.39 ms (load 14.0 to 14.1) |

G3 rows (bytes):

| Row | Retained | S + out | Backward peak | Budget |
|---|---:|---:|---:|---:|
| 0.8B, 386 | 7,356,416 | 7,356,416 | 34,783,488 | 48,579,072 |
| 0.8B, 2,400 | 39,583,744 | 39,583,744 | 138,240,000 | 164,585,472 |
| 0.8B, 6,000 | 98,435,072 | 98,435,072 | 345,600,000 | 371,945,472 |
| 4B, 386 | 14,712,832 | 14,712,832 | 63,242,752 | 84,509,696 |
| 4B, 2,400 | 79,167,488 | 79,167,488 | 197,836,800 | 250,527,744 |
| 4B, 6,000 | 196,870,144 | 196,870,144 | 494,592,000 | 547,282,944 |

Note on the retained bar: the design's formula adds `other32` (the fp32 operand bytes) because a training row keeps
its inputs anyway. The measurement starts after the inputs exist, so it reads only what the op adds: exactly the
entry bank and the output. A copy of the inputs would show here as extra bytes; there are none.
