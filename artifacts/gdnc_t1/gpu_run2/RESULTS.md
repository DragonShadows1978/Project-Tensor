# ENG-GDNC-T1 timing re-run (lead run, GRM block T58)

The three rows that recorded "not timed" in run 1 were re-run with the same sealed lines (manifest `d12630907`, module
E3 `93e3d27c`) from 10:00:06 to 10:02:03 local on 2026-12-31. Their run 1 outputs were moved aside as `*_run1` under the
probe's `$TMPDIR/card/`; run 1's receipts are committed in `fafcb6bfd`. The talk-room lock was free before each line.
All three verdicts PASS, and each now has its seconds.

| Row | Seconds per step (median of 3) | Load at start / end | On the card at peak | Same as run 1 |
|---|---:|---|---:|---|
| 0.8B, 2,400 | 2.08 | 13.8 / 13.2 | 4.88 GB | pool used high and the loss sequence identical |
| 4B, 1,000 | 3.21 | 9.7 / 9.1 | 9.26 GB | identical |
| 4B, 386 | 1.73 | 11.3 / 13.1 | 8.82 GB (run 1: 8.89, pool reserve differs) | pool used high and the loss sequence identical |

The full table, combining run 1 and this run, seconds per step:
- 4B: 7.37 s at 2,400 words, 4.85 s at 1,601, 3.21 s at 1,000, 1.73 s at 386.
- 0.8B: 2.08 s at 2,400, 1.31 s at 1,601, 0.79 s at 1,000, 0.38 s at 386.
