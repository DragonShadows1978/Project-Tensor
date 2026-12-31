# ENG-GDNC-T1 card run 1 (lead run, GRM block T57)

Lines ran 09:40:07 to 09:51:10 local on 2026-12-31, from the manifest at `d12630907` (timed job at nice 0). The
module was E3 `93e3d27c` on every row. GRM's archive was `293a0c0a`, with packages `A4-gptq-128` (0.8B) and
`4B-A4-gptq-128` (4B). The talk-room lock was free before every line.

All nine verdicts PASS (`runner/*.verdict.log.txt`). On every row:
- the loss is finite;
- all adapter factors have finite, nonzero gradients (400 on the 4B, 300 on the 0.8B);
- the chunked op ran on every DeltaNet layer in every step (24 or 18 per step);
- the dense route ran on every full-attention layer.

The lead recomputed the numbers below from each row's `RESULT.json`.

Each row is one LoRA rank-16 step: layer replay, dense attention, a 90-token answer loss, then AdamW, with B = 1.
The memory columns mean:
- "Step peak" is the pool's high-water mark during the timed steps. It includes the adapters and their optimizer
  state (the "baseline" column).
- "On the card at peak" is weights + residual + the pool's reserved high mark, which is the pool's actual hold
  including its cached slack.
- "Free" is the card's 12.45 GB minus that.

| Row | Weights | Baseline | Step peak (pool used) | On the card at peak | Free | Seconds per step (median of 3) | Load at start / end |
|---|---:|---:|---:|---:|---:|---:|---|
| 4B, 2,400 | 2.39 GB | 0.60 GB | 7.91 GB | 11.57 GB | 0.88 GB | 7.37 | 15.3 / 12.2 |
| 4B, 1,601 | 2.39 | 0.59 | 4.44 | 7.98 | 4.47 | 4.85 | 14.8 / 16.8 |
| 4B, 1,000 | 2.39 | 0.58 | 3.91 | 9.26 | 3.19 | not timed (load 19.0) | 19.0 / 19.2 |
| 4B, 386 | 2.39 | 0.58 | 3.68 | 8.89 | 3.56 | not timed (load 18.3) | 18.3 / 18.2 |
| 0.8B, 2,400 | 0.43 | 0.28 | 3.67 | 4.88 | 7.58 | not timed (load 19.2) | 19.2 / 18.2 |
| 0.8B, 1,601 | 0.43 | 0.27 | 2.02 | 3.90 | 8.55 | 1.31 | 14.7 / 14.0 |
| 0.8B, 1,000 | 0.43 | 0.26 | 1.89 | 3.70 | 8.75 | 0.79 | 15.8 / 16.4 |
| 0.8B, 386 | 0.43 | 0.26 | 1.81 | 3.50 | 8.95 | 0.38 | 16.2 / 16.2 |

The loss fell on every step of every row, which shows the adapters change the output. For example, the 4B at 2,400
went 14.32, 12.76, 11.59, 10.22, and the 0.8B at 2,400 went 15.33, 13.07, 11.38, 9.68. The tokens are synthetic and
the row is the same each step, so this is no quality number.

T0, replay against the plain graph (0.8B, first 4 layers, L = 129, report only): the losses are bitwise equal, and
the 50 adapter gradients differ by at most 6.4e-6 in the error metric.

Three rows waited the full 5 minutes for a load under 18 and recorded "not timed": 4B at 1,000 and 386, and 0.8B at
2,400. Their memory is measured. Their seconds need a re-run under a quieter load.

M0's inventory (planning counts reserved on the card) had put the 4B at 2,400 tokens at 11.96 GB and at 1,601 at
8.06 GB. The real step holds 11.57 and 7.98 GB, including the pool's slack.
