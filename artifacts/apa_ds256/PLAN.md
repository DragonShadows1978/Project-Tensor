# APA DS256 implementation plan · 2026-12-14

Base 6b5c257a. Add an opt-in native width adapter to the packed decode session.
Delegate D128 to the shipped session unchanged. For D256 retain the BF16
cache, TQ4 tables and packed keys, scale 1/16, row-prefix selection at
delta 8.1, and single-producer seed/append/decode semantics. Keep one
softmax over complete scores. No consumer default change. No new model.
This plan freezes the gates before execution. Changes of method go in LEDGER.md.

1. CPU first. Deterministic synthetic D128 and D256 fixtures including
   partial tiles, grouped heads, heterogeneous keys and a high second-half
   signal. Check the packed/refine rule against independent dense stable
   double attention on BF16 inputs. Check that a selective case exercises
   both sides. Invalid geometry must fail. CPU establishes the algorithm
   only. After baseline, mutate the width, scale and head mapping in test
   copies. Require detection of at least 80% of non-error mutants.
2. GPU synthetic before model data. Same inputs for legacy and adapter
   D128, require identical output bytes. Check both widths against dense,
   append vs seed, rejected overflow and empty decode. Confirm that a
   partial tile and a multi-head batch work. Any mismatch in D128 bytes
   or incorrect acceptance is a failure.
3. On one RTX 5090, capture post-RoPE Q/K and projected V before KV
   quantization from a disposable Qwen4 35B-A3B run on non-private text.
   For each of ten attention layers, replay one last query over prefixes
   of 2048 and 16384 positions including self, all 16 heads and 2 KV
   heads. Verify complete coverage. Compare against dense attention over
   that prefix, independent of the model's sparse selection. Report the
   fraction of query/key pairs refined, cache and scratch bytes, and
   accuracy. No GDN, output quality, or end-to-end throughput claim.
4. Accuracy gate for each synthetic case and layer/length is finite output
   and relative L2 <= 0.05 versus dense double reference on the same BF16
   operands. Report actual errors. For timing, interleave warm repeated
   runs in one process, at least 11 pairs per layer, alternating first
   arm. Compare to dense FP32 attention, identify the implementation,
   timing boundary and exclusions. No minimum speedup or memory saving.
5. Preserve negative findings. Stop on a failed gate, record the original
   failure and do not relax it. Build or plumbing errors may be diagnosed
   and corrected before scoring. No model replay on failed synthetic.
   Restore the original service and verify executable hash and streaming
   reply after any pause, including on failure. Report author-run evidence
   separately from independent review. Submit results for review only.
