# ENG-GDNC promotion record: the chunked Gated DeltaNet training op and the memory readout

**Change.** Branch `gdnc-b1` of the APA fork onto production main `9994ebc45`, which has not moved since the branch was
cut. Rounds:
- ENG-GDNC-D1 (`e8cb5a803`) and D1-F1 (`83218b06c`): the design and the float64 reference (tests only).
- ENG-GDNC-M0 (`6305dc4a0`) with F1 and F2 (`c2d11b0c0`): the memory readout, and the card memory measurement
  (`8a1bc85fe`).
- ENG-GDNC-B1 (`d47487abb`) and its fix rounds:
  - F1 (`530e8b440`): launch-count pin and mutant rows;
  - F2 (`1b334cb15`): REV1's fixes;
  - F3 (`087d9e131`): REV2's fixes.
- ENG-GDNC-T1 (`a028e03bd`, re-sealed `d12630907`): the whole-step probe.
- ENG-GDNC-M0-F3 (`e91761d3c`): M0-REV1's fixes.

Also on the branch:
- the review receipts;
- the lead's card receipts (`f44864148`, `9bcffd07a`, `fafcb6bfd`, `6bc467fda`, `f8a1c3821`);
- the design amendment (`1881c2aa5`);
- this record with the CHANGELOG entries.

The product diff from main is four files:
- `tensor_cuda/src/kernels.cu`: the chunked forward and backward kernels and their launcher (`gdnc::run`), and the
  readout (`memory_stats`, `reset_memory_high`).
- `tensor_cuda/src/bindings.cpp`: the bindings.
- `tensor_cuda/include/tc/core.h`: the declarations.
- `tensor_cuda/tensor_cuda/__init__.py`: `gated_delta_chunked`, `memory_stats` and `reset_memory_high`, in `__all__`.

Tests:
- new: `gdnc_reference.py`, `test_gdnc_reference.py`, `test_gdnc_m0_memory_stats.py`, `test_gdnc_b1_refusals.py`,
  `test_gdnc_b1f2_guard.py`, `test_gdnc_b1f3_scratch.py`, `test_gdnc_m0f3_slot.py`;
- changed: `test_eng8h_host_guard.py`, whose launch-count pin moves from 201 to 216 after a census of the 15 new
  guarded launches.

The rest is harness scripts (`scripts/gdnc_*`), orders and receipts. No tc_signal file changes.

**Why.** GRM's ranked list, line 8: tuning on our own engine. The owner ruled on 12-29 that it is the default. The
DeltaNet layers of the 0.8B and 4B could not be trained on the engine: a per-token graph holds 87.9 GiB per row at
1,000 tokens (ARMA-CENSUS1).

**What changes for callers.**
- New `tensor_cuda.gated_delta_chunked(q, k, v, a, b, A_neg, dt_bias)` -> `out`:
  - fp32, from a zero state, CUDA only;
  - under grad it records one node with gradients for q, k, v, a and b;
  - A_neg and dt_bias are refused if they require grad.
- New `tensor_cuda.memory_stats()` and `tensor_cuda.reset_memory_high()`.
- `gated_delta_step` and `gated_delta_prefill` give the same results as before, bit for bit on 12 rows (G7, both
  card runs).
- No default or signature changes.
- The talk room pins the engine module by hash. GRM re-pins it (room4, packages rebuilt for E4, parity on E4) in the
  same window.

**Evidence.**
- **CPU.**
  - Existing suites unchanged: 7,702 IDs (B1 and F2), 7,730 E3 IDs (F3 and M0-F3).
  - Every planted fault was killed by its row.
  - E4 is built from a git archive of the tip's trees (`artifacts/gdnc_m0_f3/BUILD_E4.json`).
  - E4's device code is identical to E3's: 855 functions, 0 SASS differences.
- **Card** (lead runs in GRM's blocks):
  - B1 run 1, and the F3 run on E3:
    - 714 accuracy rows at C = 128 and 64, strong forgetting gates included;
    - worst error 0.0038 of the limit for the output and at most 0.0011 for any gradient;
    - retained bytes exactly the entry states plus the output;
    - backward peak 0.72 to 0.93 of the design budget;
    - autograd and the existing ops bit for bit;
    - all eight planted faults caught.
  - M0-F3 line G on E4:
    - the readout and gated-delta tests pass;
    - the op is bit for bit equal to E3.
- **One real training step** (ENG-GDNC-T1, LoRA rank 16, layer replay, dense attention, GRM's 4-bit packages):
  - seconds per step at 2,400 / 1,601 / 1,000 / 386 tokens:
    - 4B: 7.37 / 4.85 / 3.21 / 1.73;
    - 0.8B: 2.08 / 1.31 / 0.79 / 0.38;
  - on the card at peak: 4B 11.57 GB at 2,400 tokens, 0.8B 4.88 GB;
  - every adapter's gradient was live.
- **Reviews:** see `REVIEW_RECEIPT.json`. These are three blind reviews of the op, two of the readout, a Claude
  stand-in confirm of the readout fix, and a Codex confirm of the fix's product diff.

**Approval.** The owner answered via Ember on 2026-12-31 (Discord message 1588219569137254556), verbatim: "A— let’s
get it ON!!! I’m excited to see all the progress!" Option A was: install, then teach the small one and after it the
4B. Review waiver for the 8-line readout fix, owner via Ember 2026-12-31, Discord message 1588244471546511411, verbatim: "A— you can ship it. It’s fine… you can run encoded review if you want before installing it, we have the usage" (option A: install today on the Claude review). The offered Codex confirm then ran: ENG-GDNC-M0-REV2C PASS, 0 findings.

**Module to install:** E4, `ef8f53f99ebe524c521e81652e737ef2deddb4e340a52ce759c71bbb67cfa214`. A read-only copy is at
`Fork/engine_keep/gdnc_m0f3_E4_ef8f53f9`.

**Way back:** today's module `fc0970e9`, with its package byte-copied at `Fork/engine_keep/prod_9994ebc4_fc0970e9`.
The old module is also kept beside the installed one as `.pre-<stamp>-fc0970e9`. GRM's room2 and room3, with their
packages, stay pinned to it.
