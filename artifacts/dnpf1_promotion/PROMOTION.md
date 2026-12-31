# ENG-DNPF1 promotion record: the fused Gated DeltaNet prefill op

**Change.** Branch `dnpf1` of the APA fork onto production main `bc259f73`, which has not moved since the branch was
cut. The branch is ENG-DNPF1 (`610ef55ba`) and its rounds: F1 (`c744aa535`, re-registered GPU lines), F2
(`1c1201029`, timing line re-staged), F3 (`a2450da45`, the first review's fixes), F4 (`62ac17329`, device check among
CUDA operands only), F5 (`de2cdab44`, batch identity rows staged). Also on the branch: the two review receipts
(`950a933c4`, `45041f3e2`), the lead's GPU receipts (`8163be01f`, `8900a41f7`, `11e4f0cc2`, `8fb72ea9e`,
`2541f9afc`), and this record with the CHANGELOG entries.

The product diff from main is five files:
- `tensor_cuda/src/kernels.cu`: the prefill kernel and launcher, the shared per-token routine, and the device check.
- `tensor_cuda/src/bindings.cpp`: binding.
- `tensor_cuda/include/tc/core.h`: declaration.
- `tensor_cuda/tensor_cuda/__init__.py`: `gated_delta_prefill` with its shapes, in `__all__`.
- `tensor_cuda/tensor_cuda/quant.py`: `_norm_ppf` memo with a fork-safe lock.

Tests: `dnpf1_reference.py`, `test_dnpf1_prefill.py` and `test_dnpf1f3_refusals.py` (new) in `tensor_cuda/tests/`. The
rest is harness scripts (`scripts/dnpf1*`), orders and receipts. No tc_signal file changes.

**Why.** TALK-PROF1 (`0c61ec669`) found GRM's per-token Python loop over the Gated DeltaNet recurrence to be the
largest share of the talk's first-word time. The fused step `gated_delta_step` covered decode only. The owner's
direction (12-29, via SC) puts kernel work only toward GRM and Frontier's NPC minds; GRM ranked this line first.

**What changes for callers.**
- New function `tensor_cuda.gated_delta_prefill(q, k, v, a, b, A_neg, dt_bias, state)` -> `(out, new_state)`.
  It is fp32 inference only, CUDA only, refuses before launch, and has no gradient.
- Its outputs and state are bit for bit those of chained `gated_delta_step` calls.
- `gated_delta_step` gives the same results as before, bit for bit on every P2 row.
  - Its refusal for operands on different CUDA devices is new; before, those calls reached the launch (REV1 F1).
  - Mixed host and CUDA operands keep ENG8-H's uniform host-storage message.
- `_norm_ppf` returns the same bits, cached.
- No default or signature changes. GRM's port calls the op behind `GRM_PREFILL_OP` (default on in GRM's change, `off`
  restores the loop).

**Evidence.**
- **CPU.**
  - Existing suites: 7,501 IDs (ENG-DNPF1) and 7,655 IDs (F3, F4), 0 outcome differences against production.
  - Mutants killed by their named rows.
  - E'' (`fc0970e9`) is built from a git archive whose 49 recorded build files equal the branch tip's, and CMakeLists
    is unchanged.
- **GPU** (lead runs in GRM's card blocks).
  - Run 1: P13 identity, chunks, contract and refusals (78 rows), P2 (the step unchanged against build B), M, S2_1 and
    S2_2 PASS.
  - F1: P4F normwise accuracy (74/74, device null 0), S2_3A and S2_3B PASS.
  - P5_0: the 0.8B layer at 207 tokens, 0.552 ms against 5.6 chained and 90.2 composed.
  - P5_1F: the 4B layer at 207 tokens, 1.031 ms against 36.3 chained and 215.2 composed.
  - Gap 2 on E'':
    - G1: E'' equals E on 78 rows.
    - G2: the step on E'' equals B.
    - G3: refusals.
    - G4: sixteen mixed host and CUDA calls with their messages.
    - G5: batch 3 and 10 on both layouts.
    - All PASS.
- **Talk** (TALK-PROF2/3, GRM port1 `54b2333b`, same 29 turns, op off -> on).
  - 4B: first word median 1.126 -> 0.236 s, worst 6.865 -> 0.908 s, turn 2.082 -> 0.769 s.
  - 0.8B: first word 0.592 -> 0.058 s.
- **The talk room** (GRM, Frontier's room code, 4B, ten lines). The first answer after a start went 37.6 -> 35.2 s,
  almost all of it the model loading. The other nine: median first word 4.27 -> 0.62 s, slowest 5.67 -> 0.83 s.
- **Behaviour** (Frontier's test on E'', 4B, 311 cases, seeds 1-3, the same repetition penalty in both arms).
  - Passes 72.7 -> 71.2 % (Frontier's limit -3 points).
  - Out of character 9 -> 14 of 912, and wrong fact or price 45 -> 47 of 420 (limit +1 point each). PASS.
  - Paired counts: exact McNemar p 0.13, 0.23 and 0.88.
  - 20 blind pairs: op 9, loop 6, neither 5.
- **GRM's closeness checks** (its registration) were RED as registered.
  - Top-40 words kept on 15 of 29 turns, against production's 13 against itself.
  - Same first token on 27 of 29 turns on the 4B; both misses are near-ties where production also flips.
- **Reviews** (`REVIEW_RECEIPT.json`).
  - ENG-DNPF1-REV1: Claude Opus 5.6, blind, the whole product diff from main. 0 blocking, 1 minor, 3 nits, fixed in
    F3 and F4.
  - ENG-DNPF1-REV2: Claude Opus 5.6, confirm of the fix diff `610ef55ba..62ac17329`. 0 blocking, 0 minor, 1 nit, closed
    under the one-fix rule for nits.
  - The authors are Codex GPT models; each reviewer is a different model from the authors of the diff it read.
- **Module to install:** sha256 `fc0970e9afbc125995c63dffe99b6bfb8f82625bb079d9e9a53181d95dfca9e1`, built by F4
  (`artifacts/dnpf1_f4/BUILD_Epp.json`). sm_89.

**Scope.**
- Covers:
  - the five product files and the three test files above;
  - the harness scripts, orders and receipts on the branch;
  - the CHANGELOG entries;
  - the install of module `fc0970e9` as production's engine module.
- Does not cover:
  - GRM's port, a separate GRM promotion with its own review;
  - tc_signal, which is unchanged and stays `b8f39587`;
  - a backward for the op (inference only; ENG-GDNC is the training design);
  - REV2's nit N1 (four limit refusals without the value);
  - multi-GPU runs: the device refusal is tested by its message rows on one card;
  - the open register rows and consumer code.

**Approval.** The owner replied through Ember on 2026-12-30, Discord message 1587923436209180895, to the request
`20261230-133512_Project-Tensor_dnpf1-install-request.md`. Reply, verbatim: "A— is fine". Option A: install both now,
Tensor's engine step and GRM's change that uses it.

**Install and rollback.** Merge and install happen in one step, in a window agreed with GRM.
- Before the swap, today's package (main `bc259f73` with module `4a839892`) is kept read-only at
  `Fork/engine_keep/prod_bc259f73_4a839892/`, for GRM's lanes that stay on it.
- The swap checks that HEAD is the merge commit and that its tree equals this record's commit. It checks the module's
  sha256, copies the module into place and keeps the previous one as `_tensor_cuda...so.pre-<stamp>-4a839892`.
- After the swap: a no-device import from the production path, consumer import checks (GRM, GRAPA, Voice), and GRM's
  re-pin with its LDR1 parity lines.
- To roll back, rename the kept module back into place. GRM's `GRM_PREFILL_OP=off` restores the loop without a
  reinstall.
