# APA-DS1DEF promotion record: the engine-owned APA decode session (`ApaDecodeSession`)

**Change.** Branch `ds1def` of the APA fork, product last changed at `f9b2b5ae7`, onto production main `6010c96e`.
Main has not moved since DS1DEF branched from it, so the merged engine tree equals the tree that was tested (Build P).

The engine diff from main is 6 files in `tensor_cuda/` (+350/−14):
- `include/tc/ops.h`;
- `src/bindings.cpp`;
- `src/apa_spo/eb3.cuh`;
- `src/apa_spo/packed_launcher.cuh`;
- the package `__init__.py`;
- the new `tensor_cuda/apa_decode_session.py`.

It also adds one new test, `tests/test_apa_ds1def_host.py` (99 tests), and CHANGELOG entries. The rest of the merge is
receipts under `artifacts/apa_ds1def*` and `lead/`, the orders, and the lane's harness scripts
(`scripts/apa_ds1def_*`).

**Why.** The owner's decode target is within 1.x of flash. DS1 (merged 2026-12-06) let APA decode read K and V in place
behind the experimental switch. The owner then chose option A on 2026-12-06 14:10 EST: "A is fine". Option A is to
build the decode session in the fork: the engine owns the cache, and the path runs without the experimental switch.
No consumer default changes until APA's cache is smaller than flash's.

**What it adds.** `ApaDecodeSession(capacity, *, batch, heads, kv_heads, scale, device="cuda", v_capacity=None,
packed_capacity=None)` with `seed_prefill(k, v)`, `append(k_new, v_new)`, `decode(q)` and `visible_capacity`.
- **Admitted profile, enforced natively:** BF16; D = VD = 128; GQA with H/KVH from 2 to 8, divisible; L = 1; EB3
  variant 0, row carry, delta 8.1; `scale` must be float32(1/sqrt(128)).
- **Refusals:** every one precedes any CUDA call, except one `cudaGetDevice` before the device refusal. Every message
  starts with `ApaDecodeSession: `.
- **Legacy entries:** signatures, defaults, refusals and outcomes are unchanged. All 839 existing sm89 functions keep
  identical SASS.

**Scope.**
- *Covers:* the session and the natives behind it, on CPU and GPU (Qwen3-1.7B and Qwen3-4B), with every existing entry
  held identical.
- *Does not cover:*
  - **Any consumer default, adapter or loader.** No consumer calls the session yet. Option A waits for the memory line.
  - EB4 or PF2 in the session.
  - The two-device witness: this machine has one GPU, so it is unscored (A5.4). Its evidence is the reading of the free
    path, which REV2 confirmed.
  - Q-1: the session's rotation prefetch covers head 0's visible rows when S < capacity. This is speed only, has no
    effect on bits or memory, and the speed bar already passes. It is a registered follow-up A/B (APA-DS1DEF-PF1).
  - DS1PORT-ARM-TMP-LEAK, a scratch leak in the lane's harness (not product code).

**Cross-model review coverage.** Codex gpt-6.2-sol wrote the product (I1 rounds 1 and 2, F1, F2). The reviews are in
`artifacts/apa_ds1def_rev1/REPORT.md` and `artifacts/apa_ds1def_rev2/REPORT.md`.
- **REV1** (Claude Opus 5.5, blind; `07107cf8b`) found no BLOCKING defect, and found:
  - MAJOR-1: the session test only ran in the harness;
  - MINOR-1, ruled not a defect;
  - MINOR-2 and MINOR-3: weak tests and no positive control;
  - three NITs and five questions.

  F1 fixed every finding ruled for fixing, plus Q-a to Q-d.
- **REV2** (Claude Opus 5.5, confirm of F1's fix diff; `346829228`): every REV1 finding was fixed as ruled, and the fix
  diff had no BLOCKING, MAJOR or MINOR finding. Its NITs got one fix in F2. Its Q-1 is the open item above.

**Gate evidence.**
- **GPU, T17 (2026-12-07), F1 build, 673 of 673 lines as registered** (receipts `833c4745b`):
  - identity of every changed route against B;
  - pitch, prefix, distinct and nonfinite bitwise equality, session against compact;
  - mutants MD1, MD4, MD5 and MD7 caught;
  - lifecycle and legacy contracts;
  - copy counts (no prefix copy) on every cell.

  Speed, SESSION over FLASH per decode token (owner's bar: upper95 under 2.0):

  | cell | capacity | ratio | upper95 |
  |---|---|---|---|
  | q17/2048 | stop row | 1.072 | 1.086 |
  | q17/8192 | stop row | 1.081 | 1.103 |
  | q17/32768 | stop row | 1.085 | 1.098 |
  | q4/2048 | stop row | 1.094 | 1.112 |
  | q4/8192 | stop row | 1.094 | 1.106 |
  | q17/2048 | 32768 | 1.077 | 1.096 |
  | q17/8192 | 32768 | 1.063 | 1.103 |
  | q4/2048 | 16384 | 1.069 | 1.128 |
  | q4/8192 | 16384 | 1.127 | 1.166 |

  The old compact SP path is 1.959× flash at q17/32768.

  Quality: pooled KL(FLASH‖session) over the FP32-vs-flash floor is 1.014 (q17) and 1.017 (q4), against AB-1's bar of
  1.5.

  GPU suite: 246 shards, 6,974 IDs per arm, zero B/P differences.
- **GPU, T16 (2026-12-06), round 2 build, 625 of 625 lines** (`868dde5ff`): speed 1.095 to 1.146, same quality, same
  suite result.
- **CPU (F1, with F2 additions):**
  - G1: 56 refusal cases, B = P;
  - G3: 40 cases, plus F2's 3 witnesses;
  - R9: 839 of 839 identical SASS;
  - G7: 6,348 shared suite IDs equal, and the session's 99 tests pass in a plain production run;
  - 21 registered mutants killed.
- **Archive check (L160):** in `git archive a3b0a3ac0`, 264 of 264 engine-tree sources equal the tested P build's
  source map.
- **F2's module:** equal to F1's except for nvcc's build-keyed module tags. All 20 moved host references resolve to
  the same normalized string (`lead/ds1def_gpu/F2_MODULE_EQUIV.json`).

**Lessons registered on the way.** SC made order-lint require L79's four parts and extended L125 to require a prelude
run, after the lead's T16 stops. The ledger records each stop: the visibility check, the 85 s rails, the missing
fixture copy, the stale DS1-catalogue suite IDs, and the capacity rails.

**Install plan** (with the merge, one approval, as for DS1):
1. Merge `reclaim/ds1def` into production main. The merged engine tree equals `f9b2b5ae7`'s.
2. Swap production's engine module for F2's build: `tensor_cuda/build-ds1def/r4/P/export/.../_tensor_cuda.cpython-312-x86_64-linux-gnu.so`,
   sha256 `aa608eac55afc71ae3ba9248831dbb0502d6c47e67832e2a0f7239c0bb7cf417`.
   - Before the swap, check that the source commit and the engine paths equal the merge.
   - Keep the installed `4766cc2e` beside it as `.pre-<time>-4766cc2e`. Its engine sources equal main `6010c96e`'s
     (empty diff from DS1's install tree `49f53e558`).
3. Import checks on the installed engine:
   - Tensor's own CPU and GPU smoke;
   - GRM's, GRAPA's and Voice's import of `tensor_cuda` (each lead mailed).
   - `ApaDecodeSession` is new, so no consumer path changes.
4. Push the merge after screening.

**Approval.** Asked 2026-12-07 20:10 EST via Ember (`20261207-201018_Project-Tensor_ds1def-merge-install.md`):
A = merge and install now, with import checks for GRM, GRAPA and Voice, the current engine kept for rollback;
B = hold it in the fork and merge it with the memory line later. Reply 2026-12-08 06:01:50 EST (Discord
1579815266131382364, via Ember, author verified), verbatim: "A- merge".
