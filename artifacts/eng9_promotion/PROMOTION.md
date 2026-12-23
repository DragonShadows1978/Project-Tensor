# ENG9 promotion record: autograd and engine backlog fixes from ENG9-A, ENG9-B and ENG9-C

**Change.** Branch `eng9prom` of the APA fork onto production main `6f23891f`, which has not moved since the three
lanes branched from it. The assembly merges:
- eng9c `66a3fc54e` (the branch the assembly is cut on);
- eng9a `fe81934e0` (`25d4e75b0`);
- eng9b `bbb556f72` (`a587cbb98`), which carries SP4G-PIN2 (`77203eeec`, merged into eng9b at `b64eeb39d` under lead
  ruling R-P1 (a)).
Both assembly merges were clean, and no engine file is changed by both sides. On top sit the merge check ENG9-M1
(receipts only) and the CHANGELOG entries (ENG9P-D1).

The product diff from main is 12 files (+309/−103):
- `tensor_cuda/`: `include/tc/autograd.h`, `src/autograd.cpp`, `src/ops.cpp`, `src/bindings.cpp`, `src/gemm_apa.cu`
  and the package's `nn.py` (one comment line);
- `tc_signal/`: `src/bindings.cpp`, `src/dlpack_operand.cpp`, `src/dlpack_operand.h`, `src/lstm_bindings.cpp`, and the
  package's `__init__.py` and `_conv_backward.py`.

It also carries the lanes' test files (16 changed or new under `tensor_cuda/tests/` and `tc_signal/tests/`), the four
SP4G tests moved to the lab, 6 entries in `tensor_cuda/CHANGELOG.md`, a new `tc_signal/CHANGELOG.md` with 2 entries,
and the two ENG9 S0 surveys under `docs/`. The rest is receipts under `artifacts/`, orders and harness scripts.

**Why.** The owner's standing direction is that real defects are fixed, never waived. ENG9 S0-A and S0-B (surveys of
production main `6f23891f`) found these live:
- **ENG9-A** (ENG-FROZEN-ACCUM, ENG-GRADMODE-GLOBAL): operands that were frozen received gradients, and grad mode was
  one process-wide switch. Now an operand receives a gradient only when its edge was active at the forward and it still
  requires grad at the start of that backward call, and `no_grad` / `set_grad_enabled` act on the calling thread.
- **ENG9-C** (ENG-SAVED-VERSION): a backward read saved inputs without noticing later in-place writes, so it could
  return wrong gradients silently. Each op that reads caller-writable storage now declares saved slots, and the
  backward refuses with `<op> backward: saved tensor <slot> was modified in place after the forward (revision <r0>,
  now <r1>)` before it runs that op's closure. The per-variant reader sets of `apa_selective_train` follow a
  kernel-source census (ENG9C-F1).
- **ENG9-B** (backlog rows): `gemm_apa`'s causal `row0` bound could overflow near INT64_MAX; the int4 test's bit-exact
  claim is replaced by tx3-f1's contract test; tc_signal's at-exit guard no longer prints a `synchronize()` failure in
  a process that has no CUDA device and never asked tc_signal for device work.

**What changes for callers.**
- Frozen tensors no longer receive `.grad`. Trained parameters' gradients are unchanged.
- Grad mode is per thread; every new thread starts with grad on.
- A backward raises `RuntimeError` when storage it reads was written in place (through the engine or
  `mark_modified()`) between that op's forward and its backward. Writers that bump no revision (DLPack foreign writes,
  raw `data_ptr`, APA `packed_append` codes and scales, tc_signal `out=`) are not covered; callers still call
  `mark_modified()` after them.
- An out-of-range causal `row0` near INT64_MAX is refused before any CUDA call; no in-range result changes.
- tc_signal: `_conv_backward.py`'s sha256 changes, and a no-device process calling `build_info()`, a config function or
  a public backward function now also logs the exit line.
- No consumer default or signature changes. Consumer notices went to GRM, GRAPA and Voice on 2026-12-22.

**Scope.**
- *Covers:* the 12 product files and the lanes' tests, on CPU (two lanes) and GPU, with every production-suite ID held
  to an expectation table sealed before the run; GRAPA's and Voice's gradients on the merged stack, bitwise against
  a build of production's source through the two-step chain under Gate evidence.
- *Does not cover:*
  - writers that bump no revision (R-S3, above), leaf writes (R-S4) and `nan_to_num` (R-S5); `attach_vjp` and
    `checkpoint` keep their own checks (R-S6);
  - speed: ENG9-C's host-side timing (median 1.029 against a 1.015 null, without the quiet-machine gate) is the only
    measurement; no lane measured the merged engine's GPU speed;
  - GRM's training paths against the saved-input check: GRM will check them after P2, before it moves to this engine;
  - the open items carried by the register (EB-NORM-GUARD, APPEND-REVISION, W1B-DEFAULT-SKIP, PX1-SP-CARRY, the R-S1
    residuals and `note_raised_at_exit`).

**Cross-model review coverage.** Claude Opus 5.5 seats wrote ENG9-A, ENG9A-F1, ENG9-B and ENG9-C, and Claude Opus 5.6
seats wrote ENG9B-F1 and ENG9C-F1. Claude Sonnet 5.5 seats wrote SP4G-PIN2 (tests) and ENG9P-D1 (docs). Every review
is by another model; the receipts are in `REVIEW_RECEIPT.json`.
- **ENG9-A:** REV1 (Gemini 4 Carbon high via agy, `ad0920d45`) found no BLOCKING or MAJOR finding and three to fix;
  REV2 (Gemini, `fe81934e0`) found F01 to F03 fixed and nothing new.
- **ENG9-B:** REV1 r2 (Gemini, `eb59f90f8`) rejected with 1 MAJOR, 2 MINOR and 2 NIT; REV2 (Gemini, `bbb556f72`)
  found F01 to F05 fixed and nothing new.
- **ENG9-C:** REV1 (Gemini, `143c34475`) found 0 BLOCKING, 0 MAJOR, 2 MINOR and 2 NIT; REV2 (Codex gpt-6.3-astra high,
  `66a3fc54e`) found F01 to F04 fixed and nothing new.

**Gate evidence.**
- **Each lane on its own tree, GPU lead-run:** ENG9-A `5e9732129` (11 of 11) and ENG9A-F1 `8186d6293` (8 of 8);
  ENG9-B `ad32b293a` (18 of 18) and ENG9B-F1 GBF8 `102078483` (3 of 3); ENG9-C `b44335e2d` (10 of 10) and ENG9C-F1
  `258df1b54` (9 of 9). Every line exit 0; the ENG9C-F1 suite verdict's added message rule is classified in
  `artifacts/eng9c_f1/GPU_LEAD_NOTE.md` (registered bar met), and ENG9C-REV2 agreed.
- **The merged engine (ENG9-M1):**
  - Build P (engine module `bf2318ae…`) is a new build of `a587cbb98`. Its source proof shows 50 of 50 blobs equal, and
    its CMake cache has no key that differs from Build D's. tc_signal Build SF (`b8f39587…`) is reused; its sources
    equal `a587cbb98`'s.
  - CPU (`f4356c97a`), lanes 99 and empty: core 7,394 IDs and tc_signal 447 IDs each, 0 unexpected against the table
    sealed before the first run, class R 0, class M 0. The lead re-ran the classifier on a git archive of the receipts
    commit (`artifacts/eng9m1/L160_RERUN.md`): same verdict, and byte-equal with the held-back local files overlaid.
  - GPU (`f5c221807`, lead-run 2026-12-22 11:35 to 12:21 EST while GRM's P2 is paused; GRM told before and after): 16
    of 16 lines exit 0 on the first attempt.
    - GPU suite lane: core 7,399 IDs and tc_signal 1,226 IDs, 0 unexpected. The 109 core failures are a subset of the
      113 that fail on the installed engine in ENG8-M1's GPU run; the other 4 are the SP4G tests that moved to the lab.
      So the change adds no failure.
    - `gf1_values_P` PASS: the `apa_selective_train` reader sets hold on the device (26 gated cells, 60 control cells).
    - `gf8_voice_P`: 0 of 275 gradient arrays differ from Build B, each arm with its own tc_signal (P: SF; B: a fork
      build of main's tc_signal, `e258e785`).
    - `gf8_grapa_P`: 0 of 338 gradient arrays differ from Build B.
    - Build B (`6220d493`) is built from `761f71418`, the ENG9-A tip after ENG9A-F1, not from production main. The
      link to production is ENG9A-F1's own lines (`8186d6293`) against its Build B, built from `f934e7061`, whose
      engine source is production main's: `ga6_grapa_F` 338 and `ga6_voice_F` 275 gradient arrays bitwise equal, with
      a clean B-against-B floor and frozen operands holding no `.grad` by design. So, by those two bitwise steps, the merged stack's trained
      gradients for both consumers equal those of production's source.
- **Engine identity:** every commit after `a587cbb98` changes receipts, orders, harness scripts or CHANGELOG files only. `git diff
  --quiet a587cbb98 <tip>` over Build P's 49 recorded sources and over `tc_signal/{src,include,CMakeLists.txt,tc_signal}`
  exits 0, so Build P and Build SF are the builds of the promoted code.

**Install plan** (with the merge, one approval):
1. Merge `reclaim/eng9prom` into production main.
2. Swap both compiled modules, checking first that the merged source paths equal `a587cbb98`'s:
   - engine: Build P, `tensor_cuda/build-eng9m1/P/module/_tensor_cuda.cpython-312-x86_64-linux-gnu.so` in the eng9c
     worktree, sha256 `bf2318ae…`; keep the installed `557187c1` beside it as `.pre-<time>-557187c1`;
   - tc_signal: Build SF, `tc_signal/build-eng9b-f1/SF/pkg/tc_signal/_tc_signal.cpython-312-x86_64-linux-gnu.so` in the
     eng9b worktree, sha256 `b8f39587…`; keep the installed `920c2ab6` beside it. This swap is required: the merged
     `tc_signal/__init__.py` calls the new native exit entry.
3. Import checks on the installed modules: Tensor's CPU and GPU smoke, and GRM's, GRAPA's and Voice's import of
   `tensor_cuda` and `tc_signal`; Voice runs its 7-test forward smoke. Mail each lead before and after.
4. Push the merge after screening.

**Timing.** GRM's P2 freezes pin the engine module `557187c1` and are checked as each P2 line starts. GRM asks that
the install wait until P2's line 11 ends and will mail the go (GRM, 2026-12-22 12:24). P2 launched at about 12:35
on 12-22, so installing earlier is no longer an option. Installing earlier means GRM
redoes its P2 pre-seal block on `bf2318ae` (about 2.5 h of GPU) and re-seals before launch. Voice needs no pin change
and asks that its R4b candidate build stay in place until its gradient-path move is done.

**Approval.** Asked 2026-12-22 12:37 EST via Ember (`20261222-123759_Project-Tensor_eng9-merge-install.md`): A = approve;
merge and install on GRM's go after P2's GPU part, with today's engine kept for rollback and import checks for GRM,
GRAPA and Voice; B = hold it in the fork. Recommended A. Reply 2026-12-22 12:38:48 EST (Discord 1584988592424616107, via
Ember, author verified), verbatim: "A— is good". The merge and install run on GRM's mail that P2's line 11 has ended.
