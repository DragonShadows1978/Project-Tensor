# ENG9B-REV1: cross-model review of the ENG9-B engine round (Gemini seat via agy; read-only; no GPU)

**Dispatched 2026-12-21** from branch `eng9b` at `c89d32bf4`. You are a blind reviewer. A different model (Claude) wrote
ENG9-B, a round of TensorCUDA fixes:
- `gemm_apa`: the causal `row0` bound is rewritten so it cannot overflow, and the query-chunk `row0` is formed only on
  the causal path;
- `test_int4_linear.py` is replaced by a contract test ported from a lab branch, with a NumPy reference;
- `tc_signal`'s at-exit guard stays quiet when no CUDA device exists and no device work was ever requested;
- a stale comment in `nn.py` is removed.

This review is on Gemini because the tc_signal tests use fault-injection hooks and an LD_PRELOAD CUDA-runtime stand-in,
which have stopped Codex review seats before.

YOUR WRITABLE TARGET is `artifacts/eng9b_rev1/` in this worktree, plus the scratch directory `/tmp/eng9brev1_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## Preflight

- creates: /tmp/eng9brev1_scratch/

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b`. Read it in place.

**The diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b diff b64eeb39d c89d32bf4 -- tensor_cuda tc_signal
```

Product files: `tensor_cuda/src/gemm_apa.cu`, `tensor_cuda/tensor_cuda/nn.py`, `tc_signal/src/dlpack_operand.cpp`,
`tc_signal/src/dlpack_operand.h`, `tc_signal/src/bindings.cpp`. Tests: `tensor_cuda/tests/test_int4_linear.py`,
`tensor_cuda/tests/int4_reference.py`, `tensor_cuda/tests/test_eng9b_row0.py`, `tensor_cuda/tests/test_eng9b_verdict_import.py`,
`tc_signal/tests/test_eng9b_exit.py`.

**Read these:**
- The order with the lead's rulings: `orders/ENG9B_ENGINE_BACKLOG_FIXES.md` (R-N1, R-N2 (a), R-N3, R-T1 (a), R-S1 (a),
  R-G1).
- The survey it implements: `docs/ENG9_S0_BACKLOG_SURVEY.md`, sections 10, 13 and 16a.
- The ported test's source branch, for comparison: `git show 7a562b646:tensor_cuda/tests/test_int4_linear.py` and
  `git show 7a562b646:tensor_cuda/tests/int4_reference.py` (read-only git).

**Do not read** (the author's reasoning): `artifacts/eng9b/REPORT.md`, any `LEDGER*` file, any `CHANGELOG.md` entry
for ENG9-B, and `logs/`.

## Questions (each with file:line and evidence)

1. **R-N1 and R-N2, gemm_apa `row0`:**
   - Is the new causal bound exactly equivalent to the old one for every `row0`, `L` and `full_lq` where the old one did
     not overflow, and does it refuse every out-of-range `row0` without an intermediate overflow?
   - Is the refusal made before any allocation, launch or CUDA call, on all three `apa_gemm_selective_*` entries and
     the debug binding?
   - On the non-causal path, is `chunk_row0` (now 0) read anywhere it should have held `row0 + q0`? Does any result on
     an in-range call change?
   - Is there any other arithmetic on `row0`, `L`, `Lq`, `S` or `window` in that path that can still overflow?
2. **R-T1, the int4 contract test:**
   - Is the ported test byte for byte the lab branch's? Does it assert the contract it states (`RN16(RN32(s*q+z))`,
     bitwise) on the device path?
   - Is its NumPy reference right for every group size, nibble order and odd `K` the test uses?
   - Its docstring cites `artifacts/tx3_f1/INT4_CONTRACT.md`. Does that file exist in this tree? If not, what should the
     test cite instead?
3. **R-S1, tc_signal's exit guard:**
   - Does the quiet rule hold only when no device exists, no device work was ever requested and nothing is pending?
     Can a real failure (a lost event, a leaked operand, a pending release, an error from another call) ever be cleared
     without being written?
   - Is every entry point that does device work marked as "device requested" before it can fail? The author lists
     `cublas_config`, `fp32_divide_probe`, `build_info` and `lstm_cublas_config` as not marking it: can any of them
     leave a record that the quiet rule then hides?
   - Are the two flags safe under concurrent use (several threads, the exit runner on another thread), given relaxed
     atomics?
   - Does public `synchronize()` still raise with no device, and does every existing exit-message test
     (`test_fix2_findings.py:155`, `test_fix7_findings.py:292, 303, 356, 545`, `test_fix8_findings.py:458`) still see
     its message?
   - Does `absent_device_code()` call the runtime in a process that never asked for a device, and can that call itself
     leave an error in the runtime's slot?
4. **R-G1:** is the `nn.py` change one comment line only?
5. **Tests:**
   - Do the new tests check what their names say? Does any pass trivially or pass on the base build when it should fail?
   - Is the stand-in faithful for the calls these tests use?
6. **New defects anywhere in the diff:** a wrong result, an abort, a race, an out-of-range index, a hidden failure, or
   changed behaviour outside the rulings.

## Severity

- **BLOCKING:** a wrong result, an abort, a race, an out-of-range access or a hidden failure on a path a caller can
  reach. Name the producing path.
- **MAJOR:** a ruling not implemented as ruled, or a reachable contract violation.
- **MINOR:** a real defect with limited reach.
- **NIT:** style or lean-code issues.

A finding without a producing path or failure scenario is a question.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed. Build E's module is in `tensor_cuda/build-eng9b/E/module/` and its tc_signal build in
  `tc_signal/build-eng9b/SE/`; use them only with the GPU hidden (`CUDA_VISIBLE_DEVICES=99`); otherwise review by
  reading and say so.
- You may run single tests by node ID. Do not run whole files or the suite.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere.
- Never kill a process you did not start.
- Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG9-B implements its rulings as ruled without adding defects, above all without hiding a real
  tc_signal failure at exit.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/orders/ENG9B_ENGINE_BACKLOG_FIXES.md`
- **Exercises:** the diff; optional CPU probes against Build E and tc_signal SE.
- **Does not cover:**
  - the staged GPU lines (lead-run in a GRM-agreed block);
  - the lead's SP4G merge (checked by the round's GB5);
  - ENG9-A (another branch);
  - speed;
  - promotion.
- **Operand census:** the callers of the three `apa_gemm_selective_*` entries and of tc_signal's exit path, in the package
  and the consumer roots (grep only): `/mnt/ForgeRealm/Project-Voice/engine`, `/mnt/ForgeRealm/GRAPA-Native-LLM`,
  `/mnt/ForgeRealm/GraftRepository/core`. List them.
- **Baseline isolation:** the prior product is `b64eeb39d` (production main `6f23891f7` plus the S0 receipts and the
  lead's SP4G merge). The fix is `c89d32bf4`.
- **Required evidence:** `artifacts/eng9b_rev1/REPORT.md` and `artifacts/eng9b_rev1/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives the findings by severity, an answer per question, the probe commands with outputs, and the files
    you read.
- **Forbidden configuration:** GPU use, writes outside the writable target, git writes, deletes, and reading the
  excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** probes run with `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census
    `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests tc_signal` before the first probe.
  - Guard: no probe imports a file with a hit.
  - compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the agy shim's SHIM-RUN line.
- **L64:** reads are this worktree, plus the consumer roots (grep only). Single-test runs read the package, Build E's
  module, tc_signal SE and the stand-in build in TMPDIR.
- **L74:** filter risk off Codex (agy, Gemini 4 Carbon high). The tests use fault-injection hooks and an LD_PRELOAD
  CUDA-runtime stand-in.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes and single tests only).
- **L127:** n/a (agy seat; the seat writes its own report at `artifacts/eng9b_rev1/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng9b_rev1/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- the findings table by severity, with file:line;
- an answer to each of questions 1 to 6;
- the probe commands with exit codes;
- the files you read.
