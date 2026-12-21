# ENG9A-REV1: cross-model review of the ENG9-A autograd round (Gemini seat via agy; read-only; no GPU)

**Dispatched 2026-12-21** from branch `eng9a` at `87dbcca16`. You are a blind reviewer. A different model (Claude) wrote
ENG9-A, a round of TensorCUDA autograd fixes:
- frozen operands no longer receive gradients: `accumulate_grad` adds a gradient only when the edge from the running
  backward node was active at the forward and the operand still requires grad at backward, checked centrally through a
  thread-local "running node";
- grad mode becomes per calling thread (a thread-local that starts enabled on every thread), with the VJP-callback
  override kept.

This review is on Gemini because the round's tests use an LD_PRELOAD CUDA-runtime stand-in and barrier-ordered thread
rows, which have stopped Codex review seats before.

YOUR WRITABLE TARGET is `artifacts/eng9a_rev1/` in this worktree, plus the scratch directory `/tmp/eng9arev1_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## Preflight

- creates: /tmp/eng9arev1_scratch/

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y`. Read it in place.

**The diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y diff f934e7061 87dbcca16 -- tensor_cuda
```

It spans `tensor_cuda/src/autograd.cpp`, `tensor_cuda/include/tc/autograd.h`, one line of
`tensor_cuda/tests/test_eng8h_host_guard.py`, and the new tests `test_eng9a_autograd_state.py` and
`test_eng9a_verdict_import.py`. Part of the `autograd.cpp`/`autograd.h` change is a comment-removal pass.

**Read these:**
- The order with the lead's rulings: `orders/ENG9A_AUTOGRAD_FROZEN_AND_GRADMODE.md` (R-F1 to R-F4, R-G1 to R-G4) and its
  amendment `orders/ENG9A_A1_MA5_KILL_ROW.md`.
- The survey it implements: `docs/ENG9_S0_AUTOGRAD_SURVEY.md`, sections 3 to 5.1.
- The closure census: `artifacts/eng9_s0a/ITEM12_CLOSURE_CENSUS.json`; the grad-mode table:
  `artifacts/eng9_s0a/ITEM13_ENGINE_TABLES.json`.
- Every engine file that calls `accumulate_grad`, `grad_enabled` or `set_grad_enabled`, or builds a node with `from_op`
  (start from `grep -n "accumulate_grad\|grad_enabled\|from_op" tensor_cuda/src/*.cpp tensor_cuda/src/*.cu tensor_cuda/src/*.cuh`).

**Do not read** (the author's reasoning): `artifacts/eng9a/REPORT.md`, any `LEDGER*` file, any `CHANGELOG.md` entry
for ENG9-A, and `logs/`.

## Questions (each with file:line and evidence)

1. **R-F1 = B, which operands receive a gradient:**
   - Does `accumulate_grad` add a gradient exactly when the running node's edge to this Variable was active at the
     forward and the Variable has `requires_grad` at backward?
   - Does any closure accumulate into a Variable that is **not** among the running node's parents (an extra saved
     tensor, a checkpoint input, an `attach_vjp` operand, a view or alias) and so would now lose a gradient it should
     receive? Check every closure in the census; this is the most important question.
   - What happens when the same Variable appears twice among one node's parents with different active flags?
   - Does any code write `.grad` without going through `accumulate_grad`?
2. **R-F2, the running node:**
   - Is it set around every closure call and restored on every exit path: normal return, exception, nested backward
     (checkpoint replay), and a backward started from inside a VJP callback?
   - Can it ever point at a freed node when `accumulate_grad` reads it?
   - Is root seeding outside any running node, so seeds still land (R-F4)?
3. **R-G1 and R-G2, grad mode:**
   - Is every read and write of the mode now thread-local, with no global left?
   - Does every new OS thread start with grad on?
   - Inside a VJP callback, does `set_grad_enabled` change only the callback override, and is the thread's mode the same
     after the callback as before?
   - Do `NoGradGuard`, checkpoint's guards and the self-test guard restore the calling thread's mode on every path?
   - Does the Python `no_grad` (`tensor_cuda/tensor_cuda/__init__.py`) still pair its save and restore on one thread?
4. **R-F3 and the lean pass:**
   - Is the one test change exactly the ruled assertion?
   - Does the comment-removal pass change any token of code? (Compare with comments stripped.)
   - Are the Prior Art code-site citations kept?
5. **Tests:**
   - Do the new tests check what their names say?
   - Are the barrier rows deterministic (no timing dependence)?
   - Does any test pass trivially, or pass on the base build too when it should fail there?
   - Is the stand-in faithful for the calls these tests use?
6. **Consumers:** a trained operand that would now lose its gradient is BLOCKING. Read (grep only) how Voice
   (`/mnt/ForgeRealm/Project-Voice/engine`), GRAPA (`/mnt/ForgeRealm/GRAPA-Native-LLM`) and GRM
   (`/mnt/ForgeRealm/GraftRepository/core`) build the tensors they train, and say whether any of them reaches a
   closure path from question 1 that drops a needed gradient.
7. **New defects anywhere in the diff:** a wrong or missing gradient, a race, a use after free, a thread left with the
   wrong mode, or changed behaviour outside the rulings.

## Severity

- **BLOCKING:** a wrong or missing gradient, an abort, a race or a use after free on a path a caller can reach. Name the
  producing path.
- **MAJOR:** a ruling not implemented as ruled, or a reachable contract violation.
- **MINOR:** a real defect with limited reach.
- **NIT:** style or lean-code issues.

A finding without a producing path or failure scenario is a question.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed. If Build E imports with the GPU hidden (`CUDA_VISIBLE_DEVICES=99`), its module is in
  `tensor_cuda/build-eng9a/E/module/` (sha256 `993b2a065afcd1aec84469eb4cca273a8ecc4724aa352e3941339e269d0f3f7c`);
  otherwise review by reading and say so.
- You may run single tests by node ID. Do not run whole files or the suite.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere.
- Never kill a process you did not start.
- Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG9-A implements R-F1 to R-F4 and R-G1 to R-G4 as ruled without adding defects, above all
  without dropping a gradient a trained operand needs.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/orders/ENG9A_AUTOGRAD_FROZEN_AND_GRADMODE.md`
- **Exercises:** the diff; the closure census; optional CPU probes against Build E.
- **Does not cover:**
  - the staged GPU lines (lead-run in a GRM-agreed block);
  - the saved-version check (ENG9-C, a later round);
  - ENG9-B (another branch);
  - speed;
  - promotion.
- **Operand census:** every closure in `ITEM12_CLOSURE_CENSUS.json` (62 closures, 76 sites) and the consumer roots named
  in question 6 (grep only). List the closures whose accumulate target is not a direct parent.
- **Baseline isolation:** the prior product is `f934e7061` (production main `6f23891f7` plus the survey's files). The fix
  is `87dbcca16`.
- **Required evidence:** `artifacts/eng9a_rev1/REPORT.md` and `artifacts/eng9a_rev1/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives the findings by severity, an answer per question, the probe commands with outputs, and the files
    you read.
- **Forbidden configuration:** GPU use, writes outside the writable target, git writes, deletes, and reading the
  excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** probes run with `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census
    `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests` before the first probe.
  - Guard: no probe imports a file with a hit.
  - compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the agy shim's SHIM-RUN line.
- **L64:** reads are this worktree, plus the consumer roots (grep only). Single-test runs read the package, Build E's
  module and the stand-in build in TMPDIR.
- **L74:** filter risk off Codex (agy, Gemini 4 Carbon high). The tests use an LD_PRELOAD CUDA-runtime stand-in and
  barrier-ordered threads.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes and single tests only).
- **L127:** n/a (agy seat; the seat writes its own report at `artifacts/eng9a_rev1/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng9a_rev1/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- the findings table by severity, with file:line;
- an answer to each of questions 1 to 7;
- the probe commands with exit codes;
- the files you read.
