# ENG9C-REV1: cross-model review of the ENG9-C round (Gemini seat via agy; read-only; no GPU)

**Dispatched 2026-12-21** from branch `eng9c` at `5644b5df9`. You are a blind reviewer. A different model (Claude) wrote
ENG9-C, a TensorCUDA autograd change: a backward pass now refuses when storage that an op's backward reads was written in
place between that op's forward and its backward.
- Each op closure that reads storage a caller can write declares saved slots at `Tensor::from_op`.
- A slot records the storage's revision at the forward, and only when a parent whose gradient reads it is active then.
- `backward_impl` compares the revisions just before the node's closure runs and raises `RuntimeError` on a mismatch,
  inside the existing transactional unwind that restores leaf gradients.

This review is on Gemini because the refusal path rides the engine's rollback, and the tests use an LD_PRELOAD
CUDA-runtime stand-in, both of which have stopped Codex review seats before.

YOUR WRITABLE TARGET is `artifacts/eng9c_rev1/` in this worktree, plus the scratch directory `/tmp/eng9crev1_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## Preflight

- creates: /tmp/eng9crev1_scratch/

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9c`. Read it in place.

**The diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9c diff 903961130 5644b5df9 -- tensor_cuda
```

Product files: `tensor_cuda/src/autograd.cpp`, `tensor_cuda/include/tc/autograd.h`, `tensor_cuda/src/ops.cpp` (the
tails of 42 `from_op` calls). Tests: `tensor_cuda/tests/test_eng9c_saved_revision.py`,
`tensor_cuda/tests/test_eng9c_verdict_import.py`.

**Read these:**
- The order with the lead's rulings: `orders/ENG9C_SAVED_REVISION_CHECK.md` (R-S1 to R-S10).
- The design it adopts: `docs/ENG9_S0_AUTOGRAD_SURVEY.md`, sections 2 and 5.2, and its census
  `artifacts/eng9_s0a/ITEM12_CLOSURE_CENSUS.json`.
- The round's receipts you may use as evidence: `artifacts/eng9c/GC1_GC2.json`, `GC3_CENSUS.json`,
  `GC10_MUTANTS.json`, `GC5_COMPARE_cpu99.json`, and, if the lead's GPU run has finished, `artifacts/eng9c/GPU_VERDICT.json`.

**Do not read** (the author's reasoning): `artifacts/eng9c/REPORT.md`, `artifacts/eng9c/LEDGER.txt`, any other
`LEDGER*` file, any `CHANGELOG.md` entry for ENG9-C, and `logs/`.

## Questions (each with file:line and evidence)

1. **The check:**
   - Does it run for every node whose closure runs, and only those?
   - Is it before the closure and inside the `try`, so that every leaf gradient is restored on a refusal, including
     when an earlier closure in the same backward has already accumulated?
   - Is the compare on the storage the closure reads (views included), and can any route replace a `Variable`'s
     `data` after construction?
2. **The reader rule (R-S7):**
   - Is the active mask built from the same parent positions the slots' reader indices refer to, including when a
     parent handle is null or an op has more than 64 parents?
   - Is each declared reader set right for its op's gradient formula? Check at least `mul`, `div`, `matmul`, `maximum`
     and `minimum`, `where`, `clamp`, `topk`, `embedding`, the int4 and intn factories, and `apa_selective_train`.
     The author gave every APA slot all three parents as readers, because the fused backward reads every input for any
     gradient: is that right?
3. **Completeness:**
   - Does every closure that reads caller-writable storage declare every storage its body reads? Take aliases, aux
     tensors and output storage into account. Is any closure missing?
   - Did any closure's arithmetic or capture list change?
   - Do the 20 non-reading closures in S0-A's census really read nothing a caller can write?
4. **Lifetime and cost:** does a slot extend any storage's lifetime beyond what the closure already holds, or create a
   reference cycle? Is there per-op work on the forward beyond the slot copies (for example, an allocation when no
   parent requires grad)?
5. **Behaviour outside the rulings:**
   - Can a call that completed before now raise where nothing stale is read? Check checkpoint replay, `attach_vjp`,
     a second backward over the same graph, `no_grad` forwards, and the optimizer steps.
   - Can a stale read still complete without a refusal on a route the rulings cover?
6. **Tests:**
   - Do the rows check what their names say?
   - Does any row pass trivially, or pass on Build B when it should fail?
   - Is mC5 really equivalent, and is the stand-in faithful for the calls these rows make?
7. **New defects anywhere in the diff:** a wrong gradient, a missed or false refusal, an abort, a race, a use after free.

## Severity

- **BLOCKING:** a wrong gradient, a stale read that completes on a covered route, a false refusal on a path a consumer
  can reach, an abort, a race or a use after free. Name the producing path.
- **MAJOR:** a ruling not implemented as ruled, or a reachable contract violation.
- **MINOR:** a real defect with limited reach.
- **NIT:** style or lean-code issues.

A finding without a producing path or failure scenario is a question.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes, with the GPU hidden (`CUDA_VISIBLE_DEVICES=99`).
  - Builds: B's module is in `tensor_cuda/build-eng9c/B/module/`, and C's in `tensor_cuda/build-eng9c/C/module/`
    (sha256 `a060bd4a4284fc264fecfc1c6b7c11d6600d3c7ff59156d2b641621b94f70593`).
  - The runtime stand-in: compile `tensor_cuda/tests/support/eng8h_fakert.c` into your scratch directory, as the test
    file's fixture does.
  - If you cannot run a probe, review by reading and say so.
- You may run single tests by node ID. Do not run whole files or the suite.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere.
- Never kill a process you did not start.
- Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG9-C implements its rulings as ruled without adding defects: no stale read completing on a
  covered route, no false refusal on a consumer path, no gradient change on passing calls.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9c/orders/ENG9C_SAVED_REVISION_CHECK.md`
- **Exercises:** the diff; optional CPU probes against Builds B and C under the stand-in.
- **Does not cover:**
  - the staged GPU lines (lead-run in GRM block T30);
  - ENG9-A and its fix round (reviewed separately);
  - ENG9-B (another branch);
  - writers that do not bump a revision (R-S3, a registered open item);
  - promotion.
- **Operand census:** the callers of `Tensor::from_op` in `tensor_cuda/` and `tc_signal/`, and the consumers' backward
  paths in the consumer roots (grep only): `/mnt/ForgeRealm/Project-Voice/engine`, `/mnt/ForgeRealm/GRAPA-Native-LLM`,
  `/mnt/ForgeRealm/GraftRepository/core`. List them.
- **Baseline isolation:** the prior product is `903961130` (product tree of `761f71418`, ENG9-A with F1). The fix is
  `5644b5df9`.
- **Required evidence:** `artifacts/eng9c_rev1/REPORT.md` and `artifacts/eng9c_rev1/findings.json`.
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
- **L64:** reads are this worktree, plus the consumer roots (grep only). Single-test runs read the package, Builds B
  and C, and the stand-in built in TMPDIR.
- **L74:** filter risk off Codex (agy, Gemini 4 Carbon high). The tests use an LD_PRELOAD CUDA-runtime stand-in, and the
  refusal path rides the rollback.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes and single tests only).
- **L127:** n/a (agy seat; the seat writes its own report at `artifacts/eng9c_rev1/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng9c_rev1/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- the findings table by severity, with file:line;
- an answer to each of questions 1 to 7;
- the probe commands with exit codes;
- the files you read.
