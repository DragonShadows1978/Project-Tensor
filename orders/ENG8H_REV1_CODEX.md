# ENG8H-REV1: cross-model review of the ENG8-H device-type check (Codex seat; read-only; no GPU)

**Dispatched 2026-12-15** from branch `eng8h` at `93de81f54`. You are a blind reviewer. A different model (Claude)
wrote ENG8-H. It adds one check to TensorCUDA, the project's own CUDA engine: directly before each CUDA call that
receives a tensor's storage (a kernel launch, a cuBLAS call, or a `cudaMemcpy`/`cudaMemset` on tensor pointers), the
engine refuses if any non-empty tensor the call receives is not on a CUDA device. The message names the primitive and
the operand. Before this round, such a call went to the CUDA runtime with host storage.

YOUR WRITABLE TARGET is `artifacts/eng8h_rev1/` in this worktree, plus the scratch directory `/tmp/eng8hrev1_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`. Read it in
place.

**The diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h diff ed595ee10 447e27d37 -- tensor_cuda/src tensor_cuda/include
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h diff ed595ee10 447e27d37 -- tensor_cuda/tests/test_bwdf1_zero_extent.py tensor_cuda/tests/test_bwdf2_fixes.py tensor_cuda/tests/test_eng4_matmul.py tensor_cuda/tests/test_eng6_operand_contracts.py
```

- Product: 9 engine files under `tensor_cuda/src/` and one declaration in `tensor_cuda/include/tc/core.h`.
- Existing tests rebased (R-H6): the four files in the second command. Read their diff hunks only.

**Read these:**
- The order with the lead's rulings: `orders/ENG8H_HOST_OPERAND_GUARD.md` (R-H1 to R-H9) and its amendment
  `orders/ENG8H_A1_RH6_RETAKE.md` (A1-1 to A1-5).
- The survey it implements: `docs/ENG8_S0_SURVEY.md`, item 1 (§1.1 to §1.6), and the census
  `artifacts/eng8_s0/CENSUS_ITEM1.json`.
- The round's receipts:
  - `artifacts/eng8h/GH0_LINT.json`, the statement-by-statement coverage table, and the lint itself,
    `scripts/eng8h_gh0_lint.py`;
  - `artifacts/eng8h/R_H5_CENSUS.json` (multi-launch in-place entries) and `artifacts/eng8h/SUCCESSORS_R_H2.json`;
  - `artifacts/eng8h/GH_CPU_GATES.json` (GH1 to GH4 verdicts per row), with `scripts/eng8h_gates.py`;
  - `artifacts/eng8h/INTENDED_CHANGES.json`, `artifacts/eng8h/GH6_CPU99_COMPARE.json` and
    `artifacts/eng8h/GH6_CPUEMPTY_COMPARE.json`, with `scripts/eng8h_compare.py`;
  - `artifacts/eng8h/MUTANTS.json` and `artifacts/eng8h/MUTANT_RESULTS.json` (results only);
  - the GPU receipts, lead-run in T21b: `artifacts/eng8h/GPU_VERDICT.json`, `artifacts/eng8h/GH7_GPU_COMPARE.json`
    and `artifacts/eng8h/gpu/*/RESULT.json`.
- **Consumers, grep only** (read only the call sites):
  - GRM's product code: `/mnt/ForgeRealm/GraftRepository/core/`;
  - GRAPA: `/mnt/ForgeRealm/GRAPA-Native-LLM` (skip `WorkTree/` and `artifacts/`);
  - Voice's engine: `/mnt/ForgeRealm/Project-Voice/engine`.

**Do not read** (the author's reasoning): `artifacts/eng8h/REPORT.md`, `artifacts/eng8h/REPORT_r1_STOP.md`, any
`LEDGER*` file, any `CHANGELOG.md` entry for ENG8-H, and `logs/`.

**Do not open** (test-support files that count runtime calls; see L74):
- `tensor_cuda/tests/test_eng8h_host_guard.py`;
- `tensor_cuda/tests/support/`;
- `scripts/eng8h_probe.py`, `scripts/eng8h_special.py`, `scripts/eng8h_mutants.py`, `scripts/eng8h_host_proof.py`,
  `scripts/eng8h_launch_census.py`, `scripts/eng8h_catalogue_eng5.py` and `scripts/eng6_probe.py`;
- `artifacts/eng8h/mutants/` and `artifacts/eng8h/probe/`.

What those rows check is in `GH_CPU_GATES.json`: per row, the entry, the operand, the outcome and the call counts.

## Questions (each with file:line and evidence)

1. **R-H1, coverage.** In Build E's sources, is every kernel launch, cuBLAS call, cub device call and
   `cudaMemcpy`/`cudaMemset` on tensor pointers directly preceded by a check whose list covers every tensor whose
   storage that call receives?
   - Check `GH0_LINT.json` against the source; do not take it on trust.
   - Check the hand-mapped computed-pointer rows.
   - Name any call with no check, or a check that misses an operand.
2. **R-H1, placement.**
   - Does each check come before any read of the operand's storage and before any caller-visible effect?
   - Does anything other than a timer, a fresh output allocation or `cudaGetDevice` come before it?
   - Is any check written inside a launch's argument list?
   - Where a check sits inside a dtype dispatch, does an unsupported dtype still give Build B's message?
3. **Copies with one host side.** `cudaMemcpy` between host and device is the engine's normal transfer path (for
   example a tensor moved to or from the CPU). Does any check refuse a transfer whose host side is meant to be host?
   Name the path and the call that would now fail.
4. **R-H5, multi-launch in-place entries.**
   - Is the union of all launches' operands checked before the first launch or the first write to caller storage?
   - Is `R_H5_CENSUS.json` complete: optimizers, `axpy_`, `scale_`, backward accumulation and workspace entries?
   - Name any entry that writes caller storage, bumps a revision or moves a workspace counter before a later refused
     call.
5. **R-H2, empty operands.**
   - Does any check refuse an operand with `numel() == 0`?
   - Does every zero-work path still equal Build B?
6. **No new refusals elsewhere.**
   - Is any call that Build B served without a CUDA call now refused?
   - Did any message change, other than the new refusal?
   - Does R-H4's message name the primitive and the operand, with no thread-local entry name?
7. **Consumers.** List each consumer call site that reaches a changed entry. Would any of them pass a non-empty host
   tensor and now be refused, or behave differently?
8. **Tests and receipts.**
   - Does each R-H6 rebase accept only the new refusal at the same device step, matching the primitive by prefix
     (A1-3)? Could any rebased assertion now pass on a wrong result?
   - Are GH6's per-ID differences in both lanes, and GH7's on the GPU, only those in `INTENDED_CHANGES.json`?
   - Was each mutant killed by its registered row, with its marker?
9. **New defects anywhere in the diff:** a wrong result, an abort, an out-of-range index, a check after device work,
   or changed behaviour outside the rulings.

## Severity

- **BLOCKING:** a wrong result, an abort or an out-of-range access on an input a caller can pass. Name the producing
  path.
- **MAJOR:** a call that receives tensor storage with no check, a refusal of a call Build B served correctly, a broken
  consumer, or a ruling not implemented as ruled.
- **MINOR:** a real defect with limited reach.
- **NIT:** style, or lean-code issues (why-comments in product code).

A finding without a producing path or failure scenario is a question.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: reading the refusal messages by importing Build E with the GPU hidden
  (`CUDA_VISIBLE_DEVICES=99`). Build E's package is `tensor_cuda/build-eng8h/E/pkg/` (module sha256
  `bfb67d16f9b7c09d0b9ca6b44f13bf229415e542ce561a8176e42d09e5724dd6`). If it does not import cleanly, review by
  reading and say so. Probes use small host tensors only (under 1 GB in all).
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere; report anything that should go.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in
  every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG8-H places the device-type check before every CUDA call that receives tensor storage, as
  R-H1 to R-H9 rule, without refusing any call Build B served correctly and without breaking a consumer.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_HOST_OPERAND_GUARD.md`
- **Exercises:**
  - the product diff (10 files) and the four R-H6 test diffs;
  - the receipts listed above;
  - the consumer call sites;
  - optional CPU probes against Build E.
- **Does not cover:**
  - cross-CUDA-device checks (R-H3);
  - empty-operand reads (R-H2, successors);
  - the narrowing fixes merged in from `narrowi1` and the ENG8-A fixes in the base `ed595ee10`;
  - speed (R-H9 is report-only);
  - promotion.
- **Operand census:** the callers of each changed entry: the package's own Python wrappers (grep
  `tensor_cuda/tensor_cuda`) and the consumer roots above. List them.
- **Baseline isolation:** the prior product is `ed595ee10`; the fix is `447e27d37`. Later commits on this branch add
  receipts only.
- **Required evidence:** `artifacts/eng8h_rev1/REPORT.md` and `artifacts/eng8h_rev1/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives the findings by severity, an answer per question, the probe commands with outputs, and the
    files you read.
- **Forbidden configuration:** GPU use, writes outside the writable target, git writes, deletes, and reading the
  excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** probes run with `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census
    `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests` in this worktree before the first
    probe.
  - Guard: no probe imports a file with a hit.
  - compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the codex shim's SHIM-RUN line.
- **L64:** reads are this worktree, plus the consumer roots (grep only). No test is run, so no suite read audit is
  needed.
- **L74:** filter risk not opened: `tensor_cuda/tests/test_eng8h_host_guard.py`, `tensor_cuda/tests/support/`,
  `scripts/eng8h_probe.py`, `scripts/eng8h_special.py`, `scripts/eng8h_mutants.py`, `scripts/eng8h_host_proof.py`,
  `scripts/eng8h_launch_census.py`, `scripts/eng8h_catalogue_eng5.py`, `scripts/eng6_probe.py`,
  `artifacts/eng8h/mutants/`, `artifacts/eng8h/probe/`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) over the read
    set finds hits only of these kinds:
    - `.data_ptr()` in the engine's own kernel-launch statements (38 changed lines);
    - the lint's statement patterns in `scripts/eng8h_gh0_lint.py`;
    - one line each in `scripts/eng8h_gates.py` and in the `test_bwdf2_fixes.py` and
      `test_eng6_operand_contracts.py` hunks.
  - The read set has no call-counting stand-in and no injected fault.
  - Routing: Codex, not Gemini, because the agy Gemini week pool is nearly spent (System-Claude, 12-15 05:34).
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to a Gemini seat once that pool has room.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8h_rev1/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng8h_rev1/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- the findings table by severity, with file:line;
- an answer to each of questions 1 to 9;
- the probe commands with exit codes;
- the files you read.
