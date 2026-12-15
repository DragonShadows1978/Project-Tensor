# ENG8H-REV4: diff-only confirm review of the ENG8H-F3 fixes (Codex seat; read-only; no GPU)

**Dispatched 2026-12-15** from branch `eng8h` at `664b03936`. You are a blind reviewer. A different model (Claude) wrote
ENG8-H. It adds a check to TensorCUDA, the project's own CUDA engine, that refuses a non-empty tensor not on a CUDA
device before a CUDA call receives its storage. Three review and fix cycles have run so far. The third confirm review
(ENG8H-REV3) found two BLOCKING items:
- the INT4 profiler's rewind could mark un-packed rows valid;
- backward followed an edge by a parent's current flag.

The third fix round (ENG8H-F3, also Claude, with an amendment) changed the code. Your job: confirm whether REV3's items
are fixed, and whether the F3 diff adds a defect. Review the F3 diff only.

YOUR WRITABLE TARGET is `artifacts/eng8h_rev4/` in this worktree, plus the scratch directory `/tmp/eng8hrev4_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`. Read it in
place.

**The F3 diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h diff e06f84b1b 664b03936 -- tensor_cuda/src tensor_cuda/include scripts/eng8h_gh0_lint.py
```

It covers:
- product: `kernels.cu` (the profiler rewind), `autograd.cpp` and `include/tc/autograd.h` (per-edge activity), and
  `ops.cpp` (`cross_entropy`, Amendment 1's A1-2);
- the GH0 lint (the parser and the allowlist).

**Read these:**
- REV3's items: `artifacts/eng8h_rev3/findings.json` (R3-01 to R3-06), and its table.
- The fix order and its amendment, with the lead's rulings: `orders/ENG8H_F3_REV3_FIXES.md` (R-HH1 to R-HH8) and
  `orders/ENG8H_F3_A1_LINT_XENT.md` (A1-1 to A1-4).
- **The lead's rulings:**
  - R3-03 and R3-04 are ruled (R-HH3, R-HH4); do not re-report them.
  - R-HH2 is implemented as traversal only (A1-3). Op closures that accumulate into an operand frozen when the op ran
    are a separate registered item (ENG-FROZEN-ACCUM); do not report them.
  - **A1-2's mechanism, which the lead asks you to examine:** for CUDA logits with an empty host onehot,
    `cross_entropy` runs an `ew_binary` validation probe on the empty operands (no CUDA call is expected). If the probe
    passes, it arms a deferred storage check on a one-element host array that stands for the reduce output Build G
    refused, and keeps G's message. Is it correct, and is it free of side effects, for every input?
  - A1-2's own lines are in the lint allowlist: accepted.
- The round's receipts, Build H2:
  - `artifacts/eng8h_f3/MULTI_CALL_CENSUS_H2.json`;
  - `artifacts/eng8h_f3/GHH1_ROWS_H2.json`, `GHH2_EXPECTED_A1.json`, `GHH2_COMPARE_H2.json` and
    `A1_2_MESSAGE_CHOICE.json`;
  - `artifacts/eng8h_f3/GH0_LINT_H2.json` and `A1_1_allowlist.diff`;
  - `artifacts/eng8h_f3/INTENDED_CHANGES.json` and `GHH4_*_COMPARE_H2.json`;
  - `artifacts/eng8h_f3/MUTANTS_H2.json` and `MUTANT_RESULTS_H2.json` (results only);
  - `artifacts/eng8h_f3/GPU_LINES_H2.json`. The lead runs these lines; results may appear under
    `artifacts/eng8h_f3/gpu/` while you review.

**Do not read** (the author's reasoning): every `artifacts/eng8h*/REPORT*.md` except the review reports, any `LEDGER*`
file, any `CHANGELOG.md` entry, and `logs/`.

**Do not open** (test-support files that count runtime calls; see L74):
- `tensor_cuda/tests/test_eng8h_host_guard.py`;
- `tensor_cuda/tests/support/`;
- every `scripts/eng8hf1_*.py`, `scripts/eng8hf2_*.py` and `scripts/eng8hf3_*.py`, and `scripts/eng8h_probe.py`,
  `scripts/eng8h_special.py` and `scripts/eng6_probe.py`;
- `artifacts/eng8h_f3/repro/`, `artifacts/eng8h_f3/census/`, `artifacts/eng8h_f3/mutants/`,
  `artifacts/eng8h_f3/mutants_H2/` and `artifacts/eng8h_f3/ghh2/`.

What those rows check is in `GHH1_ROWS_H2.json` and the census.

## Questions (each with file:line and evidence)

1. **R3-01 (R-HH1):**
   - Does the rewind never mark valid a row the call did not pack, for every workspace state at entry (reset,
     partial, up to date) and every `append_rows`, `warmup` and `repeats`?
   - Is R-HG1's restore on an exception intact?
2. **R3-02 (R-HH2):**
   - Is every edge's activity fixed when it is built (forward and `attach_vjp`)?
   - Does backward follow only edges active then?
   - Is `parent_active` always the same length as the parent list, on every construction path?
   - Does R-HG5's snapshot still reach every node it reached before?
3. **A1-2:**
   - Is the probe free of CUDA calls and other side effects for every input that reaches it?
   - Can the swallowed exception hide a fault that should surface?
   - Does the refusal now come before the first CUDA call for every CUDA-logits and host-onehot input?
   - Does every other `cross_entropy` input keep Build G's outcome and message?
4. **R3-05 and R3-06:** is the census complete in call order for the F3 diff's paths? Does the lint parser now check
   every added and removed line, and is the allowlist exactly F3's lines?
5. **Regressions:** does the F3 diff change any result or message on an input Build G handled correctly, other than
   R-HH1's and R-HH2's corrections and A1-2's earlier refusal?
6. **New defects in the F3 diff:** a wrong result, an abort, an out-of-range index, a check after device work, or a
   state leak.

## Severity

- **BLOCKING:** a wrong result, an abort or an out-of-range access on an input a caller can pass. Name the producing
  path.
- **MAJOR:** a finding not fixed as ruled, a reachable contract violation, or a changed message outside the accepted
  ones.
- **MINOR:** a real defect with limited reach.
- **NIT:** style, or lean-code issues.

A finding without a producing path or failure scenario is a question. A finding outside the F3 diff is in scope only
if the F3 diff makes it reachable or newly wrong. Report anything else under "outside scope", without severity.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: reading refusal messages by importing Build H2 with the GPU hidden
  (`CUDA_VISIBLE_DEVICES=99`). Build H2's package is `tensor_cuda/build-eng8h/H2/pkg/` (module sha256
  `cbcc2b7f6364f86a96f412273ce41eb7779a683d388dfc6af182523829f5f42c`). If it does not import cleanly, review by
  reading and say so. Probes use small host tensors only.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere; report anything that should go.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in
  every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG8H-F3 fixes ENG8H-REV3's items as R-HH1 to R-HH8 and Amendment 1 rule, without adding a
  defect.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F3_REV3_FIXES.md`
- **Exercises:**
  - the F3 diff;
  - the census and the CPU-row receipts;
  - optional CPU probes against Build H2.
- **Does not cover:**
  - the GPU lines (lead-run);
  - code outside the F3 diff, except where the diff makes it reachable;
  - the ruled items above;
  - ENG8-A's fixes and the narrowing fixes;
  - speed;
  - promotion.
- **Operand census:** the callers of each re-ordered entry, in the package (grep `tensor_cuda/tensor_cuda` and
  `tensor_cuda/src`). List them.
- **Baseline isolation:** the prior product is `e06f84b1b` (ENG8H-F2); the fix is `664b03936`.
- **Required evidence:** `artifacts/eng8h_rev4/REPORT.md` and `artifacts/eng8h_rev4/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives, for each of R3-01, R3-02, R3-05 and R3-06, and for REV2's partly fixed H01 and H07, FIXED, NOT
    FIXED or PARTLY FIXED with evidence. Then the new findings by severity, the probe commands with outputs, and the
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
- **L64:** reads are this worktree. No test is run, so no suite read audit is needed.
- **L74:** filter risk not opened: `tensor_cuda/tests/test_eng8h_host_guard.py`, `tensor_cuda/tests/support/`,
  `scripts/eng8hf1_*.py`, `scripts/eng8hf2_*.py`, `scripts/eng8hf3_*.py`, `scripts/eng8h_probe.py`,
  `scripts/eng8h_special.py`, `scripts/eng6_probe.py`, `artifacts/eng8h_f3/repro/`, `artifacts/eng8h_f3/census/`,
  `artifacts/eng8h_f3/mutants/`, `artifacts/eng8h_f3/mutants_H2/`, `artifacts/eng8h_f3/ghh2/`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds 0 hits
    in the F3 diff's changed lines.
  - It does hit the receipts the reviewer reads, which list runtime call names in sequences and statements. ENG8H-REV2
    and REV3 read the same kinds of receipts on Codex with no stop.
  - The read set has no call-counting stand-in and no injected fault.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to a Gemini seat once that pool has room.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8h_rev4/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng8h_rev4/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- R3-01, R3-02, R3-05, R3-06, H01 and H07, each FIXED, NOT FIXED or PARTLY FIXED, with file:line;
- the new findings table by severity, with file:line;
- the answers to questions 1 to 6;
- the probe commands with exit codes;
- the files you read.
