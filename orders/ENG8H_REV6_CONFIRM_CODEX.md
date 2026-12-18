# ENG8H-REV6: diff-only confirm review of the ENG8H-F5 lint fix (Codex seat; read-only; no GPU)

**Dispatched 2026-12-15** from branch `eng8h` at `e49b3f59d`. You are a blind reviewer. A different model (Claude) wrote
ENG8-H, a storage check in TensorCUDA, the project's own CUDA engine. Five review and fix cycles have run. The fifth
confirm review (ENG8H-REV5) found the engine change clean and one MINOR item in the lab lint, R5-01: the lint's source
reads used universal newlines, so a bare CR could shift a changed line into another function's allowlist entry. The
fifth fix round (ENG8H-F5, a Codex seat) changed two lines of the lint. Your job: confirm whether R5-01 is fixed, and
whether the F5 diff adds a defect. Review the F5 diff only.

YOUR WRITABLE TARGET is `artifacts/eng8h_rev6/` in this worktree, plus the scratch directory `/tmp/eng8hrev6_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`. Read it in
place.

**The F5 diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h diff 89074cda3 f8968f372 -- scripts/eng8h_gh0_lint.py
```

**Read these:**
- REV5's item: `artifacts/eng8h_rev5/findings.json` (R5-01) and its report's R5-01 section. Its fixtures are in
  `/tmp/eng8hrev5_scratch/` (read-only; you may copy them).
- The fix order with the lead's ruling: `orders/ENG8H_F5_REV5_LINT_CR.md` (R-HJ1, R-HJ2).
- The round's receipts: `artifacts/eng8h_f5/GHJ0_REPRO.json`, `GHJ1_ROWS.json`, `GHJ2_TREE.json`,
  `GH0_LINT_H3.json`, `MUTANTS.json`, `MUTANT_RESULTS.json`, `GHJ4_SCOPE.json`, `OPERAND_CENSUS.txt`, and
  `scripts/eng8hf5_gates.py`.
- For comparison: `artifacts/eng8h_f4/GH0_LINT_H3.json` and `LINT_ROWS_H3.json`.

**Do not read** (the author's reasoning): `artifacts/eng8h_f5/REPORT.md`, `artifacts/eng8h_f5/LEDGER.md`,
`artifacts/eng8h_f5/REGISTRATION.md`, every other `artifacts/eng8h*/REPORT*.md` except the review reports, any
`LEDGER*` file, any `CHANGELOG.md` entry, and `logs/`.

**Do not open** (test-support files that count runtime calls; see L74):
- `tensor_cuda/tests/test_eng8h_host_guard.py`;
- `tensor_cuda/tests/support/`;
- every `scripts/eng8hf1_*.py` to `scripts/eng8hf4_*.py`, and `scripts/eng8h_probe.py`, `scripts/eng8h_special.py` and
  `scripts/eng6_probe.py`;
- `artifacts/eng8h_f4/GHI0_REPRO.json`, `artifacts/eng8h_f4/HOST_PROOF.json`, `artifacts/eng8h_f4/repro/`,
  `artifacts/eng8h_f4/census/` and `artifacts/eng8h_f4/mutants/`.

## Questions (each with file:line and evidence)

1. **R5-01 (R-HJ1):**
   - Does every source read in the lint whose text feeds a line number now count LF only?
   - Does the review's two-function bare-CR fixture now give a FAIL row in `other_op`?
   - Is any other read in the lint (the base file, the diff output, any helper) still translating line endings in a way
     that can move a line between functions or hide one?
2. **Regressions:** on sources with LF endings only (the real tree), does the F5 diff change any row, verdict or line
   number? On CRLF sources, does any row change in a way that hides a line?
3. **New defects in the F5 diff:** a false pass, a crash, or a changed result on an input the lint handled correctly.

## Severity

- **BLOCKING:** a false pass on a reachable engine diff, or a crash on the real tree. Name the producing input.
- **MAJOR:** R5-01 not fixed as ruled.
- **MINOR:** a real defect with limited reach.
- **NIT:** style, or lean-code issues.

A finding without a producing input is a question. A finding outside the F5 diff is in scope only if the F5 diff makes
it reachable or newly wrong. Report anything else under "outside scope", without severity.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: run `scripts/eng8h_gh0_lint.py`'s functions (from this worktree, or a copy of the
  `89074cda3` version in your scratch) on small fixtures you write in your scratch directory. Do not import the engine.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere; report anything that should go.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in
  every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG8H-F5 fixes ENG8H-REV5's R5-01 as R-HJ1 rules, without adding a defect.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F5_REV5_LINT_CR.md`
- **Exercises:**
  - the F5 diff;
  - the round's receipts;
  - CPU probes of the lint on small fixtures.
- **Does not cover:**
  - the engine, which REV5 found clean and the lead's GPU lines accepted;
  - code outside the F5 diff, except where the diff makes it reachable;
  - ENG8H-STALE4 and the registered engine successors;
  - speed;
  - promotion.
- **Operand census:** the callers of `lint_file`, `function_of_lines` and `diff_lint` in `scripts/` and
  `tensor_cuda/tests/` (grep only; the test file is grepped, never opened). List them.
- **Baseline isolation:** the prior lint is `89074cda3` (the same bytes as `7e04bb67e`); the fix is `f8968f372`.
- **Required evidence:** `artifacts/eng8h_rev6/REPORT.md` and `artifacts/eng8h_rev6/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives R5-01 as FIXED, NOT FIXED or PARTLY FIXED with evidence. Then the new findings by severity, the
    probe commands with outputs, and the files you read.
- **Forbidden configuration:** GPU use, engine imports, writes outside the writable target, git writes, deletes, and
  reading the excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** no probe imports the engine, and none sets `CUDA_VISIBLE_DEVICES`; compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the codex shim's SHIM-RUN line.
- **L64:** reads are this worktree and the REV5 scratch fixtures. No test is run.
- **L74:** filter risk not opened: `tensor_cuda/tests/test_eng8h_host_guard.py`, `tensor_cuda/tests/support/`,
  `scripts/eng8hf1_*.py` to `scripts/eng8hf4_*.py`, `scripts/eng8h_probe.py`, `scripts/eng8h_special.py`,
  `scripts/eng6_probe.py`, `artifacts/eng8h_f4/GHI0_REPRO.json`, `artifacts/eng8h_f4/HOST_PROOF.json`,
  `artifacts/eng8h_f4/repro/`, `artifacts/eng8h_f4/census/`, `artifacts/eng8h_f4/mutants/`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds 0 hits
    in the F5 diff's changed lines.
  - It finds 2 in `scripts/eng8hf5_gates.py` and 4 each in `GHJ0_REPRO.json` and `GHJ1_ROWS.json`: the CUDA call name
    in the statement fixtures the lint matches. The read set has no call-counting stand-in and no injected fault.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to another seat.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8h_rev6/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng8h_rev6/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- R5-01 as FIXED, NOT FIXED or PARTLY FIXED, with file:line;
- the new findings table by severity, with file:line;
- the answers to questions 1 to 3;
- the probe commands with exit codes;
- the files you read.
