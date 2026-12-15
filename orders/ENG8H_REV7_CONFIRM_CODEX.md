# ENG8H-REV7: diff-only confirm review of the ENG8H-F6 lint lexer (Codex seat; read-only; no GPU)

**Dispatched 2026-12-15** from branch `eng8h` at `7c2cca0a3`. You are a blind reviewer. A different model (Claude) wrote
ENG8-H, a storage check in TensorCUDA, the project's own CUDA engine. Six review and fix cycles have run. The engine change
is clean; the last two cycles concern the lab lint `scripts/eng8h_gh0_lint.py`, which checks that every CUDA call in
the engine sources has its storage check. The sixth confirm review (ENG8H-REV6) found three BLOCKING false passes and
one MINOR false rejection, R6-01 to R6-04: sources where the lint's view of comments and line ends differed from a C++
compiler's. The sixth fix round (ENG8H-F6, a Codex seat) replaced the lint's comment and literal masking with one
left-to-right lexer that refuses sources it cannot read. Your job: confirm whether R6-01 to R6-04 are fixed, and
whether the F6 diff adds a defect. Review the F6 diff only.

YOUR WRITABLE TARGET is `artifacts/eng8h_rev7/` in this worktree, plus the scratch directory `/tmp/eng8hrev7_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`. Read it in
place.

**The F6 diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h diff 66c996729 7c2cca0a3 -- scripts/eng8h_gh0_lint.py
```

**Read these:**
- REV6's items: `artifacts/eng8h_rev6/findings.json` (R6-01 to R6-04) and its report. Its fixtures are in
  `/tmp/eng8hrev6_scratch/` (read-only; you may copy them).
- The fix order with the lead's rulings: `orders/ENG8H_F6_REV6_LINT_LEXER.md` (R-HK1 to R-HK3). R-HK2 rules that a
  source with CR LF line ends is refused; that refusal is the ruled outcome, not a false rejection.
- The round's receipts: `artifacts/eng8h_f6/GHK0_REPRO.json`, `GHK1_ROWS.json`, `GHK2_TREE.json`,
  `GHK2_DIFF_LOCATIONS.json`, `GH0_LINT_H3.json`, `MUTANTS.json`, `MUTANT_RESULTS.json`, `GHK4_SCOPE.json`,
  `OPERAND_CENSUS.txt`, and `scripts/eng8hf6_gates.py`.
- For comparison: `artifacts/eng8h_f5/GH0_LINT_H3.json` and `artifacts/eng8h_f4/LINT_ROWS_H3.json`.
- **Ruled, do not report:** the lint reads every `#if` branch (ENG8H-LINT-PP, a registered limitation).

**Do not read** (the author's reasoning): `artifacts/eng8h_f6/REPORT.md`, `artifacts/eng8h_f6/LEDGER.md`,
`artifacts/eng8h_f6/REGISTRATION.md`, the same three files under `artifacts/eng8h_f5/`, every other `artifacts/eng8h*/REPORT*.md` except the review reports, any
`LEDGER*` file, any `CHANGELOG.md` entry, and `logs/`.

**Do not open** (test-support files that count runtime calls; see L74):
- `tensor_cuda/tests/test_eng8h_host_guard.py`;
- `tensor_cuda/tests/support/`;
- every `scripts/eng8hf1_*.py` to `scripts/eng8hf4_*.py`, and `scripts/eng8h_probe.py`, `scripts/eng8h_special.py` and
  `scripts/eng6_probe.py`;
- `artifacts/eng8h_f4/GHI0_REPRO.json`, `artifacts/eng8h_f4/HOST_PROOF.json`, `artifacts/eng8h_f4/repro/`,
  `artifacts/eng8h_f4/census/` and `artifacts/eng8h_f4/mutants/`.

## Questions (each with file:line and evidence)

1. **R6-01 to R6-04 (R-HK1, R-HK2):**
   - Does each of REV6's fixtures now give a FAIL verdict, through both `lint_file` and `diff_lint`?
   - Does every source containing a CR byte, a backslash-LF splice outside a preprocessor directive, or an
     unterminated comment or literal get a refusal row that makes the verdict FAIL?
2. **The lexer:** for a source the lint accepts (no refusal row), is there any input where its view of which text is a
   comment, a string, a character literal or a raw string differs from a C++ compiler's (GCC or nvcc)? Consider
   escapes, prefixes (`u8`, `u`, `U`, `L`), raw-string delimiters, digit separators, `'` and `"` inside each other,
   and comment openers inside literals.
3. **Regressions:** on the real tree, does the F6 diff change any row, verdict or line number? Does it change any
   result on an LF source the lint handled correctly?
4. **New defects in the F6 diff:** a false pass, a crash, or an offset or line-number change.

## Severity

- **BLOCKING:** a false pass on a source the lint accepts, or a crash on the real tree. Name the producing input.
- **MAJOR:** an R6 item not fixed as ruled.
- **MINOR:** a real defect with limited reach.
- **NIT:** style, or lean-code issues.

A finding without a producing input is a question. A finding outside the F6 diff is in scope only if the F6 diff makes
it reachable or newly wrong. Report anything else under "outside scope", without severity.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: run `scripts/eng8h_gh0_lint.py`'s functions (from this worktree, or a copy of the
  `66c996729` version in your scratch) on small fixtures you write in your scratch directory. Do not import the engine.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere; report anything that should go.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in
  every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG8H-F6 fixes ENG8H-REV6's R6-01 to R6-04 as R-HK1 and R-HK2 rule, without adding a
  defect.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F6_REV6_LINT_LEXER.md`
- **Exercises:**
  - the F6 diff;
  - the round's receipts;
  - CPU probes of the lint on small fixtures.
- **Does not cover:**
  - the engine, which REV5 found clean and the lead's GPU lines accepted;
  - code outside the F6 diff, except where the diff makes it reachable;
  - ENG8H-STALE4, ENG8H-LINT-PP and the registered engine successors;
  - speed;
  - promotion.
- **Operand census:** the callers of `strip`, `lint_file`, `function_of_lines`, `blank_preprocessor` and `diff_lint` in `scripts/` and
  `tensor_cuda/tests/` (grep only; the test file is grepped, never opened). List them.
- **Baseline isolation:** the prior lint is `66c996729` (the same bytes as `f8968f372`); the fix is `7c2cca0a3`.
- **Required evidence:** `artifacts/eng8h_rev7/REPORT.md` and `artifacts/eng8h_rev7/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives each of R6-01 to R6-04 as FIXED, NOT FIXED or PARTLY FIXED with evidence. Then the new findings by severity, the
    probe commands with outputs, and the files you read.
- **Forbidden configuration:** GPU use, engine imports, writes outside the writable target, git writes, deletes, and
  reading the excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** no probe imports the engine, and none sets `CUDA_VISIBLE_DEVICES`; compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the codex shim's SHIM-RUN line.
- **L64:** reads are this worktree and the REV6 scratch fixtures. No test is run.
- **L74:** filter risk not opened: `tensor_cuda/tests/test_eng8h_host_guard.py`, `tensor_cuda/tests/support/`,
  `scripts/eng8hf1_*.py` to `scripts/eng8hf4_*.py`, `scripts/eng8h_probe.py`, `scripts/eng8h_special.py`,
  `scripts/eng6_probe.py`, `artifacts/eng8h_f4/GHI0_REPRO.json`, `artifacts/eng8h_f4/HOST_PROOF.json`,
  `artifacts/eng8h_f4/repro/`, `artifacts/eng8h_f4/census/`, `artifacts/eng8h_f4/mutants/`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds 0 hits
    in the F6 diff's changed lines.
  - It finds hits in `scripts/eng8hf6_gates.py` and in the F6 row receipts: the CUDA call names in the statement
    fixtures the lint matches. REV6 read the same kinds of files on Codex with no stop. The read set has no call-counting stand-in and no injected fault.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to another seat.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8h_rev7/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng8h_rev7/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- R6-01 to R6-04, each FIXED, NOT FIXED or PARTLY FIXED, with file:line;
- the new findings table by severity, with file:line;
- the answers to questions 1 to 4;
- the probe commands with exit codes;
- the files you read.
