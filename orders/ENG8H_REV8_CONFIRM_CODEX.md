# ENG8H-REV8: diff-only confirm review of the ENG8H-F7 lint subset (Codex seat; read-only; no GPU)

**Dispatched 2026-12-15** from branch `eng8h` at `72c3a0c6f`. You are a blind reviewer. A different model (Claude) wrote
ENG8-H, a storage check in TensorCUDA, the project's own CUDA engine. Seven review and fix cycles have run. The engine
change is clean; the last three cycles concern the lab lint `scripts/eng8h_gh0_lint.py`, which checks that every CUDA
call in the engine sources has its storage check. The seventh confirm review (ENG8H-REV7) found four BLOCKING false
passes and two MINOR false rejections, R7-01 to R7-06, on constructed sources. The seventh fix round (ENG8H-F7, a
Codex seat) narrowed the lint's contract: it accepts a declared house-style subset of C++ source and refuses everything
else, and its guard-placement rule now compares conditions with literal values kept. Your job: confirm whether R7-01
to R7-06 are fixed as ruled, and whether the F7 diff adds a defect for a source inside the subset. Review the F7 diff
only.

YOUR WRITABLE TARGET is `artifacts/eng8h_rev8/` in this worktree, plus the scratch directory `/tmp/eng8hrev8_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`. Read it in
place.

**The F7 diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h diff 35af5a4ee 72c3a0c6f -- scripts/eng8h_gh0_lint.py
```

**Read these:**
- REV7's items: `artifacts/eng8h_rev7/findings.json` (R7-01 to R7-06) and its report. Its fixtures are in
  `/tmp/eng8hrev7_scratch/` (read-only; you may copy them).
- The fix order with the lead's rulings: `orders/ENG8H_F7_REV7_LINT_SUBSET.md` (R-HL1 to R-HL4). R-HL1 defines the
  subset. A source outside it is refused by contract; a refusal there is the ruled outcome, not a finding. R-HL3 rules
  R7-05 and R7-06 refused.
- The round's receipts: `artifacts/eng8h_f7/GHL0_REPRO.json`, `GHL1_ROWS.json`, `GHL2_TREE.json`,
  `GH0_LINT_H3.json`, `MUTANTS.json`, `MUTANT_RESULTS.json`, `GHL4_SCOPE.json`, `OPERAND_CENSUS.txt`, and
  `scripts/eng8hf7_gates.py`.
- For comparison: `artifacts/eng8h_f6/GH0_LINT_H3.json` and `artifacts/eng8h_f4/LINT_ROWS_H3.json`.
- **Ruled, do not report:** the lint reads every `#if` branch (ENG8H-LINT-PP, a registered limitation).

**Do not read** (the author's reasoning): `artifacts/eng8h_f7/REPORT.md`, `artifacts/eng8h_f7/LEDGER.md`,
`artifacts/eng8h_f7/REGISTRATION.md`, the same three files under `artifacts/eng8h_f5/` and `artifacts/eng8h_f6/`, every other `artifacts/eng8h*/REPORT*.md` except the review reports, any
`LEDGER*` file, any `CHANGELOG.md` entry, and `logs/`.

**Do not open** (test-support files that count runtime calls; see L74):
- `tensor_cuda/tests/test_eng8h_host_guard.py`;
- `tensor_cuda/tests/support/`;
- every `scripts/eng8hf1_*.py` to `scripts/eng8hf4_*.py`, and `scripts/eng8h_probe.py`, `scripts/eng8h_special.py` and
  `scripts/eng6_probe.py`;
- `artifacts/eng8h_f4/GHI0_REPRO.json`, `artifacts/eng8h_f4/HOST_PROOF.json`, `artifacts/eng8h_f4/repro/`,
  `artifacts/eng8h_f4/census/` and `artifacts/eng8h_f4/mutants/`.

## Questions (each with file:line and evidence)

1. **R7-01 to R7-06 (R-HL1 to R-HL3):**
   - Does `edges1/mode_A` now fail, and does a guard still cover a call under an identical condition?
   - Does each of R7-02 to R7-06's fixtures and named siblings now give a FAIL verdict with a refusal row, through both
     `lint_file` and `diff_lint`?
   - Does each R-HL1 clause refuse every source it names, wherever the construct sits?
2. **Inside the subset:** for a source the lint accepts (no refusal row), is there any input where its view of which
   text is code, a comment, a string, a character literal or a raw string differs from a C++ compiler's (GCC or nvcc),
   or where a guard is credited to a call it does not dominate under the same condition?
3. **Regressions:** on the real tree, does the F7 diff change any row, verdict or line number? Does it change any
   result on a source inside the subset that F6 handled correctly?
4. **New defects in the F7 diff:** a false pass, a crash, or an offset or line-number change.

## Severity

- **BLOCKING:** a false pass on a source inside the subset, or a crash on the real tree. Name the producing input.
- **MAJOR:** an R7 item not fixed as ruled, or a source outside the subset that the lint accepts.
- **A refusal of a source outside the subset is not a finding.** A refusal of a source inside the subset is at most
  MINOR.
- **MINOR:** a real defect with limited reach.
- **NIT:** style, or lean-code issues.

A finding without a producing input is a question. A finding outside the F7 diff is in scope only if the F7 diff makes
it reachable or newly wrong. Report anything else under "outside scope", without severity.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: run `scripts/eng8h_gh0_lint.py`'s functions (from this worktree, or a copy of the
  `35af5a4ee` version in your scratch) on small fixtures you write in your scratch directory. Do not import the engine.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere; report anything that should go.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in
  every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG8H-F7 fixes ENG8H-REV7's R7-01 to R7-06 as R-HL1 to R-HL3 rule, without adding a defect
  for sources inside the subset.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F7_REV7_LINT_SUBSET.md`
- **Exercises:**
  - the F7 diff;
  - the round's receipts;
  - CPU probes of the lint on small fixtures.
- **Does not cover:**
  - the engine, which REV5 found clean and the lead's GPU lines accepted;
  - code outside the F7 diff, except where the diff makes it reachable;
  - ENG8H-STALE4, ENG8H-LINT-PP and the registered engine successors;
  - speed;
  - promotion.
- **Operand census:** the callers of `strip`, `strip_if`, `lint_file`, `function_of_lines`, `blank_preprocessor` and `diff_lint` in `scripts/` and
  `tensor_cuda/tests/` (grep only; the test file is grepped, never opened). List them.
- **Baseline isolation:** the prior lint is `35af5a4ee` (the same bytes as `7c2cca0a3`); the fix is `72c3a0c6f`.
- **Required evidence:** `artifacts/eng8h_rev8/REPORT.md` and `artifacts/eng8h_rev8/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives each of R7-01 to R7-06 as FIXED, NOT FIXED or PARTLY FIXED with evidence. Then the new findings by severity, the
    probe commands with outputs, and the files you read.
- **Forbidden configuration:** GPU use, engine imports, writes outside the writable target, git writes, deletes, and
  reading the excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
  - line 55: "an identical condition" names the lint's condition rule under review; no file compare.
  - line 108: "the same bytes as `7c2cca0a3`" is a sha256 equality of the lint file; no clock field.
- **L58:** no probe imports the engine, and none sets `CUDA_VISIBLE_DEVICES`; compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the codex shim's SHIM-RUN line.
- **L64:** reads are this worktree and the REV7 scratch fixtures. No test is run.
- **L74:** filter risk not opened: `tensor_cuda/tests/test_eng8h_host_guard.py`, `tensor_cuda/tests/support/`,
  `scripts/eng8hf1_*.py` to `scripts/eng8hf4_*.py`, `scripts/eng8h_probe.py`, `scripts/eng8h_special.py`,
  `scripts/eng6_probe.py`, `artifacts/eng8h_f4/GHI0_REPRO.json`, `artifacts/eng8h_f4/HOST_PROOF.json`,
  `artifacts/eng8h_f4/repro/`, `artifacts/eng8h_f4/census/`, `artifacts/eng8h_f4/mutants/`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds 0 hits
    in the F7 diff's changed lines.
  - It finds hits in `scripts/eng8hf7_gates.py` and in the F7 row receipts: the CUDA call names in the statement
    fixtures the lint matches. REV6 and REV7 read the same kinds of files on Codex with no stop. The read set has no call-counting stand-in and no injected fault.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to another seat.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8h_rev8/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng8h_rev8/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- R7-01 to R7-06, each FIXED, NOT FIXED or PARTLY FIXED, with file:line;
- the new findings table by severity, with file:line;
- the answers to questions 1 to 4;
- the probe commands with exit codes;
- the files you read.
