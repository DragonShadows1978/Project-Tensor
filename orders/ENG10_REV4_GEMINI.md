# ENG10-REV4: narrow cross-model confirm of the ENG10-F4 fix round (Gemini seat via agy; read-only; no GPU)

**Dispatched 2026-12-26** from branch `eng10` at the commit of this order. You are a blind reviewer. A different model
(Claude Opus) wrote one round of test fixes for three minor findings of ENG10-REV3
(`artifacts/eng10_rev3/findings.json`, F1 to F3):
- **R-I1 (REV3 F1):** the exit-wait diagnostic helper compared `Decimal` due times with the float callback length, so a
  due time equal to the callback length (10.4, 10.8) was counted. It must now compare exactly in decimal.
- **R-I2 (REV3 F2):** the count fixed before the run used a different rule from the helper (it disagreed at exactly 5.0
  and 10.0 s, and stopped at 2 from 20 s up). One rule per file must now give the count before the run, the `LINES`
  value of the held script, the choice of the no-line branch and the post-run `shutdown_diagnostics` assertion: the
  number of nominal due times (5.0 s, then each twice the one before, no cap) strictly before the callback length.
- **R-I3 (REV3 F3):** `e6_snapshot` of a subpath walked through a linked outer root. It must now never walk through a
  link anywhere on the path from the outer root to the target; such a link is recorded from `os.lstat` and
  `os.readlink`.

No engine source changed. This is a confirm of that one diff only: under the house review-loop rule, it checks the
three fixes and new defects in the diff, not the earlier rounds again.

YOUR WRITABLE TARGET is `artifacts/eng10_rev4/` in this worktree, plus the scratch directory `/tmp/eng10rev4_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## Preflight

- creates: /tmp/eng10rev4_scratch/

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10`. Read it in place.

**The diff** (REV3 reviewed everything up to `f8e6cf65d`; `0776cfd59` adds only orders and receipts on top of it):

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10 diff 0776cfd59 333563221 -- scripts tensor_cuda tc_signal tests
```

**Changed files:** `scripts/eng10_common.py`, `eng10_gpu_line.py`, `eng10_gpu_verdict.py`, `eng10_suite.py`;
`tc_signal/tests/test_fix5_findings.py`; `tensor_cuda/tests/test_dlpack.py`, `test_eng1.py`,
`test_eng10_verdict_import.py`.

**New files:** `scripts/eng10f4_k0.py`, `eng10f4_mutants.py`, `eng10f4_stage.py`;
`tensor_cuda/tests/test_eng10f4_rows.py`.

**Read these:**
- The order with the lead's rulings: `orders/ENG10_F4_FIX_ROUND.md` (R-I1 to R-I3, gates K0 to K6, mutants mI1 to mI3).
- The findings being confirmed: `artifacts/eng10_rev3/findings.json`.
- The engine's diagnostic schedule: `tc_signal/src/dlpack_operand.h` and `tensor_cuda/src/bindings.cpp`; grep for
  "doubled".
- The receipts, as data and not as the author's argument: `artifacts/eng10_f4/K0.json` to `K6.json`, `MUTANTS.json`,
  `EXPECTED_CHANGES.json`, `GPU_LINES.json` and `VERDICT_FIXTURES.json`.

**Do not read** (the author's reasoning):
- `artifacts/eng10_f4/REPORT.md`;
- any `CHANGELOG.md` entry for ENG10-F4;
- `logs/`;
- the commit messages on `eng10`. Use `git diff`, never `git log -p`, `git show <commit>` or a commit's message.

## Questions (each with file:line and evidence)

1. **R-I1:** in both files, is every comparison of a due time with the callback length exact in decimal? Is a due time
   equal to the callback length never counted? Did anything else in the helper change?
2. **R-I2:**
   - In each file, is there one rule, called from every place the expected count is used: before the run, the `LINES`
     value passed to the held script, the no-line branch, and (in `test_dlpack.py`) the `shutdown_diagnostics`
     assertion?
   - Does the rule give 0 at 5.0, 1 at 10.0, 2 at 20.0 and 4 at 45.0, and agree with the helper's count on an on-time
     sequence at every callback length, including lengths with more than one decimal digit?
   - Is the no-line branch taken exactly when the count is 0? Is any assertion that ran before now unreachable?
   - Is every other assertion of the two tests kept or tightened? `shutdown_timeouts` and `shutdown_diagnostics` must
     remain.
3. **R-I3:**
   - Does `e6_snapshot` record the first link on the path from the outer root to the target, live or dangling, without
     reading through it, for a linked `artifacts`, a linked `eng1` and a link deeper down?
   - Does any code path still walk into a link's target?
   - Are regular trees, and a target that is itself a link, recorded exactly as before? Do the existing E6 tests and
     their IDs stand unchanged?
   - Does the read check in the new rows really observe reads in the outside tree, so a regression would fail?
4. **Mutants:** does each of mI1 to mI3 model the defect it names, and is each killed for that reason (in both files
   for mI1 and mI2), not by an unrelated crash or setup error?
5. **The staged F4 GPU lines:** read `scripts/eng10_gpu_line.py`, `eng10_suite.py` and `eng10_gpu_verdict.py` with
   `artifacts/eng10_f4/GPU_LINES.json`. Do the eight lines run the changed IDs and the terrain-parent pair on the builds
   the order names? Can the `f4` verdict pass when a line's receipt is missing, partial or malformed? Do the `f1` to
   `f3` verdicts still behave as before?
6. **New defects anywhere in the diff:** a wrong result, a hang, a race, a hidden failure, a test that can no longer
   fail, or changed behaviour outside the rulings.

## Severity

- **BLOCKING:** a test that can pass while the property it names is broken, a hang without a bound, a race, or a hidden
  failure on a path the suite runs. Name the producing path.
- **MAJOR:** a ruling not implemented as ruled, or a reachable contract violation.
- **MINOR:** a real defect with limited reach.
- **NIT:** style or lean-code issues.

A finding without a producing path or failure scenario is a question.

## How you may check

- Read-only everywhere except your writable target.
- Review by reading.
- You may run single CPU tests by node ID. Run them with:
  - `CUDA_VISIBLE_DEVICES=99`;
  - `python3 -B` and `PYTHONDONTWRITEBYTECODE=1`;
  - `-p no:cacheprovider`;
  - `--basetemp` under your scratch directory.
- Do not run whole files or the suite.
- Do not run `scripts/eng10_gpu_line.py` or any `scripts/eng10f*_stage.py` in any mode.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:**
  - never run `forge-gpu-run` or `compute-sanitizer`;
  - never set `CUDA_VISIBLE_DEVICES` to a real device index, and never unset it.
- **No git writes. No subagents.**
- **No deletes:** never remove any file, anywhere.
- Never kill a process you did not start.
- Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in every search.
- **Write as if public:**
  - no personal names;
  - home paths as `os.path.expanduser('~/…')` or `$HOME/…`;
  - other projects' code cited as file:line, never copied into your report.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG10-F4 implements R-I1 to R-I3 as ruled without adding defects; above all, whether the two
  exit-wait checks still fail when the engine prints a wrong number of lines or on a wrong schedule, and whether the E6
  snapshot never follows a link on its path.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/orders/ENG10_F4_FIX_ROUND.md`
- **Exercises:** the diff; the round's receipts as data; optional single CPU tests.
- **Does not cover:**
  - the GPU line results (lead-run);
  - the ENG10 engine diff (REV1), the F1 diff (REV2), the F2 and F3 diff (REV3);
  - promotion.
- **Operand census:** grep only, in this worktree; list them: the readers of `_check_diag_lines`, `_diag_count`,
  `_census`, `e6_snapshot` and `_e6_files`, and of the `f4` plan and verdict.
- **Baseline isolation:** the prior state is `0776cfd59` (code as REV3 reviewed it). The fix is `333563221`.
- **Required evidence:** `artifacts/eng10_rev4/REPORT.md` and `artifacts/eng10_rev4/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives the findings by severity, an answer per question, the commands with outputs, and the files you
    read.
- **Forbidden configuration:** GPU use, writes outside the writable target, git writes, deletes, running the staging or
  line scripts, and reading the excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** single tests run with `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census
    `grep -rn "CUDA_VISIBLE_DEVICES" tc_signal/tests tensor_cuda/tests scripts` before the first test.
  - Guard: no test with a hit is run.
  - compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the agy shim's SHIM-RUN line.
- **L64:** reads are this worktree only. Single tests read the package and the tracked files they name.
- **L74:** the author was Claude Opus, so the reviewer is another model (agy, Gemini 4 Carbon high). The diff holds
  `ctypes` and host-function harnesses, which stay off Codex.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (reading and single tests only).
- **L127:** n/a (agy seat; the seat writes its own report at `artifacts/eng10_rev4/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **L188:** n/a (the order stages no command for the lead).
- **L196:** scratch is `/tmp/eng10rev4_scratch/`. It stays small: the agy sandbox writes only its Preflight folders
  under `/tmp`. No exports, archives or suite copies are made.
- **ID reuse:** `eng10_rev4` and `/tmp/eng10rev4_scratch/` are new; no earlier run used them.
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng10_rev4/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- the findings table by severity, with file:line;
- an answer to each of questions 1 to 6;
- the commands with exit codes;
- the files you read.
