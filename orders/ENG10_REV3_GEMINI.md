# ENG10-REV3: cross-model confirm review of the ENG10-F2 and ENG10-F3 fix rounds (Gemini seat via agy; read-only; no GPU)

**Dispatched 2026-12-26** from branch `eng10` at the commit of this order. You are a blind reviewer. A different model
(Claude Opus) wrote two rounds of test and tooling fixes after ENG10-REV2:
- **ENG10-F2** fixes REV2's findings:
  - **R-G1:** the GPU step accepts only a ticket from a launch that has not yet reached the lease (REV2 F1: a stale
    ticket left by an earlier launch was accepted).
  - **R-G2:** every subprocess that runs a held script waits strictly longer than the hold limit (REV2 F2: the timeout
    equalled the 60 s hold limit, so a timeout showed in place of the hold's own message).
  - **R-G3:** a snapshot root that is itself a symlink is recorded as a link and never followed (REV2 F3).
  - **R-G4:** the verdicts record a malformed receipt as INVALID and write their check file (REV2 F4).
- **ENG10-F3** fixes one check found by the lead's F2 GPU lines:
  - Two exit-wait tests asserted that the engine's diagnostic lines appear at fixed instants (5.0 s and 10.0 s, ±0.5 s).
  - The engine writes each later line when the time waited has doubled since the previous one. That is its documented
    contract: see `tc_signal/src/dlpack_operand.h` and `tensor_cuda/src/bindings.cpp`; grep for "doubled".
  - On a GPU exit, a first line printed 0.4 s late moved the second line past 10.5 s, and the test failed.
  - **R-H1:** each check now asserts every printed line against the documented schedule. It also asserts the line
    count.
  - **R-H2:** a parametrized case whose line count is not fixed under the bound moves to the middle of its interval.

No engine source changed in either round. The lead ran both rounds' GPU lines. F3's lines passed. Those results are not
part of this review.

YOUR WRITABLE TARGET is `artifacts/eng10_rev3/` in this worktree, plus the scratch directory `/tmp/eng10rev3_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## Preflight

- creates: /tmp/eng10rev3_scratch/

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10`. Read it in place.

**The diff** (REV2 reviewed everything up to `745134a55`):

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10 diff 745134a55 f8e6cf65d -- scripts tensor_cuda tc_signal tests
```

**Changed files:**
- `scripts/eng10_common.py`, `eng10_gpu_line.py`, `eng10_gpu_step.py`, `eng10_gpu_verdict.py`, `eng10_suite.py`,
  `eng10f1_stage.py`;
- `tc_signal/tests/test_fix5_findings.py`;
- `tensor_cuda/tests/test_dlpack.py`, `test_eng1.py`, `test_eng10_verdict_import.py`.

**New files:**
- `scripts/eng10f2_mutants.py`, `eng10f2_stage.py`, `eng10f3_exit_lines.py`, `eng10f3_k0.py`, `eng10f3_mutants.py`,
  `eng10f3_stage.py`;
- `tensor_cuda/tests/test_eng10f2_tools.py`, `test_eng10f3_diag.py`.

**Read these:**
- The orders with the lead's rulings:
  - `orders/ENG10_F2_FIX_ROUND.md`: R-G1 to R-G4, gates K0 to K7, mutants mG1 to mG4;
  - `orders/ENG10_F3_FIX_ROUND.md`: R-H1, R-H2, gates K0 to K6, mutants mH1 to mH5.
- The findings being confirmed: `artifacts/eng10_rev2/findings.json` (F1 to F4).
- The engine's diagnostic schedule, in the native sources: `tc_signal/src/dlpack_operand.cpp`, `dlpack_operand.h` and
  `tensor_cuda/src/bindings.cpp`. Grep for the diagnostic writes and for "doubled".
- The receipts, as data and not as the author's argument:
  - `artifacts/eng10_f2/K0.json` to `K7.json` and `MUTANTS.json`;
  - `artifacts/eng10_f3/K0.json` to `K6.json`, `MUTANTS.json`, `VERDICT_FIXTURES.json`, `GPU_LINES.json` and
    `EXPECTED_CHANGES.json`.

**Do not read** (the author's reasoning):
- `artifacts/eng10_f2/REPORT.md` and `artifacts/eng10_f3/REPORT.md`;
- any `CHANGELOG.md` entry for ENG10-F2 or ENG10-F3;
- `logs/`;
- the commit messages on `eng10`. Use `git diff`, never `git log -p`, `git show <commit>` or a commit's message.

## Questions (each with file:line and evidence)

1. **R-G1:**
   - Does the step now refuse a ticket whose launch directory shows that the launch has reached the lease, with the one
     line and rc 1?
   - Is a fresh launcher ticket still accepted?
   - Is the refusal still after the lease check and before any engine import, on every path through `main`?
2. **R-G2:**
   - Does every subprocess that runs a held script now wait strictly longer than the hold limit plus the script's other
     steps?
   - Was the hold limit left unchanged rather than lowered?
   - When the hold condition never becomes true, does the test fail with the hold's own message?
3. **R-G3:**
   - Is a root that is a symlink, live or dangling, recorded from `os.lstat` and `os.readlink` without being followed?
   - Does any code path still walk into a root's target?
   - Are regular roots recorded as before?
4. **R-G4:**
   - Does a malformed receipt give INVALID with the check file written, in the f1, f2 and f3 verdicts?
   - Can any verdict pass on a missing, partial or malformed receipt?
   - Can a re-run against an existing check file pass when its content differs?
5. **R-H1 and R-H2:**
   - Compare each check with the engine's schedule at the cited native lines. Does it accept every on-time sequence the
     engine can print, and reject:
     - a fixed schedule;
     - a schedule built from the first delay alone;
     - a missing line or an extra line;
     - a line earlier than its due time beyond the rounding allowance;
     - a line later than due plus 0.5 s?
   - Is the expected count right at the boundaries: a due time equal to the callback length, and a callback just under
     5.0 s?
   - Can a case's count vary between runs under the bound, and did R-H2 move exactly the cases where it can?
   - Compare each changed test at `745134a55` and `f8e6cf65d`. Is every other assertion kept or tightened? Name any
     that was removed, loosened or made unreachable.
     - test_dlpack's `shutdown_timeouts` and `shutdown_diagnostics` counter assertions must remain.
6. **Mutants:**
   - Does each of mG1 to mG4 and mH1 to mH5 model the defect it names?
   - Is each one killed for that reason, and not by an unrelated crash or setup error?
7. **The staged F3 GPU lines:** read `scripts/eng10_gpu_line.py`, `eng10_suite.py` and `eng10_gpu_verdict.py` together
   with `artifacts/eng10_f3/GPU_LINES.json`.
   - Do the eight lines run the changed IDs and the terrain-parent pair on the builds the order names?
   - Can the `f3` verdict pass when any line's receipt is missing or partial?
8. **New defects anywhere in the diff:** check for:
   - a wrong result;
   - a hang;
   - a race;
   - a hidden failure;
   - a test that can no longer fail;
   - changed behaviour outside the rulings.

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

- **Measures:** whether ENG10-F2 implements R-G1 to R-G4 as ruled, and ENG10-F3 implements R-H1 and R-H2 as ruled,
  without adding defects. Above all: whether each changed exit-wait check still fails when the engine prints on a wrong
  schedule, prints a wrong number of lines, or never waits.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/orders/ENG10_F3_FIX_ROUND.md`
- **Exercises:** the diff; the rounds' receipts as data; optional single CPU tests.
- **Does not cover:**
  - the GPU line results (lead-run);
  - the ENG10 engine diff (reviewed in REV1);
  - the ENG10-F1 diff (reviewed in REV2);
  - promotion.
- **Operand census:** grep only, in this worktree; list them:
  - the readers of the launcher ticket;
  - the readers of the hold limit and the subprocess timeouts in `test_dlpack.py`;
  - the readers of `_e6_files` and `e6_snapshot`;
  - the readers of each verdict's check file;
  - the readers of the new diagnostic-line check in both test files.
- **Baseline isolation:** the prior state is `745134a55` (ENG10-F1, as REV2 reviewed it). The fix is `f8e6cf65d`.
- **Required evidence:** `artifacts/eng10_rev3/REPORT.md` and `artifacts/eng10_rev3/findings.json`.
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
- **L127:** n/a (agy seat; the seat writes its own report at `artifacts/eng10_rev3/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **L188:** n/a (the order stages no command for the lead).
- **L196:** scratch is `/tmp/eng10rev3_scratch/`. It stays small: the agy sandbox writes only its Preflight folders
  under `/tmp`. No exports, archives or suite copies are made.
- **ID reuse:** `eng10_rev3` and `/tmp/eng10rev3_scratch/` are new; no earlier run used them.
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng10_rev3/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- the findings table by severity, with file:line;
- an answer to each of questions 1 to 8;
- the commands with exit codes;
- the files you read.
