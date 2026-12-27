# ENG10-REV2: cross-model confirm review of the ENG10-F1 fix round (Gemini seat via agy; read-only; no GPU)

**Dispatched 2026-12-26** from branch `eng10` at `745134a55`. You are a blind reviewer. A different model (Claude Opus)
wrote ENG10-F1, a round of test and tooling fixes after ENG10's first review and GPU lines:
- **F2:** the GPU step script refuses a run with no valid launcher ticket, in one line, after the lease check and
  before any engine import (REV1 F2: a staged line's inner command run without its launcher failed inside the lease).
- **F3:** the E6 snapshot records symlinks as links, dangling ones included (REV1 F3: it omitted directory symlinks and
  raised on a dangling file symlink).
- **F4:** a single-ID `--only` suite run can be recorded as complete.
- **FIX7-EXIT-WINDOW:** exit-hook tests in `tc_signal/tests/test_fix5_findings.py`, `test_fix6_findings.py`,
  `test_fix7_findings.py` and `tensor_cuda/tests/test_dlpack.py` used fixed sleep windows (a producer callback that
  slept 0.6 s while the exit hook ran). Under load the hook's first step outlasted the window, so the hook saw nothing
  in flight and the test failed on both builds. The round replaces those windows with a hold on a condition.

No engine source changed. The round's GPU lines are run by the lead separately; their results are not part of this
review.

YOUR WRITABLE TARGET is `artifacts/eng10_rev2/` in this worktree, plus the scratch directory `/tmp/eng10rev2_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## Preflight

- creates: /tmp/eng10rev2_scratch/

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10`. Read it in place.

**The diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10 diff de68e1236 745134a55 -- scripts tensor_cuda tc_signal tests
```

Changed: `scripts/eng10_gpu_step.py`, `eng10_suite.py`, `eng10_gpu_line.py`, `eng10_gpu_verdict.py`;
`tc_signal/tests/test_fix5_findings.py`, `test_fix6_findings.py`, `test_fix7_findings.py`;
`tensor_cuda/tests/test_dlpack.py`, `test_eng1.py`, `test_eng10_verdict_import.py`. New: `scripts/eng10f1_exit_rows.py`,
`eng10f1_mutants.py`, `eng10f1_stage.py`, `tensor_cuda/tests/test_eng10f1_tools.py`.

**Read these:**
- The order with the lead's rulings: `orders/ENG10_F1_FIX_ROUND.md` (R-F2, R-F3, R-F4, R-X1 to R-X3, gates H0 to H7,
  mutants mF2, mF3a, mF3b, mF4, mX1 to mX3).
- The findings being confirmed: `artifacts/eng10_rev1/findings.json`, entries F2 and F3.
- The exit hook under test: `tc_signal/tc_signal/__init__.py` (`_release_pending_at_exit`) and the native close at
  `_exit_close_admission` in the `tc_signal` sources (grep for it).
- The receipts `artifacts/eng10_f1/H0.json` to `H7.json`, `MUTANTS.json`, `GPU_LINES.json`, `LEAD_RUN_ADDED.json`,
  `L124_CENSUS.txt` (data, not the author's argument).

**Do not read** (the author's reasoning): `artifacts/eng10_f1/REPORT.md`, any `CHANGELOG.md` entry for ENG10-F1,
`logs/`, and the commit messages on `eng10` (use `git diff`, never `git log -p`, `git show <commit>` or a commit's
message).

## Questions (each with file:line and evidence)

1. **R-F2:** Is the refusal after the lease check and before any engine import on every path through `main`? Does every
   invalid ticket (missing, misplaced, unreadable, for another line, evidence that does not match) refuse with the one
   line and rc 1, and is a valid launcher ticket still accepted? Can a stale ticket from an earlier launch pass?
2. **R-F3:** Does the snapshot record every symlink (file, directory, dangling) by `lstat` and `readlink` without
   following it, leave regular-file records unchanged, and see a link added, removed or retargeted? Does any code path
   still follow a link out of the snapshot roots?
3. **R-F4:** Does a single-ID run now complete when that ID ran, and stay incomplete when the ID is missing or not an ID?
   Can the new completeness rule mark a group run complete when a module failed to collect or a test never ran?
4. **FIX7-EXIT-WINDOW, R-X1 to R-X3:**
   - For each hold site, is the release condition true only after the hook has closed admission? The round detects
     "main thread blocked in the wait" from `/proc` (thread `State` and `voluntary_ctxt_switches`). Can that read be
     true while the main thread is blocked somewhere else (the first step's synchronize, the GIL, a lock) so the
     callback is released before the close? If so, what does the test then assert, and does it still catch a hook that
     never waits?
   - Is the safety limit a failure (the test fails with its own message), never a silent pass?
   - The two device-work windows held by a host function (`cuLaunchHostFunc` through `ctypes`): is the callback object
     kept alive for as long as the driver may call it; can the host function deadlock against a main thread that holds
     the GIL inside a stream or device synchronize; is the stream the one the test means to hold?
   - R-X2: is the RESULT line one write on its own descriptor in every exit script that reports one, and can the
     worker's own output still interleave with it?
   - R-X3: compare each changed test at `de68e1236` and `745134a55`. Is every assertion kept or tightened? Name any that
     was removed, loosened, or made unreachable.
5. **Mutants:** does each of mX1 (close without wait), mX2 (never close) and mX3 (fixed delay restored) model the defect
   it names, and is each killed for that reason rather than by an unrelated crash or setup error? Does mF2, mF3a, mF3b
   and mF4 each break the property its killing row asserts?
6. **The staged F1 GPU lines:** reading `scripts/eng10_gpu_line.py`, `eng10_gpu_step.py`, `eng10_suite.py` and
   `eng10_gpu_verdict.py` with `artifacts/eng10_f1/GPU_LINES.json`, do the eight lines run the changed device IDs and the
   G7 terrain-parent pair on the builds the order names, and can the `f1` verdict pass on a missing or partial receipt?
7. **New defects anywhere in the diff:** a wrong result, a hang, a race, a hidden failure, a test that can no longer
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
- Review by reading. You may run single CPU tests by node ID with `CUDA_VISIBLE_DEVICES=99`, `python3 -B`,
  `PYTHONDONTWRITEBYTECODE=1`, `-p no:cacheprovider` and `--basetemp` under your scratch directory; do not run whole
  files or the suite. Do not run `scripts/eng10_gpu_line.py` or `scripts/eng10f1_stage.py` in any mode.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere.
- Never kill a process you did not start.
- Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in every search.
- **Write as if public:** no personal names; home paths as `os.path.expanduser('~/…')` or `$HOME/…`; other projects'
  code cited as file:line, never copied into your report.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG10-F1 implements R-F2, R-F3, R-F4 and R-X1 to R-X3 as ruled without adding defects, above all
  whether each held exit test still fails when the hook does not close or does not wait.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/orders/ENG10_F1_FIX_ROUND.md`
- **Exercises:** the diff; the round's receipts as data; optional single CPU tests.
- **Does not cover:**
  - the GPU line results (lead-run);
  - the device-work windows in `test_fix2` and `test_fix8` (outside the round, registered separately);
  - the ENG10 engine diff (reviewed in REV1);
  - promotion.
- **Operand census:** the readers of `_e6_files` and `e6_snapshot`, of the suite receipt's `complete` flag, and of the
  launcher ticket, in this worktree (grep only). List them.
- **Baseline isolation:** the prior state is `de68e1236` (the F1 order commit on top of ENG10). The fix is `745134a55`.
- **Required evidence:** `artifacts/eng10_rev2/REPORT.md` and `artifacts/eng10_rev2/findings.json`.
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
- **L127:** n/a (agy seat; the seat writes its own report at `artifacts/eng10_rev2/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **L196:** scratch is `/tmp/eng10rev2_scratch/` (small; the agy sandbox writes only its Preflight folders under
  `/tmp`); no exports, archives or suite copies are made.
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng10_rev2/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- the findings table by severity, with file:line;
- an answer to each of questions 1 to 7;
- the commands with exit codes;
- the files you read.
