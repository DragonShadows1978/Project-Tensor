# ENG-GDNC-M0-REV2: narrow cross-model confirm of the memory readout fix (Gemini seat via agy; read-only; no GPU)

**Dispatched 2026-12-31** from branch `gdnc-b1` at the commit of this order. You are a blind reviewer. A different
model (a Claude seat) wrote one fix round for the findings of ENG-GDNC-M0-REV1
(`artifacts/gdnc_m0_rev1/REVIEW.md`):
- **R1 (REV1 F01, blocking):** every CUDA call in `memory_stats()` and `reset_memory_high()` must report its failure by
  building the error, consuming the thread's last-error slot, then throwing, as the engine's `check_cuda_status` does
  (`tensor_cuda/src/kernels.cu`, the ENG8-A R-A2 rule). Messages keep the prefix `"<function>: <CUDA call>"`.
- **R2 (REV1 F02, nit):** the open citation note is replaced by the CUDA Programming Guide 4.3.4.3 citation.
- **R3:** new tests in `tensor_cuda/tests/test_gdnc_m0f3_slot.py`: one stand-in row per CUDA call of the two
  functions (a failure injected into that call; afterwards the slot is clean and an unrelated upload and `a + a`
  succeed), and a device test of the pool counters around 64 MiB allocations.

This is a confirm of that one diff only. It checks the fixes and new defects in the diff, not the earlier rounds again.

YOUR WRITABLE TARGET is `artifacts/gdnc_m0_rev2/` in this worktree, plus the scratch directory
`/tmp/gdncm0rev2_scratch/`. Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at
the scratch directory for every command.

## Preflight

- creates: /tmp/gdncm0rev2_scratch/

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc`. Read it in place.

**The diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc diff ccad5ba46 e91761d3c -- tensor_cuda
```

**Changed files:** `tensor_cuda/src/kernels.cu` (the readout only); new `tensor_cuda/tests/test_gdnc_m0f3_slot.py`.

**Read these:** the fix order `orders/ENG_GDNC_M0_F3.md`; the review `artifacts/gdnc_m0_rev1/REVIEW.md`; the engine's
`check_cuda_status` and `cuda_check_last` in `kernels.cu`; the stand-in `tensor_cuda/tests/support/eng8_fakert.c`; the
receipts as data: `artifacts/gdnc_m0_f3/MUTANT.json`, `SASS.json`, `T1.json` and `S1.json`.

**Do not read** (the author's reasoning):
- `artifacts/gdnc_m0_f3/REPORT.md`;
- `logs/`;
- commit messages. Use `git diff`, never `git log -p`, `git show <commit>` or a commit's message.

## Questions (each with file:line and evidence)

1. **R1:** does every CUDA call in the two functions and their shared helper now consume the slot before throwing? Is
   any call left on a path that throws without consuming it, or that consumes the slot on success (swallowing an
   earlier, unrelated error)? Do the messages keep their prefix?
2. **R2:** is the change comment-only, and does the citation match what the code reads and resets?
3. **R3:** does each stand-in row inject into the call it names, and fail on the pre-fix code (as `MUTANT.json`
   claims)? Does the device test fail when a counter is flat or a reset does nothing?
4. **New defects in the diff:** a wrong reading, a hidden failure, a test that can no longer fail, or changed behaviour
   outside R1 to R3.

## Severity

- **BLOCKING:** a wrong reading, an error slot left stale on a reachable path, memory unsafety, or a test that can pass
  while the property it names is broken. Name the producing path.
- **MAJOR:** behaviour different from the stated intent, or a reachable contract violation.
- **MINOR:** a real defect with limited reach.
- **NIT:** style or lean-code issues.

A finding without a producing path or failure scenario is a question.

## How you may check

- Read-only everywhere except your writable target.
- Review by reading.
- You may run single CPU tests of `tensor_cuda/tests/test_gdnc_m0f3_slot.py` by node ID. Run them with:
  - `CUDA_VISIBLE_DEVICES=99`;
  - `python3 -B` and `PYTHONDONTWRITEBYTECODE=1`;
  - `-p no:cacheprovider`;
  - `--basetemp` under your scratch directory.
- Do not run whole files other than that one, or the suite.
- Do not run `scripts/gdnc_m0f3_line.py` in any mode.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:**
  - never run `forge-gpu-run`, `compute-sanitizer` or `nvidia-smi`;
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

- **Measures:** whether ENG-GDNC-M0-F3 fixes REV1's F01 and F02 as ruled, and whether its tests can fail, without
  adding defects; a confirm of that one diff only.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc/orders/ENG_GDNC_M0_F3.md`
- **Exercises:** the fix diff; the round's receipts as data; optional single CPU tests of the new file.
- **Does not cover:**
  - the GPU line results (lead-run);
  - the chunked training op (reviewed in ENG-GDNC-B1-REV1 to REV3);
  - the merge itself.
- **Operand census:** grep only, in this worktree: the callers of `check_cuda_status`, `memory_stats`,
  `reset_memory_high` and `synchronized_pool`.
- **Baseline isolation:** the prior state is `ccad5ba46` (the readout as REV1 reviewed it). The fix is `e91761d3c`.
- **Required evidence:** `artifacts/gdnc_m0_rev2/REPORT.md` and `artifacts/gdnc_m0_rev2/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives the findings by severity, an answer per question, the commands with outputs, and the files you
    read.
- **Forbidden configuration:** GPU use, writes outside the writable target, git writes, deletes, running the line
  script, and reading the excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** single tests run with `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tests/test_gdnc_m0f3_slot.py`
    before the first test.
  - Guard: the stand-in rows run in child interpreters with the GPU hidden, as the test file itself requires.
  - compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the agy shim's SHIM-RUN line.
- **L64:** reads are this worktree only. Single tests read the package and the tracked files they name.
- **L74:** filter risk off Codex (agy Gemini 4 Carbon high; the author was a Claude seat, so the reviewer is another family).
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (reading and single tests only).
- **L127:** n/a (agy seat; the seat writes its own report at `artifacts/gdnc_m0_rev2/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **L188:** n/a (the order stages no command for the lead).
- **L196:** scratch is `/tmp/gdncm0rev2_scratch/`. It stays small: the agy sandbox writes only its Preflight folders
  under `/tmp`. No exports, archives or suite copies are made.
- **L205:** n/a (every command at nice 19; nothing is timed).
- **ID reuse:** `gdnc_m0_rev2` and `/tmp/gdncm0rev2_scratch/` are new; no earlier run used them.
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/gdnc_m0_rev2/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- the findings table by severity, with file:line;
- an answer to each of questions 1 to 4;
- the commands with exit codes;
- the files you read.
