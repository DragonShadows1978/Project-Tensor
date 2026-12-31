# ENG-GDNC-M0-REV2C: narrow cross-family confirm of the memory readout fix (Codex seat; read-only; no GPU)

**Dispatched 2026-12-31** from branch `gdnc-b1` at the commit of this order. You are a blind reviewer from another AI
family than the fix's author (a Claude seat). The owner waived this check for the install and offered the Codex usage
for it; it runs before the install. The fix closes two findings of ENG-GDNC-M0-REV1 (`artifacts/gdnc_m0_rev1/REVIEW.md`):
- **R1 (F01, blocking):** every CUDA call in `memory_stats()` and `reset_memory_high()` must report its failure by
  building the error, consuming the thread's last-error slot, then throwing, as the engine's `check_cuda_status` does
  (`tensor_cuda/src/kernels.cu`). Messages keep the prefix `"<function>: <CUDA call>"`.
- **R2 (F02, nit):** the open citation note is replaced by the CUDA Programming Guide 4.3.4.3 citation.

A confirm of that one product diff only.

You write nothing in the worktree. Your only writable place is `$TMPDIR`, which the lead sets to
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tmp_gdnc_m0rev2c`. Your final message is the report.

## What you review

```
git diff ccad5ba46 e91761d3c -- tensor_cuda/src/kernels.cu
```

**Read these:** this order; `artifacts/gdnc_m0_rev1/REVIEW.md`; the engine's `check_cuda_status` and `cuda_check_last`
in `kernels.cu`; and, through a program that prints only counts and verdict fields, the receipts
`artifacts/gdnc_m0_f3/MUTANT.json`, `SASS.json` and `S1.json`.

**Do not read** (the author's reasoning): `artifacts/gdnc_m0_f3/REPORT.md`, `artifacts/gdnc_m0_rev2/REVIEW.md`, `logs/`
and commit messages. Use `git diff`, never `git log -p` or `git show <commit>`.

**Do not open (they stop Codex seats):** `tensor_cuda/tests/test_gdnc_m0f3_slot.py`, everything under
`tensor_cuda/tests/support/`, and any other code file (`*.py`, `*.cpp`, `*.cu`, `*.h`, `*.sh`) in this worktree that
`rg -l 'ctyp[e]s|LD_PRE[L]OAD'` lists (the brackets keep this order off that list). Check each code file before opening
it. This covers what you read into your own context; programs may read receipts as long as they print only counts and
verdicts.

## Questions (each with file:line and evidence)

1. **R1:** does every CUDA call in the two functions and their shared helper now go through `check_cuda_status` (or
   the same build-consume-throw order)? Is any call left that throws without consuming the slot, or that consumes it on
   success (swallowing an unrelated earlier error)? Do the messages keep their prefix?
2. **R2:** is the change comment-only?
3. **Nothing else moves:** does the diff touch anything outside the readout? Do the receipts' counts agree (the mutant
   rows fail on the old code, 0 SASS differences, 0 suite differences)?
4. **New defects in the diff.**

## Severity

- **BLOCKING:** a wrong reading, an error slot left stale on a reachable path, memory unsafety, or a change to any
  other result. Name the producing path.
- **MINOR:** a real defect with limited reach.
- **NIT:** style.

## How you may check

- Read-only, by reading. No tests, no builds, no suite.
- Every command under `timeout` (at most 10 minutes) and `nice -n 19`, with `CUDA_VISIBLE_DEVICES=99`.
- **No GPU:** never run `forge-gpu-run`, `compute-sanitizer` or `nvidia-smi`.
- **No git writes. No subagents. No network.**
- **No deletes**, anywhere outside `$TMPDIR`. Never kill a process you did not start. Never walk `/`, `/mnt` or
  `/mnt/Shared` recursively.
- **Write as if public:** no personal names; home paths as `$HOME/…`; other projects' code cited as file:line.

## Mechanism & scope

- **Measures:** whether the M0-F3 product diff fixes REV1's F01 and F02 as ruled without adding defects, by reading.
- **Mechanism doc:** `orders/ENG_GDNC_M0_F3.md`
- **Exercises:** the one-file product diff, and three receipts as data.
- **Does not cover:** the new test file (closed to Codex seats; a Claude stand-in reviewed it in M0-REV2B); the card
  line (lead-run); the chunked training op; the merge.
- **Operand census:** grep only, in this worktree: the callers of `check_cuda_status`, `memory_stats`,
  `reset_memory_high` and `synchronized_pool`.
- **Baseline isolation:** the prior state is `ccad5ba46`; the fix is `e91761d3c`.
- **Required evidence:** the final message.
- **Forbidden configuration:** writes outside `$TMPDIR`, GPU use, git writes, deletes, and opening the closed files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review. Line 24: the receipts are read as data, no comparison is gated;
  line 42: "0 SASS differences, 0 suite differences" are the receipts' own verdicts, read, not recomputed.
- **L58:** `CUDA_VISIBLE_DEVICES=99` in every command; no test is run.
- **L59:** the registration is this file's commit; the start record is the shim's SHIM-RUN line.
- **L64:** reads are this worktree only.
- **L74:** filter risk files not opened: `tensor_cuda/tests/test_gdnc_m0f3_slot.py`, `tensor_cuda/tests/support/`, and
  every code file the closed-file pattern lists.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L114:** big jobs: none (reading only).
- **L127:** Codex seat: the final message is the report; the lead files it at `artifacts/gdnc_m0_rev2c/REVIEW.md`.
- **L196:** scratch is `$TMPDIR` on the NVMe; it stays empty or tiny.
- **L203:** this order does not match its own closed-file pattern: `rg -l 'ctyp[e]s|LD_PRE[L]OAD' orders/ENG_GDNC_M0_REV2C.md`,
  0 hits.
- **L205:** n/a (every command at nice 19; nothing is timed).
- **ID reuse:** `gdnc_m0_rev2c` and `ENG-GDNC-M0-REV2C` are new.
- **All other lessons:** n/a (a read-only review with no gates, runs or writes).

## Done

Your final message gives: the findings by severity with file:line (a producing path for each blocking one), an answer
to each of questions 1 to 4, the commands with exit codes, and the files you read.
