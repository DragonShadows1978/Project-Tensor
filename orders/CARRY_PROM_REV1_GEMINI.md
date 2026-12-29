# CARRY-PROM-REV1: blind cross-model review of the partition-carry promotion against production (Gemini seat via agy; read-only; no GPU)

**Dispatched 2026-12-28** from branch `carry-prom` at the commit of this order. You are a blind reviewer. Other models
wrote this code: Codex GPT (the CARRY-I1 selector and kernel reset, and the CARRY-PROM default change) and Claude Opus
(the CARRY-I1-F1 dense guard). It is proposed for production. Review everything it changes relative to production main.

What it is meant to do:
- **Packed SP prefill** gains a partition carry: the running maximum resets at every 2,048-key partition, as packed
  decode already does. Selections then do not depend on how a prompt is split.
- **The selector:** `TC_APA_SP_CARRY` is unset or empty (now: partition), `partition`, `split` (the old default: row
  prefill, partition decode) or `row` (row in both).
- **Dense storage** keeps its rule and refuses `row` and `partition`.
- No margin, table, signature or tolerance change is intended.

YOUR WRITABLE TARGET is `artifacts/carry_prom_rev1/` in this worktree, plus the scratch directory
`/tmp/carrypromrev1_scratch/`. Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at
the scratch directory for every command.

## Preflight

- creates: /tmp/carrypromrev1_scratch/

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom`. Read it in
place.

**The diff against production main** (`prod-main-20261228` is production main `0b9486150`, fetched into this repository):

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom diff prod-main-20261228 4b687ad7a -- tensor_cuda docs/APA.md
```

**Files to read with the diff:**
- `tensor_cuda/src/apa_spo/packed_prefill.cuh` and `tensor_cuda/src/bindings.cpp`: the kernel reset and its argument;
- `tensor_cuda/tensor_cuda/apa_packed.py` and `apa_sp2.py`: the selector, the routes and the dense guard;
- the tests `tensor_cuda/tests/test_carry_i1_dispatch.py`, `test_carry_i1_rule.py`, `carry_i1_reference.py`,
  `test_carry_prom_default.py` and `test_apa_p1d_policy.py`;
- `docs/APA.md`, the carry text near lines 120 to 140.

**Receipts, as data and not as the author's argument:** `artifacts/carry_prom/K0.json` to `K5.json`, `SPLIT.json`,
`GPU_LINES.json` and `VERDICT_FIXTURES.json`.

**Do not read** (the author's reasoning):
- `artifacts/carry_prom/REPORT.md` and `artifacts/carry_prom/LEDGER.md`;
- any `REPORT.md` under `artifacts/carry_i1*/`;
- `logs/`;
- commit messages. Use `git diff`, never `git log -p`, `git show <commit>` or a commit's message.

## Questions (each with file:line and evidence)

1. **The kernel reset:** in `packed_prefill.cuh`, does the partition carry reset the running maximum exactly at each
   2,048-key partition boundary of the visible keys, for every query row, chunk and head grouping? Can a key in one
   partition influence a later partition's threshold? Is the row path unchanged?
2. **The selector:** for each value (unset, empty, `partition`, `split`, `row`, anything else), does prefill use the rule
   stated above, and decode too? Does an unknown value raise before any device work? Is the route label honest?
3. **Dense storage:** is dense storage's behaviour unchanged with the selector unset, and does it refuse `row` and
   `partition` before any device work? Can any public entry reach the packed kernels with an unchecked carry value?
4. **Callers:** does any other caller of `packed_attention` or the native entries (for example `apa_sp2.py:124`) still
   assume the old default, or pass a carry the selector does not check?
5. **Tests:** do the new and changed tests fail if the default reverts to split, if explicit split changes, or if dense
   storage takes the new default? Is any old assertion weakened? Do the bitwise rows compare real, nonconstant outputs
   and masks?
6. **Docs:** does `docs/APA.md` state the default, the explicit values, dense storage's rule and the 2,048-key boundary
   as the code implements them?
7. **New defects anywhere in the diff:** a wrong result, an out-of-bounds access, a race, a hidden failure, a test that
   can no longer fail, or changed behaviour outside the stated intent.

## Severity

- **BLOCKING:** wrong attention output or selection on a reachable input, memory unsafety, or a test that can pass while
  the property it names is broken. Name the producing path.
- **MAJOR:** behaviour different from the stated intent, or a reachable contract violation.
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
- Do not run `artifacts/carry_prom/gpu_line.py` or `gpu_step.py` in any mode.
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

- **Measures:** whether the partition-carry promotion implements the stated intent against production without adding
  defects; above all, whether the kernel reset is exact at every partition boundary and the default and explicit values
  route as stated.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom/orders/CARRY_PROM_DEFAULT.md`
- **Exercises:** the diff against production main; the round's receipts as data; optional single CPU tests.
- **Does not cover:**
  - the GPU line results (lead-run);
  - the CARRY-AB harness scripts (not part of the promotion);
  - the merge itself.
- **Operand census:** grep only, in this worktree. List the readers of `TC_APA_SP_CARRY`, the callers of
  `packed_attention`, `packed_prefill` and `packed_run`, and the uses of the `carry` argument.
- **Baseline isolation:** the prior state is production main `0b9486150` (`prod-main-20261228`). The candidate is
  `4b687ad7a`.
- **Required evidence:** `artifacts/carry_prom_rev1/REPORT.md` and `artifacts/carry_prom_rev1/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives the findings by severity, an answer per question, the commands with outputs, and the files you
    read.
- **Forbidden configuration:** GPU use, writes outside the writable target, git writes, deletes, running the staging or
  line scripts, and reading the excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** single tests run with `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tests` before the
    first test.
  - Guard: no test with a hit is run.
  - compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the agy shim's SHIM-RUN line.
- **L64:** reads are this worktree only. Single tests read the package and the tracked files they name.
- **L74:** the authors were Codex GPT and Claude Opus, so the reviewer is a third family (agy, Gemini 4 Carbon high).
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (reading and single tests only).
- **L127:** n/a (agy seat; the seat writes its own report at `artifacts/carry_prom_rev1/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **L188:** n/a (the order stages no command for the lead).
- **L196:** scratch is `/tmp/carrypromrev1_scratch/`. It stays small: the agy sandbox writes only its Preflight folders
  under `/tmp`. No exports, archives or suite copies are made.
- **ID reuse:** `carry_prom_rev1` and `/tmp/carrypromrev1_scratch/` are new; no earlier run used them.
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/carry_prom_rev1/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- the findings table by severity, with file:line;
- an answer to each of questions 1 to 7;
- the commands with exit codes;
- the files you read.
