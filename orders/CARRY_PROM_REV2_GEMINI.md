# CARRY-PROM-REV2: narrow cross-model confirm of the CARRY-PROM-F1 fix round (Gemini seat via agy; read-only; no GPU)

**Dispatched 2026-12-29** from branch `carry-prom` at the commit of this order. You are a blind reviewer. A different
model (Codex GPT) wrote one fix round for three findings of CARRY-PROM-REV1 (`artifacts/carry_prom_rev1/findings.json`):
- **R-F1 (REV1 F01):** `packed_ineligible_reason` must only report, never check the carry or raise for it. The dense carry
  check must run where dense storage is chosen (explicit dense, or the dense fallback), before any device work. An
  explicit packed request on ineligible keys must raise its ineligibility error with the selector set or unset.
- **R-F2 (REV1 F02):** on the dense path of `apa_selective_attention_sp`, the `TC_APA_SP == "1"` switch must be checked
  before the dense carry. Packed keys keep their order.
- **R-F3 (REV1 F03):** the header comment of `packed_prefill.cuh` must state the caller-selected carry (comment only).

This is a confirm of that one diff only. Under the house review-loop rule, it checks the three fixes and new defects in
the diff, not the earlier rounds again.

YOUR WRITABLE TARGET is `artifacts/carry_prom_rev2/` in this worktree, plus the scratch directory
`/tmp/carrypromrev2_scratch/`. Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at
the scratch directory for every command.

## Preflight

- creates: /tmp/carrypromrev2_scratch/

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom`. Read it in
place.

**The diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom diff 4b687ad7a e839cea10 -- tensor_cuda
```

**Changed files:** `tensor_cuda/tensor_cuda/apa_packed.py`, `tensor_cuda/tensor_cuda/apa_sp2.py`,
`tensor_cuda/src/apa_spo/packed_prefill.cuh` (comment); new `tensor_cuda/tests/test_carry_prom_f1.py`.

**Read these:** the fix order `orders/CARRY_PROM_F1_FIX.md`; the findings `artifacts/carry_prom_rev1/findings.json`;
the receipts as data: `artifacts/carry_prom_f1/K0.md`, `K1.json`, `K2.json`, `K3_CLEAN_EXPORT.json`, `MUTANTS.json` and
`repro.json`.

**Do not read** (the author's reasoning):
- `artifacts/carry_prom_f1/REPORT.md` and `artifacts/carry_prom_f1/LEDGER.md`;
- `logs/`;
- commit messages. Use `git diff`, never `git log -p`, `git show <commit>` or a commit's message.

## Questions (each with file:line and evidence)

1. **R-F1:** does `packed_ineligible_reason` now only report, with no carry check and no raise? Does every path that
   chooses dense storage (explicit or fallback) still run the dense carry check before any device work? Does an explicit
   packed request on ineligible keys raise its ineligibility error with the selector unset, `partition` and `row`?
2. **R-F2:** on the dense path, is the switch checked first, with the engine's existing refusal text, then the dense
   carry? Is the packed path's order unchanged? Did any other refusal move or disappear?
3. **R-F3:** is the `packed_prefill.cuh` change comment-only, and does the comment match the code?
4. **New defects in the diff:** a wrong result, a hidden failure, a test that can no longer fail (do the new rows fail
   on the pre-fix code, as `repro.json` claims, and does each mutant fail for its named reason?), or changed behaviour
   outside the rulings.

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

- **Measures:** whether CARRY-PROM-F1 fixes REV1's F01, F02 and F03 as ruled without adding defects; a confirm of that
  one diff only.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom/orders/CARRY_PROM_F1_FIX.md`
- **Exercises:** the fix diff; the round's receipts as data; optional single CPU tests.
- **Does not cover:**
  - the GPU line results (lead-run);
  - the rest of the promotion diff (REV1 reviewed it);
  - the merge itself.
- **Operand census:** grep only, in this worktree. List the readers of `TC_APA_SP_CARRY`, the callers of
  `packed_attention`, `packed_prefill` and `packed_run`, and the uses of the `carry` argument.
- **Baseline isolation:** the prior state is `4b687ad7a` (code as REV1 reviewed it). The fix is `e839cea10`.
- **Required evidence:** `artifacts/carry_prom_rev2/REPORT.md` and `artifacts/carry_prom_rev2/findings.json`.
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
- **L74:** the author was Codex GPT, so the reviewer is another family (agy, Gemini 4 Carbon high).
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (reading and single tests only).
- **L127:** n/a (agy seat; the seat writes its own report at `artifacts/carry_prom_rev2/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **L188:** n/a (the order stages no command for the lead).
- **L196:** scratch is `/tmp/carrypromrev2_scratch/`. It stays small: the agy sandbox writes only its Preflight folders
  under `/tmp`. No exports, archives or suite copies are made.
- **ID reuse:** `carry_prom_rev2` and `/tmp/carrypromrev2_scratch/` are new; no earlier run used them.
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/carry_prom_rev2/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- the findings table by severity, with file:line;
- an answer to each of questions 1 to 4;
- the commands with exit codes;
- the files you read.
