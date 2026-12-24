# DOCS-STREAMLINE-REV2: narrow confirm of the review fixes (Codex seat; read-only; no GPU)

**Dispatched 2026-12-24** from branch `docs-streamline` at the commit that adds this order. You are a blind reviewer. A
different model (Claude) wrote a documentation change for the public Project-Tensor repository: a rewritten README, a
project changelog, a decode-session section in `docs/APA.md`, and CuPy-era files moved from the root to `legacy/`. A
first review (DOCS-STREAMLINE-REV1, Gemini) found 0 BLOCKING, 0 MAJOR, 5 MINOR and 2 NIT. The author fixed all seven in
one commit. You confirm that commit only.

YOUR WRITABLE TARGET is `artifacts/docs_streamline_rev2/` in this worktree, plus the scratch directory
`/tmp/docsrev2_scratch/`. Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the
scratch directory for every command.

## Preflight

- creates: /tmp/docsrev2_scratch/

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_docs`. Read it in place.

**The fix diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_docs diff c1989a54f 6f7c9b599
```

**The findings it answers:** `artifacts/docs_streamline_rev1/findings.json` (F-01 to F-07), with the reviewer's report
`artifacts/docs_streamline_rev1/REPORT.md`.

**The records the fixed lines cite** (read what each check needs):
- `git show -s` of `72faefc2`, `e4d39d14`, `7cfd55e3`, `c9584dfa` and `1c2e8b0c`;
- `artifacts/ds1port_promotion/PROMOTION.md` (the five-cell DS1 range);
- `artifacts/apa_ds1def_impl/f1/r2/GPU_SPEED_SCORE.json` (`mean_ms` and `attention_ms` per cell, roles FLASH and
  SESSION);
- `scripts/apa_ds1def_harness/apa_ab1_runner.py`, `apa_ab1_tuning.py` and `apa_ab1_arms.py` (the harness and layer 0);
- `tensor_cuda/tensor_cuda/apa_decode_session.py` (the admitted profile);
- `git show 6f7c9b599:legacy/` and `git log --follow` of the two Gemma-4 notes.

## Questions (each with file:line and evidence)

1. **Each finding:** for F-01 to F-07, is it fixed? Answer FIXED, PARTLY FIXED or NOT FIXED, with the fixed line and
   the record that supports it.
2. **F-04 in particular:** with the empty `legacy/__init__.py`, does an unscoped `pytest --collect-only` of `legacy/`
   collect the same 64 test IDs as the seven test files did at the root of `5a1d4859a` (now under `legacy/`), both with
   `PYTHONPATH` set to the tree root and with it unset? Check it: build two trees from `git archive` into your scratch
   directory (`5a1d4859a`: `tensor_gpu_v2`, `pyproject.toml` and the seven root `test_*.py`; `6f7c9b599`:
   `tensor_gpu_v2`, `pyproject.toml` and `legacy`), and in each run
   `CUDA_VISIBLE_DEVICES=99 python3 -P -m pytest -p no:cacheprovider --collect-only -q <targets>` from the tree root.
   Does the empty package change anything else (a module name that collides, a conftest, an import of
   `tensor_gpu_v2` resolving elsewhere)?
3. **New defects in the fix diff:** a number that contradicts its record, a broken relative link or anchor, an
   overstated claim, or a credential, token, key or local path in an added line.

## Severity

- **BLOCKING:** a fix that makes a claim false, or a change in test collection beyond the `legacy/` rename.
- **MAJOR:** a finding not fixed.
- **MINOR:** a finding partly fixed, or a new small inaccuracy.
- **NIT:** wording.

A finding without evidence (a file:line and the record it contradicts) is a question.

## How you may check

- Read-only everywhere except your writable target. `git` read commands are fine (`show`, `log`, `diff`, `archive`,
  `ls-tree`, `cat-file`).
- The only test command is the `--collect-only` check in question 2. Do not run any test.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** set `CUDA_VISIBLE_DEVICES=99` for every Python command; never unset it, and never run `forge-gpu-run` or
  `compute-sanitizer`.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere.
- Never kill a process you did not start.
- Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in every search.
- A check you could not run is reported as not run, with the reason.
- Write as if public: no personal names; home paths as `os.path.expanduser('~/…')` or `$HOME/…`; other projects' code
  cited as file:line, never copied into receipts.

## Mechanism & scope

- **Measures:** whether the seven REV1 findings are fixed in `c1989a54f..6f7c9b599` without new defects.
- **Mechanism doc:** none (a documentation fix commit, with no design to follow)
- **Exercises:** the fix diff, the cited records, and one `--collect-only` comparison of the moved tests.
- **Does not cover:**
  - the rest of the docs streamline (REV1 reviewed it);
  - the engine, its tests and its builds (unchanged);
  - running the legacy tests themselves;
  - promotion.
- **Operand census:** the seven moved `test_*.py` files and `legacy/__init__.py`; the collect-only check in question 2
  covers their collection.
- **Baseline isolation:** the prior tree is `c1989a54f` (REV1's receipts on `3118206b1`); the fix is `6f7c9b599`. The
  root layout baseline for question 2 is production main `5a1d4859a`.
- **Required evidence:** `artifacts/docs_streamline_rev2/REPORT.md` and `artifacts/docs_streamline_rev2/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, evidence}` (empty if none).
  - `REPORT.md` gives a FIXED / PARTLY FIXED / NOT FIXED line per F-01 to F-07, any new findings, the commands you ran
    with exit codes and collected counts, and the files you read.
- **Forbidden configuration:** GPU use, running tests, writes outside the writable target, git writes, deletes.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** the one pytest command is `--collect-only` with `CUDA_VISIBLE_DEVICES=99`. CUDA_VISIBLE_DEVICES overrides:
  census `grep -rn "CUDA_VISIBLE_DEVICES" legacy tensor_gpu_v2` in the `6f7c9b599` tree before the first command; a
  collect-only run executes module top levels only.
- **L59:** the registration is this file's commit; the start record is the shim's SHIM-RUN line.
- **L64:** reads are this worktree's tree and git history; the two archive trees in the scratch directory.
- **L74:** n/a (no crash, injection or lifecycle code; Codex reviews a Claude-written docs fix).
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (git reads and one collect-only run per tree).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/docs_streamline_rev2/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/docs_streamline_rev2/REPORT.md` and `findings.json`. Then end with a final message that gives,
verbatim: the per-finding FIXED / PARTLY FIXED / NOT FIXED lines, any new findings with file:line, the commands you ran
with exit codes, and the files you read.
