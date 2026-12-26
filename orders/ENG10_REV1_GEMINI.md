# ENG10-REV1: cross-model review of the ENG10 engine round (Gemini seat via agy; read-only; no GPU)

**Dispatched 2026-12-25** from branch `eng10` at `351f1e4d6`. You are a blind reviewer. A different model (Codex
gpt-6.3-astra) wrote ENG10, a round of TensorCUDA fixes:
- EB3 and EB4 decode map a non-finite stored key norm to a quiet NaN at each load (the packed route's existing rule);
- `packed_append`, `packed_append_pitched` and `_session_append` now bump the Storage revision of the codes and scales
  buffers they write, and three docstring and comment sites are corrected;
- four tests that failed on a clean checkout (a git archive with no `.git` and no untracked files) are changed so they
  pass there without losing an assertion.

The round's GPU lines (bitwise and non-finite rows, revision rows, the GPU suite, native mutants) are being run by the
lead separately; their results are not part of this review.

YOUR WRITABLE TARGET is `artifacts/eng10_rev1/` in this worktree, plus the scratch directory `/tmp/eng10rev1_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## Preflight

- creates: /tmp/eng10rev1_scratch/

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10`. Read it in place.

**The diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10 diff 0e3fecfe0 351f1e4d6 -- tensor_cuda tests scripts
```

Product files: `tensor_cuda/src/apa_spo/eb3.cuh`, `eb4.cuh`, `packed_launcher.cuh`, `tensor_cuda/src/bindings.cpp`,
`tensor_cuda/tensor_cuda/__init__.py`. Tests: `tensor_cuda/tests/test_eng1.py`, `tests/test_bp_kernel_3.py`,
`tests/test_bp_kernel_4.py`, `tensor_cuda/tests/test_eng10_verdict_import.py`. Gate tooling: `scripts/eng10_*.py`.

**Read these:**
- The order with the lead's rulings: `orders/ENG10_ENGINE_ROUND.md` (R-E1 to R-E4, R-A1, R-A2, R-C1 to R-C3, gates
  G2 and G3).
- The survey behind Part A: `docs/ENG9_S0_BACKLOG_SURVEY.md`, the section "Observation O1" and section 12 (APA-P1
  clause 3); the clause itself at `docs/APA.md:110-136`.
- The receipts `artifacts/eng10/A_CENSUS.json`, `B_CENSUS.json`, `D_PIN_TRACE.json`, `D_GIT_EQUALITY.json`,
  `EXPECTED_CHANGES.json`, `G6.json` and `GPU_LINES.json` (data, not the author's argument).

**Do not read** (the author's reasoning): `artifacts/eng10/REPORT.md`, `artifacts/eng10/LEDGER.md`, any `CHANGELOG.md`
entry for ENG10, `logs/`, and the commit messages on `eng10` (use `git diff`, never `git log -p`, `git show <commit>`
or a commit's message).

## Questions (each with file:line and evidence)

1. **Part A, the stored-norm guard:**
   - Is every load of a stored norm in `eb3.cuh` and `eb4.cuh` guarded, across every template variant (the `XPF`, `TL`,
     `BCH` and `MINB` parameters, prefetch paths, tail blocks)? Name any unguarded load.
   - Does a NaN norm reach the output of every row that reads that key on every EB route? Follow the score through the
     running or prefix max, the top-key selection and its threshold compare, the full-precision refinement, the
     quantized-tail path, softmax and the merge across chunks or splits. A step that drops the NaN (an `fmaxf`, a
     comparison that is false for NaN and then excludes the key, a clamp) on a route where nothing else carries it is
     BLOCKING.
   - Can the NaN leak into rows that do not read the key: other heads or KV groups that share a block, a block-wide
     reduction, shared memory reused across rows?
   - With every norm finite, is each EB route's result bit for bit what it was at `0e3fecfe0`?
2. **Part B, the revision bumps:**
   - Does each of the three entries bump the revision of every buffer it writes exactly once per successful call, on
     every branch (TQ4 and INT4, compact and pitched, `prefill`, `v`, `v_rows`, empty `N`)? Is there a path that writes
     codes or scales and returns before the bump, or bumps a buffer it did not write?
   - Is every validation that can refuse the call made before the first bump?
   - Is there any other writer of codes or scales in the package that still does not bump?
   - Can the new bumps break a caller: `ApaDecodeSession` (`tensor_cuda/tensor_cuda/apa_decode_session.py`), the
     checkpoint revision check (`bindings.cpp:166-210`), or a consumer that saves these buffers? Grep the consumer roots
     (read-only): `/mnt/ForgeRealm/Project-Voice/engine`, `/mnt/ForgeRealm/GRAPA-Native-LLM`,
     `/mnt/ForgeRealm/GraftRepository/core`.
   - Are the three corrected docstring and comment sites accurate after the change, and is nothing else in them
     altered?
3. **Part D, the clean-checkout tests:**
   - Does each changed test keep every assertion it had at `0e3fecfe0`, moved or re-pointed but not weakened?
   - R-C1: do the references the bp_kernel_4 tests now build under `tmp_path` exercise the same code paths the real
     reference file would for what those two tests assert?
   - R-C2: for each re-pointed pin, does `D_PIN_TRACE.json` show that every change to the pinned region came from a
     commit inside a production merge? What does each pin guard now, and can it still fail?
   - R-C3: does the snapshot cover the same roots and exclusions as the git probe it replaces? Name a write the git
     probe would catch that the snapshot misses (ignored files, new empty folders, mode changes, symlinks).
4. **The staged GPU lines:** reading `scripts/eng10_gpu_step.py`, `eng10_gpu_rows.py`, `eng10_gpu_line.py` and
   `eng10_gpu_verdict.py`, will the lines measure what G2 and G3 say? In particular: the per-site B witness (a reading
   row that stays finite on B), the per-element comparison on same-width unsigned views after dtype and shape checks,
   the mutant markers, the module sha256 refusal before any lease, and a verdict that cannot pass on a missing or
   partial receipt.
5. **New defects anywhere in the diff:** a wrong result, an abort, a race, an out-of-range index, a hidden failure, or
   changed behaviour outside the rulings.

## Severity

- **BLOCKING:** a wrong result, an abort, a race, an out-of-range access or a hidden failure on a path a caller can
  reach. Name the producing path.
- **MAJOR:** a ruling not implemented as ruled, or a reachable contract violation.
- **MINOR:** a real defect with limited reach.
- **NIT:** style or lean-code issues.

A finding without a producing path or failure scenario is a question.

## How you may check

- Read-only everywhere except your writable target.
- Review by reading; the round's builds are outside your sandbox. You may run single CPU tests of Part D by node ID with
  `CUDA_VISIBLE_DEVICES=99`, `-p no:cacheprovider` and `--basetemp` under your scratch directory; do not run whole files
  or the suite.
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

- **Measures:** whether ENG10 implements its rulings as ruled without adding defects, above all whether a non-finite
  stored norm reaches every reading row's output on every EB route and nowhere else.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/orders/ENG10_ENGINE_ROUND.md`
- **Exercises:** the diff; the round's receipts as data; optional single CPU tests of Part D.
- **Does not cover:**
  - the GPU line results (lead-run);
  - W1B-DEFAULT-SKIP (out of the round);
  - speed;
  - promotion.
- **Operand census:** the callers of the EB entries and of the three append entries, in the package and the consumer
  roots named in question 2 (grep only). List them.
- **Baseline isolation:** the prior product is `0e3fecfe0` (production main). The fix is `351f1e4d6`.
- **Required evidence:** `artifacts/eng10_rev1/REPORT.md` and `artifacts/eng10_rev1/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives the findings by severity, an answer per question, the commands with outputs, and the files you
    read.
- **Forbidden configuration:** GPU use, writes outside the writable target, git writes, deletes, and reading the
  excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** single tests run with `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census
    `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests tests` before the first test.
  - Guard: no test with a hit is run.
  - compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the agy shim's SHIM-RUN line.
- **L64:** reads are this worktree, plus the consumer roots (grep only). Single tests read the package and the tracked
  files they name.
- **L74:** filter risk off Codex (agy, Gemini 4 Carbon high); the author was Codex, so the reviewer is another model.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (reading and single tests only).
- **L127:** n/a (agy seat; the seat writes its own report at `artifacts/eng10_rev1/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng10_rev1/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- the findings table by severity, with file:line;
- an answer to each of questions 1 to 5;
- the commands with exit codes;
- the files you read.
