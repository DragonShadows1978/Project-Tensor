# ENG8A-REV6: diff-only confirm review of the ENG8A-F5 fix (Codex seat; read-only; no GPU)

**Dispatched 2026-12-15** from branch `eng8a` at `76f1a0f62`. You are a blind reviewer. A different model (Claude)
wrote ENG8-A, a round of TensorCUDA engine fixes. It has been through five fix rounds after blind reviews. The fifth
confirm review (ENG8A-REV5) found one race: `nan_to_num` read grad mode separately from `from_op`. The fifth fix round
(ENG8A-F5, also Claude) changed `nan_to_num` so that its mask and its backward come from one decision. Your job:
confirm whether REV5-F01 is fixed, and whether the F5 diff adds a defect. Review the F5 diff only.

YOUR WRITABLE TARGET is `artifacts/eng8a_rev6/` in this worktree, plus the scratch directory `/tmp/eng8arev6_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`. Read it in
place.

**The F5 diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x diff 88004db91 76f1a0f62 -- tensor_cuda/src/ops.cpp
```

It is `nan_to_num` only (+8/−6). The stand-in test rows the round added are not in your read set (see L74).

**Read these:**
- REV5's items: `artifacts/eng8a_rev5/findings.json` (REV5-F01, REV5-F02).
- The fix order with the lead's rulings: `orders/ENG8A_F5_REV5_FIXES.md` (R-M1 to R-M4).
- **The lead's rulings:**
  - REV5-F02 is ruled (R-M3); do not re-report it.
  - The holder's per-call host allocation, with no added device work, is accepted.
  - `functional.py:167` and `:194` read grad mode in Python to route gradients. That is the same global-grad-mode
    race class at the Python level, and the lead registers it as a successor (ENG-GRADMODE-GLOBAL). Do not report it.
  - Earlier rulings stand (R-K3, R-L3, R-M3, the `bp::begin` residual, ENG-SAVED-VERSION).
- The round's receipts:
  - `artifacts/eng8a_f5/GRAD_MODE_CENSUS.json`;
  - `artifacts/eng8a_f5/GM1_CPU_ROWS.json` and `GM1_FORWARD_WORK.json`;
  - `artifacts/eng8a_f5/SOURCE_MAP_COMPARE.json`;
  - `artifacts/eng8a_f5/GM2_CPU_COMPARE.json` and `INTENDED_CHANGES.json`;
  - `artifacts/eng8a_f5/MUTANTS.json` and `MUTANT_RESULTS.json` (results only);
  - `artifacts/eng8a_f5/GPU_LINES.json`, the staged GPU lines, not yet run.

**Do not read** (the author's reasoning): every `artifacts/eng8a*/REPORT.md` except the review reports, any `LEDGER*`
file, any `CHANGELOG.md` entry, and `logs/`.

**Do not open** (test-support files that count or fail runtime calls; see L74):
- `tensor_cuda/tests/test_eng8a_stand_in.py`;
- `tensor_cuda/tests/support/`;
- every `scripts/eng8af1_*.py` to `scripts/eng8af5_*.py`;
- `artifacts/eng8a_f5/GM0_*.json`, `artifacts/eng8a_f5/cpu_rows/`, `artifacts/eng8a_f5/repro/` and
  `artifacts/eng8a_f5/mutants/`;
- `artifacts/eng8a_rev1/REPORT.md`.

## Questions (each with file:line and evidence)

1. **REV5-F01 (R-M1):**
   - Is the mask taken exactly when `from_op` registered the backward, with no other read of grad mode or
     `requires_grad` in `nan_to_num`?
   - Can the backward ever run with the holder empty?
   - Can the holder be filled after the input has changed, or by another thread?
2. **The holder:** does the closure's capture of the shared holder keep anything alive longer than Build I did, or
   create a reference cycle?
3. **The census (R-M2):** is `GRAD_MODE_CENSUS.json` complete for `tensor_cuda/src/`? Is any other native forward's
   own read coupled to what `from_op` registers?
4. **Regressions:**
   - Does the F5 diff change any result, message or device work on an input Build I handled correctly?
   - Does the mask's rank-free select (from F4) still apply unchanged?
5. **New defects in the F5 diff:** a wrong result, an abort, a null read, or a race that the diff adds.

## Severity

- **BLOCKING:** a wrong result, an abort or an out-of-range access on an input a caller can pass. Name the producing
  path.
- **MAJOR:** an item not fixed as ruled, a reachable contract violation, or a changed message outside the accepted
  ones.
- **MINOR:** a real defect with limited reach.
- **NIT:** style, or lean-code issues.

A finding without a producing path or failure scenario is a question. A finding outside the F5 diff is in scope only if
the diff makes it reachable or newly wrong. Report anything else under "outside scope", without severity.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: host arithmetic, and Python-level checks of `functional.py`'s host logic. Build J's
  package is `tensor_cuda/build-eng8a/J/pkg/` (module sha256
  `18782f352df415f1aad652890efe75400a7e52ecdf0bab91ae90402f6670ba57`). Import it only with `CUDA_VISIBLE_DEVICES=99`.
  If it does not import cleanly, review by reading and say so.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere; report anything that should go.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in
  every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG8A-F5 fixes REV5-F01 as R-M1 to R-M4 rule, without adding a defect.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/orders/ENG8A_F5_REV5_FIXES.md`
- **Exercises:**
  - the F5 diff;
  - the census and the CPU-row receipts;
  - optional CPU probes against Build J.
- **Does not cover:**
  - the staged GPU lines (lead-run later);
  - code outside the F5 diff, except where the diff makes it reachable;
  - ENG-SAVED-VERSION and ENG-GRADMODE-GLOBAL beyond new instances;
  - the ruled and registered items above;
  - ENG8-H and NARROW;
  - speed;
  - promotion.
- **Operand census:** the callers of `nan_to_num` in the package (grep
  `tensor_cuda/tensor_cuda` and `tensor_cuda/src`). List them.
- **Baseline isolation:** the prior product is `88004db91` (ENG8A-F4); the fix is `76f1a0f62`.
- **Required evidence:** `artifacts/eng8a_rev6/REPORT.md` and `artifacts/eng8a_rev6/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives REV5-F01's status (FIXED, NOT FIXED or PARTLY FIXED) with evidence. Then the new findings by severity, the probe commands with outputs, and the files you read.
- **Forbidden configuration:** GPU use, writes outside the writable target, git writes, deletes, and reading the
  excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
- **L58:** probes run with `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census
    `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests` in this worktree before the first
    probe.
  - Guard: no probe imports a file with a hit.
  - compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the codex shim's SHIM-RUN line.
- **L64:** reads are this worktree. No test is run, so no suite read audit is needed.
- **L74:** filter risk not opened: `tensor_cuda/tests/test_eng8a_stand_in.py`, `tensor_cuda/tests/support/`,
  `scripts/eng8af1_*.py` to `scripts/eng8af5_*.py`, `artifacts/eng8a_f5/GM0_*.json`, `artifacts/eng8a_f5/cpu_rows/`,
  `artifacts/eng8a_f5/repro/`, `artifacts/eng8a_f5/mutants/`, `artifacts/eng8a_rev1/REPORT.md`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds 0 hits
    in the F5 diff's changed lines and in the four receipts named above.
  - The read set has no call-counting stand-in and no injected fault.
  - Routing: Codex, because the agy Gemini pool is nearly spent this week.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to a Gemini seat once that pool has room.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8a_rev6/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng8a_rev6/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- each item's status (FIXED, NOT FIXED or PARTLY FIXED), with file:line;
- the new findings table by severity, with file:line;
- the answers to questions 1 to 5;
- the probe commands with exit codes;
- the files you read.
