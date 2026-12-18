# ENG8A-REV5: diff-only confirm review of the ENG8A-F4 fixes (Codex seat; read-only; no GPU)

**Dispatched 2026-12-15** from branch `eng8a` at `88004db91`. You are a blind reviewer. A different model (Claude)
wrote ENG8-A, a round of TensorCUDA engine fixes. It has been through four fix rounds after blind reviews. The fourth
confirm review (ENG8A-REV4) found that F3's `nan_to_num` backward read its input's storage at backward time, plus three
smaller items. The fourth fix round (ENG8A-F4, also Claude) changed the code. Your job: confirm whether REV4's items are
fixed, and whether the F4 diff adds a defect. Review the F4 diff only.

YOUR WRITABLE TARGET is `artifacts/eng8a_rev5/` in this worktree, plus the scratch directory `/tmp/eng8arev5_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`. Read it in
place.

**The F4 diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x diff 80f705b20 88004db91 -- tensor_cuda/src/ops.cpp tensor_cuda/tensor_cuda/functional.py tensor_cuda/tests/test_eng8a_gpu.py
```

It covers:
- product: `ops.cpp` (`nan_to_num`: a forward-time mask, a rank-free select) and `functional.py` (`_type_name`)
  (+17/−7);
- new GPU test rows in `test_eng8a_gpu.py` (+56).

**Read these:**
- REV4's items: `artifacts/eng8a_rev4/findings.json` (REV4-F01 to REV4-F05).
- The fix order with the lead's rulings: `orders/ENG8A_F4_REV4_FIXES.md` (R-L1 to R-L5).
- **The lead's rulings:**
  - REV4-F04 is ruled, not fixed (R-L3): only `Exception` subclasses are converted. Do not re-report it.
  - R-L2 is applied at both of `causal_pv`'s named refusals, the type gate and the conversion. Messages change only
    for types whose metaclass overrides `__name__`: accepted.
  - The engine-wide saved-input version check (every op whose backward reads a saved input) is registered separately
    as ENG-SAVED-VERSION. Report it only where the F4 diff adds a new instance.
  - Earlier rulings stand: R-K3 (int-subclass messages), and the `bp::begin` `bad_alloc` residual.
- The round's receipts:
  - `artifacts/eng8a_f4/GL1_CPU_ROWS.json`, `artifacts/eng8a_f4/RL1_FORWARD_WORK.json` and
    `artifacts/eng8a_f4/OPERAND_CENSUS.txt`;
  - `artifacts/eng8a_f4/CLEANUP_CENSUS.json`;
  - `artifacts/eng8a_f4/GL2_CPU_COMPARE.json` and `INTENDED_CHANGES.json`;
  - `artifacts/eng8a_f4/MUTANTS.json` and `MUTANT_RESULTS.json` (results only);
  - `artifacts/eng8a_f4/GPU_LINES.json`. The lead is running these lines; results may appear under
    `artifacts/eng8a_f4/gpu/` while you review.

**Do not read** (the author's reasoning): every `artifacts/eng8a*/REPORT.md` except the review reports, any `LEDGER*`
file, any `CHANGELOG.md` entry, and `logs/`.

**Do not open** (test-support files that count or fail runtime calls; see L74):
- `tensor_cuda/tests/test_eng8a_stand_in.py`;
- `tensor_cuda/tests/support/`;
- every `scripts/eng8af1_*.py` to `scripts/eng8af4_*.py`;
- `artifacts/eng8a_f4/GL0_REPRODUCE_H.json`, `artifacts/eng8a_f4/GL0_AFTER_I.json`, `artifacts/eng8a_f4/cpu_rows/` and
  `artifacts/eng8a_f4/mutants/`;
- `artifacts/eng8a_rev1/REPORT.md`.

What the stand-in rows check is in `GL1_CPU_ROWS.json`.

## Questions (each with file:line and evidence)

1. **REV4-F01 (R-L1):**
   - Does the backward read only the mask taken at forward time, and no storage the caller can write?
   - Is the mask taken exactly when a gradient can be needed (grad mode on, input requires grad)?
   - Can a backward run without the mask, for example when grad mode changes between forward and backward, or when
     the input's `requires_grad` is set after the forward?
   - Is the result the incoming gradient where the input was finite at forward time, and 0 elsewhere?
2. **REV4-F02 (R-L1):**
   - Is the select rank-free for every rank and shape the forward accepts, including empty tensors and
     non-contiguous incoming gradients?
   - Does `reshape` on `g` or the mask ever copy, fail, or reorder elements?
3. **REV4-F03 (R-L2):** do both named refusals avoid running caller code when they read the type name? Is any
   message changed for an ordinary type?
4. **REV4-F05 (R-L4):** are the census locators now right for this build?
5. **Regressions:**
   - Does the F4 diff change any result on an input Build H handled correctly, other than R-L1's corrections?
   - Does it add forward work when no gradient is needed?
   - Does it change any message for an ordinary type?
6. **New defects in the F4 diff:** a wrong result, an abort, an out-of-range index, a new saved-input read, or a slot
   left set.

## Severity

- **BLOCKING:** a wrong result, an abort or an out-of-range access on an input a caller can pass. Name the producing
  path.
- **MAJOR:** an item not fixed as ruled, a reachable contract violation, or a changed message outside the accepted
  ones.
- **MINOR:** a real defect with limited reach.
- **NIT:** style, or lean-code issues.

A finding without a producing path or failure scenario is a question. A finding outside the F4 diff is in scope only if
the diff makes it reachable or newly wrong. Report anything else under "outside scope", without severity.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: host arithmetic, and Python-level checks of `functional.py`'s host logic. Build I's
  package is `tensor_cuda/build-eng8a/I/pkg/` (module sha256
  `675d96e75a623695c54d1416c2beef216e41e806b96d00a46d7b25b8cd9776cf`). Import it only with `CUDA_VISIBLE_DEVICES=99`.
  If it does not import cleanly, review by reading and say so.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere; report anything that should go.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in
  every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG8A-F4 fixes ENG8A-REV4's items as R-L1 to R-L5 rule, without adding a defect.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/orders/ENG8A_F4_REV4_FIXES.md`
- **Exercises:**
  - the F4 diff;
  - the censuses and the CPU-row receipts;
  - optional CPU probes against Build I.
- **Does not cover:**
  - the staged GPU lines (lead-run later);
  - code outside the F4 diff, except where the diff makes it reachable;
  - ENG-SAVED-VERSION beyond new instances;
  - the ruled and registered items above;
  - ENG8-H and NARROW;
  - speed;
  - promotion.
- **Operand census:** the callers of `nan_to_num` and `tc.causal_pv` in the package (grep
  `tensor_cuda/tensor_cuda` and `tensor_cuda/src`). List them.
- **Baseline isolation:** the prior product is `80f705b20` (ENG8A-F3); the fix is `88004db91`.
- **Required evidence:** `artifacts/eng8a_rev5/REPORT.md` and `artifacts/eng8a_rev5/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives, for each of REV4-F01, F02, F03 and F05, FIXED, NOT FIXED or PARTLY FIXED with evidence. Then the new findings by severity, the probe commands with outputs, and the files you read.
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
  `scripts/eng8af1_*.py` to `scripts/eng8af4_*.py`, `artifacts/eng8a_f4/GL0_REPRODUCE_H.json`,
  `artifacts/eng8a_f4/GL0_AFTER_I.json`, `artifacts/eng8a_f4/cpu_rows/`, `artifacts/eng8a_f4/mutants/`,
  `artifacts/eng8a_rev1/REPORT.md`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds 0 hits
    in the F4 diff's changed lines, `GL1_CPU_ROWS.json` and `RL1_FORWARD_WORK.json`.
  - It finds 15 in `CLEANUP_CENSUS.json` and 1 in `OPERAND_CENSUS.txt`, which name runtime calls.
  - The read set has no call-counting stand-in and no injected fault.
  - Routing: Codex, because the agy Gemini pool is nearly spent this week.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to a Gemini seat once that pool has room.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8a_rev5/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng8a_rev5/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- each item's status (FIXED, NOT FIXED or PARTLY FIXED), with file:line;
- the new findings table by severity, with file:line;
- the answers to questions 1 to 6;
- the probe commands with exit codes;
- the files you read.
