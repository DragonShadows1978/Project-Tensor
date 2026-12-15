# ENG8A-REV4: diff-only confirm review of the ENG8A-F3 fixes (Codex seat; read-only; no GPU)

**Dispatched 2026-12-15** from branch `eng8a` at `80f705b20`. You are a blind reviewer. A different model (Claude)
wrote ENG8-A, a round of TensorCUDA engine fixes. It has been through three fix rounds after blind reviews; the
third confirm review (ENG8A-REV3) found no BLOCKING item. The third fix round (ENG8A-F3, also Claude) then changed the
code. Your job: confirm whether REV3's items are fixed, and whether the F3 diff adds a defect. Review the F3 diff only.

YOUR WRITABLE TARGET is `artifacts/eng8a_rev4/` in this worktree, plus the scratch directory `/tmp/eng8arev4_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`. Read it in
place.

**The F3 diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x diff 261efb7b0 80f705b20 -- tensor_cuda/src/ops.cpp tensor_cuda/tensor_cuda/functional.py tensor_cuda/include/tc/bp_op_timing.h tensor_cuda/tests/test_eng8a_gpu.py
```

It covers:
- product: `ops.cpp` (`nan_to_num`'s backward), `functional.py` (`causal_pv`'s index conversion) and
  `include/tc/bp_op_timing.h` (+33/−20 in all);
- new GPU test rows in `test_eng8a_gpu.py` (+27).

**Read these:**
- REV3's items: `artifacts/eng8a_rev3/findings.json` (REV3-F01 to REV3-F06).
- The fix order with the lead's rulings: `orders/ENG8A_F3_REV3_FIXES.md` (R-K1 to R-K6).
- **The lead's rulings:**
  - REV3-F03 is ruled, not fixed (R-K3): for an `int` subclass, `causal_pv`'s messages render the converted integer.
    Do not re-report it.
  - R-K5 is implemented as never-reused per-session row ids, plus erasing popped rows. Rows marked as dropped would
    change `bp_rows`, so the order's "or an equivalent" clause allows this. Review it as the mechanism.
  - R-K1 is a select (`where(isfinite(x), g, 0)`), not PyTorch's product, so a non-finite incoming gradient at a
    non-finite input gives 0: accepted.
  - A `bad_alloc` in `bp::begin`'s `push_back` leaving an off-stack row is the same leak class as before. It is
    registered by the lead; do not re-report it.
- The round's receipts:
  - `artifacts/eng8a_f3/CLEANUP_CENSUS.json` and `artifacts/eng8a_f3/OPERAND_CENSUS.txt`;
  - `artifacts/eng8a_f3/GK1_CPU_ROWS.json`, the CPU rows with Build G and Build H results;
  - `artifacts/eng8a_f3/GK2_CPU_COMPARE.json` and `INTENDED_CHANGES.json`;
  - `artifacts/eng8a_f3/MUTANTS.json` and `MUTANT_RESULTS.json` (results only);
  - `artifacts/eng8a_f3/GPU_LINES.json`, the staged GPU lines, not yet run.

**Do not read** (the author's reasoning): every `artifacts/eng8a*/REPORT.md` except the review reports named above,
any `LEDGER*` file, any `CHANGELOG.md` entry, and `logs/`.

**Do not open** (test-support files that count or fail runtime calls; see L74):
- `tensor_cuda/tests/test_eng8a_stand_in.py`;
- `tensor_cuda/tests/support/`;
- every `scripts/eng8af1_*.py`, `scripts/eng8af2_*.py` and `scripts/eng8af3_*.py`;
- `artifacts/eng8a_f3/GK0_REPRODUCE_G.json`, `artifacts/eng8a_f3/GK0_AFTER_H.json`, `artifacts/eng8a_f3/cpu_rows/`
  and `artifacts/eng8a_f3/mutants/`;
- `artifacts/eng8a_rev1/REPORT.md`.

What the stand-in rows check is in `GK1_CPU_ROWS.json`: per row, the input, the outcome, the message, the call and
event counts, and the slot value, for G and H.

## Questions (each with file:line and evidence)

1. **REV3-F01 (R-K1):**
   - Does `nan_to_num`'s backward pass the incoming gradient exactly where the input was finite, and 0 at NaN and ±inf,
     for each dtype the op accepts?
   - Is the forward unchanged?
   - With this rule, does the R-G2 row's reference now match `_pv_hiding`'s `value` gradient? Check by host arithmetic.
   - Does any other `nan_to_num` caller (`OPERAND_CENSUS.txt`) now give a different result on an input Build G handled
     correctly?
2. **REV3-F02 (R-K2):** does every `operator.index` failure on an argument that passed the type gate give the named
   `TypeError`, before any CUDA call? Can any accepted argument still reach arithmetic unconverted?
3. **REV3-F04 and REV3-F06 (R-K4):** is the census row for the attached-VJP deleter correct, and is `fixed_this_round`
   now accurate?
4. **REV3-F05 (R-K5):**
   - Does `drop()` destroy every popped row's live handles exactly once, consuming failures?
   - Does `end()` null each handle after its successful destroy, so no handle is destroyed twice?
   - Can any surviving token name a different row?
   - Does `bp_rows`' output for a session without drops equal Build G's?
5. **Regressions:**
   - Does the F3 diff change any result on an input Build G handled correctly, other than R-K1's gradient at
     non-finite inputs?
   - Does it change any message other than R-K2's named refusal?
6. **New defects in the F3 diff:** a wrong result, an abort, an out-of-range index, a double destroy, or a slot left
   set.

## Severity

- **BLOCKING:** a wrong result, an abort or an out-of-range access on an input a caller can pass. Name the producing
  path.
- **MAJOR:** an item not fixed as ruled, a reachable contract violation, or a changed message outside the accepted
  ones.
- **MINOR:** a real defect with limited reach.
- **NIT:** style, or lean-code issues.

A finding without a producing path or failure scenario is a question. A finding outside the F3 diff is in scope only if
the diff makes it reachable or newly wrong. Report anything else under "outside scope", without severity.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: host arithmetic, and Python-level checks of `functional.py`'s host logic. Build H's
  package is `tensor_cuda/build-eng8a/H/pkg/` (module sha256
  `25b7a4255e1bc24c3a1b356288919d46e4010bb677f597efabe4a824e8cd095f`). Import it only with `CUDA_VISIBLE_DEVICES=99`.
  If it does not import cleanly, review by reading and say so.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere; report anything that should go.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in
  every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG8A-F3 fixes ENG8A-REV3's items as R-K1 to R-K6 rule, without adding a defect.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/orders/ENG8A_F3_REV3_FIXES.md`
- **Exercises:**
  - the F3 diff;
  - the censuses and the CPU-row receipts;
  - optional CPU probes against Build H.
- **Does not cover:**
  - the staged GPU lines (lead-run later);
  - code outside the F3 diff, except where the diff makes it reachable;
  - the ruled and registered items above;
  - ENG8-H and NARROW;
  - speed;
  - promotion.
- **Operand census:** the callers of `nan_to_num`, `tc.causal_pv` and `bp::Scope` in the package (grep
  `tensor_cuda/tensor_cuda` and `tensor_cuda/src`). List them.
- **Baseline isolation:** the prior product is `261efb7b0` (ENG8A-F2); the fix is `80f705b20`.
- **Required evidence:** `artifacts/eng8a_rev4/REPORT.md` and `artifacts/eng8a_rev4/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives, for each of REV3-F01, F02, F04, F05 and F06, FIXED, NOT FIXED or PARTLY FIXED with evidence. Then the new findings by severity, the probe commands with outputs, and the files you read.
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
  `scripts/eng8af1_*.py`, `scripts/eng8af2_*.py`, `scripts/eng8af3_*.py`, `artifacts/eng8a_f3/GK0_REPRODUCE_G.json`,
  `artifacts/eng8a_f3/GK0_AFTER_H.json`, `artifacts/eng8a_f3/cpu_rows/`, `artifacts/eng8a_f3/mutants/`,
  `artifacts/eng8a_rev1/REPORT.md`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds 0 hits
    in the F3 diff's changed lines and in `GK1_CPU_ROWS.json`.
  - It finds 15 in `CLEANUP_CENSUS.json` and 1 in `OPERAND_CENSUS.txt`, which name runtime calls.
  - The read set has no call-counting stand-in and no injected fault.
  - Routing: Codex, because the agy Gemini pool is nearly spent this week.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to a Gemini seat once that pool has room.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8a_rev4/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng8a_rev4/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- each item's status (FIXED, NOT FIXED or PARTLY FIXED), with file:line;
- the new findings table by severity, with file:line;
- the answers to questions 1 to 6;
- the probe commands with exit codes;
- the files you read.
