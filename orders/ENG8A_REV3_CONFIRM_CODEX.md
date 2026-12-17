# ENG8A-REV3: diff-only confirm review of the ENG8A-F2 fixes (Codex seat; read-only; no GPU)

**Dispatched 2026-12-15** from branch `eng8a` at `261efb7b0`. You are a blind reviewer. A different model (Claude)
wrote ENG8-A, a round of TensorCUDA engine fixes. Then:
- a first review found nine items;
- a fix round followed;
- a confirm review (ENG8A-REV2) found three partly fixed and five new items;
- a second fix round (ENG8A-F2, also Claude) changed the code again.

Your job: confirm whether REV2's items are fixed, and whether the F2 diff adds a defect. Review the F2 diff only.

YOUR WRITABLE TARGET is `artifacts/eng8a_rev3/` in this worktree, plus the scratch directory `/tmp/eng8arev3_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`. Read it in
place.

**The F2 diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x diff 46c650320 261efb7b0 -- tensor_cuda/tensor_cuda/functional.py tensor_cuda/include/tc/bp_op_timing.h tensor_cuda/tests/test_eng8a_gpu.py
```

It covers:
- product: `functional.py` (+20/−8) and `include/tc/bp_op_timing.h` (+30/−3);
- one new GPU test row in `test_eng8a_gpu.py` (+26).

**Read these:**
- REV2's items: `artifacts/eng8a_rev2/findings.json` (REV2-F01 to REV2-F05) and its table of F01 to F09.
- The fix order with the lead's rulings: `orders/ENG8A_F2_REV2_FIXES.md` (R-G1 to R-G6).
- **The lead's rulings after the round:**
  - `wall_begin` and `wall_end` take R-A2's consume order through the shared `check()`: accepted.
  - A failed `end()` on a normal exit still leaves its index on the timer stack, as before, and `bp_configure` then
    reports unclosed scopes. This is accepted as an acknowledged limitation of the opt-in profiler; do not re-report
    it.
  - The private `_causal_hi` is unchanged, because its only caller passes converted ints: accepted.
- The round's receipts:
  - `artifacts/eng8a_f2/CLEANUP_CENSUS.json`;
  - `artifacts/eng8a_f2/GG_CPU_ROWS.json`, the CPU rows with Build F and Build G results;
  - `artifacts/eng8a_f2/GG3_CPU_COMPARE.json` and `INTENDED_CHANGES.json`;
  - `artifacts/eng8a_f2/MUTANTS.json` and `MUTANT_RESULTS.json` (results only);
  - `artifacts/eng8a_f2/GPU_LINES.json`, the staged GPU lines, not yet run.

**Do not read** (the author's reasoning): `artifacts/eng8a_f2/REPORT.md`, `artifacts/eng8a_f1/REPORT.md`,
`artifacts/eng8a/REPORT.md`, any `LEDGER*` file, any `CHANGELOG.md` entry, and `logs/`.

**Do not open** (test-support files that count or fail runtime calls; see L74):
- `tensor_cuda/tests/test_eng8a_stand_in.py`;
- `tensor_cuda/tests/support/`;
- `scripts/eng8af2_gg0.py`, `scripts/eng8af2_cpu_rows.py`, `scripts/eng8af2_mutants.py` and every `scripts/eng8af1_*.py`;
- `artifacts/eng8a_f2/GG0_REPRODUCE_F.json`, `artifacts/eng8a_f2/GG0_AFTER_G.json`, `artifacts/eng8a_f2/cpu_rows/`
  and `artifacts/eng8a_f2/mutants/`;
- `artifacts/eng8a_rev1/REPORT.md`.

What the stand-in rows check is in `GG_CPU_ROWS.json`: per row, the input, the outcome, the message, the call count
and the slot value, for F and G.

## Questions (each with file:line and evidence)

1. **REV2-F01, F03 and F04 (R-G1):**
   - Is every one of `causal_pv`'s three integer arguments converted with `operator.index` before any comparison or
     arithmetic?
   - Is any path still doing arithmetic on the caller's object?
   - Is `np.timedelta64` refused for each argument?
   - Can any accepted input still give a wrong `hi` or `lo`?
   - Does any `causal_pv` message still format an integer over 40 digits, or fail to name `causal_pv` and the
     argument?
   - Check by host arithmetic and by importing Build G with the GPU hidden.
2. **REV2-F02 (R-G2):**
   - Does the new row call `_masked_pv` with leaf weights, at least two visibility patterns, and a bitwise compare of
     `weights.grad` and `value.grad` against a reference independent of `_pv_hiding`?
   - Can it pass while the autograd selection is wrong?
3. **REV2-F05 (R-G3):** is `CLEANUP_CENSUS.json` complete for `tensor_cuda/src/` and `tensor_cuda/include/`? Name any
   cleanup, catch or unwind path that calls the CUDA runtime and is missing or misclassified.
4. **The `bp::Scope` change (R-G4):**
   - Does the destructor never throw while an exception is active?
   - Does it consume each failed call's status?
   - On a normal exit, does each raise report, then consume, then throw, with its message unchanged?
   - Can `drop()` destroy an event twice, read past the stack, or corrupt another row?
5. **Regressions:**
   - Does the F2 diff change any result on an input Build F handled correctly?
   - Does it change any message other than R-G1's large-value descriptions and the `np.timedelta64` and non-integer
     refusals?
6. **New defects in the F2 diff:** a wrong result, an abort, an out-of-range index, or a slot left set.

## Severity

- **BLOCKING:** a wrong result, an abort or an out-of-range access on an input a caller can pass. Name the producing
  path.
- **MAJOR:** an item not fixed as ruled, a reachable contract violation, or a changed message outside the accepted
  ones.
- **MINOR:** a real defect with limited reach.
- **NIT:** style, or lean-code issues.

A finding without a producing path or failure scenario is a question. A finding outside the F2 diff is in scope only if
the diff makes it reachable or newly wrong. Report anything else under "outside scope", without severity.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: host arithmetic, and Python-level checks of `functional.py`'s host logic. Build G's
  package is `tensor_cuda/build-eng8a/G/pkg/` (module sha256
  `00dd20701507fd8999158e7f453e78a25e8864dccd2de82f02f879330dd50fd0`). Import it only with `CUDA_VISIBLE_DEVICES=99`.
  If it does not import cleanly, review by reading and say so.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere; report anything that should go.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in
  every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG8A-F2 fixes ENG8A-REV2's items and the `bp::Scope` residual as R-G1 to R-G6 rule, without
  adding a defect.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/orders/ENG8A_F2_REV2_FIXES.md`
- **Exercises:**
  - the F2 diff;
  - the cleanup census and the CPU-row receipts;
  - optional CPU probes against Build G.
- **Does not cover:**
  - the staged GPU lines (lead-run later);
  - code outside the F2 diff, except where the diff makes it reachable;
  - the accepted limitation above;
  - ENG8-H and NARROW;
  - speed;
  - promotion.
- **Operand census:** the callers of `tc.causal_pv`, `_masked_pv` and `bp::Scope` in the package (grep
  `tensor_cuda/tensor_cuda` and `tensor_cuda/src`). List them.
- **Baseline isolation:** the prior product is `46c650320` (ENG8A-F1); the fix is `261efb7b0`.
- **Required evidence:** `artifacts/eng8a_rev3/REPORT.md` and `artifacts/eng8a_rev3/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives, for each of REV2-F01 to REV2-F05 and for REV1's F01, F05 and F06, FIXED, NOT FIXED or PARTLY
    FIXED with evidence. Then the new findings by severity, the probe commands with outputs, and the files you read.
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
  `scripts/eng8af2_gg0.py`, `scripts/eng8af2_cpu_rows.py`, `scripts/eng8af2_mutants.py`, `scripts/eng8af1_*.py`,
  `artifacts/eng8a_f2/GG0_REPRODUCE_F.json`, `artifacts/eng8a_f2/GG0_AFTER_G.json`, `artifacts/eng8a_f2/cpu_rows/`,
  `artifacts/eng8a_f2/mutants/`, `artifacts/eng8a_rev1/REPORT.md`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds 0 hits
    in the F2 diff's changed lines and in `GG_CPU_ROWS.json`.
  - It finds 14 in `CLEANUP_CENSUS.json`, which names runtime calls in cleanup paths.
  - The read set has no call-counting stand-in and no injected fault.
  - Routing: Codex, because the agy Gemini pool is nearly spent this week.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to a Gemini seat once that pool has room.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8a_rev3/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng8a_rev3/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- each item's status (FIXED, NOT FIXED or PARTLY FIXED), with file:line;
- the new findings table by severity, with file:line;
- the answers to questions 1 to 6;
- the probe commands with exit codes;
- the files you read.
