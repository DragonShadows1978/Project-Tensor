# ENG8A-REV2: diff-only confirm review of the ENG8A-F1 fixes (Codex seat; read-only; no GPU)

**Dispatched 2026-12-15** from branch `eng8a` at `46c650320`. You are a blind reviewer. A different model (Claude) wrote
ENG8-A, a round of TensorCUDA engine fixes. A first blind review (ENG8A-REV1, another model) found nine items. A fix
round (ENG8A-F1, also Claude) then changed the code. Your job: confirm whether each of the nine is fixed, and whether
the fix diff adds a defect. Review the fix diff only.

YOUR WRITABLE TARGET is `artifacts/eng8a_rev2/` in this worktree, plus the scratch directory `/tmp/eng8arev2_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`. Read it in
place.

**The fix diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x diff 9ab44bb16 46c650320 -- tensor_cuda/src tensor_cuda/tensor_cuda/functional.py scripts/eng6_probe.py tensor_cuda/tests/test_eng8a_gpu.py
```

It covers:
- product: `matmul.cu`, `bwd_selftest.cpp`, `kernels.cu`, `ops.cpp` (+26/−10) and `functional.py` (+22/−10);
- the probe `scripts/eng6_probe.py` (+4);
- new GPU test rows in `tensor_cuda/tests/test_eng8a_gpu.py` (+160).

**Read these:**
- The nine findings: `artifacts/eng8a_rev1/findings.json`, F01 to F09.
- The fix order with the lead's rulings: `orders/ENG8A_F1_REV1_FIXES.md` (R-F1 to R-F9).
- The fix round's receipts:
  - `artifacts/eng8a_f1/CLEANUP_CENSUS.json`, the read-the-code census of cleanup paths;
  - `artifacts/eng8a_f1/GF_CPU_ROWS.json`, the CPU rows with Build E and Build F results;
  - `artifacts/eng8a_f1/GF5_CPU_COMPARE.json` and `INTENDED_CHANGES.json`;
  - `artifacts/eng8a_f1/MUTANTS.json` and `MUTANT_RESULTS.json` (results only);
  - `artifacts/eng8a_f1/GPU_LINES.json`, the staged GPU lines, not yet run.

**Do not read** (the author's reasoning): `artifacts/eng8a_f1/REPORT.md`, `artifacts/eng8a/REPORT.md`, any `LEDGER*`
file, any `CHANGELOG.md` entry, and `logs/`.

**Do not open** (test-support files that count or fail runtime calls; see L74):
- `tensor_cuda/tests/test_eng8a_stand_in.py`;
- `tensor_cuda/tests/support/`;
- `scripts/eng8af1_gf0.py`, `scripts/eng8af1_cpu_rows.py` and `scripts/eng8af1_mutants.py`;
- `artifacts/eng8a_f1/GF0_REPRODUCE_E.json`, `artifacts/eng8a_f1/cpu_rows/` and `artifacts/eng8a_f1/mutants/`;
- `artifacts/eng8a_rev1/REPORT.md`.

What the stand-in rows check is in `GF_CPU_ROWS.json`: per row, the input, the slot value after the call, the next
upload's outcome and the message, for E and F.

## Questions (each with file:line and evidence)

1. **F01:**
   - Is `hi = clamp(first_query + r + 1, 0, S)` now exact for every signed 64-bit `first_query` and `window`, both in
     `tc.causal_pv` (`_causal_hi`) and in the C++ `bounds()` in `matmul.cu`?
   - Check the clamp's bounds by host arithmetic at the extremes.
   - Can any accepted input still overflow, or produce a different `hi` from the exact reference?
2. **F02:**
   - Does the masked PV now take the causal row count from the query, broadcast to the weights' rows, exactly as
     composed SDPA's causal score mask does?
   - Is the result unchanged when the query's row count equals the weights'?
   - Are all of `_masked_pv`'s callers updated?
3. **F03, F04 and F07:**
   - Does each fixed site consume the error slot after a failed runtime call?
   - Does each raise keep its message byte for byte?
   - Does any destructor now throw?
   - Is `CLEANUP_CENSUS.json` complete for `tensor_cuda/src/`? Name any cleanup, catch or unwind path that calls the
     CUDA runtime and is missing or misclassified.
4. **F05:**
   - Are all of `tc.causal_pv`'s argument refusals (types, signed 64-bit range, rank above 8, geometry) made before
     its first CUDA call?
   - Is any valid input now refused, for example `first_query = 2**63 - 1` or `-2**63`?
5. **F06:**
   - Do the new GPU autograd rows reach `_pv_hiding`'s autograd branch with at least two visibility patterns?
   - Is the composed reference independent of `_pv_hiding`?
   - Can either row pass while the autograd selection is wrong?
6. **F08 and F09:** are the stand-in alignment change (one line, `GF_CPU_ROWS.json`), the docstring and the
   `--shim-dir` refusal as ruled?
7. **Regressions:** does the fix diff change any result on an input Build E handled correctly, change any message
   other than R-F4's refusals, or add a raise outside R-F4?
8. **New defects in the fix diff:** a wrong result, an abort, an out-of-range index, or a slot left set.

## Severity

- **BLOCKING:** a wrong result, an abort or an out-of-range access on an input a caller can pass. Name the producing
  path.
- **MAJOR:** a finding not fixed as ruled, a reachable contract violation, or a changed message.
- **MINOR:** a real defect with limited reach.
- **NIT:** style, or lean-code issues.

A finding without a producing path or failure scenario is a question. A finding outside the fix diff is in scope only
if the fix diff makes it reachable or newly wrong; report anything else under "outside scope", without severity.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: host arithmetic, and Python-level checks of `functional.py`'s host logic (for example
  `_causal_hi`) against a Python-int reference. Build F's package is `tensor_cuda/build-eng8a/F/pkg/` (module sha256
  `e34fea05f1e6c00a7d3bd8f282f90154e954a34d35b7365b3083e155c0e60208`). Import it only with
  `CUDA_VISIBLE_DEVICES=99`. If it does not import cleanly, review by reading and say so.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere; report anything that should go.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in
  every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG8A-F1 fixes ENG8A-REV1's nine findings as R-F1 to R-F9 rule, without adding a defect.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/orders/ENG8A_F1_REV1_FIXES.md`
- **Exercises:**
  - the fix diff;
  - the cleanup census and the CPU-row receipts;
  - optional CPU probes against Build F.
- **Does not cover:**
  - the staged GPU lines (lead-run later);
  - code outside the fix diff, except where the diff makes it reachable;
  - the residual in `include/tc/bp_op_timing.h` (registered by the lead);
  - ENG8-H and NARROW (other branches);
  - speed;
  - promotion.
- **Operand census:** the callers of `tc.causal_pv`, `_masked_pv` and the C++ `causal_pv`, in the package (grep
  `tensor_cuda/tensor_cuda` and `tensor_cuda/src`). List them.
- **Baseline isolation:** the prior product is `9ab44bb16` (ENG8-A); the fix is `46c650320`.
- **Required evidence:** `artifacts/eng8a_rev2/REPORT.md` and `artifacts/eng8a_rev2/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives, for each of F01 to F09, FIXED, NOT FIXED or PARTLY FIXED with evidence. Then the new findings
    by severity, the probe commands with outputs, and the files you read.
- **Forbidden configuration:** GPU use, writes outside the writable target, git writes, deletes, and reading the
  excluded files.

## Registration checklist (order-lint)

- **L09:** clock files none: a read-only review.
  - line 45: `GF0_REPRODUCE_E.json` is not opened, so no compare is made on it.
  - line 65: "byte for byte" is an exact compare of each raise's message string, Build F against Build E, as
    `GF_CPU_ROWS.json` records them; engine messages carry no clock or address fields.
- **L58:** probes run with `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census
    `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests` in this worktree before the first
    probe.
  - Guard: no probe imports a file with a hit.
  - compute-sanitizer is never run.
- **L59:** the registration is this file's commit; the start record is the codex shim's SHIM-RUN line.
- **L64:** reads are this worktree. No test is run, so no suite read audit is needed.
- **L74:** filter risk not opened: `tensor_cuda/tests/test_eng8a_stand_in.py`, `tensor_cuda/tests/support/`,
  `scripts/eng8af1_gf0.py`, `scripts/eng8af1_cpu_rows.py`, `scripts/eng8af1_mutants.py`,
  `artifacts/eng8a_f1/GF0_REPRODUCE_E.json`, `artifacts/eng8a_f1/cpu_rows/`, `artifacts/eng8a_f1/mutants/`,
  `artifacts/eng8a_rev1/REPORT.md`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) over the read
    set finds hits only of these kinds:
    - 2 changed lines in the product diff (`cudaFree` in `~BackwardGemm`);
    - 7 in `CLEANUP_CENSUS.json`, naming runtime calls in cleanup paths;
    - 3 in `artifacts/eng8a_rev1/findings.json`.
  - The read set has no call-counting stand-in and no injected fault.
  - Routing: Codex, not Gemini, because the agy Gemini pool is nearly spent this week.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to a Gemini seat once that pool has room.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8a_rev2/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng8a_rev2/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- F01 to F09, each FIXED, NOT FIXED or PARTLY FIXED, with file:line;
- the new findings table by severity, with file:line;
- the answers to questions 1 to 8;
- the probe commands with exit codes;
- the files you read.
