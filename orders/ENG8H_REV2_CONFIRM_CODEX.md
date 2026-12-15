# ENG8H-REV2: diff-only confirm review of the ENG8H-F1 fixes (Codex seat; read-only; no GPU)

**Dispatched 2026-12-15** from branch `eng8h` at `9ad4fec22`. You are a blind reviewer. A different model (Claude) wrote
ENG8-H. It adds a check to TensorCUDA, the project's own CUDA engine, that refuses a non-empty tensor not on a CUDA
device before a CUDA call receives its storage. A first blind review (ENG8H-REV1) found thirteen items. A fix round
(ENG8H-F1, also Claude) changed the code. Your job: confirm whether each of the thirteen is fixed, and whether the fix
diff adds a defect. Review the fix diff only.

YOUR WRITABLE TARGET is `artifacts/eng8h_rev2/` in this worktree, plus the scratch directory `/tmp/eng8hrev2_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`. Read it in
place.

**The fix diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h diff 447e27d37 9ad4fec22 -- tensor_cuda/src tensor_cuda/include tensor_cuda/tests/test_bwdf2_fixes.py tensor_cuda/tests/test_eng6_operand_contracts.py scripts/eng8h_gh0_lint.py
```

It covers:
- product: `kernels.cu`, `ops.cpp`, `autograd.cpp` and `include/tc/core.h` (+42/−4);
- the two R-H6 rebase hunks the fix tightened;
- the GH0 lint.

**Read these:**
- The thirteen findings: `artifacts/eng8h_rev1/findings.json`, H01 to H13.
- The fix order with the lead's rulings: `orders/ENG8H_F1_REV1_FIXES.md` (R-HF1 to R-HF11).
- **The lead's rulings after the round:**
  - **R-HF4** is implemented as a snapshot and restore of every leaf's `.grad` when a storage refusal
    (`HostStorageRefusal`) is raised during backward. The order's placement clause, a pre-check before the first
    accumulation, conflicted with R-HF2 and R-HF11, and the lead accepted the rollback in its place. Review it as the
    mechanism: does it restore every leaf, including one whose existing gradient was accumulated in place before the
    refusal?
  - **Two message changes** on inputs Build E already refused were accepted: the profiler now names itself (R-HF1),
    and a host gradient reaches `ew_binary`'s own check (R-HF2).
  - **Hoist conditions:** each hoisted check runs only when its entry's first call will happen. Inputs that fail a
    validation Build B made only after its first CUDA call now get the refusal first. Both are accepted under R-HF3;
    review them.
- The round's receipts:
  - `artifacts/eng8h_f1/PRECEDENCE_CENSUS.json` and `artifacts/eng8h_f1/MULTI_CALL_CENSUS.json`;
  - `artifacts/eng8h_f1/GHF_CPU_GATES.json`, the CPU rows with Build E and Build F results;
  - `artifacts/eng8h_f1/GH0_LINT_F.json`;
  - `artifacts/eng8h_f1/INTENDED_CHANGES.json` and the `artifacts/eng8h_f1/GHF7_*_COMPARE.json` files;
  - `artifacts/eng8h_f1/MUTANTS.json` and `MUTANT_RESULTS.json` (results only);
  - `artifacts/eng8h_f1/GPU_LINES.json`. The lead is running these lines now; their results may appear under
    `artifacts/eng8h_f1/gpu/` while you review.

**Do not read** (the author's reasoning): `artifacts/eng8h_f1/REPORT.md`, `artifacts/eng8h/REPORT.md`, any `LEDGER*`
file, any `CHANGELOG.md` entry, and `logs/`.

**Do not open** (test-support files that count runtime calls; see L74):
- `tensor_cuda/tests/test_eng8h_host_guard.py`;
- `tensor_cuda/tests/support/`;
- `scripts/eng8hf1_rows.py`, `scripts/eng8hf1_census.py`, `scripts/eng8hf1_host_proof.py`,
  `scripts/eng8hf1_repro_tests.py`, `scripts/eng8hf1_mutants.py`, `scripts/eng8h_probe.py`, `scripts/eng8h_special.py`
  and `scripts/eng6_probe.py`;
- `artifacts/eng8h_f1/probe/`, `artifacts/eng8h_f1/repro/` and `artifacts/eng8h_f1/mutants/`.

What those rows check is in `GHF_CPU_GATES.json` and the two censuses.

## Questions (each with file:line and evidence)

1. **H01:**
   - Does the profiler check every operand its profiled calls receive before its first rewind?
   - After a refused call, is the workspace exactly as before?
2. **H02, H03 and H04:**
   - Does each of Build B's zero-CUDA validation errors come first again, byte for byte?
   - Is `PRECEDENCE_CENSUS.json` complete for every check ENG8-H placed before some of B's validation?
3. **H05 and H06:** in every entry, does the refusal now come before any CUDA call of any kind on the selected path
   (launch, fill, copy, cuBLAS, `cudaFuncSetAttribute`, scratch initialisation)? Is `MULTI_CALL_CENSUS.json` complete?
   Do the hoist conditions match the conditions under which each first call happens?
4. **H07, the rollback:**
   - Does a refused backward restore every leaf's `.grad`, including in-place accumulation into an existing gradient
     and `attach_vjp` paths?
   - Does the snapshot cost anything on the normal path beyond a host-side copy of references?
   - Can any non-refusal exception now leave a state different from Build E's?
5. **H08 to H13:**
   - Is each fixed as ruled: the mixed matmul rows; the lint's locations; the two rebases (registered IDs only; zero
     calls, with a missing count failing); the `scale_` row; the comment?
6. **Regressions:**
   - Does the fix diff change any result on an input Build E served?
   - Does it change any message other than the accepted ones?
   - Does it refuse anything Build B served with no CUDA call?
7. **New defects in the fix diff:** a wrong result, an abort, a check after device work, or a slot left set.

## Severity

- **BLOCKING:** a wrong result, an abort or an out-of-range access on an input a caller can pass. Name the producing
  path.
- **MAJOR:** a finding not fixed as ruled, a reachable contract violation, or a changed message outside the accepted
  ones.
- **MINOR:** a real defect with limited reach.
- **NIT:** style, or lean-code issues.

A finding without a producing path or failure scenario is a question. A finding outside the fix diff is in scope only
if the fix diff makes it reachable or newly wrong. Report anything else under "outside scope", without severity. The
profiler's rewind before impl's own shape validation is already registered by the lead (ENG8H-RES1); do not re-report
it.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: reading refusal messages by importing Build F with the GPU hidden
  (`CUDA_VISIBLE_DEVICES=99`). Build F's package is `tensor_cuda/build-eng8h/F/pkg/` (module sha256
  `6a849045bfd09b7f11f415506a5668a0633c741af62b628116ea3489ce33adef`). If it does not import cleanly, review by
  reading and say so. Probes use small host tensors only.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere; report anything that should go.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in
  every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG8H-F1 fixes ENG8H-REV1's thirteen findings as R-HF1 to R-HF11 and the lead's rulings after
  the round state, without adding a defect.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F1_REV1_FIXES.md`
- **Exercises:**
  - the fix diff;
  - the censuses and the CPU-row receipts;
  - optional CPU probes against Build F.
- **Does not cover:**
  - the GPU lines (lead-run);
  - code outside the fix diff, except where the diff makes it reachable;
  - ENG8H-RES1;
  - ENG8-A's fixes and the narrowing fixes;
  - speed;
  - promotion.
- **Operand census:** the callers of each re-ordered entry, in the package (grep `tensor_cuda/tensor_cuda` and
  `tensor_cuda/src`). List them.
- **Baseline isolation:** the prior product is `447e27d37` (ENG8-H); the fix is `9ad4fec22`.
- **Required evidence:** `artifacts/eng8h_rev2/REPORT.md` and `artifacts/eng8h_rev2/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives, for each of H01 to H13, FIXED, NOT FIXED or PARTLY FIXED with evidence. Then the new findings
    by severity, the probe commands with outputs, and the files you read.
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
- **L74:** filter risk not opened: `tensor_cuda/tests/test_eng8h_host_guard.py`, `tensor_cuda/tests/support/`,
  `scripts/eng8hf1_rows.py`, `scripts/eng8hf1_census.py`, `scripts/eng8hf1_host_proof.py`,
  `scripts/eng8hf1_repro_tests.py`, `scripts/eng8hf1_mutants.py`, `scripts/eng8h_probe.py`, `scripts/eng8h_special.py`,
  `scripts/eng6_probe.py`, `artifacts/eng8h_f1/probe/`, `artifacts/eng8h_f1/repro/`, `artifacts/eng8h_f1/mutants/`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds 0 hits
    in the fix diff's changed lines.
  - It does hit the receipts the reviewer reads: `GH0_LINT_F.json`, whose statement text contains `.data_ptr()`,
    `MULTI_CALL_CENSUS.json` and `GHF_CPU_GATES.json`, which name runtime calls. ENG8H-REV1 read the same kind of
    receipts on Codex with no stop.
  - The read set has no call-counting stand-in and no injected fault.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to a Gemini seat once that pool has room.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8h_rev2/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng8h_rev2/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- H01 to H13, each FIXED, NOT FIXED or PARTLY FIXED, with file:line;
- the new findings table by severity, with file:line;
- the answers to questions 1 to 7;
- the probe commands with exit codes;
- the files you read.
