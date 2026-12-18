# ENG8H-REV3: diff-only confirm review of the ENG8H-F2 fixes (Codex seat; read-only; no GPU)

**Dispatched 2026-12-15** from branch `eng8h` at `e06f84b1b`. You are a blind reviewer. A different model (Claude) wrote
ENG8-H. It adds a check to TensorCUDA, the project's own CUDA engine, that refuses a non-empty tensor not on a CUDA
device before a CUDA call receives its storage. Two review and fix cycles have run so far. The second confirm review
(ENG8H-REV2) found H01, H03, H06 and H07 only partly fixed, and eleven new items. The second fix round (ENG8H-F2, also
Claude) changed two mechanisms. Your job: confirm whether REV2's items are fixed, and whether the F2 diff adds a defect.
Review the F2 diff only.

YOUR WRITABLE TARGET is `artifacts/eng8h_rev3/` in this worktree, plus the scratch directory `/tmp/eng8hrev3_scratch/`.
Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR` at the scratch directory for every
command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`. Read it in
place.

**The F2 diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h diff 9ad4fec22 e06f84b1b -- tensor_cuda/src tensor_cuda/include scripts/eng8h_gh0_lint.py
```

It covers:
- product: `kernels.cu`, `ops.cpp`, `autograd.cpp` and `include/tc/core.h` (+67/−23);
- the GH0 lint (R-HG7).

**Read these:**
- REV2's items: `artifacts/eng8h_rev2/findings.json` (R2-01 to R2-11), and its table of H01 to H13.
- The fix order with the lead's rulings: `orders/ENG8H_F2_REV2_FIXES.md` (R-HG1 to R-HG8).
- **The lead's rulings after the round:**
  - `test_f1_refused_profile_keeps_the_workspace` asserts R-HF1's refusal, which R-HG1 removes. It now fails by
    design, is registered as an intended change, and will be rebased before any merge. Do not re-report it.
  - `Tensor::from_op` now keeps every defined parent (frozen ones too), so backward's snapshot reaches leaves frozen
    from the start. Results are unchanged. 8 inference-only ops whose backward throws now hold frozen inputs while
    their graph lives. Accepted; review the mechanism, not the lifetime note.
  - `cross_entropy` with rows > 0 and a zero last extent is still refused, in the class of F1's accepted deviation
    (validations B made only after its first CUDA call): accepted.
  - The deferred check (`DeferredStorageCheck`) is the seat's mechanism for R-HG2 to R-HG4. Review it as the
    mechanism: does every work call on its paths run its check first?
- The round's receipts:
  - `artifacts/eng8h_f2/PRECEDENCE_CENSUS.json` and `artifacts/eng8h_f2/MULTI_CALL_CENSUS.json`;
  - `artifacts/eng8h_f2/GHG1_ROWS.json`, `GHG2_EXPECTED.json` and `GHG2_COMPARE.json`;
  - `artifacts/eng8h_f2/GH0_LINT_G.json`;
  - `artifacts/eng8h_f2/INTENDED_CHANGES.json` and the `artifacts/eng8h_f2/GHG4_*_COMPARE.json` files;
  - `artifacts/eng8h_f2/MUTANTS.json` and `MUTANT_RESULTS.json` (results only);
  - `artifacts/eng8h_f2/GPU_LINES.json`, the staged GPU lines, not yet run.

**Do not read** (the author's reasoning): every `artifacts/eng8h*/REPORT.md` except the review reports, any `LEDGER*`
file, any `CHANGELOG.md` entry, and `logs/`.

**Do not open** (test-support files that count runtime calls; see L74):
- `tensor_cuda/tests/test_eng8h_host_guard.py`;
- `tensor_cuda/tests/support/`;
- every `scripts/eng8hf1_*.py` and `scripts/eng8hf2_*.py`, and `scripts/eng8h_probe.py`, `scripts/eng8h_special.py` and
  `scripts/eng6_probe.py`;
- `artifacts/eng8h_f2/probe/`, `artifacts/eng8h_f2/repro/`, `artifacts/eng8h_f2/census/` and
  `artifacts/eng8h_f2/mutants/`.

What those rows check is in `GHG1_ROWS.json` and the two censuses.

## Questions (each with file:line and evidence)

1. **R2-01, R2-02 and ENG8H-RES1 (R-HG1):**
   - Does the profiler restore every workspace field its rewind changes, on every exception path?
   - After any failed or refused call, is the workspace exactly as before?
   - Is the all-host zero-row call served as Build B served it?
2. **R2-03 to R2-07 (R-HG2 to R-HG4), the deferred check:**
   - Does every work call on the paths that use `DeferredStorageCheck` run the check first?
   - Can any path reach a CUDA call without passing through a guarded call?
   - Does the check land after every validation Build B makes with no CUDA call, constructors included, and before
     the first work call?
   - Does `accumulate_grad` raise Build E's message?
   - Is the deferred state reset on every exit, so that a later, unrelated call cannot inherit it?
3. **R2-08 and R2-09 (R-HG5), transactional backward:**
   - Does a failed backward, whatever the exception and including one from a Python VJP, restore the gradient of
     every leaf it could have touched, by reference and by bytes?
   - Can any node be accumulated into without being snapshotted?
   - Does the snapshot change anything on a successful backward?
4. **R2-10 (R-HG6):** is `MULTI_CALL_CENSUS.json` complete and in call order for every multi-call entry and path the
   F2 diff touches?
5. **R2-11 (R-HG7):** does the lint now fail a stray product line in any file or function it was not allowed in?
6. **Regressions:**
   - Does the F2 diff change any result on an input Build F served, other than the failure-path restore?
   - Does it change any message other than R-HG4's return to E's?
   - Does it refuse anything Build B served with no CUDA call?
7. **New defects in the F2 diff:** a wrong result, an abort, a check after device work, a state leak between calls,
   or a slot left set.

## Severity

- **BLOCKING:** a wrong result, an abort or an out-of-range access on an input a caller can pass. Name the producing
  path.
- **MAJOR:** a finding not fixed as ruled, a reachable contract violation, or a changed message outside the accepted
  ones.
- **MINOR:** a real defect with limited reach.
- **NIT:** style, or lean-code issues.

A finding without a producing path or failure scenario is a question. A finding outside the F2 diff is in scope only
if the F2 diff makes it reachable or newly wrong. Report anything else under "outside scope", without severity.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: reading refusal messages by importing Build G with the GPU hidden
  (`CUDA_VISIBLE_DEVICES=99`). Build G's package is `tensor_cuda/build-eng8h/G/pkg/` (module sha256
  `850df7abb2e482276a22b1a3b04d9e8ed30c5884da317e8991b79a75c38c0281`). If it does not import cleanly, review by
  reading and say so. Probes use small host tensors only.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`. Never set `CUDA_VISIBLE_DEVICES` to a real device
  index, and never unset it.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere; report anything that should go.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in
  every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether ENG8H-F2 fixes ENG8H-REV2's items as R-HG1 to R-HG8 and the lead's rulings after the round
  state, without adding a defect.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F2_REV2_FIXES.md`
- **Exercises:**
  - the F2 diff;
  - the censuses and the CPU-row receipts;
  - optional CPU probes against Build G.
- **Does not cover:**
  - the GPU lines (lead-run);
  - code outside the F2 diff, except where the diff makes it reachable;
  - the ruled items above;
  - ENG8-A's fixes and the narrowing fixes;
  - speed;
  - promotion.
- **Operand census:** the callers of each re-ordered entry, in the package (grep `tensor_cuda/tensor_cuda` and
  `tensor_cuda/src`). List them.
- **Baseline isolation:** the prior product is `9ad4fec22` (ENG8H-F1); the fix is `e06f84b1b`.
- **Required evidence:** `artifacts/eng8h_rev3/REPORT.md` and `artifacts/eng8h_rev3/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives, for each of R2-01 to R2-11 and H01, H03, H06 and H07, FIXED, NOT FIXED or PARTLY FIXED with
    evidence. Then the new findings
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
  `scripts/eng8hf1_*.py`, `scripts/eng8hf2_*.py`, `scripts/eng8h_probe.py`, `scripts/eng8h_special.py`,
  `scripts/eng6_probe.py`, `artifacts/eng8h_f2/probe/`, `artifacts/eng8h_f2/repro/`, `artifacts/eng8h_f2/census/`,
  `artifacts/eng8h_f2/mutants/`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds 0 hits
    in the F2 diff's changed lines.
  - It does hit the receipts the reviewer reads, which list runtime call names in sequences and statements:
    `MULTI_CALL_CENSUS.json` (624), `GH0_LINT_G.json` (228), `GHG2_COMPARE.json` (90), `GHG1_ROWS.json` (18).
    ENG8H-REV2 read the same kinds of receipts on Codex with no stop.
  - The read set has no call-counting stand-in and no injected fault.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to a Gemini seat once that pool has room.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/eng8h_rev3/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **L186:** n/a (no test outcome changes: a read-only review).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/eng8h_rev3/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- R2-01 to R2-11 and H01, H03, H06 and H07, each FIXED, NOT FIXED or PARTLY FIXED, with file:line;
- the new findings table by severity, with file:line;
- the answers to questions 1 to 7;
- the probe commands with exit codes;
- the files you read.
