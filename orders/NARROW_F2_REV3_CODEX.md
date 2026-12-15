# NARROW-F2-REV3: narrow confirm review of the NARROW-F2 round, this round's diff only (Codex seat; read-only; no GPU)

**Dispatched 2026-12-14** from branch `narrowi1` at `913705aff`. You are a blind reviewer. A different model (Claude)
wrote NARROW-F2. The previous review, REV2, confirmed the earlier rounds' product fixes. It found one inherited
BLOCKING (`row0` endpoint overflow in the bounded blend kernels), one MAJOR and two MINOR gaps in the CPU arithmetic
models, and one NIT. NARROW-F2 fixes those under rulings R-G1 to R-G5. Under the house review-loop cost guard, this is
a narrow confirm: review this round's diff, and report a finding outside it only if this round introduced it.

YOUR WRITABLE TARGET is `artifacts/narrowf2_rev3/` in this worktree, plus the scratch directory
`/tmp/narrowf2rev3_scratch/`. Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR`
at the scratch directory for every command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1`. Read it in
place.

**The diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1 diff 91b8d4e25 913705aff -- tensor_cuda/src tensor_cuda/tests/test_narrow_f2_row0.py tensor_cuda/tests/test_narrow_f2_models.py scripts/narrowi1_models.py scripts/narrowf1_models.py scripts/narrowf2_row0_model.py
```

- Product: `tensor_cuda/src/kernels.cu` (+6 lines: one constant and a host-side `row0` clamp in two entries).
- Models: `scripts/narrowi1_models.py`, `scripts/narrowf1_models.py` (edited) and `scripts/narrowf2_row0_model.py` (new).
- Tests: `tensor_cuda/tests/test_narrow_f2_row0.py` and `test_narrow_f2_models.py` (new).

**Read these:**
- REV2: `artifacts/narrowf1_rev2/REPORT.md` and `artifacts/narrowf1_rev2/findings.json`.
- The rulings: `orders/NARROW_F2_REV2_FIXES.md` (R-G1 to R-G5 and N1).
- The two bounded blend kernels' endpoint lines, `kernels.cu` (around 4397-4401 and 4537-4541), for R-G1's proof.
- The consumers' call sites, read only: GRM `/mnt/ForgeRealm/GraftRepository/core/mistral7b_tc.py:264-299` and
  `gpt_oss20b_tc.py:479-494`.

**Do not read** (the author's reasoning): `artifacts/narrowf2/REPORT.md`, any `LEDGER*` file, any `CHANGELOG.md`
entry for NARROW, and `logs/`.

**Do not open** (test-support files that count CUDA calls; see L74):
- `tensor_cuda/tests/test_narrow_i1_refusals.py`, `test_narrow_f1_refusals.py` and `test_narrow_f2_refusals.py`;
- every `scripts/narrowi1_*.py`, `scripts/narrowf1_*.py` and `scripts/narrowf2_*.py` except the three models files
  named above;
- `tensor_cuda/tests/support/` and `scripts/eng6_probe.py`;
- the `mutants/`, `g2g3/` and `f1/` receipt folders under `artifacts/narrowi1/`, `artifacts/narrowf1/` and
  `artifacts/narrowf2/`.

## Questions (each with file:line and evidence)

1. **Each REV2 finding (R2-B1, R2-M1, R2-T1, R2-T2, R2-N1):** fixed as R-G1 to R-G4 and N1 ruled, fixed differently, or
   open? Quote the ruling and the fixing lines.
2. **R-G1, the saturation:**
   - Is the clamped `hi` and `lo` equal to exact integer arithmetic for every int64 `row0`, given that `S`, `Lq` and
     `window` are at most INT_MAX? Check the proof yourself (Python integers are enough).
   - Is the clamp placed before the launch in both entries, on every path that reaches the bounded kernel?
   - Is any accepted call refused or changed?
3. **Consumers:** do GRM's `row0` values stay inside the bound, so that their results are unchanged?
4. **The models:**
   - Does each of REV2's six substitutions now fail its model?
   - Is target reachability enforced for every model row, not just D8d?
   - Can a model test still pass trivially, or by substituting a default for an unknown?
5. **New defects introduced by this diff:** a wrong result, an abort, an out-of-range index, a refusal, or a model
   that accepts a wrong program.

## Severity

- **BLOCKING:** a wrong result, an abort or an out-of-range access on an input a caller can pass. Name the producing
  path.
- **MAJOR:** a REV2 finding not fixed as ruled, any new refusal, a consumer broken, or a model that still accepts one
  of REV2's substitutions.
- **MINOR:** a real defect with limited reach.
- **NIT:** style, or lean-code issues (why-comments in product code).

A finding without a producing path or failure scenario is a question.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: host arithmetic, and exercising the entries by importing Build G with
  the GPU hidden (`CUDA_VISIBLE_DEVICES=99`).
  - Build G's module is in `tensor_cuda/build-narrowf2/G/build/module/`. If that does not import cleanly from this
    worktree, review by reading and say so.
  - Probes must not allocate more than 1 GB. Most refusal rows use uninitialised `_C.empty(..., "cpu")` tensors
    that are never touched.
- Every command runs under `timeout` (at most 10 minutes) and `nice -n 19`.
- **No GPU:** never run `forge-gpu-run` or `compute-sanitizer`.
- **No git writes. No subagents. No deletes:** never remove any file, anywhere; report anything that should go.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively; name repo roots in
  every search.
- A check you could not run is reported as not run, with the reason.

## Mechanism & scope

- **Measures:** whether NARROW-F2 fixes REV2's findings as ruled without adding a defect, with results unchanged where
  Build F was defined.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1/orders/NARROW_F2_REV2_FIXES.md`
- **Exercises:** this round's diff (product, models and tests named above), the GRM call sites, and optional CPU probes
  against Build G (sha256 `56ce63497c940982c836bc9151d4071af699978b29cae05b8c9b0818e8a16516`).
- **Does not cover:**
  - anything outside this round's diff that this round did not introduce (earlier rounds were reviewed);
  - the GEMM-attention `row0` at `gemm_apa.cu:102`, a registered successor;
  - the staged GPU lines;
  - speed;
  - promotion.
- **Operand census:** the callers of the two bounded blend entries, in the package (`tensor_cuda/tensor_cuda`) and in
  GRM. List them with the `row0` each passes.
- **Baseline isolation:** the prior product is `91b8d4e25` (NARROW-F1); the fix is `913705aff`.
- **Required evidence:** `artifacts/narrowf2_rev3/REPORT.md` and `artifacts/narrowf2_rev3/findings.json`.
  - `findings.json` is a list of `{id, severity, file, line, summary, producing_path, evidence}`.
  - `REPORT.md` gives the findings by severity, an answer per question, the probe commands with outputs, and the
    files you read.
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
- **L64:** reads are this worktree, plus the named consumer call sites in GRM and GRAPA (read only). No test is
  run, so no suite read audit is needed.
- **L74:** filter risk not opened: the three `test_narrow_*_refusals.py` files, every `scripts/narrowi1_*.py`,
  `scripts/narrowf1_*.py` and `scripts/narrowf2_*.py` except the three models files, `tensor_cuda/tests/support/`,
  `scripts/eng6_probe.py`, and the `mutants/`, `g2g3/` and `f1/` receipt folders.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds 0 hits in
    the files this order names to read: the product diff, the three models files and the two new F2 test files.
  - REV1B and REV2 ran on Codex under the same form and finished with SHIM-DONE 0.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to a Gemini seat after the agy quota resets.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/narrowf2_rev3/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/narrowf2_rev3/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- the findings table by severity, with file:line;
- an answer to each of questions 1 to 5;
- the probe commands with exit codes;
- the files you read.
