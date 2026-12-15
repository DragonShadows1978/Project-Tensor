# NARROW-F1-REV2: cross-model confirm review of the NARROW-F1 fix round (Codex seat; read-only; no GPU)

**Dispatched 2026-12-14** from branch `narrowi1` at `dcd46abbf`. You are a blind reviewer. A different model (Claude)
wrote NARROW-F1. It fixes the findings of the previous review of NARROW-I1 (REV1B: 5 BLOCKING, 1 MAJOR, 4 MINOR,
1 NIT) under the lead's rulings R-F1 to R-F9. Your questions: is each REV1B finding fixed as ruled, and does the
F1 diff add a defect?

YOUR WRITABLE TARGET is `artifacts/narrowf1_rev2/` in this worktree, plus the scratch directory
`/tmp/narrowf1rev2_scratch/`. Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR`
at the scratch directory for every command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1`. Read it in
place.

**The diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1 diff bd6367061 dcd46abbf -- tensor_cuda/src tensor_cuda/tests scripts/narrowi1_rows.py scripts/narrowi1_models.py scripts/narrowf1_models.py scripts/narrowf1_rows.py
```

- Product: `tensor_cuda/src/kernels.cu` and `tensor_cuda/src/bindings.cpp` (+32/-20).
- Tests:
  - `tensor_cuda/tests/test_narrow_f1_models.py` (new);
  - `tensor_cuda/tests/test_narrow_i1_models.py` (edited);
  - `tensor_cuda/tests/test_narrow_f1_refusals.py` (new; not opened, see below).
- Lab models and rows: `scripts/narrowi1_rows.py`, `scripts/narrowi1_models.py`, `scripts/narrowf1_models.py` and
  `scripts/narrowf1_rows.py`.

**Read these:**
- The previous review: `artifacts/narrowi1_rev1/REPORT.md` and `artifacts/narrowi1_rev1/findings.json`.
- The rulings: `orders/NARROW_F1_REV1B_FIXES.md` (R-F1 to R-F9 and N1), and the original order
  `orders/NARROW_I1_REFUSE_NARROWED_EXTENTS.md` (R-1 to R-8), which still holds.
- The consumers' call sites, read only:
  - GRM: `/mnt/ForgeRealm/GraftRepository/core/mistral7b_tc.py:137, 141, 283, 298`,
    `gpt_oss20b_tc.py:492, 1020, 1027, 1042, 1044`, `gemma4_tc.py:129, 591, 676`, `qwen38_tc.py:1353`;
  - GRAPA: `/mnt/ForgeRealm/GRAPA-Native-LLM` `codebooks.py:80` (grep for the file).

**Do not read** (the author's reasoning): `artifacts/narrowi1/REPORT.md`, `artifacts/narrowf1/REPORT.md`, any
`LEDGER*` file, any `CHANGELOG.md` entry for NARROW-I1 or NARROW-F1, and `logs/`.

**Do not open** (test-support files that count CUDA calls; see L74):
- `tensor_cuda/tests/test_narrow_i1_refusals.py` and `tensor_cuda/tests/test_narrow_f1_refusals.py`;
- `scripts/narrowi1_probe.py`, `scripts/narrowf1_probe.py`, and every other `scripts/narrowi1_*.py` and
  `scripts/narrowf1_*.py` except the rows and models files named above;
- `tensor_cuda/tests/support/` and `scripts/eng6_probe.py`;
- `artifacts/narrowi1/g2g3/`, `artifacts/narrowi1/mutants/`, `artifacts/narrowf1/f1/` and `artifacts/narrowf1/mutants/`.

The refusal tests run the rows defined in the rows files. Read those for what the tests check: operands, expected
messages and boundary pairs.

## Questions (each with file:line and evidence)

1. **Each REV1B finding (B1 to B5, M1, T1 to T4, N1):** fixed as R-F1 to R-F8 ruled, fixed differently, or open? Quote
   the ruling and the fixing lines.
2. **R-F1, rank-0:** does any entry NARROW-I1 touches still read a last axis, or index a shape, before a rank check?
   The seat left `apa_quantize_gather` unchanged because it reads no last axis. Confirm or refute.
3. **R-F2 to R-F4, overflow-free arithmetic:**
   - Is every index expression in the gather, blend, int4 and intn kernels now free of signed overflow for every
     accepted operand up to INT_MAX?
   - Is the index sequence identical to the old one wherever the old arithmetic did not overflow?
   - Check the `(int)k0 + threadIdx` casts and the int64 loop bounds.
4. **R-F5 and R-F6:**
   - Is each refusal before any device work and any allocation?
   - Is the `K == 0` result unchanged for M and N at or below INT_MAX?
   - Do the intn and mxfp4 paths need the same move? The seat says no; confirm or refute.
5. **R-F9, identity:** does anything in the diff change a result where the old builds were defined? Name the input if
   so.
6. **Consumers:** would any GRM or GRAPA call site listed above now be refused or behave differently? GRM's blend
   callers pass bulk and rank from one query block; check their dtypes.
7. **Tests and models:**
   - Do the edited models now require their target refusal?
   - Do D8d's inputs reach the bytes check?
   - Are the grid-y predictions right?
   - Can any model test pass trivially?
8. **New defects anywhere in the diff:** a wrong result, an abort, an out-of-range index, or a refusal after device
   work.

## Severity

- **BLOCKING:** a wrong result, an abort or an out-of-range access on an input a caller can pass. Name the producing
  path.
- **MAJOR:** a REV1B finding not fixed as ruled, a value at or below INT_MAX refused (other than rank-0 and the rank
  dtype), or a consumer broken.
- **MINOR:** a real defect with limited reach.
- **NIT:** style, or lean-code issues (why-comments in product code).

A finding without a producing path or failure scenario is a question.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: host arithmetic, and reading the module's refusal messages by importing Build F with
  the GPU hidden (`CUDA_VISIBLE_DEVICES=99`).
  - Build F's module is in `tensor_cuda/build-narrowf1/F/build/module/`. If that does not import cleanly from this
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

- **Measures:** whether NARROW-F1 fixes REV1B's findings as ruled, refuses nothing it should accept, keeps results
  unchanged where the old builds were defined, and keeps every consumer working.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1/orders/NARROW_F1_REV1B_FIXES.md`
- **Exercises:** the diff (2 product files, the tests and models named above), the consumer call sites, and optional
  CPU probes against Build F (sha256 `d7bb57d9479b2fae411c48a9b5411c1676b7129302fec75c18af861919fa77f0`).
- **Does not cover:**
  - the staged GPU lines (lead-run);
  - the 408 rows S0 classified as guarded upstream, outside the touched entries;
  - the speed cost of the int64 counters (staged report-only GPU lines);
  - speed;
  - promotion.
- **Operand census:** the callers of each changed entry: the product's own Python wrappers (grep
  `tensor_cuda/tensor_cuda`) and the consumer sites listed above. List them.
- **Baseline isolation:** the prior product is `bd6367061` (NARROW-I1); the fix is `dcd46abbf`.
- **Required evidence:** `artifacts/narrowf1_rev2/REPORT.md` and `artifacts/narrowf1_rev2/findings.json`.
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
- **L74:** filter risk not opened: `tensor_cuda/tests/test_narrow_i1_refusals.py`,
  `tensor_cuda/tests/test_narrow_f1_refusals.py`, `scripts/narrowi1_probe.py`, `scripts/narrowf1_probe.py`, the other
  `scripts/narrowi1_*.py` and `scripts/narrowf1_*.py` except the rows and models files, `tensor_cuda/tests/support/`,
  `scripts/eng6_probe.py`, `artifacts/narrowi1/g2g3/`, `artifacts/narrowi1/mutants/`, `artifacts/narrowf1/f1/` and
  `artifacts/narrowf1/mutants/`.
  - The trigger grep (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`) finds 0 hits in
    the files this order names to read: the product diff, the four rows and models files, `test_narrow_f1_models.py`
    and `test_narrow_i1_models.py`.
  - REV1B ran on Codex under the same form and finished with SHIM-DONE 0.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to a Gemini seat after the agy quota resets.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/narrowf1_rev2/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/narrowf1_rev2/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- the findings table by severity, with file:line;
- an answer to each of questions 1 to 8;
- the probe commands with exit codes;
- the files you read.
