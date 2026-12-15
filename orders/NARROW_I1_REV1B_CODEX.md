# NARROW-I1-REV1B: cross-model review of the narrowing refusals (Codex seat; read-only; no GPU)

**Dispatched 2026-12-14** from branch `narrowi1` at `a05dcfefe`. You are a blind reviewer. A different model (Claude)
wrote NARROW-I1. It adds refusals to TensorCUDA, the project's own CUDA engine, so that an extent or scalar the engine
would narrow to 32 bits is refused at the entry instead of silently wrapping.

This is the review ordered as NARROW-I1-REV1 (`orders/NARROW_I1_REV1_GEMINI.md`, febe8226e). It went first to a
Gemini seat, which hit its provider quota after 16 minutes with no output (run 20261215T004057Z-994703, SHIM-DONE
exit=70). The product diff here is plain range checks, so this review runs on Codex. The test-support files that
count CUDA calls are listed below as not opened.

YOUR WRITABLE TARGET is `artifacts/narrowi1_rev1/` in this worktree, plus the scratch directory
`/tmp/narrowi1rev1_scratch/`. Writes there are AUTHORIZED. Nothing else in any worktree is writable. Point `TMPDIR`
at the scratch directory for every command.

## What you review

This worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1`. Read it in
place.

**The diff:**

```
git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1 diff dcd58c9fd a05dcfefe -- tensor_cuda/src tensor_cuda/tests
```

- Product: `tensor_cuda/src/kernels.cu` and `tensor_cuda/src/bindings.cpp` (+59/-1).
- New tests: `tensor_cuda/tests/test_narrow_i1_refusals.py`, `test_narrow_i1_models.py`.

**Read these:**
- The order with the lead's rulings: `orders/NARROW_I1_REFUSE_NARROWED_EXTENTS.md` (rulings R-1 to R-8).
- The survey it implements: `docs/NARROW_S0_SURVEY.md`, and the census `artifacts/narrow_s0/NARROW_CENSUS.json` with
  its defect list `artifacts/narrow_s0/DEFECTS.json`.
- The round's census after the fix: `artifacts/narrowi1/NARROW_CENSUS_E.json`.
- **A lead ruling made after the round:** the refusals are unconditional. An extent above INT_MAX is refused even
  when another extent makes the output empty (for example `M = 0` with `N = 2^31`), where the old build returned the
  empty result. Review that ruling as a design choice: say whether it breaks a caller, and whether the empty-result
  behaviour should be kept instead.
- **Known consumers, from the lead's check:**
  - GRM's product code in `/mnt/ForgeRealm/GraftRepository/core/`: `mistral7b_tc.py:137, 141, 283, 298`,
    `gpt_oss20b_tc.py:492, 1020, 1027, 1042`, `qwen38_tc.py:1353`, `gemma4_tc.py` (grep it);
  - GRAPA: `/mnt/ForgeRealm/GRAPA-Native-LLM`, grep `codebooks.py`.

  Read only the call sites.

**Do not read** (the author's reasoning): `artifacts/narrowi1/REPORT.md`, any `LEDGER*` file, any `CHANGELOG.md`
entry for NARROW-I1, and `logs/`.

**Do not open** (test-support files that count CUDA calls; see L74):
- `tensor_cuda/tests/test_narrow_i1_refusals.py`;
- `scripts/narrowi1_probe.py` and every `scripts/narrowi1_*.py` except `narrowi1_rows.py` and `narrowi1_models.py`;
- `tensor_cuda/tests/support/`;
- `scripts/eng6_probe.py`;
- `artifacts/narrowi1/g2g3/` and `artifacts/narrowi1/mutants/`.

The refusal test runs the rows defined in `scripts/narrowi1_rows.py`. Read that file for what the refusal test
checks: operands, expected messages and boundary pairs.

## Questions (each with file:line and evidence)

1. **Each of the 32 defect rows in `DEFECTS.json`:**
   - Is the extent or scalar refused before the narrowing cast and before the output allocation?
   - Is the refusal at the right bound (INT_MAX, or INT_MIN for the signed scalars)?
   - Does it name the entry, the operand and the value (R-7)?
2. **R-1, no wrong refusals:** is any value at or below INT_MAX refused, or any operand widened or clamped?
   - Name the producing call if so.
   - The G/K and bytes/K orderings in the int4, intn and mxfp4 entries: does any accepted input still narrow?
3. **R-6 (a) and (b):**
   - Does `apa_blend_softmax` refuse a rank shaped unlike bulk?
   - Does `apa_quantize_gather` refuse boundaries or codebook of another dtype or device, and a short codebook?
   - Does each refusal come before any device work?
4. **Missed sites:** does any 32-bit narrowing of a caller-controlled value remain in the entries this diff touches?
   Check the census classes in `NARROW_CENSUS_E.json` for those entries by reading the code.
5. **Consumers:** would any GRM or GRAPA call site listed above be refused, or behave differently, under the new
   checks?
6. **The unconditional-refusal ruling:** compatible with every consumer? Keep it, or keep the empty result? Give the
   reason.
7. **Tests:** read the rows in `scripts/narrowi1_rows.py`, plus `tensor_cuda/tests/test_narrow_i1_models.py` and
   `scripts/narrowi1_models.py`.
   - Does each row's operand reach the entry and the operand it names?
   - Is each expected message the one the code raises?
   - Do the boundary pairs (INT_MAX accepted, INT_MAX + 1 refused) exercise the same entry each time?
   - Can the model test pass trivially?
8. **New defects anywhere in the diff:** a wrong result, an abort, an out-of-range index, or a refusal after device
   work.

## Severity

- **BLOCKING:** a wrong result, an abort or an out-of-range access on an input a caller can pass. Name the producing
  path.
- **MAJOR:** a reachable defect row not refused, a value at or below INT_MAX refused, or a consumer broken.
- **MINOR:** a real defect with limited reach.
- **NIT:** style, or lean-code issues (why-comments in product code).

A finding without a producing path or failure scenario is a question.

## How you may check

- Read-only everywhere except your writable target.
- CPU-only probes are allowed: host arithmetic, and reading the module's refusal messages by importing Build E with
  the GPU hidden (`CUDA_VISIBLE_DEVICES=99`).
  - Build E's module is in `tensor_cuda/build-narrowi1/E/build/module/`. If that does not import cleanly from this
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

- **Measures:** whether NARROW-I1 refuses every reachable narrowing it was ordered to refuse, refuses nothing it
  should accept, and keeps every consumer working.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1/orders/NARROW_I1_REFUSE_NARROWED_EXTENTS.md`
- **Exercises:** the diff (2 product files, 2 test files), the censuses, the consumer call sites, and optional CPU
  probes against Build E (sha256 `f58503bbcceb547dd162b29433f5bc3914c242fb9f31458022cb2b402bf1bf52`).
- **Does not cover:**
  - the staged GPU lines (lead-run);
  - the 408 rows S0 classified as guarded upstream, outside the touched entries;
  - speed;
  - promotion.
- **Operand census:** the callers of each changed entry: the product's own Python wrappers (grep
  `tensor_cuda/tensor_cuda`) and the consumer sites listed above. List them.
- **Baseline isolation:** the prior product is `dcd58c9fd`; the fix is `a05dcfefe`.
- **Required evidence:** `artifacts/narrowi1_rev1/REPORT.md` and `artifacts/narrowi1_rev1/findings.json`.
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
- **L74:** filter risk not opened: `tensor_cuda/tests/test_narrow_i1_refusals.py`, `scripts/narrowi1_probe.py` and
  the other `scripts/narrowi1_*.py` except rows and models, `tensor_cuda/tests/support/`, `scripts/eng6_probe.py`,
  `artifacts/narrowi1/g2g3/`, `artifacts/narrowi1/mutants/`.
  - The trigger grep over the files this order names to read (`ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr|LD_PRELOAD|dlsym|RTLD_NEXT`)
    finds 0 hits in the product diff, `narrowi1_rows.py`, `narrowi1_models.py` and `test_narrow_i1_models.py`.
  - On a filter stop (SHIM-DONE exit=69), the lead moves the order to a Gemini seat after the agy quota resets.
- **L79:** n/a (no forge-gpu-run lines are staged or run).
- **L102:** n/a (no edits).
- **L114:** big jobs: none over 1 GB (probes only).
- **L127:** n/a (Codex seat; the seat writes its own report at `artifacts/narrowi1_rev1/REPORT.md`).
- **L178:** n/a (no Required step builds or edits).
- **All other lessons:** n/a (no gates, no product writes, no staged commands).

## Done

Write `artifacts/narrowi1_rev1/REPORT.md` and `findings.json`. Then end with a final message that gives, verbatim:
- the findings table by severity, with file:line;
- an answer to each of questions 1 to 8;
- the probe commands with exit codes;
- the files you read.
