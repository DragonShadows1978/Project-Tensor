# ENG8P-S4: retire the four ENG8H-F3 cross-entropy rows that fail by ruling R-HI1 (Claude seat; one test-file edit)

Follows: the ENG8 promotion assembly `eng8prom` (`3be5de6f7`: eng8h `29e7f2b28` with eng8a `859a408e7` and narrowi1
`17c10062c` merged, no conflicts).
ID reuse: none. ENG8P-S4 retires open item ENG8H-STALE4.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8prom`,
limited to one file, `tensor_cuda/tests/test_eng8h_host_guard.py`, plus scratch under `/tmp/eng8ps4_*`. Edits there are
AUTHORIZED. Every other file is read-only. No build, no GPU, no git writes, no subagents, no deletes outside `/tmp`.

## Why

ENG8H-F4's ruling R-HI1 makes `cross_entropy` refuse a host onehot at its first guarded call with
`ew_binary: a must be a CUDA tensor (got host storage)`. Four rows written in ENG8H-F3 pin the earlier outcomes, so they
fail by ruling (F4's `artifacts/eng8h_f4/INTENDED_CHANGES.json`, entry for this file). F4's own rows already cover the
same four shapes with the R-HI1 outcome: `test_f4_cross_entropy_host_onehot_refused_before_any_call` rows
`2x0_2x0_fp32`, `2x0_2x0_fp16`, `2x1_1x0_fp32` and `2x3_2x0_fp32`.

## The change

Remove exactly these two test functions, with their decorator and the blank lines that separate them:

- `test_f3_cross_entropy_empty_host_onehot_refused_before_any_call` (3 parametrized IDs: `xent_2x0_2x0_fp32`,
  `xent_2x0_2x0_fp16`, `xent_2x1_1x0_fp32`);
- `test_f3_cross_entropy_empty_host_onehot_broadcast_error_kept` (1 ID).

Nothing else in the file changes: no other test, helper, child script or row table. Rows of the F3 child script that
only these tests used stay as they are.

## Checks

- **S1:** `git diff --stat` shows one file with deletions only, and `git diff` shows only the two functions, their
  decorator and blank lines.
- **S2:** an `ast` listing of the file's top-level `test_*` functions before (from `git show HEAD:<file>`) and after
  differs by exactly the two names above; every other function's source text (`ast.get_source_segment`) is unchanged.
- **S3:** `python3 -m py_compile` on the edited file exits 0.

Write the S1 to S3 outputs to `/tmp/eng8ps4_checks/`. The suite runs in the merge check that follows (ENG8-M1), not here.

## Mechanism & scope

- **Measures:** that the four retired IDs are gone and nothing else in the file changed.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8prom/orders/ENG8H_F4_REV4_FIXES.md`
- **Exercises:** the edited test file's source (diff, AST listing, byte compile).
- **Does not cover:** running the suite (ENG8-M1 runs it on the assembly build); the engine; any other test file.
- **Operand census:** the one file named above.
- **Baseline isolation:** before is `3be5de6f7`'s copy of the file.
- **Required evidence:** S1 to S3 outputs in the final message.
- **Forbidden configuration:** any edit outside the two functions; any other file.

## Registration checklist (order-lint)

- **L09:** clock files none: S2 compares function source text, which holds no clock fields.
- **L16:** the cheapest pass would delete more than the two functions. Excluded: S2 compares every other function's
  source text.
- **L38:** the test change is the retirement of four rows that fail by ruling R-HI1; F4's rows hold the replacement
  expectation for the same four shapes (named above).
- **L74:** the file builds a host-memory runtime stand-in; this is a Claude seat, so the content filter does not apply.
- **L82:** write list: one file (`tensor_cuda/tests/test_eng8h_host_guard.py`) and `/tmp/eng8ps4_*`.
- **All other lessons:** n/a (no product change, no build, no GPU, no timing).

## Rules

Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
NO git writes, no subagents, no background waits, no deletes outside `/tmp`. RED honesty: a failed check is a result.
Prior Art Directive: write "no prior art known to me" if none applies.

## Done

Your final message is the report (you cannot write report files): S1's diff stat and full diff, S2's before and after
name lists and the unchanged-source result, S3's exit, deviations, and prior art.
