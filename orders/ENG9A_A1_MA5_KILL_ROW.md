# ENG9-A Amendment A1: mA5's killing row, and resume after the GA7 stop

**Amends** `orders/ENG9A_AUTOGRAD_FROZEN_AND_GRADMODE.md` (`4ec150d66`). Dispatched 2026-12-21 to the same seat, same
worktree and branch (`eng9a`). Everything in the order stands except what this amendment changes.

## Why

Round 1 stopped at GA7, as the order requires on a CPU gate FAIL: mutant mA5 (`set_grad_enabled` writes the
thread-local even inside a callback) was not killed by its registered row,
`tensor_cuda/tests/test_bwd_r1_review.py::test_host_callback_grad_mode_is_local_and_backward_has_one_lane`. The lead
checked: that test file never calls `set_grad_enabled` or `no_grad`, so the row cannot reach the mutated line. The lead
took the row from S0-A's draft without checking that it executes the mutated line. This is a lead registration fault,
not a product fault. The seat's own GA2 row
`tensor_cuda/tests/test_eng9a_autograd_state.py::test_no_grad_inside_a_vjp_leaves_the_thread_mode_unchanged` fails on
the mA5 build with the `ENG9A_MUTANT_LINE mA5` marker (`artifacts/eng9a/GA7_MUTANTS.json`).

## Changes

- **A1-1.** mA5's killing row is
  `tensor_cuda/tests/test_eng9a_autograd_state.py::test_no_grad_inside_a_vjp_leaves_the_thread_mode_unchanged`. Its
  kill condition: the row fails on the mA5 build and the marker shows the mutated line ran. The old row stays in GA2 as
  a must-pass-unchanged row.
- **A1-2.** Re-score GA7 with A1-1 from the existing mutant runs. Do not re-run a mutant unless its receipt is missing.
  Write `artifacts/eng9a/GA7_A1_VERDICT.json` with the evaluator embedded. The round-1 `GA7_MUTANTS.json` is kept
  unchanged.
- **A1-3.** Then finish what the stop cut off, in the order's terms: `HOST_PROOF.json` (L79 host proof),
  `LEASE_SIDE.json` (L79 lease side) and `GA4_CLEAN_EXPORT.json` (L189).
- **No product or test change.** No edit to `tensor_cuda/src`, `tensor_cuda/include`, any test file or
  `scripts/eng9a_*.py` (TREE_E's manifest includes them). New helpers, if any, go under `artifacts/eng9a/a1/`.

## Mechanism & scope

- **Measures:** whether each of the six mutants is killed by a row that executes its mutated line, after A1-1; and the
  three receipts the stop cut off.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/docs/ENG9_S0_AUTOGRAD_SURVEY.md`
- **Exercises:** the existing mutant receipts; the staged GPU lines' host and lease-side paths on the CPU host; a clean
  export of E's test files.
- **Does not cover:** any product or test change; GPU runs (the lead's); the rest of the order, unchanged.
- **Operand census:** the six mutant receipts in `GA7_MUTANTS.json`; the staged lines in `GPU_LINES.json`.
- **Baseline isolation:** unchanged from the order (Builds B and E from git archives, module sha256 as reported).
- **Required evidence:** `GA7_A1_VERDICT.json`, `HOST_PROOF.json`, `LEASE_SIDE.json`, `GA4_CLEAN_EXPORT.json`.
- **Forbidden configuration:** as the order, plus any edit to a file in TREE_E's manifest.

## Registration checklist (order-lint)

- **L41:** A1-1's row carries the marker check; the kill needs both the failure and the marker.
- **L56:** (a) slips go under Deviations: re-run and continue. (b) Each script exception is repaired at most 3 times.
- **L65:** no deletes outside `/tmp`.
- **L79:** unchanged from the order: host proof and lease side as written there, `FORGE_GPU_DRY_RUN=1` for any dry run.
- **L127:** Claude seat: the final message is the report; the lead files it at `artifacts/eng9a/REPORT.md` with round
  1's report above it.
- **L189:** clean-export run `artifacts/eng9a/GA4_CLEAN_EXPORT.json`; inputs: tracked none beyond the test files / built
  the E module / skip-when-absent none expected (any found is listed by file:line).
- **All other lessons:** as answered in the order.

## Done

Your final message gives: GA7's verdict under A1 with the six rows and markers; the three receipts with their verdicts;
any deviations; every file written since round 1's report.
