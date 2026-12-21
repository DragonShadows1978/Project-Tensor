# ENG9A-F1 Amendment A1: checkpoint's closure reads the entry snapshot (ruling A), and resume after the R-F5 rail stop

**Amends** `orders/ENG9A_F1_REV1_FIXES.md` (`7ba5a9fcd`, correction `d8afa8acc`). Dispatched 2026-12-21 to the same seat,
same worktree and branch (`eng9a`). Everything in the order stands except what this amendment changes.

## Why

Round 1 stopped at the order's rail, as required: R-F5 needs a change to one closure. The seat's central change
(`autograd.cpp`, sha256 `fd3086de…`: a thread-local `running_backward` pointing at `backward_impl`'s entry traversal set,
saved and restored, and `accumulate_grad` testing membership) works: the `attach_vjp` control row
`vjp_freeze_then_single_branch_host` gives B `[10,20]`, E `None`, F `[10,20]`. But checkpoint's closure reads
`requires_grad` live in two places, `tensor_cuda/src/bindings.cpp:210` (the replay input is created with the live flag)
and `:235` (the accumulate condition), so the row `ckpt_freeze_then_single_branch_host` gives `None` on B, E and F where
R-F5 wants `[10.0, 20.0]` (receipts `artifacts/eng9a_f1/RAIL_PROBE_B_E_F.json`, `GF0_AND_RAIL_VERDICT.json`).

**Lead ruling: option A.** One rule for every route is the point of R-F5, so checkpoint's closure follows it too. Option
B (exclude the route under checkpoint's documented "keep requires-grad state stable" contract) would leave a second
rule in the engine.

## Changes

- **A1-1 (writable set).** Add `tensor_cuda/src/bindings.cpp`, limited to `checkpoint_py`'s two sites (`:210` and
  `:235` at `5e9732129`), and in `tensor_cuda/include/tc/autograd.h` one declaration of a query on the running backward's
  entry set (for example `bool in_running_backward(const Variable*)`). No other line of `bindings.cpp` changes.
- **A1-2 (rail).** The order's stop for "a change to any closure" now excepts exactly these two checkpoint sites. Any
  other closure change, or any Python product change, still stops the round.
- **A1-3 (the rule at the two sites).** At `:210`, the replay input requires grad when its outer input is in the running
  backward's entry set. At `:235`, the accumulate condition uses the same query instead of the live flag. Tensors that
  `fn` captures are recorded by the replay forward with their own flags and governed by the nested backward's own entry
  snapshot, as R-F5 states.
- **A1-4 (rows).** GF1 includes, on Build F:
  - `ckpt_freeze_then_single_branch_host`: `a.grad == [10.0, 20.0]`;
  - `ckpt_thaw_then_single_branch_host`: `a.grad is None`;
  - the two `attach_vjp` controls (`vjp_freeze_then_single_branch_host` `[10,20]`, the thaw row `None`);
  - for two-branch cases, where a second accumulation on host storage refuses ("grad must be a CUDA tensor"), stand-in
    definedness rows on CPU, plus value rows in GF7's `ga3_F` GPU line.
- **A1-5 (mutant).** Add mF4: either checkpoint site reads the live flag again. Killing assertion:
  `ckpt_freeze_then_single_branch_host` gives `None`. It carries the `ENG9AF1_MUTANT_LINE mF4` marker like the others.
- **A1-6 (start point).** The seat's central change already in `autograd.cpp` is the starting point; GF0's receipts stand.
  Resume at the R-F5 work and run GF1 to GF8 as ordered.

## Mechanism & scope

- **Measures:** as the order, plus whether checkpoint's closure follows R-F5's entry snapshot on both the freeze and thaw
  routes.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/artifacts/eng9a_f1/GF0_AND_RAIL_VERDICT.json`
- **Exercises:** `checkpoint_py`'s two sites and the new query, with the order's builds, rows and staged lines.
- **Does not cover:** any other closure; Python product code; the rest of the order, unchanged.
- **Operand census:** the callers of `checkpoint_py` (Python `tc.checkpoint`; Voice uses it per S0-A's census) and the
  two sites.
- **Baseline isolation:** unchanged from the order (B and E reused after a sha256 check; F rebuilt from a git archive of
  your tip state).
- **Required evidence:** as the order, plus the A1-4 rows and mF4's kill.
- **Forbidden configuration:** as the order, plus any `bindings.cpp` change outside the two sites.

## Registration checklist (order-lint)

- **L41:** mF4's kill needs both the failure and its marker.
- **L56:** (a) slips go under Deviations: re-run and continue. (b) Each script exception is repaired at most 3 times.
- **L65:** no deletes outside `/tmp`.
- **L89:** checkpoint's route is now covered by A1-4's rows on both directions; the other routes as the order.
- **L118:** consumers of checkpoint's changed condition: `test_checkpoint.py`, `test_bwd_r4_checkpoint_revision.py`, round
  1's GA3 rows and the mirror row (GF3 and GF2 keep them); Voice's `grad.py` checkpoint use (GF7's Voice line).
- **L127:** Claude seat: the final message is the report; the lead files it at `artifacts/eng9a_f1/REPORT.md` with round
  1's report above it.
- **All other lessons:** as answered in the order.

## Done

As the order's "## Done", plus: the two `bindings.cpp` sites before and after; the A1-4 rows; mF4 with its killing row
and marker; every file written since round 1's report.
