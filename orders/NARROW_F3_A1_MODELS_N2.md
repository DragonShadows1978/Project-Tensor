# NARROW-F3 Amendment 1: F2's blend model admits the unsigned form; the two G5 (ii) tests record the evaluation; n2's memory need; resume after the L3 STOP

Amends: `orders/NARROW_F3_N2_G5_COUNTER_AB.md` (a8ff126a8). Everything there holds except what this amendment changes.
ID reuse: none

## What happened

The seat stopped RED at L3, the order's own STOP for a failed gate. Arm U passed the new exact model on all 12 loops,
and mutants u1 and u2 were killed. It failed only "NARROW-F2's models still pass". F2's blend model recognises only
`int` and `int64_t` counters (`narrowf1_models.py:229`), and REV2's substitution tests gm4 and gm5 search for the int64
loop text. The order made both files read-only, so this clause could not hold for any unsigned arm.

That is the lead's registration fault. The seat diagnosed it correctly, with an in-memory diagnostic that is not a
gate: with `unsigned` admitted, U gives 336 of 336 rows in range.

Two more items need a ruling:
- **R-L2 side effect.** `test_narrow_i1_models.py::test_g5_model_gpu_fit[D6b]` and `[D7]` assert "provisional or
  reproduced". The evaluation, done once as ruled, says "not reproduced" (observed zero).
- **The n2 memory need.** The seat raised n2's R-8 need to 12 GiB + 64 MiB, more than the device has (12,282 MiB), so
  the line could never run.

## Rulings (binding)

- **A1-1 (the seat's option a):** `scripts/narrowf1_models.py` joins the writable set for two edits only:
  - `BLEND_LOOP` (around line 229) also recognises an `unsigned` counter, with the same exact interval evaluation;
  - REV2's substitutions gm4 (`lo - tid`) and gm5 (`j < lo`) gain U-form strings.

  Required:
  - F2's models must pass on G's source and on U's source;
  - gm4 and gm5 must fail on both forms;
  - list each edit, with sha256 before and after.

  This replaces the order's "NARROW-F2's models still pass" for U with "the models, extended only to read the unsigned
  form, still pass on both arms and still catch REV2's substitutions on both".
- **A1-2 (the two G5 (ii) tests):** `test_narrow_i1_models.py::test_g5_model_gpu_fit` is rebased to assert the recorded
  evaluation in `artifacts/narrowf3/G5_II.json`: each case's status equals its recorded status. D6b and D7 are "not
  reproduced" with observed zero; the others are "reproduced". The registered predictions do not change.
  - The file joins the writable set for this test only.
  - L186: observed in the CPU lane, after-run of the R-L2 path: 2 differing IDs (`[D6b]` and `[D7]`). The list is
    registered in `INTENDED_CHANGES.json` before the gate.
- **A1-3 (n2's memory need):** n2's R-8 need is the operands' bytes plus margin: 2 x 4 GiB + 64 MiB, as F2 had it.
  - The kill reads the mutant's allocation call count. ENG3's counter (`tests/support/cudart_count.c`) counts at entry,
    so a `cudaMalloc` that then fails out of memory still counts.
  - The mutant's later out-of-memory raise is expected, and is not a line failure.
  - G must still make 0 allocation calls.
  - Re-stage n2 and redo its dry run.
- **A1-4, resume:**
  - finish L3 on U: A1-1's models, the 111 refusal rows, the CPU suite per test ID G against U, and SASS G against U;
  - then R-L4;
  - then stage cost_ab and the conditional U lines (L4), with dry runs;
  - arm U stays in `kernels.cu` as written. The A/B decides; the seat does not.
- **L0's unverifiable cite:** `0db594976` is the lead ledger's commit in the inspect fork, not this worktree. It is
  accepted as cited by the lead.

## Mechanism & scope

- **Measures:** as the base order.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1/orders/NARROW_F3_N2_G5_COUNTER_AB.md`
- **Exercises:** as the base order, with F2's blend model extended by A1-1.
- **Does not cover:** as the base order.
- **Required evidence:**
  - as the base order;
  - the A1-1 and A1-2 edits with sha256 before and after;
  - F2's models on G and on U, with gm4 and gm5 outcomes on both;
  - `INTENDED_CHANGES.json` with the 2 IDs.
- **Operand census:** as the base order.
- **Baseline isolation:** as the base order. Build F2 (G) is the reference.
- **Forbidden configuration:**
  - as the base order;
  - any model edit beyond A1-1's two;
  - any test edit beyond A1-2's;
  - changing a registered prediction.

## Registration checklist (order-lint)

- **L09:** clock files none: no compared file carries clock fields.
  - line 18: the G5 (ii) evaluation. The observed effect class is compared exactly with the registered prediction per
    case.
  - line 37: the rebased test. It compares each case's status with the recorded status string exactly.
  - line 48: L3 on U. F2's models compare integers exactly, the suite compares per test ID outcome only, and the SASS
    compare is per kernel after F2's normalisation of build-keyed names.
- **L12:** the two G5 (ii) test IDs are the only existing-test change, registered first (A1-2).
- **L35:** as the base order.
- **L38:** existing tests change only as A1-2 allows: two IDs of one test.
- **L56:** as the base order. This amendment resumes after a STOP caused by the lead's registration.
- **L74:** filter risk off Codex (Claude Opus 5.5 Agent seat). Plain wording: model and counter-form checks.
- **L127:** Claude seat: the final message is the report, filed at `artifacts/narrowf3/REPORT.md`. The first report is
  kept as `REPORT_r1_STOP.md`.
- **L186:** observed in CPU lane 99: after-run of the R-L2 model path -> 2 differing IDs; list registered before the gate
  (`test_g5_model_gpu_fit[D6b]` and `[D7]`).
- **All other lessons:** as the base order's checklist.

## Done

As the base order. Also:
- A1-1's edits and F2's model results on both arms;
- A1-2's rebased test;
- the re-staged n2 line;
- the L3 verdict.
