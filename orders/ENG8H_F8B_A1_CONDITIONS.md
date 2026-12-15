# ENG8H-F8B Amendment 1: two condition rules, a fixture sweep, and assumptions in the contract; resume after the RED

Amends: `orders/ENG8H_F8B_REV8_FORMAT_RULES.md` (`986940303`). Everything there holds except what this amendment
changes.
ID reuse: none. New rulings R-HM6 to R-HM9; R-HM4 and R-HM5 are amended.

## How to resume

Read the base order `orders/ENG8H_F8B_REV8_FORMAT_RULES.md` first, then this amendment. Do not read the superseded
`orders/ENG8H_F8_REV8_LINT_GAPS.md`. Reuse the first two runs' receipts in `artifacts/eng8h_f8/` and
`scripts/eng8hf8_gates.py`, and keep each earlier receipt: write new ones beside them.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`, limited
exactly as the base order lists: `scripts/eng8h_gh0_lint.py` (for R-HM1 to R-HM3 and R-HM6 to R-HM8 only), the new
file `docs/ENG8H_GH0_LINT_CONTRACT.md`, new `scripts/eng8hf8_*.py`, everything under `artifacts/eng8h_f8/`, scratch
under `/tmp/eng8hf8_*`, and `logs/eng8hf8_*`. Edits and CPU runs there are AUTHORIZED. No product change, no build, no
GPU, no git writes, no deletes outside `/tmp`.

## What happened

The seat stopped RED under L35 after GHM0 (PASS twice), before any checker edit. The receipts are
`artifacts/eng8h_f8/REPORT.md` and `R_HM4_CONTRACT_BLOCKER.json`.
- REV8's fixture `edges/else_if` passes the checker although the check does not run on every path to the call:
  `if (bytes) {} else if (mode) <check>;` then `if (mode) <call>;`. The shared-condition rule drops the `else` and
  matches the two `if (mode)` conditions.
- R-HM4 asked the contract to name a rule for every remaining case, and R-HM5 allowed no new rule. Both cannot hold
  for this case. That is the lead's registration fault; the seat was right to stop.

The lead ran every REV8 fixture pair (`/tmp/eng8hrev8_scratch/{edges,boundary,clauses}/`, 79 pairs) through the
checker at `72c3a0c6f`: 49 pass. Two of the passes are wrong PASSes through the shared-condition rule:
- `edges/else_if`, above;
- `edges/op_gap`: `if (n + ++m)` and `if (n++ + m)` become the same text when whitespace is removed, though they are
  different expressions, and both change a variable.

The other passes are either correct (the check runs whenever the call does) or layouts that R-HM1 already rejects.

## Rulings (binding)

- **R-HM6 (`edges/else_if`):** in the shared-condition rule (a check under `if (c)` counting for a call under
  `if (c)`), neither statement may start with `else`. A statement that starts with `else` gets no credit through that
  rule; it can still be credited by the other placement rules as now.
- **R-HM7 (`edges/op_gap`):** in the same rule, two conditions match only if they are identical both with whitespace
  removed (as now) and with each whitespace run collapsed to one space. A condition containing `++`, `--` or an
  assignment operator (`=`, or a compound assignment such as `+=`, but not `==`, `!=`, `<=` or `>=`) never matches.
  - **Registered fallback:** if GHM2 shows a real-tree row difference caused only by the whitespace-collapse half of
    this rule, drop that half, keep the `++`, `--` and assignment half, record it under Deviations, and re-run GHM2.
- **R-HM8, the sweep:** every REV8 fixture pair is run on the fixed checker. Each pair either FAILs, or is listed as a
  correct PASS with a one-line reason: the check runs whenever the call does, and the source is in the accepted
  format.
  - If the sweep finds another wrong PASS, you may add the narrowest rule that withholds that credit. Never add a new
    credit. Register the rule in `artifacts/eng8h_f8/A1_EXTRA_RULES.json` before its after-run, add a fixture and a
    mutant for it, and keep GHM2 unchanged. If no such rule keeps GHM2 unchanged, stop and report.
- **R-HM9, assumptions in the contract:** `docs/ENG8H_GH0_LINT_CONTRACT.md` may state assumptions the checker cannot
  verify. One is known: a function called inside a matched condition has no side effects (for example
  `a.numel() > 0`). Each assumption is stated with an example of the house code it covers.
- **R-HM4, amended:** each remaining limit in the contract names either the rule that rejects it, or the assumption
  (R-HM9) it relies on.
- **R-HM5, amended:** the checker may also change for R-HM6, R-HM7 and any R-HM8 rule. Nothing else changes.

## Gates added

- **GHM1, added rows:** `edges/else_if` and `edges/op_gap` each FAIL; the control `edges/else_guard`
  (`if (mode) <check>;` then `if (mode) <call>;`) stays guarded; one fixture for each of `++`, `--`, `=` and `+=` in a
  matched condition FAILs; one control with `==` and one with a method call (`a.numel() > 0`) in both conditions stay
  guarded.
- **GHM1, the sweep:** `artifacts/eng8h_f8/SWEEP_REV8.json` lists all 79 pairs with their verdict and, for each PASS,
  the reason.
- **GHM3, added mutants,** registered in `artifacts/eng8h_f8/MUTANTS_A1.json` before they run:

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | mHM6 | `else` statements credited through the shared-condition rule again | GHM1 `edges/else_if` |
  | mHM7 | the `++`, `--` and assignment exclusion removed | GHM1 `edges/op_gap` |

- GHM0 stays PASS from the first run; GHM2 and GHM4 are unchanged.

## Mechanism & scope

- **Measures:** as the base order, plus the two condition rules and the sweep.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F8B_REV8_FORMAT_RULES.md`
- **Exercises:** as the base order, plus REV8's 79 fixture pairs.
- **Does not cover:** as the base order.
- **Required evidence:** as the base order, plus `SWEEP_REV8.json`, `MUTANTS_A1.json`, and `A1_EXTRA_RULES.json` if
  any.
- **Operand census:** as the base order.
- **Baseline isolation:** the checker at `72c3a0c6f` is the reference.
- **Forbidden configuration:**
  - as the base order;
  - a rule that adds a credit;
  - changing a registered expectation after seeing a result.

## Registration checklist (order-lint)

- **L09:** clock files none: no compared file carries clock fields.
- **L35:** this amendment resumes after a STOP caused by the lead's registration (R-HM4 against R-HM5). R-HM8 gives
  bounded authority: withhold a credit, never add one, with GHM2 unchanged.
- **L38:** no test changes.
- **L41:** each new mutant names its expected failing row in `MUTANTS_A1.json`, written before it runs.
- **L74:** as the base order. Plain wording: rules for a source checker.
- **All other lessons:** as the base order's checklist.

## Done

As the base order. Also give, verbatim: the R-HM6 and R-HM7 rows, the sweep summary (counts, and every PASS with its
reason), any R-HM8 rule, and the contract document's text.
