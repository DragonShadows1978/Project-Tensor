# ENG8H-F8B Amendment 2: isolating killing rows for R-HM7's mutants; resume after the second RED

Amends: `orders/ENG8H_F8B_REV8_FORMAT_RULES.md` (`986940303`) and its Amendment 1
`orders/ENG8H_F8B_A1_CONDITIONS.md` (`d122c11f8`). Everything there holds except what this amendment changes.
ID reuse: none. New mutant mHM7b; mHM7's killing row is replaced.

## How to resume

Read the base order, then Amendment 1, then this amendment. Do not read the superseded
`orders/ENG8H_F8_REV8_LINT_GAPS.md`. Reuse every receipt in `artifacts/eng8h_f8/` and `scripts/eng8hf8_gates.py`;
write new receipts beside the old ones (suffix `_A2`), and write this run's report as `artifacts/eng8h_f8/REPORT_A2.md`.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`, limited
exactly as the base order and Amendment 1 list: `scripts/eng8h_gh0_lint.py` (for R-HM1 to R-HM3 and R-HM6 to R-HM8
only), the new file `docs/ENG8H_GH0_LINT_CONTRACT.md`, new `scripts/eng8hf8_*.py`, everything under
`artifacts/eng8h_f8/`, scratch under `/tmp/eng8hf8_*`, and `logs/eng8hf8_*`. Edits and CPU runs there are AUTHORIZED.
No product change, no build, no GPU, no git writes, no deletes outside `/tmp`.

## What happened

The seat stopped RED under L35 before any checker edit (`artifacts/eng8h_f8/REPORT_A1.md`,
`R_HM7_MUTANT_BLOCKER.json`). mHM7 removes R-HM7's `++`, `--` and assignment exclusion, but its registered killing row
`edges/op_gap` is also rejected by R-HM7's whitespace-collapse half, so that mutant cannot lose the row. That is the
lead's registration fault. The seat also found that, on Build H3's sources, the whitespace-collapse half removes no
shared-condition credit.

## Rulings (binding)

- **mHM7, new killing row:** a fixture whose check and call share the identical condition `if (n++)` (the same
  spelling and spacing on both lines). R-HM7's exclusion rejects it; the whitespace-collapse half does not. With the
  exclusion removed, the copy is credited.
- **mHM7b, new mutant:** R-HM7's whitespace-collapse half removed. Killing row: a fixture with `if (a & &b)` on the
  check and `if (a&&b)` on the call. With whitespace removed both read `a&&b`; collapsed, they differ; neither contains
  `++`, `--` or an assignment.
- **Standing authority for overlaps:** before the first mutant runs, confirm for each registered mutant that its
  killing row is rejected only by the rule that mutant removes (run the row on a copy with that one rule removed). If
  another rule also rejects the row, replace the killing row with a fixture that isolates the mutated rule, register
  the replacement in `artifacts/eng8h_f8/MUTANTS_A2.json` before the mutant runs, and continue. This is not a stop.
  Never remove a mutant or a gate.
- `edges/op_gap` stays a GHM1 row that must FAIL on the fixed checker.

## Gates added

- **GHM1:** the `if (n++)` and `if (a & &b)` fixtures each FAIL on the fixed checker; a control with `if (a && b)` on
  both lines stays guarded.
- **GHM3:** `artifacts/eng8h_f8/MUTANTS_A2.json`, written before any mutant runs, holds the full mutant list (mHM1 to
  mHM7b) with each killing row and the isolation check's result.

## Mechanism & scope

- **Measures:** as the base order and Amendment 1.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F8B_A1_CONDITIONS.md`
- **Exercises:** as the base order and Amendment 1.
- **Does not cover:** as the base order.
- **Required evidence:** as the base order and Amendment 1, plus `MUTANTS_A2.json` and `REPORT_A2.md`.
- **Operand census:** as the base order.
- **Baseline isolation:** the checker at `72c3a0c6f` is the reference.
- **Forbidden configuration:**
  - as the base order and Amendment 1;
  - removing a mutant or a gate;
  - changing a registered expectation after seeing a result.

## Registration checklist (order-lint)

- **L09:** clock files none: no compared file carries clock fields.
- **L35:** this amendment resumes after a STOP caused by the lead's registration (an mHM7 killing row rejected by two
  rules). The overlap authority above lets a registration be corrected before any mutant runs; it never narrows a
  gate.
- **L38:** no test changes.
- **L41:** each mutant names its expected failing row in `MUTANTS_A2.json`, written before it runs, with the isolation
  check showing the row reaches the mutated rule.
- **L74:** as the base order. Plain wording: rules for a source checker.
- **All other lessons:** as the base order's checklist.

## Done

As the base order and Amendment 1, in `REPORT_A2.md` and the final message.
