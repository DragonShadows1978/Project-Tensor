# TV1 round 2 Amendment 2: one classification rule for every row, external pinned fixtures are in order, and an unclassifiable row is listed rather than stopping the round (Codex; CPU; GPU lines staged)

Amends: `orders/TV1_R2_REWRITE_AND_RETIRE.md` (`74cfec200`) and Amendment 1 (`orders/TV1_R2_A1_RESUME.md`,
`2f5362987`). Both stand except where this amendment replaces them. Read both in full first. This file is registered
before r3 starts and is immutable.

**Why.** r2 (run `20261130T161256Z-1017505`, `SHIM-DONE exit=0`) stopped correctly under L35, before any test change,
on a second lead gap:
- The backward-pass suite (`test_bwd_r1_core.py`, 23 IDs) and `tc_signal/tests/test_lstm.py`'s real-data cases read
  Project-Voice's captured fixtures through a manifest whose sha256 is pinned.
- When the fixture root is absent they skip with a named reason (r2's absent-root control exited 77, the skip
  indicator).
- Neither the order nor Amendment 1 said how to class a test that reads another project's data, as opposed to its code.
- The order's stop rule also made each unclassifiable row stop the whole round.
r2's receipts are `350259b78` on `tv1r2`.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2`, the
order's writable set with Amendment 1's change and A2.3 below.

## Amendment A2

- **A2.1, the classification rule.** Every row of `TRIAGE_R2.csv` gets exactly one class by the first rule that fits:
  1. It reads only files tracked in this repository, or generates its data: `already-ok`.
  2. It imports or reads another project's code (A1.1): `retire-to-lab`.
  3. It reads another project's data through a pinned path (a sha256 or manifest check), and skips with a named
     reason when that data is absent: `already-ok (external pinned fixture)`. Record the pin and the skip line.
  4. It reads another project's data but errors or fails when that data is absent: `rewrite`. The rewrite only adds
     the named skip for the absent case. When the data is present, the comparison is unchanged.
  5. It reads a file of this repository that is untracked or git-ignored: `rewrite` (R1) or `retire-to-lab` (R2), as
     round 1's classes define.
  6. Anything else: `unresolved`, with the reason and file:line.
- **A2.2, no stop per row.** An `unresolved` row is listed in the report and left unchanged, and the round continues
  with every other row. L35's stop applies only when a clause cannot hold for the whole round.
- **A2.3, lab locations.** The lab write set is `artifacts/*/` (was `artifacts/apa_*/`): the lab file sits beside the
  receipts its test reads.
- **A2.4, G2 for rule-4 rewrites.** G2's read audit runs these with the external data root absent and shows the named
  skip. Their present-data path is checked by G3, unchanged.
- **A2.5, resume.** Start from r2's `TRIAGE_R2.csv` (152 rows). Write r3's ledger and report as `LEDGER_R3.md` and
  `REPORT_R3.md`; earlier files stay. The 8-hour ceiling is fresh for r3, and the repair allowance restarts at 3.
- **A2.6, unchanged:** R1 to R3, G1 to G5, the gates' bars, and everything else in the order and Amendment 1.

## Mechanism & scope

- **Measures:** as the order.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1/artifacts/TV1_LEAD_RULING_R1.md`,
  with r1's and r2's reports in this worktree (`artifacts/tv1r2/REPORT.md`, `REPORT_R2.md`).
- **Exercises:** as the order and Amendment 1, plus the rule-3 and rule-4 rows.
- **Does not cover:** as the order. External fixture data is not copied into this repository.
- **Required evidence:** as the order, with r3's ledger and report per A2.5, the class rule number for every row in
  `TRIAGE_R2.csv`, and the `unresolved` list.
- **Operand census:** as the order and Amendment 1.
- **Baseline isolation:** as the order.
- **Forbidden configuration:** as the order and Amendment 1. Also forbidden: copying another project's data into this
  repository.

## Registration checklist (order-lint)

- **L09:** clock files: none compared (as the order).
- **L16:** the cheapest pass now would class hard rows `unresolved` to skip them. Excluded: every `unresolved` row
  states why rules 1 to 5 do not fit, with file:line, and the lead reviews the list.
- **L17:** n/a (no visual or experiential output).
- **L35:** A2.2 replaces the per-row stop. If a clause cannot hold for the whole round, stop and report RED.
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit with `74cfec200` and `2f5362987`; the start record is the
  `SHIM-RUN` line of `logs/tv1r2_r3.log`.
- **L114:** big jobs rlimit 8,000,000,000 bytes each (as the order); none needs systemd in the seat.
- **All other lessons:** as answered in the order and Amendment 1, unchanged.

## Rules

As the order and Amendment 1. NO git writes. NO subagents. No background waits. No deletes. RED honesty. Lean code,
with the CHANGELOG entry in your final message.

## Done

As the order's Done list, plus each row's class rule number and the `unresolved` list.
