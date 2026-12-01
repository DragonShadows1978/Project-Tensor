# ENG6 Amendment 1: G3's backward row edits the index under no_grad, a backward-only mutant proves the row reaches E3, and the G3 lines are re-staged (Claude; CPU; GPU lines staged)

Amends: `orders/ENG6_OPERAND_CONTRACTS.md` (`505035a2f`). The order stands except where this amendment replaces it.
Read it in full first. This file is registered before the round starts and is immutable.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6`, the
order's writable set, unchanged. Edits, builds and dry runs there are AUTHORIZED. No GPU.

## Why

The lead ran the staged GPU lines (receipts `573337fa7`). G2 and G4's GPU half pass, and m05, m06 and m07 are killed.
**g3_E is FAIL on one rule, `backward_refused`, and the cause is the harness, not Build E:**

- `artifacts/eng6/gpu/g3_E/STEP.json`, row `backward_inplace_V_plus_1000_middle`: `outcome: child_died`, return code
  1, stderr `RuntimeError: write_rows: in-place op is inference-only`, raised at `scripts/eng6_gpu_step.py:172`.
- Builds B, E and every mutant fail the same way.
- `tensor_cuda/src/ops.cpp:475-479`: `write_rows` refuses while grad mode is on. The child calls it right after the
  forward, with grad mode on, so `embedding_backward` is never called.
- **E3, the index re-check in `embedding_backward`, has therefore never run on a device.** Report claim 6 ("E3 is
  evidenced on the GPU line plus a code citation") is unmet.
- All other G3 rules pass on Build E.

## Amendment A1

- **A1.1, the seat.** Claude Opus 5.5, high effort (Agent tool). Builds and any job over 1 GB run in their own scope,
  `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 nice -n 19 ...`, started only with
  `MemAvailable` at or above 12 GB. The ceiling is 3 hours.
- **A1.2, the row.** In the `g3_backward` child, do the in-place index edit under `tc.no_grad()`, after the forward,
  then call the backward with grad mode on. Change nothing else in the row. Report the diff.
  - Operands: `w` (float32, `requires_grad` true) is the trained operand; `idx` (int64, no grad) is the edited one.
  - Before staging, show on CPU tensors that the edit reaches the saved index: a no-grad edit of a CPU index after the
    forward, then the backward, raises E3's message. If the CPU path cannot show this, say why, and cite the
    `embedding_backward` lines that read the saved index.
- **A1.3, a backward-only mutant, `m09_backward_check_skipped`.** It is Build E with only E3's backward index check
  removed; the forward check (E1/E2) stays. Register it in `MUTANTS.json` before it runs, with the expected failing
  rule `backward_refused`. Show by source diff that it differs from Build E only at the E3 site. Build it like the
  other mutants.
- **A1.4, re-stage G3 on one script version.** Stage these new line IDs: `g3r_E`, `g3r_B`, `g3r_m05`, `g3r_m06`,
  `g3r_m07` and `g3r_m09`. Run every G3 row on each line, with the same rules as before; add `m09: backward_refused`
  to the kill rules. The old `g3_*` receipts stay where they are as the record.
  - Expected: `g3r_E` PASS on all six rules, with the backward row raising
    `embedding backward: index out of range at position 8 ` naming value 1050. `g3r_B` RECORDED. `g3r_m05`, `g3r_m06`,
    `g3r_m07` and `g3r_m09` KILLED, each by its own rule.
  - Each line passes its dry run (`FORGE_GPU_DRY_RUN=1`, exit 78) once.
  - Extend the verdict self-test (L48) to `m09`, and run it.
- **A1.5, consumer census (L118).** List every line, gate and test that reads `scripts/eng6_gpu_step.py`, the line
  registry or the verdict code. Say for each whether this change touches it. Finished lines are not re-run.
- **A1.6, the report.** Your final message is the report: A1.2's diff and CPU result, A1.3's diff, A1.4's dry runs and
  self-test, A1.5's census, and the CHANGELOG entry. The lead files it as `artifacts/eng6/REPORT_A1.md`.
- **A1.7, unchanged:** everything else in the order, including the rulings, the bars, the no-GPU rule and lean code.
  The repair allowance restarts at 3.

## Mechanism & scope

- **Measures:** whether G3's backward row reaches `embedding_backward`'s index re-check (E3) on a device, and whether a
  mutant without that check is caught.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng6/artifacts/eng6/REPORT.md`
- **Exercises:** the `g3_backward` child, the six re-staged G3 lines, `m09`, and the verdict code with its self-test.
- **Does not cover:** G1, G2, G4, G7 and the CPU mutants (finished; not re-run); the G7 cost of the index check (left to
  the cross-model review); any engine change beyond the mutant.
- **Required evidence:** A1.6's list, with receipts under `artifacts/eng6/` named `_A1`.
- **Operand census:** `w` and `idx` in the backward row (A1.2); the other G3 rows are unchanged.
- **Baseline isolation:** Build B is the reference side, recorded by `g3r_B`. No earlier receipt is a reference.
- **Forbidden configuration:** editing the index with grad mode on; changing an engine source outside `m09`; citing a
  `g3_*` receipt as a result for a `g3r_*` line.

## Registration checklist (order-lint)

- **L16:** the cheapest pass would keep a backward row that never reaches E3, for example one whose index stays in
  range. Excluded by `g3r_m09`: it is KILLED only if the row reaches the E3 site, and `g3r_E` must name position 8 and
  value 1050 from the backward.
- **L17:** n/a (no visual or experiential output).
- **L34:** a Claude seat (Opus 5.5, high, Agent tool). The ENG6 review that follows is Codex, so it is cross-model.
- **L41 / L47:** `m09`'s expected failing rule comes from this amendment, written before it runs.
- **L48:** the six lines run as written from the worktree root through the real `forge-gpu-run`; dry run once each.
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit with `505035a2f`; the start record is the Agent dispatch time
  in the lead's ledger.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L114:** Claude seat; big jobs run in their own `MemoryMax=12G` scope (A1.1).
- **L117:** the backward's trained operand is `w` (A1.2).
- **L118:** A1.5 is the consumer census.
- **L127:** Claude seat: the final message is the report; the lead files it (A1.6).
- **All other lessons:** as answered in the order, unchanged.

## Rules

As the order. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git writes.
NO subagents. No background waits. No deletes. No GPU. RED honesty. Lean code, with the CHANGELOG entry in your final
message.

## Done

A1.6's list, with receipts verbatim.
