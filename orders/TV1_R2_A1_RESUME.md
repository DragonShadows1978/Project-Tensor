# TV1 round 2 Amendment 1: tests of another project's code move to the lab; the lab set widens; resume from the partial triage (Codex; CPU; GPU lines staged)

Amends: `orders/TV1_R2_REWRITE_AND_RETIRE.md` (registration `74cfec200`). Everything in that order stands, except what
this amendment replaces. Read that order in full first. This file is registered before r2 starts and is immutable.

**Why.** r1 (run `20261130T160251Z-929991`, `SHIM-DONE exit=0`, about 8 minutes) stopped correctly under L35, before
any edit, on a lead fault:
- Round 1 classed `tensor_cuda/tests/test_apa_sp4g.py::test_live_gemma_kq_cache_only_quantizes_new_rows` as `rewrite`.
  But the test imports GraftRepository's adapter (`/mnt/ForgeRealm/GraftRepository`, `core.gemma4_tc`,
  `KVRing.quantized_keys`), and TensorCUDA has no such code. R1 (keep the property on the current engine) and G2 (read
  nothing outside the exported tree) cannot both hold.
- r1's fresh finding `test_apa_p1f2_cpu.py::test_r6_compile_probe_fails_on_the_base_tree_and_compiles_after` needs a
  lab location under `artifacts/apa_p1f2/`, outside the registered `artifacts/apa_sp*/`.
- The order's L01 named `forge-gpu-run --version`, which the wrapper refuses (exit 64). The first calls appended two
  rows to the shared `/tmp/forge-gpu-run.log`. That is the lead's fault: it does not count against G5.
- W0 says "W3's read audit"; there is no W3. It means G2's read audit, as r1 read it.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2`, the
order's writable set with the change in A1.2.

## Amendment A1

- **A1.1, a test of another project's code is `retire-to-lab`.** A test whose property lives in code outside this
  repository is reclassified `retire-to-lab`, and moves under R2 to the lab location beside its receipts. That covers
  any test that imports from `/mnt/ForgeRealm/GraftRepository` or another project's root, or reads its sources.
  `test_live_gemma_kq_cache_only_quantizes_new_rows` is the first such test. W0 lists every one, with the external
  path and the class change.
- **A1.2, lab locations.** The lab write set is `artifacts/apa_*/` (was `artifacts/apa_sp*/`). The lab file still sits
  beside the receipts its test reads and is named `lab_test_<origin file stem>.py`.
- **A1.3, the instrument check.** `forge-gpu-run` has no `--version`. Its L01 check is
  `FORGE_GPU_DRY_RUN=1 FORGE_GPU_RUN_LOG=/tmp/tv1r2_scratch/forge.log forge-gpu-run --status --min 30 --max 540`.
  Every later dry run sets `FORGE_GPU_RUN_LOG` into `/tmp/tv1r2_*` as well. r1's two appended rows are recorded and
  excused.
- **A1.4, resume.** Start from r1's `artifacts/tv1r2/TRIAGE_R2.csv` (91 present inherited IDs and 9 provisional fresh
  rows). Finish W0's census and G2's read audit, then do the round. r1's files stay. Write r2's ledger and report as
  `LEDGER_R2.md` and `REPORT_R2.md`.
- **A1.5, unchanged:** R1 to R3, G1 to G5, the stop rules, the 8-hour ceiling (fresh for r2), and the rest of the
  checklist. The repair allowance restarts at 3.

## Mechanism & scope

- **Measures:** as the order.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1/artifacts/TV1_LEAD_RULING_R1.md`,
  with r1's `artifacts/tv1r2/REPORT.md` in this worktree.
- **Exercises:** as the order, plus the reclassified external-code tests.
- **Does not cover:** as the order. GraftRepository's adapter is not tested in this repository's default suite. Its
  test lives in the lab.
- **Required evidence:** as the order, with r2's ledger and report named per A1.4 and the external-code list in
  `TRIAGE_R2.csv`.
- **Operand census:** as the order, plus every test that imports from or reads another project's root.
- **Baseline isolation:** as the order.
- **Forbidden configuration:** as the order. Also forbidden: any write to `/tmp/forge-gpu-run.log`.

## Registration checklist (order-lint)

- **L01:** as the order, with A1.3's `forge-gpu-run` check in place of `--version`.
- **L09:** clock files: none compared (as the order).
- **L16:** the cheapest pass now would reclassify hard rewrites as "external" to move them. Excluded: A1.1 applies only
  to a test that imports from or reads another project's root, cited by file:line in W0.
- **L17:** n/a (no visual or experiential output).
- **L21:** as the order.
- **L35:** W0 may fix cases; A1.1 is the only new reclassification rule. If another clause cannot hold, stop and report
  RED.
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit together with the order's (`74cfec200`); the start record is the
  `SHIM-RUN` line of `logs/tv1r2_r2.log`.
- **L82:** the edit sites are as the order, with the lab set per A1.2.
- **L114:** big jobs rlimit 8,000,000,000 bytes each (as the order); none needs systemd in the seat.
- **L125:** as the order.
- **L128:** as the order.
- **All other lessons:** as answered in the order's checklist, unchanged.

## Rules

As the order. Read `/mnt/Shared/HOUSE_RULES.md`, `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` and
`orders/TV1_R2_REWRITE_AND_RETIRE.md` first. NO git writes. NO subagents. No background waits. No deletes. RED
honesty. Lean code, with the CHANGELOG entry in your final message.

## Done

As the order's Done list, plus the external-code tests moved under A1.1.
