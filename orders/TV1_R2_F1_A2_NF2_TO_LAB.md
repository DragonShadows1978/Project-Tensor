# TV1 round 2 F1 Amendment 2: move NF2 to the lab, then re-run G2, G3 and G4 on a clean export (Claude; CPU)

Amends: `orders/TV1_R2_F1_A1_G2_FLAGS.md` (`c3b82e207`). Amendment 1 and the F1 order stand except where this amendment
replaces them. This file is registered before the round starts and is immutable.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2`,
unchanged. No GPU.

## Why

Amendment 1's work is committed as `f9f2222dc` (`artifacts/tv1r2/REPORT_F1_A1.md`). NF1 is in the lab, and G3 and G4
pass. NF2 (`tensor_cuda/tests/test_apa_sp4g_a7.py::test_a7_pool_on_before_load_and_june_flags`) could not take a temp
path. The SP4G loader it drives inserts GraftRepository's root into `sys.path` and pins the real adapter file
(`scripts/apa_sp4g_model.py:78-80`). The seat's registered trials show the test fails with any other path. A1.3's
premise was a lead fault.

## Amendment A2

- **A2.1, the ruling (option A).** NF2 is `retire-to-lab` under Amendment 2's rule: its code under test is the SP4G
  loader, which imports from GraftRepository, as with its sp4g siblings. Copy it AST-identically into the a7 lab file,
  remove it from production, keep it outside default collection, and update its triage row from `unresolved`. Change
  nothing else. A1.3 is withdrawn, along with its mutant.
- **A2.2, gates on the export.** Export HEAD with your patch applied inside the export (H0), recording the commit and
  patch sha256 in every receipt. Re-run G2 on all 22 files with 0 flags, G3 CPU on the a7 file and the L118 sp4g
  history files, and G4 for the move. List every file you created (L160).
- **A2.3, the report.** Your final message is the report, with the patch and the path list. The lead files it as
  `artifacts/tv1r2/REPORT_F1_A2.md`, then re-runs G2 and G3 on an export of the lead's commit (L160) before any GPU
  line.
- **Unchanged:** everything else in Amendment 1 and the F1 order. The repair allowance restarts at 3. Ceiling: 1 hour.

## Mechanism & scope

- **Measures:** whether G2 reaches 0 flags on a clean export after NF2 moves to the lab.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2/artifacts/tv1r2/REPORT_F1_A1.md`
- **Exercises:** NF2, its triage row, the a7 lab file, and G2, G3 and G4 on the export.
- **Does not cover:** other tests; GPU lines; promotion.
- **Required evidence:** receipts named `_F1A2` under `artifacts/tv1r2/f1/`, each naming its export and commit; the
  patch; the path list; the file list.
- **Operand census:** NF2's ID, and the callers of the SP4G loader in the a7 file (grep).
- **Baseline isolation:** Build B (`7a21f68e`) is the reference for G3.
- **Forbidden configuration:** a gate on the working tree; any change to NF2 beyond the move.

## Registration checklist (order-lint)

- **L16:** the cheapest pass would mark NF2's flags as noise. Excluded: G2 runs with unchanged rules and needs 0
  flags.
- **L17:** n/a (no visual or experiential output).
- **L34:** a Claude seat; the Gemini re-review covers the whole F1 round.
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit; the start record is the lead's message to the seat, in the
  ledger.
- **L74:** filter risk off Codex (Claude seat).
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L114:** Claude seat.
- **L127:** Claude seat: the final message is the report; the lead files it.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs G2 and G3 on git archive of the
  lead's commit.
- **All other lessons:** as answered in Amendment 1 and the F1 order, unchanged.

## Rules

As the F1 order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty.

## Done

A2.3's report, with receipts verbatim.
