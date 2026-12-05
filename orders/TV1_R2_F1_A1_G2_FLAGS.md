# TV1 round 2 F1 Amendment 1: class the two tests G2 flagged, then re-run G2 and G3 on a clean export (Claude; CPU)

Amends: `orders/TV1_R2_F1_REVIEW_FIXES.md` (`74d4c5273`). That order, the TV1 order and its Amendments A1-A3 stand
except where this amendment replaces them. Read them first, with `artifacts/tv1r2/REPORT_F1.md`. This file is
registered before the round starts and is immutable.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2`, the TV1
order's writable set, unchanged. Edits and CPU runs there are AUTHORIZED. No GPU.

## Why

F1's work is committed as `3bce9ab76`. Its G2 strace audit failed as registered on two pre-existing tests that the
census missed (`artifacts/tv1r2/f1/G2_READ_AUDIT_F1_r2.json`, `G2_ADJUDICATION_F1.txt`):
- **NF1:** `tensor_cuda/tests/test_apa_sp4g_a2.py::test_a2_rail_bookkeeping_distinguishes_observed_and_deferred`.
  Through `rail_rows()` (`scripts/apa_sp4g_a2_report.py:19`) it checks 15 git-ignored receipt paths under
  `artifacts/apa_sp4g/jobs_a1/` for existence. Its outcome would change if those receipts appeared. That is a latent
  dependency on untracked files.
- **NF2:** `tensor_cuda/tests/test_apa_sp4g_a7.py::test_a7_pool_on_before_load_and_june_flags`. It uses the real path
  `/mnt/ForgeRealm/GraftRepository/core/gemma4_tc.py` as a fake `__file__` (line 242), and stats and lists it. It reads
  another repository's tree, although it passes with that tree empty.

## Amendment A1

- **A1.1, the seat.** Claude Opus 5.5, high effort (Agent tool). The F1 order's machine rules hold. Ceiling: 2 hours.
  The repair allowance restarts at 3.
- **A1.2, NF1.** Class it by Amendment 2's rule and add its triage row. It is experiment-history bookkeeping for the
  SP4G A2 lab report, so `retire-to-lab` is expected (as its sp4g siblings were): AST-identical copy into the lab file,
  removed from production, outside default collection. If the rule gives another class, apply that class and say why.
- **A1.3, NF2.** Rewrite only the fake path: use a path under the test's `tmp_path` (or another path inside this
  repository's tracked tree) in place of the GraftRepository path. Nothing else in the test changes. Add its triage row
  as a rule-5 rewrite, and register a mutant that restores the real outside path, killed by G2.
- **A1.4, gates on the export.** Export `3bce9ab76` with your patch applied inside the export, as H0 says, and record
  the commit sha and patch sha in every receipt. On that export, run:
  - **G2:** the strace audit of the 22 files, plus the two changed files; 0 flags;
  - **G3 (CPU):** the two test IDs and their files, on Build B's export and on this export;
  - **G4:** the NF1 move: AST-identical, outside default collection, collectable explicitly.
  Also list every file you created, with `git status --porcelain --untracked-files=all`, each marked commit or scratch
  (L160). Give the patch and the path list for the lead's commit.
- **A1.5, the report.** Your final message is the report. The lead files it as `artifacts/tv1r2/REPORT_F1_A1.md`.
- **A1.6, the lead's step (L160).** After committing your patch, the lead re-runs G2 and the G3 CPU comparison on a
  `git archive` export of the lead's commit, before any GPU line or promotion.

## Mechanism & scope

- **Measures:** whether the two flagged tests stop reading untracked or outside paths, with G2 at 0 flags on a clean
  export.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2/artifacts/tv1r2/REPORT_F1.md`
- **Exercises:** the two tests, their triage rows, the lab file for NF1, the G2 audit, and G3 and G4 on those IDs.
- **Does not cover:** other tests (F1's gates stand); the GPU lines (re-staged by the lead on its commit); promotion.
- **Required evidence:** receipts under `artifacts/tv1r2/f1/` named `_F1A1`, each naming its export and commit; the
  patch; the path list; the file list (L160); the report.
- **Operand census:** the two test IDs, and every caller of `rail_rows()` (grep).
- **Baseline isolation:** Build B (`7a21f68e`) is the reference for G3.
- **Forbidden configuration:** a gate on the working tree; relaxing G2's bar; any other change to the two tests.

## Registration checklist (order-lint)

- **L16:** the cheapest pass would mark the two flags as noise in the audit classifier. Excluded: A1.4 requires 0
  flags from the unchanged audit rules, and NF2's mutant must be killed by G2.
- **L17:** n/a (no visual or experiential output).
- **L34:** a Claude seat; the cross-model re-review of the whole F1 round is Gemini.
- **L41 / L47:** NF2's mutant and its expected failure come from this amendment, written before it runs.
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit; the start record is the Agent dispatch time in the lead's
  ledger.
- **L74:** filter risk off Codex (Claude seat).
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L114:** Claude seat.
- **L127:** Claude seat: the final message is the report; the lead files it.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs G2 and G3 on git archive of the
  lead's commit.
- **All other lessons:** as answered in the F1 order, unchanged.

## Rules

As the F1 order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty.
Lean code. Prior Art Directive.

## Done

A1.5's report, with receipts verbatim.
