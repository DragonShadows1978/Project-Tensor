# TV1 round 2 F1: fix the cross-model review's findings, and run every gate on a clean export of the commit (Claude; CPU; GPU lines staged)

Follows: TV1 round 2 (`332b5dab4`, harness `076298a7b`, GPU receipts `900b09103`), the lead's commit of the missed
helper (`9e0fce225`), and the blind cross-model review TV1-R2-REV1 (`571b149e5`, receipts `260c0c362`). Read the TV1
order and its Amendments A1-A3 in full first. Their rulings and gates hold unless this order replaces them. This file is
registered before the round starts and is immutable.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2`, the TV1
order's writable set, unchanged. Edits, builds and dry runs there are AUTHORIZED. No GPU.

## Why

The review (`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1rev/artifacts/tv1rev/REPORT.md`
and `findings.json`, probes under `probes/`) found the round RED on the committed tree. The lead's product commit left
out a helper (F01, now committed as `9e0fce225`). Every gate passed anyway, because each one ran the seat's working tree
(F03). This round fixes the findings and moves every gate onto a clean export of the commit.

## Lead rulings (binding)

- **H0, gates on the commit.** Every gate that judges the tree (G1-G4 and the GPU comparison) runs on a `git archive`
  export of a named commit, written to `/tmp/tv1r2f1_export_<sha>/`. It never runs on the working tree. Each receipt
  records the commit sha it ran on. You cannot commit, so export a commit the lead makes for you: stage your edits as a
  patch (`artifacts/tv1r2/f1/SOURCE_F1.diff`), and give the lead the exact paths to commit. Until then, gate an export
  of HEAD with your patch applied in the export (`git archive HEAD | tar -x`, then `patch -p1`). Record that form in
  every receipt. The lead re-runs the gates on the real commit.
- **F02:** the p1f1 r9 rewrite must not read `tensor_cuda/build-tv1r2/`. Use the A3 rule: locate the non-packed module
  through a documented environment variable or this checkout's build recipe. When it is absent, skip with the exact
  reason "TensorCUDA build product absent: non-packed module".
- **F03:** besides H0, the G2 read audit covers child processes and stat calls (for example strace on the export), not
  only in-process `open`.
- **F04 and F06:** sp3 `[file_bytes]` and `test_hf_snapshot_cpu_import_load_and_sliced_head` read the Hugging Face
  cache. Class each by Amendment 2's rule as an external pinned fixture with a named skip when absent, and add the
  missing triage row. Neither may raise FileNotFoundError when the cache is absent.
- **F05:** list the narrowed sp3 parametrize in `INTENDED_CHANGES` with its ruling, or revert it.
- **F07:** rewrite the d96 guard test as its d512 twin was rewritten (the current engine passes it), instead of moving
  it.
- **F08:** `test_table_provenance` checks against an independent registration constant again, not one read from the
  module under test. Its zeroed-pin mutant must be killed.
- **F10:** the comparison also compares each failure's normalized reason, and it excuses the build-product skip only
  when the build product is really absent in the run's tree.
- **F11:** commit the script that produces the CPU comparison, under `scripts/tv1r2_*`.
- **F12:** the default pybind11 path is this checkout's build directory, not production's absolute checkout.
- **F13:** each of the 12 real-fixture LSTM tests checks the manifest pin itself, and the fixture path takes an
  environment override.
- **F14:** lab files carry their own imports; none `runpy`s a production module.
- **F15, F16, F17:** restore the registered seed `2026090601`; remove the blank-line residue; correct the triage row's
  skip location.
- **F18:** the fix8 L2 test's assertion message keeps the whole shim dict, not a truncated one, so a failure can be
  diagnosed from its receipt. Change nothing else in that test.
- **F09** (the "33 test GraftRepository code" wording) is a report correction; state the corrected count.

## Gates

- **G1:** each changed or new rewrite is killed by a named mutant (`MUTANTS.json`, append only), on the export.
- **G2:** the export reads no untracked or ignored path (strace-level audit, per F03).
- **G3 (CPU):** production's suite per ID, Build B (`7a21f68e`) against the export. Outcomes and normalized failure
  reasons match, except the intended changes.
- **G4:** moved functions AST-identical to `7a21f68e`, outside default collection, and collectable explicitly from the
  export.
- **GPU lines (staged):** re-stage the suite shards to run on the export, with new line IDs (`f1-before-NN`,
  `f1-after-NN`, `f1-lab-01`). Dry-run each once.
- **G5:** writes only in the writable set or `/tmp/tv1r2f1_*`; no GPU; no git writes; nothing deleted.

**Registered acceptance:** the seat's part passes when G1, G2, G3, G4 and G5 pass on the export of HEAD with your
patch, and the GPU lines are staged and dry-run clean. The round is accepted when the lead's re-run on the real commit
and the GPU lines pass. Then a cross-model re-review (Gemini).

## Mechanism & scope

- **Measures:** whether TV1 round 2's committed tree runs its rewrites, moves, returns and pinned fixtures correctly
  from a clean export, and whether the review's findings are fixed.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1rev/artifacts/tv1rev/REPORT.md`
- **Exercises:** the TV1 changed tests, the lab files, the helpers, the harness scripts, the triage, the mutants, and
  the export.
- **Does not cover:** tests outside the triage; the tc_signal stop path (TCSIG-FIX8-L2-WAIT) beyond F18; promotion.
- **Required evidence:** receipts under `artifacts/tv1r2/f1/` named `_F1`, each naming its export and commit; the
  patch; the path list for the lead's commit; the report.
- **Operand census:** every test ID in `INTENDED_CHANGES*.json` and every file the patch touches.
- **Baseline isolation:** Build B (`7a21f68e`) is the reference for G3.
- **Forbidden configuration:** a gate on the working tree; a skip that hides a present-but-broken input; reading the
  seat build directory from a test.

## Registration checklist (order-lint)

- **L01:** instruments as the TV1 order, plus strace; record versions in `artifacts/tv1r2/f1/preflight_L01_F1.txt`.
- **L16:** the cheapest pass would re-run the old gates in the working tree. Excluded by H0: every receipt names its
  export, and the lead re-runs on the real commit.
- **L17:** n/a (no visual or experiential output).
- **L34:** a Claude seat; the cross-model re-review is Gemini.
- **L41 / L47:** the mutants' expected failures come from this order and `MUTANTS.json`, written before they run.
- **L48:** every GPU line runs as written from the worktree root through the real `forge-gpu-run`; dry run once each.
- **L56:** the repair allowance is 3.
- **L59:** the registration is this order's commit; the start record is the Agent dispatch time in the lead's ledger.
- **L74:** filter risk off Codex (Claude seat); F12 and F18 edit tc_signal fault-shim test files.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L114:** Claude seat; jobs over 1 GB in their own `MemoryMax=12G` scope, started with `MemAvailable` at or above
  12 GB.
- **L118:** list every gate, line and test that reads the changed files, and say whether each is re-run.
- **L127:** Claude seat: the final message is the report; the lead files it as `artifacts/tv1r2/REPORT_F1.md`.
- **All other lessons:** as answered in the TV1 order, unchanged.

## Rules

As the TV1 order. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. NO git
writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty. Lean code. Prior Art
Directive applies. Ceiling: 6 hours.

## Done

Your final message is the report: each finding's fix with file:line, the patch and the path list for the lead's commit,
the gate receipts (each naming its export), the mutant table, the staged GPU lines with dry-run exits, the census,
deviations, prior art, and the CHANGELOG entry.
