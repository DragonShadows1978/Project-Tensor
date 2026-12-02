# TV1 round 2 F2: fix the narrow re-review's findings once, proven by the reviewer's own witnesses; gates on a clean export (Codex Astra; CPU; GPU lines staged)

Follows: TV1 round 2 F1 with Amendments 1 and 2 (`e2768ea55`, lead L160 receipts `5aa121feb`) and the narrow
cross-model re-review TV1-R2-REV2 (Codex; order `e431f2d0c`, receipts `7de63583b` on branch `tv1rev2`).
ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2`, the TV1
order's writable set, unchanged. Edits and dry runs there are AUTHORIZED, plus scratch under `/tmp/tv1r2f2_*` (point
`TMPDIR` at it). No GPU.

**Read-only:** the review's receipts in
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1rev2/artifacts/tv1rev2/` (`REPORT.md`,
`findings.json`, `PROBES.md`, `probes/`), every other worktree, and the production repository (read-only git). Never
walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside named roots by path.

## Why

REV2 found 15 findings (10 BLOCKER, 3 MAJOR, 1 MINOR, 1 NIT). Most BLOCKERs are judges that can pass a failing gate.
The rest are tests that can hide a failure. It saw no actual coverage loss, but the gates could not have caught one.
Under the review-loop guard this is the single fix round; the confirm review covers this round's diff only.

## Lead rulings (binding)

- **H0 holds** (F1): every gate runs on a `git archive` export of HEAD with your patch applied inside the export
  (`artifacts/tv1r2/f2/SOURCE_F2.diff`), recording commit and patch sha256 in every receipt. Never gate the working tree.
- **Judges (F01 to F05, F10, F11, F14).**
  - G2's audit reconciles the plan with completed collection and per-ID outcomes. It fails on zero runs, on a planned
    file with no outcomes, and when a required named skip is missing (F01). It keeps incomplete or resumed syscall
    records, resolves relative paths against the process's cwd and directory descriptor, and flags any record it cannot
    resolve, never drops it (F02).
  - G3's compare checks both default inventories and every phase (setup, call, teardown). A baseline-passing ID that is
    absent from the after-arm default collection fails, unless it is a registered move whose lab result is present
    (F03). Registered exceptions match exactly, skip reasons name the registered product, and each claimed comparison
    needs its evidence (F04). Registered fixture-state outcomes (such as R9's absent-product skip) are applied when
    judging rewrites (F10).
  - `check_export` verifies every tracked file's bytes at use against the commit's tree (`git ls-tree` blob ids). Shard
    receipts bind commit, patch and plan (F05).
  - G4's verdict requires healthy origin collection (root collection errors no more than Build B's registered list),
    and gates the AST equality of returned functions (F11).
  - The mutant runner exits non-zero on any selector that does not resolve (F14).
- **Tests (F08, F09, F12).**
  - LSTM: verify the manifest bytes against the pin before parametrization; a present manifest with no cases is a
    failure, not a skip (F08).
  - HF tests: an absent fixture root gives the named skip; a present fixture with a missing or damaged member fails
    (F09).
  - R9: verify the TensorCUDA module's identity before checking the optional packed entry; a foreign module fails
    (F12).
- **GPU plan (F06, F07).** Both arms get the same, independently identified suite driver: copy this round's driver into
  the before-arm export, with its sha256 recorded (F06). Re-stage the shards on the final export, with the cumulative
  intended list (NF1 and NF2 included), under fresh IDs `f2-before-NN`, `f2-after-NN`, `f2-lab-01` (F07). The 71 F1 lines
  are superseded; the 9 that ran are history.
- **Small items:** remove the A5 lab's unused production import (F13); correct the triage citation to line 127 and the
  fixture call to 128 (F15). REV1-F03 closes with F01, F02 and F05.
- **R1 holds:** no production test that passes on main is lost, uncollected or silently skipped, other than the
  cumulative intended list.

## Gates

- **GJ, the reviewer's witnesses.** Copy the reviewer's constructed controls unchanged from its `probes/` (and the
  commands in `PROBES.md`) into `artifacts/tv1r2/f2/review_witnesses/`, with each sha256 recorded. Each judge must now
  reject each control the reviewer showed it passing: zero runs, the split syscall, the missing rewrite and failed
  teardown, the removed default ID, the wrong-reason skip and the unrelated failure, changed tracked bytes, root
  collection errors, the unknown mutant selector. Each repaired test must fail on its damaged input: the empty LSTM
  manifest, the damaged HF fixture, the foreign module. Run each control on the pre-F2 code too (it passes there, as
  the reviewer saw) as the control that shows the witness reaches its judge.
- **G1:** each changed or new rewrite is killed by a named mutant (`MUTANTS.json`, append only), on the export.
- **G2:** the repaired audit on the export reads no untracked, ignored or out-of-tree path, with the plan reconciled.
- **G3 (CPU):** production's suite per ID, Build B (`7a21f68e`) against the export, under the repaired compare.
- **G4:** moved functions AST-identical to `7a21f68e`, outside default collection, collectable from their labs.
- **GPU lines (staged):** as ruled above. Dry-run each once (`FORGE_GPU_DRY_RUN=1`, exit 78).
- **G5:** writes only in the writable set or `/tmp/tv1r2f2_*`; no GPU; no git writes; nothing deleted.

**Registered acceptance:** your part passes when GJ, G1 to G5 pass on the export of HEAD with your patch, and the GPU
lines are staged and dry-run clean. The round is accepted when the lead's L160 re-run on the real commit and the GPU
lines pass. Then a confirm review of this round's diff only (Claude or Gemini, cross-model).

## Mechanism & scope

- **Measures:** whether REV2's findings are closed, proven by the reviewer's own witnesses, with production coverage
  unchanged.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1rev2/artifacts/tv1rev2/REPORT.md`
- **Exercises:** the judges (`scripts/tv1r2_f1_audit.py`, `scripts/tv1r2_compare.py`, `scripts/tv1r2_f1_export.py`,
  `scripts/tv1r2_f1_gpu.py`, `scripts/tv1r2_f1_g4.py`, `scripts/tv1r2_f1_mutants.py`), the three tests, the A5 lab,
  the triage row, the witnesses, the suite on CPU, and the staged lines.
- **Does not cover:** tests REV2 found sound; GPU runs (the lead); promotion.
- **Operand census:** every REV2 finding; every caller of each changed judge (grep, file:line).
- **Baseline isolation:** Build B (`7a21f68e`) is the reference for G3; `e2768ea55` is the pre-F2 tree for GJ's controls.
- **Required evidence:** receipts named `_F2` under `artifacts/tv1r2/f2/`, each naming its export and commit; the patch;
  the witness copies and sha256s; the staged plan with dry-run exits; the file list (L160).
- **Forbidden configuration:** a gate on the working tree; editing a witness; a judge that passes any GJ control; a knob
  that turns a check off.

## Seat and rules

Codex gpt-6.2-astra, high effort. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first.
This order is immutable. NO git writes, no subagents, no background waits. Every command under a `timeout` (a suite run
60 minutes, anything else 30). **No deletes:** never `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline
delete call; leave and list (`/tmp` scratch may stay). **No GPU:** `CUDA_VISIBLE_DEVICES` empty; `forge-gpu-run` only with
`FORGE_GPU_DRY_RUN=1 FORGE_GPU_RUN_LOG=/tmp/tv1r2f2_scratch/forge.log`. At most one CPU-busy job at a time under
`nice -n 19`, each over 1 GB started with `MemAvailable` at or above 12 GB; never start a systemd scope. Stop below
40 GB free on `/mnt/ForgeRealm` or 20 GB on `/tmp`. Lean code: no explanatory comments; your CHANGELOG entry goes in the
final message. **Wall:** 6 hours. The remote is public: no personal names, no raw quotes, home paths as `$HOME/...`.

## Registration checklist (order-lint)

- **L01:** git (read-only), python3, pytest, strace, patch and `forge-gpu-run` (dry run only, `--status` with the
  scratch log); versions in `artifacts/tv1r2/f2/INSTRUMENTS_F2.txt`.
- **L03:** n/a (no share is gated).
- **L16:** the cheapest pass would patch each judge for its one witness. Excluded: G2 to G4 run the repaired judges on
  the whole suite, and GJ's controls must also pass on the pre-F2 code (showing reach).
- **L17:** n/a (no visual or experiential output).
- **L21:** `*.json` is git-ignored; the lead force-adds receipts after screening.
- **L34:** Codex fixes code that Claude seats wrote in F1; the confirm review is Claude or Gemini.
- **L41 / L47:** GJ's expected outcomes come from the reviewer's receipts (`PROBES.md`); the mutants' from this order.
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`.
- **L56:** (a) tool slips go under Deviations: re-run and continue; (b) at most 3 repairs of your own scripts.
- **L58:** every CPU command runs with `CUDA_VISIBLE_DEVICES` empty.
- **L59:** the registration is this order's commit; the start record is the `SHIM-RUN` line of `logs/tv1r2_f2_r1.log`.
- **L64:** reads are this worktree, the review receipts, and production (read-only git).
- **L67:** exports and suite runs stay under `/tmp/tv1r2f2_*`, about 3 GB each; free at sealing 66 GB on `/`.
- **L74:** filter risk none (test plumbing; no memory-safety or fault-injection material).
- **L76:** the lead writes nothing in the writable set while you run.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check; each staged line uses it once.
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** list every gate, line and test that reads the changed files, and say whether each is re-run.
- **L125:** every staged step script checks the lease before importing the engine.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs G2 and G3 on git archive of the
  lead's commit.
- **All other lessons:** as answered in the F1 order and its amendments, unchanged.

## Done

Your final message is the report: each finding's fix with file:line, GJ's results per control on both trees verbatim,
G1 to G5 receipts, the staged lines with dry-run exits, deviations, prior art, the CHANGELOG entry, the patch path,
and every file written (`git status --porcelain -uall`, marked commit or scratch).
