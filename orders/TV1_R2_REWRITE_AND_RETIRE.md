# TV1 round 2: production tests stop reading uncommitted files (rewrite 26, move 16 to the lab), on current main (Codex; CPU; GPU lines staged)

Follows: TV1 round 1 (`orders/TV1_TRIAGE.md`, `e59a03804`, in `tensor_fork_apa_wt_tv1`; the lead's ruling
`artifacts/TV1_LEAD_RULING_R1.md` there makes its triage this round's plan)
ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2`
(branch `tv1r2`, from production main `7a21f68e`, at the commit carrying this order). Edits, builds and CPU runs are
AUTHORIZED, limited to:
- the test files that hold the IDs this round rewrites or moves (`tensor_cuda/tests/test_apa_sp*.py` and any file W0
  adds), changed only as R1 and R2 allow;
- new tracked helpers under `tensor_cuda/tests/support/tv1/`;
- new lab test files at the lab locations W0 records (next to their receipts under `artifacts/apa_sp*/`), each named
  `lab_test_<origin file stem>.py`;
- new `scripts/tv1r2_*.py`, everything under `artifacts/tv1r2/`, `logs/tv1r2_*`;
- the build directory `tensor_cuda/build-tv1r2/` and the module it installs into this worktree's package (see L128);
- scratch under `/tmp/tv1r2_*`. Point `TMPDIR` there for every command.

**Read-only:** engine sources (`tensor_cuda/src/`, `tensor_cuda/include/`, `tensor_cuda/tensor_cuda/`); every other
file here; `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1` (round 1's
`artifacts/tv1/TRIAGE.csv`, `TRIAGE.md` and `REPORT.md`); the production repository. Never walk `/`, `/mnt` or
`/mnt/Shared` recursively; search inside these roots.

## Why

Round 1 found production tests that read files git never tracks: old build manifests that load an old lab module from
`artifacts/*/build`, `registration.json` files under the `*.json` ignore rule, `*.before` snapshots, and recorded
grids. They pass only in the production folder, if at all. The build-bound ones test old lab binaries, not the current
engine. The promotion check of 11-20 hit the same class: `test_apa_spd1.py`'s registration tests fail on any clean
checkout.

Round 1's triage of 107 IDs (`TRIAGE.csv`, at production `0e1dea3`):
- 65 already-ok;
- 26 rewrite: 21 test an old lab build, 4 a recorded receipt, and 1 the current engine;
- 16 retire-to-lab: experiment history (source pins, before-bytes, frozen grids);
- 0 commit-input.

Main has moved to `7a21f68e` since then.

## Lead rulings (binding)

- **W0, re-take the triage on `7a21f68e`** (`artifacts/tv1r2/TRIAGE_R2.csv`).
  - For each of round 1's 107 IDs: present, changed or gone on main, and whether its class still holds. Cite
    file:line.
  - **Fresh census:** every test under `tensor_cuda/tests/` and `tc_signal/tests/` that reads a path which is
    untracked or git-ignored in a clean checkout of `7a21f68e`. Start from
    `git grep -l "artifacts/" 7a21f68e -- 'tensor_cuda/tests/*.py' 'tc_signal/tests/*.py'` (42 files), then confirm
    with W3's read audit.
  - Triage every new ID with round 1's columns and classes.
  - This table is the round's plan. Fix every `rewrite` and `retire-to-lab` row in it.
- **R1, rewrite.** A rewritten test imports the current engine from this worktree's build, and generates its cases and
  references in code or in a tracked helper under `tensor_cuda/tests/support/tv1/`. It keeps the property its name
  states:
  - a test of an old lab build becomes a test of the same property on the current engine;
  - a test that read a receipt generates the small registration or grid it needs.
  If the current engine does not have the property, that is a finding. Report it, with the failing assertion, and
  leave the test failing (it is now a valid test). Never weaken an assertion to pass.
- **R2, move to the lab.** A `retire-to-lab` test moves, never deletes. The test function is copied byte for byte (AST
  identical) into `lab_test_<stem>.py` at its lab location, with the imports it needs. It is then removed from its
  production test file. Nothing else in that file changes. The lab file is outside pytest's default collection from
  the repository root: show it with `pytest --collect-only`.
- **R3, accepted outcomes unchanged.** Every ID outside the rewrite and move set has the same outcome before and after
  (G3).

## Gates

- **G1, rewrites are valid tests** (`artifacts/tv1r2/MUTANTS.json`, written before any mutant runs). For each rewritten
  ID, a named mutant of the engine code or reference it checks makes it fail at a named assertion. Show that the
  killing test executes the mutated line. Run CPU-checkable mutants on CPU. Stage the others as GPU lines.
- **G2, no uncommitted reads.** Export the branch tree with your edits into `/tmp/tv1r2_clean/` (tracked files only:
  `git archive HEAD` plus your changed and new files). Run every rewritten ID's CPU part there under a read audit
  (a `sys.addaudithook` on `open`). No read reaches an untracked or ignored path, and nothing reads outside the
  exported tree except the Python and CUDA runtimes. Record the audit.
- **G3, no regression.** Production's test suite, per ID, Build B (main `7a21f68e`) against this tree, on CPU, and
  staged as GPU lines. Outcomes are identical except the intended changes, listed in
  `artifacts/tv1r2/INTENDED_CHANGES.json` before any after-run:
  - each rewritten ID, with old and new outcome and reason;
  - each moved ID, absent from the default suite and present in its lab file.
- **G4, moves are exact.** For each moved function, its AST in the lab file equals its AST at `7a21f68e`. Its ID is
  gone from the default collection. No file is deleted.
- **G5, scope.** Writes only in the writable set. No GPU use. No git writes, nothing deleted.

**Registered acceptance:** the seat's part passes when W0, G1's CPU mutants, G2, G3's CPU half, G4 and G5 pass, and
G1's and G3's GPU lines are staged and dry-run clean. The round is ACCEPTED when the lead's GPU lines pass. A
cross-model (Claude) review follows. Test changes reach production only through the infra flow with the owner's
approval.

## Mechanism & scope

- **Measures:** whether production's tests stop depending on files git does not track, with each rewritten test still
  testing a real property of the current engine, and history tests moved to the lab intact.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1/artifacts/TV1_LEAD_RULING_R1.md`,
  with round 1's `artifacts/tv1/TRIAGE.md` and `REPORT.md` there.
- **Exercises:** W0's IDs; the rewritten tests and their helpers; the moved functions; Build B and this tree's build;
  mutants; the clean export.
- **Does not cover:**
  - engine code changes of any kind;
  - tests outside `tensor_cuda/tests/` and `tc_signal/tests/`;
  - the TX3 branch-only test files (round 1's 16 IDs), which come with TX3;
  - promotion.
- **Required evidence:** `TRIAGE_R2.csv`; the diff; the build receipts with module sha256s; `MUTANTS.json` and
  `MUTANT_RESULTS.json`; the G2 audit; `INTENDED_CHANGES.json`; G3's CPU per-ID before and after; the G4 AST check; the
  staged GPU lines with their dry-run exits; `REPORT.md`.
- **Operand census:** W0's table (round 1's 107 IDs plus the fresh census).
- **Baseline isolation:** Build B (main `7a21f68e`) is the reference for G3; `7a21f68e`'s files are the reference for
  G4. Production is read-only.
- **Forbidden configuration:**
  - engine edits;
  - weakening an assertion;
  - deleting a test or file;
  - edits outside the writable set;
  - git writes;
  - GPU use.

## Seat and rules

Codex gpt-6.2-sol, xhigh effort.

**Rules:** read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is
immutable.
- No git writes (read-only git, including `git archive`, is allowed), no subagents, no background waits. Every command
  runs under a `timeout` (builds under 60 minutes, anything else under 30).
- **No deletes:** never `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete call. Leave and list.
- **No GPU:** every command runs with `CUDA_VISIBLE_DEVICES` empty. Never call `forge-gpu-run` except with
  `FORGE_GPU_DRY_RUN=1`. Never run `compute-sanitizer`.
- **Builds:** at most `-j4` under `nice -n 19`. CPU jobs run one at a time, each under its own `RLIMIT_AS` of at most
  8,000,000,000 bytes, started only with at least 12 GB MemAvailable. Never start a systemd scope.
- Stop below 40 GB free on `/mnt/ForgeRealm`.
- **Lean code:** no comment says what a section does or why it is correct. The why goes in your final message as a
  CHANGELOG entry (date, order id, what changed, the ruling); the lead appends it at merge.
- **Wall:** 8 hours. Your final message is the report; also write `artifacts/tv1r2/REPORT.md`.
- **Prior art:** follow `AGENTS.md`. Known: hermetic tests (Bazel's test sandboxing); mutation testing (DeMillo, Lipton
  and Sayward, 1978); Python's audit hooks (PEP 578). Write "no prior art known to me" where none applies.
- The remote is public: no personal names, no raw quotes, home paths as `$HOME/...`.

**Staged-line form:** `forge-gpu-run --min <seconds, at most 480> --max 540 --label tv1r2-<line> -- timeout <≤500>s
...`, one command per line in `artifacts/tv1r2/GPU_LINES.json`. Every step script runs
`forge-gpu-lease-check --require-held` before it imports the engine or any CUDA library, and refuses on a non-zero
exit. Each line writes under `artifacts/tv1r2/gpu/<line>/` and refuses to start if that directory exists.

## Registration checklist (order-lint)

- **L01:** the instruments are cmake, nvcc, pytest, python3 with NumPy, git (read-only) and `forge-gpu-run` (dry run).
  Run each with `--version` first.
- **L02:** GPU lines carry an explicit `--min`; each line's smoke is its dry run.
- **L03:** n/a (no share is gated).
- **L09:** clock files: none compared. G3 compares test outcomes per ID; G4 compares ASTs. Logs and timings are never
  compared.
- **L10:** n/a (no identity gate on outputs; G3 holds outcomes per ID).
- **L12:** the inherited gates are production's test suite per ID. Intended changes are listed before the after-run.
- **L16:** the cheapest pass would rewrite a test into one that asserts nothing, or move a test by deleting it. Excluded
  by G1 (each rewrite must fail on a named mutant) and G4 (the moved AST is identical and present).
- **L17:** n/a (no visual or experiential output).
- **L21:** `*.json` is git-ignored here; the lead force-adds the receipts after screening. This order is the
  registration, tracked under `orders/`.
- **L31:** n/a (no arm tests an alternative to an owner requirement).
- **L35:** W0 may fix cases. It may not drop a round 1 `rewrite` or `retire-to-lab` ID that still exists on main. If a
  rule cannot hold as written, stop and report RED.
- **L38:** existing tests change only as R1 and R2 allow, each listed in `INTENDED_CHANGES.json`.
- **L40:** pytest runs with `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/tv1r2_*`. The engine's
  `test_terrain_render.py` writes tracked `artifacts/wo*.ppm` files: restore them afterwards from git
  (`git show HEAD:<path>` into the file), or exclude that file and list it.
- **L41:** each mutant names its expected failing assertion in `MUTANTS.json`, written before it runs; show the killing
  test executes the mutated line.
- **L45:** each staged GPU line records `forge-gpu-run`'s exit, the inner `timeout` exit and the log's sha256. Exit 124
  is a timeout, never a pass.
- **L47:** the mutants' expected failures come from this order and `MUTANTS.json`, never from this round's runs.
- **L48:** every GPU line runs as written from the worktree root through the real `forge-gpu-run`. Drive each line's
  post-device code on constructed results first and list those steps. No trailing command masks a line's exit.
- **L56:** (a) tool slips go under Deviations: re-run and continue; (b) at most 3 repairs of your own scripts.
- **L58:** CPU commands run with `CUDA_VISIBLE_DEVICES` empty; no child overrides it.
- **L59:** the start record is the `SHIM-RUN` line of `logs/tv1r2_r1.log`.
- **L64:** reads are this worktree, round 1's worktree (its triage) and production (read-only git). The G2 audit
  records every path the rewritten tests read.
- **L65:** no deletes, in the leave-and-list form.
- **L67:** builds go to `tensor_cuda/build-tv1r2/`; the clean export goes to `/tmp/tv1r2_clean/`. Free space at
  sealing: 107 GB on `/mnt/ForgeRealm`. Stop below 40 GB.
- **L77:** every mutant can fail, and each is run (GPU ones as staged lines).
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check. Use it once per staged line.
- **L81:** round 1's classes are re-checked on `7a21f68e` (W0), not taken as given.
- **L82:** `git grep -l "artifacts/" 7a21f68e -- 'tensor_cuda/tests/*.py' 'tc_signal/tests/*.py'` gave 42 files at
  sealing; W0 starts there.
- **L99:** the lead's readings before sealing: all 11 files holding round 1's rewrite and retire IDs exist on main
  `7a21f68e` (`git cat-file -e`); `TRIAGE.csv` has 107 rows: 65 already-ok, 26 rewrite, 16 retire-to-lab. Re-run both
  first.
- **L103:** each staged GPU line refuses, before the lease, a module whose sha256 differs from its build receipt.
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** big jobs rlimit 8,000,000,000 bytes each, started with at least 12 GB MemAvailable; none needs systemd in
  the seat. L114 GPU: no RLIMIT_AS; lead scope `MemoryMax=12G`.
- **L117:** n/a (no gradient).
- **L118:** the consumers of the changed tests are the suite runs of G3 and any lead runner that lists test IDs; W0
  records the ID set before and after.
- **L119:** every write-once path a staged line creates is listed in `GPU_LINES.json`.
- **L125:** every staged line names its step script; `GPU_LINES.json` cites the file:line of its
  `forge-gpu-lease-check --require-held` call.
- **L128:** G3's runner installs Build B's and this tree's module (`tensor_cuda/tensor_cuda/_tensor_cuda*.so`) into
  this worktree's package in turn, temporarily written and restored; scope checked by sha256 after restore.

## Done

Your final message gives, verbatim:
- W0's counts per class, and every new ID;
- each rewritten ID with the property it tests and its killing mutant;
- each moved ID with its lab file;
- G1 to G5, each PASS, FAIL or STAGED;
- any property the current engine fails (R1);
- the CHANGELOG entry;
- the deviations;
- every file written.
