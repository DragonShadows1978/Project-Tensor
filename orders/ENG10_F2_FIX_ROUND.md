# ENG10-F2: the fix round after ENG10-REV2: stale-ticket refusal, the dlpack hold message, a symlinked snapshot root, the f1 verdict guard; one re-staged GPU plan

Follows: ENG10_F1_FIX_ROUND.md

**Dispatched 2026-12-26** on branch `eng10`, worktree `tensor_fork_apa_wt_eng10`, at `8d257f519` or later (the lead's
ledger commits go to another branch). No engine source changes; E's engine module stays the ENG10 build (sha256
`faafc5fc…`), S stays `b86f2807…`, B stays `b6785332…`.

## Why

ENG10-F1's blind confirm review (Gemini, `artifacts/eng10_rev2/REPORT.md` and `findings.json`) found three MINOR
defects and one NIT in the F1 diff. Real findings are fixed, never waived. Read those four findings first. The F1 GPU
lines have not run yet; this round re-stages them so one GPU session covers F1 and F2.

## The work

**G1 (REV2 F1, tooling).** `scripts/eng10_gpu_step.py:68-89`: `lead_ticket` accepts a `preflight.json` left by an
earlier launch of the same line (its directory already holds `launch.json` or `lease_started.json`), and a ticket from
a launch that reached the lease raises a traceback instead of the one-line refusal.
- **R-G1:** the step accepts only a ticket from a launch that has not yet reached the lease: its directory holds no
  `launch.json`, no `lease_started.json` and no result. Every refusal, these included, is the R-F2 one-line message
  with a non-zero exit, after the lease check and before any engine import. A run through `eng10_gpu_line.py run`
  behaves as before.

**G2 (REV2 F2, test validity).** `tensor_cuda/tests/test_dlpack.py:586,596`: `_SUBPROC_TIMEOUT` equals `HOLD_LIMIT_S`
(both 60 s), so a stuck hold fails as `subprocess.TimeoutExpired` before the hold prints its own message.
- **R-G2:** every subprocess that runs a held script waits strictly longer than the hold limit plus the script's other
  bounded steps, so a stuck hold fails with its `HOLD LIMIT` message (R-X1). Timeouts only rise; no hold limit falls
  and no assertion changes.

**G3 (REV2 F3, test validity).** `tensor_cuda/tests/test_eng1.py:844-845`: `_e6_files` calls `target.is_dir()` and
`os.walk(target)`, which follow a snapshot root that is itself a symlink.
- **R-G3:** a root that is a symlink (live or dangling) is recorded as a link from `os.lstat` and `os.readlink` and
  never followed, under the same record shape as R-F3. Regular roots and every existing record are unchanged; the
  `.git` equality row still passes.

**G4 (REV2 F4, NIT; one fix, no re-review).** `scripts/eng10_gpu_verdict.py:300`: `f1_main` reads each receipt without
`main()`'s guard (`:325-329`) and skips `main()`'s comparison with an existing verdict (`:352-354`).
- **R-G4:** the F1 and F2 verdicts record a malformed receipt as INVALID (and write their check file), and compare a
  re-run against an existing verdict file as `main()` does.

**Out of this round:** engine source; the ENG10 and F1 gates already passed; `test_fix2` and `test_fix8`
(FIX-WINDOW-REST, registered separately); W1B-DEFAULT-SKIP; every item not named here.

## Gates (registered here, before any after-run)

- **K0:** re-locate every cite above at your start commit; census the readers of each changed function and constant
  (L118): `lead_ticket`, `_SUBPROC_TIMEOUT` and `HOLD_LIMIT_S` in `test_dlpack.py`, `_e6_files`/`e6_snapshot`,
  `f1_main`. `artifacts/eng10_f2/K0.json`.
- **K1 (G1):** CPU rows with the stand-in lease check first on `PATH` and a `tensor_cuda` that raises on import, as F1's
  H1: a ticket whose directory holds `launch.json`; one holding `lease_started.json`; one holding a result. Each exits
  non-zero with the one-line message, no traceback, and the poisoned import never ran. A fresh launcher ticket is still
  accepted (the F1 launcher-route row, re-run).
- **K2 (G2):** a CPU row runs one of `test_dlpack.py`'s held scripts with a condition that never becomes true (in a copy
  under scratch, or through a test-only switch that the committed tests never set) under the committed timeouts; the
  runner fails with the `HOLD LIMIT` message, not `TimeoutExpired`. A static row lists every `subprocess` timeout that
  guards a held script and its margin over the hold limit.
- **K3 (G3):** rows on temporary trees: a root that is a symlink to an outside directory, and a dangling root symlink;
  each gives a link record and no outside content. Every F1 H2 row and the `.git` equality row still pass.
- **K4 (G4):** verdict fixture rows: a malformed receipt gives INVALID with a check file written; a re-run against an
  existing verdict file that disagrees is refused. Every F1 fixture row still gives its recorded verdict.
- **K5 (CPU suite, changed files):** the changed test files from a clean git archive of your tip, per test ID against
  F1's H5 receipts: differences only in IDs you changed or added, each listed in `artifacts/eng10_f2/EXPECTED_CHANGES.json`
  before the first after-run.
- **K6 (GPU lines, staged for the lead):** see "GPU lines". Each line is dry-run through `forge-gpu-run` with
  `FORGE_GPU_DRY_RUN=1` to rc 78; host proof, lease side, name check and verdict fixtures as F1 did them.
- **K7:** write and scope audit. `git status --porcelain --ignored` lists only the writable set.

## Mutants

Each prints `ENG10F2_MUTANT_LINE <id>` on stderr when its mutated line runs (L41). Mutants live only in copies under
scratch, never in the committed files.

| Mutant | Killing assertion |
|---|---|
| mG1: the R-G1 directory check removed | K1 `launch.json` row: the stale ticket is accepted |
| mG2: the dlpack subprocess timeout set back to the hold limit | K2 row: `TimeoutExpired` in place of `HOLD LIMIT` |
| mG3: the root followed (`is_dir()` and `os.walk` on the root restored) | K3 outside-directory row |
| mG4: the malformed-receipt guard removed | K4 malformed row: no check file, or a traceback |

## GPU lines

The seat stages them and the lead runs them in a block GraftRepositoryMemory has reserved. Re-stage the eight F1 lines
as an F2 plan (names `f2_*`, same parts, same bars as F1's "GPU lines" section, same budgets `--min 480 --max 540
--margin 60`, inner `timeout` 460 s, `nice -n 19`) over a new E suite export of your tip, with verdict
`python3 -B -P scripts/eng10_gpu_verdict.py f2`. The F1 plan and its receipts stay as they are (F1's plan is
superseded, not edited). B's export is unchanged.

**Where the new export goes:** under `/mnt/ForgeRealm/tmp/eng10f2/` (the shared NVMe scratch), never a new copy under
`/tmp`, and no tar kept once unpacked. Line scratch and tickets stay where the staging writes them today. If the
staging hard-codes the export root, make the root a parameter of the F2 staging; ENG10's and F1's paths keep working.

## Mechanism & scope

- **Measures:** (i) whether the step refuses every ticket from a launch that already reached or passed the lease, in
  one line, before any engine import; (ii) whether a stuck dlpack hold fails with its own message; (iii) whether the E6
  snapshot never follows a symlinked root; (iv) whether the F1 and F2 verdicts handle a malformed receipt.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_rev2/REPORT.md`
- **Exercises:** CPU rows on temporary trees, mutant copies under scratch, CPU suite runs from a clean git archive of the
  tip, and staged GPU lines run by the lead.
- **Does not cover:** engine source and its gates; timing bars; the out-of-round items above.
- **Operand census:** the four changed sites and their readers (K0).
- **Baseline isolation:** B is ENG10's B; E's engine module is ENG10's E build; tests and scripts come from a clean git
  archive of your tip, never the live worktree.
- **Required evidence:** under `artifacts/eng10_f2/`: K0 to K7 receipts, the mutant table with killing rows,
  `EXPECTED_CHANGES.json`, the F2 `GPU_LINES.json` and its dry-run receipts.
- **Forbidden configuration:** GPU work by the seat; engine source edits; weakening or removing any assertion; git
  writes; deletes.

## Done when

All of these hold, each with its receipt under `artifacts/eng10_f2/`:
1. K0 to K5 PASS, and every mutant killed.
2. The eight F2 lines are staged and each dry run exits 78.
3. K7 passes.

**Stop then.** Write the report and end. Never edit: engine source, ENG10's or F1's receipts (`artifacts/eng10/`,
`artifacts/eng10_f1/`), fixtures, goldens, this order, any `CHANGELOG.md`, anything under `docs/`.

**Time limit (a budget, not a rail):** stop after 2 hours 30 minutes from launch and report what is done and what is
left. The GPU block starts when the card frees, expected in about two and a half hours; finishing the staging first
matters more than polish.

## Where to work

**Seat:** Claude `opus56-high` (Agent seat). Not Codex: `tensor_cuda/tests/test_dlpack.py` builds DLPack capsules by
hand through `ctypes` and preloads shims, which stops Codex seats (L74).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10`
(branch `eng10`). Edits are AUTHORIZED in:
- `scripts/eng10_gpu_step.py` (R-G1 only), `scripts/eng10_gpu_verdict.py` (R-G4 and the F2 verdict only),
  `scripts/eng10_gpu_line.py`, `scripts/eng10_suite.py`, `scripts/eng10_common.py` and `scripts/eng10f1_stage.py`
  (the F2 plan, export root and staging only), new `scripts/eng10f2_*.py`;
- `tensor_cuda/tests/test_dlpack.py` (R-G2 only), `tensor_cuda/tests/test_eng1.py` (R-G3 only),
  `tensor_cuda/tests/test_eng10f1_tools.py` and `tensor_cuda/tests/test_eng10_verdict_import.py` (rows and imports for
  this round only), new `tensor_cuda/tests/test_eng10f2_*.py`;
- `artifacts/eng10_f2/`;
- scratch and mutant copies under `/tmp/eng10f2_*` (small files only; point `TMPDIR` there);
- the F2 suite export under `/mnt/ForgeRealm/tmp/eng10f2/`;
- new line scratch entries under `/tmp/eng10_run/` that the staging writes for dry runs. ENG10's and F1's existing
  entries there are read-only.

**Read-only:** everything else here, including `artifacts/eng10/` and `artifacts/eng10_f1/`; every other worktree; the
production repository; the consumer roots.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:** no personal names; home paths as `os.path.expanduser('~/…')` or `$HOME/…`; other projects'
  code cited as file:line, never copied into receipts.
- No git writes (read-only git and `git archive` to a file under scratch are allowed). No subagents. No background
  waits. Every command under 30 minutes, with `timeout`.
- **The machine is loaded.** One suite at a time; any job over 1 GB runs inside
  `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue` and starts only with `MemAvailable` at least
  12 GB.
- **GPU:** none. CPU work runs with `CUDA_VISIBLE_DEVICES=99`, except where a test sets the variable itself. Never run
  `compute-sanitizer`. Mutant runs that may crash a child set `ulimit -c 0` first (no core files).
- **Disk:** stop below 40 GB free on `/` or below 10 GB free on `/mnt/ForgeRealm/tmp`.
- **No deletes** (`delete-me` only, outside `/tmp` and `/mnt/ForgeRealm/tmp`). Never kill a process you did not start.
  Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Lean code:** no comment says what code does or why it is correct; docstrings one line at most. The why goes in the
  CHANGELOG entry in your final report.
- **Your final message is the report** (the lead files it at `artifacts/eng10_f2/REPORT.md`).
- **Prior Art Directive:** as in AGENTS.md (code-site citation, report heading).

## Registration checklist (order-lint)

- **L01:** python3, pytest and `forge-gpu-run` (`--status` with `FORGE_GPU_RUN_LOG` in scratch): `--version` or the
  status call and a no-op each.
- **L02:** every staged GPU line is dry-run through `forge-gpu-run` to rc 78 before the report.
- **L05:** n/a. No attribution claim.
- **L08:** copies: mutant copies of the four changed files are copied byte for byte, then every changed line listed with
  sha256 before and after.
- **L09:** clock files none: K5 compares outcomes per test ID; K3 compares snapshot entries, no clock field.
- **L16:** cheapest passes: deleting the stale `preflight.json` in place of refusing it (forbidden: no deletes; K1 rows
  use tickets the seat builds in scratch); lowering the hold limit in place of raising the timeout (R-G2 forbids it;
  K2's static row lists both values); skipping a symlinked root (K3 needs a link record, mG3); catching every exception
  in the verdict (K4 needs INVALID plus a check file, mG4).
- **L19:** K1 to K4 rows record the observed message, exit code and file listing per row, not only a pass flag.
- **L20:** n/a. No parameter is calibrated.
- **L21:** write as if public, as stated.
- **L40:** pytest uses `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/eng10f2_*`. Do not run
  `test_terrain_render.py` directly.
- **L41:** markers as in the mutant table.
- **L46:** n/a. No `/tmp` confinement fix.
- **L55:** the instances are in `artifacts/eng10_rev2/findings.json`; K0 re-shows each at your start commit.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your own
  scripts is repaired at most 3 times, each recorded.
- **L58:** CPU work runs with `CUDA_VISIBLE_DEVICES=99` except where a test sets it; K0 lists the
  `CUDA_VISIBLE_DEVICES` lines in the two changed test files.
- **L65:** no deletes, as stated.
- **L67:** scratch under `/tmp/eng10f2_*` (small); the export under `/mnt/ForgeRealm/tmp/eng10f2/` (about 2 GB; 28 GB
  free there at sealing, 57 GB free on `/`, 2026-12-26); receipts under 20 MB. Stop lines as under Rules.
- **L81:** source records: REV2's findings carry file:line, producing path and evidence per finding.
- **L82:** the writable set above; the write list in the report comes from an observed `git status --ignored`.
- **L99:** cites are from REV2 and the lead's read at `8d257f519`; K0 re-locates them.
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** Claude seat; jobs over 1 GB run in their own `systemd-run --user --scope -p MemoryMax=12G` scope. L114 GPU:
  no RLIMIT_AS; the lead runs the lines through `forge-gpu-run`; peak host bytes per line recorded in each `RESULT.json`.
- **L117:** n/a. No gradient consumer is named.
- **L118:** consumers of the changed checks and tests: `lead_ticket` (the step's `main`, F1's launcher-route row);
  `_SUBPROC_TIMEOUT` (every `subprocess.run` in `test_dlpack.py` that uses it); `_e6_files`/`e6_snapshot` (the E6 tests
  in `test_eng1.py`, F1's H2 rows); `f1_main` (the verdict CLI and F1's fixtures). K0 greps `scripts/`,
  `tensor_cuda/tests/`, `tc_signal/tests/` and lists every reader.
- **L124:** timing assertions `grep -n -E "perf_counter|monotonic|time\.time\(\)|sleep\(|timeout=" tensor_cuda/tests/test_dlpack.py tensor_cuda/tests/test_eng1.py`
  -> n lines (K0 records the count and the lines in `artifacts/eng10_f2/L124_CENSUS.txt`); BASE load about 18 to 30,
  niceness 19 on every lane; rule re-run 3 per class, lanes every suite lane, GPU included: an unchanged ID that
  differs between B and E (the terrain-parent pair) re-runs alone up to 3 pairs, first agreeing pair accepted, original
  outcomes kept; a changed file is not compared B against E, and E must pass every run of it.
- **L125:** each staged line's step script runs `forge-gpu-lease-check --require-held` as its first statement, before
  it imports the engine or any CUDA library; R-G1's checks come after it.
- **L127:** Agent seat: the final message is the report; the lead files it.
- **L128:** n/a (no arm-swapping runner).
- **L160:** new files listed by the seat (`git status --porcelain -uall`); the lead re-runs K5 collection on a git
  archive of the lead's commit.
- **L163:** scripts the seat writes or edits print paths via absolute `os.path.abspath` strings (never
  `Path.relative_to(ROOT)`); static root guard: none in Project-Tensor; K5 clean-archive run companion -> seat.
- **L164:** floors guard each job over 1 GB; on a miss wait 20 min in 60-second steps, then STOP and report.
- **L170:** n/a (no timing line in this round).
- **L175:** proceed rule: lead-run cases are the eight GPU lines; a finding that only moves a case to the lead is
  recorded with its id and a static witness in `artifacts/eng10_f2/LEAD_RUN_ADDED.json` and the seat continues; it stops
  only for a CPU gate FAIL that 3 repairs do not fix, a floor miss, or the time limit.
- **L183:** n/a (no relative time bar in this round).
- **L189:** clean-export run `artifacts/eng10_f2/K5_CLEAN_EXPORT.json` (the changed test files run from a git archive of
  the tip as well as in the worktree); inputs: tracked files only / the ENG10 E and S modules / skip-when-absent none
  expected (any you add is listed by file:line).
- **L191:** fixture run `artifacts/eng10_f2/VERDICT_FIXTURES.json` (F1's row shapes plus K4's); name check
  `artifacts/eng10_f2/NAME_CHECK.txt` (every script and path in the F2 `GPU_LINES.json` exists in the F2 export);
  import test `tensor_cuda/tests/test_eng10_verdict_import.py::test_import` (extended to any new `scripts/eng10f2_*.py`).
- **L25:** n/a. No bitwise row; outcomes per test ID only.
- **L30:** n/a. No hash-match baseline clause.
- **L36:** n/a. No timing bar.
- **L48:** every staged GPU line is run by its dry-run gate exactly as written (same script, same argv, plain subprocess
  from the stated cwd).
- **L64:** the suites may import and run any file; the seat may read every file it edits.
- **L74:** n/a for this seat (Claude). The reason it is not a Codex seat is stated under "Where to work".
- **L75:** no file is moved or renamed.
- **L79:** CPU dry runs of staged lines stop before the lease through `FORGE_GPU_DRY_RUN=1` in the environment of the
  `forge-gpu-run` call (rc 78); no line is run any other way on the CPU.
  - L79 budget: every staged line has --min 480 <= --max 540 - margin 60, and its dry-run budget 540 >= min.
  - L79 (run time): each line --min 480 >= its run of 162 to 278 s (ENG10 lead-run receipts
    `artifacts/eng10/gpu/g7_E_{signal2,signal3,dlpack,terrain_parent}/RESULT.json`); retry on 75: only a line with no
    `RESULT.json` under `artifacts/eng10_f2/gpu/<line>/`.
  - L79 (host proof): 8 steps x 1 suite part each prepared on the CPU build at the parts' real targets (collection of
    each part from the F2 export with `CUDA_VISIBLE_DEVICES=99`) -> `artifacts/eng10_f2/HOST_PROOF.json`.
  - L79 (lease side): 8 lease-side paths run from the sealed argv with the device nodes absent (bubblewrap, as F1's
    `LEASE_SIDE.json`) -> `artifacts/eng10_f2/LEASE_SIDE.json`; if bubblewrap cannot start, the receipt records that as
    the first unmet need (L48).
- **L196:** clones: 1 at once x 1.95 GB (`du -sb /tmp/eng10_run/suite_E_r2` = 1,944,781,460 bytes) on
  `/mnt/ForgeRealm/tmp` (FR-TMP, under `eng10f2/`); free at dispatch 28 GB, stop 10 GB; cleared after the lead's F2 GPU
  lines (the tar is dropped right after unpack; the export stays for the lines). Mutant copies are single files.
- **L197:** ports: none; ruled functions: `lead_ticket`: grep `grep -rn "lead_ticket" scripts tensor_cuda/tests` -> 4
  hits (definition, the step's `main`, and F1's mF2 mutant text in `scripts/eng10f1_mutants.py:31-32`); the step's `main` kept by keeping `lead_ticket`'s return shape.
  `_e6_files`/`e6_snapshot`: grep `grep -rn "e6_snapshot\|_e6_files" scripts tensor_cuda/tests tc_signal/tests tests`
  -> 4 files (`test_eng1.py`; `scripts/eng10_cpu.py`, a test ID name; F1's `eng10f1_mutants.py` and `eng10f1_stage.py`, mutant and fixture tools); its E6 tests kept by keeping both names and return shapes for regular files and links.
  `f1_main`: grep `grep -rn "f1_main" scripts tensor_cuda/tests` -> 4 hits (definition, the verdict CLI at `:361`, F1's fixture tool `eng10f1_stage.py:290,292`); kept by
  keeping its argv and exit codes; else K0 lists any further hit and the seat keeps it working inside the writable set;
  a hit that needs a file outside it is a STOP and report.
- **L44:** K1 to K4 row verdicts are recomputed by a validator from the per-row records persisted in the same receipt;
  a fixture where a stored summary disagrees with its rows is refused (in `VERDICT_FIXTURES.json`).
- **L103:** each staged line refuses, before any lease, a module whose sha256 differs from the F2 export's record (E
  `faafc5fc…`, S `b86f2807…`, B `b6785332…`).

## Done

Your final message gives:
- per finding: what changed (file:line), each gate's verdict with its receipt path, and the mutant table with killing
  rows;
- the K0 censuses;
- the staged GPU lines, the F2 plan sha256 and the dry-run exits;
- deviations;
- every file written;
- the CHANGELOG entries;
- a "Prior art" heading.
