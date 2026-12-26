# ENG10-F4: the three REV3 findings (exact count boundaries, one count rule, no walk through a linked snapshot root); one re-staged GPU plan

Follows: ENG10_F3_FIX_ROUND.md
ID reuse: the ENG10 engine round and its fix rounds share the round's ID by design

**Dispatched 2026-12-26** on branch `eng10`, worktree `tensor_fork_apa_wt_eng10`, at the commit of this order or later.
The lead's ledger commits go to another branch. There are no engine source changes. E's engine module stays the ENG10
build (sha256 `faafc5fc…`), S stays `b86f2807…` and B stays `b6785332…`.

## Why

ENG10-REV3 (Gemini, a blind confirm of the F2 and F3 diff; `artifacts/eng10_rev3/REPORT.md` and `findings.json`) found
0 blocking, 0 major and 3 minor defects. None is reachable by the suite's own parameters (0.1, 5.5 and 12.0 s). Each is
a real defect in a test helper, and this round fixes each one once. Under the house review-loop rule
(hardening once), there is no further hardening round after this one.

- **REV3 F1:** `_check_diag_lines` compares `Decimal` due times with the binary float callback length:
  `want = sum(d < callback_s for d in due)` at `tc_signal/tests/test_fix5_findings.py:277` and
  `tensor_cuda/tests/test_dlpack.py:1307`. `Decimal('10.8') < 10.8` is True, so a due time equal to the callback
  length is counted when the float rounds upward (10.4, 10.8).
- **REV3 F2:** the count fixed before the run uses a different rule:
  - `want = 0 if s < 5.0 else 1 if s < 10.0 else 2`, at `test_fix5_findings.py:282` and `test_dlpack.py:1313`;
  - that count goes to the held script as `LINES` (`test_dlpack.py:1153,1189`) and is asserted against
    `shutdown_diagnostics` (`:1328`);
  - the no-line branch is `if deleter_s > res["knob_s"]` (`:1326`).
  This rule disagrees with the helper at exactly 5.0 and 10.0 s, and from 20 s up, where it stops at 2.
- **REV3 F3:** `e6_snapshot(target)` for a subpath under `artifacts/eng1/` records the outer root as a link when it
  is one (`tensor_cuda/tests/test_eng1.py:843-844`). But it then calls `_e6_files(target, False)` (`:868`), which
  walks the subpath through that linked root into the link's target.

## The work

- **R-I1 (F1, both files):** the helper compares due times and the callback length exactly, in decimal. The callback
  length enters as the decimal of its literal: `Decimal(repr(callback_s))`, or the string the test passes. No due time
  equal to the callback length is counted. Nothing else in the helper changes.
- **R-I2 (F2, both files):** one rule gives the expected count in every place it is used: before the run (`want`, and
  `LINES` for the held script), after the run (`shutdown_diagnostics` in `test_dlpack.py`), and the choice of the
  no-line branch.
  - The rule is the number of nominal due times strictly before the callback length. The nominal due times are 5.0 s
    and each later one twice the one before (5.0, 10.0, 20.0, …, with no cap), compared exactly in decimal as in R-I1.
  - The no-line branch is taken exactly when that count is 0.
  - The helper's per-line check against the printed values (R-H1) is unchanged. On an on-time sequence, its count and
    the rule's count agree at every callback length.
  - Write the rule once per file, as one function both places call.
- **R-I3 (F3):** `e6_snapshot` never walks through a symbolic link anywhere on the path from `outer` to `target`.
  - If `outer`, or any directory between `outer` and `target`, is a link, that path component is recorded as a link
    from `os.lstat` and `os.readlink`, and the snapshot does not walk past it.
  - Regular trees are recorded exactly as before.
  - The existing E6 rows and their parameter IDs stay as they are.

**Out of this round:** engine source; the schedule; the 0.5 s bound; the suite's parameters (R-H2 moved none, and none
moves here); FIX-WINDOW-REST; W1B-DEFAULT-SKIP; every item not named here.

## Gates (registered here, before any after-run)

- **K0:**
  - Re-locate every cite above at your start commit.
  - Census the readers (L118) of `_check_diag_lines`, `_census`, the `want` and `LINES` values, `e6_snapshot` and
    `_e6_files`. Search `tc_signal/tests`, `tensor_cuda/tests` and `scripts/`, plus the F3 suite group files under
    `artifacts/eng10_f3/suite/`.
  - Record the L124 timing census.
  - Receipt: `artifacts/eng10_f4/K0.json`.
- **K1 (R-I1):** helper rows on each file's helper alone. Each row records the input, the callback length and the
  outcome.
  - These pass: `['5.4']` at 10.8; `['5.2']` at 10.4; `['5.0']` at 10.0.
  - These fail: `['5.4', '10.8']` at 10.8; `['5.2', '10.4']` at 10.4.
  - F3's K1 rows (`artifacts/eng10_f3/K1.json`) all give their recorded outcomes again.
- **K2 (R-I2):** rule rows for each file. At callback lengths 0.1, 4.99, 5.0, 5.01, 5.5, 9.99, 10.0, 10.01, 12.0,
  19.99, 20.0, 20.01 and 45.0, record:
  - the rule's count;
  - the `LINES` value the test would pass;
  - the branch taken;
  - the helper's count on the nominal on-time sequence for that length.
  All four must agree at every length, for example 0 at 5.0, 1 at 10.0, 2 at 20.0 and 4 at 45.0. Each row is a static
  call of the shared function and the helper; no subprocess runs.
- **K3 (R-I3):** snapshot rows on temporary trees:
  - `artifacts` is a link to an outside directory holding `eng1/sub`, and the snapshot target is
    `artifacts/eng1/sub`;
  - `artifacts/eng1` is a link to an outside directory holding `sub`;
  - each of those links is dangling.
  In each case no file of the outside directory is read (record the reads, for example by making the outside tree
  unreadable), and the link is recorded. F2's K3 rows and the five existing E6 tests pass unchanged.
- **K4 (CPU suite, changed files):** the changed test files from a clean git archive of your tip, per test ID against
  F3's K4 receipts. Differences are allowed only in IDs you add, and each is listed in
  `artifacts/eng10_f4/EXPECTED_CHANGES.json` before the first after-run.
- **K5 (GPU lines, staged for the lead):** see "GPU lines". Each line is dry-run through `forge-gpu-run` with
  `FORGE_GPU_DRY_RUN=1` to rc 78, with host proof, lease side, name check and verdict fixtures done as F3 did them.
- **K6:** write and scope audit. `git status --porcelain --ignored` lists only the writable set.

## Mutants

Each prints `ENG10F4_MUTANT_LINE <id>` on stderr when its mutated line runs (L41). Mutants live only in copies under
scratch, never in the committed files. mI1 and mI2 apply to both files' copies; each file's copy must be killed.

| Mutant | Killing assertion |
|---|---|
| mI1: the float comparison restored (`d < callback_s` with a float) | K1 `['5.4']` at 10.8 row fails |
| mI2: the old count `0 if s < 5.0 else 1 if s < 10.0 else 2` restored before the run | K2 rows at 5.0, 10.0 and 45.0 disagree |
| mI3: the snapshot walks `target` without checking the components between `outer` and `target` | K3 linked-`artifacts` row reads the outside tree |

## GPU lines

The seat stages them and the lead runs them in a block GraftRepositoryMemory agrees to. Re-stage the eight F3 lines as
an F4 plan over a new E suite export of your tip:
- names `f4_*`, with the same parts and the same bars as F3;
- verdict `python3 -B -P scripts/eng10_gpu_verdict.py f4`;
- budgets `--min 540 --max 600 --margin 60`, with an inner `timeout` of 520 s and `nice -n 19`. F3's longest line
  (DLPack r2) ran 321 s.

F3's plan and receipts stay as they are. B's export is unchanged.

**Where the new export goes:** under `/mnt/ForgeRealm/tmp/eng10f4/`. Make no new copy under `/tmp`, and keep no tar
once it is unpacked.

## Mechanism & scope

- **Measures:** whether the two exit-wait checks count exactly at every callback length, with one rule before and after
  the run, and whether the E6 snapshot never follows a link on its path.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_rev3/REPORT.md`
- **Exercises:** the helper and rule rows; snapshot rows on temporary trees; mutant copies under scratch; CPU suite
  runs from a clean git archive of the tip; staged GPU lines run by the lead.
- **Does not cover:** engine source; the schedule; the bound; the suite's parameters; the out-of-round items above.
- **Operand census:** the helpers, the count rule, the snapshot functions and their readers (K0).
- **Baseline isolation:** B is ENG10's B. E's engine module is ENG10's E build. Tests and scripts come from a clean git
  archive of your tip, never the live worktree.
- **Required evidence:** under `artifacts/eng10_f4/`: the K0 to K6 receipts, the mutant table with killing rows,
  `EXPECTED_CHANGES.json`, the F4 `GPU_LINES.json` and its dry-run receipts.
- **Forbidden configuration:**
  - GPU work by the seat;
  - engine source edits;
  - widening the 0.5 s bound, moving a parameter, or removing or weakening any other assertion;
  - git writes;
  - deletes.

## Done when

All of these hold, each with its receipt under `artifacts/eng10_f4/`:
1. K0 to K4 PASS, and every mutant is killed (in both files for mI1 and mI2).
2. The eight F4 lines are staged and each dry run exits 78.
3. K6 passes.

**Stop then.** Write the report and end. Never edit:
- engine source;
- earlier rounds' receipts (`artifacts/eng10/`, `artifacts/eng10_f1/` to `artifacts/eng10_f3/`, `artifacts/eng10_rev*/`);
- fixtures or goldens;
- this order;
- any `CHANGELOG.md`, or anything under `docs/`.

**Time limit (a budget, not a rail):** stop 2 hours after launch and report what is done and what is left.

## Where to work

**Seat:** Claude `opus56-high` (Agent seat). Not Codex: `tensor_cuda/tests/test_dlpack.py` builds DLPack capsules by
hand through `ctypes` and preloads shims, which stops Codex seats (L74).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10`
(branch `eng10`). Edits are AUTHORIZED in:
- `tc_signal/tests/test_fix5_findings.py` and `tensor_cuda/tests/test_dlpack.py`: R-I1 and R-I2 only;
- `tensor_cuda/tests/test_eng1.py`: R-I3 and its new rows only;
- `scripts/eng10_gpu_verdict.py`: the F4 verdict only;
- `scripts/eng10_gpu_line.py`, `scripts/eng10_suite.py`, `scripts/eng10_common.py` and `scripts/eng10f3_stage.py`:
  the F4 plan, export root and staging only;
- new `scripts/eng10f4_*.py`;
- `tensor_cuda/tests/test_eng10f3_diag.py` and `tensor_cuda/tests/test_eng10_verdict_import.py`: rows and imports for
  this round only;
- new `tensor_cuda/tests/test_eng10f4_*.py`;
- `artifacts/eng10_f4/`;
- scratch, mutant copies and the F4 suite export under `/mnt/ForgeRealm/tmp/eng10f4/`. Point `TMPDIR` there.
- new line scratch entries under `/tmp/eng10_run/` that the staging writes for dry runs. Existing entries there are
  read-only.

**Read-only:** everything else here; every other worktree; the production repository.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:**
  - no personal names;
  - home paths as `os.path.expanduser('~/…')` or `$HOME/…`;
  - other projects' code cited as file:line, never copied into receipts.
- No git writes. Read-only git is allowed, and so is `git archive` to a file under scratch. No subagents. No background
  waits. Every command runs under 30 minutes, with `timeout`.
- **The machine is loaded** (load about 35 on 12 CPUs at sealing, and a Codex seat runs in another worktree). Run one
  suite at a time.
  - Any job over 1 GB runs inside `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue`.
  - Start such a job only with `MemAvailable` at least 12 GB.
- **GPU:** none.
  - CPU work runs with `CUDA_VISIBLE_DEVICES=99`, except where a test sets the variable itself.
  - Never run `compute-sanitizer`.
  - Mutant runs that may crash a child set `ulimit -c 0` first (no core files).
- **Disk:** stop below 40 GB free on `/`, or below 10 GB free on `/mnt/ForgeRealm/tmp`.
- **No deletes:** use `delete-me` only, except under `/tmp` and `/mnt/ForgeRealm/tmp`. Never kill a process you did
  not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Lean code:** no comment says what code does or why it is correct; docstrings one line at most. The why goes in the
  CHANGELOG entry in your final report.
- **Your final message is the report.** The lead files it at `artifacts/eng10_f4/REPORT.md`.
- **Prior Art Directive:** as in AGENTS.md (code-site citation, report heading).

## Registration checklist (order-lint)

- **L01:** python3, pytest and `forge-gpu-run` (`--status` with `FORGE_GPU_RUN_LOG` in scratch): `--version` or the
  status call, and a no-op each.
- **L02:** every staged GPU line is dry-run through `forge-gpu-run` to rc 78 before the report.
- **L05:** n/a. No attribution claim.
- **L08:** copies: mutant copies of the changed test files are copied byte for byte, then every changed line is listed
  with sha256 before and after.
- **L09:** clock files none: K4 compares outcomes per test ID; K1 to K3 compare row outcomes, with no clock field.
- **L16:** cheapest passes, and what excludes each:
  - a fix that converts only the comparison in one file: K1 per file, mI1 per file;
  - a rule fixed after the run but not before it: K2's `LINES` column, mI2;
  - a check on `outer` alone, without the components between: K3's linked-`eng1` row;
  - skipping the boundary rows: they are registered here.
- **L19:** K1 to K3 rows record the observed input, outcome and message per row, not only a pass flag.
- **L20:** n/a. No parameter is picked from data.
- **L21:** write as if public, as stated.
- **L40:** pytest uses `-p no:cacheprovider`, with `--basetemp` and `TMPDIR` under `/mnt/ForgeRealm/tmp/eng10f4/`. Do
  not run `test_terrain_render.py` directly.
- **L41:** markers as in the mutant table.
- **L46:** n/a. No `/tmp` confinement fix.
- **L55:** the instances are REV3's three findings with their producing calls (`artifacts/eng10_rev3/findings.json`).
  K0 re-shows each at your start commit.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your own
  scripts is repaired at most 3 times, each recorded.
- **L58:** CPU work runs with `CUDA_VISIBLE_DEVICES=99` except where a test sets it. K0 lists the
  `CUDA_VISIBLE_DEVICES` lines in the changed test files.
- **L65:** no deletes, as stated.
- **L67:** scratch and the export under `/mnt/ForgeRealm/tmp/eng10f4/` (export about 2 GB; 23 GB free there and 63 GB
  free on `/` at sealing). Receipts stay under 20 MB. Stop lines as under Rules.
- **L81:** source records: REV3's findings record each producing call and its outcome (file:line, inputs and the
  observed comparison result).
- **L82:** the writable set above. The write list in the report comes from an observed `git status --ignored`.
- **L99:** the cites are the lead's read at `13c6395a7`; K0 re-locates them.
- **L109:** helpers run as `python3 -B -P`. None shares a standard-library module name.
- **L114:** Claude seat. Jobs over 1 GB run in their own `systemd-run --user --scope -p MemoryMax=12G` scope. L114 GPU:
  no RLIMIT_AS; the lead runs the lines through `forge-gpu-run`; peak host bytes per line are recorded in each
  `RESULT.json` (F3's lines peaked at 0.48 to 1.14 GB).
- **L117:** n/a. No gradient consumer is named.
- **L118:** consumers of the changed helpers come from the K0 census, which includes:
  - `_census`'s callers (`test_fix5_findings.py:310,321,330,335,343`);
  - the `test_dlpack.py` test and its held script (`:1153,1189`);
  - `e6_snapshot`'s readers in `test_eng1.py` and in `scripts/eng10f1_mutants.py`, `eng10f1_stage.py` and
    `eng10f2_stage.py`.
  K0 lists every reader.
- **L124:** timing assertions: K0 records the census lines in `artifacts/eng10_f4/L124_CENSUS.txt`. The BASE load is
  about 35. The rule is F3's: an unchanged ID that differs between B and E (the terrain-parent pair) re-runs alone up
  to 3 pairs, the first agreeing pair is accepted, and the original outcomes are kept. A changed file is not compared B
  against E, and E must pass every run of it.
- **L125:** each staged line's step script runs `forge-gpu-lease-check --require-held` as its first statement, before
  it imports the engine or any CUDA library.
- **L127:** Agent seat: the final message is the report; the lead files it.
- **L128:** n/a (no arm-swapping runner).
- **L160:** the seat lists new files with `git status --porcelain -uall`. The lead re-runs K4 collection on a git archive
  of the lead's commit.
- **L163:** scripts the seat writes or edits print paths via absolute `os.path.abspath` strings (never
  `Path.relative_to(ROOT)`); static root guard: none in Project-Tensor; K4 clean-archive run companion -> seat.
- **L164:** floors guard each job over 1 GB. On a miss, wait 20 min in 60-second steps, then STOP and report.
- **L170:** n/a. No speed or wall-clock bar in this round.
- **L175:** proceed rule: the lead-run cases are the eight GPU lines. A finding that only moves a case to the lead is
  recorded with its id and a static witness in `artifacts/eng10_f4/LEAD_RUN_ADDED.json`, and the seat continues. It
  stops only for a CPU gate FAIL that 3 repairs do not fix, a floor miss, or the time limit.
- **L183:** n/a. No arm-against-reference time comparison.
- **L188:** order-cmd-parse <tree> -> ORDER_CMD_PARSE commands=1 bad=0 (`scripts/eng10_gpu_verdict.py f4` has no
  argparse; the seat adds the `f4` verdict, and K5's verdict fixtures run it).
- **L189:** clean-export run `artifacts/eng10_f4/K4_CLEAN_EXPORT.json`: the changed test files run from a git archive
  of the tip as well as in the worktree. Inputs: tracked files only. Built: the ENG10 E and S modules. Skip-when-absent:
  none expected; any you add is listed by file:line.
- **L191:** fixture run `artifacts/eng10_f4/VERDICT_FIXTURES.json` (F3's row shapes plus an F4 row).
  - Name check `artifacts/eng10_f4/NAME_CHECK.txt`: every script and path in the F4 `GPU_LINES.json` exists in the F4
    export.
  - Import test `tensor_cuda/tests/test_eng10_verdict_import.py::test_import`, extended to any new
    `scripts/eng10f4_*.py`.
- **L196:** clones: 1 at once x 2 GB on `/mnt/ForgeRealm/tmp` (FR-TMP, under `eng10f4/`); free at dispatch 23 GB, stop
  10 GB; cleared after the lead's F4 GPU lines (no tar kept after unpack; the export stays for the lines). Mutant copies
  are single files.
- **L197:** ports: none. Ruled functions, each found by the command printed here and re-run by K0 as written:
  - `_check_diag_lines`: `grep -rn "_check_diag_lines" tc_signal/tests tensor_cuda/tests scripts`;
  - `_census`: `grep -rnw "_census" tc_signal/tests`;
  - `e6_snapshot`: `grep -rn "e6_snapshot\|_e6_files" tensor_cuda/tests scripts tests`.
  Callers are kept working by keeping each function's signature and return shape. A hit that needs a file outside
  the writable set is a STOP and report.
- **L44:** K1 to K3 row verdicts are recomputed by a validator from the per-row records in the same receipt. A fixture
  where a stored summary disagrees with its rows is refused (in `VERDICT_FIXTURES.json`).
- **L103:** each staged line refuses, before any lease, a module whose sha256 differs from the F4 export's record (E
  `faafc5fc…`, S `b86f2807…`, B `b6785332…`).
- **L25:** n/a. No bitwise row; outcomes per test ID only.
- **L30:** n/a. No hash-match baseline clause.
- **L36:** n/a. No no-worse gate on a total and no ratio of timings.
- **L48:** every staged GPU line is run by its dry-run gate exactly as written: same script, same argv, a plain
  subprocess from the stated cwd.
- **L64:** the suites may import and run any file. The seat may read every file it edits.
- **L74:** n/a for this seat (Claude). The reason it is not a Codex seat is stated under "Where to work".
- **L75:** no file is moved or renamed.
- **L79:** CPU dry runs of staged lines stop before the lease through `FORGE_GPU_DRY_RUN=1` in the environment of the
  `forge-gpu-run` call (rc 78). No line is run any other way on the CPU.
  - L79 budget: every staged line has --min 540 <= --max 600 - margin 60, and its dry-run budget 600 >= min.
  - L79 (run time): each line --min 540 >= its run of 39.3 to 321.0 s (F3 lead-run receipts
    `artifacts/eng10_f3/gpu/*/RESULT.json`); retry on 75: only a line with no `RESULT.json` under
    `artifacts/eng10_f4/gpu/<line>/`.
  - L79 (host proof): 8 steps x 1 suite part each prepared on the CPU build at the parts' real targets (collection of
    each part from the F4 export with `CUDA_VISIBLE_DEVICES=99`) -> `artifacts/eng10_f4/HOST_PROOF.json`.
  - L79 (lease side): 8 lease-side paths run from the sealed argv with the device nodes absent (bubblewrap, as F3's
    `LEASE_SIDE.json`) -> `artifacts/eng10_f4/LEASE_SIDE.json`; if bubblewrap cannot start, the receipt records that as
    the first unmet need (L48).

## Done

Your final message gives:
- per ruling: what changed (file:line), each gate's verdict with its receipt path, and the mutant table with killing
  rows per file;
- the K0 censuses;
- the staged GPU lines, the F4 plan sha256 and the dry-run exits;
- deviations;
- every file written;
- the CHANGELOG entry;
- a "Prior art" heading.
