# ENG10-F3: the exit-wait diagnostic checks follow the documented schedule; one re-staged GPU plan

Follows: ENG10_F2_FIX_ROUND.md
ID reuse: the ENG10 engine round and its fix rounds share the round's ID by design

**Dispatched 2026-12-26** on branch `eng10`, worktree `tensor_fork_apa_wt_eng10`, at `d359a9e42` or later (the lead's
ledger commits go to another branch). No engine source changes; E's engine module stays the ENG10 build (sha256
`faafc5fc…`), S stays `b86f2807…`, B stays `b6785332…`.

## Why

The lead's F2 GPU run (`artifacts/eng10_f2/lead_run/`, `artifacts/eng10_f2/GPU_CHECK_cb86977280842955.json`) completed
all eight lines, but the bar failed on one repeat difference:
`tc_signal/tests/test_fix5_findings.py::test_fix5_v501_deferred_release_in_flight_at_exit[12.0]` passed in
`f2_E_signal2_r1` and failed in `f2_E_signal2_r2` (output in `artifacts/eng10_f2/lead_run/f2_E_signal2_r2.stdout_0.txt`).
Its exit-wait diagnostic lines came at 5.4 s and 10.9 s. The check at `test_fix5_findings.py:286` wants 5.0 and 10.0,
each within 0.5 s. Every other assertion of that test held. The run saw load 33 to 45 on 12 CPUs at niceness 19.

The engine writes the next line when the time waited has doubled since the previous line *as written*:
`next = now + (now - t0)` at `tc_signal/src/dlpack_operand.cpp:298-299` (also `:321-322`, `:1155-1157`) and
`tensor_cuda/src/bindings.cpp:1053`, `:1108-1109`. That is the documented contract (`tc_signal/src/dlpack_operand.h:241-242`,
`tensor_cuda/src/bindings.cpp:990-991`: "each later one is written when the time waited has doubled since the previous
one"). One late wake of 0.4 s therefore moves the second line by 0.8 s, and the check's fixed instants reject a
sequence the contract allows. `tensor_cuda/tests/test_dlpack.py:1313` has the same fixed-instant check. Both checks
are older than ENG10 (production main `0e3fecfe0`: `test_fix5_findings.py:248`, `test_dlpack.py:1276`).

**Ruling (the lead's):** the documented schedule is the specification; the engine does not change in this round. The two
checks are made to test that schedule.

## The work

**H1 (both checks).** `test_fix5_findings.py:268,282-286` (`_census`) and `test_dlpack.py:1300,1311-1313`
(`test_fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit`).
- **R-H1:** each check reads the printed seconds of every diagnostic line and asserts, line by line, against the
  documented schedule: the first line is due at the first-diagnostic delay (5.0 s, the default these tests use); each
  later line is due at twice the printed value of the line before it. Each printed value is no earlier than its due
  time less the print-rounding allowance, and less than its due time plus 0.5 s (production's per-line bound, unchanged).
  The allowance comes from the one-decimal print: 0.05 s for the first line, and 0.15 s for each later line, whose due
  time doubles the previous line's rounding. The number of lines is the number of due times that fall before the callback ends, given that bound, and
  any line beyond them fails. A case below the first delay still asserts no line at all. Every other assertion in both
  tests is kept unchanged.
- **R-H2:** for every parametrized case of both tests, show that its line count is fixed under the bound: each due time
  the case can reach lies on one side of the callback's length for every lateness below 0.5 s. A case where that does
  not hold has its callback length moved to the middle of its interval between due times, keeping the case's line count.
  No other parameter moves.

**Out of this round:** engine source and the schedule itself; `test_fix2` and `test_fix8` (FIX-WINDOW-REST,
registered separately); every other wall-clock assertion in the two files (K0 lists them); W1B-DEFAULT-SKIP; every item
not named here.

## Gates (registered here, before any after-run)

- **K0:** re-locate every cite above at your start commit. Census the readers (L118) of `_census` (6 hits in
  `tc_signal/tests`), of `_DIAG_RE` (5 hits in the two files) and of the `test_dlpack.py` test's ID (in `scripts/`,
  `tensor_cuda/tests/` and the suite group files under `artifacts/eng10_f2/suite/`). Show that production main carries
  both checks unchanged (the two lines above). Record the timing census of L124. `artifacts/eng10_f3/K0.json`.
- **K1 (R-H1):** checker rows on each file's check alone, fed with printed-value sequences, each row recording the
  input, the case's callback length and the outcome:
  - the F2 r2 sequence `[5.4, 10.9]` at 12.0 passes;
  - `[5.0, 10.0]` at 12.0, `[5.4, 10.7]` at 12.0 (a first line of 5.35 s printed as 5.4, then a second line on time at 10.70 s) and `[5.0]` at 5.5 pass;
  - each of these fails: an early first line (4.8); a second line below twice the first (`[5.4, 10.4]`); a line at its
    due time plus 0.6 s (`[5.6, 11.2]` and `[5.0, 10.6]`); a missing line (`[5.2]` at 12.0); an extra line (`[5.0, 10.0,
    20.0]` at 12.0); any line at 0.1.
- **K2 (R-H2):** a static row per parametrized case of both tests: the callback length, every due time it can reach under
  the bound, the line count, and any parameter moved, with its reason.
- **K3 (measurement, no bar):** if a CPU route of either module's exit wait writes diagnostic lines (for example
  `tc_signal`'s no-device census path with a long callback, in a copy under scratch), run it 20 times at niceness 19
  under the machine's own load, and record every line's lateness against its due time, with the load average at each run.
  If no CPU route writes them, record that. A lateness of 0.5 s or more is reported as a finding; the bound does not
  change in this round.
- **K4 (CPU suite, changed files):** the changed test files from a clean git archive of your tip, per test ID against
  F2's K5 receipts. Differences are allowed only in IDs you changed or added, and each is listed in
  `artifacts/eng10_f3/EXPECTED_CHANGES.json` before the first after-run.
- **K5 (GPU lines, staged for the lead):** see "GPU lines". Each line is dry-run through `forge-gpu-run` with
  `FORGE_GPU_DRY_RUN=1` to rc 78; host proof, lease side, name check and verdict fixtures as F2 did them.
- **K6:** write and scope audit. `git status --porcelain --ignored` lists only the writable set.

## Mutants

Each prints `ENG10F3_MUTANT_LINE <id>` on stderr when its mutated line runs (L41). Mutants live only in copies under
scratch, never in the committed files. Each applies to both files' checks; each file's copy must be killed.

| Mutant | Killing assertion |
|---|---|
| mH1: the fixed instants `[5.0, 10.0]` restored | K1 `[5.4, 10.9]` row fails |
| mH2: the lower bound removed | K1 early-first-line row passes |
| mH3: the upper bound removed | K1 due-plus-0.6 rows pass |
| mH4: each due time as the previous line plus the first delay (in place of twice the previous line) | K1 `[5.4, 10.4]` row passes |
| mH5: the line-count assertion removed | K1 missing-line and extra-line rows pass |

## GPU lines

The seat stages them and the lead runs them in a block that GraftRepositoryMemory reserves. Re-stage the eight F2
lines as an F3 plan over a new E suite export of your tip:
- names `f3_*`, the same parts and the same bars as F2's "GPU lines";
- verdict `python3 -B -P scripts/eng10_gpu_verdict.py f3`;
- budgets `--min 540 --max 600 --margin 60`, with an inner `timeout` of 520 s and `nice -n 19`. F2's DLPack lines ran
  406.7 s and 406.5 s inside F2's 460 s timeout; 600 s is the governor's per-run cap.

The F2 plan and its receipts stay as they are: F2's plan is superseded, not edited. B's export is unchanged.

**Where the new export goes:** under `/mnt/ForgeRealm/tmp/eng10f3/` (the shared NVMe scratch). Make no new copy under
`/tmp`, and keep no tar once it is unpacked. Line scratch and tickets stay where the staging writes them today.

## Mechanism & scope

- **Measures:** whether the two exit-wait diagnostic checks accept every line sequence the documented schedule allows
  within the 0.5 s per-line bound, and reject early, late, missing and extra lines; and, where a CPU route exists, how
  late the lines come under the machine's load.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/tc_signal/src/dlpack_operand.h`
- **Exercises:** checker rows, mutant copies under scratch, a CPU measurement where a route exists, CPU suite runs from
  a clean git archive of the tip, and staged GPU lines run by the lead.
- **Does not cover:** engine source and its gates; the schedule's design; the out-of-round items above.
- **Operand census:** the two checks, their helpers and their readers (K0).
- **Baseline isolation:** B is ENG10's B; E's engine module is ENG10's E build; tests and scripts come from a clean git
  archive of your tip, never the live worktree.
- **Required evidence:** under `artifacts/eng10_f3/`: K0 to K6 receipts, the mutant table with killing rows,
  `EXPECTED_CHANGES.json`, the F3 `GPU_LINES.json` and its dry-run receipts.
- **Forbidden configuration:**
  - GPU work by the seat;
  - engine source edits;
  - widening the 0.5 s bound, or removing or weakening any other assertion;
  - skipping a case under load;
  - git writes;
  - deletes.

## Done when

All of these hold, each with its receipt under `artifacts/eng10_f3/`:
1. K0, K1, K2 and K4 PASS; K3 recorded; every mutant killed in both files.
2. The eight F3 lines are staged and each dry run exits 78.
3. K6 passes.

**Stop then.** Write the report and end. Never edit:
- engine source;
- ENG10's, F1's or F2's receipts (`artifacts/eng10/`, `artifacts/eng10_f1/`, `artifacts/eng10_f2/`);
- fixtures or goldens;
- this order;
- any `CHANGELOG.md`, or anything under `docs/`.

**Time limit (a budget, not a rail):** stop 2 hours after launch and report what is done and what is left. Finishing
the staging first matters more than polish.

## Where to work

**Seat:** Claude `opus56-high` (Agent seat). Not Codex: `tensor_cuda/tests/test_dlpack.py` builds DLPack capsules by
hand through `ctypes` and preloads shims, which stops Codex seats (L74).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10`
(branch `eng10`). Edits are AUTHORIZED in:
- `tc_signal/tests/test_fix5_findings.py` and `tensor_cuda/tests/test_dlpack.py`: R-H1 and R-H2 only;
- `scripts/eng10_gpu_verdict.py`: the F3 verdict only;
- `scripts/eng10_gpu_line.py`, `scripts/eng10_suite.py`, `scripts/eng10_common.py` and `scripts/eng10f2_stage.py`: the
  F3 plan, export root and staging only;
- new `scripts/eng10f3_*.py`;
- `tensor_cuda/tests/test_eng10f2_tools.py` and `tensor_cuda/tests/test_eng10_verdict_import.py`: rows and imports for
  this round only;
- new `tensor_cuda/tests/test_eng10f3_*.py`;
- `artifacts/eng10_f3/`;
- scratch, mutant copies and the F3 suite export under `/mnt/ForgeRealm/tmp/eng10f3/` (point `TMPDIR` there);
- new line scratch entries under `/tmp/eng10_run/` that the staging writes for dry runs. Existing entries there are
  read-only.

**Read-only:** everything else here, including `artifacts/eng10/`, `artifacts/eng10_f1/` and `artifacts/eng10_f2/`;
every other worktree; the production repository; the consumer roots.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:** no personal names; home paths as `os.path.expanduser('~/…')` or `$HOME/…`; other projects'
  code cited as file:line, never copied into receipts.
- No git writes; read-only git, and `git archive` to a file under scratch, are allowed. No subagents. No background
  waits. Every command under 30 minutes, with `timeout`.
- **The machine is loaded** (load 33 to 45 on 12 CPUs at sealing). Run one suite at a time. Any job over 1 GB runs inside
  `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue` and starts only with `MemAvailable` at least
  12 GB.
- **GPU:** none. CPU work runs with `CUDA_VISIBLE_DEVICES=99`, except where a test sets the variable itself. Never run
  `compute-sanitizer`. Mutant runs that may crash a child set `ulimit -c 0` first (no core files).
- **Disk:** stop below 40 GB free on `/` or below 10 GB free on `/mnt/ForgeRealm/tmp`.
- **No deletes** (`delete-me` only, outside `/tmp` and `/mnt/ForgeRealm/tmp`). Never kill a process you did not start.
  Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Lean code:** no comment says what code does or why it is correct; docstrings one line at most. The why goes in the
  CHANGELOG entry in your final report.
- **Your final message is the report** (the lead files it at `artifacts/eng10_f3/REPORT.md`).
- **Prior Art Directive:** as in AGENTS.md (code-site citation, report heading).

## Registration checklist (order-lint)

- **L01:** python3, pytest and `forge-gpu-run` (`--status` with `FORGE_GPU_RUN_LOG` in scratch): `--version` or the
  status call and a no-op each.
- **L02:** every staged GPU line is dry-run through `forge-gpu-run` to rc 78 before the report.
- **L05:** n/a. No attribution claim.
- **L08:** copies: mutant copies of the two changed test files are copied byte for byte, then every changed line listed
  with sha256 before and after.
- **L09:** clock files none: K4 compares outcomes per test ID; K1 compares row outcomes, no clock field.
- **L16:** cheapest passes:
  - widening the 0.5 s bound (forbidden; K1's due-plus-0.6 rows fail, mH3);
  - accepting any rising sequence (mH2, mH4);
  - dropping the line count (mH5);
  - skipping the 12.0 case under load (forbidden; K4 lists no new skip);
  - moving every parameter away from the due times (R-H2 moves only a case whose count is not fixed; K2 lists each move
    with its reason).
- **L19:** K1 and K2 rows record the observed input, outcome and message per row, not only a pass flag.
- **L20:** n/a. No parameter is picked from data: the 0.5 s per-line bound is production's own value, kept, and K3 is a
  measurement with no bar.
- **L21:** write as if public, as stated.
- **L40:** pytest uses `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/mnt/ForgeRealm/tmp/eng10f3/`. Do not
  run `test_terrain_render.py` directly.
- **L41:** markers as in the mutant table.
- **L46:** n/a. No `/tmp` confinement fix.
- **L55:** the instance is the one failing ID with its stderr in `artifacts/eng10_f2/lead_run/f2_E_signal2_r2.stdout_0.txt`;
  K0 re-shows the check and the schedule code at your start commit.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your own
  scripts is repaired at most 3 times, each recorded.
- **L58:** CPU work runs with `CUDA_VISIBLE_DEVICES=99` except where a test sets it; K0 lists the
  `CUDA_VISIBLE_DEVICES` lines in the two changed test files.
- **L65:** no deletes, as stated.
- **L67:** scratch and the export under `/mnt/ForgeRealm/tmp/eng10f3/` (export about 2 GB; 28 GB free there at
  sealing, 54 GB free on `/`, 2026-12-26); receipts under 20 MB. Stop lines as under Rules.
- **L81:** source records: the F2 lead-run receipts carry the failing output, the check's file:line and the schedule
  code's file:line.
- **L82:** the writable set above; the write list in the report comes from an observed `git status --ignored`.
- **L99:** cites are from the lead's read at `d359a9e42`; K0 re-locates them.
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** Claude seat; jobs over 1 GB run in their own `systemd-run --user --scope -p MemoryMax=12G` scope. L114 GPU:
  no RLIMIT_AS; the lead runs the lines through `forge-gpu-run`; peak host bytes per line recorded in each `RESULT.json`
  (F2's lines peaked at 0.48 to 1.14 GB).
- **L117:** n/a. No gradient consumer is named.
- **L118:** consumers of the changed checks: `_census` (its 5 callers in `test_fix5_findings.py`); `_DIAG_RE` (its 3 uses
  in the two files); the `test_dlpack.py` test ID (the F2 suite group files `artifacts/eng10_f2/suite/f1_dlpack_cpu.json`
  and `f2_dlpack_cpu.json`, and F2's DLPack `RESULT.json` files). K0 greps `scripts/`, `tensor_cuda/tests/`,
  `tc_signal/tests/` and `artifacts/eng10_f2/suite/`, and lists every reader.
- **L124:** timing assertions `grep -c -E "perf_counter|monotonic|time\.time\(\)|sleep\(|timeout=" tc_signal/tests/test_fix5_findings.py tensor_cuda/tests/test_dlpack.py`
  -> 24 and 51 lines (K0 records the lines in `artifacts/eng10_f3/L124_CENSUS.txt`); BASE load 33 to 45 (F2 lead run
  `RUNNER.txt`), niceness 19 on every lane; rule re-run 3 per class, lanes every suite lane, GPU included: an unchanged
  ID that differs between B and E (the terrain-parent pair) re-runs alone up to 3 pairs, first agreeing pair accepted,
  original outcomes kept; a changed file is not compared B against E, and E must pass every run of it.
- **L125:** each staged line's step script runs `forge-gpu-lease-check --require-held` as its first statement, before
  it imports the engine or any CUDA library; R-G1's checks come after it.
- **L127:** Agent seat: the final message is the report; the lead files it.
- **L128:** n/a (no arm-swapping runner).
- **L160:** new files listed by the seat (`git status --porcelain -uall`); the lead re-runs K4 collection on a git
  archive of the lead's commit.
- **L163:** scripts the seat writes or edits print paths via absolute `os.path.abspath` strings (never
  `Path.relative_to(ROOT)`); static root guard: none in Project-Tensor; K4 clean-archive run companion -> seat.
- **L164:** floors guard each job over 1 GB; on a miss wait 20 min in 60-second steps, then STOP and report.
- **L170:** n/a. No speed or wall-clock bar in this round; the changed checks are line-schedule assertions inside tests.
- **L175:** proceed rule: lead-run cases are the eight GPU lines; a finding that only moves a case to the lead is
  recorded with its id and a static witness in `artifacts/eng10_f3/LEAD_RUN_ADDED.json` and the seat continues; it stops
  only for a CPU gate FAIL that 3 repairs do not fix, a floor miss, or the time limit.
- **L183:** n/a. No arm-against-reference time comparison in this round.
- **L189:** clean-export run `artifacts/eng10_f3/K4_CLEAN_EXPORT.json` (the changed test files run from a git archive of
  the tip as well as in the worktree); inputs: tracked files only / the ENG10 E and S modules / skip-when-absent none
  expected (any you add is listed by file:line).
- **L191:** fixture run `artifacts/eng10_f3/VERDICT_FIXTURES.json` (F2's row shapes plus an F3 row); name check
  `artifacts/eng10_f3/NAME_CHECK.txt` (every script and path in the F3 `GPU_LINES.json` exists in the F3 export);
  import test `tensor_cuda/tests/test_eng10_verdict_import.py::test_import` (extended to any new `scripts/eng10f3_*.py`).
- **L25:** n/a. No bitwise row; outcomes per test ID only.
- **L30:** n/a. No hash-match baseline clause.
- **L36:** n/a. No no-worse gate on a total and no ratio of timings.
- **L48:** every staged GPU line is run by its dry-run gate exactly as written (same script, same argv, plain subprocess
  from the stated cwd).
- **L64:** the suites may import and run any file; the seat may read every file it edits.
- **L74:** n/a for this seat (Claude). The reason it is not a Codex seat is stated under "Where to work".
- **L75:** no file is moved or renamed.
- **L79:** CPU dry runs of staged lines stop before the lease through `FORGE_GPU_DRY_RUN=1` in the environment of the
  `forge-gpu-run` call (rc 78); no line is run any other way on the CPU.
  - L79 budget: every staged line has --min 540 <= --max 600 - margin 60, and its dry-run budget 600 >= min.
  - L79 (run time): each line --min 540 >= its run of 30.2 to 406.7 s (F2 lead-run receipts
    `artifacts/eng10_f2/gpu/*/RESULT.json`); retry on 75: only a line with no `RESULT.json` under
    `artifacts/eng10_f3/gpu/<line>/`.
  - L79 (host proof): 8 steps x 1 suite part each prepared on the CPU build at the parts' real targets (collection of
    each part from the F3 export with `CUDA_VISIBLE_DEVICES=99`) -> `artifacts/eng10_f3/HOST_PROOF.json`.
  - L79 (lease side): 8 lease-side paths run from the sealed argv with the device nodes absent (bubblewrap, as F2's
    `LEASE_SIDE.json`) -> `artifacts/eng10_f3/LEASE_SIDE.json`; if bubblewrap cannot start, the receipt records that as
    the first unmet need (L48).
- **L196:** clones: 1 at once x 1.96 GB (`du -sb /mnt/ForgeRealm/tmp/eng10f2/suite_E_f2` = 1,955,762,084 bytes) on
  `/mnt/ForgeRealm/tmp` (FR-TMP, under `eng10f3/`); free at dispatch 28 GB, stop 10 GB; cleared after the lead's F3 GPU
  lines (no tar kept after unpack; the export stays for the lines). Mutant copies are single files.
- **L197:** ports: none; ruled functions: `_census`: grep `grep -rn "_census(" tc_signal/tests` -> 6 hits (definition
  `:267` and callers `:296`, `:307`, `:316`, `:321`, `:329`); its callers kept by keeping its signature and return shape.
  `_DIAG_RE`: grep `grep -rn "_DIAG_RE" tc_signal/tests tensor_cuda/tests scripts` -> 5 hits (definitions
  `test_fix5_findings.py:67`, `test_dlpack.py:1283`; uses `:282`, `:1311`, `:1328`); kept by keeping both patterns.
  The `test_dlpack.py` test: grep `grep -rln "test_fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit" scripts tensor_cuda/tests artifacts/eng10_f2`
  -> 5 files (the test file, two F2 suite group files, two F2 DLPack `RESULT.json`); kept by keeping its name and
  parameter IDs, unless R-H2 moves a parameter, in which case the F3 group files and `EXPECTED_CHANGES.json` carry
  the new ID. Else K0 lists any further hit and the seat keeps it working inside the writable set; a hit that needs a
  file outside it is a STOP and report.
- **L44:** K1 and K2 row verdicts are recomputed by a validator from the per-row records persisted in the same receipt;
  a fixture where a stored summary disagrees with its rows is refused (in `VERDICT_FIXTURES.json`).
- **L188:** order-cmd-parse <tree> -> ORDER_CMD_PARSE commands=1 bad=0 (`scripts/eng10_gpu_verdict.py f3` has no argparse; the seat adds the `f3` verdict, and K5's verdict fixtures run it).
- **L103:** each staged line refuses, before any lease, a module whose sha256 differs from the F3 export's record (E
  `faafc5fc…`, S `b86f2807…`, B `b6785332…`).

## Done

Your final message gives:
- per requirement: what changed (file:line), each gate's verdict with its receipt path, and the mutant table with
  killing rows per file;
- the K0 censuses and the K3 measurement;
- the staged GPU lines, the F3 plan sha256 and the dry-run exits;
- deviations;
- every file written;
- the CHANGELOG entries;
- a "Prior art" heading.
