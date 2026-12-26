# ENG10-F1: the fix round after ENG10's review and GPU lines: step-script ticket refusal, symlinks in the E6 snapshot, single-ID suite completeness, and a deterministic exit-hook window

Follows: ENG10_ENGINE_ROUND.md

**Dispatched 2026-12-26** on branch `eng10`, worktree `tensor_fork_apa_wt_eng10`, at `21eac8114` or later (the lead's
ledger commits go to another branch). Base of the round: production main `0e3fecfe0`. No engine source changes in this
round; E's engine module stays the ENG10 build (sha256 `faafc5fc…`, `artifacts/eng10/recheck/BUILD_E.json`).

## Why

The standing goal is zero known defects: real findings are fixed, never waived. ENG10's blind review (Gemini,
`artifacts/eng10_rev1/REPORT.md`) found F2 and F3. The lead's GPU lines found two more: FIX7-EXIT-WINDOW and F4
(ledger entries `6970351f0` and `558fe21d1` on the lead branch; receipts `artifacts/eng10/lead_run/g7_signal3_logs/`
and `artifacts/eng10/lead_run/a1/`). Read those receipts and the REV1 report's F2 and F3 sections first.

**Ruling R-A2' (closes REV1 F1, no work):** the `attach_vjp` docstring (`tensor_cuda/src/bindings.cpp:2806`) may state
that APA's `packed_append` updates each written buffer's revision. R-A2 conflicted with the existing assertion at
`tensor_cuda/tests/test_bwd_r1_review.py:127-130`; the lead's census missed it. Leave that sentence as it is.

## The work

**F2 (tooling).** `scripts/eng10_gpu_step.py:63-66`: when a staged line's inner command runs without its launcher, the
step takes the lease and then fails with `KeyError: 'ENG10_PREFLIGHT'` and no receipt.
- **R-F2:** after its lease check (L125 stays the first statement), the step refuses a missing or invalid ticket with
  a one-line message naming the launch command and a non-zero exit, before it imports the engine or any CUDA library.
  A run through the registered `launch` route behaves exactly as before.

**F3 (test validity).** `tensor_cuda/tests/test_eng1.py:838-855`, `_e6_files`: `os.walk` lists a symlink to a directory
under `dirs` and never descends, so the snapshot omits it; a dangling file symlink raises FileNotFoundError.
- **R-F3:** the snapshot records every symlink as an entry of its own, from `os.lstat` and `os.readlink` (marked as a
  link, with its target text), and never follows it; dangling links included. Regular files stay as now (relative
  path, size, sha256). With `.git` present, the snapshot verdict still equals the git verdict (the existing ENG10 row).

**F4 (tooling).** `scripts/eng10_suite.py:112-114` records a module only from a collect report whose node id ends in
`.py`; pytest gives none for a node-id target, so `requested <= collected` fails and every `--only` run says
`complete False` (all six A1 receipts).
- **R-F4:** a single-ID run (`--only`) can complete when its ID ran and every other validity condition holds. A
  full-part run's completeness and IDs are unchanged.

**FIX7-EXIT-WINDOW (test validity, pre-existing on production; a class).** Found in `tc_signal/tests/test_fix7_findings.py`, the exit
script (`:101-246`) and its users: the producer deleter sleeps 0.6 s (`:158-163`) and the tests assume it is still
running when the exit hook closes admission. The hook's step 1 runs first (`tc_signal/tc_signal/__init__.py:256-330`),
and the lead's lines run at `nice -n 19` under load, so the window can be outlasted: the hook then sees nothing in
flight and `exit_in_flight_at_close == 1` fails (`:262`), on B as well as E. Separately, the worker's `REFUSED` print
can interleave with `_report`'s `RESULT` line, which `_run` (`:71-76`) then cannot parse.
- **R-X1:** on every run, whatever the load or niceness, an admitted producer callback is still running when the hook
  closes admission. Hold it on a condition that can become true only after the close, never on elapsed time. A bounded
  safety timeout (far above any step-1 time you measure) ends the hold and makes the test fail loudly with its own
  message.
- **R-X2:** the `RESULT` line is always parseable: no other thread writes to the stream while `_report` writes it, or
  the result travels by a channel of its own.
- **R-X3:** no assertion is weakened or removed. Every assertion the tests make today still runs with the same meaning.
  The 0.6 s deleter becomes the held deleter; any other timing constant in these files that a test's outcome depends on
  gets the same treatment, or is listed with why it does not need it.
- **The class:** the same assertion against a sleep window appears in four files: `tc_signal/tests/test_fix5_findings.py`
  (7 `in_flight_at_close` hits), `tc_signal/tests/test_fix6_findings.py` (1), `tc_signal/tests/test_fix7_findings.py`
  (9) and `tensor_cuda/tests/test_dlpack.py` (12). Each has its own exit script (`test_fix5:101`, `test_fix6:168`,
  `test_fix7:101`, `test_dlpack:2233`, and any other you find). Census first (H0): every test in those files whose
  outcome depends on a producer callback still running at a later step, or on any other sleep window. Apply R-X1 to
  R-X3 to each; one that does not depend on its window is listed with why. `test_fix8_findings.py` and
  `test_fix2_findings.py` have sleeps but no such assertion: H0 checks them too and lists the outcome.

**Out of this round:** engine source, the ENG10 gates already passed, `tensor_cuda/tests/test_selector_accuracy.py`
(a script that fails collection on both arms, classified in ENG9-M1), W1B-DEFAULT-SKIP, and every register item not
named here.

## Gates (registered here, before any after-run)

- **H0:** re-locate every cite above at your start commit; census per finding: the readers of each changed function
  (L118), and every user of the exit script's deleter window. `artifacts/eng10_f1/H0.json`.
- **H1 (F2):** a CPU row runs the step's inner command with no ticket. The lease check is satisfied by a stand-in
  `forge-gpu-lease-check` (exit 0) placed first on `PATH` for that row only, and a `tensor_cuda` on `PYTHONPATH` that
  raises on import. The step exits non-zero with the R-F2 message, and the poisoned import never ran. A second row:
  the stand-in exits 1 and the step refuses before the ticket check (L125 order kept).
- **H2 (F3):** rows on a temporary tree. Each change must give a snapshot difference: retargeting a file symlink,
  adding a dangling symlink, adding a symlink to a directory, and retargeting a directory symlink. An unchanged tree
  with links gives equal snapshots and raises nothing. The ENG10 `.git` equality row still passes.
- **H3 (F4):** an `--only` CPU run of one CPU-runnable ID completes (`complete True`, the ID's outcome recorded). One
  full CPU part run (the smallest part, named in the report) gives the same `complete` flag and the same ID set and
  outcomes as its ENG10 receipt. A row also shows that an `--only` run of a missing ID is still incomplete.
- **H4 (exit window, CPU):** on the changed IDs of the four files that run without a device (census in H0: at least the
  `without_a_visible_gpu` family), with `CUDA_VISIBLE_DEVICES` set as each test sets it:
  - (a) 20 consecutive runs of each such ID at `nice -n 19` all pass, with the 1-minute load recorded at the start and
    end of each run;
  - (b) a parse check over every run: each `RESULT` line parsed.
- **H5 (CPU suite, changed files):** `tensor_cuda/tests/test_eng1.py` and the CPU-runnable part of each changed
  exit-window file (if any), from a clean git archive of your tip, per test ID against ENG10's
  G6 receipts: differences only in the IDs you changed or added, each listed in `artifacts/eng10_f1/EXPECTED_CHANGES.json`
  before the first after-run.
- **H6 (GPU lines, staged for the lead):** see "GPU lines" below. Each line is dry-run through `forge-gpu-run` with
  `FORGE_GPU_DRY_RUN=1` to rc 78.
- **H7:** write and scope audit. `git status --porcelain --ignored` lists only the writable set.

## Mutants

Each mutant prints `ENG10F1_MUTANT_LINE <id>` on stderr when its mutated line runs (L41). Mutants live only in copies
under `/tmp/eng10f1_*` (or behind `ENG10F1_MUTANT=<id>` in a mutant copy), never in the committed files.

| Mutant | Killing assertion |
|---|---|
| mF2: the ticket check moved after the engine import | H1 row: the poisoned import ran |
| mF3a: symlinks skipped by the snapshot | H2 dangling-link row |
| mF3b: symlinks followed (target content hashed) in place of recorded as links | H2 directory-symlink retarget row with identical content |
| mF4: `--only` completeness always true | H3 missing-ID row |
| mX1: the exit close does not wait (the hook closes admission and returns at once) | every H4 run of a held-deleter ID fails, 5 of 5 |
| mX2: the hook never closes admission | every H4 run fails, 5 of 5 |
| mX3: the held deleter released at a fixed delay (the old window restored) under a CPU-heavy competitor at nice 0 | at least one H4 run fails, or the report states that no competitor you can run makes the old window fail on the CPU and the GPU repeat line carries the evidence |

For mX1 and mX2, use the smallest mutant that reaches the property: a mutant copy of `tc_signal/tc_signal/__init__.py`,
or a mutant native `_tc_signal` build under `/tmp/eng10f1_*` if the close and the wait are one native call (they are:
`_exit_close_admission`). Write which in the report.

## GPU lines

The seat stages them and the lead runs them (the card is shared with GraftRepositoryMemory; the lead fits them
between that project's rows). Reuse the ENG10 staging (`scripts/eng10_gpu_line.py`, `scripts/eng10_gpu_step.py`,
`scripts/eng10_suite.py`) with a new E suite export that carries your tip's test and script files and the unchanged E
and S modules (`SUITE_EXPORT_E` for F1; B's export is unchanged). The new plan gets its own sha256; the ENG10 plan and
its receipts stay as they are.

- `f1_g7_B_terrain_parent`, `f1_g7_E_terrain_parent`: the ENG10 terrain_parent suite part, B against E, under the
  ENG10 expectation table plus your H5 additions.
- `f1_E_signal2_r1`, `f1_E_signal2_r2`, `f1_E_signal3_r1`, `f1_E_signal3_r2`, `f1_E_dlpack_r1`, `f1_E_dlpack_r2`: the
  ENG10 suite parts that hold the exit-window files (`signal2`: test_fix5 and test_fix6; `signal3`: test_fix7;
  `dlpack`: test_dlpack), on E with a visible device, two separate runs each. Bar: every ID of a changed file passes in
  both runs; every other ID in those parts has its ENG10 G7 E outcome. B is not compared on a changed file (its tests
  changed); B's ENG10 outcomes stay in the record.
- Budget: `--min 480 --max 540 --margin 60` for each line, inner `timeout` 460 s, `nice -n 19` as in ENG10. If a
  measured CPU proxy says a line needs more than 460 s, split it and list the split. Eight lines in all, about 35
  minutes of card time.

## Mechanism & scope

- **Measures:** (i) whether the step script refuses a ticketless run before any engine import; (ii) whether the E6
  snapshot sees every symlink change; (iii) whether a single-ID suite run can complete; (iv) whether the exit-hook tests
  observe the hook's close-and-wait on every run, independent of load and niceness.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_rev1/REPORT.md`
- **Exercises:** CPU rows on temporary trees, mutant copies under `/tmp/eng10f1_*`, CPU suite runs from a clean git
  archive of the tip, and staged GPU lines run by the lead.
- **Does not cover:** engine source and its gates (ENG10's stand); timing bars; the out-of-round items above.
- **Operand census:** the four changed sites and their readers (H0); every user of the exit script's deleter window
  (H0).
- **Baseline isolation:** B is ENG10's B (`0e3fecfe0`, its archive and module, sha256 `b6785332…`); E's engine module
  is ENG10's E build; tests and scripts come from a clean git archive of your tip state, never the live worktree.
- **Required evidence:** under `artifacts/eng10_f1/`: H0 to H7 receipts, the mutant table with killing rows,
  `EXPECTED_CHANGES.json`, the F1 `GPU_LINES.json` and its dry-run receipts.
- **Forbidden configuration:** GPU work by the seat; engine source edits; weakening or removing any assertion; git
  writes; deletes.

## Done when

All of these hold, each with its receipt under `artifacts/eng10_f1/`:
1. H0 to H5 PASS, and every mutant killed (mX3 as its row allows).
2. The eight GPU lines are staged and each dry run exits 78.
3. H7 passes.

**Stop then.** Write the report and end. Do not start other work or widen a finding. Never edit: engine source, ENG10's
receipts under `artifacts/eng10/` (read them; write new ones under `artifacts/eng10_f1/`), fixtures, goldens, this
order, any `CHANGELOG.md`, anything under `docs/`.

**Time limit (a budget, not a rail):** stop after 6 hours from launch and report what is done and what is left.

## Where to work

**Seat:** Claude `opus56-high` (Agent seat). Not Codex: `tc_signal/tests/test_fix7_findings.py` builds DLPack capsules
by hand through `ctypes.pythonapi` and preloads a lock shim, which stops Codex seats (L74).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10`
(branch `eng10`). Edits and builds are AUTHORIZED in:
- `scripts/eng10_gpu_step.py` (R-F2 only), `scripts/eng10_suite.py` (R-F4 and the F1 export only),
  `scripts/eng10_gpu_line.py` and `scripts/eng10_gpu_verdict.py` (the F1 lines and plan only), new `scripts/eng10f1_*.py`;
- `tensor_cuda/tests/test_eng1.py` (R-F3 only);
- `tc_signal/tests/test_fix5_findings.py`, `tc_signal/tests/test_fix6_findings.py`, `tc_signal/tests/test_fix7_findings.py`,
  `tensor_cuda/tests/test_dlpack.py` (R-X1 to R-X3 only);
- `tensor_cuda/tests/test_eng10_verdict_import.py` (adding any new `scripts/eng10f1_*.py` to its import list only);
- new `tensor_cuda/tests/test_eng10f1_*.py` or `tc_signal/tests/test_eng10f1_*.py` if a row needs a file of its own;
- `artifacts/eng10_f1/`;
- scratch, mutant copies and builds under `/tmp/eng10f1_*`. Point `TMPDIR` there;
- new entries under `/tmp/eng10_run/` (the F1 suite export and line scratch; the staging checks paths against that
  root). ENG10's existing entries there are read-only.

**Read-only:** everything else here, including `artifacts/eng10/`; every other worktree; the production repository;
the consumer roots.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:** no personal names; home paths as `os.path.expanduser('~/…')` or `$HOME/…`; other projects'
  code cited as file:line, never copied into receipts.
- No git writes (read-only git and `git archive` to a file under `/tmp/eng10f1_*` are allowed). No subagents. No
  background waits. Every command under 30 minutes, with `timeout`.
- **The machine is loaded** (12 threads at load 20 to 37). One suite or build at a time; any job over 1 GB runs inside
  `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue` and starts only with `MemAvailable` at least
  12 GB.
- **GPU:** none. CPU work runs with `CUDA_VISIBLE_DEVICES=99`, except where a test sets the variable itself. Never
  run `compute-sanitizer`.
- **Disk:** scratch and builds under `/tmp/eng10f1_*` on `/`; keep `artifacts/eng10_f1/` under 20 MB. Stop building
  below 40 GB free on `/`.
- **No deletes** (`delete-me` only, outside `/tmp`). Never kill a process you did not start. Never walk `/`, `/mnt` or
  `/mnt/Shared` recursively.
- **Lean code:** no comment says what code does or why it is correct; docstrings one line at most. The why goes in the
  CHANGELOG entry in your final report.
- **Your final message is the report** (the harness refuses report-file writes from Agent seats; the lead files it at
  `artifacts/eng10_f1/REPORT.md`).
- **Prior Art Directive:** as in AGENTS.md (code-site citation, report heading).

## Registration checklist (order-lint)

- **L01:** python3, pytest, `forge-gpu-run` (`--status` with `FORGE_GPU_RUN_LOG` in scratch) and, if a native mutant
  is built, cmake, gcc and nvcc 12.6: `--version` and a no-op each.
- **L02:** every staged GPU line is dry-run through `forge-gpu-run` to rc 78 before the report.
- **L05:** n/a. No attribution claim.
- **L08:** copies: a mutant copy of `tc_signal/tc_signal/__init__.py` or of the `_tc_signal` sources is copied byte for
  byte, then every changed line listed with sha256 before and after.
- **L09:** clock files none: H5 compares outcomes per test ID; H2 compares snapshot entries (path, kind, size, sha256
  or link target), no clock field.
- **L16:** cheapest passes: a longer fixed sleep in place of a held deleter (R-X1 forbids it; mX3 and the GPU repeat
  lines exclude it); skipping symlinks (mF3a); following symlinks (mF3b); marking every `--only` run complete (mF4);
  a ticket check after the engine import (mF2); a hook mutant the held test cannot see (mX1, mX2 must fail 5 of 5).
- **L19:** H4 records per run the parsed counters (`exit_in_flight_at_close`, `exit_hook_calls`, `releases_in_flight`)
  and checks they are present, not only the pass flag.
- **L20:** n/a. No parameter is calibrated.
- **L21:** write as if public, as stated.
- **L40:** pytest uses `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/eng10f1_*`. Do not run
  `test_terrain_render.py` directly (the terrain_parent part runs it through its parent test only).
- **L41:** markers as in the mutant table.
- **L46:** n/a. No `/tmp` confinement fix.
- **L55:** the instances are in the receipts named under Why; H0 re-shows each at your start commit.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your own
  scripts is repaired at most 3 times, each recorded.
- **L58:** CPU work runs with `CUDA_VISIBLE_DEVICES=99` except where a test sets it; the census of
  `CUDA_VISIBLE_DEVICES` in `tc_signal/tests/test_fix7_findings.py` goes in H0, and H4 lists which IDs run without a
  device and how each sets the variable.
- **L65:** no deletes, as stated.
- **L67:** scratch under `/tmp/eng10f1_*` on `/` (56 GB free at sealing, 2026-12-26); receipts under 20 MB on the NVMe
  (72 GB free at sealing). Stop line 40 GB free on `/`.
- **L81:** source records: the A1 and signal3 receipts carry outcome and message per ID; the counters were truncated
  in the junit text (pytest repr), which is why H4 records them per run.
- **L82:** the writable set above; the write list in the report comes from an observed `git status --ignored`.
- **L99:** cites are from the REV1 report and the lead's read at `21eac8114`; H0 re-locates them.
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** Claude seat; jobs over 1 GB run in their own `systemd-run --user --scope -p MemoryMax=12G` scope. L114 GPU: no RLIMIT_AS; the lead runs the lines through `forge-gpu-run` in its own scope; peak host bytes per
  line recorded in each `RESULT.json` (ENG10's signal3 and terrain_parent lines peaked under 1 GB).
- **L117:** n/a. No gradient consumer is named.
- **L118:** consumers of the changed checks and tests: `_e6_files`/`e6_snapshot` readers (`test_eng1.py` E6 tests and
  any script that imports them); `eng10_suite.py`'s completeness flag (ENG10's G6 compare, `eng10_gpu_verdict.py`, the
  A1 runner); the step script's ticket (`eng10_gpu_line.py` launch); the exit script's users in
  `test_fix7_findings.py`. H0 greps `scripts/`, `tensor_cuda/tests/`, `tc_signal/tests/` and lists every reader.
- **L124:** timing assertions `grep -n -E "perf_counter|monotonic|time\.time\(\)|sleep\(" tc_signal/tests/test_fix7_findings.py
  tensor_cuda/tests/test_eng1.py` -> 7 lines at sealing (the 0.6 s deleter at `:162`, the 1.5 s finalizer, the
  `torch.cuda._sleep` device-work windows from `:451`); H0 re-runs it into `artifacts/eng10_f1/L124_CENSUS.txt`; BASE
  load 20 to 37, niceness 19 on every lane (CPU rows H4 at `nice -n 19`, GPU lines as staged); rule re-run 3 per class,
  lanes every suite lane, GPU included: an unchanged ID that differs between B and E (H5, the terrain_parent pair)
  re-runs alone up to 3 pairs, first agreeing pair accepted, original outcomes kept; a changed file is not compared B
  against E, and E must pass every run of it.
- **L125:** each staged line's step script runs `forge-gpu-lease-check --require-held` as its first statement, before it
  imports the engine or any CUDA library and before it touches `CUDA_VISIBLE_DEVICES`; R-F2's ticket check comes after
  it.
- **L127:** Agent seat: the final message is the report; the lead files it.
- **L128:** n/a (no arm-swapping runner).
- **L160:** new files listed by the seat (`git status --porcelain -uall`); the lead re-runs H5 collection on a git
  archive of the lead's commit.
- **L163:** scripts the seat writes or edits print paths via absolute `os.path.abspath` strings (never
  `Path.relative_to(ROOT)`); static root guard: none in Project-Tensor; H5 clean-archive run companion -> seat.
- **L164:** floors guard each job over 1 GB; on a miss wait 20 min in 60-second steps, then STOP and report.
- **L170:** n/a (no timing line in this round).
- **L175:** proceed rule: lead-run cases are the five GPU lines; a finding that only moves a case to the lead is
  recorded with its id and a static witness in `artifacts/eng10_f1/LEAD_RUN_ADDED.json` and the seat continues; it
  stops only for a CPU gate FAIL that 3 repairs do not fix, a floor miss, or the time limit.
- **L183:** n/a (no relative time bar in this round).
- **L189:** clean-export run `artifacts/eng10_f1/H5_CLEAN_EXPORT.json` (the changed test files run from a git archive of
  the tip as well as in the worktree); inputs: tracked files only / the ENG10 E and S modules / skip-when-absent none
  expected (any you add is listed by file:line).
- **L191:** fixture run `artifacts/eng10_f1/VERDICT_FIXTURES.json` (row shapes pass, fail, missing receipt, wrong
  module sha256, a changed-file ID failing in one of two runs); name check `artifacts/eng10_f1/NAME_CHECK.txt` (every
  script and path in the F1 `GPU_LINES.json` exists in the F1 export); import test
  `tensor_cuda/tests/test_eng10_verdict_import.py::test_import` (extended to any new `scripts/eng10f1_*.py`).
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
    `RESULT.json` under `artifacts/eng10_f1/gpu/<line>/`.
  - L79 (host proof): 8 steps x 1 suite part each prepared on the CPU build at the parts' real targets (collection of
    each part from the F1 export with `CUDA_VISIBLE_DEVICES=99`) -> `artifacts/eng10_f1/HOST_PROOF.json`.
  - L79 (lease side): 8 lease-side paths run from the sealed argv with the device nodes absent (bubblewrap, as ENG10's
    `LEASE_SIDE.json`) -> `artifacts/eng10_f1/LEASE_SIDE.json`; if bubblewrap cannot start, the receipt records that
    as the first unmet need (L48).
- **L196:** clones: at most 2 at once x 1.95 GB (`du -sb /tmp/eng10_run/suite_E_r2` = 1,944,781,460 bytes) on `/`
  (`/tmp`); free at dispatch 56 GB (2026-12-26), stop 40 GB; cleared after H6 for the seat's own copies under
  `/tmp/eng10f1_*`; the F1 suite export under `/tmp/eng10_run/` stays for the lead's lines. Mutant copies are single
  files or one small native build (under 200 MB).
- **L197:** ports: none; ruled functions: `_e6_files`/`e6_snapshot`: `grep -rn "e6_snapshot\|_e6_files" scripts
  tensor_cuda/tests tc_signal/tests tests` -> 0 hits outside `test_eng1.py` (`scripts/eng10_cpu.py:15` names a test
  ID only), kept by keeping both names and return shapes for regular files; `eng10_gpu_step.main`: reached only through
  the `launch` argv in `eng10_gpu_line.py`, kept by leaving that argv unchanged; `PerID.pytest_collectreport`: used only
  inside `eng10_suite.py`; the exit scripts: each defined and used inside its own test file, no cross-file import
  (`grep -rn "_EXIT_SCRIPT" tc_signal/tests tensor_cuda/tests scripts` -> the four files above plus `test_fix8:386`);
  else H0 lists any further hit and the seat keeps it working inside the writable set; a hit that needs a file outside
  it is a STOP and report.
- **L44:** H4's pass counts and load range are recomputed by the H4 validator from the per-run records persisted in the
  same receipt (rc, parsed counters, load at start and end); a fixture where a stored summary disagrees with its runs is
  refused (in `VERDICT_FIXTURES.json`).
- **L103:** each staged line refuses, before any lease, a module whose sha256 differs from the F1 export's record (E
  `faafc5fc…`, S `b86f2807…`, B `b6785332…`).

## Done

Your final message gives:
- per finding: what changed (file:line), each gate's verdict with its receipt path, and the mutant table with killing
  rows;
- the H0 censuses (readers, deleter-window users, `CUDA_VISIBLE_DEVICES`, L124);
- the H4 counters summary (runs, passes, load range) and the mutant runs;
- the staged GPU lines, the F1 plan sha256 and the dry-run exits;
- deviations;
- every file written;
- the CHANGELOG entries (one for `tc_signal`, one for the tooling or tests as they fall);
- a "Prior art" heading.
