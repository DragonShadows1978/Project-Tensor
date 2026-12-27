# ENG10: the next engine round: the EB3/EB4 stored-norm guard, revision bumps on the APA append entries, and four clean-checkout test IDs

**Dispatched 2026-12-25** on branch `eng10`, worktree `tensor_fork_apa_wt_eng10`. Base `0e3fecfe0` = production main
(engine source identical to the ENG9 install `5a1d4859a`). This is an implementing round. Its GPU lines are staged for
the lead; the seat runs none.

## Why

The standing goal is zero known engine defects: real findings are fixed, never waived. The register carries these rows
for "the next engine round":
- **EB-NORM-GUARD** (ENG9 S0-B observation O1, `docs/ENG9_S0_BACKLOG_SURVEY.md` section "Observation O1");
- **APPEND-REVISION** (ENG9-C ruling R-S3, from ENG9 S0-A table 2.2(b), `docs/ENG9_S0_AUTOGRAD_SURVEY.md`);
- the five test-validity IDs left by **CLEAN-EXPORT-FAILS** (S0-B O2). Four of them still fail on any clean checkout.

Read those survey sections before starting. W1B-DEFAULT-SKIP (S0-B O3) is not in this round: its test is a ctypes
harness around a device probe, which stops Codex seats (L74); it goes to a separate seat after this round.

## The work

**Part A, EB-NORM-GUARD.** APA-P1 clause 3 (`docs/APA.md:136`: "a key whose stored norm is non-finite, for any reason,
makes every row that reads it non-finite") is guarded at the packed decode loads (`tensor_cuda/src/apa_spo/packed.cuh:151-152,
208-209`, `spq4.cuh:115-116`, `spq6.cuh:146-147`, PF2-F1 form `isfinite(n)?n:__int_as_float(0x7fc00000)`). EB3 and EB4
load stored norms with no guard: `tensor_cuda/src/apa_spo/eb3.cuh:294` and `:381-382`, `eb4.cuh:151-152`. The engine's
own prepare maps a non-finite K row to the NaN sentinel (`packed.cuh:122-124`), so a raw ±Inf reaches EB3/EB4 only from
a caller-stored norm in a hand-built packed tuple. `ApaDecodeSession` runs EB3.
1. **Producing path first.** Census every load of a stored norm in `eb3.cuh` and `eb4.cuh` (the three cites, plus any
   other you find), and every entry that reaches them: `eb3_run`, `eb3_run_pitched`, `eb4_run`, `eb4_run_pitched`, the
   mixed and EB branches of the packed entries (`bindings.cpp:3047-3064`), `_session_decode`, and any other. Per entry,
   record whether a caller-stored norm reaches the load raw, or only through the engine's own prepare or append.
2. **R-E1:** clause 3 holds on every route that reads a stored norm, EB3 and EB4 included. The guard is the PF2-F1
   form at each load.
3. **R-E2:** the bar is the output, not the guard. On every EB route, a NaN norm (from the guard, or from the engine's
   own prepare) makes every row that reads that key non-finite. If a max, a compare or a selection on some route drops
   the NaN, fix the propagation on that route with the smallest change, list it, and give it a mutant.
4. **R-E3:** rows that do not read the poisoned key stay bitwise equal to the clean run, and a clean run (all norms
   finite) is bitwise equal between B and E on every EB entry.
5. **R-E4:** if `docs/APA.md` clause 3 names only the `apa_sp2` route, write the corrected sentence in your report; the
   lead edits the doc at merge.

**Part B, APPEND-REVISION.** `_spo2.packed_append` bumps no Storage revision; `packed_append_pitched` and
`_session_append` bump k and v but not codes or scales (S0-A at `6f23891f7`: `packed_launcher.cuh:343-346`, `:230`;
re-locate them). The docstrings list `packed_append` among writes the revision guard cannot see
(`tensor_cuda/src/bindings.cpp:170`, `:2806`; `tensor_cuda/tensor_cuda/__init__.py:1494`).
- **R-A1:** each of the three entries bumps the revision of every caller-visible buffer it writes (codes and scales
  always; k, v and any other written operand where it writes them), exactly once per successful call. A call refused by
  validation bumps nothing.
- **R-A2:** in the three docstring and comment sites above, remove `packed_append` from the list of undetected writes.
  Nothing else in those texts changes.

**Part C:** withdrawn (W1B-DEFAULT-SKIP, see Why). The part letters stay as registered.

**Part D, clean-checkout test validity.** Reference record: ENG9-M1's arm-P junit (`artifacts/eng9m1/suite/gpu_P/part_*/junit.xml`
and `cpu99_P`).
- `tests/test_bp_kernel_4.py::test_downstream_red_stops_timing` and `::test_receipt_adversarial_schema` raise
  FileNotFoundError on `artifacts/bp_kernel_4/reference.npz`. Production does not track that file (84 MB, over the
  public remote's file limit).
- `tests/test_bp_kernel_3.py::test_native_ownership_and_mma_sites` ("ValueError: substring not found") and
  `tests/test_bp_kernel_4.py::test_original_regions_and_backward_switch` (bp_kernel_1 region hash mismatch) pin engine
  source regions.
- `tensor_cuda/tests/test_eng1.py::test_e6_terrain_writes_nothing` needs `.git` (`git rev-parse` exits 128 in an export).
- `tests/test_bp_kernel_3.py::test_variant_a_bytes_and_default_body_unchanged` failed in arm P only because that tree
  lacked the tracked `artifacts/bp_kernel_3/baseline/kernels.cu`. Confirm it passes on a full git archive; no change
  expected.

Rulings:
- **R-C1 (the untracked reference):** the two tests pass on a clean git archive without the file. They build what they
  need under `tmp_path` from tracked files only, and never skip because the file is absent. Any assertion they make on
  the real file's contents moves unchanged into a companion test marked `campaign_receipt` (the marker
  `test_registration_pins_and_protocol` already uses in the same file). The file stays untracked.
- **R-C2 (source pins):** first trace, per pin, the commit that changed the pinned region (`git log -L` or `-S` on the
  pinned text) and whether that commit is inside a production merge (a later promoted round). If every change is a
  promoted round's, re-point the pin at the tracked campaign baseline copies (`artifacts/bp_kernel_3/baseline/`,
  `artifacts/bp_kernel_4/baseline/`) where they hold the pinned region with its pinned hash; otherwise move the assertion
  unchanged under `campaign_receipt`. If any change is not from a promoted round, leave that pin unchanged and report it
  as a possible regression; do not fix it.
- **R-C3 (.git):** the terrain test's no-write check holds with or without `.git`. Replace its git probe with a
  before/after snapshot of the roots the git probe covered (relative path, size and sha256 of every file, the same
  exclusions). With `.git` present, the snapshot verdict equals the git verdict on the same run (a row shows it).

**Out of this round:** W1B-DEFAULT-SKIP, PX1-SP-CARRY, the R-S residual rows, ENG8-PERF-GRMS, NARROW, every consumer
change, timing bars, and any engine row not named above.

## Gates (registered here, before any after-run)

- **G0:** re-locate every cite above at `0e3fecfe0` (a failed re-location is reported, not a STOP); write the Part A
  census `artifacts/eng10/A_CENSUS.json` and the Part B census of every append entry and each buffer it writes
  `artifacts/eng10/B_CENSUS.json`. Preflight L01.
- **G1 (CPU):** Build B from a git archive of `0e3fecfe0`, Build E from a git archive of your tip state (product and
  test files), and the mutant build(s) all succeed; module sha256 recorded.
- **G2 (GPU, staged):** Part A. For each EB entry in the census and each stored-norm value +Inf, -Inf and NaN placed at
  one key of a hand-built packed tuple (and NaN through the engine's own prepare from a non-finite K row, where the
  entry takes engine-packed input):
  - on E, every row that reads that key is non-finite, and every other row is bitwise equal to the clean run;
  - clean runs are bitwise equal between B and E;
  - on B, the outcome is recorded per entry. Each EB load site (eb3 first site, eb3 second site, eb4) needs at least
    one B row where a reading row stays finite (choose the sign of q·k so the poisoned score is -Inf). A site with no B
    witness makes its rows INVALID, not PASS.
- **G3 (GPU, staged):** Part B. Per append entry:
  - (a) after a successful call, the revision of every written buffer is exactly one higher; unwritten operands are
    unchanged;
  - (b) a call refused by validation (one invalid operand per entry) leaves every revision unchanged;
  - (c) a checkpoint or `attach_vjp` that records one of these buffers as an input, followed by an append that writes
    it, is refused on E with the existing revision message and proceeds on B. Where a buffer's dtype cannot be recorded,
    write why under G3 and rely on (a).
- **G4:** withdrawn with Part C.
- **G5 (CPU):** Part D. In the worktree and in a clean git archive of E (no `.git`, no untracked files), the four IDs
  and `test_variant_a_bytes_and_default_body_unchanged` pass; on a clean git archive of B the four fail as in the
  reference record. Write the R-C2 trace as `artifacts/eng10/D_PIN_TRACE.json`, and the R-C3 equality row.
- **G6 (CPU):** per test ID, B against E (`tensor_cuda/tests`, `tests`, `tc_signal/tests` CPU-runnable files, with
  `CUDA_VISIBLE_DEVICES=99`, each from its git archive), with 0 differences outside the intended changes. Register those
  in `artifacts/eng10/EXPECTED_CHANGES.json` before the first E run.
- **G7 (GPU, staged):** the GPU suite per test ID, B against E, same rule (the lead runs it).
- **G8:** every mutant below killed by its named row, with the marker showing that the row ran the mutated line.
- **G9 (GPU, staged, report-only):** cost of the guard. EB3 decode through `ApaDecodeSession` at the README's 4K and
  32K cells, B against E, with an A/A pair, interleaved. Reported; no bar.
- **G10:** write and scope audit: `git status --porcelain --ignored` lists only the writable set, plus the two
  pre-existing ignored logs `logs/docs_streamline_rev{1,2}_r1.log`.

## Mutants

Each mutant prints `ENG10_MUTANT_LINE <id>` on stderr when its mutated line runs (L41). For a device-side mutant, the host
launcher prints the marker when it launches the mutated kernel. Prefer one mutant build compiled with `-DENG10_MUTANTS`,
selecting the mutant at run time with `ENG10_MUTANT=<id>`; with the variable unset, its G2 and G3 outputs equal E's (a row
shows it). At most four mutant builds in all.

| Mutant | Killing assertion |
|---|---|
| mE1: eb3 first-site guard removed | G2 row for that site: a reading row stays finite |
| mE2: eb3 second-site guard removed | G2 row for that site |
| mE3: eb4 guard removed | G2 eb4 row |
| mE4: guard maps +Inf only (not -Inf, not NaN) | G2 -Inf row |
| mE5 (only if R-E2 needed a propagation fix): that fix reverted | its G2 row |
| mA1: `packed_append` bumps nothing | G3(a) `packed_append` row |
| mA2: pitched and session append bump k, v but not codes, scales | G3(a) codes and scales rows |
| mA3: bump placed before validation | G3(b) refused-call row |
| mC2: the R-C3 snapshot compares sizes only | a G5 row that writes same-size, different bytes |

## CPU and GPU lines

- **CPU (the seat runs them):** G0, G1, G5, G6, the CPU mutant mC2, and the build of the device and append mutants.
- **GPU (the seat stages, the lead runs):** G2, G3, G7, G9, and the mutant rows mE1 to mE5 and mA1 to mA3. Write each
  as a `forge-gpu-run` line with `--min`/`--max` and an inner `timeout` in `artifacts/eng10/GPU_LINES.json`, with a step
  script that writes its receipt and a verdict script the lead runs after. Dry-run each through `forge-gpu-run` with
  `FORGE_GPU_DRY_RUN=1` (rc 78). GRM holds the GPU until 2026-12-27 00:00 EST; the lead runs the lines after that.

## Mechanism & scope

- **Measures:** (i) whether every EB3/EB4 route makes the rows that read a non-finite stored norm non-finite and leaves
  every other row bitwise unchanged; (ii) whether the three APA append entries bump the revision of every buffer they
  write, once per successful call; (iii) whether the four test IDs pass on a clean checkout without losing an
  assertion.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/docs/ENG9_S0_BACKLOG_SURVEY.md`
- **Exercises:** Build E against Build B (both from git archives); mutant builds; the CPU suite from clean archives;
  staged GPU lines.
- **Does not cover:** the out-of-round items listed above; any consumer change; timing bars (G9 is report-only).
- **Operand census:** the EB entries and loads (Part A step 1, G0); the three append entries and the buffers they write
  (G0); the five Part D test IDs and the files they read.
- **Baseline isolation:** Build B from a git archive of `0e3fecfe0`; Build E from a git archive of your tip state
  (product and test files only), each with its sha256; never the live worktree.
- **Required evidence:** under `artifacts/eng10/`: the gate receipts G0 to G10, the mutant table with killing rows, the
  build records with module sha256, `EXPECTED_CHANGES.json`, `GPU_LINES.json` and the dry-run receipts.
- **Forbidden configuration:** GPU work by the seat; edits outside the writable set; weakening or deleting any existing
  assertion (Part D moves assertions as ruled, unchanged); git writes; deletes.

## Done when

All of these hold, each with its receipt under `artifacts/eng10/`:
1. G0, G1, G5 and G6 PASS; mC2 killed.
2. Every GPU line for G2, G3, G7, G9 and the device and append mutants is staged, and its dry run exits 78.
3. `VERDICT_FIXTURES.json`, `NAME_CHECK.txt`, `HOST_PROOF.json` and `LEASE_SIDE.json` are written (L191, L79).
4. G10 passes.

**Stop then.** Write the report and end. Do not start other work, widen a part, or re-open an out-of-round item. Never
edit: existing assertions other than the moves Part D rules; fixtures; goldens; this order; `tensor_cuda/CHANGELOG.md`;
anything under `docs/`.

**Time limit (a budget, not a rail):** stop after 8 hours from launch, and report what is done and what is left. Each
gate writes its own receipt, so a later round resumes from them; only the shim wall stops the run.

## Where to work

**Seat:** Codex `gpt-6.3-astra`, reasoning effort `persistent`, service tier `fast` (System-Claude's directive of
2026-12-25, about 20:00).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10`
(branch `eng10`). Edits and builds are AUTHORIZED in:
- `tensor_cuda/src/apa_spo/eb3.cuh`, `eb4.cuh`, `packed_launcher.cuh`, and the launcher or header that holds an EB
  route's propagation fix if R-E2 needs one (listed in the report);
- `tensor_cuda/src/bindings.cpp` (the append entries' bumps and the two docstring and comment sites only);
- `tensor_cuda/tensor_cuda/__init__.py` (the docstring site only);
- `tests/test_bp_kernel_3.py`, `tests/test_bp_kernel_4.py`, `tensor_cuda/tests/test_eng1.py` (the Part D rows only);
- new `tensor_cuda/tests/test_eng10_*.py`, new `scripts/eng10_*.py`, and `artifacts/eng10/`;
- scratch and every build folder under `/tmp/eng10_*`. Point `TMPDIR` there.

**Read-only:** everything else here; every other worktree; the production repository (read its pybind11 copy at
`/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src`, as `scripts/eng9b_build.py` does); the consumer
roots (grep only).

**Do not open (they stop Codex seats):** `tensor_cuda/tests/support/eng8_fakert.c`, `tensor_cuda/tests/test_eng8a_stand_in.py`,
`tensor_cuda/tests/test_eng9b_row0.py`, `tensor_cuda/tests/test_eng8a_gpu.py`, `artifacts/eng8a/w1b/`,
`scripts/eng9b_f1_*.py`, and any other LD_PRELOAD runtime stand-in or
fault-injection harness. Running them inside a suite is fine; never read, copy or edit them.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:** no personal names; home paths as `os.path.expanduser('~/…')` or `$HOME/…`; other projects'
  code cited as file:line, never copied into receipts.
- No git writes (read-only git is allowed; `git archive` to a file under `/tmp/eng10_*` is allowed). No subagents. No
  background waits. Every command under 30 minutes (builds under 60), with `timeout` and `nice -n 19`.
- **The machine is loaded** (12 threads at load about 30): one build or one suite at a time, builds at `-j 4` at most.
  Check `MemAvailable` is at least 12 GB before each build or suite.
- **Memory scope:** the lead launched this seat inside a `MemoryMax=14G` scope (`OOMPolicy=continue`). Never call
  `systemd-run` or start any scope; run jobs as direct child processes.
- **GPU:** none. Never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours; run CPU work with it set to `99`.
  Never run `compute-sanitizer`.
- **Disk:** the NVMe (`/mnt/ForgeRealm`) is at its 70 GB floor. Put every build and all scratch under `/tmp/eng10_*`;
  keep `artifacts/eng10/` under 50 MB. Check `df -h / /mnt/ForgeRealm` before each build; stop building below 40 GB
  free on `/`.
- **No deletes.** Claude's delete guard does not cover this seat, so the rule is yours to keep: never run `rm`, `rmdir`,
  `unlink`, `git clean`, `find -delete` or an inline delete call outside `/tmp`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Lean code:** no comment says what code does or why it is correct; docstrings one line at most. The why goes in the
  CHANGELOG entry in your final report.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md (code-site citation, report heading).

## Registration checklist (order-lint)

- **L01:** nvcc 12.6 (`/usr/local/cuda-12.6/bin/nvcc`), gcc, cmake and `nm`: `--version` and a no-op each.
- **L02:** every staged GPU line is dry-run through `forge-gpu-run` to rc 78 before the report.
- **L05:** n/a. No attribution claim.
- **L08:** copies: `scripts/eng9b_build.py`, if reused, copied byte for byte into `scripts/eng10_build.py`, then every
  changed line listed with sha256 before and after.
- **L09:** clock files none: no file is compared whole; G2 compares outputs per element on same-width unsigned views
  after dtype and shape checks. line 77: "a before/after snapshot" (R-C3 compares path, size and sha256 per file, no
  clock field).
- **L16:** the cheapest pass for Part A adds the guard at one site only: mE1 to mE3 exclude it; a guard that maps +Inf
  only: mE4 excludes it; a guard whose NaN a downstream max drops: R-E2 and G2's output rows exclude it. For Part B,
  bumping k and v only: mA2 excludes it. For Part D, a skip-on-absence: R-C1 forbids it and G5 runs on a clean
  archive; a size-only snapshot: mC2 excludes it.
- **L19:** G2 and G3 arrays are checked nonzero and non-constant before comparison.
- **L20:** n/a. No parameter is calibrated.
- **L21:** write as if public, as stated.
- **L40:** pytest uses `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/eng10_*`. Do not run
  `test_terrain_render.py`.
- **L41:** markers as in the mutant table.
- **L46:** n/a. No `/tmp` confinement fix.
- **L55:** S0-B's "Observation O1" and the CLEAN-EXPORT-FAILS junit messages give the instances; G0 re-shows each at the
  base.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your own
  scripts is repaired at most 3 times, each recorded.
- **L58:** CPU work runs with `CUDA_VISIBLE_DEVICES=99`; census `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda
  tensor_cuda/tests tc_signal` first; guard: G6 skips files with a hit and lists them for G7; compute-sanitizer never run.
- **L65:** no deletes, as stated.
- **L67:** builds (B, E, mutants) under `/tmp/eng10_*` on `/` (89 GB free at sealing, 2026-12-25); receipts under 50 MB
  on the NVMe (70 GB free at sealing). Stop line 40 GB free on `/` before each build.
- **L81:** source records: ENG9-M1's arm-P junit captured outcome and message per ID; values not recorded.
- **L82:** the writable set above; the write list in the report comes from an observed `git status --ignored`.
- **L89:** stored norms reach EB3/EB4 only through the entries G0 lists; the guard sits at each load, so every entry is
  covered; G2 runs every entry in the census.
- **L90:** n/a. No caller roles are counted.
- **L99:** cites are from S0-B at `6f23891f7` and from the lead's read at `0e3fecfe0`; G0 re-locates them at `0e3fecfe0`.
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat. L114 GPU: no RLIMIT_AS;
  lead scope MemoryMax=14G; peak host bytes per line recorded in each line's `RESULT.json` (expected under 4 GB, basis
  ENG9-B's GB3 and GB4 lines). GPU lines run through `forge-gpu-run` only, by the lead.
- **L117:** n/a. No gradient consumer is named.
- **L118:** consumers of the changed checks and tests: G6/G7 expectation tables (ENG9-M1's outcome files list the four
  Part D IDs as failed); the revision guard's readers (the checkpoint check at
  `bindings.cpp:180-203` and the ENG9-C saved-slot checks) for Part B.
- **L127:** Codex seat: the final message is the report; the lead files it at `artifacts/eng10/REPORT.md` if the shim
  does not.
- **L128:** n/a (no arm-swapping runner).
- **L164:** floors guard each build (a job over 1 GB); on a miss wait 20 min in 60-second steps, then STOP and report.
- **L189:** clean-export run `artifacts/eng10/G6_CLEAN_EXPORT.json` (to be written: the new and changed test files run
  from a git archive of E as well as in the worktree); inputs: tracked `artifacts/bp_kernel_3/baseline/`,
  `artifacts/bp_kernel_4/baseline/` / built the E engine module / skip-when-absent none expected (any you add is listed
  by file:line in the report).
- **L74:** filter risk files not opened: `tensor_cuda/tests/support/eng8_fakert.c`, `tensor_cuda/tests/test_eng8a_stand_in.py`,
  `tensor_cuda/tests/test_eng9b_row0.py`, `tensor_cuda/tests/test_eng8a_gpu.py`, `artifacts/eng8a/w1b/`,
  `scripts/eng9b_f1_*.py` (W1B-DEFAULT-SKIP moved out of the round for the same reason). The engine files the seat edits
  (`eb3.cuh`, `eb4.cuh`, `packed_launcher.cuh`, `bindings.cpp`, `__init__.py`) hit cudaMalloc/cudaMemcpy/data_ptr as
  engine code and API definitions, not a ctypes harness; earlier Codex engine rounds worked in them. `tests/test_bp_kernel_3.py`,
  `tests/test_bp_kernel_4.py`: 0 hits; `tensor_cuda/tests/test_eng1.py`: 1 hit (`:172`, an alias assert on `data_ptr()`).
  A SHIM-DONE exit=69 moves the order to a Claude seat; no retry on Codex.
- **L25:** the bitwise rows compare GPU kernel outputs only (no host BLAS, ORT or torch in the compared path); thread
  counts n/a. Call shapes: every EB entry in the census at its decode shape (one query row) and, where the entry takes
  more than one query row, one multi-row chunk shape; G0 lists the production shapes and the gate's coverage of each.
- **L30:** n/a. No baseline clause requires a hash match; the hash mismatch quoted is the reference record's failure
  message.
- **L36 (timing):** n/a. G9 is report-only, no bar; it carries an A/A pair in the same lease.
- **L170:** quiet gate = before each G9 line, no `codex-shim.sh`/`agy-shim.sh` process and 1-minute load at most 12,
  waiting up to 30 minutes in 60-second steps, then run flagged `quiet: false`; recorded 1-minute load at start and end
  and seat processes seen; flagged lines carried with the flag (report-only).
- **L183:** n/a (no relative time bar); G9's B and E arms are interleaved in one lease.
- **L64:** the do-not-open list restricts the seat's own reads only; the suites (G6, G7) may import and run those files.
  The code under test may manage its own files inside the writable set.
- **L75:** no file is moved or renamed. R-C1 and R-C2 move assertions between tests in the same file; the seat greps
  `tests/` and `scripts/` for each moved test name and lists every reader.
- **L103:** each staged line refuses, before any lease, a module whose sha256 differs from its `BUILD_<arm>.json`;
  `BUILD_E.json` carries a full-tree sha256 map of `tensor_cuda/src`, `tensor_cuda/include` and
  `tensor_cuda/tensor_cuda` against the branch. Native libraries: the engine module only, per arm.
- **L124:** the seat runs the timing-assertion census in G0 (`grep -rn -E "perf_counter|monotonic|time\.time\(\)"`
  over the G6 roots, receipt `artifacts/eng10/L124_CENSUS.txt`); BASE load about 30; rule re-run 3 per class (an ID in
  that census that differs between B and E re-runs alone up to 3 times per arm, matching when a re-run agrees), registered
  in `EXPECTED_CHANGES.json` before the first E run.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs G5 and G6 collection on a git
  archive of the lead's commit.
- **L163:** scripts the seat writes or edits print paths via absolute `os.path.abspath` strings (never
  `Path.relative_to(ROOT)`); static root guard: none in Project-Tensor; G5 clean-archive run companion -> seat.
- **L48:** every staged GPU line is run by its dry-run gate exactly as written (same script, same argv, plain
  subprocess from the stated cwd); where the CPU host cannot finish a line, the receipt records the first unmet need.
- **L79:** CPU dry runs of staged lines stop before the lease through `FORGE_GPU_DRY_RUN=1` in the environment of the
  `forge-gpu-run` call (rc 78); no line is run any other way on the CPU.
  - L79 budget: every staged line has --min 180 <= --max 540 - margin 60 (G2, G3, mutant lines) or --min 480 <=
    --max 540 - margin 60 (G7 suite parts and G9), and its dry-run budget 540 >= min.
  - L79 (run time): each row line --min 180 >= its run of under 120 s (basis: ENG9-B's GB3 and GB4 lines at the same
    budget) and --min 480 >= each suite part's run (basis: ENG9-M1's gpu parts); retry on 75 (lease not taken): only a
    line with no `RESULT.json` under `artifacts/eng10/gpu/<line>/`.
  - L79 (host proof): every staged step prepared on the CPU build at its real operand shapes as far as the host allows
    -> `artifacts/eng10/HOST_PROOF.json`.
  - L79 (lease side): every staged line run from its sealed argv with the device nodes absent (bubblewrap, as ENG9-B's
    `LEASE_SIDE.json`) -> `artifacts/eng10/LEASE_SIDE.json`; if bubblewrap cannot start inside your sandbox, the receipt
    records that as the first unmet need (L48).
- **L125:** each staged line's step script runs `forge-gpu-lease-check --require-held` as its first statement, before it
  imports the engine or any CUDA library and before it touches `CUDA_VISIBLE_DEVICES`, and refuses on a non-zero exit;
  the report cites that file:line per script.
- **L175:** proceed rule present (Registration checklist, L175): lead-run cases are G2, G3, G7, G9 and the device and
  append mutant rows; a finding that only moves a case to the lead is recorded with its id and a static witness in
  `artifacts/eng10/LEAD_RUN_ADDED.json` and the seat continues; it stops only for a CPU gate FAIL that 3 repairs do not
  fix, a build that still fails after 3 repairs, a floor miss, or the time limit.
- **L191:** fixture run `artifacts/eng10/VERDICT_FIXTURES.json` (row shapes pass, fail, missing receipt, wrong module
  sha256; hand-made rows in the recorded format, approved only in that receipt); name check
  `artifacts/eng10/NAME_CHECK.txt` (every script and path named in `GPU_LINES.json` exists in E's export); import test
  `tensor_cuda/tests/test_eng10_verdict_import.py::test_import` (the new scripts import with `-B -P`).

## Done

Your final message gives:
- per part: what changed (file:line), each gate's verdict with its receipt path, and the mutant table with killing rows;
- the Part A census and any R-E2 propagation fix; the R-C2 trace per pin and the action taken;
- module sha256 of B, E and each mutant build;
- `EXPECTED_CHANGES.json` and the G6 result;
- the staged GPU lines and their dry-run exits;
- the R-E4 sentence if clause 3 needs one;
- deviations;
- every file written;
- the CHANGELOG entry;
- a "Prior art" heading.
