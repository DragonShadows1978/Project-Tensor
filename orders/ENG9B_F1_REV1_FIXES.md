# ENG9B-F1: fix ENG9B-REV1's findings (tc_signal's exit-quiet rule, the device-requested mark, the int4 citations)

**Dispatched 2026-12-21** on branch `eng9b`, worktree `tensor_fork_apa_wt_eng9b`, from `eb59f90f8` (ENG9-B `c89d32bf4`,
its GPU receipts `ad32b293a` and the REV1 r2 receipts). This is a fix round. Its GPU lines are staged for the lead; the
seat runs none.

## Why

ENG9B-REV1 r2 (Gemini, receipts `eb59f90f8`, `artifacts/eng9b_rev1/REPORT.md`, `findings.json` and `probes/`) found Part
B1 sound (the gemm_apa row0 bound, the int4 port, the nn.py comment) and Part B2, tc_signal's exit guard, defective.
Real findings are fixed, never waived; all five are fixed in this one round.

- **F01 (MAJOR).** `synchronize_and_release_all()` (`tc_signal/src/dlpack_operand.cpp:2180`, with `:2109` and
  `:2194-2197`) tells the exit runner from a public caller by the process-wide `g_in_exit_runner`
  (`tc_signal/src/bindings.cpp:483`), which stays true for the whole exit window. A public `tc_signal.synchronize()` on
  a daemon thread, or from a re-entrant callback during `_release_pending_at_exit`, then clears `cudaErrorNoDevice` and
  returns `None` with no device. The reviewer's probes `p2a_daemon` and `p2b_reentrant` show it on Build SE. This breaks
  R-S1 (a): public `synchronize()` keeps raising when there is no device.
- **F02 (MINOR).** `absent_device_code()` (`bindings.cpp:466-477`) calls `cudaGetDeviceCount` before the release peeks
  the thread's error slot. A pre-existing error other than the absent-device codes is overwritten with
  `cudaErrorNoDevice`, so the `st.prior_error != code` test (`dlpack_operand.cpp:2115`) passes and the exit erases that
  error quietly. With a clean slot, the early returns at `:470` and `:473` leave the probe's own error in the slot.
  Probes `slot_clobber_witness` and `p3b_slot_dirty`.
- **F03 (MINOR).** Device-touching routes do not mark "device requested": `_conv_backward_config` (`bindings.cpp:693`),
  `cublas_config` (`:716`), `build_info` (`:730`), `lstm_cublas_config` (`tc_signal/src/lstm_bindings.cpp:280`), and the
  Python `conv1d_backward` and `conv_transpose1d_backward` device query (`tc_signal/tc_signal/_conv_backward.py:150-160`,
  `:235`, through ctypes). After such a call fails with no device, the exit rule can still clear an unwritten error
  (for example after `throw_after_consuming`, `tc_signal/src/cuda_guard.h:59-64`, raises `MemoryError`). Probes
  `p3a_entries` and `p3c_conv_bwd`.
- **F04 (NIT).** The ported int4 files cite `artifacts/tx3_f1/INT4_CONTRACT.md`
  (`tensor_cuda/tests/test_int4_linear.py:9`; `tensor_cuda/tests/int4_reference.py:4, 11, 16, 25, 296, 417`) and
  `test_int4_reference_cpu.py` (`int4_reference.py:78`). Neither exists in this tree; both exist at `7a562b646`.
- **F05 (NIT).** `absent_device_code()` and `exit_quiet_absent_device()` (`dlpack_operand.cpp:2107`) carry no code-site
  Prior Art citation; only `tc_signal/tests/test_eng9b_exit.py:3-4` does.

## Lead rulings

- **R-B1 (F01).** The quiet rule belongs to the exit runner's own release call only. That call is identified by how it
  is made (an explicit argument, or a private entry that only the exit hook calls), never by process-wide state another
  thread or a re-entrant call can see. Public `tc_signal.synchronize()` with no device raises in every state: inside the
  exit window, on any thread, from any callback. R-S1 (a)'s other clauses stand unchanged.
- **R-B2 (F02).** The absent-device test must not change what the release sees in the thread's error slot. If the slot
  holds an error other than the absent-device codes before the test, the quiet rule does not apply, and that error is
  reported as before (the `:2115` path). When the slot was clean before the test, any error the test's own probe leaves
  is consumed on every return path.
- **R-B3 (F03).** Every tc_signal route that makes a CUDA runtime, driver or cuBLAS call marks "device requested" before
  its first such call, Python-side ctypes routes included. Take the census from source first: every binding and Python
  function that reaches such a call, into `artifacts/eng9b_f1/DEVICE_ROUTES.json`, with the marking site per route. A
  route you judge not to be device work is listed there with its reason and its call evidence.
- **R-B4 (F04).** Port `artifacts/tx3_f1/INT4_CONTRACT.md` and `tensor_cuda/tests/test_int4_reference_cpu.py` from
  `7a562b646` byte for byte to the same paths, so every citation in the two ported files resolves. Check
  `docs/TX3_F1_REV3_REPORT.md`'s findings (at `7a562b646`) against the new test file as R-T1 did for the first two; a
  finding that applies is fixed here and listed. If the new test needs any other file absent from this tree, STOP and
  report it with the import chain.
- **R-B5 (F05).** Add the Prior Art code-site citation at `absent_device_code()` and `exit_quiet_absent_device()` (the
  citation in `test_eng9b_exit.py:3-4`, or "no prior art known to me" if it does not fit), and in your report.
- **Stop and report** if R-B1 needs a change to a public signature, or any existing exit-message assertion changes.

## Gates (registered here, before any after-run)

| Gate | Pass condition |
|---|---|
| GBF0 reproduce | On round 1's Build SE (module sha256 as in `artifacts/eng9b/build/BUILD_SE.json`, checked first), the reviewer's probes, copied byte for byte from `artifacts/eng9b_rev1/probes/`, give the recorded results: `p2a_daemon` and `p2b_reentrant` return `None`; `slot_clobber_witness` exits quiet with `slot_before_exit=1`; `p3b_slot_dirty` gives `slot_after=100`; `p3a_entries` and `p3c_conv_bwd` leave the exit quiet after a failed entry |
| GBF1 F01 rows | On Build SF, the daemon-thread and re-entrant public `synchronize()` calls inside the exit window raise `RuntimeError` naming the absent device; the exit runner itself stays quiet in round 1's "no device ever used" GB6 row |
| GBF2 F02 rows | On SF, with a pre-existing non-NoDevice slot error injected through the stand-in, the exit prints its line (SE is quiet); with a clean slot and a hook that does not call `synchronize()`, the slot is clean after the absent-device test |
| GBF3 F03 rows | For every route in `DEVICE_ROUTES.json`, after a call that fails with no device, the exit on SF is not quiet (one row per route, or per route family where the census shows one shared marking site) |
| GBF4 int4 and lean | Both ported files are byte-identical to `7a562b646` (sha256); every citation path in the four int4 files resolves in a git archive of your tip; the new CPU test passes on CPU; the F05 citation is present at both code sites |
| GBF5 round-1 rows | Round 1's GB6 rows and the six exit-message tests named in `orders/ENG9B_ENGINE_BACKLOG_FIXES.md` Part B2 pass unchanged on SF |
| GBF6 suite, CPU lanes 99 and empty | Per test ID, round 1's E (engine E, tc_signal SE) against F (engine E reused, tc_signal SF), over `tensor_cuda/tests`, `tests` and `tc_signal/tests` as GB7: 0 differences outside the new IDs, which you register in `artifacts/eng9b_f1/EXPECTED_CHANGES.json` before the first F run |
| GBF7 mutants | each killed by its named row, with the marker showing the row ran the mutated line |
| GBF8 GPU lines (staged) | the `tc_signal/tests` GPU series on SF (`tcs_F_*`), per test ID against round 1's GB8 series `tcs_E_*` (`artifacts/eng9b/gpu/tcs_E_01` to `_03`) on SE, dry-run to rc 78 |
| GBF9 write and scope audit | `git status --porcelain --ignored` lists only the writable set |

## Mutants

Each prints `ENG9BF1_MUTANT_LINE <id>` on stderr from inside the mutated branch (L41); the killing row captures it.

| Mutant | Killing assertion |
|---|---|
| mBF1: the exit runner is told apart by the process-wide flag again (round 1's rule) | GBF1 daemon row: public `synchronize()` returns `None` |
| mBF2: the slot is peeked after the device-count probe (round 1's order) | GBF2 pre-existing error row: the exit is quiet |
| mBF3: `_conv_backward_config` no longer marks the device as requested | its GBF3 row: the exit is quiet |

## CPU and GPU lines

- **CPU (the seat runs them):** GBF0 to GBF7 and GBF9.
- **GPU (the seat stages, the lead runs):** GBF8. Write the lines in `artifacts/eng9b_f1/GPU_LINES.json` in round 1's
  form (`scripts/eng9b_gpu_line.py`, `eng9b_gpu_step.py`, `eng9b_gpu_child.py` and `eng9b_gpu_verdict.py` copied byte for
  byte to `scripts/eng9b_f1_*`, then edited, with every changed line listed), with a verdict script the lead runs after.
  Dry-run each through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` (rc 78). The GPU is GRM's P2 run's until at least
  2026-12-23; the lead runs these lines after it, in a block agreed with GRM.

## Mechanism & scope

- **Measures:** whether tc_signal's exit guard is quiet only for the exit runner's own call when no device was ever
  requested and nothing is pending, while public `synchronize()` raises with no device on every thread and in every
  state; whether every device route marks the device as requested; whether the int4 files' citations resolve.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/artifacts/eng9b_rev1/REPORT.md`
- **Exercises:** `synchronize_and_release_all`, `exit_quiet_absent_device`, `absent_device_code`, the exit hook runner and
  its window, every device route in the census, on tc_signal Build SF against SE and SB (from git archives), with round
  1's engine E module; the runtime stand-in rows on CPU; the ported int4 CPU test; staged GPU lines.
- **Does not cover:** Part B1's engine change (sound per REV1); the GPU behaviour of the exit guard beyond the staged
  suite series; ENG9-A and ENG9-C; performance.
- **Operand census:** tc_signal's exit path (`__init__.py` `_release_pending_at_exit`, the exit hook runner, the
  release); every caller of public `synchronize()` in `tc_signal/` and in the consumer roots
  (`/mnt/ForgeRealm/Project-Voice/engine`, `/mnt/ForgeRealm/GRAPA-Native-LLM`, `/mnt/ForgeRealm/GraftRepository/core`,
  grep only); the device routes of R-B3.
- **Baseline isolation:** Builds SB and SE and engine E from round 1, reused after a sha256 check against
  `artifacts/eng9b/build/`; Build SF from a git archive of your tip state (product and test files only), with its module
  sha256; never the live worktree.
- **Required evidence:** under `artifacts/eng9b_f1/`: gate receipts GBF0 to GBF9, `DEVICE_ROUTES.json`, the mutant table
  with killing rows, build records with module sha256, `EXPECTED_CHANGES.json`, `GPU_LINES.json` and the dry-run,
  host-proof and lease-side receipts.
- **Forbidden configuration:** GPU work by the seat; edits outside the writable set; any change to an existing
  assertion; edits to round 1's `scripts/eng9b_*.py`, `artifacts/eng9b/`, `artifacts/eng9b_rev1/` or `*/build-eng9b/`;
  git writes; deletes.

## Where to work

**Seat:** Claude Opus 5.6, high effort (Agent tool, `opus56-high`).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b`
(branch `eng9b`). Edits and builds are AUTHORIZED in:
- `tc_signal/src/dlpack_operand.cpp`, `tc_signal/src/dlpack_operand.h`, `tc_signal/src/bindings.cpp`,
  `tc_signal/src/lstm_bindings.cpp`, `tc_signal/src/cuda_guard.h`, `tc_signal/tc_signal/__init__.py`,
  `tc_signal/tc_signal/_conv_backward.py`;
- `tc_signal/tests/test_eng9b_exit.py` (new rows only; no existing assertion changes) and new
  `tc_signal/tests/test_eng9b_f1_*.py`;
- the two R-B4 ports, `artifacts/tx3_f1/INT4_CONTRACT.md` and `tensor_cuda/tests/test_int4_reference_cpu.py`, byte for
  byte only;
- new `scripts/eng9b_f1_*.py`, `artifacts/eng9b_f1/`, `tc_signal/build-eng9b-f1/`;
- scratch under `/mnt/ForgeRealm/tmp/eng9bf1_*` (trees, pytest basetemps, archives; point `TMPDIR` there), and under
  `/tmp/eng9bf1_*` only where a gate needs `/tmp`.

**Read-only:** everything else here, including round 1's `scripts/eng9b_*.py`, `artifacts/eng9b/`,
`artifacts/eng9b_rev1/`, `tensor_cuda/build-eng9b/` and `tc_signal/build-eng9b/`, and `tensor_cuda/CHANGELOG.md` and
`tc_signal/CHANGELOG.md` if present (your entry goes in the final report); every other worktree; the production
repository; the consumer roots (grep only).

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- No git writes (read-only git, and `git archive` to a file under your scratch, are allowed). No subagents. No
  background waits: run builds, suites and exports synchronously. Every command under 30 minutes (builds under 60),
  with `timeout` and `nice -n 19`.
- Builds and suite runs over 1 GB run in their own scope: `systemd-run --user --scope -p MemoryMax=12G
  -p OOMPolicy=continue -p CPUWeight=50`, started only with `MemAvailable` at or above 12 GB.
- **GPU:** none. Never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours; run CPU work with it set to `99`.
  Never run `compute-sanitizer`.
- **Disk:** check `df -h /mnt/ForgeRealm /mnt/ForgeRealm/tmp` before each build and each suite tree; stop below 25 GB free
  on `/mnt/ForgeRealm` or 10 GB on `/mnt/ForgeRealm/tmp`.
- **No deletes.** Never run `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete call outside
  `/tmp` and `/mnt/ForgeRealm/tmp`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Lean code:** no comment says what code does or why it is correct; docstrings one line at most. The why goes in the
  CHANGELOG entry in your final report. The Prior Art code-site citation is the one allowed comment.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md (code-site citation, report heading).

## Registration checklist (order-lint)

- **L01:** gcc, cmake and the stand-in compiler: `--version` and a no-op each; a no-op row through the stand-in. nvcc
  12.6 only if a tc_signal build needs it, the same way.
- **L02:** every staged GPU line is dry-run through `forge-gpu-run` to rc 78 before the report.
- **L05:** n/a. No attribution claim.
- **L08:** the reviewer's probes copied byte for byte from `artifacts/eng9b_rev1/probes/` into `artifacts/eng9b_f1/probes/`
  (sha256 checked), any edit listed line by line; round 1's GPU scripts copied the same way to `scripts/eng9b_f1_*`; the
  R-B4 ports byte for byte from `7a562b646` (sha256).
- **L09:** clock files none: no file is compared whole except the R-B4 ports, which are compared by sha256 against git
  objects (no clock or path field in them); GBF6 compares per test ID outcome and message. line 70: "byte for byte"
  (sha256 copy checks, not an identity gate on a run output); line 51: "byte for byte to the same paths" (sha256 against the git object at `7a562b646`); line 63: "copied byte for byte" (the probe copies, sha256 against `artifacts/eng9b_rev1/probes/`); line 67: "byte-identical to `7a562b646` (sha256)" (sha256 of each ported file against its git object, no clock or path field in either).
- **L16:** the cheapest pass for F01 makes public `synchronize()` raise always, the exit runner's own call included,
  which makes the exit loud again: GBF1's runner row and GBF5 (round 1's quiet row) exclude it. For F02, the cheapest
  pass drops the quiet rule whenever the slot is dirty, without consuming the probe's own error: GBF2's clean-slot row
  excludes it. For F03, the cheapest pass marks only the six routes the reviewer named: the census and one GBF3 row per
  route family exclude it. For F04, the cheapest pass edits the citations: GBF4's sha256 check excludes it.
- **L19:** n/a. No array comparison.
- **L20:** n/a. No parameter is calibrated.
- **L21:** write as if public: no personal names, home paths as `$HOME/...`.
- **L25:** the daemon-thread and re-entrant rows order their steps with events or barriers inside the exit window; no
  row depends on timing or scheduling.
- **L32:** n/a. No bounded buffer and no sizing figure.
- **L38:** the changed outputs are the exit line and public `synchronize()`'s outcome; their readers are round 1's GB6
  rows and the six exit-message tests (Part B2's list), which this order keeps unchanged (GBF5), and no test is re-pinned.
  No predecessor seal pins a tc_signal file this order edits (lead grep of `tc_signal/tests` and `scripts/eng9b_*.py` for
  `source_sha256` and `sealed(`: one hit, `scripts/eng9b_rows.py:142`, a record field for the stand-in's source, not a
  seal that refuses).
- **L40:** pytest uses `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/mnt/ForgeRealm/tmp/eng9bf1_*`. Do not
  run `test_terrain_render.py`.
- **L41:** markers as in the mutant table.
- **L46:** n/a. No `/tmp` confinement fix.
- **L48:** every staged GPU line is run by its dry-run gate exactly as written (same script, same argv, plain
  subprocess from the stated cwd); where the CPU host cannot finish a line, the receipt records the first unmet need.
- **L55:** REV1's probes are the instances; GBF0 re-shows them.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your own
  scripts is repaired at most 3 times, each recorded.
- **L58:** CPU work runs with `CUDA_VISIBLE_DEVICES=99`; census `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda
  tensor_cuda/tests tc_signal` first (round 1's `artifacts/eng9b/census/` is the base record); guard: GBF6 skips files
  with a hit and lists them for GBF8; compute-sanitizer never run.
- **L64:** reads: this worktree, the git objects of `7a562b646`, round 1's builds and receipts, the consumer roots
  (grep only), and what the inherited suites read (round 1's GB7 lanes ran them in this layout); the code under test may
  manage its own files inside the writable set.
- **L65:** no deletes, as stated.
- **L67:** builds (SF and three mutant tc_signal builds, about 9 MB each, measured on round 1's
  `tc_signal/build-eng9b/SE`) and receipts stay under 1 GB in the worktree; `df -B1 /mnt/ForgeRealm` at sealing,
  2026-12-21: about 39 GB free. Stop line 25 GB.
- **L74:** filter risk off Codex (Claude seat `opus56-high`): the rows use the LD_PRELOAD runtime stand-in and an injected
  slot error, and the exit path is lifecycle code.
- **L79:** CPU dry runs of staged lines stop before the lease through `FORGE_GPU_DRY_RUN=1` in the environment of the
  `forge-gpu-run` call (rc 78).
  - L79 budget: every staged suite part has --min 480 <= --max 540 - margin 60, and its dry-run budget 540 >= min.
  - L79 (run time): --min 480 >= each part's run (basis: round 1's GB8 `tcs_E_*` parts in
    `artifacts/eng9b/gpu/tcs_E_*/LINE_RUN.json`); retry on 75 (lease not taken): only a line with no `RESULT.json` under
    `artifacts/eng9b_f1/gpu/<line>/`.
  - L79 (host proof): the suite step prepared on the CPU build under the stand-in -> `artifacts/eng9b_f1/HOST_PROOF.json`.
  - L79 (lease side): every staged line run from its sealed argv with the device nodes absent (bubblewrap, as round 1's
    `LEASE_SIDE.json`) -> `artifacts/eng9b_f1/LEASE_SIDE.json`.
- **L81:** source records: REV1's `probe_tcs_exit.json` and `probe_p4_all.json` record exit codes, stdout and stderr per
  probe and the slot values printed; no tensor values.
- **L82:** the writable set above; the write list in the report comes from an observed `git status --ignored`.
- **L89:** routes into the quiet rule: the exit hook runner and public `synchronize()` (the two callers of
  `synchronize_and_release_all`), and every device route of R-B3 into the mark; GBF1 to GBF3 cover each.
- **L90:** caller roles: the exit hook, public callers in tc_signal, consumer callers from the operand census, counted per
  role.
- **L99:** cites are from REV1 at `c89d32bf4`; GBF0 re-locates them at `eb59f90f8`.
- **L103:** each staged line refuses, before any lease, a module whose sha256 differs from the registered SE or SF module
  or engine E; the report gives a sha256 map of `tc_signal/src` and the tc_signal package for Build SF against the tip.
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** builds and suites in their own scope (Claude seat); GPU lines through `forge-gpu-run` only, run by the lead.
- **L117:** n/a. No gradient change.
- **L118:** consumers of the changed rule: round 1's GB6 rows and the six exit-message tests (GBF5 keeps them), round 1's
  `EXPECTED_CHANGES.json`, and the GB8 `tc_signal` series (GBF8).
- **L119:** blocking = a named producing path through tc_signal's exit hook or a public entry, shown by a probe or row;
  a case shown only by an edited input no code of ours writes is hardening, fixed once and lead-verified; the confirm
  review covers this round's diff (`eb59f90f8..<F1 tip> -- tc_signal tensor_cuda/tests artifacts/tx3_f1`) and REV1's
  findings only.
- **L126:** n/a (no inherited test reads live run state).
- **L125:** each staged line's step script runs `forge-gpu-lease-check --require-held` as its first statement, before it
  imports the engine or any CUDA library and before it touches `CUDA_VISIBLE_DEVICES`, and refuses on a non-zero exit;
  the report cites that file:line per script.
- **L127:** Claude seat: the final message is the report; the lead files it at `artifacts/eng9b_f1/REPORT.md`.
- **L128:** n/a (no arm-swapping runner).
- **L162:** oracle Build SE's observed outcome (GBF0) and rulings R-B1 to R-B3 (SF) for the reviewer's probes and round
  1's GB6 rows; adaptations module and stand-in paths only, each listed (cases, expected strings and assertions never
  change); refusal order: public `synchronize()` raises before any release work, then the exit rule.
  L162 copied: scripts read `artifacts/eng9b_rev1/probes/probe_tcs_exit.py` and `probe_p4_all.py` (the lead read their
  recorded JSON outputs; the seat runs each once on SE at GBF0) -> records; degenerate expected outputs none (on SF the
  GBF1 to GBF3 rows judge, not the probes).
- **L163:** scripts the seat writes or edits print paths via `os.path.relpath(path, ROOT)` (never `Path.relative_to`);
  static root guard: none in Project-Tensor; the L189 clean-export run companion -> seat.
- **L164:** floors guard each build and suite tree (jobs over 1 GB); on a miss wait 20 min in 60-second steps, then
  STOP and report.
- **L175:** proceed rule present (Registration checklist, L175): lead-run cases are GBF8's lines; a finding that only
  moves a case, companion or suite to the lead is recorded with its id and a static witness in
  `artifacts/eng9b_f1/LEAD_RUN_ADDED.json` and the seat continues; it stops only for a CPU gate FAIL, a build that still
  fails after 3 repairs, a public signature change, an existing assertion change, R-B4's missing import, or a disk floor.
- **L189:** clean-export run `artifacts/eng9b_f1/GBF6_CLEAN_EXPORT.json` (to be written: the new and changed test files
  run from a git archive of F as well as in the worktree); inputs: tracked `tensor_cuda/tests/support/eng8_fakert.c`
  and `eng8h_fakert.c` (as round 1's `scripts/eng9b_rows.py`) and `tensor_cuda/tests/int4_reference.py` / built the SF tc_signal module and round 1's engine E module /
  skip-when-absent as round 1's `test_eng9b_exit.py`, any new one listed by file:line.
- **L191:** fixture run `artifacts/eng9b_f1/VERDICT_FIXTURES.json` (row shapes pass, fail, missing receipt, wrong module
  sha256; hand-made rows in the recorded format, approved only in that receipt); name check
  `artifacts/eng9b_f1/NAME_CHECK.txt` (every script and path named in `GPU_LINES.json` exists in F's export); import test
  `tensor_cuda/tests/test_eng9b_f1_verdict_import.py::test_import` (the new scripts import with `-B -P`).
- **L196:** trees, basetemps and archives go on `/mnt/ForgeRealm/tmp/eng9bf1_*` (FR-TMP). One suite tree measured at
  721,197,667 bytes (`du -sb /tmp/eng9b_tree_E`, round 1) and one basetemp at 400,484,277 bytes (`/tmp/eng9b_pt`); at
  most two trees and two basetemps at once, about 2.3 GB. FR-TMP had 42.4 GB free at sealing (`df -B1`, 2026-12-21),
  stop line 10 GB. The seat clears its own FR-TMP and `/tmp` copies after the step that uses them.

## Done

Your final message gives:
- what changed (file:line) and each gate's verdict with its receipt path;
- `DEVICE_ROUTES.json` in summary (routes, marking sites, any route judged not device work and why);
- the mutant table with killing rows and markers;
- module sha256 of SF and each mutant build, and the SB, SE and engine E sha256 checks;
- `EXPECTED_CHANGES.json` and the GBF6 result per lane;
- the R-B4 review check (each `7a562b646` REV3 finding: applies to the new test file or not, and what you did);
- the staged GPU lines and their dry-run exits;
- a consumer notice addition for R-B1, if any consumer could see a difference;
- deviations;
- every file written;
- the CHANGELOG entry;
- a "Prior art" heading.
