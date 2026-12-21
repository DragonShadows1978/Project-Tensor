# ENG9A-F1: fix ENG9A-REV1's findings (requires_grad snapshot per backward, the mirror checkpoint row, lean comments)

**Dispatched 2026-12-21** on branch `eng9a`, worktree `tensor_fork_apa_wt_s0y`, from `ad0920d45` (ENG9-A `87dbcca16`
plus the REV1 receipts). This is a fix round. Its GPU lines are staged for the lead; the seat runs none.

## Why

ENG9A-REV1 (Gemini, receipts `ad0920d45`, `artifacts/eng9a_rev1/REPORT.md` and `findings.json`) found no BLOCKING or
MAJOR item: every accumulating closure targets only direct forward parents. It found two MINOR items and one NIT. Real
findings are fixed, never waived; all three are fixed in this one round.

- **F01 (MINOR).** `Variable::accumulate_grad` (`autograd.cpp:102`) tests `requires_grad` live, while `backward_impl`
  builds its traversal order from the flags at entry (`:229-243`). A `requires_grad` change made during a running
  backward (inside a VJP callback or a checkpoint replay) then gives a partial leaf gradient (one branch adds, another
  skips), or leaves `.grad` on a non-leaf the traversal excluded (`:282` never clears it). The reviewer's probes on
  Build E show both. No product or consumer does this today.
- **F02 (MINOR).** `test_eng9a_autograd_state.py:150` lists the checkpoint flip "input frozen after the forward" (which
  Build B already handled) but not its mirror, "input frozen at the forward, unfrozen before backward", the direction
  where Build B leaked `.grad` and ENG9-A newly blocks it.
- **Round 1's GA6-Voice (FAIL as registered, lead fault).** In T27 (2026-12-21) all 11 round-1 GPU lines exited 0.
  GA3, GA5 (34 registered differences, 0 unexpected) and GA6-GRAPA (338 arrays bitwise equal, B against B clean)
  passed. GA6-Voice: 275 arrays, 0 mismatches E against B and B against B, no cached weight with `.grad`, but FAIL on
  L19 for `kmodel.decoder.F0_conv.bias` and `N_conv.bias`: each is a one-element array, which can never be
  "non-constant". The receipt does not record whether those values are nonzero. The order's L19 rule was not defined
  for one-element arrays; R-F8 below defines it, and GF7's Voice line re-answers it.
- **F03 (NIT).** `autograd.h:38` keeps a now-false what-comment (`// grad += unbroadcast(g, data.shape)`), with more
  what-comments at `:29`, `:31`, `:32` and `:67`; the test file's docstring (`:1-12`) is longer than one line.

## Lead rulings

- **R-F5 (F01).** R-F1 = B is made exact: "still requires grad at backward" means **at the start of that backward
  call**. `backward_impl` takes the set of Variables that may receive a gradient (active edge and `requires_grad` at its
  entry, the same set its traversal uses) and makes it visible to `accumulate_grad` through the thread's running
  backward (saved and restored around nested backward calls, such as checkpoint replay, each of which takes its own
  snapshot at its own entry). A `requires_grad` change during a running backward takes effect from the next backward
  call. Under this rule, the reviewer's scenarios give:
  - leaf frozen before `backward()` and unfrozen inside a callback: no branch adds a gradient;
  - leaf trainable at `backward()` and frozen inside a callback: every branch adds (the full gradient);
  - non-leaf excluded at entry and unfrozen inside a callback: it receives no `.grad`.
  No new refusal is added.
- **R-F6 (F02).** Add the mirror row `checkpoint_input_frozen_then_unfrozen` to the flip rows. Under R-F1 = B the input
  was inactive at the forward, so it gets no `.grad` after it is unfrozen; Build B gives it one.
- **R-F7 (F03).** Remove the false and the what-comments in `autograd.h` (keep every Prior Art code-site citation) and
  cut the test file's docstring to one line, with the parse-identity check as in round 1.
- **R-F8 (L19 for one-element arrays).** In GF7's consumer lines, an array of one element passes L19 when it is nonzero;
  an array of two or more elements passes when it is nonzero and non-constant. The receipt records, per array, its
  element count and its L19 class (zero, constant, varying), so the verdict can be re-read.
- **Stop and report** if R-F5 needs a Python product change or a change to any closure.

## Gates (registered here, before any after-run)

| Gate | Pass condition |
|---|---|
| GF0 reproduce | On Build E (`993b2a06…`), the reviewer's three scenarios (REV1 F01 producing path, both leaf orders and the non-leaf row) show the desync; on Build B the F02 mirror row leaks `.grad` |
| GF1 F01 rows | On Build F, the three scenarios give the R-F5 results above (as rows in `test_eng9a_autograd_state.py` or a new `test_eng9a_f1_*.py`; host-tensor rows on CPU where the reviewer's probe ran without a GPU, stand-in rows otherwise), plus a nested-checkpoint row whose inner snapshot differs from the outer |
| GF2 F02 row | `checkpoint_input_frozen_then_unfrozen`: `.grad` defined on B, `None` on F |
| GF3 ENG9-A rows | Every GA1, GA2 and GA3 CPU row of round 1 passes unchanged on F |
| GF4 suite, CPU lanes 99 and empty | Per test ID, E against F: 0 differences outside the new IDs, which you register in `artifacts/eng9a_f1/EXPECTED_CHANGES.json` before the first F run |
| GF5 lean check | Comment-stripped tokens of `autograd.h` and the test file equal before and after the R-F7 removals; every Prior Art citation kept |
| GF6 mutants | each killed by its named row, with the marker showing the row ran the mutated line |
| GF7 GPU lines (staged) | `ga3_F`, `ga6_voice_F`, `ga6_grapa_F` (B against F, the same rules as round 1's GA3 and GA6) and the `gpu_F` suite series (per test ID against round 1's `gpu_B` series where it completed, else a new `gpu_B` series), each dry-run to rc 78 |
| GF8 write and scope audit | `git status --porcelain --ignored` lists only the writable set |

## Mutants

Each prints `ENG9AF1_MUTANT_LINE <id>` on stderr from inside the mutated branch (L41); the killing row captures it.

| Mutant | Killing assertion |
|---|---|
| mF1: `accumulate_grad` tests the live `requires_grad` (round 1's rule) | GF1 "trainable at backward, frozen in a callback": the full gradient is not delivered |
| mF2: the running backward's snapshot is cleared, not restored, after a nested backward | GF1 nested-checkpoint row (or GF2): the outer operand's `.grad` is wrong |
| mF3: the running node is set to null, not restored, after the nested replay | GF2 mirror row: `.grad` is defined |

## CPU and GPU lines

- **CPU (the seat runs them):** GF0 to GF6 and GF8.
- **GPU (the seat stages, the lead runs):** GF7. Write the lines in `artifacts/eng9a_f1/GPU_LINES.json` in round 1's
  form (`scripts/eng9a_gpu_line.py` copied to `scripts/eng9a_f1_gpu_line.py` and its step and verdict scripts likewise,
  byte for byte, then edited, with every changed line listed), with a verdict script the lead runs after. Dry-run each
  through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` (rc 78).

## Mechanism & scope

- **Measures:** whether each operand's gradient follows R-F1 = B with R-F5's entry snapshot, including when flags change
  during a running backward and across nested backward calls; the mirror checkpoint row; the lean pass.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/artifacts/eng9a_rev1/REPORT.md`
- **Exercises:** `backward_impl`, `accumulate_grad`, the running node and the new snapshot, checkpoint replay, the VJP
  callback path, on Build F against Builds E and B (all from git archives), host-tensor and stand-in rows on CPU, and
  staged GPU lines including the two consumer lines.
- **Does not cover:** the saved-version check (ENG9-C); grad mode (unchanged from round 1); performance; ENG9-B.
- **Operand census:** REV1's closure list (62 closures, 76 sites, all direct-parent targets) and the three callers of
  `backward_impl` (Python `backward`, checkpoint replay, the self-test); consumers' trained operands as round 1's L117.
- **Baseline isolation:** Build B (`227d57a5…`) and Build E (`993b2a06…`) from round 1, reused after a sha256 check;
  Build F from a git archive of your tip state (product and test files only), with its module sha256; never the live
  worktree.
- **Required evidence:** under `artifacts/eng9a_f1/`: gate receipts GF0 to GF8, the mutant table with killing rows,
  build records with module sha256, `EXPECTED_CHANGES.json`, `GPU_LINES.json` and the dry-run, host-proof and
  lease-side receipts.
- **Forbidden configuration:** GPU work by the seat; edits outside the writable set; any change to an existing
  assertion; Python product changes; any edit to round 1's `scripts/eng9a_*.py`, `artifacts/eng9a/` or
  `tensor_cuda/build-eng9a/`; git writes; deletes.

## Where to work

**Seat:** Claude Opus 5.5, high effort (Agent tool).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y`
(branch `eng9a`). Edits and builds are AUTHORIZED in:
- `tensor_cuda/src/autograd.cpp`, `tensor_cuda/include/tc/autograd.h`;
- `tensor_cuda/tests/test_eng9a_autograd_state.py` (new rows and the one-line docstring only; no existing assertion
  changes) and new `tensor_cuda/tests/test_eng9a_f1_*.py`;
- new `scripts/eng9a_f1_*.py`, `artifacts/eng9a_f1/`, `tensor_cuda/build-eng9a-f1/`;
- scratch under `/tmp/eng9af1_*`. Point `TMPDIR` there.

**Read-only:** everything else here, including round 1's `scripts/eng9a_*.py`, `artifacts/eng9a/` and
`tensor_cuda/build-eng9a/`, and `tensor_cuda/CHANGELOG.md` (your entry goes in the final report); every other worktree
(`tensor_fork_apa_wt_eng9b` has another seat in it); the production repository; the consumer roots (read only).

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- No git writes (read-only git and `git archive` to a file under `/tmp/eng9af1_*` are allowed). No subagents. No
  background waits: run builds, suites and exports synchronously. Every command under 30 minutes (builds under 60),
  with `timeout` and `nice -n 19`.
- Builds and suite runs over 1 GB run in their own scope: `systemd-run --user --scope -p MemoryMax=12G
  -p OOMPolicy=continue -p CPUWeight=50`, started only with `MemAvailable` at or above 12 GB.
- **GPU:** none. Never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours; run CPU work with it set to `99`.
  Never run `compute-sanitizer`.
- **Disk:** check `df -h /mnt/ForgeRealm` before each build; stop building below 40 GB free.
- **No deletes.** Never run `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete call outside
  `/tmp`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Lean code:** no comment says what code does or why it is correct; docstrings one line at most. The why goes in the
  CHANGELOG entry in your final report. The Prior Art code-site citation is the one allowed comment.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md (code-site citation, report heading).

## Registration checklist (order-lint)

- **L01:** nvcc 12.6, gcc, cmake: `--version` and a no-op each; a no-op row through the stand-in.
- **L02:** every staged GPU line is dry-run through `forge-gpu-run` to rc 78 before the report.
- **L05:** n/a. No attribution claim.
- **L08:** round 1's GPU line, step and verdict scripts are copied byte for byte to `scripts/eng9a_f1_*`, then every
  changed line is listed with sha256 before and after; REV1's probe commands, if reused, are copied the same way into
  `artifacts/eng9a_f1/`.
- **L09:** clock files none: no file is compared whole; GF7's consumer lines compare gradients per element on same-width
  unsigned views after dtype and shape checks. line 45: "show the desync" (GF0 compares `.grad` definedness and
  host-tensor values per element, no file or clock field); line 70: "byte for byte, then edited" (L08 copy check by
  sha256 and a line diff, not an identity gate).
- **L16:** the cheapest pass refuses any `requires_grad` change during a backward (no snapshot), which the rows of GF1
  catch only if they expect a gradient; GF1's "trainable at backward, frozen in a callback" row expects the full
  gradient, and mF1 excludes the live test. For F02, the cheapest pass adds the row with a `.grad is not None`
  expectation; GF2 requires `.grad` defined on B and `None` on F.
- **L19:** GF7 gradient arrays are checked before comparison under R-F8 (one element: nonzero; two or more: nonzero and
  non-constant), with each array's element count and class in the receipt.
- **L20:** n/a. No parameter is calibrated.
- **L21:** write as if public: no personal names, home paths as `$HOME/...`.
- **L25:** any thread row orders its threads with barriers; no row depends on timing.
- **L40:** pytest uses `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/eng9af1_*`. Do not run
  `test_terrain_render.py`.
- **L41:** markers as in the mutant table.
- **L46:** n/a. No `/tmp` confinement fix.
- **L48:** every staged GPU line is run by its dry-run gate exactly as written (same script, same argv, plain
  subprocess from the stated cwd); where the CPU host cannot finish a line, the receipt records the first unmet need.
- **L55:** REV1's probes (F01 evidence) and the F02 producing path are the instances; GF0 re-shows them.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your own
  scripts is repaired at most 3 times, each recorded.
- **L58:** CPU work runs with `CUDA_VISIBLE_DEVICES=99`; census `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda
  tensor_cuda/tests` first (round 1's `artifacts/eng9a/L58_CENSUS.txt` is the base record); guard: GF4 lists files with a
  hit for the GPU lane; compute-sanitizer never run.
- **L65:** no deletes, as stated.
- **L67:** builds (F and the 3 mutant builds) and receipts stay under 2 GB; `df -B1 /mnt/ForgeRealm` at sealing,
  2026-12-21: about 47 GB free. Stop line 40 GB before each build.
- **L79:** CPU dry runs of staged lines stop before the lease through `FORGE_GPU_DRY_RUN=1` in the environment of the
  `forge-gpu-run` call (rc 78).
  - L79 budget: every staged line has --min 180 <= --max 540 - margin 60 (ga3_F, ga6 lines) or --min 480 <= --max 540
    - margin 60 (suite parts), and its dry-run budget 540 >= min.
  - L79 (run time): each line --min 180 >= its run (basis: round 1's ga3_E ran in 19 s; round 1's GA6 and suite lines
    as recorded in `artifacts/eng9a/gpu/*/LINE_RUN.json`) and --min 480 >= each suite part's run; retry on 75 (lease
    not taken): only a line with no `RESULT.json` under `artifacts/eng9a_f1/gpu/<line>/`.
  - L79 (host proof): GF7's 2 consumer steps x their engine call sites prepared on the CPU build at the consumers' own
    shapes under the stand-in -> `artifacts/eng9a_f1/HOST_PROOF.json`.
  - L79 (lease side): every staged line run from its sealed argv with the device nodes absent (bubblewrap, as round 1's
    `LEASE_SIDE.json`) -> `artifacts/eng9a_f1/LEASE_SIDE.json`.
- **L81:** source records: REV1's probes record `.grad` definedness and host-tensor values for the two leaf scenarios
  and definedness only for the non-leaf row; round 1's GPU receipts record gradients as stated in their RESULT.json.
- **L82:** the writable set above; the write list in the report comes from an observed `git status --ignored`.
- **L89:** routes into accumulation: every closure (all direct-parent targets per REV1), `attach_vjp`, `checkpoint`
  and its replay, the self-test caller of `backward_impl`; GF1 and GF2 cover the callback and replay routes.
- **L90:** caller roles from S0-A's `CALLER_CENSUS.json`, counted per role.
- **L99:** cites are from REV1 at `87dbcca16`; GF0 re-locates them at `ad0920d45`.
- **L103:** each staged line refuses, before any lease, a module whose sha256 differs from the registered B, E or F
  module; the report gives a full-tree sha256 map of `tensor_cuda/src`, `tensor_cuda/include` and the Python package
  for Build F against the branch tip.
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** builds and suites in their own scope (Claude seat); GPU lines through `forge-gpu-run` only, run by the lead.
- **L117:** trained operands per consumer as round 1 (Voice views, `s_d`, operands; GRAPA `model.parameters()`; GRM
  scribe student parameters); GF7's consumer lines cover Voice and GRAPA.
- **L118:** consumers of the changed rule: round 1's GA1 to GA3 rows (GF3 keeps them), the R-F3 row, and the GA4 and
  GA5 expectation tables.
- **L125:** each staged line's step script runs `forge-gpu-lease-check --require-held` as its first statement, before it
  imports the engine or any CUDA library and before it touches `CUDA_VISIBLE_DEVICES`, and refuses on a non-zero exit;
  the report cites that file:line per script.
- **L127:** Claude seat: the final message is the report; the lead files it at `artifacts/eng9a_f1/REPORT.md`.
- **L128:** n/a (no arm-swapping runner).
- **L164:** floors guard each build (a job over 1 GB); on a miss wait 20 min in 60-second steps, then STOP and report.
- **L175:** proceed rule present (Registration checklist, L175): lead-run cases are GF7's lines; a finding that only
  moves a case, companion or suite to the lead is recorded with its id and a static witness in
  `artifacts/eng9a_f1/LEAD_RUN_ADDED.json` and the seat continues; it stops only for a CPU gate FAIL, a build that still
  fails after 3 repairs, a needed Python product or closure change, or the disk floor.
- **L189:** clean-export run `artifacts/eng9a_f1/GF4_CLEAN_EXPORT.json` (to be written: the new and changed test files
  run from a git archive of F as well as in the worktree); inputs: tracked `tensor_cuda/tests/support/eng8h_fakert.c`
  and `scripts/eng8h_gh0_lint.py` / built the F module / skip-when-absent as round 1 (`test_eng9a_autograd_state.py:273`
  and `:392`), any new one listed by file:line.
- **L191:** fixture run `artifacts/eng9a_f1/VERDICT_FIXTURES.json` (row shapes pass, fail, missing receipt, wrong module
  sha256; hand-made rows in the recorded format, approved only in that receipt); name check
  `artifacts/eng9a_f1/NAME_CHECK.txt` (every script and path named in `GPU_LINES.json` exists in F's export); import
  test `tensor_cuda/tests/test_eng9a_f1_verdict_import.py::test_import` (the new scripts import with `-B -P`).

## Done

Your final message gives:
- what changed (file:line) and each gate's verdict with its receipt path;
- the mutant table with killing rows and markers;
- module sha256 of F and each mutant build, and the B and E sha256 checks;
- `EXPECTED_CHANGES.json` and the GF4 result per lane;
- the staged GPU lines and their dry-run exits;
- a consumer notice addition for R-F5, if any consumer could see a difference;
- deviations;
- every file written;
- the CHANGELOG entry;
- a "Prior art" heading.
