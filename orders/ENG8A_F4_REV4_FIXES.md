# ENG8A-F4: fix ENG8A-REV4's findings (implementing round, lab)

Follows:
- `orders/ENG8A_F3_REV3_FIXES.md` (R-K1 to R-K6), whose seat round is `80f705b20`;
- the confirm review `artifacts/eng8a_rev4/REPORT.md` and `findings.json` (Codex seat, `3c6d5ab70`).

F3's staged GPU lines were not run. This round restages every GPU line.

ID reuse: none. The rulings here are R-L1 to R-L5.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`
(branch `eng8a`, at the commit carrying this order). Edits, builds and CPU runs are AUTHORIZED, limited to:
- **product:**
  - `tensor_cuda/src/ops.cpp`: R-L1 only, plus any `tensor_cuda/src/` helper R-L1 needs for a rank-free select;
  - `tensor_cuda/tensor_cuda/functional.py`: R-L2 only.
- **tests:** `tensor_cuda/tests/test_eng8a_stand_in.py` and `tensor_cuda/tests/test_eng8a_gpu.py`, new rows only.
- **lab:**
  - new `scripts/eng8af4_*.py`;
  - everything under `artifacts/eng8a_f4/`;
  - the build directory `tensor_cuda/build-eng8a/I/`.
- **on the root disk:**
  - mutant builds only under `/tmp/eng8af4_mut/`;
  - scratch only under `/tmp/eng8af4_*`. Point `TMPDIR` there for every command.
- **logs:** `logs/eng8af4_*`.

**Read-only:**
- every other file here, including `artifacts/eng8a_f3/` and the review receipts;
- Builds B, E, F, G and H in `tensor_cuda/build-eng8a/`, and `/tmp/eng8af1_*` to `/tmp/eng8af3_*`;
- every other worktree, and the production repository. Another seat works in `tensor_fork_apa_wt_eng8h`; it is off
  limits;
- the consumer roots, grep only: `/mnt/ForgeRealm/GraftRepository/core`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and
  `/mnt/ForgeRealm/Project-Voice/engine`.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.

**GPU:** you run no GPU work of any kind. You stage GPU lines and dry-run them; the lead runs them.

## Why

F3's `nan_to_num` backward keeps a handle to the input's storage and reads it at backward time. That causes two
findings:
- **REV4-F01 (BLOCKING):** an in-place write between forward and backward changes the finite mask, and so the
  gradient.
- **REV4-F02 (MAJOR):** `where_nd` has a rank-8 ceiling, so a rank-9 input whose forward succeeds now fails in
  backward. Build G served it.

**REV4-F03:** a raising metaclass `__name__` escapes the named refusal. **REV4-F04** is ruled, not fixed (R-L3).
**REV4-F05** is a census locator.

Engine-wide, every op whose backward reads a saved input shares REV4-F01's aliasing. The lead registers that
separately (a saved-input version check, as PyTorch's version counters do). This round makes `nan_to_num` read nothing
at backward time, so it does not add a new instance.

## Lead rulings (binding)

- **R-L1 (REV4-F01, REV4-F02), `nan_to_num`'s mask is taken at forward time:**
  - When the input requires grad, the forward also computes the input's finite mask and the backward captures that
    mask, not the input. The backward reads no storage the caller can write.
  - The backward's select works at any rank the forward accepts: flatten, select, restore the shape, or a rank-free
    elementwise select.
  - Results:
    - the incoming gradient where the input was finite at forward time, and 0 where it was NaN or ±inf;
    - unchanged by any later write to the input;
    - rank 9 and above, and empty tensors, served as Build G served them.
  - When the input does not require grad, the forward does no extra work.
- **R-L2 (REV4-F03):** the named refusal reads the argument's type name without running caller code. For example, use
  the type's own `__name__` slot via `type.__dict__['__name__'].__get__(type(arg))`, or an equivalent that bypasses a
  metaclass property.
- **R-L3 (REV4-F04), ruled:** R-K2 converts `Exception` subclasses only. A `BaseException` that is not an `Exception`
  (`KeyboardInterrupt`, `SystemExit`, a caller-defined one) propagates unchanged, as Python convention requires. No
  code change; note it in the CHANGELOG entry.
- **R-L4 (REV4-F05):** correct the census locator for the `bp::Scope` site to Build I's line. Write
  `artifacts/eng8a_f4/CLEANUP_CENSUS.json`.
- **R-L5, scope:**
  - No message changes.
  - No result changes on an input Build H handled correctly, other than R-L1's restoration of G's behaviour for rank 9
    and above.
  - R-K1 to R-K6 stand as amended here.

## Gates (registered before any after-run)

- **GL0, reproduce first,** on Build H before any edit:
  - REV4-F01: a staged GPU row (forward, an in-place write of +inf to the input, backward), with the gradient that
    results;
  - REV4-F02: the rank-9 empty CPU row;
  - REV4-F03: the raising-metaclass row.
- **GL1 (CPU), on Build I:**
  - the rank-9 empty row and a rank-9 one-element row are served (no rank error), with the gradient's shape and
    values as G's;
  - the raising-metaclass row gives the named TypeError with 0 CUDA calls.
- **GL2 (CPU), suite per test ID, Build H against Build I:** identical outcomes, except the IDs whose change this round
  causes. Those come from the observed after-run of I (L186), and each is registered in
  `artifacts/eng8a_f4/INTENDED_CHANGES.json`, with its ruling, before the gate's verdict. An unexplained change is a
  STOP.
- **GL3 (GPU, staged):**
  - REV4-F01's in-place rows on I, both directions: a finite value written over by inf keeps its gradient, and an inf
    written over by a finite value stays 0;
  - F3's `nan_to_num` gradient rows and R-G2's row;
  - R-F5's rows, F1's F01 and F02 rows, and the C++ rows;
  - GA4 and GA5's rows, with finite-V records compared bitwise with F's T22 records;
  - the suite per test ID, F (T22) against I, in shards of at most 480 s each.
- **GL4, mutants.** `artifacts/eng8a_f4/MUTANTS.json` is written before any mutant runs, with markers as before.

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | mL1 | the backward reads the input's storage again | GL3 in-place row (GPU) |
  | mL2 | the select is rank-limited again | GL1 rank-9 row |
  | mL3 | the type name read through the metaclass property | GL1 raising-metaclass row |

- **GL5:** the census locator is corrected.
- **GL6, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`.

**Registered acceptance:**
- **The seat's part passes when:** GL0 to GL2, GL4's CPU kills, GL5 and GL6 pass, and GL3 and the GPU mutant are
  staged and dry-run clean.
- **The round is ACCEPTED when:** the lead's GPU lines pass.
- **After that:** a diff-only confirm review.

## Builds

- **Build H:** `tensor_cuda/build-eng8a/H/` (module `25b7a425...`), read-only; it is the reference. Build G
  (`00dd2070...`) is the reference for R-L1's rank-9 restoration.
- **Build I:** this round's tree, built out of tree into `tensor_cuda/build-eng8a/I/` with the earlier rounds' build
  script, from a `git archive`-equivalent copy plus your changes.
- **Mutant builds:** under `/tmp/eng8af4_mut/<id>/`.

## Mechanism & scope

- **Measures:**
  - `nan_to_num`'s gradient against later writes to its input, and at any rank;
  - `causal_pv`'s named refusal against a raising metaclass;
  - the census locator.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/orders/ENG8A_F3_REV3_FIXES.md`
- **Exercises:**
  - Build I against Builds H and G;
  - host rows;
  - staged GPU lines.
- **Does not cover:**
  - the engine-wide saved-input version check (registered separately);
  - ENG8-H and NARROW;
  - speed;
  - promotion.
- **Required evidence:**
  - the diff, per ruling;
  - build receipts with module sha256s;
  - GL0 to GL2 and GL5 results;
  - `INTENDED_CHANGES.json`;
  - `MUTANTS.json` and `MUTANT_RESULTS.json`;
  - the staged GPU lines with dry-run exits;
  - the CHANGELOG entry.
- **Operand census:** F3's `nan_to_num` census re-checked, and every test that calls a changed function.
- **Baseline isolation:** Build H is the reference, and Build G for rank 9. F's T22 GPU records are the finite-V
  baseline. Production is read-only.
- **Forbidden configuration:**
  - any message change;
  - any result change other than R-L1's;
  - an edit to an existing test row;
  - edits outside the writable set;
  - git writes;
  - deleting anything outside `/tmp`.

## Machine rules

As ENG8A-F4's, with these changes:
- **Disk:**
  - `/mnt/ForgeRealm`: stop below 25 GB free. `df -B1` read 41,994,059,776 bytes free at 2026-12-15 09:50.
  - the root disk: stop below 20 GB free. It read 59,494,301,696 bytes free at the same time.
- **Other seats:** another seat (ENG8H-F2, in `tensor_fork_apa_wt_eng8h`) builds and runs suites at the same time.
  Start builds and suites only with `MemAvailable` at or above 12 GB. On a miss, wait 20 minutes in 60-second steps,
  then STOP.
- **GPU lines:** stage them in `artifacts/eng8a_f4/GPU_LINES.json` with the label `eng8af4-<line>`. They write under
  `artifacts/eng8a_f4/gpu/<line>/`.

## Registration checklist (order-lint)

- **L01:** the instruments as ENG8A-F3. Run each with `--version`, plus the stand-in's control row, first.
- **L09:** clock files none: no gate compares a file carrying clock fields.
  - line 82: GL0's "reproduce" compares each finding's observed signal with the review's receipt: the gradient after
    the write, the rank error text, the exception type and text. No clock fields.
  - line 91: GL2's "identical outcomes" compares each test ID's outcome only, never logs or timings.
  - line 261: "the reproduction receipts (GL0)" are the records of line 82's compares.
- **L12:** the inherited gate is the test suite per ID, H against I. Intended changes come from the observed after-run
  and are registered before the verdict (L186).
- **L16:** the cheapest pass would special-case rank 9. GL3's in-place rows exclude a backward that still reads the input,
  and GL1's one-element rank-9 row excludes an empty-only path.
- **L19:** GPU arrays are checked nonzero and non-constant at full width before any comparison. For gradient rows that
  are 0 by design at non-finite positions, the check covers the finite positions.
- **L35:** your registrations may fix cases and seeds. They may not remove, narrow or reclassify anything a gate
  covers. If a clause cannot hold as written, stop and report RED; do not substitute another mechanism.
- **L38:** existing tests do not change. New rows only.
- **L41:** each mutant names its expected failing assertion in `MUTANTS.json`, written before it runs.
- **L48:** before staging, drive each line's post-device code on constructed results, and list those steps in
  `GPU_LINES.json`.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your
  own scripts is repaired at most 3 times, each recorded.
- **L58:** CPU rows run with `CUDA_VISIBLE_DEVICES=99`. CUDA_VISIBLE_DEVICES overrides: census
  `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests scripts` before the first run. Guard: no
  CPU row imports a file with a hit outside a lease. compute-sanitizer is never run.
- **L64:** reads are this worktree and the consumer roots (grep only).
- **L67:** NVMe stop 25 GB, root-disk stop 20 GB (dispatch readings above). The component that checks is your build
  and suite driver, before each build and each suite run. On a hit it stops cleanly and writes
  `artifacts/eng8a_f4/STOPPED.txt`.
- **L74:** filter risk off Codex (Claude Opus 5.5 Agent seat). Plain wording: a gradient rule, an argument check and a
  census.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check or the lease; use it once per staged line. The
  dry-run receipt shows no governor row and no lease record.
- **L79 budget:** every staged line has `--min` at most 480 <= `--max` 540 - margin 30 = 510, and its dry-run JSON
  shows budget >= min.
- **L79 (run time):** each line's `--min` >= its estimated run (basis: F's T22 line times in
  `artifacts/eng8a_f1/gpu/*/LINE_RUN.json`). A line estimated over 480 s is split. Retry on rc 75, 76 or 124: the lead
  moves `artifacts/eng8a_f4/gpu/<line>/` to `artifacts/eng8a_f4/gpu/<line>.attempt<k>/`, never deleting it. Any other
  exit is recorded and not retried.
- **L79 (host proof):** before staging, run each step's operand preparation on Build I with the GPU hidden, at the
  smallest geometry that keeps the same code path, up to the first GPU-only call, asserting each entry's preconditions
  -> `artifacts/eng8a_f4/HOST_PROOF.json`, one row per step and call site. One GPU only (RTX 4070 SUPER, 12,282 MiB).
- **L79 (lease side):** every distinct lease-side path is run from the sealed argv after `forge-gpu-run --`, from the
  worktree root, under `bwrap --dev-bind / / --dev /dev` (NVIDIA device nodes absent), with a host-only
  `forge-gpu-lease-check` stand-in that refuses when a GPU is visible -> `artifacts/eng8a_f4/LEASE_SIDE.json`.
  Deferred rows: none.
- **L103:** each staged GPU line refuses, before the lease, a module whose sha256 differs from its build receipt.
- **L104:** no ratio or fraction bar. Every gate is exact.
- **L109:** your helpers run as `python3 -B -P`. None shares a standard-library module name.
- **L114:** big jobs run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude seat). L114 GPU: no
  RLIMIT_AS; the lead runs staged lines in a scope with `MemoryMax=12G` and `OOMPolicy=continue`.
- **L117:** R-L1's trained operand is `nan_to_num`'s input; its gradient is checked against later writes and at rank 9.
- **L118:** the consumers of the changed rule are the `nan_to_num` census and every test that calls a changed function.
- **L119:** every write-once path a staged line creates is listed in `GPU_LINES.json`.
- **L127:** Claude seat: your final message is the report; the lead files it at `artifacts/eng8a_f4/REPORT.md`.
- **L186:** observed in lane 99: after-run of Build H -> 0 differing IDs; list registered before the gate. The baseline
  is ENG8A-F3's GK2 (`artifacts/eng8a_f3/GK2_CPU_COMPARE.json`). This round's list comes from the after-run of I, and is
  registered in `artifacts/eng8a_f4/INTENDED_CHANGES.json` before the gate.
- **All other lessons:** as ENG8A-F3's checklist.

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes (read-only git is allowed). NO subagents. No background waits: run everything synchronously, each
  command under an explicit timeout.
- No deletes outside `/tmp`, in the leave-and-list form. Never kill a process you did not start.
- Use `command grep` in scripts (`grep` is a shell function here). Never put `timeout` in front of `command`; use
  `timeout N /usr/bin/grep`.
- **Lean code:** no comment says what a section does or why it is correct; a bare order tag where a line would look
  wrong is allowed (`// ENG8A-F4`). Put your CHANGELOG entry
  (date, order id, what changed, the rulings, commit left blank) in the final report.
- **Prior Art Directive:** annotate each code site and the report. Known:
  - PyTorch's `nan_to_num` derivative (`grad * isfinite(self)`, derivatives.yaml) and its saved-tensor version
    counters;
  - Python's `operator.index` (PEP 357);
  - scope guards (Alexandrescu and Marginean, 2000);
  - mutation testing (DeMillo, Lipton and Sayward, 1978).

  Write "no prior art known to me" where none applies.

## Done

Your final message contains, verbatim:
- GL0 to GL6, each PASS, FAIL or STAGED;
- the diff summary, per ruling;
- every module sha256;
- the reproduction receipts (GL0);
- GL1 rows and the census change;
- GL2's per-ID result and the intended changes;
- the mutant table;
- each staged GPU line with its dry-run exit;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
