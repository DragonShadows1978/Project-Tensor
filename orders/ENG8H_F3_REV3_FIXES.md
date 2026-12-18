# ENG8H-F3: fix ENG8H-REV3's findings (implementing round, lab)

Follows:
- `orders/ENG8H_F2_REV2_FIXES.md` (R-HG1 to R-HG8), whose seat round is `e06f84b1b`;
- the confirm review `artifacts/eng8h_rev3/REPORT.md` and `findings.json` (Codex seat, `b30b6d62b`).

F2's staged GPU lines were not run. This round restages every GPU line.

ID reuse: none. The rulings here are R-HH1 to R-HH8.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`
(branch `eng8h`, at the commit carrying this order). Edits, builds and CPU runs are AUTHORIZED, limited to:
- **engine sources:** `tensor_cuda/src/{kernels.cu, autograd.cpp, ops.cpp}` and `tensor_cuda/include/tc/{core.h,
  autograd.h}`. Only the changes the rulings name.
- **tests:** `tensor_cuda/tests/test_eng8h_host_guard.py`:
  - new rows;
  - R-HH7's rebase of `test_f1_refused_profile_keeps_the_workspace` (line 386), and no other existing row.
- **lab:**
  - `scripts/eng8h_gh0_lint.py` (R-HH6 only);
  - new `scripts/eng8hf3_*.py`;
  - everything under `artifacts/eng8h_f3/`;
  - the build directory `tensor_cuda/build-eng8h/H/`.
- **on the root disk:**
  - mutant builds only under `/tmp/eng8hf3_mut/`;
  - scratch only under `/tmp/eng8hf3_*`. Point `TMPDIR` there for every command.
- **logs:** `logs/eng8hf3_*`.

**Read-only:**
- every other file here, including `artifacts/eng8h*/` other than `artifacts/eng8h_f3/`;
- Builds B, E, F and G in `tensor_cuda/build-eng8h/`, and `/tmp/eng8hf1_*` and `/tmp/eng8hf2_*`;
- every other worktree, and the production repository. Another seat works in `tensor_fork_apa_wt_s0x`; it is off
  limits;
- the consumer roots, grep only: `/mnt/ForgeRealm/GraftRepository/core`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and
  `/mnt/ForgeRealm/Project-Voice/engine`.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.

**GPU:** you run no GPU work of any kind. You stage GPU lines and dry-run them; the lead runs them.

## Why

The third review found two BLOCKING items:
- **R3-01:** the INT4 profiler's rewind assigns `valid_rows = S - append_rows` unconditionally
  (`kernels.cu:8528-8531`). After a reset, a successful call therefore marks rows valid that were never re-packed:
  - a zero-row call returns before any pack;
  - a call with rows packs only the appended rows.

  This predates ENG8-H. F2 made the zero-row call reachable by serving it as Build B served it.
- **R3-02:** with `from_op` keeping frozen parents (R-HG5), backward traverses a parent by its current `requires_grad`.
  Re-enabling a parent that was frozen when its edge was built sends an old gradient through that edge.

R3-03 and R3-04 are ruled. R3-05 and R3-06 are receipt and lint items. The F1 test that fails by design since R-HG1
(ENG8H-TODO1) is rebased here.

## Lead rulings (binding)

- **R-HH1 (R3-01, H01), the rewind never advances:**
  - Each rewind sets `valid_rows` to `min(the value at the call's entry, S - append_rows)`.
  - A profile call therefore never marks a row valid that it did not pack during the call. R-HG1's restore on an
    exception stays.
  - Rows:
    - the review's input (reset, then an all-host zero-row profile, then an ordinary call): the result equals a fresh
      workspace's;
    - a reset workspace profiled with rows: every row is re-packed or left invalid;
    - an up-to-date workspace profiled as before: the stage times and the final `valid_rows` as Build G.
- **R-HH2 (R3-02), edges keep their construction-time activity:**
  - Backward propagates along an edge only if that edge was active when it was built: at the op's forward, or at
    `attach_vjp`.
  - A parent's current `requires_grad` never re-activates an edge.
  - Frozen parents stay reachable for R-HG5's snapshot, but receive nothing.
  - Rows: the review's two cases. A parent frozen at attachment and re-enabled before backward gets nothing through
    that edge. An already consumed VJP reached only through an inactive edge is not called.
- **R-HH3 (R3-03), ruled:**
  - R-HG5's rollback covers the engine's own writes during backward: accumulation and replacement of `.grad`, and
    clearing intermediates.
  - An in-place write that a user's VJP callback makes to a tensor it holds (for example `x.grad.fill_(7)`) is the
    callback's own action, and is not rolled back. PyTorch rolls back nothing.
  - Note it in the CHANGELOG entry. No code change.
- **R-HH4 (R3-04), ruled:** an output allocation before the refusal matches Build B, which also allocates dk first.
  R-HG3 allows a fresh output allocation before a refusal, so the allocator's error for a 64 GiB dk is accepted. No
  code change.
- **R-HH5 (R3-05):**
  - Complete `MULTI_CALL_CENSUS` with the review's sequences: the profiler with an up-to-date workspace, append_rows=0
    and the split-K path; all-CUDA cross_entropy at extent 1; attention backward variant b in FP16.
  - Add any other sequence on a path the F2 or F3 diff touches that a fresh observation finds.
  - Write it to `artifacts/eng8h_f3/MULTI_CALL_CENSUS.json`.
- **R-HH6 (R3-06):** the lint's diff parser treats only the file-header lines as headers. An added line whose text
  starts with `++` is checked like any other.
- **R-HH7 (ENG8H-TODO1):** rebase `test_f1_refused_profile_keeps_the_workspace` to assert what R-HG1 and R-HH1 now
  require: after the refused or failed profile call, the workspace's `valid_rows` equals its value before the call.
  This is the only existing test that changes. Register the change first.
- **R-HH8, scope:**
  - No message changes.
  - No result changes on an input Build G handled correctly, other than R-HH1's and R-HH2's corrections.
  - R-HG1 to R-HG8 stand, as amended here.

## Gates (registered before any after-run)

- **GHH0, reproduce first,** on Build G before any edit:
  - R3-01, by a stand-in row: `valid_rows` after the call, and the next call's recorded pack range;
  - R3-02, the review's two cases;
  - R3-06, a constructed lint input.

  A finding that does not reproduce is reported with its receipt, and is not a STOP.
- **GHH1 (CPU, stand-in and host), on Build H:** R-HH1's three rows, R-HH2's two rows, and R-HH6's lint row, each with
  its ruling's result.
- **GHH2 (CPU), no regression:** GHG1's rows re-run on H give G's results, except the rows this order changes, listed
  with their rulings before the run.
- **GHH3:** R-HH5's census on H. Every row has its full ordered sequence, and no storage refusal comes after a work
  call.
- **GHH4 (CPU), suite per test ID, Build G against Build H, in both lanes (99 and empty):** identical outcomes, except
  the IDs whose change this round causes, R-HH7's rebase included. Those come from the observed after-run of H (L186),
  and each is registered in `artifacts/eng8h_f3/INTENDED_CHANGES.json`, with its ruling, before the gate's verdict. An
  unexplained change is a STOP.
- **GHH5 (GPU, staged):**
  - GH5 on H;
  - the suite per test ID, F (T22) against H, in shards of at most 480 s each;
  - the cost line (F and H), report only.
- **GHH6, mutants.** `artifacts/eng8h_f3/MUTANTS.json` is written before any mutant runs, with markers as before.

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | mHH1 | the rewind assigns `S - append_rows` again | GHH1 R3-01 row |
  | mHH2 | traversal uses the parent's current flag again | GHH1 R3-02 row |
  | mHH3 | the lint parser drops `+++` lines again | GHH1 R3-06 row |

- **GHH7, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`.

**Registered acceptance:**
- **The seat's part passes when:** GHH0 to GHH4, GHH6's CPU kills and GHH7 pass, and GHH5 is staged and dry-run clean.
- **The round is ACCEPTED when:** the lead's GPU lines pass.
- **After that:** a diff-only confirm review.

## Builds

- **Build G:** `tensor_cuda/build-eng8h/G/` (`850df7ab...`), read-only; it is the reference.
- **Build F:** `tensor_cuda/build-eng8h/F/` (`6a849045...`), read-only; it is the GPU suite baseline, from T22.
- **Build H:** this round's tree, built out of tree into `tensor_cuda/build-eng8h/H/` with the earlier rounds' build
  script copy, from a `git archive`-equivalent copy plus your changes.
- **Mutant builds:** under `/tmp/eng8hf3_mut/<id>/`.

## Mechanism & scope

- **Measures:**
  - the profiler's `valid_rows` after any call;
  - gradient propagation along edges inactive at construction;
  - the call-order census's completeness;
  - the lint parser;
  - the rebased F1 test.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F2_REV2_FIXES.md`
- **Exercises:**
  - Build H against Build G;
  - the stand-in runtime;
  - host rows;
  - staged GPU lines.
- **Does not cover:**
  - R-HH3's and R-HH4's ruled items;
  - cross-CUDA-device checks;
  - ENG8-A's fixes and the narrowing fixes;
  - speed, beyond the reported cost;
  - promotion.
- **Required evidence:**
  - the diff, per ruling;
  - build receipts with module sha256s;
  - GHH0 to GHH4 results;
  - the census;
  - `INTENDED_CHANGES.json`;
  - `MUTANTS.json` and `MUTANT_RESULTS.json`;
  - the staged GPU lines with dry-run exits;
  - the CHANGELOG entry.
- **Operand census:**
  - the callers of `_apa_int4_profile_stages`, `backward` and `attach_vjp` in the package and the consumer roots
    (grep);
  - every test that calls a changed entry.
- **Baseline isolation:** Build G is the reference. F's T22 GPU series is the GPU baseline. Production is read-only.
- **Forbidden configuration:**
  - a message change;
  - a result change other than R-HH1's and R-HH2's;
  - an edit to an existing test row other than R-HH7's;
  - edits outside the writable set;
  - git writes;
  - deleting anything outside `/tmp`.

## Machine rules

- **CPU:** at most one CPU-busy process of yours at a time, at `nice -n 19`. Builds, suite runs and every job over
  1 GB run in their own scope: `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 ...`,
  started only with `MemAvailable` at or above 12 GB. Another seat (ENG8A-F4, in `tensor_fork_apa_wt_s0x`) builds and
  runs suites at the same time. On a miss, wait 20 minutes in 60-second steps, then STOP (L164).
- **Time:** every command under 30 minutes, except builds (under 60) and each per-arm CPU suite run (under 90; split
  it if longer). The round's ceiling is 12 hours of wall time. At the ceiling, stop and report what passed and what did
  not.
- **Disk:**
  - `/mnt/ForgeRealm`: stop below 25 GB free. `df -B1` read 41,913,593,856 bytes free at 2026-12-15 10:05.
  - the root disk: stop below 20 GB free. It read 58,499,555,328 bytes free at the same time.
- **GPU:** never call a GPU step directly, never run `compute-sanitizer`, and never remove or override
  `CUDA_VISIBLE_DEVICES` in a child of yours (use `99` for hidden). A smoke of a staged line is its
  `FORGE_GPU_DRY_RUN=1` dry run (returns 78), nothing else.
  - Stage each line in `artifacts/eng8h_f3/GPU_LINES.json` as
    `forge-gpu-run --min <at most 480> --max 540 --label eng8hf3-<line> -- timeout <at most 500>s ...`.
  - Each step script runs `forge-gpu-lease-check --require-held` before it imports the engine, refuses on a non-zero
    exit, and refuses a module whose sha256 differs from its build receipt.
  - Each line writes under `artifacts/eng8h_f3/gpu/<line>/` and refuses to start if that directory exists.

## Registration checklist (order-lint)

- **L01:** the instruments as ENG8H-F2. Run each with `--version` (`forge-gpu-run --status --min 30 --max 540`), plus
  the stand-in's control row, first.
- **L09:** clock files none: no gate compares a file carrying clock fields.
  - line 99: GHH0's "reproduce" compares each finding's observed signal with the review's receipt: `valid_rows`, the
    next call's pack range, a parent's gradient, or the lint verdict. No clock fields.
  - line 104: "does not reproduce" is the same per-finding signal compare; a miss is reported, not gated.
  - line 111: GHH4's "identical outcomes" compares each test ID's outcome only, never logs or timings.
  - line 298: "the reproduction receipts (GHH0)" are the records of line 99's compares.
- **L12:** the inherited gate is the test suite per ID, G against H. Intended changes come from the observed after-run
  and are registered before the verdict (L186).
- **L16:** the cheapest pass would special-case the review's inputs. GHH1's reset-with-rows row and GHH2's re-run of
  every GHG1 row exclude it, as does R-HH2's rule on construction-time activity for every edge.
- **L19:** GPU arrays are checked nonzero and non-constant at full width before any comparison.
- **L35:** your registrations may fix cases and seeds. They may not remove, narrow or reclassify anything a gate
  covers. If a clause cannot hold as written, stop and report RED; do not substitute another mechanism.
- **L38:** existing tests change only as R-HH7 allows (one F1 row), registered first.
- **L41:** each mutant names its expected failing assertion in `MUTANTS.json`, written before it runs.
- **L48:** before staging, drive each line's post-device code on constructed results, and list those steps in
  `GPU_LINES.json`. No trailing command masks a line's exit.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your
  own scripts is repaired at most 3 times, each recorded.
- **L58:** CPU rows run with `CUDA_VISIBLE_DEVICES=99` or empty, as each lane needs. CUDA_VISIBLE_DEVICES overrides:
  census `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests scripts` before the first run.
  Guard: no CPU row imports a file with a hit outside a lease. compute-sanitizer is never run.
- **L64:** reads are this worktree and the consumer roots (grep only).
- **L67:** NVMe stop 25 GB, root-disk stop 20 GB (dispatch readings above). The component that checks is your build
  and suite driver, before each build and each suite run. On a hit it stops cleanly and writes
  `artifacts/eng8h_f3/STOPPED.txt`.
- **L74:** filter risk off Codex (Claude Opus 5.5 Agent seat). Plain wording: check ordering, state restore and their
  tests.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check or the lease; use it once per staged line. The
  dry-run receipt shows no governor row and no lease record.
- **L79 budget:** every staged line has `--min` at most 480 <= `--max` 540 - margin 30 = 510, and its dry-run JSON
  shows budget >= min.
- **L79 (run time):** each line's `--min` >= its estimated run (basis: F's T22 line times in
  `artifacts/eng8h_f1/gpu/*/LINE_RUN.json`). A line estimated over 480 s is split. Retry on rc 75, 76 or 124: the lead
  moves `artifacts/eng8h_f3/gpu/<line>/` to `artifacts/eng8h_f3/gpu/<line>.attempt<k>/`, never deleting it. Any other
  exit is recorded and not retried.
- **L79 (host proof):** before staging, run each step's operand preparation on Build G with the GPU hidden, at the
  smallest geometry that keeps the same code path, up to the first GPU-only call, asserting each entry's preconditions
  -> `artifacts/eng8h_f3/HOST_PROOF.json`, one row per step and call site. One GPU only (RTX 4070 SUPER, 12,282 MiB).
- **L79 (lease side):** every distinct lease-side path (each step script, each suite shard) is run from the sealed
  argv after `forge-gpu-run --`, from the worktree root, under `bwrap --dev-bind / / --dev /dev` (NVIDIA device nodes
  absent), with a host-only `forge-gpu-lease-check` stand-in that refuses when a GPU is visible ->
  `artifacts/eng8h_f3/LEASE_SIDE.json`. Deferred rows: none.
- **L103:** each staged GPU line refuses, before the lease, a module whose sha256 differs from its build receipt.
- **L104:** no ratio or fraction bar. Every gate is exact. The costs are reported only.
- **L109:** your helpers run as `python3 -B -P`. None shares a standard-library module name.
- **L114:** big jobs run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude seat). L114 GPU: no
  RLIMIT_AS; the lead runs staged lines in a scope with `MemoryMax=12G` and `OOMPolicy=continue`.
- **L117:** R-HH2's trained operands are every parent's gradient; GHH1's rows check the re-enabled parent and every leaf.
- **L118:** the consumers of the changed checks are the operand census above, and every test that calls a changed
  entry.
- **L119:** every write-once path a staged line creates is listed in `GPU_LINES.json`.
- **L127:** Claude seat: your final message is the report; the lead files it at `artifacts/eng8h_f3/REPORT.md`.
- **L164:** floors guard builds and suite runs (jobs over 1 GB). On a miss: wait 20 minutes in 60-second steps, then
  STOP.
- **L186:** observed in lanes 99 and empty: after-run of Build G -> 16 differing IDs; list registered before the gate.
  - The baseline is ENG8H-F2's GHG4, in `artifacts/eng8h_f2/GHG4_CPU99_COMPARE.json` and
    `GHG4_CPUEMPTY_COMPARE.json`, with 0 unexpected.
  - This round's list comes from the after-run of Build H in each lane, and is registered in
    `artifacts/eng8h_f3/INTENDED_CHANGES.json` before the gate.
- **All other lessons:** as ENG8H-F1's checklist.

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes (read-only git is allowed). NO subagents. No background waits: run everything synchronously, each
  command under an explicit timeout.
- No deletes outside `/tmp`, in the leave-and-list form. Never kill a process you did not start.
- Use `command grep` in scripts (`grep` is a shell function here). Never put `timeout` in front of `command`; use
  `timeout N /usr/bin/grep`.
- **Lean code:** no comment says what a section does or why it is correct; a bare order tag where a line would look
  wrong is allowed (`// ENG8H-F3`). Put your CHANGELOG entry (date, order id, what changed, the rulings, commit left
  blank) in the final report.
- **Prior Art Directive:** annotate each code site and the report. Known:
  - scope guards and RAII (Stroustrup; Alexandrescu and Marginean, 2000);
  - exception safety guarantees (Abrahams, 1998);
  - PyTorch c10's device checks;
  - pybind11's `error_already_set`;
  - mutation testing (DeMillo, Lipton and Sayward, 1978).

  Write "no prior art known to me" where none applies.

## Done

Your final message contains, verbatim:
- GHH0 to GHH7, each PASS, FAIL or STAGED;
- the diff summary, per ruling;
- every module sha256;
- the reproduction receipts (GHH0);
- the census;
- GHH1 to GHH3 rows;
- GHH4's per-ID result and the intended changes;
- the mutant table;
- each staged GPU line with its dry-run exit;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
