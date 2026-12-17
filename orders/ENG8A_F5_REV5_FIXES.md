# ENG8A-F5: one decision for nan_to_num's mask (implementing round, lab)

Follows:
- `orders/ENG8A_F4_REV4_FIXES.md` (R-L1 to R-L5), whose seat round is `88004db91`;
- the confirm review `artifacts/eng8a_rev5/REPORT.md` and `findings.json` (Codex seat, `495b8054e`).

F4's GPU lines are run by the lead in T23. This round stages only what its own change needs.

ID reuse: none. The rulings here are R-M1 to R-M4.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`
(branch `eng8a`, at the commit carrying this order). Edits, builds and CPU runs are AUTHORIZED, limited to:
- **product:** `tensor_cuda/src/ops.cpp`, R-M1 only, plus any op R-M2's census finds with the same split decision.
- **tests:** `tensor_cuda/tests/test_eng8a_stand_in.py` and `tensor_cuda/tests/test_eng8a_gpu.py`, new rows only.
- **lab:**
  - new `scripts/eng8af5_*.py`;
  - everything under `artifacts/eng8a_f5/`;
  - the build directory `tensor_cuda/build-eng8a/J/`;
  - a reproduction build with a test-only hook under `/tmp/eng8af5_repro/` (never in Build J).
- **on the root disk:**
  - mutant builds only under `/tmp/eng8af5_mut/`;
  - scratch only under `/tmp/eng8af5_*`. Point `TMPDIR` there for every command.
- **logs:** `logs/eng8af5_*`.

**Read-only:**
- every other file here, including `artifacts/eng8a_f4/`, where the lead writes F4's GPU receipts during T23;
- Builds B to I in `tensor_cuda/build-eng8a/`, and every `/tmp/eng8af4_*` path. F4's GPU lines read
  `/tmp/eng8af4_tree_I` and `/tmp/eng8af4_mut`;
- every other worktree, and the production repository. Another seat works in `tensor_fork_apa_wt_eng8h`; it is off
  limits;
- the consumer roots, grep only.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.

**GPU:** you run no GPU work of any kind. You stage GPU lines and dry-run them; the lead runs them.

## Why

Grad mode is one global atomic (`autograd.cpp:16-25`), overridden only inside a VJP. F4's `nan_to_num` reads it to
decide whether to take the finite mask (`ops.cpp:256`), and `Tensor::from_op` reads it again to decide whether to
register the backward (`autograd.cpp:106`). If another thread toggles it between the two reads, through the C++ API,
a backward can be registered with no mask, and its select then reads undefined storage (REV5-F01, BLOCKING, from source
inference).

REV5-F02 is ruled (R-M3).

## Lead rulings (binding)

- **R-M1 (REV5-F01), one decision:**
  - `nan_to_num` takes the finite mask exactly when its own `from_op` call registered a backward. For example:
    1. call `from_op` first, with a closure that captures a shared holder;
    2. if the returned tensor requires grad, compute the mask from the input, which is still unchanged because the
       forward has not returned, and store it in the holder.
  - There is no second read of grad mode. The backward reads only the holder.
  - Any equivalent with a single decision point is accepted.
  - The mask is still taken at forward time, and never when no backward is registered (R-L1 stands).
- **R-M2, the census:**
  - List every forward in `tensor_cuda/src/` that reads `grad_enabled()` or a parent's `requires_grad` itself, besides
    `from_op` and `attach_vjp`, and that couples that read to what `from_op` registers.
  - Fix any such split decision under R-M1's rule.
  - Single-read guards (for example the inference-only refusals at `ops.cpp:483-541`) are listed as such, unchanged.
  - Write `artifacts/eng8a_f5/GRAD_MODE_CENSUS.json`.
- **R-M3 (REV5-F02), ruled:** R-L2 forbids running caller code to read a type name. So a type whose `__name__` is a
  `str` subclass with its own formatter renders its plain string, as one with a metaclass override does. R-L5's
  exception is widened to these two cases. No code change; note it in the CHANGELOG entry.
- **R-M4, scope:**
  - No message changes.
  - No result changes on an input Build I handled correctly.
  - No extra forward work when no backward is registered.
  - R-L1 to R-L5 stand, as amended here.

## Gates (registered before any after-run)

- **GM0, reproduce first:** a reproduction build of Build I's sources, with a test-only hook between `nan_to_num`'s
  grad-mode read and `from_op`'s, built under `/tmp/eng8af5_repro/`. Under the stand-in, toggling grad mode in the hook
  registers a backward with an undefined mask, and that backward fails. If it cannot be reproduced this way, report
  the reading, and it is not a STOP.
- **GM1 (CPU), on Build J and its hooked copy:**
  - The same hooked toggle, in both directions, never registers a backward without a mask.
  - With grad mode on and the input requiring grad: one mask is taken and the backward runs.
  - With grad mode off, or the input not requiring grad: no mask is taken (forward work as Build I's,
    `RL1_FORWARD_WORK.json`).
- **GM2 (CPU), suite per test ID, Build I against Build J, lane 99:** identical outcomes, except the new IDs, registered
  in `artifacts/eng8a_f5/INTENDED_CHANGES.json` before the gate's verdict.
- **GM3 (GPU, staged):**
  - F3's and F4's `nan_to_num` rows (finite, NaN, ±inf, the in-place rows and the rank rows) on J;
  - the suite per test ID, F (T22) against J, in shards of at most 480 s each.
- **GM4, mutants.** `artifacts/eng8a_f5/MUTANTS.json` is written before any mutant runs.

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | mM1 | the mask decision reads grad mode separately again | GM1 hooked-toggle row |

- **GM5, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`. The hook
  never appears in Build J's sources: the source map is compared.

**Registered acceptance:**
- **The seat's part passes when:** GM0 to GM2, GM4 and GM5 pass, and GM3 is staged and dry-run clean.
- **The round is ACCEPTED when:** the lead's GPU lines pass.
- **After that:** a diff-only confirm review.

## Builds

- **Build I:** `tensor_cuda/build-eng8a/I/` (module `675d96e7...`), read-only; it is the reference.
- **Build J:** this round's tree, built out of tree into `tensor_cuda/build-eng8a/J/` with the earlier rounds' build
  script, from a `git archive`-equivalent copy plus your changes.
- **The reproduction and hooked builds** live only under `/tmp/eng8af5_repro/`. **Mutant builds** live under
  `/tmp/eng8af5_mut/`.

## Mechanism & scope

- **Measures:** whether `nan_to_num`'s mask and its backward come from one decision; the census of split grad-mode
  decisions.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/orders/ENG8A_F4_REV4_FIXES.md`
- **Exercises:**
  - Build J against Build I;
  - a hooked reproduction build;
  - the stand-in;
  - staged GPU lines.
- **Does not cover:**
  - making grad mode thread-local (an engine design change, not ruled);
  - the engine-wide saved-input version check (ENG-SAVED-VERSION);
  - ENG8-H and NARROW;
  - speed;
  - promotion.
- **Required evidence:**
  - the diff;
  - build receipts with module sha256s, and the source-map comparison;
  - GM0 to GM2 results;
  - `GRAD_MODE_CENSUS.json`;
  - `INTENDED_CHANGES.json`;
  - `MUTANTS.json` and `MUTANT_RESULTS.json`;
  - the staged GPU lines with dry-run exits;
  - the CHANGELOG entry.
- **Operand census:** the `nan_to_num` callers (as F4), and every test that calls it.
- **Baseline isolation:** Build I is the reference. Production is read-only.
- **Forbidden configuration:**
  - any message change;
  - any result change;
  - extra forward work when no backward is registered;
  - the hook in Build J;
  - an edit to an existing test row;
  - edits outside the writable set;
  - git writes;
  - deleting anything outside `/tmp`.

## Machine rules

As ENG8A-F5's, with these changes:
- **Disk:**
  - `/mnt/ForgeRealm`: stop below 25 GB free. `df -B1` read 41,553,035,264 bytes free at 2026-12-15 11:12.
  - the root disk: stop below 20 GB free. It read 65,030,950,912 bytes free at the same time.
- **Other seats:** another seat (ENG8H-F2, in `tensor_fork_apa_wt_eng8h`) builds and runs suites at the same time.
  Start builds and suites only with `MemAvailable` at or above 12 GB. On a miss, wait 20 minutes in 60-second steps,
  then STOP.
- **GPU lines:** stage them in `artifacts/eng8a_f5/GPU_LINES.json` with the label `eng8af5-<line>`. They write under
  `artifacts/eng8a_f5/gpu/<line>/`.

## Registration checklist (order-lint)

- **L01:** the instruments as ENG8A-F4. Run each with `--version`, plus the stand-in's control row, first.
- **L09:** clock files none: no gate compares a file carrying clock fields.
  - line 19, line 107 and line 117: "reproduction build" names a build location, not a compare.
  - line 74 and line 76: GM0's "reproduce" compares the hooked build's observed outcome (a backward registered with
    an undefined mask, and its failure) with REV5-F01's reading. No clock fields.
  - line 83: GM2's "identical outcomes" compares each test ID's outcome only, never logs or timings.
  - line 243: "the reproduction receipts (GM0)" are the records of line 74's compare.
- **L12:** the inherited gate is the test suite per ID, I against J. Intended changes come from the observed after-run
  and are registered before the verdict (L186).
- **L16:** the cheapest pass would add a null check in the backward. GM1's hooked rows require that no backward is
  ever registered without a mask, and a null check does not meet that.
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
  `artifacts/eng8a_f5/STOPPED.txt`.
- **L74:** filter risk off Codex (Claude Opus 5.5 Agent seat). Plain wording: one decision point and a census.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check or the lease; use it once per staged line. The
  dry-run receipt shows no governor row and no lease record.
- **L79 budget:** every staged line has `--min` at most 480 <= `--max` 540 - margin 30 = 510, and its dry-run JSON
  shows budget >= min.
- **L79 (run time):** each line's `--min` >= its estimated run (basis: F's T22 line times in
  `artifacts/eng8a_f1/gpu/*/LINE_RUN.json`). A line estimated over 480 s is split. Retry on rc 75, 76 or 124: the lead
  moves `artifacts/eng8a_f5/gpu/<line>/` to `artifacts/eng8a_f5/gpu/<line>.attempt<k>/`, never deleting it. Any other
  exit is recorded and not retried.
- **L79 (host proof):** before staging, run each step's operand preparation on Build I with the GPU hidden, at the
  smallest geometry that keeps the same code path, up to the first GPU-only call, asserting each entry's preconditions
  -> `artifacts/eng8a_f5/HOST_PROOF.json`, one row per step and call site. One GPU only (RTX 4070 SUPER, 12,282 MiB).
- **L79 (lease side):** every distinct lease-side path is run from the sealed argv after `forge-gpu-run --`, from the
  worktree root, under `bwrap --dev-bind / / --dev /dev` (NVIDIA device nodes absent), with a host-only
  `forge-gpu-lease-check` stand-in that refuses when a GPU is visible -> `artifacts/eng8a_f5/LEASE_SIDE.json`.
  Deferred rows: none.
- **L103:** each staged GPU line refuses, before the lease, a module whose sha256 differs from its build receipt.
- **L104:** no ratio or fraction bar. Every gate is exact.
- **L109:** your helpers run as `python3 -B -P`. None shares a standard-library module name.
- **L114:** big jobs run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude seat). L114 GPU: no
  RLIMIT_AS; the lead runs staged lines in a scope with `MemoryMax=12G` and `OOMPolicy=continue`.
- **L117:** R-M1's trained operand is `nan_to_num`'s input; GM1 and GM3 check its gradient.
- **L118:** the consumers of the changed rule are the `nan_to_num` census and every test that calls a changed function.
- **L119:** every write-once path a staged line creates is listed in `GPU_LINES.json`.
- **L127:** Claude seat: your final message is the report; the lead files it at `artifacts/eng8a_f5/REPORT.md`.
- **L186:** observed in lane 99: after-run of Build I -> 0 differing IDs; list registered before the gate. The baseline
  is ENG8A-F4's GL2 (`artifacts/eng8a_f4/GL2_CPU_COMPARE.json`). This round's list comes from the after-run of J, and is
  registered in `artifacts/eng8a_f5/INTENDED_CHANGES.json` before the gate.
- **All other lessons:** as ENG8A-F4's checklist.

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes (read-only git is allowed). NO subagents. No background waits: run everything synchronously, each
  command under an explicit timeout.
- No deletes outside `/tmp`, in the leave-and-list form. Never kill a process you did not start.
- Use `command grep` in scripts (`grep` is a shell function here). Never put `timeout` in front of `command`; use
  `timeout N /usr/bin/grep`.
- **Lean code:** no comment says what a section does or why it is correct; a bare order tag where a line would look
  wrong is allowed (`// ENG8A-F5`). Put your CHANGELOG entry
  (date, order id, what changed, the rulings, commit left blank) in the final report.
- **Prior Art Directive:** annotate each code site and the report. Known:
  - PyTorch's thread-local GradMode, and its saved-tensor version counters;
  - mutation testing (DeMillo, Lipton and Sayward, 1978).

  Write "no prior art known to me" where none applies.

## Done

Your final message contains, verbatim:
- GM0 to GM5, each PASS, FAIL or STAGED;
- the diff summary;
- every module sha256, and the source-map comparison;
- the reproduction receipts (GM0);
- the census;
- GM1 rows;
- GM2's per-ID result and the intended changes;
- the mutant table;
- each staged GPU line with its dry-run exit;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
