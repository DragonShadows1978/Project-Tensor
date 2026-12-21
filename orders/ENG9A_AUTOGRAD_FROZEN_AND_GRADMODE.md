# ENG9-A: frozen operands get no gradient (ENG-FROZEN-ACCUM) and grad mode becomes per thread (ENG-GRADMODE-GLOBAL)

**Dispatched 2026-12-21** on branch `eng9a`, worktree `tensor_fork_apa_wt_s0y`. Base `f934e7061` = production main
`6f23891f7` + the ENG9 S0 orders and receipts (no product change). This is an implementing round. Its GPU lines are
staged for the lead; the seat runs none.

## Why

TensorCUDA writes its own backward passes, and the standing goal is zero known engine defects. ENG9 S0-A
(`docs/ENG9_S0_AUTOGRAD_SURVEY.md`, receipts `f934e7061`) showed two of the three autograd successors live at
`6f23891f7`, with probes:
- **ENG-FROZEN-ACCUM:** op closures call `accumulate_grad` on every operand (`ops.cpp:61` and 73 more sites in 60
  closures); `Variable::accumulate_grad` (`autograd.cpp:86-95`) never tests `requires_grad`. A frozen leaf or non-leaf
  under `add` or `mul` receives `.grad`.
- **ENG-GRADMODE-GLOBAL:** grad mode is one process-wide atomic (`autograd.cpp:17`). Another thread's `no_grad` turns
  this thread's graph recording off, and checkpoint's forward and replay change what every thread sees.

Read the survey's sections 3, 4 and 5.1 before starting: they are the design this order adopts, with the rulings below.
The third successor (ENG-SAVED-VERSION) is a later round cut from this one's merged base (ENG9-C); it is not in scope.

## Lead rulings

- **R-F1 = B.** An operand receives a gradient only if its edge was active when the op ran (`parent_active`) and it
  still has `requires_grad` when backward reaches it: the same predicate the traversal uses (`autograd.cpp:228`).
- **R-F2.** One central check, through a thread-local "running node" that `backward_impl` sets around each closure call
  and restores after (nested backward included); `accumulate_grad` consults it. The 60 closures are not edited.
- **R-F3.** `tensor_cuda/tests/test_eng8h_host_guard.py:755` (in `test_f3_op_edge_inactive_at_forward_passes_nothing`):
  the assertion on the operand that was frozen at forward flips from `is not None` to `is None` (S0-A section 3.3). No
  other existing assertion changes.
- **R-F4.** Root seeding is unchanged.
- **R-G1 = A.** Grad mode is per calling thread; every new OS thread starts with grad on (PyTorch's semantics). The
  global atomic is removed.
- **R-G2.** Keep `callback_grad_mode` as a separate override on top of the thread-local mode (smallest diff).
- **R-G3.** No Python API change (no `enable_grad` in ENG9). `no_grad` keeps its code and now acts on the calling thread.
- **R-G4.** Checkpoint's forward and replay mode changes become invisible to other threads; Voice reads the mode on the
  same thread (`grad.py:217`), so it is unaffected.
- **Stop and report** if a Python product change turns out to be needed.

## Gates (registered here, before any after-run)

| Gate | Pass condition |
|---|---|
| GA0 reproduce | On Build B, the GA1 and GA2 rows show the base behaviour: frozen `.grad` defined; a cross-thread read of False |
| GA1 frozen rows (CPU, stand-in) | On Build E, a frozen leaf under add, mul, matmul (stand-in plus cuBLAS stubs; else a staged GPU row), where and cat gets no `.grad`; its trained siblings do; a frozen non-leaf gets none; both flip orders (frozen at forward then unfrozen, active at forward then frozen) follow R-F1 = B |
| GA2 grad-mode rows (CPU) | The 4 barrier-ordered rows of S0-A section 4.3 give the fixed values on E; a fresh thread reads `is_grad_enabled()` True; `test_bwd_r1_review.py::test_host_callback_grad_mode_is_local_and_backward_has_one_lane` passes unchanged |
| GA3 checkpoint | `test_checkpoint.py` and `test_bwd_r4_checkpoint_revision.py` pass (their GPU rows on the staged GPU lane); a nested-backward row (checkpoint inside the graph) gives the inputs their gradients |
| GA4 suite, CPU lanes 99 and empty | Per test ID, B against E: 0 unexpected differences; the registered differences (in `artifacts/eng9a/EXPECTED_CHANGES.json`, written before the first E run) are the new IDs and the R-F3 row |
| GA5 GPU suite (staged) | Same rule as GA4 on the GPU lane |
| GA6 consumers (GPU, staged) | Voice `wave_with_grad` plus `loss_and_backward` on one HP1 line: the trained views' and `s_d` gradients equal B's bitwise; GRAPA one training step: parameter gradients equal B's bitwise; frozen weights' `.grad` is None on E |
| GA7 mutants | every mutant below killed by its named row, with the marker showing the row ran the mutated line |
| GA8 write and scope audit | `git status --porcelain --ignored` lists only the writable set |

## Mutants

Each mutant prints `ENG9A_MUTANT_LINE <id>` on stderr from inside the mutated branch (L41); the killing row captures it.

| Mutant | Killing assertion |
|---|---|
| mA1 `accumulate_grad` ignores the running node | GA1 add row: `a.grad is None` fails |
| mA2 running node not restored after a nested backward | GA3 nested row: checkpoint input `.grad is not None` fails |
| mA3 forward-time test only (drops the backward-time `requires_grad` test) | GA1 flip row "active at forward then frozen": `.grad is None` fails |
| mA4 `t_grad_enabled` declared `static` instead of `thread_local` | GA2 cross-thread row: `seen is True` fails |
| mA5 `set_grad_enabled` writes the thread-local even inside a callback | `test_bwd_r1_review` callback row: grad mode after the VJP |
| mA6 new threads default to off | GA2 control: a fresh thread's `is_grad_enabled()` is True |

## CPU and GPU lines

- **CPU (the seat runs them):** GA0 to GA4, GA7 (CPU-killable mutants), GA8.
- **GPU (the seat stages, the lead runs):** GA3's GPU rows, GA5, GA6, about 8 lines. Write each as a `forge-gpu-run` line
  with `--min`/`--max` and an inner `timeout` in `artifacts/eng9a/GPU_LINES.json`, with step scripts that write their
  receipts and a verdict script the lead runs after. Dry-run each through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1`
  (rc 78). GA6 reads Voice and GRAPA code read-only from their roots; it never writes there. The lead coordinates the GPU
  window with GRM.

## Mechanism & scope

- **Measures:** autograd correctness: which operands receive gradients, and which thread sees which grad mode. No
  performance claim.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/docs/ENG9_S0_AUTOGRAD_SURVEY.md`
- **Exercises:** `Variable::accumulate_grad`, `backward_impl`, `grad_enabled`/`set_grad_enabled`, `NoGradGuard`,
  checkpoint forward and replay, on Build E against Build B (both from git archives), the host-memory stand-in on CPU,
  barrier-ordered threads, and staged GPU lines including two consumer lines.
- **Does not cover:** saved-version checks (ENG9-C); the process-wide backward lane (`autograd.cpp:28-49`); skipping the
  computation of frozen operands' gradients (only their accumulation changes); performance.
- **Operand census:** S0-A's `ITEM12_CLOSURE_CENSUS.json` (62 closures, 76 sites) and `ITEM13_ENGINE_TABLES.json` (24
  grad-mode rows); consumers' trained operands per L117 below.
- **Baseline isolation:** Build B from a git archive of `f934e7061`; Build E from a git archive of your tip state (product
  and test files only), each with its module sha256; never the live worktree.
- **Required evidence:** under `artifacts/eng9a/`: gate receipts GA0 to GA8, the mutant table with killing rows, build
  records with module sha256, `EXPECTED_CHANGES.json`, `GPU_LINES.json` and the dry-run receipts.
- **Forbidden configuration:** GPU work by the seat; edits outside the writable set; any existing assertion changed
  except R-F3's; Python product changes; git writes; deletes.

## Where to work

**Seat:** Claude Opus 5.5, high effort (Agent tool).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y`
(branch `eng9a`). Edits and builds are AUTHORIZED in:
- `tensor_cuda/src/autograd.cpp`, `tensor_cuda/include/tc/autograd.h`;
- `tensor_cuda/src/bindings.cpp`, only where the grad-mode setter or getter binding must change;
- the one ruled line in `tensor_cuda/tests/test_eng8h_host_guard.py` (R-F3);
- new `tensor_cuda/tests/test_eng9a_*.py`;
- new `scripts/eng9a_*.py`, `artifacts/eng9a/`, `tensor_cuda/build-eng9a/`;
- scratch under `/tmp/eng9a_*`. Point `TMPDIR` there.

**Read-only:** everything else here, including `tensor_cuda/CHANGELOG.md` (your entry goes in the final report; the lead
appends it) and the survey build dirs `tensor_cuda/build-eng9s0a/` and `build-eng9s0b/`; every other worktree
(`tensor_fork_apa_wt_eng9b` has another seat working in it); the production repository; the consumer roots
`/mnt/ForgeRealm/Project-Voice`, `/mnt/ForgeRealm/GRAPA-Native-LLM`, `/mnt/ForgeRealm/GraftRepository` (read only).

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- No git writes (read-only git and `git archive` to a file under `/tmp/eng9a_*` are allowed). No subagents. No
  background waits. Every command under 30 minutes (builds under 60), with `timeout` and `nice -n 19`.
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
- **L08:** S0-A's probe and census scripts, if reused, are copied byte for byte into `scripts/eng9a_*` with every
  changed line listed and sha256 before and after.
- **L09:** clock files none: no file is compared whole; GA6 compares gradients per element on same-width unsigned views
  after dtype and shape checks.
- **L16:** the cheapest pass makes `accumulate_grad` test only the live `requires_grad`, which passes the add row; the
  flip rows and the non-leaf row (GA1) and mA3 exclude it. For grad mode, the cheapest pass makes the mode thread-local
  but leaves new threads off; mA6's control row excludes it.
- **L19:** GA6 gradient arrays are checked nonzero and non-constant before comparison.
- **L20:** n/a. No parameter is calibrated.
- **L21:** write as if public: no personal names, home paths as `$HOME/...`.
- **L25:** the barrier rows run their threads in a fixed order forced by barriers; no row depends on timing.
- **L40:** pytest uses `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/eng9a_*`. Do not run
  `test_terrain_render.py`.
- **L41:** markers as in the mutant table.
- **L46:** n/a. No `/tmp` confinement fix.
- **L48:** every staged GPU line is run by its dry-run gate exactly as written (same script, same argv, plain
  subprocess from the stated cwd); where the CPU host cannot finish a line, the receipt records the first unmet need.
- **L55:** S0-A's probes `i2_*` and `i3_*` (`probes/PROBES_r3.json`) are the instances; GA0 re-shows them on B.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your own
  scripts is repaired at most 3 times, each recorded.
- **L58:** CPU work runs with `CUDA_VISIBLE_DEVICES=99`; census `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda
  tensor_cuda/tests` first (S0-A's `artifacts/eng9_s0a/L58_CENSUS.txt` is the base record); guard: GA4 lists files with
  a hit for the GPU lane; compute-sanitizer never run.
- **L65:** no deletes, as stated.
- **L67:** builds (B, E and 6 mutant builds) and receipts stay under 3 GB; `df -B1 /mnt/ForgeRealm` at sealing,
  2026-12-21: about 47 GB free. Stop line 40 GB before each build.
- **L79:** CPU dry runs of staged lines stop before the lease through `FORGE_GPU_DRY_RUN=1` in the environment of the
  `forge-gpu-run` call (rc 78).
  - L79 budget: every staged line has --min 180 <= --max 540 - margin 60 (GA3 rows, GA6 lines) or --min 480 <= --max 540
    - margin 60 (GA5 suite parts), and its dry-run budget 540 >= min.
  - L79 (run time): each line --min 180 >= its run of under 120 s (basis: ENG8-M1 r2's GH5 and XENT lines at the same
    budget; GA6's consumer lines are timed on the CPU host first and re-budgeted in the report if longer) and --min
    480 >= each suite part's run (basis: ENG8-M1 r2's gpu_P2 parts); retry on 75 (lease not taken): only a line with no
    `RESULT.json` under `artifacts/eng9a/gpu/<line>/`.
  - L79 (host proof): GA6's 2 consumer steps x their engine call sites prepared on the CPU build at the consumers' own
    shapes under the stand-in -> `artifacts/eng9a/HOST_PROOF.json`.
  - L79 (lease side): every staged line run from its sealed argv with the device nodes absent (bubblewrap, as ENG8-M1
    r2's `LEASE_SIDE.json`) -> `artifacts/eng9a/LEASE_SIDE.json`.
- **L81:** source records: S0-A's `PROBES_r3.json` records `.grad` definedness and refusal outcomes only (kernels do not
  run under the stand-in), never gradient values; ENG8H-F3's row records definedness and device only.
- **L82:** the writable set above; the write list in the report comes from an observed `git status --ignored`.
- **L89:** routes into accumulation and grad mode: aliases and `detach` views, the `requires_grad` setter on non-leaves,
  `attach_vjp` and `checkpoint`, and `tc_signal` (the second module, which uses `attach_vjp` only); GA1 and GA3 cover
  each.
- **L90:** caller roles from S0-A's `CALLER_CENSUS.json`, counted per role.
- **L99:** cites are from S0-A at `6f23891f7`; GA0 re-locates them at `f934e7061`.
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** builds and suites in their own scope (Claude seat); GPU lines through `forge-gpu-run` only, run by the lead.
- **L117:** trained operands per consumer: Voice's weight views, `s_d` and intervention operands; GRAPA's
  `model.parameters()`; GRM scribe's student parameters. GA6 covers Voice and GRAPA; GRM's scribe is named in the
  report's consumer notice (its frozen reader weights stop holding gradients).
- **L118:** consumers of the changed behaviour: `test_eng8h_host_guard.py:755` (R-F3); the two ENG8H-F2 frozen rows
  (expected unchanged, S0-A section 3.3); Voice `grad.py:276`; `optim.py` (a parameter frozen after the optimizer was
  built); GA4/GA5 expectation tables.
- **L125:** each staged line's step script runs `forge-gpu-lease-check --require-held` as its first statement, before it
  imports the engine or any CUDA library and before it touches `CUDA_VISIBLE_DEVICES`, and refuses on a non-zero exit;
  the report cites that file:line per script.
- **L127:** Claude seat: the final message is the report; the lead files it at `artifacts/eng9a/REPORT.md`.
- **L128:** n/a (no arm-swapping runner).
- **L164:** floors guard each build (a job over 1 GB); on a miss wait 20 min in 60-second steps, then STOP and report.
- **L175:** proceed rule present (Registration checklist, L175): lead-run cases are GA3's GPU rows, GA5 and GA6; a finding
  that only moves a case, companion or suite to the lead is recorded with its id and a static witness in
  `artifacts/eng9a/LEAD_RUN_ADDED.json` and the seat continues; it stops only for a CPU gate FAIL, a build that still
  fails after 3 repairs, a needed Python product change, or the disk floor.
- **L189:** clean-export run `artifacts/eng9a/GA4_CLEAN_EXPORT.json` (to be written: the new and changed test files run
  from a git archive of E as well as in the worktree); inputs: tracked none beyond the test files / built the E module /
  skip-when-absent none expected (any you add is listed by file:line in the report).
- **L191:** fixture run `artifacts/eng9a/VERDICT_FIXTURES.json` (row shapes pass, fail, missing receipt, wrong module
  sha256; hand-made rows in the recorded format, approved only in that receipt); name check `artifacts/eng9a/NAME_CHECK.txt`
  (every script and path named in `GPU_LINES.json` exists in E's export); import test
  `tensor_cuda/tests/test_eng9a_verdict_import.py::test_import` (the new scripts import with `-B -P`).

## Done

Your final message gives:
- what changed (file:line) and each gate's verdict with its receipt path;
- the mutant table with killing rows and markers;
- module sha256 of B, E and each mutant build;
- `EXPECTED_CHANGES.json` and the GA4 result per lane;
- the staged GPU lines and their dry-run exits;
- a consumer notice draft (Voice, GRAPA, GRM): what changes for each;
- deviations;
- every file written;
- the CHANGELOG entry;
- a "Prior art" heading.
