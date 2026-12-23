# ENG9-C: backward refuses saved storage written after the forward (ENG-SAVED-VERSION)

**Dispatched 2026-12-21** on branch `eng9c`, worktree `tensor_fork_apa_wt_eng9c`. Base `761f71418` = the tip of
`eng9a` (ENG9-A with its fix round F1, all CPU and GPU gates passed; product tree identical to `06bb2a16f`). This is an
implementing round. Its GPU lines are staged for the lead; the seat runs none.

## Why

TensorCUDA writes its own backward passes, and the standing goal is zero known engine defects. ENG9 S0-A
(`docs/ENG9_S0_AUTOGRAD_SURVEY.md` section 2, receipts `artifacts/eng9_s0a/`) showed ENG-SAVED-VERSION live at
`6f23891f7`:
- 62 op closures accumulate; 42 of them read storage a caller can still write, and 40 of those never check it
  (`ITEM12_CLOSURE_CENSUS.json`). Only `attach_vjp` and `checkpoint` compare `Storage::revision`.
- Probe `i1_mul_inplace_after_forward`: after `tc._C.scale_(b, 2.0)` between `y = a * b` and `y.sum().backward()`, the
  backward completes and `a.grad` is computed from the written `b`, not the forward's `b`.

Read the survey's sections 2, 5.2 and 6 before starting: they are the design this order adopts, with the rulings below.
Where the survey's draft says "ENG9-B" it means this round (the ENG9-B name went to the engine-backlog round).

## Lead rulings

- **R-S1 = A.** Per-op saved lists. Each closure that reads storage a caller can write declares those storages as saved
  slots at `from_op`. A write to storage no closure reads stays legal (PyTorch's scope). Checking every parent and the
  output of every op (option B) is refused.
- **R-S2.** A mismatch raises `std::runtime_error` (Python `RuntimeError`) with the text
  `"<op> backward: saved tensor <slot> was modified in place after the forward (revision <r0>, now <r1>)"`, where
  `<slot>` is `input <i>` for a parent, `output` for the op's result, or `aux <name>` for a non-parent tensor.
- **R-S3.** Writers that do not bump a revision stay outside the check: `packed_append` and `_session_append` codes and
  scales, DLPack foreign writes, raw `data_ptr` writes, and `tc_signal`'s untracked `out=` paths. This is the documented
  contract (`tensor_cuda/__init__.py:1491-1499`, `bindings.cpp:2803-2806` at `6f23891f7`): the caller calls
  `mark_modified()`. No closure saves an APA codes buffer. The lead registers the non-bumping APA appends as a separate
  open item; they are not edited here.
- **R-S4.** No new refusal of an in-place write to a leaf that requires grad: the `optim.py` steps write such leaves
  outside `no_grad` (`optim.py:35-40`).
- **R-S5.** `nan_to_num` keeps its forward-time mask (ENG8A-F4 R-L1) and declares no saved slot.
- **R-S6.** Checkpoint replays: the inner graph records revisions at replay time. `attach_vjp`'s and `checkpoint`'s own
  revision checks are unchanged, and their closures declare no slot of the new kind (no double check).
- **R-S7 (reader rule).** A saved slot is recorded only when at least one parent whose gradient term reads it has an
  active edge at the forward (`parent_active`, the ENG8H-F3 predicate). Example: in `mul`, slot `b` is read only by
  `a`'s gradient, so with `a` frozen at the forward a later write to `b` does not refuse; a write to `a` (read by `b`'s
  gradient) does. The decision is made at the forward: a `requires_grad` change after the forward does not change which
  slots are checked.
- **R-S8 (same storage).** The check reads the revision of the same storage the closure reads at backward (the saved
  slot holds an `NDArray` sharing that `Storage`; views share it). The seat confirms by census that no route replaces a
  `Variable`'s `data` after construction (at the base, `autograd.cpp:134` and `:147` are the only assignments).
- **R-S9.** The check runs in `backward_impl` only for a node whose closure is about to run (inside the
  `node->grad.defined()` branch, `autograd.cpp:293-301` at `761f71418`), before the closure, inside the existing `try`,
  so the ENG8H-F2 R-HG5 unwind restores every leaf gradient on a refusal.
- **R-S10.** `from_op` keeps its current signature callable (an added optional argument or an overload), so callers
  outside the 40 closures compile unchanged. If `tc_signal` links against `from_op` or `Variable`'s layout, the seat
  rebuilds `tc_signal` for both builds and says so.
- **Stop and report** if a Python product change, an edit to a closure's gradient arithmetic, or a change outside the
  writable set turns out to be needed.

## Gates (registered here, before any after-run)

| Gate | Pass condition |
|---|---|
| GC0 reproduce | On Build B, every GC1 refusal row completes its backward with no error (the base behaviour), and S0-A's probes `i1_*` give their recorded outcomes |
| GC1 refusal rows (CPU, stand-in) | On Build C, for each of the 40 closures in S0-A's table 2.2(a) and each slot it saves: a write to that slot between the forward and the backward (`tc._C.scale_`, or `data_ptr` plus `mark_modified()`; one row per class through a view that shares the storage) makes the backward raise `RuntimeError` whose text matches R-S2 for that op and slot; after the refusal every leaf's `.grad` handle is as it was before the call (defined or not, same identity). Rows the stand-in cannot serve move to staged GPU lines, each decided by a recorded dry run |
| GC2 controls (CPU, stand-in) | On Build C, each completes with no error: (a) the 20 non-reading closures after a write to any parent; (b) each of the 40 after a write to a parent it does not save, where one exists; (c) R-S7: `mul` with `a` frozen at the forward after a write to `b` (`b.grad` defined), and the paired write to `a` raises; (d) a write before the forward; (e) a write after a completed backward, then a fresh forward and backward |
| GC3 coverage census | A census script run on Build C's source lists every `from_op` closure, the storages its body reads (captured `Tensor` handles' `.data()`, captured `NDArray`s, the output) and its declared slots; every reading closure declares every storage it reads, subject to R-S5 and R-S7; 0 misses. It also lists every assignment to `Variable::data` (R-S8) |
| GC4 shipped rows | `test_bwd_r4_checkpoint_revision.py`, the `attach_vjp` revision rows, and every `tensor_cuda/tests/test_eng9a_*.py` row pass unchanged on C; their GPU rows, `tensor_cuda/tests/test_eng8a_gpu.py::test_gl3_nan_to_num_grad_after_inplace_write` and `tensor_cuda/tests/test_bwd_r1_hook.py::test_gpu_actual_write_rejected` pass on the staged GPU lane |
| GC5 suite, CPU lanes 99 and empty | Per test ID, B against C: 0 unexpected differences; the registered differences (in `artifacts/eng9c/EXPECTED_CHANGES.json`, written before the first C run) are the new IDs only |
| GC6 GPU suite (staged) | Same rule as GC5 on the GPU lane |
| GC7 values (GPU, staged) | On the device: on B, after `b.fill_(7.0)` between `y = a * b` and the backward, `a.grad` equals 7 everywhere (the stale read); on C the same call raises and `a.grad`, set by an earlier completed backward, holds its prior values bitwise |
| GC8 consumers (GPU, staged) | ENG9A-F1's Voice and GRAPA lines on Build C: every gradient array equal to B's bitwise; frozen weights' `.grad` None as on B; no refusal raised. Classification per R-F8: a one-element array must be nonzero; an array of two or more elements must be nonzero and non-constant |
| GC9 cost (GPU, staged; reported, no bar) | Forward plus backward of a 10,000-op chain of small elementwise ops that each record one or two slots (launch-bound), in one lease: 9 alternating B/C process pairs and 9 B/B pairs (the A/A null) after warm-up. Reported: per-pair wall times, the median C/B and B/B ratios, and the 1-minute load and seat processes at each process start and end. The line passes when its receipts are complete; the lead decides any follow-up from the numbers. The same chain's host time under the stand-in is reported too |
| GC10 mutants | every mutant below killed by its named row, with the marker showing the row ran the mutated line |
| GC11 write and scope audit | `git status --porcelain --ignored` lists only the writable set |

## Mutants

Each mutant prints `ENG9C_MUTANT_LINE <id>` on stderr from inside the mutated branch (L41); the killing row captures it.

| Mutant | Killing assertion |
|---|---|
| mC1 the check skipped in `backward_impl` | GC1 `mul` slot `input 1` row: the raise fails |
| mC2 the recorded revision read at the backward instead of the forward | GC1 `mul` slot `input 1` row |
| mC3 `mul` declares only `a` | GC1 `mul` slot `input 1` row |
| mC4 `exp` declares no output slot | GC1 `exp` slot `output` row |
| mC5 the compare is `>` instead of `!=` | a row with a saved revision above the current one, if one can be built; else recorded as equivalent, with the census of every revision write showing each one increments |
| mC6 the check runs for a node whose grad is undefined | a GC2 row where a node with a written saved slot gets no gradient at its turn (for example, behind an `attach_vjp` callback that returns `None` for that input): the backward completes; if no such node can be built, record mC6 as equivalent with the reason |
| mC7 slots recorded regardless of R-S7 | GC2(c): the write to `b` with `a` frozen completes |
| mC8 a view write does not refuse (the check keyed to the handle, not the storage) | GC1 view row for `mul` |

## CPU and GPU lines

- **CPU (the seat runs them):** GC0 to GC3, GC4's CPU rows, GC5, GC10 (CPU-killable mutants), GC11, and GC9's stand-in
  host-time line.
- **GPU (the seat stages, the lead runs):** GC1 rows the stand-in cannot serve, GC4's GPU rows, GC6, GC7, GC8, GC9, about
  10 lines. Write each as a `forge-gpu-run` line with `--min`/`--max` and an inner `timeout` in
  `artifacts/eng9c/GPU_LINES.json`, with step scripts that write their receipts and a verdict script the lead runs after.
  Start from ENG9A-F1's line, step and verdict scripts (`scripts/eng9a_f1_gpu_*.py`) and its `GPU_LINES.json`. Dry-run
  each through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` (rc 78). GC8 reads Voice and GRAPA code read-only from their
  roots; it never writes there. The lead coordinates the GPU window with GRM.

## Mechanism & scope

- **Measures:** whether a backward refuses, with the ruled text, when storage its closure reads was written after the
  forward, and completes otherwise; gradients unchanged on passing calls; the host-time cost of recording the slots.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9c/docs/ENG9_S0_AUTOGRAD_SURVEY.md`
- **Exercises:** `Tensor::from_op`'s saved slots, the check in `backward_impl`, the 40 closures, on Build C against
  Build B, the host-memory stand-in on CPU, and staged GPU lines including two consumer lines and a cost line.
- **Does not cover:** writers that do not bump a revision (R-S3); a refusal of in-place writes to leaves (R-S4);
  `attach_vjp` and `checkpoint`, whose own checks are unchanged (R-S6); the process-wide backward lane.
- **Operand census:** S0-A's `ITEM12_CLOSURE_CENSUS.json` (40 unguarded reading closures, 20 non-reading) and
  `ITEM13_ENGINE_TABLES.json` (17 in-place entries), re-located at `761f71418`; GC3's census on C; every caller of
  `from_op` in `tensor_cuda/` and `tc_signal/`.
- **Baseline isolation:** Build B = ENG9A-F1's Build F (`tensor_fork_apa_wt_s0y/tensor_cuda/build-eng9a-f1/F/module/`,
  sha256 `6220d493c508026509a9f45ba9b26cc8dc75bebd1e8a6459e5eb17ce5e86556b`), copied after a sha256 check, because the
  product tree at `761f71418` equals `06bb2a16f`; or rebuilt from a git archive of `761f71418`. Build C from a git
  archive of your tip state (product and test files only), with its module sha256. Never the live worktree.
- **Required evidence:** under `artifacts/eng9c/`: gate receipts GC0 to GC11, the mutant table with killing rows, build
  records with module sha256, `EXPECTED_CHANGES.json`, `GPU_LINES.json` and the dry-run receipts.
- **Forbidden configuration:** GPU work by the seat; edits outside the writable set; any existing assertion changed;
  Python product changes; edits to a closure's gradient arithmetic; git writes; deletes.

## Where to work

**Seat:** Claude Opus 5.5, high effort (Agent tool).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9c`
(branch `eng9c`). Edits and builds are AUTHORIZED in:
- `tensor_cuda/src/autograd.cpp`, `tensor_cuda/include/tc/autograd.h`;
- `tensor_cuda/src/ops.cpp`: the 40 closures' `from_op` calls and their capture lists only;
- new `tensor_cuda/tests/test_eng9c_*.py`;
- new `scripts/eng9c_*.py`, `artifacts/eng9c/`, `tensor_cuda/build-eng9c/`, and a `tc_signal` build folder
  `tc_signal/build-eng9c/` if R-S10 needs one;
- scratch under `/tmp/eng9c_*`. Point `TMPDIR` there.

**Read-only:** everything else here, including `tensor_cuda/CHANGELOG.md` (your entry goes in the final report; the lead
appends it); every other worktree (`tensor_fork_apa_wt_s0y` and `tensor_fork_apa_wt_eng9b` get review seats today; you
copy Build F from `s0y`, nothing else); the production repository; the consumer roots `/mnt/ForgeRealm/Project-Voice`,
`/mnt/ForgeRealm/GRAPA-Native-LLM`, `/mnt/ForgeRealm/GraftRepository` (read only).

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- No git writes (read-only git and `git archive` to a file under `/tmp/eng9c_*` are allowed). No subagents. No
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
- **Prior Art Directive:** as in AGENTS.md (code-site citation, report heading). S0-A section 6 names PyTorch's
  saved-variable version counters; R-S7 follows PyTorch's generated code saving an input only when another input's
  gradient needs it (unverified, lead to check: "autograd codegen should_compute_output SavedVariable").

## Registration checklist (order-lint)

- **L01:** nvcc 12.6, gcc, cmake: `--version` and a no-op each; a no-op row through the stand-in.
- **L02:** every staged GPU line is dry-run through `forge-gpu-run` to rc 78 before the report.
- **L05:** n/a. No attribution claim.
- **L08:** ENG9A-F1's GPU and gate scripts, and S0-A's probe and census scripts, if reused, are copied byte for byte into
  `scripts/eng9c_*` with every changed line listed and sha256 before and after.
- **L09:** clock files none: no file is compared whole; GC7 and GC8 compare gradients per element on same-width unsigned
  views after dtype and shape checks. line 4: "product tree identical to `06bb2a16f`" is a tree diff, `git diff --quiet
  06bb2a16f 761f71418 -- tensor_cuda tc_signal scripts` (rc 0 at sealing), not a file compare; line 59: "give their
  recorded outcomes" compares each probe row's outcome fields (completed or raised, error text, `.grad` handle defined),
  never whole receipt files.
- **L03:** n/a (GC3 is a census with a bar of 0 misses, not a share bar).
- **L07:** n/a (no visual form; "layout" refers to `Variable`'s memory layout).
- **L16:** the cheapest pass checks every parent and the output of every op, which passes GC1; GC2(a), GC2(b) and
  GC2(c) exclude it. A pass that declares every captured storage regardless of R-S7 also passes GC1; GC2(c) and mC7
  exclude it. A refusal with a generic text fails GC1's per-op, per-slot text match. A closure missed by the edit
  passes every row written for the others; GC3's census excludes it.
- **L34:** Claude seat (Opus 5.5 high, Agent tool): the rows use the LD_PRELOAD runtime stand-in, which has stopped
  Codex seats.
- **L36 (timing):** n/a (GC9 is reported with no bar; it carries its own A/A null, B/B pairs, in the same lease).
- **L38:** inherited pins: before writing `EXPECTED_CHANGES.json` the seat takes a census of inherited tests that write a
  storage between a forward and its backward (grep `scale_`, `fill_`, `axpy_`, `mark_modified`, `data_ptr`,
  `write_rows` and the optimizer `*_step` calls in `tensor_cuda/tests` and `tc_signal/tests`, then read each hit for a
  later `backward`), listing each with the slot it writes and whether C refuses it. S0-A found one (`test_gl3`, R-S5:
  unaffected). A test that pins completion where C refuses is a STOP for a lead ruling, never an edit. No
  `tensor_cuda/tests` file holds a `source_sha256` seal (grep at `761f71418`), so no predecessor seal refuses an edit to
  `autograd.cpp` or `ops.cpp`.
- **L19:** GC8's arrays are classified per R-F8 (one element: nonzero; two or more: nonzero and non-constant) before
  comparison; GC7's operands are nonzero and non-constant by construction, checked before use.
- **L20:** n/a. No parameter is calibrated; GC9's bar is set here.
- **L21:** write as if public: no personal names, home paths as `$HOME/...`.
- **L25:** n/a. No row depends on thread timing.
- **L40:** pytest uses `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/eng9c_*`. Do not run
  `test_terrain_render.py`.
- **L41:** markers as in the mutant table.
- **L46:** n/a. No `/tmp` confinement fix.
- **L48:** every staged GPU line is run by its dry-run gate exactly as written (same script, same argv, plain
  subprocess from the stated cwd); where the CPU host cannot finish a line, the receipt records the first unmet need.
- **L55:** S0-A's probes `i1_*` (`artifacts/eng9_s0a/probes/PROBES_r3.json`) are the instances; GC0 re-shows them on B.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your own
  scripts is repaired at most 3 times, each recorded.
- **L58:** CPU work runs with `CUDA_VISIBLE_DEVICES=99`; census `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda
  tensor_cuda/tests` first (S0-A's `artifacts/eng9_s0a/L58_CENSUS.txt` is the base record); guard: GC5 lists files with
  a hit for the GPU lane; compute-sanitizer never run.
- **L65:** no deletes, as stated.
- **L67:** builds (C and up to 8 mutant builds; B copied) and receipts stay under 3 GB (ENG9-A's builds were 422 MB and
  313 MB); `df -h /mnt/ForgeRealm` at sealing, 2026-12-21: 119 GB free. Stop line 40 GB before each build.
- **L79:** CPU dry runs of staged lines stop before the lease through `FORGE_GPU_DRY_RUN=1` in the environment of the
  `forge-gpu-run` call (rc 78).
  - L79 budget: every staged line has --min 180 <= --max 540 - margin 60 (GC1, GC4, GC7 and GC8 lines), --min 360 <=
    --max 540 - margin 60 (GC9, with its 2-minute quiet wait) or --min 480 <= --max 540 - margin 60 (GC6 suite parts),
    and its dry-run budget 540 >= min.
  - L79 (run time): each line --min 180 >= its run of under 120 s (basis: ENG9A-F1's ga3_F and ga6 lines in T29, all
    under 120 s at the same budget; GC9's 18 processes are timed on the CPU host under the stand-in first and
    re-budgeted in the report if longer) and --min 480 >= each suite part's run (basis: ENG9A-F1's gpu_F parts);
    retry on 75 (lease not taken): only a line with no `RESULT.json` under `artifacts/eng9c/gpu/<line>/`.
  - L79 (host proof): GC8's 2 consumer steps x their engine call sites prepared on the CPU build at the consumers' own
    shapes under the stand-in -> `artifacts/eng9c/HOST_PROOF.json`.
  - L79 (lease side): every staged line run from its sealed argv with the device nodes absent (bubblewrap, as ENG9A-F1's
    `LEASE_SIDE.json`) -> `artifacts/eng9c/LEASE_SIDE.json`.
- **L81:** source records: S0-A's `PROBES_r3.json` records completion, refusal and `.grad` handle existence only
  (kernels do not run under the stand-in), never values; `test_gl3`'s receipt (`artifacts/eng8a_f4/gpu/gl3_I/RESULT.json`)
  records per-row pass and exit only, with no dtype, values, shape or device of the gradient.
- **L82:** the writable set above; the write list in the report comes from an observed `git status --ignored`.
- **L89:** routes to a saved storage: the tensor itself, views that share its `Storage` (reshape, transpose, slice,
  `detach`), the output storage, aux tensors returned to the caller (`topk`'s indices), DLPack re-imports (their own
  revision, R-S3), and checkpoint's replay (R-S6); GC1's view rows, GC2 and GC4 cover each.
- **L90:** caller roles from S0-A's `CALLER_CENSUS.json`, counted per role.
- **L99:** cites are from S0-A at `6f23891f7` and from this order at `761f71418`; GC0 re-locates them at `761f71418`.
- **L103:** native libraries: Build B's module (sha256 `6220d493…`, built from `06bb2a16f`, product tree identical to
  `761f71418`) and Build C's module rebuilt after the native edits from a git archive of the tip, each with a full-tree
  sha256 map of `tensor_cuda/src`, `tensor_cuda/include` and `tensor_cuda/tensor_cuda` against its commit in its build
  record; every staged line refuses, before the lease, a module whose sha256 differs from the registered one; gate to
  library map: GC0 B; GC1 to GC5 and GC11 C; GC10 each mutant's own module; GC6 to GC9 B and C.
- **L104:** n/a (no ratio or fraction bar; GC9 is reported).
- **L109:** helpers run as `python3 -B -P`; none shares a standard-library module name.
- **L114:** builds and suites in their own scope (Claude seat); GPU lines through `forge-gpu-run` only, run by the lead.
- **L117:** trained operands per consumer: Voice's weight views, `s_d` and intervention operands; GRAPA's
  `model.parameters()`; GRM scribe's student parameters. GC8 covers Voice and GRAPA; GRM's scribe is named in the
  report's consumer notice.
- **L118:** consumers of the changed behaviour: `tc_signal`'s product `mark_modified()` sites
  (`tc_signal/tc_signal/__init__.py:134,146`, `_conv_backward.py:244`, `_norms.py:69`, `_small.py:53,108`); Voice's
  `_weight_views` (`engine/kokoro_tc/grad.py:228-243`, detached views sharing cached weights); `optim.py` steps
  (R-S4); `test_gl3` (R-S5); the `attach_vjp` and checkpoint revision tests (R-S6); the ENG9-A rows; GC5/GC6
  expectation tables.
- **L125:** each staged line's step script runs `forge-gpu-lease-check --require-held` as its first statement, before it
  imports the engine or any CUDA library and before it touches `CUDA_VISIBLE_DEVICES`, and refuses on a non-zero exit;
  the report cites that file:line per script.
- **L121:** closure missed by the edit: GC3 misses on B = 40 (S0-A `ITEM12_CLOSURE_CENSUS.json`, 40 unguarded reading
  closures) vs bar 0; check-every-parent and R-S7-blind designs are excluded by planted control rows (GC2(a) to (c),
  mC7), not by a summary reading.
- **L126:** n/a (no live run writes the roots the suites read).
- **L127:** Claude seat: the final message is the report; the lead files it at `artifacts/eng9c/REPORT.md`.
- **L128:** n/a (no arm-swapping runner; GC9 alternates processes, not arms inside one runner).
- **L163:** scripts the seat writes or edits print paths via absolute `str(path)` (no repo helper; never
  `Path.relative_to(ROOT)`); static root guard: none in Project-Tensor; the L189 clean-export run companion -> seat.
- **L164:** floors guard each build (a job over 1 GB); on a miss wait 20 min in 60-second steps, then STOP and report.
- **L170:** quiet gate = before GC9's timing, wait until no external seat shim (agy, Codex) or `*-seat` process is
  running and the 1-minute load is at most 4, up to 2 minutes in 15-second steps, then run and flag (`quiet: false`);
  recorded 1-minute load at each process start and end and the seat processes seen; flagged lines carried with the
  flag and counted in the report (GC9 has no bar).
- **L175:** proceed rule present (Registration checklist, L175): lead-run cases are GC1's stand-in-blocked rows, GC4's
  GPU rows, GC6, GC7, GC8 and GC9; a finding that only moves a case, companion or suite to the lead is recorded with its
  id and a static witness in `artifacts/eng9c/LEAD_RUN_ADDED.json` and the seat continues; it stops only for a CPU gate
  FAIL, a build that still fails after 3 repairs, a needed Python product change or closure-arithmetic edit, an inherited
  test that pins completion where C refuses (L38), or the disk floor.
- **L183:** n/a (no relative time bar); GC9's B and C processes alternate in one lease.
- **L189:** clean-export run `artifacts/eng9c/GC5_CLEAN_EXPORT.json` (to be written: the new test files run from a git
  archive of C as well as in the worktree); inputs: tracked none beyond the test files / built the C module /
  skip-when-absent none expected (any you add is listed by file:line in the report).
- **L191:** fixture run `artifacts/eng9c/VERDICT_FIXTURES.json` (row shapes pass, fail, missing receipt, wrong module
  sha256; hand-made rows in the recorded format, approved only in that receipt); name check `artifacts/eng9c/NAME_CHECK.txt`
  (every script and path named in `GPU_LINES.json` exists in C's export); import test
  `tensor_cuda/tests/test_eng9c_verdict_import.py::test_import` (the new scripts import with `-B -P`).

## Done

Your final message gives:
- what changed (file:line), the `from_op` change and the check site, and each gate's verdict with its receipt path;
- GC3's census summary (closures, slots per closure, misses);
- the mutant table with killing rows and markers (equivalents with their reasons);
- module sha256 of B, C and each mutant build;
- `EXPECTED_CHANGES.json` and the GC5 result per lane;
- GC9's stand-in host-time result;
- the staged GPU lines and their dry-run exits;
- a consumer notice draft (Voice, GRAPA, GRM): what changes for each;
- deviations;
- every file written;
- the CHANGELOG entry;
- a "Prior art" heading.
