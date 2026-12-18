# ENG8-H: refuse host tensor storage at the CUDA call that would receive it (implementing round, lab)

Follows:
- the survey `docs/ENG8_S0_SURVEY.md`: item 1, HOST-COMPUTE-HMM, §1.1 to §1.6, and §"Draft order ENG8-H". The S0
  receipts are at `67b71a4b5`; the census is `artifacts/eng8_s0/CENSUS_ITEM1.json`.
- ENG5's parked attempt at the same defect: `artifacts/eng5/REPORT.md` in `tensor_fork_apa_wt_eng5`, and its blind
  reviews REV1 `51182b7f7`, REV2 `fb10c24b4` and REV3 `0764373c9`, read with `git show`.

ID reuse: R-H1 to R-H9 also name the rulings of APA-MX7B-F4, on another lane. In this order they are ENG8-H's
rulings, as the survey numbers them.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`
(branch `eng8h`, from `ed595ee10`, a clean merge of the ENG8-A round `eng8a` and the NARROW-I1 round `narrowi1`).
Edits, builds and CPU runs are AUTHORIZED, limited to:
- **engine sources:** `tensor_cuda/src/{kernels.cu, ops.cpp, conv.cu, matmul.cu, gemm_apa.cu, autograd.cpp}`, and
  any other file under `tensor_cuda/src/` that holds a launch, cuBLAS or tensor-copy statement GH0 says needs a guard.
  List each file outside the first six in the report, with the reason. Only guard statements, the guard helper, and
  declarations.
- **one helper declaration:** `tensor_cuda/include/tc/core.h`.
- **the tests R-H6 lists:** to rebase their host-launch expectations to the guard's refusal, each change registered
  first.
- **new test files:** `tensor_cuda/tests/test_eng8h_host_guard.py`, and a stand-in copy
  `tensor_cuda/tests/support/eng8h_fakert.c` (from `eng8_fakert.c`, with every change listed).
- **lab files:** new `scripts/eng8h_*.py`, everything under `artifacts/eng8h/`, and the build directory
  `tensor_cuda/build-eng8h/`.
- **on the root disk:** mutant builds only under `/tmp/eng8h_mut/`; scratch only under `/tmp/eng8h_*`. Point `TMPDIR`
  there for every command.
- **logs:** `logs/eng8h_*`.

**Read-only:**
- Every other file here. That includes `tensor_cuda/tests/support/eng8_fakert.c`, which ENG8-A's tests use, and
  ENG8-A's and NARROW-I1's receipts.
- ENG5's worktree `tensor_fork_apa_wt_eng5`.
- The consumer roots, grep only: `/mnt/ForgeRealm/GraftRepository/core`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and
  `/mnt/ForgeRealm/Project-Voice/engine`.
- Committed files of other branches, by `git show`.
- Off limits entirely: the production repository, and the worktrees `tensor_fork_apa_wt_s0x`,
  `tensor_fork_apa_wt_narrowi1` and `tensor_fork_apa_wt_mx7bf1`. Seats and staged GPU lines depend on them as they are.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.

**GPU:** you run no GPU work of any kind. You stage GPU lines and dry-run them; the lead runs them.

## Why

TensorCUDA's compute entries pass a host tensor's storage to a CUDA call. Without a GPU, the launch fails. With a
GPU that has heterogeneous memory management (HMM), the kernel reads and writes pageable host memory.

ENG5-F2 recorded a glibc heap abort from exactly this: `adagrad_step` was launched on a host operand, the buffer was
freed before the launch finished, and the run died with exit -6.

ENG5's fix put guards at the bindings, with emptiness predicates. Three blind reviews found it both over-refusing and
under-refusing, and it was parked.

The S0 survey proposes a guard rule placed at the CUDA call itself. It never refuses a call that Build B serves with
no CUDA call, and it never checks an operand the call does not receive. This round implements that rule.

## Lead rulings (binding)

- **R-H1, the guard rule G.**
  - **Placement:** an inserted statement directly before each CUDA call that passes tensor storage: a kernel launch,
    a cuBLAS call, or `cudaMemcpy`/`cudaMemset` on tensor pointers. The guard comes before any dereference of host
    storage and before any caller-visible effect.
  - **Refuses** if any tensor whose storage pointer that call receives has `numel() > 0` and `!device.is_cuda()`.
  - **Nothing else changes:** no new shape rule, no arithmetic other than `numel()`, and no indexing.
  - **Allowed before the refusal:** a timer, a fresh output allocation, or `cudaGetDevice`. RAII frees fresh
    allocations.
  - **Not allowed before a later refused launch:** writes to caller-owned storage, revision bumps, and workspace
    counter changes.
  - The guard is never written inside a launch's argument list. nvcc evaluates kernel arguments after the
    configuration push (`artifacts/eng8_s0/probe/LAUNCH_EXPANSION.txt`).
- **R-H2:** empty operands (`numel() == 0`) are not checked. A kernel that reads an empty operand is a shape defect.
  Record each one you find as a successor; do not fix it here.
- **R-H3:** cross-CUDA-device checks are out of scope.
- **R-H4:** the message names the primitive and the operand, as `"<primitive>: <operand> must be a CUDA tensor (got
  host storage)"`. The exact text is yours, but it must keep both names. No thread-local entry names.
- **R-H5:** a multi-launch in-place entry checks the union of all its launches' operands before its first launch, or
  before its first write to caller storage, whichever comes first. This covers the optimizers, `axpy_`, `scale_`,
  backward accumulation and workspace entries. List each such entry in a census.
- **R-H6:** CPU-lane tests whose passing controls expect `CUDA error at <op>` from a host launch are rebased to accept
  G's refusal at the same device step:
  - `test_bwdf1_copy_ops.py:239-252`;
  - `test_bwdf2_fixes.py`, `test_bwdf3_fixes.py` and `test_bwdf4_hardening.py`, at their `["CUDA error at` rows;
  - `test_bwdf1_zero_extent.py:410`;
  - `test_eng4_matmul.py:170`.

  Re-take the list by collection, and register it in `INTENDED_CHANGES.json` before the after-run.
- **R-H7:** cuBLAS and tensor-copy sites are included.
- **R-H8:** the stand-in runtime is the CPU instrument for mixed rows. Use your copy `eng8h_fakert.c`. Build B, and
  any mutant that drops or weakens a guard, never runs with host operands on a GPU.
- **R-H9:** the guard's cost on one APA decode cell and one GEMV cell is reported, with no bar.

## Gates

- **GH0 (lint, mechanical):**
  - Every launch, cuBLAS and tensor-copy statement in E's sources is directly preceded by a guard whose list covers
    every `.data_ptr()` tensor in the statement. The 27 computed-pointer statements from `LAUNCH_CENSUS.json` are
    mapped by hand, with the mapping in the receipt.
  - Every added product line is a guard statement, the helper or a declaration.
  - No guard sits inside a launch argument list.
  - Census table: `artifacts/eng8h/GH0_LINT.json`. Every launch statement is a row, with its file:line, the guard
    line and the operand list.
- **GH1 (CPU, GPU hidden, counters):**
  - The 125 compute entries on E raise the guard refusal with 0 launch, copy, fill and cuBLAS calls. B's rows are
    `artifacts/eng8_s0/probe/BASE_host_probe.json`.
  - Every NO, HOST and REF entry is unchanged on E: message and counts equal to B's.
- **GH2 (CPU, stand-in):** every compute entry runs with each operand position on the host and the others
  CUDA-labelled. E refuses, naming that operand. B records the launch, which the stand-in does not execute.
- **GH3 (CPU, all-host and stand-in):** ENG5-F1's empty modes (empty, emptylast, emptyop:i, emptyoplast:i). Wherever B
  made no work call, E equals B exactly. This includes REV3 F02's zero-trip rank row and REV1 F02's empty-zeros
  sentinel.
- **GH4 (CPU, stand-in):** each in-place entry with a host operand. After the refusal, the CUDA-labelled operands'
  bytes and revisions are unchanged (R-H5).
- **GH5 (GPU, Build E only, staged):** one mixed row per primitive family. Each is refused with no launch.
- **GH6 (CPU):** the CPU suite per test ID, B against E. Differences are allowed only where `INTENDED_CHANGES.json`
  lists them, and no unexpected difference.
- **GH7 (GPU, staged):** the GPU suite per test ID, B against E, in shards of at most 480 s each.
- **GH8, mutants:** `MUTANTS.json` is written before any mutant runs. Each mutant has an `ENG8H_MUTANT_LINE <id>`
  marker at the mutated line, and its verdict requires the marker in the killing row.

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | mH1 | the `ew_unary` guard dropped | GH1 `T.relu`, work_calls == 0 |
  | mH2 | the `ew_binary` guard checks the first operand only | the GH2 row with a CUDA and b host, refused |
  | mH3 | a guard moved after its launch | GH1: no `cudaLaunchKernel` before the refusal |
  | mH4 | empty operands checked | GH3 zero-trip rank row equal to B |
  | mH5 | the multi-launch hoist dropped in `adam_step` | GH4: bytes unchanged |
  | mH6 | a guard written inside the launch argument list | GH2 follow-up: after a refused row, an all-CUDA-labelled call in the same child succeeds |

  Guard-dropping mutants never run on a GPU.
- **GH9 (staged, report only):** the R-H9 cost line.
- **GH10, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`.

**Registered acceptance:**
- **The seat's part passes when:** GH0 to GH4, GH6, the CPU-killable mutants and GH10 pass, and GH5, GH7 and GH9
  are staged and dry-run clean.
- **The round is ACCEPTED when:** the lead's GPU lines pass.
- **After that:** a blind cross-model review.
- This is lab work; no promotion is asked.

## Builds

- **Build B:** this branch's base `ed595ee10`, default configuration, built from a `git archive` of the commit.
- **Build E:** this round's tree, built from a `git archive`-equivalent copy of the tracked files plus your changes.
- **Mutant builds:** under `/tmp/eng8h_mut/<id>/`.
- Build out of tree, the way ENG8-A did: `scripts/eng8a_build.py` is in this tree, so copy it to
  `scripts/eng8h_build.py` with every changed literal listed.
- Each receipt records the module sha256 and a sha256 map of every engine source.
- Never build into the package directory `tensor_cuda/tensor_cuda/`.

## Mechanism & scope

- **Measures:** whether any CUDA call receives the storage of a non-empty host tensor; whether each refusal comes
  before any caller-visible effect; and whether Build B's results are unchanged for calls that make no CUDA call.
- **Mechanism doc:** `docs/ENG8_S0_SURVEY.md`
- **Exercises:** Build E against Build B, with all-host rows (GPU hidden), mixed and empty rows under the stand-in,
  the CPU suite per ID, a staged Build-E-only GPU sample, and the staged GPU suite.
- **Does not cover:**
  - cross-CUDA-device checks (R-H3);
  - empty-operand reads (R-H2, successor);
  - tc_signal's own native code;
  - the packed `.cuh` entries, paint, terrain and dda, which already refuse host operands (survey §1.4);
  - promotion.
- **Required evidence:**
  - the diff;
  - build receipts with module sha256s;
  - `GH0_LINT.json`;
  - GH1 to GH4 and GH6 results;
  - the R-H5 census;
  - `INTENDED_CHANGES.json`;
  - `MUTANTS.json` and `MUTANT_RESULTS.json`;
  - the staged GPU lines with dry-run exits.
- **Operand census:** `CENSUS_ITEM1.json`'s 125 compute entries and their launch statements (`LAUNCH_CENSUS.json`,
  201 statements in 20 files). Grep the consumer roots for host engine tensors passed into compute; the survey found
  none.
- **Baseline isolation:** Build B is the reference for GH1 to GH4, GH6 and GH7. Production is read-only.
- **Forbidden configuration:**
  - any change to a result where B makes no CUDA call (GH3);
  - a new shape rule, validation or arithmetic beyond `numel()` (R-H1);
  - a guard inside a launch argument list;
  - edits outside the writable set;
  - git writes;
  - deleting anything yourself outside `/tmp`.

## Machine rules

- **CPU:** System-Claude asks every lane to run CPU-heavy work at `nice -n 19` until about 07:00 on 12-15, because
  another project's GPU lines are short of CPU. So:
  - at most one CPU-busy process of yours at a time, at `nice -n 19`;
  - builds, suite runs and every job over 1 GB run in their own scope:
    `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 ...`;
  - start such a job only with `MemAvailable` at or above 12 GB.

  Another seat (APA-MX7B-F4) is building at the same time.
- **Time:** every command runs under 30 minutes, except builds (under 60) and each per-arm CPU suite run (under 90;
  split it if longer). The round's ceiling is 16 hours of wall time. At the ceiling, stop and report what passed and
  what did not.
- **Disk:**
  - `/mnt/ForgeRealm` had about 39 GB free at sealing, after this worktree's checkout. Stop below 25 GB free there.
  - Builds B and E go in `tensor_cuda/build-eng8h/`; ENG8-A's were 129 MB.
  - Mutant builds go under `/tmp/eng8h_mut/` on the root disk (about 49 GB free). Stop below 20 GB free there.
  - You may remove a mutant build under `/tmp` after its CPU verdict is recorded, except the builds a staged GPU line
    needs.
- **GPU:** you run no GPU work of any kind:
  - never call a GPU step directly, never run `compute-sanitizer`, and never remove or override
    `CUDA_VISIBLE_DEVICES` in a child of yours (use `99` for hidden);
  - a smoke of a staged line is its `FORGE_GPU_DRY_RUN=1` dry run (returns 78), nothing else.

  Stage each GPU line as one command in `artifacts/eng8h/GPU_LINES.json`, in ENG8-A's form:
  `forge-gpu-run --min <at most 480> --max 540 --label eng8h-<line> -- timeout <at most 500>s ...`.
  - Every step script runs `forge-gpu-lease-check --require-held` before it imports the engine, and refuses a module
    whose sha256 differs from its build receipt.
  - Each line writes under `artifacts/eng8h/gpu/<line>/` and refuses to start if that directory exists.

## Registration checklist (order-lint)

- **L01:** the instruments are python3 3.12.3, gcc 13.3.0, nvcc 12.6.85 (not `/usr/bin/nvcc` 12.0), cmake 3.28.3,
  strace and `forge-gpu-run`. First run each with `--version` (`strace -V`; for `forge-gpu-run`, `--status` with
  `FORGE_GPU_RUN_LOG` in scratch), plus a no-op through the stand-in (its control row).
- **L02:** GPU lines carry an explicit `--min`; each line's smoke is its dry run (exit 78).
- **L03:** n/a. No share is gated.
- **L04:** no fallback is added.
- **L07:** n/a. No prediction is registered beyond the survey's measured B behaviour.
- **L08:** the stand-in copy and ENG8-A's build, suite, compare and line scripts are copied with every changed literal
  listed, and sha256 before and after (`COPIED_SCRIPTS.json`).
- **L09:** clock files none: no gate compares a file carrying clock fields.
  - GH1 compares each entry's message string exactly, and its per-function call counts as integers.
  - GH3 "E equals B exactly" compares the outcome, the message, and the host result's sha256 per row.
  - GH4 compares the CUDA-labelled operands' bytes and revision counters before and after.
  - GH6 and GH7 compare each test ID's outcome only (passed, failed, skipped, xfailed, error), never logs or timings.
- **L10:** results on calls that make no CUDA call are held to identity with Build B (GH1's unchanged classes, GH3).
- **L12:** the inherited gate is the test suite per ID. Intended changes (R-H6, the new test file) are listed in
  `INTENDED_CHANGES.json` before the after-run.
- **L14:** n/a. No gain gate.
- **L15:** n/a. No threshold is fitted.
- **L16:** the cheapest pass is binding-level guards with emptiness predicates (ENG5's design). It passes GH1, but GH0's
  per-statement lint and GH3's empty rows fail it. A guard on the first operand only fails GH2 (mH2).
- **L18:** n/a. No owner requirement behind an option.
- **L19:** GH4's byte comparisons first check that each operand is nonzero and non-constant at full width.
- **L20:** n/a. No parameter is calibrated.
- **L21:** write as if public: no personal names, home paths as `$HOME/...`.
- **L22:** rows use the catalogue's shapes and dtypes and recorded seeds.
- **L25:** each build runs in its own process; comparisons happen afterwards.
- **L32:** n/a. No bounded buffer and no sizing figure.
- **L34:** a Claude seat (Opus 5.5, high effort, Agent tool). The review that follows is a different model.
- **L35:** your registrations may fix cases and seeds. They may not remove, narrow or reclassify anything a gate
  covers. If a clause cannot hold as written, stop and report RED.
- **L37:** n/a. No knob is added.
- **L38:** existing tests change only as R-H6 allows, each listed in `INTENDED_CHANGES.json`.
- **L40:** pytest runs with `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/eng8h_*`. Do not run
  `test_terrain_render.py`, which writes tracked files; list it as excluded from GH6.
- **L41:** each mutant names its killing assertion in `MUTANTS.json` before it runs. The marker shows the killing row
  executes the mutated line.
- **L45:** each staged GPU line records `forge-gpu-run`'s exit, the inner `timeout` exit and the log's sha256. Exit 124
  is a timeout, never a pass.
- **L47:** the mutants' expected failures come from this order and the survey, never from this round's runs.
- **L48:** every GPU line is staged to run as written, through the real `forge-gpu-run`. Before staging, drive each
  line's post-device code on constructed results, and list those steps in `GPU_LINES.json`. No trailing command masks
  an exit.
- **L55:** the instance is survey §1.1's `T.relu` row (`bindings.cpp:1986`, `ew_unary` at `kernels.cu:1380-1390`).
  Re-show it at this base before any edit.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your own
  scripts is repaired at most 3 times, each recorded. The STOP list is exhaustive: a gate FAIL, the disk floors, the
  time ceiling, and a clause that cannot hold (L35).
- **L58:** probes and CPU rows run with `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census
    `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests scripts` before the first run.
  - Guard: no CPU row imports a file with a hit outside a lease.
  - compute-sanitizer is never run.
- **L64:** reads are this worktree, ENG5's worktree, committed files by `git show`, and the consumer roots (grep only).
  The CPU suite's reads are taken from an observed run, the way ENG8-A's GA8 did.
- **L65:** leave-and-list for any file you would remove outside `/tmp`.
- **L67:** builds B and E are under 1 GB on the NVMe. NVMe stop at 25 GB; root-disk stop at 20 GB. The checking
  component is your build and suite driver, before each build and each suite run. On a hit it stops cleanly and writes
  `artifacts/eng8h/STOPPED.txt`.
- **L69:** one reference per operand class:
  - no-CUDA results -> Build B (GH1, GH3);
  - refusals -> the guard rule (GH1, GH2);
  - in-place operand bytes -> their values before the call (GH4);
  - test outcomes -> Build B per ID (GH6, GH7).
- **L74:** filter risk off Codex (Claude Opus 5.5 Agent seat). Plain wording: these are engine operand-device checks and
  their tests.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L77:** every mutant can fail, and each is run (GPU-only kills as staged lines; guard-dropping mutants never on a
  GPU).
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check or the lease. Use it once per staged line. The
  dry-run receipt shows no governor row and no lease record.
- **L79 budget:** every staged line has `--min` at most 480 <= `--max` 540 - margin 30 = 510. Its dry-run JSON shows
  budget >= min.
- **L79 (run time):** each line's `--min` is at least its estimated run. Basis: ENG8-A's suite shards, which used up to
  474 s of a 500 s timeout and were cut to 360 s budgets. A line estimated over 480 s is split.
  - Retry on rc 75, 76 or 124: before relaunching, the lead moves the not-run attempt's receipts to
    `artifacts/eng8h/gpu/<line>.attempt<k>/`, never deleting them.
  - Any other exit is recorded and not retried.
- **L79 (host proof):** before staging, run each step's operand preparation on Build E with the GPU hidden, up to the
  first GPU-only call -> `artifacts/eng8h/HOST_PROOF.json`. Multi-device or large lines: none (one device, an RTX 4070
  SUPER with 12,282 MiB).
- **L79 (lease side):** every distinct lease-side path is run from the sealed argv after `forge-gpu-run --`:
  - from the worktree root;
  - under `bwrap --dev-bind / / --dev /dev`, with the NVIDIA device nodes absent;
  - with a host-only `forge-gpu-lease-check` stand-in that refuses when a GPU is visible;
  - with writes redirected by a tmpfs over the sealed output folders.

  The record goes to `artifacts/eng8h/LEASE_SIDE.json`. Deferred rows: none.
- **L81:** source records: `BASE_host_probe.json` recorded, per row, the outcome, the message and the per-function
  counts. Shapes and dtypes come from the catalogue. Values were recorded only as the sha256 of host results on ok
  rows. Device: host for every operand.
- **L82:** take the write list from GH0's lint table (every guarded statement). Start the census with
  `grep -n "<<<\|cublas\|cudaMemcpy\|cudaMemset" tensor_cuda/src/*.cu tensor_cuda/src/*.cpp`, checked against
  `LAUNCH_CENSUS.json`.
- **L89:** placement below the bindings covers every alias, Tensor method or property, and second-module route by
  construction. Completeness is checked over launch statements (GH0), not over bindings. Control: mH1.
- **L90:** roles from `CENSUS_ITEM1.json`: product (engine sources), test (R-H6 files and the new test), consumer
  (read-only), harness (your scripts and the stand-in). Record the count per role.
- **L99:** the rulings rest on the S0 seat's readings at `6b5c257a5` (survey §1.1 to §1.4, with file:line), filed at
  `67b71a4b5`. This base adds ENG8-A's and NARROW-I1's changes, which touch some of the same entries. The seat's check
  that runs first re-takes `LAUNCH_CENSUS.json` at `ed595ee10` and records every moved or new statement.
- **L102:** n/a (no generated file or registry depends on the writable files).
- **L103:** each staged GPU line refuses, before the lease, a module whose sha256 differs from its build receipt.
- **L104:** no ratio or fraction bar. Every gate is exact; R-H9's cost is reported only.
- **L109:** your helpers run as `python3 -B -P` (or `-I`). None shares a standard-library module name.
- **L111:** n/a. No storage design is emulated.
- **L114:** big jobs run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude seat).
  - GPU side: staged lines set no RLIMIT_AS. The lead runs them in a scope with `MemoryMax=12G` and
    `OOMPolicy=continue`.
  - `GPU_LINES.json` lists each line's expected peak host bytes.
- **L117:** n/a. No gradient formula changes; guards only refuse host storage before a launch, and the backward
  entries' results on CUDA operands are held by GH6 and GH7.
- **L118:** the consumers of the changed checks: the 125 compute entries' callers in the package, the R-H6 tests, and
  the consumer roots (grep). Take the census before the after-run.
- **L119:** every write-once path a staged line creates is listed in `GPU_LINES.json`.
- **L125:** the step script copied from ENG8-A's `scripts/eng8a_gpu_step.py` runs the lease check before importing the
  engine (ENG8-A's `LEASE_SIDE.json`). The copy keeps that order, and its prelude is re-run on the lease side (L79).
- **L127:** Claude seat: your final message is the report. The lead files it at `artifacts/eng8h/REPORT.md`.
- **L128:** n/a (no arm-swapping runner; builds are out of tree).
- **L164:** floors guard builds and suite runs (jobs over 1 GB). On a miss: wait 20 min in 60-second steps, then STOP.
- **L178:** Required outputs -> grants:
  - builds: `tensor_cuda/build-eng8h/` and `/tmp/eng8h_mut/` (granted);
  - the stand-in copy: `tensor_cuda/tests/support/eng8h_fakert.c` (granted);
  - tests pinning the changed shape: the R-H6 files (granted, R-H6). Re-take them with
    `rg -c '\["CUDA error at' tensor_cuda/tests` and by collection.

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes (read-only git is allowed). NO subagents. No background waits: run everything synchronously, each
  command under an explicit timeout.
- No deletes outside `/tmp`, in the leave-and-list form. Never kill a process you did not start.
- Use `command grep` in scripts (`grep` is a shell function here). Never wrap `command grep` in `timeout`: that returns
  rc 127, which looks like "no match". Use `timeout 60 /usr/bin/grep`, or check the rc.
- **Lean code:**
  - No comment says what a section does or why it is correct.
  - A bare order tag (`// ENG8-H`) is allowed, on its own line or at the end of a line, never mid-line.
  - Put your CHANGELOG entry in the final report.
- **Prior Art Directive:** annotate each code site and the report. Known prior art:
  - PyTorch ATen device checks (TensorIterator / `check_same_device`). Unverified; lead to check.
  - NVIDIA HMM documentation.
  - LD_PRELOAD interposition (ENG3/ENG5 counters, this repo).
  - LFI library fault injection (Marinescu and Candea, 2009). Unverified.
  - mutation testing (DeMillo, Lipton and Sayward, 1978).

  Write "no prior art known to me" where none applies.

## Done

Your final message contains, verbatim:
- GH0 to GH10, each PASS, FAIL or STAGED;
- per ruling R-H1 to R-H9: the change and its evidence;
- the GH0 lint summary (statements guarded, files touched);
- the R-H5 census;
- the diff summary;
- every module sha256;
- the mutant table;
- each staged GPU line with its dry-run exit;
- the successors found under R-H2;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
