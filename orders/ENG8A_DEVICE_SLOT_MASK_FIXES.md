# ENG8-A: packed entries on the operand's device, a clean CUDA error slot after every engine raise, mask-passed causality, a public causal_pv, a confined test, and gemm_apa text pins (implementing round)

Follows: `orders/ENG8_S0_BACKLOG_SURVEY.md` and its receipts (`docs/ENG8_S0_SURVEY.md`, `artifacts/eng8_s0/`, commit
`67b71a4b5`).
ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`
(branch `eng8a`, from `s0-1214` = production main `6b5c257a5` plus the S0 orders and receipts, at the commit carrying
this order). Edits, builds and CPU runs are AUTHORIZED, limited to:
- `tensor_cuda/src/`: `apa_spo/packed_launcher.cuh`, `kernels.cu`, `matmul.cu`, `gemm_apa.cu`, `gemm_apa_refine.cuh`,
  `ops.cpp`, `paint_raster.cu`, `bindings.cpp`, `apa_spo/eb3.cuh`, `apa_spo/eb4.cuh`, `apa_spo/packed_prefill.cuh`:
  only the changes the rulings below name, plus host helpers you add for them;
- `tensor_cuda/include/tc/core.h`: F01's text, and declarations of helpers you add;
- `tensor_cuda/tensor_cuda/functional.py` and `tensor_cuda/tensor_cuda/__init__.py`: items 4 and 5 only;
- `scripts/eng6_probe.py` and `tensor_cuda/tests/test_eng6_operand_contracts.py`: item 6 only;
- new: `tensor_cuda/tests/test_eng8a_*.py`, `tensor_cuda/tests/support/eng8_fakert.c` (from
  `artifacts/eng8_s0/support/eng8s0_fakert.c`, with slot-setting injection added), `scripts/eng8a_*.py`,
  everything under `artifacts/eng8a/`, the build directory `tensor_cuda/build-eng8a/`;
- `logs/eng8a_*`, and scratch under `/tmp/eng8a_*`. Point `TMPDIR` there for every command. Mutant builds go under
  `/tmp/eng8a_mut/` (root disk).

**Shared worktree.** A read-only review seat (APA-MX7B-REV2) writes only `artifacts/mx7brev2/` here. Never touch it.
The paths `tensor_cuda/build-eng8s0/` and `tensor_cuda/build-narrows0/` are earlier seats' builds: read-only.
**Read-only:** every other file here; every other worktree (ENG5's `tensor_fork_apa_wt_eng5` for build commands;
`tensor_fork_apa_wt_narrowi1`, where another seat is working, is off limits); the production repository; the consumer
roots `/mnt/ForgeRealm/Project-Voice/engine`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and `/mnt/ForgeRealm/GraftRepository`
(grep only).
**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.
**GPU:** you run no GPU work of any kind. You stage GPU lines and dry-run them; the lead runs them (Machine rules).

## Why

ENG8 S0 re-read seven open engine defects at this base and found all live (`docs/ENG8_S0_SURVEY.md`). This round
fixes six of them (items 2 to 7). Item 1 (host operands reaching kernels) is a separate, larger round (ENG8-H).
- **Item 2, PACKED-CURRENT-DEVICE:** compact `packed_rotate`, `packed_prepare` and `packed_append` allocate and launch
  on the caller's current device, not the operand's (survey §2).
- **Item 3, ENG-STALE-LAST-ERROR:** 85 engine raise sites leave the failed call's error in the thread's CUDA error
  slot, so the next unrelated op can raise it under its own name (survey §3; measured under the stand-in).
- **Item 4, ENG7REV-F04:** causality passed through `attn_mask` (and `is_causal=True` with a mask) still lets a future
  non-finite V turn earlier rows NaN in composed SDPA (survey §4).
- **Item 5, ENG7REV-F05:** the engine's `causal_pv` has no public form; consumers that pair blend kernels with their
  own `tc.matmul` keep the exposure (survey §5).
- **Item 6, ENG6-TEST-FIXED-TMP:** the ENG6 test's probe builds into a fixed `/tmp/eng6_shim` (survey §6).
- **Item 7, ENG7REV2-ITEMS:** six gemm_apa text and hardening items (survey §7).

## Lead rulings (binding)

- **R-A1 (item 2):** the three compact entries take the same switch-and-restore device guard the pitched entries
  already use (`CheckedDeviceGuard`), so allocation and launch happen on the operands' device and the caller's current
  device is restored on every exit path. No engine-wide current-device rule in this round.
- **R-A2 (item 3), option A, consume after report:** every `raises_slot_kept` site in `artifacts/eng8_s0/SLOT_CENSUS.json`
  builds its exception from the call's own returned status (ENG4-F3's attribution rule stands), then consumes the slot
  (`cudaGetLastError()`), then throws, as P1T-FIX8 does (`kernels.cu:405-408`). Messages stay byte-identical.
- **R-A3 (item 3, the 12 `ignored` sites):** cleanup sites (event destroys, a free on an error path),
  `init_default_pool` and `empty_cache` consume the slot after a failure and raise nothing new. `cudaFuncSetAttribute`
  (`kernels.cu:4893`, `:5340`, `:5591`) checks its own status and raises (with consume), naming the entry, before the
  launch it configures. No other new raise.
- **R-A4 (item 4):** row i excludes a non-finite `V[j]` exactly when `attn_mask`, broadcast to the scores' shape, is
  `-inf` at `(i, j)`, or `j` is causally masked under `is_causal`. A finite negative mask value is visible (PyTorch
  float-mask semantics); no threshold knob. When no key is non-finite, the call is `tc.matmul`, bitwise unchanged.
  The lead tells GRM separately about its `-1e4` band (not your action).
- **R-A5 (item 5), form (b):** a public `tc.causal_pv(weights, value, *, chunk_rows, first_query, window=0)` built as a
  Python generalization of `F._causal_pv` that keeps autograd, with the blend mapping `first_query = S - Lq + row0` as
  `gemm_apa.cu:732`. Argument refusals (survey §5.3) happen before any CUDA call. Consumers migrate on their own.
- **R-A6 (item 7):** F01 text corrected; F02 renamed and re-commented as the dense-branch routing budget with no routing
  change; F03 deferred (cost, measured round); F04 `static_assert(kThreads % 32 == 0)`; F05 a new multi-pair W1b GPU
  witness (new file; ENG7 receipts untouched); F06 the site cites Harris (2007) and Luitjens (2014).
- **R-A7:** the stand-in runtime (`eng8_fakert.c`) is accepted as CPU evidence for items 2 and 3; item 3's real-OOM GPU
  line is the device confirmation.
- **R-A8:** the scan cost of items 4 and 5 is reported, not barred (as ENG7-A2).
- **R-A9 (item 6):** as survey §6.4: `eng6_probe.py --shim-dir`, default under TMPDIR, built to a temporary name then
  `os.replace`; the test passes a `tmp_path_factory` folder.

## Gates (registered before any after-run)

- **GA0, re-locate first.** Every survey cite for items 2 to 7 is re-found at this branch's base; a cite that moved is
  recorded; an item whose defect is gone is reported and dropped (not a STOP of the round).
- **GA1 (CPU, stand-in):** survey §2.3's item-2 rows and controls pass on Build E and fail on Build B, for all three
  compact entries.
- **GA2 (CPU, stand-in with slot-setting injection):** one row per raise class of survey §3.3. After the refusal,
  `cudaPeekAtLastError() == 0`, and an unrelated upload plus `a + a` succeeds. The exception message equals Build B's
  byte for byte. Plus one row per R-A3 site: cleanup and pool sites leave the slot clean and raise nothing new;
  `cudaFuncSetAttribute` raises naming the entry, before its launch.
- **GA3 (GPU, B and E):** survey §3.3's real-OOM line: B raises the stale OOM at the next upload; E passes.
- **GA4 (GPU):** survey §4.3's rows, float32 and bf16: masked rows bitwise equal to the zeroed-V reference; finite-V
  calls bitwise equal to Build B; one row with a finite negative mask at an exceptional key stays non-finite.
- **GA5 (GPU and CPU):** survey §5.3's rows: `tc.causal_pv` gives earlier rows finite and equal to the zeroed-key
  reference, with and without `window`; finite V bitwise equal to `tc.matmul`; argument refusals with 0 CUDA calls
  (CPU); one autograd row (gradient of a sum through `tc.causal_pv` equals the gradient through the composed reference
  on finite V, per element).
- **GA6 (CPU):** survey §6.3's strace audit: no write-mode open, mkdir or rename outside the run's `--basetemp` and
  TMPDIR; Build B's control lists `/tmp/eng6_shim`.
- **GA7:** F01 and F06 by grep; F04 a compile-fail row with `kThreads = 250` (the `static_assert` text in the
  compiler output); F05's W1b GPU line against the host emulation.
- **GA8 (CPU):** production's test suite per test ID, Build B against Build E: identical outcomes except the intended
  changes listed in `artifacts/eng8a/INTENDED_CHANGES.json` before the after-run, each with its ruling.
- **GA9 (GPU, staged):** the same per-ID comparison on GPU.
- **GA10, mutants:** survey §"Mutants" mA1 to mA10, each with its killing assertion in `artifacts/eng8a/MUTANTS.json`
  written before any mutant runs, plus mA11 (R-A3: `cudaFuncSetAttribute` status ignored again; GA2 row) and mA12
  (autograd dropped from `tc.causal_pv`; GA5 autograd row). Each mutant writes `ENG8_MUTANT_LINE <id>` to stderr at the
  mutated line, and its verdict needs that marker in the killing row's captured stderr. GPU-only kills are staged.
- **GA11, scope.** Writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`.

**Registered acceptance:** the seat's part passes when GA0, GA1, GA2, GA6, GA7's CPU rows, GA8, the CPU-killable
mutants and GA11 pass, and GA3, GA4, GA5's GPU rows, GA7's W1b, GA9 and the GPU mutants are staged and dry-run clean.
The round is ACCEPTED when the lead's GPU lines pass too. Then a blind cross-model (Codex) review follows. This is an
infrastructure change: promotion needs the owner's verbatim approval and the review receipt.

## Builds

- **Build B:** this branch's base as committed, default configuration, built from a `git archive` of the commit.
- **Build E:** this round's tree, built from a `git archive`-equivalent copy of the tracked files plus your changes.
- **Mutant builds:** under `/tmp/eng8a_mut/<id>/`.
Build out of tree the way ENG5 did (`artifacts/eng5/REPORT.md` in `tensor_fork_apa_wt_eng5`); the S0 seat's build
script copy is `artifacts/eng8_s0/scripts/eng5_build.py`. Each receipt records the module sha256 and a sha256 map of
every engine source. Never build into the package directory `tensor_cuda/tensor_cuda/`.

## Mechanism & scope

- **Measures:** (i) the device each compact packed entry allocates and launches on; (ii) the thread's CUDA error slot
  after every engine raise; (iii) masked non-finite V exclusion in composed SDPA and in the new `tc.causal_pv`;
  (iv) the ENG6 test's write confinement; (v) gemm_apa's text and compile-time pins.
- **Mechanism doc:** `docs/ENG8_S0_SURVEY.md` (items 2 to 7 and the draft ENG8-A) and `tensor_cuda/CHANGELOG.md`.
- **Exercises:** Build E against Build B; the stand-in runtime on CPU; staged GPU lines.
- **Does not cover:**
  - item 1 (ENG8-H);
  - an engine-wide current-device rule;
  - F02 re-pricing and F03;
  - GRM's band mask and any consumer migration;
  - the narrowing fixes (NARROW-I1, another branch);
  - promotion.
- **Required evidence:** the diff; build receipts with module sha256s; GA1, GA2, GA6, GA7 and GA8 results;
  `INTENDED_CHANGES.json`; `MUTANTS.json` and `MUTANT_RESULTS.json`; the staged GPU lines with dry-run exits.
- **Operand census:** the item-2 entries and callers; `SLOT_CENSUS.json`'s 85 + 12 sites (re-taken at GA0); every
  caller of composed SDPA with a mask in the repo and the consumer roots (grep); the tests that call any changed entry.
- **Baseline isolation:** Build B is the reference for GA1 to GA9. Production is read-only.
- **Forbidden configuration:**
  - any change to an exception message (R-A2), a result on finite inputs (R-A4, R-A5), or gemm_apa routing (R-A6);
  - a new raise outside R-A3's `cudaFuncSetAttribute` and R-A5's argument refusals;
  - edits outside the writable set;
  - git writes;
  - deleting anything yourself outside `/tmp`.

## Machine rules

- **CPU:** at most one CPU-busy process of yours at a time, at `nice -n 19`. Builds, suite runs and every job over
  1 GB run in their own scope: `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 ...`,
  started only with `MemAvailable` at or above 12 GB. Another seat (NARROW-I1) is building and running suites at the
  same time.
- **Time:** every command under 30 minutes, except builds (under 60) and the per-arm CPU suite (under 90, split if
  longer). The round's ceiling is 8 hours of wall time.
- **Disk:** `/mnt/ForgeRealm` had 31,629,025,280 bytes free (`df -B1`, 2026-12-14 15:59) and other projects are
  writing. Stop below 25 GB free there. Builds B and E go in `tensor_cuda/build-eng8a/` (the S0 seat's Build B was
  65 MB). Mutant builds go under `/tmp/eng8a_mut/` on the root disk (75,882,565,632 bytes free at 15:59); stop below
  20 GB free there. You may remove a mutant build under `/tmp` after its CPU verdict is recorded, except the builds a
  staged GPU line needs.
- **GPU:** GRM holds the GPU this week (its P1-D run pins the installed engine). You run no GPU work of any kind:
  - never call a GPU step directly, never run `compute-sanitizer`, and never remove or override
    `CUDA_VISIBLE_DEVICES` in a child of yours (use `99` for hidden);
  - a smoke of a staged line is its `FORGE_GPU_DRY_RUN=1` dry run (returns 78), nothing else.
  Stage each GPU line as one command in `artifacts/eng8a/GPU_LINES.json`, in this form:
  `forge-gpu-run --min <estimated seconds, at most 480> --max 540 --label eng8a-<line> -- timeout <≤500>s ...`.
  Every step script a line runs starts with
  `if subprocess.run(["forge-gpu-lease-check"]).returncode != 0: raise SystemExit("not inside a forge-gpu-run lease")`
  before it imports the engine, and refuses a module whose sha256 differs from its build receipt. Each line writes
  under `artifacts/eng8a/gpu/<line>/` and refuses to start if that directory exists.

## Registration checklist (order-lint)

- **L01:** the instruments are python3 3.12.3, gcc 13.3.0, nvcc 12.6.85 (not `/usr/bin/nvcc` 12.0), cmake 3.28.3,
  strace and `forge-gpu-run`. Run each with `--version` (`strace -V`; `forge-gpu-run --status --min 30 --max 540`),
  plus a no-op through the stand-in (its control row), first.
- **L02:** GPU lines carry an explicit `--min`; each line's smoke is its dry run (exit 78).
- **L03:** n/a. No share is gated.
- **L04:** no fallback is added.
- **L07:** n/a. No prediction is registered beyond the survey's measured B behaviour.
- **L08:** the stand-in is copied from `artifacts/eng8_s0/support/eng8s0_fakert.c` with the diff listed; S0 scripts
  reused from `artifacts/eng8_s0/scripts/` with every changed literal listed.
- **L09:** clock files none: no gate compares a file carrying clock fields. line 53: "Messages stay byte-identical"
  compares each exception's message string exactly (no clock or address fields in engine messages). line 82: "byte for
  byte" is the same exact string compare of GA2's message against Build B's. line 95: "identical outcomes" compares
  each test ID's outcome (passed, failed, skipped, xfailed, error) only, never logs or timings (GA8 and GA9). GA4 and
  GA5 bitwise comparisons are per element on same-width unsigned views, after dtype and shape checks.
- **L10:** results on finite inputs are held to identity with Build B (GA4, GA5, GA8).
- **L12:** the inherited gate is production's test suite per ID; intended changes listed first (GA8).
- **L14:** n/a. No gain gate.
- **L15:** n/a. No threshold is fitted.
- **L16:** the cheapest pass would fix `check_cuda_status` only. GA2's per-class rows exclude it (the Storage row fails
  on B). For item 2, guarding one entry only is excluded by GA1's three-entry rows and mA1/mA2.
- **L18:** n/a. No owner requirement behind an option.
- **L19:** GA4 and GA5 arrays are checked nonzero and non-constant at full width before any comparison.
- **L20:** n/a. No parameter is calibrated.
- **L21:** write as if public: no personal names, home paths as `$HOME/...`.
- **L22:** GA4 and GA5 inputs use recorded seeds; shapes from the survey.
- **L25:** each build runs in its own process, with the same inputs from the same seeds, compared afterwards.
- **L32:** n/a. No bounded buffer and no sizing figure.
- **L34:** a Claude seat (Opus 5.5, high effort, Agent tool). The review that follows is Codex, so it is cross-model.
- **L35:** your registrations may fix cases and seeds; they may not remove, narrow or reclassify anything a gate
  covers. If a clause cannot hold as written, stop and report RED.
- **L37:** n/a. No knob is added (R-A4 has no threshold).
- **L38:** existing tests change only as R-A9 allows (`test_eng6_operand_contracts.py`), listed in
  `INTENDED_CHANGES.json`.
- **L40:** pytest runs with `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/eng8a_*`. Do not run
  `test_terrain_render.py` (it writes tracked files); list it as excluded from GA8.
- **L41:** each mutant names its expected failing assertion in `MUTANTS.json`, written before it runs; the marker
  shows the killing row executes the mutated line.
- **L45:** each staged GPU line records `forge-gpu-run`'s exit, the inner `timeout` exit and the log's sha256. Exit 124
  is a timeout, never a pass.
- **L46:** GA6 is the confinement gate: baseline from Build B's run in a fresh `--basetemp` (the control that shows the
  audit catches `/tmp/eng6_shim`), every run compared with that rule, writes attributed to the traced process tree
  only (strace `-f`), by path; allowed outputs are the run's `--basetemp` and TMPDIR, named here.
- **L47:** the mutants' expected failures come from this order and the survey, never from this round's runs.
- **L48:** every GPU line is staged to run as written, from the worktree root, through the real `forge-gpu-run`.
  Before staging, drive each line's post-device code (readback, comparison, verdict) on constructed results, and list
  those steps in `GPU_LINES.json`. No trailing command masks a line's exit.
- **L55:** each live item's instance, as survey §2.1, §3.1, §4.1, §5.1, §6.1 and §7, re-shown at GA0.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your
  own scripts is repaired at most 3 times, each recorded.
- **L58:** probes and CPU rows run with `CUDA_VISIBLE_DEVICES=99`; CUDA_VISIBLE_DEVICES overrides: census
  `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests scripts` before the first run; guard: no
  CPU row imports a file with a hit outside a lease; compute-sanitizer never run.
- **L64:** reads are this worktree, ENG5's worktree for build commands, and the consumer roots (grep only).
- **L65:** leave-and-list for any file you would remove outside `/tmp`.
- **L67:** builds B and E under 1 GB on the NVMe; NVMe stop 25 GB (dispatch reading 31,629,025,280 bytes); root-disk
  stop 20 GB (dispatch reading 75,882,565,632 bytes). The component that checks is your build and suite driver, before
  each build and each suite run; on a hit it stops cleanly and writes `artifacts/eng8a/STOPPED.txt`.
- **L69:** one reference per operand class: finite-input results -> Build B (GA4, GA5, GA8); the error slot -> the
  stand-in rows and the real-OOM line (GA2, GA3); device placement -> the stand-in (GA1); write confinement -> GA6;
  test outcomes -> Build B per ID.
- **L74:** plain wording. These are engine device, error-status and masking fixes and their tests.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L77:** every mutant can fail, and each is run (GPU-only kills as staged lines).
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check or the lease; use it once per staged line; the
  dry-run receipt shows no governor row and no lease record.
- **L79 budget:** every staged line has `--min` at most 480 <= `--max` 540 - margin 30 = 510, and its dry-run JSON
  shows budget >= min.
- **L79 (run time):** each line's `--min` >= its estimated run (basis: the host proof's timing plus the survey's
  "under 5 min" per line; suite shards from ENG5's 480-500 s lines); a line estimated over 480 s is split. Retry on
  rc 75, 76 or 124: the lead moves the not-run attempt's receipts to `artifacts/eng8a/gpu/<line>.attempt<k>/` (never
  deleting them) before relaunching; any other exit is recorded and not retried.
- **L79 (host proof):** before staging, run each step's operand preparation on Build E with the GPU hidden, at the
  smallest geometry that keeps the same code path, up to the first GPU-only call, asserting each entry's preconditions
  from its contract -> `artifacts/eng8a/HOST_PROOF.json` (one row per step and call site). Multi-device or large
  lines: none planned on one device (lead receipt, `nvidia-smi`, 2026-12-14: 1 GPU, RTX 4070 SUPER, 12,282 MiB);
  GA3's OOM line requests 1 TiB on purpose and must fail allocation.
- **L79 (lease side):** every distinct lease-side path (each step script, each suite shard, each GPU mutant kind) is
  run from the sealed argv after `forge-gpu-run --`, from the worktree root, under `bwrap --dev-bind / / --dev /dev`
  (NVIDIA device nodes absent) with a host-only `forge-gpu-lease-check` stand-in that refuses when a GPU is visible,
  and writes redirected by a tmpfs over the sealed output folders -> `artifacts/eng8a/LEASE_SIDE.json`. Deferred rows:
  none. Direct CUDA runtime calls: the GA2 rows call `cudaPeekAtLastError` through the stand-in on CPU only; any GPU
  step that calls the runtime directly consumes each call's status at the call, and the seat lists where. Stand-ins:
  `forge-gpu-lease-check` only; PATH recorded in the receipt.
- **L81:** expectations from S0 receipts give a 'source records: ...' line: `FAKERT_PROBES.json` records, per case,
  the call made, the slot value, the message and the device counters under the stand-in (not a real device); the DS1
  r7 GPU receipt records the slot value 906 and the message only.
- **L82:** `grep -n "check_cuda_status\|cudaGetLastError\|CheckedDeviceGuard" tensor_cuda/src/*.cu tensor_cuda/src/*.cpp
  tensor_cuda/src/apa_spo/*.cuh` starts the census; the write list comes from an observed run.
- **L89:** evasion: a raise site that consumes under another helper name, or an entry reachable under an alias. Excluded
  by GA0's re-taken slot census (by call text, not helper name) and GA2's per-class rows. Control: mA3 to mA5.
- **L90:** roles: product (engine sources and package), test (existing tests, R-A9 only), consumer (read-only),
  harness (your scripts and the stand-in). Record the count per role.
- **L99:** the rulings rest on the S0 seat's readings at `6b5c257a5` (survey §2.1, §3.1, §4.1, §5.1, §6.1, §7, with
  `file:line`), filed at `67b71a4b5`; the lead checked the survey's sha256. Seat check that runs first: GA0.
- **L102:** no generated file or registry depends on the writable files.
- **L103:** each staged GPU line refuses, before the lease, a module whose sha256 differs from its build receipt; the
  receipt carries the full-tree source sha256 map.
- **L104:** no ratio or fraction bar. Every gate is exact.
- **L109:** your helpers run as `python3 -B -P` (or `-I`). List every `.py` you wrote; none shares a standard-library
  module name.
- **L111:** n/a. No storage design is emulated.
- **L114:** big jobs run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude seat). L114 GPU: staged
  lines set no RLIMIT_AS; the lead runs them in a scope with `MemoryMax=12G` and `OOMPolicy=continue`;
  `GPU_LINES.json` lists each line's expected peak host bytes.
- **L117:** item 5's autograd form: the trained operands are `weights` and `value` (both may require grad in GRAPA's
  composed path); GA5's autograd row checks both gradients.
- **L118:** the consumers of the changed checks: `SLOT_CENSUS.json`'s sites, the compact packed entries' callers, every
  masked SDPA caller and every test that calls a changed entry (census before the after-run).
- **L119:** every write-once path a staged line creates is listed in `GPU_LINES.json`.
- **L127:** Claude seat: your final message is the report; the lead files it at `artifacts/eng8a/REPORT.md`.
- **L128:** n/a (no arm-swapping runner; builds are out of tree).
- **L164:** floors guard builds and suite runs (jobs over 1 GB); on miss: wait 20 min in 60-second steps, then STOP.

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes (read-only git is allowed). NO subagents. No background waits: run everything synchronously, each
  command under an explicit timeout.
- No deletes outside `/tmp`, in the leave-and-list form. Never kill a process you did not start.
- Use `command grep` in scripts (`grep` is a shell function here).
- **Lean code:** no comment says what a section does or why it is correct; a bare order tag where a line would look
  wrong is allowed (`// ENG8-A`). F06's citation is the Prior Art Directive's code-site citation. Put your CHANGELOG
  entry (date, order id, what changed, the rulings, commit left blank) in the final report; the lead appends it at
  merge.
- **Prior Art Directive:** annotate each code site and the report. Known: c10 `CUDAGuard` (PyTorch); the CUDA Runtime
  error model and PyTorch's `C10_CUDA_CHECK_WARN`; P1T-FIX8 in this repo; FlashAttention-2 predicate masking (Dao,
  2023) and PyTorch SDPA float-mask semantics; Harris (2007), Luitjens (2014); pytest `tmp_path_factory` and POSIX
  `rename`; mutation testing (DeMillo, Lipton and Sayward, 1978). Write "no prior art known to me" where none applies.

## Done

Your final message contains, verbatim:
- GA0 to GA11, each PASS, FAIL or STAGED;
- the diff summary, per item;
- every module sha256;
- GA1 and GA2's rows, GA6's audit, GA7's CPU rows;
- GA8's CPU per-ID result and the intended changes;
- the mutant table;
- each staged GPU line with its dry-run exit;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
