# NARROW-I1: refuse the extents and scalars that reach an `int` narrowing unchecked (implementing round)

Follows: `orders/NARROW_S0_SURVEY.md` and its receipts (`docs/NARROW_S0_SURVEY.md`, `artifacts/narrow_s0/`, commit
`dcd58c9fd`).
ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1`
(branch `narrowi1`, from `s0-1214` = production main `6b5c257a5` plus the S0 orders and receipts, at the commit
carrying this order). Edits, builds and CPU runs are AUTHORIZED, limited to:
- `tensor_cuda/src/kernels.cu` and `tensor_cuda/src/bindings.cpp`: only the refusals of F1 to F4 below, plus host
  helpers you add for them;
- `tensor_cuda/include/tc/*.h`: only declarations of helpers you add (for example, exposing ENG6's
  `check_int_value` to the bindings);
- the new `tensor_cuda/tests/test_narrow_i1_*.py`, new `scripts/narrowi1_*.py`, everything under `artifacts/narrowi1/`;
- the build directory `tensor_cuda/build-narrowi1/` for Build B and Build E only;
- mutant builds only under `/tmp/narrowi1_mut/` (the root disk; see Machine rules);
- `logs/narrowi1_*`, and scratch under `/tmp/narrowi1_*`. Point `TMPDIR` there for every command.

**Read-only:** every other file here (the S0 survey and census included); every other worktree (ENG6's receipts are
on branch `eng6`, read with `git show`); the production repository; and the consumer roots
`/mnt/ForgeRealm/Project-Voice/engine`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and `/mnt/ForgeRealm/GraftRepository`
(grep only).
**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.
**GPU:** you run no GPU work of any kind. You stage GPU lines and dry-run them; the lead runs them (Machine rules).

## Why

ENG6 made TensorCUDA refuse extents that overflow its integer arithmetic. The NARROW S0 survey re-took the narrowing
census at this base (528 sites, 0 unclassified) and found 32 sites ENG6 does not reach: an entry checks a launch grid
or a row count, then narrows another extent (or a scalar) to an `int` kernel argument. Above `INT_MAX` these entries
return a silently wrong result: an unwritten output, zeros, every element mapped to `codebook[0]`, an empty sort, or a
different causal geometry. The table is `docs/NARROW_S0_SURVEY.md` section 4 (D1 to D12) and
`artifacts/narrow_s0/DEFECTS.json`. No consumer passes extents near these limits today; the engine contract is that it
refuses what it cannot compute.

## Lead rulings (binding)

- **R-1, refuse; never widen or clamp.** Each reachable extent is refused at the entry, before the output allocation
  and before any CUDA call, through ENG6's `check_int_value` / `check_int_extent` (`kernels.cu:103`, `:108`), naming
  the entry, the operand or axis and the value. A value at or below `INT_MAX` is never refused.
- **R-2, the scalars are in scope.** `Lq` and `window` (D12, five bindings) outside `[INT_MIN, INT_MAX]` are refused in
  the binding before the engine call, naming the argument.
- **R-3, `Tensor.sort` refuses** a last extent above `INT_MAX` in the binding (D11). `k` is not widened.
- **R-4:** no standing census gate in this round. The round's own G1 re-runs the census.
- **R-5:** the scanner's false positives stay as they are (lab tool).
- **R-6, the two outside findings are taken here** (same entries, same lines): (a) `apa_blend_softmax` refuses a rank
  whose shape differs from bulk's, as the sink variant already does (`kernels.cu:4617`); (b) `apa_quantize_gather`
  refuses a codebook with fewer than `boundaries.numel() + 1` entries, and boundaries or codebook of a dtype or device
  other than the one the kernel reads. Each refusal precedes any CUDA call.
- **R-7:** every new refusal raises `RuntimeError` (through `check_int_value` or the same form), not `ValueError`.
- **R-8, GPU fit.** A GPU line runs only if, inside the lease, the device reports free memory of at least the line's
  bytes plus 512 MiB; otherwise it exits as "not run" (a registered exit, not a pass). Lines over 10 GiB are CPU models.

### The fixes

- **F1:** D1 to D10, per the survey's section 5 "Fix sites" table: `apa_quantize_gather` (D1), `apa_blend_softmax`
  and `_sink` (D2, D3, with the S check moved before `NDArray out`), `int4_linear_fused` (D4 to D6),
  `intn_linear_fused` (D7, D8, bytes included), `mxfp4_linear_launch` (D9, D10, shared by both mxfp4 entries).
- **F2:** D11 (`Tensor.sort`, R-3).
- **F3:** D12 (`Lq` and `window`, R-2).
- **F4:** R-6 (a) and (b).
- Guarded and harmless sites do not change.

## Gates

- **G0, census first.** Re-run the S0 census scripts (`artifacts/narrow_s0/narrows0_*.py` with the copied ENG6
  scanner) at this branch's base before any edit. STOP and report if any `defect_reachable` row moved or any
  `unclassified` row appears.
- **G1, census after.** Re-run it on Build E's tree. Every S0 `defect_reachable` row is now `guarded_upstream`, citing
  the new refusal; no new `defect_reachable` or `unclassified` row; every other row's class unchanged.
- **G2, CPU refusal rows** (GPU hidden, `CUDA_VISIBLE_DEVICES=99`, host operands, ENG3's CUDA call counter
  `tensor_cuda/tests/support/cudart_count.c`): the rows of the survey's "Witnesses" table, kind "CPU refusal rows"
  (D1, D2/D3, D6a, D6b, D6c, D7, D8a, D8b, D8c, D8e, D10c, D11, D12), plus one row per R-6 refusal. Each refuses on
  Build E with the entry, operand and value in the message and 0 CUDA calls. Heavy rows (host operands of 4 to 8 GiB)
  run one at a time in the scope of Machine rules.
- **G3, boundary pairs.** For each refused operand: `INT_MAX` is accepted (it reaches the next check or the device; on
  host operands the existing device refusal fires, or the counter shows at least one call), and `INT_MAX + 1` is
  refused. Where `INT_MAX` itself cannot be built in 12 GiB of host memory, the pair runs in the CPU model (G5) and
  the reason is listed.
- **G4, no regression.** Production's test suite, per test ID, Build B against Build E, on CPU, and staged as GPU
  lines. Outcomes are identical; no existing test changes.
- **G5, CPU arithmetic models** for the paths that cannot fit (the survey's list: D2, D3, D4 G-only, D5, D6a, D8b,
  D8d, D8e G-only, D9, D10a, D10b, D10d). Each model asserts: (i) the fixed entry's refusal predicate is true for every
  sampled operand value whose int32 value differs from its int64 value, over the registered sample 2^31 - 1, 2^31,
  2^32 - 1, 2^32 and 2^32 + 5; (ii) the model reproduces Build B's observed behaviour on the GPU-fit cases (D6c, D8c,
  D10c) when the lead's GPU lines report, and the model is marked "provisional" until then.
- **G6, GPU lines (staged), Build B against Build E:** D1 (B gives `codebook[0]` where a host reference gives the last
  entry; E refuses), D6c, D8c and D10c (B returns 0 where the host reference is nonzero; E refuses), D8a (B leaves
  sampled rows unwritten against a host reference; E refuses), D6b and D7 (only if R-8's pre-check passes), D12 (small
  tensors: B runs with the narrowed geometry, E refuses). Plus G4's GPU half.
- **G7, mutants** (validity of the new tests). Each one fails its named assertion in `artifacts/narrowi1/MUTANTS.json`,
  written before any mutant runs. The mutants are the survey's n1 to n20 (section 5 "Mutants"), plus n21 (drop R-6
  (a)) and n22 (drop R-6 (b)'s codebook-size check). Each mutant writes a mutant-only marker at the mutated line
  (`fprintf(stderr, "NARROWI1 <id>\n")`), and its verdict needs that marker in the killing row's captured stderr. GPU-only
  kills are staged as GPU lines.
- **G8, scope.** Writes only in the writable set. No GPU use. No git writes, nothing deleted (outside `/tmp`).

**Registered acceptance:** the seat's part passes when G0, G1, G2, G3, G4's CPU half, G5 (provisional where marked),
the CPU-killable mutants and G8 pass, and G6, G4's GPU half and the GPU mutants are staged and dry-run clean. The
round is ACCEPTED when the lead's GPU lines pass too. Then a blind cross-model (Codex) review follows. This is an
infrastructure change: promotion needs the owner's verbatim approval and the review receipt.

## Builds

- **Build B:** this branch as committed, default configuration.
- **Build E:** this round's tree.
- **Mutant builds:** one per mutant, under `/tmp/narrowi1_mut/<id>/`.

Build out of tree, the way ENG5 and ENG6 built their arms (`artifacts/eng5/REPORT.md` in `tensor_fork_apa_wt_eng5`
records the commands). Each build receipt records the module sha256 and a sha256 map of every engine source
(`tensor_cuda/src/`, `tensor_cuda/include/`, `tensor_cuda/tensor_cuda/`). Never build into the package directory
`tensor_cuda/tensor_cuda/`.

## Mechanism & scope

- **Measures:** whether every narrowing the S0 census found reachable is refused before any CUDA call, with accepted
  results bitwise unchanged.
- **Mechanism doc:** `docs/NARROW_S0_SURVEY.md` (sections 4 and 5) and `tensor_cuda/CHANGELOG.md` (ENG6's shipped
  operand contract).
- **Exercises:** the eight entries of D1 to D12 and R-6; the census before and after; Builds B and E plus mutant
  builds; CPU refusal rows with the CUDA call counter; CPU models; staged GPU lines.
- **Does not cover:**
  - widening any kernel argument (R-1);
  - guarded or harmless sites;
  - the ENG8 backlog (a separate survey);
  - UBSan instrumentation points (ENG6-F3's ceiling census, not re-taken);
  - performance and promotion.
- **Required evidence:** the census before and after; the diff; build receipts with module sha256s; G2, G3 and G5
  results; `MUTANTS.json` and `MUTANT_RESULTS.json`; G4's CPU per-ID before and after; the staged GPU lines with their
  dry-run exits.
- **Operand census:** the D1 to D12 and R-6 entries, their in-repo callers, the consumer sites (grep), and every test
  that calls them.
- **Baseline isolation:** Build B is the reference for G3, G4 and G6. Production is read-only.
- **Forbidden configuration:**
  - any change to a result Build B gives for operands at or below `INT_MAX`;
  - a refusal that runs after a CUDA call or after the output allocation;
  - widening or clamping;
  - edits outside the writable set;
  - git writes;
  - deleting anything yourself outside `/tmp`.

## Machine rules

- **CPU:** at most one CPU-busy process of yours at a time, at `nice -n 19`. Builds and every job over 1 GB (the heavy
  G2 rows) run in their own scope: `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p
  CPUWeight=50 ...`. Start one only with `MemAvailable` at or above 12 GB (heavy rows: at or above the row's bytes plus
  4 GB).
- **Time:** every command under 30 minutes, except builds (under 60). The round's ceiling is 8 hours of wall time.
- **Disk:** `/mnt/ForgeRealm` had 31,629,025,280 bytes free at sealing (`df -B1`, 2026-12-14 15:59), and other
  projects are writing. Stop below 25 GB free there. Builds B and E go in `tensor_cuda/build-narrowi1/` (ENG5's whole
  build tree reached 2.2 GB with all its rounds). Mutant builds go under `/tmp/narrowi1_mut/` on the root disk
  (75,882,565,632 bytes free at sealing); stop below 20 GB free there. `/tmp` is exempt from the no-delete rule: you
  may remove a mutant build there after its CPU verdict is recorded, except the builds a staged GPU line needs.
- **GPU:** GRM holds the GPU this week (its P1-D run pins the installed engine). You run no GPU work of any kind:
  - never call a GPU step directly, never run `compute-sanitizer`, and never remove or override
    `CUDA_VISIBLE_DEVICES` in a child of yours (use `99` for hidden);
  - a smoke of a staged line is its `FORGE_GPU_DRY_RUN=1` dry run (returns 78), nothing else.
  Stage each GPU line as one command in `artifacts/narrowi1/GPU_LINES.json`, in this form:
  `forge-gpu-run --min <estimated seconds, at most 480> --max 540 --label narrowi1-<line> -- timeout <≤500>s ...`.
  Every step script a line runs starts with
  `if subprocess.run(["forge-gpu-lease-check"]).returncode != 0: raise SystemExit("not inside a forge-gpu-run lease")`
  before it imports the engine, refuses a module whose sha256 differs from its build receipt, and checks R-8's free
  memory first. Each line writes under `artifacts/narrowi1/gpu/<line>/` and refuses to start if that directory exists.

## Registration checklist (order-lint)

- **L01:** the instruments are python3 3.12.3, gcc/g++ 13.3.0, nvcc 12.6.85 (not `/usr/bin/nvcc` 12.0), cmake 3.28.3
  and `forge-gpu-run`. Run each with `--version` (or `--status --min 30 --max 540`) first; record them.
- **L02:** GPU lines carry an explicit `--min`. Each line's smoke is its dry run (exit 78).
- **L03:** n/a. No share is gated.
- **L04:** no fallback is added; an out-of-range value is refused, never rerouted.
- **L07:** n/a. No prediction is registered.
- **L08:** the S0 census scripts and the copied ENG6 scanner are used from `artifacts/narrow_s0/` unchanged (sha256 in
  the S0 report); any copy you change goes into `artifacts/narrowi1/` with every changed literal listed.
- **L09:** clock files none: no gate compares a file that carries clock fields. line 81: "Outcomes are identical"
  compares each test ID's outcome (passed, failed, skipped, xfailed, error) only, never logs or timings. line 85: "the
  model reproduces Build B's observed behaviour" compares the model's predicted effect class (unwritten, zero,
  `codebook[0]`) with the verdict field of the lead's GPU line, per case. Any bitwise comparison is per element on
  same-width unsigned views, after dtype and shape checks.
- **L10:** results for operands at or below `INT_MAX` are held to identity with Build B (G4, G6).
- **L12:** the inherited gate is production's test suite per ID; no intended changes.
- **L14:** n/a. No gain gate.
- **L15:** n/a. No threshold is fitted; R-8's 512 MiB margin is a fixed registration.
- **L16:** the cheapest passing round refuses only the GPU-fit sites. Excluded: G1 needs every S0 `defect_reachable`
  row to become `guarded_upstream` citing a refusal, and G7 has a mutant per refusal.
- **L18:** n/a. No owner requirement is implemented behind an option.
- **L19:** every bitwise comparison first checks each side is nonzero and non-constant at full width; G6's B-side
  "wrong result" claims compare with a host reference that is itself checked nonzero.
- **L20:** n/a. No parameter is calibrated.
- **L21:** write as if public: no personal names, home paths as `$HOME/...`.
- **L22:** G2's shapes come from the survey's DEFECTS.json; inputs use recorded seeds.
- **L25:** each build runs in its own process, with the same inputs from the same seeds, compared afterwards.
- **L32:** n/a. No bounded buffer and no sizing figure.
- **L34:** a Claude seat (Opus 5.5, high effort, Agent tool). The review that follows is Codex, so it is cross-model.
- **L35:** your registrations (`MUTANTS.json`, the model samples) may fix cases and seeds. They may not remove, narrow
  or reclassify anything a gate covers. If a clause cannot hold as written, stop and report RED.
- **L37:** n/a. No knob is added.
- **L38:** no existing test changes.
- **L40:** pytest runs with `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/narrowi1_*`.
  `test_terrain_render.py` writes tracked `artifacts/wo*.ppm`: restore them afterwards with `git show HEAD:<path>` into
  the file, or exclude that file from G4 and list it.
- **L41:** each mutant names its expected failing assertion in `MUTANTS.json`, written before it runs; the marker
  shows the killing row executes the mutated line.
- **L45:** each staged GPU line records `forge-gpu-run`'s exit, the inner `timeout` exit and the log's sha256. Exit 124
  is a timeout, never a pass.
- **L46:** n/a. No confinement gate.
- **L47:** the mutants' expected failures come from this order and the survey, never from this round's runs.
- **L48:** every GPU line is staged to run as written, from the worktree root, through the real `forge-gpu-run`.
  Before staging, drive each line's post-device code (readback, comparison, verdict, R-8's not-run exit) on
  constructed results, and list those steps in `GPU_LINES.json`. No trailing command masks a line's exit.
- **L55:** for one refused operand per entry, the value table: int64 value, int32 value, the refusal message.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your
  own scripts is repaired at most 3 times, each recorded.
- **L58:** probes and CPU rows run with `CUDA_VISIBLE_DEVICES=99`; CUDA_VISIBLE_DEVICES overrides: census
  `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests scripts` before the first run; guard: no
  CPU row imports a file with a hit outside a lease; compute-sanitizer never run.
- **L64:** reads are this worktree, branch `eng6` by `git show`, the ENG5 worktree for build commands, and the
  consumer roots (grep only).
- **L65:** leave-and-list for any file you would remove outside `/tmp`.
- **L67:** disk floors and readings as in Machine rules: NVMe stop 25 GB (dispatch reading 31,629,025,280 bytes),
  root-disk stop 20 GB (dispatch reading 75,882,565,632 bytes). The component that checks is your build and row
  driver, before each build and each heavy row; on a hit it stops cleanly and writes `artifacts/narrowi1/STOPPED.txt`.
  Mutant builds on the root disk may be removed after their CPU verdicts.
- **L69:** one reference per operand class: results at or below `INT_MAX` -> Build B (G4, G6); refusals -> the census
  and R-1 to R-7 (G1, G2); out-of-device cases -> the CPU models (G5); test outcomes -> Build B per ID (G4).
- **L74:** plain wording. These are engine operand checks and their tests.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L77:** every mutant can fail, and each is run (GPU-only kills as staged lines).
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check or the lease. Use it once per staged line; the
  dry-run receipt shows no governor row and no lease record.
- **L79 budget:** every staged line has `--min` at most 480 <= `--max` 540 - margin 30 = 510, and its dry-run JSON
  shows budget >= min (the seat records each line's JSON).
- **L79 (run time):** each line's `--min` >= its estimated run (basis: the host proof's timing of the operand
  preparation plus the survey's 1 to 3 minutes per device line); a line estimated over 480 s is split. Retry on rc 75,
  76 or 124: the lead moves the not-run attempt's receipts to `artifacts/narrowi1/gpu/<line>.attempt<k>/` (never
  deleting them) before relaunching; any other exit is recorded and not retried.
- **L79 (host proof):** before staging, the seat runs each step's operand preparation (every slice, reshape, dtype
  change and argument the harness builds) on Build E with the GPU hidden, at each line's registered geometry scaled to
  the smallest that keeps the same code path, up to the first GPU-only call, asserting each entry's preconditions from
  its contract in `kernels.cu`/`bindings.cpp` -> `artifacts/narrowi1/HOST_PROOF.json` (one row per step and call
  site). Multi-device or large lines: one device (lead receipt, `nvidia-smi`, 2026-12-14: 1 GPU, RTX 4070 SUPER, 12,282
  MiB); D1 (8 GiB), D6b and D7 (10 GiB) and D8a (8 GiB) are large and run only under R-8's free-memory pre-check.
- **L79 (lease side):** every distinct lease-side path (each step script, each suite shard, each GPU mutant kind) is
  run from the sealed argv after `forge-gpu-run --`, from the worktree root, under `bwrap --dev-bind / / --dev /dev`
  (NVIDIA device nodes absent) with a host-only `forge-gpu-lease-check` stand-in that refuses when a GPU is visible,
  and writes redirected by a tmpfs over the sealed output folders -> `artifacts/narrowi1/LEASE_SIDE.json`. Deferred
  rows: none. Direct CUDA runtime calls: none planned (the call counter is an LD_PRELOAD interposer, not a direct
  call); any the seat adds consumes each call's own status at the call, and the seat lists where. Stand-ins:
  `forge-gpu-lease-check` only; PATH recorded in the receipt.
- **L81:** expectations taken from the S0 receipts give a 'source records: ...' line: DEFECTS.json records, per
  defect, the entry, site, smallest operand, its bytes and the effect read from source (not run on a device). G6's
  B-side effects are therefore predictions until the lead's lines run.
- **L82:** `grep -n "check_int_value\|check_int_extent" tensor_cuda/src/kernels.cu` (33 hits at sealing, 0 in
  `bindings.cpp`) starts the helper census.
- **L89:** evasion: an entry reachable under another name (a `Tensor` method, an alias in `tensor_cuda/*.py`, the
  second module) that still narrows. Excluded by G1, which classifies by site, not by entry name. Control: the
  mutants.
- **L90:** roles: product (engine sources), test (existing tests, unchanged), consumer (read-only), harness (your
  scripts). Record the count per role in the census.
- **L99:** the rulings rest on these lead readings at `6b5c257a5`, run before sealing: `check_int_value` at
  `kernels.cu:103` and `check_int_extent` at `:108`; `kernels.cu:2141` is `int nb = (int)boundaries.numel();`;
  `bindings.cpp:2045-2046` sorts through `ops::topk(t, t.shape().back(), descending)`; `kernels.cu:5369-5370` pass
  `(int)M, (int)N, (int)K, (int)bytes` and `(int)G`; `NDArray out(` at `kernels.cu:4463`, `:4622`, `:4875`, `:5329`,
  `:5579`. Seat check that runs first: G0.
- **L102:** no generated file or registry depends on the writable files.
- **L103:** each staged GPU line refuses, before the lease, a module whose sha256 differs from its build receipt; the
  receipt carries the full-tree source sha256 map.
- **L104:** no ratio or fraction bar. Every gate is exact (per site, per row, per test ID, per mutant).
- **L109:** your helpers run as `python3 -B -P` (or `-I`). List every `.py` you wrote; none shares a standard-library
  module name.
- **L111:** n/a. No storage design is emulated.
- **L114:** big jobs (builds, heavy rows) run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude
  seat). L114 GPU: staged lines set no RLIMIT_AS; the lead runs them in a scope with `MemoryMax=12G` and
  `OOMPolicy=continue`; `GPU_LINES.json` lists each line's expected peak host bytes.
- **L117:** n/a. No gradient is implemented or changed.
- **L118:** the consumers of the changed checks are the eight entries' callers, every existing test that calls them
  (census them before the after-run), and the consumer sites (grep).
- **L119:** every write-once path a staged line creates is listed in `GPU_LINES.json`, so a retry can move it first.
- **L127:** Claude seat: your final message is the report; the lead files it at `artifacts/narrowi1/REPORT.md`.
- **L128:** n/a (no arm-swapping runner; builds are out of tree).
- **L164:** floors guard builds and heavy rows (jobs over 1 GB); on miss: wait 20 min in 60-second steps, then STOP.
  Static reading and light rows are not gated.

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes (read-only git is allowed). NO subagents. No background waits: run everything synchronously, each
  command under an explicit timeout.
- No deletes outside `/tmp`, in the leave-and-list form. Never kill a process you did not start.
- Use `command grep` in scripts (`grep` is a shell function here).
- **Lean code:** no comment says what a section does or why it is correct; a bare order tag where a line would look
  wrong is allowed (`// NARROW-I1`). Put your CHANGELOG entry (date, order id, what changed, the rulings, commit left
  blank) in the final report; the lead appends it at merge.
- **Prior Art Directive:** annotate each code site and the report. Known: CERT C INT31-C (range-check before a
  narrowing conversion); GCC `-Wconversion`; ENG6's `check_int_value`; mutation testing (DeMillo, Lipton and Sayward,
  1978). Write "no prior art known to me" where none applies.

## Done

Your final message contains, verbatim:
- G0 to G8, each PASS, FAIL or STAGED;
- the census before and after (count per class, and every former `defect_reachable` row's new citation);
- the diff summary;
- every module sha256;
- G2 and G3's rows, G5's models (provisional or not);
- G4's CPU per-ID result;
- the mutant table;
- each staged GPU line with its dry-run exit;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
