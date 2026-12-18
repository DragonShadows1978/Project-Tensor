# ENG8H-F4: one plain check for cross_entropy's host onehot; census and lint items (implementing round, lab)

Follows:
- `orders/ENG8H_F3_REV3_FIXES.md` and its Amendment 1 `orders/ENG8H_F3_A1_LINT_XENT.md`, whose seat round is
  `664b03936` (Build H2);
- the confirm review `artifacts/eng8h_rev4/REPORT.md` and `findings.json` (Codex seat, `fbee70ae2`).

H2's GPU lines are being run by the lead in T25. This round stages only what its own change needs.

ID reuse: none. The rulings here are R-HI1 to R-HI5.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`
(branch `eng8h`, at the commit carrying this order). Edits, builds and CPU runs are AUTHORIZED, limited to:
- **engine sources:** `tensor_cuda/src/ops.cpp` (`cross_entropy` only) and, if R-HI1's check needs it,
  `tensor_cuda/include/tc/core.h` and `tensor_cuda/src/kernels.cu` (only the deferred-check helper).
- **tests:** `tensor_cuda/tests/test_eng8h_host_guard.py`, new rows only.
- **lab:**
  - `scripts/eng8h_gh0_lint.py` (R-HI3, and R-HI1's allowlist rows only);
  - new `scripts/eng8hf4_*.py`;
  - everything under `artifacts/eng8h_f4/`;
  - the build directory `tensor_cuda/build-eng8h/H3/`.
- **on the root disk:**
  - mutant builds only under `/tmp/eng8hf4_mut/`;
  - scratch only under `/tmp/eng8hf4_*`. Point `TMPDIR` there for every command.
- **logs:** `logs/eng8hf4_*`.

**Read-only:**
- every other file here, including `artifacts/eng8h_f3/`, where the lead writes H2's GPU receipts during T25;
- Builds B to H2 in `tensor_cuda/build-eng8h/`, and every `/tmp/eng8hf1_*` to `/tmp/eng8hf3_*` path. H2's lines read
  `/tmp/eng8hf3_tree_H2`;
- every other worktree, and the production repository;
- the consumer roots, grep only.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.

**GPU:** you run no GPU work of any kind. You stage GPU lines and dry-run them; the lead runs them.

## Why

The fourth review found no BLOCKING item. Two of its MAJOR items come from A1-2's mechanism:
- the validation probe and its swallowed exception (R4-02);
- the one-element host surrogate for G's reduce output (R4-01).

`cross_entropy`'s path validates the logits inside `log_softmax`'s `reduce_max` before its first launch, and validates
the onehot only later, in `mul`, after CUDA work. So every onehot error Build B raised came after a CUDA call. That is
the class R-HF2 does not protect, and F1's accepted deviation 4 covers it. A plain check that refuses a host onehot at
the path's first guarded CUDA call is therefore consistent with the standing rulings, and it removes the probe and the
surrogate.

R4-03 is a census item. R4-04 is a lint parser item.

## Lead rulings (binding)

- **R-HI1 (R4-01, R4-02), one plain check:**
  - With CUDA logits and a host onehot of any extents (empty included), `cross_entropy` refuses at the path's first
    guarded CUDA call. So every validation Build B makes before its first CUDA call (the logits' own checks in
    `reduce_max`) comes first, and no CUDA call comes before the refusal.
  - The refusal names `ew_binary` and `a` (the onehot in `mul(onehot, ls)`), as F2's deferred check already does for
    a non-empty host onehot: `ew_binary: a must be a CUDA tensor (got host storage)`. One message for the whole class.
  - A1-2's probe, its swallowed exception and its one-element surrogate are removed.
  - Extending F2's deferred check so that it covers an empty host onehot is one acceptable form. An empty-operand
    exemption elsewhere in the engine does not change (R-H2).
  - Message changes:
    - the empty-onehot class gave "reduce: out must be a CUDA tensor (got host storage)" on E to H2;
    - the absurd-view class of R4-01 gave a host allocation error on G.

    Both now give the message above, by ruling. Record them in the CHANGELOG entry.
  - Every `cross_entropy` input not in this class keeps H2's outcome and message.
- **R-HI2 (R4-03):**
  - Complete the census with the sequences the review names: all-CUDA `cross_entropy` at [2,1]/[2,3] and
    [1,3]/[0,3], and the workspace-free split-K profile.
  - Add any other distinct sequence a sweep of `cross_entropy`'s broadcast shapes finds.
  - Write `artifacts/eng8h_f4/MULTI_CALL_CENSUS.json`.
- **R-HI3 (R4-04):** the lint's diff parser splits lines on `\n` only, never on other line-break characters (form
  feed, vertical tab, Unicode separators), and keeps hunk counts across them. A row with the review's form-feed input
  fails the lint.
- **R-HI4, the allowlist:** R-HI1's product lines take allowlist rows. A1-2's removed lines lose theirs.
- **R-HI5, scope:**
  - No result or message changes other than R-HI1's.
  - R-HH1 to R-HH8 and A1-1, A1-3 and A1-4 stand. A1-2 is replaced by R-HI1.

## Gates (registered before any after-run)

- **GHI0, reproduce first,** on Build H2 before any edit:
  - R4-01: the absurd-view row, by host reasoning plus a stand-in row where the allocation can be observed;
  - R4-02: a stand-in row with the probe's allocation failing (an injected `bad_alloc` in a test-only reproduction
    build under `/tmp/eng8hf4_repro/`);
  - R4-04: the form-feed lint row.

  A finding that does not reproduce is reported with its receipt, and is not a STOP.
- **GHI1 (CPU, stand-in), on Build H3:**
  - each class row (empty and non-empty host onehot, the absurd view, FP32 and FP16) refuses with the ruled message
    and 0 CUDA calls;
  - the logits' zero-CUDA validation errors (dtype, rank) still come first;
  - every non-class `cross_entropy` control equals H2;
  - the form-feed lint row fails, and the controls pass.
- **GHI2:** the census on H3. Every row has its full ordered sequence, and no storage refusal comes after a work call.
- **GHI3 (CPU), suite per test ID, Build H2 against Build H3, both lanes:** identical outcomes, except the IDs whose
  change this round causes, registered in `artifacts/eng8h_f4/INTENDED_CHANGES.json` before the gate's verdict.
- **GHI4 (GPU, staged):**
  - GH5 on H3;
  - `cross_entropy` class rows on H3;
  - the suite per test ID, F (T22) against H3, in shards of at most 480 s each.
- **GHI5, mutants.** `artifacts/eng8h_f4/MUTANTS.json` is written before any mutant runs.

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | mHI1 | the check skips an empty host onehot again | GHI1 [2,0] row (work before refusal) |
  | mHI2 | the lint parser uses `splitlines()` again | GHI1 form-feed lint row |

- **GHI6, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`. The
  reproduction build never reaches H3: the source maps are compared.

**Registered acceptance:**
- **The seat's part passes when:** GHI0 to GHI3, GHI5 and GHI6 pass, and GHI4 is staged and dry-run clean.
- **The round is ACCEPTED when:** the lead's GPU lines pass.
- **After that:** a diff-only confirm review.

## Builds

- **Build H2:** `tensor_cuda/build-eng8h/H2/` (`cbcc2b7f...`), read-only; it is the reference.
- **Build H3:** this round's tree, built out of tree into `tensor_cuda/build-eng8h/H3/` with the earlier rounds' build
  script copy, from a `git archive`-equivalent copy plus your changes.
- **The reproduction build** lives only under `/tmp/eng8hf4_repro/`. **Mutant builds** live under `/tmp/eng8hf4_mut/`.

## Mechanism & scope

- **Measures:**
  - `cross_entropy`'s refusal of a host onehot with CUDA logits: its place, and its message;
  - the census's completeness;
  - the lint parser on line-break characters.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F3_A1_LINT_XENT.md`
- **Exercises:**
  - Build H3 against Build H2;
  - the stand-in;
  - a reproduction build;
  - staged GPU lines.
- **Does not cover:**
  - ENG-FROZEN-ACCUM, ENG-SAVED-VERSION and ENG-GRADMODE-GLOBAL;
  - other ops;
  - speed;
  - promotion.
- **Required evidence:**
  - the diff;
  - build receipts with module sha256s, and the source-map comparison;
  - GHI0 to GHI3 results;
  - the census;
  - `INTENDED_CHANGES.json`;
  - `MUTANTS.json` and `MUTANT_RESULTS.json`;
  - the staged GPU lines with dry-run exits;
  - the CHANGELOG entry.
- **Operand census:** the callers of `cross_entropy` in the package and the consumer roots (grep), and every test that
  calls it.
- **Baseline isolation:** Build H2 is the reference. Production is read-only.
- **Forbidden configuration:**
  - a result or message change other than R-HI1's;
  - an edit to an existing test row;
  - edits outside the writable set;
  - git writes;
  - deleting anything outside `/tmp`.

## Machine rules

- **CPU:** at most one CPU-busy process of yours at a time, at `nice -n 19`. Builds, suite runs and every job over
  1 GB run in their own scope: `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 ...`,
  started only with `MemAvailable` at or above 12 GB. No other seat runs at the same time; the lead's GPU runner reads `/tmp/eng8hf3_tree_H2`. On a miss, wait 20 minutes in 60-second steps, then STOP (L164).
- **Time:** every command under 30 minutes, except builds (under 60) and each per-arm CPU suite run (under 90; split
  it if longer). The round's ceiling is 12 hours of wall time. At the ceiling, stop and report what passed and what did
  not.
- **Disk:**
  - `/mnt/ForgeRealm`: stop below 25 GB free. `df -B1` read 40,514,899,968 bytes free at 2026-12-15 13:45.
  - the root disk: stop below 20 GB free. It read 54,716,821,504 bytes free at the same time.
- **GPU:** never call a GPU step directly, never run `compute-sanitizer`, and never remove or override
  `CUDA_VISIBLE_DEVICES` in a child of yours (use `99` for hidden). A smoke of a staged line is its
  `FORGE_GPU_DRY_RUN=1` dry run (returns 78), nothing else.
  - Stage each line in `artifacts/eng8h_f4/GPU_LINES.json` as
    `forge-gpu-run --min <at most 480> --max 540 --label eng8hf4-<line> -- timeout <at most 500>s ...`.
  - Each step script runs `forge-gpu-lease-check --require-held` before it imports the engine, refuses on a non-zero
    exit, and refuses a module whose sha256 differs from its build receipt.
  - Each line writes under `artifacts/eng8h_f4/gpu/<line>/` and refuses to start if that directory exists.

## Registration checklist (order-lint)

- **L01:** the instruments as ENG8H-F3. Run each with `--version` (`forge-gpu-run --status --min 30 --max 540`), plus
  the stand-in's control row, first.
- **L09:** clock files none: no gate compares a file carrying clock fields.
  - line 86, line 112, line 124 and line 136: "reproduction build" names a build location, not a compare.
  - line 84 and line 90: GHI0's "reproduce" compares each finding's observed signal (the message, the work calls before
    the refusal, the lint verdict) with the review's receipt. No clock fields.
  - line 98: GHI3's "identical outcomes" compares each test ID's outcome only, never logs or timings.
  - line 272: "the reproduction receipts (GHI0)" are the records of line 84's compares.
- **L12:** the inherited gate is the test suite per ID, H2 against H3. Intended changes come from the observed after-run
  and are registered before the verdict (L186).
- **L16:** the cheapest pass would special-case the review's shapes. GHI1's class rows cover empty, non-empty and
  absurd views in two dtypes, and mHI1 is killed by the empty row.
- **L19:** GPU arrays are checked nonzero and non-constant at full width before any comparison.
- **L35:** your registrations may fix cases and seeds. They may not remove, narrow or reclassify anything a gate
  covers. If a clause cannot hold as written, stop and report RED; do not substitute another mechanism.
- **L38:** existing tests do not change. New rows only.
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
  `artifacts/eng8h_f4/STOPPED.txt`.
- **L74:** filter risk off Codex (Claude Opus 5.5 Agent seat). Plain wording: one check, a census and a lint parser.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check or the lease; use it once per staged line. The
  dry-run receipt shows no governor row and no lease record.
- **L79 budget:** every staged line has `--min` at most 480 <= `--max` 540 - margin 30 = 510, and its dry-run JSON
  shows budget >= min.
- **L79 (run time):** each line's `--min` >= its estimated run (basis: F's T22 line times in
  `artifacts/eng8h_f1/gpu/*/LINE_RUN.json`). A line estimated over 480 s is split. Retry on rc 75, 76 or 124: the lead
  moves `artifacts/eng8h_f4/gpu/<line>/` to `artifacts/eng8h_f4/gpu/<line>.attempt<k>/`, never deleting it. Any other
  exit is recorded and not retried.
- **L79 (host proof):** before staging, run each step's operand preparation on Build G with the GPU hidden, at the
  smallest geometry that keeps the same code path, up to the first GPU-only call, asserting each entry's preconditions
  -> `artifacts/eng8h_f4/HOST_PROOF.json`, one row per step and call site. One GPU only (RTX 4070 SUPER, 12,282 MiB).
- **L79 (lease side):** every distinct lease-side path (each step script, each suite shard) is run from the sealed
  argv after `forge-gpu-run --`, from the worktree root, under `bwrap --dev-bind / / --dev /dev` (NVIDIA device nodes
  absent), with a host-only `forge-gpu-lease-check` stand-in that refuses when a GPU is visible ->
  `artifacts/eng8h_f4/LEASE_SIDE.json`. Deferred rows: none.
- **L103:** each staged GPU line refuses, before the lease, a module whose sha256 differs from its build receipt.
- **L104:** no ratio or fraction bar. Every gate is exact. The costs are reported only.
- **L109:** your helpers run as `python3 -B -P`. None shares a standard-library module name.
- **L114:** big jobs run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude seat). L114 GPU: no
  RLIMIT_AS; the lead runs staged lines in a scope with `MemoryMax=12G` and `OOMPolicy=continue`.
- **L117:** n/a (no gradient change in this round).
- **L118:** the consumers of the changed checks are the operand census above, and every test that calls a changed
  entry.
- **L119:** every write-once path a staged line creates is listed in `GPU_LINES.json`.
- **L127:** Claude seat: your final message is the report; the lead files it at `artifacts/eng8h_f4/REPORT.md`.
- **L164:** floors guard builds and suite runs (jobs over 1 GB). On a miss: wait 20 minutes in 60-second steps, then
  STOP.
- **L186:** observed in lanes 99 and empty: after-run of Build H2 -> 12 differing IDs; list registered before the gate.
  - The baseline is ENG8H-F3's GHH4, in `artifacts/eng8h_f3/GHH4_CPU99_COMPARE_H2.json` and
    `GHH4_CPUEMPTY_COMPARE_H2.json`, with 0 unexpected.
  - This round's list comes from the after-run of H3 in each lane, and is registered in
    `artifacts/eng8h_f4/INTENDED_CHANGES.json` before the gate.
- **All other lessons:** as ENG8H-F1's checklist.

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes (read-only git is allowed). NO subagents. No background waits: run everything synchronously, each
  command under an explicit timeout.
- No deletes outside `/tmp`, in the leave-and-list form. Never kill a process you did not start.
- Use `command grep` in scripts (`grep` is a shell function here). Never put `timeout` in front of `command`; use
  `timeout N /usr/bin/grep`.
- **Lean code:** no comment says what a section does or why it is correct; a bare order tag where a line would look
  wrong is allowed (`// ENG8H-F4`). Put your CHANGELOG entry (date, order id, what changed, the rulings, commit left
  blank) in the final report.
- **Prior Art Directive:** annotate each code site and the report. Known:
  - PyTorch c10's device checks;
  - Python's `str.splitlines` line-boundary set, against `str.split('\n')`;
  - mutation testing (DeMillo, Lipton and Sayward, 1978).

  Write "no prior art known to me" where none applies.

## Done

Your final message contains, verbatim:
- GHI0 to GHI6, each PASS, FAIL or STAGED;
- the diff summary;
- every module sha256, and the source-map comparison;
- the reproduction receipts (GHI0);
- the census;
- GHI1 rows;
- GHI3's per-ID result and the intended changes;
- the mutant table;
- each staged GPU line with its dry-run exit;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
