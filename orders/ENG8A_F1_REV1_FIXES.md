# ENG8A-F1: fix ENG8A-REV1's nine findings (implementing round, lab)

Follows:
- the order `orders/ENG8A_DEVICE_SLOT_MASK_FIXES.md` (rulings R-A1 to R-A9; the seat round is `9ab44bb16`);
- the review `artifacts/eng8a_rev1/REPORT.md` and `findings.json`, from the Gemini seat, with its probes in
  `/tmp/eng8arev1_scratch/` (read-only; copy what you reuse);
- the GPU receipts from T21b: `c2c4783f7`.

ID reuse: none. Rulings here are R-F1 to R-F9, one per finding F01 to F09.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`
(branch `eng8a`, at the commit carrying this order). Edits, builds and CPU runs are AUTHORIZED, limited to:
- **product:**
  - `tensor_cuda/tensor_cuda/functional.py`;
  - `tensor_cuda/src/matmul.cu`, `tensor_cuda/src/bwd_selftest.cpp`, `tensor_cuda/src/kernels.cu` and
    `tensor_cuda/src/ops.cpp`, plus any other `tensor_cuda/src/` file R-F3's census names. Only the changes the rulings
    name.
- **tests:**
  - `tensor_cuda/tests/test_eng8a_stand_in.py` and `tensor_cuda/tests/test_eng8a_gpu.py`: new rows only. No existing
    row changes.
  - the stand-in `tensor_cuda/tests/support/eng8_fakert.c`: R-F8 only.
- **probe:** `scripts/eng6_probe.py`, R-F9 only.
- **lab:**
  - new `scripts/eng8af1_*.py`;
  - everything under `artifacts/eng8a_f1/`;
  - the build directory `tensor_cuda/build-eng8a/F/`.
- **on the root disk:**
  - mutant builds only under `/tmp/eng8af1_mut/`;
  - scratch only under `/tmp/eng8af1_*`. Point `TMPDIR` there for every command.
- **logs:** `logs/eng8af1_*`.

**Read-only:**
- every other file here, including ENG8-A's receipts under `artifacts/eng8a/` and `artifacts/eng8a_rev1/`;
- Build B and Build E in `tensor_cuda/build-eng8a/`;
- the review's scratch `/tmp/eng8arev1_scratch/`;
- every other worktree, and the production repository;
- the consumer roots, grep only: `/mnt/ForgeRealm/GraftRepository/core`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and
  `/mnt/ForgeRealm/Project-Voice/engine`.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.

**GPU:** you run no GPU work of any kind. You stage GPU lines and dry-run them; the lead runs them.

## Why

ENG8-A passed its CPU gates and every staged GPU line (`c2c4783f7`). Its blind review then found:
- two wrong results on inputs a caller can pass (F01, F02);
- four places where a ruling was not fully met: three error-slot sites (F03, F04, F07) and refusals ordered after a
  CUDA call (F05);
- an autograd path no test reaches (F06);
- stand-in gaps (F08) and two small items (F09).

The house rule is that review findings are fixed, not waived. This round fixes all nine, once, with a mutant for each
fixed defect. A diff-only confirm review follows.

## Lead rulings (binding)

- **R-F1 (F01, BLOCKING), exact bounds:** `hi = clamp(first_query + r + 1, 0, S)` is computed exactly for every
  `first_query` and `window` in the signed 64-bit range, in both places:
  - `tc.causal_pv` in `functional.py`;
  - the C++ `bounds()` in `matmul.cu` (`causal_pv_typed`).

  No int64 wrap and no signed overflow. One correct form clamps `first_query` into `[-(chunk_rows + 1), S]` before
  adding: it gives the same `hi` for every row. The form is yours, but it must be exact against a Python-int reference.
- **R-F2 (F02, BLOCKING), the causal row count:** `_masked_pv`'s causal visibility under `is_causal` uses the query's
  row count, exactly as composed SDPA's causal mask does (`_causal_mask(query.shape[-2], S)`), broadcast to the
  weights' rows.
  - Pass what you need from the SDPA call site; no new public argument.
  - When the query's row count equals the weights' row count, the result is unchanged.
- **R-F3 (F03, F04, F07, MAJOR/MINOR), the error slot on cleanup and self-test paths:**
  - `bwd_selftest.cpp`:
    - `current_cuda_device()` (`:114-116`) follows R-A2 (report, consume, raise);
    - `check()` (`:64-71`) consumes the slot before it returns a failed record;
    - the `cudaDriverGetVersion` path (`:154-160`) consumes before it raises.
  - `~ApaDfStageTimer()` (`kernels.cu:6681-6684`) and `~BackwardGemm()` (`ops.cpp:691-701`) consume the slot after a
    failed runtime call, as R-A3's cleanup sites do, and raise nothing.
  - **Census first:** S0's `SLOT_CENSUS.json` misclassified the timer destructor, because its text scan matched a
    nearby line. Before editing, read every destructor, catch block and unwind path in `tensor_cuda/src/` that calls a
    CUDA runtime function, and classify each one:
    - consumes on failure;
    - needs the fix;
    - cannot leave the slot set (say why).

    Write the table to `artifacts/eng8a_f1/CLEANUP_CENSUS.json`, by reading, with file:line. Fix every row that needs
    it under this ruling, and list it. The census is read from the code, not from S0's table.
  - Messages stay byte-identical to Build E's.
- **R-F4 (F05, MAJOR), refusals first:** every argument refusal of `tc.causal_pv` happens before any CUDA call:
  - types;
  - `first_query` and `window` outside the signed 64-bit range;
  - rank above the engine's `TC_MAX_DIMS`;
  - the row geometry.

  The refusals raise `TypeError`, `ValueError` or `OverflowError` as fits, each naming `causal_pv` and the argument.
  They are the only new raises in this round.
- **R-F5 (F06, MAJOR), the hiding path's autograd:** add GPU rows that reach `_pv_hiding`'s autograd branch, with at
  least two distinct visibility patterns, so that `tc.where` selection runs. The gradients of a sum, for both `weights`
  and `value`, must equal a composed reference per element:
  - one row through `tc.causal_pv`;
  - one row through masked SDPA with a `-inf` mask.

  The reference is the composed form: for each row, `tc.matmul` of that row's weights with `value` whose hidden keys
  for that row are set to zero (finite operands only), with autograd through `tc.slice` and `tc.cat`. Gradients are
  compared bitwise per element on same-width unsigned views. Where the operand path differs, so that a bitwise compare
  cannot hold, stop and report RED; do not substitute a tolerance.
- **R-F6 (F08, MINOR), the stand-in:**
  - `eng8_fakert.c`'s allocation returns 256-byte-aligned pointers.
  - Add three rows that Build E already passes (the review's probes `ra1_unwind_*`, `pool_getdefault_fail` and
    `empty_getdefault_fail`):
    - a `CheckedDeviceGuard` unwind between switch and restore;
    - a `cudaDeviceGetDefaultMemPool` failure for `init_default_pool`;
    - the same failure for `empty_cache`.
  - The counters stay plain globals. Every stand-in row runs single-threaded: that is an acknowledged limitation,
    written in the CHANGELOG entry, not in the file.
- **R-F7 (F09, NIT):**
  - `tc.causal_pv`'s docstring becomes one line. The rest goes in the CHANGELOG entry.
  - `eng6_probe.py --shim-dir` with no value refuses with a usage message and exit 2.
- **R-F8, messages and results:** apart from R-F4's refusals, no exception message changes, and no result on an input
  where Build E was correct changes. Finite-V calls stay bitwise equal to Build E.
- **R-F9, scope:** this round does not re-open R-A1 to R-A9. GRM's `-1e4` band mask is the lead's, not yours.

## Gates (registered before any after-run)

- **GF0, reproduce first.** On Build E, before any edit, reproduce each finding's failure from its producing path:
  - F01: the host arithmetic of `hi` at `first_query = 2**63 - 1` and `2**63 - 4`, against a Python-int reference;
  - F02: staged as a GPU row (it needs the GPU);
  - F03, F04 and F07: stand-in rows, `cudaPeekAtLastError() != 0` after the raise or return;
  - F05: stand-in rows with a nonzero CUDA call count before the refusal;
  - F06: the existing autograd row never enters `_pv_hiding`, shown by a coverage trace or a call counter;
  - F08 and F09: as stated in the findings.

  A finding that does not reproduce is reported with its receipt and is not a STOP.
- **GF1 (CPU, stand-in), the slot:** for each R-F3 site and each census row fixed, after the failure:
  `cudaPeekAtLastError() == 0`, and an unrelated upload plus `a + a` succeeds. Each message equals Build E's byte for
  byte.
- **GF2 (CPU, stand-in), refusals:** each R-F4 refusal, including `first_query` and `window` at `2**63` and
  `-2**63 - 1`, and rank 9, raises with 0 CUDA calls. Values at `2**63 - 1` and `-2**63` are accepted (not refused).
- **GF3 (CPU, host), exact bounds:** R-F1's Python computation of `hi` equals the Python-int reference at
  `first_query` in {`-2**63`, `-2**63 + 1`, `-chunk_rows - 2` .. `S + 2`, `2**63 - chunk_rows - 1` .. `2**63 - 1`}, for
  `chunk_rows` in {1, 4} and `S` in {1, 6}. The C++ `bounds()` is checked by the GF4 rows.
- **GF4 (GPU, staged):**
  - F01: rows at `first_query = 2**63 - 1` and `2**63 - 4` with a non-finite key. Every row is non-finite where the
    reference is.
  - F02: rows with `is_causal=True`, a query of 1 row and a broadcast all-zero mask of 4 rows. Plus the control with
    the query's row count equal to the mask's: equal to the composed reference.
  - R-F5's autograd rows.
  - ENG8-A's GA4 and GA5 rows re-run on Build F: equal to Build E's recorded results.
  - The C++ `causal_pv` path at the largest and smallest `first` it accepts.
- **GF5 (CPU), suite per test ID, Build E against Build F:** identical outcomes except the new IDs, listed in
  `artifacts/eng8a_f1/INTENDED_CHANGES.json` before the after-run. Any changed outcome of an existing ID is a STOP.
  Same lanes and exclusions as ENG8-A's GA8.
- **GF6 (GPU, staged):** the same per-ID comparison on GPU, E against F, in shards of at most 480 s each.
- **GF7, mutants.** `artifacts/eng8a_f1/MUTANTS.json` is written before any mutant runs. Each mutant writes
  `ENG8_MUTANT_LINE <id>` at the mutated line, and its verdict needs that marker in the killing row.

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | mF1 | Python `hi` back to int64 arithmetic before the clamp | GF3 at `2**63 - 1` |
  | mF2 | `_masked_pv` takes L from `weights` again | GF4 F02 row (GPU) |
  | mF3 | `check()` returns without consuming | GF1 `bwd_selftest` row |
  | mF4 | `~ApaDfStageTimer` consume dropped | GF1 timer unwind row |
  | mF5 | the int64 range refusal moved after the non-finite scan | GF2 `first_query = 2**63` row: CUDA calls > 0 |
  | mF6 | `_pv_hiding` uses `weights` for every pattern (no `tc.where` detach) | GF4 R-F5 row (GPU) |
  | mF7 | `~BackwardGemm` consume dropped | GF1 BackwardGemm unwind row |

  GPU-only kills are staged lines.
- **GF8 (CPU):** R-F6's alignment row (every stand-in pointer `% 256 == 0`) and its three new rows. R-F7's two items:
  the docstring is one line by AST, and `--shim-dir` with no value exits 2 with usage text.
- **GF9, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`.

**Registered acceptance:**
- **The seat's part passes when:** GF0 to GF3, GF5, GF7's CPU kills, GF8 and GF9 pass, and GF4, GF6 and the GPU
  mutants are staged and dry-run clean.
- **The round is ACCEPTED when:** the lead's GPU lines pass.
- **After that:** a diff-only confirm review by another model.

## Builds

- **Build E:** ENG8-A's, `tensor_cuda/build-eng8a/E/` (module sha256 `fa7a84ee...`), read-only; it is the reference.
- **Build F:** this round's tree, built out of tree into `tensor_cuda/build-eng8a/F/` with ENG8-A's build script
  (`scripts/eng8a_build.py`), from a `git archive`-equivalent copy of the tracked files plus your changes.
- **Mutant builds:** under `/tmp/eng8af1_mut/<id>/`. Python-only mutants are Build F's package with the patched `.py`.

Each receipt records the module sha256 and a sha256 map of every engine source.

## Mechanism & scope

- **Measures:**
  - exact causal bounds in `tc.causal_pv` and the C++ `causal_pv`;
  - masked SDPA's causal visibility with a broadcast mask;
  - the thread's CUDA error slot after every cleanup and self-test failure;
  - refusal order in `tc.causal_pv`;
  - autograd through the hiding path;
  - stand-in fidelity.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/orders/ENG8A_DEVICE_SLOT_MASK_FIXES.md`
- **Exercises:**
  - Build F against Build E;
  - the stand-in runtime on CPU;
  - host arithmetic;
  - staged GPU lines.
- **Does not cover:**
  - R-A1 to R-A9 as ruled (unchanged);
  - ENG8-H and NARROW (other branches);
  - GRM's band mask;
  - speed;
  - promotion.
- **Required evidence:**
  - the diff, per ruling;
  - build receipts with module sha256s;
  - GF0 to GF3, GF5 and GF8 results;
  - `CLEANUP_CENSUS.json`;
  - `INTENDED_CHANGES.json`;
  - `MUTANTS.json` and `MUTANT_RESULTS.json`;
  - the staged GPU lines with dry-run exits;
  - the CHANGELOG entry.
- **Operand census:**
  - the callers of `tc.causal_pv`, of composed SDPA with `attn_mask` and `is_causal`, and of the C++ `causal_pv`, in
    the package and the consumer roots (grep);
  - the cleanup census of R-F3;
  - every test that calls a changed function.
- **Baseline isolation:** Build E is the reference for every gate. Build B is not used except as ENG8-A recorded it.
  Production is read-only.
- **Forbidden configuration:**
  - any change to an exception message other than R-F4's refusals;
  - any change to a result on an input where Build E was correct;
  - an edit to an existing test row;
  - edits outside the writable set;
  - git writes;
  - deleting anything outside `/tmp`.

## Machine rules

- **CPU:** at most one CPU-busy process of yours at a time, at `nice -n 19`. Builds, suite runs and every job over
  1 GB run in their own scope: `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 ...`,
  started only with `MemAvailable` at or above 12 GB. Another seat (a read-only Codex review in the ENG8-H worktree)
  runs at the same time.
- **Time:** every command under 30 minutes, except builds (under 60) and the per-arm CPU suite (under 90, split if
  longer). The round's ceiling is 8 hours of wall time.
- **Disk:**
  - `/mnt/ForgeRealm`: stop below 25 GB free. `df -B1` read 43,554,177,024 bytes free at dispatch (12-15 05:47).
  - the root disk (`/tmp`): stop below 20 GB free. It read 66,733,113,344 bytes free at dispatch.

  Other projects write to both.
- **GPU:** never call a GPU step directly, never run `compute-sanitizer`, and never remove or override
  `CUDA_VISIBLE_DEVICES` in a child of yours (use `99` for hidden). A smoke of a staged line is its
  `FORGE_GPU_DRY_RUN=1` dry run (returns 78), nothing else.
  - Stage each line in `artifacts/eng8a_f1/GPU_LINES.json` as
    `forge-gpu-run --min <estimate, at most 480> --max 540 --label eng8af1-<line> -- timeout <≤500>s ...`.
  - Each step script runs `forge-gpu-lease-check --require-held` before it imports the engine, refuses on a non-zero
    exit, and refuses a module whose sha256 differs from its build receipt.
  - Each line writes under `artifacts/eng8a_f1/gpu/<line>/` and refuses to start if that directory exists.

## Registration checklist (order-lint)

- **L01:** the instruments are those of the base order (python3 3.12.3, gcc 13.3.0, nvcc 12.6.85, cmake 3.28.3,
  strace, `forge-gpu-run`). Run each with `--version` (`forge-gpu-run --status --min 30 --max 540`), plus the stand-in's
  control row, first.
- **L09:** clock files none: no gate compares a file carrying clock fields.
  - line 103: R-F5's "compared bitwise per element" compares each gradient element on same-width unsigned views, after
    dtype and shape checks.
  - line 118: R-F8's "bitwise equal" is the same per-element compare of finite-V results with Build E's.
  - line 133: GF1's "byte for byte" is an exact compare of the message string with Build E's.
  - line 148: GF5's "identical outcomes" compares each test ID's outcome only.
  - line 86: R-F3's "byte-identical" is the same exact message compare as line 133.
  - line 123: GF0's "reproduce" compares each finding's observed failure with its review receipt by its named signal
    (the slot value, the CUDA call count, the `hi` values against the Python-int reference); no clock fields.
  - line 131: "does not reproduce" is the same per-finding signal compare; a miss is reported, not gated.
  - line 347: "the reproduction receipts (GF0)" are the records of line 123's compares.
- **L12:** the inherited gate is the test suite per ID, E against F. The intended changes (new IDs only) are listed
  first.
- **L16:** the cheapest pass would fix the Python `hi` only. GF4's C++ rows exclude it. For R-F3, fixing only the three
  named sites is excluded by the census, which must classify every cleanup path.
- **L19:** GF4 arrays are checked nonzero and non-constant at full width before any comparison.
- **L35:** your registrations may fix cases and seeds. They may not remove, narrow or reclassify anything a gate
  covers. If a clause cannot hold as written, stop and report RED.
- **L38:** existing tests do not change. New rows only.
- **L41:** each mutant names its expected failing assertion in `MUTANTS.json`, written before it runs.
- **L48:** before staging, drive each line's post-device code on constructed results, and list those steps in
  `GPU_LINES.json`. No trailing command masks a line's exit.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your
  own scripts is repaired at most 3 times, each recorded.
- **L58:** CPU rows run with `CUDA_VISIBLE_DEVICES=99`. CUDA_VISIBLE_DEVICES overrides: census
  `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests scripts` before the first run. Guard: no
  CPU row imports a file with a hit outside a lease. compute-sanitizer is never run.
- **L64:** reads are this worktree, the review's scratch, and the consumer roots (grep only).
- **L67:** NVMe stop 25 GB, root-disk stop 20 GB (dispatch readings above). The component that checks is your build
  and suite driver, before each build and each suite run. On a hit it stops cleanly and writes
  `artifacts/eng8a_f1/STOPPED.txt`.
- **L74:** filter risk off Codex (Claude Opus 5.5 Agent seat). Plain wording: error-status, bounds and masking fixes and
  their tests.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check or the lease; use it once per staged line. The
  dry-run receipt shows no governor row and no lease record.
- **L79 budget:** every staged line has `--min` at most 480 <= `--max` 540 - margin 30 = 510, and its dry-run JSON
  shows budget >= min.
- **L79 (run time):** each line's `--min` >= its estimated run (basis: ENG8-A's T21b line times in
  `artifacts/eng8a/gpu/*/LINE_RUN.json`, 1 to 374 s per line). A line estimated over 480 s is split. Retry on rc 75, 76
  or 124: the lead moves `artifacts/eng8a_f1/gpu/<line>/` to `artifacts/eng8a_f1/gpu/<line>.attempt<k>/`, never
  deleting it. Any other exit is recorded and not retried.
- **L79 (host proof):** before staging, run each step's operand preparation on Build F with the GPU hidden, at the
  smallest geometry that keeps the same code path, up to the first GPU-only call, asserting each entry's preconditions
  -> `artifacts/eng8a_f1/HOST_PROOF.json`, one row per step and call site. One GPU only (RTX 4070 SUPER, 12,282 MiB).
- **L79 (lease side):** every distinct lease-side path (each step script, each suite shard, each GPU mutant kind) is
  run from the sealed argv after `forge-gpu-run --`, from the worktree root, under `bwrap --dev-bind / / --dev /dev`
  (NVIDIA device nodes absent), with a host-only `forge-gpu-lease-check` stand-in that refuses when a GPU is visible
  -> `artifacts/eng8a_f1/LEASE_SIDE.json`. Deferred rows: none.
- **L103:** each staged GPU line refuses, before the lease, a module whose sha256 differs from its build receipt.
- **L104:** no ratio or fraction bar. Every gate is exact.
- **L109:** your helpers run as `python3 -B -P`. None shares a standard-library module name.
- **L114:** big jobs run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude seat). L114 GPU: no
  RLIMIT_AS; the lead runs staged lines in a scope with `MemoryMax=12G` and `OOMPolicy=continue`.
- **L117:** R-F5's trained operands are `weights` and `value`; both gradients are checked.
- **L118:** the consumers of the changed checks are the operand census above, and every test that calls a changed
  function.
- **L119:** every write-once path a staged line creates is listed in `GPU_LINES.json`.
- **L127:** Claude seat: your final message is the report; the lead files it at `artifacts/eng8a_f1/REPORT.md`.
- **L186:** observed in lane 99: ENG8-A's GA8 after-run of Build E (`artifacts/eng8a/GA8_CPU_COMPARE.json`) is the
  baseline. This round adds IDs only. The new IDs are registered in `INTENDED_CHANGES.json` before the gate, and any
  changed outcome of an existing ID is a STOP.
- **All other lessons:** as the base order's checklist.

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes (read-only git is allowed). NO subagents. No background waits: run everything synchronously, each
  command under an explicit timeout.
- No deletes outside `/tmp`, in the leave-and-list form. Never kill a process you did not start.
- Use `command grep` in scripts (`grep` is a shell function here). Never put `timeout` in front of `command`; use
  `timeout N /usr/bin/grep`.
- **Lean code:** no comment says what a section does or why it is correct; a bare order tag where a line would look
  wrong is allowed (`# ENG8A-F1`). Put your CHANGELOG entry (date, order id, what changed, the rulings, commit left
  blank) in the final report.
- **Prior Art Directive:** annotate each code site and the report. Known:
  - the CUDA Runtime error model;
  - P1T-FIX8 and ENG8-A in this repo;
  - PyTorch SDPA's causal and float-mask semantics;
  - saturating arithmetic before a clamp;
  - mutation testing (DeMillo, Lipton and Sayward, 1978).

  Write "no prior art known to me" where none applies.

## Done

Your final message contains, verbatim:
- GF0 to GF9, each PASS, FAIL or STAGED;
- the diff summary, per ruling;
- every module sha256;
- the reproduction receipts (GF0);
- the cleanup census table;
- GF1, GF2, GF3 and GF8 rows;
- GF5's per-ID result and the intended changes;
- the mutant table;
- each staged GPU line with its dry-run exit;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
