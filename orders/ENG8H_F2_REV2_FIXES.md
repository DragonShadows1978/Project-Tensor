# ENG8H-F2: fix ENG8H-REV2's findings by simplifying two mechanisms (implementing round, lab)

Follows:
- `orders/ENG8H_F1_REV1_FIXES.md` (R-HF1 to R-HF11), its seat round `9ad4fec22`, and the lead's rulings after that
  round (recorded in `9ad4fec22`'s message);
- F1's GPU receipts from T22, `e12fa6da4` (all 8 lines PASS; F is accepted on its GPU lines);
- the confirm review `artifacts/eng8h_rev2/REPORT.md` and `findings.json` (Codex seat, `e163686d4`).

ID reuse: none. The rulings here are R-HG1 to R-HG8.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`
(branch `eng8h`, at the commit carrying this order). Edits, builds and CPU runs are AUTHORIZED, limited to:
- **engine sources:** `tensor_cuda/src/{kernels.cu, ops.cpp, autograd.cpp, bindings.cpp}` and
  `tensor_cuda/include/tc/core.h`. Only the changes the rulings name.
- **tests:** `tensor_cuda/tests/test_eng8h_host_guard.py`, new rows only.
- **lab:**
  - `scripts/eng8h_gh0_lint.py` (R-HG7 only);
  - new `scripts/eng8hf2_*.py`;
  - everything under `artifacts/eng8h_f2/`;
  - the build directory `tensor_cuda/build-eng8h/G/`.
- **on the root disk:**
  - mutant builds only under `/tmp/eng8hf2_mut/`;
  - scratch only under `/tmp/eng8hf2_*`. Point `TMPDIR` there for every command.
- **logs:** `logs/eng8hf2_*`.

**Read-only:**
- every other file here, including `artifacts/eng8h/`, `artifacts/eng8h_f1/` and `artifacts/eng8h_rev*/`;
- Builds B, E and F in `tensor_cuda/build-eng8h/`, and `/tmp/eng8hf1_*`;
- every other worktree, and the production repository. Another seat is working in `tensor_fork_apa_wt_s0x`; it is off
  limits;
- the consumer roots, grep only: `/mnt/ForgeRealm/GraftRepository/core`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and
  `/mnt/ForgeRealm/Project-Voice/engine`.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.

**GPU:** you run no GPU work of any kind. You stage GPU lines and dry-run them; the lead runs them.

## Why

The confirm review found H01, H03, H06 and H07 only partly fixed, and eleven new items, all from reading the source.
Two mechanisms account for most of them, so this round changes the mechanisms rather than adding cases:
- **The profiler pre-check** (R-HF1). It misses an empty host q (R2-01, BLOCKING), and it refuses an all-host zero-row
  call that Build B served (R2-02). The lead's own ENG8H-RES1 is the same class: a rewind before impl's shape
  validation.
- **The typed leaf rollback** (R-HF4 as implemented). It misses leaves frozen after graph construction (R2-08), and a
  refusal raised inside a Python VJP (R2-09).

The rest concern check conditions and message precedence (R2-03 to R2-07), the multi-call census (R2-10) and the
lint's allowlist (R2-11).

## Lead rulings (binding)

- **R-HG1 (R2-01, R2-02, ENG8H-RES1), the profiler restores its workspace:**
  - `apa_selective_attention_int4_profile` saves every workspace field its rewind changes before the first rewind.
  - On any exception during the profile, it restores them, then rethrows the exception unchanged. Use a scope guard,
    so no exit path skips the restore.
  - R-HF1's pre-check is removed. Each profiled call's own checks stand.
  - Required results:
    - after any failed or refused profile call, the workspace's `valid_rows` (and every field the rewind changes)
      equals its value before the call;
    - the all-host zero-row call that B served is served again;
    - the review's R2-01 input (an empty host q, then a device mismatch) leaves the workspace unchanged.
- **R-HG2 (R2-03, H06), checks follow the calls actually made:**
  - A hoisted check covers exactly the operands that the calls on the selected path will receive, given the inputs,
    including zero-extent short-circuits.
  - When a path makes only fills into fresh outputs (for example `apa_selective_bwd` with zero rows), no operand
    check applies, and the call is served as B served it.
- **R-HG3 (R2-04, R2-05), Build B's constructor validation first:**
  - Where B's first zero-CUDA error comes from a fresh output allocation's own validation (byte size or element-count
    overflow), F raises the same error, byte for byte. R-H1 allows a fresh output allocation before a refusal, so
    the check may follow the allocation, or the same validation may run first.
  - Extend `PRECEDENCE_CENSUS` (in `artifacts/eng8h_f2/`) to every hoisted check's allocation-constructor
    validations.
- **R-HG4 (R2-06, R2-07, H03), accumulation:**
  - `accumulate_grad`'s storage refusal comes after every validation B makes with no CUDA call on that path (H03's
    rank error first), and before the path's first CUDA call. That includes `reduce_to`'s launch for an empty or
    broadcast contribution.
  - Its message is Build E's, `accumulate_grad: grad must be a CUDA tensor (got host storage)`, or the same form
    naming the target when the host operand is the existing gradient.
  - This replaces the "ew_binary: a" rename accepted after F1. The aim is fewer message changes, not more.
- **R-HG5 (R2-08, R2-09, H07), backward is transactional:**
  - Before its first accumulation, `backward` snapshots the gradient of every leaf reachable from the root. That
    covers leaves whose `requires_grad` changed after graph construction, leaves reached through `attach_vjp` nodes,
    and leaves written by Python VJP callbacks.
  - On any exception during backward, whatever its type, and including one raised inside a Python VJP and crossing
    the binding, it restores every snapshotted gradient, then rethrows unchanged.
  - Where accumulation into an existing gradient is in place, the snapshot must restore its bytes, not only the
    reference. Read the code, say which case holds, and test it.
  - This deliberately changes failure behaviour: Build E left partial gradients on a failed backward. The change
    goes in the CHANGELOG entry.
  - The normal path's added cost is the snapshot only. Measure its host time on GH9's cells, report only.
- **R-HG6 (R2-10), the multi-call census in call order:**
  - Re-take `MULTI_CALL_CENSUS` with each path's calls in order, observed under the stand-in as call sequences, not
    counts.
  - Correct the INTn GEMV selection: the attribute call happens for K=16385 with group 5.
  - Add attention backward's variant paths and the paths R2-03 and R2-06 name.
- **R-HG7 (R2-11), the lint's allowlist:** non-guard product lines are allowed by file, function and count, not by text
  alone. A constructed stray `throw;` elsewhere fails the lint.
- **R-HG8, scope:**
  - No message changes, except R-HG4's restoration of E's message.
  - No result changes on an input Build E served, except R-HG5's failure-path restore.
  - R-H1 to R-H9 and R-HF2, R-HF3, R-HF5 to R-HF10 stand. R-HF1 and R-HF4 are replaced by R-HG1 and R-HG5.

## Gates (registered before any after-run)

- **GHG0, reproduce first,** on Build F before any edit, from each producing path in `artifacts/eng8h_rev2/findings.json`:
  - R2-01 to R2-09 by stand-in or host rows;
  - R2-10 by an observed call sequence;
  - R2-11 by a constructed lint input.

  A finding that does not reproduce is reported with its receipt, and is not a STOP.
- **GHG1 (CPU, stand-in), the new rows on Build G:** one row per finding R2-01 to R2-09, each with the required result
  of its ruling. The profiler and backward rows also record the state before and after (`valid_rows`, every leaf's
  `.grad` reference and bytes).
- **GHG2 (CPU), no regression of F1's gates:** GHF1 to GHF6's rows re-run on G give F's results. The only exceptions
  are the rows this order changes: R-HF1's pre-check rows become restore rows, and R-HF2's accumulation messages
  become E's. Each such row is listed with its ruling before the run.
- **GHG3:** `PRECEDENCE_CENSUS` and `MULTI_CALL_CENSUS` re-taken on G (R-HG3, R-HG6). Every row passes.
- **GHG4 (CPU), suite per test ID, Build F against Build G, in both lanes (99 and empty):** identical outcomes, except
  the IDs whose change this round causes. Those come from the observed after-run of G (L186), and each is registered
  in `artifacts/eng8h_f2/INTENDED_CHANGES.json`, with its ruling, before the gate's verdict. An unexplained change is a
  STOP.
- **GHG5 (GPU, staged):**
  - GH5 on G;
  - the suite per test ID, F against G, in shards of at most 480 s each, with F's GPU series from T22 as the baseline;
  - GH9's cost line plus R-HG5's snapshot cost, report only.
- **GHG6, mutants.** `artifacts/eng8h_f2/MUTANTS.json` is written before any mutant runs, with markers as in ENG8H-F1.

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | mHG1 | the profiler's restore dropped | GHG1 R2-01 row |
  | mHG2 | `apa_selective_bwd`'s check made unconditional again | GHG1 R2-03 row |
  | mHG3 | the storage check before the output allocation's validation | GHG1 R2-04 row |
  | mHG4 | accumulation's check after `reduce_to`'s launch | GHG1 R2-06 row |
  | mHG5 | rollback only on `HostStorageRefusal` | GHG1 R2-09 row |
  | mHG6 | snapshot only of active leaves | GHG1 R2-08 row |
  | mHG7 | the lint allowlist by text only | GHG1 R2-11 constructed row |

- **GHG7, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`.

**Registered acceptance:**
- **The seat's part passes when:** GHG0 to GHG4, GHG6's CPU kills and GHG7 pass, and GHG5 is staged and dry-run clean.
- **The round is ACCEPTED when:** the lead's GPU lines pass.
- **After that:** a diff-only confirm review.

## Builds

- **Build B:** `tensor_cuda/build-eng8h/B/` (`3521b5d0...`), read-only, for B's messages.
- **Build E:** `tensor_cuda/build-eng8h/E/` (`bfb67d16...`), read-only, for E's messages.
- **Build F:** `tensor_cuda/build-eng8h/F/` (`6a849045...`), read-only; it is the reference.
- **Build G:** this round's tree, built out of tree into `tensor_cuda/build-eng8h/G/` with ENG8H-F1's build script copy,
  from a `git archive`-equivalent copy plus your changes.
- **Mutant builds:** under `/tmp/eng8hf2_mut/<id>/`.

Each receipt records the module sha256 and a sha256 map of every engine source.

## Mechanism & scope

- **Measures:**
  - the profiler's workspace after any failed call;
  - leaf gradients after any failed backward;
  - check placement against the calls each path makes and against B's constructor validation;
  - accumulation's message and order;
  - the multi-call census's call order;
  - the lint's allowlist.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_F1_REV1_FIXES.md`
- **Exercises:**
  - Build G against Builds F, E and B;
  - the stand-in runtime on CPU;
  - staged GPU lines.
- **Does not cover:**
  - cross-CUDA-device checks (R-H3);
  - empty-operand reads (R-H2's successors);
  - ENG8-A's fixes and the narrowing fixes;
  - speed, beyond the reported costs;
  - promotion.
- **Required evidence:**
  - the diff, per ruling;
  - build receipts with module sha256s;
  - GHG0 to GHG4 results;
  - the two censuses;
  - `INTENDED_CHANGES.json`;
  - `MUTANTS.json` and `MUTANT_RESULTS.json`;
  - the staged GPU lines with dry-run exits;
  - the CHANGELOG entry.
- **Operand census:**
  - the two censuses;
  - the callers of `_apa_int4_profile_stages`, `backward` and `accumulate_grad` in the package and the consumer roots
    (grep);
  - every test that calls a changed entry.
- **Baseline isolation:** Build F is the reference. Builds E and B are the references only for their messages (R-HG3,
  R-HG4). Production is read-only.
- **Forbidden configuration:**
  - a message change other than R-HG4's restoration;
  - a result change on an input Build E served, other than R-HG5's failure-path restore;
  - an edit to an existing test row;
  - edits outside the writable set;
  - git writes;
  - deleting anything outside `/tmp`.

## Machine rules

- **CPU:** at most one CPU-busy process of yours at a time, at `nice -n 19`. Builds, suite runs and every job over
  1 GB run in their own scope: `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 ...`,
  started only with `MemAvailable` at or above 12 GB. Another seat (ENG8A-F2, in `tensor_fork_apa_wt_s0x`) builds and
  runs suites at the same time. On a miss, wait 20 minutes in 60-second steps, then STOP (L164).
- **Time:** every command under 30 minutes, except builds (under 60) and each per-arm CPU suite run (under 90; split
  it if longer). The round's ceiling is 12 hours of wall time. At the ceiling, stop and report what passed and what did
  not.
- **Disk:**
  - `/mnt/ForgeRealm`: stop below 25 GB free. `df -B1` read 36,690,403,328 bytes free at 2026-12-15 08:02.
  - the root disk: stop below 20 GB free. It read 54,349,393,920 bytes free at the same time.
- **GPU:** never call a GPU step directly, never run `compute-sanitizer`, and never remove or override
  `CUDA_VISIBLE_DEVICES` in a child of yours (use `99` for hidden). A smoke of a staged line is its
  `FORGE_GPU_DRY_RUN=1` dry run (returns 78), nothing else.
  - Stage each line in `artifacts/eng8h_f2/GPU_LINES.json` as
    `forge-gpu-run --min <at most 480> --max 540 --label eng8hf2-<line> -- timeout <at most 500>s ...`.
  - Each step script runs `forge-gpu-lease-check --require-held` before it imports the engine, refuses on a non-zero
    exit, and refuses a module whose sha256 differs from its build receipt.
  - Each line writes under `artifacts/eng8h_f2/gpu/<line>/` and refuses to start if that directory exists.

## Registration checklist (order-lint)

- **L01:** the instruments as ENG8H-F1. Run each with `--version` (`forge-gpu-run --status --min 30 --max 540`), plus
  the stand-in's control row, first.
- **L09:** clock files none: no gate compares a file carrying clock fields.
  - line 70: R-HG3's "byte for byte" is an exact compare of the exception message string with Build B's.
  - line 106: GHG0's "reproduce" compares each finding's observed signal with the review's receipt: the message,
    `valid_rows`, `.grad`, the call sequence, or the lint verdict. No clock fields.
  - line 111: "does not reproduce" is the same per-finding signal compare; a miss is reported, not gated.
  - line 119: GHG4's "identical outcomes" compares each test ID's outcome only, never logs or timings.
  - line 318: "the reproduction receipts (GHG0)" are the records of line 106's compares.
- **L12:** the inherited gate is the test suite per ID, F against G. Intended changes come from the observed after-run
  and are registered before the verdict (L186).
- **L16:** the cheapest pass would special-case each review input. GHG2's re-run of every F1 row and GHG3's re-taken
  censuses exclude it. So do the mechanisms R-HG1 and R-HG5 require: a restore on any exception, not a check per
  input.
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
  `artifacts/eng8h_f2/STOPPED.txt`.
- **L74:** filter risk off Codex (Claude Opus 5.5 Agent seat). Plain wording: check ordering, state restore and their
  tests.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check or the lease; use it once per staged line. The
  dry-run receipt shows no governor row and no lease record.
- **L79 budget:** every staged line has `--min` at most 480 <= `--max` 540 - margin 30 = 510, and its dry-run JSON
  shows budget >= min.
- **L79 (run time):** each line's `--min` >= its estimated run (basis: F's T22 line times in
  `artifacts/eng8h_f1/gpu/*/LINE_RUN.json`). A line estimated over 480 s is split. Retry on rc 75, 76 or 124: the lead
  moves `artifacts/eng8h_f2/gpu/<line>/` to `artifacts/eng8h_f2/gpu/<line>.attempt<k>/`, never deleting it. Any other
  exit is recorded and not retried.
- **L79 (host proof):** before staging, run each step's operand preparation on Build G with the GPU hidden, at the
  smallest geometry that keeps the same code path, up to the first GPU-only call, asserting each entry's preconditions
  -> `artifacts/eng8h_f2/HOST_PROOF.json`, one row per step and call site. One GPU only (RTX 4070 SUPER, 12,282 MiB).
- **L79 (lease side):** every distinct lease-side path (each step script, each suite shard) is run from the sealed
  argv after `forge-gpu-run --`, from the worktree root, under `bwrap --dev-bind / / --dev /dev` (NVIDIA device nodes
  absent), with a host-only `forge-gpu-lease-check` stand-in that refuses when a GPU is visible ->
  `artifacts/eng8h_f2/LEASE_SIDE.json`. Deferred rows: none.
- **L103:** each staged GPU line refuses, before the lease, a module whose sha256 differs from its build receipt.
- **L104:** no ratio or fraction bar. Every gate is exact. The costs are reported only.
- **L109:** your helpers run as `python3 -B -P`. None shares a standard-library module name.
- **L114:** big jobs run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude seat). L114 GPU: no
  RLIMIT_AS; the lead runs staged lines in a scope with `MemoryMax=12G` and `OOMPolicy=continue`.
- **L117:** R-HG5's trained operands are every leaf's gradient. GHG1's backward rows check every leaf, by reference and
  by bytes.
- **L118:** the consumers of the changed checks are the operand census above, and every test that calls a changed
  entry.
- **L119:** every write-once path a staged line creates is listed in `GPU_LINES.json`.
- **L127:** Claude seat: your final message is the report; the lead files it at `artifacts/eng8h_f2/REPORT.md`.
- **L164:** floors guard builds and suite runs (jobs over 1 GB). On a miss: wait 20 minutes in 60-second steps, then
  STOP.
- **L186:** observed in lanes 99 and empty: after-run of Build F -> 0 differing IDs; list registered before the gate.
  - The baseline is ENG8H-F1's GHF7, in `artifacts/eng8h_f1/GHF7_CPU99_COMPARE.json` and `GHF7_CPUEMPTY_COMPARE.json`,
    with 0 unexpected.
  - This round's list comes from the after-run of Build G in each lane, and is registered in
    `artifacts/eng8h_f2/INTENDED_CHANGES.json` before the gate.
- **All other lessons:** as ENG8H-F1's checklist.

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes (read-only git is allowed). NO subagents. No background waits: run everything synchronously, each
  command under an explicit timeout.
- No deletes outside `/tmp`, in the leave-and-list form. Never kill a process you did not start.
- Use `command grep` in scripts (`grep` is a shell function here). Never put `timeout` in front of `command`; use
  `timeout N /usr/bin/grep`.
- **Lean code:** no comment says what a section does or why it is correct; a bare order tag where a line would look
  wrong is allowed (`// ENG8H-F2`). Put your CHANGELOG entry (date, order id, what changed, the rulings, commit left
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
- GHG0 to GHG7, each PASS, FAIL or STAGED;
- the diff summary, per ruling;
- every module sha256;
- the reproduction receipts (GHG0);
- the two censuses;
- GHG1 to GHG3 rows;
- GHG4's per-ID result and the intended changes;
- the mutant table;
- each staged GPU line with its dry-run exit;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
