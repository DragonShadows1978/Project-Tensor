# ENG8H-F1: fix ENG8H-REV1's thirteen findings (implementing round, lab)

Follows:
- the order `orders/ENG8H_HOST_OPERAND_GUARD.md` (rulings R-H1 to R-H9) and its amendment `orders/ENG8H_A1_RH6_RETAKE.md`;
  the seat round is `447e27d37`;
- the GPU receipts from T21b, `93de81f54`;
- the review `artifacts/eng8h_rev1/REPORT.md` and `findings.json` (Codex seat), committed at `2c0eaddc7`.

ID reuse: none. The rulings here are R-HF1 to R-HF11.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h`
(branch `eng8h`, at the commit carrying this order). Edits, builds and CPU runs are AUTHORIZED, limited to:
- **engine sources:** the files under `tensor_cuda/src/` that ENG8-H changed, plus any other `tensor_cuda/src/` file a
  census below names. Only the changes the rulings name.
- **declarations:** `tensor_cuda/include/tc/core.h`, for R-HF10 and helper declarations only.
- **tests:**
  - `tensor_cuda/tests/test_eng8h_host_guard.py`: new rows only.
  - `tensor_cuda/tests/test_bwdf2_fixes.py` and `tensor_cuda/tests/test_eng6_operand_contracts.py`: R-HF7 and R-HF8
    only. These are ENG8-H's own rebase hunks.
  - the stand-in `tensor_cuda/tests/support/eng8h_fakert.c`: only to count more runtime call kinds (R-HF3), with every
    change listed.
- **lab:**
  - `scripts/eng8h_gh0_lint.py` and `scripts/eng8h_gates.py`: R-HF6 and the new gates only;
  - new `scripts/eng8hf1_*.py`;
  - everything under `artifacts/eng8h_f1/`;
  - the build directory `tensor_cuda/build-eng8h/F/`.
- **on the root disk:**
  - mutant builds only under `/tmp/eng8hf1_mut/`;
  - scratch only under `/tmp/eng8hf1_*`. Point `TMPDIR` there for every command.
- **logs:** `logs/eng8hf1_*`.

**Read-only:**
- every other file here, including ENG8-H's receipts under `artifacts/eng8h/` and `artifacts/eng8h_rev1/`;
- Builds B, E and E1 in `tensor_cuda/build-eng8h/`;
- every other worktree, and the production repository. Another seat is working in `tensor_fork_apa_wt_s0x`; it is off
  limits;
- the consumer roots, grep only: `/mnt/ForgeRealm/GraftRepository/core`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and
  `/mnt/ForgeRealm/Project-Voice/engine`.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.

**GPU:** you run no GPU work of any kind. You stage GPU lines and dry-run them; the lead runs them.

## Why

ENG8-H passed its CPU gates and every staged GPU line (`93de81f54`). Its blind review then found:
- one wrong result, on an input a caller can pass (H01);
- seven places where the guard's order, its reach or its evidence falls short of the rulings (H02 to H08);
- four lab or test items (H09 to H12);
- one comment (H13).

The house rule is that review findings are fixed, not waived. This round fixes all thirteen, once, with a mutant for
each fixed defect. A diff-only confirm review follows.

## Lead rulings (binding)

- **R-HF1 (H01, BLOCKING), profiler state:** `apa_selective_attention_int4_profile` checks the storage of every
  operand its profiled calls receive (`q`, `k`, `v`, and the workspace's storage) before its first rewind and before
  any CUDA call.
  - After a refused profile call, the workspace's `valid_rows` and its codes and scales equal their values before the
    call.
  - The next ordinary call gives the same result as on a workspace that never saw the refused call.
- **R-HF2 (H02, H03, H04), Build B's validation keeps precedence:**
  - Where Build B raised a validation error (dtype, rank, shape, index range or other) before its first CUDA call,
    Build F raises the same error, byte for byte.
  - The storage check goes after those validations and before the first CUDA call.
  - A host-side read of host storage that B's validation makes on the host is not a CUDA call and keeps its place.
  - Census first: re-read every ENG8-H check that sits before some of B's validation (the R-H5 hoists, accumulation,
    embedding, and any other you find). For each, record B's first zero-CUDA raise and F's order, in
    `artifacts/eng8h_f1/PRECEDENCE_CENSUS.json`.
- **R-HF3 (H05, H06), no CUDA call before a refusal:** R-H1 is tightened as follows.
  - Within each entry, a storage refusal comes before any CUDA call of any kind on the path the entry has selected:
    a launch, a fill or memset, a copy, a cuBLAS call, `cudaFuncSetAttribute`, or scratch initialisation.
  - The only calls allowed earlier are R-H1's allowances: a timer, a fresh output allocation, and `cudaGetDevice`.
  - A multi-call entry therefore checks the union of the operands that its selected path's calls receive, before the
    first of those calls. Path selection made on the host comes first.
  - An operand that no call on the selected path receives is not checked, so nothing B served without touching it is
    refused.
  - Census: every entry that makes more than one CUDA call, with its path selection and its call order, in
    `artifacts/eng8h_f1/MULTI_CALL_CENSUS.json`. It includes split-K attention, `masked_fill`, `apa_selective_bwd`,
    the large-GEMV `cudaFuncSetAttribute` paths (`mxfp4_linear`, fused INT4, INTn) and `embedding`.
- **R-HF4 (H07), backward:**
  - Before the first accumulation into any leaf, `backward` checks the storage of every non-empty gradient target it
    will accumulate into, and of the seed. That covers the leaves reachable from the root, including through
    `attach_vjp` nodes.
  - A refused backward leaves every leaf's `.grad` as it was before the call.
  - The leaf set comes from a host-side pass over the graph, with no CUDA call.
- **R-HF5 (H08):** GH5 gains two mixed matmul rows: `a` CUDA with `b` host, and `a` host with `b` CUDA. Each is refused
  with no cuBLAS call, naming the host operand.
- **R-HF6 (H09):**
  - The GH0 lint locates each check by the statement it guards, not by a text prefix.
  - Every row's check line is the line directly before its statement, or the hand-mapped line for a computed pointer.
  - Write the corrected table to `artifacts/eng8h_f1/GH0_LINT_F.json`, and say which of E's rows moved.
- **R-HF7 (H10):** the `test_bwdf2_fixes.py` rebase branch accepts the guard's refusal only for the test IDs registered
  in `artifacts/eng8h/INTENDED_CHANGES.json`. Every other preflight keeps Build B's expectation.
- **R-HF8 (H11):** the `test_eng6_operand_contracts.py` rebase requires, for each registered key, that the refusal
  comes with 0 launch, fill, copy and cuBLAS calls. Comparing against B's count is not enough, and a missing count
  fails.
- **R-HF9 (H12):** GH4 gains a `scale_` row. The refused host operand's bytes and revision are unchanged, read on the
  host operand itself.
- **R-HF10 (H13):** the explanatory comment at `core.h:729-730` is removed. The rule goes in the CHANGELOG entry.
- **R-HF11, scope:**
  - No message changes, except where R-HF2 restores Build B's.
  - No result changes on an input where Build E was correct.
  - R-H1 to R-H9 stand, except where this order tightens R-H1 (R-HF3).
  - ENG8-A's fixes (another branch) and the narrowing fixes are not this round's.

## Gates (registered before any after-run)

- **GHF0, reproduce first.** On Build E, before any edit, reproduce each finding from its producing path. Use the
  stand-in or the host where the GPU is not needed. For example:
  - H01: `valid_rows` changed after a refused profile call;
  - H02 and H03: E's message differs from B's;
  - H04, H05 and H06: CUDA calls counted before the refusal;
  - H07: `.grad` changed after a refused backward;
  - H09: the mislocated lint rows;
  - H10 and H11: a constructed false-pass record accepted;
  - H12: no `scale_` row.

  H08 is a missing witness: it needs no reproduction. A finding that does not reproduce is reported with its receipt,
  and is not a STOP.
- **GHF1 (CPU, stand-in), zero calls before a refusal:** re-run GH1, all-host, and GH2, every mixed operand position,
  on Build F. Every refusal records 0 launch, fill, memset, copy, cuBLAS, `cudaFuncSetAttribute` and
  scratch-initialisation calls before it, except R-H1's allowances.
- **GHF2 (CPU), precedence:** each `PRECEDENCE_CENSUS.json` row's input raises B's message on F, byte for byte. Every
  NO, HOST and REF entry still equals B (message and counts), as GH1 required.
- **GHF3 (CPU, stand-in), the profiler:** R-HF1's row. After the refusal, `valid_rows` and the codes and scales bytes
  are unchanged, and the next ordinary call's recorded inputs equal a fresh workspace's.
- **GHF4 (CPU), backward:** R-HF4's rows: the review's empty-leaf case, and its `attach_vjp` case. After the refusal,
  every leaf's `.grad` is unchanged (None stays None).
- **GHF5 (CPU, stand-in):** GH4 re-run on F, plus the `scale_` row (R-HF9).
- **GHF6 (CPU):** the corrected GH0 lint on F's sources passes, with exact locations (R-HF6).
- **GHF7 (CPU), suite per test ID, Build E against Build F, in both lanes (99 and empty):** identical outcomes, except
  the IDs whose change this round causes. Those come from the observed after-run of F (L186), and each is registered
  in `artifacts/eng8h_f1/INTENDED_CHANGES.json`, with its ruling, before the gate's verdict. An unexplained change is a
  STOP.
- **GHF8 (GPU, staged):**
  - GH5 on F, including R-HF5's two matmul rows;
  - GH7, suite per test ID, E against F, in shards of at most 480 s each;
  - GH9's cost line, reported only.
- **GHF9, mutants.** `artifacts/eng8h_f1/MUTANTS.json` is written before any mutant runs. Each mutant writes
  `ENG8H_MUTANT_LINE <id>` at the mutated line, and its verdict needs that marker in the killing row.

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | mHF1 | the profiler rewinds before its check | GHF3 `valid_rows` unchanged |
  | mHF2 | the `axpy_` check before B's dtype validation | GHF2 `axpy_` int64 row |
  | mHF3 | `embedding` initialises its scratch before the check | GHF1 `embedding` mixed row, calls == 0 |
  | mHF4 | `cudaFuncSetAttribute` before the check (`mxfp4_linear`) | GHF1 large-GEMV row, attribute calls == 0 |
  | mHF5 | `masked_fill` checks only per call again | GHF1 `masked_fill` mixed row, launches == 0 |
  | mHF6 | `backward`'s pre-check dropped | GHF4 empty-leaf row |
  | mHF7 | the `test_bwdf2` rebase unrestricted again | a constructed spurious-refusal record for an unregistered ID, accepted |
  | mHF8 | the `test_eng6` rebase compares with B's count again | a constructed late-refusal record (calls > 0), accepted |

  mHF7 and mHF8 mutate test code. They are killed when the constructed record that should fail does fail under the
  fixed test and passes under the mutant.
- **GHF10, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`.

**Registered acceptance:**
- **The seat's part passes when:** GHF0 to GHF7, GHF9's CPU kills and GHF10 pass, and GHF8 is staged and dry-run
  clean.
- **The round is ACCEPTED when:** the lead's GPU lines pass.
- **After that:** a diff-only confirm review by another model.

## Builds

- **Build B:** `tensor_cuda/build-eng8h/B/` (module `3521b5d0...`), read-only, for B's messages.
- **Build E:** `tensor_cuda/build-eng8h/E/` (module `bfb67d16...`), read-only; it is the reference.
- **Build F:** this round's tree, built out of tree into `tensor_cuda/build-eng8h/F/` with ENG8-H's build helper
  (`scripts/eng8h_build.py`), from a `git archive`-equivalent copy of the tracked files plus your changes.
- **Mutant builds:** under `/tmp/eng8hf1_mut/<id>/`.

Each receipt records the module sha256 and a sha256 map of every engine source.

## Mechanism & scope

- **Measures:**
  - where each storage refusal sits against Build B's validation and against every CUDA call of its entry;
  - the profiler's workspace state after a refusal;
  - leaf gradients after a refused backward;
  - the lint's locations;
  - the two rebased tests' strictness.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8h/orders/ENG8H_HOST_OPERAND_GUARD.md`
- **Exercises:**
  - Build F against Builds E and B;
  - the stand-in runtime on CPU;
  - host arithmetic;
  - staged GPU lines.
- **Does not cover:**
  - cross-CUDA-device checks (R-H3);
  - empty-operand reads (R-H2's successors);
  - ENG8-A's fixes;
  - the narrowing fixes;
  - speed;
  - promotion.
- **Required evidence:**
  - the diff, per ruling;
  - build receipts with module sha256s;
  - GHF0 to GHF7 results;
  - `PRECEDENCE_CENSUS.json` and `MULTI_CALL_CENSUS.json`;
  - `GH0_LINT_F.json`;
  - `INTENDED_CHANGES.json`;
  - `MUTANTS.json` and `MUTANT_RESULTS.json`;
  - the staged GPU lines with dry-run exits;
  - the CHANGELOG entry.
- **Operand census:**
  - the two censuses above;
  - the callers of each re-ordered entry, in the package and the consumer roots (grep);
  - every test that calls a re-ordered entry.
- **Baseline isolation:** Build E is the reference for every gate. Build B is the reference only for its own messages
  (R-HF2). Production is read-only.
- **Forbidden configuration:**
  - a message change other than R-HF2's restorations;
  - a result change on an input where Build E was correct;
  - an edit to an existing test row outside R-HF7 and R-HF8;
  - edits outside the writable set;
  - git writes;
  - deleting anything outside `/tmp`.

## Machine rules

- **CPU:** at most one CPU-busy process of yours at a time, at `nice -n 19`. Builds, suite runs and every job over
  1 GB run in their own scope: `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 ...`,
  started only with `MemAvailable` at or above 12 GB. Another seat (ENG8A-F1, in `tensor_fork_apa_wt_s0x`) builds and
  runs suites at the same time. On a miss, wait 20 minutes in 60-second steps, then STOP (L164).
- **Time:** every command under 30 minutes, except builds (under 60) and each per-arm CPU suite run (under 90; split
  it if longer). The round's ceiling is 12 hours of wall time. At the ceiling, stop and report what passed and what did
  not.
- **Disk:**
  - `/mnt/ForgeRealm`: stop below 25 GB free. `df -B1` read 38,399,967,232 bytes free at 2026-12-15 05:59.
  - the root disk: stop below 20 GB free. It read 68,921,307,136 bytes free at the same time.
- **GPU:** never call a GPU step directly, never run `compute-sanitizer`, and never remove or override
  `CUDA_VISIBLE_DEVICES` in a child of yours (use `99` for hidden). A smoke of a staged line is its
  `FORGE_GPU_DRY_RUN=1` dry run (returns 78), nothing else.
  - Stage each line in `artifacts/eng8h_f1/GPU_LINES.json` as
    `forge-gpu-run --min <at most 480> --max 540 --label eng8hf1-<line> -- timeout <at most 500>s ...`.
  - Each step script runs `forge-gpu-lease-check --require-held` before it imports the engine, refuses on a non-zero
    exit, and refuses a module whose sha256 differs from its build receipt.
  - Each line writes under `artifacts/eng8h_f1/gpu/<line>/` and refuses to start if that directory exists.

## Registration checklist (order-lint)

- **L01:** the instruments are those of the base order (python3 3.12.3, gcc 13.3.0, nvcc 12.6.85, cmake 3.28.3,
  `forge-gpu-run`). Run each with `--version` (`forge-gpu-run --status --min 30 --max 540`), plus the stand-in's
  control row, first.
- **L09:** clock files none: no gate compares a file carrying clock fields.
  - line 65: R-HF2's "byte for byte" is an exact compare of the exception message string with Build B's.
  - line 110: GHF0's "reproduce" compares each finding's observed signal with the review's receipt: `valid_rows`, the
    message string, the counted CUDA calls, `.grad`, or the lint's line number. No clock fields.
  - line 120: "does not reproduce" is the same per-finding signal compare; a miss is reported, not gated.
  - line 125: GHF2's "byte for byte" is the same exact message compare as line 65, plus the per-kind call counts.
  - line 133: GHF7's "identical outcomes" compares each test ID's outcome only, never logs or timings.
  - line 337: "the reproduction receipts (GHF0)" are the records of line 110's compares.
- **L12:** the inherited gate is the test suite per ID, E against F. Intended changes come from the observed after-run
  and are registered before the verdict (L186).
- **L16:** the cheapest pass would move only the review's named sites. It is excluded by the two censuses, which must
  cover every hoisted check and every multi-call entry, and by GHF1's re-run of every GH1 and GH2 row with the stricter
  count.
- **L19:** GPU arrays are checked nonzero and non-constant at full width before any comparison.
- **L35:** your registrations may fix cases and seeds. They may not remove, narrow or reclassify anything a gate
  covers. If a clause cannot hold as written, stop and report RED.
- **L38:** existing tests change only as R-HF7 and R-HF8 allow (ENG8-H's own rebase hunks), plus the IDs registered
  under GHF7.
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
  `artifacts/eng8h_f1/STOPPED.txt`.
- **L74:** filter risk off Codex (Claude Opus 5.5 Agent seat). Plain wording: device-type check ordering and its tests.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check or the lease; use it once per staged line. The
  dry-run receipt shows no governor row and no lease record.
- **L79 budget:** every staged line has `--min` at most 480 <= `--max` 540 - margin 30 = 510, and its dry-run JSON
  shows budget >= min.
- **L79 (run time):** each line's `--min` >= its estimated run (basis: ENG8-H's T21b line times in
  `artifacts/eng8h/gpu/*/LINE_RUN.json`). A line estimated over 480 s is split. Retry on rc 75, 76 or 124: the lead
  moves `artifacts/eng8h_f1/gpu/<line>/` to `artifacts/eng8h_f1/gpu/<line>.attempt<k>/`, never deleting it. Any other
  exit is recorded and not retried.
- **L79 (host proof):** before staging, run each step's operand preparation on Build F with the GPU hidden, at the
  smallest geometry that keeps the same code path, up to the first GPU-only call, asserting each entry's preconditions
  -> `artifacts/eng8h_f1/HOST_PROOF.json`, one row per step and call site. One GPU only (RTX 4070 SUPER, 12,282 MiB).
- **L79 (lease side):** every distinct lease-side path (each step script, each suite shard) is run from the sealed
  argv after `forge-gpu-run --`, from the worktree root, under `bwrap --dev-bind / / --dev /dev` (NVIDIA device nodes
  absent), with a host-only `forge-gpu-lease-check` stand-in that refuses when a GPU is visible ->
  `artifacts/eng8h_f1/LEASE_SIDE.json`. Deferred rows: none.
- **L103:** each staged GPU line refuses, before the lease, a module whose sha256 differs from its build receipt.
- **L104:** no ratio or fraction bar. Every gate is exact. GH9's cost is reported only.
- **L109:** your helpers run as `python3 -B -P`. None shares a standard-library module name.
- **L114:** big jobs run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude seat). L114 GPU: no
  RLIMIT_AS; the lead runs staged lines in a scope with `MemoryMax=12G` and `OOMPolicy=continue`.
- **L117:** R-HF4's trained operands are the leaves' gradients. Both GHF4 rows check every leaf.
- **L118:** the consumers of the changed checks are the operand census above, and every test that calls a re-ordered
  entry.
- **L119:** every write-once path a staged line creates is listed in `GPU_LINES.json`.
- **L127:** Claude seat: your final message is the report; the lead files it at `artifacts/eng8h_f1/REPORT.md`.
- **L164:** floors guard builds and suite runs (jobs over 1 GB). On a miss: wait 20 minutes in 60-second steps, then
  STOP.
- **L186:** observed in lanes 99 and empty: after-run of Build E -> 0 differing IDs; list registered before the gate.
  - The baseline is ENG8-H's GH6, in `artifacts/eng8h/GH6_CPU99_COMPARE.json` and `GH6_CPUEMPTY_COMPARE.json`, with 0
    unexpected.
  - This round's list comes from the after-run of Build F in each lane, and is registered in
    `artifacts/eng8h_f1/INTENDED_CHANGES.json` before the gate.
- **All other lessons:** as the base order's checklist.

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes (read-only git is allowed). NO subagents. No background waits: run everything synchronously, each
  command under an explicit timeout.
- No deletes outside `/tmp`, in the leave-and-list form. Never kill a process you did not start.
- Use `command grep` in scripts (`grep` is a shell function here). Never put `timeout` in front of `command`; use
  `timeout N /usr/bin/grep`.
- **Lean code:** no comment says what a section does or why it is correct; a bare order tag where a line would look
  wrong is allowed (`// ENG8H-F1`). Put your CHANGELOG entry (date, order id, what changed, the rulings, commit left
  blank) in the final report.
- **Prior Art Directive:** annotate each code site and the report. Known:
  - c10's device checks (`TORCH_CHECK(t.is_cuda())`) in PyTorch;
  - the CUDA Runtime error model;
  - ENG8-H and ENG5 in this repo;
  - mutation testing (DeMillo, Lipton and Sayward, 1978).

  Write "no prior art known to me" where none applies.

## Done

Your final message contains, verbatim:
- GHF0 to GHF10, each PASS, FAIL or STAGED;
- the diff summary, per ruling;
- every module sha256;
- the reproduction receipts (GHF0);
- the two censuses;
- GHF1 to GHF6 rows;
- GHF7's per-ID result and the intended changes;
- the mutant table;
- each staged GPU line with its dry-run exit;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
