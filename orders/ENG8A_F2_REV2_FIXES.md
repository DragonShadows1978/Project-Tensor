# ENG8A-F2: fix ENG8A-REV2's five findings and the bp::Scope residual (implementing round, lab)

Follows:
- `orders/ENG8A_F1_REV1_FIXES.md` (R-F1 to R-F9), whose seat round is `46c650320`;
- the confirm review `artifacts/eng8a_rev2/REPORT.md` and `findings.json` (Codex seat, `be4465e30`);
- the F1 GPU receipts from T22: `0e347ab08` (all 9 lines exit 0; GF4, GF6 and GPU mutants mF2 and mF6 PASS; F is accepted on its GPU lines).

ID reuse: none. The rulings here are R-G1 to R-G6.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`
(branch `eng8a`, at the commit carrying this order). Edits, builds and CPU runs are AUTHORIZED, limited to:
- **product:**
  - `tensor_cuda/tensor_cuda/functional.py`: R-G1 and R-G2 only;
  - `tensor_cuda/include/tc/bp_op_timing.h`: R-G4 only;
  - any `tensor_cuda/src/` file that R-G3's census finds needing a fix.
- **tests:** `tensor_cuda/tests/test_eng8a_stand_in.py` and `tensor_cuda/tests/test_eng8a_gpu.py`, new rows only.
- **lab:**
  - new `scripts/eng8af2_*.py`;
  - everything under `artifacts/eng8a_f2/`;
  - the build directory `tensor_cuda/build-eng8a/G/`.
- **on the root disk:**
  - mutant builds only under `/tmp/eng8af2_mut/`;
  - scratch only under `/tmp/eng8af2_*`. Point `TMPDIR` there for every command.
- **logs:** `logs/eng8af2_*`.

**Read-only:**
- every other file here, including `artifacts/eng8a_f1/` (the lead writes F1's GPU receipts there);
- Builds B, E and F in `tensor_cuda/build-eng8a/`, and `/tmp/eng8af1_*`;
- every other worktree, and the production repository.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.

**GPU:** you run no GPU work of any kind. You stage GPU lines and dry-run them; the lead runs them.

## Why

The confirm review found three findings only partly fixed (F01, F05, F06) and five new items:
- **REV2-F01 (BLOCKING):** an unsigned NumPy `chunk_rows` wraps R-F1's new clamp bound, so hidden keys show.
- **REV2-F03 and REV2-F04 (MAJOR):** the R-F4 refusal fails to name itself for a huge int, and `np.timedelta64`
  passes the integer gate.
- **REV2-F02 (MAJOR):** R-F5's SDPA row compares dQuery, not dWeights.
- **REV2-F05 (MAJOR, receipt only):** the cleanup census omits some paths.

The census residual `bp::Scope` (`include/tc/bp_op_timing.h`) also stays open. Its destructor can throw during an
unwind, which ends the process, and on a normal exit it raises without consuming the error slot.

Three of the findings share one cause: `causal_pv` does arithmetic and formatting on the caller's integer objects. This
round narrows that contract once.

## Lead rulings (binding)

- **R-G1 (REV2-F01, F03, F04), the argument contract of `tc.causal_pv`:**
  - `chunk_rows`, `first_query` and `window` must each be a Python `int` (not `bool`), or a NumPy integer scalar other
    than `np.timedelta64`. Anything else is refused with `TypeError`, naming `causal_pv` and the argument.
  - Each accepted argument is converted to a Python `int` with `operator.index` before any comparison or arithmetic.
    All later arithmetic, including `_causal_hi`, uses only those Python ints.
  - Range refusals (signed 64-bit for `first_query` and `window`) keep R-F4's place, before any CUDA call.
  - No `causal_pv` message formats an integer whose decimal form would exceed 40 digits. Such a value is described by
    its sign and bit length instead, so every refusal names `causal_pv` and the argument whatever the value. This
    applies to every message of `causal_pv`, including the geometry and window messages.
- **R-G2 (REV2-F02), the weights gradient:**
  - Add a GPU row that calls `F._masked_pv` directly, with `weights` as a leaf (`requires_grad=True`), a `-inf` mask,
    and at least two visibility patterns. It compares `weights.grad` and `value.grad` bitwise against the composed
    reference.
  - The existing SDPA row stays. Its `q.grad` is the observable image of dWeights, because softmax passes no gradient
    from a probability-zero key to any input.
  - On "finite operands only" in R-F5: the lead's wording meant that the reference zeroes each row's hidden keys. A
    visible non-finite key stays in the reference and in the result, because that is the semantics. Compare such
    positions bitwise on unsigned views, as now.
- **R-G3 (REV2-F05), the census:**
  - Add rows for the paths the review names: `kernels.cu:216-225`, `255-266`, `446-454` and `5911-5914`;
    `apa_spo/packed_launcher.cuh:103-109`; `apa_spo/eb3.cuh:155-162` and `1155`; `apa_spo/eb4.cuh:851`. Add any
    others a fresh read finds.
  - State how completeness was established: the search terms and the files read.
  - Fix any row that needs it under R-F3. Write `artifacts/eng8a_f2/CLEANUP_CENSUS.json`.
- **R-G4 (residual), `bp::Scope`:**
  - The destructor never throws while an exception is active (`std::uncaught_exceptions()` greater than at
    construction). In that case each failed runtime call's status is consumed, and the row is dropped.
  - On a normal exit, a failed call raises in R-A2's form (report, consume, raise), with its message unchanged.
  - The `bp::begin` and `bp::end` raises take the same form.
- **R-G5, messages and results:**
  - No message changes, except R-G1's large-value descriptions and the type refusals of `np.timedelta64` and
    non-integers.
  - No result changes on an input Build F handled correctly. Finite-V calls stay bitwise equal to Build F.
- **R-G6, scope:** R-F1 to R-F9 stand as ruled, except where this order changes them. Nothing else is re-opened.

## Gates (registered before any after-run)

- **GG0, reproduce first,** on Build F before any edit:
  - REV2-F01: the host logic of `_causal_hi` with `np.uint8(4)`, `np.uint16`, `np.uint32` and `np.uint64`, against
    the Python-int reference;
  - REV2-F03: `first_query = 10**5000` and `window = 10**5000`;
  - REV2-F04: `np.timedelta64(4, 'D')` and `np.timedelta64(4, 'ns')`;
  - the `bp::Scope` residual: under the stand-in with `TC_OP_TIMING` enabled, an injected event failure inside an
    unwinding scope ends the child process; on a normal exit, the error slot is non-zero after the raise.

  REV2-F02 and REV2-F05 are missing evidence and need no reproduction. A finding that does not reproduce is reported
  with its receipt, and is not a STOP.
- **GG1 (CPU, host and stand-in), R-G1:**
  - Every NumPy signed and unsigned integer dtype, for each of the three arguments, gives `hi` equal to the Python-int
    reference at R-F1's GF3 points.
  - `bool`, `float`, `np.timedelta64` (D and ns) and a `str` are each refused with TypeError naming the argument, with
    0 CUDA calls.
  - `10**5000` and `-10**5000` for each argument are refused, naming `causal_pv` and the argument, with 0 CUDA calls.
- **GG2 (CPU, stand-in), R-G4:**
  - With an injected failure during an unwind, the child survives: the original exception propagates and the slot
    is 0.
  - On a normal exit the raise's message is unchanged and the slot is 0.
- **GG3 (CPU), suite per test ID, Build F against Build G:** identical outcomes except the new IDs, listed in
  `artifacts/eng8a_f2/INTENDED_CHANGES.json` before the after-run. Any changed outcome of an existing ID is a STOP.
- **GG4 (GPU, staged):**
  - R-G2's direct `_masked_pv` row;
  - R-F5's two rows and R-F1's and R-F2's GPU rows, re-run on G;
  - the suite per test ID, F against G, with F's GPU series from T22 as the baseline.
- **GG5, mutants.** `artifacts/eng8a_f2/MUTANTS.json` is written before any mutant runs, with markers as in ENG8A-F1.

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | mG1 | the `operator.index` conversion dropped (caller's object used again) | GG1 `np.uint8` row |
  | mG2 | `np.timedelta64` admitted again | GG1 timedelta row |
  | mG3 | the full value formatted in the range message | GG1 `10**5000` row |
  | mG4 | `bp::Scope` throws during an unwind again | GG2 unwind row |
  | mG5 | `_pv_hiding` uses `weights` for every pattern | GG4 R-G2 row (GPU) |

- **GG6:** `CLEANUP_CENSUS.json` covers the review's eight paths. Each row is classified with file:line, and the search
  terms are listed.
- **GG7, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`.

**Registered acceptance:**
- **The seat's part passes when:** GG0 to GG3, GG5's CPU kills, GG6 and GG7 pass, and GG4 and the GPU mutant are
  staged and dry-run clean.
- **The round is ACCEPTED when:** the lead's GPU lines pass.
- **After that:** a diff-only confirm review.

## Builds

- **Build F:** `tensor_cuda/build-eng8a/F/` (module `e34fea05...`), read-only; it is the reference.
- **Build G:** this round's tree, built out of tree into `tensor_cuda/build-eng8a/G/` with ENG8A-F1's build script,
  from a `git archive`-equivalent copy plus your changes.
- **Mutant builds:** under `/tmp/eng8af2_mut/<id>/`.

## Mechanism & scope

- **Measures:**
  - `tc.causal_pv`'s argument contract: types, exact conversion, and messages for any value;
  - the weights gradient through `_masked_pv`;
  - the cleanup census's completeness;
  - `bp::Scope`'s behaviour on unwind and on a normal exit.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/orders/ENG8A_F1_REV1_FIXES.md`
- **Exercises:**
  - Build G against Build F;
  - the stand-in runtime;
  - host arithmetic;
  - staged GPU lines.
- **Does not cover:**
  - R-F1 to R-F9 beyond the changes here;
  - ENG8-H and NARROW;
  - speed;
  - promotion.
- **Required evidence:**
  - the diff, per ruling;
  - build receipts with module sha256s;
  - GG0 to GG3 and GG6 results;
  - `INTENDED_CHANGES.json`;
  - `MUTANTS.json` and `MUTANT_RESULTS.json`;
  - the staged GPU lines with dry-run exits;
  - the CHANGELOG entry.
- **Operand census:**
  - the callers of `tc.causal_pv` and `_masked_pv` in the package and the consumer roots (grep);
  - every `bp::Scope` instantiation;
  - every test that calls a changed function.
- **Baseline isolation:** Build F is the reference for every gate. Production is read-only.
- **Forbidden configuration:**
  - any message change other than R-G1's;
  - any result change on an input Build F handled correctly;
  - an edit to an existing test row;
  - edits outside the writable set;
  - git writes;
  - deleting anything outside `/tmp`.

## Machine rules

As ENG8A-F1's, with these changes:
- **Disk:**
  - `/mnt/ForgeRealm`: stop below 25 GB free. `df -B1` read 37,492,637,696 bytes free at 2026-12-15 07:54.
  - the root disk: stop below 20 GB free. It read 54,919,147,520 bytes free at the same time.
- **Other seats:** another seat (ENG8H-F1, in `tensor_fork_apa_wt_eng8h`) builds and runs suites at the same time.
  Start builds and suites only with `MemAvailable` at or above 12 GB. On a miss, wait 20 minutes in 60-second steps,
  then STOP.
- **GPU lines:** stage them in `artifacts/eng8a_f2/GPU_LINES.json` with the label `eng8af2-<line>`. They write under
  `artifacts/eng8a_f2/gpu/<line>/`.

## Registration checklist (order-lint)

- **L01:** the instruments as ENG8A-F1. Run each with `--version`, plus the stand-in's control row, first.
- **L09:** clock files none: no gate compares a file carrying clock fields.
  - line 89: GG0's "reproduce" compares each finding's observed signal with the review's receipt: `hi` against the
    Python-int reference, the exception type and text, the process exit, the slot value. No clock fields.
  - line 97: "does not reproduce" is the same per-finding signal compare; a miss is reported, not gated.
  - line 109: GG3's "identical outcomes" compares each test ID's outcome only, never logs or timings.
  - line 280: "the reproduction receipts (GG0)" are the records of line 89's compares.
- **L12:** the inherited gate is the test suite per ID, F against G, with the intended changes (new IDs only)
  registered first.
- **L16:** the cheapest pass would special-case `np.uint8`. GG1's every-dtype rows exclude it.
- **L19:** GPU arrays are checked nonzero and non-constant at full width before any comparison.
- **L35:** your registrations may fix cases and seeds. They may not remove, narrow or reclassify anything a gate
  covers. If a clause cannot hold as written, stop and report RED.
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
  `artifacts/eng8a_f2/STOPPED.txt`.
- **L74:** filter risk off Codex (Claude Opus 5.5 Agent seat). Plain wording: argument checks, a gradient row, a census
  and a timer scope.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check or the lease; use it once per staged line. The
  dry-run receipt shows no governor row and no lease record.
- **L79 budget:** every staged line has `--min` at most 480 <= `--max` 540 - margin 30 = 510, and its dry-run JSON
  shows budget >= min.
- **L79 (run time):** each line's `--min` >= its estimated run (basis: F's T22 line times in
  `artifacts/eng8a_f1/gpu/*/LINE_RUN.json`). A line estimated over 480 s is split. Retry on rc 75, 76 or 124: the lead
  moves `artifacts/eng8a_f2/gpu/<line>/` to `artifacts/eng8a_f2/gpu/<line>.attempt<k>/`, never deleting it. Any other
  exit is recorded and not retried.
- **L79 (host proof):** before staging, run each step's operand preparation on Build G with the GPU hidden, at the
  smallest geometry that keeps the same code path, up to the first GPU-only call, asserting each entry's preconditions
  -> `artifacts/eng8a_f2/HOST_PROOF.json`, one row per step and call site. One GPU only (RTX 4070 SUPER, 12,282 MiB).
- **L79 (lease side):** every distinct lease-side path is run from the sealed argv after `forge-gpu-run --`, from the
  worktree root, under `bwrap --dev-bind / / --dev /dev` (NVIDIA device nodes absent), with a host-only
  `forge-gpu-lease-check` stand-in that refuses when a GPU is visible -> `artifacts/eng8a_f2/LEASE_SIDE.json`.
  Deferred rows: none.
- **L103:** each staged GPU line refuses, before the lease, a module whose sha256 differs from its build receipt.
- **L104:** no ratio or fraction bar. Every gate is exact.
- **L109:** your helpers run as `python3 -B -P`. None shares a standard-library module name.
- **L114:** big jobs run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude seat). L114 GPU: no
  RLIMIT_AS; the lead runs staged lines in a scope with `MemoryMax=12G` and `OOMPolicy=continue`.
- **L117:** R-G2's trained operands are `weights` and `value`; both gradients are checked.
- **L118:** the consumers of the changed checks are the operand census above, and every test that calls a changed
  function.
- **L119:** every write-once path a staged line creates is listed in `GPU_LINES.json`.
- **L127:** Claude seat: your final message is the report; the lead files it at `artifacts/eng8a_f2/REPORT.md`.
- **L186:** observed in lane 99: after-run of Build F -> 0 differing IDs; list registered before the gate. The baseline
  is ENG8A-F1's GF5 (`artifacts/eng8a_f1/GF5_CPU_COMPARE.json`). This round's new IDs are registered in
  `artifacts/eng8a_f2/INTENDED_CHANGES.json` before the gate.
- **All other lessons:** as ENG8A-F1's checklist.

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes (read-only git is allowed). NO subagents. No background waits: run everything synchronously, each
  command under an explicit timeout.
- No deletes outside `/tmp`, in the leave-and-list form. Never kill a process you did not start.
- Use `command grep` in scripts (`grep` is a shell function here). Never put `timeout` in front of `command`; use
  `timeout N /usr/bin/grep`.
- **Lean code:** no comment says what a section does or why it is correct; a bare order tag where a line would look
  wrong is allowed (`# ENG8A-F2`). Put your CHANGELOG entry (date, order id, what changed, the rulings, commit left
  blank) in the final report.
- **Prior Art Directive:** annotate each code site and the report. Known:
  - Python's `operator.index` protocol (PEP 357);
  - CPython's integer string conversion limit (CVE-2020-10735, `sys.set_int_max_str_digits`);
  - C++ `std::uncaught_exceptions` (N4259);
  - the CUDA Runtime error model;
  - mutation testing (DeMillo, Lipton and Sayward, 1978).

  Write "no prior art known to me" where none applies.

## Done

Your final message contains, verbatim:
- GG0 to GG7, each PASS, FAIL or STAGED;
- the diff summary, per ruling;
- every module sha256;
- the reproduction receipts (GG0);
- the census table;
- GG1 and GG2 rows;
- GG3's per-ID result and the intended changes;
- the mutant table;
- each staged GPU line with its dry-run exit;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
