# ENG8A-F3: fix ENG8A-REV3's findings (implementing round, lab)

Follows:
- `orders/ENG8A_F2_REV2_FIXES.md` (R-G1 to R-G6), whose seat round is `261efb7b0`;
- the confirm review `artifacts/eng8a_rev3/REPORT.md` and `findings.json` (Codex seat, `b982510dd`).

F2's staged GPU lines were not run, because the review predicts its new GPU row fails. This round restages every GPU
line.

ID reuse: none. The rulings here are R-K1 to R-K6.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x`
(branch `eng8a`, at the commit carrying this order). Edits, builds and CPU runs are AUTHORIZED, limited to:
- **product:**
  - `tensor_cuda/src/ops.cpp`: R-K1 only;
  - `tensor_cuda/tensor_cuda/functional.py`: R-K2 only;
  - `tensor_cuda/include/tc/bp_op_timing.h`: R-K5 only.
- **tests:** `tensor_cuda/tests/test_eng8a_stand_in.py` and `tensor_cuda/tests/test_eng8a_gpu.py`, new rows only.
- **lab:**
  - new `scripts/eng8af3_*.py`;
  - everything under `artifacts/eng8a_f3/`;
  - the build directory `tensor_cuda/build-eng8a/H/`.
- **on the root disk:**
  - mutant builds only under `/tmp/eng8af3_mut/`;
  - scratch only under `/tmp/eng8af3_*`. Point `TMPDIR` there for every command.
- **logs:** `logs/eng8af3_*`.

**Read-only:**
- every other file here, including `artifacts/eng8a_f2/` and the review receipts;
- Builds B, E, F and G in `tensor_cuda/build-eng8a/`, and `/tmp/eng8af1_*` and `/tmp/eng8af2_*`;
- every other worktree, and the production repository. Another seat works in `tensor_fork_apa_wt_eng8h`; it is off
  limits;
- the consumer roots, grep only: `/mnt/ForgeRealm/GraftRepository/core`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and
  `/mnt/ForgeRealm/Project-Voice/engine`.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.

**GPU:** you run no GPU work of any kind. You stage GPU lines and dry-run them; the lead runs them.

## Why

The third review found no BLOCKING item. Its main finding is a predicted test failure (REV3-F01), and its root is in
the product.
- `nan_to_num`'s backward (`ops.cpp:251-255`) passes the incoming gradient to every input element, including NaN and
  ±inf positions. Its own comment says "identity grad where input was finite". PyTorch's convention is
  `grad * isfinite(x)`.
- `_pv_hiding` builds its cleaned operand with `nan_to_num`. So rows that treat a hidden non-finite key as a constant
  zero still send gradient into that key's value.
- Under a `-inf` mask those rows' weights are 0, so SDPA does not show it. `tc.causal_pv` takes the caller's weights,
  so it can.

The other items:
- **REV3-F02:** an integer subclass whose `__index__` fails escapes the named refusal.
- **REV3-F04 and REV3-F06:** census receipt items.
- **REV3-F05:** the profiler's unwind drop leaks a live child timer's events.
- **REV3-F03 is ruled, not fixed:** see R-K3.

## Lead rulings (binding)

- **R-K1 (REV3-F01), `nan_to_num`'s gradient:**
  - The backward passes the incoming gradient where the input was finite, and 0 where it was NaN, +inf or -inf, for
    every dtype `nan_to_num` accepts.
  - The forward does not change.
  - This deliberately changes the op's gradient at non-finite inputs; it goes in the CHANGELOG entry.
  - Consumer census: the lead found no `nan_to_num` caller in GRM's core or Voice's engine. In the package, it is used
    at `functional.py:159` and `:192`. Re-take the census, including tests, and list it.
  - R-G2's row (`test_gg4_rg2_masked_pv_weights_grad`) stays as written. With R-K1 it must pass.
- **R-K2 (REV3-F02):** if `operator.index` raises on an argument that passed the type gate, `causal_pv` raises
  `TypeError("causal_pv: <arg> must be an int (got <type name>)")` from it, before any CUDA call.
- **R-K3 (REV3-F03), ruled:** for an `int` subclass (for example an `IntEnum` member), `causal_pv`'s messages render the
  converted integer, not the subclass's text. That is part of R-G1's contract, and the lead accepts it. Message
  identity for int subclasses was the lead's own constraint, not a requirement. No code change; note it in the
  CHANGELOG entry.
- **R-K4 (REV3-F04, REV3-F06), the census receipt:**
  - Add the attached-VJP deleter's indirect Storage release (`bindings.cpp:2743-2749`, `autograd.cpp:150-167`), with
    its classification.
  - Correct the `fixed_this_round` field so that it lists only this round's sites.
  - Write `artifacts/eng8a_f3/CLEANUP_CENSUS.json`.
- **R-K5 (REV3-F05), `bp::Scope`'s unwind drop:**
  - When `drop()` pops rows, it destroys the events of every popped row whose handles are still live, consuming each
    failure.
  - Handles a successful `end()` already destroyed are not destroyed again.
  - No surviving index may name a different row afterwards: rows are marked dropped, not erased in a way that shifts
    indices, or an equivalent.
- **R-K6, scope:**
  - No message changes beyond R-K2's named refusal.
  - No result changes on an input Build G handled correctly, except R-K1's gradient at non-finite inputs.
  - R-G1 to R-G6 stand.

## Gates (registered before any after-run)

- **GK0, reproduce first,** on Build G before any edit:
  - REV3-F01: host arithmetic of the R-G2 row's gradients through `_pv_hiding` and through the reference, showing the
    mismatch at the hidden keys. Plus a staged GPU row of `nan_to_num`'s gradient at NaN, +inf and -inf on G.
  - REV3-F02: the `__index__ = None` subclass row.
  - REV3-F05: a stand-in row with an unwinding Scope over a live manual child timer: the child's events are not
    destroyed.
- **GK1 (CPU, stand-in), on Build H:**
  - REV3-F02's row raises the named TypeError with 0 CUDA calls.
  - REV3-F05's row destroys both of the child's events, with slot 0. A later timer gets an index that names only
    itself.
- **GK2 (CPU), suite per test ID, Build G against Build H:** identical outcomes, except the IDs whose change this
  round causes. Those come from the observed after-run of H (L186), and each is registered in
  `artifacts/eng8a_f3/INTENDED_CHANGES.json`, with its ruling, before the gate's verdict. An unexplained change is a
  STOP.
- **GK3 (GPU, staged):**
  - `nan_to_num`'s gradient rows on H: NaN, +inf, -inf and finite positions, for float32, float16 and bfloat16; 0
    where non-finite, the incoming gradient where finite;
  - R-G2's row;
  - R-F5's two autograd rows;
  - F1's F01 and F02 rows and the C++ rows;
  - GA4 and GA5's rows, with finite-V records compared bitwise with F's T22 records;
  - the suite per test ID, F (T22) against H, in shards of at most 480 s each.
- **GK4, mutants.** `artifacts/eng8a_f3/MUTANTS.json` is written before any mutant runs, with markers as before.

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | mK1 | `nan_to_num`'s backward is identity again | GK3 `nan_to_num` gradient row and R-G2's row (GPU) |
  | mK2 | the `operator.index` failure is not wrapped | GK1 REV3-F02 row |
  | mK3 | `drop()` does not destroy the live child's events | GK1 REV3-F05 row |

- **GK5:** `CLEANUP_CENSUS.json` has the attached-VJP deleter row, and `fixed_this_round` is corrected.
- **GK6, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`.

**Registered acceptance:**
- **The seat's part passes when:** GK0 to GK2, GK4's CPU kills, GK5 and GK6 pass, and GK3 and the GPU mutant are
  staged and dry-run clean.
- **The round is ACCEPTED when:** the lead's GPU lines pass.
- **After that:** a diff-only confirm review.

## Builds

- **Build G:** `tensor_cuda/build-eng8a/G/` (module `00dd2070...`), read-only; it is the reference.
- **Build H:** this round's tree, built out of tree into `tensor_cuda/build-eng8a/H/` with the earlier rounds' build
  script, from a `git archive`-equivalent copy plus your changes.
- **Mutant builds:** under `/tmp/eng8af3_mut/<id>/`.

## Mechanism & scope

- **Measures:**
  - `nan_to_num`'s gradient at non-finite inputs;
  - the hiding path's value gradient;
  - `causal_pv`'s named refusal for a failing `__index__`;
  - `bp::Scope`'s unwind drop;
  - the cleanup census's completeness.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/orders/ENG8A_F2_REV2_FIXES.md`
- **Exercises:**
  - Build H against Build G;
  - the stand-in runtime;
  - host arithmetic;
  - staged GPU lines.
- **Does not cover:**
  - R-G1 to R-G6 beyond the changes here;
  - ENG8-H and NARROW;
  - speed;
  - promotion.
- **Required evidence:**
  - the diff, per ruling;
  - build receipts with module sha256s;
  - GK0 to GK2 and GK5 results;
  - the `nan_to_num` consumer census;
  - `INTENDED_CHANGES.json`;
  - `MUTANTS.json` and `MUTANT_RESULTS.json`;
  - the staged GPU lines with dry-run exits;
  - the CHANGELOG entry.
- **Operand census:**
  - every `nan_to_num` caller in the package, its tests and the consumer roots (grep);
  - every `bp::Scope` instantiation;
  - every test that calls a changed function.
- **Baseline isolation:** Build G is the reference. F's T22 GPU records are the finite-V baseline. Production is
  read-only.
- **Forbidden configuration:**
  - any message change other than R-K2's;
  - any result change other than R-K1's gradient at non-finite inputs;
  - an edit to an existing test row;
  - edits outside the writable set;
  - git writes;
  - deleting anything outside `/tmp`.

## Machine rules

As ENG8A-F2's, with these changes:
- **Disk:**
  - `/mnt/ForgeRealm`: stop below 25 GB free. `df -B1` read 42,545,823,744 bytes free at 2026-12-15 08:48.
  - the root disk: stop below 20 GB free. It read 66,017,075,200 bytes free at the same time.
- **Other seats:** another seat (ENG8H-F2, in `tensor_fork_apa_wt_eng8h`) builds and runs suites at the same time.
  Start builds and suites only with `MemAvailable` at or above 12 GB. On a miss, wait 20 minutes in 60-second steps,
  then STOP.
- **GPU lines:** stage them in `artifacts/eng8a_f3/GPU_LINES.json` with the label `eng8af3-<line>`. They write under
  `artifacts/eng8a_f3/gpu/<line>/`.

## Registration checklist (order-lint)

- **L01:** the instruments as ENG8A-F2. Run each with `--version`, plus the stand-in's control row, first.
- **L09:** clock files none: no gate compares a file carrying clock fields.
  - line 92: GK0's "reproduce" compares each finding's observed signal with the review's receipt: gradient values
    against the host arithmetic, the exception type and text, the stand-in's event-destroy count. No clock fields.
  - line 102: GK2's "identical outcomes" compares each test ID's outcome only, never logs or timings.
  - line 278: "the reproduction receipts (GK0)" are the records of line 92's compares.
- **L12:** the inherited gate is the test suite per ID, G against H. Intended changes come from the observed after-run
  and are registered before the verdict (L186).
- **L16:** the cheapest pass would change the R-G2 test's reference instead of the product. That is excluded: the test
  stays as written (R-K1), and the `nan_to_num` gradient rows gate the op itself.
- **L19:** GPU arrays are checked nonzero and non-constant at full width before any comparison. For gradient rows that
  are 0 by design at non-finite positions, the check covers the finite positions.
- **L35:** your registrations may fix cases and seeds. They may not remove, narrow or reclassify anything a gate
  covers. If a clause cannot hold as written, stop and report RED; do not substitute another mechanism.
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
  `artifacts/eng8a_f3/STOPPED.txt`.
- **L74:** filter risk off Codex (Claude Opus 5.5 Agent seat). Plain wording: a gradient rule, an argument check, a
  timer scope and a census.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check or the lease; use it once per staged line. The
  dry-run receipt shows no governor row and no lease record.
- **L79 budget:** every staged line has `--min` at most 480 <= `--max` 540 - margin 30 = 510, and its dry-run JSON
  shows budget >= min.
- **L79 (run time):** each line's `--min` >= its estimated run (basis: F's T22 line times in
  `artifacts/eng8a_f1/gpu/*/LINE_RUN.json`). A line estimated over 480 s is split. Retry on rc 75, 76 or 124: the lead
  moves `artifacts/eng8a_f3/gpu/<line>/` to `artifacts/eng8a_f3/gpu/<line>.attempt<k>/`, never deleting it. Any other
  exit is recorded and not retried.
- **L79 (host proof):** before staging, run each step's operand preparation on Build H with the GPU hidden, at the
  smallest geometry that keeps the same code path, up to the first GPU-only call, asserting each entry's preconditions
  -> `artifacts/eng8a_f3/HOST_PROOF.json`, one row per step and call site. One GPU only (RTX 4070 SUPER, 12,282 MiB).
- **L79 (lease side):** every distinct lease-side path is run from the sealed argv after `forge-gpu-run --`, from the
  worktree root, under `bwrap --dev-bind / / --dev /dev` (NVIDIA device nodes absent), with a host-only
  `forge-gpu-lease-check` stand-in that refuses when a GPU is visible -> `artifacts/eng8a_f3/LEASE_SIDE.json`.
  Deferred rows: none.
- **L103:** each staged GPU line refuses, before the lease, a module whose sha256 differs from its build receipt.
- **L104:** no ratio or fraction bar. Every gate is exact.
- **L109:** your helpers run as `python3 -B -P`. None shares a standard-library module name.
- **L114:** big jobs run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude seat). L114 GPU: no
  RLIMIT_AS; the lead runs staged lines in a scope with `MemoryMax=12G` and `OOMPolicy=continue`.
- **L117:** R-K1's trained operand is `nan_to_num`'s input; R-G2's row checks both `weights` and `value` gradients.
- **L118:** the consumers of the changed rule are the `nan_to_num` census and every test that calls a changed function.
- **L119:** every write-once path a staged line creates is listed in `GPU_LINES.json`.
- **L127:** Claude seat: your final message is the report; the lead files it at `artifacts/eng8a_f3/REPORT.md`.
- **L186:** observed in lane 99: after-run of Build G -> 0 differing IDs; list registered before the gate. The baseline
  is ENG8A-F2's GG3 (`artifacts/eng8a_f2/GG3_CPU_COMPARE.json`). This round's list comes from the after-run of H, and is
  registered in `artifacts/eng8a_f3/INTENDED_CHANGES.json` before the gate.
- **All other lessons:** as ENG8A-F2's checklist.

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes (read-only git is allowed). NO subagents. No background waits: run everything synchronously, each
  command under an explicit timeout.
- No deletes outside `/tmp`, in the leave-and-list form. Never kill a process you did not start.
- Use `command grep` in scripts (`grep` is a shell function here). Never put `timeout` in front of `command`; use
  `timeout N /usr/bin/grep`.
- **Lean code:** no comment says what a section does or why it is correct; a bare order tag where a line would look
  wrong is allowed (`// ENG8A-F3`). The existing comment at `ops.cpp:254` becomes true or goes. Put your CHANGELOG entry
  (date, order id, what changed, the rulings, commit left blank) in the final report.
- **Prior Art Directive:** annotate each code site and the report. Known:
  - PyTorch's `nan_to_num` derivative (`grad * isfinite(self)`, derivatives.yaml);
  - Python's `operator.index` (PEP 357);
  - scope guards (Alexandrescu and Marginean, 2000);
  - mutation testing (DeMillo, Lipton and Sayward, 1978).

  Write "no prior art known to me" where none applies.

## Done

Your final message contains, verbatim:
- GK0 to GK6, each PASS, FAIL or STAGED;
- the diff summary, per ruling;
- every module sha256;
- the reproduction receipts (GK0);
- the `nan_to_num` consumer census;
- GK1 rows and the census change;
- GK2's per-ID result and the intended changes;
- the mutant table;
- each staged GPU line with its dry-run exit;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
