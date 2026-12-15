# NARROW-F1: fix round on NARROW-I1's review (REV1B), the inherited overflows in the same entries (implementing round, lab)

Follows:
- `orders/NARROW_I1_REFUSE_NARROWED_EXTENTS.md` (seat receipts `a05dcfefe`);
- the Codex review `artifacts/narrowi1_rev1/REPORT.md` and `findings.json` (REV1B, run 20261215T005823Z-1054236,
  receipts `bd6367061`).

ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1`
(branch `narrowi1`, at the commit carrying this order). Edits, builds and CPU runs are AUTHORIZED, limited to:
- **engine sources:** `tensor_cuda/src/kernels.cu` and `tensor_cuda/src/bindings.cpp`, only the changes the rulings
  below name, plus host helpers you add for them; `tensor_cuda/include/tc/*.h`, only declarations of helpers you add.
- **tests:** NARROW-I1's tests `tensor_cuda/tests/test_narrow_i1_*.py`, and new `tensor_cuda/tests/test_narrow_f1_*.py`.
- **lab files:**
  - NARROW-I1's lab scripts `scripts/narrowi1_rows.py` and `scripts/narrowi1_models.py` (R-F7, R-F8, N1);
  - new `scripts/narrowf1_*.py`;
  - everything under `artifacts/narrowf1/`;
  - the build directory `tensor_cuda/build-narrowf1/`.
- **on the root disk:** mutant builds only under `/tmp/narrowf1_mut/`; scratch only under `/tmp/narrowf1_*`. Point
  `TMPDIR` there for every command.
- **logs:** `logs/narrowf1_*`.

**Read-only:**
- Every other file here, including NARROW-I1's receipts, its builds `tensor_cuda/build-narrowi1/{B,E}` and its staged
  GPU lines.
- The consumer roots, grep only: `/mnt/ForgeRealm/GraftRepository/core`, `/mnt/ForgeRealm/GRAPA-Native-LLM` and
  `/mnt/ForgeRealm/Project-Voice/engine`.
- Committed files of other branches, by `git show`.
- Off limits entirely: the production repository, and the worktrees `tensor_fork_apa_wt_s0x`,
  `tensor_fork_apa_wt_mx7bf1` and `tensor_fork_apa_wt_eng8h`. Seats and staged lines depend on them as they are.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively; search inside the roots named here.

**GPU:** you run no GPU work of any kind. You stage GPU lines and dry-run them; the lead runs them.

## Why

A cross-model review of NARROW-I1 found five BLOCKING defects in the entries NARROW-I1 touches. Four are signed
32-bit overflows or out-of-range reads that predate NARROW-I1, and one is a missing dtype check. B1's out-of-range
read is also repeated by one of NARROW-I1's new check lines. The review also found one MAJOR inconsistency with the
lead's unconditional-refusal ruling, and four MINOR weaknesses in the round's own models and rows.

Real review findings are fixed, not waived. These are the same family NARROW-I1 exists for: 32-bit index arithmetic
that a caller's operand can push past its range.

## Lead rulings (binding)

- **R-F1 (B1):** every entry NARROW-I1 touches that reads `shape().back()` or `shape[nd-1]` refuses a rank-0 operand
  before that read, with `RuntimeError` naming the entry and the operand. That covers `Tensor.sort`,
  `apa_blend_softmax`, `apa_blend_softmax_sink`, `apa_quantize_gather`, and any other the census finds. Do the census
  over those entries and their bindings.
- **R-F2 (B2):** the gather binary search computes its midpoint without overflow: `lo + (hi - lo) / 2`, or the same
  in a wider type. Results are bitwise unchanged wherever Build B is defined.
- **R-F3 (B3):** the column index and loop counter in both blend kernels are computed so that no value up to
  `S = INT_MAX` overflows. Use 64-bit arithmetic only where an overflow is reachable.
  - No accepted operand is refused for this; R-1's "no value at or below INT_MAX refused" stands.
  - Results are bitwise unchanged wherever Build B is defined.
  - The speed cost is a staged GPU line, reported with no bar.
- **R-F4 (B4):** the int4 and intn tile loop counters (`k0`, `kx`, `kw`) are computed so that no `K` up to `INT_MAX`
  overflows. This is the same rule as R-F3, including the reported cost line.
- **R-F5 (B5):** `apa_blend_softmax` refuses a rank whose dtype differs from bulk's, before any device work, in the
  form of the sink's check at `kernels.cu` (around line 4635).
- **R-F6 (M1):** in `int4_linear_fused`, the M and N refusals come before the `K == 0` return. Do the same for any
  other early return the census finds in `intn_linear_fused` and `mxfp4_linear`.
  - The `K == 0` result (zeros, ENG6's ruled behaviour) is unchanged for M and N at or below INT_MAX.
  - This makes the lead's unconditional-refusal ruling hold on every path.
- **R-F7 (T1, T2, T3), the CPU models:**
  - Each model must require its target check's own refusal, not any refusal.
  - D8d's modelled inputs must be divisible so they reach the bytes check.
  - The D8a, D6a and D10a predictions must account for the CUDA grid-y limit of 65535: predict an invalid launch where
    `grid.y` exceeds it.
  - Correct the staged GPU lines' expectations to match, before resealing.
- **R-F8 (T4):** R-6(b)'s device comparisons get a killing row. Register a mutant that removes each device comparison,
  killed by the staged `r6b_device` GPU line, or by a CPU row if one can be built without a GPU.
- **N1:** the cached scalar rows list their cache tensors' bytes. Make one fix and nothing more.
- **R-F9, identity:** for every operand Build B serves without overflow, Build F's results are bitwise equal to Build
  E's (NARROW-I1) and Build B's. Every change is a refusal, an overflow-free form of the same arithmetic, a test or a
  model.

## Gates

- **F0, re-locate first.** Every REV1B cite is re-found at `bd6367061`; a moved cite is recorded. Re-run NARROW-I1's G1
  census on this base: 0 defect rows.
- **F1 (CPU) refusal rows:** with the GPU hidden and the CUDA call counter, the R-F1, R-F5 and R-F6 cases. On Build F
  each is refused naming its entry and operand, with 0 CUDA calls. On Build E they show REV1B's recorded behaviour,
  except rank-0 rows: those are not run on Build E or Build B, whose behaviour is the out-of-range read. They are
  recorded from REV1B's reading.
- **F2 (CPU) arithmetic models** for R-F2, R-F3 and R-F4:
  - Over each kernel's index expressions at the registered sample (2^31 - 1, 2^31 - 2, `INT_MAX - 255`, `INT_MAX - 16`,
    and REV1B's operands), the fixed forms stay in range.
  - Build B's forms overflow on REV1B's operands. The model reads the kernel source by text match, and the order
    requires the target expression's match.
- **F3 (CPU), census:** NARROW-I1's census re-run on Build F's tree. 0 defect rows, no new unclassified row, and no
  other row changes class.
- **F4 (CPU), no regression:** the CPU suite per test ID, Build E against Build F, with NARROW-I1's suite runner.
  Differences are allowed only for the new test IDs listed in `INTENDED_CHANGES.json`.
- **F5 (CPU), models and rows fixed:** REV1B's in-memory mutations of the models (T1) are now caught. D8d's inputs
  reach the bytes check (T2). The grid-y predictions are recomputed (T3).
- **F6 (GPU, staged):**
  - NARROW-I1's case lines, re-staged on Build F with corrected expectations (R-F7);
  - its 20 suite chunks, Build B against Build F;
  - the `r6b_device` line;
  - two cost lines, R-F3 and R-F4, timing Build E against Build F on a decode-shaped blend call and an int4/intn GEMM
    call, reported only.
- **F7, mutants:** `MUTANTS.json` is written before any mutant runs. Each mutant has a `NARROWF1 <id>` marker at the
  mutated line, and its verdict requires the marker in the killing row. GPU-only kills are staged.

  | Mutant | Mutation | Killed by |
  |---|---|---|
  | f1 | the rank-0 refusal dropped in `Tensor.sort` | F1 row |
  | f2 | the midpoint back to `(lo + hi) >> 1` | F2 model row |
  | f3 | the blend index back to 32 bits | F2 model row |
  | f4 | the tile counter back to 32 bits | F2 model row |
  | f5 | the rank dtype check dropped | F1 row |
  | f6 | M/N refusals after the `K == 0` return | F1 row |
  | f7 | each R-6(b) device comparison dropped | `r6b_device`, GPU, staged |

- **F8, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`.

**Registered acceptance:**
- **The seat's part passes when:** F0 to F5, the CPU-killable mutants and F8 pass, and F6 and the GPU mutants are
  staged and dry-run clean.
- **The round is ACCEPTED when:** the lead's GPU lines pass. They run in GRM's T21a block in place of NARROW-I1's
  lines.
- **After that:** a Codex confirm review, with the same "not opened" list as REV1B.
- This is lab work. Promotion needs the owner's verbatim approval.

## Builds

- **Build B:** NARROW-I1's base, the module in `tensor_cuda/build-narrowi1/B/` (`fdc883d2…`).
- **Build E:** NARROW-I1, the module in `tensor_cuda/build-narrowi1/E/` (`f58503bb…`).
- Neither is rebuilt.
- **Build F:** this round's tree, built with NARROW-I1's build script copied to `scripts/narrowf1_build.py`, with every
  changed literal listed.
- **Mutant builds:** under `/tmp/narrowf1_mut/<id>/`.
- Each receipt records the module sha256 and a sha256 map of every engine source.
- Never build into the package directory.

## Mechanism & scope

- **Measures:** whether REV1B's findings are fixed as ruled, with results bitwise unchanged wherever the old builds
  are defined.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1/orders/NARROW_I1_REFUSE_NARROWED_EXTENTS.md`
- **Exercises:**
  - Build F against Builds B and E;
  - REV1B's cases;
  - the census;
  - the CPU models;
  - the CPU suite per test ID;
  - staged GPU case lines, suite chunks and cost lines.
- **Does not cover:**
  - entries NARROW-I1 does not touch;
  - grid-limit checks beyond R-F7's predictions;
  - the ENG8 work on other branches;
  - promotion.
- **Required evidence:**
  - the diff;
  - build receipts with module sha256s;
  - F0 to F5 results;
  - `INTENDED_CHANGES.json`;
  - `MUTANTS.json` and `MUTANT_RESULTS.json`;
  - the staged GPU lines with dry-run exits.
- **Operand census:**
  - the touched entries' rank-0 reads (R-F1);
  - their early returns (R-F6);
  - the index expressions in the gather, blend, int4 and intn kernels (R-F2 to R-F4);
  - their in-repo callers and the consumer sites (grep).
- **Baseline isolation:** Build E is the reference for F4. Builds B and E are the reference for F1 and F2. Production is
  read-only.
- **Forbidden configuration:**
  - any change to a result Build B gives without overflow;
  - a refusal of a value at or below INT_MAX, other than rank-0 and a dtype mismatch;
  - a refusal after a CUDA call or after the output allocation;
  - edits outside the writable set;
  - git writes;
  - deleting anything yourself outside `/tmp`.

## Machine rules

- **CPU:** System-Claude asks every lane to run CPU-heavy work at `nice -n 19` until about 07:00 on 12-15. So:
  - at most one CPU-busy process of yours at a time, at `nice -n 19`;
  - builds, suite runs and every job over 1 GB run in their own scope:
    `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 ...`;
  - start such a job only with `MemAvailable` at or above 12 GB.

  Two other seats are building at the same time.
- **Time:** every command under 30 minutes, except builds (under 60) and the CPU suite (under 90; split it if longer).
  The round's ceiling is 8 hours of wall time.
- **Disk:**
  - `/mnt/ForgeRealm` had about 39 GB free at sealing. Stop below 25 GB free there.
  - Build F goes in `tensor_cuda/build-narrowf1/`; NARROW-I1's two builds were 136 MB.
  - Mutant builds go under `/tmp/narrowf1_mut/` on the root disk. Stop below 20 GB free there.
  - NARROW-I1's mutants and suite trees under `/tmp/narrowi1_*` are not yours: leave them.
- **GPU:** you run no GPU work of any kind:
  - never call a GPU step directly, never run `compute-sanitizer`, and never remove or override
    `CUDA_VISIBLE_DEVICES` in a child of yours (use `99` for hidden);
  - a smoke of a staged line is its `FORGE_GPU_DRY_RUN=1` dry run (returns 78), nothing else.

  Stage each line in `artifacts/narrowf1/GPU_LINES.json`, in NARROW-I1's form
  (`forge-gpu-run --min <at most 480> --max 540 --label narrowf1-<line> -- timeout <at most 500>s ...`).
  - Each step script runs `forge-gpu-lease-check --require-held` before it imports the engine, refuses a module whose
    sha256 differs from its receipt, and checks R-8's free memory first.
  - Each line writes under `artifacts/narrowf1/gpu/<line>/` and refuses to start if that directory exists.

## Registration checklist (order-lint)

- **L01:** the instruments are python3 3.12.3, gcc 13.3.0, nvcc 12.6.85, cmake 3.28.3 and `forge-gpu-run`. Run each with
  `--version` first (for `forge-gpu-run`, `--status` with `FORGE_GPU_RUN_LOG` in scratch).
- **L02:** GPU lines carry an explicit `--min`; each line's smoke is its dry run (exit 78).
- **L03:** n/a. No share is gated.
- **L04:** no fallback is added.
- **L07:** n/a. No prediction is registered beyond REV1B's readings and arithmetic.
- **L08:** NARROW-I1's build, suite, rows, models, GPU line and step scripts are copied to `scripts/narrowf1_*.py`, with
  every changed literal listed and sha256 before and after. The rows and models files are edited in place under R-F7
  and R-F8, each edit listed.
- **L09:** clock files none: no gate compares a file carrying clock fields.
  - F1 compares each refusal message string exactly and the call counts as integers.
  - F2 compares integer values exactly.
  - F4 and the suite chunks compare each test ID's outcome only, never logs or timings.
  - Case-line outputs are compared bitwise per element on same-width unsigned views, after dtype and shape checks.
  - The cost lines are reported, not compared.
- **L10:** results without overflow are held to identity with Builds B and E (F4, F6).
- **L12:** the inherited gate is the suite per test ID. Intended changes (the new test IDs and the rows edits) are
  listed in `INTENDED_CHANGES.json` before the after-run.
- **L14:** n/a. No gain gate.
- **L15:** n/a. No threshold is fitted.
- **L16:** the cheapest pass refuses operands above some smaller bound instead of fixing the arithmetic. It is excluded
  by the forbidden configuration (no refusal of a value at or below INT_MAX beyond rank-0 and dtype) and by F2's
  sample at 2^31 - 2 and `INT_MAX - 16`.
- **L18:** n/a. No owner requirement behind an option.
- **L19:** every bitwise comparison first checks that each side is nonzero and non-constant at full width.
- **L20:** n/a. No parameter is calibrated.
- **L21:** write as if public: no personal names, home paths as `$HOME/...`.
- **L22:** rows use REV1B's recorded operands and NARROW-I1's seeds.
- **L25:** each build runs in its own process; comparisons happen afterwards.
- **L32:** n/a. No bounded buffer is resized.
- **L34:** a Claude seat (Opus 5.5, high effort, Agent tool). The reviewer was Codex, and the confirm review will be
  Codex.
- **L35:** your registrations may fix cases and seeds. They may not remove, narrow or reclassify anything a gate
  covers. If a clause cannot hold as written, stop and report RED.
- **L37:** n/a. No knob is added.
- **L38:** existing tests change only as the rulings allow (NARROW-I1's own files), each listed.
- **L40:** pytest runs with `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/narrowf1_*`.
- **L41:** each mutant names its killing assertion in `MUTANTS.json` before it runs. The marker shows the killing row
  executes the mutated line.
- **L45:** each staged GPU line records `forge-gpu-run`'s exit, the inner `timeout` exit and the log's sha256. Exit 124
  is a timeout, never a pass.
- **L47:** the mutants' expected failures come from this order and REV1B's findings, never from this round's runs.
- **L48:** every GPU line is staged to run as written, through the real `forge-gpu-run`. Before staging, drive each
  line's post-device code on constructed results, and list those steps. No trailing command masks an exit.
- **L55:** for each finding, REV1B's recorded instance is re-shown at F0 by reading. Rank-0 rows on the old builds are
  never run.
- **L56:** (a) a slip in running your own tools goes under Deviations: re-run and continue. (b) An exception in your own
  scripts is repaired at most 3 times, each recorded. The STOP list is exhaustive: a gate FAIL, the disk floors, and a
  clause that cannot hold (L35).
- **L58:** CPU rows run with `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census
    `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests scripts` first.
  - Guard: no CPU row imports a file with a hit.
  - compute-sanitizer is never run.
- **L64:** reads are this worktree, committed files by `git show`, and the consumer roots (grep only). The suite's
  reads are taken from NARROW-I1's observed run (its per-arm mirrors).
- **L65:** leave-and-list for any file you would remove outside `/tmp`.
- **L67:** Build F is under 1 GB on the NVMe. NVMe stop at 25 GB; root stop at 20 GB. The checking component is your
  build and suite driver, before each build and suite run. On a hit it stops cleanly and writes
  `artifacts/narrowf1/STOPPED.txt`.
- **L69:** one reference per operand class:
  - results without overflow -> Builds B and E;
  - refusals -> the rulings' messages;
  - index arithmetic -> the int64 reference model (F2);
  - test outcomes -> Build E per ID.
- **L74:** filter risk off Codex (Claude Opus 5.5 Agent seat). Plain wording: these are engine operand and arithmetic
  fixes and their tests.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L77:** every mutant can fail, and each is run (GPU-only kills as staged lines).
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78 without a device check or the lease. Use it once per staged line. The
  dry-run receipt shows no governor row and no lease record.
- **L79 budget:** every staged line has `--min` at most 480 <= `--max` 540 - margin 30 = 510. Its dry-run JSON shows
  budget >= min.
- **L79 (run time):** each line's `--min` is at least its run time. Basis: NARROW-I1's staged estimates in
  `artifacts/narrowi1/GPU_LINES.json`.
  - Retry on rc 75, 76 or 124: before relaunching, the lead moves the attempt's receipts to
    `artifacts/narrowf1/gpu/<line>.attempt<k>/`, never deleting them.
  - Any other exit is recorded and not retried.
- **L79 (host proof):** before staging, run each step's operand preparation on Build F with the GPU hidden, up to the
  first GPU-only call -> `artifacts/narrowf1/HOST_PROOF.json`. Multi-device or large lines: none (one device, an RTX
  4070 SUPER with 12,282 MiB; R-8's free-memory pre-check carries over).
- **L79 (lease side):** every distinct lease-side path is run from the sealed argv after `forge-gpu-run --`:
  - from the worktree root;
  - under `bwrap --dev-bind / / --dev /dev`, with the NVIDIA device nodes absent;
  - with a host-only `forge-gpu-lease-check` stand-in that refuses when a GPU is visible;
  - with writes redirected by a tmpfs over the sealed output folders.

  The record goes to `artifacts/narrowf1/LEASE_SIDE.json`. Deferred rows: none.
- **L81:** source records: REV1B's report records, per finding, the operands, the line arithmetic and its CPU probe
  outputs (P1 to P6). It ran no device code, so every device-side expectation is a prediction until the lead's lines
  run.
- **L82:** start the census with
  `grep -n "shape().back()\|shape\[nd-1\]\|(lo + hi)\|k0 +\|K == 0" tensor_cuda/src/kernels.cu tensor_cuda/src/bindings.cpp`.
- **L89:** evasion: an entry NARROW-I1 touches that has a rank-0 read or an early return the census misses. Excluded by
  the census over every touched entry, by the F1 rows and by mutants f1 and f6. Control: f6.
- **L90:** roles: product (engine sources), test (NARROW-I1's and the new test files), harness (lab scripts), consumer
  (read-only). Record the count per role.
- **L99:** the rulings rest on these lead readings at `bd6367061`, made before sealing:
  - `bindings.cpp:2055-2056` reads `t.shape().back()` before any rank check;
  - `kernels.cu:2132` computes `int mid = (lo + hi) >> 1`;
  - `kernels.cu:4471` checks only `rank.shape != bulk.shape`, and `kernels.cu:4494-4503` casts rank to bulk's `T`;
  - `kernels.cu:4894` returns `zeros_checked` for `K == 0` before the M and N checks at 4897-4898.

  REV1B's B3 and B4 line arithmetic is the seat's to re-check at F0.
- **L102:** n/a (no generated file or registry depends on the writable files).
- **L103:** each staged GPU line refuses, before the lease, a module whose sha256 differs from its build receipt.
- **L104:** no ratio or fraction bar. Every gate is exact; the cost lines are reported only.
- **L109:** your helpers run as `python3 -B -P` (or `-I`). None shares a standard-library module name.
- **L111:** n/a. No storage design is emulated.
- **L114:** big jobs run in the seat's own `systemd-run --user --scope -p MemoryMax=12G` (Claude seat).
  - GPU side: staged lines set no RLIMIT_AS. The lead runs them in a scope with `MemoryMax=12G` and
    `OOMPolicy=continue`.
  - `GPU_LINES.json` lists each line's expected peak host bytes.
- **L117:** n/a. No gradient.
- **L118:** the consumers of the changed checks: the touched entries' callers in the package, the GRM and GRAPA call
  sites NARROW-I1 confirmed, and the tests that call those entries. Take the census before the after-run.
- **L119:** every write-once path a staged line creates is listed in `GPU_LINES.json`.
- **L125:** NARROW-I1's step script `scripts/narrowi1_gpu_step.py` runs the lease check before importing the engine
  (its `LEASE_SIDE.json`). The copy keeps that order, and its prelude is re-run on the lease side (L79).
- **L127:** Claude seat: your final message is the report. The lead files it at `artifacts/narrowf1/REPORT.md`.
- **L128:** n/a (no arm-swapping runner; builds are out of tree).
- **L164:** floors guard builds and suite runs (jobs over 1 GB). On a miss: wait 20 min in 60-second steps, then STOP.
- **L178:** Required outputs -> grants:
  - Build F: `tensor_cuda/build-narrowf1/` (granted);
  - mutants: `/tmp/narrowf1_mut/` (granted);
  - edited lab files: `scripts/narrowi1_rows.py` and `scripts/narrowi1_models.py` (granted, R-F7, R-F8, N1);
  - tests pinning the changed shape: `test_narrow_i1_models.py` and `test_narrow_i1_refusals.py` (granted, R-F7, R-F8).

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes (read-only git is allowed). NO subagents. No background waits: run everything synchronously, each
  command under an explicit timeout.
- No deletes outside `/tmp`, in the leave-and-list form. Never kill a process you did not start.
- Use `command grep` in scripts (`grep` is a shell function here). Never wrap `command grep` in `timeout`: that returns
  rc 127, which looks like "no match". Use `timeout 60 /usr/bin/grep`, or check the rc.
- **Lean code:**
  - No comment says what a section does or why it is correct.
  - A bare order tag (`// NARROW-F1`) is allowed, on its own line or at the end of a line, never mid-line.
  - Put your CHANGELOG entry in the final report.
- **Prior Art Directive:** annotate each code site and the report. Known prior art:
  - CERT C INT31-C and INT32-C;
  - the overflow-free binary-search midpoint (Bloch, 2006, "Nearly All Binary Searches and Mergesorts are Broken");
  - CUDA's grid-dimension limits (CUDA Programming Guide);
  - mutation testing (DeMillo, Lipton and Sayward, 1978).

  Write "no prior art known to me" where none applies.

## Done

Your final message contains, verbatim:
- F0 to F8, each PASS, FAIL or STAGED;
- per ruling R-F1 to R-F9 and N1: the change and its evidence;
- the census summary;
- the diff summary;
- every module sha256;
- the mutant table;
- each staged GPU line with its dry-run exit;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
