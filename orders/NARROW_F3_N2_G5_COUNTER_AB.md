# NARROW-F3: the n2 GPU case, the G5 (ii) evaluation, and a sealed A/B of the blend counters (implementing round, lab)

Follows:
- `orders/NARROW_F2_REV2_FIXES.md` (seat receipts `913705aff`);
- NARROW-F2's GPU results in T21a (`3d5f1472e`): 32 of 33 lines passed, the GPU suite per ID B = G over 6,193 IDs, and
  line n2 failed on a harness defect;
- the lead's closing ruling on the model findings (ledger `0db594976`).

ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1`
(branch `narrowi1`, at the commit carrying this order). Edits, builds and CPU runs are AUTHORIZED, limited to:
- **the engine:** `tensor_cuda/src/kernels.cu`, only arm U's change below, and only in the two blend kernels;
- **models and tests:** `scripts/narrowi1_models.py` (the N1 path only), and new `tensor_cuda/tests/test_narrow_f3_*.py`;
- **lab files:** new `scripts/narrowf3_*.py`, everything under `artifacts/narrowf3/`, and the build directory
  `tensor_cuda/build-narrowf3/`;
- **on the root disk:** mutant builds only under `/tmp/narrowf3_mut/`, and scratch only under `/tmp/narrowf3_*`. Point
  `TMPDIR` there for every command. Keep the root disk above 48 GB free (System-Claude's request until 15:00 today);
- **logs:** `logs/narrowf3_*`.

**Read-only:** every other file here, including NARROW-F2's scripts, receipts and GPU results under
`artifacts/narrowf2/`, and its builds. Also read-only: committed files of other branches, by `git show`.

**Off limits:** the production repository, and the worktrees `tensor_fork_apa_wt_s0x`, `tensor_fork_apa_wt_mx7bf1` and
`tensor_fork_apa_wt_eng8h`.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively.

**GPU:** you run no GPU work. You stage and dry-run lines; the lead runs them in GRM's T21b block.

## Why

Three items are left on the NARROW lane after T21a.

1. **The n2 line ran nothing.** NARROW-F2's GPU case file `scripts/narrowf2_gpu_cases.py` has no case for line `n2`.
   Both arms recorded no call, and the verdict raised on the empty record. The GPU kill of NARROW-I1's mutant n2 (an S
   refusal placed after the output allocation) is therefore still unshown.
2. **G5 (ii) has never been evaluated.** NARROW-I1's model reads `artifacts/narrowf1/gpu`, but the results now exist
   under `artifacts/narrowf2/gpu`.
3. **The int64 blend counters cost speed.** NARROW-F1's int64 column counters (R-F3) are measured in T21a's report-only
   cost lines. Against Build E, the float32 blend kernels run 1.09-1.25x slower, bf16 1.06-1.13x, and fp16 about
   1.0-1.07x. These kernels are on GRM's decode path. The F1 seat named an overflow-free alternative, an unsigned 32-bit
   counter. A measurement can settle which form to keep, so it is a sealed A/B.

## Lead rulings (binding)

- **R-L1 (the n2 case):** add the n2 GPU case in a copy `scripts/narrowf3_gpu_cases.py`.
  - Operands: device bulk and rank of `[1, 2^31]` as the line's description registers.
  - Expected: Build G refuses D2 with 0 allocation calls; mutant n2 makes at least one allocation call and prints its
    marker.
  - Before staging, a host check must fail on any line name that has no case. Run it over every staged line (L48).
  - Re-stage n2 as one line for T21b.
- **R-L2 (G5 (ii)):** point NARROW-I1's model at the GPU results that exist, `artifacts/narrowf2/gpu`, through the N1
  path in `narrowi1_models.py`.
  - Evaluate G5 (ii) once and record it per case.
  - The registered predictions stand. A case whose B effect differs from its prediction is recorded "not reproduced",
    with the observed effect. T21a already shows this for d6b and d7: zero, where unwritten was predicted.
  - Do not edit a prediction after seeing the result.
- **R-L3 (the A/B, sealed here):**
  - **Arms.** Arm G is the current int64 counters. Arm U replaces the 12 blend loop counters with unsigned 32-bit
    counters, with the bounds compared in a type where the comparison is exact.
    - The int4/intn tile counters stay int64. Their cost was 0.92-0.99x.
    - Arm U must pass every correctness gate below before the speed comparison counts.
  - **Correctness for U, every one required:**
    - the K1-style exact model over U's index expressions shows no wrap and the same visited set as exact arithmetic
      for every S up to INT_MAX and every reachable lo/hi;
    - NARROW-F2's models still pass;
    - F1's 111 refusal rows pass;
    - the CPU suite per test ID matches G;
    - SASS differs from G only in the blend kernels.
  - **Speed, staged for T21b.** A cost line runs B, E, G and U interleaved in one process order per repeat, with at
    least 7 repeats, on the 15 cells of T21a's `cost_blend` (3 dtypes, 5 shapes).
  - **Decision rule, sealed before any run:**
    - U is adopted if it passes every correctness gate, and if, over the 15 cells, the median of U/E is at most 1.03
      and the median of U/G is below 0.97.
    - Otherwise G stays.
    - If U is adopted, its GPU identity and suite lines (staged below) must also pass before U replaces G. If they do
      not, G stays.
  - The lead applies the rule to the receipts. The seat stages; it does not decide.
- **R-L4:** with U and with G, results are bitwise equal to Build F2's (G) for every operand Build F2 serves without
  overflow.

## Gates

- **L0:** every cite above is re-found at the base commit.
- **L1 (CPU):** the n2 case is built, and the host proof reaches the first CUDA call with both arms' operands. A host
  check fails on any staged line without a case.
- **L2 (CPU):** G5 (ii) evaluated per case against `artifacts/narrowf2/gpu`, recorded in
  `artifacts/narrowf3/G5_II.json`.
- **L3 (CPU, arm U):** U's correctness gates under R-L3. Exact model; F2's models; the 111 refusal rows; the CPU suite
  per test ID G against U; SASS G against U (only the blend kernels differ).
- **L4 (GPU, staged):**
  - **n2:** the line that was not run, re-staged.
  - **cost_ab:** B, E, G and U interleaved, 15 cells, at least 7 repeats, report only, with the rule applied by the
    lead.
  - **Conditional on adoption:** U's identity lines — row0 on U, d12 on U, and the bounded-blend case lines F2 ran —
    plus 10 GPU suite chunks on U against F2's `gpu_G` series. These run only if the cost rule adopts U.
  - All dry runs exit 78.
- **L5, mutants:** `MUTANTS.json` is written before any mutant runs, with a `NARROWF3 <id>` marker at each mutated line
  and the marker required in the killing row.

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | u1 | U's counter is signed 32-bit again | the L3 exact model at S = INT_MAX |
  | u2 | U's bound compared with signed/unsigned mixing | the L3 exact model at lo = 0, hi = S |
  | nc | a staged line with no case | the L1 host check |

- **L6, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`.

**Registered acceptance:**
- **The seat's part passes when:** L0 to L3, the CPU mutants and L6 pass, and L4 is staged and dry-run clean.
- **The lead:** runs n2 and cost_ab in T21b, applies R-L3's rule, and runs U's identity and suite lines only if U is
  adopted.
- **Review:** a narrow Codex confirm of this round's diff follows.

## Builds

- **Build F2 (G):** `tensor_cuda/build-narrowf2/G/` (`56ce6349…`), not rebuilt.
- **Build E:** `tensor_cuda/build-narrowi1/E/` (`f58503bb…`), not rebuilt.
- **Build B:** `tensor_cuda/build-narrowi1/B/` (`fdc883d2…`), not rebuilt.
- **Build U:** this round's tree with arm U's change, built with F2's build script copied to `scripts/narrowf3_build.py`,
  every changed literal listed.
- **Mutant builds:** under `/tmp/narrowf3_mut/<id>/`.
- Each receipt records the module sha256 and the source sha256 map.

## Mechanism & scope

- **Measures:**
  - whether the n2 GPU kill is staged correctly;
  - G5 (ii)'s result on the existing GPU results;
  - whether the unsigned counter is correct and recovers the int64 counters' speed cost, under a sealed rule.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1/orders/NARROW_F2_REV2_FIXES.md`
- **Exercises:**
  - Build U against Builds F2 (G), E and B;
  - the exact model;
  - the refusal rows;
  - the CPU suite per test ID;
  - SASS;
  - the staged n2, cost_ab and conditional U lines.
- **Does not cover:**
  - entries NARROW-I1 does not touch;
  - the int4/intn counters;
  - the GEMM-attention `row0` successor;
  - the lab model limitations (closed by the lead);
  - promotion.
- **Required evidence:**
  - the diff;
  - build receipts;
  - L0 to L3 results;
  - `G5_II.json`;
  - `MUTANTS.json` and `MUTANT_RESULTS.json`;
  - the staged lines with dry-run exits;
  - R-L3's rule written into `GPU_LINES.json` as data.
- **Operand census:** the callers of the two blend entries, as F2's census. U changes no caller-visible result.
- **Baseline isolation:** Build F2 (G) is the reference for L3 and R-L4. Builds E and B are the speed references.
- **Forbidden configuration:**
  - any change to a result F2 gives;
  - any new refusal;
  - changing a registered G5 (ii) prediction;
  - deciding the A/B in the seat;
  - edits outside the writable set;
  - git writes;
  - deleting anything yourself outside `/tmp`.

## Machine rules

- **CPU:** run at `nice -n 19` until 07:00 today, with at most one CPU-busy process of yours at a time.
  - Builds, suite runs and every job over 1 GB run in their own scope:
    `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 ...`.
  - Start one only when `MemAvailable` is at or above 12 GB.
- **Time:** every command runs under 30 minutes, except builds (under 60) and the CPU suite (under 90). The round's
  ceiling is 6 hours of wall time.
- **Disk:**
  - Stop below 25 GB free on `/mnt/ForgeRealm`.
  - Keep `/` above 48 GB, per System-Claude's request. Reuse `/tmp/narrowf2_suite` for the G mirror instead of building
    another; add only a U mirror.
- **GPU:** you run no GPU work.
  - Never run a GPU step directly, never run `compute-sanitizer`, and never remove or override `CUDA_VISIBLE_DEVICES`
    (use `99` to hide the GPU).
  - Stage the lines in `artifacts/narrowf3/GPU_LINES.json` in F2's form,
    `forge-gpu-run --min <at most 480> --max 540 --label narrowf3-<line> -- timeout <at most 500>s ...`.
  - Each step script runs `forge-gpu-lease-check --require-held` before it imports the engine, and refuses a module
    whose sha256 differs from its receipt.
  - Each line writes under `artifacts/narrowf3/gpu/<line>/` and refuses to start if that directory exists.

## Registration checklist (order-lint)

- **L01:** the instruments are python3 3.12.3, gcc 13.3.0, nvcc 12.6.85, cmake 3.28.3, cuobjdump and `forge-gpu-run`. Run
  each with `--version` first (`forge-gpu-run` with `--status` and `FORGE_GPU_RUN_LOG` in scratch).
- **L02:** every GPU line has an explicit `--min`, and its smoke is the dry run (exit 78).
- **L03:** n/a.
- **L04:** no fallback is added.
- **L07:** the A/B rule (R-L3) is sealed in this order, before any run. U's predicted cost is not registered; the rule
  reads the measurement.
- **L08:** F2's build, GPU line, step, cases, verdict, suite and host-proof scripts are copied to
  `scripts/narrowf3_*.py`, with every changed literal listed. `narrowi1_models.py`'s N1 path edit is listed.
- **L09:** clock files none: no gate compares a file carrying clock fields.
  - L3's exact model compares integers exactly.
  - L3's suite compares each test ID's outcome only.
  - L3's SASS compare uses F2's normalisation of build-keyed names.
  - The cost line's timings are compared only by R-L3's sealed medians, never bitwise.
  - line 56: "recorded \"not reproduced\"". The G5 (ii) comparison is the observed B effect class against the
    registered predicted class, compared exactly per case.
  - line 70: "SASS differs from G only in the blend kernels". Per-kernel instruction text, compared after F2's
    normalisation of build-keyed names; every other token is compared.
  - line 91: the same SASS rule as line 70. The suite is compared per test ID outcome only.
  - line 138: "SASS". The same rule as line 70.
  - line 327: the G5 (ii) table in the Done list. The same comparison as line 56.
- **L10:** results are held to identity with Build F2 (L3, R-L4).
- **L12:** the inherited gate is the suite per test ID; no existing test changes. The new test IDs are listed in
  `INTENDED_CHANGES.json` before the after-run.
- **L14:** R-L3 is the gain gate. Medians are over the 15 registered cells. Each cell's value is the median of at least
  7 interleaved repeats. The thresholds are 1.03 (U/E) and 0.97 (U/G).
- **L15:** the thresholds are set here from T21a's noise: fp16 G/E reads 0.995-1.073 on code with no change in those
  paths. They are not fitted afterwards.
- **L16:** the cheapest pass is a U that is fast because it skips work. It is excluded by L3's exact model (same visited
  set) and by the U identity and suite lines, which must pass before adoption.
- **L18:** n/a.
- **L19:** bitwise comparisons first check each side is nonzero and non-constant.
- **L20:** n/a (no calibration).
- **L21:** write as if public.
- **L22:** the cost cells are T21a's registered `cost_blend` cells, unchanged.
- **L25:** each build runs in its own process. Cost arms are interleaved per repeat, in one fixed order recorded in the
  receipt.
- **L32:** n/a.
- **L34:** a Claude seat (Opus 5.5, high effort, Agent tool). The confirm review is Codex.
- **L35:** your registrations may fix cases and seeds; they may not narrow or reclassify anything a gate covers.
- **L37:** n/a (no knob; the A/B picks one code form).
- **L38:** no existing test changes.
- **L40:** pytest runs with `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/narrowf3_*`.
- **L41:** each mutant names its killing assertion in `MUTANTS.json`; the marker shows it executes.
- **L45:** each staged line records the forge exit, the inner timeout exit and the log sha256. Exit 124 is a timeout,
  never a pass.
- **L47:** the mutants' expected failures come from this order.
- **L48:** lines are staged to run as written. Their post-device code is driven on constructed results first. A static
  check fails any staged line with no case (R-L1).
- **L55:** the n2 instance (no case, empty calls) is re-shown at L0 from `artifacts/narrowf2/gpu/n2/`.
- **L56:**
  - (a) Slips go under Deviations.
  - (b) At most 3 repairs to your own scripts.
  - The STOP list is exhaustive: a gate FAIL, the disk floors, a clause that cannot hold.
- **L58:** CPU runs use `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census
    `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests scripts` first.
  - Guard: no CPU row imports a file with a hit.
  - compute-sanitizer is never run.
- **L64:** reads are this worktree and committed files by `git show`. G5 (ii) reads the committed
  `artifacts/narrowf2/gpu` results.
- **L65:** leave-and-list for any file you would remove outside `/tmp`.
- **L67:** Build U is under 1 GB. NVMe stop at 25 GB; root stop at 48 GB (System-Claude's request). Your build driver
  checks before each build and writes `artifacts/narrowf3/STOPPED.txt` on a hit.
- **L69:** one reference per operand class:
  - results -> Build F2 (G);
  - speed -> Build E (pre-int64) and G;
  - index arithmetic -> the exact model.
- **L74:** filter risk off Codex (Claude Opus 5.5 Agent seat). Plain wording: engine counter form and GPU harness
  case.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L77:** every mutant can fail, and each is run.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78; use it once per staged line.
- **L79 budget:** every line's `--min` is at most 480, and at most `--max` 540 minus margin 30 = 510.
- **L79 (run time):** the basis is T21a's measured line times (`artifacts/narrowf2/gpu/*/VERDICT.json` "seconds").
  - On rc 75, 76 or 124, the lead moves the line's receipts to `artifacts/narrowf3/gpu/<line>.attempt<k>/` (never
    deleting them) and retries.
  - Any other exit is recorded.
- **L79 (host proof):** run each step's preparation on Build U with the GPU hidden, up to the first GPU-only call ->
  `artifacts/narrowf3/HOST_PROOF.json`. One device.
- **L79 (lease side):** each distinct lease-side path runs under `bwrap --dev-bind / / --dev /dev` with the NVIDIA nodes
  absent and the host-only `forge-gpu-lease-check` stand-in -> `artifacts/narrowf3/LEASE_SIDE.json`.
- **L81:** source records: T21a's receipts record per line the arms' outputs, call counts, B effects and cost medians.
  n2 recorded no call.
- **L82:** the census starts with `grep -n "int64_t j" tensor_cuda/src/kernels.cu` (F1's widened loops) and the `n2`
  line entries in `artifacts/narrowf2/GPU_LINES.json`.
- **L89:** evasion: a blend loop left int64, or changed outside the 12. Excluded by L3's SASS (only the blend kernels
  differ) and the per-loop census. Control: u1.
- **L90:** roles:
  - product: `kernels.cu`, arm U only;
  - test: the new F3 tests;
  - harness: the scripts;
  - consumer: none written.
- **L99:** the rulings rest on lead readings of the committed T21a receipts at `3d5f1472e`:
  - the n2 line folder has `calls: []` for both arms;
  - `narrowf2_gpu_cases.prepare` has no `n2` branch;
  - the cost medians listed in Why come from `artifacts/narrowf2/gpu/cost_blend/{B,E,G}.json`.

  The first seat check is L0.
- **L102:** n/a.
- **L103:** each staged line refuses a module whose sha256 differs from its receipt.
- **L104:** the ratio bars are R-L3's medians, defined there, and pass/fail is applied by the lead.
- **L109:** helpers run as `python3 -B -P`.
- **L111:** n/a.
- **L114:** Claude seat: big jobs run in the seat's own `systemd-run --user --scope -p MemoryMax=12G`. L114 GPU: no
  RLIMIT_AS; lead scope MemoryMax=12G; peak host bytes per line are listed in `GPU_LINES.json`.
- **L117:** n/a.
- **L118:** the consumers of the blend entries are as F2's census: GRM `mistral7b_tc.py:283,298` and
  `gpt_oss20b_tc.py:492`.
- **L119:** write-once paths are listed in `GPU_LINES.json`.
- **L124:** n/a (no exact pass count; the suite compares per ID).
- **L125:** F2's step script keeps the lease check before the engine import. Its copy is re-run on the lease side.
- **L127:** Claude seat: the final message is the report. The lead files it at `artifacts/narrowf3/REPORT.md`.
- **L128:** n/a.
- **L164:** floors guard builds and suite runs. On a miss, wait 20 min in 60 s steps, then STOP.
- **L178:** Required outputs -> grants:
  - Build U -> `tensor_cuda/build-narrowf3/`, granted;
  - mutants -> `/tmp/narrowf3_mut/`, granted;
  - the N1 path edit -> `scripts/narrowi1_models.py`, granted;
  - tests pinning the changed shape: none (no existing test changes).
- **L186:** n/a (no test outcome changes: arm U keeps every result, and no test is rebased).

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes. NO subagents. No background waits: run each command synchronously under an explicit timeout.
- No deletes outside `/tmp`. Never kill a process you did not start.
- In scripts, use `timeout N /usr/bin/grep`, never `timeout` before `command grep`.
- **Lean code:** no comment says what or why. A bare order tag (`// NARROW-F3`) is allowed, never mid-line. Put your
  CHANGELOG entry in the final report.
- **Prior Art Directive:** CERT C INT31-C/INT32-C; unsigned loop counters (CUDA C++ Best Practices Guide, "Loop counters
  signed vs. unsigned"); mutation testing (DeMillo, Lipton and Sayward, 1978). Write "no prior art known to me" where
  none applies.

## Done

Your final message contains, verbatim:
- L0 to L6, each PASS, FAIL or STAGED;
- per ruling R-L1 to R-L4: the change and its evidence;
- the G5 (ii) table, per case: predicted effect, observed effect, reproduced or not;
- arm U's diff and its correctness evidence;
- every module sha256;
- the mutant table;
- each staged line with its dry-run exit, and the conditional lines marked as conditional;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
