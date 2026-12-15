# NARROW-F2: fix round on REV2 — the blend endpoint's int64 `row0`, and the arithmetic models made exact (implementing round, lab)

Follows:
- `orders/NARROW_F1_REV1B_FIXES.md` (seat receipts `dcd46abbf`);
- the Codex confirm review `artifacts/narrowf1_rev2/REPORT.md` and `findings.json` (REV2, run 20261215T031834Z-1461270,
  filed in the commit before this order's).

ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1`
(branch `narrowi1`, at the commit carrying this order). Edits, builds and CPU runs are AUTHORIZED, limited to:
- **engine:** `tensor_cuda/src/kernels.cu` and `tensor_cuda/src/bindings.cpp`, only R-G1's change;
- **tests:** `tensor_cuda/tests/test_narrow_i1_models.py`, `tensor_cuda/tests/test_narrow_f1_models.py`, and new
  `tensor_cuda/tests/test_narrow_f2_*.py`;
- **models:** `scripts/narrowi1_models.py` and `scripts/narrowf1_models.py` (R-G2 to R-G4, N1);
- **lab files:** new `scripts/narrowf2_*.py`, everything under `artifacts/narrowf2/`, and the build directory
  `tensor_cuda/build-narrowf2/`;
- **on the root disk:** mutant builds only under `/tmp/narrowf2_mut/`, and scratch only under `/tmp/narrowf2_*`. Point
  `TMPDIR` there for every command;
- **logs:** `logs/narrowf2_*`.

**Read-only:**
- every other file here, including NARROW-I1's and NARROW-F1's receipts, builds and staged lines;
- the consumer roots, by grep only: `/mnt/ForgeRealm/GraftRepository/core` and `/mnt/ForgeRealm/GRAPA-Native-LLM`;
- committed files of other branches, by `git show`.

**Off limits:** the production repository, and the worktrees `tensor_fork_apa_wt_s0x`, `tensor_fork_apa_wt_mx7bf1`
and `tensor_fork_apa_wt_eng8h`.

**Searching:** never walk `/`, `/mnt` or `/mnt/Shared` recursively.

**GPU:** you run no GPU work of any kind. You stage and dry-run lines; the lead runs them.

## Why

REV2 confirmed that every REV1B product finding is fixed as ruled. It found one more inherited BLOCKING defect in the
same entries, one MAJOR gap in F1's model fix, two MINOR model weaknesses and one NIT.

- **R2-B1, the blocking defect.** The bounded blend kernels compute `row0 + i_local` and `S - Lq + abs_i + 1` in
  int64 before clamping. A caller-passed `row0` near INT64_MAX overflows, and the valid column is then masked. The
  bindings check `Lq` and `window` but not `row0`.
- **The model findings.** The CPU arithmetic models are the evidence for the paths that cannot fit on the device, so
  their weaknesses are test-validity defects (house rule: a missed bar means the tests are in doubt).

Under the review-loop cost guard, this round is narrow, and its confirm review reads only this round's diff.

## Lead rulings (binding)

- **R-G1 (R2-B1):** the bounded blend entries (`apa_blend_softmax` and `apa_blend_softmax_sink`) saturate `row0` on the
  host before launch, to a range where the kernel's endpoint arithmetic cannot overflow, for example `[-2^33, 2^33]`.
  - Saturation must give exactly the same clamped `hi` and `lo` as exact arithmetic for every `row0`. This holds
    because `S` and `Lq` are at most `INT_MAX`.
  - No new refusal. The kernels' device code is unchanged, so their SASS must be identical to F's.
  - Show the equality with an exact model (Python integers) over a sample that includes INT64_MIN, INT64_MAX, ±2^33
    and their neighbours, `S - Lq` and its neighbours, and REV2's operands.
  - Every consumer call (GRM: `mistral7b_tc.py:283,298` and `gpt_oss20b_tc.py:492`) passes a `row0` inside the
    range, so their results are unchanged. Show this by reading.
- **R-G2 (R2-M1):** every model row checks that its target check is the first refusal for its sampled operand, not
  only D8d's. For the K checks, add rows with `group_size > 1`, so that a mutation replacing `K / group_size` with `K`
  is caught. Exclude impossible inputs (an odd K for int4) with a stated reason, and never count them as reached.
  REV2's three new substitutions must each fail:
  - D8c with K = 4294967295 or 4294967301;
  - D4's checked value replaced by K;
  - D2 returning bulk just before the guard.
- **R-G3 (R2-T1):** the F2 blend model checks each loop's index interval from the actual start and bound expressions
  parsed from the source. An unknown bound is a FAIL, never `S`. Each index must lie in `[0, S)` wherever it
  addresses storage. REV2's substitutions `lo - tid` and `j < lo` must each fail.
- **R-G4 (R2-T2):** the F2 gather model evaluates the update expressions parsed from the source (`lo = mid + 1` and
  `hi = mid`, not literals), and requires the search to converge within the step cap. REV2's substitution
  `lo = mid` must fail.
- **N1 (R2-N1):** the G5 docstring points to the current verdict directory. One fix, and no more.
- **R-G5, identity:**
  - Build G's results are bitwise equal to Build F's for every operand Build F serves without overflow.
  - The kernels' SASS is identical to F's.
  - The GPU lines are re-staged on Build G, because the module hash changes.

## Gates

- **K0:** every REV2 cite is re-found at the base commit, and any cite that moved is recorded.
- **K1 (CPU):** R-G1's exact model passes on Build G's arithmetic and fails on Build F's, at REV2's `row0`.
- **K2 (CPU):** the updated models pass on Build G's source. REV2's in-memory substitutions (R-G2 to R-G4) each make a
  model test fail, recorded per substitution.
- **K3 (CPU):** NARROW-F1's F1 refusal rows (111) pass on Build G. The CPU suite per test ID, F against G, has 0
  differences except new test IDs listed in `INTENDED_CHANGES.json`.
- **K4 (CPU):** per-kernel SASS, F against G, is identical for every kernel. The only host change is the
  saturation, which you show by diff.
- **K5 (GPU, staged):** NARROW-F1's 32 lines re-staged on Build G, with the pins resealed, plus one line that runs
  REV2's `row0` case on Build G and gives the exact model's result. All dry runs exit 78.
- **K6, mutants:** `MUTANTS.json` is written before any mutant runs, with a `NARROWF2 <id>` marker at each mutated
  line and the marker required in the killing row.

  | Mutant | Mutation | Killing row |
  |---|---|---|
  | g1 | saturation dropped | K1 model row at REV2's `row0`, and the K5 line staged |
  | g1b | saturation bound too tight, e.g. ±2^31 | K1 model row at `row0` between 2^31 and the true bound |
  | gm1 to gm6 | REV2's six model substitutions | their K2 rows |

- **K7, scope:** writes only in the writable set; no GPU use; no git writes; nothing deleted outside `/tmp`.

**Registered acceptance:**
- **The seat's part passes when:** K0 to K4, the CPU-killable mutants and K7 pass, and K5 is staged and dry-run clean.
- **The round is ACCEPTED when:** the lead's GPU lines pass in T21a, in place of F1's.
- **Confirm review:** Codex, reading this round's diff only.

## Builds

- **Build F:** `tensor_cuda/build-narrowf1/F/` (`d7bb57d9…`), not rebuilt.
- **Build G:** this round's tree, built with F1's build script copied to `scripts/narrowf2_build.py`, with every changed
  literal listed.
- **Mutant builds:** under `/tmp/narrowf2_mut/<id>/`.
- Each build receipt records the module sha256 and the engine source sha256 map.

## Mechanism & scope

- **Measures:** whether REV2's findings are fixed as ruled, with results bitwise unchanged wherever Build F is defined.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_narrowi1/orders/NARROW_F1_REV1B_FIXES.md`
- **Exercises:** Build G against Build F; the exact `row0` model; the updated models under REV2's substitutions; the F1
  refusal rows; the CPU suite per test ID; the SASS comparison; the staged GPU lines.
- **Does not cover:**
  - entries NARROW-I1 does not touch;
  - the int64 counters' speed (F1's cost lines);
  - promotion.
- **Required evidence:**
  - the diff;
  - build receipts;
  - K0 to K4 results;
  - `MUTANTS.json` and `MUTANT_RESULTS.json`;
  - the staged lines with dry-run exits.
- **Operand census:** every caller of the two bounded blend entries, in the package and in the consumer roots, with the
  `row0` each passes.
- **Baseline isolation:** Build F is the reference for K1, K3 and K4. Production is read-only.
- **Forbidden configuration:**
  - any change to a result Build F gives without overflow;
  - any new refusal;
  - any device-code change;
  - edits outside the writable set;
  - git writes;
  - deleting anything yourself outside `/tmp`.

## Machine rules

- **CPU:** run CPU-heavy work at `nice -n 19` until about 07:00 on 12-15, and run at most one CPU-busy process of
  yours at a time.
  - Builds, suite runs and every job over 1 GB run in their own scope:
    `systemd-run --user --scope -p MemoryMax=12G -p OOMPolicy=continue -p CPUWeight=50 ...`.
  - Start one only when `MemAvailable` is at or above 12 GB.
  - Another seat (ENG8-H) is building at the same time.
- **Time:** every command runs under 30 minutes, except builds (under 60) and the CPU suite (under 90; split it if it
  runs longer). The round's ceiling is 6 hours of wall time.
- **Disk:**
  - `/mnt/ForgeRealm` had about 39 GB free at sealing. Stop below 25 GB free there.
  - Mutant builds go on the root disk. Stop below 20 GB free there.
  - `/tmp/narrowi1_*` and `/tmp/narrowf1_*` are not yours: leave them, except that you may read F1's suite mirrors.
- **GPU:** you run no GPU work of any kind.
  - Never run a GPU step directly, never run `compute-sanitizer`, and never remove or override `CUDA_VISIBLE_DEVICES`
    (use `99` to hide the GPU).
  - Stage lines in `artifacts/narrowf2/GPU_LINES.json` in F1's form, as
    `forge-gpu-run --min <at most 480> --max 540 --label narrowf2-<line> -- timeout <at most 500>s ...`.
  - Each step script runs `forge-gpu-lease-check --require-held` before it imports the engine, and refuses a module
    whose sha256 differs from its receipt.
  - Each line writes under `artifacts/narrowf2/gpu/<line>/` and refuses to start if that directory exists.

## Registration checklist (order-lint)

- **L01:** the instruments are python3 3.12.3, gcc 13.3.0, nvcc 12.6.85, cmake 3.28.3, cuobjdump and `forge-gpu-run`.
  Run each with `--version` first (`forge-gpu-run` with `--status` and `FORGE_GPU_RUN_LOG` in scratch).
- **L02:** every GPU line carries an explicit `--min`, and its smoke is its dry run (exit 78).
- **L03:** n/a. No share is gated.
- **L04:** no fallback is added.
- **L07:** n/a. No prediction is registered beyond REV2's readings.
- **L08:** F1's build, suite, GPU line, step and SASS scripts are copied to `scripts/narrowf2_*.py`, with every
  changed literal listed. The models files are edited in place under R-G2 to R-G4, and each edit is listed.
- **L09:** clock files none: no gate compares a file carrying clock fields; every compared file is compared whole.
  - K1 compares integers exactly.
  - K2 records each substitution's test outcome.
  - K3 compares each refusal message exactly and each test ID's outcome only.
  - line 53: "SASS must be identical to F's". The instruction text per kernel (cuobjdump) is compared after normalising
    build-keyed internal names, as F1's `SASS_E_F.json` did; every other token is compared.
  - line 74: "The kernels' SASS is identical to F's". Same rule as line 53.
  - line 85: K4's per-kernel SASS comparison. Same rule as line 53.
  - line 118: the SASS comparison named under Exercises. Same rule as line 53.
- **L10:** results without overflow are held to identity with Build F (K3, K4, K5).
- **L12:** the inherited gate is the suite per test ID. Intended changes (new test IDs and the models' tests) are listed
  in `INTENDED_CHANGES.json` before the after-run.
- **L14:** n/a.
- **L15:** n/a.
- **L16:** the cheapest pass is a refusal of extreme `row0`. The forbidden configuration (no new refusal) and K1's
  requirement of equality at INT64_MAX exclude it.
- **L18:** n/a.
- **L19:** bitwise comparisons first check each side is nonzero and non-constant.
- **L20:** n/a.
- **L21:** write as if public.
- **L22:** the rows use REV2's recorded operands.
- **L25:** each build runs in its own process.
- **L32:** n/a.
- **L34:** a Claude seat (Opus 5.5, high effort, Agent tool). The confirm review is Codex.
- **L35:** your registrations may fix cases and seeds. They may not remove, narrow or reclassify anything a gate covers.
- **L37:** n/a.
- **L38:** existing tests change only as R-G2 to R-G4 allow, and each change is listed.
- **L40:** pytest runs with `-p no:cacheprovider`, `--basetemp` and `TMPDIR` under `/tmp/narrowf2_*`.
- **L41:** each mutant names its killing assertion in `MUTANTS.json`, and the marker shows execution.
- **L45:** each staged line records the `forge-gpu-run` exit, the inner `timeout` exit and the log's sha256. Exit 124 is
  a timeout, never a pass.
- **L47:** the mutants' expected failures come from this order and REV2.
- **L48:** the lines are staged to run as written. Their post-device code is driven on constructed results first.
- **L55:** REV2's instances are re-shown at K0 and K1.
- **L56:**
  - (a) Slips go under Deviations.
  - (b) At most 3 repairs to your own scripts, each recorded.
  - The STOP list is exhaustive: a gate FAIL, the disk floors, a clause that cannot hold (L35).
- **L58:** CPU rows run with `CUDA_VISIBLE_DEVICES=99`.
  - CUDA_VISIBLE_DEVICES overrides: take the census
    `grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests scripts` first.
  - Guard: no CPU row imports a file with a hit.
  - compute-sanitizer is never run.
- **L64:** reads are this worktree, committed files by `git show`, and the consumer roots by grep.
- **L65:** leave-and-list for any file you would remove outside `/tmp`.
- **L67:** Build G is under 1 GB. The NVMe stop is 25 GB and the root stop is 20 GB. Your build driver checks before
  each build and writes `artifacts/narrowf2/STOPPED.txt` on a hit.
- **L69:** one reference per operand class:
  - results without overflow -> Build F;
  - endpoint arithmetic -> the exact integer model;
  - model validity -> REV2's substitutions.
- **L74:** filter risk off Codex (Claude Opus 5.5 Agent seat). Plain wording: engine arithmetic and model fixes.
- **L76:** the lead writes nothing in the writable set while the seat runs.
- **L77:** every mutant can fail, and each is run.
- **L79:** `FORGE_GPU_DRY_RUN=1` returns 78. Use it once per staged line.
- **L79 budget:** every line's `--min` is at most 480, which is at most `--max` 540 minus margin 30 = 510.
- **L79 (run time):** the basis is F1's staged estimates.
  - On rc 75, 76 or 124, the lead moves the attempt's receipts to `artifacts/narrowf2/gpu/<line>.attempt<k>/` and
    retries, never deleting them.
  - Any other exit is recorded and not retried.
- **L79 (host proof):** run each step's preparation on Build G with the GPU hidden, up to the first GPU-only call ->
  `artifacts/narrowf2/HOST_PROOF.json`. One device; R-8's free-memory check carries over.
- **L79 (lease side):** each distinct lease-side path runs under
  `bwrap --dev-bind / / --dev /dev`, with the NVIDIA nodes absent and a host-only `forge-gpu-lease-check` stand-in
  -> `artifacts/narrowf2/LEASE_SIDE.json`.
- **L81:** source records: REV2's report records the operands, the line arithmetic and its CPU probes (P1 to P6). It
  ran no device code.
- **L82:** the census starts with
  `grep -n "row0" tensor_cuda/src/kernels.cu tensor_cuda/src/bindings.cpp tensor_cuda/tensor_cuda/*.py`.
- **L89:** evasion: a bounded blend caller that passes `row0` through another entry. Excluded by the census over the
  package and the consumers. Control: g1.
- **L90:** roles:
  - product: kernels.cu and bindings.cpp;
  - test: the models' tests;
  - harness: the scripts;
  - consumer: read-only.
- **L99:** the rulings rest on lead readings at the base commit:
  - `kernels.cu:4397-4400` and `4537-4540` compute `row0 + i_local` and `S - Lq + abs_i + 1` in int64 before
    clamping;
  - the binding checks `Lq` and `window` only.

  The first seat check is K0.
- **L102:** n/a (no generated file depends on the writable files).
- **L103:** each staged line refuses a module whose sha256 differs from its receipt.
- **L104:** no ratio bar.
- **L109:** helpers run as `python3 -B -P`.
- **L111:** n/a.
- **L114:** big jobs run in the seat's own scope (Claude seat). The lead runs GPU lines with `MemoryMax=12G` and
  `OOMPolicy=continue`.
- **L117:** n/a.
- **L118:** the consumers of the changed entries come from the census, taken before the after-run.
- **L119:** write-once paths are listed in `GPU_LINES.json`.
- **L124:** n/a (no exact pass count is registered; K3 compares outcomes per test ID).
- **L125:** F1's step script keeps the lease check before the engine import. Its copy is re-run on the lease side.
- **L127:** Claude seat: the final message is the report. The lead files it at `artifacts/narrowf2/REPORT.md`.
- **L128:** n/a.
- **L164:** floors guard builds and suite runs. On a miss, wait 20 min in 60 s steps, then STOP.
- **L178:** Required outputs -> grants:
  - Build G -> `tensor_cuda/build-narrowf2/`, granted;
  - mutants -> `/tmp/narrowf2_mut/`, granted;
  - edited models -> granted under R-G2 to R-G4;
  - tests that pin the changed shape -> `test_narrow_i1_models.py` and `test_narrow_f1_models.py`, granted.

## Rules

- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes. NO subagents. No background waits: run every command synchronously under an explicit timeout.
- No deletes outside `/tmp`. Never kill a process you did not start.
- In scripts, use `timeout N /usr/bin/grep`. Never put `timeout` in front of `command grep`: it exits 127, which reads
  as "no match".
- **Lean code:** no comment that says what a section does or why. A bare order tag (`// NARROW-F2`) is allowed, never in
  mid-line. Put your CHANGELOG entry in the final report.
- **Prior Art Directive:**
  - CERT C INT32-C;
  - saturating arithmetic (C23 `ckd_*` and compiler overflow builtins);
  - mutation testing (DeMillo, Lipton and Sayward, 1978).

  Write "no prior art known to me" where none applies.

## Done

Your final message contains, verbatim:
- K0 to K7, each PASS, FAIL or STAGED;
- per ruling R-G1 to R-G5 and N1: the change and its evidence;
- the `row0` census;
- the diff summary;
- every module sha256;
- the mutant table;
- each staged line with its dry-run exit;
- the CHANGELOG entry;
- the deviations;
- every file written;
- a "Prior art" heading.
