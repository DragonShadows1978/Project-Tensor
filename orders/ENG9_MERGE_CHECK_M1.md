# ENG9-M1: merge check of the ENG9 promotion assembly eng9prom (a587cbb98): build P, CPU suites per test ID for arms P and BF against expectations from the lanes, staged GPU lines (Claude seat; no product or test edits)

Follows: the three accepted lab lanes and the assembly built from them.
- **eng9c** `66a3fc54e` carries ENG9-A's product through ENG9A-F1 (`761f71418`) and ENG9-C through ENG9C-F1
  (`3d22ee1fe`, GPU receipts `258df1b54`). ENG9C-REV2 is clean (`66a3fc54e`). Build D: module `712f7e11…`, in
  `tensor_cuda/build-eng9c-f1/D/module/`.
- **eng9a** `fe81934e0`: the ENG9A-REV2 report, clean, on top of `761f71418`.
- **eng9b** `bbb556f72`: ENG9-B through ENG9B-F1 (`d95500a93`; GBF8 GPU PASS `102078483`), and ENG9B-REV2 is clean.
  Engine E: module `2c362061…`, built for `c89d32bf4`, in the eng9b worktree's `tensor_cuda/build-eng9b/E/pkg/`.
  tc_signal SF: module `b8f39587…`, in the eng9b worktree's `tc_signal/build-eng9b-f1/SF/pkg/`.
- **Assembly** on branch `eng9prom` (this worktree):
  - `25d4e75b0` merges eng9a into eng9c;
  - `a587cbb98` merges eng9b;
  - both merged without conflicts.
- Production main `6f23891f7` is an ancestor of all three lanes and has not moved.

No build of the assembly's engine has been made or tested. Each lane's gates ran on its own tree. This order checks the
merged engine and suite before the promotion is asked for.

ID reuse: ENG9-M1 is the merge check of the ENG9 assembly, not a fix round.

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9c`
(branch `eng9prom`), limited to:
- new `scripts/eng9m1_*` files (copies of the tools named below with literals changed, and one new classifier);
- `artifacts/eng9m1/` (new) and `logs/eng9m1_*`;
- `tensor_cuda/build-eng9m1/`;
- scratch under `/mnt/ForgeRealm/tmp/eng9m1_*` and `/tmp/eng9m1s_*`.
Point `TMPDIR` at the scratch. Edits, builds and dry runs there are AUTHORIZED. **No product or test file changes. No
GPU.**

**Read-only:**
- every other file here, including every lane receipt (`artifacts/eng9a*/`, `artifacts/eng9b*/`, `artifacts/eng9c*/`);
- the eng9b worktree `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b`, read
  only for Build E and Build SF;
- the production repository (read-only git) and production's installed engine file.
Never walk `/`, `/mnt` or `/mnt/Shared` recursively.

## Preflight

- creates: /tmp/eng9m1s_scratch/

## Why

Git merged the lanes without a conflict, and no source file is changed by both sides:
- ENG9-A and ENG9-C change `autograd.h`, `autograd.cpp`, `ops.cpp` and `bindings.cpp`;
- ENG9-B changes `gemm_apa.cu`, `nn.py` and tc_signal.
They still meet at run time. ENG9-A and ENG9-C change what every backward accumulates and when it refuses. tc_signal's
tests and ENG9-B's rows run on that engine; ENG9-B's lane ran them on engine E, which has neither change. ENG9-B's
recorded CPU series cover 3,452 IDs of the suite, so a fresh full run of ENG9-B's tip is the reference for its side.

## Test-file ownership (lead census, re-checked in M0)

Every test file that differs between `6f23891f7` and the assembly equals, byte for byte, one lane tip's copy:
- **A+C** (eng9c `66a3fc54e`; the eng9a files also equal eng9a `fe81934e0`): `tensor_cuda/tests/test_eng8h_host_guard.py`,
  `test_eng9a_autograd_state.py`, `test_eng9a_f1_snapshot.py`, `test_eng9a_f1_verdict_import.py`,
  `test_eng9a_verdict_import.py`, `test_eng9c_saved_revision.py`, `test_eng9c_verdict_import.py`.
- **B** (eng9b `bbb556f72`): `tc_signal/tests/test_eng9b_exit.py`, `tc_signal/tests/test_eng9b_f1_exit.py`,
  `tensor_cuda/tests/int4_cases.py`, `int4_reference.py`, `test_apa_sp4g_a3.py` to `test_apa_sp4g_a6.py`,
  `test_eng9b_f1_verdict_import.py`, `test_eng9b_row0.py`, `test_eng9b_verdict_import.py`, `test_int4_linear.py`,
  `test_int4_reference_cpu.py`.

## Arms

- **P:** a `git archive` export of `a587cbb98`. Its engine is built new (M1). Its tc_signal module is Build SF, reused:
  tc_signal links no engine code (`tc_signal/CMakeLists.txt:2`, `:62`), and its sources equal `d95500a93`'s.
- **BF:** a `git archive` export of `bbb556f72`, with engine E and tc_signal SF reused. E's engine sources equal
  `bbb556f72`'s, and so do SF's tc_signal sources.
- **D:** recorded only. `artifacts/eng9c_f1/suite/cpu99_D`, `cpuempty_D` and `gpu_D` (Build D, export of `143c34475` plus
  ENG9C-F1's sources; equal to `66a3fc54e` on every engine path).
- **B0:** recorded only, for the tc_signal GPU lane: `artifacts/eng9b_f1/suite/gpu_tcs_F` (engine E, tc_signal SF).
- **Every suite tree, basetemp and TMPDIR of this order sits under `/mnt/ForgeRealm/tmp/`**, the filesystem of the
  recorded D, BF-side and B0 series (ENG9C-F1's lead note: one failure's git text depends on the tree's filesystem).

## Checks

- **M0, premises.**
  - `HEAD` is this order's commit (its parent chain reaches `a587cbb98`), and `git diff --quiet a587cbb98 HEAD --
    ':!orders'` exits 0. `git status --porcelain --untracked-files=no` is empty before you write anything.
  - Record both full hashes.
  - Re-derive the ownership map above with `git rev-parse <commit>:<path>` for every file in
    `git diff --name-only 6f23891f7 a587cbb98 -- tensor_cuda/tests tc_signal/tests tests`, and confirm it matches.
  - Reuse proofs: each `git diff --quiet` below exits 0.
    - `c89d32bf4 bbb556f72` over the engine paths (`tensor_cuda/src tensor_cuda/include tensor_cuda/tensor_cuda
      tensor_cuda/CMakeLists.txt`);
    - `d95500a93 a587cbb98` over `tc_signal/include tc_signal/src tc_signal/tc_signal tc_signal/CMakeLists.txt
      tc_signal/build.sh`;
    - `3d22ee1fe 66a3fc54e` over the engine paths.
  - Module sha256: E against `artifacts/eng9b/build/BUILD_E.json`, SF against `artifacts/eng9b_f1/build/BUILD_SF.json`,
    D against `artifacts/eng9c_f1/build/BUILD_D.json`.
  - Write `artifacts/eng9m1/M0_PREMISES.json`.
- **M1, products.**
  - Copy `scripts/eng9c_f1_build.py` to `scripts/eng9m1_build.py`, changing only literals: arm P, base `a587cbb98`,
    receipts `artifacts/eng9m1/build/`, scratch, and the build directory `tensor_cuda/build-eng9m1/P/`.
  - Build P's engine from the export with Build D's configuration (`artifacts/eng9c_f1/build/BUILD_D.json`).
  - Write `artifacts/eng9m1/build/BUILD_P.json` with the module sha256 and the engine-source sha256 map. Prove the
    export's engine sources equal `a587cbb98` (`git ls-tree` blob hashes against the files of the export).
- **M2, suite tools.**
  - Copy `scripts/eng9b_f1_suite.py` to `scripts/eng9m1_suite.py` (it runs the core and tcs groups and places both
    modules), changing only literals:
    - arms P (`a587cbb98`, engine P, tc_signal SF) and BF (`bbb556f72`, engine E, tc_signal SF);
    - the build records `BUILD_P.json`, `BUILD_E.json` and `BUILD_SF.json`;
    - trees, basetemps and TMPDIR under `/mnt/ForgeRealm/tmp/eng9m1_*`;
    - receipts under `artifacts/eng9m1/suite/`;
    - an empty overlay;
    - the lanes `cpu99`, `cpuempty` and `gpu`. Lane `cpuempty` runs with `CUDA_VISIBLE_DEVICES` set to the empty
      string, as ENG9C-F1's `cpuempty_*` series ran (`scripts/eng9c_f1_suite.py:246` records the value). If the copy
      sets the variable from `--lane`, `cpuempty` is added there as one more literal.
  - Copy `scripts/eng9c_f1_compare.py` to `scripts/eng9m1_compare.py` with one rule added to its failure-message
    normaliser: git's two "not a git repository" texts (with and without the filesystem-boundary sentence) map to one
    token. Show the rule on the gpu_D pair in `artifacts/eng9c_f1/GPU_COMPARE.json` (one message difference becomes
    zero) and on ENG9C-F1's CPU pairs (still zero).
  - List every changed literal by file:line in `artifacts/eng9m1/COPIED_SCRIPTS.json`.
- **M3, the expectation rule, written before any P or BF suite run** as `artifacts/eng9m1/EXPECTED_RULE.json`. A new
  classifier, `scripts/eng9m1_classify.py`, applies it. Per lane L (`cpu99`, `cpuempty`, `gpu`), for the core group:
  - **E1, A+C files:** every ID of an A+C-owned file expects D's outcome in L (`cpu99_D`, `cpuempty_D`, `gpu_D`).
  - **E2, B files:** every ID of a B-owned file expects BF's outcome in L.
  - **E3, every other ID:**
    - when D and BF give the same outcome in L, that outcome is expected;
    - when they differ, the lane whose intended records list the ID supplies its outcome. The A+C records are
      `artifacts/eng9a/`, `eng9a_f1/`, `eng9c/` and `eng9c_f1/` `EXPECTED_CHANGES.json`; the B records are
      `artifacts/eng9b/` and `eng9b_f1/` `EXPECTED_CHANGES.json`;
    - an ID listed by both sides, or by neither, goes to class **R (lead ruling)**.
  - **E4:** an ID outside the owned files that occurs in only one of D and BF goes to class R.
  - **E5, tcs group:** every tc_signal ID expects BF's outcome in L. For lane `gpu`, B0's outcome is expected.
  - Collection errors: those both D and BF show (`tensor_cuda/tests/test_selector_accuracy.py`).
  - **Class M:** an ID failing on both sides whose normalised failure message differs is listed for the lead. It is not
    an outcome difference.
  - For each entry, record which rule and which series gave it. For E3's split cases, record which field of which
    record gave the outcome. The classifier reads only the rule, the series' `outcomes.json` and the named records.
  - The gpu lane's table is built by the same classifier from `gpu_D` and the staged `gpu_BF` series, after the lead
    runs them and before the `gpu_P` lines (M6 order).
- **M4, CPU suites per test ID (the acceptance test).**
  - Run, with the copied suite tool, the series `cpu99_BF`, `cpuempty_BF`, `cpu99_P` and `cpuempty_P`, each over both
    groups. Use the budget and environment of ENG9C-F1's GCF5 series apart from the arm.
  - Classify into `artifacts/eng9m1/M4_CPU_CLASSIFY.json`: per lane, the counts per rule, every ID whose outcome
    differs from its expectation, every ID present on one side only, class R and class M.
  - **Pass rule:**
    - all four series are complete;
    - every ID outside class R has its expected outcome;
    - the collection errors equal D's and BF's.
    Any other entry is an unexpected difference. Class R and class M are listed with their outcomes and messages.
  - Also report the plain per-ID compare of `cpu99_BF` against `cpu99_P`, and of `cpuempty_BF` against `cpuempty_P`
    (the copied compare, without its gate), for the lead's reading.
- **M5, clean export.** Every suite tree here is a `git archive` export with no lab overlay. Record in
  `artifacts/eng9m1/CLEAN_EXPORT.json` the skip reason of every skipped ID in the lane-owned files of both arms, with
  each reason's source file:line.
- **M6, GPU lines (staged, the lead runs them in this order).**
  - Copy `scripts/eng9c_f1_gpu_line.py`, `gpu_step.py`, `gpu_child.py`, `gpu_verdict.py`, `lease_side.py` and
    `host_proof.py` to `scripts/eng9m1_*.py`, with arms P and BF, receipts under `artifacts/eng9m1/gpu/`, line labels
    `eng9m1-<line>`, and scratch under `/mnt/ForgeRealm/tmp/eng9m1_gpu/`. The suite and tcs lines run the copied suite
    tool under the copied step, as `gpu_D_*` (ENG9C-F1) and `tcs_F_*` (ENG9B-F1, `scripts/eng9b_f1_gpu_step.py`) did;
    where a tcs line needs ENG9B-F1's step logic, copy `scripts/eng9b_f1_gpu_step.py` as well, literals changed only.
  - Stage the lines in this order:
    1. `gpu_BF_01` to `gpu_BF_05`: the core group on BF, lane `gpu`, as `gpu_D_01` to `gpu_D_05`.
    2. `expect_gpu`: the classifier builds the gpu lane's table (CPU only; run as a lead step, not through forge).
    3. `gpu_P_01` to `gpu_P_05`: the core group on P. The registered reading is M4's pass rule on lane `gpu`.
    4. `tcs_P_01` to `tcs_P_03`: the tcs group on P, as `tcs_F_01` to `_03` in `artifacts/eng9b_f1/GPU_LINES.json`,
       read against E5.
    5. `gf1_values_P`: ENG9C-F1's `gf1_values` with child D's module replaced by P's. Child B keeps Build B
       (`tensor_cuda/build-eng9c/B/`, `6220d493…`). Its verdict rules are unchanged.
    6. `gf8_voice_P` and `gf8_grapa_P`: ENG9C-F1's `gf8_*` with D replaced by P, read against B. The registered reading
       is 0 mismatches (D against B gave 0 of 275 Voice and 0 of 338 GRAPA arrays).
  - Every line keeps the `--min`, `--max` and timeout of the line it copies (suite and tcs lines `--min 480`, at most
    500 s; `gf1_values_P`, `gf8_*_P` `--min 180`, at most 470 s).
  - Each line's step checks the lease (`forge-gpu-lease-check --require-held`) as its first statement, and the module
    sha256 against its build record before any engine import. Give the file:line of both.
  - Dry-run each forge line once to exit 78, with
    `FORGE_GPU_DRY_RUN=1 FORGE_GPU_RUN_LOG=/tmp/eng9m1s_scratch/forge.log`.
  - Write the lease-side proof (`artifacts/eng9m1/LEASE_SIDE.json`), the host proof
    (`artifacts/eng9m1/HOST_PROOF.json`) and `artifacts/eng9m1/GPU_LINES.json`.
- **M7:** writes only in the writable set; no GPU; no git writes; nothing deleted outside `/tmp` and your own
  `/mnt/ForgeRealm/tmp/eng9m1_*` scratch.

**Registered acceptance:**
- **Your part** passes when M0 to M5 and M7 pass and M6's lines are staged and dry-run clean.
- **The check** passes when the lead's M6 lines pass: the gpu lane meets M4's pass rule, the tcs lines meet E5,
  `gf1_values_P` meets its rules, and `gf8_*_P` have 0 mismatches.
- **If M4 or M6 shows an unexpected difference, stop and report it with the IDs.** A fix goes to the owning lane's fix
  round, never into this one.

## Mechanism & scope

- **Measures:** whether the merged engine keeps every lane's accepted test outcomes (M4, and M6 on the GPU), C's
  on-device gradient property, and the Voice and GRAPA gradients against the pre-ENG9 build.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng8prom/orders/ENG8_MERGE_CHECK_M1.md`
  (the merge-check design this order follows).
- **Exercises:**
  - a build of the assembly's engine;
  - the default suite and tc_signal's tests on P and on BF, in two CPU lanes;
  - staged GPU suite, tc_signal and gradient-value lines.
- **Does not cover:**
  - the lanes' own gates (judged in their lanes);
  - the mutants (each lane's were judged there);
  - timing or cost of the merged engine;
  - the production merge and the install (the owner's approval, asked after this check).
- **Operand census:** every test ID the default suite and tc_signal's tests collect in lanes `cpu99`, `cpuempty` and
  `gpu`; the 20 changed test files of the ownership map; P's engine sources.
- **Baseline isolation:**
  - references: Build D's recorded series, B0's recorded tc_signal GPU series, and the lanes' intended records, all
    committed, plus BF's series run here on reused builds whose source equality M0 proves;
  - arm P is built from a `git archive` export of `a587cbb98`.
- **Required evidence:** under `artifacts/eng9m1/`:
  - `M0_PREMISES.json`, `COPIED_SCRIPTS.json`, `build/BUILD_P.json`;
  - `EXPECTED_RULE.json`, the four CPU series, `M4_CPU_CLASSIFY.json`, the plain compares, `CLEAN_EXPORT.json`;
  - `GPU_LINES.json` with the dry-run exits, the lease-side and host proofs, and `INSTRUMENTS.log`.
- **Forbidden configuration:**
  - any product or test edit;
  - an expectation rule written after the first P or BF suite run;
  - a reference other than the named series and records;
  - module E, SF or D in place of P's engine in arm P;
  - a gate on the working tree;
  - a suite tree outside `/mnt/ForgeRealm/tmp/`.

## Machine rules

- At most one CPU-busy job at a time, under `nice -n 19`; builds at most `-j4`.
- The copied build tool runs each step in its own systemd scope (MemoryMax=12G, OOMPolicy=continue).
- Builds and suite series (jobs over 1 GB) start only with `MemAvailable` at or above 12 GB. If it is lower, wait in
  60-second steps up to 30 minutes, then STOP.
- Every command runs under a `timeout`: a build 60 minutes, a suite series 150, anything else 30.
- Stop below 25 GB free on `/mnt/ForgeRealm` or 15 GB on `/tmp`.
- **Ceiling:** 8 hours.

## Registration checklist (order-lint)

- **L01:** git (read-only), python3, pytest, cmake, nvcc, `forge-gpu-run` (dry run only, with `FORGE_GPU_RUN_LOG` in
  scratch) and `forge-gpu-lease-check`. Record versions and one no-op run of each in `artifacts/eng9m1/INSTRUMENTS.log`
  before M1.
- **L02:** the lanes are the four CPU series (run in M4) and the GPU lines (dry-run in M6); there are no development
  operands.
- **L08:**
  - census `grep -c -E 'eng9cf1|eng9bf1|eng9c_f1|eng9b_f1|"[BCDEF]"|SE|SF'` over the copied tools, counted by the seat
    before the copy and listed by file:line in `COPIED_SCRIPTS.json`;
  - the copies derive the worktree root from `__file__` (`ROOT = ...`) and stay in this worktree, so the root they
    compute is this worktree;
  - the copies read the lane receipts in place and copy none;
  - executables only;
  - leftover grep: `grep -n -E 'eng9cf1_|eng9bf1_'` over the copies prints only reads of the named reference series,
    build records and B0.
- **L09:** clock files none: M4 compares per-test-ID outcomes and normalised failure messages; logs, durations and run
  records are never compared.
- **L16:** the cheapest pass would compare P with production main only, where every lane test file is new and any
  outcome is accepted. Excluded: M3 holds each lane's files to that lane's own series, and every other ID to the
  outcome both lanes agree on.
  - A second cheap pass would take B's side from ENG9-B's recorded series, which cover 3,452 IDs. Excluded: BF runs the
    full suite here.
  - A third would reuse E as P's engine. Excluded: M1 builds P, and every line checks P's sha256.
  - L16 delivered: n/a (no gate claims a property of a delivered artifact beyond test outcomes and gradient arrays).
- **L17:** n/a (no visual or experiential output).
- **L21:** `*.json` is git-ignored; the lead force-adds receipts after screening.
  - Write as if public: no personal names; home paths as `os.path.expanduser('~/…')` or `$HOME/…`; other projects' code
    cited as file:line, never copied into receipts.
- **L30:** the hash baselines are `BUILD_D.json`, `BUILD_E.json`, `BUILD_SF.json` and each series' `outcomes.json`.
  P's module sha256 goes into `BUILD_P.json`, which every GPU step checks.
- **L31:** the bars are the lanes' accepted outcomes, unchanged here.
- **L34:**
  - seat Claude Opus 5.6 high (Agent subagent): the suites run test files with the runtime stand-in;
  - socket cases: none (the same suites ran in the lanes' Claude seats);
  - companions: the GPU lines are lead-run;
  - reuse: the named tools, literals changed only, plus M2's one normaliser rule;
  - loops: n/a (Claude seat).
- **L36:** n/a (no timing is measured).
- **L38:** no test changes.
- **L41:** n/a (no mutants: this is a merge check of accepted lanes).
- **L46:** n/a (no confinement claim is gated; M7 is checked by the seat's `git status --porcelain -uall` list).
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`. The CPU host
  proof drives every post-device step (readback, comparators, verdict) on constructed returns of each dtype and shape
  class the lines produce, with a terminal label per step.
- **L56:** (a) tool slips go under Deviations: re-run into a fresh path and continue. (b) At most 3 repairs of your own
  scripts, each before any gate judges data, each ledgered verbatim, none changing a registered rule. A gate FAIL still
  stops. The STOP list is: an unexpected difference in M4; a failed premise in M0; a failed reuse proof; the machine
  floors. It is exhaustive.
- **L58:** every CPU command runs with `CUDA_VISIBLE_DEVICES` set as its lane says (`99` or empty); nothing sees the GPU.
- **L59:** the registration is this order's commit; the start record is the seat's first receipt (`M0_PREMISES.json`,
  with its time).
- **L64:** reads are this worktree, the eng9b worktree's two build folders, the production repository (read-only git),
  and the recorded series named above.
- **L67:** two exports (about 0.75 GB each, as ENG9C-F1's trees), one build tree (about 0.3 GB) and four suite series under
  `/mnt/ForgeRealm/tmp/eng9m1_*`, about 6 GB in all as in ENG9C-F1. Floors: 25 GB on `/mnt/ForgeRealm`, 15 GB on
  `/tmp`.
- **L74:** the test files with runtime stand-ins and the GPU step tools run through the tools. This is a Claude seat,
  so the content filter does not apply.
- **L76:** the lead writes nothing in the writable set while you run.
- **L79 (host proof):** 16 forge lines x their call sites prepared on the CPU host with CUDA hidden, as ENG9C-F1's
  `scripts/eng9c_f1_host_proof.py` (suite and tcs lines: collection and the module check; `gf1_values_P` and `gf8_*_P`:
  their row tables and comparators on constructed arrays) -> `artifacts/eng9m1/HOST_PROOF.json`; multi-device or large
  lines: none (1 GPU, 12 GiB).
- **L79 budget:** every staged line has --min <n> <= --max 540 - margin 40 (suite and tcs lines `--min 480`, timeout
  at most 500 s; `gf1_values_P` and `gf8_*_P` `--min 180`, timeout at most 470 s), and its dry-run budget >= min.
- **L79 (run time):** each line --min <n> >= its run <s> (ENG9C-F1 on 12-22, `artifacts/eng9c_f1/gpu/*/RESULT.json`
  and the lead's runner log: `gpu_D_01` to `_04` 272, 213, 215 and 121 s and `gpu_D_05` 2 s against `--min 480`;
  `gf1_values` 6 s, `gf8_voice` 35 s and `gf8_grapa` 90 s against `--min 180`; GBF8's `tcs_F_*` ran inside
  `--max 540`); retry on 75, 76, 124: the lead moves the attempt's receipts to `artifacts/eng9m1/gpu/<line>.attempt<k>/`
  first.
- **L79 (lease side):** 16 lease-side paths run from the sealed argv with the device nodes absent ->
  `artifacts/eng9m1/LEASE_SIDE.json` (the copied `scripts/eng9c_f1_lease_side.py`).
- **L81:** expectations come from recorded runs (D, B0), BF's runs here and the lanes' intended records, never from
  P's run.
- **L82:** the write list is the writable target above; the seat lists new files with `git status --porcelain -uall`.
- **L90:** roles: harness = the copied tools (literals changed only, plus one normaliser rule) and 1 new classifier;
  product 0; test 0.
- **L99 premises (checked by the lead before sealing):**
  - The assembly tree equals the trial merge: `git rev-parse a587cbb98^{tree}` and
    `git merge-tree --write-tree 25d4e75b0 bbb556f72` both give `653fd56f456ab4d177be55a0797a24d4d08ce2a0`.
  - The ownership map: the loop over `git diff --name-only 6f23891f7 a587cbb98 -- tensor_cuda/tests tc_signal/tests
    tests`, comparing `git rev-parse <tip>:<path>`, gives 20 files, each equal to exactly one side (the eng9a files
    to eng9a and eng9c).
  - The reuse proofs: the three `git diff --quiet` commands of M0 exit 0, and so does `git diff --quiet bbb556f72
    a587cbb98` over the tc_signal paths.
  - tc_signal's build links `CUDA::cudart` and `CUDA::cublas` only (`tc_signal/CMakeLists.txt:62`), and `ldd` of SF's
    module lists no engine library.
  - On the 3,452 IDs that both `artifacts/eng9b_f1/suite/cpu99_F` and `cpu99_D` record, outside the owned files, 0
    outcomes differ (lead count).
- **L103:** arm P's engine is built by M1 from a `git archive` export of `a587cbb98`. Each staged line checks its
  sha256 against `BUILD_P.json` before any engine import. The reused E, SF and D modules are checked against their
  build records in M0 and by each line that loads them.
- **L109:** -P helpers; a start and end stdlib-name check over `scripts/eng9m1_*` and `/tmp/eng9m1s_*`. Lead
  pre-dispatch scan: no `scripts/eng9m1_*` file exists yet.
- **L114:** Claude seat. The copied build tool starts its own scopes, and the suite series run under `nice -n 19` with
  the 12 GB rail. L114 GPU: no RLIMIT_AS; lead scope MemoryMax=12G; peak host bytes per line as the copied lines'
  `GPU_LINES.json` entries.
- **L117:** n/a (no gradient is implemented or refused here; the lanes' rulings stand).
- **L118:** n/a (no seal is changed; M3's rule is new).
- **L125:** the copied step's lease check is its first statement, as in `scripts/eng9c_f1_gpu_step.py:3-5`. The seat
  gives the line numbers for the copies; the host proof runs each prelude.
- **L127:** a Claude seat cannot write report files; the final message is the report, and the lead files it.
- **L128:** n/a (the suite runner runs inside its own export tree; nothing in the worktree is swapped).
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs `scripts/eng9m1_classify.py` on
  git archive of the lead's commit.
- **L162:** oracle: the lanes' recorded runs, BF's runs here and the intended records (M3). Adaptation: the normaliser
  rule of M2.
- **L164:** floors guard builds and suite series (jobs over 1 GB); on a miss, wait in 60-second steps up to 30 min,
  then STOP. The disk floors guard the exports and the build; on a miss, STOP.
- **L167:** sealed lane records read: `BUILD_D.json`, `BUILD_E.json`, `BUILD_SF.json`, the D and B0 series, and the six
  intended-changes files.
  - None is changed on this branch after its lane commit: `git diff --name-only 66a3fc54e a587cbb98 --
    artifacts/eng9a artifacts/eng9a_f1 artifacts/eng9c artifacts/eng9c_f1` and `git diff --name-only bbb556f72
    a587cbb98 -- artifacts/eng9b artifacts/eng9b_f1` print nothing. The seat records both.
- **L170:** n/a (no timing lines).
- **L186:** expectations are exact IDs from observed runs of the owning lanes, BF's runs and the lanes' intended
  records, under a rule sealed before P runs.
- **L188:** n/a (no `python3 <script>` command line is sealed in this order; the seat writes its own tools' usage).
- **L189:** clean-export run `artifacts/eng9m1/CLEAN_EXPORT.json` (every suite tree is a `git archive` export with the
  lane variables unset); inputs: tracked every test file and helper of the ownership map / built the engine module P and
  the stand-in libraries the tests compile at run time / skip-when-absent recorded per ID with its file:line in M5. The
  lanes' own clean-export runs: ENG9C-F1's `GCF5_CLEAN_EXPORT.json` and ENG9-B's `GB7_CLEAN_EXPORT.json`.
- **L190:**
  - lane cpu99 <- run `artifacts/eng9c_f1/suite/cpu99_D` (same env) and BF's `cpu99_BF` run here;
  - lane cpuempty <- run `artifacts/eng9c_f1/suite/cpuempty_D` (same env) and `cpuempty_BF` run here;
  - lane gpu <- run `artifacts/eng9c_f1/suite/gpu_D` (same env), staged `gpu_BF_*`, and run
    `artifacts/eng9b_f1/suite/gpu_tcs_F` for the tcs group (same env).
  - Every reference run has its tree under `/mnt/ForgeRealm/tmp/`.
- **All other lessons:** n/a for a check with no product change.

## Rules

Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes, no subagents, no background waits.
- **No deletes:** never `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete call outside `/tmp`
  and your own `/mnt/ForgeRealm/tmp/eng9m1_*` scratch.
- **No GPU:** `forge-gpu-run` only with `FORGE_GPU_DRY_RUN=1`.
- RED honesty: a failed check is a result, reported with receipts.
- Write as if public: no personal names; home paths as `os.path.expanduser('~/…')` or `$HOME/…`; other projects' code
  cited as file:line, never copied into receipts.
- Lean code: copied tools keep their docstrings' copy line; no new why-comments.
- Prior Art Directive: name any you rely on, or write "no prior art known to me".

## Done

Your final message is the report. It gives:
- M0's premises and reuse proofs;
- M1's product, with sha256 and the source proof;
- M2's copied literals and the normaliser rule's two checks;
- M3's rule summary: counts per rule per lane, every E3 split case with its record source, class R and class M;
- M4's classification, the pass-rule result with counts, and the plain compares;
- M5's skip sources;
- M6's lines with dry-run exits and the file:line answers;
- deviations, prior art, and the list of new files with their sizes, marking any containing a home path.
