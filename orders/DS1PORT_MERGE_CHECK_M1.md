# DS1PORT-M1: check the DS1 port merged onto production main 2ae7d04ff (ENG7) before integration: CPU suite per test ID, DS1's kernels in the merged build, the main-side hunks on DS1's call path, and staged GPU lines (Codex; no product or test edits)

Follows: the DS1 port lane `apa-ds1port` (worktree `tensor_fork_apa_wt_ds1port`). The engine judged there is DS1's P
(the round-6 rebuild, `artifacts/apa_ds1port_impl/BUILD_P.json` and `G0_SOURCES.json`); its last gate, r14's compact
timing, passed at `6bc3efc72` (all 10 cells, largest upper95 1.037, bar 1.05). DS1's base is production main
`7a21f68e`. Since then production main moved 81 commits to `2ae7d04ff`. That includes engine changes from ENG6
(operand and extent checks), ENG7 (causal visibility, a warp-kernel sparse refine), BWD hardening and TV1 (tests run
from a clean checkout). The lead's trial merge is `4917185ca` on branch `ds1merge` (this worktree): `2ae7d04ff`
merged into `6bc3efc72`, no conflicts. Its diff against `2ae7d04ff` outside `artifacts/`, `lead/`, `orders/` and
`logs/` is DS1's seven product files and forty `scripts/apa_ds1port*` lab scripts. No test file differs.
ID reuse: DS1PORT-M1 is the merge check of the DS1 port, not a new fix round

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge`
(branch `ds1merge`), limited to: new `scripts/ds1merge_*` files (only if TV1's or ENG7-M1's tools cannot take an
argument you need), `artifacts/ds1merge/` (new), build trees under `tensor_cuda/build-ds1merge/`, `logs/`, and scratch
under `/tmp/ds1merge_*`. Point `TMPDIR` at the scratch. Edits, builds and dry runs there are AUTHORIZED. **No product or
test file changes. No GPU.**

**Read-only:** every other file here; the ENG7-M1 worktree
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng7merge` (its `artifacts/eng7merge/`
receipts: products manifest, non-packed build log, GPU plan and lines; its non-packed module under
`tensor_cuda/build-eng7merge/`); the install worktree
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_insteng7` (the engine production has
installed and the CMake cache of that build, `tensor_cuda/build-inst/CMakeCache.txt`); the DS1 port worktree
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port` (DS1's build records and the
judged P module under `tensor_cuda/build-ds1port/P/`); production's installed engine file
`/mnt/ForgeRealm/Project-Tensor/tensor_cuda/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`; and the
production repository (read-only git). Never walk `/`, `/mnt` or `/mnt/Shared` recursively.

**Do not open these files (L74; run them only through the tools):** `tensor_cuda/tests/test_eng7_px_visibility.py`,
`tensor_cuda/tests/test_eng6_operand_contracts.py`, any other test file that builds a ctypes witness or a preload shim,
`scripts/eng7_*.py`, and anything under `artifacts/eng7/`. M5 reads engine source only as `git diff` hunks of the
named files.

## Preflight

- creates: /tmp/ds1merge_scratch/

## Why

DS1's gates measured P against B on DS1's base. The merged engine also carries ENG6's and ENG7's engine changes, and
the trial merge auto-merged two files both sides changed (`tensor_cuda/src/bindings.cpp`,
`tensor_cuda/tensor_cuda/__init__.py`). Git shows no conflict. The suite shows whether production's outcomes hold on
the merged engine. The build shows whether DS1's kernels are the ones DS1's GPU gates and r14 measured.

## Checks

- **M1, products.** Write a products manifest in ENG7-M1's format (`artifacts/eng7merge/PRODUCTS.json` there):
  - **before** (`2ae7d04ff`):
    - the packed engine is production's installed module (`69328dd5…`), with its sha256 checked against the
      install worktree's copy;
    - the non-packed module is ENG7-M1's after non-packed module (`861640bd…`);
    - tc_signal and pybind11 headers are as in ENG7-M1's manifest.
    Prove the reuse is valid:
    - `git diff --quiet 15e9d77af 2ae7d04ff -- tensor_cuda/src tensor_cuda/include tensor_cuda/tensor_cuda
      tensor_cuda/CMakeLists.txt` exits 0 (the install worktree's HEAD);
    - `git diff --quiet d81c461d0 2ae7d04ff -- <same paths>` exits 0 (ENG7-M1's after tree).
  - **after** (`4917185ca`): build both modules under `tensor_cuda/build-ds1merge/` from one git archive export of
    `4917185ca`:
    - a packed engine module, with the CMake configuration of the install build (read its `CMakeCache.txt`; same
      build type, CUDA architecture, compiler and pybind11);
    - a non-packed module, with TV1's non-packed recipe (ENG7-M1's `BUILD_NONPACKED.log`);
    - tc_signal and pybind11 headers as before.
  - Prove the after engine is the trial merge's and DS1's:
    - `git diff --name-only 2ae7d04ff 4917185ca -- tensor_cuda/src tensor_cuda/include tensor_cuda/tensor_cuda
      tensor_cuda/CMakeLists.txt tc_signal` lists exactly DS1's seven product files;
    - the five DS1 files main did not change (`tensor_cuda/src/apa_spo/eb3.cuh`, `eb4.cuh`, `packed.cuh`,
      `packed_launcher.cuh`, `tensor_cuda/include/tc/ops.h`) equal the judged P sources by sha256
      (`BUILD_P.json`, `source_sha256`); for `bindings.cpp` and `__init__.py`, report both sha256 (merged and P);
    - `git diff --quiet 2ae7d04ff 4917185ca -- tensor_cuda/tests tc_signal/tests tests` exits 0.
- **M2, CPU suite per test ID (the acceptance test).** Use TV1's export, suite and compare tools (`scripts/tv1r2_*`),
  with git archive exports and no patch, as ENG7-M1 did:
  - before: `2ae7d04ff`; after: `4917185ca`; each with its M1 products;
  - TV1's CPU comparison with TV1's registered intended list (`artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json`).
  **Pass rule:** every error list in the comparator's verdict is empty (no test file differs, so no addition is
  allowed). Report the raw verdict and the rule's result with counts. Any entry is an unexpected difference.
- **M3, GPU lines (staged).** Stage TV1's GPU suite comparison (ENG7-M1's GPU plan format and tools), before
  `2ae7d04ff` against after `4917185ca`, each with its M1 products. Restrict it to the shards holding the union of:
  - (a) the test files that differ between DS1's base and the trial merge (`git diff --name-only 7a21f68e 4917185ca --
    tensor_cuda/tests tc_signal/tests tests`);
  - (b) the test files that call any entry DS1 changed. Take the entry names from DS1's `CALLERS_FINAL.json` and
    `HUNK_MAP_FINAL.json`, find the callers by a name search over the test tree, and list every match with file:line.
  Dry-run each line once to exit 78. Each line runs a step script (ENG7-M1's `scripts/eng7merge_gpu.py step`, or a
  `scripts/ds1merge_*` adapter of it) that, before any engine import:
  - checks the lease (`forge-gpu-lease-check --require-held`);
  - checks the products manifest and tool sha256 against the plan.
  Give the file:line of both checks for the script you stage. The registered reading is M2's pass rule applied to
  TV1's GPU comparison.
- **M4, DS1's kernels and call path in the merged build.**
  - **(a) SASS.** Dump the SASS (`cuobjdump -sass`) of the judged P module (its path and `module_sha256`
    `2c385512…` from `BUILD_P.json`; check the file's sha256 first) and of the after packed module. For every function whose demangled name is in `tc::eb3::`, `tc::eb4::` or the
    packed launcher kernels of `packed_launcher.cuh`, compare the per-function SASS text.
    - Before the first dump, name the non-code difference sources you normalise: internal-linkage name hashes from
      the build path, build ids, function offsets moved by kernels added elsewhere, and any other you find. Report
      the count of rewrites per source.
    - Report each function as equal or differing, with counts. The function sets must be equal.
  - **(b) Call-path census.**
    - For each DS1 entry (the M3(b) names), list every hunk of `git diff 7a21f68e 2ae7d04ff -- tensor_cuda/src
      tensor_cuda/include tensor_cuda/tensor_cuda` that lies on its call path, from the Python wrapper in
      `__init__.py` through `bindings.cpp` and `ops.cpp` to the launch, with file:line.
    - Classify each hunk: either *shared* (the code runs the same way in DS1's B and P arms, so it is in both arms of
      any P/B comparison on the merged base) or *DS1-only* (it runs only on a path DS1 changed).
    - Also list each auto-merged region of `bindings.cpp` and `__init__.py` where a DS1 hunk and a main hunk sit
      within 20 lines of each other.
  - **Registered reading:** DS1's GPU results and r14's timing carry to the merged engine when (a) reports every
    function equal and (b) lists no DS1-only hunk. Otherwise report it. That is a result, not a stop. The lead
    registers any re-measurement.
- **M5:** writes only in the writable set; no GPU; no git writes; nothing deleted.

**Registered acceptance:** your part passes when M1, M2, M4 and M5 complete as written and M3's lines are staged and
dry-run clean. The check passes when the lead's M3 GPU lines pass. **If M2 or M3 shows an unexpected difference, stop
and report it: a fix goes to a DS1 fix round, never into this one.**

## Mechanism & scope

- **Measures:** whether production's suite outcomes stay the same when the DS1 port is merged onto the current
  production main, and whether DS1's kernels and their call path in the merged build are the ones DS1's gates
  measured.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1merge/orders/ENG7_MERGE_CHECK_M1.md`
- **Exercises:** the production suite on both exports with their own engines, TV1's comparison tools, the staged GPU
  lines, a SASS comparison of DS1's kernels, and a hunk census of DS1's call path.
- **Does not cover:** DS1's port itself (judged by DS1's gates and r14); cost or timing on the merged engine (M4
  reports whether r14 carries); GPU runs (the lead runs them); the merge itself; the install.
- **Operand census:** the M3 test files with their shards; the whole default suite in M2; DS1's entries from
  `CALLERS_FINAL.json` and `HUNK_MAP_FINAL.json` in M3(b) and M4.
- **Baseline isolation:** before is production main `2ae7d04ff` with production's installed engine; after is the trial
  merge `4917185ca` with its own engine build.
- **Required evidence:** under `artifacts/ds1merge/`:
  - the products manifest with sha256 and the M1 source-equality exits;
  - both build receipts, both exports' receipts, both default inventories;
  - both CPU suite receipts, the CPU comparison and the pass-rule result;
  - the M3 shard list with its census and the staged GPU lines with dry-run exits;
  - M4's normalisation list, the per-function SASS table and the call-path census;
  - the report.
- **Forbidden configuration:** any product or test edit; the before engine in the after arm or the reverse; a gate on
  the working tree; an intended list other than TV1's registered one; a SASS comparison against any module other than
  the judged P recorded in `BUILD_P.json`.

## Machine rules

At most one CPU-busy job at a time under `nice -n 19`; builds at most `-j4`. Builds and suite arms (jobs over 1 GB)
start only with `MemAvailable` at or above 12 GB; if it is lower, wait in 60-second steps up to 30 minutes, then STOP.
TV1's tools take their output paths as arguments: point every output at `artifacts/ds1merge/` or `/tmp/ds1merge_*`. A
default write outside the writable set is a stop-and-report. Every command runs under a `timeout`: a build 60
minutes, a full suite arm 60, anything else 30. Stop below 40 GB free on `/mnt/ForgeRealm` or 20 GB on `/tmp`. Never
start a systemd scope. **Ceiling:** 4 hours.

## Registration checklist (order-lint)

- **L01:** git (read-only), python3, pytest, cmake, nvcc and cuobjdump (builds and M4), bwrap and `forge-gpu-run` (dry
  run only); versions in `artifacts/ds1merge/INSTRUMENTS.log`, and run `cuobjdump --version` plus one dump of a
  known module before M4.
- **L09:**
  - M2 compares per-test-ID outcomes with TV1's comparator (`scripts/tv1r2_compare.py`) and its normalisation; run
    records and timings are excluded, as in TV1.
  - M4(a) is a binary comparison, so its non-code difference sources are named before the first dump (as above).
    The null pair is the judged P module against itself: 0 differences.
  - Answer form: clock files none: M2's compared rows are TV1's per-ID outcomes (durations and run records masked
    by key as TV1's comparator does); M4(a) compared: per-function SASS text, masked only by the named non-code
    sources.
- **L16:** the cheapest pass would run the after arm on the before engine, or compare only APA test files. Excluded:
  M1 proves each arm's engine provenance by source equality and sha256, and M2 runs the whole default suite in both
  arms. A second cheap pass would claim r14 carries without looking at the merged build. Excluded: M4 compares DS1's
  kernels in the merged build with the judged P module, and maps every main-side hunk on DS1's call path.
- **L17:** n/a (no visual or experiential output).
- **L21:** `*.json` is git-ignored; the lead force-adds receipts after screening. Public remote: no personal names, no
  raw quotes, home paths as `$HOME/...`.
- **L31:** the coverage bar is TV1's (the lead's), unchanged here; DS1's timing bar (1.05) is not re-measured here.
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`.
- **L56:** (a) tool slips go under Deviations: re-run and continue; (b) at most 3 repairs of your own scripts.
- **L58:** every CPU command runs with `CUDA_VISIBLE_DEVICES` empty.
- **L59:** the registration is this order's commit; the start record is the `SHIM-RUN` line of
  `logs/ds1merge_m1.log`.
- **L64:** reads are this worktree, the ENG7-M1, install and DS1 port worktrees, production's installed engine file,
  and production (read-only git).
- **L67:** one export and two builds under `/tmp/ds1merge_*` and `tensor_cuda/build-ds1merge/`, about 8 GB, plus the
  before export; NVMe floor 40 GB, `/tmp` 20 GB.
- **L74:** filter risk present. ENG6's and ENG7's test files hold ctypes witnesses and a preload shim. Those files are
  never opened; the suite runs them. M4 reads engine source only as diff hunks. If the run stops on the filter, the
  lead re-routes to a Claude seat.
- **L76:** the lead writes nothing in the writable set while you run.
- **L79 host proof:** M3's lines are TV1's GPU suite lines. Prove each line's lease-side code on the host as ENG7-M1
  did, with CUDA hidden. List the test modules that skip at collection without a device: on the host those shards
  prove the launch path only, and the GPU run proves their collection. Multi-device or large lines: none (1 GPU,
  12 GiB).
- **L114:** big jobs: the seat is launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** n/a (no earlier seal is changed; M3's lines are new).
- **L160:** new files listed by the seat (`git status --porcelain -uall`); the lead re-runs M2's comparison and pass
  rule from the receipts on a git archive of the lead's commit.
- **L162:** oracle: production main `2ae7d04ff` with its installed engine for every test ID, with TV1's intended list;
  adaptations: none (no test file differs).
- **L167:** M1 and M4 derive source hashes, the judged module, the function set and the entry list from sealed DS1
  records (`BUILD_P.json`, `CALLERS_FINAL.json`, `HUNK_MAP_FINAL.json`): check each record's sha256 against DS1's
  committed copy at `6bc3efc72` (`git show 6bc3efc72:<path>`) before use. Answer form:
  DS1 sealed records: grep `git diff --name-only 6bc3efc72 4917185ca -- artifacts/apa_ds1port_impl` -> 3 records
  (`BUILD_P.json`, `CALLERS_FINAL.json`, `HUNK_MAP_FINAL.json`); changed none (the command prints nothing); unchanged
  all 3 (the trial merge touches nothing under `artifacts/apa_ds1port_impl/`).
- **L30:** the hash baselines are recorded in `artifacts/apa_ds1port_impl/BUILD_P.json` (keys `source_sha256` and
  `module_sha256`), in ENG7-M1's `artifacts/eng7merge/PRODUCTS.json` (after non-packed `861640bd…`), and in the lead
  ledger entry of 2026-12-02 22:3x (installed engine `69328dd5…`).
- **L34:** seat Codex gpt-6.2-sol (workspace-write: no GPU, no ptrace, no sockets); socket cases: none known. ENG7-M1
  ran the same TV1 CPU suite in the same sandbox and passed (run 20261202T203133Z-288967) -> none. L34 companions:
  TV1's tools and ENG7-M1's GPU plan tools, run as in that round. L34 reuse: those tools unchanged; strace is not
  needed (no clean-checkout trace in this round: no test file differs). L34 loops: n/a (the suite ran in this
  sandbox before).
- **L36 (timing):** n/a (no timing is measured here; M4 reports whether r14's measured bound carries).
- **L38:** n/a (no product or test edit; no seal is changed).
- **L40:** run 20261202T203133Z-288967 (ENG7-M1, the same tools and suite): its report records zero writes outside
  its lists (`artifacts/eng7merge/REPORT.md`, `FILES_WRITTEN.tsv.gz`); here every tool output is pointed at
  `artifacts/ds1merge/` or `/tmp/ds1merge_*`.
- **L81:** n/a (every expectation is production's own outcome, measured in M2's before arm).
- **L82:** n/a (a check with no product or test change; the writable set is receipts, adapters and builds only).
- **L103:** before: production's installed module `69328dd5…`, built in the install worktree at `15e9d77af`, whose
  engine paths equal `2ae7d04ff` (M1's `git diff --quiet`); after: modules built by M1 from a git archive export of
  `4917185ca`, so the full tree is that commit. Each staged line checks the module sha256 against the plan before any
  lease (ENG7-M1's tool).
- **L113:** n/a (no live or resumable run pins sources in this repository; r14 finished at 2026-12-05 09:14).
- **L125:** `scripts/eng7merge_gpu.py` -> lease check at `scripts/eng7merge_gpu.py:71`, before its first engine
  import; the seat confirms the line numbers for the script it stages (adapter included).
- **L164:** floors guard builds and suite arms (jobs over 1 GB); on miss: wait in 60-second steps up to 30 min, then
  STOP. The disk floors guard the exports and builds; on miss: STOP.
- **L170:** n/a (no timing lines).
- **L99 premises (checked by the lead before sealing):** `git diff --quiet` 15e9d77af/2ae7d04ff and d81c461d0/2ae7d04ff
  over the engine paths both exit 0; the trial merge's engine diff against `2ae7d04ff` is DS1's seven files; no test
  file differs; the five DS1-only files equal `BUILD_P.json`'s `source_sha256`; the judged P module's file sha256 is
  `2c385512…`; production's installed engine is `69328dd5…`.
- **All other lessons:** n/a for a check with no product change.

## Rules

Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- NO git writes, no subagents, no background waits.
- **No deletes:** never `rm`, `rmdir`, `unlink`, `git clean`, `find -delete` or an inline delete call outside `/tmp`.
- **No GPU:** `CUDA_VISIBLE_DEVICES` empty; `forge-gpu-run` only with `FORGE_GPU_DRY_RUN=1
  FORGE_GPU_RUN_LOG=/tmp/ds1merge_scratch/forge.log`.
- RED honesty: a failed check is a result, reported with receipts.
- Lean code.
- Prior Art Directive: name any you rely on, or write "no prior art known to me".

## Done

Your final message gives:
- M1's products with sha256 and the source-equality exits;
- M2's raw verdict, the pass-rule result and counts;
- M3's shard list with its census, and the staged lines with dry-run exits;
- M4's normalisation list, the per-function SASS result and the call-path census with its classification;
- deviations, prior art, and the list of new files.
