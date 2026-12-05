# ENG7-M1: check ENG7-PX merged onto production main ed346be0 (TV1) before integration: CPU suite per test ID, clean-checkout reads and staged GPU lines, with TV1's tools (Codex; no product or test edits)

Follows: ENG7_PX_A5_G2_SAMPLE_DIGEST.md (ENG7-PX, branch `eng7px`, last commit `55844b187`; engine judged at `28ec3acba`; gates measured against Build B,
the engine of ENG7's base `be1ef7b55`). The owner approved merging ENG7-PX into production and installing the engine
(option A, 2026-12-02). Since ENG7's base, production main moved to `ed346be0`: ENG6's last commits and the TV1 merge
(production tests run from a clean checkout; 26 tests rewritten to build their cases in code; 50 moved to lab files; no
engine change). The lead's trial merge is `d81c461d0` on branch `eng7merge` (this worktree): `ed346be0` merged into
`55844b187`, no conflicts. Its diff against `ed346be0` outside `artifacts/`, `lead/` and `orders/` is ENG7's ten
product files, ENG7's test file `tensor_cuda/tests/test_eng7_px_visibility.py` and fourteen `scripts/eng7_*.py` lab
scripts.
ID reuse: ENG7-M1 is the merge check of ENG7-PX, not a new fix round

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng7merge`
(branch `eng7merge`), limited to: new `scripts/eng7merge_*` files (only if TV1's tools cannot take an argument you
need), `artifacts/eng7merge/` (new), build trees under `tensor_cuda/build-eng7merge/`, `logs/`, and scratch under
`/tmp/eng7merge_*`. Point `TMPDIR` at the scratch. Edits, builds and dry runs there are AUTHORIZED. **No product or test
file changes. No GPU.**

**Read-only:** every other file here; the TV1-M1 worktree
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1merge` (its `artifacts/tv1merge/`
receipts: products manifest, non-packed build log, GPU plan; its non-packed module under `tensor_cuda/build-tv1merge/`);
the lab build worktree `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_instd92d` (the
engine and tc_signal modules production has installed, and the CMake cache of that build); and the production
repository (read-only git). Never walk `/`, `/mnt` or `/mnt/Shared` recursively.

**Do not open these files (L74; run them only through the tools):** `tensor_cuda/tests/test_eng7_px_visibility.py`,
`tensor_cuda/tests/test_eng6_operand_contracts.py`, `tensor_cuda/tensor_cuda/__init__.py`, any file under
`tensor_cuda/src/` or `tensor_cuda/include/`, `scripts/eng7_*.py`, and anything under `artifacts/eng7/`.

## Preflight

- creates: /tmp/eng7merge_scratch/

## Why

ENG7's gates ran production's suite before TV1. On the merged tree:
- TV1's rewritten tests now run on ENG7's engine, which changes results on non-finite inputs to causal attention;
- ENG7's test file must run from a clean checkout like the rest (TV1's rule), and it compiles a small witness at test
  time.

The file sets are disjoint, so git cannot show either interaction. The suite can.

## Checks

- **M1, products.** Write a products manifest in TV1's format (`artifacts/tv1merge/PRODUCTS.json` in the TV1-M1
  worktree):
  - **before** (`ed346be0`): TV1-M1's products as recorded in that `PRODUCTS.json` (instd92d's engine `e6b35ed3…` and
    tc_signal `920c2ab6…`, the non-packed module `17526b8e…`, the pybind11 headers), each sha256 re-checked against it. Prove the reuse is
    valid: `git diff --quiet d92d6108 ed346be0 -- tensor_cuda/src tensor_cuda/include tensor_cuda/tensor_cuda
    tensor_cuda/CMakeLists.txt` exits 0.
  - **after** (`d81c461d0`): a packed engine module built from a git archive export of `d81c461d0` with the CMake
    configuration of instd92d's build (read its `CMakeCache.txt`; same build type, CUDA architecture, compiler and
    pybind11), and a non-packed module built from the same export with TV1's non-packed recipe (TV1-M1's
    `BUILD_NONPACKED.log`), both under `tensor_cuda/build-eng7merge/`; tc_signal and pybind11 headers as before.
  - Prove the after engine is the judged one: `git diff --quiet 28ec3acba d81c461d0 -- tensor_cuda/src
    tensor_cuda/include tensor_cuda/tensor_cuda tensor_cuda/CMakeLists.txt` exits 0. Prove tc_signal is unchanged:
    `git diff --quiet ed346be0 d81c461d0 -- tc_signal ':!tc_signal/tests'` exits 0.
- **M2, CPU suite per test ID (the acceptance test).** Use TV1's export, suite and compare tools (`scripts/tv1r2_*`),
  with git archive exports and no patch, as TV1-M1 did:
  - before: `ed346be0`; after: `d81c461d0`; each with its M1 products;
  - TV1's CPU comparison with TV1's registered intended list (`artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json`).
  **Pass rule:** in the comparator's verdict, every error list is empty except these two, which may hold only ENG7's
  new file: `unexpected` rows whose ID is in `tensor_cuda/tests/test_eng7_px_visibility.py` with `before` absent, and
  `collection_changes` naming only that file. Every after-arm ID of that file passes. Report the raw verdict and the
  rule's result with counts. Any other entry is an unexpected difference.
- **M3, clean-checkout reads.** Run TV1's Python read audit (as TV1-M1's M3; the sandbox has no ptrace, so the lead
  runs any strace pass) on the after export for `tensor_cuda/tests/test_eng7_px_visibility.py`. It must read no file that git does not track in the export, other
  than files the test itself created during the run. List every other flagged read (Python start-up files, system
  paths and compiler or linker probes are the known false positives).
- **M4, GPU lines (staged).** Stage TV1's GPU suite comparison (TV1-M1's GPU plan format and tools), before `ed346be0`
  against after `d81c461d0`, each with its M1 products, restricted to the shards that hold the 24 test files that
  differ between ENG7's base and the trial merge (`git diff --name-only be1ef7b55 d81c461d0 -- tensor_cuda/tests
  tc_signal/tests tests`). Dry-run each line once to exit 78. Each line runs a step script (TV1-M1's `scripts/tv1merge_gpu.py step`, or a
  `scripts/eng7merge_*` adapter of it) that checks the lease (`forge-gpu-lease-check --require-held`,
  `scripts/tv1merge_gpu.py:201`) and checks the products manifest and tool sha256 against the plan
  (`scripts/tv1merge_gpu.py:37-41`) before any engine import; give the same file:line for the script you stage. The registered reading is M2's pass rule applied to
  TV1's GPU comparison.
- **M5:** writes only in the writable set; no GPU; no git writes; nothing deleted.

**Registered acceptance:** your part passes when M1 to M3 and M5 pass and M4's lines are staged and dry-run clean. The
check passes when the lead's M4 GPU lines pass. **If M2, M3 or M4 shows an unexpected difference, stop and report it:
a fix goes to an ENG7 fix round, never into this one.**

## Mechanism & scope

- **Measures:** whether production's suite outcomes stay the same when ENG7 is merged onto the current production main,
  apart from adding ENG7's own tests.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1merge/orders/TV1_MERGE_CHECK_M1.md`
- **Exercises:** the production suite on both exports with their own engines, TV1's comparison tools, ENG7's test file
  from a clean checkout, and the staged GPU lines.
- **Does not cover:** ENG7's fixes themselves (judged by ENG7's gates); cost; GPU runs (the lead runs them); the merge
  itself; the install.
- **Operand census:** the 24 test files of M4 with their shards, and the whole default suite in M2.
- **Baseline isolation:** before is production main `ed346be0` with production's installed engine; after is the trial
  merge `d81c461d0` with its own engine build.
- **Required evidence:** under `artifacts/eng7merge/`: the products manifest with sha256 and the three `git diff --quiet`
  exits, both build receipts, both exports' receipts, both default inventories, both CPU suite receipts, the CPU
  comparison and the pass-rule result, the M3 audit and trace, the staged GPU lines with dry-run exits, and the
  report.
- **Forbidden configuration:** any product or test edit; the before engine in the after arm or the reverse; a gate on
  the working tree; an intended list other than TV1's registered one.

## Machine rules

At most one CPU-busy job at a time under `nice -n 19`; builds at most `-j4`. Builds and suite arms (jobs over 1 GB)
start only with `MemAvailable` at or above 12 GB; if it is lower, wait in 60-second steps up to 30 minutes, then STOP.
TV1's tools take their output paths as arguments: point every output at `artifacts/eng7merge/` or
`/tmp/eng7merge_*`; a default write outside the writable set is a stop-and-report. Every command under a `timeout` (a build 60 minutes, a full suite arm 60, anything else 30). Stop below
40 GB free on `/mnt/ForgeRealm` or 20 GB on `/tmp`. Never start a systemd scope. **Ceiling:** 3 hours.

## Registration checklist (order-lint)

- **L01:** git (read-only), python3, pytest, cmake and nvcc (builds only), bwrap and `forge-gpu-run` (dry run only);
  versions in `artifacts/eng7merge/INSTRUMENTS.log`.
- **L09:** M2 compares per-test-ID outcomes with TV1's comparator (`scripts/tv1r2_compare.py`) and its normalisation;
  run records and timings are excluded, as in TV1.
- **L16:** the cheapest pass would run the after arm on the before engine, or compare only ENG7's test file. Excluded:
  M1 proves each arm's engine provenance by source equality and sha256, and M2 runs the whole default suite in both
  arms.
- **L17:** n/a (no visual or experiential output).
- **L21:** `*.json` is git-ignored; the lead force-adds receipts after screening. Public remote: no personal names, no
  raw quotes, home paths as `$HOME/...`.
- **L31:** the coverage bar is TV1's and ENG7's G4 bar (the lead's, merge approved by the owner); unchanged here.
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`.
- **L56:** (a) tool slips go under Deviations: re-run and continue; (b) at most 3 repairs of your own scripts.
- **L58:** every CPU command runs with `CUDA_VISIBLE_DEVICES` empty.
- **L59:** the registration is this order's commit; the start record is the `SHIM-RUN` line of `logs/eng7merge_m1.log`.
- **L64:** reads are this worktree, the TV1-M1 and instd92d worktrees, and production (read-only git).
- **L67:** exports and two builds under `/tmp/eng7merge_*` and `tensor_cuda/build-eng7merge/`, about 8 GB; NVMe floor
  40 GB, `/tmp` 20 GB.
- **L74:** filter risk present: ENG7's and ENG6's test files hold ctypes witnesses and a preload shim. The files above
  are never opened; the suite runs them. If the run stops on the filter, the lead re-routes to a Claude seat.
- **L76:** the lead writes nothing in the writable set while you run.
- **L79 host proof:** M4's lines are TV1's GPU suite lines; prove each line's lease-side code on the host as TV1-M1 did,
  with CUDA hidden. Test modules that skip at collection without a device are listed; on the host those shards prove
  the launch path only, and the GPU run proves their collection. Multi-device or large lines: none (1 GPU, 12 GiB).
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** n/a (no earlier seal is changed; M4's lines are new).
- **L160:** new files listed by the seat (git status --porcelain -uall); the lead re-runs M2's comparison and pass rule
  from the receipts on git archive of the lead's commit.
- **L162:** oracle: production main `ed346be0` with its installed engine for every test ID, TV1's intended list;
  adaptations: ENG7's new test file is the only allowed difference (M2's pass rule).
- **All other lessons:** n/a for a check with no product change.

## Rules

Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable. NO git
writes, no subagents, no background waits. **No deletes:** never `rm`, `rmdir`, `unlink`, `git clean`, `find -delete`
or an inline delete call outside `/tmp`. **No GPU:** `CUDA_VISIBLE_DEVICES` empty; `forge-gpu-run` only with
`FORGE_GPU_DRY_RUN=1 FORGE_GPU_RUN_LOG=/tmp/eng7merge_scratch/forge.log`. RED honesty: a failed check is a result,
reported with receipts. Lean code. Prior Art Directive: name any you rely on, or "no prior art known to me".

## Done

Your final message: M1's products with sha256 and the three source-equality exits, M2's raw verdict, the pass-rule
result and counts, M3's audit and trace result, M4's staged lines with dry-run exits, deviations, prior art, and the
list of new files.
