# TV1-M1: check TV1 merged onto production main d92d6108 (ENG6) before integration: CPU suite per test ID and staged GPU lines, with TV1's own tools (Codex; no product or test edits)

Follows: TV1 round 2 (branch `tv1r2`, last commit `f5d665bb1`; gates measured against production main `7a21f68e`). The
owner approved merging TV1 into production (option A, 2026-12-01 22:19). Since TV1's gates, production main moved to
`d92d6108` (the ENG6 merge: operand contracts in the engine, a new test file). The lead's trial merge is `eb93c20a5` on
branch `tv1merge` (this worktree): `d92d6108` merged into `f5d665bb1`, no conflicts. Its diff against `d92d6108` is
exactly TV1's 35 files.
ID reuse: none

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1merge`
(branch `tv1merge`), limited to: new `scripts/tv1merge_*` files (only if TV1's tools cannot take an argument you need),
`artifacts/tv1merge/` (new), build trees `tensor_cuda/build-tv1merge/`, and scratch under `/tmp/tv1merge_*`. Point
`TMPDIR` at the scratch. Edits, builds and dry runs there are AUTHORIZED. **No product or test file changes. No GPU.**

**Read-only:** every other file here; the TV1 worktree
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2` (its `artifacts/tv1r2/` receipts,
intended lists and plans); the lab build worktree
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_instd92d` (the `d92d6108` engine and
tc_signal modules production installed); and the production repository (read-only git). Never walk `/`, `/mnt` or
`/mnt/Shared` recursively.

## Preflight

- creates: /tmp/tv1merge_scratch/

## Why

TV1's bar was that every test passing on production still passes, with only the 50 registered moves leaving the
default run. That was measured against `7a21f68e`. On the merged tree:
- TV1's rewritten tests now run on ENG6's engine, which refuses some operands before any work;
- ENG6's new test file (`tensor_cuda/tests/test_eng6_operand_contracts.py`) must run from a clean checkout like the rest.

The file sets are disjoint, so git cannot show either interaction. The suite can.

## Checks

- **M1, products.** Both arms use the same engine products, built from `d92d6108`:
  - the packed engine and tc_signal modules from the instd92d worktree, with sha256 recorded;
  - a non-packed engine module (for the tests that read `APA_P1F1_NON_PACKED_MODULE`), built from a git archive export of
    `d92d6108` with TV1's non-packed build recipe, under `tensor_cuda/build-tv1merge/`.
  Write a products manifest in TV1's format for these.
- **M2, CPU suite per test ID (the acceptance test).** Use TV1's export, suite and compare tools (`scripts/tv1r2_*`),
  with git archive exports and no patch:
  - before: `d92d6108`; after: `eb93c20a5`; both with M1's products;
  - TV1's CPU comparison with TV1's registered intended list (`artifacts/tv1r2/f1/INTENDED_CHANGES_F1A2.json`, the 50
    moves).
  Pass: the comparison passes with 0 unexpected differences, and every ID that passes in the before arm passes in the
  after arm except the 50 registered moves. ENG6's test IDs must give the same outcomes in both arms.
- **M3, clean-checkout reads.** Run TV1's read audit (or its trace) on the after export for
  `tensor_cuda/tests/test_eng6_operand_contracts.py`. It must read no file git does not track in the export. Python's
  own start-up files are the audit's known false positives (TV1-R2 register item); list any other read.
- **M4, GPU lines (staged).** Stage TV1's GPU suite comparison, before `d92d6108` against after `eb93c20a5`, restricted to
  the shards holding TV1's changed test files and ENG6's test file, with M1's products. Use TV1's GPU plan format and
  tools. Dry-run each line once to exit 78. The registered reading is TV1's GPU comparison's: pass with 0 unexpected.
- **M5:** writes only in the writable set; no GPU; no git writes; nothing deleted.

**Registered acceptance:** your part passes when M1 to M3 and M5 pass and M4's lines are staged and dry-run clean. The
check passes when the lead's M4 GPU lines pass. **If M2, M3 or M4 shows any unexpected difference, stop and report it:
a fix goes to a TV1 fix round, never into this one.**

## Mechanism & scope

- **Measures:** whether TV1's coverage bar still holds on the merged tree, against the new production main.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1r2/orders/TV1_R2_REWRITE_AND_RETIRE.md`
- **Exercises:** the production suite on both exports, TV1's comparison tools, ENG6's test file, and the staged GPU lines.
- **Does not cover:** product behaviour (unchanged by TV1); GPU runs (the lead runs them); the merge itself; promotion.
- **Operand census:** every test file in the 35-file diff and ENG6's test file, each with its shard.
- **Baseline isolation:** before is production main `d92d6108`; after is the trial merge `eb93c20a5`.
- **Required evidence:** under `artifacts/tv1merge/`: the products manifest with sha256, the non-packed build receipt,
  both exports' receipts, both CPU suite receipts, the CPU comparison, the M3 trace, the staged GPU lines with dry-run
  exits, and the report.
- **Forbidden configuration:** any product or test edit; different products in the two arms; a gate on the working
  tree; an intended list other than TV1's registered one.

## Machine rules

At most one CPU-busy job at a time under `nice -n 19`; builds at most `-j4`; each started with `MemAvailable` at or
above 12 GB. Every command under a `timeout` (a build 60 minutes, anything else 30; a full suite arm 60). Stop below
40 GB free on `/mnt/ForgeRealm` or 20 GB on `/tmp`. Never start a systemd scope. **Ceiling:** 3 hours.

## Registration checklist (order-lint)

- **L01:** git (read-only), python3, pytest, cmake and nvcc (the non-packed build only), bwrap and `forge-gpu-run`
  (dry run only); versions in `artifacts/tv1merge/INSTRUMENTS.log`.
- **L09:** M2 compares per-test-ID outcomes with TV1's comparator (`scripts/tv1r2_compare.py`) and its normalisation;
  run records and timings are excluded, as in TV1.
- **L16:** the cheapest pass would compare only the 35 changed files. Excluded: M2 runs the whole default suite in both
  arms, and ENG6's IDs must match.
- **L17:** n/a (no visual or experiential output).
- **L21:** `*.json` is git-ignored; the lead force-adds receipts after screening. Public remote: no personal names, no
  raw quotes, home paths as `$HOME/...`.
- **L31:** the coverage bar is TV1's (the lead's, as approved by the owner); unchanged here.
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`.
- **L56:** (a) tool slips go under Deviations: re-run and continue; (b) at most 3 repairs of your own scripts.
- **L58:** every CPU command runs with `CUDA_VISIBLE_DEVICES` empty.
- **L59:** the registration is this order's commit; the start record is the `SHIM-RUN` line of `logs/tv1merge_m1.log`.
- **L64:** reads are this worktree, the TV1 and instd92d worktrees, and production (read-only git).
- **L67:** exports and the non-packed build under `/tmp/tv1merge_*` and `tensor_cuda/build-tv1merge/`, about 6 GB;
  NVMe floor 40 GB, `/tmp` 20 GB.
- **L74:** filter risk none (a differential suite run with existing tools).
- **L76:** the lead writes nothing in the writable set while you run.
- **L79 host proof:** M4's lines are TV1's GPU suite lines; prove each line's lease-side code on the host as TV1's
  F-rounds did, with CUDA hidden. Test modules that skip at collection without a device are listed; on the host those
  shards prove the launch path only, and the GPU run proves their collection. Multi-device or large lines: none
  (1 GPU, 12 GiB).
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** n/a (no earlier seal is changed; M4's lines are new).
- **L160:** new files listed by the seat (git status --porcelain -uall); the lead re-runs M2's comparison from the
  receipts on git archive of the lead's commit.
- **L162:** oracle: production main `d92d6108` for every test ID, TV1's intended list for the 50 moves; adaptations: none.
- **All other lessons:** n/a for a check with no product change.

## Rules

Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable. NO git
writes, no subagents, no background waits. **No deletes:** never `rm`, `rmdir`, `unlink`, `git clean`, `find -delete`
or an inline delete call outside `/tmp`. **No GPU:** `CUDA_VISIBLE_DEVICES` empty; `forge-gpu-run` only with
`FORGE_GPU_DRY_RUN=1 FORGE_GPU_RUN_LOG=/tmp/tv1merge_scratch/forge.log`. RED honesty: a failed check is a result,
reported with receipts. Lean code. Prior Art Directive: name any you rely on, or "no prior art known to me".

## Done

Your final message: M1's products with sha256, M2's comparison verdict and counts, M3's trace result, M4's staged lines
with dry-run exits, deviations, prior art, and the list of new files.
