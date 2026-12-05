# ENG7-PX Amendment 3: fix the two harness faults the lead's GPU smoke found (mixed-line control path, suite lease check), prove them on the host, re-stage (Codex; no GPU)

Amends: `orders/ENG7_PX_CAUSAL_FIXES.md` (`24ff6e6cc`), Amendment 1 (`423ec3b5f`) and Amendment 2 (`cd9b1b66c`). They
stand except where this amendment replaces them. This file is registered before the round resumes and is immutable.

YOUR WRITABLE TARGET is the order's writable set in
`/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng7px` (the `scripts/eng7_*` files,
`artifacts/eng7/`, `logs/eng7_*`) and the scratch `/tmp/eng7_scratch/`. Edits and dry runs there are AUTHORIZED. Product
files are read-only in this round. No GPU.

## Why

The lead ran one staged line of each kind from `artifacts/eng7/r3/GPU_LINES.json` (round 3, `8ffb84047`; lead L160
`6a20345b2`) on the GPU. Receipts are under `artifacts/eng7/r3/device/`.
- **Seven of nine passed:** gw, zero, g2, cost, sign, scan and visibility each gave their registered verdict.
- **Two failed on harness faults:**
  1. **`eng7-B-mixed-legacy_float32` (kind `mixed`).** A04's precondition reads the positive control at
     `w.reg.ART / "gpu/positive_float32/result.json"`. Inside `setup()` that resolves under the build export
     (`/tmp/eng7_scratch/r3/B/artifacts/px1/gpu/...`), but this harness writes each arm's results under
     `artifacts/eng7/r3/device/<arm>/gpu/`. FileNotFoundError. The 18 mixed lines depend on this path. `M04`'s
     `MATCH_BASELINE_LEAK` lines also depend on Build B's mixed results.
  2. **`eng7-G4-B` (kind `suite`).** `eng7_gpu_suite.py:22` (copied from `scripts/eng7_suite.py`) calls
     `forge-gpu-lease-check` by bare name. The suite runs with a PATH that does not hold `~/.local/bin`, so it fails
     with FileNotFoundError before any test. Both suite lines are affected.
- **Lines still to run:** the lead is running every other line now (kinds gw, zero, g2, cost, sign, scan and visibility).
  Their receipts stand if this round leaves their inputs byte-identical.

## Amendment A3

- **A3.1, the control path.** A04's precondition reads the same arm's positive-control result where this harness
  writes it: `artifacts/eng7/r3/device/<arm>/gpu/positive_float32/result.json`. The `MATCH_BASELINE_LEAK` check keeps
  reading Build B's mixed result under `device/B/gpu/`.
- **A3.2, ordering.** Record each line's prerequisites in `GPU_LINES.json` as an `after` list, for example
  `eng7-B-positive_float32` before every B mixed line, and B's mixed line for each key before M04's matching line. A
  line with a missing prerequisite result refuses before the lease, naming the missing file.
- **A3.3, the suite's lease check.** Call `forge-gpu-lease-check` by absolute path, resolved and pinned at staging, or
  keep the caller's PATH. Census every other subprocess call in the staged harness that relies on PATH, and fix each one
  the same way.
- **A3.4, host proof (L79 extension, new gate H1).** For the `mixed` and `suite` steps, run all operand preparation and
  path resolution on the CPU build, up to the first GPU-only call, and assert each entry's documented preconditions:
  - every file a line reads exists, or is produced by a line in its `after` list;
  - every executable it calls resolves.
  Go through a CPU harness entry, not the step script. Receipt: `artifacts/eng7/r4/HARNESS_HOST_CHECK_A3.json`, one row
  per step and call site.
- **A3.5, re-stage.** Re-stage only the lines whose inputs change, and list every line that reads a changed file (L118).
  Lines with byte-identical inputs keep their staging, and the lead's receipts for them stand. Dry-run each re-staged
  line once.
- **Unchanged:** product code, every expected verdict, the cases and the operands.

## Gates

- **H1:** every row of `HARNESS_HOST_CHECK_A3.json` passes.
- **G0:** each re-staged line dry-runs to its registered exit, and the A3.5 list matches the diff.
- **G6:** writes only in the writable set; no GPU; no git writes; nothing deleted.
- **Not re-run:** G1 and G4 CPU. No product file changes; show it from the diff.

**Registered acceptance:** the seat's part passes when H1, G0 and G6 pass and the diff touches no product file. The round
is accepted when the lead's GPU re-runs of the 18 mixed lines and the 2 suite lines give their registered verdicts.

## Mechanism & scope

- **Measures:** whether the mixed and suite lines read their prerequisites and call their tools where the harness puts
  them, proven on the host before the GPU.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng7px/orders/ENG7_PX_A2_A02_CALLERS.md`
- **Exercises:** `scripts/eng7_step.py`'s mixed path, `scripts/eng7_suite.py` and its staged copy, `GPU_LINES.json`, H1
  and the re-staged dry runs.
- **Does not cover:** product code; the other kinds' lines (they are running); the review.
- **Operand census:** every read of a result path and every subprocess call in the mixed and suite paths (file:line).
- **Baseline isolation:** as the order: `be1ef7b55` is Build B.
- **Required evidence:** the census, `HARNESS_HOST_CHECK_A3.json`, the `after` lists, the re-staged lines with dry-run
  exits, and the report.
- **Forbidden configuration:** a product edit; changing an expected verdict or a case; a knob that skips a check.

## Registration checklist (order-lint)

- **L01:** instruments as the order; record versions in `artifacts/eng7/r4/preflight_L01_A3.txt`.
- **L16:** the cheapest pass would hard-code the B paths. Excluded: H1 covers every arm's mixed lines and both suite
  lines.
- **L17:** n/a (no visual or experiential output).
- **L48:** every staged line still runs as written from the worktree root through the real `forge-gpu-run`.
- **L56:** the repair allowance restarts at 3.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of `logs/eng7_r4.log`.
- **L67:** NVMe floor 20 GB with a wait (L164); `/tmp` 20 GB stop.
- **L74:** filter risk none (as the order).
- **L76:** the lead writes nothing in the writable set while you run. The lead's GPU runner writes only under
  `artifacts/eng7/r3/device/`. Do not edit or move anything there.
- **L79 host proof:** 2 steps (mixed, suite) x every call site in their paths, prepared on the CPU build at each line's
  registered operand -> `artifacts/eng7/r4/HARNESS_HOST_CHECK_A3.json`; preconditions from the PX1 A04 contract and the
  lease-check contract; multi-device or large lines: none (1 GPU, 12 GiB).
- **L114:** big jobs seat launched in a MemoryMax=14G scope; none needs systemd in the seat.
- **L118:** A3.5's list.
- **L160:** new files listed by the seat (git status --porcelain -uall); lead re-runs H1 on git archive of the lead's
  commit.
- **L162:** as Amendment 2. A3.1 and A3.3 adapt the copied A04 and suite harness's paths only; each is recorded with its
  reason.
- **All other lessons:** as answered in the order and Amendments 1 and 2, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. RED honesty. Read
the order, Amendments 1 and 2, your round-3 report and the lead's smoke receipts first. Ceiling: 2 hours.

## Done

The order's report, completed: the census, each fix with file:line, H1's table, the `after` lists, the re-staged lines
with dry-run exits, the proof that no product file changed, deviations, and the CHANGELOG entry.
