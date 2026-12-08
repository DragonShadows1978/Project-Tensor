# APA-DS1DEF-I1 round 2, amendment A1: re-register every staged GPU line's time rails from measured times and re-seal; nothing else changes (Codex; no GPU)

Amends: `orders/APA_DS1DEF_I1_R2_LEGACY_SOURCE.md` (`8d44ed600`) and, through it, `orders/APA_DS1DEF_I1_SESSION.md`
(`6b5726c3e`). Every rule, gate, bar, writable limit and STOP of those orders holds unless this file changes it.
Registered before A1 starts; immutable. ID reuse: amendment A1 of APA-DS1DEF-I1 round 2, not a new order.

## What happened

The lead ran the round 2 seal (`STAGED_MANIFEST.json` sha256 `57240774…`) in Tensor block T16 on 2026-12-06.
- Run 1 (1759:59): `identity-01` exited 1 in its prelude (`scripts/apa_ds1def_step.py:40` requires a non-empty
  `CUDA_VISIBLE_DEVICES`; `forge-gpu-run` never sets it). The lead's launch environment now passes
  `CUDA_VISIBLE_DEVICES=0` (one GPU; ledger `a7fb2d835`). This amendment does not touch that.
- Run 2 (1803): `identity-01..03`, `pitch-01` and `pitch-02` exited 0 as registered. `pitch-03` exited 124 at its
  85-second outer `timeout` with no `exit.json`. Nothing was judged.
- **Cause (registration fault):** `apa_ds1def_register.py`'s `add()` default `rail=(90, 85)` puts 85 s on both the
  outer `timeout` of the whole line and each arm's worker `subprocess.run(timeout=row["limit_s"])`, while pitch lines run
  three arms in sequence. Larger cases cannot fit in 85 s. DS1 staged the same fixture as one `prefix` line at
  (320, 390).
- Run 2's folders are kept read-only at `artifacts/apa_ds1def_impl/r2/gpu.run2_rail85/`. The lead's copy of the
  original seal is `lead/ds1def_gpu/STAGED_MANIFEST_r2_seal_57240774.json`.

**Measured on this GPU (RTX 4070 SUPER, T16, run 2), whole-line wall times:**

| line | arms | wall | per-arm (from file times) |
|---|---|---|---|
| identity-01 / 02 / 03 | 2 | 69 s / 59 s / 17 s | - |
| pitch-01 (B=1, H=16, KVH=8, S=2048) | 3 | 22 s | 6 / 8 / 7 s |
| pitch-02 (H=16, S=8192) | 3 | 40 s | 12 / 13 / 12 s |
| pitch-03 (H=16, S=32768) | 3 | killed at 85 s | 40 / 41 s / not started |

**DS1 r15 on the same GPU** (`../tensor_fork_apa_wt_ds1port/lead/r15_queue/RUNNER_R15.jsonl`, `start` to `end` per
line, with the step taken from `artifacts/apa_ds1port_impl/STAGED_MANIFEST.json`), maximum whole-line wall times:
speed 483 s (`speed-q17-32768-11`), copy 385 s (`copy-q17-32768`), logit-cell 179 s, logit-window 117 s, identity
77 s, copy-memory 76 s, compact-timing 75 s, distinct 23 s, status 23 s, prefix 13 s.

YOUR WRITABLE TARGET is `scripts/apa_ds1def_register.py` (the rails only), `artifacts/apa_ds1def_impl/r2/` (the
re-sealed `STAGED_MANIFEST.json` and `STAGED_MANIFEST.sha256`, plus new files under `r2/a1/`), and scratch under
`/tmp/ds1def_impl_r2a1_*`. Edits and CPU runs are AUTHORIZED there. Everything else is read-only, in particular every
other script, the harness, every build, `r2/gpu.run2_rail85/` and `lead/`.

## Preflight

- creates: /tmp/ds1def_impl_r2a1_scratch/

## Amendment A1

- **A1.1, estimates.** For every staged line, write `est`, its expected whole-line wall time in seconds on this GPU, and
  its basis:
  - pitch keys `01`-`10`: `3 * t_arm + 10`, with `t_arm = 5 + 35 * (H/16) * (S/32768)` from the table above (fits 7, 13
    and 40 s at H=16); take H and S from `GEOMETRIES` in `scripts/apa_ds1def_harness/session_gpu.py`;
  - every other line: the largest whole-line time of its DS1 r15 analogue, scaled by (this line's arm count / the
    analogue's arm count) where the counts differ. Read the analogue's arm count from DS1's step script or manifest
    and cite the file and line. Map each step to an analogue and state the map. Use the analogue of the same model and
    context where DS1 has one.
  - a line with no DS1 analogue (for example `pitch-distinct`, `pitch-nonfinite`, the contracts, the suite shards):
    state an estimate and its basis from receipts you can read (for the suite shards, your G7 CPU lane's per-shard
    times or DS1's suite receipts). If neither exists, use the line's registered timeout as `est`.
- **A1.2, rails.** For every line: `T = max(registered timeout, ceil(2 * est) + 60)`. Set the outer `timeout` argv to
  `T` s and `limit_s` to `T`. Set `--min` to `T` and `--max` to `T + 40` (the default `--margin` is 30, so a line can
  always start when its full `T` fits). No other field of any row changes.
- **A1.3, nothing else moves.** Line order, labels, keys, outputs, `runs`, `controls`, `worker_exits`,
  `expected_live`, `expected_dry` and every top-level manifest field except `scripts` (the new register.py hash) and
  `head` stay byte-identical as JSON values. Write `r2/a1/RAIL_DIFF.json`: for every line, the old and new values of the
  four changed fields, and a mechanical check that nothing else differs (old manifest from the lead's copy).
- **A1.4, re-seal.** Re-run the register script to write the new `STAGED_MANIFEST.json` and `STAGED_MANIFEST.sha256`.
  Then dry-run every line once at exit 78 (`FORGE_GPU_DRY_RUN=1`, `FORGE_GPU_RUN_LOG=/tmp/ds1def_impl_r2a1_scratch/forge.log`),
  as G0 did. The step script's seal check must accept the new seal; show it on one line with
  `python3 -B -P -c` importing `check_seal` (CPU, no lease).
- **A1.5, totals.** Report Σ est and Σ T over all lines, the largest `T` and its line, and the count of lines whose
  `T` changed, by step.

## Mechanism & scope

- **Measures:** whether every staged line's time rails cover its measured or analogue wall time with a 2x margin,
  with no other change to the registration.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def/orders/APA_DS1DEF_I1_SESSION.md`
- **Exercises:** `scripts/apa_ds1def_register.py`'s rails, the re-seal, the step script's seal check, and 625 dry runs.
- **Does not cover:** any product, harness, gate, bar or expected-exit change; GPU runs (the lead's); the step script's
  visibility check (the lead's launch environment).
- **Operand census:** every consumer of `limit_s` and of the argv timeout: `scripts/apa_ds1def_step.py` (`child()`
  passes `timeout=row["limit_s"]`), the lead runner (reads `argv`), and any other reader you find with
  `grep -n "limit_s" scripts/apa_ds1def_*.py scripts/apa_ds1def_harness/*.py`. List them.
- **Baseline isolation:** as the order.
- **Required evidence:** under `artifacts/apa_ds1def_impl/r2/a1/`: `ESTIMATES.json` (per line: est, basis, analogue,
  arms), `RAIL_DIFF.json`, the dry-run log with every exit, the seal check output and the report.
- **Forbidden configuration:** as the order, plus any change to a field A1.2 does not name, and any write under
  `r2/gpu.run2_rail85/` or `lead/`.

## Registration checklist (order-lint)

- **L09:** clock files none: A1 compares JSON values, not clock-bearing files.
- **L16:** a cheap pass would raise every timeout to one large number. That is allowed if each line's `T` follows
  A1.2. The guard is that A1.2 fixes the formula and `RAIL_DIFF.json` shows that only the four fields changed.
- **L38:** no test changes.
- **L59:** the registration is this file's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1def_impl_r2a1.log`.
- **L67:** no builds; the new seal is about 12 MB; dry runs write only to scratch. Free space now: 114 GB on
  `/mnt/ForgeRealm`.
- **L114:** big jobs none; the register run and the dry runs are each under 1 GB; none needs systemd in the seat.
- **L118:** consumers of the changed fields are listed under Operand census above.
- **L164:** floors: none needed (no job over 1 GB).
- **L79 (run time):** each line's `--min` is `T`, and `T` is at least `2 * est + 60`, with `est` from A1.1's basis
  (measured run 2 times or the DS1 r15 analogue). Retry rule unchanged: the lead's runner retries only a line that did
  not run under the lease (rc 75 or 76 with no `ran` row) and moves that attempt's folder aside; a 124 under the lease
  stops the run.
- **L79 budget:** every line has `--min T <= --max (T + 40) - margin 30`, and A1.4's dry-run JSON shows
  `budget >= min` for every line.
- **L79 (lease side):** the lead runs it after the re-seal, not the seat: one row per distinct step and run list, from
  the sealed argv with the device nodes absent (bubblewrap `--dev /dev`) and a stand-in lease check, with a tmpfs over
  `r2/gpu/`.
- **L167:** scripts/apa_ds1def_register.py: grep `grep -n "apa_ds1def_register" scripts/apa_ds1def_*.py
  scripts/apa_ds1def_harness/*.py` -> 0 records, and `grep -c "apa_ds1def_register"
  artifacts/apa_ds1def_impl/r2/STAGED_MANIFEST.json` -> 1 record (its `scripts` pin, `875a5161…`); changed: that
  `scripts` pin, `head`, the four rail fields of every line A1.2 changes, `STAGED_MANIFEST.json` and `.sha256`;
  unchanged: `receipt_pins` (register.py is not a pinned receipt), `patch_sha256` and `tokens_sha256` (no product or
  input change), `builds` (no rebuild), every other script pin (no other script changes). The seat repeats both greps
  and adds a key-by-key comparison of the old and new manifests in `RAIL_DIFF.json`.
- **L56:** as the order; repairs allowance 2 for A1. A1 has no data gate. The STOP list is the free-space stops, the
  wall and a failed `RAIL_DIFF.json` check.
- **All other lessons:** as answered in the order, unchanged.

## Rules

As the order. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU: every command
runs with `CUDA_VISIBLE_DEVICES` empty. Lean code. Prior Art Directive. RED honesty. This order is immutable.
**Ceiling:** 2 hours. Your final message is the report; also write `artifacts/apa_ds1def_impl/r2/a1/REPORT.md`.

## Done

Under `artifacts/apa_ds1def_impl/r2/a1/`: the estimate table with bases and the step-to-analogue map, the rail diff and
its check, the new seal sha256, 625 dry-run exits, the seal-check output, A1.5's totals, deviations, the CHANGELOG
entry and every file written.
