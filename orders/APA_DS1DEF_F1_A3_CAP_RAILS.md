# APA-DS1DEF-F1 amendment A3: re-register the 25 unfinished consumer-capacity speed lines' rails from measured T17 times and re-seal; finished rows stay byte-identical (Codex; no GPU)

Amends: `orders/APA_DS1DEF_F1_FIXES.md` (`a292aa86e`) and its ruling 1 (`6ae9a9376`). Every rule, writable limit, gate
and STOP of F1 holds unless this file changes it. Registered before A3 starts; immutable. ID reuse: amendment A3 of
APA-DS1DEF-F1, not a new order.

## What happened

The lead's GPU run of the F1 seal `f6878c65…` in T17 (resumed at 1000 EST, 2026-12-07) passed 648 lines with every
exit as registered: all 625 lines carried from round 2, and the first 23 of F1.11's 48 consumer-capacity speed lines.
`speed-q17-8192-c32768-12` exited 124 at 1747 on its 500-second outer timeout. Nothing was judged.

**Cause (registration fault: unmodeled setup time).** F1's register set each capacity cell's `est` from its matching
stop-row cell. But each capacity line's wall time is dominated by per-arm model loading under host IO contention.
The arm logs show "Loading weights" at 2 to 11 seconds per tensor for 311 tensors; host `/proc/pressure/io` read
`full avg60=28.72` at 1749, with 5 GB of page cache.

Measured whole-line wall times in T17 (lead runner log `<lead-scratch>/ds1def_gpu_runner_f1.log`):

| cell | lines | wall seconds |
|---|---|---|
| speed-q17-2048-c32768 | 12 | 166, 309, 233, 181, 352, 403, 213, 316, 203, 250, 257, 185 |
| speed-q17-8192-c32768 | 11 of 12 | 174, 220, 195, 362, 272, 206, 272, 392, 246, 304, 320; block 12 killed at 500 |
| stop-row cells, for comparison | 60 | 39 to 259 |

The timed quantities did not change with capacity:
- FLASH attention is 4.1 to 4.6 ms per token at capacity 32768, against 4.1 ms at stop-row capacity;
- SESSION attention is 5.1 to 5.3 ms against 5.0 to 5.2 ms.

YOUR WRITABLE TARGET is `scripts/apa_ds1def_register.py` (rails only), `artifacts/apa_ds1def_impl/f1/r2/` (the
re-sealed `STAGED_MANIFEST.json` and `.sha256`, the amendment file named in A3.3, and new files under `f1/r2/a3/`),
and scratch under `/tmp/ds1def_f1a3_*`. Everything else is read-only, in particular `f1/r2/gpu/` and `lead/`.

## Preflight

- creates: /tmp/ds1def_f1a3_scratch/

## Amendment A3

- **A3.1, the rows that change.** Exactly 25 rows change: `speed-q17-8192-c32768-12` and all 24 lines of
  `speed-q4-2048-c16384-*` and `speed-q4-8192-c16384-*`. For each one, set the outer `timeout` and `limit_s` to
  `T = 1100`, `--min` to 1100 and `--max` to 1140. Basis: `2 * 520 + 60`, where 520 s is a lower bound on the measured
  worst case, since block 12 was still running at 500.
- **A3.2, nothing else moves.** Every other row stays byte-identical as JSON values, including the 23 finished q17
  capacity rows, which passed under T = 500. So do every top-level field except `scripts` (the register.py pin) and
  `head`, and every suite shard. Write `f1/r2/a3/RAIL_DIFF.json`: the 25 rows' old and new values of the four rail
  fields, plus a mechanical check against a copy of the current seal that nothing else differs. Make that copy first,
  only by copying: `cp artifacts/apa_ds1def_impl/f1/r2/STAGED_MANIFEST.json /tmp/ds1def_f1a3_scratch/STAGED_MANIFEST_F1.json`
  (sha256 `f6878c654fcdebd83edb5da62bf73f80129b7ef686df9c58a6014c2df54dbc19`).
- **A3.3, re-seal and amendment binding.** Re-run the register script to write the new `STAGED_MANIFEST.json` and
  `.sha256`. Then carry the active harness amendment over to the new seal: rename (with `mv`, never delete)
  `f1/r2/STAGED_AMENDMENT_05.json` to `f1/r2/SUPERSEDED_STAGED_AMENDMENT_05_sealf6878c65.json`, and write
  `f1/r2/STAGED_AMENDMENT_06.json` with the same content, `original_manifest_sha256` set to the new seal, and a
  `rebinds` record. Dry-run the 25 changed lines at exit 78 (`FORGE_GPU_DRY_RUN=1`,
  `FORGE_GPU_RUN_LOG=/tmp/ds1def_f1a3_scratch/forge.log`), and show `budget >= min` for each. Show that `check_seal()`
  accepts the new seal, on one `python3 -B -P -c` line (CPU, no lease).

## Mechanism & scope

- **Measures:** whether the 25 unfinished capacity lines' rails cover their measured wall time under host contention
  with a 2x margin, with no other registration change.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def/orders/APA_DS1DEF_F1_FIXES.md`
- **Exercises:** the register script's rails for those 25 rows, the re-seal, the amendment binding, 25 dry runs and the
  seal check.
- **Does not cover:** any product, harness, gate, bar or expected-exit change; GPU runs (the lead's; the lead keeps the
  648 finished lines, whose rows A3.2 holds byte-identical).
- **Operand census:** the readers of `limit_s` and of the argv timeout, as in A1: `scripts/apa_ds1def_step.py`
  (`child()`), the lead runner, and any other found by `grep -n "limit_s" scripts/apa_ds1def_*.py
  scripts/apa_ds1def_harness/*.py`. List them.
- **Baseline isolation:** as F1: B is main `6010c96e`.
- **Required evidence:** under `f1/r2/a3/`: `RAIL_DIFF.json`, the 25 dry-run exits, the seal-check output and the
  report.
- **Forbidden configuration:** as F1, plus any change outside A3.1's 25 rows and A3.2's list, any write under
  `f1/r2/gpu/` or `lead/`, and deleting any file.

## Registration checklist (order-lint)

- **L09:** clock files none: A3 compares JSON values.
- **L16:** a cheap pass would raise every line's rails. Excluded: A3.1 names the 25 rows, and A3.2's check fails on any
  other change.
- **L59:** the registration is this file's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1def_f1_a3.log`.
- **L67:** no builds; the new seal is about 12 MB. Free space: about 50 GB on `/mnt/ForgeRealm`.
- **L114:** big jobs none; none needs systemd in the seat.
- **L118:** consumers of `limit_s` and the timeout are listed under Operand census.
- **L164:** floors: none needed (no job over 1 GB).
- **L167:** scripts/apa_ds1def_register.py: grep `grep -c "apa_ds1def_register"
  artifacts/apa_ds1def_impl/f1/r2/STAGED_MANIFEST.json` -> 1 record (its `scripts` pin); changed: that pin, `head`, the
  four rail fields of the 25 rows, `STAGED_MANIFEST.json` and `.sha256`, and the amendment binding; unchanged: every
  other row (A3.2), `receipt_pins`, `patch_sha256`, `tokens_sha256` and `builds` (no product, input or build change),
  every other script pin.
- **L79 budget:** each changed row has `--min 1100 <= --max 1140 - margin 30`; T17's runner margin is 1200 s.
- **L79 (run time):** `T = 1100 >= 2 * 520 + 60`, from the measured T17 wall times above.
- **L79 (host proof):** n/a for A3 (no harness or operand change; F1's host proof stands).
- **L79 (lease side):** the lead re-runs the changed speed rows' sealed argv in bubblewrap with `--dev /dev`, as for
  F1 (`lead/ds1def_gpu/hostproof/`).
- **L56:** as F1; repairs allowance 1. A3 has no data gate. The STOP list is the free-space stops, the wall and a failed
  `RAIL_DIFF.json` check.
- **All other lessons:** as answered in F1 and the I1 order, unchanged.

## Rules

As F1. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. **Ceiling:** 1 hour.
Your final message is the report; also write `artifacts/apa_ds1def_impl/f1/r2/a3/REPORT.md`.

## Done

Under `f1/r2/a3/`: the rail diff and its check, the new seal sha256, the amendment rebinding, 25 dry-run exits, the
seal-check output, deviations, the CHANGELOG entry and every file written.
