# APA-DS1PORT-I1 Amendment 14, round 2: re-register the compact-timing instrument after r12's invalid A/A null (three-arm lines B, B', P under all six orders; 36 blocks per cell; the null and P/B pairs come from the same lines; quiet-machine gate); stage r13 (Codex; no GPU)

Amends: `orders/APA_DS1PORT_I1_A14_COMPACT_TIMING_INSTRUMENT.md` (`428fdabbd`). The live tree is r12 as the lead applied
it (`040a15b0d`, seal `9b677c35`), with the lead's L160 at `8901fbc18`. The r12 null receipts are `7f5d92eb0` (base for
G3: record HEAD when you start). A14.4's sealed rule fired: the null was invalid, so the P/B lines did not run and the
instrument returns to the lead. A14 stands except where this round changes it. This file is registered before the round
starts and is immutable. **A6.1's bar is unchanged: the upper bound of P/B is at most 1.05 in every cell.**

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`,
limited to the new folder `artifacts/apa_ds1port_impl/r13_staging/` and scratch under `/tmp`, with the same limits as
A14: staged payload only, no product edit, no build, no GPU, and the live seal files, every file they hash, the live
build trees and `gpu/` untouched.

## Why (r12's null, `lead/r12_queue/COMPACT_NULL_R12.json`)

- **6 of 10 cells invalid.** The upper bounds of A1/A2 or A2/A1 run 1.062 to 1.081, in eb3 q17 2048, eb3 q4 2048,
  eb4 q17 2048, eb4 q17 8192, eb4 q4 2048 and eb4 q4 8192. Block CV is 1.0% to 10.4%.
- **The noise is between processes, not within them** (lead calibration on the null's own `sub_ms`):
  - within one arm the 8 sub-loops vary 0.9% to 3.5% (median CV per cell);
  - between arm processes the block CV is 2.2% to 10.4% (5.7% to 10.4% in the six invalid cells);
  - a robust block statistic does not fix it: the median of `sub_ms` gives null upper bounds of 1.012 to 1.076, and
    the minimum gives 1.004 to 1.085.
  So the fix is more independent process pairs, measured under the same conditions as the comparison.
- **Lead scheduling deviation in r12.** The lead's CPU-heavy OKT1 seat ran from 1653 and overlapped null lines in six
  cells. Two of the four cells that ran with no overlap also failed. This repeats r9's lesson (timing lines overlapped
  a seat), and the quiet gate below turns it into a check.
- **The machine:** an AMD Ryzen 5 3600 (6 cores, 12 threads) on the `powersave` governor (amd_pstate). Clock pinning
  needs root and is not used.

## Amendment A14, round 2

- **A14r2.1, three-arm lines.**
  - **The lines:** 360 new lines, `compact-tri-<entry>-<model>-<length>-<nn>` (`nn` 01 to 36, every entry and cell of
    A6.1). Step `compact-timing`, key `<entry>/<model>/<length>/<nn>/tri`, folder suffix `-r13`.
  - **The arms:** each line runs three arms: Build B with role `A1`, Build B with role `A2`, and Build P with role `''`.
    The arm order is permutation `(nn-1) % 6` of `itertools.permutations((('B','A1'), ('B','A2'), ('P','')))`.
  - **Records:** `B-A1-compact-block.json`, `B-A2-compact-block.json` and `P-compact-block.json`, produced by A14's
    instrument unchanged (1.0 s minimum warmup, R per cell, 8 synchronized sub-loops, the same record fields).
  - **Diagnostics added to each record, not scored:** the CPU the arm ran on at start and at end (field 39 of
    `/proc/self/stat`); `/proc/loadavg` at start and at end; and the GPU SM and memory clocks at start and at end, from
    one `nvidia-smi --query-gpu=clocks.sm,clocks.mem --format=csv,noheader` each.
  - **Lease, timeout and exits:** `forge-gpu-run --min 90 --max 540` and `timeout 210s` (three arms), expected live 0,
    expected dry 78. The new lines do not join `base_ok`.
  - **Superseded lines:** the 120 r12 compact-timing P/B lines (never run) gain
    `not_runnable: "superseded by A14 round 2"`. The 120 r12 null lines carry as receipts.
- **A14r2.2, the scorer** (`apa_ds1port_score.py`).
  - **`--compact-tri-null`:** per cell, the 36 block pairs (A1, A2), with the two-sided rule of A14.3. The upper bounds
    of A2/A1 and A1/A2 must both be at most `null_upper95_max` (1.05). `pid` values must differ.
  - **`--compact-tri`:** per cell, the block B value is the mean of the A1 and A2 records' `ms_per_call`. The pairs
    (B value, P) give the P/B upper bound, which must be at most `upper95_max` (1.05).
  - **Estimator:** `paired()` generalized to n = 36 blocks. Seed 20261130, 50,000 draws, the upper one-sided 95% bound
    as the `higher` quantile, the ratio of arithmetic means. For n = 12 it must reproduce A14's `paired()` exactly.
  - **Checks:** `steps == R` and `warmup_ms >= 1000` for every record; the population check across all 108 records of
    a cell; and module checks per build.
  - **Reports, not gated:** the block triples, the median block ratios, the count of slower blocks, and the
    diagnostics' ranges per cell.
- **A14r2.3, the sealed GPU rule** (registered now for the lead's run).
  1. **Quiet gate, in the lead's runner.** Before each line:
     - no Tensor seat is running (no process whose command line holds `codex-shim.sh`, and no running systemd user
       unit whose name ends in `-seat`, `-seat-r2` or `-seat-r3`);
     - the 1-minute load average is at most 4.0.
     The runner waits in 60-second steps up to 15 minutes. If the machine is still not quiet, it runs the line and
     records `quiet: false`. Report the count.
  2. **Order of runs:** the 360 lines, then `--compact-tri-null`.
  3. **Every null cell valid:** score `--compact-tri`. Every cell passing closes DS1PORT-COMPACT-TIMING. Any failing
     cell is a measured regression under a valid instrument: an acknowledged defect for A15, with the bar unchanged.
  4. **Any null cell invalid:** the lead does not open any `P-compact-block.json` or score `--compact-tri`. The
     instrument returns to the lead, and r7's result stays the defect record.
  5. **A14.4's sanity band** (0.5 to 2.0 times r7's B mean) on the mean of A1 and A2, and the rule that every line
     gives exit 0, both stand.
- **A14r2.4, the r13 re-seal.**
  - **New:** the 360 tri lines.
  - **Superseded:** the 120 r12 compact-timing lines, marked `not_runnable` as above.
  - **Carried:** everything else, under the same ruling as A14.5 (the changed scripts are integrity pins, and no other
    line imports `compact_timing.py` or the scorer). Any other digest change is a stop.
  - **Mechanics:** a new `reseal_r13` from the r12 manifest (asserts sha256 `9b677c35bdf48733efd4f6ded015a90c39445448ffc1b6186d0e79bd8e623f6a`).
    The changed `scripts` pins may include only `compact_timing.py`, `apa_ds1port_score.py`, `apa_ds1port_step.py`
    and `apa_ds1port_seal.py`. The `compact_timing` registration gains `tri_blocks` (36) and `tri_arm_orders` (the six
    permutations), and every existing key keeps its value. The step's line-name rule accepts `-r13`, and the CLI gains
    `--reseal-r13 R12_MANIFEST`.
  - **Dry runs:** all 360 lines dry-run to exit 78.
  - **Staging:** under `r13_staging/`: the payload, manifest, sidecar, `APPLIED.sha256`, `LIVE_BEFORE.sha256`,
    `NEW.tsv`, `SUPERSEDED.tsv`, `CARRIED.tsv`, `DRY_RUNS.jsonl` and `APPLY_R13.md`. Do not execute `APPLY_R13.md`.

## Gates

- **G1, host proof (CUDA hidden).**
  - **The estimator:** `paired()` at n = 12 equals A14's on r7's block pairs (10 cells, exact float equality).
  - **The tri scorer on stand-in record sets:**
    - (a) identical triples: null passes and P/B ratio 1.0;
    - (b) A2 at +10%: null fails;
    - (c) A2 at -10%: null fails;
    - (d) P at +10% with A1 equal to A2: null passes and P/B fails;
    - (e) a record with `warmup_ms < 1000`: refused;
    - (f) A1 and A2 with the same `pid`: refused;
    - (g) 35 blocks in a cell: unscored, never passed.
  - **The arm orders:** the step's arm list for `nn` 1 to 6 is the six permutations, in order. Drive the step's arm
    loop with stand-in arms.
  - **The diagnostics:** fields are present on a stand-in run with `nvidia-smi` absent, recorded as null, never as a
    failure.
- **G2, unchanged parts:** `CELLS`, `ENTRIES`, `MODELS`, `operands()`, `measure()` and the entry call are AST-identical
  to r12's.
- **G3, G4, H1, H2, G6:** as A14, for r13 (H2 over the 360 new lines; H1's compact rows equal the pinned record).

**Registered acceptance.** Your part passes when G1 to G4, G6, H1 and H2 pass. The round is accepted when:
- the lead applies r13 and its L160 passes;
- every tri-null cell is valid;
- every P/B cell holds the 1.05 bar.
If a null cell is invalid, the round is not accepted. If a P/B cell fails under a valid null, the instrument is accepted
and DS1PORT-COMPACT-TIMING stays an acknowledged defect for A15.

## Mechanism & scope

- **Measures:** as A14, with the instrument's noise floor (an A/A pair of Build B) measured in the same lines and
  leases as each P/B pair.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A6_REVIEW_FINDINGS.md`
- **Exercises:** the three-arm step dispatch, the tri scorer, the diagnostics, the r13 seal, the dry runs, H1 and H2.
- **Does not cover:** as A14; also clock pinning (needs root) and other sessions' load (gated only through the load
  average).
- **Operand census:** as A14 (`operands()` unchanged, G2).
- **Lead premises (L99), checked before sealing:**
  - r12's null numbers (`lead/r12_queue/COMPACT_NULL_R12.json`);
  - the within-arm against between-process CV split, and the median and minimum statistics, from the lead's calibration
    on the r12 null `sub_ms` (the per-cell figures quoted in Why);
  - the CPU and governor (`lscpu`, `scaling_governor`);
  - `apa_ds1port_score.py` asserts `blocks == 12` (`:54`), which A14r2.2 leaves for the 2-arm modes and does not use
    for the tri modes.
- **Baseline isolation:** main `7a21f68e` is Build B; the P build tree is unchanged; no rebuild.
- **Required evidence:**
  - `PORT_A14R2.patch`;
  - G1's rows and the refusal messages;
  - G2's AST check;
  - H1 and H2 receipts;
  - the r13 manifest, sidecar and `APPLY_R13.md`;
  - the new, superseded and carried lists;
  - the 360 dry-run exits;
  - live seal hashes before and after;
  - the report.
- **Forbidden configuration:**
  - as A14;
  - fewer than 36 blocks in a scored cell;
  - scoring the P/B pairs, or opening a P record, while a tri-null cell is invalid;
  - an arm order other than the six permutations;
  - a gate that drops lines for load (lines are flagged, never dropped).

## Registration checklist (order-lint)

- **L16:** the cheapest passes, and what excludes each:
  - **An A1 and A2 that read the same process or record.** Excluded by the `pid` refusal (G1 f).
  - **A P/B ratio taken against only the faster B arm.** Excluded: the B value is the mean of A1 and A2 (A14r2.2).
  - **Fewer blocks than registered.** Excluded by G1 g.
  - **Quieting noise by dropping loaded lines.** Excluded: lines are flagged, never dropped.
- **L36 (timing):** the noise is stated from r12's null. Between-process block CV is 2.2% to 10.4%, and within-arm CV 0.9% to 3.5%.
  At 36 pairs and 10% CV, the ratio's standard error is about 2.4%, so a true ratio of 1 gives an upper bound near 1.04.
  The block distribution is reported with the result. No margin is added; the bar is 1.05.
- **L42:** 360 lines at about 40 s each (three arm processes at about 12 s each, plus the lease) is about 4 hours. They
  span the lead's GPU blocks through the runner's block gate.
- **L56:** as A14.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_a14r2.log`.
- **L67, L74, L76, L114, L118, L126, L160, L162, L164, L165:** as A14. L118's census grep is unchanged; record your own
  count.
- **L105:** P/B is one-sided non-inferiority against Build B, and the tri-null is two-sided equivalence of Build B with
  itself, as A14.
- **L125:** as A14 (`apa_ds1port_step.py` lease check at `:141-142`, before any CUDA import).
- **L167:** the four scripts' `scripts` pins, and the manifest's `compact_timing` registration and lines:
  `grep -n -E "compact_timing|compact-timing|apa_ds1port_score|apa_ds1port_step|apa_ds1port_seal|'scripts'|\['scripts'\]|upper95_max|arm_orders" scripts/apa_ds1port_seal.py scripts/apa_ds1port_step.py scripts/apa_ds1port_score.py`
  -> 66 records at the live r12 seal (seal 48, step 8, score 10).
  - **Changed:** the `scripts` pins of the changed scripts; `compact_timing` (`tri_blocks`, `tri_arm_orders`);
    `lines` (360 new and 120 marked `not_runnable`); `STAGED_MANIFEST.sha256`.
  - **Unchanged:** `G0_SOURCES.json`, which holds no script digest (`verify()` only parses scripts); every
    `cpu_receipts` entry (H1's rows depend on `CELLS` and `operands()`, unchanged by G2); and the older re-seal
    functions, which do not run.
- **All other lessons:** as answered in A14 and the order, unchanged.

## Rules

As A14. NO git writes. NO subagents. No background waits. No deletes (`/tmp` is exempt). No GPU. Lean code. Prior Art
Directive. Ceiling: 3 hours.

## Done

As A14, for r13, with `PORT_A14R2.patch`.
