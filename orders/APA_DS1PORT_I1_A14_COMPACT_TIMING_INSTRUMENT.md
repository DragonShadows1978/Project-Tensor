# APA-DS1PORT-I1 Amendment 14: re-register compact timing (A6.1's instrument timed 2.6 to 33 ms per block; a longer timed region, an A/A null sealed before the bar, then P against B under the unchanged 1.05 bar); stage r12 (Codex; no GPU)

Amends: `orders/APA_DS1PORT_I1_A6_REVIEW_FINDINGS.md` (`83d5d21a6`, A6.1) and A13 (`61214bccc`, with the rulings
`a5ea982de` and `a0c78844e`). The live tree is r11 as the lead applied it (`84775e5a4`, seal `8e107cf5`). The lead's
L160 is `d6c0ac766`, and the r11 GPU receipts are `9fe147c08`. For G3's base, record HEAD when you start. A6 to A13
stand except where this amendment changes them. This file is registered before the round starts and is immutable.
**This is the lead's re-registration of A6.1's instrument. It opens no repair allowance. A6.1's bar (P/B upper bound at
most 1.05 in every cell) is unchanged.**

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port`,
limited in this round to the new folder `artifacts/apa_ds1port_impl/r12_staging/` and scratch under `/tmp`.
- AUTHORIZED: edits, scratch exports, the re-seal and dry runs there. Every change to a live file is staged there as
  payload and never written live.
- Not in this round: product edits, builds, GPU use.
- Untouched: the live seal files (`STAGED_MANIFEST.json`, `STAGED_MANIFEST.sha256`), every file the live seal hashes,
  every live build tree, and `gpu/`.
- Write documents with quoted heredocs or with Python, never by shell-expanding text that contains commands.

## Why

- **r7's A6.1 result** (`lead/a61_r7/compact-timing.json`): 7 of 10 cells fail the 1.05 bar.

  | Cell | P/B | upper 95% | B block CV | blocks with P slower | median block P/B |
  |---|---|---|---|---|---|
  | eb3 q17 2048 | 1.025 | 1.062 | 12.4% | 7/12 | 1.004 |
  | eb3 q17 8192 | 1.064 | 1.117 | 5.5% | 6/12 | 1.025 |
  | eb3 q17 32768 | 0.992 | 1.016 | 2.5% | 4/12 | 0.995 |
  | eb3 q4 2048 | 0.962 | 1.050 | 14.0% | 7/12 | 1.035 |
  | eb3 q4 8192 | 1.077 | 1.142 | 8.4% | 9/12 | 1.141 |
  | eb4 q17 2048 | 0.959 | 1.020 | 11.7% | 6/12 | 0.999 |
  | eb4 q17 8192 | 1.071 | 1.175 | 8.7% | 9/12 | 1.057 |
  | eb4 q17 32768 | 1.027 | 1.052 | 2.3% | 10/12 | 1.007 |
  | eb4 q4 2048 | 1.017 | 1.095 | 12.9% | 8/12 | 1.019 |
  | eb4 q4 8192 | 0.981 | 1.054 | 11.4% | 6/12 | 1.005 |

- **The instrument.** `scripts/apa_ds1port_harness/compact_timing.py:9` sets `WARMUP, REPEATS = 8, 64`, and `run()`
  times the 64 calls with `time.perf_counter()` between two `torch.cuda.synchronize()` calls. At r7's B means, a
  block's timed region is 2.6 ms (eb3 q17 2048) to 33 ms (eb3 q17 32768), and the 8 warmup calls last well under 1 ms.
  The block-to-block CV of the B arm is 2.3% to 14.0%. At that noise a P equal to B gives an upper bound near 1.07, so
  the instrument cannot tell P equal to B from a 5% regression.
- **Lead registration gap (L36).** No A/A null was run before A6.1's bar was sealed.
- **Signs to keep in view.** eb4 q17 32768: P was slower in 10 of 12 blocks at 2.3% CV (P/B 1.027, upper 1.052).
  eb3 q4 8192: median block ratio 1.141.
- **Resource changes** (`artifacts/apa_ds1port_impl/INTENDED_CHANGES.json`, `static_kernel_resources`, re-derived in
  A6):
  - registers move by 1 to 4 in some `eb3::bulk_swap` and `eb3::select_pv` variants, lower in P for some and higher for
    others;
  - `eb4::select_mixed` stack drops from 64 to 48 bytes in two variants;
  - `spq1::prepare` goes from 38 to 37 registers.
  If the re-timed cells pass, these stay recorded as intended changes. If a cell fails under a valid instrument, they
  are where A15 starts.

## Amendment A14

- **A14.1, the instrument** (`compact_timing.py`; plumbing in `apa_ds1port_step.py`, `apa_ds1port_score.py` and
  `apa_ds1port_seal.py`).
  - **Unchanged:**
    - `CELLS`, `ENTRIES`, `MODELS` and `operands()`, so every cell's `input_sha256` equals its r7 block records';
    - the entry call and its arguments (`carry='row'`);
    - the metric: the ratio of arithmetic means of block ms per call, where a block's figure is its timed wall-clock
      ms divided by its timed calls, with `torch.cuda.synchronize()` before the timed region starts and after it ends.
  - **Warmup:** repeat the call, synchronizing after every R/8 calls, until at least 1.0 s of wall time has passed since
    the first warmup call. Record `warmup_calls` and `warmup_ms`.
  - **Timed calls R per cell (registered):**
    - q17 2048 and q17 8192: 8192;
    - q17 32768: 1024;
    - q4 2048 and q4 8192: 2048.
    At r7's B means, each block's timed region is then 331 to 524 ms.
  - **Timed loop:** 8 equal sub-loops of R/8 calls, with a synchronize after each. The block figure is the sum of the 8
    sub-loop wall times divided by R. Record the 8 sub-loop ms as `sub_ms`; they are a diagnostic and are not scored.
  - **The block record** keeps every existing field. `steps` becomes R, and it gains `warmup_calls`, `warmup_ms`,
    `sub_ms`, `role` and `pid` (the arm process's id).
- **A14.2, A/A null lines.**
  - 120 new lines, `compact-null-<entry>-<model>-<length>-<nn>` (`nn` 01 to 12, every entry and cell of the
    compact-timing lines). They use step `compact-timing` with key `<entry>/<model>/<length>/<nn>/aa` and folder suffix
    `-r12`.
  - Each line runs two arms, both Build B, with roles `A1` and `A2`: in the order (A1, A2) on odd blocks and (A2, A1)
    on even blocks, the same alternation as the P/B lines (`apa_ds1port_step.py:175-177`).
  - Each arm writes `B-<role>-compact-block.json`. The step already names arm logs `<build>-<role>.log`.
  - Lease, timeout and exits as the compact-timing lines: `forge-gpu-run --min 90 --max 540`, `timeout 150s`, expected
    live 0, expected dry 78. The new lines do not join `base_ok`.
  - Keeping step `compact-timing` leaves H1's step set and `HARNESS_HOST_CHECK_A5.json` unchanged.
- **A14.3, the scorer** (`apa_ds1port_score.py`).
  - **`--compact`:** reads R per cell from the registration and asserts each record's `steps` equals it and its
    `warmup_ms >= 1000`. Everything else is unchanged: the estimator `paired()`, seed 20261130, 50,000 draws, the upper
    one-sided 95% bound, 12 blocks, the population check, and the bar read from the registration.
  - **New `--compact-null`:** the same estimator over the null lines. Each block needs both role records, and their
    `pid` values must differ. The null is two-sided, because a valid instrument has no arm bias in either direction. A
    cell's instrument is valid when the upper bound of A2/A1 and the upper bound of A1/A2 are both at most
    `null_upper95_max` (1.05). Each bound is `paired()` on the block pairs in that column order. It writes
    `compact-null.json`.
  - **Both modes** also report, per cell, the 12 block pairs, the median block ratio and how many blocks have the
    second arm slower. These are reported, not gated. Each mode exits 0 when every cell passes and 1 otherwise.
- **A14.4, the sealed GPU rule** (registered now for the lead's run).
  1. The lead runs the 120 null lines first, then `--compact-null`.
  2. **Every null cell valid:** the lead runs the 120 P/B lines (`-r12`) and scores `--compact` under the unchanged bar.
     - Every cell passes: DS1PORT-COMPACT-TIMING closes.
     - Any cell fails: that cell is a measured regression under a valid instrument. It stays an acknowledged defect for
       A15 (resources or kernel); it is never waived and the bar does not move.
  3. **Any null cell invalid:** the P/B lines are not run, and A14 goes back to the lead to re-register the instrument.
     r7's result stays the defect record.
  4. **Sanity band:** in every cell, the B per-call mean of the null run and of the P/B run lies between 0.5 and 2.0
     times r7's B mean for that cell. A cell outside the band stops for the lead.
  5. **Exits:** every line gives its registered exit (0). Any other exit stops for the lead.
- **A14.5, the r12 re-seal (one alternative).**
  - **Re-run with `-r12` folders:** the 120 compact-timing lines. **New:** the 120 compact-null lines.
  - **Carried, ruled now:** every other line keeps its accepted folder (r7 to r11).
    - The four changed scripts are pinned by every line's parent through `check_seal()` (`apa_ds1port_step.py:27-49`,
      scripts at `:37`). That is the seal's integrity check, not an input to another line's computation.
    - No other line imports `compact_timing.py` (`apa_ds1port_step.py:106-107` imports it only for the compact-timing
      step) or calls the scorer.
    - Precedent: the r11 carry ruling (`a5ea982de`) and `reseal_r10`.
    Do not stop on these pins. Any other digest that differs from r11 is a stop.
  - **Seal mechanics:** as `reseal_r11` (`apa_ds1port_seal.py:361-399`). A new `reseal_r12` starts from the r11 manifest
    and asserts its sha256 is `8e107cf5fae96ca8c2632452bd01837fa5cd262cff10d2ea9b43412fcfab1fd4`.
    - Changed `scripts` pins: `scripts/apa_ds1port_harness/compact_timing.py`, `scripts/apa_ds1port_score.py`,
      `scripts/apa_ds1port_step.py` and `scripts/apa_ds1port_seal.py`. `cpu_receipts` and `inputs` are unchanged.
    - The 120 compact-timing outs move from `-r7` to `-r12`, and the 120 null lines are added.
    - The `compact_timing` registration gains `repeats` (per cell, A14.1), `warmup_min_ms` (1000), `sub_loops` (8),
      `null_arm_orders` (`[["A1","A2"],["A2","A1"]]`) and `null_upper95_max` (1.05). Its existing keys keep their values.
    - The step's line-name rule accepts `-r12`. The CLI gains `--reseal-r12 R11_MANIFEST`.
  - **Dry runs:** all 240 lines dry-run to exit 78 (`FORGE_GPU_DRY_RUN=1`).
  - **Run order for the lead:** the 120 null lines, then (by A14.4) the 120 P/B lines.
  - **Staging:** under `r12_staging/`: the payload (the four scripts), the manifest, sidecar, `APPLIED.sha256`,
    `LIVE_BEFORE.sha256`, `RERUN.tsv`, `CARRIED.tsv`, `DRY_RUNS.jsonl` and `APPLY_R12.md`. Do not execute
    `APPLY_R12.md`.

## Gates

- **G1, host proof (CUDA hidden).**
  - **The loop:** run `compact_timing.py`'s warmup and timed loop for one cell with a stand-in entry (a CPU callable
    with a fixed delay) and a stand-in synchronize. It shows `warmup_ms >= 1000`, `steps == R`, 8 `sub_ms` values, and
    a block figure equal to `sum(sub_ms)/R`.
  - **Estimator identity:** the payload's `paired()` on r7's 12 block pairs (from `lead/a61_r7/compact-timing.json`)
    reproduces r7's `ratio_P_B` and `upper95` in all 10 cells, exactly (float equality).
  - **The scorer on stand-in record sets:**
    - (a) identical A1 and A2 records: the null cell passes;
    - (b) A2 at +10% in every block: the null cell fails;
    - (c) a record with `steps` 64 (r7's form): refused;
    - (d) a record with `warmup_ms < 1000`: refused;
    - (e) A1 and A2 with the same `pid`: refused;
    - (f) A2 at -10% (faster) in every block: the null cell fails on its A1/A2 bound.
- **G2, unchanged parts:** `CELLS`, `ENTRIES`, `MODELS` and `operands()` are AST-identical to r11's (`ast.dump`
  equality). The entry call line is unchanged.
- **G3, diff.**
  - Product files and live build trees are byte-identical to the live tree at your start commit: record
    `git rev-parse HEAD` first, then compare with `git diff --name-only <that hash>` and
    `git status --porcelain --ignored`.
  - `artifacts/apa_ds1port_impl/COPY_DEPS.json` already shows as modified at your start. Its live bytes equal its seal
    pin, and the lead holds it from git by the screen policy. Leave it as it is.
  - The payload touches only the four scripts. Show it as `PORT_A14.patch`.
- **G4, re-seal:**
  - the r12 manifest is staged;
  - `--check-seal` and `--verify-only` pass in a scratch export with r12 applied;
  - all 240 lines dry-run to exit 78 there;
  - the carried list matches its receipts (exit and folder).
- **H1:** as A13 (A5.6, unchanged script); every row passes in a scratch export with r12 applied. The compact-timing
  rows equal those in `HARNESS_HOST_CHECK_A5.json`.
- **H2:** as A13 (A8.2), for every r12 re-run and new line, with no wrapper of the sealed tools and the NVIDIA device
  nodes absent. Every row passes.
- **G6:** as A13: writes only in this round's writable set; the live seal files, every file they hash and every live
  build tree are byte-identical at start and end (sha256); no GPU; no git writes; nothing deleted.

**Registered acceptance.** Your part passes when G1 to G4, G6, H1 and H2 pass. The round is accepted when:
- the lead applies r12 and its L160 passes (H1, H2 and G1's scorer rows, on a git archive of the applied commit);
- every null cell is valid;
- every P/B cell holds the 1.05 bar.

If a null cell is invalid, A14 is not accepted and returns to the lead. If a P/B cell fails while every null cell is
valid, A14's instrument is accepted and DS1PORT-COMPACT-TIMING stays an acknowledged defect for A15.

## Mechanism & scope

- **Measures:** P against B per-call time of the compact `apa_eb3` and `apa_eb4` entries at the speed gate's model
  geometries, with the instrument's own noise floor measured first by an A/A null of Build B against itself.
- **Mechanism doc:** `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port/orders/APA_DS1PORT_I1_A6_REVIEW_FINDINGS.md`
- **Exercises:** `compact_timing.py`'s warmup and timed loop, the null lines, the scorer's `--compact` and
  `--compact-null`, the r12 seal, the dry runs, H1 and H2.
- **Does not cover:**
  - the GPU timing itself (the lead's run);
  - end-to-end decode speed (the owner's speed bar, scored on r10 in `04dbbb6e0`);
  - kernel resource parity (A15, if a cell fails);
  - product behaviour (unchanged);
  - A1.2's two-device witness (A5.4);
  - promotion.
- **Operand census:** `CELLS` and `operands()` unchanged (G2). Each cell's operand digest is r7's `input_sha256`, which
  the scorer's population check carries.
- **Lead premises (L99), checked before sealing:**
  - `compact_timing.py:9` holds `WARMUP, REPEATS = 8, 64`, and `run()` times with `perf_counter` between synchronizes;
  - `apa_ds1port_score.py:81` asserts `(steps, warmup) == (64, 8)`, and `:55` asserts `upper95_max == 1.05`;
  - r7's B means per cell, from `lead/a61_r7/compact-timing.json`: eb3 0.0404, 0.0587, 0.5117, 0.1834 and 0.1797 ms,
    and eb4 0.0500, 0.0637, 0.4575, 0.1741 and 0.2047 ms, in the order q17 2048, q17 8192, q17 32768, q4 2048, q4 8192;
  - `check_seal()` compares the `scripts` pins (`apa_ds1port_step.py:37`), while `verify()` only parses the scripts
    (`apa_ds1port_seal.py:70-72`);
  - `G0_SOURCES.json` holds no script digest (keys: `source_count`, `changed_product`, `patch_replay`, `builds`,
    `auxiliary`, `patch_file`, `patch`, `mutants`);
  - the compact-timing arm order is at `apa_ds1port_step.py:175-177`, and the arm log name is
    `<build>-<role or step>.log`;
  - H1 imports `compact_timing` for `CELLS` and the operand rows (`apa_ds1port_h1.py:107,161`);
  - r7's 120 compact-timing lines took 54 minutes, about 27 s per line.
- **Baseline isolation:** main `7a21f68e` is Build B; the P build tree is reused unchanged; no rebuild.
- **Required evidence:**
  - `PORT_A14.patch`;
  - G1's loop rows, the 10 estimator-identity rows, and the five scorer cases with each refusal's message;
  - G2's AST check;
  - H1 and H2 receipts;
  - the r12 manifest, sidecar and `APPLY_R12.md`;
  - the re-run, new and carried lists;
  - the 240 dry-run exits;
  - live seal hashes before and after;
  - the report.
- **Forbidden configuration:**
  - any change to the bar (1.05), the estimator, the seed, the draws, the block count, the cells, the entries, the
    operands, the entry call or its arguments, or the metric's definition;
  - any timing reduction other than the block's total wall time over R, such as a minimum of N, trimming, dropping
    blocks or outlier rules;
  - scoring a cell from fewer than 12 blocks;
  - running or scoring P/B while a null cell is invalid;
  - any product edit or rebuild;
  - opening a filter-risk file (L74);
  - a write to the live seal files, a live build tree or `gpu/`;
  - executing `APPLY_R12.md`.

## Registration checklist (order-lint)

- **L01:** as A5; append versions to `artifacts/apa_ds1port_impl/preflight_L01_A5.txt`.
- **L09:** identity here is:
  - G1's estimator identity: float equality of `ratio_P_B` and `upper95` against r7's JSON values;
  - G2's AST equality;
  - H1's compact rows equal to the pinned record;
  - G3's and G6's byte identity: per-file sha256 of the named files (live seal files, files they hash, build trees),
    plus `git diff --name-only <start hash>`;
  - G1 (a)'s identical stand-in records, which are a test input, not a compared output.
  No stdout or stderr identity. clock files: the block records carry clock-derived ms by design, and they are never
  compared for identity. per-run ids: `pid` is excluded, and only checked to differ between the two arms of a null
  block. Null pair: the r11 scorer's `paired()` against the payload's, on r7's blocks -> equal.
- **L12 pins:** the new record fields (`steps` per cell, `warmup_calls`, `warmup_ms`, `sub_ms`, `role`, `pid`) are read
  only by the scorer's two modes (A14.3). New states: none.
- **L16:** the cheapest passes, and what excludes each:
  - **A loop that skips the entry, or calls it on smaller operands.** Excluded by G2 (the entry call and `operands()`
    unchanged), the population check on r7's digests, and A14.4's sanity band (B per-call mean within 0.5 to 2.0 times
    r7's).
  - **Passing the null with one process or one record.** Excluded: two arm processes, two records, and the scorer
    refuses equal `pid` (G1 e).
  - **Quieting noise by trimming or minimum-of-N.** Excluded by the forbidden list.
  - **Running P/B after a failed null, or dropping invalid null cells.** Excluded by A14.4 rule 3 and the forbidden
    list.
  - **Loosening the bar.** Excluded by the forbidden list and the scorer's assertion at `:55`.
- **L17:** n/a (no visual or experiential output).
- **L21:** `r12_staging/*.json` are git-ignored by the `*.json` rule; the lead force-adds them at commit.
- **L31:** no A/B tests an owner pick. The owner's speed bar (upper bound under 2.0x FLASH in every cell) is unchanged
  and already passes on r10. The 1.05 compact bar is the lead's own constraint (A6 L31); no owner bar exists for compact
  non-regression.
- **L34:** seat Codex gpt-6.2-sol xhigh; no GPU, sockets or ptrace needed. Content filter: no crash, fault or injection
  harness in this round. On `SHIM-DONE exit=69` the lead re-routes to a Claude seat.
- **L36 (timing):** the noise of this gate, stated before registration.
  - r7's B-arm block CV is 2.3% to 14.0% across the 10 cells (table above). At that noise a P equal to B gives an upper
    bound near 1.07, so a zero true effect could fail the 1.05 bar by chance. That is why this round exists.
  - A14 measures the noise on the GPU before the bar applies: the null runs first, and its sealed rule (A14.4) blocks
    the P/B run in any cell where the instrument is invalid.
  - The per-block distribution is reported with the result: the 12 block pairs, the median block ratio and the count of
    slower blocks per cell.
  - No margin is added. The bar stays 1.05, and the null requirement at 1.05 means a valid instrument passes a P equal
    to B.
- **L40:** every gate runs in the scratch export, as A13's H1 and H2 did. Nothing is written outside the lists.
- **L41:** n/a (no mutant line runs compact timing; the mutants are unchanged since A13).
- **L48:** every staged line runs as written from the worktree root through the real `forge-gpu-run`; H2 runs the same
  argv on the host.
- **L56:** this is the lead's re-registration of A6.1's instrument, not a repair under A9's allowance.
  - (a) A slip in how you run your own tools: record it under Deviations, re-run into a fresh path, continue.
  - (b) An exception in the harness before a gate judges data: stop and report, because the harness is the thing under
    change.
- **L59:** the registration is this amendment's commit; the start record is the `SHIM-RUN` line of
  `logs/apa_ds1port_impl_a14.log`.
- **L67:** each GPU line writes about 10 KB; the lead's runner keeps its 25 GB free-space stop. NVMe floor 20 GB with a
  wait (L164); `/tmp` 20 GB stop. The scratch export is about 2 GB in `/tmp`.
- **L74:** filter-risk files are not opened, as A13: `scripts/apa_ds1port_harness/replay.py`, `DS1_GPU_RUNNER.py`,
  `recovery.py`, `apa_ab1_interop.py`, `apa_ab1_common.py`, `scripts/apa_ds1port_host.py`,
  `tensor_cuda/tensor_cuda/__init__.py`, and every native source under `tensor_cuda/src/`. They are run by their
  existing commands and hashed, never opened, printed or diffed. Lead pre-check, a grep for
  `ctypes|CDLL|cudaMalloc|cudaMemcpy|cudaFree|data_ptr`: 0 hits each in `apa_ds1port_step.py`, `apa_ds1port_score.py`,
  `apa_ds1port_seal.py`, `compact_timing.py` and `port_runtime.py`. Grep any other file the same way before opening it.
- **L76:** the lead writes nothing in the writable set while you run. No lead GPU run is in progress (the r11 runner
  exited at 1506).
- **L79 host proof:** G1 proves the loop with stand-ins and the scorer on stand-in record sets. The timing itself is
  measured on the GPU by the lead under A14.4. Staged lines dry-run with `FORGE_GPU_DRY_RUN=1` (exit 78, no lease).
- **L81:** source records:
  - `lead/a61_r7/compact-timing.json` (r7's score and block pairs);
  - `gpu/compact-timing-*-r7/` (the B and P block records);
  - `artifacts/apa_ds1port_impl/INTENDED_CHANGES.json` (`static_kernel_resources`).
- **L99:** the premises are listed with their sources under Mechanism & scope ("Lead premises (L99)").
- **L103:** n/a (no build).
- **L114:** big jobs: the seat is launched in a MemoryMax=14G scope; the round runs no build.
- **L118:** consumers of what this round changes, from
  `git ls-files scripts | grep '\.py$' | xargs grep -n -E "compact_timing|compact-timing|compact-block|ms_per_call|compact_score|'--compact'"`
  -> 20 hits at the live seal (lead pre-count): `apa_ds1port_h1.py` 2, `compact_timing.py` 2,
  `apa_ds1port_score.py` 8, `apa_ds1port_seal.py` 5, `apa_ds1port_step.py` 3. Record your own count and one row per
  hit: changed in this round, or carried with the reason.
- **L126:** no GPU run writes during the round.
- **L154:** G1's loop rows call the payload's own loop function with stand-ins, and its scorer rows call the payload's
  own scorer functions.
- **L160:** new files listed by the seat (`git status --porcelain -uall`). The lead re-runs H1, H2 and G1's scorer rows
  on a git archive of the lead's commit after applying r12, with build trees bound read-only and the NVIDIA device
  nodes absent.
- **L162:** oracle as A6: Build B's measured time decides for the compact entries. Adaptations: none (no API change).
  refusal order: n/a (no refusal changes).
- **L164:** floors guard the scratch export: NVMe floor 20 GB, `/tmp` 20 GB. On a miss, wait in 60-second steps up to
  30 minutes, then STOP.
- **L165:** n/a (no capacity or memory ruling in this round).
- **L166:** the changed call is the compact-timing worker's loop (`compact_timing.py:run`): calls per block go from 64
  to R, the warmup becomes time-bounded, and the loop splits into 8 synchronized sub-loops. Census: the L118 grep above,
  20 hits. Host proof is G1's loop and scorer rows. Control: a stand-in A2 at +10% fails the null (G1 b). Mutants: none
  run compact timing.
- **L167:** sealed inputs changed: the four scripts' `scripts` pins and the manifest's `compact_timing` registration and
  lines. The grep:
  `grep -n -E "compact_timing|compact-timing|apa_ds1port_score|apa_ds1port_step|apa_ds1port_seal|'scripts'|\['scripts'\]|upper95_max|arm_orders" scripts/apa_ds1port_seal.py scripts/apa_ds1port_step.py scripts/apa_ds1port_score.py`
  -> 48 records (seal 37, step 4, score 7).
  - **Changed with this order:**
    - `STAGED_MANIFEST.json` `scripts` pins of the four scripts (reader `apa_ds1port_step.py:37`);
    - the manifest's `compact_timing` registration, with the keys A14.5 adds (reader `apa_ds1port_score.py:53-90`);
    - the manifest's `lines`: 120 outs to `-r12` and 120 new lines;
    - `STAGED_MANIFEST.sha256`;
    - `apa_ds1port_score.py:81`'s steps and warmup assertion, which A14.3 replaces.
  - **Unchanged, and why:**
    - `G0_SOURCES.json`: it holds no script digest, and `verify()` only parses the scripts (`apa_ds1port_seal.py:70-72`);
    - every `cpu_receipts` entry, including `HARNESS_HOST_CHECK_A5.json`: H1's rows depend on `CELLS` and `operands()`,
      unchanged by G2;
    - `apa_ds1port_seal.py:18` (`CELLS`, `ENTRIES` import, values unchanged);
    - `:136` (compact-timing lease and timeout `(90,150)`, kept for all 240 lines);
    - `:170` and `:189` (the `manifest()` builder and its H1 assertion, not run by `reseal_r12`);
    - `:215-255` and `reseal_r9` to `reseal_r11` (historical re-seal functions and `RESEAL_A7.json`, not run);
    - `:20`, `:26` and the CLI entries other than the new `--reseal-r12` (unchanged).
- **L06:** n/a. The only fixed threshold is the warmup time (1.0 s, a duration set so the GPU clocks settle). The
  per-cell call counts R are set from each cell's measured per-call time (A14.1).
- **L14:** n/a (no gain gate).
- **L30:** the r11 manifest's sha256 `8e107cf5…` is recorded in `artifacts/apa_ds1port_impl/STAGED_MANIFEST.sha256` at
  the applied commit `84775e5a4`.
- **L42:** the seat's run: a scratch export, the re-seal, 240 dry runs, H1, and H2 over 240 rows. r11's H2 took about
  29 minutes for 500 rows (A13 round 3 report, `9d7d8666e`). The run fits the 3-hour ceiling. The lead's GPU run:
  - r7's 120 compact-timing lines took 54 minutes (`exit.json` times under `gpu/compact-timing-*-r7/`, 27 s per line);
  - A14 adds about 3 s per line (two arms, each with 1 s of warmup and about 0.5 s timed);
  - 240 lines at about 30 s is about 2 hours, inside one 4-hour block.
  Memory per arm is one process with operands of at most 1x8x32768x128 bf16 (q, k, v plus the quantized v and the workspace), about 200 MB of device memory.
- **L47:** the expected exits (live 0, dry 78) are requirements on the new and re-run lines, as on r7's
  (`STAGED_MANIFEST.json` lines `compact-timing-*`). The r7 values cited come from `lead/a61_r7/compact-timing.json`, and
  the line timing from r7's `exit.json` files.
- **L80:** G3 diffs against the start commit you record with `git rev-parse HEAD`. Command:
  `git diff --name-only <that hash>`, plus `git status --porcelain --ignored`. The lead makes no commit in this worktree
  while you run.
- **L105:** P/B is one-sided non-inferiority against Build B (the reference): `upper95(mean P / mean B) <= 1.05`. P may
  be faster, because the bar exists to catch a regression (A6.1). The A/A null is two-sided equivalence of Build B with
  itself: `upper95(A2/A1) <= 1.05` and `upper95(A1/A2) <= 1.05`. A valid instrument must show no bias in either
  direction, or a biased instrument could hide a regression in the P/B order. The order's words, this checklist and the
  registration keys say the same.
- **L121:**
  - The loop-skips-the-entry exclusion rests on G2 (AST identity of the entry call and `operands()`), which is a check,
    not a reading.
  - A14.4's sanity band is a backstop. It is read on the GPU and was not measured on a cheap stand-in before sealing.
  - The two-process exclusion rests on the scorer's `pid` refusal (G1 e, measured by the seat on stand-ins).
  - The trimming and loosening exclusions rest on the forbidden list.
- **L125:** `scripts/apa_ds1port_step.py` -> lease check at `apa_ds1port_step.py:141-142`
  (`forge-gpu-lease-check --require-held`, refusing on non-zero). That is before the first CUDA import: the step's
  top-level imports are standard library only (`:1-10`), and each arm's worker imports the engine in its own
  subprocess, started at `:215`.
- **All other lessons:** as answered in the order and Amendments 1 to 13, unchanged.

## Rules

As the order. Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first.
- NO git writes. NO subagents. No background waits.
- No deletes (`/tmp` is exempt).
- No GPU.
- No walks of `/` or `/mnt`.
- Never write into Project-Voice or production Project-Tensor.
- RED honesty.
- Lean code: no explanatory comments; the CHANGELOG entry goes in your final message.
- The Prior Art Directive applies.
- Ceiling: 3 hours.

## Done

Your final message is the report:
- `PORT_A14.patch`, with the changed code by file:line;
- G1's loop rows, the 10 estimator-identity rows, and the five scorer cases with each refusal's message;
- G2's AST check;
- H1's result, and H2's table summarized by step with every re-run or new row and every failing row listed;
- the r12 seal, the re-run, new and carried lists, and the dry-run exits;
- live seal hashes before and after;
- every file you created (`git status --porcelain -uall`);
- deviations, prior art and the CHANGELOG entry.
