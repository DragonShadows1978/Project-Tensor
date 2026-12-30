# ORDER ENG-DNPF1-F1: re-register the accuracy line with a defined metric, and re-stage the third suite line

Serves GRM's ranked list **line 1, "the first word"**. A fix round of ENG-DNPF1 (`orders/ENG_DNPF1.md`). No product
change.

## Why

- **ENG-DNPF1 GPU run 1** (lead runner, 12-30; receipts `artifacts/dnpf1/gpu_run1/`, summary `GPU_RUN1.md`, commit
  `8163be01f`):
  - P13, P2, M, S2_1 and S2_2 PASS. The op is bit for bit the chained step on every row; the step is unchanged.
  - **P4 RED** on 12 of 74 rows. ENG-DNPF1's P4 asked for "the max absolute and max relative error" and the bar "the
    op's error is at most 2 x the composed loop's error + 1e-6". The verdict (`scripts/dnpf1_gpu_verdict.py:64-68`)
    applies it to the per-element relative error of `scripts/dnpf1_gpu_rows.py:188-195`,
    `max(|x - y| / max(|y|, tiny))`, which a near-zero reference entry dominates. The absolute errors are the same
    size on both sides. The order registered no definedness rule: a lead registration fault. Its `+ 1e-6` also makes
    the absolute bar vacuous, since every absolute error is below 1e-6.
  - **S2_3 RED:** its inner timeout of 110 s was hit (rc 124) at a 1-minute load near 30. Arm B finished (357
    passed); arm E was cut.
  - P5_0 and P5_1 refused to time at load 24 or more, as registered. They stay as staged, unchanged.
- P4 stays RED as registered. It is not re-judged on run 1's data. This round registers a new line, P4F, that runs
  on fresh draws.

## The work (lead rulings)

- **R1, P4F, the accuracy line, re-registered.** It replaces P4 for the verdict. It runs on build E (`b972de1c`) on
  the P1 shapes with L up to 512 (`tensor_cuda/tests/dnpf1_reference.py:7-14`), with fresh draws: the seed of
  `dnpf1_reference.draws` (`:17-26`) with its first element 20261230 replaced by 20261231. No product file changes.
  - **Metric (normwise, defined):** for each output, `nerr(x, y) = max|x - y| / max|y|`, x the device result as
    float64, y the float64 reference. If `max|y| = 0`, the row reports `max|x|` instead and the bar for that output
    is `max|x| = 0`. Also report `max|x - y|`; it is not gated.
  - **Device null:** on each row, the composed loop run on that row alone (B = 1) against the same row computed
    inside a B = 2 batch whose other row is a further fresh draw (seed element 20261232), both on the device:
    `null = nerr(composed_B1, composed_in_B2)` for each output. Record it per row. For shapes with B = 2 already, the
    null pairs row 0 alone against row 0 in the batch.
  - **Bar, one-sided, on every row and each output:**
    `nerr(op) <= 2 x nerr(composed) + max(4 x 2^-24, 2 x null_max)`, where `null_max` is the largest null over all
    rows of that output, and `nerr(op) <= 1e-5`.
  - The receipt lists, per row: shape, L, z, `nerr` and `max|x - y|` for the op and the composed loop, the null, and
    the verdict.
- **R2, S2_3 re-staged as two lines.** Split S2_3's ten test files (from `artifacts/dnpf1/GPU_LINES.json`) into
  S2_3A (the first five, in that order) and S2_3B (the last five). Each line has inner timeout 300 s, `--min 360`,
  `--max 600`. The tests, arms and comparison rule are ENG-DNPF1's S2.
- **R3, the scripts.** Copy `scripts/dnpf1_gpu_line.py`, `dnpf1_gpu_rows.py`, `dnpf1_gpu_step.py` and
  `dnpf1_gpu_verdict.py` byte for byte to `scripts/dnpf1f1_*.py`, then change only what R1 and R2 need, and list
  every changed line (L08). The `scripts/dnpf1_*.py` files and `artifacts/dnpf1/` stay byte for byte as they are, so
  run 1's manifest, and the P5 lines in it, stay valid. Stage the three new lines in `artifacts/dnpf1_f1/GPU_LINES.json`,
  with step and verdict commands as in ENG-DNPF1.
- **R4, lean code** as ENG-DNPF1's R5.

## Gates (registered here, before any run)

A failed gate is a result. Report it with its receipt.

- **F0 (CPU):** preflight (L01): `python3 --version`, `~/.local/bin/rg --version`, `git --version`, each with a
  no-op. Re-locate every file:line cited here. Re-hash modules B, E and M against `artifacts/dnpf1/K1.json` and record
  the sha256 of every `scripts/dnpf1_*.py` and of `artifacts/dnpf1/GPU_LINES.json` before and after your work
  (they must be equal).
- **F1 (CPU), the new verdict is right.** Drive `dnpf1f1_gpu_verdict.py` on constructed returns of every shape class
  (smallest (1, 4, 2, 32, 4) and largest (1, 32, 16, 128, 128), L = 1 and 512):
  - a return equal to the reference: PASS;
  - an op error of 3 x the composed error plus 1e-6 on one entry: RED;
  - a reference output with `max|y| = 0` and a nonzero op output: RED, and a zero op output: PASS;
  - `nerr(op) = 2e-5`: RED;
  - a `RESULT.json` that says PASS with `forge_exit` 124: RED.
  - Receipt `artifacts/dnpf1_f1/VERDICT_FIXTURES.json`.
- **F2 (CPU), host proof and lease side** for P4F, S2_3A and S2_3B, as ENG-DNPF1's `HOST_PROOF.json` and
  `LEASE_SIDE.json` (L79). Each line's measured CPU-side time x 3 is at most its `--min`.
- **F3 (CPU), dry runs:** each new line through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1`, rc 78.
- **K9:** `git status --porcelain -uall --ignored` lists only the writable set, apart from the lead's dispatch logs
  `logs/eng_dnpf1_r1.log` and `logs/eng_dnpf1_f1_r1.log`, which are not yours.

## Mechanism & scope

- **Measures:** whether the op is no less accurate than the composed loop under a defined normwise metric, on fresh
  draws, with a device null; and the APA suites of S2_3 on both builds within a measured budget.
- **Mechanism doc:** none (a fix round of ENG-DNPF1, whose op is documented at kernels.cu:9625-9646)
- **Exercises:** the new verdict on constructed returns; the host proofs; the dry runs.
- **Does not cover:** the P5 timing lines (unchanged, staged in run 1); the talk's seconds (the joint line with
  GRM); any product change, default change, promotion or install.
- **Operand census:** P4F uses the P1 shapes and lengths up to 512; the null adds a B = 2 batch per B = 1 shape.
- **Baseline isolation:** builds B, E and M are run 1's modules, re-hashed in F0; nothing is rebuilt.
- **Required evidence:** under `artifacts/dnpf1_f1/`: `F0.json`, `VERDICT_FIXTURES.json`, `HOST_PROOF.json`,
  `LEASE_SIDE.json`, `DRY_RUNS.json`, `gpu_dry/`, `GPU_LINES.json`, `L08_LINES.json`, `K9.json`, `WRITE_LIST.txt` and
  `SHA256SUMS`.
- **Forbidden configuration:** GPU work by the seat; edits outside the writable set; any change to a product file,
  to `scripts/dnpf1_*.py` or to `artifacts/dnpf1/`; git writes; deletes.

## Done when

All of these hold, with receipts under `artifacts/dnpf1_f1/`:
1. F0 passes, with the before and after hashes equal.
2. F1 gives the five expected verdicts on every shape class.
3. F2 and F3 pass for P4F, S2_3A and S2_3B.
4. K9 passes.

**Stop then.** Write the report and end. Do not run any GPU line.

**Time limit (a budget, not a rail):** report 2 hours after launch, even if gates are left.

## Where to work

**Seat:** Codex `gpt-6.3-astra`, reasoning effort `high`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1`
(branch `dnpf1`, at the commit that adds this order). Edits are AUTHORIZED in:
- new files `scripts/dnpf1f1_*.py` and the folder `artifacts/dnpf1_f1/`;
- scratch and outputs under `$TMPDIR`, which the lead sets to `/mnt/ForgeRealm/tmp/dnpf1_f1`. Builds and suite copies
  of run 1 under `/mnt/ForgeRealm/tmp/dnpf1` are read-only to you.

**Read-only:** everything else here, and every other worktree.

**Do not open (they stop Codex seats):**
- `tensor_cuda/tensor_cuda/__init__.py` lines 1620 to 1645, and `tensor_cuda/src/bindings.cpp` lines 820 to 850;
- everything under `tc_signal/`, `tensor_cuda/tests/support/` and `scripts/apa_ds1def_harness/`;
- `tensor_cuda/tests/test_eng6_operand_contracts.py`, which runs inside S2 only;
- the lead's dispatch logs under `logs/`;
- any other file that `rg -l 'ctypes|LD_PRELOAD'` lists. Check each file before opening it; never read, copy or
  edit one.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:**
  - no personal names;
  - home paths as `os.path.expanduser('~/…')` or `$HOME/…`;
  - other projects' code cited as file:line, never copied into receipts.
- No git writes. Read-only git is allowed. No subagents. No background waits. No network.
- Every command runs with `timeout` and `nice -n 19`, under 30 minutes each.
- **The machine is shared:** one heavy job at a time. Check that `MemAvailable` is at least 12 GB before each host
  proof.
- **Memory scope:** the lead launches this seat inside a `MemoryMax=14G` scope (`OOMPolicy=continue`). Never call
  `systemd-run` or start any scope; run jobs as direct child processes.
- **GPU:** none. Run CPU work with `CUDA_VISIBLE_DEVICES=99`. Never run `compute-sanitizer` or `nvidia-smi`.
- **Disk:** `$TMPDIR` sits on a 49 GB scratch mount that had 14 GB free at sealing. Check `df -h /mnt/ForgeRealm/tmp`
  before each host proof and stop below 5 GB free there. Keep `artifacts/dnpf1_f1/` under 10 MB.
- **No deletes.** Claude's delete guard does not cover this seat, so the rule is yours to keep. Never run `rm`,
  `rmdir`, `unlink`, `shred`, `truncate`, `git clean`, `find -delete` or an inline delete call outside `/tmp` and
  `$TMPDIR`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md, with a report heading. Normwise error: the standard normwise relative error
  of numerical linear algebra (Higham, "Accuracy and Stability of Numerical Algorithms", 2002). Mark it "unverified —
  lead to check".

## Registration checklist (order-lint)

- **L01:** the preflight in F0.
- **L03:** P4F's bars: `nerr(op) <= 2 x nerr(composed) + max(4 x 2^-24, 2 x null_max)` and `nerr(op) <= 1e-5`, each
  one-sided, on every row and output.
- **L06:** n/a (the fixed numbers are the bar terms above and the disk and memory floors).
- **L08:** the four scripts are copied byte for byte first, and every changed line is listed in `L08_LINES.json`.
- **L09:** line 44: each copy is compared to its source with `cmp`, byte for byte, before any edit. Line 45: the
  sha256 of every `scripts/dnpf1_*.py` and of `artifacts/dnpf1/GPU_LINES.json`, before and after, compared as strings.
  P4F compares float64 arrays by the normwise metric over all entries, no mask; the null likewise. Clock files: none
  compared. Per-run ids: none. Null pair: the device null in R1, recorded per row.
- **L13:** S2_3A and S2_3B: additions excluded = the new test files in ENG-DNPF1's `EXPECTED_CHANGES.json`; compared
  set = BASE's members only, as ENG-DNPF1's S2.
- **L14:** n/a (no gain gate).
- **L16:** the cheapest passes, and what excludes each:
  - a verdict that passes every row: F1's RED fixtures;
  - an op compared against itself: P4F reads the op and the composed loop from separate calls, and F1's 3x fixture
    fails;
  - a null of exactly zero that makes the bar 2 x composed only: the `4 x 2^-24` term keeps a rounding floor.
- **L19:** P4F rows check that the op's and the composed loop's outputs are finite and not all zero where the
  reference is not all zero.
- **L20:** shapes, lengths and seeds fixed above.
- **L21:** write as if public, as stated.
- **L22:** the 2-hour time limit is a budget, not a rail.
- **L23:** n/a (no RED rail; the word appears only in "a budget, not a rail").
- **L24:** fresh synthetic N(0, 1) draws at the P1 shapes; no exclusion needed.
- **L25:** both sides of each compared value are computed on the device; the reference is float64 NumPy on the host,
  as in ENG-DNPF1's P4.
- **L41:** n/a (no mutants in this round; run 1's device mutants stand).
- **L44:** every number in the report comes from a receipt line.
- **L47:** run 1's figures name `artifacts/dnpf1/gpu_run1/GPU_RUN1.md` at `8163be01f`.
- **L48:** each staged line runs in its dry run exactly as written, with `FORGE_GPU_DRY_RUN=1`; the post-device steps
  are driven on constructed returns in F1.
- **L56:** (a) a slip in running your own tools: record it, re-run, and continue. The STOP list is exhaustive: a
  write needed outside the writable set; any need to open a file in "Do not open"; any need to run GPU work.
- **L58:** `CUDA_VISIBLE_DEVICES=99` in every CPU shell and script.
- **L64:** the reads are this worktree and run 1's builds under `/mnt/ForgeRealm/tmp/dnpf1`.
- **L65:** no deletes, as stated.
- **L67:** disk as stated; the GPU lines write under `$TMPDIR` only.
- **L70:** device null: the composed loop at B = 1 against the same row inside a B = 2 batch, on the device, per row
  (R1); the bar's null term is `2 x null_max`; its false-failure rate on the null is reported per output as the share
  of rows whose null exceeds half the bar's floor term.
- **L74:** filter risk files not opened: as listed in "Do not open". A SHIM-DONE exit=69 moves the order to a Claude
  seat, with no retry on Codex.
- **L79:**
  - L79 budget: every staged line has --min 360 <= --max 600 - margin 120, and its dry-run budget >= min.
  - L79 (run time): each line --min >= 3 x the CPU-side time of the same steps (basis: `HOST_PROOF.json`); retry on
    rc 75 (lease busy) only: the same argv with the output path suffixed `_r2`.
  - L79 (host proof): every step of every line prepared on the CPU build E up to the device call ->
    `artifacts/dnpf1_f1/HOST_PROOF.json`.
  - L79 (lease side): every lease-side path of every line run from the sealed argv with the device nodes absent ->
    `artifacts/dnpf1_f1/LEASE_SIDE.json`.
- **L82:** the writable set above; the write list comes from an observed `git status --porcelain -uall`.
- **L90:** n/a (no existing file is edited).
- **L103:** n/a (no build).
- **L105:** P4F one-sided against the composed loop and an absolute ceiling, reference the float64 NumPy rule; formulas
  as in L03.
- **L114:** big jobs: seat launched in a MemoryMax=14G scope. L114 GPU: lead scope MemoryMax=8G; peak host bytes per
  line under 4 GB, measured on the CPU side in `HOST_PROOF.json`.
- **L117:** n/a (inference only).
- **L118:** census: the consumers of P4's verdict are `dnpf1_gpu_verdict.py` and `GPU_RUN1.md`; both stay unchanged,
  and P4F's verdict is a new file.
- **L124:** n/a (no timing assertion in these lines).
- **L125:** each staged line has `--min`/`--max` and an inner timeout.
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/dnpf1_f1/REPORT.md`.
- **L128:** n/a (no arm-swapping runner).
- **L163:** scripts the seat writes or edits print paths via `str(path)` of the absolute path (never
  `Path.relative_to(ROOT)`); static root guard: none in Project-Tensor; the F1 fixtures companion -> seat.
- **L164:** floors guard host proofs (stop below 5 GB free on the scratch mount, 12 GB memory available); on miss:
  wait 10 min in 60-second steps, then STOP.
- **L170:** n/a (no timed lines in this round).
- **L183:** n/a (no speed bar in this round).
- **L189:** the suites run from run 1's clean git archives.
- **L190:** B and E run in the same lane, back to back, as ENG-DNPF1's S2.
- **L196:** clones: n/a (the order makes no clone or copy beyond run 1's existing suite copies, read-only).
- **ID reuse:** `dnpf1_f1`, `dnpf1f1` and `ENG-DNPF1-F1` are new.
- **L15:** n/a (no art or shape bar).
- **L30:** F0's module hashes are bound to `artifacts/dnpf1/K1.json:8` (B), `:13` (E) and `:18` (M).
- **L45:** each line's terminal outcome is recorded by its supervisors: `forge-gpu-run` writes rc to
  `FORGE_GPU_RUN_LOG`, and the line runner records `forge_exit` after the child exits; the verdict requires
  `forge_exit == 0` and a `RESULT.json` from that run (run 1's S2_3 is the worked case: rc 124, RED). F1 adds a fixture
  where `RESULT.json` says PASS and `forge_exit` is 124: RED.
- **L87:** seed elements 20261231 and 20261232: checked by `git grep -l '20261231\|20261232' -- orders artifacts scripts
  tensor_cuda/tests` at sealing; the hits are receipts of other products (`artifacts/eng4/`, `artifacts/apa_sp5/`), none
  a seed of this product's draws; ENG-DNPF1's draws use 20261230 only (`dnpf1_reference.py:19`).
- **L132:** P4F bar `nerr(op) <= 2 x nerr(composed) + max(4 x 2^-24, 2 x null_max)`: re-measured under the new
  definition on probe = in-line on the first device run (receipt `$TMPDIR/gpu/P4F/RESULT.json`; run 1's P4 kept scalar
  errors only, so no saved outputs exist) vs bar as stated; the null and the composed error are measured in the same
  line, on fresh draws; strata shape class, pooled per output because each row's bar uses that row's own composed
  error.
- **L146:** calibrated in `artifacts/dnpf1_f1/VERDICT_FIXTURES.json` (null moves: a return equal to the reference reads
  nerr 0 vs bar PASS; aligned: a 3x composed error reads RED, nerr 2e-5 reads RED; endpoint: the zero-reference case
  reads exactly as registered).
- **All other lessons:** n/a.

## Done

Your final message gives:
- each gate's verdict, with its receipt path;
- the GPU lines staged, with their dry-run rc;
- the F0 hashes before and after;
- deviations;
- every file written;
- a `## Changelog` entry;
- a `## Prior art` section.
