# ORDER ENG-DNPF1-F2: re-stage the 4B timing line with a worker timeout sized from the 0.8B line

Serves GRM's ranked list **line 1, "the first word"**. A second fix round of ENG-DNPF1 (`orders/ENG_DNPF1.md`). No
product change.

## Amendment 1 (lead, after run 1 stopped under L56)

Run 1 (20261230T104135Z-617052) stopped at F0: L09 and R2 said "receipts", which reads as every earlier receipt, and
six of those are filter-risk files. That was a lead wording fault. R2 and L09 now name exactly the files F0 hashes;
no earlier receipt is opened or hashed. Nothing else changed.

## Why

- **P5_1** (timing on the 4B shape, staged in `artifacts/dnpf1/GPU_LINES.json`) has never produced a timing:
  - run 1 and run 2 refused, as registered, at a 1-minute load of 24 or more (`artifacts/dnpf1/gpu_run1/GPU_RUN1.md`,
    `artifacts/dnpf1/gpu_run2_timing/TIMING.md`);
  - run 3, in GRM's joint gap at a load of 7.6 to 13.8, was cut by its worker timeout: the worker command is
    `timeout 105s` (`scripts/dnpf1_gpu_step.py:54`) and the worker ran 106.2 s (`$TMPDIR/gpu/P5_1/RESULT.json`
    `seconds`). The line's inner timeout is 110 s (`scripts/dnpf1_gpu_line.py:35`, `:41`).
- **P5_0** (0.8B shape, the same rows and code) passed in run 2; its worker took 47.8 s (`P5_0/RESULT.json`
  `seconds`, copied in `artifacts/dnpf1/gpu_run2_timing/P5_0/`). The 4B shape has twice the value heads (32 against
  16), so the 4B worker needs about twice that or more, which the 105 s budget cannot hold.
- The staging budget came from CPU-side times, which do not include the device timing loop: a lead registration
  gap, now closed by a measured basis.

## The work (lead rulings)

- **R1, P5_1F.** A new line with the same rows, arms, metrics, quiet wait, load refusal and verdict rules as P5_1,
  on build E (`b972de1c`), and only these numbers changed: worker timeout 300 s, line inner timeout 330 s,
  `--min 420`, `--max 600`, margin 120. Basis: 2.2 x the 0.8B worker's measured 47.8 s is 105 s; 300 s is about
  2.8 x that.
- **R2, the scripts.** Copy `scripts/dnpf1_gpu_line.py`, `dnpf1_gpu_step.py` and `dnpf1_gpu_verdict.py` byte for byte
  to `scripts/dnpf1f2_*.py`, then change only what R1 needs, and list every changed line (L08). Run 1's and F1's
  scripts and the two manifests stay byte for byte (F0 hashes exactly the files it lists); you write nothing under
  `artifacts/dnpf1/` or `artifacts/dnpf1_f1/` (K9 shows it). Never open or hash any other earlier receipt. Stage P5_1F in `artifacts/dnpf1_f2/GPU_LINES.json`, with its
  lead and verdict commands, writing under `$TMPDIR/gpu`.
- **R3, lean code** as ENG-DNPF1's R5.

## Gates (registered here, before any run)

- **F0 (CPU):** preflight (L01): `python3 --version`, `git --version`, each with a no-op. Re-locate every file:line cited
  here. sha256 of every `scripts/dnpf1_*.py`, `scripts/dnpf1f1_*.py`, `artifacts/dnpf1/GPU_LINES.json` and
  `artifacts/dnpf1_f1/GPU_LINES.json`, before and after your work: equal.
- **F1 (CPU):** the verdict on constructed returns for P5_1F at both registered bars (op/composed 0.1, op/chained 0.5):
  a return under both bars: PASS; over either: RED; a `RESULT.json` that says PASS with the line's exit 124: RED.
  Receipt `artifacts/dnpf1_f2/VERDICT_FIXTURES.json`.
- **F2 (CPU):** host proof (every step up to the device call, on the CPU) and lease side (the sealed argv with the
  device nodes absent), as ENG-DNPF1-F1's F2. Receipts `HOST_PROOF.json`, `LEASE_SIDE.json`.
- **F3 (CPU):** dry run through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1`: rc 78. Receipt `DRY_RUNS.json`.
- **K9:** `git status --porcelain -uall --ignored` lists only the writable set, apart from the lead's dispatch logs
  under `logs/`, which are not yours.

## Mechanism & scope

- **Measures:** nothing new; it re-stages P5_1's measurement with a budget that can hold it.
- **Mechanism doc:** none (a re-staging of ENG-DNPF1's timing line; the op is documented at kernels.cu:9625-9646)
- **Exercises:** the copied scripts, the verdict on constructed returns, the host proof and the dry run.
- **Does not cover:** any product change; P5_0 (passed); the talk's seconds (measured in TALK-PROF2).
- **Operand census:** P5_1's rows (the 4B shape, L = 207, 512 and 1,517).
- **Baseline isolation:** build E is run 1's module, re-hashed in F0; nothing is rebuilt.
- **Required evidence:** under `artifacts/dnpf1_f2/`: `F0.json`, `VERDICT_FIXTURES.json`, `HOST_PROOF.json`,
  `LEASE_SIDE.json`, `DRY_RUNS.json`, `GPU_LINES.json`, `L08_LINES.json`, `K9.json`, `WRITE_LIST.txt`, `SHA256SUMS`.
- **Forbidden configuration:** GPU work by the seat; edits outside the writable set; any change to product files or to
  earlier rounds' scripts, manifests and receipts; git writes; deletes.

## Done when

F0 to F3 and K9 pass, with receipts under `artifacts/dnpf1_f2/`. **Stop then.** Write the report and end. Do not run
any GPU line.

**Time limit (a budget, not a rail):** report 1 hour after launch, even if gates are left.

## Where to work

**Seat:** Codex `gpt-6.2-sol`, reasoning effort `xhigh`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1`
(branch `dnpf1`, at the commit that adds this order). Edits are AUTHORIZED in:
- new files `scripts/dnpf1f2_*.py` and the folder `artifacts/dnpf1_f2/`;
- scratch and outputs under `$TMPDIR`, which the lead sets to `/mnt/ForgeRealm/tmp/dnpf1_f2`. Run 1's builds under
  `/mnt/ForgeRealm/tmp/dnpf1` are read-only to you.

**Read-only:** everything else here, and every other worktree.

**Do not open (they stop Codex seats):**
- `tensor_cuda/tensor_cuda/__init__.py` lines 1620 to 1645, and `tensor_cuda/src/bindings.cpp` lines 820 to 850;
- everything under `tc_signal/`, `tensor_cuda/tests/support/` and `scripts/apa_ds1def_harness/`;
- `tensor_cuda/tests/test_eng6_operand_contracts.py`, which runs inside S2 only;
- the lead's dispatch logs under `logs/`;
- any other file that `rg -l 'ctyp[e]s|LD_PRE[L]OAD'` lists (the brackets keep this order itself off that list). Check each file before opening it; never read, copy or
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
- **Prior Art Directive:** as in AGENTS.md, with a report heading. Write "no prior art known to me" for the re-staging, or name it.

## Registration checklist (order-lint)

- **L01:** the preflight in F0.
- **L03:** P5_1F's bars are P5_1's: op/composed at most 0.1 and op/chained at most 0.5, one-sided, from ENG-DNPF1.
- **L08:** the three scripts copied byte for byte first, every changed line listed in `L08_LINES.json`.
- **L09:** line 32: each copy is compared to its source with `cmp`, byte for byte, before any edit. Line 34: exactly
  the files F0 lists (the `scripts/dnpf1_*.py` and `scripts/dnpf1f1_*.py` files and the two `GPU_LINES.json`
  manifests) compared by sha256 before and after, no mask; no other earlier receipt is opened or hashed. Clock files: timing receipts are not compared. Per-run
  ids: none. Null pair: n/a (nothing measured on the CPU is compared).
- **L16:** the cheapest passes, and what excludes each: a verdict that passes every return: F1's RED fixtures; a line
  that changes more than the numbers in R1: `L08_LINES.json` and F0.
- **L21:** write as if public, as stated.
- **L22:** the 1-hour time limit is a budget, not a rail.
- **L23:** n/a (no RED rail; the word appears only in "a budget, not a rail").
- **L30:** build E's module sha256 is `artifacts/dnpf1/K1.json:13`.
- **L44:** every number in the report comes from a receipt line.
- **L45:** the line's terminal outcome is recorded by `forge-gpu-run` (rc to `FORGE_GPU_RUN_LOG`) and by the line
  runner's `forge_exit`; the verdict requires exit 0 and that run's `RESULT.json`; F1's exit-124 fixture reads RED.
- **L47:** P5_0's 47.8 s and P5_1's 106.2 s name their receipts above.
- **L56:** (a) a slip in running your own tools: record it, re-run, and continue. The STOP list is exhaustive: a write
  needed outside the writable set; any need to open a file in "Do not open"; any need to run GPU work.
- **L58:** `CUDA_VISIBLE_DEVICES=99` in every CPU shell and script.
- **L64:** the reads are this worktree and run 1's builds.
- **L65:** no deletes, as stated.
- **L67:** disk as stated; the line writes under `$TMPDIR` only.
- **L74:** filter risk files not opened: as listed in "Do not open". A SHIM-DONE exit=69 moves the order to a Claude
  seat, with no retry on Codex.
- **L79:**
  - L79 budget: --min 420 <= --max 600 - margin 120, and the dry-run budget >= min.
  - L79 (run time): --min 420 >= the worker's 300 s plus the registered quiet wait (up to 5 minutes is outside the
    worker, in the line runner; the lead's runner gives the line 1050 s); basis P5_0's measured 47.8 s worker time,
    x 2.2 for the 4B shape; retry on rc 75 (lease busy) only, the output path suffixed `_r2`.
  - L79 (host proof): `artifacts/dnpf1_f2/HOST_PROOF.json`.
  - L79 (lease side): `artifacts/dnpf1_f2/LEASE_SIDE.json`.
- **L82:** the writable set above; the write list comes from an observed `git status --porcelain -uall`.
- **L114:** big jobs: seat launched in a MemoryMax=14G scope. L114 GPU: lead scope MemoryMax=8G; peak host bytes
  under 1 GB (run 3's `peak_bound_bytes` 520,990,720).
- **L118:** census: the consumers of P5_1's verdict are `dnpf1_gpu_verdict.py` and the TIMING receipts; both stay
  unchanged; P5_1F's verdict is a new file.
- **L125:** the staged line has `--min`/`--max` and an inner timeout.
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/dnpf1_f2/REPORT.md`.
- **L163:** scripts the seat writes print paths via `str(path)` of the absolute path (never `Path.relative_to(ROOT)`);
  static root guard: none in Project-Tensor; F1 companion -> seat.
- **L170:** quiet gate = P5_1's, unchanged (no Codex or agy seat and a 1-minute load of at most 8, waiting up to 5
  minutes in 30-second steps; no timing at load 24 or more), plus the lead runner's SC rule (load under 18 for two
  minutes) and the talk-room lock; recorded the load and seats at start and end; flagged lines carried with
  `quiet: false`, never dropped.
- **L183:** P5_1F's two bars from ENG-DNPF1; reference re-timed in-window (op, chained, composed, op interleaved in one
  line, as P5_1).
- **L196:** clones: n/a (no clone or copy beyond three new script files).
- **ID reuse:** `dnpf1_f2`, `dnpf1f2` and `ENG-DNPF1-F2` are new.
- **L06:** n/a (the fixed numbers are R1's budget, from a measured basis, and the disk and memory floors).
- **L48:** the staged line runs in its dry run exactly as written, with `FORGE_GPU_DRY_RUN=1`.
- **L103:** n/a (no build; build E's module is re-hashed in F0).
- **L124:** n/a (no timing assertion in tests).
- **L164:** floors guard the host proof (job class: one CPU host proof under 1 GB): 12 GB available, 5 GB free on the
  scratch mount; on miss wait 10 min in 60-second steps, then STOP.
- **All other lessons:** n/a.

## Done

Your final message gives: each gate's verdict with its receipt path; the staged line with its dry-run rc; the F0 hashes
before and after; deviations; every file written; a `## Changelog` entry; a `## Prior art` section.
