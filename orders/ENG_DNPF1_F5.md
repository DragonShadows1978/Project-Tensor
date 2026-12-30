# ORDER ENG-DNPF1-F5: identity rows at batch 3 and batch 10 on both model layouts

Serves GRM's ranked list **line 1, "the first word"**. A staging round only: no product change, no build.

## Why

- GRM's q09 lanes run batches of 2 to 10 through the DeltaNet layer (GRM, mail `20261230-063633`). ENG-DNPF1's P1
  measured the op against chained steps bit for bit at B = 2 only, on the 0.8B layout, at L up to 207
  (`tensor_cuda/tests/dnpf1_reference.py:7-14`). B = 3 to 10, the 4B layout at B > 1, and longer rows at B > 1 are not
  measured.

## The work (lead rulings)

- **R1, G5,** one staged GPU line on build E'' (`fc0970e9`, `/mnt/ForgeRealm/tmp/dnpf1_f4/dnpf1_Epp`, receipt
  `artifacts/dnpf1_f4/BUILD_Epp.json`): for (B, H, Hk, Dk, Dv) in (3, 16, 16, 128, 128), (10, 16, 16, 128, 128),
  (3, 32, 16, 128, 128) and (10, 32, 16, 128, 128), at L = 1, 33, 207 and 512, zero and nonzero state, with draws as
  `dnpf1_reference.draws` makes them (the batch replaces the shape's B):
  - `gated_delta_prefill` on E'' equals, bit for bit, L chained `gated_delta_step` calls on E'' (`out` and
    `new_state`);
  - `gated_delta_prefill` on E'' equals `gated_delta_prefill` on build E (`b972de1c`) bit for bit;
  - every input is unchanged after the call (bytes before and after).
- **R2, the scripts.** Copy `scripts/dnpf1f4_gpu_line.py`, `dnpf1f4_gpu_rows.py`, `dnpf1f4_gpu_step.py` and
  `dnpf1f4_gpu_verdict.py` byte for byte to `scripts/dnpf1f5_*.py`, then change only what R1 needs, and list every
  changed line (L08). Every receipt goes to `artifacts/dnpf1_f5/` or `$TMPDIR`. Inner timeout 300 s, `--min 360
  --max 600` (basis: P13 on build E, 78 rows up to the 4B at L = 1,517, took 26.1 s on the card,
  `artifacts/dnpf1/gpu_run1/P13/RESULT.json`).
- **R3, lean code**; the changelog entry in the report.

## Gates (registered here, before any run)

- **F0 (CPU):** preflight (L01): `python3 --version`, `git --version`, each with a no-op; record only the first line of
  each tool's version output. Re-locate every file:line cited here. Re-hash builds E and E'' against their receipts.
- **F1 (CPU):** the verdict on constructed returns: equal arrays PASS; one differing bit in `out`, in `new_state`, or in
  an input after the call: RED; a `RESULT.json` that says PASS with the line's exit 124: RED. Receipt
  `VERDICT_FIXTURES.json`.
- **F2 (CPU):** host proof (every row prepared on the CPU up to the device call, with its host bytes) and lease side,
  as F4's. Receipts `HOST_PROOF.json`, `LEASE_SIDE.json`.
- **F3 (CPU):** dry run through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1`: rc 78. Receipt `DRY_RUNS.json`.
- **K9:** `git status --porcelain -uall --ignored` lists only the writable set, apart from the lead's dispatch logs.

## Mechanism & scope

- **Measures:** whether the op stays bit for bit equal to chained steps, and to build E, at batch 3 and 10 on both
  layouts.
- **Mechanism doc:** none (a staging round of ENG-DNPF1; the op is documented at kernels.cu:9625-9646)
- **Exercises:** the copied scripts, the verdict on constructed returns, the host proof and the dry run.
- **Does not cover:** batches above 10; any product change; GRM's batch line (closeness through the port).
- **Operand census:** R1's sixteen shape and length pairs, two states each.
- **Baseline isolation:** builds E and E'' from their receipts, re-hashed in F0.
- **Required evidence:** under `artifacts/dnpf1_f5/`: `F0.json`, `VERDICT_FIXTURES.json`, `HOST_PROOF.json`,
  `LEASE_SIDE.json`, `DRY_RUNS.json`, `GPU_LINES.json`, `L08_LINES.json`, `K9.json`, `WRITE_LIST.txt`, `SHA256SUMS`.
- **Forbidden configuration:** GPU work by the seat; edits outside the writable set; any product change; writes under
  earlier rounds' folders; git writes; deletes.

## Done when

F0 to F3 and K9 pass. **Stop then.** Write the report and end. Do not run any GPU line.

**Time limit (a budget, not a rail):** report 1 hour after launch, even if gates are left.

## Where to work

**Seat:** Codex `gpt-6.2-sol`, reasoning effort `xhigh`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1`
(branch `dnpf1`, at the commit that adds this order). Edits are AUTHORIZED in:
- new files `scripts/dnpf1f5_*.py` and the folder `artifacts/dnpf1_f5/`;
- scratch under `$TMPDIR`, which the lead sets to `/mnt/ForgeRealm/tmp/dnpf1_f5`.

**Read-only:** everything else here, and every other worktree; earlier rounds' builds under `/mnt/ForgeRealm/tmp/`.

**Do not open (they stop Codex seats):**
- `tensor_cuda/tensor_cuda/__init__.py` lines 1620 to 1645, and `tensor_cuda/src/bindings.cpp` lines 820 to 850;
- everything under `tc_signal/`, `tensor_cuda/tests/support/` and `scripts/apa_ds1def_harness/`;
- `tensor_cuda/tests/test_eng6_operand_contracts.py` (not used in this round);
- the lead's dispatch logs under `logs/`;
- any other file that `rg -l 'ctyp[e]s|LD_PRE[L]OAD'` lists (the brackets keep this order itself off that list). Check
  each file before opening it; never read, copy or edit one. Running them inside a suite is fine.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:**
  - no personal names;
  - home paths as `os.path.expanduser('~/…')` or `$HOME/…`;
  - other projects' code cited as file:line, never copied into receipts.
- No git writes. Read-only git is allowed, and so is `git archive` to a file under `$TMPDIR`. No subagents. No
  background waits. No network.
- Every command runs with `timeout` and `nice -n 19`: under 30 minutes, or under 60 for builds.
- **The machine is shared:** run one build or one suite at a time, builds at `-j 4` at most. Check that
  `MemAvailable` is at least 12 GB before each build or suite.
- **Memory scope:** the lead launches this seat inside a `MemoryMax=14G` scope (`OOMPolicy=continue`). Never call
  `systemd-run` or start any scope; run jobs as direct child processes.
- **GPU:** none.
  - Never remove or override `CUDA_VISIBLE_DEVICES` in a child of yours; run CPU work with it set to `99`.
  - Never run `compute-sanitizer` or `nvidia-smi`.
- **Disk:** `/` had 250 GB free, the NVMe (`/mnt/ForgeRealm`) about 140 GB and the scratch mount (`/mnt/ForgeRealm/tmp`) 26 GB at sealing; stop below 5 GB free on the scratch mount. Check `df -h / /mnt/ForgeRealm`
  before each build or export. Stop building below 40 GB free on `/`, and stop exporting below 50 GB free on the
  NVMe. Keep `artifacts/dnpf1_f5/` under 20 MB.
- **No deletes.** Claude's delete guard does not cover this seat, so the rule is yours to keep. Never run `rm`,
  `rmdir`, `unlink`, `shred`, `truncate`, `git clean`, `find -delete` or an inline delete call outside `/tmp` and
  `$TMPDIR`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md, with a report heading. The lead verified the citation: Yang, Kautz and
  Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule", arXiv 2412.06464 (ICLR 2025). Never copy code
  from any outside library.

## Registration checklist (order-lint)

- **L01:** the preflight in F0.
- **L03:** G5's bars: bit for bit against chained steps on E'', bit for bit against build E, inputs unchanged.
- **L08:** the four GPU scripts copied byte for byte first, every changed line listed in `L08_LINES.json`.
- **L09:** G5 compares `numpy.ndarray.tobytes()` of the float32 results, no mask; inputs compared as bytes before and
  after, no mask; each copied script compared to its source with `cmp` before any edit.
  - clock files: none compared (timing receipts are not compared); per-run ids: pids and temp paths excluded; null pair:
    n/a (deterministic GPU kernels on fixed draws; G5 compares within one line).
- **L12:** inherited gates: G5 is ENG-DNPF1's P1 rule (op against chained steps, bit for bit) copied whole, with ONE
  stated change: new batch rows, on E''.
- **L13:** n/a (no suite comparison in this round).
- **L16:** the cheapest passes, and what excludes each: a verdict that passes everything: F1's RED fixtures; a line that
  runs only B = 1: R1's row list is checked against `GPU_LINES.json` in F2's host proof.
- **L19:** G5 rows check that `out` is finite and not all zero, and that `new_state` differs from the input state.
- **L20:** shapes, lengths and states fixed in R1.
- **L21:** write as if public, as stated.
- **L22:** the 1-hour time limit is a budget, not a rail.
- **L23:** n/a (no RED rail; the word appears only in "a budget, not a rail").
- **L25:** both sides of every compared value are GPU kernels; no host BLAS or thread pool enters a compared value; the
  rows add the batch sizes GRM's q09 lanes use (2 to 10, here 3 and 10) on both layouts.
- **L30:** build E's module sha256 is `artifacts/dnpf1/K1.json:13`; build E'' is in `artifacts/dnpf1_f4/BUILD_Epp.json`.
- **L44:** every number in the report comes from a receipt line.
- **L56:** (a) a slip in running your own tools: record it, re-run, and continue. The STOP list is exhaustive: a write
  needed outside the writable set; any need to open a file in "Do not open"; any need to run GPU work.
- **L58:** `CUDA_VISIBLE_DEVICES=99` in every CPU shell and script.
- **L64:** the reads are this worktree and the earlier rounds' builds.
- **L65:** no deletes, as stated.
- **L67:** disk as stated; the GPU line writes under `$TMPDIR` only.
- **L74:** filter risk files not opened: as listed in "Do not open". A SHIM-DONE exit=69 moves the order to a Claude
  seat, with no retry on Codex.
- **L79:**
  - L79 budget: --min 360 <= --max 600 - margin 120, and the dry-run budget >= min.
  - L79 (run time): --min 360 >= the 300 s inner timeout; basis P13's 26.1 s for 78 rows on the card; retry on rc 75
    (lease busy) only, the output path suffixed `_r2`.
  - L79 (host proof): `artifacts/dnpf1_f5/HOST_PROOF.json`.
  - L79 (lease side): `artifacts/dnpf1_f5/LEASE_SIDE.json`.
- **L82:** the writable set above; the write list comes from an observed `git status --porcelain -uall`.
- **L103:** n/a (no build; E and E'' re-hashed in F0).
- **L114:** big jobs: seat launched in a MemoryMax=14G scope. L114 GPU: lead scope MemoryMax=8G; peak host bytes under
  4 GB, measured in `HOST_PROOF.json`.
- **L117:** n/a (inference only).
- **L118:** n/a (no product change; the line is new).
- **L125:** the staged line has `--min`/`--max` and an inner timeout.
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/dnpf1_f5/REPORT.md`.
- **L163:** scripts the seat writes print paths via `str(path)` of the absolute path (never `Path.relative_to(ROOT)`);
  static root guard: none in Project-Tensor; F1 companion -> seat.
- **L164:** floors guard the host proof (one CPU job under 4 GB): 12 GB available, 5 GB free on the scratch mount; on
  miss wait 10 min in 60-second steps, then STOP.
- **L190:** E and E'' run in the same lane, back to back, inside G5.
- **ID reuse:** `dnpf1_f5`, `dnpf1f5` and `ENG-DNPF1-F5` are new.
- **L06, L14, L15, L119, L124, L128, L189:** n/a (no count thresholds, gain gate, art bar, harness-review rule, timing
  assertion, arm-swap runner or suite).
- **All other lessons:** n/a.

## Done

Your final message gives: each gate's verdict with its receipt path; the staged line with its dry-run rc; deviations;
every file written; a `## Changelog` entry; a `## Prior art` section.
