# ORDER ENG-DNPF1-F4: keep the uniform host-storage refusal when host and CUDA operands are mixed

Serves GRM's ranked list **line 1, "the first word"**. A short fix of ENG-DNPF1-F3. No arithmetic change.

## Why

- **ENG-DNPF1-F3** (commit `a2450da45`, `artifacts/dnpf1_f3/REPORT.md`) added `check_gated_delta_devices`
  (`tensor_cuda/src/kernels.cu`, the function before `gated_delta_step`), called first in both ops. It compares
  `device.type` and `device.index`. So a call that mixes host and CUDA operands now reports
  `"<op>: device mismatch between q and <name>"` instead of the uniform ENG8-H host-storage refusal
  `"<op>: <name> must be a CUDA tensor (got host storage)"` (`kernels.cu:193-209`, `require_cuda_storage`). Five
  ENG8-H harnesses expect the uniform text for this mixed case (F3's P0 census). The F3 order itself asked for both
  ("type or index" in R1, and "the step's other messages stay byte for byte"): a lead registration conflict, settled
  here for the uniform refusal.
- F3's inherited archive helper also appended rows to a committed receipt (`artifacts/dnpf1/FLOORS.jsonl`); the lead
  restored it. This round must not write there.

## The work (lead rulings)

- **R1.** `check_gated_delta_devices` compares `device.index` only among operands whose `device.type` is CUDA. Operands
  of different types are left to the existing host-storage refusal, so its message is byte for byte build B's. Two
  CUDA operands with different indices are still refused before any allocation, with F3's message. Nothing else
  changes.
- **R2.** Reuse F3's scripts: copy `scripts/dnpf1f3_*.py` byte for byte to `scripts/dnpf1f4_*.py`, list every changed
  line (L08), and route every log or receipt into `artifacts/dnpf1_f4/` or `$TMPDIR` (no write under any earlier
  round's folder; K9 checks it).
- **R3, lean code**; the changelog entry in the report.

## Gates (registered here, before any after-run)

A failed gate is a result. Report it with its receipt.

- **P0 (CPU):** preflight (L01) as F3's; re-locate every file:line cited here.
- **K1 (CPU):** build E'' from a git archive of your tip, with its module sha256 and the three tree maps; it differs
  from F3's E' (`3c422928`) only in `kernels.cu`.
- **T1 (CPU):** F3's `tensor_cuda/tests/test_dnpf1f3_refusals.py` passes on E'' unchanged.
- **S1 (CPU):** F3's S1 comparison, E'' against B: zero differences over BASE's test ids; null pair B against B.
- **Staged GPU lines** (the lead runs them; dry run each, rc 78): F3's G1, G2 and G3 re-staged for E'' (G1: E''
  against E bit for bit on every P1 row; G2: the step on E'' against B; G3: the refusal rows on E''), plus **G4**:
  for each op and each of its eight inputs, one call with that input on the host and the other seven on CUDA. The
  step's message equals build B's byte for byte; the prefill's is `"gated_delta_prefill: <name> must be a CUDA tensor
  (got host storage)"`. Inner timeouts 300 s, `--min 360 --max 600`, as F3's lines.
- **K9:** `git status --porcelain -uall --ignored` lists only the writable set, apart from the lead's dispatch logs.

## Mechanism & scope

- **Measures:** that the mixed host/CUDA refusal is the uniform one again, and that E'' equals E bit for bit.
- **Mechanism doc:** none (a fix round of ENG-DNPF1; the op is documented at kernels.cu:9625-9646)
- **Exercises:** build E'' from a git archive; F3's tests; the suite comparison; the staged GPU lines.
- **Does not cover:** a mixed-index run (one GPU here); GRM's port; promotion and install.
- **Operand census:** F3's P0 census; ENG-DNPF1's P1 and P2 rows; G4's sixteen calls.
- **Baseline isolation:** builds B (`6304c605`) and E (`b972de1c`) from ENG-DNPF1, E'' from your tip; all from git
  archives with their sha256.
- **Required evidence:** under `artifacts/dnpf1_f4/`: `P0.json`, `K1.json` and the build record, `T1.json`, `S1.json`
  with its null pair, `GPU_LINES.json`, the dry-run receipts, `HOST_PROOF.json`, `LEASE_SIDE.json`, `L08_LINES.json`,
  `K9.json`, `WRITE_LIST.txt`, `SHA256SUMS`.
- **Forbidden configuration:** GPU work by the seat; edits outside the writable set; any arithmetic change; editing an
  existing test; writes under any earlier round's folder; git writes; deletes.

## Done when

P0, K1, T1 and S1 pass; the four GPU lines are staged with dry runs rc 78; K9 passes. **Stop then.** Write the report
and end. Do not run any GPU line.

**Time limit (a budget, not a rail):** report 90 minutes after launch, even if gates are left.

## Where to work

**Seat:** Codex `gpt-6.2-sol`, reasoning effort `xhigh`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1`
(branch `dnpf1`, at the commit that adds this order). Edits and builds are AUTHORIZED in:
- `tensor_cuda/src/kernels.cu`: `check_gated_delta_devices` only;
- new files `scripts/dnpf1f4_*.py` and `tensor_cuda/tests/test_dnpf1f4_*.py`, and the folder `artifacts/dnpf1_f4/`;
- builds, exports, suite copies and scratch under `$TMPDIR`, which the lead sets to `/mnt/ForgeRealm/tmp/dnpf1_f4`.
  Drop each tar once it is unpacked, and each suite copy once its comparison is written.

**Read-only:** everything else here, and every other worktree; earlier rounds' builds under `/mnt/ForgeRealm/tmp/`;
production's pybind11 copy at `/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src`.

**Do not open (they stop Codex seats):**
- `tensor_cuda/tensor_cuda/__init__.py` lines 1620 to 1645, and `tensor_cuda/src/bindings.cpp` lines 820 to 850;
- everything under `tc_signal/`, `tensor_cuda/tests/support/` and `scripts/apa_ds1def_harness/`;
- `tensor_cuda/tests/test_eng6_operand_contracts.py`, which runs inside S1 only;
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
  NVMe. Keep `artifacts/dnpf1_f4/` under 50 MB.
- **No deletes.** Claude's delete guard does not cover this seat, so the rule is yours to keep. Never run `rm`,
  `rmdir`, `unlink`, `shred`, `truncate`, `git clean`, `find -delete` or an inline delete call outside `/tmp` and
  `$TMPDIR`. Leave and list.
- Never kill a process you did not start. Never walk `/`, `/mnt` or `/mnt/Shared` recursively.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md, with a report heading. The lead verified the citation: Yang, Kautz and
  Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule", arXiv 2412.06464 (ICLR 2025). Never copy code
  from any outside library.

## Registration checklist (order-lint)

- **L01:** the preflight in P0.
- **L03:** the bars: G1 and G2 bitwise; S1 zero differences; T1's messages exact.
- **L08:** the GPU scripts copied byte for byte first, every changed line listed.
- **L09:** line 13 and line 21: messages compared as strings against build B's, no mask. Line 24: each copied script
  compared to its source with `cmp` before any edit. Line 41: the step's G4 message compared as a string against build
  B's, no mask. G1 and G2 compare `numpy.ndarray.tobytes()` of the float32 results, no mask; S1 compares the map from test
  id to outcome from pytest junit XML, masked by key `time`, `timestamp`, `hostname`; T1 compares message strings and
  float64 bits (`struct.pack('<d', x)`) exactly. Clock files: junit times masked; logs not compared. Per-run ids:
  pids and temp paths excluded. Null pair: B against B (S1) -> pass.
- **L13:** S1: additions excluded = the new test files; compared set = BASE's members only.
- **L16:** the cheapest passes, and what excludes each: a device check that never fires: the confirm review reads it
  (no one-GPU test can fire it, stated); messages unchanged: T1; an arithmetic change hidden by the fixes: G1 bitwise
  E' against E.
- **L19:** G1 rows check that `out` is finite and not all zero.
- **L20:** shapes and rows are ENG-DNPF1's P1 and P2.
- **L21:** write as if public, as stated.
- **L22:** the 90-minute time limit is a budget, not a rail.
- **L23:** n/a (no RED rail; the word appears only in "a budget, not a rail").
- **L30:** build E's module sha256 is `artifacts/dnpf1/K1.json:13`, build B's `:8`.
- **L44:** every number in the report comes from a receipt line.
- **L56:** (a) a slip in running your own tools: record it, re-run, and continue. The STOP list is exhaustive: a write
  needed outside the writable set; any need to open a file in "Do not open"; any need to run GPU work.
- **L58:** `CUDA_VISIBLE_DEVICES=99` in every CPU shell and script.
- **L64:** the reads are this worktree, ENG-DNPF1's builds and production's pybind11 copy.
- **L65:** no deletes, as stated.
- **L67:** disk as stated; the GPU lines write under `$TMPDIR` only.
- **L74:** filter risk files not opened: as listed in "Do not open". A SHIM-DONE exit=69 moves the order to a Claude
  seat, with no retry on Codex.
- **L79:**
  - L79 budget: every staged line has --min 360 <= --max 600 - margin 120, and its dry-run budget >= min.
  - L79 (run time): --min 360 >= the 300 s inner timeout; basis P13's 26.1 s on the card; retry on rc 75 (lease busy)
    only, the output path suffixed `_r2`.
  - L79 (host proof): every step of every line prepared on the CPU build E' up to the device call ->
    `artifacts/dnpf1_f4/HOST_PROOF.json`.
  - L79 (lease side): every lease-side path of every line run from the sealed argv with the device nodes absent ->
    `artifacts/dnpf1_f4/LEASE_SIDE.json`.
- **L82:** the writable set above; the write list comes from an observed `git status --porcelain -uall`.
- **L90:** the product files are edited only as R1 to R4 allow; tests run unchanged in S1; harness files untouched.
- **L103:** the build record carries the three tree maps.
- **L114:** big jobs: seat launched in a MemoryMax=14G scope. L114 GPU: lead scope MemoryMax=8G; peak host bytes per
  line under 4 GB, measured on the CPU side in `HOST_PROOF.json`.
- **L117:** n/a (inference only).
- **L118:** P0's census of the message readers.
- **L124:** timing assertions: as ENG-DNPF1's S1 (the seat records `rg -n 'wait_for|elapsed|perf_counter|monotonic|sleep\(' tensor_cuda/tests tests`
  count and lines; rule re-run 3 per class).
- **L125:** each staged line has `--min`/`--max` and an inner timeout.
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/dnpf1_f4/REPORT.md`.
- **L163:** scripts the seat writes print paths via `str(path)` of the absolute path (never `Path.relative_to(ROOT)`);
  static root guard: none in Project-Tensor; T1 companion -> seat.
- **L189:** the suites run from clean git archives.
- **L190:** B and E' run in the same lane, back to back.
- **ID reuse:** `dnpf1_f4`, `dnpf1f4` and `ENG-DNPF1-F4` are new.
- **L12:** inherited gates: G1/G2/G3 are ENG-DNPF1's P1, P2 and P3 rows copied whole, with ONE stated change each: the
  module under test is E' (and G1 adds E against E' bit for bit).
- **L25:** both sides of G1 and G2 are GPU kernels; no host BLAS or thread pool enters a compared value; the call shapes
  are ENG-DNPF1's P1 rows (L 1 to 1,517, B 1 and 2, the 512-token chunk chain), which cover the port's prefill and
  decode shapes.
- **L164:** floors guard builds and suite runs (job class: jobs over 1 GB): 12 GB available and the disk floors above;
  on miss wait 10 min in 60-second steps, then STOP.
- **L06, L14, L15, L119, L128:** n/a (no count thresholds, gain gate, art bar, harness-review rule or arm-swap runner).
- **All other lessons:** n/a.

## Done

Your final message gives: each gate's verdict with its receipt path; the build module sha256s; the GPU lines staged
with their dry-run rc; deviations; every file written; a `## Changelog` entry; a `## Prior art` section.
