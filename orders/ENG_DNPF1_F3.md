# ORDER ENG-DNPF1-F3: the blind review's findings fixed (mixed-device refusal, named refusals, docs, fork-safe memo)

Serves GRM's ranked list **line 1, "the first word"**. The fix round for ENG-DNPF1-REV1. Bugs are squashed; the nits
get one fix and close.

## Why

- **ENG-DNPF1-REV1** (Claude Opus, `artifacts/dnpf1_rev1/REVIEW.md`, commit `950a933c4`): blocking 0, minor 1, nit 3.
  - **F1 (minor):** operands on different CUDA devices are not refused and reach the launch.
    `require_cuda_storage` (`tensor_cuda/src/kernels.cu:193-209`) checks only that each operand is a CUDA tensor.
    `gated_delta_step` has the same gap. The file already refuses this case elsewhere, for example
    `fused_sdpa_noncausal` at `kernels.cu:6692-6694`.
  - **F2 (nit):** the prefill's shape refusals (`kernels.cu:9808`, `:9812`, `:9820`) name no operand: the extent check
    passes the literal `"operand"`, and one message covers seven conditions.
  - **F3 (nit):** the new op's operand shapes are not given, and two prior-art placeholders "Unverified — lead to
    check" remain (`kernels.cu:9645`, `tensor_cuda/tensor_cuda/quant.py:111`).
  - **F4 (nit):** the memo's lock (`quant.py:112-124`) is held across the first scipy import; a fork in that window
    leaves the child with a lock no thread there owns.
- All of ENG-DNPF1's card lines and the talk's measured first word ran on build E (`b972de1c`). These fixes touch
  refusals, messages, text and a lock, not arithmetic, so a rebuilt E' must give E's results bit for bit.

## The work (lead rulings)

- **R1 (F1):** both `gated_delta_step` and `gated_delta_prefill` refuse, before any allocation or launch, any two of
  their eight input operands whose `device.type` or `device.index` differ, with a message naming the op and the two
  operands. Follow the pattern at `kernels.cu:6692-6694`. Nothing else in the step changes: its other messages stay
  byte for byte (existing tests and harnesses match them).
- **R2 (F2):** in `gated_delta_prefill` only, each extent refusal names its operand (pass the operand's name to
  `check_int_extent`), and the shape-mismatch refusal is split so that each message names the operand that disagrees
  and gives its shape and the expected shape.
- **R3 (F3):** the Python wrapper's docstring stays one line and gives the operand shapes in short form (for example
  `q,k (B,L,Hk,Dk); v (B,L,H,Dv); a,b (B,L,H); state (B,H,Dk,Dv) -> out (B,L,H,Dv), state`). Replace the two
  placeholders with the verified citation: Yang, Kautz and Hatamizadeh, "Gated Delta Networks", arXiv 2412.06464
  (ICLR 2025), at `kernels.cu:9645`; and Python `functools.lru_cache` and `threading.RLock`, standard library, at
  `quant.py:111`. No other comment is added (lean code).
- **R4 (F4):** the memo is fork-safe: register `os.register_at_fork(after_in_child=...)` so that a child process gets a
  fresh, unlocked lock and keeps the cache it inherited. `_norm_ppf`'s values and its once-per-p rule stay as they are.
- **R5:** the changelog entry goes in the report; no other product change.

## Gates (registered here, before any after-run)

A failed gate is a result. Report it with its receipt.

- **P0 (CPU):** preflight (L01) as ENG-DNPF1's P0; re-locate every file:line cited here; census (L118): every caller and
  test that matches a refusal message of `gated_delta_step` or `gated_delta_prefill` (`rg -n` over `tensor_cuda/`,
  `tests/`, `scripts/`, excluding "Do not open"), with rc and count.
- **K1 (CPU):** build E' from a git archive of your tip state, with its module sha256 and the three tree maps, as
  ENG-DNPF1's K1; build B is ENG-DNPF1's (`6304c605`), re-hashed.
- **T1 (CPU), new tests** in `tensor_cuda/tests/test_dnpf1f3_*.py`:
  - every R2 message names its operand, on each of the seven shape conditions and each extent;
  - the step's messages for its existing refusals are byte for byte as at `bc259f73`;
  - R4: calling the registered after-in-child hook directly (no real fork) leaves an unlocked lock and an intact cache,
    and `_norm_ppf` on 2,017 p values gives the same float64 bits before and after the hook.
  - R1 cannot be shown on this one-GPU host without a hand-built device label; it is checked by reading in the
    confirm review. Say so in the report.
- **S1 (CPU):** the suite comparison of ENG-DNPF1's S1, E' against B: zero differences over BASE's test ids, the new
  test files excluded; null pair B against B.
- **Staged GPU lines** (the lead runs them; dry-run each with `FORGE_GPU_DRY_RUN=1`, rc 78):
  - **G1:** E' against E, bit for bit, on every P1 row of ENG-DNPF1 (`out` and `new_state`), and E' against chained E'
    steps;
  - **G2:** `gated_delta_step` on E' against B on every P2 row, bit for bit;
  - **G3:** P1's refusal rows on E', with the R2 messages.
  - Copy ENG-DNPF1's `scripts/dnpf1_gpu_*.py` byte for byte to `scripts/dnpf1f3_gpu_*.py` first and list every
    changed line (L08). Inner timeouts from a measured basis: P13 on build E took 26.1 s on the card
    (`artifacts/dnpf1/gpu_run1/P13/RESULT.json`); use 300 s inner timeouts with `--min 360 --max 600`.
- **K9:** `git status --porcelain -uall --ignored` lists only the writable set, apart from the lead's dispatch logs.

## Mechanism & scope

- **Measures:** whether the four review findings are fixed without changing any result: E' bit for bit equal to E and
  the step bit for bit equal to B.
- **Mechanism doc:** none (a fix round of ENG-DNPF1; the op is documented at kernels.cu:9625-9646)
- **Exercises:** build E' from a git archive; the new tests; the suite comparison against B; the staged GPU lines.
- **Does not cover:** a mixed-device run (one GPU here); GRM's port; promotion and install; any arithmetic change.
- **Operand census:** P0's census; the shapes of ENG-DNPF1's P1 and P2.
- **Baseline isolation:** build B from ENG-DNPF1 (`bc259f73`), build E from ENG-DNPF1 (`b972de1c`, at
  `/mnt/ForgeRealm/tmp/dnpf1/dnpf1_E_third`), build E' from your tip; every build from a git archive with its sha256.
- **Required evidence:** under `artifacts/dnpf1_f3/`: `P0.json`, `K1.json` and the build record, `T1.json`, `S1.json`
  with its null pair, `GPU_LINES.json`, the dry-run receipts, `L08_LINES.json`, `K9.json`, `WRITE_LIST.txt`,
  `SHA256SUMS`.
- **Forbidden configuration:** GPU work by the seat; edits outside the writable set; any change to arithmetic; editing
  or weakening an existing assertion; changing a default; git writes; deletes.

## Done when

P0, K1, T1 and S1 pass; the three GPU lines are staged with dry runs rc 78; K9 passes. **Stop then.** Write the report
and end. Do not run any GPU line.

**Time limit (a budget, not a rail):** report 3 hours after launch, even if gates are left.

## Where to work

**Seat:** Codex `gpt-6.3-astra`, reasoning effort `high`, service tier `default` (fast is OFF).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_dnpf1`
(branch `dnpf1`, at the commit that adds this order). Edits and builds are AUTHORIZED in:
- `tensor_cuda/src/kernels.cu`: the two ops' refusals and the one citation line only;
- `tensor_cuda/tensor_cuda/__init__.py`: `gated_delta_prefill`'s docstring only;
- `tensor_cuda/tensor_cuda/quant.py`: the memo's lock and the one citation line only;
- new files `tensor_cuda/tests/test_dnpf1f3_*.py` and `scripts/dnpf1f3_*.py`, and the folder `artifacts/dnpf1_f3/`;
- builds, exports, suite copies and scratch under `$TMPDIR`, which the lead sets to `/mnt/ForgeRealm/tmp/dnpf1_f3`.
  Drop each tar once it is unpacked, and drop each suite copy once its comparison is written.

**Read-only:** everything else here, and every other worktree; ENG-DNPF1's builds under `/mnt/ForgeRealm/tmp/dnpf1`;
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
  NVMe. Keep `artifacts/dnpf1_f3/` under 50 MB.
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
- **L09:** line 27: the step's existing messages compared as strings against `bc259f73`'s, no mask. Line 51: the same
  comparison in T1. Line 63: each copy compared to its source with `cmp` before any edit. G1 and G2 compare `numpy.ndarray.tobytes()` of the float32 results, no mask; S1 compares the map from test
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
- **L22:** the 3-hour time limit is a budget, not a rail.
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
    `artifacts/dnpf1_f3/HOST_PROOF.json`.
  - L79 (lease side): every lease-side path of every line run from the sealed argv with the device nodes absent ->
    `artifacts/dnpf1_f3/LEASE_SIDE.json`.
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
- **L127:** Codex seat: the final message is the report. The lead files it at `artifacts/dnpf1_f3/REPORT.md`.
- **L163:** scripts the seat writes print paths via `str(path)` of the absolute path (never `Path.relative_to(ROOT)`);
  static root guard: none in Project-Tensor; T1 companion -> seat.
- **L189:** the suites run from clean git archives.
- **L190:** B and E' run in the same lane, back to back.
- **ID reuse:** `dnpf1_f3`, `dnpf1f3` and `ENG-DNPF1-F3` are new.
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
