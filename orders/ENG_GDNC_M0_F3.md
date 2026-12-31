# ORDER ENG-GDNC-M0-F3: the memory readout consumes the CUDA error slot before it throws

Serves GRM's ranked list **line 8, "arm A: tuning on our engine"**. A fix round from the blind review
ENG-GDNC-M0-REV1 (`artifacts/gdnc_m0_rev1/REVIEW.md`: blocking 1, nit 1), before the branch goes into production
with the chunked training op (the owner's answer A, 2026-12-31).

## Why

- **F01 (blocking).** `memory_check` (`tensor_cuda/src/kernels.cu:250-253`) throws on a failed CUDA status but never
  reads the thread's last-error slot. The next unrelated engine call then reports the stale error as its own
  (`cuda_check_last`, `kernels.cu:154-160`). The engine's rule since ENG8-A R-A2 (ENG-STALE-LAST-ERROR) is: build the
  report, consume the slot, then throw. `check_cuda_status` (`kernels.cu:166-174`) does exactly that.
- **F02 (nit).** The open "Unverified — lead to check" note at `kernels.cu:248-249` can be closed: the CUDA
  Programming Guide, section 4.3.4.3 "Resource Usage Statistics", documents the four counters and the reset.
- **Outside the diff, from the same review:** `test_gdnc_m0_memory_stats.py` never makes a pooled allocation, so a
  reset that did nothing would pass. This round adds the missing device check.

## The work (lead rulings)

- **R1, F01.** Every CUDA call in `memory_stats()` and `reset_memory_high()` goes through `check_cuda_status(status,
  fn, call)` (or a helper with the same build-consume-throw order). The messages keep their prefix
  `"<function>: <CUDA call>"`, which the existing test matches. Nothing else in `kernels.cu` changes.
- **R2, F02 (nit, one fix).** Replace the open note with the Programming Guide citation.
- **R3, tests.**
  - New `tensor_cuda/tests/test_gdnc_m0f3_slot.py`, CPU rows under the engine's host-memory CUDA runtime stand-in,
    as `tensor_cuda/tests/test_eng8a_stand_in.py` runs its rows (child interpreter, stand-in preloaded, GPU hidden).
    For each of the two functions and each CUDA call in it, inject a failure into that call; the function raises a
    `RuntimeError` naming itself and the call; afterwards the thread's last-error slot is clean and an unrelated upload
    and `a + a` succeed.
  - In the same file, a GPU test (skipped with the GPU hidden): with `set_alloc_pooling(True)`, allocate 64 MiB;
    `pool_used_current` rises by at least 64 MiB; after `reset_memory_high()`, each high mark equals its current value;
    after releasing and `empty_cache()`, `pool_used_current` returns within 1 MiB.
- **R4, lean code.** Add no comments that explain code; docstrings are one line at most. The why goes in the
  `## Changelog` entry in your report.

## Gates (registered here, before any run)

A failed gate is a result. Report it with its receipt.

- **P0 (CPU):** preflight (`nvcc --version` for `/usr/local/cuda-12.6/bin/nvcc`, `/usr/local/cuda-12.6/bin/cuobjdump
  --version`, `python3 --version`, `git --version`, each with a no-op); re-locate every file:line cited here; census
  (L118) of every call site of `memory_check` and every test that reads the readout's messages (`rg -n
  'memory_stats|reset_memory_high|memory_check' tensor_cuda tests scripts`), with command, rc and hit count. Receipt
  `artifacts/gdnc_m0_f3/P0.json`.
- **K1 (CPU builds):** build **E4** from a git archive of your tip state, as `scripts/gdnc_b1f3_build.py` builds E3,
  with its module sha256 and the three tree maps. Build **E3** is module `93e3d27c…`, read-only at
  `/mnt/ForgeRealm/Project-Tensor/Fork/engine_keep/gdnc_b1f3_E3_93e3d27c/source/tensor_cuda`.
- **D0 (CPU), device code unchanged:** `cuobjdump -sass` of E3's and E4's modules, compared function by function.
  Bar: 0 differences in any function's SASS. Receipt `artifacts/gdnc_m0_f3/SASS.json` with the per-function sha256s.
- **T1 (CPU):** `test_gdnc_m0_memory_stats.py` and the CPU rows of `test_gdnc_m0f3_slot.py` pass on E4 with the GPU
  hidden.
- **M (CPU mutant):** E4 with R1 reverted in a scratch archive (the slot not consumed) fails the new CPU rows; a
  marker shows the mutated helper ran. Receipt `artifacts/gdnc_m0_f3/MUTANT.json`.
- **S1 (CPU suite):** per test ID, E3's tree (commit `087d9e131`, with module E3) against E4, each from a fresh git
  archive, `CUDA_VISIBLE_DEVICES=99`, scope `tensor_cuda/tests` and `tests`. Bar: 0 differences outside the new test
  file.
- **G (GPU, staged, one line):** on E4, `pytest` of `test_gdnc_m0_memory_stats.py`, `test_gdnc_m0f3_slot.py`,
  `test_gdnc_b1_refusals.py`, `test_gated_delta_step.py` and `test_dnpf1_prefill.py`; then one row of the chunked op,
  the 0.8B shape at L = 386, seed 0, forward and backward, on E3 and on E4 in two child processes, compared by
  `tobytes()`. Bar: 0 test failures; the five tensors bitwise equal.
- **K9:** `git status --porcelain -uall --ignored` lists only the writable set, apart from the earlier rounds'
  exceptions (the lead's dispatch logs under `logs/`, `scratch/gdnc_d1/`, `artifacts/gdnc_d1_f1/G1.json`, the
  held-back `*.log` files under `artifacts/gdnc_m0/gpu_run1/`, the `SCRATCH.txt.gz` files under `artifacts/gdnc_b1*/`,
  and B1's moved-aside first-round files).

## CPU and GPU lines

- **CPU (the seat runs them):** P0, K1, D0, T1, M, S1.
- **GPU (the seat stages, the lead runs):** line G, written as a `forge-gpu-run` line with `--min`/`--max 600`/
  `--margin 120` and an inner `timeout` in `artifacts/gdnc_m0_f3/GPU_LINE.json`, with its lead and verdict commands.
  `--min` at least 120 s and 3 x the CPU-side time of its steps, rounded up to 30 s. Dry-run it through
  `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` (rc 78).

## Mechanism & scope

- **Measures:** whether a failed readout call leaves the CUDA error slot clean, whether the readout's counters move
  with a pooled allocation and reset as documented, and whether the fix changes any device code or existing result.
- **Mechanism doc:** none (a two-function host fix; the rule is ENG8-A R-A2 in `tensor_cuda/CHANGELOG.md`)
- **Exercises:** builds E3 and E4; the stand-in rows; the CPU suite; the staged GPU line.
- **Does not cover:** the chunked op's arithmetic (unchanged device code, D0), promotion and install.
- **Operand census:** P0's census; the two functions and each of their CUDA calls.
- **Baseline isolation:** E3 by its module sha256; E4 from a git archive of the tip; the live worktree is never built
  or imported.
- **Required evidence:** under `artifacts/gdnc_m0_f3/`: `P0.json`, `BUILD_E4.json`, `SASS.json`, the T1 and S1
  receipts, `MUTANT.json`, `GPU_LINE.json` with its dry-run receipt, `K9.json`, `SHA256SUMS`.
- **Forbidden configuration:** any GPU work by the seat; edits outside the writable set; any change in `kernels.cu`
  beyond R1 and R2; editing or weakening any existing assertion; changing a default; torch or transformers; git
  writes; deletes.

## Done when

All of these hold, each with its receipt under `artifacts/gdnc_m0_f3/`:
1. P0, K1, D0, T1, M and S1 pass.
2. Line G is staged and its dry run exits 78.
3. K9 passes.

**Stop then.** Your final message is the report. Do not run the GPU line, or edit `docs/` or
`tensor_cuda/CHANGELOG.md`.

**Time limit (a budget, not a rail):** report 3 hours after you start, even if gates are left.

## Where to work

**Seat:** a Claude Opus seat (the stand-in rows inject CUDA failures, which stops Codex seats).

YOUR WRITABLE TARGET is `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_gdnc`
(branch `gdnc-b1`, at the commit that adds this order). Edits and builds are AUTHORIZED in:
- `tensor_cuda/src/kernels.cu`: R1 and R2 only;
- new files `tensor_cuda/tests/test_gdnc_m0f3_*.py` and `scripts/gdnc_m0f3_*.py`, and the folder
  `artifacts/gdnc_m0_f3/`;
- builds, exports, suite copies and scratch under
  `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tmp_gdnc_m0f3` (on the NVMe, outside this worktree);
  drop each tar once unpacked and your suite copies once S1 has its receipts.

**Read-only:** everything else here and every other worktree; module E3's keep copy; the production repository's
pybind11 copy at `/mnt/ForgeRealm/Project-Tensor/tensor_cuda/build/_deps/pybind11-src`.

**Rules:**
- Read `/mnt/Shared/HOUSE_RULES.md` and `/mnt/ForgeRealm/Project-Tensor/AGENTS.md` first. This order is immutable.
- **Write as if public:** no personal names; home paths as `os.path.expanduser('~/…')` or `$HOME/…`; other projects'
  code cited as file:line, never copied into receipts.
- No git writes (read-only git and `git archive` to the scratch folder are allowed). No subagents. No network.
- **No torch and no transformers.**
- Every command with `timeout` and `nice -n 19`, under 30 minutes, or under 60 for builds. One build or suite at a
  time, `-j 4` at most. Before each build or suite (jobs over 1 GB), `MemAvailable` at least 12 GB; if not, wait in
  60-second steps up to 10 minutes, then STOP.
- **GPU:** none. Run CPU work with `CUDA_VISIBLE_DEVICES=99`; never remove or override it in a child. Never run
  `compute-sanitizer` or `nvidia-smi`.
- **Disk:** check `df -h / /mnt/ForgeRealm` before each build or export; stop building below 40 GB free on `/`, stop
  exporting below 50 GB free on the NVMe. Keep `artifacts/gdnc_m0_f3/` under 10 MB.
- **No deletes** outside `/tmp` and the scratch folder. Never kill a process you did not start. Never walk `/`, `/mnt`
  or `/mnt/Shared` recursively.
- **Your final message is the report.**
- **Prior Art Directive:** as in AGENTS.md, with a report heading: the CUDA Runtime error model and the engine's ENG8-A
  R-A2 rule; the CUDA Programming Guide 4.3.4.3 for the counters; library-level fault injection as
  `test_eng8a_stand_in.py` cites it.

## Registration checklist (order-lint)

- **L01:** the preflight in P0.
- **L03:** the accept bars: D0 0 SASS differences; T1 and S1 as stated; M the mutant fails the new rows; G 0 failures
  and the five tensors bitwise. Each one-sided.
- **L04:** n/a (no builder rungs).
- **L06:** n/a (the fixed numbers are 64 MiB, 1 MiB and the floors, stated above).
- **L08:** n/a (no house script is copied; the build follows `scripts/gdnc_b1f3_build.py`, which the seat may call
  unchanged or copy to `scripts/gdnc_m0f3_build.py` with every changed line listed).
- **L09:** line 40: the preflight compares nothing; line 48: "compared function by function" = SASS text per function
  compared by sha256, no mask; line 49: "0 differences in any function's SASS", the same rule; line 84: the receipts
  listed, no comparison; line 202: "the SASS comparison" is D0's rule. S1 compares the map from test ID to outcome from
  junit XML. Clock files: the junit XML masked by key `time`, `timestamp`, `hostname`; logs not compared. Per-run ids:
  pids and temp paths excluded; null pair for S1 from the earlier rounds (`artifacts/gdnc_b1/S1_NULL.json`, 7,702 IDs
  identical). G compares `tobytes()`, no mask.
- **L13:** S1: additions excluded = the new test file; compared set = E3 tree's members only.
- **L16:** the cheapest passes, and what excludes each: a fix that clears the slot only on the first call (the rows
  inject into every call); a test that never sees the slot (mutant M); a fix that changes device code (D0).
- **L19:** the GPU test's rise of at least 64 MiB and the reset's high = current.
- **L21:** write as if public, as stated.
- **L22:** the 3-hour time limit is a budget, not a rail.
- **L23:** n/a (no RED rail).
- **L41:** the mutant marker, as stated.
- **L44:** every number in the report comes from a receipt line.
- **L48:** line G runs in its dry run exactly as written, with `FORGE_GPU_DRY_RUN=1`; its verdict runs on a constructed
  return in a fixture receipt.
- **L56:** (a) a slip in running your own tools: record it, re-run, and continue. The STOP list: a write needed
  outside the writable set; any need to run GPU work; any SASS difference that R1 and R2 do not explain.
- **L58:** `CUDA_VISIBLE_DEVICES=99` in every CPU shell and script.
- **L64:** the reads are this worktree, E3's keep copy and production's pybind11 copy.
- **L65:** no deletes, as stated.
- **L67:** the GPU line writes under the scratch folder only.
- **L79:** dry run only, through `FORGE_GPU_DRY_RUN=1`.
  - L79 budget: every staged line has --min 120 <= --max 600 - margin 120, and its dry-run budget >= min.
  - L79 (run time): each line --min >= 3 x the CPU-side time of its steps, rounded up to 30 s (basis: the host proof
    below); retry on rc 75 only, the same argv with the output path suffixed `_r2`.
  - L79 (host proof): 1 line x its steps (the pytest collection and the op row prepared up to the device call) on the
    CPU build E4 at the 0.8B shape, L = 386 -> `artifacts/gdnc_m0_f3/HOST_PROOF.json`.
  - L79 (lease side): 1 lease-side path run from the sealed argv with the device nodes absent ->
    `artifacts/gdnc_m0_f3/LEASE_SIDE.json`.
- **L82:** the writable set above; the write list in the report comes from an observed `git status --porcelain -uall`.
- **L90:** roles: `kernels.cu` edited only as R1 and R2 allow; existing tests run unchanged in S1.
- **L114:** big jobs: builds and suites under the floors above.
- **L117:** n/a (no gradient change).
- **L118:** the P0 census.
- **L124:** timing assertions: n/a beyond rerunning a test that fails on one arm only up to 3 times (lane S1).
- **L125:** line G has `--min`/`--max` and an inner timeout.
- **L127:** a Claude seat: the final message is the report; the lead files it at `artifacts/gdnc_m0_f3/REPORT.md`.
- **L164:** the MemAvailable floor guards builds and suites (jobs over 1 GB); on a miss, wait in 60-second steps up to
  10 minutes, then STOP.
- **L205:** n/a (every command at nice 19; nothing is timed).
- **L25:** G's bitwise row runs E3 and E4 each in its own child process with the same thread counts
  (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`) at the one call shape the op has (whole row, B = 1).
- **L55 layouts:** cross-layout bar n/a (one layout); within-layout bytes: G's row, E3 against E4, holds by
  construction because D0 shows identical device code and the op's host path is unchanged; forward and loss bytes:
  the row's output and the five gradients; mutant: n/a (D0 is the guard).
- **L74:** n/a (a Claude seat; the stand-in rows are why).
- **L103:** E3 was built from commit `087d9e131` (its `BUILD_E3.json` tree maps); E4 from the tip's git archive with
  its own three tree maps; line G refuses before the lease if either module's sha256 differs from its record.
- **ID reuse:** `gdnc_m0_f3`, `gdnc_m0f3`, `ENG-GDNC-M0-F3` and build E4 are new.
- **All other lessons:** n/a.

## Done

Your final message gives each gate's verdict with its receipt path, the SASS comparison, the staged line with its
dry-run rc, deviations, every file written, a `## Changelog` entry and a `## Prior art` section.
