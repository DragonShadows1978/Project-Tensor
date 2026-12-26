# ENG10-F2 report (implementation seat, Claude `opus56-high`)

K0 to K7 all PASS and all four mutants are killed. The eight F2 GPU lines are staged, and each dry run exits 78 with budget 540. Nothing ran on a GPU. The work took about 40 minutes of the 2 h 30 min.

**Before the GPU block:** at about 06:15 EST, `forge-gpu-run --status` read `state: halted`, window end `2026-12-27T05:00:00+00:00` (`A/L01.json`).

- Receipts are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f2/` (`A/` below).
- Other relative paths are from that worktree.

## Per finding

**G1, stale ticket: PASS** (`A/K1.json`, 14 rows)
- `scripts/eng10_gpu_step.py:68` adds `used()`, which `lead_ticket` (`:74`) calls. It refuses a ticket when its directory holds `launch.json`, `lease_started.json`, `RESULT.json` or a worker's `data_*.json`, or when the line already has a result.
- A failed preflight (`:96`) and a second write of `lease_started.json` (`:103`) now also give the one-line refusal instead of a traceback.
- The rows run the real script as `__main__`: lease check first, then one line, rc 1, directory unchanged, and the poisoned import never ran.
- A fresh ticket is accepted in the CPU row. The F1 launcher-route row passes for all eight F2 lines (`A/VERDICT_FIXTURES.json`).

**G2, dlpack hold message: PASS** (`A/K2.json`)
- `tensor_cuda/tests/test_dlpack.py:586`: `_SUBPROC_TIMEOUT` goes from 60 to 120. The hold limit stays 60 and no assertion changed.
- A scratch copy whose `closed` condition never becomes true fails after 62.6 s with `HOLD LIMIT: closed was not met within 60 s`.
- Static row over the three held scripts:

| Script | Runner line | Margin over the hold limit | Other bounded steps |
|---|---|---|---|
| `_FIX2_N5_SCRIPT` | 1231 | 60 s | 21.5 s |
| `_FIX5_CORE_HOOK_THREAD_SCRIPT` | 2097 | 60 s | 21.5 s |
| `_FIX7_CORE_EXIT_SCRIPT` | 2644 | 60 s | 11.5 s |

**G3, symlinked root: PASS** (`A/K3.json`, 9 rows)
- `tensor_cuda/tests/test_eng1.py:843`: a root that is a symlink gives `{".": ["link", target]}` and is never followed.
- Three new rows (`:924`): an outside directory, the same under `artifacts/eng1/`, and a dangling link.
- Every F1 snapshot row passes. The `.git` equality row passes with 53,743 entries (`A/D_GIT_EQUALITY.json`).

**G4, verdict guard: PASS** (`A/K4.json`, 10 rows)
- `scripts/eng10_gpu_verdict.py:309` `round_main` serves both `f1` and `f2`. A malformed receipt is recorded as INVALID (`:321`) and the check file is written.
- `seal_verdict` (`:293`) is `main()`'s comparison with an existing verdict, now shared by all three verdicts.
- Fixtures: 92 F2 cases and 80 F1 replay cases, all as expected. All 73 recorded F1 cases give the same result under both plans.
- The 12 tampered-summary cases (L44) are refused.

## Suite and audit

- **K5: PASS** (`A/K5.json`, `A/K5_CLEAN_EXPORT.json`)
  - 186 IDs: 96 passed, 90 failed. The 90 fail the same way in F1's receipt.
  - The only differences are the 22 registered additions. Worktree and export agree.
  - `test_dlpack.py` has no F1 H5 receipt, so I ran it on the CPU from both exports. All 257 IDs have the same outcome: 42 passed, 76 failed, 139 skipped.
- **K7: PASS** (`A/K7.json`): nothing outside the writable set, no private paths, receipts 0.35 MB.

## Mutants (`A/MUTANTS.json`, `A/mutants/`)

| Mutant | Result | Killing row | Evidence |
|---|---|---|---|
| mG1 | KILLED | `test_step_refuses_a_used_ticket[launch]` | the stale ticket is accepted, rc 0 |
| mG2 | KILLED | `test_stuck_dlpack_hold_reports_its_limit` | `TimeoutExpired in place of HOLD LIMIT` |
| mG3 | KILLED | `test_e6_snapshot_root_link[outside_dir]` | `E6 followed a root link` |
| mG4 | KILLED | `test_round_verdict_records_a_malformed_receipt[f2-truncated]` | `JSONDecodeError`, no check file |

## K0 censuses (`A/K0.json`, `A/L124_CENSUS.txt`)

- **Cites:** all re-located at `e3fb81066`. The `main()` guard and comparison are at `:330` and `:355`.
- **`lead_ticket`:** 4 hits, as ordered.
- **`f1_main`:** 4 hits, as ordered.
- **Snapshot functions:** 4 files, as ordered.
- **`_SUBPROC_TIMEOUT`:** no reader outside `test_dlpack.py`.
- **`CUDA_VISIBLE_DEVICES`:** 2 lines in `test_dlpack.py`, none in `test_eng1.py`.
- **L124:** 53 lines.

## GPU lines

- **Plan:** `A/GPU_LINES.json`, sha256 `a128ed8aba456f989b2816106aaa54565436aec54b1e9ecae363fedd3fb3640c`.
- **Lines:**
  - `f2_g7_B_terrain_parent`, `f2_g7_E_terrain_parent`
  - `f2_E_signal2_r1`, `f2_E_signal2_r2`
  - `f2_E_signal3_r1`, `f2_E_signal3_r2`
  - `f2_E_dlpack_r1`, `f2_E_dlpack_r2`
- **Run each:** `python3 -B -P scripts/eng10_gpu_line.py run <name>`
- **Verdict:** `python3 -B -P scripts/eng10_gpu_verdict.py f2`
- **Host-side evidence, all PASS:** `K6.json`, `HOST_PROOF.json`, `LEASE_SIDE.json` (8 of 8 rc 3), `NAME_CHECK.txt`, `VERDICT_FIXTURES.json`.
- **Export:** `/mnt/ForgeRealm/tmp/eng10f2/suite_E_f2` (2.1 GB, no tar kept) must stay until the lines have run. Editing any staged script or test makes preflight refuse.
- **F1's plan** now refuses a live preflight, because the shared scripts changed. Its files are untouched.
- **Still first-time on a device:** F1's two host-function rows (`artifacts/eng10_f1/LEAD_RUN_ADDED.json`). This round adds no lead-run case.

## Deviations

1. **Two stagings.** The first host proof failed on my own check, which ignored F1's additions in the expected IDs. I fixed it, re-exported and re-staged. The first attempt is in `A/superseded/attempt_1/`, and its plan `efaf441b…` is void.
2. **Other own-script repairs, one each:** a K2 receipt message cut too short, and a fixture that miscounted check files.
3. One K5 command passed my tool's 10-minute limit and moved to the background. I stopped that process, which I had started, and re-ran K5 in shorter foreground steps.
4. The K2 row preloads a stand-in for three device calls (`cudaGetDevice`, `cudaSetDevice`, `cudaStreamSynchronize`), because the held script cannot start without a device.
5. The F1 replay uses F1's recorded preflights, since a live one now refuses.
6. As in F1, the launcher-route row calls preflight and the step in-process with the suite worker replaced. It does not go through `run` itself.
7. `check_cpu` also accepts `TMPDIR` under `/tmp/eng10f2_tmp`, because the order puts scratch there.
8. The K0 script is scratch: `/tmp/eng10f2_dev/k0.py`.

## Files written

- **Edited:**
  - `scripts/eng10_common.py`, `eng10_gpu_line.py`, `eng10_gpu_step.py`, `eng10_gpu_verdict.py`, `eng10_suite.py`, `eng10f1_stage.py`
  - `tensor_cuda/tests/test_dlpack.py`, `test_eng1.py`, `test_eng10_verdict_import.py`
- **New:**
  - `scripts/eng10f2_mutants.py`, `scripts/eng10f2_stage.py`
  - `tensor_cuda/tests/test_eng10f2_tools.py`
  - `artifacts/eng10_f2/` (its `*.json` files are git-ignored, so add them explicitly)
- **Scratch:**
  - `/tmp/eng10f2_tmp`, `/tmp/eng10f2_dev`, `/tmp/eng10f2_mutants`, `/tmp/eng10f2_mutants_1`
  - 16 `dry_f2_*` folders under `/tmp/eng10_run/`
  - the export

`test_eng10f1_tools.py` needed no change.

## CHANGELOG entry (tooling and tensor_cuda tests)

> 2026-12-26, ENG10-F2. The GPU step refuses, in one line, a ticket from a launch that already reached or passed the lease, and any failed preflight (REV2 F1). `test_dlpack.py` subprocess timeouts go from 60 to 120 s, above the 60 s hold limit (REV2 F2). The E6 snapshot records a symlinked root as a link (REV2 F3). The F1 and F2 verdicts record a malformed receipt as INVALID and compare a re-run with an existing verdict (REV2 F4). F2 suite export on the shared NVMe scratch, eight staged GPU lines and their verdict added; they supersede the F1 plan. No engine source change.

## Prior art

- **Mutation testing:** DeMillo, Lipton and Sayward 1978. Reached-line markers are from ENG9-B.
- **Single-use ticket:** exclusive file creation (`O_EXCL`, POSIX) with marker files, as in ordinary lock files. The marker set is this project's launcher layout.
- **Outer timeout above the inner one:** common practice; no specific citation known to me. Unverified, lead to check: "nested timeouts", "deadline propagation".
- **Symlink records:** `lstat(2)` and `readlink(2)`, 4.2BSD 1983. Git also stores a link as its target text.
- **Stand-in device calls:** `LD_PRELOAD` interposition (`ld.so(8)`), as in the existing `test_dlpack.py` shims.
- **Export, staging, fixtures and lease-side checks:** the ENG9-B, ENG9-M1, ENG10 and F1 patterns, reused.
