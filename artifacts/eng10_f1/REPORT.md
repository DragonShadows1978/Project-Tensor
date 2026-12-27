# ENG10-F1 report (implementation seat, Claude `opus56-high`)

H0 to H7 all PASS and every mutant is killed. The eight GPU lines are staged, and each dry run exits 78. Nothing ran on a GPU. The work used about 4 of the 6 budgeted hours.

- Receipts are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f1/` (`A/` below).
- Other paths are relative to that worktree.

## Per finding

**F2: PASS** (`A/H1.json`, 7 rows)
- `scripts/eng10_gpu_step.py:63-90` adds `refuse` and `lead_ticket`, called first in `main`.
- The lease check is still the first statement.
- A missing, misplaced, unreadable, wrong-line or evidence-mismatched ticket gives one line and rc 1: `eng10_gpu_step: no valid ENG10_PREFLIGHT ticket (<reason>), launch this line with: python3 -B -P scripts/eng10_gpu_line.py run <name>`.
- Launcher route: a real launcher ticket is accepted for all eight lines, with the suite worker replaced (`A/VERDICT_FIXTURES.json`).

**F3: PASS** (`A/H2.json`)
- `tensor_cuda/tests/test_eng1.py:839-860` records each link as `["link", target]` from `lstat` and `readlink` and never follows it. Regular files are unchanged.
- There are 5 new rows.
- The `.git` equality row passes: 53,591 entries, no links in the live tree (`A/D_GIT_EQUALITY.json`).

**F4: PASS** (`A/H3.json`)
- `scripts/eng10_suite.py:188` adds `completed()`.
- An `--only` run of `test_e6_snapshot_same_size` gives `complete True`. A missing ID gives `complete False`, rc 1.
- The full CPU `signal` part (smallest) has the same IDs, outcomes and flag as its ENG10 receipt: 45 passed, 7 skipped.

**FIX7-EXIT-WINDOW: PASS on the CPU part** (`A/H4.json`)
- **R-X1:** the callback now holds until admission is closed and the main thread is seen blocked in the wait. It polls every 5 ms.
  - The safety limit is 60 s. Step 1 took at most 0.094 s in 12 runs at `nice -n 19`, load 22. At the limit the test fails with `HOLD LIMIT: <condition> was not met within 60 s`.
  - Hold sites: `test_fix5:164,508,637`, `test_fix6:216,376`, `test_fix7:193`, `test_dlpack:1194,2060,2571`.
  - The 0.1, 5.5 and 12 s rows count from the close and also wait for their own diagnostic lines.
- **R-X2:** in the `test_fix5` and `test_fix7` exit scripts, the result travels on its own file descriptor as one `os.write`. The worker's `REFUSED` line is also one `os.write`, because a daemon thread stopped inside `print` can hold the stdout lock during finalization.
- **R-X3:** no assertion was removed or weakened. The 0.1 s `test_fix5` rows went from `in (0, 1)` to `== 1`.
- **Same treatment for other windows:**
  - Two device-work windows are now held by a host function: `test_fix7` device wait `[diag]` and `test_fix5` V5-02 `[completed_pending]`.
  - CUDA initialization moved out of three timed sections.
  - `join(2)` became `join()` in three scripts.

**H5: PASS** (`A/H5.json`, `A/H5_CLEAN_EXPORT.json`)
- 164 IDs: 74 passed, 90 failed. The 90 need a device and fail the same way in the ENG10 receipt.
- The only differences are the 16 registered additions. Worktree and export agree.

**R-A2':** the docstring was left as it is.

## H0 censuses (`A/H0.json`, `A/L124_CENSUS.txt`)

- **Readers:**
  - `_e6_files` and `e6_snapshot` have none outside `test_eng1.py`.
  - The `complete` flag is read by `eng10_suite.py`, `eng10_gpu_verdict.py` and the A1 runner.
  - The ticket is used only by the launcher and the step.
- **Windows:** 16 treated, 8 listed as not needing it, each with its reason.
- **`test_fix2` and `test_fix8`:** no in-flight assertion, but both have device-work windows of the same shape (`test_fix2` about 200 ms; `test_fix8` 0.3 to 0.4 s). They are outside the writable set, so I listed them only.
- **`CUDA_VISIBLE_DEVICES` lines:** fix2 3, fix5 1, fix6 1, fix7 5, fix8 3, dlpack 2.
- **L124:** 62 lines over seven files. The sealed count of 7 covers `test_fix7` and `test_eng1` only.
- **`in_flight_at_close`:** grep finds 6 lines in `test_fix7`; the order says 9.

## H4 and mutants

- **H4:** 55 IDs run without a device (`A/H4_IDS.json`), 47 of them held.
  - 20 rounds at `nice -n 19` gave 1,100 runs and 1,100 passes, at 1-minute load 9.5 to 32.2.
  - All 1,040 `RESULT` lines parsed, and no hold limit was reached.
  - The hook saw 1 in flight in 900 held runs. The other 40 are the two IDs where the runner closes instead of the hook.
- **Not covered on the CPU:** the other 65 changed IDs need a device, including every changed `test_dlpack` ID.

Mutant table (`A/MUTANTS.json`, runs under `A/mutants/`):

| Mutant | Result | Killing row or evidence |
|---|---|---|
| mF2 | KILLED | `test_step_without_ticket_refuses` |
| mF3a | KILLED | `test_e6_snapshot_sees_link_change[dangling_link_added]` |
| mF3b | KILLED | `test_e6_snapshot_sees_link_change[dir_link_retarget]` |
| mF4 | KILLED | `test_suite_completeness[missing]` |
| mX1 | KILLED | 47 IDs x 5: 235 of 235 fail (child abort or crash) |
| mX2 | KILLED | 47 IDs x 5: 235 of 235 fail |
| mX3 | KILLED | 7 IDs x 5: 30 of 35 fail with the original `assert (0 == 1)` |

- mX1 and mX2 are one native `_tc_signal` build, because the close and the wait are one native call. In mX2 the hook neither closes nor waits.
- **Controls:**
  - The same build printing only its marker passes 47 of 47.
  - The held tests pass 35 of 35 under the mX3 competitor (one nice-0 loop pinned to the same CPU).
  - A variant that keeps the wait but never closes hits the 60 s limit in 3 of 3 runs.

## GPU lines

- **Plan:** `A/GPU_LINES.json`, sha256 `6d41a11623706b2fb1adb15546d24a4c13fd11cc17549d0319464fea8a4c115f`.
- **Lines:** `f1_g7_B_terrain_parent`, `f1_g7_E_terrain_parent`, and `f1_E_signal2`, `f1_E_signal3`, `f1_E_dlpack` with `_r1` and `_r2` each. Every dry run exits 78 with budget 540.
- **Run each:** `python3 -B -P scripts/eng10_gpu_line.py run <name>`
- **Verdict:** `python3 -B -P scripts/eng10_gpu_verdict.py f1`
- **Host-side evidence, all PASS:** `HOST_PROOF.json`, `LEASE_SIDE.json` (8 of 8 rc 3), `NAME_CHECK.txt`, `VERDICT_FIXTURES.json` (73 cases).
- **Export:** `/tmp/eng10_run/suite_E_f1` must stay until the lines have run. Any later edit to a staged script or test makes preflight refuse.

**Watch first (`A/LEAD_RUN_ADDED.json`):** the two host-function rows use `cuLaunchHostFunc` with the real driver, which I could not run. A problem there would show as a `HOLD LIMIT` failure after 60 s.

**Supporting evidence, not a gate (`A/STANDIN_RUNS.json`):** I ran the four files whole on the CPU against the real E and S modules with a stand-in CUDA runtime.
- Outcomes are the same before and after the edit, and 61 of the 65 device IDs pass.
- The other four preload a shim that bypasses the stand-in. Run directly, their script behaves as expected, except that kernel output is not computed.

## Deviations

1. The first mutant runs left 14 core dumps, about 1.2 GB, in `/var/lib/systemd/coredump`. I cannot remove them. The mutant now disables dumps, and no more were added.
2. One development run outlasted my tool's 120 s default and was moved to the background. I waited for it.
3. **Own-script repairs:** two in `eng10f1_stage.py` (a fixture order error; H7 now sets aside four log files older than H0), one in `eng10f1_exit_rows.py`, one in `eng10f1_mutants.py`.
4. The first full H4 round (1,100 of 1,100) and its mutant runs came before the `REFUSED` change, so I repeated them. Earlier attempts are in `A/superseded/`.
5. ENG10's own plan preflight now refuses, because the shared scripts changed. Its plan and receipts are untouched.

## Files written (`A/H7.json`)

- **Edited:**
  - `scripts/eng10_gpu_step.py`, `eng10_suite.py`, `eng10_gpu_line.py`, `eng10_gpu_verdict.py`
  - `tc_signal/tests/test_fix5_findings.py`, `test_fix6_findings.py`, `test_fix7_findings.py`
  - `tensor_cuda/tests/test_dlpack.py`, `test_eng1.py`, `test_eng10_verdict_import.py`
- **New:**
  - `scripts/eng10f1_exit_rows.py`, `eng10f1_mutants.py`, `eng10f1_stage.py`
  - `tensor_cuda/tests/test_eng10f1_tools.py`
  - `artifacts/eng10_f1/` (2.4 MB; most `*.json` there is git-ignored)
- **Scratch:** `/tmp/eng10f1_*` and new entries under `/tmp/eng10_run/`.

## CHANGELOG entries

**tc_signal**
> 2026-12-26, ENG10-F1. Exit-hook tests (`test_fix5`, `test_fix6`, `test_fix7`) hold the producer callback until the hook has closed admission and waits, in place of fixed sleeps that a loaded machine could outlast (FIX7-EXIT-WINDOW, seen on both arms). A 60 s limit fails the test with its own message. Exit results travel on their own descriptor. Two device-work windows are held by a host function. No assertion weakened; no engine source change.

**Tooling and tensor_cuda tests**
> 2026-12-26, ENG10-F1. The GPU step refuses a missing or invalid launcher ticket in one line, after the lease check and before any engine import (REV1 F2). The E6 snapshot records symlinks as links, dangling ones included (REV1 F3). A single-ID suite run can complete (F4). `test_dlpack.py` exit tests use the held callback. F1 suite export, eight staged GPU lines and their verdict added.

## Prior art

- **Mutation testing:** DeMillo, Lipton and Sayward 1978. Reached-line markers are from ENG9-B.
- **Holding on a condition instead of sleeping:** standard latch and condition-variable practice (Hoare 1974, monitors). Unverified, lead to check: "flaky tests async wait", Luo et al., FSE 2014.
- **Detecting that the main thread is blocked:** reads `State` and `voluntary_ctxt_switches` from Linux `/proc` (`proc_pid_status(5)`). No prior art known to me for pairing two equal samples with the closed flag.
- **Host function holding a stream:** `cuLaunchHostFunc`, NVIDIA CUDA driver API. Its use as a test hold is mine.
- **Symlink records:** `lstat(2)` and `readlink(2)`, 4.2BSD 1983. Git also stores a link as its target text.
- **Result on its own descriptor:** POSIX descriptor inheritance. `test_fix8` already used a single `os.write`.
- **Stand-in CUDA runtime:** `LD_PRELOAD` interposition (glibc `ld.so`), as in the existing shims.
- **Staging, fixtures and lease-side checks:** the ENG9-B, ENG9-M1 and ENG10 patterns, reused.
