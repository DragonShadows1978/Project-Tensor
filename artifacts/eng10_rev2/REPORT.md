# ENG10-REV2: Cross-Model Blind Confirm Review of ENG10-F1 (`de68e1236..745134a55`)

**Verdict: CONFIRM (0 BLOCKING, 0 MAJOR, 3 MINOR, 1 NIT).**

ENG10-F1 (`de68e1236..745134a55` on branch `eng10`) implements rulings R-F2, R-F3, R-F4, and R-X1 through R-X3 without modifying any engine or add-on product source (`tensor_cuda/src`, `tensor_cuda/include`, `tensor_cuda/tensor_cuda`, `tc_signal/src`, `tc_signal/include`, `tc_signal/tc_signal` have zero diff). In particular, every exit-hook hold checks admission closure (`release_admission_closed` or `closing`) before polling `/proc/self/task/<pid>/status` (`State == 'S'` and unchanged `voluntary_ctxt_switches`), cannot release before admission closes or during step 1's `synchronize()`, and deterministically fails 5 of 5 runs on both `mX1` (close without wait) and `mX2` (never close). Three limited-reach edge cases (`F1`, `F2`, `F3`, all `MINOR`) and one verdict-script asymmetry (`F4`, `NIT`) are recorded in `artifacts/eng10_rev2/findings.json`.

**Scope of proof & residuals:**
- **Covered:** full code diff `de68e1236..745134a55` (2,503 lines across 14 code/test files), operand and `CUDA_VISIBLE_DEVICES` censuses, data receipts `artifacts/eng10_f1/H0.json`–`H7.json`, `MUTANTS.json` (plus `mutants/*.json`), `GPU_LINES.json`, `SUITE_EXPORT_E.json`, `EXPECTED_CHANGES.json`, `HOST_PROOF.json`, `LEASE_SIDE.json`, `VERDICT_FIXTURES.json`, `LEAD_RUN_ADDED.json`, `D_GIT_EQUALITY.json`, `STANDIN_RUNS.json`, `NAME_CHECK.txt`, `L124_CENSUS.txt`, single-node-ID CPU tests on zero-`CUDA_VISIBLE_DEVICES`-hit files, and standalone scratch probes reproducing `F1`–`F3`.
- **Not run (by order rule):** GPU lines (`forge-gpu-run` / `compute-sanitizer` / real `CUDA_VISIBLE_DEVICES` forbidden; lead-run separately); `scripts/eng10_gpu_line.py` and `scripts/eng10f1_stage.py` (execution forbidden); single pytest runs on files containing `CUDA_VISIBLE_DEVICES` hits (`test_fix5_findings.py`, `test_fix6_findings.py`, `test_fix7_findings.py`, `test_dlpack.py` — L58 guard) or importing out-of-worktree compiled `.so` binaries at module top level (`test_eng1.py` — L64 worktree-only read guard).
- **Excluded files not read:** `artifacts/eng10_f1/REPORT.md`, `CHANGELOG.md`, `logs/`, and commit messages on `eng10`.
- **Scratch left under `/tmp/eng10rev2_scratch/` (no-deletes policy):** `bt_f2/`, `bt_f4/`, `bt_import/` (cleaned/managed by pytest `--basetemp`), `code.diff`, `cvd_census.txt`, `probe_f2/`, `probe_f3/`.

---

## Findings by Severity

Source of truth: `artifacts/eng10_rev2/findings.json`.

| ID | Severity | File:Line | Summary |
|---|---|---|---|
| — | BLOCKING | — | None (0) |
| — | MAJOR | — | None (0) |
| F1 | MINOR | `scripts/eng10_gpu_step.py:68` | `lead_ticket()` and `main()` do not verify that a ticket directory has no `launch.json` or `lease_started.json`, allowing a stale `preflight.json` from an earlier pre-lease (`rc 75`) launch to pass and causing a stale mid-lease/completed ticket to raise an unhandled traceback (`FileExistsError` at `:89` or `ValueError` at `:85`) instead of R-F2's one-line refusal. |
| F2 | MINOR | `tensor_cuda/tests/test_dlpack.py:596` | `HOLD_LIMIT_S = 60` equals `_SUBPROC_TIMEOUT = 60` (`:585`), so `subprocess.run` kills the child with `subprocess.TimeoutExpired` at 60.0 s before `hold()`'s 60 s safety limit (~61.7 s child wall time) can print its `HOLD LIMIT` message, making `assert "HOLD LIMIT" not in r.stderr` at `:1235`, `:2099`, and `:2648` unreachable on a hold timeout (still fails loudly via `TimeoutExpired`, never a silent pass). |
| F3 | MINOR | `tensor_cuda/tests/test_eng1.py:844` | `_e6_files()` checks `if target.is_dir():` (`stat()`, following symlinks) and calls `os.walk(target)` without checking `os.lstat(target)`, so if a snapshot root `target` itself is a symlink (reachable via `e6_snapshot`'s `outer != target` branch at `:864-866` for `artifacts/eng1/<subpath>`), it walks outside the snapshot root on a non-empty external target directory and returns `{}` (`before == after`) on an empty external target directory or dangling root symlink. |
| F4 | NIT | `scripts/eng10_gpu_verdict.py:300` | `f1_main()` omits `main()`'s `try/except (OSError, ValueError)` around `ec.read(path)` (`:325-329`) and `main()`'s consistency check when `GPU_VERDICT.json` already exists (`:352-354`); both still fail closed (`rc 1`) on invalid/failing receipts. |

---

## Operand & L58 Censuses (this worktree)

1. **Readers of `_e6_files` and `e6_snapshot`:**
   - `tensor_cuda/tests/test_eng1.py:839` (`def _e6_files`), `:863-866` (`def e6_snapshot`, calling `_e6_files(outer, True)` and `_e6_files(target, False)`), `:875,877` (`test_e6_snapshot_same_size`), `:901-902` (`test_e6_snapshot_links_unchanged`), `:913,915` (`test_e6_snapshot_sees_link_change`), `:924,929` (`test_e6_terrain_writes_nothing`).
   - `scripts/eng10_cpu.py:15` (`SIZE_ID = "test_e6_snapshot_same_size"`, test node-ID string only).
   - `scripts/eng10f1_stage.py:29` (`SIZE_ID`), `:151` (filters `"test_e6_snapshot" in k`, test node-ID string only).
   - `scripts/eng10f1_mutants.py:40,49-50,52-53` (mutant replacement anchor and killing-row node-ID strings).

2. **Readers of the ENG10/F1 suite receipt's `complete` flag (and `completed()`):**
   - `scripts/eng10_suite.py:188` (`def completed`), `:234,238,240` (`run_suite` writes `complete=valid`), `:270` (`merged` checks `d["complete"]`), `:319` (`clean_export` checks `work["complete"] and archive["complete"]`).
   - `scripts/eng10_gpu_verdict.py:184` (`suite_check` checks `data["complete"]`), `:233` (`evaluate` checks `result["complete"] is True` on step receipt).
   - `scripts/eng10_gpu_step.py:92,106,114-115` (step receipt's own `result["complete"]`).
   - `scripts/eng10f1_stage.py:103,112,114,132,260,316` (`worker`, `h3`, `h5`, `hand`, `fixtures` checks on `complete`).
   - `tensor_cuda/tests/test_eng10f1_tools.py:77,81,87` (`test_suite_completeness` calls `suite.completed(...)`).
   - (Earlier rounds' standalone scripts `scripts/eng4_*.py`, `eng5s_*.py`, `eng7_suite.py`, `eng8*.py`, `eng9*.py`, `narrowf*.py`, `bwdf3_gpu_lines.py` read their own separate receipt files, never `eng10_suite.py`'s output.)

3. **Writers and readers of the launcher ticket (`ENG10_PREFLIGHT` / `lead_ticket`):**
   - `scripts/eng10_gpu_line.py:220-222` (`run` writes `ticket = home / "preflight.json"` and passes `ENG10_PREFLIGHT=str(ticket)`).
   - `scripts/eng10_gpu_step.py:63-88` (`refuse`, `lead_ticket`, `main` reads and validates `ENG10_PREFLIGHT` against `lines.preflight(name)`).
   - `scripts/eng10f1_stage.py:280-295` (`end_to_end` fixture check sets/pops `ENG10_PREFLIGHT` for valid and mismatched-evidence tickets).
   - `tensor_cuda/tests/test_eng10f1_tools.py:28-40,54-66` (`step` fixture, `refusal`, `test_step_without_ticket_refuses`, `test_step_with_invalid_ticket_refuses`).

4. **L58 `CUDA_VISIBLE_DEVICES` census (`grep -rn "CUDA_VISIBLE_DEVICES" tc_signal/tests tensor_cuda/tests scripts`):**
   - 740 total lines across `tc_signal/tests`, `tensor_cuda/tests`, and `scripts` (`/tmp/eng10rev2_scratch/cvd_census.txt`).
   - Among the changed/new test files: `tc_signal/tests/test_fix5_findings.py` (1 hit: `:316`), `tc_signal/tests/test_fix6_findings.py` (1 hit: `:180`), `tc_signal/tests/test_fix7_findings.py` (5 hits: `:318,:367,:381,:670,:718`), `tensor_cuda/tests/test_dlpack.py` (2 hits: `:1729,:1733`). Zero hits in `tensor_cuda/tests/test_eng1.py`, `tensor_cuda/tests/test_eng10_verdict_import.py`, and `tensor_cuda/tests/test_eng10f1_tools.py`. Only single node IDs from the zero-hit files `test_eng10_verdict_import.py` and `test_eng10f1_tools.py` were executed.

---

## Answers to Questions 1 to 7

### 1. R-F2 (`scripts/eng10_gpu_step.py`)
- **Order of lease check, refusal, and engine import (reasoning + single-ID unit test + F1 receipts):**
  - When invoked as a script (`scripts/eng10_gpu_step.py <name>`), lines `1-3` execute `forge-gpu-lease-check --require-held` and `raise SystemExit(3)` on non-zero return as the very first statement (L125 preserved; confirmed by `artifacts/eng10_f1/LEASE_SIDE.json` across all 8 staged lines and `test_eng10f1_tools.py:49-51` `test_step_checks_the_lease_first`).
  - Top-level imports (`eng10_gpu_step.py:5-15`) load only Python stdlib modules plus `eng10_common`, `eng10_gpu_line`, and `eng10_gpu_rows` (which transitively import `eng10_build`, `eng10_suite`, `eng10_cpu`, `eng10_mutants` — all stdlib-only at module top level; `import tensor_cuda`, `import tc_signal`, and `import numpy` appear only inside worker functions `eng10_gpu_rows.py:34`, `eng10_suite.py:213,220`).
  - On every path through `main(name)` (`eng10_gpu_step.py:83-88`), `lead_ticket(name)` and the `pre` comparison execute before `worker()` (`:103`) ever spawns a child that imports `tensor_cuda`, `tc_signal`, or any CUDA library (confirmed by `test_eng10f1_tools.py:18-46`, which places a poisoned `tensor_cuda` raising on import first on `PYTHONPATH`, verified locally in Command 7, and by mutant `mF2` in `artifacts/eng10_f1/mutants/mF2.json`).
- **Invalid tickets and valid launcher ticket:**
  - `refuse(name, reason)` (`eng10_gpu_step.py:63-65`) raises `SystemExit("eng10_gpu_step: no valid ENG10_PREFLIGHT ticket (<reason>), launch this line with: python3 -B -P scripts/eng10_gpu_line.py run <name>")`, which CPython prints as a single line to `stderr` and exits with `rc 1`.
  - Missing env var or empty string (`:69-70` -> `"not set"`), misplaced path outside `ec.TMP` or not named `preflight.json` after `.resolve()` (`:71-73` -> `"not a lead preflight path"`), unreadable/missing/corrupt JSON or invalid UTF-8 (`:74-77`, catching `(OSError, ValueError)` which includes `FileNotFoundError`, `PermissionError`, `JSONDecodeError`, and `UnicodeDecodeError` -> `type(exc).__name__`), non-dict or another line (`:78-79` -> `"not for this line"`), and mismatched pre-lease evidence when `lines.preflight(name)` succeeds (`:87-88` -> `"pre-lease evidence mismatch"`) all refuse with that single line and `rc 1` (`test_eng10f1_tools.py:55-66`, `eng10f1_stage.py:276-288`, `VERDICT_FIXTURES.json`).
  - A valid launcher ticket created by `eng10_gpu_line.py:run` (`:220-223`) matches `is_relative_to(ec.TMP)`, `path.name == "preflight.json"`, `ticket["line"] == name`, and all non-`utc` keys of `lines.preflight(name)`, and is accepted (`VERDICT_FIXTURES.json`, `end_to_end` on all 8 lines).
- **Can a stale ticket from an earlier launch pass? Yes — Finding F1 (MINOR, `scripts/eng10_gpu_step.py:68`):**
  - When an earlier `eng10_gpu_line.py run <name>` exits `75` before acquiring a GPU lease (`eng10_gpu_line.py:224-227`), `home / "preflight.json"` and `home / "launch.json"` remain in `/tmp/eng10_run/lead_<name>_*/` permanently (no-deletes policy), while neither `lease_started.json` nor `RESULT.json` exists. Because `lead_ticket(name)` and `main(name)` neither check `not (home / "launch.json").exists()` nor check `utc` freshness/nonce, passing `ENG10_PREFLIGHT` pointing to that stale `preflight.json` passes `lead_ticket` and `main` (confirmed empirically by scratch Probe 2a in Command 9: `rc = 0`, `RESULT.json` written), bypassing `run()`'s live `ec.floor()` / `quiet_gate()` checks.
  - Conversely, if `ENG10_PREFLIGHT` points to a stale ticket from an earlier launch that already wrote `lease_started.json` (e.g., killed mid-lease by `timeout 460s`) or `RESULT.json`, `lead_ticket` passes and `main` fails with an unhandled traceback (`FileExistsError` at `eng10_gpu_step.py:89`, confirmed by Probe 2b, or `ValueError` at `:85`) instead of `refuse()`'s one-line message.

### 2. R-F3 (`tensor_cuda/tests/test_eng1.py:839-920`)
- **Interior symlinks, regular files, and link mutations (reasoning + F1 receipts + scratch probe):**
  - Inside `_e6_files(target, exclude_eng1)` (`tensor_cuda/tests/test_eng1.py:845-859`), `os.walk(target, onerror=raise_error)` runs with default `followlinks=False`:
    - Symlinks to regular files and dangling symlinks (as well as symlink loops, where `DirEntry.is_dir()` catches `OSError` and returns `False`) appear in `names`.
    - Symlinks to existing directories appear in `dirs` (not descended into by `os.walk` because `followlinks=False`) and are collected by `links = [d for d in dirs if os.path.islink(os.path.join(folder, d))]` (`:848`).
    - Every entry in `names + links` (`:849-854`) is inspected with `stat = os.lstat(path)`; when `S_ISLNK(stat.st_mode)` holds, `files[relpath] = ["link", os.readlink(path)]` is recorded and `continue` skips `path.open("rb")`.
    - Regular files (`:855-859`) still record `[stat.st_size, digest.hexdigest()]` (for non-symlinks, `os.lstat(path).st_size == path.stat().st_size`, leaving regular-file records unchanged and keeping `.git` verdict equality in `artifacts/eng10_f1/D_GIT_EQUALITY.json`).
    - Adding, removing, or retargeting any interior symlink adds, removes, or changes its `["link", target_text]` entry in `files` (`test_eng1.py:900-918`, `artifacts/eng10_f1/H2.json`).
- **Does any code path still follow a link out of the snapshot roots? Yes, when a snapshot root itself is a symlink — Finding F3 (MINOR, `tensor_cuda/tests/test_eng1.py:844`):**
  - For symlinks *inside* `target`, `os.walk`'s `DirEntry.is_dir()` performs a single `stat()` lookup on the link target to classify `dirs` vs `names`, and neither `os.walk` (`followlinks=False`) nor `_e6_files` (`S_ISLNK` -> `continue`) ever descends into or opens the target.
  - However, at `tensor_cuda/tests/test_eng1.py:844-845`, `if target.is_dir():` uses `stat()` (following symlinks) without checking `os.lstat(target)`, and `os.walk(target)` calls `os.scandir(target)`, which dereferences a top-level symlink. If `e6_snapshot(target)` is called on a `target` that is itself a symlink (e.g., `target = <repo>/artifacts/eng1/<subpath>` via the `outer != target` branch at `:864-866`), `_e6_files(target, False)` follows `target` out of the snapshot root and hashes external files if the external directory is non-empty, or returns `{}` (`before == after`) if the external directory is empty or the root link is dangling (confirmed empirically by Probes 3a/3b/3c in Command 9). In the suite's active caller `test_e6_terrain_writes_nothing` (`:923`), `target` is `<repo>/artifacts`, a tracked real directory.

### 3. R-F4 (`scripts/eng10_suite.py:188-192, 234-240`)
- **Single-ID `--only` runs (reasoning + single-ID unit test + F1 receipts):**
  - `completed(rc, log, targets, only=None)` (`scripts/eng10_suite.py:188-192`) sets `ran = {only} <= log.ids.keys() if only else {t.split("::")[0] for t in targets} <= log.collected`.
  - When `only` names a single valid test ID and it runs, `rc in (0, 1)`, `log.selected == [only]`, `missing == set()`, `len(log.selected) == 1`, `set(log.errors) <= {SELECTOR}`, `set(log.ids.values()) <= ALLOWED`, and `{only} <= log.ids.keys()` all hold, returning `True` (confirmed in `artifacts/eng10_f1/H3.json` `suite/E_only_one.json` and locally in Command 8 on `test_eng10f1_tools.py::test_suite_completeness[one]`).
  - When `only` is missing (`test_absent`), pytest exits with `rc = 4` (`ExitCode.USAGE_ERROR`), `log.selected == []`, and `log.ids == {}`, so `rc in (0, 1)`, `bool(log.selected)`, and `{only} <= log.ids.keys()` are all `False` (`H3.json` `suite/E_only_missing.json`, `test_suite_completeness[missing]`).
  - When `only` is not a leaf test ID (e.g., parametrized function prefix `test_toy.py::test_one` expanding to `test_one[1]` and `test_one[2]`, or a class/file prefix), `only` itself is absent from `log.ids.keys()`, so `{only} <= log.ids.keys()` is `False` (`test_suite_completeness[not_an_id]`).
- **Can the new completeness rule mark a group run complete when a module failed to collect or a test never ran? No:**
  - When `only` is `None` (or empty), `completed(rc, log, targets, None)` evaluates the exact same boolean conjunction as `de68e1236`'s `valid` (`eng10_suite.py:173-178` at `de68e1236`).
  - If any module fails to collect: `PerID.pytest_collectreport` (`:165-170`) records `self.errors[report.nodeid]`, making `set(log.errors) <= {SELECTOR}` `False` for every module except `SELECTOR`, AND pytest with `--continue-on-collection-errors` exits with `rc = 2` (`ExitCode.INTERRUPTED`) on any collection error (`SELECTOR` included), making `rc in (0, 1)` `False`. If a target `.py` file never emits a module collect report at all, `{t.split("::")[0] for t in targets} <= log.collected` is `False`.
  - If any selected test never runs (no setup/call/teardown logreport recorded in `log.ids`), `missing = set(log.selected) - log.ids.keys()` is non-empty (`not missing` is `False`); if zero tests are selected across the group, `bool(log.selected)` is `False`.

### 4. FIX7-EXIT-WINDOW, R-X1 to R-X3 (`test_fix5_findings.py`, `test_fix6_findings.py`, `test_fix7_findings.py`, `test_dlpack.py`)
- **Hold release conditions and `/proc` `main_waits` analysis (R-X1):**
  - `hold(*conditions)` (`test_fix5_findings.py:80-87`, `test_fix6_findings.py:66-73`, `test_fix7_findings.py:74-81`, `test_dlpack.py:606-613`) evaluates `conditions` **sequentially** (`for met in conditions: while not met(): ...`).
  - Across all seven exit-hook hold sites, `conditions[0]` is strictly true only **after** admission has closed:
    1. `tc_signal/tests/test_fix5_findings.py:164` (`_EXIT_SCRIPT`): `hold(closed, main_waits, diagnosed, outlasted)`, where `closed()` (`:151-154`) checks `_C.pending_stats()['release_admission_closed']` (`lc.closing` in `tc_signal/src/dlpack_operand.cpp:1688`).
    2. `tc_signal/tests/test_fix5_findings.py:508` (`_THROWER_SRC` / `_THROW_SCRIPT`): `PyRun_SimpleString("hold(closed, main_waits)")`, same `closed()` (`:542-543`).
    3. `tc_signal/tests/test_fix6_findings.py:216` (`_EXIT_SCRIPT`): `hold(closed, main_waits)`, same `closed()` (`:211-212`).
    4. `tc_signal/tests/test_fix7_findings.py:193` (`_EXIT_SCRIPT`): `hold(closed, polled if MODE == 'lock_fail' else main_waits)`, same `closed()` (`:185-186`; `polled()` checks `exit_wait_poll_diagnostics >= 1` at `:187-188`). Covers both hook closes and native-runner closes (`interrupt_first_bytecode`, `c_deleted`), since both call `exit_close_and_wait` (`dlpack_operand.cpp:1686,1729`) after step 1's `synchronize()`.
    5. `tensor_cuda/tests/test_dlpack.py:1194` (`_FIX2_N5_SCRIPT`): `hold(closed, main_waits, diagnosed, outlasted)`, where `closed()` (`:1182-1185`) checks `tc._C._dlpack_release_stats()["closing"]` (`lc.closing` in `tensor_cuda/src/bindings.cpp:1087`).
    6. `tensor_cuda/tests/test_dlpack.py:2060` (`_FIX5_CORE_HOOK_THREAD_SCRIPT`): `hold(before_read.is_set, main_waits)`, where `before_read.set()` (`:2078`) runs only after `_wait_for(lambda: tc._C._dlpack_release_stats()["closing"], ...)` (`:2076`).
    7. `tensor_cuda/tests/test_dlpack.py:2571` (`_FIX7_CORE_EXIT_SCRIPT`): `hold(closed, lock_failures_spent, main_waits)`, where `closed()` (`:2564-2565`) checks `C_._dlpack_release_stats()["closing"]` and `lock_failures_spent()` (`:2566-2567`) waits until all injected mutex failures are consumed (`LOCK.shim_lock_left() == 0`).
    *(The remaining two Python `hold` sites are non-exit `synchronize()` non-waiting tests: `test_fix5_findings.py:637` `hold(sync_returned)` and `test_fix6_findings.py:376` `hold(flag_read.is_set)`, each gated on an explicit flag set after `synchronize()` returns.)*
  - **Can `main_waits` be true during step 1's `synchronize()`, on the GIL, or on a lock before the close?**
    - **Before the close / during step 1's `synchronize()`:** **No.** Step 1 (`_exit_release(C)` in `tc_signal/tc_signal/__init__.py:324`, or the runner's `synchronize()`) finishes *before* `lc.closing` is set to `true` (`dlpack_operand.cpp:1688`; core's `_dlpack_shutdown_hook` in `tensor_cuda/tensor_cuda/__init__.py:282-292` has no step-1 `synchronize()`, and `bindings.cpp:1086-1087` sets `lc.closing = true` *after* `lock_retrying` acquires `lc.mu`). Because `closed` is `conditions[0]`, `main_waits` is never called until after step 1 is finished and `lc.closing` is `true`, so **no callback can ever be released before the close**.
    - **On the GIL after `closed()` is true:** **No.** In `tc_signal` (`dlpack_operand.cpp:1688,337-344`), the main thread holds the GIL continuously from `lc.closing.store(true)` until `PyEval_SaveThread()` inside `wait_for_other_threads`, so the Python callback thread cannot even run `closed()` until the main thread has entered `wait_for_other_threads` and dropped the GIL. In `_FIX5_CORE_HOOK_THREAD_SCRIPT` (`test_dlpack.py:2060`), where a daemon thread set `closing = true` and the main thread is transitioning from `start()` into `_dlpack_shutdown_hook`: if at `main_waits` poll 1 the main thread were sleeping (`State: S`) on `take_gil`, `hold()`'s subsequent `time.sleep(0.005)` drops the GIL and signals `gil->cond`, which in the Linux kernel wakes the main thread (`S -> R`). Under Linux's `task_struct->nvcsw` (`voluntary_ctxt_switches`) invariant, the main thread cannot re-enter `State: S` without running and performing a new voluntary schedule that strictly increments `voluntary_ctxt_switches` (while if preempted on the CPU runqueue its state is `R`, resetting `last[0] = None`). Thus two consecutive `State == 'S'` reads with identical `voluntary_ctxt_switches` across `time.sleep(0.005)` cannot occur on a GIL wait.
    - **If a broken hook closes admission and never waits (`mX1`):** The main thread never blocks in `wait_for_other_threads`; it runs `_report` (recording `releases_in_flight == 1` and `done == 0`), enters `Py_FinalizeEx` (`sys.is_finalizing() == True`), and sleeps 1.5 s in `Finalizer.__del__`. When the callback thread's `time.sleep(0.005)` wakes and attempts `take_gil` during finalization, CPython 3.12 calls `PyThread_exit_thread()` (`pthread_exit`), causing a forced unwind through the noexcept deleter frame and aborting the child (`rc = -6` / `-11`), and even without an abort `_report` already captured `done == 0`, `in_flight == 1`, and missing `DELETER finished` before `FINALIZING True`. Confirmed 235/235 failures on `mX1` (`artifacts/eng10_f1/MUTANTS.json`).
- **Safety limit behavior:**
  - Every `hold()` timeout prints `HOLD LIMIT: <name> was not met within 60 s` to `sys.__stderr__` (unaffected by `MODE == 'stderr'`, which mutates only `sys.stderr`) and raises `RuntimeError('hold limit')`; both C `device_hold` functions print `HOLD LIMIT: ...` to `stderr`; and every runner asserts `'HOLD LIMIT' not in r.stderr` (`test_fix5_findings.py:104`, `test_fix6_findings.py:87`, `test_fix7_findings.py:99`, `test_dlpack.py:1235,2099,2648`).
  - It is **never a silent pass**. In `test_fix5`, `test_fix6`, and `test_fix7` (`HOLD_LIMIT_S = 60 < SUBPROC_TIMEOUT = 120`), it fails with its own `HOLD LIMIT` assertion message (confirmed 3/3 in `artifacts/eng10_f1/mutants/RUNS_mX2_wait_kept.json`). In `tensor_cuda/tests/test_dlpack.py`, `_SUBPROC_TIMEOUT = 60` equals `HOLD_LIMIT_S = 60`, so `subprocess.TimeoutExpired` kills the child at 60.0 s right before `hold()` reaches 60 s — still failing loudly, though with `TimeoutExpired` rather than the `HOLD LIMIT` message (**Finding F2, MINOR**).
- **`cuLaunchHostFunc` device-work holds (`test_fix5_findings.py:691-705,772-780` and `test_fix7_findings.py:469-489,526-535`):**
  - **Callback & userdata lifetime:** Both callbacks are compiled C functions (`void device_hold(void*)`) in shared libraries loaded via `ctypes.CDLL` (which `dlopen`s and never `dlclose`s, keeping code and static buffers mapped for the lifetime of the process). In `test_fix5`, `userData` is `None` (`NULL`, unused) and `tc.synchronize()` drains the callback at `:781` inside the script body. In `test_fix7`, `userData` is `ctypes.addressof(LINE)` where `LINE` is a `__main__` global `create_string_buffer` (`:526`), and `_release_pending_at_exit` step 1's `cudaStreamSynchronize(cudaStreamLegacy)` drains `device_hold` during `atexit`, before `Py_FinalizeEx` clears module globals.
  - **No GIL deadlock:** Neither C `device_hold` touches Python, acquires the GIL, makes any CUDA call, or locks `FILE* stderr` inside its polling loop (`test_fix5` uses `__atomic_load_n` + `usleep(1000)`; `test_fix7` uses POSIX `open("/proc/self/fd/2", O_RDONLY)` / `read` / `close` on the `TemporaryFile` backing `stderr` + `usleep(1000)`). Even while the main thread holds the GIL inside `_exit_synchronize()`, the CUDA driver callback thread executes pure C and returns as soon as `device_wait_line` flushes the diagnostic to `stderr`.
  - **Stream identity:** Both pass `CU_STREAM_LEGACY` (`1`, `<cuda.h>` `((CUstream)0x1)`) on device 0's active primary context — the exact legacy default stream on which `tc_signal` launches ops, records `cudaEventRecord(..., cudaStreamLegacy)` (`dlpack_operand.cpp:1197`), and calls `cudaStreamSynchronize(cudaStreamLegacy)` (`dlpack_operand.cpp:1345,1543`, including when `st.q` is empty).
- **R-X2 (`RESULT` line channel and worker interleaving):**
  - `RESULT` is **not** written on a separate descriptor in *every* exit script that reports one; rather, R-X2 (`orders/ENG10_F1_FIX_ROUND.md:42-43`) allowed *either* a dedicated channel *or* no other thread writing to `stdout` while `_report` writes `RESULT`.
  - Dedicated descriptor (`os.write(int(os.environ['RESULT_FD']), ...)` to a `TemporaryFile` passed via `pass_fds`): used in the two scripts whose daemon worker prints `REFUSED` *after* leaving the admitted callback (`tc_signal/tests/test_fix5_findings.py:99-103,134` `_EXIT_SCRIPT` and `tc_signal/tests/test_fix7_findings.py:93-97,143` `_EXIT_SCRIPT`, where worker `REFUSED` writes were also changed to `os.write(1, ...)` at `test_fix5:191,226,245` and `test_fix7:218`). Nothing else writes to `RESULT_FD`, so worker output cannot interleave.
  - Shared `stdout` (`print('RESULT ' + json.dumps(...), flush=True)`): kept in `test_fix5_findings.py:532` (`_THROW_SCRIPT`), `test_fix6_findings.py:198` (`_EXIT_SCRIPT`), `test_fix7_findings.py:508,565` (`_DEVICE_WAIT_SCRIPT`, `_INTERRUPTED_RECORD_SCRIPT`), and `test_dlpack.py:1148,2052,2531` (`_FIX2_N5_SCRIPT`, `_FIX5_CORE_HOOK_THREAD_SCRIPT`, `_FIX7_CORE_EXIT_SCRIPT`). On any waiting hook, worker output **cannot** interleave with `RESULT`: `_DEVICE_WAIT_SCRIPT` and `_INTERRUPTED_RECORD_SCRIPT` have no Python worker thread; `_FIX2_N5_SCRIPT` and `_FIX5_CORE_HOOK_THREAD_SCRIPT` workers never write to `stdout`; and `_THROW_SCRIPT`, `test_fix6` `_EXIT_SCRIPT`, and `_FIX7_CORE_EXIT_SCRIPT` flush all `DELETER`/`CALLBACK` prints *inside* the admitted callback before `leave(kRelease)` / `in_flight` decrement and write nothing after (`except ValueError: pass` or `del box[0]`), while `_report` runs only after the exit hook's wait returns (`H4.json`: 1,040/1,040 reporting runs parsed).
- **R-X3 (`de68e1236` vs `745134a55` assertion audit):**
  - Every pre-existing assertion at `de68e1236` across `test_fix5_findings.py`, `test_fix6_findings.py`, `test_fix7_findings.py`, and `test_dlpack.py` is **kept or tightened**:
    - **Tightened:** `tc_signal/tests/test_fix5_findings.py:301` (`test_fix5_v501_immediate_refusal_deleter_in_flight_at_exit`) and `:312` (`test_fix5_v501_deferred_release_in_flight_at_exit`) tightened `st['exit_in_flight_at_close'] in (0, 1)` for `sleep_s == 0.1` to `st['exit_in_flight_at_close'] == 1` for all `sleep_s`; added `assert 'HOLD LIMIT' not in r.stderr` in `test_fix5:104`, `test_fix6:87`, `test_fix7:99`, `test_dlpack:1235,2099,2648`; added `assert launch(...) == 0` in `test_fix5:776` and `test_fix7:535`.
    - **Removed or loosened:** None. (Replacing `th.join(2)` with `th.join()` in `test_fix6:724` and `test_dlpack:2323,2437` removes a 2 s join race on correct code while keeping `assert 'INDEX started' not in r.stdout` / `assert "CAST started" not in r.stdout` and `REFUSED`/`CLOSED` assertions intact; pre-warming `ts.synchronize()` before starting `t0` in `test_fix5:413-416` and `test_fix6:144-147` removes one-time CUDA context init from self-wait/non-wait elapsed bounds without altering any counter or error assertion.)
    - **Unreachable:** None of the pre-existing `de68e1236` assertions was made unreachable; only the *newly added* `assert "HOLD LIMIT" not in r.stderr` lines in `tensor_cuda/tests/test_dlpack.py:1235,2099,2648` are preempted on a hold timeout by `subprocess.TimeoutExpired` due to `_SUBPROC_TIMEOUT == HOLD_LIMIT_S == 60` (**Finding F2, MINOR**).

### 5. Mutants (`scripts/eng10f1_mutants.py`, `artifacts/eng10_f1/MUTANTS.json`, `artifacts/eng10_f1/mutants/*.json`)
- **`mX1` (close without wait):**
  - Models the exact defect in `tc_signal/src/dlpack_operand.cpp:344` (`BUILD_native.json`): `exit_close_and_wait` still sets `lc.closing.store(true)` and `wait_for_other_threads` still records `w.running_at_start = others_running(lc, w.own)`, then emits `ENG10F1_MUTANT_LINE mX1` and returns `w` immediately without waiting.
  - Killed across 47 held CPU IDs x 5 rounds = **235 runs, 0 passes** (`RUNS_mX1.json`), marker observed in 235/235 children. Not a build/setup artifact: running the **same** compiled `_tc_signal` binary (`74e3fa4d…`) with `ENG10F1_MUTANT=control` (`RUNS_control.json`) emitted `ENG10F1_MUTANT_LINE control` in 47/47 runs and **passed 47 of 47 (`rc 0`)**; furthermore, in `RUNS_mX1.json` `_report` parsed cleanly before finalization with `exit_in_flight_at_close: 1` and `releases_in_flight: 1`, and the child then died in `Py_FinalizeEx` (`rc -6` in 230 runs, `rc -11` in 5 runs) when the un-waited callback re-entered finalizing CPython.
- **`mX2` (never close, plus `mX2_wait_kept`):**
  - `mX2` returns `ExitClose{}` at the entry of `exit_close_and_wait` (`dlpack_operand.cpp:1688`), skipping both `lc.closing = true` and the wait: **235 runs (47 IDs x 5 rounds), 0 passes**, marker in 235/235 children, `exit_in_flight_at_close: 0` and `releases_in_flight: 1` at `_report`, followed by finalization abort (`rc -6` in 230, `rc -11` in 5).
  - Companion `mX2_wait_kept` skips only `lc.closing.store(true)` while keeping `wait_for_other_threads`: **3 runs, 0 passes, 3 `HOLD LIMIT` failures** (`HOLD LIMIT: closed was not met within 60 s` at ~61.7 s, `RUNS_mX2_wait_kept.json`), confirming that `hold(closed, ...)` and the 60 s safety limit fail with their own message when admission is never closed even if the hook waits.
- **`mX3` (fixed 0.6 s delay restored under nice-0 CPU competitor):**
  - Replaces `hold(*conditions)` in `tree_window` copies of `test_fix5_findings.py`, `test_fix6_findings.py`, and `test_fix7_findings.py` (`EDITS_mX3.json`) with `print('ENG10F1_MUTANT_LINE mX3', ...); time.sleep(0.6); return`, and pins the child (`taskset -c 5`) at `nice -n 19` against busy nice-0 Python loops (`eng10f1_mutants.py:155-167`).
  - Killed for the exact window-outlasted reason: across 7 `nogpu`/CPU IDs x 5 rounds = 35 runs (`RUNS_mX3.json`), all 35 children exited `rc 0` with marker present, and **30 of 35 failed** on `assert (0 == 1)` (`exit_in_flight_at_close == 0`, because step 1 outlasted 0.6 s). (The 5 passing runs were the 5 rounds of `test_fix5_v501_immediate_refusal_with_no_visible_gpu`, which also had `exit_in_flight_at_close == 0` because that test checks `_census` + `'cudaErrorNoDevice' in r.stderr` without asserting `exit_in_flight_at_close == 1`.) Under the identical competitor setup without `mX3` (`held_competed`), **35 of 35 runs passed**.
- **`mF2`, `mF3a`, `mF3b`, `mF4` (`eng10f1_mutants.py:30-54`, `mutants/mF*.json`):**
  - `mF2` inserts `import tensor_cuda` before `lead_ticket(name)` in `eng10_gpu_step.py:84`; killed by `test_step_without_ticket_refuses` on `"the step imported the engine"` (`POISONED IMPORT` on stderr) with marker `mF2`.
  - `mF3a` removes `files[...] = ["link", os.readlink(path)]` in `test_eng1.py:853` (skipping symlinks); killed by `test_e6_snapshot_sees_link_change[dangling_link_added]` (and all 4 other link rows) on `"E6 missed a link change"` with marker `mF3a`.
  - `mF3b` dereferences directory symlinks via `_e6_files(path.resolve(), False)`, skips dangling links, and hashes file-symlink targets in `test_eng1.py:853-854`; because `linked_tree` (`test_eng1.py:884-892`) populates `one/same.bin` and `two/same.bin` with identical `b"same"` content, retargeting `dir_link` from `one` to `two` produces identical target snapshots and is killed by `test_e6_snapshot_sees_link_change[dir_link_retarget]` on `"E6 missed a link change"` with marker `mF3b`.
  - `mF4` forces `if only: return True` at `eng10_suite.py:188`; killed by `test_suite_completeness[missing]` (and `[not_an_id]`) on `[true, {}] != [False, {}]` with marker `mF4`.

### 6. Staged F1 GPU Lines (`eng10_gpu_line.py`, `eng10_gpu_step.py`, `eng10_suite.py`, `eng10_gpu_verdict.py`, `GPU_LINES.json`)
- **Coverage of changed device IDs, terrain-parent pair, and builds (reasoning + Command 5 hash check + F1 receipts):**
  - `artifacts/eng10_f1/GPU_LINES.json` (`sha256` `6d41a11623706b2fb1adb15546d24a4c13fd11cc17549d0319464fea8a4c115f`, verified in Command 5; all 26 tracked file hashes in `plan["files"]` match the worktree at `745134a55`, and dry-runs all exited `78` with budget `540.0` in `H6.json`) stages the exact 8 lines ordered in `orders/ENG10_F1_FIX_ROUND.md:107-114`:
    - `f1_g7_B_terrain_parent` (arm `B`, builds `["B", "S"]`, tree `/tmp/eng10_run/suite_B` from unchanged `artifacts/eng10/SUITE_EXPORT_B.json`, target `tensor_cuda/tests/test_eng1.py`, 146 IDs) and `f1_g7_E_terrain_parent` (arm `E`, builds `["E", "S"]`, tree `/tmp/eng10_run/suite_E_f1` from `artifacts/eng10_f1/SUITE_EXPORT_E.json`, target `tensor_cuda/tests/test_eng1.py`, 152 IDs).
    - `f1_E_signal2_r1`, `f1_E_signal2_r2` (arm `E`, builds `["E", "S"]`, targets `tc_signal/tests/test_fix5_findings.py` and `test_fix6_findings.py`, 90 IDs each).
    - `f1_E_signal3_r1`, `f1_E_signal3_r2` (arm `E`, builds `["E", "S"]`, target `tc_signal/tests/test_fix7_findings.py`, 75 IDs each).
    - `f1_E_dlpack_r1`, `f1_E_dlpack_r2` (arm `E`, builds `["E", "S"]`, target `tensor_cuda/tests/test_dlpack.py`, 257 IDs each).
  - All 65 changed device-requiring IDs listed in `LEAD_RUN_ADDED.json` / `H4_IDS.json["needs_a_device"]` reside in `test_fix5_findings.py`, `test_fix6_findings.py`, `test_fix7_findings.py`, and `test_dlpack.py`, and therefore run twice on `E` (`faafc5fc…`) + `S` (`b86f2807…`), while `terrain_parent` compares `B` (`b6785332…`) against `E` (`faafc5fc…`). Each line uses `--min 480 --max 540 --margin 60` and inner `timeout 460s nice -n 19`.
- **Can the `f1` verdict pass on a missing or partial receipt? No:**
  - In `scripts/eng10_gpu_verdict.py:292-312` (`f1_main`), every line in `lines.f1_specs()` is checked by `evaluate()` (`:228-265`) and `suite_check()` (`:175-193`), which require `result is not None`, `plan_sha256 == seal`, `lease_checked is True`, `complete is True`, `not first_unmet`, exact module sha256s (`[arm, "S"]` for `signal*`, `[arm]` otherwise), `targets == suite.files(tree, group, True)`, `set(targets) <= set(data["collected"])`, `data["complete"]`, `not data["missing"]`, `not data["duplicate"]`, `pytest_rc in (0, 1)`, and `selected == sum("::<" not in k for k in ids)`.
  - Only lines returning `"COMPLETE"` enter `payloads` (`:301-302`). `f1_verdict()` (`:269-284`) first checks `invalid = sorted(set(lines.f1_specs()) - payloads.keys())` and returns `verdict="INVALID"` (`f1_main` returns `1`) if any of the 8 lines is missing or not `"COMPLETE"`.
  - For every repeat line, `f1_verdict()` builds `want` over all IDs in ENG10's G7 `RESULT.json` reference (`f1_reference()`, `:287-289`, 90 / 75 / 257 IDs) with `changed_files` IDs required to be `"passed"`, and checks `want.keys() | ids.keys()` for any difference (`want.get(k) != ids.get(k)`), while `suite_pair()` checks `f1_g7_B_terrain_parent` vs `f1_g7_E_terrain_parent` against `expected["terrain_parent"]`. Any missing receipt, incomplete suite run, or dropped/failed test ID yields `INVALID` or `FAIL` and `rc 1` (verified across 61 fixture cases in `artifacts/eng10_f1/VERDICT_FIXTURES.json`). See **Finding F4 (NIT)** regarding unguarded `ec.read(path)` on malformed JSON (`rc 1` via uncaught exception).

### 7. New Defects Anywhere in the Diff
- No BLOCKING or MAJOR defects were found: no test can silently pass while its named property is broken, no unbounded hang or race was introduced (every Python `hold` is bounded at 60 s under a 60–120 s `subprocess.run` timeout, every C `device_hold` is bounded at 60 s, and `th.join()` in `_DISPATCH_EXIT_SCRIPT` / `_FIX6_CAST_EXIT_SCRIPT` / `_FIX6_KW_EXIT_SCRIPT` is bounded by `SUBPROC_TIMEOUT` = 120 s / 60 s), and no product or existing suite behavior outside R-F2, R-F3, R-F4, and R-X1..R-X3 changed.
- All findings across the diff are the three limited-reach **MINOR** defects (`F1` stale launcher ticket handling in `scripts/eng10_gpu_step.py:68`; `F2` `_SUBPROC_TIMEOUT == HOLD_LIMIT_S == 60` preempting `HOLD LIMIT` with `TimeoutExpired` in `tensor_cuda/tests/test_dlpack.py:596`; `F3` symlinked snapshot root dereferencing in `tensor_cuda/tests/test_eng1.py:844`) and one **NIT** (`F4` unguarded `ec.read(path)` and skipped existing-verdict comparison in `scripts/eng10_gpu_verdict.py:300`).

---

## Commands Run and Outputs

Every command ran with `TMPDIR=/tmp/eng10rev2_scratch`, `CUDA_VISIBLE_DEVICES=99`, `nice -n 19`, and `timeout`.

### Command 1 (exit code `0`)
```sh
mkdir -p /tmp/eng10rev2_scratch && TMPDIR=/tmp/eng10rev2_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 60s git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10 diff --name-status de68e1236 745134a55
```
Output (14 code/test files + `artifacts/eng10_f1/*` added):
```text
A	artifacts/eng10_f1/D_GIT_EQUALITY.json
A	artifacts/eng10_f1/EXPECTED_CHANGES.json
A	artifacts/eng10_f1/GPU_LINES.json
A	artifacts/eng10_f1/H0.json
... [115 added files under artifacts/eng10_f1/ total] ...
M	scripts/eng10_gpu_line.py
M	scripts/eng10_gpu_step.py
M	scripts/eng10_gpu_verdict.py
M	scripts/eng10_suite.py
A	scripts/eng10f1_exit_rows.py
A	scripts/eng10f1_mutants.py
A	scripts/eng10f1_stage.py
M	tc_signal/tests/test_fix5_findings.py
M	tc_signal/tests/test_fix6_findings.py
M	tc_signal/tests/test_fix7_findings.py
M	tensor_cuda/tests/test_dlpack.py
M	tensor_cuda/tests/test_eng1.py
M	tensor_cuda/tests/test_eng10_verdict_import.py
A	tensor_cuda/tests/test_eng10f1_tools.py
```

### Command 2 (exit code `1` — trailing `grep` omitted `-E` for `|`, re-run cleanly in Command 3)
```sh
TMPDIR=/tmp/eng10rev2_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 60s bash -c 'cd /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10 && echo "=== CUDA_VISIBLE_DEVICES ===" && grep -rn "CUDA_VISIBLE_DEVICES" tc_signal/tests tensor_cuda/tests scripts; echo "=== _exit_close_admission ===" && grep -rn "_exit_close_admission" tc_signal; echo "=== e6_snapshot / _e6_files ===" && grep -rn -E "_e6_files|e6_snapshot" scripts tensor_cuda tc_signal tests; echo "=== ENG10_PREFLIGHT / ticket ===" && grep -rn -E "ENG10_PREFLIGHT|_check_ticket|preflight_ticket" scripts tensor_cuda tc_signal tests; echo "=== suite complete ===" && grep -rn "\"complete\"|\x27complete\x27" scripts tensor_cuda/tests tc_signal/tests tests'
```
Output summary:
```text
=== CUDA_VISIBLE_DEVICES ===
[740 lines across tc_signal/tests, tensor_cuda/tests, scripts]
=== _exit_close_admission ===
[hits in tc_signal/tc_signal/__init__.py:331, tc_signal/src/py_args.h, tc_signal/src/bindings.cpp:412,586,598,794, tc_signal/src/dlpack_operand.cpp:1652, tc_signal/tests/test_fix5..7_findings.py, tc_signal/README.md]
=== e6_snapshot / _e6_files ===
[20 lines across scripts/eng10_cpu.py, scripts/eng10f1_stage.py, scripts/eng10f1_mutants.py, tensor_cuda/tests/test_eng1.py]
=== ENG10_PREFLIGHT / ticket ===
[11 lines across scripts/eng10_gpu_line.py, scripts/eng10_gpu_step.py, scripts/eng10f1_stage.py, tensor_cuda/tests/test_eng10f1_tools.py]
=== suite complete ===
[empty: basic regex without -E exited 1]
```

### Command 3 (exit code `0`)
```sh
TMPDIR=/tmp/eng10rev2_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 60s bash -c 'cd /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10 && git diff de68e1236 745134a55 -- scripts tensor_cuda tc_signal tests > /tmp/eng10rev2_scratch/code.diff && wc -l /tmp/eng10rev2_scratch/code.diff && echo "=== _exit_close_admission in src ===" && grep -rn "_exit_close_admission\|_dlpack_shutdown" tc_signal/src tensor_cuda/src && echo "=== suite complete ===" && grep -rn -E "\"complete\"|\x27complete\x27" scripts tensor_cuda/tests tc_signal/tests tests'
```
Output summary:
```text
2503 /tmp/eng10rev2_scratch/code.diff
=== _exit_close_admission in src ===
tc_signal/src/py_args.h:197,204
tc_signal/src/bindings.cpp:412,415,586,598,599,792,794
tc_signal/src/dlpack_operand.cpp:1652
tensor_cuda/src/bindings.cpp:803,844,987,1078,1737,1854
=== suite complete ===
[hits in scripts/eng10_suite.py, eng10_gpu_step.py, eng10_gpu_verdict.py, eng10f1_stage.py, and historical eng4..eng9/narrow scripts]
```

### Command 4 (exit code `0`)
```sh
TMPDIR=/tmp/eng10rev2_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 60s bash -c 'cd /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10 && grep -rn "CUDA_VISIBLE_DEVICES" tc_signal/tests tensor_cuda/tests scripts > /tmp/eng10rev2_scratch/cvd_census.txt && wc -l /tmp/eng10rev2_scratch/cvd_census.txt && echo "=== hits in changed test files ===" && grep -n "CUDA_VISIBLE_DEVICES" tensor_cuda/tests/test_eng1.py tensor_cuda/tests/test_eng10f1_tools.py tensor_cuda/tests/test_eng10_verdict_import.py tc_signal/tests/test_fix5_findings.py tc_signal/tests/test_fix6_findings.py tc_signal/tests/test_fix7_findings.py tensor_cuda/tests/test_dlpack.py; true'
```
Output:
```text
740 /tmp/eng10rev2_scratch/cvd_census.txt
=== hits in changed test files ===
tc_signal/tests/test_fix5_findings.py:316:    r, res = _census('immediate_nogpu', 0.0, env=_env(CUDA_VISIBLE_DEVICES=''))
tc_signal/tests/test_fix6_findings.py:180:    env = _env(CUDA_VISIBLE_DEVICES='') if cond == 'nogpu' else _env()
tc_signal/tests/test_fix7_findings.py:318:    r, res = _run(_EXIT_SCRIPT, 'knob', knob, env=_env(CUDA_VISIBLE_DEVICES=''))
tc_signal/tests/test_fix7_findings.py:367:    r, res = _run(_EXIT_SCRIPT, 'stderr', how, env=_env(CUDA_VISIBLE_DEVICES=''))
tc_signal/tests/test_fix7_findings.py:381:    r, res = _run(_EXIT_SCRIPT, 'close_raises', '-', env=_env(CUDA_VISIBLE_DEVICES='') if gpu == 'nogpu' else None)
tc_signal/tests/test_fix7_findings.py:670:    r, res = _run(_ENTRY_SCRIPT, env=_env(CUDA_VISIBLE_DEVICES=''))
tc_signal/tests/test_fix7_findings.py:718:    r, res = _run(_RUNNER_SCRIPT, env=_env(CUDA_VISIBLE_DEVICES=''))
tensor_cuda/tests/test_dlpack.py:1729:    # CUDA_VISIBLE_DEVICES="" makes cudaGetDevice fail (cudaErrorNoDevice). 62c8d9f: cur stayed 0, the device-0
tensor_cuda/tests/test_dlpack.py:1733:                       timeout=_SUBPROC_TIMEOUT, env=_subproc_env(CUDA_VISIBLE_DEVICES=""))
```

### Command 5 (exit code `0`)
```sh
TMPDIR=/tmp/eng10rev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 60s python3 -B -c '<verify GPU_LINES.json sha256, EXPECTED_CHANGES.json, SUITE_EXPORT_E.json, worktree file hashes, and recompute H4.json 20-round/1100-run summary>'
```
Output:
```text
GPU_LINES.json sha256: 6d41a11623706b2fb1adb15546d24a4c13fd11cc17549d0319464fea8a4c115f
H6 plan_sha256 matches: True
expectation_sha256 matches: True
suite_export_sha256 matches: True
worktree file hash mismatches vs GPU_LINES.json: []
H4 rounds: 20 total runs: 1100 passed: 1100
H4 children: 1100 reporting: 1040 parsed: 1040 hold_limits: 0
H4 load1 range: [9.509, 32.247]
H4 devices seen: ["''", "'99'"]
H4 summary exact match: True
```

### Command 6 (exit code `0`)
```sh
TMPDIR=/tmp/eng10rev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 120s python3 -B -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng10rev2_scratch/bt_import tensor_cuda/tests/test_eng10_verdict_import.py::test_import
```
Output:
```text
.                                                                        [100%]
1 passed in 0.45s
```

### Command 7 (exit code `0`)
```sh
TMPDIR=/tmp/eng10rev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 120s python3 -B -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng10rev2_scratch/bt_f2 tensor_cuda/tests/test_eng10f1_tools.py::test_step_without_ticket_refuses
```
Output:
```text
.                                                                        [100%]
1 passed in 0.28s
```

### Command 8 (exit code `0`)
```sh
TMPDIR=/tmp/eng10rev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 120s python3 -B -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng10rev2_scratch/bt_f4 'tensor_cuda/tests/test_eng10f1_tools.py::test_suite_completeness[one]'
```
Output:
```text
.                                                                        [100%]
1 passed in 1.60s
```

### Command 9 (exit code `0`)
```sh
TMPDIR=/tmp/eng10rev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 60s python3 -B -c '<check code.diff added lines for home paths; run Probe 2a/2b on eng10_gpu_step stale tickets in scratch; run Probe 3a/3b/3c on e6_snapshot symlink roots in scratch>'
```
Output:
```text
diff_added /home/ hits: []
f1_E_signal3_r1 complete True result /tmp/eng10rev2_scratch/probe_f2/art/gpu/f1_E_signal3_r1/RESULT.json 
Probe 2a (stale rc-75 ticket with launch.json present): rc = 0 RESULT.json written = True
Probe 2b (stale mid-lease ticket): FileExistsError [Errno 17] File exists: '/tmp/eng10rev2_scratch/probe_f2/lead_mid/lease_started.json'
Probe 3a (root symlink to external non-empty dir): stat = {'outside.bin': [6, '2bb80d537b1da3e38bd30361aa855686bde0eacd7162fef6a25fe97bf527a25b']}
Probe 3b (root symlink to external empty dir): before == after -> True
Probe 3c (root dangling symlink): before == after -> True
```

### Command 10 (exit code `0`)
```sh
TMPDIR=/tmp/eng10rev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 30s python3 -B -c '<verify test_dlpack.py _SUBPROC_TIMEOUT == HOLD_LIMIT_S == 60 and scaled T=1s TimeoutExpired-before-HOLD-LIMIT witness>'
```
Output:
```text
test_dlpack.py constants: _SUBPROC_TIMEOUT = 60 | HOLD_LIMIT_S = 60
Equal-timeout witness: TimeoutExpired before HOLD LIMIT; stderr=''
```

### Command 11 (exit code `0`)
```sh
TMPDIR=/tmp/eng10rev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 30s python3 -B -c '<validate artifacts/eng10_rev2/findings.json schema, public-path check, git status --porcelain --ignored -uall, and scratch inventory>'
```
Output:
```text
findings.json schema OK, count = 4
git status:
!! artifacts/eng10_rev2/findings.json
!! logs/docs_streamline_rev1_r1.log
!! logs/docs_streamline_rev2_r1.log
!! logs/eng10_r1.log
!! logs/eng10_rev1_r1.log
!! logs/eng10_rev2_r1.log
scratch top-level entries: ['bt_f2', 'bt_f4', 'code.diff', 'cvd_census.txt', 'probe_f2', 'probe_f3']
```

---

## Files Read

- Standing rules & order:
  - `/mnt/Shared/HOUSE_RULES.md`
  - `AGENTS.md`
  - `orders/ENG10_F1_FIX_ROUND.md`
  - `artifacts/eng10_rev1/findings.json`
- Changed & new scripts/tests (and `git diff de68e1236 745134a55 -- scripts tensor_cuda tc_signal tests` via `/tmp/eng10rev2_scratch/code.diff`):
  - `scripts/eng10_common.py`
  - `scripts/eng10_build.py`
  - `scripts/eng10_cpu.py`
  - `scripts/eng10_mutants.py`
  - `scripts/eng10_gpu_rows.py`
  - `scripts/eng10_gpu_line.py`
  - `scripts/eng10_gpu_step.py`
  - `scripts/eng10_gpu_verdict.py`
  - `scripts/eng10_suite.py`
  - `scripts/eng10f1_exit_rows.py`
  - `scripts/eng10f1_mutants.py`
  - `scripts/eng10f1_stage.py`
  - `tc_signal/tests/test_fix5_findings.py`
  - `tc_signal/tests/test_fix6_findings.py`
  - `tc_signal/tests/test_fix7_findings.py`
  - `tc_signal/tests/tcs_producer.py`
  - `tc_signal/tests/fix4_cudart_shim.c`
  - `tensor_cuda/tests/test_dlpack.py`
  - `tensor_cuda/tests/test_eng1.py`
  - `tensor_cuda/tests/test_eng10_verdict_import.py`
  - `tensor_cuda/tests/test_eng10f1_tools.py`
- Exit hook & native sources inspected (read-only):
  - `tc_signal/tc_signal/__init__.py`
  - `tc_signal/src/dlpack_operand.cpp`
  - `tc_signal/src/bindings.cpp`
  - `tensor_cuda/tensor_cuda/__init__.py`
  - `tensor_cuda/src/bindings.cpp`
- ENG10-F1 data receipts inspected (read-only; `artifacts/eng10_f1/REPORT.md` not read):
  - `artifacts/eng10_f1/H0.json`
  - `artifacts/eng10_f1/H1.json`
  - `artifacts/eng10_f1/H2.json`
  - `artifacts/eng10_f1/H3.json`
  - `artifacts/eng10_f1/H4.json`
  - `artifacts/eng10_f1/H4_IDS.json`
  - `artifacts/eng10_f1/H5.json`
  - `artifacts/eng10_f1/H5_CLEAN_EXPORT.json`
  - `artifacts/eng10_f1/H6.json`
  - `artifacts/eng10_f1/H7.json`
  - `artifacts/eng10_f1/GPU_LINES.json`
  - `artifacts/eng10_f1/SUITE_EXPORT_E.json`
  - `artifacts/eng10_f1/EXPECTED_CHANGES.json`
  - `artifacts/eng10_f1/D_GIT_EQUALITY.json`
  - `artifacts/eng10_f1/HOST_PROOF.json`
  - `artifacts/eng10_f1/LEASE_SIDE.json`
  - `artifacts/eng10_f1/VERDICT_FIXTURES.json`
  - `artifacts/eng10_f1/NAME_CHECK.txt`
  - `artifacts/eng10_f1/LEAD_RUN_ADDED.json`
  - `artifacts/eng10_f1/L124_CENSUS.txt`
  - `artifacts/eng10_f1/STANDIN_RUNS.json`
  - `artifacts/eng10_f1/MUTANTS.json`
  - `artifacts/eng10_f1/mutants/BUILD_native.json`
  - `artifacts/eng10_f1/mutants/EDITS_mX3.json`
  - `artifacts/eng10_f1/mutants/mF2.json`
  - `artifacts/eng10_f1/mutants/mF3a.json`
  - `artifacts/eng10_f1/mutants/mF3b.json`
  - `artifacts/eng10_f1/mutants/mF4.json`
  - `artifacts/eng10_f1/mutants/RUNS_mX1.json`
  - `artifacts/eng10_f1/mutants/RUNS_mX2.json`
  - `artifacts/eng10_f1/mutants/RUNS_mX2_wait_kept.json`
  - `artifacts/eng10_f1/mutants/RUNS_mX3.json`

---

## Prior art

Read-only review seat (no algorithms, selection rules, data structures, proof techniques, or optimizations implemented). The verification checks applied standard mutation-testing adequacy analysis (DeMillo, Lipton & Sayward, 1978), Linux `proc_pid_status(5)` / kernel `nvcsw` voluntary-context-switch scheduling semantics, and POSIX `lstat(2)` / `readlink(2)` / `opendir(3)` symlink traversal rules. No other prior art known to me.
