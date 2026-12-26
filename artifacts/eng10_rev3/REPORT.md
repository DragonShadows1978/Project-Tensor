# ENG10-REV3: Cross-Model Blind Confirm Review of ENG10-F2 and ENG10-F3

**Verdict:** **CONFIRM WITH 3 MINOR FINDINGS (0 BLOCKING, 0 MAJOR, 3 MINOR, 0 NIT)**
- **Reviewed range:** `745134a55..f8e6cf65d` (`scripts`, `tensor_cuda`, `tc_signal`, `tests`) in `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10` (worktree `HEAD` at `59a4c96917231ab909a008c957f20fa059446851`, where `f8e6cf65d..HEAD` adds only the lead-run F3 GPU receipts and `orders/ENG10_REV3_GEMINI.md`).
- **Engine source diff:** none (`0` lines changed in `tensor_cuda/src`, `tensor_cuda/include`, `tensor_cuda/tensor_cuda`, `tc_signal/src`, `tc_signal/include`, `tc_signal/tc_signal`).
- **Core verification target:** R-G1 through R-G4 (ENG10-F2) and R-H1 through R-H2 (ENG10-F3) are implemented as ruled on every path the suite executes. Both changed exit-wait checks (`tc_signal/tests/test_fix5_findings.py:270-301` and `tensor_cuda/tests/test_dlpack.py:1300-1332`) accept every on-time sequence the engine can print for the suite's cases and fail whenever the engine prints on a fixed schedule (after a late line), prints on an additive schedule from the first delay alone, prints early beyond the one-decimal rounding allowance, prints at or past `due + 0.5 s`, prints a missing or extra line, or returns without waiting.
- **Residual defects (all MINOR, limited reach outside active suite inputs):**
  - **F1 (MINOR):** `_check_diag_lines` compares `Decimal` `d` against binary64 `float` `callback_s` (`d < callback_s`) at `tc_signal/tests/test_fix5_findings.py:277` and `tensor_cuda/tests/test_dlpack.py:1307`, miscounting `want` by `+1` at due-equals-callback boundaries where IEEE 754 binary64 rounds `callback_s` upward (`10.4`, `10.8`).
  - **F2 (MINOR):** Outer `want = 0 if s < 5.0 else 1 if s < 10.0 else 2` (and `if deleter_s > res["knob_s"]:`) in `tensor_cuda/tests/test_dlpack.py:1313,1326,1328` and `tc_signal/tests/test_fix5_findings.py:282` disagrees with `_check_diag_lines` at exact due-time boundaries `5.0` and `10.0` (and for `callback_s >= 20.0`).
  - **F3 (MINOR):** `e6_snapshot(target)` at `tensor_cuda/tests/test_eng1.py:868` still walks into `outer`'s symlink target when `target` is a subpath `.../artifacts/eng1/<subpath>` (`outer != target`) and the outer root `outer` (`.../artifacts`) is a symlink to a directory containing a regular directory `eng1/<subpath>`.

---

## Findings by Severity

| ID | Severity | File:Line | Summary |
|---|---|---|---|
| F1 | MINOR | `tc_signal/tests/test_fix5_findings.py:277` (also `tensor_cuda/tests/test_dlpack.py:1307`) | `_check_diag_lines()` compares `Decimal` `d` against binary `float` `callback_s` (`d < callback_s`); when `due == callback_s` at an upward-rounded binary64 decimal such as `10.4` or `10.8`, `Decimal('10.8') < 10.8` is `True`, rejecting `['5.4']` and accepting `['5.4', '10.8']`. |
| F2 | MINOR | `tensor_cuda/tests/test_dlpack.py:1313` (also `:1326,1328` and `tc_signal/tests/test_fix5_findings.py:282`) | Outer `want = 0 if s < 5.0 else 1 if s < 10.0 else 2` (passed as `LINES` to `hold` and asserted against `shutdown_diagnostics`) and `if deleter_s > res["knob_s"]:` disagree with `_check_diag_lines`'s `d < callback_s` count at exact boundaries `5.0` and `10.0` (and for `>= 20.0` s). |
| F3 | MINOR | `tensor_cuda/tests/test_eng1.py:868` | When `e6_snapshot(target)` is called with `target = .../artifacts/eng1/<subpath>` (`outer != target`) and `outer` (`.../artifacts`) is a symlink to an external directory containing regular directory `eng1/<subpath>`, `_e6_files(outer, True)` records `outer` as a link, but `_e6_files(target, False)` traverses `outer` and walks `<other>/eng1/<subpath>`. |

*(0 BLOCKING, 0 MAJOR, 3 MINOR, 0 NIT. Machine-readable details are in `artifacts/eng10_rev3/findings.json`.)*

---

## Answers to Questions 1 to 8

### 1. R-G1 (`scripts/eng10_gpu_step.py`)

- **Does the step now refuse a ticket whose launch directory shows that the launch has reached the lease, with the one line and rc 1?**
  **Yes** (evidence: code review + unit test + `artifacts/eng10_f2/K1.json`).
  - `used(name, home)` at `scripts/eng10_gpu_step.py:68-71` checks `os.path.lexists(home / n)` for `n` in `("launch.json", "lease_started.json", "RESULT.json")`, checks `sorted(p.name for p in home.glob("data_*.json"))`, and checks `os.path.lexists(lines.result_path(name))`.
  - `lead_ticket(name)` at `scripts/eng10_gpu_step.py:86-88` calls `used(name, path.parent)` (on the `.resolve()`d ticket path, so symlinking a ticket cannot evade the directory check) and calls `refuse(name, "already used, found " + found[0])`.
  - `refuse(name, reason)` at `scripts/eng10_gpu_step.py:63-65` raises `SystemExit("eng10_gpu_step: no valid ENG10_PREFLIGHT ticket (...), launch this line with: python3 -B -P scripts/eng10_gpu_line.py run <name>")`, which CPython writes as a single line on `stderr` and exits with return code `1`.
  - In addition, `main(name)` at `scripts/eng10_gpu_step.py:94-97` wraps `lines.preflight(name)` in `try ... except (KeyError, OSError, ValueError)` and collapses multi-line exception messages via `" ".join(str(exc).split())` (redacting `Path.home()` to `$HOME`) into `refuse(...)`, and at `:101-104` wraps the exclusive `"x"` write of `home / "lease_started.json"` in `try ... except FileExistsError: refuse(name, "already used, found lease_started.json")`.
- **Is a fresh launcher ticket still accepted?**
  **Yes** (evidence: code review + single CPU test `test_step_accepts_a_fresh_ticket` rc 0 + `artifacts/eng10_f2/K1.json` + `artifacts/eng10_f3/VERDICT_FIXTURES.json`).
  - `scripts/eng10_gpu_line.py:235-242` creates a fresh directory via `tempfile.mkdtemp(prefix="lead_" + name + "_", dir=ec.TMP)`, writes only `preflight.json` before invoking `forge-gpu-run`, and writes `launch.json` only after `subprocess.run(line["argv"], ...)` returns (`:242`). When `eng10_gpu_step.py` runs inside the lease, none of `launch.json`, `lease_started.json`, `RESULT.json`, `data_*.json`, or `lines.result_path(name)` exists, so `used()` returns `[]` and `main(name)` proceeds to `rc 0`.
- **Is the refusal still after the lease check and before any engine import, on every path through `main`?**
  **Yes** (evidence: code review + `artifacts/eng10_f2/K1.json` + `artifacts/eng10_f3/LEASE_SIDE.json`).
  - Lines `1-3` of `scripts/eng10_gpu_step.py` run `forge-gpu-lease-check --require-held` and `raise SystemExit(3)` on failure before any top-level `import`.
  - Top-level imports (`eng10_common`, `eng10_gpu_line`, `eng10_gpu_rows`, `eng10_build`, `eng10_suite`, `eng10_cpu`) do not import `tensor_cuda`, `tc_signal`, or `torch` at module top level.
  - Every refusal path in `lead_ticket(name)` (`:74-89`) and `main(name)` (`:92-104`) executes before `worker(...)` (`:114`), which is the earliest point a child process (`eng10_suite.py` or `eng10_gpu_rows.py`) imports the engine. Confirmed with a poisoned `tensor_cuda/__init__.py` first on `PYTHONPATH` in `tensor_cuda/tests/test_eng10f2_tools.py:46-98`.

### 2. R-G2 (`tensor_cuda/tests/test_dlpack.py`)

- **Does every subprocess that runs a held script now wait strictly longer than the hold limit plus the script's other steps?**
  **Yes** (evidence: code review + AST census test `test_dlpack_held_timeouts_outlast_the_hold` rc 0 + `artifacts/eng10_f2/K2.json`).
  - `_SUBPROC_TIMEOUT` was raised from `60` to `120` s at `tensor_cuda/tests/test_dlpack.py:587`.
  - The three scripts in `test_dlpack.py` that include `_HOLD` (`:599-615`) all run under `timeout=_SUBPROC_TIMEOUT` (`120` s):
    1. `_FIX2_N5_SCRIPT` (`:1138`), run at `:1232-1233`: `HOLD_LIMIT_S = 60` s + AST-summed bounded waits/sleeps `21.5` s (`2 x 10` s `_wait_for` + `1.5` s `Finalizer.__del__`) = `81.5 s < 120 s` (`38.5` s margin; on an active stuck hold only one `_wait_for` precedes `hold`, giving `~71.5 s < 120 s`). Note `hold(...)` uses one shared `end = time.monotonic() + 60` deadline across all passed conditions (`:608`).
    2. `_FIX5_CORE_HOOK_THREAD_SCRIPT` (`:2062`), run at `:2111-2112`: `HOLD_LIMIT_S = 60` s + `21.5` s (`2 x 10` s `_wait_for` + `1.5` s `Finalizer.__del__`) = `81.5 s < 120 s`.
    3. `_FIX7_CORE_EXIT_SCRIPT` (`:2528`), run at `:2658-2659`: `HOLD_LIMIT_S = 60` s + `11.5` s (`10` s `started.wait(10)` + `1.5` s `Final.__del__`, plus at most `0.15` s for 15 lock retries at 10 ms) = `71.65 s < 120 s`.
  - Across `tc_signal/tests/test_fix{5,6,7}_findings.py`, every held script already ran under `SUBPROC_TIMEOUT = 120` (or `timeout=300`) with `HOLD_LIMIT_S = 60` (`test_fix5_findings.py:65,71`, `test_fix6_findings.py:49,56`, `test_fix7_findings.py:57,64`), unchanged.
- **Was the hold limit left unchanged rather than lowered?**
  **Yes** (evidence: `git diff 745134a55 f8e6cf65d -- tensor_cuda/tests/test_dlpack.py tc_signal/tests`). `HOLD_LIMIT_S = 60` at `tensor_cuda/tests/test_dlpack.py:597` (and `60` in `tc_signal/tests/test_fix{5,6,7}_findings.py`) is untouched.
- **When the hold condition never becomes true, does the test fail with the hold's own message?**
  **Yes** (evidence: `tensor_cuda/tests/test_eng10f2_tools.py:109-128` + `artifacts/eng10_f2/K2.json` + mutant `mG2` in `artifacts/eng10_f2/mutants/mG2.json`).
  - With `closed()` forced to `False` in a scratch copy of `test_dlpack.py`, `_run_fix7_core_exit("knob", "default")` completes in `62.6` s (`< 120` s), reaches `assert "HOLD LIMIT" not in r.stderr, r.stderr` (`test_dlpack.py:2663`, and similarly `:1235`, `:2113`), and raises `AssertionError` containing `HOLD LIMIT: closed was not met within 60 s` rather than `subprocess.TimeoutExpired`. Setting `_SUBPROC_TIMEOUT` back to `60` (`mG2`) fails in `61.34` s with `TimeoutExpired`.

### 3. R-G3 (`tensor_cuda/tests/test_eng1.py`)

- **Is a root that is a symlink, live or dangling, recorded from `os.lstat` and `os.readlink` without being followed?**
  **Yes** (evidence: code review + single CPU test `test_e6_snapshot_root_link[outside_dir]` rc 0 + `artifacts/eng10_f2/K3.json`).
  - `_e6_files(target, exclude_eng1)` at `tensor_cuda/tests/test_eng1.py:843-844` checks `if os.path.islink(target): return {".": ["link", os.readlink(target)]}` before `if target.is_dir():` (`:846`) and `os.walk(target, ...)` (`:847`).
  - Python's `os.path.islink` calls `os.lstat(target)` and tests `stat.S_ISLNK(st.st_mode)`, returning `True` for both live and dangling symlinks without dereferencing `target`; `os.readlink(target)` reads the link value directly under the R-F3 `["link", <target>]` record shape (keyed at `"."`).
- **Does any code path still walk into a root's target?**
  - **When `target` itself (the argument passed to `_e6_files` or `e6_snapshot`) is a symlink:** **No.** `_e6_files` returns at `:844` before `target.is_dir()` or `os.walk`, and `test_e6_terrain_writes_nothing` (`:948`) constructs `target = terrain.resolve().parents[2] / "artifacts"` without calling `.resolve()` on `artifacts`.
  - **Edge case when `outer != target` (Finding F3, MINOR):** In `e6_snapshot(target)` (`:865-869`), when `target` is a subpath `.../artifacts/eng1/<subpath>` (`outer != target`) and the outer root `outer = .../artifacts` is a symlink to an external directory `<other>` containing a regular directory `eng1/<subpath>`, `_e6_files(outer, True)` at `:867` records `outer` as `{".": ["link", "<other>"]}` without following it, **but** `:868` (`stat = ordered if outer == target else _e6_files(target, False)`) still invokes `_e6_files(target, False)`. POSIX pathname lookup on `.../artifacts/eng1/<subpath>` traverses the `artifacts` symlink into `<other>/eng1/<subpath>`, and `os.walk` walks `<other>/eng1/<subpath>` (confirmed by Probe 3 in `/tmp/eng10rev3_scratch/probe_boundaries.py`). Active suite callers never pass `artifacts/eng1/<subpath>` (`test_e6_terrain_writes_nothing` passes `<repo>/artifacts`, where `outer == target`).
- **Are regular roots recorded as before?**
  **Yes** (evidence: code review + `artifacts/eng10_f2/K3.json` + `artifacts/eng10_f2/D_GIT_EQUALITY.json`). For any non-symlink `target`, `os.path.islink(target)` is `False` and lines `845-862` execute identically to `745134a55`; all 6 F1 snapshot rows and `D_GIT_EQUALITY.json` (`test_e6_terrain_writes_nothing`) pass unchanged.

### 4. R-G4 (`scripts/eng10_gpu_verdict.py`)

- **Does a malformed receipt give INVALID with the check file written, in the f1, f2 and f3 verdicts?**
  **Yes** (evidence: code review + single CPU test `test_round_verdict_records_a_malformed_receipt[f3-truncated]` rc 0 + `artifacts/eng10_f2/K4.json` + `artifacts/eng10_f3/K4.json` + `artifacts/eng10_f3/VERDICT_FIXTURES.json`).
  - `f1_main()`, `f2_main()`, and `f3_main()` (`scripts/eng10_gpu_verdict.py:301-310`) all delegate to `round_main(prefix)` (`:313-348`).
  - At `:322-327`, `round_main` wraps `ec.read(path)` and `evaluate(name, line, data, hashes, seal)` in `try ... except (AttributeError, OSError, ValueError) as exc: row = dict(verdict="INVALID", why=type(exc).__name__ + " " + str(exc))`, while `evaluate` itself (`:263-264`) catches `(KeyError, TypeError, ValueError, IndexError, OSError)` and returns `dict(verdict="INVALID", why=str(exc))`.
  - Truncated JSON, empty files, invalid UTF-8 bytes (`UnicodeDecodeError`, a `ValueError` subclass), top-level JSON lists/primitives (`TypeError` in `evaluate`), and wrong inner payload types such as `ids: []` (`AttributeError` in `suite_check`, caught by `round_main`) all produce `checked[name]["verdict"] == "INVALID"`, set `ok = False`, write `art / ("GPU_CHECK_" + ec.digest([checked, bar])[:16] + ".json")` via `seal_verdict(target, out)` (`:334-335`), and return `1`.
- **Can any verdict pass on a missing, partial or malformed receipt?**
  **No** (evidence: `scripts/eng10_gpu_verdict.py:173-194,226-285,313-378`).
  - In `round_main` (`f1`, `f2`, `f3`): `payloads[name]` is populated only when `row["verdict"] == "COMPLETE"` (`:328-329`). A missing, partial (`complete` not `True`, `first_unmet` present, `runs` empty/`rc != 0`, `missing` or `duplicate` IDs, `selected == 0`, module sha256 mismatch), or malformed receipt yields `INVALID` (or `FAIL`), leaving `name` absent from `payloads`; `round_verdict` (`:270-272`) immediately returns `verdict="INVALID"` when `set(lines.round_specs(prefix)) - payloads.keys()` is non-empty, and even a forged `COMPLETE` receipt missing any test ID fails ID-by-ID comparison against `f1_reference()` (`:276-283`) or `suite_pair` (`:273-274`). Thus `ok = bar["verdict"] == "PASS"` is `False` and `round_main` exits `1`.
  - In `main()` (ENG10 base verdict, `:351-378`): `ok` (`:370`) requires `mc`, `g7["verdict"] == "PASS"` (which requires all `len(suite.PARTS)` parts on both `B` and `E`), and `all(checked[k]["verdict"] == allowed[s["gate"]] for k, s in spec.items())` where no `allowed` state is `INVALID` or `FAIL`.
- **Can a re-run against an existing check file pass when its content differs?**
  **No** (evidence: `scripts/eng10_gpu_verdict.py:293-298,334-336,373-377` + single CPU test `test_round_verdict_compares_with_an_existing_verdict[f3]` rc 0).
  - `seal_verdict(target, out)` (`:293-298`) runs on `target` in `f1_main`, `f2_main`, `f3_main`, and `main()`.
  - When `target` is `GPU_CHECK_<digest>.json`, `ok` is `False`, so the run either raises `Invalid("existing verdict differs")` (non-zero exit) if `target` already exists with differing content (e.g., a different `plan_sha256` or tampered body at the same 16-hex digest) or returns `1` (`return 0 if ok else 1`).
  - When `target` is `GPU_VERDICT.json` (`ok` is `True`) and `GPU_VERDICT.json` already exists with any difference in `verdict`, `plan_sha256`, `lines`, or `bar` (every key of `out` except `utc`), `seal_verdict` raises `Invalid("existing verdict differs")` (uncaught `ValueError` subclass -> exit code `1`) without overwriting `target`.

### 5. R-H1 and R-H2 (`tc_signal/tests/test_fix5_findings.py`, `tensor_cuda/tests/test_dlpack.py`)

- **Comparison with the engine's native schedule (`tc_signal/src/dlpack_operand.h:241-242`, `tc_signal/src/dlpack_operand.cpp:276-328,1137-1158`, `tensor_cuda/src/bindings.cpp:990-992,1048-1054,1095-1111`):**
  - At every cited native site, line 0 is scheduled at `next = t0 + first` (`5.0` s under the default delay). When the wait wakes at `now >= next`, it prints `std::chrono::duration<double>(now - t0).count()` formatted with `%.1f`, sets `waited = now - t0`, and schedules the next line at `next = now + (waited > tick ? waited : tick)`, i.e., elapsed time `2 * W_n` from `t0`.
  - Denoting true elapsed print times by `W_n` and `%.1f`-rounded values by `P_n`:
    - On-time wake (`W_0 = 5.0`, `W_n = 2 * W_{n-1}`): since `|P_{n-1} - W_{n-1}| <= 0.05`, `2 * W_{n-1} in [2 * P_{n-1} - 0.10, 2 * P_{n-1} + 0.10]`, so `P_n = round_0.1(2 * W_{n-1}) in [2 * P_{n-1} - 0.15, 2 * P_{n-1} + 0.15]`. Because `_check_diag_lines` (`test_fix5_findings.py:270-278`, `test_dlpack.py:1300-1308`) checks `due[0] = 5.0`, `due[n] = 2 * P_{n-1}`, `P_0 >= due[0] - 0.05` (`4.95`), `P_n >= due[n] - 0.15` (`n >= 1`), and `P_n < due[n] + 0.5`, **every on-time sequence the engine can print (including on-time wakes following an earlier delayed line with `P_{n-1} < due[n-1] + 0.5`) is accepted** (`2 * P_{n-1} + 0.10 < due[n] + 0.5`).
  - What `_check_diag_lines` (and the `< 5.0` / `<= knob_s` branch) **rejects**:
    - **A fixed schedule** when an earlier line is late (e.g., `[5.4, 10.0]` at `12.0` s: `due[1] = 10.8`, `10.0 < 10.8 - 0.15 = 10.65` -> fails lower bound). (Note `[5.0, 10.0]` coincides with the doubling schedule when line 1 is on time at `5.0`, and is rightly accepted; mutant `mH1` proves the check is not fixed-instant because `[5.4, 10.9]` passes.)
    - **A schedule built from the first delay alone** (`due[n] = P_{n-1} + 5.0`, e.g., `[5.4, 10.4]` or `[5.4, 10.6]` at `12.0` s: `due[1] = 10.8`, `10.4 < 10.65` and `10.6 < 10.65` -> both fail lower bound; killed in `mH4`).
    - **A missing line or an extra line** (on active cases `{0.1, 5.5, 12.0}`: `[]` at `5.5`, `[]` or `[5.2]` at `12.0`, `[5.0, 10.0]` at `5.5`, `[5.0, 10.0, 20.0]` at `12.0` all fail `assert len(lines) == want`, and `[5.0]` or `[0.1]` at `0.1` fails `assert lines == []`; killed in `mH5`; `[5.0, 10.0, 11.5]` at `12.0` fails `n=2` lower bound `11.5 >= 19.85`).
    - **A line earlier than its due time beyond the rounding allowance** (`[4.8]` or `[4.9]` on line 1 fails `>= 4.95`; `[5.4, 10.6]` on line 2 fails `>= 10.65`; killed in `mH2`).
    - **A line at or later than `due + 0.5 s`** (`assert line < due[n] + Decimal('0.5')` rejects `[5.5]`, `[5.6, 11.2]`, `[5.0, 10.5]`, `[5.0, 10.6]`, `[5.4, 11.3]`; killed in `mH3`).
- **Is the expected count right at the boundaries: a due time equal to the callback length, and a callback just under 5.0 s?**
  - **Callback just under 5.0 s (e.g., `4.99` s, or any `float < 5.0`):** **Yes.** In `_check_diag_lines`, `Decimal('5.0') < callback_s` is `False` for every IEEE 754 `float < 5.0`, giving `want = 0` (`[]` passes, `['5.0']` fails). In `_census` (`test_fix5_findings.py:282,297`) and `test_fix3_v301...` (`test_dlpack.py:1313,1326`), `sleep_s < 5.0` / `deleter_s < 5.0` sets outer `want = 0` and asserts `lines == []` (plus `shutdown_timeouts == 0` and `shutdown_diagnostics == 0` in `test_dlpack.py`).
  - **Due time equal to the callback length (`d == callback_s`):** **No, in two non-suite boundary cases (Findings F1 and F2, both MINOR):**
    1. **Inside `_check_diag_lines` (`test_fix5_findings.py:277`, `test_dlpack.py:1307` — Finding F1):** At dyadic boundaries `callback_s = 5.0` (`due = [5.0]`) and `callback_s = 10.0` (`printed = ['5.0']`, `due = [5.0, 10.0]`), `d < callback_s` gives the right counts `0` and `1` (and at downward-rounded binary64 floats `10.2`, `10.6` it also gives `1`). However, at upward-rounded binary64 floats `callback_s = 10.4` (`printed = ['5.2']`, `due[1] = Decimal('10.4')`) and `callback_s = 10.8` (`printed = ['5.4']`, `due[1] = Decimal('10.8')`), `Decimal('10.8') < 10.8` evaluates to `True` (`10.80000000000000071054... > 10.8`), so `_check_diag_lines` computes `want = 2` instead of `1` (rejecting `['5.4']` and accepting `['5.4', '10.8']` at `10.8` s).
    2. **In outer `_census` / `test_fix3_v301...` (`test_fix5_findings.py:282`, `test_dlpack.py:1313,1326,1328` — Finding F2):** At `callback_s = 5.0` and `callback_s = 10.0`, outer `want = 0 if s < 5.0 else 1 if s < 10.0 else 2` produces `1` and `2` (passing `LINES = 1` or `2` to `hold` and asserting `shutdown_diagnostics == 2` at `10.0` in `test_dlpack.py:1328`), whereas `_check_diag_lines` expects `0` lines at `5.0` and `1` line at `10.0` (when `P_0 = 5.0`), and `test_dlpack.py:1326` (`if deleter_s > 5.0:`) takes `else: assert lines == []` at `5.0`.
- **Can a case's count vary between runs under the bound, and did R-H2 move exactly the cases where it can?**
  **No committed case's count can vary under the `< 0.5 s` per-line bound, and R-H2 rightly moved 0 parameters** (evidence: `tensor_cuda/tests/test_eng10f3_diag.py:89-119`, `artifacts/eng10_f3/K2.json`, and mathematical range check):
  - All three parametrized tests (`test_fix5_findings.py:308`, `:319`, and `test_dlpack.py:1311`) use `[0.1, 5.5, 12.0]` (and the three unparametrized `_census` callers at `test_fix5_findings.py:330,335,343` use `0.0`):
    - `0.0` and `0.1` s: `due[0] = 5.0 > 0.1` -> always **0** lines.
    - `5.5` s: `due[0] = 5.0 < 5.5` (accepted `P_0 in [5.0, 5.4]`, latest `< 5.5`); `due[1] = 2 * P_0 in [10.0, 10.8]` (`[10.0, 11.0)` continuous) `> 5.5` -> always **1** line.
    - `12.0` s: `due[0] = 5.0 < 12.0`; `due[1] in [10.0, 10.8]` (latest accepted `P_1` is `11.2 < 11.3 < 12.0`, continuous `< 11.5 <= 12.0`); `due[2] = 2 * P_1 in [20.0, 22.4]` (even with `-0.15` abstract rounding, `>= 19.8 > 12.0`) -> always **2** lines.
  - Because every reachable due-time interval (including the `+0.5 s` lateness margin on lines before `callback_s`) lies strictly on one side of `callback_s` for all of `0.1`, `5.5`, and `12.0`, no parameter needed to move (`moved_parameters: []` in `artifacts/eng10_f3/EXPECTED_CHANGES.json`).
- **Compare each changed test at `745134a55` and `f8e6cf65d`. Is every other assertion kept or tightened? Name any that was removed, loosened or made unreachable.**
  **Every other assertion in every changed test file was kept unchanged or tightened; none was removed, loosened, or made unreachable** (evidence: `git diff 745134a55 f8e6cf65d -- tc_signal/tests/test_fix5_findings.py tensor_cuda/tests/test_dlpack.py tensor_cuda/tests/test_eng1.py tensor_cuda/tests/test_eng10_verdict_import.py`):
  - `tc_signal/tests/test_fix5_findings.py`: Every non-schedule assertion in `_census` (`res is not None`, `r.returncode == 0`, `_no_abort(r)`, `0 <= done < fin`, `after['calls'] == 1`, `after['done'] == 1`, `after['finalizing'] is False`, `releases_in_flight == 0`, `callbacks_in_flight == 0`, `release_admission_closed is True`, `exit_hook_calls == 1`, `lifecycle_lock_failures == 0`, and `lines == []` when `sleep_s < EXIT_DIAG_DEFAULT_S`) and every caller/test in the file is unchanged. Line 1's lower bound was tightened from `> 4.5` (`abs(a - 5.0) < 0.5`) to `>= 4.95` (`5.0` at one decimal).
  - `tensor_cuda/tests/test_dlpack.py`:
    - `assert after["shutdown_timeouts"] == 1 and after["shutdown_diagnostics"] == want, res` (`:1328`) and `assert lines == [] and after["shutdown_timeouts"] == 0 and after["shutdown_diagnostics"] == 0, (res, r.stderr)` (`:1331`) **remain intact**.
    - All other assertions in `test_fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit` (`knob_s == 5.0`, `in_flight == 1`, `deleter_done`, `deleter_calls`, `released`, `in_flight == 0`, `closing is True`, `shutdown_still_in_flight == 0`, `shutdown_in_flight_at_close == 1`, `finalizing is False`, `shutdown_wait_us >= (deleter_s - 1.0) * 1e6`, `"finished after" in r.stderr`, `"interpreter exit continues" in r.stderr`, `_assert_ordinary_exit(r)`) are unchanged.
    - Raising `_SUBPROC_TIMEOUT` from `60` to `120` (`:587`) made `assert "HOLD LIMIT" not in r.stderr` at `:1235`, `:2113`, and `:2663` **reachable** on a stuck hold (previously preempted by `TimeoutExpired` at `60` s).
  - `tensor_cuda/tests/test_eng1.py`: All existing assertions and tests are unchanged; `test_e6_snapshot_root_link` was added (`:922-942`).
  - `tensor_cuda/tests/test_eng10_verdict_import.py`: Tightened `test_import` (`:11-17`) to require and import all `eng10f2_*.py` and `eng10f3_*.py` scripts alongside `eng10_*.py` and `eng10f1_*.py`.

### 6. Mutants (`mG1` to `mG4`, `mH1` to `mH5`)

- **Does each of mG1 to mG4 and mH1 to mH5 model the defect it names?**
  **Yes** (evidence: `scripts/eng10f2_mutants.py:24-44`, `scripts/eng10f3_mutants.py:32-44`, `artifacts/eng10_f2/mutants/mG{1..4}.json`, `artifacts/eng10_f3/mutants/mH{1..5}_{fix5,dlpack}.json`):
  - `mG1` (`eng10_gpu_step.py:86`): removes `found = used(...); if found: refuse(...)`.
  - `mG2` (`test_dlpack.py:586`): sets `_SUBPROC_TIMEOUT = 60` (equal to `HOLD_LIMIT_S`).
  - `mG3` (`test_eng1.py:843`): removes `if os.path.islink(target): return {".": ["link", os.readlink(target)]}`, restoring `target.is_dir()` and `os.walk(target)` on a symlinked root.
  - `mG4` (`eng10_gpu_verdict.py:318`): removes the `try ... except (AttributeError, OSError, ValueError)` guard in `round_main`.
  - `mH1` (`test_fix5_findings.py:271`, `test_dlpack.py:1301`): restores the fixed-instant `[5.0, 10.0]` check (`abs(float(a) - b) < 0.5`) inside `_check_diag_lines` and returns early.
  - `mH2` (`test_fix5_findings.py:275`, `test_dlpack.py:1305`): removes `assert line >= due[n] - rounding`.
  - `mH3` (`test_fix5_findings.py:276`, `test_dlpack.py:1306`): removes `assert line < due[n] + Decimal('0.5')`.
  - `mH4` (`test_fix5_findings.py:272`, `test_dlpack.py:1302`): replaces `2 * line` with `line + 5` (additive schedule from the first delay alone).
  - `mH5` (`test_fix5_findings.py:278`, `test_dlpack.py:1308`): removes `assert len(lines) == want`.
- **Is each one killed for that reason, and not by an unrelated crash or setup error?**
  **Yes** (evidence: `artifacts/eng10_f2/MUTANTS.json`, `artifacts/eng10_f3/MUTANTS.json`, and individual `mutants/*.json` receipts):
  - `eng10f3_mutants.py` runs unmutated controls `none_fix5` and `none_dlpack` first (`rc == 0`, 42 passed, 0 failed) and verifies for every mutant that `rc == 1`, the L41 stderr marker `ENG10F3_MUTANT_LINE <id>` ran (`10` to `28` times), only rows of the mutated file failed (`all(f"[{key}-" in f for f in failed)`), and the expected killing assertion message (`"failed, want passed"` for `mH1` on `f2_r2`; `"passed, want failed"` for `mH2` on `early_first`, `mH3` on `first_due_plus_0.6` and `second_due_plus_0.6`, `mH4` on `below_twice_first`, and `mH5` on `missing_second` and `extra_third`) appeared in stdout.
  - `eng10f2_mutants.py` verifies `rc == 1`, the L41 stderr marker `ENG10F2_MUTANT_LINE <id>`, the exact killing test ID in `FAILED`, and the defect-specific failure string in stdout:
    - `mG1`: `test_step_refuses_a_used_ticket[launch]` failed with `'rc': 0` (proving the stale ticket was actually accepted, not rejected by marker noise on stderr).
    - `mG2`: `test_stuck_dlpack_hold_reports_its_limit` failed after `61.34` s with `AssertionError: TimeoutExpired in place of HOLD LIMIT`.
    - `mG3`: `test_e6_snapshot_root_link[outside_dir]` failed with `AssertionError: E6 followed a root link`.
    - `mG4`: `test_round_verdict_records_a_malformed_receipt[f2-truncated]` failed with `JSONDecodeError` and no check file written (`2 passed` on the `list` rows that `evaluate` catches).

### 7. The Staged F3 GPU Lines (`scripts/eng10_gpu_line.py`, `eng10_suite.py`, `eng10_gpu_verdict.py`, `artifacts/eng10_f3/GPU_LINES.json`)

- **Do the eight lines run the changed IDs and the terrain-parent pair on the builds the order names?**
  **Yes** (evidence: `artifacts/eng10_f3/GPU_LINES.json`, `artifacts/eng10_f3/SUITE_EXPORT_E.json`, `artifacts/eng10_f3/HOST_PROOF.json`, `scripts/eng10_gpu_line.py:24-61,72-73`, `scripts/eng10_suite.py:60-76,124-182`).
  - Sealed module sha256s in `GPU_LINES.json:6-10` match the order verbatim:
    - `B`: `b6785332d118d45f9b10b4fa4cb33116e7bab9910672a164b917e2686382553b` (run from `/tmp/eng10_run/suite_B`);
    - `E`: `faafc5fc28bf94723e45ab55237987332d000418e724d6fe10e04537b0899918` (placed in `/mnt/ForgeRealm/tmp/eng10f3/suite_E_f3`);
    - `S`: `b86f2807f3bf92b31d1afe61e77f316df3dc0d811ccf35d34f1f422f454d4ad2` (placed in `/mnt/ForgeRealm/tmp/eng10f3/suite_E_f3` and `/tmp/eng10_run/suite_B`).
  - The 8 lines (`--min 540 --max 600 --margin 60`, inner `timeout 520s`, `nice -n 19`, verdict `python3 -B -P scripts/eng10_gpu_verdict.py f3`) cover:
    - `f3_g7_B_terrain_parent` (arm `B`, `tensor_cuda/tests/test_eng1.py`, 146 IDs) and `f3_g7_E_terrain_parent` (arm `E`, `tensor_cuda/tests/test_eng1.py`, 155 IDs, including all F1/F2 `test_e6_snapshot*` additions);
    - `f3_E_signal2_r1` and `f3_E_signal2_r2` (arm `E` + `S`, `tc_signal/tests/test_fix5_findings.py` and `test_fix6_findings.py`, 90 IDs, including all changed `_census` tests);
    - `f3_E_signal3_r1` and `f3_E_signal3_r2` (arm `E` + `S`, `tc_signal/tests/test_fix7_findings.py`, 75 IDs);
    - `f3_E_dlpack_r1` and `f3_E_dlpack_r2` (arm `E`, `tensor_cuda/tests/test_dlpack.py`, 257 IDs, including the changed `test_fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit[0.1|5.5|12.0]`).
- **Can the `f3` verdict pass when any line's receipt is missing or partial?**
  **No** (evidence: `scripts/eng10_gpu_verdict.py:173-194,226-285,313-348` + `artifacts/eng10_f3/VERDICT_FIXTURES.json`).
  - `f3_main()` calls `round_main("f3_")`, which requires every line in `lines.round_specs("f3_")` to evaluate to `"COMPLETE"` (`evaluate` checks non-null receipt, `line`, `gate`, `plan_sha256`, `lease_checked is True`, `complete is True`, no `first_unmet`, `peak_host_bytes > 0`, `preflight`, exact module sha256s, worker `rc == 0`, and `suite_check` completeness/non-empty selection/zero missing or duplicate IDs).
  - Any missing or non-`COMPLETE` line leaves `set(lines.round_specs("f3_")) - payloads.keys()` non-empty, causing `round_verdict` (`:270-272`) to return `verdict="INVALID"`, `ok = False`, and exit code `1`. Any partial `ids` map fails `suite_check` or `round_verdict`'s full ID comparison against `f1_reference()` / `suite_pair`.

### 8. New Defects Anywhere in the Diff

Checked all 18 changed/new files (`1521` insertions, `132` deletions) across the six defect classes:
- **Wrong result:** None on active suite paths. Outside active suite inputs, three MINOR boundary/subpath defects exist and are filed as **F1** (`_check_diag_lines` `Decimal < float` comparison at `10.4` / `10.8`), **F2** (`_census` / `test_fix3_v301...` outer `want` vs `_check_diag_lines` at `5.0`, `10.0`, `>= 20.0`), and **F3** (`e6_snapshot` walking `target` through a symlinked `outer` root when `outer != target`).
- **Hang:** None. Every `subprocess.run` added or modified in tests and scripts carries an explicit `timeout` (`30` s to `1660` s); `ec.floor` bounds resource waits to `21` attempts (`20` x `60` s); `hold` keeps its `60` s `HOLD_LIMIT_S` bound under a `120` s `_SUBPROC_TIMEOUT`.
- **Race:** None. `eng10_gpu_step.py:101-104` backs up `used()`'s pre-check with an atomic `"x"` creation of `lease_started.json` catching `FileExistsError`; mutant and fixture runs isolate `TMPDIR` and `basetemp` per invocation.
- **Hidden failure:** None. `round_main` records caught receipt errors as `INVALID` and returns `1`; `seal_verdict` raises `Invalid` if an existing verdict disagrees; K1–K4 validators recompute row summaries from raw `junit.xml` properties and refuse disagrees (`VERDICT_FIXTURES.json`).
- **A test that can no longer fail:** None. All 4 F2 mutants (`mG1`–`mG4`) and all 10 F3 file-mutant pairs (`mH1`–`mH5` x `{fix5, dlpack}`) fail on their targeted assertions with L41 reached-line markers verified.
- **Changed behaviour outside the rulings:** None. `eng10_common.py:floor(..., art=ART)` defaults to `ART` so ENG10 callers are unchanged while F2/F3 callers write `STOPPED.json` inside their own writable `artifacts/eng10_f{2,3}/` directory; `round_export` unpacks and removes only its temporary tar directory under `/mnt/ForgeRealm/tmp/eng10f{2,3}/` as ordered.

---

## Operand Census (Worktree Grep)

1. **Readers of the launcher ticket (`lead_ticket`, `ENG10_PREFLIGHT`, `preflight.json`):**
   - `scripts/eng10_gpu_step.py:64,74-89,93` (`refuse`, `lead_ticket`, `main`)
   - `scripts/eng10_gpu_line.py:236,238` (`run` writes `home / "preflight.json"` and exports `ENG10_PREFLIGHT`)
   - `scripts/eng10f1_stage.py:283-304` (`end_to_end` fixture harness)
   - `scripts/eng10f2_stage.py:108` (`refused` K1 validator)
   - `scripts/eng10f1_mutants.py:31-32` (`mF2` anchor)
   - `tensor_cuda/tests/test_eng10f1_tools.py:28-31,40,56-58` (F1 ticket tests)
   - `tensor_cuda/tests/test_eng10f2_tools.py:45,60,72` (F2 used/fresh ticket tests)
2. **Readers of `HOLD_LIMIT_S` and `_SUBPROC_TIMEOUT` / subprocess timeouts in `tensor_cuda/tests/test_dlpack.py`:**
   - `tensor_cuda/tests/test_dlpack.py:587` (`_SUBPROC_TIMEOUT = 120`), read by 26 `subprocess.run(..., timeout=_SUBPROC_TIMEOUT)` calls at `:784,894,901,1042,1108,1233,1559,1566,1747,1804,1974,1981,2112,2357,2469,2494,2659,2773,2877,2924,2937,2979,3011,3069,3151,3184` (of which `:1233`, `:2112`, `:2659` run the three `_HOLD` scripts `_FIX2_N5_SCRIPT` at `:1138`, `_FIX5_CORE_HOOK_THREAD_SCRIPT` at `:2062`, and `_FIX7_CORE_EXIT_SCRIPT` at `:2528`)
   - `tensor_cuda/tests/test_dlpack.py:597,615` (`HOLD_LIMIT_S = 60` interpolated into `_HOLD`), checked by `assert "HOLD LIMIT" not in r.stderr` at `:1235,2113,2663`
   - `tensor_cuda/tests/test_eng10f2_tools.py:126,128,131-161` (`test_stuck_dlpack_hold_reports_its_limit`, `held_runs`, `test_dlpack_held_timeouts_outlast_the_hold`)
   - `scripts/eng10f2_mutants.py:27` (`mG2` mutant)
3. **Readers of `_e6_files` and `e6_snapshot`:**
   - `tensor_cuda/tests/test_eng1.py:839,865-868` (definitions), `:877,879` (`test_e6_snapshot_same_size`), `:903-904` (`test_e6_snapshot_links_unchanged`), `:915,917` (`test_e6_snapshot_sees_link_change`), `:932,935,937` (`test_e6_snapshot_root_link`), `:949,954` (`test_e6_terrain_writes_nothing`)
   - `scripts/eng10_cpu.py:15`, `scripts/eng10f1_stage.py:29,156`, `scripts/eng10f2_stage.py:29,130,158` (node-ID references and K3 validators)
   - `scripts/eng10f1_mutants.py:40,49-53` (`mF3a`, `mF3b`), `scripts/eng10f2_mutants.py:43` (`mG3`)
4. **Readers of each verdict's check/verdict file (`GPU_CHECK_*.json`, `GPU_VERDICT.json`, `seal_verdict`):**
   - `scripts/eng10_gpu_verdict.py:293-298` (`seal_verdict` writes or reads and compares existing `target`), `:334-335` (`round_main` for `f1`, `f2`, `f3`), `:373-376` (`main` for base ENG10)
   - `tensor_cuda/tests/test_eng10f2_tools.py:185-186,205,213-218` (`round_verdict` fixture globbing `GPU_[CV]*.json` and testing `GPU_VERDICT.json` re-run comparison)
   - `scripts/eng10f2_stage.py:136,180-200` (K4 row validator and `verdict_rows` handmade fixture runner)
5. **Readers of the new diagnostic-line checks (`_check_diag_lines`, `_census`, `_DIAG_RE`, `test_fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit`):**
   - `tc_signal/tests/test_fix5_findings.py:68` (`_DIAG_RE`), `:270` (`_check_diag_lines`), `:281,296,300` (`_census`), `:310,321,330,335,343` (5 `_census` test callers)
   - `tensor_cuda/tests/test_dlpack.py:1284` (`_DIAG_RE`), `:1300` (`_check_diag_lines`), `:1312,1325,1327` (`test_fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit`), `:1342` (`test_fix3_v301_idle_exit_does_not_wait`)
   - `tensor_cuda/tests/test_eng10f3_diag.py:52,67,75,90,108` (`fix5_case`, `dlpack_case`, `test_diag_check`, `cases`, `test_line_count_is_fixed_under_the_bound`)
   - `scripts/eng10f3_exit_lines.py:45,47` (K3 CPU no-device lateness runner)
   - `scripts/eng10f3_mutants.py:16-40` (`mH1`–`mH5` mutant definitions)
   - `scripts/eng10f3_k0.py:14-21,52-65` (K0 census script)

---

## Commands Run and Outputs

Every command ran with `TMPDIR=/tmp/eng10rev3_scratch`, `CUDA_VISIBLE_DEVICES=99`, `timeout` (<= 180 s), and `nice -n 19`. The L58 `CUDA_VISIBLE_DEVICES` census was taken in Command 1 before any test ran, and no file with a hit was executed as a pytest target (`test_eng1.py` has 0 hits; `test_eng10_verdict_import.py`, `test_eng10f2_tools.py`, and `test_eng10f3_diag.py` each have 0 hits).

### Command 1 — Scratch setup, diff capture, native schedule grep, L58 `CUDA_VISIBLE_DEVICES` census (rc `0`)

```text
mkdir -p /tmp/eng10rev3_scratch && TMPDIR=/tmp/eng10rev3_scratch CUDA_VISIBLE_DEVICES=99 timeout 120s nice -n 19 bash -c '
set -euo pipefail
cd /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10
git rev-parse HEAD
git diff --name-status 745134a55 f8e6cf65d
git diff --stat 745134a55 f8e6cf65d -- scripts tensor_cuda tc_signal tests
git diff 745134a55 f8e6cf65d -- scripts tensor_cuda tc_signal tests > /tmp/eng10rev3_scratch/code.diff
wc -l /tmp/eng10rev3_scratch/code.diff
grep -rn -E "doubled|waiting for|still in flight|next_diag|diag" tc_signal/src/dlpack_operand.h tc_signal/src/dlpack_operand.cpp tensor_cuda/src/bindings.cpp || true
grep -rn "CUDA_VISIBLE_DEVICES" tc_signal/tests tensor_cuda/tests scripts || true
'
```

Key output summary (exit code `0`):
- `HEAD`: `59a4c96917231ab909a008c957f20fa059446851`
- Code diff stat (`745134a55..f8e6cf65d -- scripts tensor_cuda tc_signal tests`): `18 files changed, 1521 insertions(+), 132 deletions(-)`, `2198` diff lines saved to `/tmp/eng10rev3_scratch/code.diff`.
- Native schedule sites located at `tc_signal/src/dlpack_operand.h:241-242,260`, `tc_signal/src/dlpack_operand.cpp:276-328,1137-1158`, `tensor_cuda/src/bindings.cpp:827-828,990-992,1049-1054,1095-1111`.
- L58 `CUDA_VISIBLE_DEVICES` census in `tc_signal/tests` and `tensor_cuda/tests`: hits only in `tc_signal/tests/{bwd_r2_support/cases.py,bwd_r3_support/cases.py,test_fix2_findings.py,test_fix3_findings.py,test_fix5_findings.py,test_fix6_findings.py,test_fix7_findings.py,test_fix8_findings.py,test_bwdf1_hardening.py,test_bwd_r2_paths.py}` and `tensor_cuda/tests/{test_apa_p1f1_cpu.py,test_bwdf1_zero_extent.py,test_dlpack.py,test_eng3_host.py,test_eng4_matmul.py,test_eng8a_gpu.py}`; `0` hits in `test_eng1.py`, `test_eng10_verdict_import.py`, `test_eng10f1_tools.py`, `test_eng10f2_tools.py`, `test_eng10f3_diag.py`.

### Command 2 — `f8e6cf65d..HEAD` check and operand censuses 1 & 5 (rc `0`)

```text
TMPDIR=/tmp/eng10rev3_scratch CUDA_VISIBLE_DEVICES=99 timeout 120s nice -n 19 bash -c '
set -euo pipefail
cd /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10
git diff --name-status f8e6cf65d HEAD
grep -rn -E "lead_ticket|ENG10_PREFLIGHT|preflight\.json" scripts tensor_cuda/tests tc_signal/tests tests || true
grep -rn -E "HOLD_LIMIT_S|_HOLD\b|hold\(|_SUBPROC_TIMEOUT|subprocess\.|timeout=" tensor_cuda/tests/test_dlpack.py scripts tensor_cuda/tests/test_eng10* || true
grep -rn -E "_e6_files|e6_snapshot" scripts tensor_cuda/tests tc_signal/tests tests || true
grep -rn -E "GPU_CHECK_|GPU_VERDICT\.json|seal_verdict" scripts tensor_cuda/tests tc_signal/tests tests || true
grep -rn -E "_check_diag_lines|_DIAG_RE|_census\(|test_fix3_v301_admitted_release_finishes_before_finalization_ordinary_exit" scripts tensor_cuda/tests tc_signal/tests tests || true
'
```

Key output summary (exit code `0`):
- `f8e6cf65d..HEAD` contains only `artifacts/eng10_f3/GPU_VERDICT.json`, `artifacts/eng10_f3/gpu/*/RESULT.json`, `artifacts/eng10_f3/lead_run/*`, and `orders/ENG10_REV3_GEMINI.md` (no code or test changes after `f8e6cf65d`).

### Command 3 — Targeted operand censuses 2, 3, and 4 without older-round `subprocess.` noise (rc `0`)

```text
TMPDIR=/tmp/eng10rev3_scratch CUDA_VISIBLE_DEVICES=99 timeout 60s nice -n 19 bash -c '
set -euo pipefail
cd /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10
grep -rn -E "HOLD_LIMIT_S|_HOLD\b|hold\(|_SUBPROC_TIMEOUT|subprocess\.|timeout=" tensor_cuda/tests/test_dlpack.py scripts/eng10* tensor_cuda/tests/test_eng10* || true
grep -rn -E "_e6_files|e6_snapshot" scripts tensor_cuda/tests tc_signal/tests tests || true
grep -rn -E "GPU_CHECK_|GPU_VERDICT\.json|seal_verdict" scripts tensor_cuda/tests tc_signal/tests tests || true
'
```

Key output summary (exit code `0`): full line-by-line censuses recorded under **Operand Census** above.

### Command 4 — Hold-timeout pair verification across `tc_signal` and `tensor_cuda` and exported `.so` check (rc `0`)

```text
TMPDIR=/tmp/eng10rev3_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 timeout 120s nice -n 19 bash -c '
set -euo pipefail
cd /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10
grep -rn -E "HOLD_LIMIT_S|SUBPROC_TIMEOUT|timeout=" tc_signal/tests/test_fix5_findings.py tc_signal/tests/test_fix6_findings.py tc_signal/tests/test_fix7_findings.py tensor_cuda/tests/test_dlpack.py || true
ls -la tensor_cuda/tensor_cuda/*.so tc_signal/tc_signal/*.so 2>/dev/null || echo "No .so in worktree (uses exported suite_E_f3)"
ls -la /mnt/ForgeRealm/tmp/eng10f3/suite_E_f3/tensor_cuda/tensor_cuda/*.so /mnt/ForgeRealm/tmp/eng10f3/suite_E_f3/tc_signal/tc_signal/*.so
'
```

Key output summary (exit code `0`):
- `test_fix5_findings.py`, `test_fix6_findings.py`, `test_fix7_findings.py`, and `test_dlpack.py` all pair `HOLD_LIMIT_S = 60` with `SUBPROC_TIMEOUT = 120` (or `timeout=300` on compiler builds).
- No `.so` sits in the live worktree; exported E and S binaries are present under `/mnt/ForgeRealm/tmp/eng10f3/suite_E_f3/`.

### Command 5 — Scratch boundary/symlink probes and first batch of single CPU pytest node IDs (rc `4` on `test_eng1.py` collection before adding `$EXP/tensor_cuda/tensor_cuda` to `PYTHONPATH`)

```text
TMPDIR=/tmp/eng10rev3_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 timeout 180s nice -n 19 bash -c '
set -euo pipefail
cd /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10
EXP=/mnt/ForgeRealm/tmp/eng10f3/suite_E_f3
export PYTHONPATH="$EXP/tensor_cuda:$EXP/tc_signal:$PWD/scripts"
python3 -B /tmp/eng10rev3_scratch/probe_boundaries.py
for node in \
  "tensor_cuda/tests/test_eng10_verdict_import.py::test_import" \
  "tensor_cuda/tests/test_eng10f2_tools.py::test_step_refuses_a_used_ticket[launch]" \
  "tensor_cuda/tests/test_eng10f2_tools.py::test_step_accepts_a_fresh_ticket" \
  "tensor_cuda/tests/test_eng10f2_tools.py::test_dlpack_held_timeouts_outlast_the_hold" \
  "tensor_cuda/tests/test_eng10f2_tools.py::test_round_verdict_records_a_malformed_receipt[f3-truncated]" \
  "tensor_cuda/tests/test_eng10f2_tools.py::test_round_verdict_compares_with_an_existing_verdict[f3]" \
  "tensor_cuda/tests/test_eng1.py::test_e6_snapshot_root_link[outside_dir]" ...
do
  python3 -B -m pytest -q -p no:cacheprovider --basetemp="/tmp/eng10rev3_scratch/bt_$(echo "$node" | tr "/:[]" "____")" "$node"
done
'
```

Verbatim probe and test output (exit code `4` at `test_eng1.py` because `test_eng1.py` prepends worktree `tensor_cuda/` to `sys.path`, requiring `$EXP/tensor_cuda/tensor_cuda` on `PYTHONPATH` for `import _tensor_cuda as _C`):

```text
=== PROBE 1: _check_diag_lines at due == callback_s and callback_s < 5.0 ===
printed=[]                 cb=4.99  allowed=True  fix5=PASS (None) | dlpack=PASS (None) | due=['5.0']
printed=['5.0']            cb=4.99  allowed=False fix5=FAIL (1 diagnostic lines, 0 due before 4.99 s) | dlpack=FAIL (1 diagnostic lines, 0 due before 4.99 s) | due=['5.0', '10.0']
printed=[]                 cb=5.0   allowed=True  fix5=PASS (None) | dlpack=PASS (None) | due=['5.0']
printed=['5.0']            cb=5.0   allowed=False fix5=FAIL (1 diagnostic lines, 0 due before 5.0 s) | dlpack=FAIL (1 diagnostic lines, 0 due before 5.0 s) | due=['5.0', '10.0']
printed=['5.0']            cb=10.0  allowed=True  fix5=PASS (None) | dlpack=PASS (None) | due=['5.0', '10.0']
printed=['5.0', '10.0']    cb=10.0  allowed=False fix5=FAIL (2 diagnostic lines, 1 due before 10.0 s) | dlpack=FAIL (2 diagnostic lines, 1 due before 10.0 s) | due=['5.0', '10.0', '20.0']
printed=['5.1']            cb=10.2  allowed=True  fix5=PASS (None) | dlpack=PASS (None) | due=['5.0', '10.2']
printed=['5.2']            cb=10.4  allowed=True  fix5=FAIL (1 diagnostic lines, 2 due before 10.4 s) | dlpack=FAIL (1 diagnostic lines, 2 due before 10.4 s) | due=['5.0', '10.4']
printed=['5.2', '10.4']    cb=10.4  allowed=False fix5=PASS (None) | dlpack=PASS (None) | due=['5.0', '10.4', '20.8']
printed=['5.3']            cb=10.6  allowed=True  fix5=PASS (None) | dlpack=PASS (None) | due=['5.0', '10.6']
printed=['5.4']            cb=10.8  allowed=True  fix5=FAIL (1 diagnostic lines, 2 due before 10.8 s) | dlpack=FAIL (1 diagnostic lines, 2 due before 10.8 s) | due=['5.0', '10.8']
printed=['5.4', '10.8']    cb=10.8  allowed=False fix5=PASS (None) | dlpack=PASS (None) | due=['5.0', '10.8', '21.6']
=== PROBE 2: _census and test_fix3_v301 outer want vs _check_diag_lines at 4.99, 5.0, 10.0 ===
cb=4.99  printed=[]                 | fix5(args=[(4.99, 0)])->PASS | dlpack(diag_cnt=0, args=[(4.99, 0)])->PASS
cb=5.0   printed=['5.0']            | fix5(args=[(5.0, 1)])->FAIL: 1 diagnostic lines, 0 due before 5.0 s | dlpack(diag_cnt=1, args=[(5.0, 1)])->FAIL: ...
cb=10.0  printed=['5.0']            | fix5(args=[(10.0, 2)])->PASS | dlpack(diag_cnt=1, args=[(10.0, 2)])->FAIL: ...
cb=10.0  printed=['5.0', '10.0']    | fix5(args=[(10.0, 2)])->FAIL: 2 diagnostic lines, 1 due before 10.0 s | dlpack(diag_cnt=2, args=[(10.0, 2)])->FAIL: 2 diagnostic lines, 1 due before 10.0 s
cb=10.8  printed=['5.4']            | fix5(args=[(10.8, 2)])->FAIL: 1 diagnostic lines, 2 due before 10.8 s | dlpack(diag_cnt=1, args=[(10.8, 2)])->FAIL: 1 diagnostic lines, 2 due before 10.8 s
cb=10.8  printed=['5.4', '10.8']    | fix5(args=[(10.8, 2)])->PASS | dlpack(diag_cnt=2, args=[(10.8, 2)])->PASS
=== PROBE 3: e6_snapshot when outer root 'artifacts' is a symlink ===
e6_snapshot(tmp/'artifacts'): {"target": "artifacts", "ordered": {".": ["link", "TMP/other"]}, "uall": ["."], "stat": {".": ["link", "TMP/other"]}}
e6_snapshot(tmp/'artifacts/eng1/sub'): {"target": "artifacts/eng1/sub", "ordered": {".": ["link", "TMP/other"]}, "uall": ["outside.bin"], "stat": {"outside.bin": [4, "360f84035942243c6a36537ae2f8673485e6c04455a0a85a0db19690f2541480"]}}
--- NODE: tensor_cuda/tests/test_eng10_verdict_import.py::test_import ---
1 passed in 0.45s
--- NODE: tensor_cuda/tests/test_eng10f2_tools.py::test_step_refuses_a_used_ticket[launch] ---
1 passed in 0.18s
--- NODE: tensor_cuda/tests/test_eng10f2_tools.py::test_step_accepts_a_fresh_ticket ---
1 passed in 0.37s
--- NODE: tensor_cuda/tests/test_eng10f2_tools.py::test_dlpack_held_timeouts_outlast_the_hold ---
1 passed in 0.15s
--- NODE: tensor_cuda/tests/test_eng10f2_tools.py::test_round_verdict_records_a_malformed_receipt[f3-truncated] ---
1 passed in 0.15s
--- NODE: tensor_cuda/tests/test_eng10f2_tools.py::test_round_verdict_compares_with_an_existing_verdict[f3] ---
1 passed in 0.12s
```

### Command 6 — Remaining five single CPU pytest node IDs with exported `.so` directory on `PYTHONPATH` and clean-tree check (rc `0`)

```text
TMPDIR=/tmp/eng10rev3_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 timeout 180s nice -n 19 bash -c '
set -euo pipefail
cd /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10
EXP=/mnt/ForgeRealm/tmp/eng10f3/suite_E_f3
export PYTHONPATH="$EXP/tensor_cuda/tensor_cuda:$EXP/tc_signal/tc_signal:$EXP/tensor_cuda:$EXP/tc_signal:$PWD/scripts"
for node in \
  "tensor_cuda/tests/test_eng1.py::test_e6_snapshot_root_link[outside_dir]" \
  "tensor_cuda/tests/test_eng10f3_diag.py::test_diag_check[fix5-f2_r2]" \
  "tensor_cuda/tests/test_eng10f3_diag.py::test_diag_check[dlpack-f2_r2]" \
  "tensor_cuda/tests/test_eng10f3_diag.py::test_line_count_is_fixed_under_the_bound[fix5]" \
  "tensor_cuda/tests/test_eng10f3_diag.py::test_line_count_is_fixed_under_the_bound[dlpack]"
do
  echo "--- NODE: $node ---"
  python3 -B -m pytest -q -p no:cacheprovider --basetemp="/tmp/eng10rev3_scratch/bt2_$(echo "$node" | tr "/:[]" "____")" "$node"
done
echo "=== GIT STATUS ==="
git --no-optional-locks status --porcelain
'
```

Verbatim output (exit code `0`):

```text
--- NODE: tensor_cuda/tests/test_eng1.py::test_e6_snapshot_root_link[outside_dir] ---
1 passed in 0.47s
--- NODE: tensor_cuda/tests/test_eng10f3_diag.py::test_diag_check[fix5-f2_r2] ---
1 passed in 2.15s
--- NODE: tensor_cuda/tests/test_eng10f3_diag.py::test_diag_check[dlpack-f2_r2] ---
1 passed in 2.10s
--- NODE: tensor_cuda/tests/test_eng10f3_diag.py::test_line_count_is_fixed_under_the_bound[fix5] ---
1 passed in 2.10s
--- NODE: tensor_cuda/tests/test_eng10f3_diag.py::test_line_count_is_fixed_under_the_bound[dlpack] ---
1 passed in 2.38s
=== GIT STATUS ===
```

*(Note: `test_stuck_dlpack_hold_reports_its_limit` (~62 s real hold wait) and GPU/CUDA-device tests were not re-run live; `test_stuck_dlpack_hold_reports_its_limit` was verified by code inspection plus `artifacts/eng10_f2/K2.json` and `artifacts/eng10_f2/mutants/mG2.json`, and GPU tests are forbidden by the no-GPU constraint of this review.)*

### Command 7 — Post-write scope and public-redaction audit (rc `0`)

Verified `git --no-optional-locks status --porcelain` shows only `artifacts/eng10_rev3/` and neither `REPORT.md` nor `findings.json` contains unredacted `$HOME` strings.

---

## Scratch Retained Under No-Deletes Policy

- `/tmp/eng10rev3_scratch/code.diff`
- `/tmp/eng10rev3_scratch/probe_boundaries.py`
- `/tmp/eng10rev3_scratch/bt_*` and `/tmp/eng10rev3_scratch/bt2_*` (pytest `--basetemp` directories)

---

## Files Read

- `/mnt/Shared/HOUSE_RULES.md`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/AGENTS.md`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/orders/ENG10_F2_FIX_ROUND.md`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/orders/ENG10_F3_FIX_ROUND.md`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_rev2/findings.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/tc_signal/src/dlpack_operand.h`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/tc_signal/src/dlpack_operand.cpp`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/tensor_cuda/src/bindings.cpp`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/scripts/eng10_common.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/scripts/eng10_gpu_line.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/scripts/eng10_gpu_step.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/scripts/eng10_gpu_verdict.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/scripts/eng10_suite.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/scripts/eng10f1_mutants.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/scripts/eng10f1_stage.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/scripts/eng10f2_mutants.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/scripts/eng10f2_stage.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/scripts/eng10f3_exit_lines.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/scripts/eng10f3_k0.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/scripts/eng10f3_mutants.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/scripts/eng10f3_stage.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/tc_signal/tests/test_fix5_findings.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/tensor_cuda/tests/test_dlpack.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/tensor_cuda/tests/test_eng1.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/tensor_cuda/tests/test_eng10_verdict_import.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/tensor_cuda/tests/test_eng10f1_tools.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/tensor_cuda/tests/test_eng10f2_tools.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/tensor_cuda/tests/test_eng10f3_diag.py`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f2/K0.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f2/K1.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f2/K2.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f2/K3.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f2/K4.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f2/K5.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f2/K6.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f2/K7.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f2/MUTANTS.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f2/mutants/mG1.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f2/mutants/mG2.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f2/mutants/mG3.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f2/mutants/mG4.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/K0.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/K1.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/K2.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/K3.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/K4.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/K5.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/K6.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/MUTANTS.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/VERDICT_FIXTURES.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/GPU_LINES.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/EXPECTED_CHANGES.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/SUITE_EXPORT_E.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/HOST_PROOF.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/LEASE_SIDE.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/NAME_CHECK.txt`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/mutants/mH1_fix5.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/mutants/mH1_dlpack.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/mutants/mH2_fix5.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/mutants/mH2_dlpack.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/mutants/mH3_fix5.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/mutants/mH3_dlpack.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/mutants/mH4_fix5.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/mutants/mH4_dlpack.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/mutants/mH5_fix5.json`
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng10/artifacts/eng10_f3/mutants/mH5_dlpack.json`

*(Excluded files not read: `artifacts/eng10_f2/REPORT.md`, `artifacts/eng10_f3/REPORT.md`, `CHANGELOG.md`, `logs/`, and commit messages.)*

---

## Prior art

Read-only review; no algorithm, selection rule, data structure, proof technique, or optimization was implemented or proposed by this seat (`no prior art known to me` beyond standard IEEE 754 binary64-to-decimal rounding semantics and POSIX `lstat(2)`/`path_resolution(7)` pathname traversal analyzed in Findings F1–F3).
