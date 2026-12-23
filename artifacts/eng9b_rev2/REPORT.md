# ENG9B-REV2: Narrow Confirm Review of ENG9B-F1 (`afc32d6ab..d95500a93`)

**Verdict: CONFIRM / ACCEPT (0 BLOCKING, 0 MAJOR, 0 MINOR, 0 NIT; all five ENG9B-REV1 findings FIXED as ruled).**

- **Scope:** Narrow confirm of `git diff afc32d6ab d95500a93 -- tc_signal tensor_cuda/tests artifacts/tx3_f1` against rulings R-B1 through R-B5 (`orders/ENG9B_F1_REV1_FIXES.md`) and Amendment A1 (`orders/ENG9B_F1_A1_AMENDMENT.md`, A1-1 through A1-8). Does not re-review ENG9-B outside the fix diff, does not run GPU gates (GBF8 staged for the lead), and did not read the excluded reasoning/log files (`artifacts/eng9b_f1/REPORT.md`, `REPORT_r1_STOP.md`, `LEDGER*`, `CHANGELOG.md`, `logs/`).
- **Modules verified on CPU (`CUDA_VISIBLE_DEVICES=99`, loaded from `/tmp/eng9brev2_scratch/pkgs/`):**
  - `tc_signal` Build SB: `fdfb32da61d400ddac65f60b386754ef51a8ab3c415e15027c0bb778ff3e8395`
  - `tc_signal` Build SE: `7282da048ce56812f33c4a07d41ad9d9fba96ed914d53f6b2bcb7b8cf774c566`
  - `tc_signal` Build SF: `b8f395878d7474ddeedc5bf79a64f7450ec31b4e5d0a55096453bd788fe14c09` (all 5 packaged `.py` files verified byte-identical to `d95500a93:tc_signal/tc_signal/`)
  - `tensor_cuda` Engine E: `2c362061f9928f070d45136a2a498d1cd52f77b503baef9b10da823ecefffa7a`

---

## REV1 Finding Status Summary

| Finding | Severity (REV1) | Ruling | Status | Evidence |
|---|---|---|---|---|
| `ENG9B-REV1-F01` | MAJOR | R-B1, A1-3 | **FIXED** | `tc_signal/src/dlpack_operand.cpp:2111-2120, 2180-2227`; `tc_signal/src/dlpack_operand.h:235-236`; `tc_signal/src/bindings.cpp:503, 752-771`; `tc_signal/tc_signal/__init__.py:246-254, 321, 337`. Re-run of `p2a_daemon` and `p2b_reentrant` on SF (`artifacts/eng9b_rev2/probes/rev1_probes_SF.json`) and barrier-ordered daemon checks (`artifacts/eng9b_rev2/probes/rev2_new_defects.json`): public `tc_signal.synchronize()` raises `RuntimeError` naming `cudaErrorNoDevice` in every state while the exit runner's own release stays quiet. |
| `ENG9B-REV1-F02` | MINOR | R-B2 | **FIXED** | `tc_signal/src/bindings.cpp:468-477`. Re-run of `slot_clobber_witness` and `p3b_slot_dirty` on SF (`artifacts/eng9b_rev2/probes/rev1_probes_SF.json`) plus `cudaDriverGetVersion` (`v=0` vs `v=12060`) truth-table probes (`artifacts/eng9b_rev2/probes/rev2_new_defects.json`): pre-existing non-absent-device errors (`before` not in `{0, 100, 35}`) return `cudaSuccess` before `cudaGetDeviceCount` and are reported at exit; with `before == cudaSuccess`, `cudaGetLastError()` consumes the probe's error on the sole reachable return path (`slot_before=0 -> slot_after=0`). |
| `ENG9B-REV1-F03` | MINOR | R-B3 | **FIXED** | `tc_signal/src/bindings.cpp:690, 719, 736, 772-779`; `tc_signal/src/lstm_bindings.cpp:281`; `tc_signal/src/dlpack_operand.cpp:1871, 1878, 2183`; `tc_signal/tc_signal/_conv_backward.py:129`; `artifacts/eng9b_f1/DEVICE_ROUTES.json`; `artifacts/eng9b_f1/GBF3.json`. Source audit of all 36 `_tc_signal` bindings and all 5 Python modules confirms every device route marks `g_device_requested = true` before its first CUDA runtime, driver, or cuBLAS call. Re-run of `p3a_entries` and `p3c_conv_bwd` on SF (`artifacts/eng9b_rev2/probes/rev1_probes_SF.json`) confirms loud exit on all 5 routes. |
| `ENG9B-REV1-F04` | NIT | R-B4, A1-1, A1-2 | **FIXED** | `artifacts/tx3_f1/INT4_CONTRACT.md` (`sha256: e6bc428730fbc556946b7cb383d843216f048ab6abdf7be2dd4c26c08df7524f`), `tensor_cuda/tests/test_int4_reference_cpu.py` (`sha256: d8c1304a37dbb38ded444f5acc698eb217aed0d84a5767d4029cc30395bc44a4`), and `tensor_cuda/tests/int4_cases.py` (`sha256: 934e01eb5fd8de8b41e472c15d3520cef570637e80a4d9d75da1449297f41be0`) match `7a562b646` byte for byte; every citation of them in `test_int4_linear.py`, `int4_reference.py`, `test_int4_reference_cpu.py`, `int4_cases.py`, and `INT4_CONTRACT.md` resolves (`artifacts/eng9b_f1/GBF4.json`). None of `7a562b646:docs/TX3_F1_REV3_REPORT.md`'s four findings (`REV3-F01`..`F04`, all in `artifacts/tx3_f1/gpu/`) applies to the ported files. |
| `ENG9B-REV1-F05` | NIT | R-B5 | **FIXED** | `tc_signal/src/bindings.cpp:466-467` (on `absent_device_code()`) and `tc_signal/src/dlpack_operand.cpp:2109-2110` (on `exit_quiet_absent_device()`) carry the Prior Art citation; `git diff -U0 afc32d6ab d95500a93 -- tc_signal/src tc_signal/tc_signal` confirms no other `#` or `//` comment was added. |

---

## New Findings in Fix Diff

**None** (0 BLOCKING, 0 MAJOR, 0 MINOR, 0 NIT).

---

## Answers to Review Questions (1 to 5)

### 1. F01 under R-B1 and A1-3

- **Can any public `tc_signal.synchronize()` call, on any thread, from any callback, inside or outside the exit window, take the quiet path with no device?**
  - **No.** Public `tc_signal.synchronize()` (`tc_signal/tc_signal/__init__.py:203-239`) calls `_C.synchronize()` (`tc_signal/src/bindings.cpp:752-760`), which calls `synchronize_and_release_all()` (`tc_signal/src/dlpack_operand.cpp:2225`). `synchronize_and_release_all()` keeps its `void synchronize_and_release_all()` signature (`tc_signal/src/dlpack_operand.h:235`; trace modules `_p1t_fix6_trace`, `_p1t_fix7_trace`, `_p1t_fix8_trace` verified in `artifacts/eng9b_f1/TRACE_MODULES.json`) and delegates to `release_all(false)` (`dlpack_operand.cpp:2180-2222`).
  - When `exit_release == false`:
    1. Line 2183 (`if (!exit_release) mark_device_requested();`) unconditionally latches `g_device_requested = true`.
    2. `sync_and_release_all_impl()` (`:1531-1542`) runs `cudaGetDevice(&cur)`, recording `rep.query_failed = true` and merging it into `st.drain_unreported` (`:2191-2195`).
    3. Line 2197 (`if (exit_release && exit_quiet_absent_device(st))`) short-circuits to `false` on `exit_release == false` without consulting process-wide state (`exit_quiet_absent_device` itself also dropped `g_in_exit_runner` at `:2113` and checks `!device_requested()`, which is now `false`).
    4. Lines 2203-2221 construct and raise `RuntimeError` (or `MemoryError` on allocation failure).

- **Is the quiet decision made only on the exit runner's own release (the native exit entry)?**
  - **Yes.** `release_all` has internal linkage in `dlpack_operand.cpp:2179-2223`. The only caller passing `exit_release = true` is `exit_synchronize_and_release_all()` (`:2227`), which is reachable solely from:
    1. `_C._exit_synchronize` (`tc_signal/src/bindings.cpp:764-771`), called only by `_exit_release(C)` in `tc_signal/tc_signal/__init__.py:249-254` during `_release_pending_at_exit()` (`:321` and post-close `MemoryError` retry `:337`); and
    2. `raw_exit_hook_runner` (`tc_signal/src/bindings.cpp:503`), when the registered hook raised before closing admission (`exit_hook_closes() == closes_before`, e.g. `KeyboardInterrupt` at the hook's `RESUME` bytecode).
  - Even on `release_all(true)`, `exit_quiet_absent_device(st)` (`dlpack_operand.cpp:2111-2120`) returns `true` only when `g_exit_absent_device != cudaSuccess` (set by `ExitDeviceWaitWindow` at `bindings.cpp:477` when `!device_requested()`), `!device_requested()`, `st.q.empty()`, all unreported/unraisable/unnamed/leaked counters are zero, and every recorded error equals `code`.

- **Does the hook's choice between `_C._exit_synchronize` and a replaced `C.synchronize` keep `test_fix7_findings.py:197-200`'s proxy meaning?**
  - **Yes.** `tc_signal/tc_signal/__init__.py:246` binds `_SYNCHRONIZE = _C.synchronize` at import time. `_exit_release(C)` (`:249-254`) evaluates `release = C.synchronize`, substitutes `release = C._exit_synchronize` iff `release is _SYNCHRONIZE`, and calls `release()`.
  - When `test_fix7_findings.py:197-200` sets `ts._C = Proxy()` with `def synchronize(self): raise EXC()`, `C.synchronize` is a bound method (`is not _SYNCHRONIZE`), so `_exit_release(C)` calls `Proxy.synchronize()` on both step 1 (`:321`) and the `MemoryError` retry (`:337`) (verified on CPU in `artifacts/eng9b_f1/GBF1.json` and single test). When `test_fix7_findings.py:208-220` (`ArmBeforeClose`, `CloseRaises`) delegates `synchronize` via `__getattr__` to `_C`, `C.synchronize` returns the original pybind11 function object (`is _SYNCHRONIZE`), so `_exit_release(C)` calls `C._exit_synchronize()`.

- **Re-run of REV1's `p2a_daemon` and `p2b_reentrant` on Build SF (`b8f39587...14c09`):**
  - Receipt: `artifacts/eng9b_rev2/probes/rev1_probes_SF.json` (with SE control in `rev1_probes_SE.json` and barrier-ordered daemon checks in `rev2_new_defects.json`):
    - `p2a_daemon` on SE: `rc=0`, `stdout="DAEMON_SYNC_RETURNED_NONE\n"`, `stderr=""` (defect reproduced).
    - `p2a_daemon` on SF: `rc=0`, `stdout=""` (none of the daemon thread's `ts.synchronize()` calls returned `None`; every call raised `RuntimeError`), `stderr="tc_signal: synchronize() at exit failed (RuntimeError: ... cudaErrorNoDevice ...)\n"` (because the daemon's public `synchronize()` marked `g_device_requested = true` before exit release). Barrier-ordered daemon probes (`daemon_window_SF` in `rev2_new_defects.json`) directly confirm `{"daemon_raised": true, "has_nodevice": true}` across `before_release`, `during_stderr`, and `after_report_written`.
    - `p2b_reentrant` on SE: `rc=0`, `stdout="PUBLIC_SYNC_DURING_EXIT_RETURNED=None\n"`.
    - `p2b_reentrant` on SF: `rc=0`, `stdout="PUBLIC_SYNC_DURING_EXIT_RAISED=tc_signal.synchronize: CUDA error, so the release is not reported as a success: a CUDA error was already pending in this thread when synchronize() was called (cudaErrorNoDevice: no CUDA-capable device is detected), from earlier work (for example a refused kernel launch), not from the release; taken from the error slot and reported here (the call that set it and its device are unknown: the slot records neither); the current-device query cudaGetDevice failed (cudaErrorNoDevice: no CUDA-capable device is detected)\n"`, `stderr="tc_signal: _RELEASE_EXIT_DIAG_S holds a str (not a float or an int); the exit wait used the default first-diagnostic delay of 5 s (the close and the wait are never affected)\n"` (the runner's own release before `sys.stderr.write` stayed quiet, and the re-entrant public `ts.synchronize()` raised `RuntimeError`).

---

### 2. F02 under R-B2

- **With a pre-existing non-NoDevice error in the slot, does the release still see and report it?**
  - **Yes.** In `absent_device_code()` (`tc_signal/src/bindings.cpp:468-477`), line 469 peeks `const cudaError_t before = cudaPeekAtLastError();` and line 470 returns `cudaSuccess` immediately whenever `before != cudaSuccess && before != cudaErrorNoDevice && before != cudaErrorInsufficientDriver`, without calling `cudaGetDeviceCount`. Thus any pre-existing error outside the two absent-device codes remains untouched in the thread's CUDA last-error slot, `g_exit_absent_device` is set to `0` (`cudaSuccess`), and `release_all(true)` (`dlpack_operand.cpp:2185-2190, 2197`) takes `prior == before`, bypasses `exit_quiet_absent_device(st)`, and logs the pre-existing error at exit.
  - For `before == cudaErrorInsufficientDriver` (`35`) on an actual insufficient-driver host (`v > 0`, e.g. `v = 12060`), `cudaGetDeviceCount` returns `35` (preserving `35` in the slot), `cudaDriverGetVersion(&v)` sets `v > 0` (`absent == false`), line 475 skips `cudaGetLastError()` (`before != cudaSuccess`), line 476 returns `cudaSuccess`, and `release_all(true)` still sees `prior == 35` in the slot and reports `cudaErrorInsufficientDriver` (`exit_slot35_drv12060_loud` in `artifacts/eng9b_rev2/probes/rev2_new_defects.json`). (If a synthetic fault injector arms `before = 35` and `cudaGetDeviceCount -> 100`, `before != e` at `:476` also disables the quiet rule and logs an exit failure; `GBF2.json` row 3.)

- **With a clean slot, is the absent-device probe's own error consumed on every return path of `absent_device_code()`?**
  - **Yes.** When `before == cudaSuccess`, line 470 is not taken, so line 476 is the single reachable `return` statement. Immediately before line 476, line 475 executes `if (before == cudaSuccess && e != cudaSuccess) cudaGetLastError();`. Note that `cudaDriverGetVersion(&v)` (`:474`) is short-circuit-gated by `e == cudaErrorInsufficientDriver`, so `cudaDriverGetVersion` never runs when `e == cudaSuccess`; whenever `e != cudaSuccess` (whether `e` is `100`, `35` with `v == 0`, `35` with `v > 0`, `35` with failing `cudaDriverGetVersion`, or any other error), the single `cudaGetLastError()` resets the per-thread error slot to `cudaSuccess`.

- **Re-run of REV1's `slot_clobber_witness` and `p3b_slot_dirty` on Build SF:**
  - Receipt: `artifacts/eng9b_rev2/probes/rev1_probes_SF.json` (and `drv_truth_table_SF` in `rev2_new_defects.json`):
    - `slot_clobber_witness` on SE: `rc=0`, `stdout="{\"memset_rc\": 1, \"slot_before_exit\": 1}\n"`, `stderr=""` (silently erased `cudaErrorInvalidValue`).
    - `slot_clobber_witness` on SF: `rc=0`, `stdout="{\"memset_rc\": 1, \"slot_before_exit\": 1}\n"`, `stderr="tc_signal: synchronize() at exit failed (RuntimeError: tc_signal.synchronize: CUDA error, so the release is not reported as a success: a CUDA error was already pending in this thread when synchronize() was called (cudaErrorInvalidValue: invalid argument), from earlier work (for example a refused kernel launch), not from the release; taken from the error slot and reported here (the call that set it and its device are unknown: the slot records neither); the current-device query cudaGetDevice failed (cudaErrorNoDevice: no CUDA-capable device is detected)); operands without a completion proof were deliberately leaked, not released\n"`.
    - `p3b_slot_dirty` on SE: `rc=0`, `stdout="{\"slot_before\": 0, \"slot_after\": 100}\n"`, `stderr=""`.
    - `p3b_slot_dirty` on SF: `rc=0`, `stdout="{\"slot_before\": 0, \"slot_after\": 0}\n"`, `stderr=""` (and `noop_clean_drv0` / `noop_clean_drv12060` with `e = 35` likewise give `{"slot_before": 0, "slot_after": 0}`).

---

### 3. F03 under R-B3

- **Is every `tc_signal` route that makes a CUDA runtime, driver or cuBLAS call marked before its first such call? Check `DEVICE_ROUTES.json` against the source.**
  - **Yes — complete and accurate against source.** Independent census of `tc_signal/src/` (`bindings.cpp`, `lstm_bindings.cpp`, `m4_bindings.cpp`, `dlpack_operand.cpp`, `conv.cu`, `conv_backward.cu`, `lstm.cu`, `norms.cu`, `small_ops.cu`, `cuda_guard.h`, `py_args.h`) and `tc_signal/tc_signal/` (`__init__.py`, `_conv_backward.py`, `_lstm.py`, `_norms.py`, `_small.py`) confirms:
    - `_tc_signal` exports **36** callable bindings (19 in `bindings.cpp`, 3 in `lstm_bindings.cpp`, 14 in `m4_bindings.cpp`, plus scalar attribute `_RELEASE_EXIT_DIAG_DEFAULT_S`), matching `DEVICE_ROUTES.json` (`"bindings": 36`) 1-for-1 with 0 omissions.
    - **26 native device routes** (`device_route: true`) mark `g_device_requested = true` before their first CUDA runtime, driver, or cuBLAS call:
      - 21 plan/run/probe bindings (`conv1d_{plan,run}`, `conv_transpose1d_{plan,run}`, `_conv_backward_run`, `fp32_divide_probe`, `lstm_{plan,run}`, `instance_norm1d_{plan,run}`, `layer_norm_{plan,run}`, `group_norm_{plan,run}`, `upsample_nearest1d_{plan,run}`, `reflection_pad1d_{plan,run}`, `rint_{plan,run}`, `_test_rint_then_raise`) run pure host CPython argument parsing (`py_args.h`, 0 CUDA calls) and then call `drain_completed()` as their first statement, whose first line is `mark_device_requested()` (`dlpack_operand.cpp:1878`).
      - 4 config/info bindings mark directly before their device function: `_conv_backward_config` (`bindings.cpp:690`), `cublas_config` (`bindings.cpp:719`, after host `CallArgs`/`arg_int32`), `build_info` (`bindings.cpp:736`, after host `CallArgs`), and `lstm_cublas_config` (`lstm_bindings.cpp:281`, after host `CallArgs`/`arg_int32`).
      - `synchronize` (`bindings.cpp:752`) calls `synchronize_and_release_all()` -> `release_all(false)`, which runs `if (!exit_release) mark_device_requested();` (`dlpack_operand.cpp:2183`) before `cudaPeekAtLastError()` (`:2185`) and `sync_and_release_all_impl()` (`:2191`).
    - **2 Python `ctypes` routes** (`conv1d_backward`, `conv_transpose1d_backward` in `tc_signal/tc_signal/_conv_backward.py:249-262`) reach `ctypes.CDLL('libcudart.so.12').cudaGetDevice` solely through `_current_cuda_device()` (`:125-135`), which now calls `_C._mark_device_requested()` at line 129 before loading `libcudart.so.12` or calling `cudaGetDevice` (and only after all host operand/shape/alignment/`needs`/device-prefix checks pass). Every other Python wrapper in `tc_signal/` enters through a `*_plan` or `synchronize` binding before touching `_default_allocator`, `tc.empty`, `.cpu()`, or `.numpy()`.
    - **8 non-device, non-exit bindings** (`_conv_backward_scratch`, `_mark_device_requested`, `pending_stats`, `_exit_close_admission`, `_exit_report_written`, `_test_inject`, `_test_injection_armed`, `m4_tuning`) make **0** CUDA runtime, driver, or cuBLAS calls (verified directly in C++ source and under the stand-in in `DEVICE_ROUTES.json`).

- **Is leaving `_exit_hook_runner` and `_exit_synchronize` unmarked correct under R-B1?**
  - **Yes, required by R-B1 and R-S1 (a).** `tc_signal` registers `atexit.register(_C._exit_hook_runner, _release_pending_at_exit)` at import (`tc_signal/tc_signal/__init__.py:376`), so `_exit_hook_runner` and `_exit_synchronize` run on every normal interpreter exit even when the process never used `tc_signal`. Their `absent_device_code()` probe and `release_all(true)` release are exit housekeeping, not caller requests for device work (`DEVICE_ROUTES.json:271-328`). Marking `g_device_requested = true` in either function would cause `exit_quiet_absent_device(st)` (`dlpack_operand.cpp:2113`, `if (... || device_requested() || ...)`) to return `false` on every import-only no-device exit, breaking R-S1 (a) and R-B1.

---

### 4. F04 and F05

- **Are the three ports byte-identical to `7a562b646`, and does every cite of them in the int4 files resolve?**
  - **Yes to both.** Independent `sha256sum` checks of the worktree files and `git show d95500a93:<path>` against `git show 7a562b646:<path>`:
    - `artifacts/tx3_f1/INT4_CONTRACT.md`: `e6bc428730fbc556946b7cb383d843216f048ab6abdf7be2dd4c26c08df7524f` (exact match)
    - `tensor_cuda/tests/test_int4_reference_cpu.py`: `d8c1304a37dbb38ded444f5acc698eb217aed0d84a5767d4029cc30395bc44a4` (exact match)
    - `tensor_cuda/tests/int4_cases.py`: `934e01eb5fd8de8b41e472c15d3520cef570637e80a4d9d75da1449297f41be0` (exact match)
  - Every citation and import of those three files across `tensor_cuda/tests/test_int4_linear.py:9`, `tensor_cuda/tests/int4_reference.py:4, 11, 16, 25, 78, 296, 417`, `tensor_cuda/tests/test_int4_reference_cpu.py:24, 33`, `tensor_cuda/tests/int4_cases.py:4, 7`, and `artifacts/tx3_f1/INT4_CONTRACT.md:44, 139` resolves (`artifacts/eng9b_f1/GBF4.json`). Inspection of `7a562b646:docs/TX3_F1_REV3_REPORT.md` confirms all four REV3 findings (`REV3-F01`..`REV3-F04`) concern `artifacts/tx3_f1/gpu/{STAGED_GPU_COMMANDS.sh,synthetic/tx3f1c_constructed_outcome.py,verdict.py}` and none applies to the ported files.

- **Are the code-site Prior Art citations present at both exit-rule functions, with no other comment added?**
  - **Yes.** Both `absent_device_code()` (`tc_signal/src/bindings.cpp:466-467`) and `exit_quiet_absent_device()` (`tc_signal/src/dlpack_operand.cpp:2109-2110`) carry the exact two-line Prior Art annotation (`// Prior art: CUDA Runtime error model (cudaGetDeviceCount -> cudaErrorNoDevice); CPython atexit; P1T-FIX2 N1 (this` / `// repo). No other prior art known to me.`). Inspection of `git diff -U0 afc32d6ab d95500a93 -- tc_signal/src tc_signal/tc_signal` confirms zero other `#` or `//` comments were added (only the standard `}  // namespace` closing delimiter at `dlpack_operand.cpp:2223`, single-line docstrings on `_exit_release`, `_exit_synchronize`, and `_mark_device_requested`, and preservation of two pre-existing trailing comments on modified call lines `bindings.cpp:503` and `__init__.py:337`).

---

### 5. New Defects in the Fix Diff

- **No new defects detected** across static audit and adversarial CPU probes (`artifacts/eng9b_rev2/probes/rev2_new_defects.json`):
  - **No false refusal or missed refusal:** All new/modified native bindings (`_exit_synchronize`, `_mark_device_requested`, `cublas_config`, `build_info`, `lstm_cublas_config`) validate arity and types via `CallArgs` (`py_args.h`) before marking or executing, refusing bad arguments with `TypeError` / `OverflowError` without invoking user Python methods. `conv1d_backward` and `conv_transpose1d_backward` run `_current_cuda_device()` (and `_C._mark_device_requested()`) only after all host type, dtype, shape, geometry, alignment, `needs`, and `'cuda'` device-prefix checks succeed.
  - **No race on new/modified state:** `g_device_requested` (`std::atomic<bool>`, monotonic `false -> true`) and `g_exit_absent_device` (`std::atomic<int>`) are atomic (race-free in the C++ memory model), and every reader and writer runs with the CPython GIL held, establishing happens-before ordering across thread switches. `_SYNCHRONIZE` in `tc_signal/__init__.py:246` is an immutable module-import binding read without mutation by `_exit_release(C)`.
  - **No loud exit where R-S1 (a) keeps exit quiet:** With `CUDA_VISIBLE_DEVICES=99` and no device work requested, exit is quiet (`stderr == ""`) on plain import-only exit, `KeyboardInterrupt` at the hook's first bytecode, clean error slot (`0`), `cudaErrorNoDevice` (`100`), `cudaErrorInsufficientDriver` (`35`) with `driverVersion == 0`, non-device bindings (`_conv_backward_scratch`, `pending_stats`, `m4_tuning`), and pure host validation refusals (`conv1d_backward` with CPU tensors; `cublas_config("bad")`, `lstm_cublas_config("bad")`, `build_info(0)`). Conversely, injected `cuda:current_device` + `alloc:error_message` at exit (`injected_oom_at_exit_SF`) properly triggers `_exit_release(C)`'s post-close `MemoryError` retry and logs `cudaErrorLaunchFailure` without false suppression (`SyncReport::merge` preserves the first `query_error`).
  - **No changed behaviour with a device present:** Under `LD_PRELOAD=rev2_ext_fakert.so:eng8_fakert.so` (`cudaGetDeviceCount -> 0, n=2`, `cudaGetDevice -> 0`, `cudaEventQuery -> 0`, `cudaStreamSynchronize -> 0`), Builds SB, SE, and SF produce identical exit codes, stdout, and stderr across `import_only`, `public_sync`, `pending_release_at_exit`, `pending_fail_at_exit` (`cuda:sync` injected), and `prior_slot_error_no_op` (`cudaErrorInvalidValue` in slot without prior `tc_signal` ops). (Real-GPU suite parity `tcs_F_*` vs `tcs_E_*` is staged for the lead in GBF8 and not run here.)

---

## Probe and Single-Test Commands Run (with Exit Codes)

All commands ran with `TMPDIR=/tmp/eng9brev2_scratch`, `CUDA_VISIBLE_DEVICES=99`, `PYTHONDONTWRITEBYTECODE=1`, `nice -n 19`, and `timeout`, with zero GPU access and zero deletes:

1. **L58 `CUDA_VISIBLE_DEVICES` census, fix diff inspection, and module/port sha256 verification:**
   - `TMPDIR=/tmp/eng9brev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 120s bash -c '... git diff --stat afc32d6ab d95500a93 ... grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests tc_signal > /tmp/eng9brev2_scratch/l58_census.txt ...'` -> **exit 0**
   - `TMPDIR=/tmp/eng9brev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 120s bash -c '... sha256sum vs git show 7a562b646:<path> ...'` -> **exit 0**
   - `TMPDIR=/tmp/eng9brev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 180s bash -c '... cp -a SB/SE/SF/E pkgs to /tmp/eng9brev2_scratch/pkgs/ && sha256sum ... && gcc -O1 -fPIC -shared -I/usr/local/cuda-12.6/include -o /tmp/eng9brev2_scratch/eng8_fakert.so .../eng8_fakert.c'` -> **exit 0**
2. **REV1 probes (`probe_tcs_exit.py` and `probe_p4_all.py`) on scratch copies of Builds SE and SF:**
   - `TMPDIR=/tmp/eng9brev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 300s bash -c 'set -euo pipefail; python3 -B -P /tmp/eng9brev2_scratch/run_rev1_probes.py SE; python3 -B -P /tmp/eng9brev2_scratch/run_rev1_probes.py SF'` -> **exit 0** (receipts: `artifacts/eng9b_rev2/probes/rev1_probes_SE.json`, `artifacts/eng9b_rev2/probes/rev1_probes_SF.json`)
3. **REV2 adversarial new-defect probes (`probe_rev2_new_defects.py` with `rev2_ext_fakert.so` + `eng8_fakert.so`):**
   - `TMPDIR=/tmp/eng9brev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 120s bash -c 'set -euo pipefail; gcc -O1 -fPIC -shared -I/usr/local/cuda-12.6/include -o /tmp/eng9brev2_scratch/rev2_ext_fakert.so /tmp/eng9brev2_scratch/rev2_ext_fakert.c; python3 -B -P /tmp/eng9brev2_scratch/probe_rev2_new_defects.py'` -> **exit 0** (receipt: `artifacts/eng9b_rev2/probes/rev2_new_defects.json`)
4. **Single-test node ID runs against scratch copies of Build SF and Engine E:**
   - `TMPDIR=/tmp/eng9brev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/tmp/eng9brev2_scratch/pkgs/SF/pkg:/tmp/eng9brev2_scratch/pkgs/E/pkg nice -n 19 timeout 120s python3 -B -P -m pytest -p no:cacheprovider --basetemp=/tmp/eng9brev2_scratch/bt1 tensor_cuda/tests/test_eng9b_f1_verdict_import.py::test_import` -> **exit 0** (`1 passed`)
   - `TMPDIR=/tmp/eng9brev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/tmp/eng9brev2_scratch/pkgs/SF/pkg:/tmp/eng9brev2_scratch/pkgs/E/pkg nice -n 19 timeout 120s python3 -B -P -m pytest -p no:cacheprovider --basetemp=/tmp/eng9brev2_scratch/bt2 "tc_signal/tests/test_eng9b_f1_exit.py::test_public_synchronize_raises_inside_the_exit_window[daemon-before_release]"` -> **exit 0** (`1 passed`)
   - `TMPDIR=/tmp/eng9brev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/tmp/eng9brev2_scratch/pkgs/SF/pkg:/tmp/eng9brev2_scratch/pkgs/E/pkg nice -n 19 timeout 120s python3 -B -P -m pytest -p no:cacheprovider --basetemp=/tmp/eng9brev2_scratch/bt3 tc_signal/tests/test_eng9b_exit.py::test_import_only_exit_is_quiet` -> **exit 0** (`1 passed`)
5. **Not run (by rule):**
   - Staged GPU lines (`GBF8` `tcs_F_01`..`tcs_F_03`, including the 6 GPU-only exit-message tests and `test_fix7_findings.py:303` on a physical GPU): forbidden to this read-only CPU review seat (`No GPU`; lead-run later).
   - `tensor_cuda/tests/test_int4_reference_cpu.py`: excluded from probe imports under the L58 guard because line 24 of its module docstring contains the literal string `CUDA_VISIBLE_DEVICES=` (verified byte-identical to `7a562b646` by sha256; standalone CPU pass recorded in `artifacts/eng9b_f1/GBF4.json`, and `int4_reference.py` was exercised directly in `probe_p4_all.py`'s `int4_check`).

---

## Scratch Left in `/tmp/eng9brev2_scratch/` (No-Deletes Policy)

- `/tmp/eng9brev2_scratch/fix_code.diff`
- `/tmp/eng9brev2_scratch/l58_census.txt`
- `/tmp/eng9brev2_scratch/pkgs/{SB,SE,SF,E}/`
- `/tmp/eng9brev2_scratch/tests_support/{int4_reference.py,int4_cases.py,tcs_producer.py}`
- `/tmp/eng9brev2_scratch/eng8_fakert.so`
- `/tmp/eng9brev2_scratch/rev2_ext_fakert.c`, `/tmp/eng9brev2_scratch/rev2_ext_fakert.so`
- `/tmp/eng9brev2_scratch/run_rev1_probes.py`, `/tmp/eng9brev2_scratch/SE_probe_tcs_exit.py`, `/tmp/eng9brev2_scratch/SE_probe_p4_all.py`, `/tmp/eng9brev2_scratch/SF_probe_tcs_exit.py`, `/tmp/eng9brev2_scratch/SF_probe_p4_all.py`
- `/tmp/eng9brev2_scratch/rev1_probes_SE.json`, `/tmp/eng9brev2_scratch/rev1_probes_SF.json`
- `/tmp/eng9brev2_scratch/probe_rev2_new_defects.py`, `/tmp/eng9brev2_scratch/rev2_new_defects.json`
- `/tmp/eng9brev2_scratch/{bt1,bt2,bt3}/`

---

## Prior art

- **CUDA Runtime per-thread error-slot semantics (`cudaPeekAtLastError`, `cudaGetLastError`, `cudaGetDeviceCount`, `cudaDriverGetVersion`):** NVIDIA CUDA 12.6 Runtime API documentation. Used to verify `absent_device_code()`'s slot preservation and consumption across all `(before, e, v)` combinations.
- **CPython `atexit` callback lifecycle and daemon-thread GIL interleaving:** Python 3.12 standard library / runtime documentation. Used to verify `_exit_release(C)` and `ExitDeviceWaitWindow` concurrency behaviour.
- **Library-level fault injection via `LD_PRELOAD`:** ENG8-A's `tensor_cuda/tests/support/eng8_fakert.c` (this repo; citing Marinescu & Candea, LFI, 2009, unverified — lead to check). Reused as-is alongside our 36-line companion `rev2_ext_fakert.c` interposing `cudaDriverGetVersion` and `cudaEventQuery` on CPU. No other prior art known to me.
