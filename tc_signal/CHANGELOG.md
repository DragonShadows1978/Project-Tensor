# tc_signal changelog

## 2026-12-21 — ENG9-B (orders/ENG9B_ENGINE_BACKLOG_FIXES.md), commit: c89d32bf4
- At-exit guard (R-S1 (a)): the exit runner no longer prints its `synchronize()` failure in a process that has no CUDA
  device, never asked tc_signal for device work and has nothing pending. Public `synchronize()` still raises, and every
  other exit failure is still logged. Requirement: zero known engine defects.
- A process-wide "device requested" flag is set first in `drain_completed()` (which every operand-taking entry point
  calls first) and by a public `synchronize()` called outside the exit runner. The quiet rule is in `dlpack_operand.cpp`;
  `absent_device_code()` in `bindings.cpp` reports `cudaGetDeviceCount` returning `cudaErrorNoDevice`, or
  `cudaErrorInsufficientDriver` with driver version 0. No CUDA call was added to `dlpack_operand.cpp`, because the
  fix6/7/8 trace modules compile it with stub CUDA symbols. `__init__.py` unchanged.
- Residual stated in the report: `cublas_config`, `fp32_divide_probe`, `build_info` and `lstm_cublas_config` did not set
  the flag in this round (ENG9B-F1 below marks `cublas_config`, `build_info` and `lstm_cublas_config`).
- New test: `tests/test_eng9b_exit.py` (3 rows).
- Measured (CPU, CUDA hidden): GB6 13 checks pass. An import-only process writes nothing on the new build and writes the
  exit line on base; an injected `cuda:current_device` error is still logged with `cudaErrorLaunchFailure`; public
  `synchronize()` still raises `cudaErrorNoDevice`. Mutants mS1 and mS2 killed. The tc_signal GPU lines were staged, not run.

## 2026-12-21 — ENG9B-F1 (orders/ENG9B_F1_REV1_FIXES.md; Amendment A1 orders/ENG9B_F1_A1_AMENDMENT.md), commit: d95500a93
- F01 (R-B1, A1-3): the quiet no-device exit applies only to the exit runner's own release, a separate native entry,
  `exit_synchronize_and_release_all()`, which shares `release_all(bool)` with `synchronize_and_release_all()` (signature
  unchanged). Public `synchronize()` raises with no device on every thread and inside the exit window. The hook in
  `__init__.py` calls `_C._exit_synchronize` while `C.synchronize` is still tc_signal's own function, and the runner's
  fallback release uses the exit release too.
- F02 (R-B2): `absent_device_code()` returns before probing when the error slot already holds any error other than the two
  absent-device codes, and cleans the slot on every return path. An exit where the probe replaced one absent-device code
  with the other is not quiet.
- F03 (R-B3): `_conv_backward_config`, `cublas_config`, `lstm_cublas_config`, `build_info` and the public convolution
  backward functions record that a device was requested (`bindings.cpp`, `lstm_bindings.cpp`, and the ctypes route in
  `_conv_backward.py`). F05 (R-B5): the Prior Art citation sits directly above both functions.
- New test: `tests/test_eng9b_f1_exit.py`. Consumer notice: `_conv_backward.py` changed, so a consumer that pins its
  sha256 must update the pin; a no-device process calling `build_info()`, a config function or a public backward
  function now also logs the exit line.
- Measured (CPU): GBF1 17, GBF2 8, GBF3 84 (28 route rows) and GBF5 6 checks pass; the route census has 36 bindings, 26 of
  them device routes; lane 99 gives 3,461 to 3,504 IDs, 43 differences, all registered, 0 unexpected; mutants mBF1 to
  mBF3 killed. GBF8 (3 GPU lines, including the six exit-message tests) was staged, not run.

## 2026-12-26 — ENG10-F1 (orders/ENG10_F1_FIX_ROUND.md), commit: 745134a55
- Exit-hook tests (`test_fix5`, `test_fix6`, `test_fix7`) hold the producer callback until the hook has closed admission
  and waits, in place of fixed sleeps a loaded machine could outlast (FIX7-EXIT-WINDOW, seen on both arms). A 60 s limit
  fails the test with its own message. Exit results travel on their own descriptor. Two device-work windows are held by
  a host function. No assertion weakened; no tc_signal source change.

## 2026-12-26 — ENG10-F3 (orders/ENG10_F3_FIX_ROUND.md), commit: f8e6cf65d
- The exit-wait diagnostic check in `test_fix5_findings.py` tests the documented schedule: first line due at 5.0 s,
  each later line due at twice the printed time of the line before, each less than 0.5 s after its due time, and as
  many lines as due times before the callback ends. It replaces the fixed instants 5.0 and 10.0 s. Ruling: the
  documented schedule is the specification and the engine does not change. No case length moved.

## 2026-12-26 — ENG10-F4 (orders/ENG10_F4_FIX_ROUND.md), commit: 333563221
- The diagnostic check in `test_fix5_findings.py` compares due times with the callback length in decimal. One rule,
  `_diag_count`, gives the expected line count for the held script and the choice of the no-line branch: the nominal due
  times (5.0 s, then doubling, no cap) strictly before the callback length. Ruling: ENG10-F4 R-I1 and R-I2, from
  ENG10-REV3 F1 and F2. No case length moved.
