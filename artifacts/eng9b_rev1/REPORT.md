# ENG9B-REV1: Cross-Model Blind Review of ENG9-B (`b64eeb39d..c89d32bf4`)

**Verdict: REJECT (0 BLOCKING, 1 MAJOR, 2 MINOR, 2 NIT).**
- **B1 (`gemm_apa.cu` R-N1/R-N2, `test_int4_linear.py` + `int4_reference.py` R-T1, `nn.py` R-G1):** Sound. The causal bound `row0 > full_lq - L` (`tensor_cuda/src/gemm_apa.cu:108`) is algebraically equivalent to `row0 + L > full_lq` everywhere the old expression did not overflow, cannot overflow `int64_t` for any validated `L >= 1` and `full_lq >= 1`, and refuses before any allocation, launch, or CUDA call across all three `apa_gemm_selective_*` bindings. `chunk_row0 = is_causal ? row0 + q0 : 0` (`:679`) eliminates the non-causal `row0 + q0` overflow without changing any result. The ported int4 files match `7a562b646` byte for byte (`sha256` verified) and assert `D1 = RN16(RN32(s*q + z))` bitwise; one NIT is a carried dangling docstring citation to `artifacts/tx3_f1/INT4_CONTRACT.md`. `nn.py` deletes the one stale comment line only.
- **B2 (`tc_signal` R-S1 exit guard):** Has **1 MAJOR** (`ENG9B-REV1-F01`), **2 MINOR** (`ENG9B-REV1-F02`, `ENG9B-REV1-F03`), and **1 NIT** (`ENG9B-REV1-F05`). Because `_release_pending_at_exit` calls the public `_C.synchronize()` and `synchronize_and_release_all()` distinguishes the exit hook from public callers via the process-wide `g_in_exit_runner` flag (which stays `true` across Python bytecodes and GIL switches inside `ExitDeviceWaitWindow`), a public `tc_signal.synchronize()` call on a daemon thread (or re-entrant Python callback) during interpreter exit with no CUDA device silently clears `cudaErrorNoDevice` and returns `None` instead of raising `RuntimeError` — violating Ruling R-S1 (a) and P1T-FIX2 N1 (reproduced on `tc_signal/build-eng9b/SE/pkg` with `CUDA_VISIBLE_DEVICES=99`, zero mocks).

---

## Findings by Severity

| ID | Severity | File:Line | Summary |
|---|---|---|---|
| `ENG9B-REV1-F01` | **MAJOR** | `tc_signal/src/dlpack_operand.cpp:2180` (with `:2109, 2194-2197`; `tc_signal/src/bindings.cpp:483`) | Public `tc_signal.synchronize()` returns `None` (success) instead of raising `RuntimeError` with no CUDA device when called concurrently (e.g., from a daemon thread) or re-entrantly while `ExitDeviceWaitWindow` is active (`g_in_exit_runner == true`) and `g_device_requested` is `false`. Violates Ruling R-S1 (a) and P1T-FIX2 N1. |
| `ENG9B-REV1-F02` | **MINOR** | `tc_signal/src/bindings.cpp:466` (`:466-477`, `:481`; `tc_signal/src/dlpack_operand.cpp:2115`) | `absent_device_code()` runs before `synchronize_and_release_all()` peeks the thread's CUDA last-error slot: a failing `cudaGetDeviceCount(&n)` overwrites any pre-existing non-`NoDevice` error (`before != cudaSuccess && before != e`) with `cudaErrorNoDevice`, defeating `st.prior_error != code` (`dlpack_operand.cpp:2115`) and silently erasing the pre-existing error at exit; when `before == cudaSuccess`, early returns at `:470, :473` also leave `e` unconsumed if the hook does not call `synchronize()`. |
| `ENG9B-REV1-F03` | **MINOR** | `tc_signal/src/bindings.cpp:693` (`:693-743`; `tc_signal/src/lstm_bindings.cpp:280`; `tc_signal/tc_signal/_conv_backward.py:150-160`) | Device-touching entry points `_conv_backward_config` (omitted from the author's list despite running `DeviceGuard`, `cublasCreate`, 8 MiB `cudaMalloc`, and unchecked `cudaFree`), `cublas_config`, `lstm_cublas_config`, `build_info`, and Python `conv1d_backward` / `conv_transpose1d_backward` (`_current_cuda_device()` via `ctypes`, leaving `cudaGetDevice`'s slot error unconsumed) do not set `g_device_requested = true`; under `throw_after_consuming` `std::bad_alloc` (P1T-FIX8 sweep (k)), `exit_quiet_absent_device` clears the unconsumed CUDA error at exit. |
| `ENG9B-REV1-F04` | **NIT** | `tensor_cuda/tests/test_int4_linear.py:9` (and `tensor_cuda/tests/int4_reference.py:4, 11, 16, 25, 78, 297, 417`) | Dangling docstring citations to `artifacts/tx3_f1/INT4_CONTRACT.md` and `test_int4_reference_cpu.py` carried by the byte-for-byte port from `7a562b646`; neither path exists at `c89d32bf4`. |
| `ENG9B-REV1-F05` | **NIT** | `tc_signal/src/bindings.cpp:466` (and `tc_signal/src/dlpack_operand.cpp:2107`) | Missing code-site Prior Art comment on `absent_device_code()` and `exit_quiet_absent_device()` in `tc_signal/src/` (`AGENTS.md` Prior Art Directive requires code-site annotation; only `tc_signal/tests/test_eng9b_exit.py:3-4` was annotated). |

### Finding Details & Minimal Fix Direction (Stated Only, Not Implemented)

- **`ENG9B-REV1-F01` (MAJOR — `tc_signal/src/dlpack_operand.cpp:2180, 2194`):**
  - *Producing path:* In a process with `CUDA_VISIBLE_DEVICES=99` and `import tc_signal` (where `g_device_requested == false`), `atexit` enters `raw_exit_hook_runner` -> `ExitDeviceWaitWindow` (`bindings.cpp:480-488`, `:529`), setting `g_exit_absent_device = cudaErrorNoDevice` and `g_in_exit_runner = true` globally across the entire Python call `_release_pending_at_exit()`. While `_release_pending_at_exit()` runs Python bytecodes (or `sys.stderr.write`), CPython can switch the GIL to a daemon thread (or invoke a `sys.stderr` wrapper) that calls public `tc_signal.synchronize()`. Inside `synchronize_and_release_all()`, `g_in_exit_runner.load()` is `true`, so `g_device_requested` stays `false`, `exit_quiet_absent_device(st)` returns `true`, `clear_reported_records(st)` wipes the `cudaErrorNoDevice` failure, and public `tc_signal.synchronize()` returns `None`.
  - *Receipt:* `/tmp/eng9brev1_scratch/probe_tcs_exit.py` (`p2a_daemon`: normal `threading.Thread(daemon=True)` prints `DAEMON_SYNC_RETURNED_NONE`, `rc=0`, `stderr=""`; `p2b_reentrant`: `PUBLIC_SYNC_DURING_EXIT_RETURNED=None`).
  - *Minimal fix direction:* Pass an explicit `bool from_exit_hook = false` parameter to `synchronize_and_release_all(bool from_exit_hook = false)` (exposed to `_release_pending_at_exit` via a private `_exit_synchronize` entry and used at `bindings.cpp:540`), while public `_tc_signal.synchronize` (`bindings.cpp:753`) unconditionally sets `g_device_requested = true` and passes `from_exit_hook = false`.

- **`ENG9B-REV1-F02` (MINOR — `tc_signal/src/bindings.cpp:466-477`):**
  - *Producing path:* (1) Under `LD_PRELOAD=eng8_fakert.so` (or any runtime/shim where the per-thread error slot holds a non-`NoDevice` error `before = cudaErrorInvalidValue` prior to exit and `cudaGetDeviceCount` fails with `cudaErrorNoDevice`), `absent_device_code()` peeks `before = 1`, calls `cudaGetDeviceCount(&n)` which overwrites the slot with `100` (`cudaErrorNoDevice`), and returns `100`; `synchronize_and_release_all()` then peeks `prior = 100 == code`, bypassing `dlpack_operand.cpp:2115` (`st.prior_error != code`) and silently erasing `cudaErrorInvalidValue`. (2) When `before == cudaSuccess` and `e == cudaErrorNoDevice`, `absent_device_code()` returns early at `:470` without calling `cudaGetLastError()`, leaving `100` in the thread's slot if `_exit_hook_runner`'s hook does not call `synchronize()`. (Scope note: on un-interposed `libcudart.so.12` with `CUDA_VISIBLE_DEVICES=99` from process start, `p1a` measured `cudaPeekAtLastError() == 100` before any call because lazy runtime init permanently latches `cudaErrorNoDevice`.)
  - *Receipt:* `/tmp/eng9brev1_scratch/probe_p4_all.py` (`slot_clobber_witness`: `slot_before_exit=1`, `stderr=""`; `slot_clobber_control`: explicit `ts.synchronize()` reports `cudaErrorInvalidValue: invalid argument`) and `/tmp/eng9brev1_scratch/probe_tcs_exit.py` (`p3b_slot_dirty`: `slot_before=0 -> slot_after=100`).
  - *Minimal fix direction:* In `absent_device_code()`, if `before != cudaSuccess` and `before != cudaErrorNoDevice` and `before != cudaErrorInsufficientDriver`, return `cudaSuccess` immediately before calling `cudaGetDeviceCount` so `before` is untouched in the slot and `exit_quiet_absent_device` stays disabled; and when `before == cudaSuccess` and `e != cudaSuccess`, consume `cudaGetLastError()` on every return path.

- **`ENG9B-REV1-F03` (MINOR — `tc_signal/src/bindings.cpp:693-743`, `lstm_bindings.cpp:280`, `_conv_backward.py:150-160`):**
  - *Producing path:* Calling `_C._conv_backward_config(0)`, `_C.cublas_config(0)`, `_C.lstm_cublas_config(0)`, `_C.build_info()`, or `tc_signal.conv1d_backward(...)` with no CUDA device fails on `cudaGetDevice` while leaving `g_device_requested == false`. If `throw_after_consuming` (`cuda_guard.h:59-64`) hits `std::bad_alloc` (raising `MemoryError` and leaving the CUDA error in the slot per P1T-FIX8 sweep (k) for exit `synchronize()` to report), `exit_quiet_absent_device` clears and hides that error at exit.
  - *Receipt:* `/tmp/eng9brev1_scratch/probe_tcs_exit.py` (`p3a_entries`, `p3c_conv_bwd`).

---

## Answers to Review Questions (1 to 6)

### 1. R-N1 and R-N2, `gemm_apa` `row0`

- **Equivalence and overflow-freedom of the new causal bound (`tensor_cuda/src/gemm_apa.cu:104-110`):**
  - **Yes, exact equivalence wherever the old check did not overflow, and overflow-free refusal of every out-of-range `row0`.**
  - Before line 104, `validate()` enforces `L > 0` and `S > 0` (`gemm_apa.cu:94-96`, `int64_t`), so `1 <= L <= INT64_MAX`. At line 104, `int64_t full_lq = Lq > 0 ? Lq : L;` (`Lq` is `int`, range-checked in `bindings.cpp:2552, 2566, 2591`), so `1 <= full_lq <= INT64_MAX`.
  - Because both `full_lq` and `L` are positive `int64_t` values in `[1, INT64_MAX]`, their exact mathematical difference satisfies `-(INT64_MAX - 1) <= full_lq - L <= INT64_MAX - 1`, which strictly fits in `[INT64_MIN + 2, INT64_MAX - 1]` and **never** overflows `int64_t` (even before the `INT_MAX` check at `:119-121`).
  - Over $\mathbb{Z}$, `row0 + L > full_lq` $\iff$ `row0 > full_lq - L`. Short-circuit evaluation checks `S < full_lq` then `row0 < 0` first (including `row0 = INT64_MIN`), and then `row0 > full_lq - L` (which also refuses `L > full_lq` when `row0 >= 0`, since `full_lq - L < 0 <= row0`). Every out-of-range `row0` (including `2^63 - 1` and `2^63 - L`) is refused with the unchanged message `"<name> invalid bottom-right causal Lq/row0 bounds"` and zero intermediate overflow.

- **Refusal before any allocation, launch, or CUDA call across all entries (`gemm_apa.cu:79-128, 636-640, 793-795`; `bindings.cpp:2549-2605`):**
  - **Yes.** All three Python-exposed entry points that take `row0` — `apa_gemm_selective_attention` (`bindings.cpp:2549-2561`), `apa_gemm_selective_attention_cached` (`bindings.cpp:2562-2577`), and `apa_gemm_selective_debug` (`bindings.cpp:2588-2605`) — first run host-only `check_int_arg` on `Lq` and `window`, then enter `tc::apa_gemm_selective_attention` (`gemm_apa.cu:632`) or `tc::apa_gemm_selective_debug` (`gemm_apa.cu:790`).
  - In `tc::apa_gemm_selective_attention`, only the host pointer-parity check (`:636-637`) precedes `validate(...)` (`:638`); `validate_cached_k`, all `NDArray` allocations, `quantize`, `cudaMemsetAsync`, and cuBLASLt calls come after `:640`.
  - In `tc::apa_gemm_selective_debug`, `validate(...)` (`:793`) is the first statement before `make_bulk` (`:795`) and `NDArray wide` (`:797`).
  - `validate()` inspects only `NDArray` host metadata (`shape`, `dtype`, `device`) and scalar arguments; it performs 0 device allocations, 0 launches, and 0 CUDA runtime calls (verified on Build E under `eng8_fakert.so`: `calls == 0` across all three entries in `test_eng9b_row0.py` and `probe_p4_all.py`).

- **Non-causal `chunk_row0` (`gemm_apa.cu:679`) and result invariance:**
  - **Never read on the non-causal path; no in-range result changes.**
  - At `gemm_apa.cu:679`, `const int64_t chunk_row0 = is_causal ? row0 + q0 : 0;` passes `chunk_row0` to six consumers:
    1. `make_bulk` (`:680`) -> `scale_stats_count` (`:582`) -> `valid_range` (`:292`), which returns immediately at `if (!is_causal) return;` (`:258`) before reading `row0`;
    2. `valid_pairs` (`:683`), which returns `(unsigned long long)s.rows * s.S` at `if (!causal) return ...;` (`:340`) before reading `row0`;
    3. `compact_row_keys` (`:706`, sparse branch) -> `valid_range` (`:384`), guarded by `if (!is_causal) return;`;
    4. `compact_pairs_bounded` (`:728`, dense branch) -> `valid_range` (`:361`), guarded by `if (!is_causal) return;`;
    5. `blend_dense_exact` (`:739`, dense branch) -> `valid_range` (`:456`), guarded by `if (!is_causal) return;`;
    6. `fp32_score_softmax_bf16` (`:748`) -> `valid_range` (`:469`), guarded by `if (!is_causal) return;`.
  - At `:751-752`, `is_causal ? causal_pv(..., (int64_t)cs.S - cs.full_lq + chunk_row0, window) : matmul(pg, v, 1.f, false)` does not evaluate the `causal_pv` branch when `!is_causal`.
  - In `apa_gemm_selective_debug` (`:795, :808`), `row0` is passed directly without `+ q0` (no query chunking) to `make_bulk` and `widen_accum_and_mask` (`:519`), both guarded by `valid_range`'s `if (!is_causal) return;`.

- **Any other arithmetic on `row0`, `L`, `Lq`, `S`, or `window` in that path that can still overflow:**
  - **On `row0`, `Lq` (`full_lq`), and `window`: None.**
    - Once `validate()` succeeds on the causal path (`:108, :119-121`), `1 <= L <= full_lq <= S <= INT_MAX` and `0 <= row0 <= full_lq - L <= INT_MAX - 1`.
    - For every chunk `0 <= q0 < s.L` and row `0 <= i < lc <= s.L - q0`, `chunk_row0 = row0 + q0` (in `int64_t`) is in `[0, full_lq - 1]`, and `valid_hi = (int64_t)s.S - s.full_lq + chunk_row0 + i + 1` (`:259, :345`) is evaluated in `int64_t` with all intermediates in `[0, 2 * INT_MAX]` and value in `[1, s.S]`.
    - `first_query = (int64_t)cs.S - cs.full_lq + chunk_row0` (`:751`) is in `[0, cs.S - 1]`, and `causal_pv_typed` (`tensor_cuda/src/matmul.cu:319-322`) clamps in `int64_t`.
    - `hi - window` (`gemm_apa.cu:261, 347`; `matmul.cu:321`) is guarded by `window > 0 ? ... : 0`, so negative `window` (including `INT32_MIN = -2147483648`, verified in `probe_p4_all.py`) never subtracts; for `1 <= window <= INT_MAX` and `0 <= hi <= INT_MAX`, `hi - window` is in `[-INT_MAX, INT_MAX - 1]`, which fits in `int`.
    - In `validate()` (`:115-118`), `rows = B * H * L`, `M = (H / KVH) * L`, `batches = B * KVH`, and `Spad = (S + 3) & ~int64_t(3)` cannot overflow `int64_t` for any valid BF16 `NDArray` with `D >= 4`, because `NDArray` construction and `from_dlpack` (`tensor_cuda/src/bindings.cpp:1251, 1278`) enforce `B * H * L * D * 2 <= INT64_MAX` and `B * KVH * S * D * 2 <= INT64_MAX`, bounding `rows, M, batches, Spad <= 2^60`.
  - **On `L` and `S` (two pre-existing 32-bit `int` loop-induction overflows outside ENG9-B's diff):**
    1. *Host query-chunk loop on `L` (`gemm_apa.cu:664`, pre-existing):* `for (int q0 = 0; q0 < s.L; q0 += query_chunk)` uses 32-bit `int q0`. On the causal path, `S >= L` and `rows * S <= INT_MAX` bound `L <= 46,340`, so `q0 + query_chunk <= 92,680`. On the **non-causal** path with `B = H = KVH = S = 1, D = 4, VD = 1` and `L = INT_MAX = 2,147,483,647` (`q` 16 GiB + `out` 4 GiB + ~0.34 GiB transient = ~20.34 GiB, fitting on a 24 GiB GPU and passing `validate()` since `rows * S = INT_MAX`), `choose_query_chunk` (`:593-605`) returns `13,726,813..21,570,706` (`>= 2` for every `zthr`), so after the final chunk (`q0 = 2,141,382,828` at `zthr = 0`), `q0 += query_chunk` (`2,155,109,641`) overflows 32-bit signed `int` (UB / negative wrap -> infinite loop and OOB device indexing).
    2. *Device reduction loops on `S` (`gemm_apa.cu:295, 323, 475, 485, 492`, pre-existing):* `for (int j = tid; j < s.S; j += blockDim.x)` and `for (int j = lo + tid; j < hi; j += blockDim.x)` (`blockDim.x = 256`) use 32-bit `int j` (unlike `compact_row_keys` at `:386`, which uses `int64_t`). For `S in [INT_MAX - 254, INT_MAX]` with `B = H = KVH = L = 1, D = 4` (~52 GiB total buffers, reachable on an 80 GiB GPU), `j += 256` (and `lo + tid` when `lo > INT_MAX - 255`) overflows 32-bit signed `int`.

---

### 2. R-T1, the int4 contract test

- **Byte-for-byte identity with `7a562b646` and device-path `D1` contract assertion:**
  - **Yes, byte for byte identical.**
    - `tensor_cuda/tests/test_int4_linear.py` sha256 = `7b48f008c5f8925fa04acb83d081ef044f18ff838d43faf875e016bd4ad79b52`, identical to `git show 7a562b646:tensor_cuda/tests/test_int4_linear.py` (0 lines changed).
    - `tensor_cuda/tests/int4_reference.py` sha256 = `e3c48b81bce3b6ca299c5d84254a1c5808305879e9237aa109c0f3f2e4727599`, identical to `git show 7a562b646:tensor_cuda/tests/int4_reference.py` (0 lines changed).
    - `7a562b646:docs/TX3_F1_REV3_REPORT.md` had 4 findings (`REV3-F01..F04`), all in `artifacts/tx3_f1/gpu/` gate scripts/verifiers; none applied to these two files.
  - **Yes, asserts `RN16(RN32(s*q + z))` bitwise on the device path.**
    - `test_int4_dequant_matches_reference` (`test_int4_linear.py:42-60`) uploads `packed, scales, zeros` to default CUDA tensors, runs `tc.int4_dequant(p_t, s_t, z_t, GROUP, "float16")` (which enforces `require_cuda_storage` at `tensor_cuda/src/kernels.cu:4864`), checks shape `(K, N)` and dtype `np.float16`, and asserts `R.mismatches(w_deq_tc, np.ascontiguousarray(w_deq_ref.T)) == 0` (`:59-60`).
    - `R.mismatches` (`int4_reference.py:132-138`) compares `np.uint16` bit views (`bits()`, `:124-129`), distinguishing `+0.0` vs `-0.0` and NaN payloads.
    - `test_int4_linear_matches_dense_matmul` (`test_int4_linear.py:63-89`) additionally asserts `D1` bitwise at `(N, K) = (128, 256)` (`:83`), the composition identity `int4_linear(x) == matmul(x, int4_dequant(..., "float16"))` bitwise (`:84`), call-to-call bitwise determinism (`:85`), `all_finite` (`:87`), and Higham's `gamma_K` dot-product bound (`:86-89`).

- **Correctness of the NumPy reference across group size, nibble order, and odd `K`:**
  - **Yes for every group size, nibble order, and `K` the test (and the engine's int4 ABI) uses.**
  - `test_int4_linear.py` uses `GROUP = 128` (`:26`) and `K = 256` (`:44, :65, :94`, even; it uses no odd `K`).
  - More generally, in the engine's int4 contract (`tensor_cuda/src/kernels.cu:4812-4842`), `packed` is `[N, K / 2]` `uint8` with 2 nibbles per byte and no padding extent parameter (unlike `intn_dequant`), so `K = 2 * packed.shape[1]` is **always even** by ABI definition (`pack_nibbles` at `int4_reference.py:203-206` correspondingly asserts `q.shape[1] % 2 == 0`).
  - For every valid `(K, group_size)` (`K` even, `group_size > 0`, `K % group_size == 0` — including odd `group_size` dividing even `K`, such as `(K=6, gs=3)` and `(K=14, gs=7)`), `unpack_nibbles` (`int4_reference.py:209-218`: even `k -> p & 0x0F`, odd `k -> p >> 4`), `dequant_fp32` (`:222-244`: exact `float64` `q*s + z` since `|q*S + Z| < 2^44 < 2^53` on the `2^-24` fp16 subnormal grid, then one RNE cast to `float32`), and `f32_to_f16_bits` (`:75-97`: IEEE binary16 RNE including subnormals, ties-to-even across binade boundaries, `-0.0`, and `65520 -> +inf`) match `int4_dequant_t_kernel` (`kernels.cu:4775-4797`) bit-for-bit (verified in `/tmp/eng9brev1_scratch/probe_p4_all.py`).

- **Existence of `artifacts/tx3_f1/INT4_CONTRACT.md` and what to cite instead:**
  - **No:** `artifacts/tx3_f1/INT4_CONTRACT.md` does **not** exist in this tree (`c89d32bf4`); it exists only on the unmerged `tx3-f1` branch (`7a562b646`, along with `test_int4_reference_cpu.py` cited at `int4_reference.py:78`). Filed as `ENG9B-REV1-F04` (`NIT`).
  - **What it should cite instead:** `tensor_cuda/tests/int4_reference.py` (whose module docstring `:6-34` already states D1, L1–L3, and Proof D1/L), `tensor_cuda/src/kernels.cu:4775-4797, 4874-4879` (`int4_dequant_t_kernel` and `int4_linear`), and `docs/ENG9_S0_BACKLOG_SURVEY.md` §10 (`:247-294`) — or `INT4_CONTRACT.md` should be promoted into `docs/` (e.g. `docs/INT4_CONTRACT.md`) if the full SASS opcode table is meant to stay in-tree.

---

### 3. R-S1, `tc_signal`'s exit guard

- **Quiet-rule conditions and whether a real failure can ever be cleared without being written (`tc_signal/src/dlpack_operand.cpp:2107-2120, 2194-2197`):**
  - `exit_quiet_absent_device(st)` checks:
    1. `g_in_exit_runner` is `true`;
    2. `code = g_exit_absent_device != cudaSuccess` (set by `ExitDeviceWaitWindow` via `absent_device_code()` only when `!device_requested()`, and non-zero only for `cudaErrorNoDevice` or `cudaErrorInsufficientDriver` with `cudaDriverGetVersion == 0`);
    3. `!g_device_requested`;
    4. `st.q.empty()`;
    5. `st.unreported_count == 0 && st.unraisable_unreported == 0 && d.unnamed == 0 && d.leaked_managers == 0`;
    6. `st.prior_unreported == 0 || st.prior_error == code`;
    7. `!d.query_failed || d.query_error == code`;
    8. `d.rec[i].err == code` for all `0 <= i < d.n`.
  - **Can a real failure be cleared without being written?**
    - Every pending entry (`!st.q.empty()`), leaked manager (`d.leaked_managers != 0`), deferred release-path failure (`st.unreported_count != 0`), and unraisable failure (`st.unraisable_unreported != 0`: failed completion-event query/record/create/destroy, failed exit marker event, failed `DeviceGuard` restore) forces `exit_quiet_absent_device` to return `false`, and also requires a prior op that already set `g_device_requested = true`. None of those can be cleared without being written.
    - **However, two error classes CAN be cleared without being written:**
      1. **Concurrent/re-entrant public `tc_signal.synchronize()` (`ENG9B-REV1-F01`, MAJOR):** When called on a daemon thread (or re-entrant Python callback) while `ExitDeviceWaitWindow` is open (`g_in_exit_runner == true`) in a device-less process with `g_device_requested == false`, public `tc_signal.synchronize()` hits `exit_quiet_absent_device(st) == true`, clears its `cudaErrorNoDevice` failure, and returns `None` instead of raising `RuntimeError`.
      2. **Pre-existing non-`NoDevice` error in the thread's CUDA last-error slot (`ENG9B-REV1-F02`, MINOR):** Because `ExitDeviceWaitWindow` calls `absent_device_code()` *before* `synchronize_and_release_all()` peeks `prior = cudaPeekAtLastError()`, a failing `cudaGetDeviceCount(&n)` (`cudaErrorNoDevice`) overwrites any pre-existing non-`NoDevice` error in the thread's slot (e.g. `cudaErrorInvalidValue = 1` under `eng8_fakert.so` / fault-injection shims, or after device loss), making `st.prior_error == code` and silently clearing the pre-existing error at exit (`probe_p4_all.py` `slot_clobber_witness`).

- **Marking of entry points (`g_device_requested`) and the author's four-function list (`ENG9B-REV1-F03`, MINOR):**
  - **Not every entry point that does device work is marked, and the author's list has two inaccuracies:**
    1. `fp32_divide_probe` (`bindings.cpp:708` -> `divide_probe` at `:364-365`) **does** call `drain_completed()` as its first statement, so it **does** mark `g_device_requested = true` before any operand/device failure.
    2. **`_conv_backward_config(int device)` (`bindings.cpp:693-707` -> `conv_backward.cu:291-296`)** was omitted from the author's list and **does not** mark `g_device_requested`, even though `StrictGemm::initialize()` (`conv_backward.cu:40-49`) switches devices (`DeviceGuard`), creates a cuBLAS handle, **allocates 8 MiB of device memory via `cudaMalloc`**, sets the cuBLAS workspace, queries `cudaDeviceGetAttribute`, and runs an unchecked/unconsumed `cudaFree(workspace_)` in `~StrictGemm()` (`:56`) on initialization failure.
    3. `cublas_config` (`bindings.cpp:716`, `conv.cu:290`), `lstm_cublas_config` (`lstm_bindings.cpp:280`, `lstm.cu:277`), and `build_info` (`bindings.cpp:730`, `conv.cu:309`) also call CUDA (`DeviceGuard` / `cublasCreate` / `cudaRuntimeGetVersion` / `cudaGetDevice`) without marking `g_device_requested`.
    4. At the Python public API layer, `conv1d_backward` and `conv_transpose1d_backward` (`tc_signal/_conv_backward.py:150-160, 235`) call `libcudart.so.12`'s `cudaGetDevice` via `ctypes` (`_current_cuda_device()`) *before* `_C._conv_backward_run`, raising `RuntimeError` without consuming the slot error and without marking `g_device_requested`.
  - **Can any of them leave a record that the quiet rule then hides?**
    - Any `DeviceGuard` restore failure during unwinding records `st.unraisable_unreported = 1` (`cuda_guard.h:163`), which `exit_quiet_absent_device` checks (`st.unraisable_unreported != 0 -> return false`), so that record is **not** hidden.
    - On normal `RuntimeError` throws, `throw_after_consuming` (`cuda_guard.h:59-64`) consumes the slot and raises directly to the caller (though exit stays quiet afterward, unlike after `synchronize()`).
    - **Exception:** Under P1T-FIX8 sweep (k) (`cuda_guard.h:51-64`), if constructing the `std::runtime_error` in `build_info`, `cublas_config`, `lstm_cublas_config`, or `_conv_backward_config` throws `std::bad_alloc`, the caller receives only `MemoryError` and the CUDA error is intentionally left in the thread's slot so `synchronize()` at exit reports it. Because `g_device_requested` was never set, `exit_quiet_absent_device` silently clears that unconsumed `cudaErrorNoDevice` (and, combined with `ENG9B-REV1-F02`, any non-`NoDevice` slot error clobbered by `absent_device_code()`, including `~StrictGemm()`'s unchecked `cudaFree`) at exit.

- **Thread-safety under concurrent use given `std::memory_order_relaxed`:**
  - **Memory visibility:** Every store and load of `g_device_requested`, `g_exit_absent_device`, and `g_in_exit_runner` (`bindings.cpp:481-487`; `dlpack_operand.cpp:1868-1876, 2108-2110, 2149, 2180`) executes while holding the Python GIL. CPython's GIL mutex provides acquire-release synchronization across threads whenever the GIL changes hands, so `memory_order_relaxed` does not suffer hardware stale-read or data-race UB across GIL handoffs.
  - **Concurrency / interleaving safety: UNSAFE (`ENG9B-REV1-F01`).** `ExitDeviceWaitWindow` does **not** hold the GIL continuously for its lifetime: `_release_pending_at_exit` executes Python bytecodes (and `_exit_close_admission` releases the GIL via `PyEval_SaveThread` when waiting on in-flight callbacks) while the global `g_in_exit_runner` is `true`. Another thread acquiring the GIL during that window and calling public `tc_signal.synchronize()` observes `g_in_exit_runner == true`, skips setting `g_device_requested`, and erroneously takes the quiet-exit return (`None` instead of `RuntimeError`), reproduced in `probe_tcs_exit.py` `p2a_daemon`.

- **Public `synchronize()` with no device and the six existing exit-message tests:**
  - **Single-threaded public `synchronize()` outside the exit window:** Still raises `RuntimeError` naming `cudaGetDevice` and `cudaErrorNoDevice`, and sets `g_device_requested = true` so exit also logs (`test_eng9b_exit.py::test_public_synchronize_still_raises_and_exit_still_logs` passed on `SE`). (Inside the exit window, see `ENG9B-REV1-F01`.)
  - **All six existing exit-message tests still see their messages** (verified by source trace; none was imported or run directly under pytest per the L58 guard because `test_fix2_findings.py`, `test_fix7_findings.py`, and `test_fix8_findings.py` appear in the L58 `CUDA_VISIBLE_DEVICES` census):
    1. `tc_signal/tests/test_fix2_findings.py:155` (`test_n1_atexit_hook_logs_instead_of_raising`): `_N1_NO_DEVICE` (`:132-141`) calls public `ts.synchronize()` before exit, setting `g_device_requested = true`, so `exit_quiet_absent_device` returns `false` and stderr logs `tc_signal: synchronize() at exit failed (RuntimeError... cudaErrorNoDevice...)`.
    2. `tc_signal/tests/test_fix7_findings.py:292` (`test_fix7_v701_exit_hook_closes_and_waits_without_a_visible_gpu`): `_EXIT_SCRIPT` registers `start` with `atexit` *after* importing `tc_signal` (`:230`), so LIFO `atexit` order runs `start()` *before* `_exit_hook_runner`. `start()` spawns `worker` calling `_C.rint_run(x, out)` and waits on `started.wait(10)` (`:227-228`); `rint_run` (`m4_bindings.cpp:355`) calls `drain_completed()` first, setting `g_device_requested = true` before `_exit_hook_runner` begins.
    3. `tc_signal/tests/test_fix7_findings.py:303` (`test_fix7_v701_exit_hook_closes_when_synchronize_raises_anything`): GPU-only test (`:46`), `start()` sets `g_device_requested = true`, and `Proxy.synchronize` (`:199`) raises injected Python `RuntimeError` / `MemoryError` directly in Python.
    4. `tc_signal/tests/test_fix7_findings.py:356` (`test_fix7_sweep_i_exit_close_step_raising_after_the_close_is_logged_and_skips_nothing`): Same `_EXIT_SCRIPT` LIFO `start()` -> `_C.rint_run` -> `drain_completed()` -> `g_device_requested = true` before `_exit_hook_runner`, so `nogpu` still logs the `synchronize() at exit failed` line and `gpu` does not.
    5. `tc_signal/tests/test_fix7_findings.py:545` (`test_fix7_v701_exit_reports_a_failure_whose_message_could_not_be_allocated`): GPU-only (`:46`), calls `ts.rint(...)` (`g_device_requested = true`, pending entry) and injects `cuda:sync` (`cudaErrorLaunchFailure`).
    6. `tc_signal/tests/test_fix8_findings.py:458` (`test_fix8_v802_report_the_hook_wrote_is_not_repeated`): GPU-only (`:45`), `_EXIT_SCRIPT` (`:398-401`) calls `ts.rint(x)` + `_C._test_inject(['cuda:event_query'])` + `ts.rint(x)` (`g_device_requested = true`, `st.unraisable_unreported == 1`, `cudaErrorLaunchFailure`).

- **Does `absent_device_code()` call the runtime in a process that never asked for a device, and can it leave an error in the runtime's slot (`tc_signal/src/bindings.cpp:466-482`)?**
  - **Yes to both (`ENG9B-REV1-F02`).**
  - When a process only ran `import tc_signal` (`device_requested() == false`), `ExitDeviceWaitWindow` (`:481`) calls `absent_device_code()`, which calls `cudaPeekAtLastError()` and `cudaGetDeviceCount(&n)` (plus `cudaDriverGetVersion(&v)` if `e == cudaErrorInsufficientDriver`). (Note: Base `b64eeb39d` also called `cudaPeekAtLastError()` and `cudaGetDevice()` at exit via `synchronize_and_release_all()`.)
  - When `e == cudaErrorNoDevice` (`:470`) or `e == cudaErrorInsufficientDriver && v == 0` (`:473`), `absent_device_code()` returns `e` **without** calling `cudaGetLastError()`. Under real `libcudart.so.12` with `CUDA_VISIBLE_DEVICES=99`, the runtime's lazy init already permanently latches `cudaErrorNoDevice` (`100`) on the first `cuda*` call (`p1a`), and normal `_release_pending_at_exit` calls `C.synchronize()` next; however, if `_exit_hook_runner` runs a hook that does not call `C.synchronize()` (or under a runtime stand-in where `slot_before == 0`), `absent_device_code()` leaves `100` in the thread's slot (`p3b_slot_dirty`: `slot_before=0 -> slot_after=100`). Conversely, when `before != cudaSuccess`, `cudaGetDeviceCount` overwrites `before` in the slot (`slot_clobber_witness`).

---

### 4. R-G1 (`tensor_cuda/tensor_cuda/nn.py`)

- **Yes:** `git diff b64eeb39d c89d32bf4 -- tensor_cuda/tensor_cuda/nn.py` deletes **one comment line only** (`# Explicit extent: NDArray::reshape does not infer -1.` at `nn.py:610` in `b64eeb39d`); line 610 in `c89d32bf4` (`g = x.reshape([N, self.G, (C // self.G) * math.prod(spatial)])`) and all executable AST nodes are unchanged.

---

### 5. Tests and Stand-In Faithfulness

- **Do the new tests check what their names say, and can any pass trivially or pass on Base (`b64eeb39d`) when it should fail?**
  - `tensor_cuda/tests/test_eng9b_row0.py`:
    - `test_row0_overflowing_bound_refused_before_cuda` (`:85-90`, 9 rows: 3 entries $\times$ `(L, row0) in {(1, 2^63-1), (2, 2^63-1), (2, 2^63-2)}`): checks both the exact refusal message and `calls == 0` under `eng8_fakert.so`. None can pass on Base (`b64eeb39d`), where `row0 + L` wraps negative, `validate()` does not throw, and the call makes 24–26 CUDA runtime calls before failing at `cublasLtCreate: cuBLAS status 1`. (Note: skips when a real GPU is visible via `pytestmark` at `:36`, by design for a CPU stand-in test.)
    - `test_row0_boundary` (`:93-99`, 3 rows): checks `row0 = full_lq - L` (`1`) passes `validate()` (`calls > 0`, message not ending in `MSG`) and `row0 = full_lq - L + 1` (`2`) is refused with `calls == 0`. Passes on both Base and Build E by design (regression/mutant-killing boundary pin for off-by-one mutant `mN2`).
    - *Coverage boundary:* `test_eng9b_row0.py` tests `is_causal=True` (R-N1) only, matching its docstring; non-causal `chunk_row0` (R-N2) has no observable effect without UBSan and is covered only by Gate GB2 (`scripts/eng9b_rows.py`), not by a pytest test on a non-UBSan build.
  - `tc_signal/tests/test_eng9b_exit.py`:
    - `test_import_only_exit_is_quiet` (`:59-61`): asserts `'tc_signal:' not in r.stderr` and `rc == 0` for a child that imports `tc_signal` with no device and exits. Fails on Base (`b64eeb39d`), where exit writes `tc_signal: synchronize() at exit failed...`; passes on `SE`.
    - `test_injected_exit_failure_is_still_logged` (`:64-67`): arms `_C._test_inject(['cuda:current_device'])` (keeping `g_device_requested == false`) and verifies `cudaErrorLaunchFailure` is still logged at exit (kills `mS1`; passes on Base and `SE` as an invariance control).
    - `test_public_synchronize_still_raises_and_exit_still_logs` (`:70-73`): verifies public `ts.synchronize()` raises `RuntimeError` (`cudaErrorNoDevice`) and that exit then also logs (kills `mS2`; passes on Base and `SE` as an invariance control).
    - *Gap:* Does not test concurrent `ts.synchronize()` during exit (`ENG9B-REV1-F01`) or a pre-existing non-`NoDevice` thread-slot error at exit (`ENG9B-REV1-F02`).
  - `tensor_cuda/tests/test_eng9b_verdict_import.py`:
    - `test_import` (`:13-27`): parses and imports all 14 `scripts/eng9b_*.py` scripts under `python3 -B -P`, asserting `eng9b_gpu_step.py` fails closed with `"not inside a held forge-gpu-run lease"` when no GPU lease is held (`L125`) and the remaining 13 exit 0. Non-trivial; passed on CPU (`rc=0`).
  - `tensor_cuda/tests/test_int4_linear.py`:
    - `test_int4_dequant_matches_reference` (`:42-60`) and `test_int4_linear_matches_dense_matmul` (`:63-89`) check bitwise `D1` (`0` uint16 mismatches), bitwise composition `int4_linear == matmul(x, int4_dequant)`, determinism, finiteness, and Higham's bound on GPU (requiring a GPU; Note: Base's *kernel* `kernels.cu:4795` already implemented `D1`, so the ported test passes on both Base and E's device binaries while killing double-rounding kernel mutant `mT1`, which Base's `1e-2` tolerance test survived). `test_quant_reconstruction_is_sane` (`:91-101`) is a pure-NumPy host sanity check of `quantize_ref`/`dequant_ref` (`rel_err < 0.15`) and passed on CPU (`rc=0`).

- **Is the stand-in (`tensor_cuda/tests/support/eng8_fakert.c`) faithful for the calls these tests use?**
  - **Yes, for everything `test_eng9b_row0.py` asserts**, with two explicit boundaries:
    1. `eng8_fakert.c` faithfully models host-backed 256-byte-aligned `cudaMalloc`/`cudaMallocAsync`, `cudaMemcpy`/`cudaMemcpyAsync`, `cudaLaunchKernel` recording, 2-device per-thread `g_dev`, and per-thread `g_slot` (`cudaGetLastError` / `cudaPeekAtLastError`). Because `validate()` and `validate_cached_k()` read only host `NDArray` metadata (shapes, dtypes, devices) and never read device-computed element values, stubbing kernel execution does not affect `validate()` paths.
    2. *Boundary (a):* `cudaGetLastError` and `cudaPeekAtLastError` (`eng8_fakert.c:66-67`) do not call `inj()` and therefore do not increment `eng8_calls()`; this does not mask anything in `validate()`, which makes zero CUDA calls of any kind, while the first post-`validate()` allocation/launch immediately increments `eng8_calls()`.
    3. *Boundary (b):* `eng8_fakert.c` interposes `libcudart` only, not `libcublasLt`, so calls accepted by `validate()` stop at `cublasLtCreate: cuBLAS status 1` after 24–26 runtime calls; `test_row0_boundary` (`test_eng9b_row0.py:97`) properly accounts for this by asserting `not message.endswith(MSG)` and `calls > 0`.
  - (`test_eng9b_exit.py` does not preload `eng8_fakert.c`; it runs against real `libcudart.so.12` with `CUDA_VISIBLE_DEVICES=99`.)

---

### 6. New Defects Anywhere in the Diff

- **Yes, in `tc_signal` (B2) and test metadata:**
  1. **`ENG9B-REV1-F01` (MAJOR — `tc_signal/src/dlpack_operand.cpp:2180`):** Race / false success in public `tc_signal.synchronize()` when called on another thread (or re-entrantly) while `ExitDeviceWaitWindow` is active (`g_in_exit_runner == true`) with no CUDA device and `g_device_requested == false` — returns `None` instead of raising `RuntimeError`.
  2. **`ENG9B-REV1-F02` (MINOR — `tc_signal/src/bindings.cpp:466-477`):** `absent_device_code()` clobbers any pre-existing non-`NoDevice` error in the thread's CUDA last-error slot when `cudaGetDeviceCount` fails with `cudaErrorNoDevice` (defeating `dlpack_operand.cpp:2115`), and leaves `cudaErrorNoDevice` unconsumed on early returns when `before == cudaSuccess`.
  3. **`ENG9B-REV1-F03` (MINOR — `tc_signal/src/bindings.cpp:693-743`, `tc_signal/src/lstm_bindings.cpp:280`, `tc_signal/tc_signal/_conv_backward.py:150-160`):** Unmarked device-touching entry points (`_conv_backward_config`, `cublas_config`, `lstm_cublas_config`, `build_info`, `conv1d_backward`, `conv_transpose1d_backward`) keep `g_device_requested == false`, hiding unconsumed slot errors at exit if `throw_after_consuming` throws `std::bad_alloc`.
  4. **`ENG9B-REV1-F04` (NIT — `tensor_cuda/tests/test_int4_linear.py:9`, `int4_reference.py:4,78`):** Dangling citations to `artifacts/tx3_f1/INT4_CONTRACT.md` and `test_int4_reference_cpu.py`.
  5. **`ENG9B-REV1-F05` (NIT — `tc_signal/src/bindings.cpp:466`, `dlpack_operand.cpp:2107`):** Missing code-site Prior Art comment in `tc_signal/src/`.
- **No new defects in `tensor_cuda/src/gemm_apa.cu` or `tensor_cuda/tensor_cuda/nn.py`.**

---

## Operand & `CUDA_VISIBLE_DEVICES` Censuses

### L58 `CUDA_VISIBLE_DEVICES` Census (`tensor_cuda/tensor_cuda`, `tensor_cuda/tests`, `tc_signal`)
- `tensor_cuda/tensor_cuda`: **0 hits.**
- `tc_signal/tc_signal` and `tc_signal/src`: **0 hits.**
- `tensor_cuda/tests` (23 files with hits — none imported by any probe): `test_apa_ds1def_host.py`, `test_apa_p1_tickets.py`, `test_apa_p1f1_cpu.py`, `test_apa_pf2_nonfinite.py`, `test_bwd_r1_bf16.py`, `test_bwd_r1_core.py`, `test_bwd_r1_hook.py`, `test_bwd_r4_checkpoint_revision.py`, `test_bwdf1_copy_ops.py`, `test_bwdf1_zero_extent.py`, `test_bwdf2_fixes.py`, `test_bwdf3_fixes.py`, `test_bwdf4_hardening.py`, `test_dlpack.py`, `test_eng3_f3.py`, `test_eng3_host.py`, `test_eng4_matmul.py`, `test_eng5s_status_checks.py`, `test_eng6_operand_contracts.py`, `test_eng8a_gpu.py`, `test_eng8a_stand_in.py`, `test_eng8h_host_guard.py`, `test_narrow_f1_refusals.py`, `test_narrow_f2_refusals.py`, `test_narrow_f3_refusals.py`, `test_narrow_i1_refusals.py` (26 files total).
- `tc_signal/tests` (9 files with hits — none imported by any probe): `bwd_r2_support/cases.py`, `bwd_r3_support/cases.py`, `test_bwd_r2_paths.py`, `test_bwdf1_hardening.py`, `test_fix2_findings.py`, `test_fix3_findings.py`, `test_fix5_findings.py`, `test_fix6_findings.py`, `test_fix7_findings.py`, `test_fix8_findings.py` (10 files total).

### Operand Census 1: `apa_gemm_selective_*` Callers
- **In-package definitions & wrappers:**
  - C++ declarations/definitions: `tensor_cuda/include/tc/core.h:586-603`, `tensor_cuda/src/gemm_apa.cu:615, 632, 782, 790`.
  - pybind11 bindings: `tensor_cuda/src/bindings.cpp:2549` (`apa_gemm_selective_attention`), `:2562` (`apa_gemm_selective_attention_cached`), `:2578` (`apa_gemm_selective_quantize_k`), `:2583` (`apa_gemm_selective_stats`), `:2588` (`apa_gemm_selective_debug`).
  - Python public wrappers: `tensor_cuda/tensor_cuda/__init__.py:1269-1329`, exported in `__all__` at `:1577-1579`.
- **In-package tests & scripts:**
  - Tests: `tensor_cuda/tests/test_apamq_sb1.py:34,190,244,276,290,292,293,306`, `tensor_cuda/tests/test_eng8a_gpu.py:396`, `tensor_cuda/tests/test_eng8a_stand_in.py:141`, `tensor_cuda/tests/test_eng9b_row0.py:23,51,56-59`.
  - Scripts: `scripts/apamq_e1_sweep.py:274`, `scripts/apa_ds1def_probe.py:39-40`, `scripts/eng5s_catalogue.py:115,338-349`, `scripts/eng7_census.py:15-16`, `scripts/eng7_step.py:94,99`, `scripts/eng8af{1,2,3,4}_host_proof.py`, `scripts/eng8h_catalogue_eng5.py:112,335-346`, `scripts/narrowf{1,2,3}_gpu_cases.py`, `scripts/narrowi1_{gpu_cases,rows}.py`, `scripts/eng9b_{gb0,gpu_child,gpu_line,gpu_verdict,host_proof,rows}.py`.
- **Consumer roots (grep only):**
  - `/mnt/ForgeRealm/Project-Voice/engine`: **0 hits.**
  - `/mnt/ForgeRealm/GRAPA-Native-LLM`: **0 active consumer callers** (only archived patch copies in `artifacts/bp_census_1/engine_patch/src/bindings.cpp:763-801` and worktree mirrors).
  - `/mnt/ForgeRealm/GraftRepository/core`: **3 hits in 1 file** — `core/gemma4_tc.py:87` (`hasattr(tc, "apa_gemm_selective_attention")`), `core/gemma4_tc.py:591` (non-causal decode, default `row0=0`), and `core/gemma4_tc.py:676` (causal prefill, `Lq=S_all, row0=position_offset`).

### Operand Census 2: `tc_signal` Exit Path & Consumer Imports
- **In-package exit path:**
  - `tc_signal/tc_signal/__init__.py:248-367` (`_release_pending_at_exit`, registered via `atexit.register(_C._exit_hook_runner, _release_pending_at_exit)` at `:367`).
  - `tc_signal/src/bindings.cpp:385-624, 747-783` (`raw_exit_close_admission`, `absent_device_code`, `ExitDeviceWaitWindow`, `raw_exit_hook_runner`, `raw_exit_report_written`, `_tc_signal.synchronize`).
  - `tc_signal/src/dlpack_operand.cpp:1864-1877, 2077-2220` (`g_device_requested`, `g_exit_absent_device`, `drain_completed`, `exit_quiet_absent_device`, `exit_log_unreported`, `exit_log_unwritten_report`, `synchronize_and_release_all`).
  - In-package exit tests: `tc_signal/tests/test_fix2_findings.py:152-158`, `tc_signal/tests/test_fix5_findings.py`, `tc_signal/tests/test_fix6_findings.py`, `tc_signal/tests/test_fix7_findings.py:271-650`, `tc_signal/tests/test_fix8_findings.py:380-470`, `tc_signal/tests/test_eng9b_exit.py:1-74`, `tc_signal/tests/fix3_native_harness.cpp:265,292,305`.
- **Consumer roots (grep only):**
  - `/mnt/ForgeRealm/Project-Voice/engine`: **11 import sites** across `kokoro_tc/model.py:376`, `kokoro_tc/tail_vjp.py:80`, `kokoro_tc/unit_dose_parity.py:320`, `kokoro_tc/tools/d6p.py:297`, `kokoro_tc/tests/test_tail_vjp.py:170,175`, `kokoro_tc/tests/test_edited_weights.py:75,76`, `kokoro_tc/tests/test_guards.py:86,87`, `kokoro_tc/tests/test_grad.py:285,286` (none calls `_release_pending_at_exit` or `_exit_hook_runner` directly; every process importing `tc_signal` triggers the `atexit` hook automatically).
  - `/mnt/ForgeRealm/GRAPA-Native-LLM`: **0 hits.**
  - `/mnt/ForgeRealm/GraftRepository/core`: **0 hits.**

---

## Probe Commands, Exit Codes, and Outputs

All probes ran on CPU with `CUDA_VISIBLE_DEVICES=99`, `TMPDIR=/tmp/eng9brev1_scratch`, `PYTHONDONTWRITEBYTECODE=1`, `nice -n 19`, and `timeout`. Build E module sha256 (`tensor_cuda/build-eng9b/E/pkg/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so`): `2c362061f9928f070d45136a2a498d1cd52f77b503baef9b10da823ecefffa7a`. `tc_signal` SE module sha256 (`tc_signal/build-eng9b/SE/pkg/tc_signal/_tc_signal.cpython-312-x86_64-linux-gnu.so`): `7282da048ce56812f33c4a07d41ad9d9fba96ed914d53f6b2bcb7b8cf774c566`.

| # | Command | Exit Code | Key Output |
|---|---|---|---|
| 1 | `TMPDIR=/tmp/eng9brev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.../tensor_cuda/build-eng9b/E/pkg nice -n 19 timeout 120s python3 -B -P -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9brev1_scratch/pt_row0_1 '.../tensor_cuda/tests/test_eng9b_row0.py::test_row0_overflowing_bound_refused_before_cuda[1-9223372036854775807-apa_gemm_selective_attention]'` | `0` | `1 passed in 2.95s` |
| 2 | `TMPDIR=/tmp/eng9brev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.../tensor_cuda/build-eng9b/E/pkg nice -n 19 timeout 120s python3 -B -P -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9brev1_scratch/pt_row0_2 '.../tensor_cuda/tests/test_eng9b_row0.py::test_row0_overflowing_bound_refused_before_cuda[2-9223372036854775806-apa_gemm_selective_attention_cached]'` | `0` | `1 passed in 1.41s` |
| 3 | `TMPDIR=/tmp/eng9brev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.../tensor_cuda/build-eng9b/E/pkg nice -n 19 timeout 120s python3 -B -P -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9brev1_scratch/pt_row0_3 '.../tensor_cuda/tests/test_eng9b_row0.py::test_row0_overflowing_bound_refused_before_cuda[1-9223372036854775807-apa_gemm_selective_debug]'` | `0` | `1 passed in 0.86s` |
| 4 | `TMPDIR=/tmp/eng9brev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.../tensor_cuda/build-eng9b/E/pkg nice -n 19 timeout 120s python3 -B -P -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9brev1_scratch/pt_row0_4 '.../tensor_cuda/tests/test_eng9b_row0.py::test_row0_boundary[apa_gemm_selective_attention]'` | `0` | `1 passed in 1.87s` |
| 5 | `TMPDIR=/tmp/eng9brev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.../tensor_cuda/build-eng9b/E/pkg nice -n 19 timeout 120s python3 -B -P -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9brev1_scratch/pt_verdict_imp '.../tensor_cuda/tests/test_eng9b_verdict_import.py::test_import'` | `0` | `1 passed in 2.69s` |
| 6 | `TMPDIR=/tmp/eng9brev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.../tc_signal/build-eng9b/SE/pkg nice -n 19 timeout 120s python3 -B -P -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9brev1_scratch/pt_exit_1 '.../tc_signal/tests/test_eng9b_exit.py::test_import_only_exit_is_quiet'` | `0` | `1 passed in 2.30s` |
| 7 | `TMPDIR=/tmp/eng9brev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.../tc_signal/build-eng9b/SE/pkg nice -n 19 timeout 120s python3 -B -P -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9brev1_scratch/pt_exit_2 '.../tc_signal/tests/test_eng9b_exit.py::test_injected_exit_failure_is_still_logged'` | `0` | `1 passed in 0.44s` |
| 8 | `TMPDIR=/tmp/eng9brev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.../tc_signal/build-eng9b/SE/pkg nice -n 19 timeout 120s python3 -B -P -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9brev1_scratch/pt_exit_3 '.../tc_signal/tests/test_eng9b_exit.py::test_public_synchronize_still_raises_and_exit_still_logs'` | `0` | `1 passed in 0.38s` |
| 9 | `TMPDIR=/tmp/eng9brev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.../tensor_cuda/build-eng9b/E/pkg nice -n 19 timeout 120s python3 -B -P -m pytest -q -p no:cacheprovider --basetemp=/tmp/eng9brev1_scratch/pt_int4_sane '.../tensor_cuda/tests/test_int4_linear.py::test_quant_reconstruction_is_sane'` | `0` | `1 passed in 1.44s` |
| 10 | `TMPDIR=/tmp/eng9brev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 120s python3 -B -P /tmp/eng9brev1_scratch/probe_tcs_exit.py` | `0` | `p1a`: real `libcudart.so.12` latches `100` (`cudaErrorNoDevice`); `p2a_daemon`: `DAEMON_SYNC_RETURNED_NONE` (`F01`); `p2b_reentrant`: `PUBLIC_SYNC_DURING_EXIT_RETURNED=None` (`F01`); `p3a_entries` / `p3c_conv_bwd`: 5 non-marking entries exit quiet (`F03`); `p3b_slot_dirty`: `slot_before=0 -> slot_after=100` (`F02`) |
| 11 | `TMPDIR=/tmp/eng9brev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 120s python3 -B -P /tmp/eng9brev1_scratch/probe_p4_all.py` | `0` | `slot_clobber_witness`: `slot_before_exit=1` (`cudaErrorInvalidValue`) silently erased (`stderr=""`, `F02`) vs `slot_clobber_control` reporting `cudaErrorInvalidValue`; `int4_check`: all 11 `(K, gs)` pairs incl. `(6,3)` & `(14,7)` and fp16 RNE boundaries match; `gemm_apa_check`: all 13 causal/non-causal `row0`/`Lq`/`window` edge rows verified |

*(Note: one initial `grep -rn` across `/mnt/ForgeRealm/GRAPA-Native-LLM` without file-type filters timed out at 120 s, exit `124`, on large non-source artifacts and was immediately re-run with `rg -n -t py -t cpp -t c -t cuda -t sh`, exit `0`.)*

### Checks Not Run (and Reason)
- **GPU execution of `test_int4_dequant_matches_reference`, `test_int4_linear_matches_dense_matmul`, `gemm_apa` kernels, and `tc_signal` GPU tests (`test_fix7_findings.py`, `test_fix8_findings.py`):** Forbidden by order (`No GPU: never run forge-gpu-run or compute-sanitizer. Never set CUDA_VISIBLE_DEVICES to a real device index`).
- **Direct pytest execution of `test_fix2_findings.py`, `test_fix7_findings.py`, `test_fix8_findings.py`:** Forbidden by L58 guard (`no probe imports a file with a hit` in the `CUDA_VISIBLE_DEVICES` census); verified by static reading instead.
- **Builds B / BU / EU / SB:** Excluded by L64 read-set discipline (`Single-test runs read the package, Build E's module, tc_signal SE and the stand-in build in TMPDIR`).

### Retained Scratch Files (No-Deletes Rule)
All temporary scripts, stand-in `.so`, pytest basetemps, and JSON outputs remain in `/tmp/eng9brev1_scratch/`:
- `/tmp/eng9brev1_scratch/eng9b.diff`
- `/tmp/eng9brev1_scratch/7a562b646_test_int4_linear.py`
- `/tmp/eng9brev1_scratch/7a562b646_int4_reference.py`
- `/tmp/eng9brev1_scratch/7a562b646_TX3_F1_REV3_REPORT.md`
- `/tmp/eng9brev1_scratch/7a562b646_INT4_CONTRACT.md`
- `/tmp/eng9brev1_scratch/censuses.txt`, `consumer_censuses.txt`, `tcs_exit_census.txt`
- `/tmp/eng9brev1_scratch/eng8_fakert.so`
- `/tmp/eng9brev1_scratch/probe_tcs_exit.py`, `probe_tcs_exit.json`
- `/tmp/eng9brev1_scratch/probe_p4_all.py`, `probe_p4_all.json`
- `/tmp/eng9brev1_scratch/pt_row0_{1,2,3,4}`, `pt_verdict_imp`, `pt_exit_{1,2,3}`, `pt_int4_sane`

---

## Prior art

- **Overflow-free signed bound rearrangement (`row0 > full_lq - L`) and 32-bit loop-induction overflow analysis:** SEI CERT C Coding Standard `INT32-C` ("Ensure that operations on signed integers do not result in overflow"). Taken: range-proving intermediate subtractions and loop increments in fixed-width signed types. Ours: the audit of `gemm_apa.cu`'s causal/non-causal paths and identification of the pre-existing `int q0` / `int j` loop limits.
- **Floating-point exactness of `D1 = RN16(RN32(s*q + z))` and binary16 RNE verification:** IEEE Std 754-2008 (`roundTiesToEven`, fused multiply-add, signed-zero sum rules); N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed. (SIAM, 2002), §3.1 (`gamma_K` dot-product error bound). Taken: dyadic-grid representability (`< 2^44` units of `2^-24` in binary64) and tie-to-even binade boundary checks. Ours: the independent multi-`group_size` (even/odd) and boundary probe (`probe_p4_all.py`).
- **CUDA Runtime per-thread error-slot semantics and `LD_PRELOAD` runtime interposition:** NVIDIA CUDA Runtime API 12.6 (`cudaPeekAtLastError` / `cudaGetLastError` per-thread overwrite and sticky initialization rules); ENG8-A host-memory runtime stand-in (`tensor_cuda/tests/support/eng8_fakert.c`, this repo); CPython 3.12 `atexit` and daemon-thread GIL scheduling (`Py_FinalizeEx`). Taken: the documented per-thread error-slot overwrite contract and `eng8_fakert.c`. Ours: the concurrent daemon-thread / re-entrant `synchronize()` witness (`probe_tcs_exit.py` `p2a_daemon`, `p2b_reentrant`) and the pre-existing slot-clobber witness (`probe_p4_all.py` `slot_clobber_witness`). Unverified external doc citations — lead to check: `"CERT C INT32-C"`, `"CUDA 12.6 Programming Guide 3.2.12 Error Handling"`.

---

## Files Read

1. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/AGENTS.md`
2. `/mnt/Shared/HOUSE_RULES.md`
3. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/orders/ENG9B_ENGINE_BACKLOG_FIXES.md`
4. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/docs/ENG9_S0_BACKLOG_SURVEY.md`
5. `7a562b646:tensor_cuda/tests/test_int4_linear.py` (via read-only `git show`)
6. `7a562b646:tensor_cuda/tests/int4_reference.py` (via read-only `git show`)
7. `7a562b646:docs/TX3_F1_REV3_REPORT.md` (via read-only `git show`)
8. `7a562b646:artifacts/tx3_f1/INT4_CONTRACT.md` (via read-only `git show`)
9. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tensor_cuda/src/gemm_apa.cu`
10. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tensor_cuda/src/gemm_apa_refine.cuh`
11. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tensor_cuda/src/bindings.cpp` (lines 1240–1305, 2530–2610)
12. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tensor_cuda/src/matmul.cu` (lines 270–391)
13. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tensor_cuda/src/kernels.cu` (lines 780–895, 960–1065, 4750–5050)
14. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tensor_cuda/include/tc/core.h`
15. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tensor_cuda/tensor_cuda/__init__.py` (lines 1260–1340)
16. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tensor_cuda/tensor_cuda/nn.py` (lines 595–635)
17. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tensor_cuda/tests/test_int4_linear.py`
18. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tensor_cuda/tests/int4_reference.py`
19. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tensor_cuda/tests/test_eng9b_row0.py`
20. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tensor_cuda/tests/test_eng9b_verdict_import.py`
21. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tensor_cuda/tests/support/eng8_fakert.c`
22. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/scripts/eng9b_gpu_step.py`
23. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/src/bindings.cpp`
24. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/src/dlpack_operand.h`
25. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/src/dlpack_operand.cpp`
26. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/src/cuda_guard.h`
27. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/src/conv.cu`
28. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/src/conv_backward.cu`
29. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/src/lstm_bindings.cpp`
30. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/src/lstm.cu`
31. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/src/m4_bindings.cpp`
32. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/src/norms.cu`
33. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/src/small_ops.cu`
34. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/tc_signal/__init__.py`
35. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/tc_signal/_lstm.py`
36. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/tc_signal/_norms.py`
37. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/tc_signal/_small.py`
38. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/tc_signal/_conv_backward.py`
39. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/tests/test_eng9b_exit.py`
40. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/tests/test_fix2_findings.py` (lines 130–200)
41. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/tests/test_fix7_findings.py` (lines 1–575)
42. `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b/tc_signal/tests/test_fix8_findings.py` (lines 380–500)

*(Excluded files confirmed never read: `artifacts/eng9b/REPORT.md`, any `LEDGER*` file, any `CHANGELOG.md`, `logs/`.)*
