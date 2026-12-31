# ENG-GDNC-M0-REV1 review (filed by the lead, verbatim from the seat's final message)

Order `bbf27b104`. Reviewer: Claude Opus 5.6 Agent seat (every served message `claude-opus-5-6`; no GPU command).
Author of the reviewed diff: Codex gpt-6.3-astra (ENG-GDNC-M0). Diff `9994ebc45..8a1bc85fe`, four product files.

---

# ENG-GDNC-M0-REV1: review of the memory readout, `9994ebc45..8a1bc85fe` (four product files)

The readings and the reset are correct on every success path I could trace. There is one blocking finding, on the failure path. Everything here is by reading; nothing was built or run. Line numbers are at `8a1bc85fe`.

## Findings

### F01, blocking: a failed `memory_stats()` or `reset_memory_high()` leaves its CUDA error behind, so a later, unrelated engine call raises

**Where:** `tensor_cuda/src/kernels.cu:250-253` (`memory_check`). Every CUDA call in the readout goes through it: lines 256, 259, 260, 267, 269 and 282.

**What is wrong:**
- `memory_check` throws on a failed status but never calls `cudaGetLastError()`. The runtime also records a failed call in the thread's last-error slot, and it stays there until it is read.
- The engine's `cuda_check_last` (`kernels.cu:154-160`) reads that slot after launches, copies and synchronizes. The next successful operation is then reported as failed, under the wrong name.
- This breaks "nothing else in the engine changes: no existing function's results".

**It is a known, closed defect class here:**
- `tensor_cuda/CHANGELOG.md`, ENG8-A, R-A2 (ENG-STALE-LAST-ERROR) records the rule: build the report, consume the slot, then throw.
- `docs/ENG9_S0_BACKLOG_SURVEY.md:57` counts 42 raise sites, all through consuming helpers. This diff adds the first that is not.
- `check_cuda_status` (`kernels.cu:166-174`), in the same file, already does it correctly. So does `bp::check` (`include/tc/bp_op_timing.h`), which wraps the same pool calls.

**Producing path** (a device or driver without memory-pool support):
1. NVIDIA documents that pool support must be queried (`cudaDevAttrMemoryPoolsSupported`). The engine tolerates its absence: `init_default_pool` (`:239-244`) consumes the failure, and with pooling off `Storage` uses raw `cudaMalloc` (`:322-323`).
2. `x = tc.tensor(a)` works.
3. `tc.memory_stats()` raises at `cudaDeviceGetDefaultMemPool` (`:260`), and the caller catches it.
4. `tc.tensor(a)` is called again. Its `cudaMemcpy` succeeds, then `cuda_check_last("from_host")` (`:1083`) raises `CUDA error at from_host: ...`.
5. The first `tc.synchronize()` after step 3 would fail the same way at `:210`, although its own synchronize succeeded.

**CPU reproduction, not run:** with `tests/support/eng8_fakert.c` preloaded, call `eng8_arm("cudaDeviceSynchronize", 1, <code>)`, then `tc.memory_stats()` inside a `try`, then `tc.tensor(a)`. That stand-in sets the slot on an injected failure.

**Reach:**
- It needs a non-sticky failure on a usable device. I know of no such failure in ordinary use on a card that supports pools.
- After a sticky error, or with no device, later CUDA calls fail anyway, so nothing changes there.
- I rate it blocking because it meets the order's definition (a change to an existing result, with a named path), not because it is likely.

**Minimal fix (stated, not made):** build the `runtime_error`, call `cudaGetLastError()`, then throw. Alternatively, route the calls through `check_cuda_status`, which adds "failed: " and the error name to the message. The current test matches only the function and call prefix, so it would still pass.

### F02, nit: an open "Unverified — lead to check" note ships in product code

**Where:** `kernels.cu:248-249`.

**What is wrong:** the note can now be closed. The CUDA Programming Guide, section 4.3.4.3 "Resource Usage Statistics", documents the four counters. It also documents the reset: "resetting the watermarks will make them take on the current value".

**Sequence:** none, it is comment text only.

## Categories with nothing to report

- **Wrong readings:** none.
- **Partial values:** none. The struct is local, and any failure throws before the dict is built.
- **Memory unsafety:** none.
- **Changes to existing code:** none on the success path. The diff only adds code, apart from two names in `__all__`. No default or allocation path is touched.
- **Minor defects:** none.

## The boundary

| Case | Result |
|---|---|
| No device or no context | Refused: `RuntimeError` naming the function and the first failing call. With a device present, the first call creates the context. |
| Device other than 0 current | Handled. The synchronize, device query, pool and `cudaMemGetInfo` all use the calling thread's current device, where the engine also allocates. |
| Pooling on | Handled. `cudaMallocAsync(..., 0)` (`:322`, `:335`, `apa_spo/packed_launcher.cuh:102,107`) uses the device's current pool, which is the default pool unless someone replaces it. |
| Engine-created pools | There are none. No `cudaMemPoolCreate`, `cudaDeviceSetMemPool` or `cudaMallocFromPoolAsync` in the engine. |
| Pooling off | Correct per the spec. Raw `cudaMalloc` memory (weights, and anything allocated while off) shows only in `device_free`, never in the pool counters. |
| Pool replaced by the host process | If other code calls `cudaDeviceSetMemPool`, engine allocations leave the default pool and the counters miss them. The spec names the default pool, so this is not a finding. |
| Pool shared with other libraries | Their default-pool allocations are counted too. Also per the spec. |
| Reset semantics | Correct. The header accepts only zero, the code passes a 64-bit zero, and NVIDIA documents that the marks then take the current value. |
| Failure halfway through a reset | It raises with the used mark already reset and the reserved mark not. The spec does not forbid this. |
| Integer widths | Correct. The attributes are 64-bit unsigned and read into `uint64_t`; `size_t` and `uint64_t` become Python ints without narrowing. |
| Thread safety | No shared state. Both functions hold the GIL while synchronizing, as `tc.synchronize()` does, and the engine queues no host callback that could deadlock on it. |
| Concurrent native threads | The six values are not one atomic snapshot. Each high mark is read after its current value, so high stays at or above current unless another thread resets in between. |
| Sticky CUDA error | Refused on every call, at `cudaDeviceSynchronize`. |
| Earlier non-sticky error already in the slot | Readings are still correct and the slot is left untouched. |
| Side effect of the synchronize | It can release idle pool memory above the release threshold, so `pool_reserved_current` is the value after that release. The spec requires the synchronize. |

## Outside the diff, not counted

`tensor_cuda/tests/test_gdnc_m0_memory_stats.py` never makes a pooled allocation, so in a fresh process its pool checks compare 0 with 0. A reset that did nothing would pass. It also does not check the error slot after a refusal, which is why it cannot see F01.

## Prior art

- **F01:** the CUDA Runtime error model (`cudaGetLastError` returns and resets the last error), and the engine's own R-A2 rule from ENG8-A. Nothing here is mine.
- **Reset semantics:** NVIDIA CUDA Programming Guide, section 4.3.4.3, read for this review.

blocking: 1, minor: 0, nit: 1