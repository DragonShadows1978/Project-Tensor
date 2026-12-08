<!-- APA-DS1DEF-REV1 blind review (opus55-high Agent seat, order c81432935), final message filed verbatim by the lead. -->

## APA-DS1DEF-REV1: blind review of the ApaDecodeSession product (6010c96e to f5a31c2b3)

**Verdict: no BLOCKING finding. One MAJOR, three MINOR, three NIT, five questions.**

On CPU I found no wrong result, crash or memory-unsafe path that a caller of the public `ApaDecodeSession` can reach. The MAJOR is the new product test file: it errors on all 63 of its tests outside the DS1DEF harness, so after a merge it breaks the production suite. All P line numbers below are from `f5a31c2b3`, which matches the P export byte for byte (Probe 0).

### Findings

**MAJOR-1. The product test file only runs inside the harness; in a plain production run all 63 tests error.**
- **Where:** `tensor_cuda/tests/test_apa_ds1def_host.py:9-14` (the `trace` fixture) and `:101` (`from _ds1def_host import descriptor`).
- **Producing path:** after the merge, any production suite run collects this file, for example `pytest tensor_cuda/tests` (the G7 lane). That run has no `LD_PRELOAD` and no `_ds1def_host` on `sys.path`.
  - The fixture's `lib.ds1def_trace_start` lookup raises `AttributeError: python3: undefined symbol: ds1def_trace_start`.
  - Those symbols exist only in the harness library `scripts/apa_ds1def_harness/cuda_trace.cpp`.
  - The module `_ds1def_host` exists only in the harness file `scripts/apa_ds1def_harness/host_operands.cpp`.
- **Evidence:**
  - Probe 1: 63 errors on the P export without the preload; 63 passed with it.
  - G7's CPU lane never ran this file in production form: `scripts/apa_ds1def_cpu.py:95-96` adds `--ignore=tensor_cuda/tests/test_apa_ds1def_host.py` to every suite lane.
  - So "identical per-test outcomes B vs P" holds only because the file was excluded.
- **Effect:** after promotion, 63 standing ERRORs appear in the production CPU suite. The refusal witnesses the file claims to provide can run nowhere except under the harness.
- **Minimal fix (stated, not done):** skip when the trace symbols or `_ds1def_host` are missing, or move the file under the harness.

**MINOR-1. Any Python caller can run flag-free pitched EB3 decode, and the packed append, on its own buffers through the private bindings.**
- **Where:** `bindings.cpp:3150-3163` (`_session_append`, `_session_decode`) to `eb3.cuh:1166-1175` (`session=true`).
- **Producing path:** with `TC_APA_SP` unset, call `tensor_cuda._spo2._session_decode(q, K, V, codes, scales, rot, cb, visible, False)` with any caller-owned tensors.
  - It passes every host check and reaches the device query.
  - The legacy `eb3_run_pitched` with the same arguments refuses at the flag (Probe 2).
- **What still holds:**
  - The profile is fixed natively: row carry, delta 8.1, variant 0, scale 1/sqrt(128), no sinks, BF16, D = VD = 128, G from 2 to 8.
  - Memory is bounded by `apa_ds1_row` and `apa_ds1::visible`.
- **What does not:**
  - Admission is not tied to a session object: K/V/codes coherence and ownership are the caller's.
  - These entries raise refusals without the `ApaDecodeSession: ` prefix, for example `apa_ds1: S exceeds capacity` and `packed append geometry/dtype/range mismatch` (Probe 2).
  - R2 allows "a new typed native session entry", so this may be compliant as written. **Lead ruling point:** whether an underscore binding over arbitrary buffers counts as "no user-supplied bypass".

**MINOR-2. The tests do not kill most plausible broken versions of the session's own checks, and several frozen refusals have no witness anywhere.**
- **Evidence:** Probe 5 took 13 single-line mutants of `apa_decode_session.py` and ran each against `test_apa_ds1def_host.py` with the harness preload.
  - Only M13 was killed (dropping `_check_owner` before decode).
  - **No witness in the test file or in `session_gpu.py`** (grep, Probe 6):
    - the 3 range clauses (lines 58-60);
    - capacity computed with max instead of min (line 56);
    - the overlap refusal (lines 138-144);
    - the 8-byte query alignment refusal (lines 163-164);
    - the pickle guard (line 87);
    - the GQA upper bound 8 changed to 9 (line 54);
    - the `requires a packed EB3 build` refusal (line 64).
  - **Witnessed only by the GPU lifecycle line** (`session_gpu.py:185,194`): dropping the append capacity check (line 135) and dropping the binding check in append (line 137).
  - **Expected to be caught by the GPU identity lines:** swapping K and V in decode (line 166) and not advancing the visible length (line 147).
- **Why it is not worse:** each surviving guard has a native backstop (storage identity at `packed_launcher.cuh:236`, `apa_ds1_row`, `eb3.cuh:944`, `apa_spo_require_aligned`). A regression would turn into a late refusal without the prefix, not a memory error.
- **Selector-skipped environment checks:** the two legacy checks that the selector skips (`APA_FXTC1_VARIANT` at `eb3.cuh:929-930` and `APA_P1_EARLY_COUNTER` at `:938`) have no CPU witness on the legacy entries in the new test or in existing CPU tests. Probe 3 shows B = P today; nothing pins it.

**MINOR-3. The zero-CUDA-call assertions have no positive control in the test file.**
- **Where:** `test_apa_ds1def_host.py:25` asserts `ds1def_trace_calls() == 0` in all 63 cases.
- **Producing path:** if interposition stopped working (for example the module were linked against `CUDA::cudart_static`, or the preload were resolved after cudart), every assertion would pass vacuously.
- **Today it works:**
  - the module imports `cudaGetDevice@libcudart.so.12` dynamically (Probe 4);
  - my positive control counted 1 call (Probe 2, `ctor-cuda`).
- That control lives only in my probe, not in the test.

**NIT-1. The `stale append generation` check can never fire through the API.**
- `_publish` (line 93) sets `binding[0]` from the same `generation` value; `_check_binding` (lines 100-102) compares the two.
- It fires only if `_state` is edited by hand, as `session_gpu.py:190-192` does. It protects nothing as written.

**NIT-2. The name `capacity` means two different things.**
- The constructor argument `capacity` (line 42) is the K capacity.
- The property `capacity` (lines 79-80) returns min(K, V, packed).

**NIT-3. The prior-art year for the stream-ordered allocator is inconsistent.**
- `packed_launcher.cuh:67` says "CUDA 11.2 (2020)"; the existing `eb3.cuh:821` says "cudaMallocAsync, NVIDIA 2021".
- Unverified, lead to check; search "CUDA 11.2 release date stream ordered allocator".

### Answers to the order's nine questions

1. **Legacy unchanged: yes.**
   - The selector is a trailing defaulted `bool session=false` (`eb3.cuh:922`). It gates only the environment checks (`:926-931`), the knob (`:938`), the device query (`:991`), the allocator choice (`:1007-1008`) and the hooks-build hook (`:1033-1034`).
   - Census: the only caller passing `true` is `apa_session_decode` (`eb3.cuh:1173-1174`). The 15-argument overload (`:1153-1156`), `apa_eb3_run_pitched` (`:1158-1161`) and bindings `:3023/3039/3130/3138` all take the default.
   - No Python signature exposes the selector.
   - Probe 3: flag, variant and early-counter refusals, messages and CUDA call counts are identical on B and P.
   - Python callers can still reach the session native path through the private bindings (MINOR-1).
2. **Refusal order: yes for the public class.**
   - Probe 7: every Python refusal makes 0 CUDA calls.
   - Every path past the Python checks makes exactly 1 `cudaGetDevice` before the native device refusal (`eb3.cuh:990-991`, `packed_launcher.cuh:259-263`).
   - The order matches `STAGED_MANIFEST.json` `refusal_order`.
   - Every Python message and every session-native message starts with `ApaDecodeSession: `. The shared native descriptor checks do not, and they are reachable only through the private bindings.
3. **Memory safety: no defect found.**
   - Bounds: the Python min capacity (lines 56 and 135) plus a native check per buffer (`packed_launcher.cuh:246-250` and `apa_ds1_row` on K, V, codes and scales; decode at `eb3.cuh:978-983`).
   - Arithmetic: 64-bit and checked (`apa_ds1::mul`/`add`).
   - Kernel indexing: int64 (`eb3.cuh:276,294,371,381`; `packed.cuh:19-22,120`).
   - Aliasing: a Python byte-range check plus a native storage-identity check.
   - Rows past S: the bulk kernels read `count=min(C,S-start)`; prepare and pack touch only rows start to end-1.
4. **No hidden copy: none found.**
   - `_decode` passes `self._kv` and `self._workspace` directly (line 166).
   - The native call passes pitch = capacity x 128 (`eb3.cuh:1174`).
   - There are no slices, casts or concatenations.
5. **Bitwise contract: no divergence found.**
   - Session and compact differ only in addressing (`capacity`, row strides) and in the L2-prefetch budget flags.
   - The prefetch is non-semantic: XPF only issues `l2_prefetch` (`eb3.cuh:348-351`).
   - The scale literal equals float32(1/sqrt(128)), `0x3db504f3`.
   - The grid, `pk` and `nc` depend only on S.
6. **Lifecycle:**
   - decode or append before seed: refused;
   - a second seed: refused;
   - append past capacity: refused before CUDA, nothing published (Probe 7);
   - an exception mid-append: no publish and no revision bump (`mark_modified` is the last statement, `packed_launcher.cuh:284-285`), so only the invisible suffix is dirtied;
   - device change: refused after the one query;
   - stream: legacy stream only;
   - teardown: ordinary Storage frees, stream-ordered for session scratch.
7. **Admission: enforced exactly.**
   - Lines 54-55 for GQA, `_check_operands` for BF16, 128 and L = 1, `eb3.cuh:1173-1174` for row carry, delta 8.1 and variant 0, `:943-945` natively. No switch is needed.
   - Nothing else in the SP family is enabled, apart from MINOR-1.
8. **Bindings:**
   - Device, dtype, rank and capacity are checked natively.
   - `std::invalid_argument` maps to ValueError.
   - The GIL is held, the same as the legacy `eb3_run` bindings.
   - Undefined or None arguments are rejected by pybind (a TypeError without the prefix, private bindings only).
9. **Tests:**
   - `test_constructor_order` is meaningful for the 5 orderings it covers.
   - `test_session_order` is meaningful: the hand-built objects have no `_kv`, so a reordering would raise AttributeError.
   - `test_existing_flag_off` is meaningful for flag-off only.
   - Gaps: MINOR-2 and MINOR-3. Production runnability: MAJOR-1.

### Questions (no producing path shown)

- **Q-a:** `apa_session_empty` (`packed_launcher.cuh:68-79`) has no drain, trim and retry on out-of-memory, unlike `Storage::Storage` (`kernels.cu:247-259`). Near the memory wall, session decode and append can fail where the legacy entry would retry. Is that acceptable?
- **Q-b:** session scratch and the decode `out` are always allocated with `cudaMallocAsync`, and freed with `cudaFreeAsync(ptr, 0)` on whatever device is current when they are freed. The legacy path does this only with pooling on. Is a free across devices valid? The two-device witness is unscored.
- **Q-c:** the L2 budget uses the whole packed capacity (`codes.numel()`, `eb3.cuh:1039-1042`). With a large capacity and a small S, the session can turn off the rotation and V prefetch where compact keeps it. Which capacities did G5 use? This affects speed only, not bits.
- **Q-d:** the session hard-codes scale = 1/sqrt(128) and takes no scale argument. A future D = 128 consumer whose attention scale is different would get wrong results silently. R2 does not list scale in the profile.
- **Q-e:** the `_device_tables` lru_cache shares table tensors across every session with the same (kv_heads, device) for the life of the process. A revision bump on a shared table would permanently refuse all of those sessions. Intended?

### Probes (CPU only, `CUDA_VISIBLE_DEVICES=` empty, scratch under `/tmp/ds1def_rev1_scratch/`)

- **Probe 0** (export matches the commits): sha256 of each of the 7 files from `git show f5a31c2b3:<f>` equals the same file in `build-ds1def/r2/P/export`. The B export matches `6010c96e`.
- **Probe 1** (test file without and with the preload, in `t1/`):
  - Without the preload: `python3 -B -m pytest -q test_apa_ds1def_host.py` gives `63 errors`, `E AttributeError: python3: undefined symbol: ds1def_trace_start`.
  - With `LD_PRELOAD=.../instrument-r2/cuda_trace.so` and `PYTHONPATH=P/export/tensor_cuda:P/host`: `63 passed in 0.24s`.
- **Probe 2** (`probes/p1.py`, P, `TC_APA_SP` unset):
  ```
  [ctor-cuda] cuda_calls=1 -> RuntimeError: ApaDecodeSession: cudaGetDevice failed: cudaErrorNoDevice: ...
  [_session_decode visible=8] cuda_calls=1 -> RuntimeError: ApaDecodeSession: cudaGetDevice failed: ...
  [legacy eb3_run_pitched] cuda_calls=0 -> RuntimeError: apa_sp: experimental entry requires TC_APA_SP=1 (default OFF)
  [_session_decode visible=65>cap] cuda_calls=0 -> RuntimeError: apa_ds1: S exceeds capacity
  [_session_append valid start=0] cuda_calls=1 -> RuntimeError: ApaDecodeSession: cudaGetDevice failed: ...
  [_session_append v cap 2 < rows 4] cuda_calls=0 -> RuntimeError: apa_ds1: S exceeds capacity
  [_session_append v_rows wrong rows] cuda_calls=0 -> RuntimeError: packed append geometry/dtype/range mismatch
  [_session_append same k/v] cuda_calls=0 -> RuntimeError: pitched append destinations overlap
  ```
- **Probe 3** (`probes/p2.py`, B and P, `TC_APA_SP=1`):
  - `APA_FXTC1_VARIANT=1`: `eb3_run`, `eb3_run_pitched` and `apa_eb3` give `apa_eb3: variant B only ...` with 0 calls on both arms.
  - `APA_P1_EARLY_COUNTER=1`: `ValueError: APA_P1_EARLY_COUNTER=1: this is an A/B test knob ...` with 0 calls on both arms.
  - Both environment variables valid: `apa_eb3: cudaGetDevice failed (...)` with 2 calls on both arms.
  - P's `_session_decode` gives 1 call in all three environments (it skips the checks, by design).
- **Probe 4** (cudart linkage):
  - `ldd` shows `libcudart.so.12 => /usr/local/cuda-12.6/lib64/libcudart.so.12`.
  - `nm -D --undefined-only` shows `U cudaGetDevice@libcudart.so.12`, `U cudaMallocAsync@...`, `U cudaMemcpy2DAsync@...` and others.
- **Probe 5** (`probes/mut.py`, single-line source mutants run against the test file):
  - Baseline: rc=0.
  - Survived:
    - M1, dropping `batch * kv_heads * visible_capacity > _MAX_INT`;
    - M2, dropping `batch * heads > _MAX_INT // 4`;
    - M3, dropping `visible_capacity > _MAX_INT - 2047`;
    - M4, min changed to max;
    - M5, dropping the append capacity check;
    - M6, dropping `_check_binding` in append;
    - M7, dropping the overlap refusal;
    - M8, dropping the alignment refusal;
    - M9, swapping K and V in decode;
    - M10, publishing without advancing;
    - M11, dropping the pickle guard;
    - M12, GQA `<= 8` changed to `<= 9`.
  - Killed: M13, dropping the owner check before decode (rc=1).
- **Probe 6** (grep of the harness and tests): `overlaps cache storage`, `8-byte aligned`, `cannot be copied or serialized` and `requires a packed EB3 build` appear only in `scripts/apa_ds1def_register.py`, the frozen order list. `session_gpu.py` witnesses only `append exceeds capacity` (:185), `stale append generation` (:191) and `stale storage binding or revision` (:194).
- **Probe 7** (`probes/p3.py`, a session built by hand with tensors labelled as CUDA):
  ```
  [seed rows=13 (> min capacity 12)] cuda_calls=0 -> ValueError: ApaDecodeSession: append exceeds capacity
  [seed rows=12 (== capacity)] cuda_calls=1 -> RuntimeError: ApaDecodeSession: cudaGetDevice failed: ...
  [seed src is cache V (rows=12)] cuda_calls=0 -> ValueError: ApaDecodeSession: append source overlaps cache storage
  [seed after external K revision bump] cuda_calls=0 -> ValueError: ApaDecodeSession: stale storage binding or revision
  [decode q ok (visible=4)] cuda_calls=1 -> RuntimeError: ApaDecodeSession: cudaGetDevice failed: ...
  [append 9 rows at visible 4 (13>12)] cuda_calls=0 -> ValueError: ApaDecodeSession: append exceeds capacity
  [append 8 rows at visible 4 (==12)] cuda_calls=1 -> RuntimeError: ApaDecodeSession: cudaGetDevice failed: ...
  ```
- **Scale check:** float32 bits of `0.08838834764831845`, `1/math.sqrt(128)` and `128**-0.5` are all `0x3db504f3`.

### Prior art

I propose no new algorithm. Probe 5 is ordinary mutation testing (DeMillo, Lipton and Sayward, 1978). The call counting uses the harness's own `LD_PRELOAD` interposition; I added nothing to it.

### Files read

Worktree root `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def`:
- **Orders and spec:** `orders/APA_DS1DEF_REV1_REVIEW.md`, `orders/APA_DS1DEF_I1_SESSION.md`, `orders/APA_DS1DEF_I1_R2_LEGACY_SOURCE.md`, `artifacts/apa_ds1def/DESIGN.md`, `artifacts/apa_ds1def/REGISTRATION_DRAFT.md`.
- **Product diff and files** (`git diff 6010c96e f5a31c2b3`): `tensor_cuda/tensor_cuda/apa_decode_session.py`, `tensor_cuda/tests/test_apa_ds1def_host.py`, and in full or in part `tensor_cuda/src/apa_spo/eb3.cuh` (lines 88-175 and 820-1180), `tensor_cuda/src/apa_spo/packed_launcher.cuh` (lines 1-310), `tensor_cuda/src/bindings.cpp` (3005-3045, 3118-3163), `tensor_cuda/include/tc/ops.h`, `tensor_cuda/tensor_cuda/__init__.py`.
- **Base context:** `tensor_cuda/src/apa_spo/launcher.cuh` (20-60, 100-131), `tensor_cuda/src/apa_spo/packed.cuh` (pack_tq and prepare), `tensor_cuda/src/kernels.cu` (165-280, 600-640, 2921-2926), `tensor_cuda/include/tc/core.h` (40-140), `tensor_cuda/tensor_cuda/quant.py` (`_tables`), `tensor_cuda/src/apa_spo/eb3_tuning.cuh` (L2_FRACTION), `tensor_cuda/tests/test_apa_p1f2_cpu.py`, `test_apa_p1_early_counter.py` (grep).
- **Harness, read only for test validity:** `scripts/apa_ds1def_harness/cuda_trace.cpp`, `host_operands.cpp`, `session_gpu.py` (150-240), `scripts/apa_ds1def_cpu.py` (1-140), `scripts/apa_ds1port_harness/apa_ab1_arms.py` (grep).
- **Receipts, not excluded:** `artifacts/apa_ds1def_impl/r2/INSTRUMENT_BUILD.json`, `BUILD_P.json` (head), `STAGED_MANIFEST.json` (`refusal_order` keys).
- **Not read:** both REPORT.md files, any APA-DS1DEF CHANGELOG entry, `logs/`, and both LEDGER.md files (avoided as possible author reasoning).

Scratch left in place under `/tmp/ds1def_rev1_scratch/` (`t1/`, `probes/`, `eb3.cuh`, `packed_launcher.cuh`). I edited no files outside it, made no git writes, deleted nothing and used no GPU.
