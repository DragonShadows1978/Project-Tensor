# ENG8A-REV1: Blind Cross-Model Review of ENG8-A (`5be43944d..9ab44bb16`)

- **Verdict:** **RED — 2 BLOCKING, 4 MAJOR, 2 MINOR, 1 NIT.**
- **Seat:** Gemini 4 Carbon (High) via `agy` (blind cross-model review; read-only; no GPU; `CUDA_VISIBLE_DEVICES=99`, `TMPDIR=/tmp/eng8arev1_scratch`).
- **Reviewed range:** `5be43944d..9ab44bb16` on branch `eng8a` (18 files under `tensor_cuda/` and `scripts/eng6_probe.py`, +1,016 / −94).
- **Build E module verified:** [\_tensor\_cuda.cpython-312-x86\_64-linux-gnu.so](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/build-eng8a/E/pkg/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so), sha256 `fa7a84eeba9d893c49062a09f946d4c56faf32d1bd9a4cd5ccd6a0ec5d9a10a4` (imports cleanly with `CUDA_VISIBLE_DEVICES=99`).
- **Excluded files untouched (not read):** `artifacts/eng8a/REPORT.md`, `LEDGER*`, `CHANGELOG.md` ENG8-A entries, `logs/`.

---

## 1. Findings by Severity

| ID | Severity | File:Line | Summary | Producing Path |
|---|---|---|---|---|
| `ENG8AREV1-F01` | **BLOCKING** | [functional.py:256](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L256) | `tc.causal_pv` computes `int(first_query) + np.arange(rows) % chunk_rows + 1` in wrapping NumPy `int64` before `np.clip(..., 0, S)`. For `first_query` in `[2**63 - chunk_rows, 2**63 - 1]` (valid signed 64-bit integers, including `INT64_MAX`), `hi` wraps negative and clamps to `0` instead of `S`, silently zeroing visible non-finite `value` keys (wrong result). | `tc.causal_pv(weights, value, chunk_rows=4, first_query=2**63 - 1)` (or `2**63 - 4`) with non-finite `value`. |
| `ENG8AREV1-F02` | **BLOCKING** | [functional.py:220](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L220) | `_masked_pv` reads `L = weights.shape[-2]` instead of `query.shape[-2]`. When `query` has `L_q = 1`, `is_causal=True`, grad mode is enabled (default), and `attn_mask` broadcasts query rows to `L_mask > 1` (e.g. `(1, 1, 4, 4)` zeros), `scores` had all `S` keys causally visible (`_causal_mask(1, S)` is all zeros) and `weights[..., :, S-1] > 0`, yet `_masked_pv` applies an `L_mask x S` causal mask and falsely zeroes non-finite `V[j]` on rows `0..L_mask - 2` (wrong result). | `F.scaled_dot_product_attention(q_1, k_4, v_4_inf, attn_mask=zeros_4x4, is_causal=True)` in default grad mode. |
| `ENG8AREV1-F03` | **MAJOR** | [bwd\_selftest.cpp:114](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/bwd_selftest.cpp#L114) | Missed R-A2 site: `SLOT_CENSUS.json` `raises_slot_kept` row #1 (`current_cuda_device()` in `bwd_selftest.cpp:114-116`) still throws without calling `cudaGetLastError()`. Because `check()` (`:64-71`) catches `std::exception` and returns `status="failed"` to Python, the thread's CUDA error slot remains set (`1`) and causes the next unrelated `tc.tensor` upload to fail. (`:158-160` also leaves `cudaDriverGetVersion`'s slot set if it fails after `cudaErrorInsufficientDriver`.) | `tc._C._bwd_native_selftest("current-device")` when `cudaGetDevice` fails, followed by `tc.tensor(..., device="cuda")`. |
| `ENG8AREV1-F04` | **MAJOR** | [kernels.cu:6682](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L6682) | `ApaDfStageTimer::~ApaDfStageTimer()` (`:6681-6684`, misclassified as `assigned` in `SLOT_CENSUS.json`) calls `cudaEventDestroy(start_)` and `cudaEventDestroy(stop_)` without consuming the slot on failure. When `finish()` throws via `throw_after_consuming` (`:6674, :6677`), unwinding runs `~ApaDfStageTimer()`; a failing `cudaEventDestroy` re-populates the thread's CUDA error slot after the raise, breaking the next unrelated op. On normal exit, a failing `cudaEventDestroy` is misattributed to the next stage's `cuda_check_last("apa_selective_int4")`. | `tc._apa_int4_profile_stages(...)` when `finish()` throws and `cudaEventDestroy` fails on unwind (e.g. sticky error), followed by `tc.tensor(..., device="cuda")`. |
| `ENG8AREV1-F05` | **MAJOR** | [functional.py:252](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L252) | R-A5 0-CUDA-call refusal violation and finite-vs-nonfinite rank split in `tc.causal_pv`: `_C._nonfinite_value_keys` runs at line 252 before range/rank checks. (a) `first_query >= 2**63`, `first_query < -2**63`, or `window >= 2**63` succeeds on finite `V`, and on non-finite `V` runs 5 CUDA runtime calls (including 1 allocation and 1 launch) before raising `OverflowError` at line 256/257. (b) Rank-9 (`ndim > TC_MAX_DIMS=8`) tensors succeed on finite `V`, and on hidden non-finite `V` run 8 CUDA calls before raising `RuntimeError: slice: rank 9 exceeds TC_MAX_DIMS=8` at line 200. | `tc.causal_pv(w, v, chunk_rows=4, first_query=2**63)` or `window=2**63` or rank-9 `(w, v)` with non-finite `v`. |
| `ENG8AREV1-F06` | **MAJOR** | [test\_eng8a\_gpu.py:198](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tests/test_eng8a_gpu.py#L198) | `test_ga5_autograd_matches_composed_reference` (the sole autograd test in the round) uses `v0 = values([])` (all-finite `V`). `tc.causal_pv` short-circuits at `functional.py:254` (`if not keys: return tc.matmul(weights, value)`) and never enters `_pv_hiding` (`:182-212`), so `_pv_hiding`'s autograd logic has zero test coverage and passes trivially. | `pytest tensor_cuda/tests/test_eng8a_gpu.py::test_ga5_autograd_matches_composed_reference`. |
| `ENG8AREV1-F07` | **MINOR** | [ops.cpp:696](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/ops.cpp#L696) | `BackwardGemm::~BackwardGemm()` (`:691-701`, `assigned` in `SLOT_CENSUS.json`) calls `cudaGetDevice`, `cudaSetDevice`, and `cudaFree` without consuming the slot on failure. If `created->initialize()` (`:685-686`, called from `backward_gemm(device)` at `:777`) throws after `cublasCreate` succeeds, `~BackwardGemm()` unwinds and any failure in those cleanup calls leaves the error slot dirty after the raise. | First `matmul` backward on a device where `BackwardGemm::initialize()` fails on `cudaMalloc`/`cublasSetWorkspace` and cleanup in `~BackwardGemm()` also fails. |
| `ENG8AREV1-F08` | **MINOR** | [eng8\_fakert.c:90](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tests/support/eng8_fakert.c#L90) | Stand-in and test gaps: (a) `eng8_fakert.c:90` uses `malloc` (16-byte aligned) instead of CUDA's 256-byte device-pointer alignment and non-atomic global counters/arms (`:20, :23`); (b) `test_eng8a_stand_in.py` omits a raise-between-switch-and-restore row (`~CheckedDeviceGuard()` unwind) for GA1 and omits `cudaDeviceGetDefaultMemPool` failure rows (`kernels.cu:209, 224`) for R-A3. | Stand-in checks requiring >16-byte CUDA alignment or multithreading; unwind-restore regressions in `packed_launcher.cuh`. |
| `ENG8AREV1-F09` | **NIT** | [functional.py:234](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L234) | Lean-code / CLI polish: `causal_pv` has a 5-line docstring at `functional.py:234-238` (`HOUSE_RULES.md` §3 limits docstrings to one line); `scripts/eng6_probe.py:126-128` raises raw `IndexError` if `--shim-dir` is the last token. | Static reading; `python3 -B -P scripts/eng6_probe.py <pkg> <out> --shim-dir`. |

Full machine-readable findings: [findings.json](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/artifacts/eng8a_rev1/findings.json).

---

## 2. Answers to Questions 1 to 8

### Question 1: R-A1, packed entries
- **Allocate and launch on the operands' device?** **Yes.**
  - `apa_spq1_rotate` (`packed_rotate`, [packed\_launcher.cuh:161-166](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/apa_spo/packed_launcher.cuh#L161-L166)) constructs `CheckedDeviceGuard device(q.device.index, "apa_spq1_rotate")` before allocating `out` (`:162`) and launching `spq1::rotate<T>` (`:163`); `r.device.index == q.device.index` was already verified at `:160`.
  - `apa_spq1_prepare` (`packed_prepare`, [packed\_launcher.cuh:187-192](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/apa_spo/packed_launcher.cuh#L187-L192)) constructs `CheckedDeviceGuard device(k.device.index, "apa_spq1_prepare")` before allocating `rot`, `norm` (`:188`) and launching `spq1::prepare<T>` (`:189`); `r.device.index == k.device.index` was verified at `:182`.
  - `apa_spq1_pack` (`packed_append`, [packed\_launcher.cuh:253-264](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/apa_spo/packed_launcher.cuh#L253-L264)) constructs `CheckedDeviceGuard device(k.device.index, "apa_spq1_pack")` in both the `tq` branch (`:253`, before `spq1::pack_tq` at `:254`) and the `int4` branch (`:260`, before `spq1::pack_int4_rows<T>` at `:261`).
- **Restore the caller's current device on every exit path, including a raise between switch and restore and a failing restore?** **Yes (to the extent physically possible when `cudaSetDevice(prev_)` itself fails).**
  - Normal exit calls `device.restore()` ([kernels.cu:446-455](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L446-L455)) *after* `cuda_check_last(...)`. If `cudaSetDevice(prev_)` succeeds, `switched_` is cleared and `prev_` is current. If `cudaSetDevice(prev_)` fails, `switched_` is already cleared (so `~CheckedDeviceGuard()` does not double-attempt), the slot is consumed via `raise_cuda_failure`, and `RuntimeError` is raised stating that restoring `prev_` failed and the current device is still the tensor's.
  - On any raise between the switch and `restore()` (e.g., `NDArray` allocation OOM or `cuda_check_last` launch failure), `~CheckedDeviceGuard()` ([kernels.cu:456-466](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L456-L466)) calls `cudaSetDevice(prev_)`; if that restore also fails during unwinding, it records the unraisable error (`note_core_unraisable`), consumes the slot (`cudaGetLastError()`), increments `g_dlpack_device_restore_failures`, and does not throw from the destructor. Confirmed on Build E by `probe_standin.py` (`ra1_unwind_rotate`, `ra1_unwind_prepare`, `ra1_unwind_append_tq`, `ra1_unwind_append_int4`, `ra1_unwind_prepare_and_restore_fails`).
- **Guard placed after every refusal and before any allocation or launch?** **Yes.**
  - All host shape, dtype, device-equality, positive-extent, `start` bounds, zero-work (`if(!N64)return;` at `:246`), grid-range, and `tq` auxiliary-tensor (`rotated`, `norms`, `bnd` at `:251-252`) refusals execute strictly before `CheckedDeviceGuard`.

### Question 2: R-A2, consume after report
- **84 of the 85 `raises_slot_kept` sites in [SLOT\_CENSUS.json](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/artifacts/eng8_s0/SLOT_CENSUS.json) satisfy all three clauses:**
  - `check_cuda_status` ([kernels.cu:166-175](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L166-L175)), `Storage::Storage` ([kernels.cu:268-274](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L268-L274)), `event_check` / `check` ([kernels.cu:4123, 4343](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L4123)), `ApaDfStageTimer` ([kernels.cu:6664-6678](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L6664-L6678)), `apa_refine_stats` / `apa_int4_sdpa_noncausal` ([kernels.cu:8407-8412, 8504-8509](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L8407-L8412)), `check_cuda` ([gemm\_apa.cu:51-58](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/gemm_apa.cu#L51-L58)), `zeros_checked` and `pv_check` ([matmul.cu:80-85, 282-288](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/matmul.cu#L80-L85)), `check_backward_cuda` ([ops.cpp:663-670](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/ops.cpp#L663-L670)), `validate_cuda_memset` ([paint\_raster.cu:51-57](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/paint_raster.cu#L51-L57)), `eb3.cuh` ([eb3.cuh:136, 143, 151, 155, 165, 169, 839, 843, 846, 854, 855, 865, 870, 885, 1011, 1191, 1192](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/apa_spo/eb3.cuh#L839-L856)), and `eb4.cuh` ([eb4.cuh:764, 873, 874](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/apa_spo/eb4.cuh#L764)) all build `std::runtime_error report(...)` from the call's own returned `status` (or Build B's fixed string), then call `cudaGetLastError()`, then throw `report`. Note that at [eb3.cuh:846, 854, 855](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/apa_spo/eb3.cuh#L846-L855), `report` is built first, then `cudaFree(next)` runs, then `cudaGetLastError()` consumes the slot before `throw report;`.
  - Byte-identity verified empirically across all 16 raise classes on Build B vs Build E (`probe_messages_b_vs_e.py`: `DIFFS: []`). Zero messages changed; zero sites misattributed status.
- **Missed consume sites (`ENG8AREV1-F03`, `ENG8AREV1-F04`, `ENG8AREV1-F07`):**
  1. **[bwd\_selftest.cpp:114](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/bwd_selftest.cpp#L114) (`SLOT_CENSUS.json` `raises_slot_kept` #1, `ENG8AREV1-F03`):** `current_cuda_device()` throws `std::runtime_error(std::string("cudaGetDevice: ") + cudaGetErrorString(status))` without calling `cudaGetLastError()`. (And at [bwd\_selftest.cpp:158-160](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/bwd_selftest.cpp#L158-L160), a failing `cudaDriverGetVersion` after `cudaErrorInsufficientDriver` re-sets the slot after `:154`'s `cudaGetLastError()` and `:160` throws without consuming.)
  2. **[kernels.cu:6682-6683](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L6682-L6683) (`ENG8AREV1-F04`):** `ApaDfStageTimer::finish()` (`:6674, :6677`) consumes before throwing, but `~ApaDfStageTimer()` runs during stack unwinding and calls `cudaEventDestroy(start_)` / `cudaEventDestroy(stop_)` without consuming a failure, leaving `slot_after == 1` after the raise.
  3. **[ops.cpp:696-700](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/ops.cpp#L696-L700) (`ENG8AREV1-F07`):** `~BackwardGemm()` during stack unwinding of a failed `created->initialize()` (`:777`) does not consume failures from `cudaGetDevice`, `cudaSetDevice`, or `cudaFree`.

### Question 3: R-A3, consume-only sites
- **Does any consume at a cleanup, pool or `empty_cache` site hide a failure the caller must see?** **No.**
  - `init_default_pool` ([kernels.cu:202-211](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L202-L211)) only sets a release threshold hint on the default mempool; the subsequent `cudaMalloc`/`cudaMallocAsync` checks and reports any real allocation failure.
  - `empty_cache` ([kernels.cu:216-226](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L216-L226)) trims unused pooled memory (including on OOM retry at `:265`, where consuming prevents a failed trim from poisoning a succeeding retry).
  - Event destroys in `apa_selective_bwd_bk2_cuda` ([kernels.cu:4166-4167](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L4166-L4167)) and `apa_selective_bwd_bk3_cuda` ([kernels.cu:4369-4370](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L4369-L4370)) run only after event synchronization and `cudaEventElapsedTime` have succeeded (or in `catch(...)` where the primary exception is already being rethrown).
  - `cudaFree(next)` at [eb3.cuh:846, 854, 855](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/apa_spo/eb3.cuh#L846-L855) runs only on an error path that immediately throws `"apa tickets: zero"` / `"growth sync"` / `"growth free"`.
  - *(Residual defect: `~ApaDfStageTimer()` at `kernels.cu:6682-6683` was missed because `SLOT_CENSUS.json` classified it as `assigned`; see `ENG8AREV1-F04`.)*
- **Does the `cudaFuncSetAttribute` check raise, naming the entry, before its launch?** **Yes, at all three sites:**
  - [kernels.cu:4904-4907](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L4904-L4907): names `"int4_linear_fused"`, before `int4_gemv_kernel` at `:4909`.
  - [kernels.cu:5352-5355](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L5352-L5355): names `"intn_linear_fused"`, before `intn_gemv_kernel` at `:5357`.
  - [kernels.cu:5604-5607](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L5604-L5607): passes `where` (`"mxfp4_linear"` at `:5648` or `"mxfp4_linear_expert"` at `:5667`), before `mxfp4_gemv_kernel` at `:5609`.
- **Is there any new raise outside R-A3's list?** **No** in C++ (only the three `cudaFuncSetAttribute` checks; in Python, only `tc.causal_pv` under R-A5, plus the unintended rank-9 / `OverflowError` raises noted in `ENG8AREV1-F05`).

### Question 4: R-A4, masked non-finite V
- **Does row `i` exclude a non-finite `V[j]` exactly when the broadcast mask is `-inf` at `(i, j)`, or `j` is causally masked?** **Almost, with one BLOCKING exception (`ENG8AREV1-F02`):**
  - For standard shapes where `query.shape[-2] == weights.shape[-2]`, `_masked_pv` ([functional.py:215-230](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L215-L230)) slices `attn_mask` at each non-finite key `k` (handling `width == 1` broadcast, 1-D `(S,)` masks, per-head/batch 4-D masks, and 0-D scalars), tests `== -np.inf`, ORs with `keys > (S - L) + arange(L)[:, None]` when `is_causal`, and `_pv_hiding` ([functional.py:182-212](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L182-L212)) groups `(batch, head, row)` tuples by unique visibility pattern (`np.unique(..., axis=0)`), zeroing only the non-finite elements of hidden keys via `value.nan_to_num(0., 0., 0.)`. Verified with 0 mismatches across multi-batch/multi-head mixed masks in `probe_functional_numpy.py`.
  - **Exception (`ENG8AREV1-F02`):** `_masked_pv` at [functional.py:220](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L220) reads `L = weights.shape[-2]` instead of `query.shape[-2]`. When `query` has `L_q = 1`, `is_causal=True`, grad mode is enabled (default), and `attn_mask` has `L_mask > 1` (e.g. `(1, 1, 4, 4)`), `scores` was causally masked using `L_q = 1` (all keys visible), but `_masked_pv` applies an `L_mask x S` causal mask and falsely zeroes `V[j]` on rows `0..L_mask - 2` where `weights[i, j] > 0`.
- **Is a finite negative mask value treated as visible?** **Yes.** [functional.py:223, 227](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L223-L227) test `== -np.inf` strictly; `-1e4` evaluates `False` and remains visible (confirmed in `probe_functional_numpy.py`).
- **Is the call bitwise `tc.matmul` when no key is non-finite?** **Yes.** [functional.py:217-219](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L217-L219) immediately returns `tc.matmul(weights, value)` when `_C._nonfinite_value_keys(weights, value)` is empty.
- **Native scan `_C._nonfinite_value_keys` index bounds and dtypes:** **Sound.**
  - Defined at [matmul.cu:363-370](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/matmul.cu#L363-L370), bound at [bindings.cpp:2105-2107](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/bindings.cpp#L2105-L2107).
  - Calls `matmul_operand_plan(weights, value, false)` ([matmul.cu:92-169](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/matmul.cu#L92-L169)), returning `{}` with 0 CUDA calls if `plan.issue != None`, `!value.device.is_cuda()`, or any of `plan.k, plan.m, plan.n, plan.batch` is `0`.
  - Thus `value.dtype` is guaranteed to be `Float32` (`uint32_t`, mask `0x7f800000`), `Float16` (`uint16_t`, mask `0x7c00`), or `BFloat16` (`uint16_t`, mask `0x7f80`); `1 <= plan.k, plan.n <= INT_MAX`; `value` is contiguous (`NDArray::data_ptr()` includes `offset`); `flags` has `plan.k` 4-byte words (`Float32` viewed as `unsigned int*`); `mark_nonfinite_keys` ([matmul.cu:263-269](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/matmul.cu#L263-L269)) iterates `int64_t i` in `[0, value.numel())` and writes `flags[(i / cols) % keys_per_batch]` in `[0, plan.k)`; `host` has size `plan.k` (`first_key = 0`).

### Question 5: R-A5, `tc.causal_pv`
- **Semantics match `F._causal_pv` and blend mapping `first_query = S - Lq + row0`?** **Yes for in-range `int64` inputs.**
  - Exported as `tc.causal_pv` and in `__all__` ([__init__.py:1555, 1567](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/__init__.py#L1555)).
  - With `chunk_rows = L`, `first_query = S - L`, `window = 0`, `hi = clip(S - L + r + 1, 0, S)` and `lo = 0`, matching `F._causal_pv`; with `first_query = S - Lq + row0` and `r = row % chunk_rows`, it matches [gemm\_apa.cu:737](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/gemm_apa.cu#L737) and C++ `causal_pv_typed` ([matmul.cu:316-319, 339](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/matmul.cu#L316-L319)), including GQA layouts where `rows = group * chunk_rows`.
- **Does autograd flow to both `weights` and `value`?** **Yes, with existing `nan_to_num` / `F._causal_pv` caveats.**
  - Through `_pv_hiding` ([functional.py:191-212](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L191-L212)), `value` stays attached through `reshape`, `slice`, `nan_to_num`, `cat`, `matmul`, and `where`; `weights` stays attached for each group's selected rows via `tc.where(select, weights, weights.detach())` and `tc.where(select, product, out)` (verified against per-head analytical gradients in `probe_functional_numpy.py`).
  - Caveats: (1) `_pv_hiding` autograd is completely untested in `test_eng8a_gpu.py` (`ENG8AREV1-F06`); (2) as in `F._causal_pv`, if a row has a non-finite key *visible* (`out[row]` is non-finite) and the caller slices that row out of the loss (`dOut[row] == 0`), `0 * inf = NaN` in `matmul_backward` still enters `weights.grad[row]`; (3) if a caller passes non-zero `weights[i, j] != 0` at a *hidden* non-finite key `j`, `ops.cpp:254`'s pre-existing `nan_to_num` VJP passes `g` through instead of zeroing the replaced element's gradient.
- **Are its argument refusals made before any CUDA call?** **Mostly yes, EXCEPT for `ENG8AREV1-F05`:**
  - Type checks (`chunk_rows`, `first_query`, `window`, `weights`, `value`), `weights.ndim < 2`, `window < 0`, and `chunk_rows <= 0 or rows % chunk_rows != 0` ([functional.py:239-251](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L239-L251)) run before `_C._nonfinite_value_keys` (`0` CUDA calls); matmul shape/dtype/device mismatches return `{}` from `_nonfinite_value_keys` (`0` CUDA calls) and refuse in `tc.matmul` (`0` CUDA calls).
  - **Violation (`ENG8AREV1-F05`):** `first_query >= 2**63`, `first_query < -2**63`, or `window >= 2**63` raises `OverflowError` *after* 5 CUDA calls in `_C._nonfinite_value_keys` when `value` has a non-finite key (and does not refuse at all when `value` is finite); rank > 8 raises `RuntimeError` *after* 8 CUDA calls when `value` has a hidden non-finite key.
- **Can `window`, `chunk_rows` or `first_query` take a value that produces a wrong result instead of a refusal?** **YES (`ENG8AREV1-F01`, BLOCKING).**
  - Any `first_query` in `[2**63 - chunk_rows, 2**63 - 1]` (e.g. `first_query = 2**63 - 1`) overflows NumPy `int64` in `int(first_query) + np.arange(rows) % chunk_rows + 1` at [functional.py:256](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L256), wrapping negative and clamping `hi` to `0` instead of `S`, producing a silently wrong finite output instead of including visible non-finite keys.

### Question 6: R-A6 and R-A9
- **`gemm_apa` text items, `static_assert`, and citations as ruled?** **Yes.**
  - F01: [core.h:578-583](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/include/tc/core.h#L578-L583) accurately describes key compaction into the reused INT32 accumulator and warp reduction over BF16 Q/K rows (sparse branch) vs dense BF16 GEMM blend.
  - F02: [gemm\_apa.cu:35-37, 679-681](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/gemm_apa.cu#L35-L37) renames `kSparseGatherBudget` / `gather_bytes` to `kDenseRoutingBudget` / `routing_bytes` with the dense-branch routing comment.
  - F03: untouched / deferred as ruled.
  - F04: `static_assert(kThreads % 32 == 0, ...)` added next to `kThreads = 256` at [gemm\_apa.cu:30-31](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/gemm_apa.cu#L30-L31).
  - F05: multi-pair W1b witness added in [test\_eng8a\_gpu.py:213-245](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tests/test_eng8a_gpu.py#L213-L245) (`counts = [9, 17, 33, 64]`, exercising multiple warps and slots > 0); ENG7 receipts untouched.
  - F06: Harris (2007) and Luitjens (2014) cited at [gemm\_apa\_refine.cuh:11-13](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/gemm_apa_refine.cuh#L11-L13).
- **Is the routing unchanged?** **Yes.** `kDenseRoutingBudget` remains `128ull * 1024 * 1024` and `routing_bytes <= kDenseRoutingBudget` uses the identical byte formula `(size_t)capacity * ((size_t)2 * cs.D * sizeof(__nv_bfloat16) + sizeof(float))` ([gemm\_apa.cu:37, 679-681](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/gemm_apa.cu#L679-L681)).
- **Does `eng6_probe.py --shim-dir` confine its writes and replace the file atomically?** **Yes.**
  - [eng6\_probe.py:35-44](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/scripts/eng6_probe.py#L35-L44) uses `shim_dir or tempfile.mkdtemp(prefix="eng6_shim_")` (under `TMPDIR`), creates `partial` via `tempfile.mkstemp(..., dir=shim_dir)` in the same directory, compiles `-o partial`, and atomically renames via `os.replace(partial, counter)`.
  - [eng6\_probe.py:99](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/scripts/eng6_probe.py#L99) sets child `TMPDIR=tempfile.gettempdir()` instead of `/tmp/eng6_tmp`, and [test\_eng6\_operand\_contracts.py:60-63](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tests/test_eng6_operand_contracts.py#L60-L63) passes `--shim-dir` from `tmp_path_factory.mktemp("eng6_shim")`.

### Question 7: Tests
- **Do the new tests check what their names say, with the stand-in's counters and slot values asserted?**
  - In [test\_eng8a\_stand\_in.py](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tests/test_eng8a_stand_in.py#L278-L372): **Yes** for all rows present — `alloc_dev1 == 0`, `launch_dev1 == 0`, `launch_dev0 >= 1`, `current_device_after == 1`, `slot_after == 0`, `injected >= 1` (or `>= 2`), `calls == 0` for GA5 refusals, exact exception messages, and post-error `after_upload_add` recovery are asserted. (Gaps: omits an unwind-between-switch-and-restore row for GA1, omits `cudaDeviceGetDefaultMemPool` failure rows, and omits `bwd_selftest` and `~ApaDfStageTimer()` rows — see `ENG8AREV1-F03`, `ENG8AREV1-F04`, `ENG8AREV1-F08`.)
  - In [test\_eng8a\_gpu.py](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tests/test_eng8a_gpu.py#L45-L245): GA3, GA4, GA5 forward rows, and W1b assert finiteness, non-constancy (`informative`), and uint32 bitwise equality, **except** `test_ga5_autograd_matches_composed_reference` (`ENG8AREV1-F06`). (Also note `test_ga5_causal_pv_rows` only tests `chunk_rows == ROWS` and not GQA `chunk_rows < ROWS`, and `test_w1b_multi_pair_refine` skips unless `ENG8A_W1B_LIB` is set.)
- **Does any test pass trivially?** **Yes (`ENG8AREV1-F06`).**
  - `test_ga5_autograd_matches_composed_reference` ([test\_eng8a\_gpu.py:198-211](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tests/test_eng8a_gpu.py#L198-L211)) uses `v0 = values([])` (no non-finite keys), so `tc.causal_pv` takes the `if not keys: return tc.matmul(weights, value)` fast path at [functional.py:254](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L254) and never executes `_pv_hiding`.
- **Is the stand-in's behaviour (`eng8_fakert.c`) faithful to the CUDA runtime calls it stands in for, for the paths the tests use?** **Yes for the single-threaded paths `test_eng8a_stand_in.py` runs**, with minor limitations (`ENG8AREV1-F08`):
  - Faithful on per-thread `g_slot` (`__thread`) set on every failing runtime call, `cudaGetLastError` returning and clearing `g_slot`, `cudaPeekAtLastError` leaving `g_slot` intact, per-thread `g_dev` (`__thread`) unchanged when `cudaSetDevice` fails, host-backed `malloc`/`free`/`memmove`/`memset`/`cudaMemcpy2DAsync`, and `nth`-call fault injection.
  - Limitations: `malloc` provides 16-byte alignment rather than CUDA's 256-byte `cudaMalloc` alignment (sufficient for `apa_ds1_row`'s 16-byte check on x86_64 glibc); global counters and `g_arm` are not atomic/thread-safe; `cudaDeviceGetAttribute` returns `*v = 1` unconditionally without validating `device`; `cudaEventDestroy(NULL)` returns `cudaSuccess` instead of `cudaErrorInvalidResourceHandle`; and `cudaGetLastError`/`cudaPeekAtLastError` do not increment `g_calls`.

### Question 8: New defects anywhere in the diff
- **Wrong result:**
  1. `ENG8AREV1-F01` (**BLOCKING**, [functional.py:256](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L256)): `tc.causal_pv` `int64` wraparound when `first_query in [2**63 - chunk_rows, 2**63 - 1]` clamps `hi` to `0` instead of `S`.
  2. `ENG8AREV1-F02` (**BLOCKING**, [functional.py:220](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L220)): `_masked_pv` applies `weights.shape[-2]` instead of `query.shape[-2]` for `is_causal=True` when `query.shape[-2] == 1` and `attn_mask` broadcasts query rows in grad mode.
- **Abort / Race / Out-of-range index / Device left switched:** None found in product code (`CheckedDeviceGuard` restores on unwind; `_nonfinite_value_keys` indices are bounded).
- **Error slot left set:**
  1. `ENG8AREV1-F03` (**MAJOR**, [bwd\_selftest.cpp:114](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/bwd_selftest.cpp#L114)): missed `SLOT_CENSUS.json` `raises_slot_kept` site (plus `:158-160`).
  2. `ENG8AREV1-F04` (**MAJOR**, [kernels.cu:6682](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu#L6682)): `~ApaDfStageTimer()` `cudaEventDestroy` leaves slot set on unwind after `finish()` raise (and on normal exit).
  3. `ENG8AREV1-F07` (**MINOR**, [ops.cpp:696](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/ops.cpp#L696)): `~BackwardGemm()` leaves slot set on unwind after `initialize()` raise.
- **Changed behaviour / contract violation outside the rulings:**
  - `ENG8AREV1-F05` (**MAJOR**, [functional.py:252](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L252)): `tc.causal_pv` makes 5–8 CUDA calls before raising `OverflowError` (`|first_query|` or `window >= 2**63`) or `RuntimeError` (rank > 8) when `value` has non-finite keys, while succeeding on finite `value`.

---

## 3. Operand & Caller Census

### In-Repo (`tensor_cuda/tensor_cuda` and `tensor_cuda/src`)
- **R-A1 (`packed_rotate` / `apa_spq1_rotate`, `packed_prepare` / `apa_spq1_prepare`, `packed_append` / `apa_spq1_pack`):**
  - Python: `ApaSpq1Workspace.append` ([__init__.py:1746, 1749](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/__init__.py#L1746-L1749)); `_C.apa_spq1_rotate = _spo2.packed_rotate` ([__init__.py:1835](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/__init__.py#L1835)); capability probe ([apa\_packed.py:118](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/apa_packed.py#L118)).
  - C++ internal callers of `apa_spq1_rotate`: [packed\_launcher.cuh:372](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/apa_spo/packed_launcher.cuh#L372), [spq6.cuh:241, 243](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/apa_spo/spq6.cuh#L241-L243), [eb2b.cuh:189](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/apa_spo/eb2b.cuh#L189).
- **R-A2 / R-A3 entries:**
  - `check_cuda_status` / `Storage` / `empty_cache` / `synchronize`: engine-wide (`NDArray` factories/copies, `tc.empty_cache` at [__init__.py:1519](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/__init__.py#L1519), `tc.synchronize`).
  - `int4_linear_fused`, `intn_linear_fused`, `mxfp4_linear`, `mxfp4_linear_expert`: [__init__.py:1104, 1150, 1166, 1176](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/__init__.py#L1104-L1183), [ops.cpp:920, 961, 972, 981](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/ops.cpp#L920-L989).
  - `apa_selective_bwd_bk2_cuda` / `bk3_cuda`: via `apa_selective_bwd_variant` ([ops.cpp:1023, 1472-1475](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/ops.cpp#L1472-L1475)).
  - `_apa_int4_profile_stages`, `apa_int4_sdpa_noncausal`, `apa_refine_stats`, `raster_winner_scatter_min`, `apa_eb3*`, `apa_eb4*`: bound in `bindings.cpp` and wrapped in `__init__.py`.
- **R-A4 (`F.scaled_dot_product_attention`):** `MultiheadAttention.forward` ([nn.py:336](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/nn.py#L336)).
- **R-A5 (`tc.causal_pv`):** new public API ([functional.py:233](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py#L233), [__init__.py:1555](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/__init__.py#L1555)); no in-repo callers yet (`quant.py:331` and `functional.py:292, 315` still call `F._causal_pv`; `gemm_apa.cu:737` calls C++ `tc::causal_pv`).
- **R-A6 (`apa_gemm_selective_attention`):** [__init__.py:1269](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/__init__.py#L1269).

### Consumer Root 1: `/mnt/ForgeRealm/GraftRepository/core` (grep only)
- **Packed compact entries (`packed_rotate`, `packed_prepare`, `packed_append`) & `tc.causal_pv`:** 0 callers (`gpt_oss20b_tc.py:492` calls `tc.apa_blend_softmax_sink` paired with `tc.matmul`, candidate for future R-A5 migration).
- **`F.scaled_dot_product_attention`:** `minicpm3_tc.py:299`, `gemma4_tc.py:747, 752` (`:752` passes `-1e4` sliding band mask), `deepseek_v2_lite_tc.py:478`, `qwen38_tc.py:600`, `qwen35_tc.py:396`, `mistral7b_tc.py:491`.
- **`apa_gemm_selective_attention`:** `gemma4_tc.py:87, 591, 676`.
- **`int4_linear_fused` / `intn_linear_fused` / `mxfp4_linear(_expert)`:** `gemma4_tc.py:129`, `mistral7b_tc.py:137, 141`, `qwen38_tc.py:1353`, `gpt_oss20b_tc.py:1020, 1027, 1042, 1044`.
- **`tc.empty_cache`:** `gpt_oss20b_tc.py:1080, 1358`, `graft_arena.py:325`, `gemma4_tc.py:340, 386, 701, 888`, `deepseek_v2_lite_tc.py:113, 235, 241, 247, 650`, `qwen38_tc.py:1057`.

### Consumer Root 2: `/mnt/ForgeRealm/GRAPA-Native-LLM` (grep only)
- **Packed compact entries & `tc.causal_pv`:** 0 callers.
- **`F.scaled_dot_product_attention`:** `grapa/attention.py:151`, `grapa/attention_mla.py:124`, `scripts/cc10_ablation.py:2093` (plus monkeypatch probes in `orders/seeds/attn_probe_cc9_lead.py:49`, `scripts/cc58_bind_anatomy.py:349`, `scripts/cc69_write_time.py:500`, `scripts/cc72_query_side.py:350`, `tests/test_cc72_cpu.py:370`).
- **`tc.empty_cache`:** `grapa/evaluate.py:320, 338, 394`, `grapa/train.py:1295`, `grapa/cruise.py:551, 602`, `grapa/cc5_screen.py:258, 510, 522, 530`, `grapa/copy_overfit_probe.py:247, 303, 344, 588, 592`, plus training/eval scripts (`scripts/cc*.py`, `scripts/g1_fluency.py`, `scripts/g2_closed_book.py`, `scripts/bp_census_1.py`).

---

## 4. Probe Commands, Exit Codes, and Verbatim Outputs

### L58 Pre-Probe Census & Diff Extraction (exit code `0`)
```bash
mkdir -p /tmp/eng8arev1_scratch && TMPDIR=/tmp/eng8arev1_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 120s bash -c '
  git --no-optional-locks -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x diff --stat 5be43944d 9ab44bb16 -- tensor_cuda scripts/eng6_probe.py
  git --no-optional-locks -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x diff 5be43944d 9ab44bb16 -- tensor_cuda scripts/eng6_probe.py > /tmp/eng8arev1_scratch/eng8a.diff
  command grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tensor_cuda tensor_cuda/tests || true
  sha256sum tensor_cuda/build-eng8a/E/module/*.so
'
```
- L58 result: **0 hits** in `tensor_cuda/tensor_cuda`; hits in `tensor_cuda/tests` only. None of the probe scripts below imported any file from `tensor_cuda/tests`.
- Build E sha256: `fa7a84eeba9d893c49062a09f946d4c56faf32d1bd9a4cd5ccd6a0ec5d9a10a4`.

### Probe 1: Stand-In Compilation & Build E Import Verification (exit code `0`)
```bash
TMPDIR=/tmp/eng8arev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 60s bash -c '
  gcc -O1 -fPIC -shared -I/usr/local/cuda-12.6/include -o /tmp/eng8arev1_scratch/eng8_fakert.so tensor_cuda/tests/support/eng8_fakert.c
  python3 -B -P -c "
import hashlib, os, sys
sys.path.insert(0, os.path.abspath(\"tensor_cuda/build-eng8a/E/pkg\"))
import tensor_cuda as tc
so_path = os.path.realpath(tc._C.__file__)
sha = hashlib.sha256(open(so_path, \"rb\").read()).hexdigest()
print(\"Imported Build E:\", so_path)
print(\"SHA256:\", sha)
assert sha == \"fa7a84eeba9d893c49062a09f946d4c56faf32d1bd9a4cd5ccd6a0ec5d9a10a4\"
print(\"has causal_pv:\", hasattr(tc, \"causal_pv\"), \"in __all__:\", \"causal_pv\" in tc.__all__)
"
'
```
Output:
```text
Imported Build E: /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/build-eng8a/E/pkg/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so
SHA256: fa7a84eeba9d893c49062a09f946d4c56faf32d1bd9a4cd5ccd6a0ec5d9a10a4
has causal_pv: True in __all__: True
```

### Probe 2: NumPy Integer Edge-Case Arithmetic in `causal_pv` (exit code `0`)
```bash
TMPDIR=/tmp/eng8arev1_scratch CUDA_VISIBLE_DEVICES=99 nice -n 19 timeout 15s python3 -B -P -c '
import numpy as np
rows, chunk_rows, S = 4, 4, 12
for fq in [2**63 - 1, 2**63 - 4, 2**63, -2**63, -2**63 - 1]:
    try:
        hi = np.clip(int(fq) + np.arange(rows) % chunk_rows + 1, 0, S)
        print(f"fq={fq!r} -> hi={hi}, dtype={hi.dtype}")
    except Exception as e:
        print(f"fq={fq!r} -> RAISED {type(e).__name__}: {e}")
'
```
Output:
```text
fq=9223372036854775807 -> hi=[0 0 0 0], dtype=int64
fq=9223372036854775804 -> hi=[12 12 12  0], dtype=int64
fq=9223372036854775808 -> RAISED OverflowError: Python int too large to convert to C long
fq=-9223372036854775808 -> hi=[0 0 0 0], dtype=int64
fq=-9223372036854775809 -> RAISED OverflowError: Python int too large to convert to C long
```

### Probe 3: Live Build E Stand-In Fault-Injection Probes (exit code `0`)
```bash
TMPDIR=/tmp/eng8arev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 120s python3 -B -P /tmp/eng8arev1_scratch/probe_standin.py
```
Key output rows (verbatim):
```json
{"case": "ra1_unwind_prepare", "call": {"outcome": "raised", "exc_type": "RuntimeError", "message": "CUDA error at apa_spq1_prepare: invalid argument"}, "slot_after": 0, "current_device_after": 1, "counts": {"alloc_dev0": 2, "alloc_dev1": 0, "launch_dev0": 0, "launch_dev1": 0, "setdev": 2, "calls": 9, "injected": 1}, "next_upload": {"outcome": "ok", "slot_after": 0}}
{"case": "bwd_selftest_getdevice", "selftest_return": {"status": "failed", "checks": {"current-device": {"passed": false, "detail": "cudaGetDevice: invalid argument"}}}, "slot_after": 1, "counts": {"alloc_dev0": 0, "alloc_dev1": 0, "launch_dev0": 0, "launch_dev1": 0, "setdev": 0, "calls": 2, "injected": 1}, "next_upload": {"outcome": "raised", "exc_type": "RuntimeError", "message": "CUDA error at from_host: invalid argument", "slot_after": 0}}
{"case": "apamq_timer_destroy_normal", "call": {"outcome": "raised", "exc_type": "RuntimeError", "message": "CUDA error at apa_selective_int4: invalid argument"}, "slot_after": 0, "counts": {"alloc_dev0": 3, "alloc_dev1": 0, "launch_dev0": 2, "launch_dev1": 0, "setdev": 0, "calls": 16, "injected": 1}, "next_upload": {"outcome": "ok", "slot_after": 0}}
{"case": "apamq_timer_finish_unwind_destroy", "call": {"outcome": "raised", "exc_type": "RuntimeError", "message": "APAMQ-DF1 CUDA event completion failed"}, "slot_after": 1, "counts": {"alloc_dev0": 3, "alloc_dev1": 0, "launch_dev0": 1, "launch_dev1": 0, "setdev": 0, "calls": 14, "injected": 2}, "next_upload": {"outcome": "raised", "exc_type": "RuntimeError", "message": "CUDA error at from_host: invalid argument", "slot_after": 0}}
{"case": "causal_pv_overflow_fq_2p63", "call": {"outcome": "raised", "exc_type": "OverflowError", "message": "Python int too large to convert to C long"}, "slot_after": 0, "counts": {"alloc_dev0": 1, "alloc_dev1": 0, "launch_dev0": 1, "launch_dev1": 0, "setdev": 0, "calls": 5, "injected": 0}}
{"case": "causal_pv_overflow_win_2p63", "call": {"outcome": "raised", "exc_type": "OverflowError", "message": "Python int too large to convert to C long"}, "slot_after": 0, "counts": {"alloc_dev0": 1, "alloc_dev1": 0, "launch_dev0": 1, "launch_dev1": 0, "setdev": 0, "calls": 5, "injected": 0}}
```
And rank-9 hidden non-finite `V` probe (exit code `0`):
```text
OUT {"outcome": "raised", "exc": "RuntimeError", "msg": "slice: rank 9 exceeds TC_MAX_DIMS=8, the size of the op's metadata arrays (operand 0 [1, 1, 1, 1, 1, 1, 1, 6, 8] float32 on cuda:0); refused before any allocation", "calls": 8, "slot": 0}
```

### Probe 4: `functional.py` vs NumPy Reference & Autograd Probe (exit code `0`)
```bash
TMPDIR=/tmp/eng8arev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 30s python3 -B -P /tmp/eng8arev1_scratch/probe_functional_numpy.py
```
Output (verbatim):
```json
{
  "ra4_multihead_mixed_mask_mismatches": 0,
  "ra4_finite_neg_row_nonfinite": true,
  "sdpa_L1_broadcast_mask_is_causal_rows_finite": [
    true,
    true,
    true,
    false
  ],
  "causal_pv_fq_int64_max_rows_wrongly_finite": [
    true,
    true,
    true,
    true,
    true,
    true,
    true,
    true
  ],
  "causal_pv_fq_int64_max_minus_3_rows_wrongly_finite": [
    false,
    false,
    false,
    true,
    false,
    false,
    false,
    true
  ],
  "pv_hiding_2pattern_fwd_equal": true,
  "pv_hiding_2pattern_dw_has_nan": false,
  "pv_hiding_2pattern_dv_has_nan": false,
  "pv_hiding_2pattern_dw_equal": true,
  "pv_hiding_2pattern_dv_equal": true
}
```

### Probe 5: Build B vs Build E Byte-Identical Message & Error-Slot Probe (exit code `0`)
```bash
TMPDIR=/tmp/eng8arev1_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1 nice -n 19 timeout 120s python3 -B -P /tmp/eng8arev1_scratch/probe_messages_b_vs_e.py
```
Output summary: all 16 raise classes (`to`, `storage_oom`, `storage_pooled_oom`, `storage_oom_drain`, `sync`, `check_cuda`, `pv_copy`, `pv_flags`, `backward`, `raster`, `event_bk2`, `event_bk3`, `eb3_res`, `eb4_res`, `apamq_timer`, `refine_stats`) had `B_slot in {1, 2}`, `E_slot == 0`, and `byte_identical == True` (`DIFFS: []`).

---

## 5. Checks Not Run & Scratch Left on Disk

- **Checks not run (with reasons):**
  1. **Real-GPU execution of `test_eng8a_gpu.py` (GA3, GA4, GA5 GPU rows, W1b) and cuBLAS-dependent `BackwardGemm::~BackwardGemm()` live unwind (`ENG8AREV1-F07`):** forbidden by seat rules (`No GPU: never run forge-gpu-run or compute-sanitizer`).
  2. **Live `strace` execution of `scripts/eng6_probe.py` / `test_eng6_operand_contracts.py`:** `eng6_probe.py:96` refuses to run unless `CUDA_VISIBLE_DEVICES == ""`, while this review's L58 registration mandates `CUDA_VISIBLE_DEVICES=99` and prohibits unsetting `CUDA_VISIBLE_DEVICES` or importing test files with `CUDA_VISIBLE_DEVICES` grep hits. Reviewed by source reading instead.
  3. **Direct `pytest` import of `test_eng8a_stand_in.py`:** `test_eng8a_stand_in.py:25` matched the L58 `CUDA_VISIBLE_DEVICES` grep census; per L58 (`Guard: no probe imports a file with a hit`), stand-in probes ran directly against `tensor_cuda` (`0` hits) and `eng8_fakert.so`.
- **Scratch files left in `/tmp/eng8arev1_scratch/` (per NO DELETES rule):**
  - `/tmp/eng8arev1_scratch/eng8a.diff`
  - `/tmp/eng8arev1_scratch/census_inrepo.txt`, `census_grm.txt`, `census_grapa.txt`
  - `/tmp/eng8arev1_scratch/slot_sites.txt`
  - `/tmp/eng8arev1_scratch/eng8_fakert.so`
  - `/tmp/eng8arev1_scratch/probe_standin.py`, `probe_standin_results.json`
  - `/tmp/eng8arev1_scratch/probe_functional_numpy.py`
  - `/tmp/eng8arev1_scratch/probe_messages_b_vs_e.py`

---

## 6. Files Read

- Governance & specifications:
  - [/mnt/Shared/HOUSE\_RULES.md](file:///mnt/Shared/HOUSE_RULES.md)
  - [AGENTS.md](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/AGENTS.md)
  - [orders/ENG8A\_DEVICE\_SLOT\_MASK\_FIXES.md](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/orders/ENG8A_DEVICE_SLOT_MASK_FIXES.md)
  - [docs/ENG8\_S0\_SURVEY.md](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/docs/ENG8_S0_SURVEY.md)
  - [artifacts/eng8\_s0/SLOT\_CENSUS.json](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/artifacts/eng8_s0/SLOT_CENSUS.json)
  - [artifacts/eng8\_s0/support/eng8s0\_fakert.c](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/artifacts/eng8_s0/support/eng8s0_fakert.c)
- Changed files in `5be43944d..9ab44bb16` (18 files):
  - [scripts/eng6\_probe.py](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/scripts/eng6_probe.py)
  - [tensor\_cuda/include/tc/core.h](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/include/tc/core.h)
  - [tensor\_cuda/src/apa\_spo/eb3.cuh](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/apa_spo/eb3.cuh)
  - [tensor\_cuda/src/apa\_spo/eb4.cuh](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/apa_spo/eb4.cuh)
  - [tensor\_cuda/src/apa\_spo/packed\_launcher.cuh](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/apa_spo/packed_launcher.cuh)
  - [tensor\_cuda/src/bindings.cpp](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/bindings.cpp)
  - [tensor\_cuda/src/gemm\_apa.cu](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/gemm_apa.cu)
  - [tensor\_cuda/src/gemm\_apa\_refine.cuh](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/gemm_apa_refine.cuh)
  - [tensor\_cuda/src/kernels.cu](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/kernels.cu)
  - [tensor\_cuda/src/matmul.cu](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/matmul.cu)
  - [tensor\_cuda/src/ops.cpp](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/ops.cpp)
  - [tensor\_cuda/src/paint\_raster.cu](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/paint_raster.cu)
  - [tensor\_cuda/tensor\_cuda/\_\_init\_\_.py](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/__init__.py)
  - [tensor\_cuda/tensor\_cuda/functional.py](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tensor_cuda/functional.py)
  - [tensor\_cuda/tests/support/eng8\_fakert.c](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tests/support/eng8_fakert.c)
  - [tensor\_cuda/tests/test\_eng6\_operand\_contracts.py](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tests/test_eng6_operand_contracts.py)
  - [tensor\_cuda/tests/test\_eng8a\_gpu.py](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tests/test_eng8a_gpu.py)
  - [tensor\_cuda/tests/test\_eng8a\_stand\_in.py](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/tests/test_eng8a_stand_in.py)
- Additional supporting engine & harness files read for context:
  - [tensor\_cuda/src/bwd\_selftest.cpp](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/bwd_selftest.cpp)
  - [tensor\_cuda/src/autograd.cpp](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/autograd.cpp)
  - [tensor\_cuda/src/apa\_spo/packed\_prefill.cuh](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/src/apa_spo/packed_prefill.cuh)
  - [scripts/eng6\_f1a1.py](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/scripts/eng6_f1a1.py)
  - [scripts/eng6\_mutants.py](file:///mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/scripts/eng6_mutants.py)
- Grep-only consumer roots:
  - `/mnt/ForgeRealm/GraftRepository/core`
  - `/mnt/ForgeRealm/GRAPA-Native-LLM`

---

## 7. Prior Art

- **Differential / reference-pair testing (`probe_functional_numpy.py`, `probe_messages_b_vs_e.py`):** McKeeman, "Differential Testing for Software" (1998) — unverified in sandbox, lead to check `"McKeeman Differential Testing for Software 1998"`. Taken: comparing two independent implementations (`functional.py` vs per-row NumPy oracle, and Build B vs Build E) on shared inputs.
- **`LD_PRELOAD` runtime interposition and fault injection (`probe_standin.py`):** ENG3/ENG5/ENG8-S0 shims in this repository, and library-level fault injection (LFI, Marinescu and Candea, 2009 — unverified in sandbox, lead to check `"Marinescu Candea LFI library-level fault injection 2009"`). Taken: per-call `nth` failure arming using the round's own `eng8_fakert.c`; ours: unwind + destructor error-slot probes (`ra1_unwind_*`, `bwd_selftest_getdevice`, `apamq_timer_finish_unwind_destroy`).
- **Signed integer overflow boundary analysis (`ENG8AREV1-F01`, `ENG8AREV1-F05`):** SEI CERT C Coding Standard `INT32-C` ("Ensure that operations on signed integers do not result in overflow") and standard two's-complement `INT64_MAX` boundary testing.
- No other prior art known to me.
