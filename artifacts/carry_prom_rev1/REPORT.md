# CARRY-PROM-REV1: Blind Cross-Model Review Report

**Verdict:** **0 BLOCKING, 0 MAJOR, 2 MINOR, 1 NIT.**
**Scope:** Candidate `4b687ad7a` against production main `0b9486150` (`prod-main-20261228`) in `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom` (read-only CPU review; `CUDA_VISIBLE_DEVICES=99`; no GPU runs).
**Not run (by rule):** GPU kernel and parity lines (`artifacts/carry_prom/GPU_LINES.json`, `gpu_line.py`, `gpu_step.py`), `forge-gpu-run`, `compute-sanitizer`, whole-file/suite pytest runs, and any test file touching `CUDA_VISIBLE_DEVICES` per the L58 guard.

---

## 1. Findings by Severity

| ID | Severity | File:Line | Summary |
|---|---|---|---|
| — | **BLOCKING** | — | None. |
| — | **MAJOR** | — | None. |
| `CARRY-PROM-REV1-F01` | **MINOR** | `tensor_cuda/tensor_cuda/apa_packed.py:144` | `packed_ineligible_reason()` calls `_check_dense_carry()` before returning `reason`, hijacking explicit `storage="packed"` ineligibility errors when `TC_APA_SP_CARRY` is `"partition"` or `"row"` and breaking `packed_ineligible_reason()`'s pure query contract. |
| `CARRY-PROM-REV1-F02` | **MINOR** | `tensor_cuda/tensor_cuda/apa_sp2.py:126` | `apa_selective_attention_sp()` runs `_check_dense_carry()` on dense keys before `_dense_sp()` checks `TC_APA_SP == "1"`, inverting enable-gate precedence (`ValueError` vs `RuntimeError`) relative to packed keys when `TC_APA_SP` is OFF. |
| `CARRY-PROM-REV1-F03` | **NIT** | `tensor_cuda/src/apa_spo/packed_prefill.cuh:5` | Stale top-of-file comment still claims `carry = the whole-row running maximum` after `spq_pf::prefill` gained `bool partition` and `"partition"` became the public packed prefill default. |

### Finding Details

1. **`CARRY-PROM-REV1-F01` (MINOR) — `tensor_cuda/tensor_cuda/apa_packed.py:144` (via `apa_sp2.py:92,101-102`)**
   - **Producing path:** Set `TC_APA_SP_CARRY="partition"` (or `"row"`) and call `tc.quantize_sp2_keys(k, 2, storage="packed")` (or any packed-ineligible `k` with explicit `storage="packed"`), or call `tc.apa_packed.packed_ineligible_reason(k, 2)` directly.
   - **Evidence:** `packed_ineligible_reason()` (`apa_packed.py:130-145`) calls `_check_dense_carry()` at line 144 whenever `reason is not None`, before returning `reason` to `quantize_sp2_keys()` (`apa_sp2.py:92`), so `apa_sp2.py:101-102` (`if source == "argument": raise ValueError(f"apa_sp2: storage='packed' cannot be honoured: {reason}")`) is unreachable. With `TC_APA_SP_CARRY` unset, `quantize_sp2_keys(k, 2, storage="packed")` raises `ValueError("apa_sp2: storage='packed' cannot be honoured: bulk_bits=2: packed storage covers 4-bit bulk only")`; with `TC_APA_SP_CARRY="partition"` (explicitly set to the new default), it raises `ValueError("TC_APA_SP_CARRY must be 'split' for dense storage ('row' and 'partition' require packed keys)")` even though `storage="packed"` never falls back to dense storage. Direct calls to `packed_ineligible_reason(k, 2)` also raise `ValueError` instead of returning a string as `apa_packed.py:131` states. Both paths still fail on the host before any device work.

2. **`CARRY-PROM-REV1-F02` (MINOR) — `tensor_cuda/tensor_cuda/apa_sp2.py:126`**
   - **Producing path:** Leave `TC_APA_SP` unset or `"0"` (default OFF), set `TC_APA_SP_CARRY="partition"` (or `"row"` or `"invalid"`), and call `tc.apa_selective_attention_sp(q, k, dense_kq, v, scale, epsilon, bulk_bits=4, margins=dense_margins)`.
   - **Evidence:** `packed_attention()` (`apa_packed.py:505-511`) checks `os.environ.get("TC_APA_SP") != "1"` (`RuntimeError`) *before* reading `TC_APA_SP_CARRY` (`ValueError`), a precedence tested by `test_carry_i1_dispatch.py:121-126` (`test_each_call_and_enable_precedence`). On dense keys, `apa_sp2.py:126` calls `_check_dense_carry()` ahead of `_dense_sp()` (`apa_sp2.py:139-140`), raising `ValueError` on `TC_APA_SP_CARRY` instead of `RuntimeError("apa_sp: experimental entry requires TC_APA_SP=1 (default OFF)")`. Both paths refuse before any device work.

3. **`CARRY-PROM-REV1-F03` (NIT) — `tensor_cuda/src/apa_spo/packed_prefill.cuh:5`**
   - **Producing path:** Source reading / comment-property audit (`HOUSE_RULES.md` §3, §8) of `tensor_cuda/src/apa_spo/packed_prefill.cuh:1-7`.
   - **Evidence:** Lines 5–6 still state `carry = the whole-row running maximum (the dense prefill rule, kernels.cu apa_selective_sp_kernel)`, which is superseded by `bool partition` (`packed_prefill.cuh:49,88,202`) and the promoted default (`apa_packed.py:509,531`).

---

## 2. Answers to Review Questions (1–7)

### Question 1: The kernel reset
- **Exact 2,048-key partition reset across query rows, chunks, and head groupings (`reasoning` + `code reading`):** **Yes.**
  - `TC_APA_SPLITK_PART_KEYS` is `128 * 16 = 2048` (`tensor_cuda/src/kernels.cu:2618`).
  - `spq_pf::prefill` (`tensor_cuda/src/apa_spo/packed_prefill.cuh:45-189`) launches one 32-lane warp per query row `row = blockIdx.x` (`<<<rows, 32>>>` at `packed_prefill.cuh:257`, `rows = B * H * L`). It decomposes `i = row % L`, `h = (row / L) % H`, `b = (row / L) / H`, `kvbh = (int64_t)b * KVH + h / group` (`packed_prefill.cuh:50-53`), and visible key limit `smax = causal ? S - L + i + 1 : S` (`packed_prefill.cuh:54`, with `1 <= smax <= S <= INT_MAX` enforced by `packed_prefill.cuh:218-226`).
  - `bulk_max` starts at `-INFINITY` (`packed_prefill.cuh:83`) for `j = 0`, and at the top of `for (int j = 0; j < smax; ++j)` (`packed_prefill.cuh:87-88`) resets via:
    `if (partition && j > 0 && j % TC_APA_SPLITK_PART_KEYS == 0) bulk_max = -INFINITY;`
    Because `j` counts from key `0` of the supplied visible prefix `[0, smax)`, the reset fires at `j = 2048, 4096, 6144, ...`, matching packed decode's partition origin `first = (start / PK) * PK / C` (`d1.cuh:114`, `parallel.cuh:90`, `spq4.cuh:181` with `PK = 2048, C = 256`). Thus for any causal position `p`, the visible keys `0..p` and every reset boundary are identical whether `p` is evaluated as decode `(1, p+1)`, the first row of a prefill chunk `(L, p+L)`, or an interior/last row of a prefill chunk `(L, p+1)`, for every `G = H / KVH` and both `SEQ = true` (`D == 64 && (G == 4 || G == 8 || cap <= 64)`, `packed_prefill.cuh:91-112,245`) and `SEQ = false` (lane reduction, `packed_prefill.cuh:113-130`). In `SEQ`, `block` caches 32 raw bulk scores at `(j & 31) == 0` (`2048 % 32 == 0`) without touching `bulk_max`, and all 32 lanes update `bulk_max` identically.
- **Can a key in one partition influence a later partition's threshold?** **No.**
  - At every `j = 2048 * k` (`k >= 1`), `bulk_max` is unconditionally overwritten with `-INFINITY` before key `j`'s `bulk_max = fmaxf(bulk_max, bulk)` and `refine = bulk >= bulk_max - delta` (`packed_prefill.cuh:88,135-136`). Even `+INFINITY` or `NaN` bulk scores in `[0, 2048 * k)` cannot carry into `[2048 * k, smax)`'s refine threshold. Meanwhile, the online-softmax state (`m`, `denom`, `acc[t]`, `packed_prefill.cuh:83,152-162`) is *not* reset, so softmax normalization and non-finite score propagation across the full visible row remain intact.
- **Is the row path unchanged?** **Yes.**
  - When `carry == "row"`, `apa_spq_prefill_run` sets `partition = false` (`packed_prefill.cuh:202`), the branch at line 88 never fires, and `_spo2.packed_prefill` defaults to `py::arg("carry") = "row"` (`tensor_cuda/src/bindings.cpp:3125`), preserving pre-promotion behavior for direct native callers omitting `carry`.

### Question 2: The selector
- **Routing per `TC_APA_SP_CARRY` value (`code reading` + `unit test`):**
  In `packed_attention` (`tensor_cuda/tensor_cuda/apa_packed.py:509-543`):
  `carry = os.environ.get("TC_APA_SP_CARRY") or "partition"`.
  - **Unset (`None`) or empty (`""`):** `carry` resolves to `"partition"`.
    - Prefill (`L != 1`, i.e., `L > 1` for valid `L >= 1`): passes `carry="partition"` to `_spo2.packed_prefill` (`apa_packed.py:531-533`); kernel runs 2,048-key partition carry (`partition = true`).
    - Decode (`L == 1`): sets `decode_carry = "partition"` and passes `carry="partition", gqa_path="r2"` to `_spo2.packed_run` (`apa_packed.py:536-539`); kernel runs 2,048-key partition carry.
  - **`"partition"`:** Identical to unset/empty in both prefill (`carry="partition"`) and decode (`carry="partition"`).
  - **`"split"`:**
    - Prefill (`L != 1`): `options = {}`, calls `_spo2.packed_prefill` without `carry` (`apa_packed.py:531-533`), taking binding default `carry="row"` (`bindings.cpp:3125`, whole-row carry).
    - Decode (`L == 1`): `decode_carry = "partition"`, calls `_spo2.packed_run(..., carry="partition")` (2,048-key partition carry).
  - **`"row"`:**
    - Prefill (`L != 1`): `options = {}`, calls `_spo2.packed_prefill` with binding default `carry="row"` (whole-row carry).
    - Decode (`L == 1`): `decode_carry = "row"`, calls `_spo2.packed_run(..., carry="row")` (`launcher.cuh:216` sets `pk = nc * 256`, whole-row carry).
  - **Anything else (e.g., `"invalid"`, `"ROW"`, `" partition"`):** Rejected with `ValueError("TC_APA_SP_CARRY must be 'split', 'row' or 'partition'")` at `apa_packed.py:510-511` (and on dense routes with `ValueError("TC_APA_SP_CARRY must be 'split' for dense storage ('row' and 'partition' require packed keys)")` at `apa_packed.py:100-101`).
- **Does an unknown value raise before any device work?**
  - **In `apa_selective_attention_sp` and `packed_attention`:** **Yes.** Checked at `apa_packed.py:510-511` (packed) and `apa_sp2.py:126` (dense) before margin lookup, source checks, allocations, or native calls, leaving `last_route("attention")` untouched (`test_carry_i1_dispatch.py:81-87,125-128`).
  - **In `quantize_sp2_keys`:** On dense routes (`storage="dense"`, `TC_APA_SP_STORAGE="dense"`, or ineligible fallback), `_check_dense_carry()` (`apa_packed.py:118,144`) raises `ValueError` before any quantization table/kernel work. On eligible packed requests (`quantize_sp2_keys(k, 4)` with default/explicit packed storage), `TC_APA_SP_CARRY` is intentionally not read during key packing (so one `PackedSpKeys` object can serve multiple attention calls with different `TC_APA_SP_CARRY` values); packing runs on device and the unknown selector value then raises `ValueError` at `apa_selective_attention_sp` before any attention device work.
- **Is the route label honest?** **Yes for attention; static by design for quantize.**
  - `last_route("attention")["backend"]` records `"spq_packed_prefill_tq4_partition"` vs `"spq_packed_prefill_tq4_row"` for `L != 1` (`apa_packed.py:534`), `"spq4_packed_r2_tq4_row"` vs `"spq4_packed_r2_tq4_partition"` (`PACKED_BACKEND`) for `L == 1` (`apa_packed.py:540`), and `"sp_epsilon_dense"` for dense (`apa_sp2.py:131`), matching the exact native kernel mode launched in every case.
  - Note: `last_route("quantize")["backend"]` (`apa_sp2.py:98`) and `PackedSpKeys.provenance()["backend"]` (`apa_packed.py:311`) always record the module constant `PACKED_BACKEND = "spq4_packed_r2_tq4_partition"` at key-packing time regardless of later per-call `TC_APA_SP_CARRY` settings (`CARRY_I1_ARMS.md` R-C2).

### Question 3: Dense storage
- **Unchanged with selector unset, and refuses `row` and `partition` before device work (`code reading` + `unit test`):**
  - With `TC_APA_SP_CARRY` unset (`None`), empty (`""`), or `"split"`, `_check_dense_carry()` (`apa_packed.py:99-101`) is a no-op; `quantize_sp2_keys` and `apa_selective_attention_sp` execute the unchanged `_dense_sp` -> `_C.apa_selective_attention_sp_epsilon` path (`apa_sp2.py:129-149`, `kernels.cu:9835-9897`), which runs 2,048-key split-K partition decode for `L == 1` (`apa_sp1_1.cuh:149-183`) and whole-row `apa_selective_sp_kernel` for `L > 1` (`kernels.cu:9752-9831`).
  - With `TC_APA_SP_CARRY` set to `"row"`, `"partition"`, or any invalid string, `_check_dense_carry()` raises `ValueError` before device work at all three dense entry paths: explicit/env dense `quantize_sp2_keys` (`apa_packed.py:117-118`), packed-to-dense fallback `quantize_sp2_keys` (`apa_packed.py:144`), and cached dense `kq` passed directly to `apa_selective_attention_sp` (`apa_sp2.py:126`), subject only to the two minor edge cases in `CARRY-PROM-REV1-F01` and `CARRY-PROM-REV1-F02`.
- **Can any public entry reach the packed kernels with an unchecked carry value?** **No.**
  - Every native C++ packed launcher validates `carry` in `{"row", "partition"}` on the host before any device allocation or kernel launch:
    - `apa_spq_prefill_run` (`packed_prefill.cuh:202-203`, throws `std::invalid_argument` -> `ValueError`);
    - `apa_spq1_core_check` (`launcher.cuh:150`, via `apa_spq1_run` at `packed_launcher.cuh:380` before `apa_spq1_rotate`, and via `apa_spo2_run` at `packed_launcher.cuh:134`, throws `std::runtime_error` -> `RuntimeError`);
    - `apa_spq4_tc` (`spq4.cuh:370`) and `apa_spq6_tq4_tc` (`spq6.cuh:197`, before `apa_spq1_rotate` at line 237), covering all branches of `apa_spq4_run` (`spq4.cuh:461-474`);
    - `apa_eb2b_run` (`eb2b.cuh:153`), `apa_eb3_run` (`eb3.cuh:932`, also covering `apa_eb3_run_pitched` and `apa_session_decode` which passes `"row"` at `eb3.cuh:1203`), and `apa_eb4_run` (`eb4.cuh:693`, also covering `apa_eb4_run_pitched`).

### Question 4: Callers
- **`packed_attention` callers (`operand census`):**
  - The sole product caller is `apa_selective_attention_sp` at `tensor_cuda/tensor_cuda/apa_sp2.py:124`, which forwards arguments unchanged and assumes no carry default of its own.
  - Test/probe references (`test_apa_ds1def_host.py:347`, `test_apa_p1f3_cpu.py:120`, `scripts/apa_ds1def_probe.py:63`) only check `TC_APA_SP=1` flag-off refusal, source text, or function signature.
- **Other callers assuming the old default (`operand census`):**
  - **Product code (`tensor_cuda/`) and active test suite (`tensor_cuda/tests/`, `tests/`, `tc_signal/`) and promotion staging (`artifacts/carry_prom/gpu_*.py`):** **None.** The two tests that previously pinned the old prefill default (`test_apa_p1d_policy.py:594,598` and `test_carry_i1_dispatch.py:105-108`) were updated to expect `"partition"`.
  - **Historical round scripts under `scripts/` (not called by pytest or `artifacts/carry_prom/gpu_step.py`):**
    - `scripts/carry_i1_gpu_rows.py:22,165-169,220,303` (`set_rule("A")` unsets `TC_APA_SP_CARRY` and expects `"split"` / `"spq_packed_prefill_tq4_row"`) and `scripts/carry_i1_mutate.py:26` (anchors on `'    carry = os.environ.get("TC_APA_SP_CARRY") or "split"'`), both added in CARRY-I1 and left read-only by `orders/CARRY_PROM_DEFAULT.md:115`. `artifacts/carry_prom/gpu_step.py` imports data/slice helpers from `carry_i1_gpu_rows` (`batches`, `operands`, `slices`, `route`, `informative`, `equal`, `target`, `first_diff`) and never calls `set_rule`, `compute`, or `judge`.
    - Pre-existing historical PF2 gate scripts (`scripts/apa_p1pf2_g45.py:292,409`, `scripts/apa_pf2f1_g45.py:292,409`, `scripts/apa_pf2f1_gpu.py:257`, `scripts/apa_p1pf2_q1.py:39`, `scripts/apa_p1pf2_mut.py:128`, `scripts/apa_p1pf2_g2.py:120`) also check `'spq_packed_prefill_tq4_row'` from APA-PF2 and are not imported by any test.
- **Callers passing a `carry` that the `TC_APA_SP_CARRY` selector does not check (`operand census`):**
  - By design (`CARRY_I1_ARMS.md` R-C5), the separate opt-in public/internal entries `tc.apa_eb2b` (`__init__.py:1859`, required `carry`), `tc.apa_eb3` / `apa_eb3_pitched` (`__init__.py:1873,1879`, `carry="partition"`), `tc.apa_eb4` / `apa_eb4_pitched` (`__init__.py:1896,1902`, `carry="partition"`), `tc.ApaDecodeSession.decode` (`apa_decode_session.py:173` -> `eb3.cuh:1203`, fixed `"row"`), `_C.apa_selective_attention_sp_d1` (`__init__.py:1661`), `_C.apa_selective_attention_sp_d1_packed` (`__init__.py:1841`), and raw `_spo2.{run,packed_run,packed_prefill,eb2b_run,eb3_run*,eb4_run*}` do not consult `TC_APA_SP_CARRY`; instead, each passes `carry` directly to its native C++ launcher, where `carry in {"row", "partition"}` is enforced on the host before any device work.

### Question 5: Tests
- **Do the new and changed tests fail under the three regressions (`unit test` + `scratch mutation verification`):** **Yes — all five mutant variants were independently seeded in `/tmp/carrypromrev1_scratch/` via `APA_P1D_SRC` and killed (`rc = 1`):**
  1. **Default reverts to `split` (`mP1_revert_split`):** Killed by `test_carry_prom_default.py::test_default[unset-3]`, `test_default[empty-3]`, `test_carry_i1_dispatch.py::test_dispatch[packed-unset-3]`, `test_dispatch[packed-empty-3]`, and `test_apa_p1d_policy.py::test_prefill_on_packed_keys_routes_to_packed_prefill`.
  2. **Explicit `split` changes (`mP2a_split_to_partition` and `mP2b_split_to_row`):** Mapping `"split"` to `"partition"` is killed by `test_carry_prom_default.py::test_split[3]` and `test_carry_i1_dispatch.py::test_dispatch[packed-split-3]`; mapping `"split"` to `"row"` is killed by `test_carry_prom_default.py::test_split[1]` and `test_carry_i1_dispatch.py::test_dispatch[packed-split-1]`.
  3. **Dense storage takes the new default (`mP3a_dense_default_partition` and `mP3b_dense_accepts_partition`):** Defaulting unset `TC_APA_SP_CARRY` to `"partition"` inside `_check_dense_carry()` is killed by `test_carry_prom_default.py::test_dense[1]`, `test_dense[3]`, and `test_carry_i1_dispatch.py::test_dispatch[dense-unset-*]`; allowing `"partition"` on dense storage is killed by `test_carry_i1_dispatch.py::test_dispatch[dense-partition-3]`.
- **Is any old assertion weakened?** **No.**
  - Across all existing test files relative to `prod-main-20261228`, only `tensor_cuda/tests/test_apa_p1d_policy.py:594,598` changed: two exact-equality assertions (`kwargs == {"fmt": "tq4"}` -> `kwargs == {"fmt": "tq4", "carry": "partition"}` and `route["backend"] == "spq_packed_prefill_tq4_row"` -> `"spq_packed_prefill_tq4_partition"`). No tolerance, skip condition, or assertion strength was relaxed.
- **Do the bitwise rows compare real, nonconstant outputs and masks?**
  - **CPU rows (`test_carry_prom_default.py:17-77`):** Because TensorCUDA cannot allocate device tensors without a visible GPU (`HOST-TENSOR-NEEDS-DEVICE`), the CPU test replaces `_spo2.packed_prefill` and `_spo2.packed_run` with a deterministic NumPy double (`sample()`, calling `apa_sp1_reference.dense_scores`) and compares raw `.tobytes()` against `carry_i1_reference.refine_mask`. Every mask row (`(length, 2050)`) is explicitly verified nonconstant and causally masked (`assert row[:n].any() and not row[:n].all() and not row[n:].any()`, line 33), and `test_split[3]` additionally asserts `split` bytes `!=` `partition` bytes for both `out` and `mask` (line 77). Note that `values` in `sample()` has `VD = 1` (`shape (2050, 1)`), so `out` has 3 distinct positive finite floats at `length = 3` (`[0.1995817, 0.1998079, 0.1997883]`), whereas at `length = 1` `out` has shape `(1, 1)` (a single positive finite float `0.1997883`, which differs from the `"row"` value `0.1995623` on that fixture).
  - **Staged GPU rows (`artifacts/carry_prom/gpu_step.py:50-73` -> `scripts/carry_i1_gpu_rows.py:130-146`, lead-run):** Compare real CUDA kernel outputs `(1, H, L, VD)` (`VD in {64, 128}`) and diagnostic masks `(1, H, L, S)` bit-for-bit, guarded by `rows.informative()` (`np.isfinite(out).all() and np.any(out != out.flat[0])` and `0 < pop < n` with zero causal tail on every row).

### Question 6: Docs
- **Does `docs/APA.md` match the implementation (`code reading`):** **Yes.**
  - `docs/APA.md:126-134` accurately states:
    1. **Default & explicit `partition`:** With packed keys, `TC_APA_SP_CARRY` unset, empty, or `partition` resets the running maximum every 2,048 keys in both prefill and decode, and is the default (`apa_packed.py:509,531,536`, `packed_prefill.cuh:88`, `kernels.cu:2618`).
    2. **Explicit `row` and `split`:** `row` carries the maximum across the whole row in both phases; `split` restores the previous packed default (whole-row prefill, partitioned decode) (`apa_packed.py:531-540`).
    3. **2,048-key boundary:** States both the 2,048-key reset interval and that all rules agree through 2,048 visible keys (`smax <= 2048` implies `j < 2048`, so `j > 0 && j % 2048 == 0` never triggers in prefill and `start / 2048 == 0` in decode).
    4. **Dense storage's rule:** States that dense storage keeps whole-row prefill and partitioned decode when unset, empty, or `split`, and rejects `row` and `partition` (`apa_packed.py:99-101`, `apa_sp2.py:126`, `kernels.cu:9772,9870`).

### Question 7: New defects anywhere in the diff
- **Memory safety, races, wrong results, weakened/unfailing tests (`code reading` + `unit test`):** **None found.**
  - In `packed_prefill.cuh`, `spq_pf::prefill` runs one warp (`blockDim.x = 32`) per query row; `partition`, `j`, `smax`, `bulk`, `bulk_max`, and `refine` are warp-uniform across all 32 lanes, so `__shfl_sync(FULL, ...)` and `__shfl_down_sync(FULL, ...)` have no divergent-lane UB or race. All buffer indexing uses widened `int64_t` offsets bounded by host extent checks (`apa_spq1_buffer_check` and `apa_spo_require_attention_extents`).
  - No margin, pinned SHA-256, `e_q` value, `derive_delta` rounding rule, public Python signature, or test tolerance changed.
  - The only defects found in the diff are the two host-refusal ordering/message issues (`CARRY-PROM-REV1-F01`, `CARRY-PROM-REV1-F02`, both **MINOR** and failing closed before any device work) and one stale header comment (`CARRY-PROM-REV1-F03`, **NIT**).

---

## 3. Operand Census Summary

1. **Readers of `TC_APA_SP_CARRY`:**
   - Product: `tensor_cuda/tensor_cuda/apa_packed.py:100` (`_check_dense_carry`), `tensor_cuda/tensor_cuda/apa_packed.py:509` (`packed_attention`).
   - Tests: `tensor_cuda/tests/test_carry_i1_dispatch.py:19,27-29,129` (reused by `test_carry_prom_default.py:13,53`).
   - Staging/scripts: `artifacts/carry_prom/gpu_line.py:44` (env hygiene check), `artifacts/carry_prom/gpu_step.py:47,56` (via `rows.SELECTOR`), `scripts/carry_i1_gpu_rows.py:21,165-169`, `scripts/carry_i1_gpu_step.py:183`, `scripts/carry_i1_suite.py:196`, `scripts/carry_i1_mutate.py:26-33`, `scripts/carry_i1f1_evidence.py:97,125`.
2. **Callers of `packed_attention`, `packed_prefill`, and `packed_run`:**
   - `packed_attention`: defined at `apa_packed.py:501`; called in product only at `apa_sp2.py:124`; called in flag-off host test at `test_apa_ds1def_host.py:347`.
   - `packed_prefill`: bound at `bindings.cpp:3117` (`apa_p1pf2_packed_prefill` -> `apa_spq_prefill_run` in `packed_prefill.cuh:197,281`); called in product only at `apa_packed.py:532`; called directly in tests/scripts at `test_apa_ds1def_host.py:334`, `scripts/apa_pf2f3_nonfinite.py:60,63,125,193`, `scripts/carry_i1_gpu_rows.py:208,227,228,232,243`, and historical PF2 scripts.
   - `packed_run`: bound at `bindings.cpp:3098` (`tc::apa_spq4_run` in `spq4.cuh:461`); aliased at `__init__.py:1834` (`_C.apa_spq1_dump`) and wrapped at `__init__.py:1841-1845` (`_C.apa_selective_attention_sp_d1_packed`); called in product at `apa_packed.py:537`; called directly in tests/scripts at `test_apa_ds1def_host.py:331-333`, `scripts/apa_pf2f3_nonfinite.py:45,178,191`, `scripts/carry_i1_gpu_rows.py:208,243`, and historical P1/PF2 scripts.
3. **Uses of `carry` argument & `TC_APA_SPLITK_PART_KEYS`:**
   - `TC_APA_SPLITK_PART_KEYS = 128 * 16` (`kernels.cu:2618`), used in `packed_prefill.cuh:88`, `launcher.cuh:103`, and `kernels.cu:2964,3008,3105` (`apa_int4_fixed_partition_layout`).
   - Native `carry` / `carry_mode` parameters: `packed_prefill.cuh:200,202`, `launcher.cuh:147,150,207,216`, `packed_launcher.cuh:133,371`, `spq4.cuh:367,370,461`, `spq6.cuh:194,197`, `eb2b.cuh:148,153`, `eb3.cuh:928,932,1168,1173,1203`, `eb4.cuh:690,693,861,866`, `bindings.cpp:3083,3106,3125,3145,3158,3166,3205,3214`.

---

## 4. Commands Run and Outputs

1. **Create scratch directory and inspect production diff (`exit 0`):**
   ```
   mkdir -p /tmp/carrypromrev1_scratch && TMPDIR=/tmp/carrypromrev1_scratch CUDA_VISIBLE_DEVICES=99 timeout 60s nice -n 19 git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom diff --name-status prod-main-20261228 4b687ad7a && echo "=== DIFF ===" && TMPDIR=/tmp/carrypromrev1_scratch CUDA_VISIBLE_DEVICES=99 timeout 60s nice -n 19 git -C /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom diff prod-main-20261228 4b687ad7a -- tensor_cuda docs/APA.md
   ```
   Output summary: Listed all added/modified files between `prod-main-20261228` (`0b9486150`) and `4b687ad7a` (modified under `tensor_cuda` and `docs`: `docs/APA.md`, `tensor_cuda/src/apa_spo/packed_prefill.cuh`, `tensor_cuda/src/bindings.cpp`, `tensor_cuda/tensor_cuda/apa_packed.py`, `tensor_cuda/tensor_cuda/apa_sp2.py`, `tensor_cuda/tests/test_apa_p1d_policy.py`; added under `tensor_cuda/tests`: `carry_i1_reference.py`, `test_carry_i1_dispatch.py`, `test_carry_i1_rule.py`, `test_carry_prom_default.py`) and printed the full unified diff.

2. **Working-tree delta check, L58 `CUDA_VISIBLE_DEVICES` guard census, and operand censuses (`exit 0`):**
   ```
   TMPDIR=/tmp/carrypromrev1_scratch CUDA_VISIBLE_DEVICES=99 timeout 60s nice -n 19 bash -c 'cd /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom && git diff --name-status 4b687ad7a && grep -rn "CUDA_VISIBLE_DEVICES" tensor_cuda/tests && grep -rn --exclude-dir=.git --exclude-dir=logs --exclude="REPORT.md" --exclude="LEDGER.md" "TC_APA_SP_CARRY" tensor_cuda scripts docs orders artifacts/carry_prom/gpu_line.py artifacts/carry_prom/gpu_step.py && grep -rnE --exclude-dir=.git --exclude-dir=logs --exclude="REPORT.md" --exclude="LEDGER.md" "packed_attention|packed_prefill|packed_run" tensor_cuda scripts docs artifacts/carry_prom/gpu_line.py artifacts/carry_prom/gpu_step.py && grep -rnE --exclude-dir=.git --exclude-dir=logs --exclude="REPORT.md" --exclude="LEDGER.md" "TC_APA_SPLITK_PART_KEYS|carry[[:space:]]*=|const std::string& carry|py::arg\(\"carry\"\)" tensor_cuda scripts artifacts/carry_prom/gpu_line.py artifacts/carry_prom/gpu_step.py'
   ```
   Output summary: `git diff --name-status 4b687ad7a` showed only `A orders/CARRY_PROM_REV1_GEMINI.md`. L58 census returned 58 lines across 30 test files (none in `test_carry_prom_default.py`, `test_carry_i1_dispatch.py`, `test_carry_i1_rule.py`, or `test_apa_p1d_policy.py`). Operand censuses returned all readers/callers summarized in Section 3.

3. **Locate dense SP kernel and bindings (`exit 0`):**
   ```
   TMPDIR=/tmp/carrypromrev1_scratch CUDA_VISIBLE_DEVICES=99 timeout 60s nice -n 19 grep -nE "apa_selective_sp_kernel|apa_selective_attention_sp" /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom/tensor_cuda/src/kernels.cu /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom/tensor_cuda/src/bindings.cpp
   ```
   Output: `kernels.cu:9752` (`apa_selective_sp_kernel`), `kernels.cu:9835,9878,9879` (`apa_selective_attention_sp`), `bindings.cpp:2453,2461,2476,2482`.

4. **Check test-to-script imports and public API callers across `tensor_cuda`, `tests`, `tc_signal` (`exit 0`):**
   ```
   TMPDIR=/tmp/carrypromrev1_scratch CUDA_VISIBLE_DEVICES=99 timeout 60s nice -n 19 bash -c 'cd /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom && grep -rnE "apa_pf2|apa_p1pf2|carry_i1|carry_s0|spq_packed_prefill" tensor_cuda/tests tests 2>/dev/null; grep -rnE "apa_selective_attention_sp|quantize_sp2_keys|packed_ineligible_reason|resolve_storage" tensor_cuda tests tc_signal 2>/dev/null'
   ```
   Output summary: Confirmed no test imports historical `apa_p1pf2_*` / `apa_pf2f1_*` scripts (`test_apa_pf2_nonfinite.py` imports `apa_pf2f3_nonfinite`, which calls raw `_spo2.packed_prefill` without `TC_APA_SP_CARRY`), and no caller in `tc_signal` or `tensor_cuda` outside `apa_sp2.py` calls `packed_attention`.

5. **Single CPU test node IDs — dispatch, default, rule, and policy (`exit 0`):**
   ```
   TMPDIR=/tmp/carrypromrev1_scratch PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=99 timeout 120s nice -n 19 python3 -B -m pytest -p no:cacheprovider --basetemp=/tmp/carrypromrev1_scratch/bt1 -v \
     tensor_cuda/tests/test_carry_prom_default.py::test_default[unset-1] \
     tensor_cuda/tests/test_carry_prom_default.py::test_default[unset-3] \
     tensor_cuda/tests/test_carry_prom_default.py::test_default[empty-3] \
     tensor_cuda/tests/test_carry_prom_default.py::test_split[1] \
     tensor_cuda/tests/test_carry_prom_default.py::test_split[3] \
     tensor_cuda/tests/test_carry_prom_default.py::test_dense[1] \
     tensor_cuda/tests/test_carry_prom_default.py::test_dense[3] \
     tensor_cuda/tests/test_carry_i1_dispatch.py::test_dispatch[packed-unset-3] \
     tensor_cuda/tests/test_carry_i1_dispatch.py::test_dispatch[packed-split-3] \
     tensor_cuda/tests/test_carry_i1_dispatch.py::test_dispatch[packed-row-1] \
     tensor_cuda/tests/test_carry_i1_dispatch.py::test_dispatch[packed-invalid-3] \
     tensor_cuda/tests/test_carry_i1_dispatch.py::test_dispatch[dense-partition-3] \
     tensor_cuda/tests/test_carry_i1_dispatch.py::test_dispatch[dense-row-1] \
     tensor_cuda/tests/test_carry_i1_dispatch.py::test_each_call_and_enable_precedence \
     tensor_cuda/tests/test_carry_i1_rule.py::test_px1 \
     tensor_cuda/tests/test_carry_i1_rule.py::test_call_split[partition-2049] \
     tensor_cuda/tests/test_carry_i1_rule.py::test_captured[SP4-L00] \
     tensor_cuda/tests/test_apa_p1d_policy.py::test_prefill_on_packed_keys_routes_to_packed_prefill
   ```
   Output: `18 passed in 1.93s` (including `test_captured[SP4-L00]` on the real SPQ3 capture).

6. **Edge-case producing-path probe on recording fake package (`exit 0`):**
   ```
   TMPDIR=/tmp/carrypromrev1_scratch PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=99 timeout 60s nice -n 19 python3 -B -c '<probe F01, F02, and invalid-selector quantize_sp2_keys>'
   ```
   Output (verbatim):
   ```
   UNSET explicit packed ineligible: ValueError apa_sp2: storage='packed' cannot be honoured: bulk_bits=2: packed storage covers 4-bit bulk only
   PARTITION explicit packed ineligible: ValueError TC_APA_SP_CARRY must be 'split' for dense storage ('row' and 'partition' require packed keys)
   PARTITION packed_ineligible_reason raised: ValueError TC_APA_SP_CARRY must be 'split' for dense storage ('row' and 'partition' require packed keys)
   TC_APA_SP OFF + CARRY=partition (packed): RuntimeError apa_sp: experimental entry requires TC_APA_SP=1 (default OFF)
   TC_APA_SP OFF + CARRY=partition (dense): ValueError TC_APA_SP_CARRY must be 'split' for dense storage ('row' and 'partition' require packed keys)
   CARRY=invalid quantize_sp2_keys(k, 4) device calls: ['workspace', 'append'] quantize route: {'storage': 'packed', 'backend': 'spq4_packed_r2_tq4_partition', 'source': 'default', 'fallback_reason': None, 'bulk_bits': 4}
   ```

7. **Additional single CPU test node IDs and independent 5-mutant kill check in scratch (`exit 0`, each inner mutant pytest `exit 1`):**
   ```
   TMPDIR=/tmp/carrypromrev1_scratch PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=99 timeout 120s nice -n 19 python3 -B -m pytest -p no:cacheprovider --basetemp=/tmp/carrypromrev1_scratch/bt2 -v \
     tensor_cuda/tests/test_carry_i1_rule.py::test_split_all_short_prefixes \
     tensor_cuda/tests/test_carry_i1_rule.py::test_captured[SP4-L07-tie] \
     tensor_cuda/tests/test_carry_i1_dispatch.py::test_line_scripts_import && \
   TMPDIR=/tmp/carrypromrev1_scratch PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=99 timeout 120s nice -n 19 python3 -B -c '<5 APA_P1D_SRC mutants under /tmp/carrypromrev1_scratch>'
   ```
   Output (verbatim):
   ```
   3 passed in 6.12s
   MUTANT mP1_revert_split: rc=1 summary=2 failed in 0.63s
   MUTANT mP2a_split_to_partition: rc=1 summary=1 failed in 0.41s
   MUTANT mP2b_split_to_row: rc=1 summary=1 failed in 0.37s
   MUTANT mP3a_dense_default_partition: rc=1 summary=1 failed in 1.59s
   MUTANT mP3b_dense_accepts_partition: rc=1 summary=1 failed in 1.53s
   ```

8. **Verify deliverables schema, public-writing hygiene, and worktree cleanliness (`exit 0`):**
   ```
   TMPDIR=/tmp/carrypromrev1_scratch PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=99 timeout 60s nice -n 19 bash -c 'cd /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_carryprom && git status --porcelain -uall && python3 -B -c "<validate findings.json schema/files/lines and public-hygiene scan of findings.json and REPORT.md>"'
   ```
   Output (verbatim):
   ```
   ?? artifacts/carry_prom_rev1/REPORT.md
   SCHEMA_AND_PUBLIC_CHECK_OK 3
   ```

---

## 5. Files Read

- `/mnt/Shared/HOUSE_RULES.md`
- `AGENTS.md` (loaded via workspace rules)
- `docs/APA.md`
- `orders/CARRY_PROM_DEFAULT.md`
- `orders/CARRY_I1_ARMS.md`
- `orders/CARRY_I1_F1_DENSE_GUARD.md`
- `tensor_cuda/src/apa_spo/packed_prefill.cuh`
- `tensor_cuda/src/apa_spo/launcher.cuh`
- `tensor_cuda/src/apa_spo/packed_launcher.cuh`
- `tensor_cuda/src/apa_spo/packed.cuh`
- `tensor_cuda/src/apa_spo/d1.cuh`
- `tensor_cuda/src/apa_spo/parallel.cuh`
- `tensor_cuda/src/apa_spo/spq4.cuh`
- `tensor_cuda/src/apa_spo/spq6.cuh`
- `tensor_cuda/src/apa_spo/eb2b.cuh` (lines 140–230)
- `tensor_cuda/src/apa_spo/eb3.cuh` (lines 920–1220)
- `tensor_cuda/src/apa_spo/eb4.cuh` (lines 680–880)
- `tensor_cuda/src/apa_sp1_1.cuh`
- `tensor_cuda/src/apa_sp2.cuh`
- `tensor_cuda/src/kernels.cu` (lines 2610–3200, 9750–9910)
- `tensor_cuda/src/bindings.cpp` (lines 1–800, 2500–3222)
- `tensor_cuda/tensor_cuda/__init__.py`
- `tensor_cuda/tensor_cuda/apa_packed.py`
- `tensor_cuda/tensor_cuda/apa_sp2.py`
- `tensor_cuda/tensor_cuda/apa_decode_session.py`
- `tensor_cuda/tests/carry_i1_reference.py`
- `tensor_cuda/tests/test_carry_i1_dispatch.py`
- `tensor_cuda/tests/test_carry_i1_rule.py`
- `tensor_cuda/tests/test_carry_prom_default.py`
- `tensor_cuda/tests/test_apa_p1d_policy.py`
- `tensor_cuda/tests/apa_sp1_reference.py`
- `tensor_cuda/tests/apa_sp1_1_reference.py`
- `tensor_cuda/tests/test_apa_p1f2_cpu.py` (lines 230–300, 380–430)
- `tensor_cuda/tests/test_apa_p1f3_cpu.py` (lines 80–170)
- `tensor_cuda/tests/test_apa_pf2_nonfinite.py`
- `tensor_cuda/tests/test_apa_ds1def_host.py` (lines 250–380)
- `tensor_cuda/tests/test_apa_sp2.py`
- `tensor_cuda/tests/test_apa_ds1_pitched.py`
- `artifacts/carry_prom/K0.json`
- `artifacts/carry_prom/K1.json` (lines 1–800)
- `artifacts/carry_prom/K2.json`
- `artifacts/carry_prom/K3_CLEAN_EXPORT.json` (`K3.json` checked: absent; `K3_CLEAN_EXPORT.json` is the K3 receipt)
- `artifacts/carry_prom/K4.json`
- `artifacts/carry_prom/K5.json`
- `artifacts/carry_prom/SPLIT.json`
- `artifacts/carry_prom/GPU_LINES.json`
- `artifacts/carry_prom/VERDICT_FIXTURES.json`
- `artifacts/carry_prom/gpu_line.py`
- `artifacts/carry_prom/gpu_step.py`
- `scripts/carry_i1_build.py`
- `scripts/carry_i1_gpu_line.py`
- `scripts/carry_i1_gpu_rows.py`
- `scripts/carry_i1_gpu_step.py`
- `scripts/carry_i1_gpu_verdict.py`
- `scripts/carry_i1_host.py`
- `scripts/carry_i1_mutate.py`
- `scripts/carry_i1_suite.py`
- `scripts/carry_i1f1_evidence.py`
- `scripts/carry_s0_model.py`
- `scripts/carry_s0_replay.py`
- `scripts/carry_s0_verify.py`
- `scripts/apa_pf2f3_nonfinite.py`

*(Excluded files not read: `artifacts/carry_prom/REPORT.md`, `artifacts/carry_prom/LEDGER.md`, all `artifacts/carry_i1*/REPORT.md`, `logs/`, and commit messages.)*

---

## 6. Retained Scratch (`NO DELETES`)

Under `/tmp/carrypromrev1_scratch/`:
- `bt1/`, `bt2/`: pytest `--basetemp` directories for the two single-node CPU test runs;
- `mP1_revert_split/`, `mP2a_split_to_partition/`, `mP2b_split_to_row/`, `mP3a_dense_default_partition/`, `mP3b_dense_accepts_partition/` and `bt_mP*`: isolated `APA_P1D_SRC` mutant copies of `tensor_cuda/tensor_cuda/*.py` and their pytest `--basetemp` directories.

---

## Prior art

- This review is read-only and introduces no new product algorithm, selection rule, data structure, proof technique, or optimization ("no prior art known to me" for new product techniques).
- Verification techniques applied in this review: mutation testing (`Hints on Test Data Selection: Help for the Practicing Programmer`, IEEE Computer, 1978; unverified — lead to check, search terms `"mutation testing 1978 Hints on Test Data Selection"`) and recording test doubles (`xUnit Test Patterns`, 2007; unverified — lead to check, search terms `"xUnit Test Patterns recording test double 2007"`).
- Code-site prior-art annotations verified present in the diff under review: BLASST (`arXiv:2512.12087`, 2025) running-maximum threshold, Flash-Decoding (2023) split-K partitioning, TurboQuant (`arXiv:2504.19874`, 2025) rotated 4-bit codes, and Thinking Machines Lab (2025) batch-invariant kernels (`packed_prefill.cuh:85-86`, `apa_packed.py:508`, `carry_i1_reference.py:2-3`, `test_carry_prom_default.py:2-4`).
