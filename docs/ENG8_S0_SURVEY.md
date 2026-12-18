# ENG8 S0 survey: the seven open engine defects at production main 6b5c257a5, with witness and fix designs and a draft of the next rounds

Order: `orders/ENG8_S0_BACKLOG_SURVEY.md` (0f9cf0390, branch `s0-1214`). Seat: Claude Opus 5.5. Date: 2026-12-14.

**Verdict.** All seven items are still live at 6b5c257a5. None is fixed. Two have changed since they were recorded.
- Item 1's count is re-taken at **125** public compute entries (ENG5: 132; ENG3: 172). 123 of them were measured reaching a launch or cuBLAS call with every operand on the host. The other 2 reach one only on a GPU.
- Item 2 and item 3 are each shown live by a CPU probe under a host-memory stand-in for the CUDA runtime.
- Item 4's named consumer (GRM's sliding band) masks with -1e4, not -inf, so the proposed -inf rule alone would not fix it.

**Evidence base.**
- Every `file:line` below is at 6b5c257a5. The worktree HEAD f37f9ca21 differs from it only in three `orders/` files (`artifacts/eng8_s0/preflight_L01.txt`).
- Consumer roots were read at these commits: Voice `engine/` at 1847f6b, GRAPA at f22ad802, GRM at 1dea9f5.
- The order names the GRM root as `/mnt/ForgeRealm/GraftRepositoryMemory`. That path does not exist, so `/mnt/ForgeRealm/GraftRepository` was grepped instead (Deviation 1).
- **Build:** one CPU build of this base, out of tree: `tensor_cuda/build-eng8s0/B`, module sha256 `5803ab44…a70c7`, source map `1dc5b2f5…a22c` (`artifacts/eng8_s0/build/BUILD_B.json`).
- **Probes:** every probe ran with `CUDA_VISIBLE_DEVICES=99`.

## Summary

| # | Item | At 6b5c257a5 | Producing path | Witness | Ruling needed |
|---|---|---|---|---|---|
| 1 | HOST-COMPUTE-HMM | **live**; 125 compute entries (123 measured) | In-repo product: none found. Consumers: not found. Tests: 6 BWD/ENG4 CPU-lane files use host launches as passing controls | CPU (GPU hidden, counter) for all-host rows; CPU under the runtime stand-in for mixed rows; GPU only on the fixed build | R-H1..R-H8 (placement rule, empty operands, test rebase) |
| 2 | PACKED-CURRENT-DEVICE | **live** (measured under the stand-in); the same pattern also holds for `packed_rotate` | In-repo: `ApaSpq1Workspace` (`__init__.py:1745,1748`), `_C.apa_spq1_rotate` alias (`:1834`), eb2b/spq6 internal rotate. Consumers: none use the compact entries, and no multi-device code found. Needs 2 GPUs or a device switch by another library | CPU under the stand-in | R-A1 (switch and restore, or refuse) |
| 3 | ENG-STALE-LAST-ERROR | **live** (measured under the stand-in): a refused allocation made the next `tc.tensor` raise `CUDA error at from_host: out of memory` | GRM `scripts/grm_r1_replay.py:1240-1255` catches engine OOM and continues, so its next cell would be misclassified NON_FIT (source reading) | CPU under the stand-in, plus one GPU line (real OOM) | R-A2 (consume after report, or document), R-A3 |
| 4 | ENG7REV-F04 | **live** (`functional.py:213-214,229`) | In-repo: `nn.MultiheadAttention` (`nn.py:336`), TransformerEncoderLayer. Consumer: GRM `gemma4_tc.py:752-755`, whose band is **-1e4**, so the -inf rule misses it | GPU | R-A4 (-inf only, plus GRM notice) |
| 5 | ENG7REV-F05 | **live**: no `causal_pv` binding (`bindings.cpp:2102-2104` binds only the scan; C++ `causal_pv` at `matmul.cu:355`) | GRM `gpt_oss20b_tc.py:492-495` and `gemma4_tc.py:739-743`; GRAPA `grapa/attention.py:82-115` (composed path) | GPU (numerics); CPU for argument refusals | R-A5 (Python with autograd, or native inference-only) |
| 6 | ENG6-TEST-FIXED-TMP | **live**: `scripts/eng6_probe.py:19,34-38` build into `/tmp/eng6_shim`; `:93` defaults TMPDIR to `/tmp/eng6_tmp` | `tests/test_eng6_operand_contracts.py:51-63`; harness `eng6_f1a1.py:178`, `eng6_mutants.py:110` | CPU (strace write audit, L46) | none (one fix) |
| 7 | ENG7REV2-ITEMS F01-F06 | **live**, all six | None (text and hardening). F02 decides sparse or dense routing | CPU (text and compile), one GPU witness line (F05) | R-A6 (F02 text only; F03 deferred) |

---

## Item 1: HOST-COMPUTE-HMM

### 1.1 Still live? Yes. The count is re-taken.

**Method.** ENG5's census scripts were copied byte for byte into `artifacts/eng8_s0/` (L08 table in `artifacts/eng8_s0/COPIED_SCRIPTS.json`).
- The catalogue gained the 14 callables bound since 54efb92ce, in `scripts/eng8s0_catalogue.py`. It imports ENG5's `eng5_catalogue.py` unchanged.
- That file also carries ENG5-F1's `intn_linear(_fused)` call fix. It moves 13 entries to `refuses_host_already`: `write_rows`, the six row-pair/RoPE-export entries, and the six new packed and session entries. Each move cites a source line and is confirmed by the probe.
- Every catalogued call ran with every tensor operand on the host, the GPU hidden, and ENG3's and ENG5's call counters preloaded (`probe/BASE_host_probe.json`, 194 rows).
- `scripts/eng8s0_census.py` joins the rows into `CENSUS_ITEM1.json`.

| Class (static, source) | ENG5 at 54efb92ce | 6b5c257a5 |
|---|---|---|
| compute | 132 | **125** |
| refuses_host_already | 46 | 59 |
| host_path | 11 | 12 |
| no_device_work_on_host_storage | 58 | 65 |
| total | 247 | 261 (257 bound names, plus 2 class objects and 2 implicit constructors) |

**Measured on this base (all-host rows, GPU hidden).**
- **123 of the 125** reach `cudaLaunchKernel` (121 entries) or `cublasCreate_v2` plus `cublasSgemmStridedBatched` (`C.matmul`, `T.__matmul__`) with host pointers.
  - 48 `_C` entries and 75 Tensor methods. The list is in `CENSUS_ITEM1.json` → `compute_reaching_cuda_with_host_operand`.
- **The other two are static-only:**
  - `_apa_int4_profile_stages` stops at `cudaEventCreate` with no device (`kernels.cu:6650-6652`); on a GPU its launches follow.
  - `apa_selective_attention_int4_workspace` needs a CUDA workspace, which cannot exist without a GPU.
- **Changes since ENG5's Build B host rows** (CENSUS_ITEM1 → `changed_since_eng5_build_B`):
  - `write_rows` now refuses host operands with 0 CUDA calls: "write_rows: CUDA tensors required".
  - `intn_linear(_fused)` now reach the launch. This comes from the call fix; Build B also refused ENG5's packed width.
  - The row-pair family refuses because of BWD hardening. The RoPE table device test is at `kernels.cu:9111-9112`, through `export_rope_rows_check` `:9179-9205` and `rope_apply_check` `:9123-9130`.

**L55 instance.**
- Entry: `T.relu` (`bindings.cpp:1986`), operand `a` on the host.
- `ew_unary` (`kernels.cu:1380-1390`) allocates the output on `a.device` (the host) and launches `unary_kernel` with `a.data_ptr()` at `:1385-1386`.
- The host row shows `cudaLaunchKernel ×1`, then "CUDA error at ew_unary: no CUDA-capable device is detected".
- On a GPU with HMM, the kernel reads and writes pageable host memory.
- Production evidence: ENG5-F2's `f1g2_B` abort. Build B launched `adagrad_step` (`kernels.cu:2101`) on a host operand, the buffer was freed before the asynchronous launch finished, and glibc aborted with "malloc(): unaligned tcache chunk detected" (exit -6).
  - Source records: ENG5 `f2/REPORT_F2.md` "The two abort causes". The call and the exit text were recorded. Shapes and dtypes come from the catalogue row `(2,3) float32`. No values were recorded. Device: host operands on a real GPU.

**Mixed operands.** Most compute primitives have no device check between operands. For example, `ew_binary` (`kernels.cu:1347-1367`) allocates `out` on `a.device` and launches with `b.data_ptr()` whatever `b.device` is. So a CUDA tensor mixed with a host tensor also reaches a launch on host storage. This is static reading; mixed rows need CUDA-labelled tensors, which the stand-in provides (§1.3).

### 1.2 Producing path

Roles and counts (L90) are in `CENSUS_ITEM1.json` → `role_counts`.
- **Product, package Python:** 119 call lines into `_C`/`_spo2`.
  - One host-device site: `apa_decode_session.py:28` uploads CPU float32 tables through `_session_upload_table`, which is host by contract (`bindings.cpp:3147-3151`). It is not a compute entry.
  - No product wrapper builds a host tensor and passes it into compute. Same verdict as ENG5.
- **Product, tc_signal:** 18 `tc.*` call lines. They pass their inputs' devices through (ENG5's reading, unchanged).
- **Consumers.** Python files importing tensor_cuda: Voice 10, GRAPA 565, GRM 145.
  - `device="cpu"` sites in those files: 0, 0 and 6. All 6 are `safetensors.safe_open(..., framework="pt", device="cpu")` torch loads (`GraftRepository/core/qwen38_tc.py:799,1203,1405`, `gpt_oss20b_tc.py:510,522,550`).
  - A consumer site passing a host engine tensor into compute: **not found**.
  - Note: ENG5 grepped every Python file of Voice and GRAPA (1 and 38 sites), not only tensor_cuda importers. The two numbers are not comparable.
- **Tests:** 20 test files carry `'cpu'` literals. The ones whose expectations depend on host operands reaching a launch are listed in §1.4 (R-H6).
- **Harness:** the 8 scripts in `artifacts/eng8_s0/scripts/`.

### 1.3 Witness design

- **All-host rows (CPU, GPU hidden, counters).** This is ENG5's G1 on the copied catalogue. For each of the 125 compute entries, Build E must raise the guard refusal with 0 launch, copy, fill or cuBLAS calls. The 123 measured Build B rows fail that assertion (`BASE_host_probe.json`).
  - No kernel runs with the GPU hidden. The launch itself fails, so no host memory is written and ENG5-F2's heap corruption cannot occur.
- **Mixed rows (CPU, under the stand-in `support/eng8s0_fakert.c`).** CUDA-labelled tensors are host memory and launches are recorded, not executed.
  - So Build B, and a mutant that drops a guard, can be driven on the CPU through every mixed row without touching freed memory.
  - This replaces ENG5's G2 GPU lines `f1g2_B`/`m02`, which corrupted the heap.
- **GPU confirmation:** Build E only. Its guard refuses before the launch. Never Build B or a guard-dropping mutant with host operands on a GPU.
  - If the lead wants Build B's GPU behaviour recorded anyway, use ENG5-F2's rule: one child per row, operands kept alive, and `cudaDeviceSynchronize` before release.
- **Launch expansion receipt (`probe/LAUNCH_EXPANSION.txt`).** nvcc 12.6 expands `k<<<g,b>>>(arg(p))` to `(__cudaPushCallConfiguration(g,b)) ? (void)0 : k(arg(p))`. Kernel arguments are therefore evaluated after the configuration push. A guard that throws inside a launch's argument list would leave the configuration stack unbalanced. Guards must be statements before the launch (mutant mH6).

### 1.4 Fix design and the ruling it needs

**What a new design must avoid.** These are ENG5's BLOCKER classes, from REV1 `51182b7f7`, REV2 `fb10c24b4` and REV3 `0764373c9`, read through `git show`.

| Class | Findings | Cause |
|---|---|---|
| B1 over-refusal: (a) emptiness predicted apart from the code that decides it | REV1 F01, F03; REV3 F03 | predicates mirrored Build B's zero-work branches wrongly |
| B1 (b) operands checked that the path never dereferences | REV1 F02 (empty zeros sentinel), F04 (unused tables, uncopied `cat` members); REV2 F03 (metadata-only K/V), F04 (unused rank); REV3 F02 (zero-trip rank) | entry-level operand lists |
| B1 (c) new validation stricter than Build B | REV2 F01 (INT4 trailing extent, nondivisor group), F02 (permute duplicate axes) | shape rules added with the guard |
| B2 under-refusal: guard skipped while a launch reads storage | REV1 F05, F06, F14; REV3 F01 (empty `lse`/`thr`/`kq` read by the kernel) | emptiness predicates |
| B3 the guard's own preflight is unsafe | REV2 F05 (`sn.shape[1]` out of bounds) | new indexing before validation |
| MAJOR, recurring | guard after CUDA work (REV1 F07-F09, REV2 F06/F08, REV3 F04); overflow in predicates (REV1 F13, REV2 F07, REV3 F05); verdicts admitting false kills (REV1 F12, REV2 F10, REV3 F06) | |

**Proposed guard rule G** (for ruling R-H1).
- An inserted statement, directly before each CUDA call that passes tensor storage (kernel launch, cuBLAS call, `cudaMemcpy`/`cudaMemset` on tensor pointers), refuses. Its message names the primitive and the operand.
- It refuses if **any tensor whose storage pointer that call receives** has `numel() > 0` and `!device.is_cuda()`.
- Nothing else changes: no new shape rule, no arithmetic other than `numel()` (`numel_of`, `kernels.cu:81`, zero-first), and no indexing.

What G gives:
- **It never refuses a call Build B serves with no CUDA call.** G sits on a CUDA call, and nothing before it changes, so an input on which Build B reaches no CUDA call never reaches a guard. This is checkable by form (gate GH0's diff lint).
- **It never checks an operand the call does not receive.** That removes B1(b) by construction. It adds no validation, so B1(c) cannot occur.
- **B1(a) and B2 by placement.** The guard runs exactly when Build B's own control flow reaches the call.
  - Empty operands are not checked (R-H2). A kernel that reads an empty operand (REV3 F01) is a shape defect, filed as a successor. It is not an HMM dereference.
- **Placement differs from ENG5.** "Before any CUDA call" becomes "before dereferencing host storage and before any caller-visible effect" (R-H1).
  - A timer, a fresh output allocation or a `cudaGetDevice` before the refusal is allowed. RAII frees the fresh allocations.
  - Writes to caller-owned storage, revision bumps and workspace counters before a later refused launch are not allowed. Multi-launch in-place entries hoist the union of their launches' operands to the first launch (R-H5, census gate).

**Size** (`LAUNCH_CENSUS.json`):
- 201 launch statements in 20 files (102 of them in `kernels.cu`, many inside `DISPATCH_FLOAT` expansions).
- 27 statements pass only pointers computed earlier, so their operand mapping is manual.
- cuBLAS sites are in `matmul.cu`, `ops.cpp` (BackwardGemm) and `gemm_apa.cu`.
- `.cuh` packed entries, paint, terrain and dda already refuse host operands, so none of them needs a guard.

**L89 answer.**
- Placement below the bindings covers every alias, Tensor method or property, and second-module route by construction.
- Completeness is checked over launch statements (GH0), not over bindings.
- Properties (`T.grad`, `T.shape`, ...) are class NO.
- `_spo2` entries are all `refuses_host_already` at this base.

**Rulings for the lead.**
- **R-H1:** adopt G's placement.
- **R-H2:** empty operands are not checked; an empty-operand read is a successor.
- **R-H3:** cross-CUDA-device checks are out of scope (item 2 and a successor).
- **R-H4:** the message names the primitive and the operand (simpler), or the public entry through a thread-local name (ENG5's way).
- **R-H5:** multi-launch in-place entries hoist their checks.
- **R-H6:** CPU-lane tests whose passing controls expect `CUDA error at <op>` from a host launch are rebased to accept G's refusal at the same device step, with intended changes registered first:
  - `test_bwdf1_copy_ops.py:239-252` (2 R1 rows);
  - `test_bwdf2_fixes.py` (9 rows with `["CUDA error at`);
  - `test_bwdf3_fixes.py` (6);
  - `test_bwdf4_hardening.py` (6);
  - `test_bwdf1_zero_extent.py:410`;
  - `test_eng4_matmul.py:170` (its 6 IDs).
  - Counts are by `rg -c '\["CUDA error at'`; the implementing round re-takes them by collection.
- **R-H7:** cuBLAS and copy sites are included.
- **R-H8:** the stand-in runtime is the CPU instrument for mixed rows.

### 1.5 Risk to consumers

- No consumer or product site passes host operands (§1.2), so no consumer result changes.
- New refusals reach only callers that pass host engine tensors into compute: today, the tests in R-H6.
- The guard costs a few integer compares per launch. Report it on one decode cell; no bar is proposed (R-H9 in the draft).

### 1.6 Prior art

- PyTorch ATen device checks (TensorIterator / `check_same_device`, 2017 on). Taken: refuse before the device step and name the operand. Unverified; lead to check "ATen TensorIterator check_same_device".
- NVIDIA HMM documentation: the behaviour relied on.
- LD_PRELOAD interposition (ENG3/ENG5 counters, this repo).
- The runtime stand-in: library interposition fault injection such as LFI (Marinescu and Candea, 2009). Unverified; lead to check "CUDA runtime mock LD_PRELOAD fake device".
- nvcc's launch lowering is a toolchain fact, measured here.
- No prior art known to me for placing the guard at the dereferencing call to make "never refuses a no-CUDA call" hold by construction.

---

## Item 2: PACKED-CURRENT-DEVICE

### 2.1 Still live? Yes, and it also covers `packed_rotate`.

- `apa_spq1_rotate`: `packed_launcher.cuh:149-162`, allocation `:159`, launch `:160`.
- `apa_spq1_prepare`: `:165-185`, allocations `:182`, launch `:183`.
- `apa_spq1_pack`: `:222-252`, launches `:245`/`:249`.
- None of the three switches device. The pitched pair does: `CheckedDeviceGuard` at `:203` and `:311` (class at `kernels.cu:421-461`). EB3 and EB4 switch too (`eb3.cuh:992`, `eb4.cuh:747`).

Measured under the stand-in (`probe/FAKERT_PROBES.json`). Tensors are labelled cuda:0 and device 1 is current:

| Call | Allocations on dev0 / dev1 | Launches on dev0 / dev1 | cudaSetDevice calls | Current device after |
|---|---|---|---|---|
| packed_rotate | 0 / 1 | 0 / 1 | 0 | 1 |
| packed_prepare | 0 / 2 | 0 / 1 | 0 | 1 |
| packed_append | 0 / 0 | 0 / 1 | 0 | 1 |
| packed_prepare_pitched (control) | 2 / 0 | 1 / 0 | 2 | 1 |

L55 instance: `packed_prepare(k: cuda:0)` with device 1 current allocates `rot`/`norm` at `:182` on device 1, labelled cuda:0, and launches at `:183` on device 1.

The same pattern holds outside the recorded item. Only `fill_` (`kernels.cu:962`), EB3, EB4, the pitched pair and the session switch device. `launcher.cuh`, `spq4.cuh`, `spq6.cuh`, `eb2b.cuh`, `packed_prefill.cuh`, `gemm_apa.cu` and most of `kernels.cu` launch on the current device. The engine is single-device by policy:
- `Device::from_string` labels every CUDA string as index 0 (`kernels.cu:64-69`);
- `tc.empty` refuses an index other than the current device (`bindings.cpp:1337-1339`);
- `from_dlpack` refuses `device_id != current` (`bindings.cpp:1214-1218`).

### 2.2 Producing path

- A mismatch needs a tensor created or imported while one device was current and used after another device became current. That requires 2+ GPUs and a device switch by the caller or another library in the same thread.
- MF has one GPU (ENG5 Deviation 9), so the path is unreachable here.
- **In-repo callers:**
  - `ApaSpq1Workspace.append` (`__init__.py:1745,1748`);
  - the `_C.apa_spq1_rotate` alias (`:1834`);
  - internal rotate calls in `spq6.cuh:241,243` and `eb2b.cuh:189`.
- **Consumers:** no use of the compact packed entries, and no multi-device code (`cuda:[1-9]`, `set_device`, `cudaSetDevice`) in Voice, GRAPA or GRM. GRAPA's `reset_device` hits are a test stand-in. Verdict: not found.

### 2.3 Witness

- CPU under the stand-in, as measured above. The row set is these three calls and the pitched control.
- Assert: every allocation and launch inside the call happens on `k.device.index` (dev1 counts = 0), and the current device after the call equals the caller's (1).
- Build B fails the first assertion on all three calls; the control passes on B.
- Add a refusal row: CheckedDeviceGuard on an unusable index raises, with the slot consumed (`kernels.cu:425-431`).
- No GPU line is possible on MF.

### 2.4 Fix design and ruling R-A1

- **(a) Recommended:** `CheckedDeviceGuard(q|k.device.index, "<entry>")` with `restore()` in the three compact entries, as the pitched pair does. Same behaviour on one GPU, with one extra `cudaGetDevice` per call.
- **(b)** Refuse when the label differs from the current device (`apa_session_require_device` style, `packed_launcher.cuh:61-65`).
- **(c)** An engine-wide current-device rule. This is scope growth; file it as successor ENG-CURRENT-DEVICE.

### 2.5 Risk to consumers

None found. On one GPU the guard is a no-op switch.

### 2.6 Prior art

PyTorch `c10::cuda::CUDAGuard` and CuPy `Device` context manager, as already cited at `kernels.cu:415-420`. Taken: switch and restore. Nothing new.

---

## Item 3: ENG-STALE-LAST-ERROR

### 3.1 Still live? Yes.

- `check_cuda_status` (`kernels.cu:161-170`, declared `core.h:722-725`) raises without consuming the thread's slot, by ENG4-F3's comment (`kernels.cu:164`).
- `cuda_check_last` (`kernels.cu:153-159`) reads and clears the slot after launches and after copies (`from_host` `:999`, `to_host` `:1013`).

Census `SLOT_CENSUS.json` (`scripts/eng8s0_slot_census.py`, a text rule over each call and the three lines after it):

| Class | Sites | What happens to the slot when the call fails |
|---|---|---|
| raises_slot_kept | 85 | the failure is left in the slot |
| ignored | 12 | the failure is left in the slot |
| assigned | 21 | listed for reading |
| raises_consumes | 9 | the slot is consumed |
| consumes_no_raise | 9 | the slot is consumed |

- The 85 raises_slot_kept sites include:
  - `check_cuda_status` sites (`kernels.cu:174,254,878,998,1012,1025,1037,5864-5898,6007`; `packed_launcher.cuh:63,105,109,122,317`; `packed_prefill.cuh:246`);
  - the Storage constructor's raise (`kernels.cu:258-263`);
  - `check_cuda` (`gemm_apa.cu:48-52`), `pv_check` (`matmul.cu:279-281`), `zeros_checked` (`matmul.cu:79-82`) and `check_backward_cuda` (`ops.cpp:665-669`);
  - `validate_cuda_memset` (`paint_raster.cu:51-57`);
  - the event lambdas (`kernels.cu:4112,4332`), APAMQ timers (`:6650-6662`) and `apa_refine_stats` (`:8393-8397`);
  - the eb3/eb4 inline throws.
- The 12 ignored sites include `init_default_pool` and `empty_cache` (`kernels.cu:202-217`) and `cudaFuncSetAttribute` (`:4893,5340,5591`).
- The P1-T paths already consume after reporting: `throw_after_consuming` (`kernels.cu:405-412`), `fill_`'s pending check (`:963-968`), and `tc.empty`'s catch (`bindings.cpp:1345-1349`, "the engine's Storage constructor raises without consuming").

**Measured under the stand-in** (`probe/FAKERT_PROBES.json`, case `item3_after_storage_oom`):
1. `a.expand([2**38])` raised "cudaMalloc failed: out of memory" (`kernels.cu:261`) and left the slot at 2.
2. The next, unrelated `tc._C.tensor(np, "cuda")` raised **"CUDA error at from_host: out of memory"** at `kernels.cu:999`.

Controls:
- the same op with nothing before it passes;
- `tc._C.empty([2**38], "cuda")`, which consumes the slot, then the op passes;
- a harness `cudaGetLastError` after the refusal, then the op passes.

GPU source record, DS1 port r7: `recovery-r7/recovery.json` measured `slot_after_refusal = 906` right after `apa_spq1_pack_pitched`'s refused `cudaMemcpy2DAsync` (`packed_launcher.cuh:317`). That receipt records the slot value and the message. Shapes and dtypes come from `recovery.py:30-35` (k, v `(1,2,70,128)` bf16 cuda), not from the receipt. No values were recorded.

### 3.2 Producing path

- Any caller that catches an engine exception and continues on the same thread.
- **GRM** `scripts/grm_r1_replay.py:1240-1255`: an OOM (`is_oom`, `:691-700`: 'out of memory' / 'cudamalloc failed') records NON_FIT, releases the arm and reloads.
  - By the stand-in result, the reload's first upload would raise `CUDA error at from_host: out of memory`.
  - `is_oom` then classifies that as OOM, so the next cell is recorded NON_FIT wrongly. This is source reading plus the stand-in; not run on GPU.
- `grm_xm1_parity.py:541-544` classifies the same way.
- In-repo: `tc.synchronize()` → `cuda_sync` (`kernels.cu:171-176`) reports a stale error as "CUDA error at sync".
- Voice and GRAPA: no catch-and-continue on engine OOM found.

### 3.3 Witness

**CPU, under the stand-in, extended with slot-setting failure injection.** ENG5's injector deliberately does not set the slot (`eng5_cuda_shim.c` header), so it cannot witness this.
- One row per raise class: `check_cuda_status`, Storage constructor, `check_cuda`, `pv_check`, `check_backward_cuda`, `validate_cuda_memset`, the event lambdas, the eb3/eb4/APAMQ inline throws.
- Each row: refused call, caught; assert `cudaPeekAtLastError() == 0`; then an unrelated `tc.tensor` upload plus `a + a` succeeds.
- Build B fails the Storage row (measured).
- The ignored-site rows inject at `cudaFuncSetAttribute` and at `cudaMemPoolSetAttribute` in `init_default_pool`.

**GPU line (one line per build, under 2 min).**
1. Real OOM: `x.expand([2**38])` on a CUDA `[1]` float32, 1 TiB. Caught.
2. `tc.tensor(np.ones(4,'f4'),'cuda')` then `y+y`.
- Build B: step 2 raises the stale OOM, as predicted from the stand-in. Build E: step 2 passes.
- The GPU line is safe: no host memory is touched.

### 3.4 Fix design and ruling R-A2

- **Option A (recommended): consume after report.** Every raises_slot_kept site builds its exception, then calls `cudaGetLastError()`, then throws. This is P1T-FIX8's order (`kernels.cu:405-408`).
  - The report still uses the call's returned status, so ENG4-F3's attribution rule (never report a slot value under this call's name) is unchanged.
  - Messages are unchanged.
  - A sticky error still persists in the context, so later calls still fail on their own.
  - For callers: after a caught engine exception, the next op no longer raises a stale error. The GRM flow above stops misclassifying.
- **Option B: keep ENG4-F3 and document.** Callers must clear the slot themselves (`tc.synchronize()` raises it once as "CUDA error at sync"). Callers see no change. GRM's misclassification stays.
- **R-A3 (the 12 ignored sites):** consume only for cleanup sites (event destroys, the `cudaFree` on an error path). Check and raise, with consume, for `cudaFuncSetAttribute` (today its failure surfaces as the GEMV launch's error) and for `init_default_pool`/`empty_cache`.

### 3.5 Risk to consumers

Under A:
- No new exceptions and no message changes.
- Only calls that today fail with a stale error now succeed.
- A caller relying on seeing an earlier failure at a later op: none found.

### 3.6 Prior art

- CUDA Runtime API error model ("returns the last error … and resets it"; sticky errors).
- PyTorch `C10_CUDA_CHECK_WARN` (consume, never throw in destructors).
- P1T-FIX4/FIX8 in this repo. Taken: report from the returned status, then consume.
- Nothing new.

---

## Item 4: ENG7REV-F04

### 4.1 Still live? Yes.

In `functional.py:179-229`:
- with `attn_mask` and `is_causal=False`, scores get `+ attn_mask` (`:213-214`) and the result is `tc.matmul(weights, value)` (`:229`);
- masked weights are exactly 0, so a non-finite `V[j]` at a masked key gives `0·inf = NaN` in rows that never see `j`;
- with `is_causal=True` plus `attn_mask`, `_causal_pv` (`:151-176`) excludes only causally masked keys. It uses `_masked_nonfinite_keys` (`matmul.cu:344-353`, keys at or after `k-m+1`), so a mask `-inf` inside the causal window still leaks.

### 4.2 Producing path

- **In-repo:** `nn.MultiheadAttention.forward` (`nn.py:328-338`), and TransformerEncoderLayer through it (`nn.py:356-358`).
- **Consumers:**
  - GRM `core/gemma4_tc.py:752-755` (sliding layers, `S_all > W`) passes `_band_mask` (`gemma4_tc.py:412-427`), which builds masked entries as **-1e4**, not -inf (`:422`);
  - GRM `scripts/trinity_nope_graft_width_sweep.py:331`;
  - Voice and GRAPA: no `attn_mask` SDPA call found.

### 4.3 Witness (GPU)

- q, k, v CUDA float32 and bf16 `[1,1,4,8]`; a band mask with -inf above the diagonal; `V[3]` = +inf; `is_causal=False`.
- Assert rows 0-2 finite and bitwise equal to the same call with `V[3]` set to 0. Row 3 stays non-finite.
- A finite-V call is bitwise equal to Build B.
- Repeat with `is_causal=True` plus an `attn_mask` with -inf inside the causal window.
- Build B gives NaN in rows 0-2. This is predicted from source; the engine has no CPU matmul, so no CPU witness.

### 4.4 Fix design and ruling R-A4

**Rule.** Row i excludes a non-finite `V[j]` iff `attn_mask`, broadcast to the scores' shape, is `-inf` at `(i, j)`, or `j` is causally masked when `is_causal`.

**Implementation.**
- A general non-finite key scan (a native helper like `nonfinite_keys`, `matmul.cu:284-298`, with `first_key = 0`).
- If no key is non-finite: `tc.matmul`, unchanged and bitwise.
- Otherwise: read the mask at the exceptional columns, group rows by their visible exceptional set, and zero invisible exceptional V per group, as `causal_pv_typed` does (`matmul.cu:300-341`).
- Cost: one scan and one host sync per masked call. ENG7-A2 measured +9.7 to 15.9% for the causal scan (CHANGELOG ENG7-PX A2; source records: CHANGELOG text only, timing receipt not opened here).

**Ruling R-A4:**
- the -inf rule only (PyTorch's additive float-mask semantics; a finite "very negative" threshold would be an unprincipled knob under the tunable law);
- mail GRM that `_band_mask`'s -1e4 keeps both the NaN exposure and the APA-MF2 weight leak (`functional.py:53-56`), and recommend -inf.

### 4.5 Risk to consumers

- Rows that were NaN become finite.
- Finite-V calls are bitwise unchanged, plus the scan's cost on every masked call (GRM gemma4 sliding layers).
- GRM's band is not covered until GRM moves to -inf.

### 4.6 Prior art

- FlashAttention-2 (Dao, 2023), predicate masking.
- PyTorch SDPA float-mask semantics.
- ENG7 SB2/A2 grouping (this repo).
- No prior art known to me for grouping rows by the visible exceptional set under a general mask.

---

## Item 5: ENG7REV-F05

### 5.1 Still live? Yes.

- C++ `causal_pv(weights, value, chunk_rows, first_query, window)` exists (`matmul.cu:355-365`, `core.h:237`) and is used by `gemm_apa.cu:732`.
- No binding: `bindings.cpp:2102-2104` binds only `_masked_nonfinite_keys`.
- Python `F._causal_pv` (`functional.py:151-176`) is private, bottom-right causal only, with no window.

### 5.2 Producing path (consumers)

- GRM `core/gpt_oss20b_tc.py:484-495` (blend kernel with `L if causal`, `row0`, `window`, then `tc.matmul`);
- GRM `core/gemma4_tc.py:731-743` (global layers: `tc.causal_softmax`, or the causal mask plus softmax, then `tc.matmul`);
- GRAPA `grapa/attention.py:79-115` (composed selective path: `+ cm`, then softmax, then `tc.matmul`). Reached when the fused kernels at `:69-78` are not taken: refine ≥ 1.0 with `force_selective`, or `kq` None.
- Voice: none found.

### 5.3 Witness

- **GPU:** weights from `apa_blend_softmax_sink(bulk, rank, sinks, zthr, Lq, row0, window)`, V with Inf at a key later than every row of the chunk.
  - `tc.causal_pv` gives earlier rows finite and equal to the reference with that key zeroed.
  - Finite V is bitwise equal to `tc.matmul`.
  - Repeat with `window > 0`.
- **CPU:** the binding exists, and argument refusals (`chunk_rows` not dividing m, `causal PV row geometry`, `matmul.cu:360`) happen with 0 CUDA calls.
- Build B fails with AttributeError.

### 5.4 Fix design and ruling R-A5

- Bind `tc.causal_pv(weights, value, *, chunk_rows, first_query, window=0)`. The blend mapping is `first_query = S - Lq + row0`, as `gemm_apa.cu:732` does.
- Ruling R-A5, on the form:
  - (a) the native binding, inference-only, refused under grad mode;
  - (b) a Python generalization of `F._causal_pv` with `first_query`/`window` that keeps autograd (GRAPA's composed path runs under grad).
- Recommended: (b). Consumers then migrate their own call sites, which is their action.

### 5.5 Risk to consumers

None until adoption. After adoption: NaN rows become finite, finite V is bitwise equal, and each call pays one scan.

### 5.6 Prior art

As item 4. Taken: the ENG7 grouping. Nothing new beyond the window mapping.

---

## Item 6: ENG6-TEST-FIXED-TMP

### 6.1 Still live? Yes.

- `scripts/eng6_probe.py:19` sets `SHIM_DIR = "/tmp/eng6_shim"`.
- `:34-38` compiles `cudart_count.so` into it with `gcc -o`, which is not atomic.
- `:93` defaults TMPDIR to `/tmp/eng6_tmp`.
- `tests/test_eng6_operand_contracts.py:51-63` runs the probe with no directory argument.

### 6.2 Producing path

- The test itself (CPU lane).
- Harness: `scripts/eng6_f1a1.py:178`, `scripts/eng6_mutants.py:110`.
- Two concurrent runs rebuild the same `.so`, and a child can preload a half-written file.
- Same class, out of scope: `test_apa_p1f2_cpu.py:37` defaults `/tmp/apap1f2_treeF0`.

### 6.3 Witness (CPU)

- Run the test file under `strace -f -e trace=openat,creat,mkdir,rename,renameat2` with `--basetemp` and TMPDIR under `/tmp/eng8a_*`.
- Pass iff no write-mode open, mkdir or rename lands outside those two roots.
- Build B lists `/tmp/eng6_shim/cudart_count.so`.

### 6.4 Fix

- `eng6_probe.py` takes `--shim-dir`, defaulting to `tempfile.mkdtemp()` under TMPDIR, and builds to a temporary name plus `os.replace`.
- The test passes `tmp_path_factory.mktemp("eng6_shim")`.
- **L46 answer:** the strace audit above is the confinement gate. The control is Build B's listing.

### 6.5 Risk

None. Test and harness only.

### 6.6 Prior art

pytest `tmp_path_factory`; POSIX `rename` atomicity. Nothing new.

---

## Item 7: ENG7REV2-ITEMS

All six are live. ENG7-PX-REV2 receipts: `d35188f8a:artifacts/eng7rev2/REPORT.md:65-70`.

| Item | Location at 6b5c257a5 | State |
|---|---|---|
| F01 | `include/tc/core.h:574-581` | still says pairs are "gathered into bounded BF16 workspaces and refined by skinny BF16 GEMM batches" |
| F02 | `gemm_apa.cu:35` (`kSparseGatherBudget`), `:674-676` | prices `capacity·(2·D·bf16 + float)` for a gather buffer the sparse path no longer allocates (it allocates `ends` and the scan scratch, `:679-685`); the price decides sparse or dense routing |
| F03 | `gemm_apa.cu:688` `compact_row_keys<<<cs.rows, kThreads>>>`; `gemm_apa_refine.cuh:21-22` | one block per row (cost only) |
| F04 | `gemm_apa_refine.cuh:16,21-22,29` | `threadIdx.x % 32`, `blockDim.x / 32` and a full-mask shuffle assume `blockDim % 32 == 0`; the only launch uses `kThreads = 256` (`gemm_apa.cu:30`) |
| F05 | `artifacts/eng7/r4/a4/refine_probe.cu:10,16`, `witnesses.py:191-192` (`ends = arange(1, N+1)`) | one pair per block |
| F06 | `gemm_apa_refine.cuh:10-11` | cites He / Thinking Machines (2025) only |

**Fixes.**
- **F01:** correct the text.
- **F02 (R-A6):** rename and re-comment the threshold as the dense-branch routing budget. No routing change. Re-pricing changes which branch runs, so it goes with F03 to a measured round.
- **F03:** deferred (cost, measure first).
- **F04:** `static_assert(kThreads % 32 == 0)` next to `kThreads`. Witness: a compile-fail row with `kThreads = 250`.
- **F05:** a new multi-pair W1b witness, GPU: rows with ≥ 9 pairs, so a second warp and in-row slots above 0 are used. It is a new file; ENG7's receipts are not edited.
- **F06:** add Harris (2007) and Luitjens (2014) at the site.
- **Risk:** none (F02 routing unchanged).
- **Prior art:** as cited by REV2 (Harris 2007; Luitjens 2014; Merrill and Garland 2016 for F03's later split). Nothing new.

---

## Draft order ENG8-A: items 2, 3, 4, 5, 6 and 7 (the lead finishes registration)

The lead may split it into A1 (2, 3, 6, 7: C++ and harness, CPU-heavy) and A2 (4, 5: attention numerics, GPU) at no cost.

### Mechanism & scope

- **Measures:** (i) the device each compact packed entry allocates and launches on; (ii) the thread's last-error slot after every engine raise; (iii) masked non-finite V exclusion in composed SDPA and the new `tc.causal_pv`; (iv) test write confinement; (v) gemm_apa text and compile-time pins.
- **Mechanism doc:** `docs/ENG8_S0_SURVEY.md` and `tensor_cuda/CHANGELOG.md` at the base.
- **Exercises:** Build E against Build B, both built from git archives. The stand-in runtime on CPU. Short GPU lines.
- **Does not cover:**
  - item 1;
  - an engine-wide current-device rule;
  - F02 re-pricing and F03;
  - GRM's band mask;
  - consumers' migration to `tc.causal_pv`.

### Writable set

- `tensor_cuda/src/{apa_spo/packed_launcher.cuh, kernels.cu, matmul.cu, gemm_apa.cu, gemm_apa_refine.cuh, ops.cpp, paint_raster.cu, bindings.cpp, apa_spo/eb3.cuh, apa_spo/eb4.cuh, apa_spo/packed_prefill.cuh}`
- `tensor_cuda/include/tc/core.h`
- `tensor_cuda/tensor_cuda/{functional.py, __init__.py}`
- `scripts/eng6_probe.py`
- `tensor_cuda/tests/test_eng6_operand_contracts.py`
- new: `tensor_cuda/tests/test_eng8a_*.py`, `tensor_cuda/tests/support/eng8_fakert.c` (from `artifacts/eng8_s0/support/eng8s0_fakert.c`, with slot-setting injection added), `scripts/eng8a_*.py`, `artifacts/eng8a/`, `tensor_cuda/build-eng8a/`

### Lead rulings to make

R-A1, R-A2, R-A3, R-A4, R-A5 and R-A6 above, plus:
- **R-A7:** the stand-in is accepted as CPU evidence for items 2 and 3, with item 3's GPU line as the real-device confirmation.
- **R-A8:** items 4 and 5 cost is report-only (as ENG7-A2), or a bar.

### Gates (registered before any after-run)

- **GA1 (CPU, stand-in):** the item-2 rows and controls of §2.3 on E pass; on B they fail (receipt: FAKERT_PROBES).
- **GA2 (CPU, stand-in with slot injection):** one row per raise class (§3.3). After the refusal, `cudaPeekAtLastError() == 0` and an unrelated upload plus add succeeds. The message text equals Build B's exactly.
- **GA3 (GPU, B and E):** the real-OOM line of §3.3.
- **GA4 (GPU):** the §4.3 rows, float32 and bf16. Masked rows are bitwise equal to the zeroed-V reference. Finite-V calls are bitwise equal to B.
- **GA5 (GPU and CPU):** the §5.3 rows.
- **GA6 (CPU):** the §6.3 strace audit, with the B control listing `/tmp/eng6_shim`.
- **GA7:** F01 grep; F04 compile-fail row; F05 W1b GPU line against the host emulation; F06 grep.
- **GA8:** CPU suite per test ID, B against E. 0 differences outside the intended changes registered first.
- **GA9:** GPU suite per test ID, lead lines, same rule.
- **GA10:** mutants. **GA11:** write and scope audit.

### Mutants

Each emits `ENG8_MUTANT_LINE <id>` on stderr when the mutated line runs (L41). The killing row's child captures the marker.

| Mutant | Killing assertion |
|---|---|
| mA1 CheckedDeviceGuard dropped in `apa_spq1_prepare` | GA1 packed_prepare `alloc_dev1 == 0` |
| mA2 `restore()` dropped | GA1 `current_device_after == 1` |
| mA3 consume dropped in `check_cuda_status` | GA2 NDArray::to row `peek == 0` |
| mA4 consume dropped in the Storage constructor | GA2 expand-OOM row `peek == 0`, and the next upload succeeds |
| mA5 consume dropped in `pv_check` | GA2 causal-PV copy row |
| mA6 masked set causal-only | GA4 band row: rows 0-2 finite |
| mA7 mask test `< 0` instead of `== -inf` | GA4 row with a finite negative mask entry at an exceptional key: that row must stay non-finite |
| mA8 `first_query` without the `S - Lq` offset | GA5 windowed row equal to the reference |
| mA9 probe default back to `/tmp/eng6_shim` | GA6 audit lists it |
| mA10 `kThreads = 250` | GA7 compile-fail row (static_assert text) |

### CPU and GPU lines

- CPU: GA1, GA2, GA6, GA7 (text and compile), GA8, all mutants except mA6-mA8.
- GPU: GA3, GA4, GA5, GA7 (W1b), GA9, mA6-mA8.
- Each GPU line is smoked first as a dry run through `forge-gpu-run` with `FORGE_GPU_DRY_RUN=1` (rc 78).

### Cost forecast

- Seat: about 4 to 6 h.
- Builds: 6 to 8 at about 4 min each (receipt: build B took 3 min 52 s here). Under 1 GB of disk.
- CPU suite: 2 arms, about 1 h each (estimate; lead to check against ENG6's G4 CPU timing).
- GPU: GA3, GA4, GA5 and W1b, about 8 lines of under 5 min. GPU suite: 2 arms × about 10 lines × 8 min, about 2.7 h (ENG5 GPU_LINES: 480-500 s per line).
- One blind cross-model review plus one confirm.

### Registration checklist

- **L01:** python3, gcc, cmake and nvcc 12.6 `--version`, strace `-V`, and a no-op through the stand-in (control row).
- **L02:** every GPU line dry-run to 78.
- **L08:** the stand-in source copied from `artifacts/eng8_s0/support/eng8s0_fakert.c` with the diff listed.
- **L16:** the cheapest pass would fix `check_cuda_status` only. GA2's per-class rows exclude it (the Storage row fails).
- **L19:** GA4/GA5 arrays are checked nonzero and non-constant.
- **L40:** pytest uses `-p no:cacheprovider`, `--basetemp` and TMPDIR under `/tmp/eng8a_*`; do not run `test_terrain_render.py`.
- **L41:** markers as above.
- **L46:** GA6.
- **L55:** each live item's instance (survey §2.1, §3.1, §4.1, §5.1, §6.1, §7).
- **L58:** probes run with `CUDA_VISIBLE_DEVICES=99`; GPU lines run only through the lease.
- **L67:** builds and receipts under 2 GB.
- **L81:** source records as in survey §3.1 and §1.1.
- **L82:** the writable set above; the write list comes from an observed run.
- **L99:** re-locate every cite first.
- **L109:** helpers run as `-B -P`.
- **L114:** builds run in their own systemd scope.
- **L127:** final message is the report.
- **L164:** floors before builds.

---

## Draft order ENG8-H: item 1 (host operands at the device step)

### Mechanism & scope

- **Measures:** whether any CUDA call receives the storage of a non-empty host tensor; whether refusals precede caller-visible effects; whether Build B's no-CUDA results are unchanged.
- **Mechanism doc:** `docs/ENG8_S0_SURVEY.md` §1, ENG5's `artifacts/eng5/REPORT.md`, and REV1/REV2/REV3.
- **Exercises:** Build E against Build B, all-host rows (GPU hidden), mixed and empty rows under the stand-in, and a Build-E-only GPU sample.
- **Does not cover:** cross-CUDA-device checks; empty-operand reads (successor); tc_signal's own native code.

### Writable set

- `tensor_cuda/src/{kernels.cu, ops.cpp, conv.cu, matmul.cu, gemm_apa.cu, autograd.cpp}`
- `tensor_cuda/include/tc/core.h` (one helper declaration)
- the rebased tests under R-H6
- new: `tensor_cuda/tests/test_eng8h_host_guard.py`, `scripts/eng8h_*.py`, `artifacts/eng8h/`, `tensor_cuda/build-eng8h/`
- the stand-in from ENG8-A (or its own copy, if H runs first)

### Lead rulings to make

R-H1 to R-H8 (§1.4), plus:
- **R-H9:** guard overhead on one APA decode cell and one GEMV cell is report-only, or a bar.

### Gates

- **GH0 (lint, mechanical):**
  - every launch, cuBLAS and tensor-copy statement in E's sources is directly preceded by a guard whose list covers every `.data_ptr()` tensor in the statement, with the 27 computed-pointer statements mapped by hand;
  - every added product line is a guard statement, the helper or a declaration;
  - no guard is inside a launch argument list.
- **GH1 (CPU, GPU hidden, counters):**
  - the 125 compute entries on E raise the guard refusal with 0 work calls; B's rows are `BASE_host_probe.json`;
  - every NO, HOST or REF entry is unchanged on E: message and counts equal to B.
- **GH2 (CPU, stand-in):** every compute entry with each operand position host and the others CUDA-labelled. E refuses naming that operand. B records the launch, which the stand-in does not execute.
- **GH3 (CPU, all-host and stand-in):** ENG5-F1's empty modes (empty, emptylast, emptyop:i, emptyoplast:i). Wherever B made no work call, E equals B exactly. Includes REV3 F02's zero-trip rank row and REV1 F02's empty-zeros sentinel.
- **GH4 (CPU, stand-in):** each in-place entry (optimizers, `axpy_`, `scale_`, backward accumulation, workspace) with a host operand. After the refusal, CUDA-labelled operand bytes and revisions are unchanged.
- **GH5 (GPU, Build E only):** one mixed row per primitive family, each refused with no launch.
- **GH6 / GH7:** CPU and GPU suite per test ID; intended changes are R-H6's list, registered first.
- **GH8:** mutants. **GH9:** cost report (R-H9).

### Mutants

L41 markers as in ENG8-A.

| Mutant | Killing assertion |
|---|---|
| mH1 the `ew_unary` guard dropped | GH1 `T.relu` work_calls == 0 |
| mH2 `ew_binary` guard checks the first operand only | GH2 row (a CUDA, b host) refused |
| mH3 guard moved after the launch | GH1 row: no `cudaLaunchKernel` before the refusal |
| mH4 empty operands checked | GH3 zero-trip rank row equal to B |
| mH5 multi-launch hoist dropped in `adam_step` | GH4 bytes unchanged |
| mH6 guard written inside the launch argument list | GH2 follow-up: after a refused row, an all-CUDA-labelled call in the same child succeeds (an unbalanced call configuration fails it) |

Guard-dropping mutants never run on a GPU.

### Cost forecast

- Seat: 1 to 2 days (201 launch statements). ENG5's history was 1 round plus F1, F2 and 3 reviews before it parked.
- Builds: about 10.
- CPU probes: minutes. CPU suite: 2 arms.
- GPU: suite 2 arms (about 2.7 h) plus about 2 sample lines.
- Reviews: forecast 2 to 3 blind rounds.

### Registration checklist

As ENG8-A, with these changes:
- **L16:** the cheapest pass is binding-level guards with emptiness predicates (ENG5's design). It passes GH1 but fails GH0 and GH3.
- **L81:** `BASE_host_probe.json` recorded per row the outcome, message and per-function counts. Shapes and dtypes are from the catalogue. Values only as sha256 of host results on ok rows. Device: host for every operand.
- **L89:** placement covers aliases, methods and `_spo2` (§1.4).
- **L90:** roles from `CENSUS_ITEM1.json`.

---

## Prior art (summary)

| Item | Taken from | New |
|---|---|---|
| 1 | ATen device checks (unverified, lead to check); LD_PRELOAD counters (ENG3/ENG5); LFI-style interposition (unverified) | the placement rule G and its by-construction "never refuses a no-CUDA call" property; the stand-in as a whole (unverified for existing tools: "CUDA runtime mock LD_PRELOAD") |
| 2 | c10 CUDAGuard / CuPy Device; P1-S3 CheckedDeviceGuard | none |
| 3 | CUDA Runtime error model; C10_CUDA_CHECK_WARN; P1T-FIX8 | none |
| 4 | FlashAttention-2 predicate masking; PyTorch float-mask semantics; ENG7 grouping | grouping rows by the visible exceptional set under a general mask (no prior art known to me) |
| 5 | ENG7 grouping; `gemm_apa.cu:732` mapping | none |
| 6 | pytest `tmp_path`; POSIX `rename` | none |
| 7 | Harris 2007; Luitjens 2014; Merrill and Garland 2016 | none |

Census scripts: ENG5's (copied); grep inventories. No other prior art known to me.
