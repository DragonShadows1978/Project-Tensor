# ENG8A-F3 seat report (Claude Opus 5.5 Agent seat): report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order orders/ENG8A_F3_REV3_FIXES.md (033ab9636)).

I've carried out ENG8A-F3. My part of the round passes; the GPU gates are staged and dry-run clean, but no GPU line has run yet. All three findings reproduced on Build G before any edit and are gone on Build H.

# ENG8A-F3 seat report (Claude Opus 5.5 Agent seat, order 033ab9636)

**Verdict: the seat's part passes. The GPU gates are staged, not run.**
- **CPU gates:** GK0 (CPU part), GK1, GK2, GK4's CPU kills, GK5 and GK6 pass.
- **GPU:** GK3, GK0's GPU row and the GPU mutant mK1 are staged in 7 lines. Every dry run exits 78.
- **Acceptance:** the round is accepted only when your GPU lines pass. Nothing has run on a device yet, including the R-G2 row.

## Gates
| Gate | Result |
|---|---|
| GK0 | **PASS** (CPU, Build G, before any edit; all three findings reproduced). Its GPU row is **STAGED** (`gk0_G`). |
| GK1 | **PASS**: 8 new stand-in rows. All 8 pass on H and all 8 fail on G. |
| GK2 | **PASS**: 11 differences, G against H. All are intended new IDs; 0 existing IDs changed. |
| GK3 | **STAGED**: lines `gk3_H` and `gpu_H_01` to `gpu_H_04`. |
| GK4 | mK2 and mK3 **KILLED** (CPU). mK1 **STAGED** (`mut_mK1`). |
| GK5 | **PASS**: the census has the attached-VJP deleter row, and `fixed_this_round` is corrected. |
| GK6 | **PASS**: writes only in the writable set. No GPU use, no git writes, nothing deleted. |

## Diff summary per ruling
- `source.diff` (c1f67d20…): 3 product files, +33/−20.
- `test_change.diff` (3bda2d78…): +213 lines, 0 removed.

**R-K1, `src/ops.cpp`:**
- The `nan_to_num` backward is now `where_nd(ew_unary(input, U_ISFINITE), g, zeros)`. It passes the incoming gradient where the input was finite and exactly +0.0 at NaN, +inf and −inf.
- It is a select, not a product. So an incoming inf at a non-finite input still gives 0; PyTorch's product gives NaN there. The GK3 row covers that case.
- The dtypes are those `DISPATCH_FLOAT` accepts: float32, float16 and bfloat16.
- The forward is unchanged.
- The old comment "identity grad where input was finite" is removed. A prior-art tag is at the site.

**R-K2, `tensor_cuda/functional.py`:**
- Each argument that passed the type gate is converted in its own `try`.
- Any exception from `operator.index` becomes `TypeError("causal_pv: <arg> must be an int (got <type name>)")`, raised `from` the original, before any CUDA call.
- No other message changed.

**R-K3:** ruled, no code change (CHANGELOG note only).

**R-K4:** receipt only (`CLEANUP_CENSUS.json`).

**R-K5, `include/tc/bp_op_timing.h`:**
- **Tokens:** `Row` gains an `id`. `begin()` returns it from a per-thread counter `next_id`, which `configure()` resets. When nothing was dropped, the id equals the row's position, so results match G.
- **Stack:** it still holds positions, because `ops.cpp:1015-1016` reads `rows[i]` for each stack entry.
- **`end(token)`:** matches the top row's id, and nulls each event handle right after its successful destroy.
- **`drop(token)`:** pops every stack row from the top down to the token's row. It destroys each popped row's still-live (non-null) handles with `quiet()` and erases the popped rows.
- **No reuse:** tokens are never reused within a session, so no surviving token names a different row (Deviation 1).

## Module sha256s
| Build | Module sha256 | Source map |
|---|---|---|
| G (reference, read-only) | 00dd20701507fd8999158e7f453e78a25e8864dccd2de82f02f879330dd50fd0 | 3ac6c607… |
| H | 25b7a4255e1bc24c3a1b356288919d46e4010bb677f597efabe4a824e8cd095f | 8bffe3c31cba035162f1ffda8a5567194a4b1c678d0f9c8eedb874d72c2b1b5a |
| mK1 (ops.cpp patched, 04cba5e2…) | eb27a56154a9484abd08cb4140e2192ec7d24ccf4520fd487bff0d8a95b7330c | differs from H only in ops.cpp |
| mK3 (bp_op_timing.h patched, 47221924…) | 464a42ec1e27eed40422f4982836dee1a51155d9171e14561264111d9643d123 | differs from H only in the header |
| mK2 | H's module (25b7a425…) plus a patched `functional.py` (bcb428e9…) | — |

H's source map differs from G's in exactly 3 files:
- `bp_op_timing.h` 9a2a4259…
- `ops.cpp` 803c2a7b…
- `functional.py` 4649a4b6…

## GK0 reproduction receipts (Build G, before any edit; `GK0_REPRODUCE_G.json`)
**REV3-F01:**
- **Method:** the R-G2 row itself, run on host arithmetic. G's own `_masked_pv` / `_pv_hiding` and the test's `composed_rows` ran on a numpy reverse-mode engine whose backward rules transcribe `ops.cpp`. The `nan_to_num` rule was read from G's `ops.cpp`: identity.
- **Result:** the row's `grads_equal` fails at "value". Every component of the hidden keys differs:

| Key | dV, G path | Reference |
|---|---|---|
| 2 | 1.75 (0x3fe00000) | 0.25 (0x3e800000) |
| 6 | 2.125 (0x40080000) | 1.5 (0x3fc00000) |

- 8 dV elements differ; 0 dW elements differ. This equals REV3's table.

**REV3-F02:**
- An `np.int64` subclass with `__index__ = None` gives `TypeError "'NoneType' object is not callable"` in all 3 positions, with no name.
- A raising `__index__` gives `RuntimeError "eng8af3 index refusal"`, unwrapped.
- 0 CUDA calls in each case.

**REV3-F05** (TC_OP_TIMING=1, event interposer AUX_EV):
- The manual child's 2 events get 0 destroy calls.
- Later timers get tokens [3, 4, 5]; the child's token is 5.
- `bp_end(5)` then closes `eng8af3_later2` (outcome ok).

**After the fix (`GK0_AFTER_H.json`):**
- F01 passes: dV is 0.25 at key 2 and 1.5 at key 6, 0 differing elements.
- F02: all 6 cases give `TypeError "causal_pv: <arg> must be an int (got Scalar)"` with `__cause__` TypeError or RuntimeError, 0 calls.
- F05: the child's events get 1 destroy call and 1 success each. Later tokens are [6, 7, 8]. `bp_end(5)` raises "BP timer stack mismatch". `bp_rows` after the unwind is identical to G's.

**GPU part:** staged as line `gk0_G`, not run.

## nan_to_num consumer census (`OPERAND_CENSUS.txt`)
- **Package:** `functional.py:159` (`_causal_pv`; callers SDPA at `:323` and `:346`, and `quant.py:331`) and `functional.py:192` (`_pv_hiding`; callers `_masked_pv` and `tc.causal_pv`).
  - R-K1 changes the gradient only at value's non-finite elements.
  - In these callers, the cleaned copy of such an element is read only by rows that hide that key.
- **Tests:** only the new GK3 rows. `test_eng1.py:819` is numpy's `np.nan_to_num`.
- **GraftRepository/core:** 0 hits.
- **Project-Voice/engine:** 0 hits.
- **GRAPA-Native-LLM:** 104 hits. The 52 outside `artifacts/` are all `np.nan_to_num`; the 52 under `artifacts/` are copies of the binding line. No engine caller.
- **`bp::Scope` sites:** `autograd.cpp:88`, `autograd.cpp:245`, `bindings.cpp:209`, `ops.cpp:1017`.
- **`tc.causal_pv`:** no caller outside `functional.py`, and none in the consumer roots.

## GK1 rows (`GK1_CPU_ROWS.json`; H, then G)
| Row | H | G |
|---|---|---|
| `test_gk1_index_failure_named[{chunk_rows,first_query,window}-none]` | TypeError "causal_pv: <arg> must be an int (got Scalar)", cause TypeError, 0 calls | TypeError "'NoneType' object is not callable" |
| `…[<arg>-raises]` | the same message, cause RuntimeError, 0 calls | RuntimeError "eng8af3 index refusal" |
| `test_gk1_bp_drop_live_child[gk1_drop_manual_child]` | child events 1/1 and 1/1 (calls/successes), slot 0; later [6, 7, 8]; `bp_end(5)` raises "BP timer stack mismatch" | child events 0/0 and 0/0; later [3, 4, 5]; `bp_end(5)` ok, closing a later timer |
| `…[gk1_drop_after_failed_end]` | child `end` fails "invalid argument", slot 0; start 1/1, stop 2/1 (only the live handle destroyed again); later [6, 7, 8]; mismatch | stop 1/0 (leaked); `bp_end(5)` ok |

All rows: the child process exits 0, and the original ValueError propagates with slot 0.

**Census change (`CLEANUP_CENSUS.json`, 46 rows: 26 consume on failure, 12 cannot leave the slot set, 8 need the fix):**
- **New row:** the attached-VJP deleter (`bindings.cpp:2743-2749`), released at `autograd.cpp:150-167` and `:194-196`. Its classification is "consumes on failure": the deleter calls no CUDA API, and the last Storage release reaches `~Storage`, then `note_storage_free_failure`, then `cudaGetLastError`.
- **Moved lines:** the bp rows and `ops.cpp:691-701` now carry their Build H line numbers.
- **`fixed_this_round`:** lists only this round's R-K5 sites. `fixed_by_round` holds F1's 5 sites and F2's 3 bp sites.
- **Added search:** `shared_ptr<|unique_ptr<` found 13 hits, each read; 2 have custom deleters.

## GK2 per-ID result and intended changes
- **Run:** cpu99_H in its own scope: 6320 IDs, 3166 passed / 2451 failed / 703 skipped, 406 s, 0 tree writes. The collection error (`test_selector_accuracy.py`) is the same as G's.
- **Baseline:** G's cpu99_G (F2 GG3): 6309 IDs.
- **Verdict: PASS.** 11 differences, all intended; `existing_ids_changed` is empty (`GK2_CPU_COMPARE.json`).

`INTENDED_CHANGES.json` was written at 14:15:26 UTC, from the observed after-run and before the verdict.
- **gk2_cpu (G vs H):**
  - R-K2: `test_gk1_index_failure_named[{chunk_rows,first_query,window}-{none,raises}]` (6), passed.
  - R-K5: `test_gk1_bp_drop_live_child[{gk1_drop_manual_child,gk1_drop_after_failed_end}]` (2), passed.
  - R-K1: `test_eng8a_gpu.py::test_gk3_nan_to_num_grad[{float32,float16,bfloat16}]` (3), skipped (GPU hidden).
- **gk3_gpu (F T22 vs H), registered before any GPU run:**
  - F2's 58 stand-in IDs, expected skipped.
  - F2's R-G2 row, expected passed.
  - This round's 8 stand-in IDs, expected skipped.
  - This round's 3 GK3 rows, expected passed.
  - No existing ID is registered as changing.

## Mutant table
`MUTANTS.json` was written at 14:17:22 UTC, before any mutant ran. Results are in `MUTANT_RESULTS.json`.

| Mutant | Result |
|---|---|
| mK1 (`nan_to_num` backward is identity again) | **STAGED** (`mut_mK1`). Killing rows: GK3 ×3 and R-G2. |
| mK2 (the `operator.index` failure is not wrapped) | **KILLED**: `test_gk1_index_failure_named[first_query-none]` gets "'NoneType' object is not callable". Marker present. |
| mK3 (`drop()` does not destroy the live child's events) | **KILLED**: `test_gk1_bp_drop_live_child[gk1_drop_manual_child]` shows the child events at 0/0. Marker present. |

## Staged GPU lines (`GPU_LINES.json`)
Each line's command is `forge-gpu-run --min <s> --max 540 --label eng8af3-<line> -- timeout <t>s python3 -B -P scripts/eng8af3_gpu_step.py <line>`. Run them with `python3 -B -P scripts/eng8af3_gpu_line.py run <line>` from the worktree root, then `scripts/eng8af3_gpu_verdict.py`.

| Line | Rows | --min / timeout | Dry-run exit |
|---|---|---|---|
| gk0_G | GK3 ×3 + R-G2 on G (expected to fail; reproduction) | 120 / 300 | 78 |
| gk3_H | 35 rows: GK3 ×3, R-G2, GF4's 14, GA4/GA5's 17. Finite-V records vs F's T22, bitwise; forward vs `gk0_G`, bitwise | 180 / 300 | 78 |
| mut_mK1 | GK3 ×3 + R-G2 | 120 / 300 | 78 |
| gpu_H_01 … gpu_H_04 | suite parts, budget 360 s; F (T22) vs H | 480 / 500 | 78 each |

- **Dry runs:** budget 540 ≥ min, and no governor or lease record.
- **HOST_PROOF:**
  - 43/43 step rows have their entry preconditions held.
  - The host rows pass under H's rule and fail under identity.
  - The helper rows and the verdict driver give the expected results.
- **LEASE_SIDE:** `gk0_G`, `gk3_H`, `mut_mK1` and `gpu_H_01` all exit 0 under bwrap.
- **Write-once paths:** `artifacts/eng8a_f3/gpu/<line>/`, `artifacts/eng8a_f3/suite/gpu_H/part_<n>/` and `/tmp/eng8af3_pt/gpu_*`.
- **Inputs the lines need:** `/tmp/eng8af3_mut/mK1` and `/tmp/eng8af3_tree_H`.

## CHANGELOG entry
```
## 2026-12-15 — ENG8A-F3 (orders/ENG8A_F3_REV3_FIXES.md), commit:
- src/ops.cpp nan_to_num backward (R-K1; ENG8AREV3-F01): the incoming gradient where the input was finite, exactly 0 where
  it was NaN, +inf or -inf (where_nd(isfinite(x), g, 0); float32, float16, bfloat16). Deliberate gradient change at
  non-finite inputs; forward unchanged. Consumers: functional._causal_pv and _pv_hiding (SDPA causal / masked paths,
  tc.causal_pv, quant's causal path); no engine caller in GRM core, GRAPA or Voice engine. The old "identity grad where
  input was finite" comment is gone.
- tc.causal_pv (R-K2; ENG8AREV3-F02): an operator.index failure on an argument that passed the type gate raises
  TypeError("causal_pv: <arg> must be an int (got <type name>)") from it, before any CUDA call.
- R-K3 (ENG8AREV3-F03), ruled: for an int subclass (e.g. an IntEnum member) causal_pv's messages render the converted
  integer, not the subclass's text; part of R-G1's contract, accepted. No code change.
- include/tc/bp_op_timing.h (R-K5; ENG8AREV3-F05): bp::begin returns a per-session row id (equal to the row's position
  when nothing was dropped); bp::end matches the top row's id and nulls each event handle after its successful destroy;
  bp::drop pops every row above and including the dropped scope's, destroys each popped row's live handles (failures
  consumed) and erases them. Tokens are never reused, so no surviving token names a different row; bp_rows content is
  unchanged.
- Cleanup census (R-K4; ENG8AREV3-F04, F06): artifacts/eng8a_f3/CLEANUP_CENSUS.json adds the attach_vjp callback deleter's
  indirect Storage release (consumes via ~Storage); fixed_this_round lists only this round's sites.
- Tests: stand-in rows for the wrapped index failure (3 arguments x None / raising __index__) and for an unwinding scope
  over a live manual timer (plain, and after a failed end); GPU rows for nan_to_num's gradient at NaN/+inf/-inf in
  float32/float16/bfloat16.
```

## Deviations
1. **R-K5 used "an equivalent", not rows marked dropped.** Marked rows would stay in `bp_rows`, whose code is in `bindings.cpp`, outside the writable set. They would also break the existing `gg2_unwind` row and change a result R-K6 forbids. Token ids plus erasing gives the clause's property instead: no surviving index names a different row.
2. **`end()` now nulls each handle individually after its successful destroy.** This is how "handles a successful `end()` already destroyed are not destroyed again" holds. The `gk1_drop_after_failed_end` row tests it.
3. **R-K1 uses a select rather than PyTorch's product,** so a non-finite incoming gradient at a non-finite input gives 0, as R-K1 is worded.
4. **Additions beyond the minimum:**
   - the `raises` variant rows;
   - the failed-end row;
   - R-G2 on G in `gk0_G`;
   - the G vs H forward-record comparison.
5. **L56 items:**
   - (a) a slip: the preflight control row's basetemp parent was missing; re-run.
   - (b) repair 1 of 3: the GK0 script lacked a module-level numpy import.
   - Design fix of my own script: the host-proof `nan_to_num` preconditions were scoped per row (first run 30/43, then 43/43).
6. **The GPU suite's intended changes are a registration before the run,** not an observed after-run, because the seat has no GPU. If any existing GPU ID changes, the compare gives STOP.
7. **Empty folders:** the lease-side run created empty `artifacts/eng8a_f3/gpu` and `suite/gpu_H` before its tmpfs mounts, as in F1 and F2.
8. **Residual:** if `stack.push_back` in `begin()` throws `bad_alloc`, an off-stack row with a stale id remains. `end` and `drop` never match it. This is the same leak class as G; not changed.
9. **No lean-code pass on the existing comments** of the touched files. The order limits each file to its own ruling.

## Files written
All under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/`:
- **Product:** `tensor_cuda/src/ops.cpp`, `tensor_cuda/tensor_cuda/functional.py`, `tensor_cuda/include/tc/bp_op_timing.h`
- **Tests:** `tensor_cuda/tests/test_eng8a_stand_in.py` (+186), `tensor_cuda/tests/test_eng8a_gpu.py` (+27)
- **Scripts:** `scripts/eng8af3_{gk0,build,tree,suite,compare,cpu_rows,mutants,gpu_step,gpu_line,gpu_verdict,host_proof,lease_side,census}.py`
- **Receipts** in `artifacts/eng8a_f3/`:
  - `LEDGER.txt`, `preflight_L01.txt`, `L58_CENSUS.txt`
  - `GK0_REPRODUCE_G.json`, `GK0_AFTER_H.json`, `GK1_CPU_ROWS.json`, `cpu_rows/{G,H}/`
  - `INTENDED_CHANGES.json`, `GK2_CPU_COMPARE.json`, `suite/` (`TREE_H.json`, `cpu99_H/`, empty `gpu_H/`)
  - `MUTANTS.json`, `MUTANT_RESULTS.json`, `mutants/build/`
  - `GPU_LINES.json`, `gpu_dry/` (7 files), empty `gpu/`, `HOST_PROOF.json`, `LEASE_SIDE.json`
  - `CLEANUP_CENSUS.json`, `OPERAND_CENSUS.txt`, `COPIED_SCRIPTS.json`, `source.diff`, `test_change.diff`
  - `build/` (`BUILD_H.json`, `PKG_H.json`, `build_receipts*`)
- **Build:** `tensor_cuda/build-eng8a/H/` (65 MB)
- **Logs:** `logs/eng8af3_{build_H,build_mK1,build_mK3,suite_cpu99_H,lease_side}.log`
- **Scratch, left in place:** `/tmp/eng8af3_src_H` (22 MB), `/tmp/eng8af3_tree_H` (656 MB), `/tmp/eng8af3_mut` (142 MB), `/tmp/eng8af3_pt` (201 MB), `/tmp/eng8af3_tmp`

## Prior art
- **R-K1:** PyTorch's `nan_to_num` derivative, `grad * isfinite(self)` (tools/autograd/derivatives.yaml). I took the finite mask. The select, giving 0 even for a non-finite incoming gradient, is mine, following R-K1's wording. Unverified, lead to check: "derivatives.yaml nan_to_num".
- **R-K2:** Python's `operator.index` protocol (PEP 357, Oliphant, 2006) and exception chaining (PEP 3134). The wrapping is ordinary practice; no other prior art known to me.
- **R-K5:** scope guards (Alexandrescu and Marginean, 2000), and C++17 `std::uncaught_exceptions` (N4259, carried from F2). Using monotonically issued row ids so a token is never reused is ordinary handle-generation practice (generational indices). No specific source known to me; unverified, lead to check "generational index handle reuse".
- **R-K4:** the CUDA Runtime error model.
- **Instruments:**
  - reverse-mode accumulation (Linnainmaa, 1970) for the host engine;
  - LD_PRELOAD interposition with `dlsym(RTLD_NEXT)` forwarding (glibc) for AUX_EV;
  - LFI library fault injection (Marinescu and Candea, 2009; unverified);
  - bubblewrap.
- **Mutation testing:** DeMillo, Lipton and Sayward, 1978.
- **Nothing else new.**
