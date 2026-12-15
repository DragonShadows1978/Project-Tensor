# ENG8-A: report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order 5be43944d).

# ENG8-A report: the seat's part passes; the GPU gates are staged and unverified

Every CPU gate passed: GA0, GA1, GA2, GA5's CPU rows, GA6, GA7's CPU rows, GA8, GA11, and all 8 CPU-killable mutants. 43 GPU lines are staged, and every dry run exited 78. The round's GPU gates (GA3, GA4, GA5 GPU, W1b, GA9, mutants mA6/mA7/mA8/mA12) have not run. The new SDPA and `tc.causal_pv` grouping code has never executed on a device: on CPU only its shape and control flow were smoked, with fakes. One of the 85 slot sites is not fixed, because `bwd_selftest.cpp:114` is outside the writable set.

## Gates
- **GA0: PASS.** All 59 survey cites were found at 5be43944d (`GA0_RELOCATE.json`). The slot census re-taken at base has 136 rows, identical to S0's (85 raises_slot_kept, 12 ignored). `SLOT_MAP.json` handles 96 of 97 sites. The one unchanged site is `bwd_selftest.cpp:114` (outside the writable set).
- **GA1: PASS.** E passes all 4 compact rows, the 4 switch-refusal rows, the 4 restore-failure rows and the pitched control. B fails all 12 non-control rows; the control passes on B.
- **GA2: PASS.** E passes 13 raise-class rows and 12 R-A3 rows. B fails every one. Every E message equals B's byte for byte (`GA2_messages_all_equal: true`).
- **GA3: STAGED.** Lines `ga3_B` and `ga3_E`.
- **GA4: STAGED.** Lines `ga4_B` and `ga4_E`. The cross-build bitwise check runs in `eng8a_gpu_verdict.py`.
- **GA5:**
  - CPU: **PASS.** The binding exists, and 6 refusal rows raise with 0 CUDA calls.
  - GPU: **STAGED** (`ga5_E`).
- **GA6: PASS.**
  - B control: the only disk path written outside the run's folders is `/tmp/eng6_shim/cudart_count.so`.
  - E: CONFINED, 154 passed.
  - E without `--shim-dir`: CONFINED.
- **GA7:** CPU rows **PASS** (F01, F02, F04, F06 by text; the F04 compile-fail row is mA10). W1b is **STAGED** (`w1b_E`).
- **GA8: PASS.** Lane `CUDA_VISIBLE_DEVICES=99`, B 6135 IDs against E 6199 IDs:
  - 64 differences, all of them new IDs in `test_eng8a_*.py`; 0 unexpected.
  - The new IDs on E: 45 passed, 19 skipped.
  - Tests wrote nothing into either tree.
  - A supplementary lane with `CUDA_VISIBLE_DEVICES` empty also passes, with the same 64 new-ID differences.
- **GA9: STAGED.** 16 shard lines per arm.
- **GA10:** CPU-killable mutants: 8 of 8 KILLED. GPU mutants mA6, mA7, mA8 and mA12 are **STAGED**.
- **GA11: PASS.**
  - Writes went only to the writable set and `/tmp`. The B control and mA9 rewrote `/tmp/eng6_shim/cudart_count.so`.
  - No GPU use (`CUDA_VISIBLE_DEVICES=99` or empty, dry runs only, and bwrap with no NVIDIA device nodes).
  - No git writes. Nothing deleted, except one exempt Python cache.

## Diff summary per item
The diff is in `artifacts/eng8a/source.diff` (sha256 43cc3f38…) and `test_change.diff` (c974910a…): 15 files, +253/−94.

- **Item 2:** `packed_launcher.cuh` adds `CheckedDeviceGuard` with `restore()` to compact rotate, prepare and append. Each guard sits after all refusals, before allocation or launch.
- **Item 3, R-A2:** these raises now build the report, consume the slot, then throw:
  - `check_cuda_status`, the Storage constructor, the bk2/bk3 event lambdas and the APAMQ-DF1 timers (`kernels.cu`);
  - the eb3/eb4 inline throws, using `throw_after_consuming`, or an inline consume in the tickets region, which a CPU test compiles on its own;
  - `check_cuda` (`gemm_apa.cu`), `pv_check` and `zeros_checked` (`matmul.cu`), `check_backward_cuda` (`ops.cpp`), `validate_cuda_memset` (`paint_raster.cu`).
- **Item 3, R-A3:**
  - `init_default_pool`, `empty_cache`, the event destroys and the eb3 tickets' `cudaFree` consume a failure and raise nothing.
  - `cudaFuncSetAttribute` at the int4, intn and mxfp4 GEMV sites goes through `check_cuda_status` before its launch.
- **Item 4:** `functional._masked_pv` and `_pv_hiding`, plus a native `_C._nonfinite_value_keys` (`matmul.cu`, `core.h`, `bindings.cpp`).
- **Item 5:** `functional.causal_pv`, exported as `tc.causal_pv` and added to `__all__`.
- **Item 6:**
  - `eng6_probe.py` takes `--shim-dir` (default: a new folder under TMPDIR), builds the counter to a temporary name and renames it into place. The child TMPDIR default is now `tempfile.gettempdir()`.
  - The ENG6 test passes a `tmp_path_factory` folder.
- **Item 7:**
  - `core.h`: F01 text.
  - `gemm_apa.cu`: `kDenseRoutingBudget` (renamed and re-commented, routing unchanged) and `static_assert(kThreads % 32 == 0)`.
  - `gemm_apa_refine.cuh`: Harris (2007) and Luitjens (2014).
- **New tests:** `test_eng8a_stand_in.py`, `test_eng8a_gpu.py` and `tests/support/eng8_fakert.c`.

## Module sha256s

| Build | sha256 |
|---|---|
| B | ac10632bb31c4f3923f9d6589e85fb303eb060b1743654ae101444b6ccafb8b4 (source map 1dc5b2f583164eeda5a816b16c7386502ab8f7f9ab9ce9bae58b66f8b901a22c, equal to S0's map) |
| E | fa7a84eeba9d893c49062a09f946d4c56faf32d1bd9a4cd5ccd6a0ec5d9a10a4 (map 0260b3999ab60985e07a425ede796698bb91d4ecd22e223ade09a0081a647ce0) |
| mA1 | 784dcf7e91dd1c6abecde2ce7234ac5f3d6994e28c7b339089bc6262bab6d13f |
| mA2 | 000baf533f8fc00cfb3d59fcd3ddeb48b3033622c9cf6b479d3fc6fe966f6b21 |
| mA3 | a442ea0e9fed849b5580e6763793add4e31e83158f98e1fac6678a033f067118 |
| mA4 | a0f015c5f6036b6a6c3429c75da9f6f656f7e17382e2377a789097904d1b1def |
| mA5 | 59d678366b59dcff8bb75304bee2a03787ba868ae4b4d40e267a2b97b5f2600a |
| mA11 | fa5a6de49d903089f53b0fb49316b17d4e4cb6a4c4dee2a477c336f34d4e9e83 |
| mA6, mA7, mA8, mA12 | E's module plus a patched `functional.py` (29d50925…, facc1e3b…, 3f34d9f9…, 9b629546…) |
| mA10 | no module (the compile fails, as designed) |
| W1b probe | 648ff3e81c7932226dc27760b99e76ab377b792b5f2c99d6e019c27e8e0dac32 |

## GA1, GA2, GA6, GA7 rows (CPU)
Source: `GA_CPU_ROWS.json`, under the stand-in. In the GA1 table, dev1 is device 1, the current device; the operands are labelled cuda:0.

**GA1, Build E**

| Row | Allocations on dev1 | Launches on dev1 | Launches on dev0 | Current device after | Slot |
|---|---|---|---|---|---|
| rotate | 0 | 0 | 1 | 1 | 0 |
| prepare | 0 | 0 | 1 | 1 | 0 |
| append_tq | 0 | 0 | 1 | 1 | 0 |
| append_int4 | 0 | 0 | 1 | 1 | 0 |

- On Build B: rotate 1/1 on dev1, prepare 2/1, append 0/1. B makes no device switch.
- Switch fails: E raises "...cudaSetDevice failed", makes 0 launches and leaves the slot at 0. B does not raise.
- Restore fails: E raises "...restoring the caller's CUDA device 1 failed..." with the slot at 0.
- Pitched control: identical on both builds (8 calls, dev0).

**GA2: raise-class rows.** Each row is E/B, with the E message (equal to B's):
- `to`: "NDArray::to: cudaMemcpy failed: cudaErrorInvalidValue: invalid argument"
- `storage_oom`: "cudaMalloc failed: out of memory"
- `check_cuda`: "SB2 initialize call counters: invalid argument"
- `pv_copy`: "causal PV: invalid argument"
- `pv_flags`: "causal PV key flags: cudaMemset failed: …"
- `backward`: "matmul backward: cudaGetDevice: invalid argument"
- `raster`: "CUDA error at raster_winner_scatter_min(init): invalid argument"
- `event_bk2` and `event_bk3`: "invalid argument"
- `eb3_resources` and `eb4_resources`: "apa_eb{3,4}_resources: attributes"
- `apamq_timer`: "APAMQ-DF1 cudaEventCreate failed"
- `refine_stats`: "apa_refine_stats: counter copy failed"

On E every row leaves the slot at 0 and the next upload plus `a + a` succeeds. On B the slot is left at 1 (2 for the OOM) and the next upload raises the stale error.

**GA2: R-A3 rows**
- **Pool and cleanup rows** (pool_setattr, pool_getdevice, empty_trim, empty_getdevice, bk2_destroy, bk3_destroy): no raise on E, slot 0. On B the slot is 1, or the next upload raises.
- **Unwind rows** (bk2 and bk3): message "invalid argument" equal to B's; slot 0 on E, 1 on B.
- **`eb3_ticket_free`:** "apa tickets: zero" equal to B's; slot 0 on E, 1 on B.
- **`funcattr` rows:**
  - E raises "int4_linear_fused / intn_linear_fused / mxfp4_linear: cudaFuncSetAttribute failed: cudaErrorInvalidValue: invalid argument" with 0 launches.
  - B launches, then raises "CUDA error at int4_gemv / intn_gemv / mxfp4_linear: invalid argument". This is a new raise under R-A3, so the messages are not compared.

**GA6** (strace -f; write-mode open, creat, mkdir and rename events; paths on disk outside `--basetemp` and TMPDIR):

| Run | Write events | Outside on disk | Verdict |
|---|---|---|---|
| B_r2 | 258 | `/tmp/eng6_shim/cudart_count.so` | the control |
| E | 263 | none | CONFINED |
| E_direct | 14 | none | CONFINED |
| mA9 | 263 | `/tmp/eng6_shim/.cudart_count.*.so`, `/tmp/eng6_shim/cudart_count.so` | marker present |

**GA7** (`GA7_TEXT.json`):
- B: F01 text live, no `static_assert`, no Harris/Luitjens.
- E: F01 text gone; F06 Harris 2007 and Luitjens 2014 present; F04 `static_assert` present with `kThreads = 256`.
- F02: tokens equal after the rename, and the budget value is unchanged (128ull*1024*1024).
- Compile-fail row (mA10): `gemm_apa.cu(32): error: static assertion failed with "ENG7REV2-F04: …"`.

## GA8: CPU result per ID, and the intended changes
- **Lane 99:**
  - B: 3018 passed, 2451 failed, 666 skipped, 1 collection error.
  - E: 3063 passed, 2451 failed, 685 skipped, the same collection error (`test_selector_accuracy.py`).
  - Verdict PASS (`GA8_CPU_COMPARE.json`).
- **Empty lane:**
  - B: 3331 passed, 2247 failed, 557 skipped.
  - E: 3376 passed, 2247 failed, 576 skipped.
  - Verdict PASS.
- **Intended changes** (`INTENDED_CHANGES.json`, written 21:54:37 UTC, before the after-run):
  - new file `test_eng8a_stand_in.py` (R-A1/2/3/5/7);
  - new file `test_eng8a_gpu.py` (R-A2/4/5/6);
  - `test_eng6_operand_contracts.py` changed under R-A9, with no outcome change expected (none observed);
  - `test_terrain_render.py` excluded (L40).

## Mutant table
`MUTANTS.json` was written before any mutant ran; results are in `MUTANT_RESULTS.json`.

| Mutant | Result |
|---|---|
| mA1 | KILLED: `test_ga1_operand_device[packed_prepare]`, marker present |
| mA2 | KILLED: `test_ga1_restore_failure_raised[packed_prepare]`. The survey's `current_device_after` row did not fail, as predicted before the run: the destructor restores |
| mA3 | KILLED: `test_ga2_raise_class[ga2_to]` |
| mA4 | KILLED: `[ga2_storage_oom]` |
| mA5 | KILLED: `[ga2_pv_copy]` |
| mA9 | KILLED: the GA6 audit lists `/tmp/eng6_shim`; marker in the traced write(2) |
| mA10 | KILLED: compile fails with the `static_assert` text and `#warning ENG8_MUTANT_LINE mA10` |
| mA11 | KILLED: `test_ra3_func_set_attribute[ra3_funcattr_int4]` |
| mA6, mA7, mA8, mA12 | STAGED: `mut_mA6`, `mut_mA7`, `mut_mA8`, `mut_mA12` |

## Staged GPU lines
- **How to run:** `python3 -B -P scripts/eng8a_gpu_line.py run <line>` from the worktree root runs the preflight, then exactly the staged command. Each command has the form `forge-gpu-run --min <s> --max 540 --label eng8a-<line> -- timeout <s>s python3 -B -P scripts/eng8a_gpu_step.py <line>`.
- **After all lines:** run `scripts/eng8a_gpu_verdict.py`, then `scripts/eng8a_compare.py gpu_B gpu_E artifacts/eng8a/GA9_GPU_COMPARE.json`.
- **Lease side:** each line ran end to end under bwrap with no NVIDIA device nodes, with exit 0 and RESULT.json written (`LEASE_SIDE.json`). The single-line lease-side runs used the final step script; the two shard runs (`gpu_E_01`, `gpu_B_01`) were made before the suite budget was lowered from 420 to 360 s.

| Line | --min | Timeout | Peak host bytes | Dry-run exit |
|---|---|---|---|---|
| ga3_B, ga3_E | 120 | 300s | 3 GiB | 78, 78 |
| ga4_B, ga4_E, ga5_E | 180 | 300s | 3 GiB | 78, 78, 78 |
| w1b_E | 120 | 300s | 3 GiB | 78 |
| cost_BE (R-A8, report only) | 180 | 300s | 3 GiB | 78 |
| mut_mA6, mut_mA7, mut_mA8, mut_mA12 | 120 | 300s | 3 GiB | 78 each |
| gpu_B_01 … gpu_B_16 | 480 | 500s | 6 GiB | 78 each |
| gpu_E_01 … gpu_E_16 | 480 | 500s | 6 GiB | 78 each |

## CHANGELOG entry
```
## 2026-12-14 — ENG8-A (orders/ENG8A_DEVICE_SLOT_MASK_FIXES.md), commit:
- Compact packed_rotate / packed_prepare / packed_append switch to the operands' CUDA device with CheckedDeviceGuard and
  restore the caller's on every exit, as the pitched pair (R-A1; PACKED-CURRENT-DEVICE).
- Engine raises that left the failed call's error in the thread's CUDA error slot now build the report from the call's
  own status, consume the slot, then throw: check_cuda_status, Storage constructor, gemm_apa check_cuda, matmul
  pv_check and zeros_checked, ops check_backward_cuda, paint_raster validate_cuda_memset, bk2/bk3 event checks,
  APAMQ-DF1 timers, apa_refine_stats and the TC_APA_FRAC counter, eb3/eb4 inline throws and eb3 tickets. Messages
  unchanged (R-A2; ENG-STALE-LAST-ERROR). Not changed: bwd_selftest.cpp current_cuda_device (outside the writable set).
- init_default_pool and empty_cache consume a failure and raise nothing; bk2/bk3 event destroys and the eb3 tickets'
  cudaFree on an error path consume; cudaFuncSetAttribute at the int4/intn/mxfp4 GEMV sites is checked before its
  launch, raising "<entry>: cudaFuncSetAttribute failed: <name>: <text>" (R-A3).
- Composed SDPA with attn_mask excludes a non-finite V[j] from row i exactly where attn_mask (broadcast) is -inf at
  (i, j) or j is causally masked; finite V stays tc.matmul, bitwise. New native scan _C._nonfinite_value_keys
  (R-A4; ENG7REV-F04).
- New public tc.causal_pv(weights, value, *, chunk_rows, first_query, window=0), Python with autograd; a blend kernel's
  (S, Lq, row0) maps to first_query = S - Lq + row0; argument refusals before any CUDA call (R-A5; ENG7REV-F05).
- scripts/eng6_probe.py --shim-dir (default under TMPDIR, temporary name then rename); the ENG6 test passes a
  tmp_path_factory folder (R-A9; ENG6-TEST-FIXED-TMP).
- gemm_apa: SB2 doc text (F01); kSparseGatherBudget -> kDenseRoutingBudget, routing unchanged (F02);
  static_assert(kThreads % 32 == 0) (F04); Harris (2007) and Luitjens (2014) cited (F06); W1b multi-pair witness (F05);
  F03 deferred (R-A6; ENG7REV2-ITEMS).
- Tests: tests/test_eng8a_stand_in.py (CPU, runtime stand-in tests/support/eng8_fakert.c), tests/test_eng8a_gpu.py.
```

## Deviations
1. **`CUDA_VISIBLE_DEVICES` empty instead of 99 in some runs.** GA6 and the supplementary GA8 lane ran with it empty: the ENG6 module skips itself, and its probe refuses, unless it is empty. The GPU stays hidden either way. GA8's gated lane used 99.
2. **GA6 audit rule.** Writes under `/proc` and `/dev` (thread names) are listed separately from disk paths. I decided this after B's first audit; the control result did not change.
3. **Operand census timing (L118).** `OPERAND_CENSUS.txt` was taken after GA8's after-run, not before. It shows the same callers as S0.
4. **One slot site unfixed.** `bwd_selftest.cpp:114` is outside the writable set. Also left unchanged: `kernels.cu` APAMQ timer destroys (census class "assigned", not among R-A3's 12) and the `~BackwardGemm` cleanup. These are residuals for a successor.
5. **mA2.** The survey's killing assertion does not kill it. I added a restore-failure row; nothing was removed.
6. **mA10 marker.** `#pragma message` is not printed by nvcc's front end before the error, so I switched to `#warning` (L56(b), 1 of 3).
7. **Script repairs under L56(b):**
   - stand-in test: 2 (packed_append operands counted inside the switched window; intn `bits=2`);
   - `eng8a_compare.py`: 1 (ID normalisation);
   - `eng8a_host_proof.py`: 1 (int32 in JSON);
   - GA3 child: hardened so the tensor creation is inside the `try`.
8. **Slips under L56(a):** GA0 needle wording; GA6's first attempt hit my own 590 s outer timeout; a relaunch reused a write-once label.
9. **Build B's module sha** differs from S0's Build B, though the source map is identical (nvcc build-keyed output).
10. **Suite trees.** The suites run in `/tmp/eng8a_tree_{B,E}`, because the module cannot be put in the worktree's package directory. Each tree carries the 28 artifacts folders that the test files name, under the same rule for both arms.
11. **GPU suite budget.** Lowered from 420 to 360 s after the lease-side run used 474 of the 500 s timeout.
12. **R-A8 cost line** `cost_BE` was added (report only).
13. **Lease-side limits.** The lease-side runs keep `CUDA_VISIBLE_DEVICES=99`, so the GPU pytest rows skip there; only the step plumbing is proven. The SDPA and `causal_pv` grouping paths are smoked on CPU for shapes only (`PV_SHAPE_SMOKE.json`, 9/9 ok, with fakes; not gate evidence).
14. **Scratch that the staged GPU lines need.** The `/tmp/eng8a_mut` packages and the `/tmp/eng8a_tree_*` trees live on `/tmp`. The trees are rebuilt by the preflight if missing; the mutant packages are rebuilt with `scripts/eng8a_mutants.py pkg <id>`.
15. **Lean-code pass not done.** Existing comments in the touched files were not stripped (the order did not ask).

## Files written
All paths are under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/`. Role counts (L90): product 13, test 4 (1 changed, 2 new, 1 support), harness 17 scripts plus the W1b probe.
- **Product:**
  - `tensor_cuda/src/{kernels.cu, matmul.cu, gemm_apa.cu, gemm_apa_refine.cuh, ops.cpp, paint_raster.cu, bindings.cpp}`
  - `tensor_cuda/src/apa_spo/{packed_launcher.cuh, eb3.cuh, eb4.cuh}`
  - `tensor_cuda/include/tc/core.h`
  - `tensor_cuda/tensor_cuda/{functional.py, __init__.py}`
- **Tests:**
  - `tensor_cuda/tests/test_eng6_operand_contracts.py`
  - `tensor_cuda/tests/test_eng8a_stand_in.py`
  - `tensor_cuda/tests/test_eng8a_gpu.py`
  - `tensor_cuda/tests/support/eng8_fakert.c`
- **Scripts:**
  - `scripts/eng6_probe.py`
  - `scripts/eng8a_{build, slot_census, ga0, tree, suite, compare, ga6, ga7, slot_map, cpu_rows, mutants, gpu_step, gpu_line, gpu_verdict, host_proof, lease_side, pv_smoke}.py` (none shares a standard-library module name)
- **Receipts in `artifacts/eng8a/`:**
  - `LEDGER.txt`, `preflight_L01.txt`, `COPIED_SCRIPTS.json` plus `copied/` (5 diffs)
  - `GA0_RELOCATE.json`, `SLOT_CENSUS_{B,E}.json`, `SLOT_MAP.json`, `L58_CENSUS.txt`, `OPERAND_CENSUS.txt`
  - `INTENDED_CHANGES.json`, `MUTANTS.json`, `MUTANT_RESULTS.json`, `mutants/build/`
  - `GA_CPU_ROWS.json` plus `cpu_rows/{B,E}/`, `ga6/{B_r2, E, E_direct, mA9}.json`, `GA7_TEXT.json`
  - `GA8_CPU_COMPARE.json`, `GA8_CPU_EMPTY_LANE_COMPARE.json`, `suite/` (TREE_B/E, cpu99_*, cpuempty_*, plus the empty `gpu_B`/`gpu_E` mount points)
  - `GPU_LINES.json`, `gpu_dry/` (43 files), the empty `gpu/`, `HOST_PROOF.json`, `LEASE_SIDE.json`, `PV_SHAPE_SMOKE.json`
  - `w1b/eng8a_w1b_probe.{cu,so}`, `source.diff`, `test_change.diff`, `build/` (BUILD_B, BUILD_E and logs)
- **Builds:** `tensor_cuda/build-eng8a/{B,E}` (129 MB).
- **Logs:** `logs/eng8a_{suite_cpu99_B, suite_cpu99_E, suite_cpuempty_B, suite_cpuempty_E, ga6_B, ga6_B_r2, ga6_E, ga6_mA9, mutants_build, lease_side_suite}.log`
- **Scratch left in place:** `/tmp/eng8a_{src_B, src_E, tree_B, tree_E, mut, pt, ga6, tmp}`, `/tmp/eng8a_alltext.txt`, `/tmp/eng8a_artsizes.txt`. `/tmp/eng8a_tree_*` and `/tmp/eng8a_mut` are needed by the staged lines.

## Prior art
- **Item 2:** c10 `CUDAGuard` (PyTorch), CuPy `Device`, and this repo's P1-S3 `CheckedDeviceGuard`. Nothing new.
- **Item 3:** the CUDA Runtime error model, PyTorch `C10_CUDA_CHECK_WARN`, and P1T-FIX8 (consume after report). Nothing new.
- **Items 4 and 5:**
  - FlashAttention-2 predicate masking (Dao, 2023), PyTorch SDPA float-mask semantics, and ENG7 SB2/A2 grouping.
  - Grouping rows by their visible set of non-finite keys under a general mask: no prior art known to me.
- **Item 6:** pytest `tmp_path_factory` and POSIX `rename`. Nothing new.
- **Item 7:** Harris (2007), Luitjens (2014), and He / Thinking Machines (2025, already cited).
- **Instruments:**
  - LD_PRELOAD interposition (ENG3/ENG5, S0's stand-in); LFI library fault injection (Marinescu and Candea, 2009). Unverified, lead to check: "LFI library fault injection 2009" and "CUDA runtime mock LD_PRELOAD fake device".
  - Mutation testing (DeMillo, Lipton and Sayward, 1978).
  - strace, bubblewrap, and ENG5's suite, compare and build scripts (copied, `COPIED_SCRIPTS.json`).
  - No other prior art known to me.

2451 failed, 3063 passed, 685 skipped, 2 warnings, 1 error in 514.81s (0:08:34)

## Lead notes

- **Checked on disk:**
  - Build B `ac10632b…b8b4` and Build E `fa7a84ee…10a4` (`tensor_cuda/build-eng8a/{B,E}/module/`).
  - The working-tree product diff (`tensor_cuda/src`, `include`, `tensor_cuda/tensor_cuda`) hashes to `source.diff`
    (`43cc3f38…`). The test and probe diff hashes to `test_change.diff` (`c974910a…`).
  - `GA8_CPU_COMPARE.json` and the empty-lane compare: verdict PASS. The 64 differences are all new `test_eng8a_*` IDs;
    `unexpected_differences` is empty.
  - `MUTANT_RESULTS.json`: mA1 to mA5, mA9, mA10 and mA11 KILLED, each with its killing row. mA6, mA7, mA8 and mA12
    are staged.
- **Not run on any device:** the new composed-SDPA grouping and `tc.causal_pv` paths. Their acceptance rests on GA4,
  GA5, W1b and the four GPU mutants, all of which run in a GRM-coordinated block.
- **Residuals for a successor:** `bwd_selftest.cpp:114` (outside the writable set), the APAMQ timer destroys and
  `~BackwardGemm` cleanup. They go to the open-items register.
- **Lean code:** the round did not strip existing comments in the touched files. The order did not ask for it; this
  is noted for the merge.
- **Next:**
  - GPU lines: 43 in all. 11 are case and mutant lines at `--min` 120-180; 32 are suite shards at `--min` 480, about
    4.5 h at most.
  - Then a confirm review of the diff. The stand-in harness (LD_PRELOAD fake runtime) is a filter risk for Codex, so
    the review goes to Gemini via agy.
