# ENG8A-F5 seat report (Claude Opus 5.5 Agent seat): report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message (order orders/ENG8A_F5_REV5_FIXES.md (59fe8d62e)).

I've carried out ENG8A-F5. My part passes, and GM3 is staged for you to run: nothing has run on a GPU yet.

# ENG8A-F5 seat report (Claude Opus 5.5 Agent seat, order 59fe8d62e)

## Gates
| Gate | Result |
|---|---|
| GM0 | **PASS (reproduced).** On the hooked copy of Build I, turning grad mode on between `nan_to_num`'s read and `from_op`'s registers a backward with an undefined mask. That backward then crashes with SIGSEGV. |
| GM1 | **PASS.** J's hooked copy passes 8/8 rows, including both toggle directions at both hook sites. J passes the 4 rows without a hook; the 4 hooked rows skip there because J has no hook. Forward work on I, J and J's hooked copy equals `RL1_FORWARD_WORK.json` in all 3 cases. |
| GM2 | **PASS.** I against J, lane 99: 8 differences, all registered new IDs; 0 existing IDs changed. |
| GM3 | **STAGED.** 5 lines, each dry run exits 78. |
| GM4 | **PASS.** mM1 is **KILLED** on the CPU, by both of its registered killing rows. |
| GM5 | **PASS.** Writes only in the writable set; no GPU use, no git writes, nothing deleted. The hook is absent from J's sources and from J's module bytes. |

## Diff summary
- `source.diff` (e5f21c81…): `tensor_cuda/src/ops.cpp`, +8/−6, `nan_to_num` only.
  - A shared holder, `auto finite = std::make_shared<NDArray>()`, is captured by the closure.
  - `Tensor r = Tensor::from_op(...)` runs first.
  - Then `if (r.v->grad_fn) *finite = ew_unary(a.data(), U_ISFINITE);` and `return r;`.
  - `nan_to_num` no longer reads grad mode or `requires_grad`. The backward reads only `finite->`.
- `test_change.diff` (d0f013a7…): `test_eng8a_stand_in.py` +114, 0 lines removed.
  - Added: `CHILD_F5`, `run_row_f5`, `gm1_mask_taken`, `gm1_backward_ran`.
  - Added: `test_gm1_hooked_toggle[A0|A1|B0|B1]` and `test_gm1_one_decision[{on,off}-{grad,nograd}]`.
- `test_eng8a_gpu.py`: unchanged.

## Module sha256s and source-map comparison (`SOURCE_MAP_COMPARE.json`: PASS)
| Build | Module sha256 | Source map | ops.cpp |
|---|---|---|---|
| I (reference) | 675d96e75a623695c54d1416c2beef216e41e806b96d00a46d7b25b8cd9776cf | 5664037f…8518 | f3ea1045… |
| J | 18782f352df415f1aad652890efe75400a7e52ecdf0bab91ae90402f6670ba57 | d35dc9edbf849921bdce39185c5a9d109d2e39f6bbc0d3bf545ffa67e478d554 | b5b78c47… |
| I_hooked (`/tmp/eng8af5_repro`) | 90463bbd3432a3bdf2f83a5edb7dc9fb1f80c8ee243020f39cdc287e27ea62d9 | d869adf4… | b02e715b… |
| J_hooked (`/tmp/eng8af5_repro`) | 467b182aa43daf574e7bbd7f10697b229023564d5f3484be911516bb14715dc4 | 79db5d22… | 0d93de07… |
| mM1 (`/tmp/eng8af5_mut`) | afcef2e0215001712f7603412e10cc2dca73958718d2d74e30b80a6e0179fc9d | ad76c176… | 84c3b332… |

**File differences:**
- J vs I, J_hooked vs J, I_hooked vs I, mM1 vs J: `tensor_cuda/src/ops.cpp` only, in each pair.
- Worktree vs J's map: 49/49 files equal.
- HEAD's archive equals Build I's source map, 49 files.

**Hook strings:**
- `ENG8AF5_HOOK` and `eng8af5_hook` do not appear in J's `ops.cpp`, in the worktree or in the build tree.
- The module bytes contain `ENG8AF5_HOOK` in I_hooked, J_hooked and mM1 (the control), and not in I or J.

**Builds:**
- J: configure 16:29:55, build 16:30:01–16:33:59 UTC, exit 0, in its own scope.
- J has the same single nvcc warning as I: `kernels.cu(4210)` unused `lane`.

## GM0 reproduction receipts (Build I's sources plus the test-only hook)
Row A1: grad mode off at entry; the hook turns it on at site A, between `ops.cpp:256`'s read and `from_op`. Source: `GM0_CPU_ROWS.json`, `GM0_REPRODUCE_I_hooked.json`.
```
ENG8AF5_HOOK site=A mode=0 mask_defined=0
ENG8AF5_HOOK toggled site=A mode=1
ENG8AF5_HOOK site=B mode=1 mask_defined=0
ENG8AF5_HOOK result registered=1 mask_defined=0
Fatal Python error: Segmentation fault
  File "/tmp/eng8af5_tmp/gm0/child_f5.py", line 29 in <module>      (y.backward())
gdb: Thread 1 "python3" received signal SIGSEGV, Segmentation fault. (#0-#4 in the stripped engine module, #6 _PyObject_MakeTpCall)
```
- The forward made 1 launch and 1 allocation, so no mask was taken, yet `y.requires_grad` was True. The child exited with −11.
- **Reverse direction (A0):** the mask was taken (2/2), but `registered=0`.
- **Failing assertion:** `assert gm1_mask_taken(f) == f["y_requires_grad"]`, giving `assert False == True` for A1 and `assert True == False` for A0.

## Census (`GRAD_MODE_CENSUS.json`, R-M2)
62 hits in `tensor_cuda/src` and `tensor_cuda/include`. Each is classified by exactly one rule, and every rule is used.
- **Split decision:** `tc::ops::nan_to_num` (Build I `ops.cpp:256`). **Fixed.** J has 0 reads inside `nan_to_num`. Open split decisions: none.
- **`checkpoint_py`** (`bindings.cpp:148-149`): two reads, but they only choose which path runs. On the path that calls `from_op`, fn, inputs and revisions are all captured before it. So a registered backward always has its state. **Unchanged.**
- **Single-read guards, unchanged:** 10 inference-only refusals in `ops.cpp`. None of them registers a backward.
  - J lines: `write_rows:486`, `splice_rows:494`, `evict_rows:503`, `export_rows:522`, `export_rope_rows:531`, `export_row_pair:543`, `export_row_pairs:560`, `swap_row_pairs_with_rope:587`, `evict_row_pairs:613`, `arena_row_pair_transaction:638`.
  - Build I lines are 2 lower.
- **Excluded by R-M2:** `from_op` (`autograd.cpp:106-115`) and `attach_vjp` (`:129-145`).
- **The rest:** backward-time reads, set/restore guards, accessors, declarations and comments.
- **Outside R-M2's root (listed, not changed):** `functional.py:167` (`_causal_pv`) and `:194` (`_pv_hiding`) read `is_grad_enabled()` and `weights.requires_grad` to choose gradient routing. A native-thread toggle between those reads and the native ops' `from_op` read would change which rows route a gradient.

## GM1 rows (`GM1_CPU_ROWS.json`, stand-in, GPU hidden)
| Row | J_hooked | J | I | I_hooked |
|---|---|---|---|---|
| hooked_toggle[A1] | pass: registered, mask (2/2), backward ok | skipped | skipped | **fail**: registered, no mask, child −11 |
| hooked_toggle[A0] | pass: not registered, no mask (1/1) | skipped | skipped | **fail**: mask (2/2), not registered |
| hooked_toggle[B1] | pass: not registered, 1/1 | skipped | skipped | pass |
| hooked_toggle[B0] | pass: registered, mask taken after the mode went off, backward ok | skipped | skipped | pass |
| one_decision[on-grad] | pass, 2/2, backward ok | pass | pass | pass |
| one_decision[on-nograd], [off-grad], [off-nograd] | pass, 1/1 | pass | pass | pass |

`GM1_FORWARD_WORK.json` (**PASS**):
| Case | I, J and J_hooked | F4 receipt for I |
|---|---|---|
| input requires grad | 2/2 | 2/2 |
| input does not require grad | 1/1 | 1/1 |
| input requires grad, under `no_grad` | 1/1 | 1/1 |

## GM2 per-ID result and intended changes
- **Run:** cpu99_J in its own scope, one part, 298 s.
  - 6351 IDs: 3184 passed / 2451 failed / 716 skipped.
  - The same collection error as I (`test_selector_accuracy.py`); 0 tree writes.
- **Baseline:** F4's cpu99_I, 6343 IDs (3180 / 2451 / 712).
- **Verdict:** PASS. 8 differences, 8 intended; `existing_ids_changed` = [].
- **Registration:** `INTENDED_CHANGES.json` was written at 16:46:09 UTC, after the observed after-run (16:45:48) and before the verdict.
  - **gm2_cpu:**
    - `test_gm1_hooked_toggle[A0,A1,B0,B1]` expected skipped (J has no hook);
    - `test_gm1_one_decision[off-grad, off-nograd, on-grad, on-nograd]` expected passed.
  - **gm3_gpu:** F4's gl3_gpu registrations carried (93 IDs), plus the same 8 IDs expected skipped with a GPU visible. 101 in total: 88 skipped, 13 passed.

## Mutant table
`MUTANTS.json` was written at 16:36:11 UTC, before any mutant ran.

| Mutant | Mutation | Result |
|---|---|---|
| mM1 | The mask decision reads grad mode separately again (I's read placed before `from_op`, with the hook applied afterwards) | **KILLED**. `test_gm1_hooked_toggle[A1]` (child −11, `registered=1 mask_defined=0`) and `[A0]` (`registered=0 mask_defined=1`) both fail at `gm1_mask_taken(f) == f["y_requires_grad"]`. The marker `ENG8_MUTANT_LINE mM1` is in both rows' stderr. Source restored to J and sha256-checked. |

## Staged GPU lines (`GPU_LINES.json`)
Run each with `python3 -B -P scripts/eng8af5_gpu_line.py run <line>`, then `scripts/eng8af5_gpu_verdict.py`.

| Line | Command (after `forge-gpu-run`) | Dry-run exit |
|---|---|---|
| gm3_J | `--min 120 --max 540 --label eng8af5-gm3_J -- timeout 300s python3 -B -P scripts/eng8af5_gpu_step.py gm3_J` | 78 |
| gpu_J_01 … gpu_J_04 | `--min 480 --max 540 --label eng8af5-gpu_J_0n -- timeout 500s …` | 78 each |

**What each line runs:**
- **gm3_J** runs 12 rows: GK3 ×3 (finite, NaN, ±inf), the F4 in-place rows ×6 and the rank rows ×3.
  - The verdict compares J's 14 records with I's `gl3_I` records bitwise. That needs `artifacts/eng8a_f4/gpu/gl3_I`.
- **gpu_J_01 … gpu_J_04:** suite parts, budget 360 s each, F (T22) against J, under gm3_gpu.

**Checks before staging:**
- **Dry runs:** budget 540 ≥ min, and no governor or lease record.
- **`HOST_PROOF.json`:**
  - 24/24 step rows on I and J have their entry preconditions held, with 0 child errors.
  - 48/48 host-engine rows give the expected outcome.
  - The helpers check out, and the verdict driver is correct on both the passing and the failing set.
- **`LEASE_SIDE.json`:** gm3_J and gpu_J_01 both exit 0 under bwrap with no NVIDIA nodes, with tmpfs over `/tmp/eng8af5_pt`.
- **Estimate:** gm3 about 17 s; the suite about 510 s in 2 parts.
- **Write-once paths:** `artifacts/eng8a_f5/gpu/<line>/`, `artifacts/eng8a_f5/suite/gpu_J/part_<n>/` and `/tmp/eng8af5_pt/gpu_*`.

## CHANGELOG entry
```
## 2026-12-15 — ENG8A-F5 (orders/ENG8A_F5_REV5_FIXES.md), commit:
- src/ops.cpp nan_to_num (R-M1; ENG8AREV5-F01): one decision for the finite mask. The forward calls from_op first, with a
  closure that captures a shared holder, and fills the holder with the input's finite mask exactly when that from_op call
  registered the backward (r.v->grad_fn). nan_to_num no longer reads grad mode or the input's requires_grad itself; the
  backward reads only the holder. The mask is still taken at forward time and never when no backward is registered
  (R-L1 stands); results, messages and device work as Build I's (R-M4).
- R-M2 census (artifacts/eng8a_f5/GRAD_MODE_CENSUS.json): nan_to_num was the only split grad-mode decision in
  tensor_cuda/src; checkpoint_py's two reads only choose its path and are unchanged; the ten inference-only refusals in
  ops.cpp are single-read guards, unchanged.
- R-M3 (ENG8AREV5-F02), ruled: R-L2 forbids running caller code to read a type name, so a type whose __name__ is a str
  subclass with its own formatter renders its plain string, as one with a metaclass override does. R-L5's message
  exception is widened to these two cases. No code change.
- Tests: stand-in rows for nan_to_num's single decision: grad mode toggled just before or just after from_op in both
  directions on a test-only hooked build (skipped on builds without the hook), and grad mode on/off x input requiring grad
  or not (one mask and a backward that runs exactly when the backward is registered, else no mask).
```

## Deviations
1. **L56(a) slips, both re-run:**
   - The first GM0 row run errored at setup because `/tmp/eng8af5_pt` did not exist. Its receipts were moved, not deleted, to `cpu_rows/gm0.r0_slip/` and `GM0_CPU_ROWS.r0_slip.json`.
   - strace and gdb were missing from the first preflight; their `--version` lines were appended to `preflight_L01.txt` at 16:58 UTC.
2. **The holder costs one host heap allocation per call, even when no backward is registered.**
   - It adds no device launch or allocation (`GM1_FORWARD_WORK.json` matches Build I).
   - This is the order's own example design. If R-M4's "extra forward work" is meant to include host bookkeeping, please rule on it.
3. **The hook simulates the interleaving in one thread,** by setting the global mode at a fixed point. No real two-thread race was run.
4. **The hooked rows skip on any build without the hook** (J and I), so in GM2's suite they show as skipped. GM1's hooked clauses ran on the hooked copies, as the order specifies.
5. **Two census calls need your ruling:**
   - `checkpoint_py` is listed unchanged (reasoning above).
   - `functional.py:167` and `:194` are outside R-M2's root and `functional.py` is not in this round's writable set. I suggest registering them as a successor.
6. **mM1 is the only mutant built,** as in the order's table. A variant that reads grad mode separately *after* `from_op` was neither registered nor built.
7. **J_hooked was built incrementally** in the repro build directory after I_hooked (11 s). Its module differs from I_hooked's, and its rows show J's behaviour.
8. **The host proof's step rows ran on both I and J.** L79's text says "on Build I". It imports F4's host-proof module read-only.
9. **The GM2 suite finished in one part:** the 380 s budget was not reached.
10. **Empty folders:** `artifacts/eng8a_f5/gpu/` and `suite/gpu_J/` were created by the lease-side run, as in F1 to F4.
11. **`artifacts/eng8a_f4/gpu/*/records`** appear in `git status`. They come from your T23 lines; none of my scripts writes there.

## Files written
All under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/`.

**Product and tests:**
- `tensor_cuda/src/ops.cpp`
- `tensor_cuda/tests/test_eng8a_stand_in.py`

**Scripts:** `scripts/eng8af5_{build,tree,suite,compare,intended,cpu_rows,hook,repro,gm0,forward_work,mutants,grad_census,source_map,operand_census,gpu_step,gpu_line,gpu_verdict,host_proof,lease_side}.py`

**Receipts in `artifacts/eng8a_f5/`:**
- **Ledger and censuses:** `LEDGER.txt`, `preflight_L01.txt`, `L58_CENSUS.txt`, `OPERAND_CENSUS.txt`, `GRAD_MODE_CENSUS.json`
- **GM0 and GM1:** `GM0_CPU_ROWS.json` (+ `.r0_slip.json`), `GM0_REPRODUCE_I_hooked.json`, `GM1_CPU_ROWS.json`, `GM1_FORWARD_WORK.json`, `cpu_rows/{gm0,gm0.r0_slip,gm1}/`
- **GM2:** `INTENDED_CHANGES.json`, `GM2_CPU_COMPARE.json`, `suite/` (`TREE_J.json`, `cpu99_J/`, empty `gpu_J/`)
- **GM4:** `MUTANTS.json`, `MUTANT_RESULTS.json`, `mutants/build/`
- **GM5 and diffs:** `SOURCE_MAP_COMPARE.json`, `source.diff`, `test_change.diff`, `COPIED_SCRIPTS.json`
- **Builds:** `build/` (`BUILD_J.json`, `PKG_J.json`, `build_receipts*`), `repro/` (`build/`, `SOURCE_MAP_I.json`, `SOURCE_MAP_J.json`)
- **GPU staging:** `GPU_LINES.json`, `gpu_dry/` (5 files), `HOST_PROOF.json`, `LEASE_SIDE.json`, empty `gpu/`

**Build:** `tensor_cuda/build-eng8a/J/` (65 MB)

**Logs:** `logs/eng8af5_{build_I_hooked,build_J,build_J_hooked,build_mM1,suite_cpu99_J_p1,lease_side_gm3_J,lease_side_gpu_J_01}.log`

**Scratch, left in place:** `/tmp/eng8af5_repro` (124 MB), `/tmp/eng8af5_mut` (87 MB), `/tmp/eng8af5_src_J` (22 MB), `/tmp/eng8af5_tree_J` (656 MB), `/tmp/eng8af5_pt` (101 MB), `/tmp/eng8af5_tmp`

## Prior art
- **R-M1:**
  - Taken: PyTorch's `nan_to_num` derivative, `grad * isfinite(self)` (tools/autograd/derivatives.yaml), and its saved-tensor version counters.
  - Taken: PyTorch's GradMode, which is thread-local there; TensorCUDA keeps one global mode.
  - Mine: taking the mask at forward time into a holder filled only when `from_op` registered the backward, so the mask and the registration come from one decision. No prior art known to me.
  - Unverified, lead to check: "PyTorch GradMode thread_local", "derivatives.yaml nan_to_num".
- **The test-only hook:** deterministic schedule forcing at one interleaving point, as in CHESS (Musuvathi et al., OSDI 2008), done by hand here. Unverified, lead to check: "CHESS systematic concurrency testing Musuvathi".
- **Mutation testing:** DeMillo, Lipton and Sayward, 1978.
- **Instruments:**
  - LD_PRELOAD interposition (the stand-in);
  - bubblewrap;
  - gdb and CPython's faulthandler;
  - content-hash source maps (reproducible-builds practice);
  - reverse-mode accumulation (Linnainmaa, 1970), for F4's host engine, which I reuse.
- **The R-M2 census:** a grep-based census in the style of ENG8A-F3/F4 (this repo). No other prior art known to me.

GM2 suite line (cpu99_J, lane 99): `2451 failed, 3184 passed, 716 skipped, 2 warnings, 1 error in 298.48s (0:04:58)`
