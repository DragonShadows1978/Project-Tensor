# ENG9A-F1 report (Claude Opus 5.5 Agent seat; filed verbatim by the lead)

Order: `orders/ENG9A_F1_REV1_FIXES.md` (`7ba5a9fcd`, correction before dispatch `d8afa8acc`); Amendment A1 `orders/ENG9A_F1_A1_CHECKPOINT_SNAPSHOT.md` (`d2c43534d`). Round 1 stopped at the R-F5 rail (lead ruling A, ledger `97cb84d56`); the A1 report follows round 1.

---

## Round 1 (rail stop)

**RED: STOP at the order's R-F5 rail.** The rail reads "Stop and report if R-F5 needs a Python product change or a change to any closure." R-F5 does need a change to one closure: checkpoint's, in `tensor_cuda/src/bindings.cpp`. I ran GF0 (PASS), made the R-F5 central change, built F and ran diagnostic probes on B, E and F. GF1 to GF8, the mutants, the F02 row, the F03 lean edits and GPU staging were **not run**.

## Why the rail is hit
Receipts: `artifacts/eng9a_f1/GF0_AND_RAIL_VERDICT.json`, with the rows in `artifacts/eng9a_f1/RAIL_PROBE_B_E_F.json`.

**The failing case** (row `ckpt_freeze_then_single_branch_host`): leaf `a` is trainable at backward entry. A VJP callback freezes it before the checkpoint node runs, and the checkpoint replay is `a`'s only branch.

| Arm | `a.grad` |
|---|---|
| R-F5 wants | `[10.0, 20.0]` |
| B | `None` |
| E | `None` |
| F | `None` |

**Control** (row `vjp_freeze_then_single_branch_host`): the same graph with an `attach_vjp` branch in place of the checkpoint gives B `[10,20]`, E `None`, F `[10,20]`. So the central snapshot works; the checkpoint closure overrides it.

**Cause:** the checkpoint closure reads `requires_grad` live during backward, in two places:
- `bindings.cpp:210`: `Tensor::make(t.data(), t.requires_grad())` (the replay input is created frozen);
- `bindings.cpp:235`: `if (inputs[i].requires_grad() && ...)`.

`bindings.cpp` is outside the writable set, and the order forbids closure changes. In the other direction (frozen at entry, unfrozen in a callback) F already gives `None` on the checkpoint route (`ckpt_thaw_then_single_branch_host`), as R-F5 requires.

**Decision for the lead:**
- **A (recommended):** amend to let the checkpoint closure read the running backward's entry set instead of the live flag at `:210` and `:235`. The minimal fix (stated, not implemented) is a `bool` query on `running_backward` declared in `autograd.h` and called at those two lines.
- **B:** rule this route out of R-F5 under checkpoint's documented contract (`__init__.py:1476-1477`: "Keep replay-relevant state stable between forward and backward, including which inputs require grad"), then resume the order as written.

A related point for the amendment: tensors that `fn` captures in a closure are recorded by the replay forward with their live flag, so the nested backward's own entry snapshot governs them, as R-F5 states.

## What changed (file:line)
`tensor_cuda/src/autograd.cpp` (sha256 `fd3086de…`), the R-F5 central mechanism. It is left in the worktree for the lead:
- **`:61-74`:** thread-local `running_backward` (a pointer to `backward_impl`'s traversal set `visited`) and an RAII `RunningBackward` that saves the previous value and restores it.
- **`:117`:** `accumulate_grad` now tests `edge_active(...) && running_backward && running_backward->count(this)` instead of the live `requires_grad`.
- **`:282`:** `RunningBackward snapshot(&visited);` placed before `RunningNode root(nullptr)`.

`autograd.h` and the test files are unchanged.

## Gate verdicts
- **GF0: PASS.** On E, leaf unfrozen mid-backward: `a.grad=[1.0,2.0]`; leaf frozen mid-backward: `[10.0,20.0]`. Non-leaf row on E: `p` defined, `x` None. Mirror row on B: `a` defined.
- **R-F5 on F (diagnostic, not GF1).** All hold except the checkpoint freeze route:
  - leaf unfrozen mid-backward: `None`;
  - leaf frozen mid-backward: every branch adds (stand-in row, `a` defined);
  - non-leaf: `p` None;
  - mirror `checkpoint_input_frozen_then_unfrozen`: `a` None, `b` defined;
  - `attach_vjp` route, frozen in a callback: `[10,20]`; unfrozen in a callback: `None`.
- **Note for GF1 row design:** a second accumulation on host storage refuses on F, as on B ("accumulate_grad: grad must be a CUDA tensor (got host storage)", row `f01_leaf_freeze_host`). So two-branch full-gradient values cannot be checked on the CPU host. They need stand-in definedness rows plus single-branch host value rows, or the GPU lane.
- **GF1 to GF8:** not run (STOP).

## Mutants
Not run (STOP).

## Module sha256
| Build | sha256 | Check |
|---|---|---|
| B | `227d57a567b148a9ba10fbc75dd8de38e98f6fb4a928a9d7011cbee96a4388c3` | matches the order |
| E | `993b2a065afcd1aec84469eb4cca273a8ecc4724aa352e3941339e269d0f3f7c` | matches the order |
| F | `9c6ab41364a9e652b8bdf8de21f95db30809bbfeb2ed49734eef46483465ed4c` | central change only (diagnostic) |

- F was built from a git archive of `5e9732129` with the overlay in `artifacts/eng9a_f1/build/EXPORT_F.json` (configure and build both exit 0) → `artifacts/eng9a_f1/build/BUILD_F.json`.
- No mutant builds.

## EXPECTED_CHANGES.json, GF4, staged GPU lines
- `EXPECTED_CHANGES.json`: not written.
- GF4: not run.
- GPU lines: none staged, none dry-run.

## Consumer notice
None needed. R-F5 differs from E only when `requires_grad` changes during a running backward, and REV1 found no consumer that does this.

## Deviations
- **Diagnostic build and probes before stopping.** I built F and ran probes before stopping, so that the rail decision rests on a Build F receipt rather than only on reading the code. No other gates were run after the rail was hit.
- **No REV1 probe was reused.** `scripts/eng9a_f1_probe.py` re-implements the reviewer's scenarios, so there was nothing to copy under L08.
- **Helpers copied from round 1:**
  - `scripts/eng9a_f1_export.py` is copied from `eng9a_export.py` (`4f630d93…` → `a74495c0…`). Changed: docstring; OVERLAY drops `test_eng8h_host_guard.py`; the test glob; dest `/tmp/eng9af1_src_<arm>`; commit always HEAD; overlay always applied; receipts directory `artifacts/eng9a_f1/build`.
  - `scripts/eng9a_f1_build.py` is copied from `eng9a_build.py` (`ff99dd20…` → `d1d8a0cf…`). Changed: docstring; TMPDIR `/tmp/eng9af1_tmp`; receipts directory; STOPPED path; build directory `tensor_cuda/build-eng9a-f1`.

## Files written
From `git status --porcelain --ignored`, all inside the writable set:
- `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/tensor_cuda/src/autograd.cpp` (modified)
- `.../scripts/eng9a_f1_probe.py`, `eng9a_f1_export.py`, `eng9a_f1_build.py`, `eng9a_f1_stop_verdict.py`
- `.../artifacts/eng9a_f1/`: `preflight_L01.txt`, `GF0_PROBE_B_E.json`, `RAIL_PROBE_B_E_F.json`, `GF0_AND_RAIL_VERDICT.json`, `STOPPED.txt`, `LEDGER.txt`, and in `build/`: `EXPORT_F.json`, `BUILD_F.json`, `build_receipts.json`, and the configure and build logs
- `.../tensor_cuda/build-eng9a-f1/F/` (47 MB)
- Scratch, not deleted: `/tmp/eng9af1_tmp`, `/tmp/eng9af1_diag` (empty), `/tmp/eng9af1_probe` (package copies and the stand-in `.so`), `/tmp/eng9af1_src_F`

## CHANGELOG entry (draft; applies only if the lead keeps the central change)
> 2026-12-21, ENG9A-F1 (partial, stopped at the R-F5 rail): `accumulate_grad` admits a gradient only for a Variable in the calling backward's entry traversal set (active edge and `requires_grad` at that call's entry). The set is thread-local and saved and restored around nested backward calls, per ruling R-F5 on ENG9A-REV1-F01. Checkpoint's closure still reads `requires_grad` live (bindings.cpp:210, :235), pending the lead's ruling. Commit: (lead).

## Prior art
- **Entry snapshot per backward call, thread-local, saved and restored around reentrant backward:** PyTorch autograd engine (Paszke et al., 2019). Its GraphTask fixes `exec_info` per backward call, and the current GraphTask is thread-local and restored around reentrant backward. I took the per-call fixed set and the save-and-restore idea; ours is the traversal's own `visited` set used as the `accumulate_grad` filter. Unverified, lead to check; search terms "PyTorch autograd engine GraphTask exec_info", "current_graph_task thread_local reentrant backward". This citation is also in the code comment and the ledger.
- **Probe method:** differential testing across builds (McKeeman, 1998; unverified, lead to check), using this repo's LD_PRELOAD stand-in `tests/support/eng8h_fakert.c`.
- **Export and build helpers:** copies of round 1's, which cite CMake out-of-tree builds and content-hash manifests. No other prior art known to me.

---

## Amendment A1

**ENG9A-F1 under Amendment A1: every CPU gate passes — GF0 to GF6 and GF8; GF7's 8 GPU lines are staged and each dry run exits 78, waiting for you to run them.** The checkpoint closure now uses the same start-of-backward rule as every other path, so `ckpt_freeze_then_single_branch_host` gives `[10.0, 20.0]` on Build F (it gave `None` on B, E and the diagnostic build from the stop). All four mutants are killed by their named rows, with markers. No GPU was used, nothing was deleted, and no git writes were made.

One thing you need to know first: I changed the content of the mirror row after the first F runs. With A1's change at `bindings.cpp:235`, the plain mirror row no longer catches mF3, so I strengthened it (Deviation 2). The first-run receipts are kept in `artifacts/eng9a_f1/r1_superseded/`.

## What changed (worktree `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y`)

**The two `bindings.cpp` sites (A1), before → after:**
- `:210` `replay_inputs.push_back(Tensor::make(t.data(), t.requires_grad()));` → `... in_running_backward(t.v.get())));`
- `:235` `if (inputs[i].requires_grad() && replay_inputs[i].grad().defined()) {` → `if (in_running_backward(inputs[i].v.get()) && replay_inputs[i].grad().defined()) {`
- No other line of `bindings.cpp` changed.

**`tensor_cuda/src/autograd.cpp`** (sha256 `2abe78e7…`):
- `:61-74` a thread-local `running_backward` pointing at `backward_impl`'s set of operands that can receive a gradient (fixed when that backward call starts), with RAII `RunningBackward` that saves and restores it around nested backward calls.
- `:101-103` the query `in_running_backward`.
- `:121` `accumulate_grad` tests `edge_active(...) && in_running_backward(this)` instead of the live flag.
- `:286` `RunningBackward snapshot(&visited);`.

**`tensor_cuda/include/tc/autograd.h`** (sha256 `33dd4304…`):
- `:75` the one query declaration.
- R-F7: removed the false comment (`// grad += unbroadcast...`) and 8 other what-comments. The order tag `ENG8H-F3 R-HH2` is kept.

**`tensor_cuda/tests/test_eng9a_autograd_state.py`:**
- One-line docstring; its prior-art text moved to a `#` comment.
- New mirror row `checkpoint_input_frozen_then_unfrozen` (CHILD `:149-154`, FLIPS `:316`).
- No existing assertion changed.

**New test files:**
- `tensor_cuda/tests/test_eng9a_f1_snapshot.py`: 6 host value rows, 6 stand-in definedness rows, 6 GPU-lane value rows.
- `tensor_cuda/tests/test_eng9a_f1_verdict_import.py`: 2 rows (every F1 script imports; the GPU step refuses outside a lease).

## Gates

| Gate | Verdict | Receipt (`artifacts/eng9a_f1/`) |
|---|---|---|
| GF0 | **PASS**. On E: `a.grad` = `[1,2]` (unfrozen mid-backward) and `[10,20]` (frozen mid-backward); the non-leaf row leaves `p` defined while `x` is None. On B the mirror row leaks `.grad`. All 12 of REV1's cites are found at `ad0920d45`. | `GF0_AND_RAIL_VERDICT.json`, `GF0_CITES.json` |
| GF1 | **PASS**: 12 of 12 CPU rows pass on F; the 6 GPU rows skip on CPU. On E 9 of these rows fail, on B 9 fail. | `GF1_GF3/GF1_GF3.json` |
| GF2 | **PASS**: the mirror row and its variant `s_mirror_also_used` fail on B (`a` defined) and pass on E and F | same |
| GF3 | **PASS**: 0 outcome changes from E to F across round 1's rows, callback, checkpoint, attach_vjp and host-guard runs (170 IDs) | same |
| GF4 | **PASS on both lanes**: cpu99 and cpuempty each show E 7,123 IDs, F 7,144, 21 differences, all registered, 0 unexpected, 0 mismatches against registered outcomes, identical collection errors | `GF4_COMPARE_cpu99.json`, `GF4_COMPARE_cpuempty.json` |
| GF5 | **PASS**: comment-stripped tokens equal for both files (base `d2c43534d`); docstring is 1 line; prior-art text and order tags kept | `GF5_LEAN_CHECK.json` |
| GF6 | **PASS**, 4 of 4 | `GF6_MUTANTS.json` |
| GF7 | staged; 8 of 8 dry runs exit 78 (budget 540 ≥ min) | `GPU_LINES.json`, `gpu_dry/*.json` |
| GF8 | **PASS** after re-reading one path by modification time (Deviation 5) | `GF8_WRITE_AUDIT.json`, `GF8_VERDICT.json` |

**A1-4 rows on F** (all host rows show values; stand-in rows show only whether `.grad` exists):

| Row | Result on F |
|---|---|
| `h_ckpt_freeze_single_branch` | `a = [10.0, 20.0]` |
| `h_ckpt_thaw_single_branch` | `a = None` |
| `h_vjp_freeze_single_branch` | `[10, 20]` |
| `h_vjp_thaw_single_branch` | `None` |
| `s_ckpt_freeze_two_branch` | `a` defined |
| `s_ckpt_thaw_two_branch` | `a` None |
| `h_nested_snapshot` | `a = [10, 20]`, `w = [3, 4]`, `fn_calls = 2` |

- Two-branch rows with exact values (`[11, 22]`) run only in GPU line `ga3_F`.
- `h_nested_snapshot` is GF1's nested-checkpoint row: `w` is frozen when the outer backward starts and unfrozen before the replay, so it is in the inner backward's set but not the outer one's.

**Other receipts:**
- `HOST_PROOF_VERDICT.json` PASS:
  - GRAPA on F: 338 of 338 parameters have `.grad`, 0 of 4 frozen operands do (B: 2 of 4).
  - Voice: the first unmet need is `cudaPointerGetAttributes` under the stand-in, the same as round 1.
  - The R-F8 array-comparison fixtures pass.
- `LEASE_SIDE.json`: 8 of 8 lines exit 0 with a RESULT.json. `ga3_F`'s B reference arm now runs its 2 existing files and no longer exits 4 as it did in round 1.
- `NAME_CHECK.txt` PASS (34 names); `VERDICT_FIXTURES.json` PASS (12 rows); `GF4_CLEAN_EXPORT.json` PASS (42 passed, 13 skipped, 0 differences across all 4 runs).
- `L103_TREE_MAP.json` PASS: all 49 files under src, include and the Python package are equal between F's export and the branch tip.
- `L58_CENSUS.txt`: one new file uses `CUDA_VISIBLE_DEVICES`, `test_eng9a_f1_snapshot.py`.
- L125: the lease check is the statement right after `import subprocess` at `scripts/eng9a_f1_gpu_step.py:3-5`. It runs only when the file is executed directly, so the round-1 import test can still import it.

## Mutants (all module sha256 match their build receipts)

| Mutant | Named killing row | Outcome | Marker |
|---|---|---|---|
| mF1: live `requires_grad` | `test_eng9a_f1_snapshot.py::test_host_...[h_vjp_freeze_single_branch]` | failed | `ENG9AF1_MUTANT_LINE mF1` |
| mF2: snapshot cleared after a nested backward | `...[h_nested_snapshot]` | failed | mF2 |
| mF3: running node set to null after the nested replay | `test_eng9a_autograd_state.py::test_gradient_needs_...[checkpoint_input_frozen_then_unfrozen]` | failed | mF3 (read from the row record's stderr tail; this file's marker filter matches only `ENG9A_`) |
| mF4: both checkpoint sites read the live flag (A1-5) | `...[h_ckpt_freeze_single_branch]` | failed | mF4 |

## Module sha256

| Build | sha256 |
|---|---|
| B (check matches the order) | `227d57a5…` |
| E (check matches the order) | `993b2a06…` |
| F | `6220d493c508026509a9f45ba9b26cc8dc75bebd1e8a6459e5eb17ce5e86556b` |
| F0 (stop round's diagnostic build, kept) | `9c6ab413…` |
| mutant control = restored | `f09f26e5…` |
| mF1 | `5337623e…` |
| mF2 | `4c39df49…` |
| mF3 | `198999c8…` |
| mF4 | `41fa4195…` |

The restored mutant sources equal F's.

## EXPECTED_CHANGES.json
- Registered at 09:25:58Z, before any F test run; sha256 `e1b8c66d…`.
- 21 new IDs with an expected outcome per lane (cpu99, cpuempty, gpu).
- Round 1's 34 new IDs and its R-F3 registration are carried for the gpu lane only, because `gpu_F` is compared with round 1's `gpu_B` series.
- GF4 result per lane: 21 differences, all registered.

## GPU lines for you to run
- Order: `ga3_F` (--min 180, timeout 300), `ga6_voice_F` and `ga6_grapa_F` (--min 180, timeout 470), then `gpu_F_01` to `gpu_F_05` (--min 480, timeout 500).
- Run each with `python3 -B -P scripts/eng9a_f1_gpu_line.py run <line>`, then `scripts/eng9a_f1_gpu_verdict.py`.
- The consumer lines apply R-F8's L19 rule (one element: nonzero; two or more: nonzero and non-constant) and record each array's element count and class.
- **Start `ga6_grapa_F` only with at least 240 s of window budget.** Round 1's `ga6_grapa` ran for 195.1 s, which is longer than the registered `--min 180`. Recorded in `LEAD_RUN_ADDED.json`.

## Consumer notice
None needed. The behaviour differs only when `requires_grad` changes during a running backward. For a checkpoint input that was frozen during the forward and then unfrozen before backward, the replay no longer computes a gradient that was going to be dropped anyway.

## Deviations
1. **Basetemp slip.** The first development run used a `--basetemp` whose parent folder did not exist; I created it and re-ran.
2. **Mirror row strengthened after the first F runs.**
   - What happened: on the mF3 build the plain mirror row (REV1's exact path) still passed. After A1's change at `:235`, an input that was frozen during the forward is not in the set, so `:235` skips it before the running node is ever checked.
   - What I did: the row's body gained a second consumer of `a` (an `attach_vjp` returning `None` for it), created after the unfreeze, which puts `a` in the set. Same ID, same expectations (B defined, F None).
   - Re-run: the first-run receipts are in `r1_superseded/`. Tree F was rebuilt, and GF1–GF3, GF4 on both lanes and GF6 were re-run; all pass.
   - Not re-run: `EXPORT_F.json` records the earlier test file's sha256. The module is unaffected because tests are not compiled.
3. **Mutant builds split into steps.** The mutant builds ran through `artifacts/eng9a_f1/mutants/stepwise_build.py` so each call stayed under the tool's 600 s limit.
4. **Wrong cites in a receipt (not edited).** `GF4_CLEAN_EXPORT.json` cites the skip lines as state `:390` and snapshot `:212`. The right lines are `test_eng9a_autograd_state.py:271-272` and `:392`, and `test_eng9a_f1_snapshot.py:138-139` and `:223`.
5. **GF8 pre-existing list.** The audit's list of pre-existing paths missed `logs/eng9a_rev1_r1.log`, the review seat's log (last written 08:45Z, before dispatch). `GF8_VERDICT.json` re-reads it by modification time: PASS.
6. **Copied clean-export script.** Its body is wrapped in `main()`, because round 1's import test imports every `scripts/eng9a_*.py` file.
7. **Host-proof evaluator.** The host proof's own `first_unmet_need` field picks up tc_signal's exit message; `HOST_PROOF_VERDICT.json` reads the exception line instead, the same fix as round 1.
8. **Empty folders.** The lease side left two empty folders, `artifacts/eng9a_f1/gpu/` and `artifacts/eng9a_f1/suite/gpu_F/`. Neither blocks the lines.
9. **tc_signal module reused.** Round 1's module (`d0cbd199…`) is reused; tc_signal includes nothing from the engine.

## Files written since the round-1 report
- **Product:** `tensor_cuda/include/tc/autograd.h`, `tensor_cuda/src/bindings.cpp`, `tensor_cuda/src/autograd.cpp`.
- **Tests:** `tensor_cuda/tests/test_eng9a_autograd_state.py`, `test_eng9a_f1_snapshot.py`, `test_eng9a_f1_verdict_import.py`.
- **Scripts:** 12 new files, `scripts/eng9a_f1_{suite,compare,gates,lean,mutants,gpu_line,gpu_step,gpu_verdict,host_proof,lease_side,name_check,clean_export}.py`. `COPIED_SCRIPTS.json` lists the copies with sha256 values and diffs in `copied/`.
- **Under `artifacts/eng9a_f1/`:** every receipt named above, plus `build/`, `mutants/`, `verdicts/`, `copied/`, `r1_superseded/`, `suite/`, `gpu_dry/`, `LEDGER.txt`, `GIT_STATUS_IGNORED.txt` and `L58_CENSUS.txt`.
- **Builds:** `tensor_cuda/build-eng9a-f1/` (`F`, `mut`, `mut_modules`). With the receipts it comes to 368 MB.
- **Scratch left in /tmp (nothing deleted):** `eng9af1_{tmp,probe,src_F,src_F0,tree_F,tree_F.r1,mut,pt,gpu,standin,clean_F,clean_pkg,scratch,diag}`. The `/tmp/eng9af1_pt/gpu_F_<n>` folders from the lease side get cleared by pytest when it reuses its `--basetemp`.

## CHANGELOG entry (tensor_cuda/CHANGELOG.md)
2026-12-21, ENG9A-F1 (order `7ba5a9fcd`/`d8afa8acc`, Amendment A1 `d2c43534d`), commit: lead to fill.
- **R-F5 (ENG9A-REV1-F01).** "Still requires grad at backward" means at the start of that backward call.
  - `backward_impl` exposes the set of operands it found at entry through a thread-local, saved and restored around nested backward calls; each nested call takes its own snapshot.
  - `accumulate_grad` tests membership in that set instead of the live flag.
  - A1: `checkpoint_py`'s replay inputs and its accumulate condition use the same query (`in_running_backward`, declared in `autograd.h`).
  - A `requires_grad` change during a running backward takes effect from the next backward call. No new refusal.
- **R-F6 (F02).** The checkpoint mirror row was added.
- **R-F7 (F03).** The what-comments in `autograd.h` and the test docstring were removed, with a parse-identity check.

## Prior art
- **Entry snapshot per backward call, kept thread-local and saved and restored around nested backward:** PyTorch's autograd engine (Paszke et al., 2019). Its GraphTask fixes which nodes execute (`exec_info`), and the current graph task is thread-local and restored around a nested (reentrant) backward. I took that idea; using the traversal's own `visited` set as the filter in `accumulate_grad` and in checkpoint's two sites is ours. Unverified, lead to check; search terms "PyTorch GraphTask exec_info", "current_graph_task thread_local reentrant backward".
- **How PyTorch's checkpoint differs:** to my knowledge, PyTorch's reentrant `torch.utils.checkpoint` reads `requires_grad` live when it detaches inputs at backward time; ours reads the snapshot. Unverified; search "CheckpointFunction.backward detach_variable requires_grad".
- **Test methods:** mutation testing (DeMillo, Lipton and Sayward, 1978); differential rows across builds (McKeeman, 1998; unverified); the LD_PRELOAD stand-in and the lean token check are this repo's own.

The same citations are at the code site (`autograd.cpp:61-63`) and in `artifacts/eng9a_f1/LEDGER.txt`.
