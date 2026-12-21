# ENG9-A report (Claude Opus 5.5 Agent seat; filed verbatim by the lead)

Order: `orders/ENG9A_AUTOGRAD_FROZEN_AND_GRADMODE.md` (`4ec150d66`); Amendment A1 `orders/ENG9A_A1_MA5_KILL_ROW.md` (`25f15716f`). Round 1 stopped at GA7 on a lead registration fault (ledger `72003a01f`); the A1 report follows round 1.

---

## Round 1

# ENG9-A report: stopped at the rail because GA7 failed (5 of 6 mutants killed by their named rows)

**Verdict:**
- GA0, GA1, GA2, GA3 (CPU part), GA4 on both lanes and GA8 pass.
- **GA7 fails.** Mutant mA5 is not killed by its registered row: `tensor_cuda/tests/test_bwd_r1_review.py::test_host_callback_grad_mode_is_local_and_backward_has_one_lane` passes on the mA5 build and prints no marker.
  - Cause: that row never calls `set_grad_enabled` inside a VJP callback, so it never reaches the mutated line.
  - A new row of mine does kill mA5, with the marker: `test_eng9a_autograd_state.py::test_no_grad_inside_a_vjp_leaves_the_thread_mode_unchanged`.
  - This is a fault in how the kill row was registered, not in the product. The registered gate text still fails.
- Per L175 I stopped at that CPU gate failure (02:31). Not produced after the stop: `HOST_PROOF.json`, `LEASE_SIDE.json`, `GA4_CLEAN_EXPORT.json`. The scripts for the first two are written and in Build E's tree.
- GA5, GA6 and GA3's GPU rows are staged for the lead, not run.

## What changed (file:line, worktree `.../tensor_fork_apa_wt_s0y`)
- `tensor_cuda/src/autograd.cpp`
  - `:15` `static thread_local bool t_grad_enabled = true;` replaces the global atomic (R-G1).
  - `:18`, `:22` getter and setter use it. `callback_grad_mode` is kept as the override on top (R-G2).
  - `:51-64` thread-local `running_node`, an RAII `RunningNode` and `edge_active()` (R-F2).
  - `:102` first statement of `accumulate_grad`: `if (running_node && !(edge_active(running_node, this) && requires_grad)) return;`. This applies R-F1 = B.
  - `:267` `RunningNode root(nullptr);` around the seed, so root seeding is unchanged (R-F4).
  - `:274` `RunningNode running(node);` around each closure; it restores on return, on exceptions and after nested (checkpoint) backward.
- **Lean pass.** I removed the what/why comments in `autograd.cpp` and `autograd.h`, including the now-false header line "Global no_grad flag".
  - With comments stripped, the base files' tokens are identical before and after the removals: `artifacts/eng9a/LEAN_PARSE_CHECK.json` PASS.
- `tensor_cuda/tests/test_eng8h_host_guard.py:755`: `g["p"] is not None` becomes `g["p"] is None` (R-F3, the only existing assertion changed).
- New tests:
  - `tensor_cuda/tests/test_eng9a_autograd_state.py`: 26 stand-in rows and 7 GPU-lane rows.
  - `tensor_cuda/tests/test_eng9a_verdict_import.py`.
- `bindings.cpp` and all Python product code are untouched.

## Gates (receipts under `artifacts/eng9a/`)

| Gate | Verdict | Receipt |
|---|---|---|
| GA0 | **PASS**: every S0-A i2/i3 row on B equals PROBES_r3; 11 of 11 frozen rows have `.grad` defined on B; the cross-thread read is False on B; all 18 L99 cites found at f934e7061 | `GA0/GA0.json`, `GA0/PROBES_B.json`, `GA0/PROBES_E.json` |
| GA1 | **PASS**: 19 of 19 rows. Covers add, mul, matmul with frozen a and with frozen b, where, cat, three frozen non-leaf rows, detach view, alias, both flip directions, attach_vjp flips and a checkpoint input frozen after the forward. The 5 ENG8H-F2 frozen rows give the same outcomes on B and E. R-F3 cross-runs fail as expected (old text on E, new text on B) | `GA1_GA3/GA1_GA3_VERDICT.json` |
| GA2 | **PASS**: 6 of 6 rows (cross-thread, lost update, checkpoint forward, checkpoint replay, fresh thread on, no_grad inside a VJP). The callback row passes unchanged | same |
| GA3, CPU part | **PASS**: the nested-checkpoint row passes; every CPU row of the checkpoint and attach_vjp files passes. The 13 GPU rows fail without a device on B and E alike | same |
| GA3, GPU part | staged: `ga3_E` | `GPU_LINES.json` |
| GA4 | **PASS on both lanes** (see the GA4 section below) | `GA4_COMPARE_cpu99.json`, `GA4_COMPARE_cpuempty.json` |
| GA5, GA6 | staged | `GPU_LINES.json` |
| GA7 | **FAIL**: 5 of 6 | `GA7_MUTANTS.json` |
| GA8 | **PASS** after a corrected evaluation (Deviation 4): every entry is in the writable set or is a pre-existing S0 path that nothing touched after 01:42 | `GA8_WRITE_AUDIT.json`, `GA8_VERDICT.json` |

Other receipts:
- `VERDICT_FIXTURES.json`: PASS on 10 of 10 rows (pass, fail, missing receipt and wrong module sha256 rows for GA3 and GA6).
- `NAME_CHECK.txt`: PASS, 28 names, 0 missing.
- The import test passes.

## Mutant table (`GA7_MUTANTS.json`, diffs in `mutants/mA*.diff`)

| Mutant | Named killing row | Outcome | Marker seen |
|---|---|---|---|
| mA1 | `test_frozen_operand_gets_no_gradient[add]` | failed | yes |
| mA2 | `test_checkpoint_inside_graph_gives_inputs_their_gradients` | failed (`a.grad` False) | yes |
| mA3 | `test_gradient_needs_active_edge_and_requires_grad_at_backward[flip_active_then_frozen]` | failed | yes |
| mA4 | `test_no_grad_on_one_thread_leaves_another_thread_recording` | failed | yes |
| mA5 | `test_bwd_r1_review.py::test_host_callback_grad_mode_is_local_and_backward_has_one_lane` | **passed (not killed)** | **no** |
| mA5 (supplementary row) | `test_no_grad_inside_a_vjp_leaves_the_thread_mode_unchanged` | failed | yes |
| mA6 | `test_every_new_thread_starts_with_grad_enabled` | failed | yes |

- mA2 leaves `running_node` pointing at a freed replay node, so its kill path reads a stale pointer, which is undefined behaviour. The child exited 0 and the intended assertion fired.
- mA6 starts the first thread that reads the mode with grad on and every later thread with it off.

## Module sha256
- B: `227d57a567b148a9ba10fbc75dd8de38e98f6fb4a928a9d7011cbee96a4388c3`
- E: `993b2a065afcd1aec84469eb4cca273a8ecc4724aa352e3941339e269d0f3f7c`
- Mutant build directory:
  - control and restored (identical): `aec986aff343f55f6b8c581e47fe06baaab9a58b7181b21bc17e7e15a4155efb`. Its source map equals E's; the module hash differs from E's because it was built at a different path.
  - mA1 `05e25f2370b760f8c989b25f419092f70e5611bcdc45f4fbdbc51abd8306f1c4`
  - mA2 `b054720d4fbf709de9e2c662dbfe51c5576c7244af71b7076a086761bafe9205`
  - mA3 `30f1c40b5199142d7d3b9c03db328be96cdd76b2c6367627479a8025a87da5c3`
  - mA4 `aba35a61e655a3b8d5162ae58368e7ecb5886e3e48e20a234dff4108104704fa`
  - mA5 `61f0a0f90ebaee2e819be6c8d7482b6dd4f880607c227c978ca0942a106ad10a`
  - mA6 `920fd33c6836718f5332b7db5453188582ce4abb43555ed6e44f71adb55e1720`
- tc_signal (built for the Voice line): `d0cbd1996e5a0850d8082bafae524abe648f5dc9bdc095826a8c603510595880`

## EXPECTED_CHANGES.json and GA4
- `EXPECTED_CHANGES.json` was written before the first E run. It registers:
  - the 34 new IDs, with an expected outcome per lane (stand-in rows pass on the CPU lanes and skip on the GPU lane; GPU rows the reverse; the import test passes everywhere);
  - the R-F3 row, expected to pass on both builds (no outcome difference).
- cpu99: B has 7,089 IDs (identical counts to ENG8-M1 r2), E has 7,123. 34 differences, all registered; 0 unexpected; 35 registered outcomes checked, 0 mismatches.
- cpuempty: the same result.

## Staged GPU lines (`GPU_LINES.json`; every dry run exits 78, `gpu_dry/*.json`)
- `ga3_E`: --min 180, timeout 300.
- `ga6_voice`, `ga6_grapa`: --min 180, timeout 470. Each runs children B, E and B again; the B-against-B run shows the run-to-run floor.
- `gpu_B_01..04`, `gpu_E_01..04`: --min 480, timeout 500.
- forge reported the window state as "halted" (budget 0) at dry-run time.
- L125: the lease check is the first statement at `scripts/eng9a_gpu_step.py:16`.
- Risk: GRAPA's attention backward may use atomics. If the B-against-B floor is not bitwise, GA6-GRAPA's bitwise rule cannot pass, and the verdict records it.

## Consumer notice (draft)
- **Voice:**
  - The trained views' and `s_d`'s gradients are expected unchanged (GA6 checks this).
  - Cached frozen weights stop holding `.grad`. `grad.py:276` then sees False instead of a stale True; the check at `:299` reaches the same outcome.
  - Checkpoint replay's mode change stays on the replaying thread, and `grad.py:217` reads it there.
- **GRAPA:** parameter gradients expected unchanged. The loss weights, targets and RoPE tables no longer receive `.grad`.
- **GRM scribe:** the reader LLM's frozen weights stop holding gradient buffers (less memory). The `dB` GEMM is still computed. The student's gradients are unchanged. Not run by this round.
- **All consumers:**
  - `no_grad` and `set_grad_enabled` now act on the calling thread only, and every new thread starts with grad on.
  - The census found no consumer that set the mode from another thread.

## Deviations
1. The first development run used a `--basetemp` whose parent folder did not exist; re-run.
2. The first GA4 compare was piped into `head` (broken pipe after the receipt was written).
3. `eng9a_gates.py rows` had two checks written wrongly: it expected 2 F2 IDs (the file has 5), and it required pass-or-skip on lane 99 for GPU rows. `GA1_GA3_VERDICT.json` re-evaluates against the registered gate text and embeds its evaluator. The script was not edited, because TREE_E's manifest includes it.
4. `eng9a_gates.py ga8` matched pre-existing S0 paths by exact string; corrected by prefix in `GA8_VERDICT.json`.
5. Both suite pairs ran as background processes while I kept working; I checked completion synchronously before using results.
6. The suite outcomes and junit files carry 4 `$HOME` torch traceback paths each, from base tests failing without a GPU. They are unedited; please screen them before publishing.
- **Do not edit `scripts/eng9a_*.py` or the test files before the GPU lines run.** TREE_E's manifest includes them, so a tree rebuild would refuse.

## Files written
- **Worktree, from `git status --porcelain --ignored`:**
  - Modified: `tensor_cuda/src/autograd.cpp`, `tensor_cuda/include/tc/autograd.h`, `tensor_cuda/tests/test_eng8h_host_guard.py`.
  - New tests: `tensor_cuda/tests/test_eng9a_autograd_state.py`, `tensor_cuda/tests/test_eng9a_verdict_import.py`.
  - New scripts (17), `scripts/eng9a_`:
    - `build`, `compare`, `consumer`, `export`, `gates`, `gpu_line`, `gpu_step`, `gpu_verdict`, `host_proof`;
    - `lean`, `lease_side`, `mutants`, `name_check`, `s0a_probe_autograd`, `s0a_run_probes`, `suite`, `tcsig_build`.
  - `artifacts/eng9a/` (54 MB), including `LEDGER.txt`, `COPIED_SCRIPTS.json`, `L58_CENSUS.txt`, `LEAD_RUN_ADDED.json` (tc_signal coverage moves to `ga6_voice`) and `preflight_L01.txt`.
  - `tensor_cuda/build-eng9a/` (422 MB): B, E, mut, mut_modules, tcsig.
- **Scratch left in /tmp** (not deleted): `/tmp/eng9a_mut`, `eng9a_pt`, `eng9a_scratch`, `eng9a_src_B`, `eng9a_src_E`, `eng9a_standin`, `eng9a_tmp`, `eng9a_tree_B`, `eng9a_tree_E`. The GPU lines rebuild the trees if they are missing.

## CHANGELOG entry (tensor_cuda/CHANGELOG.md)
2026-12-21, ENG9-A (order 4ec150d66), commit: to be filled in by the lead.
- **Frozen operands no longer receive gradients (ENG-FROZEN-ACCUM).**
  - `accumulate_grad` adds a gradient only when the edge from the running backward node was active at the forward and the operand still requires grad at backward (R-F1 = B, the same rule traversal uses). The check is made once, centrally, through a thread-local running node that `backward_impl` sets around each closure and restores afterwards, including after a nested checkpoint backward (R-F2).
  - Root seeding is unchanged (R-F4).
  - The ruled assertion in `test_eng8h_host_guard.py:755` flips (R-F3).
- **Grad mode is per calling thread (ENG-GRADMODE-GLOBAL).** Every new OS thread starts with grad on, and the process-wide atomic is removed (R-G1). The VJP-callback override is kept on top (R-G2). There is no Python API change; `no_grad` now acts on the calling thread (R-G3). Checkpoint's forward and replay mode changes are invisible to other threads (R-G4).
- Lean pass on `autograd.cpp` and `autograd.h`: comments removed with a parse-identity check.

## Prior art
- Thread-local grad mode that starts enabled on every thread: PyTorch GradMode (Paszke et al., 2019). I took the semantics; the callback override layered on top is ours.
- Accumulation rule: PyTorch autograd fixes a node's next edges at the forward, and its AccumulateGrad returns early for a leaf that no longer requires grad. Its engine also keeps a thread-local current node. I took the idea; the single central edge-and-requires_grad test at `accumulate_grad` covering all 60 closures is ours. Unverified; the lead should check (search: "PyTorch accumulate_grad.cpp requires_grad return", "PyTorch engine current_evaluating_node thread_local").
- Mutation testing: DeMillo, Lipton and Sayward (1978).
- Barrier-forced thread orderings: ordinary practice. CHESS (Musuvathi et al., 2008) is related and not used; unverified.
- LD_PRELOAD stand-in: this repository's ENG8 work.
- Lean parse check: g++ `-fpreprocessed -E` comment stripping. No other prior art is known to me.

---

## Amendment A1

# ENG9-A Amendment A1 report: GA7 now passes 6 of 6; host proof, lease side and clean export all pass

GA7 passes under A1-1, re-scored from the round-1 mutant runs without re-running any mutant. All three receipts the stop cut off are now written and pass. Product, test files and `scripts/eng9a_*.py` are unchanged since round 1 (the sha256 values match).

## GA7 under A1 (`artifacts/eng9a/GA7_A1_VERDICT.json`, evaluator embedded)
`GA7_MUTANTS.json` is unchanged; its sha256 is recorded in `a1/GA7_MUTANTS.sha256` and was checked before scoring.

| Mutant | Killing row | Outcome | Marker in the row record |
|---|---|---|---|
| mA1 | `test_eng9a_autograd_state.py::test_frozen_operand_gets_no_gradient[add]` | failed | `ENG9A_MUTANT_LINE mA1` |
| mA2 | `test_eng9a_autograd_state.py::test_checkpoint_inside_graph_gives_inputs_their_gradients` | failed | `ENG9A_MUTANT_LINE mA2` |
| mA3 | `test_eng9a_autograd_state.py::test_gradient_needs_active_edge_and_requires_grad_at_backward[flip_active_then_frozen]` | failed | `ENG9A_MUTANT_LINE mA3` |
| mA4 | `test_eng9a_autograd_state.py::test_no_grad_on_one_thread_leaves_another_thread_recording` | failed | `ENG9A_MUTANT_LINE mA4` |
| mA5 (A1-1) | `test_eng9a_autograd_state.py::test_no_grad_inside_a_vjp_leaves_the_thread_mode_unchanged` | failed | `ENG9A_MUTANT_LINE mA5` |
| mA6 | `test_eng9a_autograd_state.py::test_every_new_thread_starts_with_grad_enabled` | failed | `ENG9A_MUTANT_LINE mA6` |

- Each mutant's module sha256 matches its build receipt.
- mA5's round-1 row (`test_bwd_r1_review.py::test_host_callback_grad_mode_is_local_and_backward_has_one_lane`) is now a GA2 must-pass-unchanged row. It passes on E (`GA1_GA3/GA1_GA3.json`, `callback_E`).

## The three receipts

**`HOST_PROOF.json`: PASS** (graded in `HOST_PROOF_VERDICT.json`). This is a CPU run under the stand-in, so it shows only which gradients exist, never their values.
- **GRAPA**, production `MLAConfig200`, batch 2 × 256:
  - On E: exit 0 in 13.4 s; 338 of 338 parameters have `.grad`; 0 of the 4 frozen operands (loss weights, targets, RoPE tables) have `.grad`.
  - On B: exit 0 in 12.1 s; 2 of 4 frozen operands have `.grad`, which is the old behaviour.
- **Voice**, E and B: both stop at the first unmet need, `RuntimeError: __dlpack__: cudaPointerGetAttributes failed ...` at `tc_signal/_norms.py:125`. The stand-in does not provide that call.
  - So the CPU host cannot time the Voice line. `ga6_voice` keeps its staged budget (`--min 180`, timeout 470).
- The array-comparison fixtures (equal, one element different, dtype different, constant array) pass.

**`LEASE_SIDE.json`: PASS** (`LEASE_SIDE_VERDICT.json`).
- All 11 staged lines ran from their sealed argv under bwrap with no NVIDIA device nodes. Each exited 0 and wrote its `RESULT.json`.
- Module sha256 values match the receipts, and no file landed in the sealed folders.
- The GA6 children fail without a device, as expected. Each suite line stopped at its 200 s budget.
- **One problem in a staged line:**
  - `ga3_E`'s Build B reference arm exits 4 with no outcomes, because the step names `test_eng9a_autograd_state.py`, which tree B does not contain.
  - GA3's verdict reads only the Build E arm, so it is unaffected; the B reference will just be empty.
- **Possible shortfall:**
  - On the CPU host, each 200 s suite part covered about 1,900 IDs of roughly 7,100.
  - If the GPU lane is no faster, the 4 staged parts per build may not finish either series (gpu_B, gpu_E), and more parts would be needed.

**`GA4_CLEAN_EXPORT.json`: PASS.**
- A fresh `git archive` of HEAD 25f15716f, plus the round's 22 modified and new files (the content the lead's commit will hold), plus Build E's module.
- Three files run on lanes 99 and empty, both in the export and in the worktree: `test_eng9a_autograd_state.py`, `test_eng9a_verdict_import.py` and `test_eng8h_host_guard.py`.
- All four runs: 96 passed, 10 skipped, 0 per-ID differences.
- **Inputs beyond the test files:** `tensor_cuda/tests/support/eng8h_fakert.c` and `scripts/eng8h_gh0_lint.py`. Both are tracked and in the archive.
- **Built input:** Build E's module only.
- **Skip-when-absent conditions:** `test_eng9a_autograd_state.py:273` (stand-in fixture: needs a hidden GPU, a C compiler and the CUDA headers) and `:392` (GPU-lane rows skip when the GPU is hidden).

## Deviations
5. `scripts/eng9a_host_proof.py` took the last stderr line, tc_signal's at-exit message, as the first unmet need. `HOST_PROOF_VERDICT.json` re-reads it from the traceback's exception line. The script was not edited.
6. Lease-side batch 2 (16 min) outlived the tool's 600 s foreground cap, and the harness moved it to the background. I waited on its PID synchronously before going on, and ran the last two lines one per call.
- The lease side left three empty mount-point folders: `artifacts/eng9a/gpu/`, `artifacts/eng9a/suite/gpu_B/` and `gpu_E/`. The lines' write-once preflight checks only `gpu/<line>/`, so these do not block the GPU lines.
- Write audit: `git status --porcelain --ignored` gives 104 entries, none outside the writable set or the pre-existing S0 paths (`a1/GIT_STATUS_IGNORED_A1.txt`).

## Files written since the round-1 report
All under `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0y/artifacts/eng9a/`:
- `GA7_A1_VERDICT.json`
- `HOST_PROOF.json`, `HOST_PROOF_VERDICT.json`
- `LEASE_SIDE.json`, `LEASE_SIDE_VERDICT.json`
- `GA4_CLEAN_EXPORT.json`
- `a1/ga7_a1_verdict.py`, `a1/host_proof_verdict.py`, `a1/lease_side_verdict.py`, `a1/clean_export.py`
- `a1/GA7_MUTANTS.sha256`, `a1/GIT_STATUS_IGNORED_A1.txt`
- `LEDGER.txt` (A1 entries appended)
- the three empty mount-point folders above

New scratch in /tmp: `/tmp/eng9a_clean_E`, `/tmp/eng9a_clean_pkg`, `/tmp/eng9a_gpu`, plus additions under `/tmp/eng9a_tmp` and `/tmp/eng9a_pt`. Nothing was deleted.

## Prior art
These evaluators re-read receipts and compare per-ID outcomes; no prior art known to me. The product's prior art is unchanged from the round-1 report.
