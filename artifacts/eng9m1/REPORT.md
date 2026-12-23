# ENG9-M1 report

**My part passes: M0 to M5 and M7 pass, and M6's 16 forge lines are staged and dry-run clean.** M4 found 0 unexpected differences, class R is empty and class M is empty. The check itself stays open until your M6 GPU lines pass.

- I used no GPU, made no git writes, changed no product or test file, and deleted nothing.
- **Decide before running `gf8_voice_P`:** I run child P with tc_signal SF and child B with the pre-ENG9 tc_signal. ENG9C-F1 used one tc_signal module for both children (deviation 3).
- Worktree: `/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9c`. Paths below are relative to it unless absolute.

## M0, premises: PASS
Receipt: `artifacts/eng9m1/M0_PREMISES.json`, sha256 `bbed201d…`
- **HEAD** is `082305f430814ff55fc473d43fa47752dfe7074b` and the assembly is `a587cbb9806f16d9f94ddbabb054b425037758b4`. Only `orders/` differs between them, and the tracked status was empty.
- **Production main** is `6f23891f7c0fa734ffacfce1840efa26691f5a11`. It has not moved and is an ancestor of all three lanes.
- **Ownership map:** 20 files, 7 A+C and 13 B, equal to the order's map.
- **Reuse proofs:** all exit 0 (E, SF and D sources, plus SF sources `bbb556f72` = `a587cbb98`). Both L167 commands print nothing.
- **Modules against their build records:** all equal.

| Module | sha256 |
|---|---|
| E | `2c362061f9928f070d45136a2a498d1cd52f77b503baef9b10da823ecefffa7a` |
| SF | `b8f395878d7474ddeedc5bf79a64f7450ec31b4e5d0a55096453bd788fe14c09` |
| D | `712f7e11f87329f09abd3372d8d93e95a9c95dc3c09e37d8799d7e417062ac15` |
| B | `6220d493c508026509a9f45ba9b26cc8dc75bebd1e8a6459e5eb17ce5e86556b` |
| TCSIG (pre-ENG9 tc_signal) | `e258e7855c647ace1bb598c12523b58c31ad65cf820339a5651b58001d31c8e3` |

## M1, Build P: PASS
- **Module:** `tensor_cuda/build-eng9m1/P/module/`, sha256 **`bf2318ae6234c2f504d898b19460ea54c5513944236ee1ccdcba399e3b43f4fc`**.
- **Record:** `artifacts/eng9m1/build/BUILD_P.json`, sha256 `8b44de50…`, with 49 sources (map sha256 `6f4b58e9…`).
- **Source proof:** `artifacts/eng9m1/build/SOURCE_PROOF.json`, sha256 `b012f7d7…`.
  - 50 of 50 git blobs equal the export's files, with no extra files.
  - The CMake cache has no key that differs from Build D's.
  - Against D, only `gemm_apa.cu` and `nn.py` changed, which are ENG9-B's files.

## M2, suite tools
`artifacts/eng9m1/COPIED_SCRIPTS.json` (sha256 `97b3ca47…`) lists every changed line by file:line, with each change marked `literal` or `adaptation`.

**Normaliser rule** (`scripts/eng9m1_compare.py:19-21`):

| Pair | Failures compared | Message differences before | After |
|---|---|---|---|
| `gpu_C` / `gpu_D` | 113 | 1 | **0** |
| `cpu99_C` / `cpu99_D` | 2,451 | 0 | 0 |
| `cpuempty_C` / `cpuempty_D` | 2,247 | 0 | 0 |

Receipts are in `artifacts/eng9m1/rule_check/`.

## M3, expectation rule
- **Rule:** `EXPECTED_RULE.json`, sha256 `68aebd36…`, written 14:33:10Z. The first BF run started 14:34:39Z.
- **CPU tables:** written 15:01:14Z and 15:01:15Z. The first P run started 15:01:15Z, and each table records that no P series existed.
- **Classifier:** `scripts/eng9m1_classify.py`, sha256 `625e045d…`, unchanged since before the first run.

| Rule | cpu99 | cpuempty |
|---|---|---|
| E1 (A+C files, from D) | 288: 269 passed, 19 skipped | the same |
| E2 (B files, from BF) | 171: 142 passed, 29 failed | the same |
| E3, D and BF agree | 6,935: 3,310 passed, 1,207 skipped, 2,418 failed | 6,935: 3,623 passed, 1,098 skipped, 2,214 failed |
| **E3 split cases** | **0** | **0** |
| **E4 / class R** | **0** | **0** |
| E5 (tcs) | 447: 170 passed, 277 skipped | the same |

With no split cases there are no record sources to list. The gpu lane's table waits for `gpu_BF`.

## M4, CPU suites: PASS
Receipt: `artifacts/eng9m1/M4_CPU_CLASSIFY.json`, sha256 `29905e1c…`. A re-run was byte-identical.

```
lane cpu99 core PASS ids 7394 matched {'E3 agree': 6935, 'E2': 171, 'E1': 288} unexpected 0 class R 0 class M 0 of 2447 collection equal True
lane cpu99 tcs PASS ids 447 matched {'E5': 447} unexpected 0 class R 0 class M 0 of 0 collection equal True
lane cpuempty core PASS ids 7394 matched {'E3 agree': 6935, 'E2': 171, 'E1': 288} unexpected 0 class R 0 class M 0 of 2243 collection equal True
lane cpuempty tcs PASS ids 447 matched {'E5': 447} unexpected 0 class R 0 class M 0 of 0 collection equal True
verdict PASS
```

All series are complete, and no test wrote into its tree. The only collection error is `test_selector_accuracy.py`, as in D and BF.

| Series | sha256 of `outcomes.json` |
|---|---|
| `cpu99_BF`, `cpu99tcs_BF` | `4d410b1a…`, `74c2c709…` |
| `cpuempty_BF`, `cpuemptytcs_BF` | `6b3d5b11…`, `07536e4e…` |
| `cpu99_P`, `cpu99tcs_P` | `cd92359f…`, `f422f0c1…` |
| `cpuempty_P`, `cpuemptytcs_P` | `c63117f6…`, `2783b45e…` |

**Plain compares** (`M4_PLAIN_COMPARE_*.json`), the same in both lanes:
- **BF against P, core:** 7,178 and 7,394 IDs. The 216 differences are all IDs that exist only in P, in ENG9-A and ENG9-C test files (200 passed, 16 skipped). No failure message differs.
- **BF against P, tcs:** 0 differences.
- **D against P** (extra, for your reading): 97 differences, all in B-owned files. 93 are new and pass. The other 4 are the SP4G registration tests that SP4G-PIN2 (`77203eeec`) moved to the lab; they failed on D.

## M5, clean export: PASS
Receipt: `artifacts/eng9m1/CLEAN_EXPORT.json`, sha256 `f620c113…`. Both trees have an empty overlay.

P skips 19 IDs per lane in the lane-owned files and BF skips 3. The only reason is "GPU-lane row: needs a visible GPU", from these `skipif` lines in `tensor_cuda/tests/`:

| Source line | IDs per lane |
|---|---|
| `test_eng8h_host_guard.py:786` | 2 (also on BF) |
| `test_eng8h_host_guard.py:887` | 1 (also on BF) |
| `test_eng9a_autograd_state.py:392` | 7 |
| `test_eng9a_f1_snapshot.py:223` | 6 |
| `test_eng9c_saved_revision.py:451` | 2 |
| `test_eng9c_saved_revision.py:468` | 1 |

## M6, GPU lines: staged
Receipt: `artifacts/eng9m1/GPU_LINES.json`, sha256 `0f29f871…`. The status at 14:27Z was `halted`, window end 2026-12-25T05:00Z.

**Run order.** Each forge line runs as `python3 -B -P scripts/eng9m1_gpu_line.py run <line>`, with `CUDA_VISIBLE_DEVICES` unset; the classifier fails the gpu lane otherwise.
1. `gpu_BF_01` to `gpu_BF_05`.
2. The `expect_gpu` step: `CUDA_VISIBLE_DEVICES=99 python3 -B -P scripts/eng9m1_classify.py expect gpu`. The `gpu_P` lines refuse to start without its table.
3. `gpu_P_01` to `gpu_P_05`.
4. `tcs_P_01` to `tcs_P_03`.
5. `gf1_values_P`, `gf8_voice_P`, `gf8_grapa_P`.
6. `CUDA_VISIBLE_DEVICES=99 python3 -B -P scripts/eng9m1_gpu_verdict.py`.

**Budgets and dry runs**

| Lines | `--min` | Timeout | Dry-run exit |
|---|---|---|---|
| 13 suite and tcs lines | 480 | 500 s | 78 each |
| `gf1_values_P` | 180 | 300 s | 78 |
| `gf8_voice_P`, `gf8_grapa_P` | 180 | 470 s | 78 each |

**File:line answers**
- **Lease check, first statement of every line:** `scripts/eng9m1_gpu_step.py:3-5`.
- **Module sha256 before any engine import:**
  - suite lines: `scripts/eng9m1_gpu_step.py:161` (check at `:36-41`), then both modules again at `scripts/eng9m1_suite.py:134-135`, ahead of the import at `:271`;
  - tcs lines: `scripts/eng9m1_gpu_step_tcs.py:40` (check at `:32`);
  - `gf1` and `gf8` lines: `scripts/eng9m1_gpu_step.py:63` and `:125`, with tc_signal at `:128`.

**CPU proofs**
- **`LEASE_SIDE.json`** (`a0ed7c33…`): 16 of 16 exit 0 with a `RESULT.json`. With no device, the consumer children of both `gf8` lines exit 1 there on P and B alike, as expected.
- **`HOST_PROOF.json`** (`7a7e49bf…`) and **`HOST_PROOF_VERDICT.json`** (`d08247f6…`): PASS.
  - The classifier gave the wanted verdict on 9 constructed series.
  - Voice stops at `cudaPointerGetAttributes` on both P and B, so only the GPU line covers it.
- **`VERDICT_FIXTURES.json`** (`f006de76…`): PASS, 18 rows.

## M7, writes: PASS
Receipt: `artifacts/eng9m1/M7_WRITE_AUDIT.json`, sha256 `543c2775…`. There are 205 new status rows, 0 outside the writable set and 0 tracked changes.

## Deviations
1. **The copies are not literals only.** The source tools could not serve these arms without small code changes:
   - module paths for E and SF, which live in the eng9b worktree;
   - the suite tool's lane and group arguments, and the two-letter arm name;
   - ENG9C-F1's `gf4` code left out, because that line is not staged;
   - the GPU suite lanes read by the classifier.
2. **ENG9-B's L58 file exclusion is switched off** (`scripts/eng9m1_suite.py:274`). It would have skipped files that E1 needs and part of the tcs group. The tc_signal tests that touch the variable only set it empty or stub the loader.
3. **`gf8_voice_P` uses each arm's own tc_signal**, following the order's definition of arm P. Copying D's setup would have paired P's Python files with the old module. A mismatch could therefore come from the engine or from tc_signal.
4. **Arm B has its own suite tree**, `/mnt/ForgeRealm/tmp/eng9m1_tree_B`, used only by the `gf1` and `gf8` lines.
5. **tcs lines run ENG9B-F1's step logic**, called after the lease check. ENG9-C's step sets `NVIDIA_TF32_OVERRIDE`, which a tc_signal test forbids.
6. **Long steps ran detached** while I waited in the foreground, because a tool call stops at 10 minutes. One wait was moved to the background by the harness; it was only a wait.
7. **Helper scripts** for M0, M1, M3, M5 and M7 are in `artifacts/eng9m1/helpers/`, not in `scripts/`.
8. **`GPU_LINES.json` gained a `proofs` block** after staging. The commands are unchanged.

## Prior art
- **Classifier:** a keyed diff of two outcome maps (ENG8-M1, this repo). "Take a change made on one side, flag one made on both" is three-way merge (diff3, Randy Smith, 1988). Unverified, lead to check: "diff3 three-way merge".
- **Source proof:** git's blob hash. **Lease side:** bubblewrap namespaces, as in ENG9-C.
- No other prior art known to me.

## New files
122 files, 92 MB. Every path, size and sha256 is in `M7_WRITE_AUDIT.json`; the audit file itself is not counted.

- **`scripts/eng9m1_*.py`** (bytes): build 5,935; classify 11,403; compare 4,769; gpu_child 4,852; gpu_line 10,522; gpu_step 8,200; gpu_step_tcs 3,216; gpu_verdict 13,645; host_proof 12,888; lease_side 4,344; suite 15,535.
- **`artifacts/eng9m1/`:**
  - the receipts named above; the largest are the two CPU `EXPECTED_*.json` at 1.56 MB each;
  - `INSTRUMENTS.log` (1,578 bytes);
  - `build/`, `helpers/`, `rule_check/` and `gpu_dry/`;
  - `suite/`: three `TREE_*.json` of about 1.5 MB each, and eight series.
- **Contain a home path, hold back or screen (16 files):**
  - in each of `suite/cpu99_BF`, `cpu99_P`, `cpuempty_BF` and `cpuempty_P`: `outcomes.json` (2.9 to 3.1 MB), `part_1/outcomes.json` (2.3 to 2.5 MB) and `part_1/junit.xml` (6.4 to 7.1 MB);
  - `logs/eng9m1_suite_{cpu99,cpuempty}_{BF,P}.log` (4.8 to 5.2 MB each).
- **Not for commit:** `tensor_cuda/build-eng9m1/` (47 MB).
- **Scratch left, about 2.9 GB:** `/mnt/ForgeRealm/tmp/eng9m1_*`. Keep `eng9m1_tree_P`, `eng9m1_tree_BF` and `eng9m1_tree_B` for the GPU lines.