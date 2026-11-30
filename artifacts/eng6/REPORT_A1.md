# ENG6 Amendment 1: report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message. Lead notes are at the end.

**Verdict: the six G3 lines are re-staged, but A1.2's "change nothing else in the row" could not be held as written.** Wrapping the edit in `tc.no_grad()` is necessary but not enough. `write_rows` cannot write an int64 tensor on any device, so the row would still have died before the backward. I changed how the row writes the index, recorded it as repair 1 of 3 under L56(b), and it is listed under Deviations below. The lead may rule otherwise.

Everything else in the amendment is done:
- The CPU run shows the edit reaches the saved index: Build E refuses with E3's exact message, while Build B and m09 return.
- m09 is registered, built, and differs from Build E only at kernels.cu:5817.
- `g3r_E`, `g3r_B`, `g3r_m05`, `g3r_m06`, `g3r_m07` and `g3r_m09` are staged, and each dry run exits 78.
- The verdict self-test passes 58 of 58.
- No GPU use, no engine change, no git writes, nothing deleted.

## The second blocker
- `write_rows` (kernels.cu:8619-8631) sends every non-uint8 dtype through `DISPATCH_FLOAT`. That macro (kernels.cu:644-650) refuses anything other than float32, float16 or bfloat16 with `op supports float32/float16/bfloat16 only`. So on CUDA, an int64 `idx` is refused even under no_grad.
- On host tensors `write_rows` refuses earlier, at kernels.cu:8609-8610, measured in `CPU_E3_A1.json`:
  `RuntimeError: write_rows: CUDA tensors required (operand 0 buf [17, 1] int64 on cpu, operand 1 src [1, 1] int64 on cpu)`
- **Evidence class:** the int64 refusal on CUDA is a code reading, not a measurement. The staged row records `write_rows`'s outcome on the device, so the lead's run will confirm or refute it.

## A1.2: the diff and the CPU result
**Step script diff** (`scripts/eng6_gpu_step.py`, in the `g3_backward` child):
```
-        C.write_rows(idx, C.tensor(np.array([[args["value"]]], np.int64), "cuda", False), args["pos"])
+        with tc.no_grad():
+            out["edit"] = edit_index(C, idx, args["pos"], args["value"])
```
`edit_index` is in `scripts/eng6_gpu_verdict.py`, so it can be driven on CPU. It works like this:
1. It tries `write_rows` first and records the outcome.
2. If that raises, it writes 8 bytes at `idx.data_ptr() + 8*pos`. On CUDA that is a `cudaMemcpy` host-to-device; its return code is checked and a non-zero code raises. On the host it is a `memmove`.
3. It then calls `idx.mark_modified()`.
4. It records `grad_enabled`, the value read back, and the revision.

The engine's own docstring sanctions this kind of write ("Call after an external (non-TensorCUDA) in-place write, e.g. through DLPack or data_ptr()").

Nothing else in the row changed: same `w` (float32, `requires_grad`), same `idx` (int64 [17, 1]), same seed, position 8 and value 1050, then `y.sum().backward()` with grad mode on.

Other changes in the step script:
- the `ARM`/`PKG` tables gain m09;
- a `g3r` line runs the same rows as `g3`;
- every STEP.json now records `scripts_sha256`.

**CPU result** (`artifacts/eng6/CPU_E3_A1.json`, sha `8165a0a5…`, `CUDA_VISIBLE_DEVICES` empty):
- Operands: `w` is float32 [50, 0] with `requires_grad`. Row 0 is used because a host forward with row 8 launches the gather and fails, measured: `CUDA error at embedding_fwd: no CUDA-capable device is detected`. `idx` is int64 [17, 1].
- On every build, `write_rows` with grad on gives `write_rows: in-place op is inference-only`, which reproduces the g3 fault.
- Edit at position 8 to 1050 under no_grad, then the backward:
  - **E:** `RuntimeError: embedding backward: index out of range at position 8 (flat): value 1050; weight has 50 rows, so indices must be in [0, 50)`. The edit record shows `grad_enabled: false`, `value_after: 1050`, `revision_after: 1`.
  - **B:** returns; the gradient is [50, 0].
  - **m09:** returns, and prints `ENG6_MUTANT_LINE m09`.
- Unedited control: returns on all three builds.

The saved index aliases the caller's storage: `ops.cpp:1406` sets `idx_nd = idx.data()`, which shares the `shared_ptr<Storage>` (core.h:115). It is read at kernels.cu:5817, which calls `embedding_check_indices`; on the host that check loops at :5767-5771.

## A1.3: m09
- Registered in `MUTANTS.json` at 21:20:47 UTC, before the build. Expected failing rule: `backward_refused`. The earlier entries are byte-identical.
- Built 21:21-21:26 in its own scope (MemoryMax=12G, OOMPolicy=continue, CPUWeight=50, nice 19) with MemAvailable at 28.9 GB. Module `667f7db98a90fd675ed0219c80822200a750b3442949f76fdd6aa1f068fed0fe`.
- The source maps of `BUILD_m09` and `BUILD_E` differ only in `tensor_cuda/src/kernels.cu`. `mutants/m09_source_A1.diff`:
```
@@ -5814,7 +5814,7 @@
   int64_t V = weight_shape[0];
   int64_t row = embedding_row(weight_shape);
   int64_t nidx = idx.numel();
-  embedding_check_indices(idx, V, "embedding backward");
+  fprintf(stderr, "ENG6_MUTANT_LINE m09\n");
```
- The forward check at kernels.cu:5798 is untouched.
- `MUTANT_RESULTS.json` gains an m09 row marked STAGED; the earlier rows are byte-identical.

## A1.4: dry runs and self-test
`GPU_LINES_A1.json` (sha `a7bc977c…`) records the three script hashes:

| Script | sha256 |
|---|---|
| step | `cf7e53cd…` |
| verdict | `bdbc3b97…` |
| line | `a6e7d433…` |

The runner (`python3 -B -P scripts/eng6_gpu_line.py run g3r_<arm>`) refuses before the lease with exit 4 if any script hash differs. I drove that check with forge stubbed out (`gpu_dry/RUN_SHA_CHECK_A1.json`): a mismatch gives rc 4 and creates no line directory; matching hashes reach the forge call.

Every line is `forge-gpu-run --min 60 --max 540 --label eng6-g3r_<arm> -- timeout 420s python3 -B -P scripts/eng6_gpu_step.py g3r_<arm>`. The old g3 lines took 13-22 s. The lease check is at step script line 2, unchanged.

| Line | Module sha256 | Dry-run exit | Expected |
|---|---|---|---|
| g3r_E | 6990a042… | 78 | PASS on all six rules; the backward names position 8 and value 1050 |
| g3r_B | a02d7474… | 78 | RECORDED |
| g3r_m05 | f27aa25b… | 78 | KILLED by idx_refused |
| g3r_m06 | 3a6d8a67… | 78 | KILLED by free_counted |
| g3r_m07 | 2def8104… | 78 | KILLED by later_entry_clean |
| g3r_m09 | 667f7db9… | 78 | KILLED by backward_refused, and only if the backward row printed m09's marker; otherwise the verdict is NOT_REACHED (the L16 exclusion) |

- **Kill rules:** `m09: backward_refused` is added. The other rules are unchanged.
- **Old receipts:** the five recorded g3 STEP.json files, re-judged with the A1 code, give the recorded verdicts and identical rules (`gpu_dry/REJUDGE_OLD_G3_A1.json`).
- **Self-test (L48):** `selftest True 58 / 58` (`gpu_dry/VERDICT_SELFTEST_A1.json`). The 43 earlier steps are unchanged. The new steps are:
  - 12 g3r/m09 verdict cases, including an m09 kill where the unchecked scatter raises a CUDA error after the marker, NOT_REACHED when the child dies, a wrong value, and the forward's message;
  - 3 steps driving `edit_index` and the backward on host tensors.

## A1.5: consumer census (`artifacts/eng6/CENSUS_A1.json`)

| Consumer | Touched? | Re-run? |
|---|---|---|
| g2_B, g2_E (G2 PASS) | Only the `scripts_sha256` field and one extra import in the child; the g2 code is unchanged | no |
| g3_E/B/m05/m06/m07 | Yes: g3_backward changed; re-judged verdicts unchanged; superseded for G3 by g3r, receipts kept | no |
| g3r_* | Yes (the subject of this amendment) | staged |
| g4_B/E_01..10 (G4 GPU PASS) | Only the `scripts_sha256` field; eng6_suite and eng6_g4_compare unchanged | no |
| g7 (REPORTED) | Only the field and the import; g7 code unchanged | no |
| `stage()` / GPU_LINES.json | LINES gained the g3r entries; `stage()` refuses because GPU_LINES.json exists; the file is unchanged | no |
| `run()` | Only g3r lines get the script-hash check | — |
| g2compare | no | no |
| eng6_mutants.py / MUTANTS.json | m09 appended | only `build m09` |
| test_eng6_operand_contracts.py, the production suite, the engine sources | no (tree vs BUILD_E: 0 differences) | no |

## Deviations
1. **A1.2 "change nothing else in the row" not held:** the way the row writes the index changed, because `write_rows` cannot write int64 (see above). This is script repair 1 of 3 under L56(b).
2. **L56(a) tooling slips:**
   - A stray `grep -M…` of mine waited on stdin; I stopped it (my own process).
   - A `tail --pid` waiter matched its own shell through pgrep; the build had already finished.
3. **Two dry runs per line:** after staging I added a prior-art line to the verdict docstring. The first staging set and the receipts taken before that edit were moved to `artifacts/eng6/superseded_A1/` and re-taken on the final scripts. Each g3r line was dry-run twice, exiting 78 both times. The re-taken CPU_E3, self-test and re-judge receipts are byte-identical to the earlier ones.
4. **Scratch left in place:** /tmp/eng6_a1, /tmp/eng6_src_m09_backward_check_skipped, /tmp/eng6_tmp.

## Prior art
- **The edit:** the engine's own data_ptr / mark_modified contract for external writes. PyTorch's saved-tensor version counter would refuse this kind of edit instead; here the edit goes through and E3's re-check refuses it.
- **E3:** PyTorch's embedding index check, as cited in the base report.
- **m09:** mutation testing (DeMillo, Lipton and Sayward, 1978).
- **The reach marker:** the reachability condition of mutation analysis (the RIP model, Offutt and others). Unverified; lead to check with "RIP model mutation reachability infection propagation".
- **CPU check script:** no prior art known to me beyond the version counter above.
- **Where the citations are:** the verdict and CPU-check docstrings, and the ledger.

## CHANGELOG entry (tensor_cuda/CHANGELOG.md)
```
## 2026-11-30 — ENG6 A1 (orders/ENG6_A1_G3_BACKWARD_ROW.md), commit:
- No engine change. G3's backward row edits idx under tc.no_grad() after the forward, through an 8-byte data_ptr write
  plus mark_modified (write_rows refuses int64: DISPATCH_FLOAT), then runs the backward with grad on (A1.2).
- Mutant m09_backward_check_skipped: Build E without E3's backward index check (kernels.cu embedding_backward); killed
  by G3 rule backward_refused only when the backward row reached the mutated line (A1.3).
- G3 re-staged as g3r_E/B/m05/m06/m07/m09 on one script version (runner refuses on a script hash change) (A1.4).
```

## Files written
All paths are under the ENG6 worktree. I used no `.py` names that clash with the standard library, and every script runs as `python3 -B -P`.
- **Scripts:**
  - `scripts/eng6_gpu_step.py`, `scripts/eng6_gpu_verdict.py`, `scripts/eng6_gpu_line.py` (modified)
  - `scripts/eng6_a1_cpu_e3.py` (new)
- **Receipts in `artifacts/eng6/`:**
  - `MUTANTS.json`, `MUTANT_RESULTS.json` (appended)
  - `CPU_E3_A1.json`, `GPU_LINES_A1.json`, `CENSUS_A1.json`
  - `scripts_A1.diff` (sha `4095ffc2…`), `mutants/m09_source_A1.diff`, `preflight_L01_A1.txt`
  - `gpu_dry/g3r_{E,B,m05,m06,m07,m09}.json`, `gpu_dry/VERDICT_SELFTEST_A1.json`, `gpu_dry/REJUDGE_OLD_G3_A1.json`, `gpu_dry/RUN_SHA_CHECK_A1.json`
  - `build/BUILD_m09_backward_check_skipped.json` and its build logs, `build/build_receipts.json` (appended)
  - `LEDGER.md` (A1 section appended), `superseded_A1/`
- **Build:** `tensor_cuda/build-eng6/m09_backward_check_skipped/`
- **Log:** `logs/eng6_build_m09_A1.log`

## Lead notes (2026-11-30)

- **Verified on disk by the lead:**
  - `DISPATCH_FLOAT` (kernels.cu:644-650) and `write_rows` (kernels.cu:8605-8632) refuse int64 as stated.
  - m09's source diff is the single E3 line.
  - The verdict self-test re-run gives `selftest True 58 / 58` with Build E's package and `--edit-index`. The lead's
    first re-run omitted those arguments and gave 46 / 46: a lead tooling slip.
  - The CPU E3 check re-run gives E3's exact message on E, a return on B, and a return with m09's marker on m09.
- **Ruling on deviation 1:** accepted. The amendment's intent was a row that reaches E3 with an edited index after the
  forward. The data_ptr write plus `mark_modified` is the engine's documented route for external writes, and it is the
  route E3 exists to catch.
- **Lead fault:** the amendment assumed `write_rows` could write an int64 index under `no_grad`, without checking its
  dtype dispatch.
