# ENG6-F1 Amendment 1 report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message. Lead notes are at the end.

**Verdict: my part passes.** G1 on EF2: 109 of 109 pass. m14 is killed by exactly its two registered rows. The suite subset gives the same outcome for every test ID on Build B and EF2. EF2's module is **not** byte-identical to EF1's; the native source is the same, and the reason is under "Module comparison" below.

**Three things need your action or ruling:**
- **The fix is not yet in the worktree file (deviation 1).** I did not edit the worktree's `tensor_cuda/tensor_cuda/__init__.py`. Your queued g4f lines run `scripts/eng6_suite.py`. It copies B's or EF1's engine into the worktree and imports the worktree package (`:29-31`, `install()`), then checks every file in that tree, `__init__.py` included, against `BUILD_EF1.json` (`l128_check`). Editing the file now would change what those lines test and make their check fail. The fix lives in EF2's tree, its package and `artifacts/eng6/source_F1A1.diff`. Apply it after the g4f lines finish. `git apply --check` is clean. After applying, the worktree module is still EF1's, so install EF2's module too if you want EF2's exact binary there.
- **EF2's module differs from EF1's.** It needs your acceptance of the explanation below.
- **The suite runner after the merge.** `eng6_suite.py` still restores EF1 and checks against EF1's receipt. Once the diff is applied, that tree check will report `__init__.py` as different. The runner is locked by the F1 lines, so I did not touch it.

## Diff (`artifacts/eng6/source_F1A1.diff`, sha256 6a0c3570…)
```
 def embedding(weight, idx):
     if not isinstance(idx, Tensor):
-        idx = _C.tensor(np.ascontiguousarray(np.asarray(idx, dtype=np.int64)), "cuda", False)
+        host = np.ascontiguousarray(np.asarray(idx, dtype=np.int64))
+        if isinstance(weight, Tensor):  # ENG6-F1-A1 (ENG6R-F11); prior art: ENG2-A2's check-before-allocate order
+            if len(weight.shape) == 0:
+                raise RuntimeError("embedding: weight must have rank >= 1 (got a rank-0 tensor)")
+            if weight.shape[0] == 0 and host.size > 0:
+                raise RuntimeError(f"embedding: weight has 0 rows (V = 0), so each of idx's {host.size} indices "
+                                   "is out of range")
+        idx = _C.tensor(host, "cuda", False)
     return _C.embedding(weight, idx)
```
- The finished file is `tensor_cuda/build-eng6/EF2/pkg/tensor_cuda/__init__.py`, sha256 92b9f611….
- A Tensor index takes the native path unchanged.
- A non-Tensor weight is also left to the native path, which keeps its existing error.
- The messages are byte-equal to the native ones. On EF2, `e01` (native) and `f11_weight_rank0_list` (wrapper) give the same string.

**Harness changes:**
- `scripts/eng6_rows.py`: three F11 rows added.
- `tensor_cuda/tests/test_eng6_operand_contracts.py`: Build B's record path is now `g1/B_cpu_probe_F1A1.json`.
- New: `scripts/eng6_f1a1.py`.
- No production test was edited.

## Module comparison (A1.3)
- **EF1:** `1962b8cba4d86607ee2021db852b07433cd9700d627ed74ca043a5a8790559a0`
- **EF2:** `6a9f32e33a466df208065874f53044bbad794a25622bbd0abfcef105e1b11b84`
- Both are 18,606,368 bytes; `byte_identical: false`, first differing offset 208 (`build/MODULE_COMPARE_F1A1.json`).
- The only source file that differs between the two receipts is `tensor_cuda/tensor_cuda/__init__.py`, which is not compiled.

**Why they differ** (`build/MODULE_DIFF_ANALYSIS_F1A1.json`):
- nvcc gives each compilation unit an id of the form `_<hash>_<len>_<file>_cu_<hash>[_<pid>]`. Examples: kernels.cu is `_b9ac3187_…` in EF1 and `_9659a856_…` in EF2. paint_raster.cu's id carries a process id: 2775902 in EF1, 2955312 in EF2. So two builds of the same source cannot match byte for byte.
- These ids sit in device function names, registration strings and the compressed fatbins. `__nv_relfatbin` is 0x20 bytes longer in EF2, so every later section moves by 0x20.
- The 22 `.text` bytes that differ are 32-bit RIP-relative displacements, each 0x20 larger (for example `0xc9adee -> 0xc9ae0e` at `.text+355582`). The build-id note differs as a result.
- With the module ids normalized, the `cuobjdump -sass` output (1,955,351 lines) is identical: sha256 `0524a80e…` on both. The `.rodata` strings are identical too.

## G1 on EF2: PASS
`g1/G1_EF2_F1A1.xml`: `109 passed in 46.66s` (tests 109, failures 0, errors 0). That is the 106 F1 tests plus the three F11 rows (`g1/EF2_cpu_probe_F1A1.json`):

| Row | EF2 outcome | CUDA calls |
|---|---|---|
| `embedding-f11_weight_rank0_list` (list `[0, 0]`) | `embedding: weight must have rank >= 1 (got a rank-0 tensor)` | 0 |
| `embedding-f11_V0_list_nonempty` (list `[[0,0,0],[0,0,0]]`) | `embedding: weight has 0 rows (V = 0), so each of idx's 6 indices is out of range` | 0 |
| `embedding-f11_V0_list_empty` (list `[]`) | returns `[0, 4]` float32 on cpu; outcome, result and calls equal Build B's | 0 |

- The count of 6 comes from the normalized host array; `len()` of the outer list would give 2.
- **Build B on the F11 rows** (`g1/B_cpu_probe_F1A1.json`): both refusal rows raise `cudaMalloc failed: no CUDA-capable device is detected` after 4 CUDA calls. The empty-list row returns `[0, 4]` with 0 calls.
- **B's record compared with F1's** (`g1/B_record_F1_vs_F1A1.json`): all 104 old rows are present. Six differ, only in the bytes of outputs Build B never wrote or read out of range (the three int4_linear_fused K = 0 rows, mxfp4 G = 0 ×2, e03). No test reads those bytes.
- **Extra observation** (`g1/F11_EXPLORE_F1A1.txt`): a rank-0 weight with an empty list crashes Build B (core dump). EF1 and EF2 both refuse it with 0 calls.

## m14_wrapper_uploads_first: KILLED
- Registered in `MUTANTS.json` at 2026-12-01T00:08:04Z, before it was built or run. Append only: the earlier bytes reconstruct to the old sha ff64416a….
- Python-only hunk, so there is no native build. Its package carries EF2's module (`build/BUILD_m14_wrapper_uploads_first.json`).
- G1 on m14 (`mutants/m14_wrapper_uploads_first_G1_F1A1.xml`): `2 failed, 107 passed`.
  - `FAILED …::test_g1_refusal[embedding-f11_V0_list_nonempty]`
  - `FAILED …::test_g1_refusal[embedding-f11_weight_rank0_list]`
  - Both failed with `AssertionError: cudaMalloc failed: no CUDA-capable device is detected` after 4 CUDA calls.
- The marker `ENG6_MUTANT_LINE m14` printed on all three F11 rows (`mutants/m14_wrapper_uploads_first.json`). This matches the registered expectation.
- Row appended to `MUTANT_RESULTS.json`; its earlier bytes match the old sha 906e7c40….

## Census and suite subset: identical
Every caller of the wrapper in tracked files (`git grep`), with the index type it passes:
- **Product:** `tensor_cuda/tensor_cuda/nn.py:121` `Embedding.forward` passes the caller's index through.
- **Tests:**
  - `tensor_cuda/tests/test_nn_phase3.py:26` (`test_embedding_lookup_and_grad`): an int64 Tensor.
  - `tensor_cuda/tests/test_integration.py:18` (`TinyLM`, used by `test_tiny_lm_trains_and_checkpoints`): an int64 Tensor.
  - `tensor_cuda/tests/test_ext_phase7.py:55` (`test_weight_tie_single_update`): only constructs the module, never calls it.
- **Harness:** `scripts/eng6_gpu_step.py:117,121,193,219,309,329,404,408`, `eng6_gpu_verdict.py:330`, `eng6_a1_cpu_e3.py:36` and `eng6_rows.py:119,264,272,323` all pass Tensors. The three new F11 rows pass lists.
- **No production test passes a non-Tensor index**, so the changed branch is covered only by G1's F11 rows.

Subset run (`g4/SUBSET_COMPARE_F1A1.json`):
- **What ran:** the 3 census IDs plus the two files that read `__init__.py` as text (`test_apa_p1f1_cpu.py`, `test_apa_p1f2_cpu.py`, with their source paths pointed at each arm's package). 49 IDs per arm.
- **Result:** B `{'failed': 4, 'passed': 44, 'skipped': 1}`, EF2 the same; `differences: {}`; each run imported its own arm's package.
- **Why the 4 fail:** on both builds the 3 census tests fail at their first allocation (`RuntimeError: cudaMalloc failed: no CUDA-capable device is detected`), before any embedding call. The fourth, `test_r9_non_packed_module_raises_clear_error_before_allocating`, already failed on both builds in F1's G4 CPU run.
- **Not covered:** this CPU subset reaches no embedding computation. Running these tests on the GPU was not part of A1.

## Deviations
1. The worktree's `__init__.py` is not edited (reason above); the lead applies `source_F1A1.diff`.
2. EF2's module is not byte-identical to EF1's (nvcc module ids).
3. m14 has no native build (Python-only hunk).
4. Build B's G1 record was re-taken as `B_cpu_probe_F1A1.json`, because the record-completeness test needs the new rows. F1's record is unchanged on disk.
5. **Scratch left in place:** `/tmp/eng6_src_EF2`, `/tmp/eng6_a1` (SASS dumps and section dumps), `/tmp/eng6_tmp/pt_*`, `/tmp/eng6_tmp/pt/subset_F1A1_*`.

## Scope check
- EF1 has 0 files newer than my start time.
- `GPU_LINES_F1.json` mtime is 2026-11-30 18:54 EST, before I started.
- I wrote nothing under `artifacts/eng6/gpu/`.
- The worktree's engine tree is still equal to `BUILD_EF1.json`, module included.
- No GPU use, no git writes, nothing deleted.

## Prior art
- **Checking before uploading:** TensorCUDA ENG2-A2 (this repo, 2026; `__init__.py:85-90`), as F11 suggested; the code site carries this citation. PyTorch's embedding checks weight metadata on the host before launching a kernel (unverified, lead to check: "torch embedding weight must be 2-D check").
- **Mutation testing:** DeMillo, Lipton and Sayward, 1978.
- **Module-id normalization for the comparison:** reproducible-builds practice (reproducible-builds.org, ~2013). The nvcc id format is unverified, lead to check: "nvcc __nv_module_id reproducible build". The normalizing regex is mine.

## CHANGELOG entry (tensor_cuda/CHANGELOG.md)
```
## 2026-12-01 — ENG6-F1 Amendment 1 (orders/ENG6_F1_A1_WRAPPER_ORDER.md), commit:
- tc.embedding with a non-Tensor index: the wrapper refuses E1's weight clauses (rank 0; V = 0 with a non-empty index,
  counted on the normalized int64 host array) before the index upload, with the native entry's messages (ENG6R-F11,
  A1.2). A Tensor index and a non-Tensor weight take the native path unchanged.
```

## Files written
- **Scripts and tests:**
  - new: `scripts/eng6_f1a1.py`
  - edited: `scripts/eng6_rows.py`, `tensor_cuda/tests/test_eng6_operand_contracts.py`
  - all run as `python3 -B -P`; none shares a standard-library module name.
- **Receipts in `artifacts/eng6/`:**
  - top level: `source_F1A1.diff`, `INTENDED_CHANGES_F1A1.json`
  - `MUTANTS.json` and `MUTANT_RESULTS.json` (appended)
  - `LEDGER.md` (F1-A1 section appended)
  - `build/`: `BUILD_EF2.json`, `BUILD_m14_wrapper_uploads_first.json`, `MODULE_COMPARE_F1A1.json`, `MODULE_DIFF_ANALYSIS_F1A1.json`, `build_receipts_{configure,build}_EF2.log`; `build_receipts.json` appended
  - `g1/`: `B_cpu_probe_F1A1.json`, `B_record_F1_vs_F1A1.json`, `EF2_cpu_probe_F1A1.json`, `G1_EF2_F1A1.xml`, `F11_EXPLORE_F1A1.txt`
  - `mutants/`: `m14_wrapper_uploads_first{.json,_rows_F1A1.json,_G1_F1A1.xml,_source_F1A1.diff}`
  - `g4/`: `subset_F1A1_B/`, `subset_F1A1_EF2/`, `SUBSET_COMPARE_F1A1.json`
- **Builds:** `tensor_cuda/build-eng6/EF2/` (including `pkg/`) and `tensor_cuda/build-eng6/m14_wrapper_uploads_first/pkg/`.
- **Logs:** `logs/eng6_{build_EF2_F1A1,g1_EF2_F1A1,m14_F1A1}.log`.

All paths are under the ENG6 worktree.

## Lead notes (2026-11-30)

- **Verified on disk by the lead:**
  - `g1/G1_EF2_F1A1.xml`: tests 109, failures 0, errors 0.
  - m14's G1 xml: 109 tests, 2 failures.
  - `g4/SUBSET_COMPARE_F1A1.json`: `differences: {}`.
  - `MODULE_COMPARE_F1A1.json`: the only differing source is `__init__.py`.
  - `git apply --check artifacts/eng6/source_F1A1.diff` is clean.
- **Deviation 1:** accepted, and right: editing the worktree file would have broken the running g4f lines' tree check.
  The lead applies `source_F1A1.diff` verbatim after the F1 GPU lines finish (a mechanical step; ledgered).
- **Deviation 2:** accepted. The modules differ only in nvcc's per-build module ids and the offsets those move. With the
  ids normalized the SASS is identical, and no native source differs.
- **Deviations 3 and 4:** accepted.
- **The review of the fixed tree** reads EF2's sources (the worktree after the diff is applied).
