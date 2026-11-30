# ENG6-F1 report (Claude Opus 5.5, high effort)

Filed verbatim by the lead from the seat's final message. Lead notes are at the end.

**Verdict: my part passes except G4's CPU half, which is FAIL on one test ID.** Every ruling is implemented. G1 passes (106 of 106). The CPU mutant m13 is killed, the UBSan control passes, and m10 is also killed on CPU. G6 passes. All 30 GPU lines are staged and each dry run exited 78.

- **G4 CPU FAIL:** `test_apa_sp4g_a5.py::test_a5_full_cached_fork_capture_saves_metadata_and_merge` failed on Build B and passed on EF1. The failure is `apa_sp4g_common.Red: A5_COOPERATIVE_WORKER_RAIL`, a wall-clock deadline inside the test. Run alone, it passed 3 of 3 on each build. I did not re-run the suite to make it pass. The registered result is FAIL, and the cause is a timing-dependent test, not the engine.
- **Two things need your ruling:** deviation 3 (a refused call reads the record a second time) and deviation 1 (F09 rows that cannot return an empty result).
- **Naming:** "EF1" is the new Build E, built from this tree. ENG6's Build E receipts stay where they were.

## Each ruling's change (kernels.cu line numbers are EF1's)
- **F01:**
  - The K = 0 refusal is removed from `validate_int4_weight` (:4686-4714). Every other Q1 clause still applies, so at K = 0 `scales` must be `[N, 0]`.
  - `int4_dequant` (:4724) gives Build B's result. That result is `[K, N] = [0, N]`; the ruling's text says `[N, 0]`, and "production's result" controls.
  - `int4_linear` (:4746) gives Build B's zeros from matmul's `zeros_checked`.
  - `int4_linear_fused` at K = 0 now returns `zeros_checked(os, x.dtype, x.device, "int4_linear_fused zero fill")` (:4870), the same helper and the same bytes as the two-stage entry.
- **F02 and F03:** no code change. Listed in `INTENDED_CHANGES_F1.json` as IC-F1-03 to IC-F1-06, each with its ruling.
- **F05:** the count and the error code live in one atomic word (count << 16 | code), :522-535. The destructor publishes both with a single CAS, and the reader takes both in one load. "Last" means the last failure to publish. Everything is `noexcept`, so the destructor still never throws.
- **F09:**
  - `extent_product` (:4674) is `numel_of` over a slice: zero-first, then overflow-checked.
  - It is used for the fused M (:4871), the mxfp4 M (:5559) and `embedding_row` (:5779, called at :5827 and :5857).
  - The backward's `nidx * row` now uses `__builtin_mul_overflow` (:5859).
  - The forward returns early for `nidx == 0` before computing `row`.
- **F10:**
  - The gather `embed_fwd_kernel` (:1902) and the scatter `embed_bwd_kernel` (:1915) read `idx[i]` once into `v`, check `0 <= v < V`, and only then address memory.
  - A bad index's row is neither read nor written. `embed_note_bad` (:1888) records the first bad flat position with `atomicMin`, and its value under a lock, in a 32-byte record.
  - The host makes one 8-byte readback (:5803) and refuses with the unchanged message. The output or gradient of a refused call is discarded.
  - The check kernel is gone. When row = 0, the same kernel runs in record-only mode (:5838, :5867).
  - A host idx keeps the host loop (:5787), so ENG6's host refusal rows still make 0 CUDA calls.
  - SASS evidence (`SASS_F1.json`): each EF1 embedding kernel has exactly one `LDG.E.64` of the index, against one in B.
- **F07:** G3 rules are tightened (below). The injector no longer has a fallback, can inject a second error kind, and reads the last-error slot back with `cudaPeekAtLastError`.
- **F08:**
  - The empty-result test now asserts the dtype.
  - `ENG6_E_RECORD` is accepted only when the record's `module_sha256` equals `ENG6_E_RECORD_MODULE_SHA256` and the module under the package parent. The negative check is `g1/G1_F1_record_binding_negative.xml`: 104 errors, "ENG6_E_RECORD not bound to the expected module".

## Gates
- **G1: PASS.** `g1/G1_EF1_F1.xml`: `106 passed in 84.93s`.
  - Rows: 55 refusals, 33 admitted, 3 empty, 5 empty-and-same-as-B, 2 zero-filled (fused K = 0), 6 overflow, plus the record-completeness test and the `_storage_free_stats` entry test.
  - Build B's record is `g1/B_cpu_probe_F1.json`, 104 rows recorded this round. Judged against B's own record, the same tests give `55 failed, 51 passed`.
- **G2: STAGED** as g2f_B, g2f_E and g2f_m10.
- **G3: STAGED** as g3f_E, g3f_B, g3f_m06f, g3f_m07f, g3f_m11 and g3f_m12. The tightened rules:
  - `sticky_kept`: every trap-setup step returns 0, the sync returns 719, the free diagnostic reads `{1, cudaErrorLaunchFailure}`, and both later calls fail with "unspecified launch failure".
  - `free_counted`: the injection is real (code 101 equals the slot reading), and a two-failure row must report `{2, <second error>}`.
  - `later_entry_clean`: the later entry returns 2.0 in all 16 elements, and the slot is 0 after the free.
  - B's rules: the later entry's message is exactly `"CUDA error at ew_binary: " + injected string`, and the sticky trap is kept.
  - Backward rows: the index is edited under no_grad to -1, V and V + 1000, with guards around `weight` and decoy guards around the gradient. A backward control row checks the gradient bitwise.
- **G4: CPU FAIL (1 ID, timing; see the verdict). GPU STAGED** (g4f_B_01..10, g4f_E_01..10).
  - `G4_CPU_COMPARE_F1.json`: 5919 IDs on each side. B `{'skipped': 555, 'passed': 3173, 'failed': 2176, 'error': 15}`, EF1 `{'skipped': 555, 'passed': 3174, 'failed': 2175, 'error': 15}`. The same collection error on both. L128 tree check ok after both runs.
  - Re-run receipt: `g4/G4_CPU_F1_A5_RERUN.txt`.
- **G5:** see the mutant table.
- **G6: PASS.** All writes are inside the writable set or `/tmp/eng6_*`. No GPU use, no git writes, nothing deleted.
- **G7: STAGED (g7f).** The added time per call will sit next to ENG6's 35-47 µs once you run it.

## Mutant table
| Mutant | Module sha256 | Result |
|---|---|---|
| m10_fused_k0_unwritten | 2cdfca27… | STAGED g2f_m10. Extra CPU run: KILLED, 2/2; the poisoned host output came back unwritten, with the marker printed |
| m11_gather_unchecked | e57f4226… | STAGED g3f_m11 (idx_refused, marker from device printf) |
| m12_scatter_unchecked | 28a080e7… | STAGED g3f_m12 (backward_refused, marker) |
| m13_extent_product_unchecked (UBSan) | 456bff65… | **KILLED** 5/5: `runtime error: signed integer overflow: 4 * 4611686018427387904 cannot be represented in type 'long int'`. Control EF1_ubsan (521e3732…) passes 10/10 |
| m06f (re-run of m06) | 18dae3fd… | STAGED g3f_m06f (free_counted) |
| m07f (re-run of m07, new hunk) | 0b87880b… | STAGED g3f_m07f (later_entry_clean) |
| m05 / m09 | — | Do not apply: their sites no longer exist; the forward check is now m11's site and the backward check m12's |

EF1's module sha256 is `1962b8cba4d86607ee2021db852b07433cd9700d627ed74ca043a5a8790559a0`. Each mutant differs from EF1 in exactly one hunk (`mutants/*_source_F1.diff`).

## Staged GPU lines (`GPU_LINES_F1.json`)
- All 30 dry runs exited 78. The runner refuses before the lease (exit 4) if any of the 6 recorded script hashes has changed.
- The lead runs `python3 -B -P scripts/eng6_gpu_line.py run <line>`. Each forge command has the form `forge-gpu-run --min <90|480|240> --max 540 --label eng6-<line> -- timeout <420|500|480>s python3 -B -P scripts/eng6_gpu_step.py <line>`.
- The lease check is at `eng6_gpu_step.py:2`.
- CPU commands to run after the lines are listed in the file: `g2fcompare` for E and m10, and the G4 compare.
- Post-device self-tests: `selftest_f1 True 45 / 45`. The A1 self-test re-run on EF1 gives `58 / 58`. `G2F_DRIVE_F1.json` drives the compare on ENG6's recorded g2 data: E PASS on 44 bitwise cases, and a constructed m10 is KILLED.

## Census
`CENSUS_F1.json` has the full list with file:line.
- Gather call sites: kernels.cu:5838 and :5841. Scatter call sites: :5867 and :5870.
- The only callers are `ops.cpp:1405` and `:1410`, reached through `tc.embedding` and `nn.Embedding`.
- int4 K = 0 paths: :4686, :4724, :4746, :4870, plus `ops.cpp:906/913/921`.
- Checked-product uses: :4871, :5559, :5779, and the checked multiply at :5859.
- L118 consumers and whether each was re-run are in the same file.

## Deviations
1. **F09 rows:** "each returns the empty result" cannot hold when the extents' product overflows. The NDArray constructor, which counts zeros as 1, refuses those outputs on B and EF1 alike. I split the rows: 5 rows with extents around 2^30 return empty and go through the helper, and 5 overflow rows raise the same OverflowError as B (these are what kill m13). m13's registered wording says "the empty result is not returned"; the named tests it lists are the ones that failed.
2. **G4 CPU FAIL on one ID** (timing).
3. **Second readback on refused calls:** a refused call reads the record a second time (16 bytes: position and value, never idx). Accepted calls make only the one 8-byte readback. The ruling forbids "a second readback per call"; whether that covers refused calls is yours to decide.
4. **Host idx path:** when a host idx is gathered with row > 0, the host loop checks first and the kernel then runs with no record. An index changed between the two is skipped, so memory stays safe, but it is not reported. This path is reachable only through HOST-COMPUTE-HMM (F04).
5. **G3 gradient guards:** the decoys depend on where the pool places the gradient. g3f_m12 serves as the positive control.
6. **IC-F1-07:** after the runs I added a measured note; the original text is kept. Build B raises OverflowError here, not SIGFPE. Receipt: `IC_F1_07_CHECK.txt`.
7. **L01:** the preflight was recorded after the builds.
8. **L56(a):** one stray `cd` inside a backgrounded command made a trailing check run in the wrong directory; I re-ran it.
9. **Not covered:** ENG6R-F11 (r2's new wrapper-ordering finding) is not in the F1 rulings and is not fixed.
10. **Scratch left in place:** `/tmp/eng6_f1`, `/tmp/eng6_src_{m10,m11,m12,m13,m06f,m07f,EF1_ubsan}_*`, `/tmp/eng6_tmp`.

## Prior art
- **F10:** PyTorch's CUDA indexing kernels check each index at its read (CUDA_KERNEL_ASSERT; "index out of range in self"). The atomicCAS spin lock is from "CUDA by Example" (Sanders and Kandrot, 2010). Mine: no device assert, and a (position, value) record that the host reads after the launch.
- **F05:** several fields in one atomic word updated by CAS (IBM System/370 compare-and-swap; tagged/versioned words). Unverified, lead to check: "tagged word compare-and-swap counter".
- **F09:** this repo's `numel_of` and GCC's `__builtin_mul_overflow` (GCC 5, 2015).
- **m13's kill:** GCC UBSan, `-fsanitize=signed-integer-overflow` (GCC 4.9, 2014).
- **Mutants:** DeMillo, Lipton and Sayward, 1978.
- **Injector:** LD_PRELOAD with `dlsym(RTLD_NEXT)`, as in ENG3's counter; LFI (Marinescu and Candea, 2009), unverified.
- **SASS table** (`eng6_sass.py`): uses cuobjdump; no prior art known to me for the table itself.

## CHANGELOG entry (tensor_cuda/CHANGELOG.md)
```
## 2026-11-30 — ENG6-F1 (orders/ENG6_F1_REVIEW_FIXES.md), commit:
- int4: K = 0 is no longer refused (F01, R1 controls): int4_dequant returns Build B's empty [0, N], int4_linear Build
  B's zero-filled [M, N], int4_linear_fused the same zeros via zeros_checked (fixes INT4-K0-UNWRITTEN); the other Q1
  clauses stand (scales [N, 0] at K = 0).
- embedding: the forward gather and backward scatter check every index at its read (0 <= i < V); a bad index's row is
  neither read nor written; the first bad flat position (atomicMin) and its value go to a device record; one 8-byte
  readback decides the refusal (message unchanged); the separate check kernel is removed; host idx keeps the host loop
  (F10, E2, E3).
- Extent products: embedding row, mxfp4 M and int4_linear_fused M use numel_of over the extent slice (zero-first,
  overflow-checked); the backward's idx.numel() * row is overflow-checked (F09).
- _storage_free_stats: count and last error code read from one atomic word, published by one CAS (F05).
```

## Files written (under the worktree)
- **Engine:** `tensor_cuda/src/kernels.cu`; module installed into `tensor_cuda/tensor_cuda/` (EF1).
- **Tests:** `tensor_cuda/tests/test_eng6_operand_contracts.py`, `tensor_cuda/tests/support/eng6_free_inject.c`.
- **Scripts:**
  - modified: `scripts/eng6_{rows,probe,gpu_step,gpu_verdict,gpu_line,suite,g4_compare,mutants,build}.py`
  - new: `scripts/eng6_sass.py`
  - all run as `python3 -B -P`; none shares a standard-library module name.
- **Receipts in `artifacts/eng6/`:**
  - `INTENDED_CHANGES_F1.json`, `CENSUS_F1.json`, `GPU_LINES_F1.json`, `SASS_F1.json`
  - `source_F1.diff` (ae9b9ca6…), `source_F1_vs_ENG6.diff`
  - `G4_CPU_COMPARE_F1.json`, `IC_F1_07_CHECK.txt`, `preflight_L01_F1.txt`
  - `MUTANTS.json` and `MUTANT_RESULTS.json` (both appended; earlier bytes unchanged)
  - `LEDGER.md` (F1 section appended)
  - `g1/{B_cpu_probe_F1.json,G1_EF1_F1.xml,G1_F1_tests_on_B_record.xml,G1_F1_record_binding_negative.xml}`
  - `g4/{cpuf_B,cpuf_EF1}/`, `g4/G4_CPU_F1_A5_RERUN.txt`
  - `mutants/{m10…,m13…,EF1_ubsan}.json` and `*_source_F1.diff`
  - `gpu_dry/{30 F1 line receipts,VERDICT_SELFTEST_F1.json,VERDICT_SELFTEST_A1_rerun_F1.json,G2F_DRIVE_F1.json}`
  - `build/BUILD_{EF1,m10…,m11…,m12…,m06f…,m07f…,EF1_ubsan,m13…}.json`, `suite_src/EF1/`
- **Builds:** `tensor_cuda/build-eng6/{EF1,EF1_ubsan,m06f…,m07f…,m10…,m11…,m12…,m13…}`.
- **Logs:** `logs/eng6_{build_EF1_F1,build_mutants_F1,probe_B_F1,g1_EF1_F1,g4_cpuf_B,g4_cpuf_EF1}.log`.

## Lead notes (2026-11-30)

- **Verified on disk by the lead:**
  - `g1/G1_EF1_F1.xml`: tests 106, failures 0, errors 0.
  - 30 dry-run receipts (29 `*f_*` plus `g7f`), each with exit 78.
  - The m13 receipt: 5 named tests failed under UBSan.
  - The product diff since `843f9724f` is `kernels.cu` only, +115/−64.
  - `g4/G4_CPU_F1_A5_RERUN.txt`: the A5 test passes 3 of 3 alone on each build.
- **G4's CPU half stays FAIL as registered (1 ID).** The differing side is Build B, at a wall-clock rail inside
  `test_apa_sp4g_a5`, so nothing counts against EF1. G4's GPU half re-checks the suite. The flaky test is a
  test-validity item for TV1.
- **Rulings:**
  - Deviation 1 (overflowing F09 rows raise Build B's OverflowError): accepted.
  - Deviation 3 (a refused call reads the 16-byte record a second time): accepted. The ruling's "one readback per
    call" is about accepted calls.
  - Deviation 4 (host idx path): accepted, under HOST-COMPUTE-HMM.
  - `int4_dequant`'s K = 0 shape is production's `[0, N]`; the order's `[N, 0]` was a lead slip.
- **ENG6R-F11** (the public wrapper uploads a list index before the metadata checks) goes to a follow-up amendment.
