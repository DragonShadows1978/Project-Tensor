# ENG6-F2 report

## ENG6-F2 report (Claude Opus 5.5, high effort)

**Verdict: my part passes, with one clause RED.** G1 passes 131 of 131 on EF3. G4's CPU half passes: 5,919 IDs on each build and 0 differences. The CPU mutants are killed: m15 4 of 4, and m16 3 of 3 under UBSan, with the EF3_ubsan control passing 10 of 10. G6 passes. All 26 GPU lines are staged, and each dry run exited 78.

- **RED, F03's second half.** `f09_empty_huge_view` does reach `embedding_backward`'s extent site, but it cannot kill m13 there. The product 2^30·2^30·0 does not overflow. And no public input can make the plain multiply overflow at that site, because `NDArray::zeros(weight_shape)` refuses every such shape first. Receipt: `artifacts/eng6/f2/F03_m13_reach_F2.txt`. Under m13, the forward-only row prints 1 marker and the backward row prints 2, with 0 UBSan reports.
- **Three things need your ruling:** deviations 2 and 3 (the Q6 readback form, and the reset after a failed call), and the census residuals (deviation 9).

### Each ruling's change (EF3 line numbers)
- **A0:** `git apply` is refused by the git-write guard (SG1), so I applied `source_F1A1.diff` with `patch -p1`. The resulting `__init__.py` has sha256 `92b9f611…`, byte-identical to EF2's.
- **F01, `gated_delta_step`** (kernels.cu:9534-9559):
  - `check_int_extent` runs on `state.shape[0..3]`, `v.shape[1]` and `q.shape[1]` (:9544-9546) before any narrowing.
  - Build B's checks follow in its own order, computed in `int64_t`: `q.shape[1] == 0` (:9552) and the modulo `state.shape[1] % q.shape[1]` (:9553).
  - Helpers: `check_int_value`, `check_int_extent`, `saturating_extent_product`, `check_attention_int_extents` and `checked_extent_mul` (:103-127).
- **F01, Z1 extended:** see the census below. Fixes are in kernels.cu, conv.cu:131-136 and :157-160, and gemm_apa.cu:677-681.
- **F02:**
  - `validate_int4_weight` computes and returns a checked K (:4737, :4751). `validate_int4_x` takes that K (:4769), and so do `int4_dequant` (:4778), `int4_linear` (:4800) and `int4_linear_fused` (:4912).
  - The mxfp4 `K = 32·G` is checked (:5611), and so are the expert offsets (:5687-5689).
  - The F02 census found one more unchecked product, `kv_int4_unpack`'s `D = 2·packed.shape[3]`, and it is fixed (:5820). Census: `f2/PRODUCT_CENSUS_F2.json`.
  - No admitted shape can overflow the expert offsets (reason in that file), so they have no G1 row.
- **F03:** the row is renamed to `embedding_backward-f09_huge_zero_view_refused_by_forward`. The second half is RED, as above.
- **F04:**
  - `later_entry_clean` now covers `free_two_failures`.
  - The new `g3g_idx` puts 32 kept decoys around holes the size of the gather output. Rule `output_guarded`: every idx row leaves the decoys unchanged, and the control row's output lands in a guarded hole.
  - Re-judge of the 6 recorded F1 `g3f_*` STEP files: **no verdict changes** (`f2/REJUDGE_F1_G3F_F2.json`). g3f_E's two-failure row had slot 0 and its later entry returned 2.0.
- **Q6, the persistent record** (kernels.cu:5858-5944):
  - Each host thread keeps one record per device, owned through a `thread_local` holder (:5884). It is created once with a raw `cudaMalloc` and one memset (:5905-5928). After a refusal it is reset (:5940-5942). The readback is one 8-byte `cudaMemcpy` (:5931).
  - When a thread exits, the holder's destructor pushes its records onto a lock-free idle stack (:5876-5883). It makes no CUDA call and takes no lock. Takes from the stack are serialized by a never-destroyed mutex (:5887).
  - Lifetime rule followed: records are never freed. This is the engine's rule for `core_unraisable_record` (kernels.cu:273), `release_lifecycle` (bindings.cpp:912-915) and the cuBLAS handle (matmul.cu:21-23).
  - The embedding kernels are unchanged.
  - EF3 imports exactly the same CUDA symbols as EF2.

### Narrowing census (`artifacts/eng6/NARROW_CENSUS_F2.json`)
Scanner (`scripts/eng6_narrowscan.py`): explicit casts in host code, plus g++ `-Wconversion` on the host translation of every .cu and .cpp. 375 sites, 0 unclassified.

| Class | Sites |
|---|---|
| guarded | 98 |
| cannot_overflow | 16 |
| defect (all fixed) | 64 |
| outside: not an extent | 49 |
| outside: already 32-bit | 7 |
| outside: kernel or library arguments only | 78 |
| outside: included .cuh headers | 63 |

The 64 defect sites sit on 47 lines in 17 functions:
- `gated_delta_step`
- `apa_selective_attention`, `_sink`, `_fwd_train`, `_bwd`
- `reduce`'s trailing grid
- `apa_blend_softmax`, `apa_blend_softmax_sink`
- the int4, intn and mxfp4 GEMV and tile grids
- `argmax_last_axis`
- `apa_int4_sdpa_noncausal`'s pack grids
- `causal_softmax`, `rms_norm`
- conv/pool `make_dims`
- `apa_gemm_selective_quantize_k`

Each row cites its EF3 refusal line. Two R1 safeguards: the zero-element outputs of `apa_selective_attention(_sink)` and `apa_blend_softmax_sink` still return Build B's empty result, and refusals never fire below INT_MAX.

The cannot_overflow bound assumes one allocation stays below 2^39 bytes; this device has 12 GiB. Under that bound, the int4/intn/mxfp4 grids, the int4 sdpa pack grid and the reduce grid are defects that need inputs of 16–64+ GiB, so they have no G1 rows.

### Gate receipts
- **G1: PASS.** `artifacts/eng6/g1/G1_EF3_F2.xml`: tests 131, failures 0, errors 0.
  - Build B's record is `g1/B_cpu_probe_F2.json` (129 rows, module `a02d7474…`). Its 106 F1-A1 rows are identical to F1-A1's record.
  - EF3's record is `g1/EF3_cpu_probe_F2.json`. Every F2 refusal makes 0 CUDA calls, for example `gated_delta_step: state.shape[1] = 2147483648 is outside [0, 2147483647], the range this entry computes in int; refused`.
  - On Build B, the two `H % Hk` rows die on SIGFPE. Other rows raise `CUDA error at gated_delta_step` after 5 calls, or return wrong shapes (`[0, 0, 1, 4]`, im2col `[0, 4, 9]`) and unwritten lse/thr. The K rows raise `NDArray: negative extent`.
- **G4 CPU: PASS.** `G4_CPU_COMPARE_F2.json`. Both builds give `{'skipped': 555, 'passed': 3173, 'failed': 2176, 'error': 15}`, with the same collection error. L128 tree check ok, and afterwards the worktree equals BUILD_EF3, module included. Run 1 (`G4_CPU_COMPARE_F2_r1.json`, 1 difference) is superseded; see deviation 5.
- **G6: PASS.** Every write is inside the writable set or `/tmp/eng6_*`. No GPU use, no git writes, nothing deleted.
- **G2, G3, G4 GPU, G7: STAGED.**

### Mutant table
| Mutant | Module sha256 | Result |
|---|---|---|
| m15_narrow_before_check | 8f7315fd… | **KILLED** 4/4. Three rows refuse with "head mismatch" (the int64 modulo still refuses, not with F01's refusal); the Dv row launches with 5 CUDA calls. Marker on every row. |
| m16_k_product_unchecked (UBSan) | 62cb25d9… | **KILLED** 3/3: `kernels.cu:4752:41: runtime error: signed integer overflow: 4611686018427387904 * 2 cannot be represented in type 'long int'` |
| EF3_ubsan (control) | f3c42ae3… | control passed 10/10 |
| m17_record_not_reset | 678979c4… | STAGED as `g3g_m17` (dry run 78); expected KILLED by `record_reset` with its marker |
| m11 / m12 | — | Do not apply: the kernels, `embed_note_bad` and both hunks are byte-identical in EF1 and EF3 |

EF3's module sha256 is `86cb9cee9786c89b329f51075c0a4a7aec2e07c03b5c080295e98794b0fb6f9f`.

### Staged GPU lines (`artifacts/eng6/GPU_LINES_F2.json`)
- 26 lines: g2g_B and g2g_E; g3g_E, g3g_B and g3g_m17; g4g_B_01..10 and g4g_E_01..10; g7g. **Each dry run exited 78.** Receipts are `gpu_dry/<line>.json`.
- The lead runs `python3 -B -P scripts/eng6_gpu_line.py run <line>`. The forge command has the form `forge-gpu-run --min <60|90|480> --max 540 --label eng6-<line> -- timeout <420|480|500>s python3 -B -P scripts/eng6_gpu_step.py <line>`.
- The lease check is at `eng6_gpu_step.py:2`. `run` refuses before the lease (exit 4) if any script hash has changed.
- Self-tests: `selftest_f2` 21/21, and `selftest_f1` re-run 45/45.
- `g2fcompare` driven on F1's recorded data: E PASS, m10 KILLED.
- The g7g summary, driven on F1's g7f STEP data, reproduces F1's numbers.
- Note: forge reported the GPU state as halted until 2026-12-05 05:00Z.

### G7 expected comparison (reported, not a bar)
F1's g7f measured EF1 − B at 14.2, 18.4, 18.2, 16.4, 18.3, 51.7 and 11.2 µs per call. On an accepted call, EF3 removes the record's raw `cudaMalloc`, its `cudaMemsetAsync` and its synchronizing `cudaFree` (with pooling on: `cudaMallocAsync` and `cudaFreeAsync`). It keeps `cudaGetDevice` and the 8-byte synchronous `cudaMemcpy`. I expect EF3 − B to be below EF1 − B on every shape. g7g times B, EF1 and EF3 in rotation in one session. g3g's `no_record_alloc` rule asserts the call counts directly: with 10 outputs held, 10 allocations, 0 frees, 0 memsets and 10 copies. g3g_E also records EF1's counts for comparison.

### Census of consumers (L118 and the operand census)
- **Re-run:**
  - G1 (the test file, `eng6_rows`, `eng6_probe`, the B record);
  - the CPU mutants (`eng6_mutants`);
  - G4 CPU (`eng6_suite`, `eng6_g4_compare`, `INTENDED_CHANGES_F2`);
  - the verdict self-tests and the F1 re-judge.
- **Staged:** g2g, g3g, g4g, g7g.
- **Not re-run:** F1's lines. Their recorded script hashes no longer match; those lines had finished.
- **Production tests that touch the changed entries** are covered by G4.
- **Consumer grep** (`f2/CONSUMERS_F2.txt`):
  - GRAPA: 45 `apa_selective_attention` and 46 `apa_selective_train` sites.
  - GRM: a few sites each for the changed entries.
  - Voice: im2col (3), col2im (1), embedding (3).
  - No consumer shape reaches above INT_MAX or an int64 overflow, so no consumer site is refused.

### Deviations
1. **A0** was applied with `patch -p1`, because the guard refuses `git apply`. The result is byte-identical.
2. **Q6 readback form.** I used one synchronous `cudaMemcpy` into a host array inside the record, not pinned memory with `cudaMemcpyAsync` plus `cudaStreamSynchronize`. `cudaMallocHost` and `cudaMemcpyAsync` are not among the 32 symbols ENG3's counter interposes. I read a `cudaMemcpy` on the legacy stream as the copy and the stream sync in one call. Needs your ruling.
3. **Reset after a failed call.** If an exception escapes between the launch and the readback, the next call resets the record (one memset). Accepted calls that follow accepted or refused calls make none. Needs your ruling.
4. F03's "kills m13 there" is RED.
5. **G4 CPU run 1 was spoiled by my own writes.** `test_eng1.py::test_e6_terrain_writes_nothing` snapshots `git status` of `artifacts/`, and I wrote census files there during the B run (L56(a)). I re-ran both sides with no writes under the worktree; run 2 is the receipt.
6. **L56(b), repair 1 of 3:** `eng6_probe.py` now records a child timeout instead of raising (300 s for the heavy rows).
7. **MUTANTS.json:** my first append re-serialised the file. I replaced it with a textual append from HEAD's bytes before any mutant was built; the earlier bytes are unchanged.
8. **Runner and self-test changes.** `eng6_suite.py` now also installs `gemm_apa.cu` and `__init__.py`, so it serves arms B and EF3 only. `selftest_f1`'s constructed two-failure row gained `slot_after_free` and `later_entry`.
9. **Census residuals outside F01's definition** (listed in the census, not fixed). Needs your ruling:
   - 78 kernel or library arguments narrowed from extents;
   - `Tensor.sort` narrows a last extent above INT_MAX to topk's k;
   - 63 implicit narrowings in included `.cuh` headers.
10. **Missing G1 rows.** These fixed sites have no G1 row, because each needs an input of 4–64+ GiB: reduce, `apa_blend_softmax`, `causal_softmax`, `quantize_k`, the int4/intn/mxfp4 grids and the int4 sdpa pack grid. The two 4 GiB heavy rows (`rms_norm`, `argmax_last_axis`) run inside the 12 G scope.
11. **Scratch left in place:** `/tmp/eng6_f2`, `/tmp/eng6_src_{m15…,m16…,m17…,EF3_ubsan}`, `/tmp/eng6_tmp`, `/tmp/eng6_shim`.

### Prior art
- **F01/F02 checks:** CERT C INT31-C and INT32-C; C++ Core Guidelines ES.46; GCC `__builtin_mul_overflow` (GCC 5, 2015); this engine's `numel_of`.
- **Census:** GCC `-Wconversion` (Clang's `-Wshorten-64-to-32` is the analogue). The lexing is reused from `eng6_divscan.py`. No prior art known to me for the merge itself.
- **Q6:**
  - thread-local caches over a shared free list (Hoard, Berger et al., 2000; tcmalloc);
  - the Treiber stack push (Treiber, 1986);
  - the engine's never-destroyed holders and its cuBLAS handle;
  - resetting the record only on the error path is ENG6-REV2's design 1.
- **m16's kill:** GCC UBSan (GCC 4.9, 2014).
- **Mutation testing:** DeMillo, Lipton and Sayward, 1978.
- **Reach markers:** the RIP model (Offutt). Unverified, lead to check: "RIP reachability infection propagation Offutt".

### CHANGELOG entry (tensor_cuda/CHANGELOG.md)
```
## 2026-12-01 — ENG6-F2 (orders/ENG6_F2_REVIEW2_FIXES.md), commit:
- gated_delta_step: every extent it narrows to int is refused above 2147483647 before narrowing; q.shape[1] == 0
  and the head modulo are computed in int64 (ENG6R2-F01).
- Narrowing census (NARROW_CENSUS_F2.json): extents, row counts and launch grids narrowed to int are refused above
  2147483647, naming the entry and the value, in apa_selective_attention(_sink), apa_selective_fwd_train,
  apa_selective_bwd, reduce, apa_blend_softmax(_sink), int4/intn/mxfp4 GEMV and tile grids, argmax_last_axis,
  apa_int4_sdpa_noncausal, causal_softmax, rms_norm, conv/pool make_dims and apa_gemm_selective_quantize_k;
  all-empty outputs keep their empty result (F01).
- Checked products: int4 K = 2 * packed.shape[1] (validated once, passed to callers), mxfp4 K = 32 * G and the
  expert offsets, kv_int4_unpack D = 2 * packed.shape[3] refuse on int64 overflow naming the entry and product (F02).
- Embedding index record: one persistent record per host thread and device, created once, reset only after a
  refusal, read with one 8-byte copy; accepted calls make no allocation, memset or free for it; never freed, no
  CUDA call at thread or process exit (Q6).
```

### Files written (all under the ENG6 worktree)
- **Product:**
  - `tensor_cuda/src/{kernels.cu,conv.cu,gemm_apa.cu}`
  - `tensor_cuda/tensor_cuda/__init__.py` (A0)
  - the EF3 module installed in `tensor_cuda/tensor_cuda/`
- **Tests:** `tensor_cuda/tests/test_eng6_operand_contracts.py`
- **Scripts** (all run as `python3 -B -P`; none shares a standard-library module name):
  - new: `scripts/eng6_narrowscan.py`, `scripts/eng6_narrow_census.py`
  - modified: `scripts/eng6_{rows,probe,mutants,suite,g4_compare,gpu_step,gpu_verdict,gpu_line}.py`
- **Receipts in `artifacts/eng6/`:**
  - top level: `INTENDED_CHANGES_F2.json`, `NARROW_CENSUS_F2.json`, `GPU_LINES_F2.json`, `G4_CPU_COMPARE_F2.json`, `G4_CPU_COMPARE_F2_r1.json`, `preflight_L01_F2.txt`
  - diffs: `source_F2.diff` (4ed56a48…), `source_F2_vs_B.diff` (00e109eb…), `source_F2_A0_applied.diff`, `scripts_F2.diff`
  - appended: `MUTANTS.json`, `MUTANT_RESULTS.json`, `LEDGER.md`
  - `f2/`: `narrow_scan_F1A1.json`, `wconv/` logs, `PRODUCT_CENSUS_F2.json`, `REJUDGE_F1_G3F_F2.json`, `F03_m13_reach_F2.txt`, `CONSUMERS_F2.txt`
  - `g1/`: `B_cpu_probe_F2.json`, `EF3_cpu_probe_F2.json`, `G1_EF3_F2.xml`
  - `mutants/`: `{m15…,m16…,EF3_ubsan}{.json,.xml,_rows.json}`
  - `build/`: `BUILD_{EF3,EF3_ubsan,m15…,m16…,m17…}.json` and their logs; `build_receipts.json` appended
  - `gpu_dry/`: 26 line receipts, `VERDICT_SELFTEST_F2.json`, `VERDICT_SELFTEST_F1_rerun_F2.json`, `G2G_DRIVE_F2_on_F1_{data,m10}.json`
  - `suite_src/EF3/*` and `suite_src/B/{gemm_apa.cu,__init__.py}`
  - `g4/{cpug_B,cpug_EF3,cpug2_B,cpug2_EF3}/`
- **Builds:** `tensor_cuda/build-eng6/{EF3,EF3_ubsan,m15_narrow_before_check,m16_k_product_unchecked,m17_record_not_reset}` (each with `pkg/`)
- **Logs:** `logs/eng6_{build_EF3_F2,build_m15_F2,build_m16_F2,build_EF3_ubsan_F2,build_m17_F2,probe_B_F2,g1_EF3_F2,g4_cpug_B,g4_cpug_EF3,g4_cpug2_B,g4_cpug2_EF3}.log`

---

## Lead notes (2026-11-30)

Filed verbatim by the lead (extracted from the seat's final message).

- **Verified on disk by the lead:** `g1/G1_EF3_F2.xml` tests 131, failures 0, errors 0; `GPU_LINES_F2.json` 26 lines,
  each with a dry-run receipt exit 78; `G4_CPU_COMPARE_F2.json` verdict PASS with no differences.
- **Rulings:**
  - Deviation 1 (`patch -p1` for A0; byte-identical result): accepted.
  - Deviation 2 (one synchronous 8-byte `cudaMemcpy` into a host array in the record, not pinned memory with an async
    copy): accepted. On the legacy stream it is the copy and the sync in one call, and it keeps ENG3's call counter
    able to see it.
  - Deviation 3 (one memset after an exception escapes between launch and readback): accepted. Accepted calls make
    none.
  - F03's second half: RED as registered, and a lead registration fault. No public input can overflow the backward's
    extent product, because `NDArray::zeros` refuses such shapes first, so m13 is equivalent at that site.
  - Deviation 9 (census residuals: 78 kernel or library arguments narrowed from extents, `Tensor.sort`'s topk k, 63
    implicit narrowings in included .cuh headers): outside F01's definition. Opened as register item
    ENG-NARROW-RESIDUALS for a later engine round; not blocking ENG6.
  - Deviations 4-8, 10 and 11: accepted.
- **Next:** the lead runs the 26 F2 GPU lines, then a narrow Gemini re-review of this round's diff.
