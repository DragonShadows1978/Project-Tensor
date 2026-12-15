# ENG8A-REV3 · RED · 2026-12-15

**The staged GG4 row is expected to fail on G at the value gradient.** The seeded data make the discrepancy exact. This is a source and host-arithmetic prediction. No GPU line ran here. The F2 diff also leaves two integer-contract gaps, a census omission and a manual timer cleanup issue. No new blocking product failure identified.

Baseline `46c650320` to `261efb7b0`, restricted to the three dispatched files. Verdicts follow the post-round rulings. Source references below use G lines unless explicitly marked F. The REV2 inputs are `artifacts/eng8a_rev2/findings.json:3-46` and `REPORT.md:9-19`.

## Dispositions

| Item | Status | Evidence |
|---|---|---|
| REV2-F01 | FIXED | tensor_cuda/tensor_cuda/functional.py:255-258,273-283. Conversion precedes geometry and bounds. The uint8 case now gives [1,2,3,4,1,2,3,4]. |
| REV2-F02 | PARTLY FIXED | tensor_cuda/tests/test_eng8a_gpu.py:408-431. The direct leaf and both checks exist. The new row predicts a dValue mismatch even with correct selection. |
| REV2-F03 | FIXED | tensor_cuda/tensor_cuda/functional.py:245-249,262-275. Both signs at 40, 41 and 5,001 digits produced the required descriptions. |
| REV2-F04 | FIXED | tensor_cuda/tensor_cuda/functional.py:255-257. D, ns and NaT were refused by name in all three positions. |
| REV2-F05 | PARTLY FIXED | artifacts/eng8a_f2/CLEANUP_CENSUS.json:42-140 covers all eight. The indirect release at tensor_cuda/src/bindings.cpp:2743-2747 is absent. |
| REV1-F01 | FIXED | tensor_cuda/tensor_cuda/functional.py:235-238,258,280-281 and tensor_cuda/src/matmul.cu:317-319. The signed bounds and unsigned chunk case agree with exact arithmetic. |
| REV1-F05 | PARTLY FIXED | tensor_cuda/tensor_cuda/functional.py:255-276. The ordinary refusals precede scanning. A conversion error at 258 can still lose both required names. |
| REV1-F06 | PARTLY FIXED | tensor_cuda/tests/test_eng8a_gpu.py:331-381,408-431. The missing direct check is present. Gradient equality is not established. |

## New findings by severity

| Severity | ID | File and line | Finding |
|---|---|---|---|
| MAJOR | REV3-F01 | tensor_cuda/tests/test_eng8a_gpu.py:417,431 | Hidden weights are positive. The two dValue paths disagree. |
| MAJOR | REV3-F02 | tensor_cuda/tensor_cuda/functional.py:256-258 | The type gate and conversion can bypass a named refusal. |
| MAJOR | REV3-F03 | tensor_cuda/tensor_cuda/functional.py:271,275 | Small integer enum diagnostics change outside R-G5. |
| MAJOR | REV3-F04 | artifacts/eng8a_f2/CLEANUP_CENSUS.json:15,24-34 | One indirect VJP unwind path is missing. Receipt only. |
| MINOR | REV3-F05 | tensor_cuda/include/tc/bp_op_timing.h:97-101 | A live manual child can lose both events during parent unwind. |
| NIT | REV3-F06 | artifacts/eng8a_f2/CLEANUP_CENSUS.json:591-595 | Five F1 fixes are attributed to F2. |

## Answers and evidence

### 1. Integer arguments and diagnostics

**Source and Build G host probes.** The only checks on the original objects before line 258 are type tests. On successful unpacking, all three values are exact Python ints. No subsequent arithmetic uses a caller scalar. The explicit duration guard runs before the NumPy integer test. GG_CPU_ROWS.json:5-57,125-768,926-951 records the dtype checks and all 23 detailed GG1 refusal/boundary rows with zero G calls and slot zero.

No wrong hi or lo found for successfully converted arguments using their index values. With nonempty scanned keys, matmul.cu:118-121,364-370 requires positive M and K at most INT_MAX. Thus a positive divisor C of M is at most INT_MAX. Clamping first_query into [-C-1,K] leaves the final clipped result invariant for offsets 1 through C. The upper sum is at most 2 INT_MAX and the lower sum at least -C. Subtracting a positive signed-64 window from [0,K] stays in int64. Empty M returns no keys, so a large divisor of zero cannot reach the remainder vector. The host probe compared 10,560 eight-row hi/lo pairs including signed endpoints, multiple chunk sizes, K up to INT_MAX and NumPy integer types. It exercised the helper after conversion, with public refusals checked separately.

The strict inequalities in _int_text admit at most 40 decimal digits excluding sign. Every explicit message in lines 257-275 names the operation and relevant argument(s). **REV3-F02** occurs before any such message. A genuine np.int64 subclass with `__index__ = None` passes the gate. Each position gives `TypeError: 'NoneType' object is not callable`. With first_query=Scalar(4), window=-1, F's int conversion gives 4 and its negative-window refusal follows. G loses both names. Conversely a non-integer whose __class__ property returns int and whose __index__ returns 4 passes as chunk_rows, demonstrated by the later negative-window refusal. The isinstance behavior predates F2. The new unguarded conversion and R-G1 contract are in scope.

### 2. Masked weights gradient

**Source and seeded host arithmetic.** test_eng8a_gpu.py:408-431 calls _masked_pv directly on fresh float32 leaves. Hidden exceptional sets are {6}, {2,6}, {2}, {2}. functional.py:187-212,216-231 therefore takes three patterns and the gradient selection. composed_rows at :306-315 substitutes independent zeros and uses slice, cat and matmul, without _pv_hiding. Lines 28-30,322-328 compare both gradients by shape, dtype, informative reference and uint32 bits. Visible infinities are permitted by R-G2. The older SDPA row stays.

**REV3-F01.** The new row draws every weight from 1/8 through 7/8, including hidden keys. The sum supplies ones (ops.cpp:1054-1062). Selection passes those to the chosen product (ops.cpp:1161-1168), so dV is W transposed times the upstream gradient (ops.cpp:897-902). Hidden slices use value.nan_to_num at functional.py:192,202. Its binding at bindings.cpp:2014 calls ops.cpp:251-255, which unconditionally accumulates the incoming gradient. Slice and cat route it back at ops.cpp:287-295,1331-1346. The reference's constant zero has no path to the value leaf.

| Key | Weights in row order | Predicted G dV, each of 4 components | Reference |
|---|---|---|---|
| 2 | 0.25, 0.625, 0.125, 0.75 | 1.75 (0x3fe00000) | 0.25 (0x3e800000) |
| 6 | 0.25, 0.375, 0.625, 0.875 | 2.125 (0x40080000) | 1.5 (0x3fc00000) |

All sums are exact binary fractions. The old causal row initializes hidden weights to zero at :334-340. The SDPA row uses masked softmax at :361-378. The new input exposes the existing derivative through the test. This is a MAJOR GG4 evidence problem. No changed product gradient implementation is attributed to F2.

A clean pass is not expected even with correct selection. The dWeights comparison should detect mG5 because an unselected visible infinity contributes zero times infinity to an attached branch, e.g. row 1, key 2. A failure only on value would not prove the registered kill (MUTANTS.json:71-77). A sum cannot distinguish every selection error. For example, swapping the gradient routes of rows 2 and 3 within their shared pattern preserves the all-ones upstream tensor and both gradients, whereas different row seeds would distinguish them. This is a limit of the specified sum check. GPU_LINES.json:20-52 stages baseline and mutant. Neither was run here.

### 3. Cleanup census

**Source audit.** Searched all 39 files under tensor_cuda/src and tensor_cuda/include, including ignored and hidden files, for runtime calls, destructors, catch blocks, custom owners, release, clear, reset, restore, drain and cleanup. Followed the helper and deleter calls. The 45 entries count 25 consumes, 12 cannot leave set and eight historical needs-fix classifications. All eight named paths have the right slot behavior.

| G source | Census lines | Failure handling |
|---|---|---|
| kernels.cu:216-225,255-273 | 42-67 | Pool errors consume. The OOM is consumed at 258 before drain, trim and retry. |
| kernels.cu:446-454,5901-5914 | 69-90 | Restore uses 416-423. Index readback and reset use 166-172. |
| apa_spo/packed_launcher.cuh:103-109 | 92-104 | The retry clears the OOM and checks drain and final status. |
| apa_spo/eb3.cuh:155-162,1155 and eb4.cuh:851 | 106-140 | Hooks-only timeout cleanup checks synchronization, readback and reset via throw_after_consuming. |

No missing direct CUDA cleanup call or newly dirty slot found. Storage drain/free, device guard, event catches, stage timer, GEMM destructor, ticket growth, session release, DLPack fence, allocation catch, self-test and profiler are covered. autograd.h:100 changes grad mode only. The explicit stats operation at kernels.cu:8405-8417 consumes failures on copy and optional counter reset. I counted that as a user-requested stats operation, and gemm_apa.cu:707 as cursor initialization, outside exception/resource cleanup.

**REV3-F04.** I counted indirect releases because the census counts them at :201-209,482-502. In bindings.cpp:2743-2747 the attached VJP owns a Python callable via a custom shared_ptr deleter. Give a one-shot callable the last reference to a CUDA scratch tensor and leave the callback as its only owner. A stale revision throws at autograd.cpp:155-166 after the callback moves to the stack, before invocation. Its final release on unwind decrements the Python object, releasing the captured tensor, Variable and NDArray (autograd.h:34-45,56-58). The last Storage free at kernels.cu:629-633 consumes through :588-591. The custom deleter is missing from the census. Its line-15 pattern stops at the inner closing parenthesis in std::move(vjp) before reaching the comma. Only the underlying free is listed. No foreign CUDA behavior is assumed.

**REV3-F06.** The five rows at :591-595 are marked carried from F1 at :285-341. Reading fixed_this_round as F2's change inventory overcounts it by five. I used the actual diff for attribution.

### 4. Scope and last error

**Source and supplied CPU receipts.** bp_op_timing.h:109-113 compares the uncaught count to the construction count. On an increase, drop and quiet are noexcept. The stack search handles a missing or disabled index. The loop checks emptiness before back, pops descending indices and erases only after reading the top. Row contains a standard string, plain samples, numbers and raw handles. Moving the remaining rows needs no throwing user code. Each failed destroy immediately calls cudaGetLastError independently. A completed child may shift in rows, but every still-open ancestor has a smaller index. No past-stack access or double destruction found for normally nested engine scopes.

On normal exit, begin, sample, end and the accepted wall helpers use :32-36. The unchanged cudaGetErrorString message becomes a runtime_error before consume and throw. A host allocation failure constructing the report can precede consumption, as specified by the existing report-first convention at kernels.cu:412-419. The stack mismatch is a logic diagnostic with no failed CUDA call.

GG_CPU_ROWS.json:769-924 shows begin, end and normal scope preserved `invalid argument` with slot 1 to 0. Nested and unwind child exits went from -6 to 0. G propagated `invalid argument` and `eng8af2 replay refusal` respectively with slot zero. The latter records four injected failures. These are supplied CPU receipts.

**REV3-F05.** A manual child is a different case. With timing enabled, checkpoint replay at bindings.cpp:209-213 can call the exposed bp_begin at :2711 and raise before bp_end. For parent i and child i+1, drop pops and erases i+1 without either destroy because top differs from index. Row has no owning destructor. The handle is lost even though no end was attempted. Only i gets both destroys. This can repeat. Numeric tokens are rows.size(), so if the caller retains the orphan token and later tries to close it when a fresh top has the same number, end accepts it and closes that unrelated timer. This requires an unbalanced manual timer.

There is a further ownership boundary. The binding at :2712 accepts a raw index. If a callback manually ends its own enclosing engine row by guessing the top index, a successful first destroy and failed second destroy at :84 leave start non-null. The resulting exception reaches that very Scope's drop, which attempts start again at :98. This requires manually ending a row the callback did not open. It is not the ordinary nested failure path, where the parent skips destruction of the child. No runtime reproduction attempted.

### 5. Regression check

**Source and CPU receipts.** No new wrong tensor value found for ordinary integer inputs. The finite-V matmul at functional.py:276-278 is unchanged. No GPU bitwise claim. **REV3-F03** is a message regression. For `class Size(int, enum.Enum)` with THREE=3 and NEG=-1 the F geometry and negative-window expressions format the members directly. G formats their normalized ints at :271,275. The suffixes change from `(got Size.THREE)` and `(got Size.NEG)` to `(got 3)` and `(got -1)`. Neither fits an R-G5 exception. F expressions were evaluated from the diff. Only G was imported. REV3-F02 also changes the outcome for a NumPy subclass whose int conversion worked in F.

GG3_CPU_COMPARE.json:2-42 uses E/F labels for actual F/G paths. Of 6,250 old IDs none changed. All 59 additions match INTENDED_CHANGES.json:18-87,151-155, with 58 passes and one skip. Both sides report 2,451 failures and the same test_selector_accuracy.py collection error. This demonstrates parity only. GG_CPU_ROWS.json:2-3 records F 35 passed and 23 failed, G 58 passed. The detailed message changes were confined to huge values, 41 digits and durations. MUTANT_RESULTS.json:23,59,95,102-109,134 records mG1-mG4 killed and only packaging for mG5.

### 6. New defects

No new wrong production tensor result, abort, past-end access or unconsumed runtime status demonstrated on the engine paths. The new test, argument diagnostics, indirect census coverage and manual event lifecycle have the issues listed above. Not claimed fixed beyond the named dispositions.

## Operand census

- No package call to public Python tc.causal_pv. tensor_cuda/tensor_cuda/__init__.py:1555,1567 exports functional.py:253. The distinct private _causal_pv is called at functional.py:316,339 and quant.py:331. The separate native causal_pv at src/matmul.cu:373 is called at src/gemm_apa.cu:737.
- The sole package _masked_pv call is scaled_dot_product_attention at functional.py:338. The new test calls it at test_eng8a_gpu.py:424.
- All four bp::Scope sites are src/autograd.cpp:88,245 (accumulation and VJP), src/bindings.cpp:209 (checkpoint replay) and src/ops.cpp:1014 (APA forward/replay). The manual interface is at src/bindings.cpp:2707-2727.

## Outside scope

The nan_to_num derivative predates the diff. The finding concerns its interaction with the new test. The lead accepted the shared wall checks, private helper boundary and documented normal-exit profiler limitation. No GPU, sanitizer, suite, stand-in, injected failure, build, speed or promotion work ran here. The six staged lines remain unexecuted by this review.

## Probe commands and outputs

All commands ran from the worktree root under the following environment and wrapper. The visibility census excluded the two forbidden test paths under L74. Only tests matched in the registered roots. No matching test was imported. A separate check of G found no Python source hit. The native module contains the literal from the read-only getenv in bwd_selftest.cpp:153, outside the L58 source roots. That self-test was never invoked. G's module hash matched. Both functional.py files hashed to 33d3db08cede18f137f1195ce315f1b01e6eb7553ad93dd632c23fc21594b109.

```bash
export TMPDIR=/tmp/eng8arev3_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1
timeout 120s nice -n 19 bash -c 'command grep -rn --exclude-dir=support --exclude=test_eng8a_stand_in.py --exclude="*eng8a_stand_in*" CUDA_VISIBLE_DEVICES tensor_cuda/tensor_cuda tensor_cuda/tests' # exit 0
timeout 120s nice -n 19 git --no-optional-locks -C "$PWD" diff 46c650320 261efb7b0 -- tensor_cuda/tensor_cuda/functional.py tensor_cuda/include/tc/bp_op_timing.h tensor_cuda/tests/test_eng8a_gpu.py # exit 0
timeout 120s nice -n 19 sha256sum tensor_cuda/build-eng8a/G/pkg/tensor_cuda/{*.so,functional.py} tensor_cuda/tensor_cuda/functional.py # exit 0
timeout 120s nice -n 19 bash "$TMPDIR/recheck.sh" # exit 0, all five Python invocations exit 0
```

The verified rerun uses PYTHONPATH="$PWD/tensor_cuda/build-eng8a/G/pkg" and python3 -B -P for the inline import check, host.py, edges.py, grad.py and receipts.py. The last two also ran without that PYTHONPATH. All probes exited 0. The printed exceptions are caught probe observations. Scratch scripts and output remain in /tmp/eng8arev3_scratch/. No files removed.

```text
3.12.3 (main, Aug 31 2026, 10:18:26) [GCC 13.3.0] 2.4.2 /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/build-eng8a/G/pkg/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so /mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_s0x/tensor_cuda/build-eng8a/G/pkg/tensor_cuda/functional.py
['tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so', 'tensor_cuda/functional.py', 'tensor_cuda/nn.py', 'tensor_cuda/optim.py', 'tensor_cuda/quant.py', 'tensor_cuda/quantization/affine.py', 'tensor_cuda/quantization/__init__.py', 'tensor_cuda/apa_sp2.py', 'tensor_cuda/apa_packed.py', 'tensor_cuda/apa_decode_session.py', 'tensor_cuda/__init__.py']
(8, 6) (6, 1) cpu cpu
3.12.3 2.4.2 (8, 6) (6, 1) cpu cpu
chunk_rows 8 type refusals OK
ValueError causal_pv: causal PV row geometry: chunk_rows must be a positive divisor of weights' row count 8 (got a negative integer of 16610 bits)
first_query 8 type refusals OK
OverflowError causal_pv: first_query must fit a signed 64-bit integer (got a negative integer of 16610 bits)
window 8 type refusals OK
OverflowError causal_pv: window must fit a signed 64-bit integer (got a negative integer of 16610 bits)
hi/lo vectors matched 10560 REV2 [1, 2, 3, 4, 1, 2, 3, 4]
F expression causal_pv: causal PV row geometry: chunk_rows must be a positive divisor of weights' row count 8 (got Size.THREE) G ('ValueError', "causal_pv: causal PV row geometry: chunk_rows must be a positive divisor of weights' row count 8 (got 3)")
F expression causal_pv: window must be >= 0 (got Size.NEG) G ('ValueError', 'causal_pv: window must be >= 0 (got -1)')
F expression causal_pv: causal PV row geometry: chunk_rows must be a positive divisor of weights' row count 8 (got 3) G ('ValueError', "causal_pv: causal PV row geometry: chunk_rows must be a positive divisor of weights' row count 8 (got 3)")
F expression causal_pv: window must be >= 0 (got -1) G ('ValueError', 'causal_pv: window must be >= 0 (got -1)')
Broken True [('TypeError', 'no index'), ('TypeError', 'no index'), ('TypeError', 'no index')]
Pretender True [('TypeError', "'Pretender' object cannot be interpreted as an integer"), ('TypeError', "'Pretender' object cannot be interpreted as an integer"), ('TypeError', "'Pretender' object cannot be interpreted as an integer")]
F row count 8 (got Size.THREE)
ValueError causal_pv: causal PV row geometry: chunk_rows must be a positive divisor of weights' row count 8 (got 3)
F window must be >= 0 (got Size.NEG)
ValueError causal_pv: window must be >= 0 (got -1)
<class '__main__.Scalar'> True 4
TypeError 'NoneType' object is not callable
TypeError 'NoneType' object is not callable
TypeError 'NoneType' object is not callable
<class '__main__.IndexProxy'> False True 4
ValueError causal_pv: window must be >= 0 (got -1)
exceptional hidden [[0, 1], [1, 1], [1, 0], [1, 0]]
dW per selected row [[6.0, -0.75, inf, 0.25, 1.0, -0.5, 0.0, 0.5], [6.0, -0.75, 0.0, 0.25, 1.0, -0.5, 0.0, 0.5], [6.0, -0.75, 0.0, 0.25, 1.0, -0.5, inf, 0.5], [6.0, -0.75, 0.0, 0.25, 1.0, -0.5, inf, 0.5]]
key 2 weights [0.25, 0.625, 0.125, 0.75] dV identity 1.75 0x3fe00000 constant 0.25 0x3e800000
key 6 weights [0.25, 0.375, 0.625, 0.875] dV identity 2.125 0x40080000 constant 1.5 0x3fc00000
finite forward [-1.59375  2.0625  -1.0625   3.75   ]
45 Counter({'consumes on failure': 25, 'cannot leave the slot set': 12, 'needs the fix': 8}) {'consumes on failure': 25, 'cannot leave the slot set': 12, 'needs the fix': 8}
IDs 59 []
F Counter({'PASSED': 35, 'FAILED': 23})
G Counter({'PASSED': 58})
23 GG1 Counter({(0, 0): 23})
GG1 message changes ['gg1_chunk_rows__huge_neg', 'gg1_chunk_rows__huge_pos', 'gg1_chunk_rows__timedelta_D', 'gg1_chunk_rows__timedelta_ns', 'gg1_first_query__digits41', 'gg1_first_query__huge_neg', 'gg1_first_query__huge_pos', 'gg1_first_query__timedelta_D', 'gg1_first_query__timedelta_ns', 'gg1_window__huge_neg', 'gg1_window__huge_pos', 'gg1_window__timedelta_D', 'gg1_window__timedelta_ns']
gg2_begin [(0, 'invalid argument', 1), (0, 'invalid argument', 0)]
gg2_end [(0, 'invalid argument', 1), (0, 'invalid argument', 0)]
gg2_nested_normal_exit [(-6, None, None), (0, 'invalid argument', 0)]
gg2_scope_normal [(0, 'invalid argument', 1), (0, 'invalid argument', 0)]
gg2_unwind [(-6, None, None), (0, 'eng8af2 replay refusal', 0)]
staged ['gg4_G', 'mut_mG5', 'gpu_G_01', 'gpu_G_02', 'gpu_G_03', 'gpu_G_04']
dict_keys(['mutants'])
```

## Files read

- /mnt/ForgeRealm/HOUSE_RULES.md and the supplied AGENTS instructions and dispatch.
- orders/ENG8A_F2_REV2_FIXES.md, plus relevant sections of orders/ENG8A_F1_REV1_FIXES.md, orders/ENG8A_DEVICE_SLOT_MASK_FIXES.md and orders/ENG8A_REV3_CONFIRM_CODEX.md.
- artifacts/eng8a_rev2/findings.json and the dispositions table in artifacts/eng8a_rev2/REPORT.md.
- artifacts/eng8a_f2/{CLEANUP_CENSUS,GG_CPU_ROWS,GG3_CPU_COMPARE,INTENDED_CHANGES,MUTANTS,MUTANT_RESULTS,GPU_LINES}.json. Only the registered data and outcomes were used.
- Diff and selected source lines in tensor_cuda/tensor_cuda/{functional.py,__init__.py,quant.py}, tensor_cuda/tests/test_eng8a_gpu.py, tensor_cuda/include/tc/{bp_op_timing.h,core.h,autograd.h}, tensor_cuda/src/{autograd.cpp,bindings.cpp,bwd_selftest.cpp,ops.cpp,kernels.cu,matmul.cu,gemm_apa.cu,paint_raster.cu,apa_spo/packed_launcher.cuh,apa_spo/packed_prefill.cuh,apa_spo/eb3.cuh,apa_spo/eb4.cuh}. Some were read only at search hits.
- tensor_cuda/build-eng8a/G/pkg/tensor_cuda/ was checked for visibility overrides. The import list is in the transcript. The extension SHA256 was 00dd20701507fd8999158e7f453e78a25e8864dccd2de82f02f879330dd50fd0.
- The search inventory below covers source and header searches, the Python package scan and L58 tests. Search coverage does not imply a full manual read. No excluded file was opened.

## Prior art

The review uses the orders' scalar clamp and per-row reference (Project-Tensor, 2026), PEP 357 (Travis Oliphant, 2006) for index conversion, PEP 435 (Python Enum, 2013) for integer mixins, and CPython's decimal conversion limit (2022). The gradient calculation applies reverse accumulation (Linnainmaa, 1970) to the seeded row. Unwind reasoning uses C++17 uncaught exception counts (Herb Sutter, N4259, 2014) and NVIDIA CUDA Runtime event and last-error semantics (CUDA 12.6, 2024). The mutant receipts follow mutation testing (DeMillo, Lipton and Sayward, 1978). My contribution is the case selection, source tracing and arithmetic applied to this diff. No new production algorithm proposed. External details unverified — lead to check “PEP 357”, “PEP 435”, “CPython CVE-2020-10735”, “Linnainmaa 1970 reverse accumulation”, “N4259”, “CUDA 12.6 cudaEventDestroy cudaGetLastError” and “DeMillo Lipton Sayward 1978”. No ledger accessed under the blind order.

## Search inventory

```text
tensor_cuda/tensor_cuda/functional.py
tensor_cuda/tensor_cuda/apa_packed.py
tensor_cuda/tensor_cuda/apa_sp2.py
tensor_cuda/tensor_cuda/quant.py
tensor_cuda/tensor_cuda/quantization/affine.py
tensor_cuda/tensor_cuda/quantization/__init__.py
tensor_cuda/tensor_cuda/optim.py
tensor_cuda/tensor_cuda/nn.py
tensor_cuda/tensor_cuda/apa_decode_session.py
tensor_cuda/tensor_cuda/__init__.py
tensor_cuda/include/tc/ops.h
tensor_cuda/include/tc/autograd.h
tensor_cuda/include/tc/core.h
tensor_cuda/include/tc/bp_op_timing.h
tensor_cuda/include/dlpack/dlpack.h
tensor_cuda/src/conv.cu
tensor_cuda/src/apa_sp2.cuh
tensor_cuda/src/bindings.cpp
tensor_cuda/src/terrain_objects.cu
tensor_cuda/src/ops.cpp
tensor_cuda/src/gemm_apa.cu
tensor_cuda/src/paint_inpaint.cu
tensor_cuda/src/apa_sp1_1.cuh
tensor_cuda/src/kernels.cu
tensor_cuda/src/paint_bake.cu
tensor_cuda/src/gemm_apa_refine.cuh
tensor_cuda/src/bwd_selftest.cpp
tensor_cuda/src/dda.cu
tensor_cuda/src/paint_raster.cu
tensor_cuda/src/autograd.cpp
tensor_cuda/src/terrain.cu
tensor_cuda/src/matmul.cu
tensor_cuda/src/apa_spo/d1.cuh
tensor_cuda/src/apa_spo/eb4.cuh
tensor_cuda/src/apa_spo/baseline_dump.cuh
tensor_cuda/src/apa_spo/packed_prefill.cuh
tensor_cuda/src/apa_spo/eb2b.cuh
tensor_cuda/src/apa_spo/eb4_tuning.cuh
tensor_cuda/src/apa_spo/merge.cuh
tensor_cuda/src/apa_spo/packed_launcher.cuh
tensor_cuda/src/apa_spo/launcher.cuh
tensor_cuda/src/apa_spo/parallel.cuh
tensor_cuda/src/apa_spo/eb3_tuning.cuh
tensor_cuda/src/apa_spo/tensor.cuh
tensor_cuda/src/apa_spo/spq4.cuh
tensor_cuda/src/apa_spo/packed.cuh
tensor_cuda/src/apa_spo/eb3.cuh
tensor_cuda/src/apa_spo/spq6.cuh
tensor_cuda/src/apa_spo/eb2b_values.cuh
tensor_cuda/tests/test_apa_p1f1_cpu.py
tensor_cuda/tests/test_bwdf1_zero_extent.py
tensor_cuda/tests/test_eng8a_gpu.py
tensor_cuda/tests/test_eng4_matmul.py
tensor_cuda/tests/test_eng3_host.py
tensor_cuda/tests/test_bwdf2_fixes.py
tensor_cuda/tests/test_dlpack.py
tensor_cuda/tests/test_eng6_operand_contracts.py
tensor_cuda/tests/test_bwdf3_fixes.py
tensor_cuda/tests/test_apa_pf2_nonfinite.py
tensor_cuda/tests/test_bwd_r1_bf16.py
tensor_cuda/tests/test_eng5s_status_checks.py
tensor_cuda/tests/test_apa_p1_tickets.py
tensor_cuda/tests/test_apa_ds1def_host.py
tensor_cuda/tests/test_eng3_f3.py
tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py
tensor_cuda/tests/test_bwdf1_copy_ops.py
tensor_cuda/tests/test_bwd_r1_core.py
tensor_cuda/tests/test_bwdf4_hardening.py
tensor_cuda/tests/test_bwd_r1_hook.py
```

## Probe sources

### recheck.sh

```bash
set -e
export PYTHONPATH="$PWD/tensor_cuda/build-eng8a/G/pkg"
python3 -B -P - <<'PY'
import os,sys
assert os.environ['CUDA_VISIBLE_DEVICES']=='99'
import tensor_cuda as tc
from tensor_cuda import functional as F
import numpy as np
print(sys.version, np.__version__, tc._C.__file__, F.__file__)
print([m.__file__.split("/pkg/")[-1] for n,m in sys.modules.items() if n.startswith('tensor_cuda') and hasattr(m,'__file__')])
w,v=tc.ones(8,6,device='cpu'),tc.ones(6,1,device='cpu')
print(w.shape,v.shape, w.device, v.device)
PY
python3 -B -P "$TMPDIR/host.py"
python3 -B -P "$TMPDIR/edges.py"
python3 -B -P "$TMPDIR/grad.py"
python3 -B -P "$TMPDIR/receipts.py"
```

### host.py

```python
# Prior art. PEP 357 (Oliphant 2006) and R-F1/R-G1 (Project-Tensor 2026).
# Compare Build G with the orders' scalar expression. Cases chosen here.
import os, sys, enum, operator
assert os.environ["CUDA_VISIBLE_DEVICES"] == "99"
import numpy as np
import tensor_cuda as tc
from tensor_cuda import functional as F
assert "/build-eng8a/G/pkg/" in tc._C.__file__ and "/build-eng8a/G/pkg/" in F.__file__
w,v=tc.ones(8,6,device="cpu"),tc.ones(6,1,device="cpu")
print(sys.version.split()[0], np.__version__, w.shape,v.shape,w.device,v.device)
args=dict(chunk_rows=4,first_query=0,window=0)
def refusal(name,x):
    try: tc.causal_pv(w,v,**{**args,name:x})
    except Exception as e: return type(e).__name__,str(e)
    raise AssertionError(name)
for name in args:
    for x in [np.timedelta64(4,"D"),np.timedelta64(4,"ns"),np.timedelta64("NaT"),True, np.bool_(False),4.0,"4",np.array(4)]:
        typ,msg=refusal(name,x)
        assert typ=="TypeError" and msg.startswith("causal_pv: "+name),msg
    print(name, "8 type refusals OK")
    for n in [10**40-1,10**40,10**5000]:
        for x in (n,-n):
            typ,msg=refusal(name,x)
            assert typ==("ValueError" if name=="chunk_rows" else "OverflowError")
            desc=str(x) if n<10**40 else "a %s integer of %s bits"%("positive" if x>0 else "negative",n.bit_length())
            assert "causal_pv" in msg and name in msg and "(got "+desc+")" in msg
    print(typ,msg)
M=2**63-1
types=[int,np.int8,np.int16,np.int32,np.int64,np.longlong,np.uint8,np.uint16,np.uint32,np.uint64,np.ulonglong]
count=0
with np.errstate(all="raise"):
    for t in types:
        for size in (1,2,4,8):
            for k in (1,6,8,2**31-1):
                for q in (-M-1,-size-2,-size-1,-size,-1,0,1,k-1,k,k+1,M-1,M):
                    for win in (0,1,4,7,M):
                        c,f,a=[operator.index(t(x) if 0<=x<=8 else x) for x in (size,q,win)]
                        assert all(type(x) is int for x in (c,f,a))
                        hi=F._causal_hi(f,8,c,k)
                        lo=np.maximum(0,hi-a) if a>0 else np.zeros_like(hi)
                        target=[min(k,max(0,q+r%size+1)) for r in range(8)]
                        assert hi.tolist()==target and lo.tolist()==[max(0,h-win) if win else 0 for h in target]
                        count+=1
print("hi/lo vectors matched",count,"REV2", F._causal_hi(0,8,operator.index(np.uint8(4)),6).tolist())
# Prior art. R-G5 (Project-Tensor 2026). Evaluate the F diagnostic expressions only.
class Size(int,enum.Enum):
    THREE=3
    NEG=-1
for name,x in [("chunk_rows",Size.THREE),("window",Size.NEG),("chunk_rows",np.uint64(3)),("window",np.int8(-1))]:
    old=("causal_pv: causal PV row geometry: chunk_rows must be a positive divisor of weights' row count 8" if name=="chunk_rows" else "causal_pv: window must be >= 0")+f" (got {x})"
    print("F expression",old,"G",refusal(name,x))
class Broken(np.int64):
    def __index__(self): raise TypeError("no index")
class Pretender:
    @property
    def __class__(self): return int
for x in [Broken(4),Pretender()]:
    print(type(x).__name__,isinstance(x,(int,np.integer)),[refusal(name,x) for name in args])
```

### edges.py

```python
# PEP 357 (Oliphant 2006) and Python Enum PEP 435 (Furman et al. 2013).
# Compare F's predicates and format operations with actual G diagnostics.
import os,enum,operator
assert os.environ["CUDA_VISIBLE_DEVICES"]=="99"
import numpy as np
import tensor_cuda as tc
w,v=tc.ones(8,6,device="cpu"),tc.ones(6,1,device="cpu")
class Size(int,enum.Enum):
    THREE=3
    NEG=-1
class Scalar(np.int64):
    __index__=None
class IndexProxy:
    @property
    def __class__(self): return int
    def __index__(self): return 4
def call(**kw):
    try: tc.causal_pv(w,v,**dict(dict(chunk_rows=4,first_query=0,window=0),**kw))
    except Exception as e: print(type(e).__name__,e)
for x in [Size.THREE,Size.NEG]:
    assert isinstance(x,int) and not isinstance(x,bool)
    assert -2**63<=int(x)<2**63
    if x<0:
        print(f"F window must be >= 0 (got {x})")
        call(window=x)
    elif w.shape[-2]%x!=0:
        print(f"F row count {w.shape[-2]} (got {x})")
        call(chunk_rows=x)
x=Scalar(4)
print(type(x),isinstance(x,np.integer),int(x))
for name in ("chunk_rows","first_query","window"):
    call(**{name:x},**({"window":-1} if name!="window" else {"chunk_rows":3}))
p=IndexProxy()
print(type(p),issubclass(type(p),(int,np.integer)),isinstance(p,int),operator.index(p))
call(chunk_rows=p,window=-1)
```

### grad.py

```python
# Reverse accumulation (Linnainmaa 1970), chain rule at the seeded R-G2 data.
# Local application of ops.cpp:251-255,897-902 to each exceptional column.
import numpy as np
rng=np.random.default_rng(20261214+29)
w=(rng.integers(1,8,(1,1,4,8))/8).astype(np.float32)[0,0]
v=(rng.integers(-8,9,(1,1,8,4))/4).astype(np.float32)[0,0]
v[[2,6]]=np.inf
vis=[range(4),range(3,5),range(4,8),range(6,8)]
hidden=np.array([[j in (2,6) and j not in row for j in range(8)] for row in vis])
print("exceptional hidden",hidden[:,[2,6]].astype(int).tolist())
print("dW per selected row",np.where(hidden,0,v.sum(1)).tolist())
for j in (2,6):
    a=w[:,j].sum()
    b=w[~hidden[:,j],j].sum()
    print("key",j,"weights",w[:,j].tolist(),"dV identity",float(a),hex(int(a.view(np.uint32))),"constant",float(b),hex(int(b.view(np.uint32))))
print("finite forward",w[1]@np.where(hidden[1,:,None],0,v))
```

### receipts.py

```python
# Project-Tensor GG1-GG6 (2026). Check reported IDs, counts and per-row status.
import json,collections,pathlib
def get(name):
    return json.loads((pathlib.Path("artifacts/eng8a_f2")/(name+".json")).read_text())
c=get("CLEANUP_CENSUS")
print(len(c["rows"]),collections.Counter(x["classification"] for x in c["rows"]),c["counts"])
r=get("GG_CPU_ROWS")
ids=get("INTENDED_CHANGES")
assert set(ids["per_id_ruling"])=={i for f in ids["changes"] for i in f["test_ids"]}
assert {x.split("::")[1] for x in ids["changes"][0]["test_ids"]}==set(r["G_tests"])==set(r["F_tests"])
print("IDs",len(ids["per_id_ruling"]),get("GG3_CPU_COMPARE")["existing_ids_changed"])
for build in ["F","G"]:
    print(build,collections.Counter(r[build+"_tests"].values()))
ref={k:v for k,v in r["rows"].items() if k.startswith("gg1")}
print(len(ref),"GG1",collections.Counter((v["G"]["calls"],v["G"]["slot_after"]) for v in ref.values()))
print("GG1 message changes",[k for k,v in ref.items() if v["G"]["message"]!=v["F"]["message"]])
for k,v in r["rows"].items():
    if k.startswith("gg2"):
        print(k,[(d["child_exit"],d["message"],d["slot_after"]) for d in (v["F"],v["G"])])
print("staged",get("GPU_LINES")["order"])
print(get("MUTANT_RESULTS").keys())
```

