# ENG8A-REV2 · RED · 2026-12-15

**Build F regresses a valid NumPy unsigned chunk size.** For eight rows, six keys and `chunk_rows=np.uint8(4)`, key 5 becomes visible on every row at `first_query=0`. E and exact arithmetic hide it on all eight. The host calculation reproduced this. The device result follows from the changed selection path by inspection.

Six fixes confirmed, three partial. One BLOCKING and four MAJOR findings, including a census defect. No approval or GPU verdict. Baseline `9ab44bb16`, fix `46c650320`. Paths below are relative to the dispatched worktree. Bare source names refer to `tensor_cuda/src/`, Python package names to `tensor_cuda/tensor_cuda/`, test names to `tensor_cuda/tests/`, receipt names to `artifacts/eng8a_f1/`. The ruling numbers refer to `orders/ENG8A_F1_REV1_FIXES.md`.

## REV1 dispositions

| ID | Verdict | Source and evidence |
|---|---|---|
| F01 | PARTLY FIXED | functional.py:234-237,245-246,261-272 and matmul.cu:308-319. The two old signed-endpoint failures clear. Unsigned chunk sizes break the Python clamp. See REV2-F01. |
| F02 | FIXED | functional.py:75,186,215-230,279,305-310,326. The sole caller passes query L. GF_CPU_ROWS.json:251-454 confirms the broadcast case and equal-L control. |
| F03 | FIXED | bwd_selftest.cpp:66-72,114-121,152-167. The failed record and both status reports consume. GF_CPU_ROWS.json:455-547 confirms slot 0, next upload/add ok and equal text. |
| F04 | FIXED | kernels.cu:6670-6685. Both event destroys consume independently, without throwing. GF_CPU_ROWS.json:610-671 shows the false normal-path raise disappears and the unwind message survives. |
| F05 | PARTLY FIXED | functional.py:245-264. All six GF2 refusal rows precede CUDA, both first-query endpoints pass. The new range guard can lose the required argument name. See REV2-F03/F04. |
| F06 | PARTLY FIXED | test_eng8a_gpu.py:306-315,331-354,357-381. Both rows reach selection by inspection. Only the causal row checks dWeights. Both references retain visible infinities. |
| F07 | FIXED | ops.cpp:680-707,777-785. Both switches, device query and free consume on failure. GF_CPU_ROWS.json:548-609 covers query and free. |
| F08 | FIXED | GF_CPU_ROWS.json:238-245,1822-2061. Zero reported misalignments and successful recovery in the requested families. Receipt-only conclusion, single thread. |
| F09 | FIXED | functional.py:243-244 and scripts/eng6_probe.py:124-132. One line and a trailing-flag guard with usage and exit 2. GF_CPU_ROWS.json:246-247. |

## New findings by severity

| Severity | ID | File and line | Failure |
|---|---|---|---|
| BLOCKING | REV2-F01 | tensor_cuda/tensor_cuda/functional.py:236 | Unsigned negation exposes hidden keys or raises after scanning. |
| MAJOR | REV2-F02 | tensor_cuda/tests/test_eng8a_gpu.py:381 | A wrong masked dWeights can pass. References at lines 313-314 also use visible infinities. |
| MAJOR | REV2-F03 | tensor_cuda/tensor_cuda/functional.py:252 | Formatting an oversized integer replaces the named range refusal. |
| MAJOR | REV2-F04 | tensor_cuda/tensor_cuda/functional.py:251 | NumPy durations can trigger an unnamed conversion error or pass through. |
| MAJOR | REV2-F05 | artifacts/eng8a_f1/CLEANUP_CENSUS.json:11 | Missing cleanup classifications under R-F3. No newly dirty slot found there. |

Full producing paths are in [findings.json](findings.json). REV2-F05 concerns the required receipt. F03, F04 and F07 above assess their individual product sites.

## Answers and evidence

### 1. Bounds

**Source and host arithmetic.** Let C be the positive chunk size. For a non-empty valid scan, C divides M and C, M and S are at most INT_MAX (functional.py:260-268, matmul.cu:118-122,364-380). With exact scalar arithmetic, a first below −C−1 and its substitute both clip to zero even at r=C−1. A first above S and its substitute both clip to S even at r=0. All other first values are unchanged. The lower clamp endpoint is at least −2147483648. The sum including +1 is in [−2147483647, 4294967294]. C++ widens before negation and keeps the sum in int64 until clipping. Its r and end loops stay within C (matmul.cu:317-329). No signed overflow in that expression. The host model checked 231 boundary cases, including INT_MAX dimensions.

Window does not enter hi. For Python's positive signed-64 window, hi minus int(window) is at least −9223372036854775807 for integral hi. Zero selects lo=0. Negative windows remain invalid at functional.py:258-259. C++ takes an **int** window (matmul.cu:309,319,373-374). Positive int subtraction fits, and nonpositive windows bypass subtraction. This establishes hi for every int64 first independently of window. It does not establish an int64 C++ window API.

**REV2-F01.** The new Python lower endpoint uses the original NumPy scalar. `-np.uint8(4) - 1` is 251 on NumPy 2.4.2. For S=6 the inner clamp then yields 6 even at INT64_MIN. At first=0 the E expression gives [1,2,3,4,1,2,3,4], F gives eight sixes. Use CUDA float32 W[8,6] all ones and V[6,1] zero except +inf at key 5. The scan finds key 5. F sends one all-visible pattern through functional.py:198-207 and multiplies with +inf, whereas E zeroes that entry. Expected eight zeros, inferred eight +inf. All four unsigned widths fail. With NumPy overflow set to raise, a valid call instead fails at line 236 after line 264. The signed sweep matched 1,040 hi arrays and 5,200 lo arrays. These are sampled checks, with E's expression taken from the diff.

### 2. Masked PV and callers

**Source and receipts.** At functional.py:279,305-310 the score mask uses L from query before mask addition. Line 75's upper triangle starts at column S−L+i+1. Line 229 uses the equivalent strict inequality j>S−L+i. The mask is combined by broadcast, then line 186 broadcasts to weights' leading axes and rows. Equal row counts substitute the same integer into unchanged code. The finite fast path at 217-219 is identical. GF_CPU_ROWS.json:251-454 records hidden flags for key 3, with 1 meaning hidden. L=1 goes from 1110 to 0000 and L=4 stays 1110.

**Operand census.** The public Python function is defined at functional.py:243 and exported at __init__.py:1555,1567. No in-package invocation of that public function was found. The only call to _masked_pv is composed SDPA at functional.py:326. The distinct private _causal_pv at :151 has calls at :304,327 and quant.py:331. C++ causal_pv at matmul.cu:373 is called only at gemm_apa.cu:737, reached from the ordinary and cached bindings at bindings.cpp:2537-2561. It dispatches to causal_pv_typed at matmul.cu:380-382. For valid geometry first is S−full_lq+chunk_row0, in [0,S−cs.L] (gemm_apa.cu:105-109,655-673). The staged test at test_eng8a_gpu.py:385-405 uses 0 and 60 for S=64,L=4.

### 3. Error slot and cleanup census

**Source.** bwd_selftest.cpp:118-120 and :165-167 construct the original report from the original status, consume, then throw. The latter keeps the count error even after a failed version probe. The catch at :69-71 consumes before storing detail, including when building the device report failed. The timer at kernels.cu:6682-6685 checks each event independently on normal and exceptional exit. BackwardGemm at ops.cpp:697-707 consumes before either early return and after failed free or restore. Neither destructor introduces a throw. cublasDestroy at :705 is a library call outside the direct runtime classification. Slot consumption does not promise recovery from a sticky device fault.

**Byte comparison of GF_CPU_ROWS.json.** Each F slot and post-upload slot was zero and every F upload/add succeeded. Comparing both message and returned_detail including nulls gives the following.

| Lines | Case | E slot → F | Text in both builds unless specified |
|---|---|---|---|
| 455-485 | driver version | 35 → 0 | `cudaGetDeviceCount: CUDA driver version is insufficient for CUDA runtime version` |
| 486-516 | device query | 1 → 0 | `cudaGetDevice: invalid argument` |
| 517-547 | report allocation | 1 → 0 | `std::bad_alloc` |
| 548-609 | GEMM free and query | 1 → 0 each | `matmul backward: cublasSetWorkspace: an internal operation failed` |
| 610-640 | normal timer | 0 → 0 | E raised `CUDA error at apa_selective_int4: invalid argument`. F returned successfully. |
| 641-671 | timer unwind | 1 → 0 | `APAMQ-DF1 CUDA event completion failed` |

All six retained texts match byte for byte. The literal all-seven equality check is false at GF_CPU_ROWS.json:2069. The missing seventh message was the F04 misattribution itself. No surviving raise was reworded. Both failed device switches in the GEMM destructor are source-only checks.

**REV2-F05.** CLEANUP_CENSUS.json:11-300 covers the direct destructor and catch calls I found, including the two event catches at kernels.cu:4166-4167,4369-4370, Storage and drain at :374-405,586-632, the guard destructor at :456-465, ticket cleanup at apa_spo/eb3.cuh:845,851-852, the session deleter at apa_spo/packed_launcher.cuh:69-89 and the stream fence at bindings.cpp:543-555. It is incomplete as a cleanup inventory.

| Missing or inaccurate path | Classification by inspection |
|---|---|
| kernels.cu:216-225,245,255-266 and apa_spo/packed_launcher.cuh:103-109 | Cache trim on pool disable and OOM cleanup. Device, pool and trim failures consume. The two retries consume allocation failure and use check_cuda_status for the drain (:166-172). Pool setup :200-213 also consumes, separately from cleanup. |
| kernels.cu:446-454 | Explicit success-path guard restore calls cudaSetDevice and consumes via :416-423 when raising. The census at :66 lists the destructor only. |
| apa_spo/eb3.cuh:155-162,1154-1156 and eb4.cuh:850-852 | Under TC_APA_P1_TEST_HOOKS the timeout cleanup resets tickets and synchronizes before throwing. Failures go through throw_after_consuming. No claim that this conditional hook ran in F. |
| kernels.cu:5901-5914 | Offending embedding index resets the record before refusing. The asynchronous reset is checked at :166-172. |
| bindings.cpp:1667-1668,1745,1758-1785,1802,1822 | Exit reporting also uses cudaGetErrorName/String to describe stored codes. No status-bearing cleanup call in those lookups. The catches themselves do not call them. |
| CLEANUP_CENSUS.json:14 vs kernels.cu:6662-6669 | A failed constructor does not run that object's destructor. The failure helper consumes. The destructor applies after completed construction, including finish failure. |
| CLEANUP_CENSUS.json:184-200,254-260 vs bindings.cpp:423-456,742,952-955 | The export context owns Storage directly. Capsule callbacks delegate to the listed deleters. A foreign deleter runs in the try at :952, outside engine slot guarantees. |

No missing failure consume found in those engine cleanup calls. Some receipt line pointers are approximate, e.g. drain consumes at :396,402, session restore at :86 and stream fence throw at :555.

### 4. Refusals

**Source and CPU evidence.** functional.py:245-263 checks integer and Tensor types, range, both rank ceilings, weights rank floor, negative window and divisibility before the first possible scan at :264. The rank constant matches tensor_cuda/include/tc/core.h:27. Bad operand plans return without scanning and matmul refuses before allocation (matmul.cu:92-168,174-183,364-367). GF_CPU_ROWS.json:672-941 shows six zero-call refusals and successful INT64_MIN/MAX first and INT64_MAX window. No new rejection of those endpoints. A negative window remains refused. REV2-F01's post-scan arithmetic error is separate from these explicit refusals.

**REV2-F03/F04.** R-F4 lines 93-94 also require a diagnostic naming causal_pv and the argument. Python 3.12.3 with a 4,300-digit limit fails while formatting 10**5000 for either field. NumPy duration scalars satisfy isinstance(arg,np.integer). A day-unit scalar triggers a generic TypeError in the new conversion. A nanosecond scalar passes it. The CPU tensor check in types.py unexpectedly reached matmul on the latter and returned `CUDA error at matmul: no CUDA-capable device is detected` with devices hidden. No device work ran. The changed site is the unlabelled conversion. Existing acceptance of NumPy's wider type category is distinguished below.

### 5. Autograd

**Source and host counterexample.** Both rows use trainable inputs with non-finite keys 2 and 6. Their hidden sets in row order are {6}, {2,6}, {2}, {2}. With default grad mode (autograd.cpp:17,104-116), functional.py:186-211 reaches the three-pattern selection at :209 and product selection at :211. The masked row obtains trainable weights through :129-131,296,310,324. The PV reference at test_eng8a_gpu.py:306-315 independently slices, inserts constant zeros for hidden keys, concatenates and multiplies per row. Masked SDPA shares _guarded_softmax, never _pv_hiding in the reference.

The causal row compares dWeights and dValue directly at :354 with dtype, shape and float32 bit checks (:28-30,322-328). No zero-sum finite key in its seeded data. Removing the detach as in mF6 exposes unselected 0×inf contributions to dWeights. A failure is expected, untested on device.

**REV2-F02.** The masked row compares dQuery and dValue at :381. A wrong selection detaching only finite key 5 on row 1 preserves forward values and dValue. Its dWeights goes from −3 to 0. Row 1 has probabilities 0.5 at keys 3 and 4 only. The exponential is zero at key 5, so both gradients give identical dScores, even the zero sign, and identical dQuery (gradient.py, ops.cpp:79-86,102-105,1118-1124). This can pass a wrong selection. The registered mF6 dropping every detach is a different error. Neither row meets a literal finite-only reference condition at order line 102. Their reference keeps visible +inf in rows 0,2,3 at test_eng8a_gpu.py:313-314,343-352,369-379. The lead must reconcile that condition with exercising visible non-finite keys. No tolerance was assumed.

### 6. Stand-in and CLI

GF_CPU_ROWS.json:1822-1851 reports misaligned=0 for both arms. The single-thread receipt supports the 256-byte check, with no independent allocator source inspection or before/after alignment contrast. Lines 1852-2061 cover both default-pool failures, four guard unwind cases and the extra failed restore. Device 1 is restored except the deliberate restore failure, which leaves 0. Both arms have clean slots and successful upload/add. The docstring is one line. A terminal --shim-dir emits usage and `error: --shim-dir needs a directory` and raises SystemExit(2) before indexing. GF_CPU_ROWS.json:246-247 reports the two F checks passing. The CLI was not invoked in this review.

### 7. Regressions

REV2-F01 changes E-correct results and adds a reachable FloatingPointError outside R-F4. R-F7 explicitly requires the CLI SystemExit. The false timer exception disappears. No other surviving product message change identified outside R-F4. Finite V still returns matmul directly for valid operands. Bitwise GPU parity remains unverified.

GF5_CPU_COMPARE.json:4-42 records 6,199 E and 6,250 F IDs, zero existing outcome changes, 37 added passes and 14 added skips matching INTENDED_CHANGES.json:18-96. Both have 2,451 failures and the test_selector_accuracy.py collection error. This is a comparison, not a clean suite. MUTANTS.json:5-124 and MUTANT_RESULTS.json:137,213,254,261-269,305,357,401 record CPU kills for mF1/2/3/4/5/7. GPU_LINES.json:5-15,23-180 stages nine lines including GPU mF2 and mF6. There is no mF6 kill result in the supplied receipt.

### 8. New defects and limits

The new wrong result is REV2-F01. No new abort, out-of-range access or engine cleanup slot left set was identified in the fix diff. REV2-F02 through F05 concern the gradient checks, refusal contract and census. No GPU execution, suite run, stand-in execution, fault injection, compilation, speed or promotion review.

## Outside scope · not claimed fixed

- functional.py:319-322 still reshapes using query L under no-grad causal_softmax. A 1-to-4 mask expansion can fail before _masked_pv. This predates F.
- bindings.cpp:2539-2555 narrows window to int. gemm_apa.cu:107 tests row0+L in signed arithmetic before the new clamp. With row0=INT64_MAX and L=4 this expression can overflow. Both precede the changed bounds and are unchanged.
- The permissive np.integer predicate and chunk remainder at functional.py:246,261 predate F. Duration chunk sizes reach a NumPy remainder error. The CPU-matmul fallback for nonempty host inputs at matmul.cu:209-248 also predates F.
- The report-first convention can retain a slot if building the driver report itself runs out of memory before bwd_selftest.cpp:166. That probe at :176 is outside check(). GF1's allocation case covers the caught device report, not this compound failure. No new path attributed to F. The timer constructor does not release already-created event handles on incomplete construction. The registered timing-header residual was excluded.

## Review ledger and probe commands

The dispatched REV2 order is the registration. The first read was /mnt/ForgeRealm/HOUSE_RULES.md, followed by the named mechanism order. A preliminary directory listing returned 2 because artifacts/eng8a_rev2 did not exist. It was created for delivery. No git writes, product edits, deletes or moves. No subagents. Scratch retained in /tmp/eng8arev2_scratch/ for reproduction. Only host.py, gradient.py, types.py and causal.py there are disposable after review.

The following is the equivalent shell environment and command list from the worktree root. Each command ran in a foreground shell under `timeout 300s nice -n 19 bash --noprofile --norc -c` with the exports already set. Script sources are included below. The first visibility grep was filtered to honor L74 and the sealed-document exclusions. Its hits were test files only. The Build F Python grep exited 1 for no hits. No hit was imported.

```bash
export TMPDIR=/tmp/eng8arev2_scratch CUDA_VISIBLE_DEVICES=99 PYTHONDONTWRITEBYTECODE=1
grep -rn --exclude-dir=support --exclude='*test_eng8a_stand_in*' --exclude='LEDGER*' --exclude=CHANGELOG.md 'CUDA_VISIBLE_DEVICES' tensor_cuda/tensor_cuda tensor_cuda/tests  # exit 0
git --no-optional-locks -C "$PWD" diff 9ab44bb16 46c650320 -- tensor_cuda/src tensor_cuda/tensor_cuda/functional.py scripts/eng6_probe.py tensor_cuda/tests/test_eng8a_gpu.py  # exit 0
sha256sum tensor_cuda/build-eng8a/F/pkg/tensor_cuda/{*.so,functional.py} tensor_cuda/tensor_cuda/functional.py  # exit 0
grep -rn --include='*.py' 'CUDA_VISIBLE_DEVICES' tensor_cuda/build-eng8a/F/pkg  # exit 1, no hits
PYTHONPATH="$PWD/tensor_cuda/build-eng8a/F/pkg" OPENBLAS_NUM_THREADS=1 python3 -B -P - <<'PY'  # exit 0
import numpy as np, tensor_cuda as tc
print(np.__version__,tc.__file__)
for t in [int,np.int8,np.uint8,np.int32,np.uint32,np.int64,np.uint64]:
 c=t(4)
 print(t.__name__, -c-1,tc.functional._causal_hi(0,8,c,6),tc.functional._causal_hi(-2**63,8,c,6))
PY
PYTHONPATH="$PWD/tensor_cuda/build-eng8a/F/pkg" OPENBLAS_NUM_THREADS=1 python3 -B -P "$TMPDIR/host.py"  # exit 0
PYTHONPATH="$PWD/tensor_cuda/build-eng8a/F/pkg" OPENBLAS_NUM_THREADS=1 python3 -B -P "$TMPDIR/gradient.py"  # exit 0
PYTHONPATH="$PWD/tensor_cuda/build-eng8a/F/pkg" OPENBLAS_NUM_THREADS=1 python3 -B -P "$TMPDIR/types.py"  # exit 0
PYTHONPATH="$PWD/tensor_cuda/build-eng8a/F/pkg" OPENBLAS_NUM_THREADS=1 python3 -B -P "$TMPDIR/causal.py"  # exit 0
```

Visibility grep hit files
```text
tensor_cuda/tests/test_apa_ds1def_host.py
tensor_cuda/tests/test_apa_p1_tickets.py
tensor_cuda/tests/test_apa_p1f1_cpu.py
tensor_cuda/tests/test_apa_pf2_nonfinite.py
tensor_cuda/tests/test_bwd_r1_bf16.py
tensor_cuda/tests/test_bwd_r1_core.py
tensor_cuda/tests/test_bwd_r1_hook.py
tensor_cuda/tests/test_bwd_r4_checkpoint_revision.py
tensor_cuda/tests/test_bwdf1_copy_ops.py
tensor_cuda/tests/test_bwdf1_zero_extent.py
tensor_cuda/tests/test_bwdf2_fixes.py
tensor_cuda/tests/test_bwdf3_fixes.py
tensor_cuda/tests/test_bwdf4_hardening.py
tensor_cuda/tests/test_dlpack.py
tensor_cuda/tests/test_eng3_f3.py
tensor_cuda/tests/test_eng3_host.py
tensor_cuda/tests/test_eng4_matmul.py
tensor_cuda/tests/test_eng5s_status_checks.py
tensor_cuda/tests/test_eng6_operand_contracts.py
tensor_cuda/tests/test_eng8a_gpu.py
```

The Build F module SHA-256 matched e34fea05f1e6c00a7d3bd8f282f90154e954a34d35b7365b3083e155c0e60208. Both functional.py hashes were b3e982f236d55acfd360ae7b161b88bb42536deae6dcea51ed6f0cfd0c4ad619.

Initial inline probe output, paths abbreviated. Both the direct negation and functional.py:236 warned `RuntimeWarning: overflow encountered in scalar negative`.

```text
2.4.2 tensor_cuda/build-eng8a/F/pkg/tensor_cuda/__init__.py
int -5 [1 2 3 4 1 2 3 4] [0 0 0 0 0 0 0 0]
int8 -5 [1 2 3 4 1 2 3 4] [0 0 0 0 0 0 0 0]
uint8 251 [6 6 6 6 6 6 6 6] [6 6 6 6 6 6 6 6]
int32 -5 [1 2 3 4 1 2 3 4] [0 0 0 0 0 0 0 0]
uint32 4294967291 [6 6 6 6 6 6 6 6] [6 6 6 6 6 6 6 6]
int64 -5 [1 2 3 4 1 2 3 4] [0 0 0 0 0 0 0 0]
uint64 18446744073709551611 [6. 6. 6. 6. 6. 6. 6. 6.] [6. 6. 6. 6. 6. 6. 6. 6.]
```

Output of host.py, gradient.py and causal.py, repeated together with the same results. GF1 columns are E slot, F slot, next F upload/add, exact equality. GF8 pairs are E then F with misaligned, slot, upload/add and device. In the first derivative example key 0 changes a zero sign. Key 5 preserves all bits.

```text
Python 3.12.3 NumPy 2.4.2 digits 4300
signed hi arrays 1040 lo arrays 5200 mismatches 0
signed -9223372036854775808 [0, 0, 0, 0, 0, 0, 0, 0]
signed 9223372036854775804 [6, 6, 6, 6, 6, 6, 6, 6]
signed 9223372036854775807 [6, 6, 6, 6, 6, 6, 6, 6]
C++ expression host model 231 ok, preclip range -2147483647 4294967294
uint8 floor 251 E [1, 2, 3, 4, 1, 2, 3, 4] F [6, 6, 6, 6, 6, 6, 6, 6] F(min) [6, 6, 6, 6, 6, 6, 6, 6]
uint8 FloatingPointError overflow encountered in scalar negative
uint16 floor 65531 E [1, 2, 3, 4, 1, 2, 3, 4] F [6, 6, 6, 6, 6, 6, 6, 6] F(min) [6, 6, 6, 6, 6, 6, 6, 6]
uint16 FloatingPointError overflow encountered in scalar negative
uint32 floor 4294967291 E [1, 2, 3, 4, 1, 2, 3, 4] F [6, 6, 6, 6, 6, 6, 6, 6] F(min) [6, 6, 6, 6, 6, 6, 6, 6]
uint32 FloatingPointError overflow encountered in scalar negative
uint64 floor 18446744073709551611 E [1, 2, 3, 4, 1, 2, 3, 4] F [6, 6, 6, 6, 6, 6, 6, 6] F(min) [6, 6, 6, 6, 6, 6, 6, 6]
uint64 FloatingPointError overflow encountered in scalar negative
first_query OverflowError causal_pv: first_query must fit a signed 64-bit integer (got -9223372036854775809)
first_query OverflowError causal_pv: first_query must fit a signed 64-bit integer (got 9223372036854775808)
first_query ValueError Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to increase the limit
first_query TypeError int() argument must be a string, a bytes-like object or a real number, not 'datetime.timedelta'
window OverflowError causal_pv: window must fit a signed 64-bit integer (got -9223372036854775809)
window OverflowError causal_pv: window must fit a signed 64-bit integer (got 9223372036854775808)
window ValueError Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to increase the limit
window TypeError int() argument must be a string, a bytes-like object or a real number, not 'datetime.timedelta'
SDPA row 1 dW [0.75, 0.5, 0.0, -2.75, 3.5, -3.0, 0.0, -3.0] alternative [0.0, 0.5, 0.0, -2.75, 3.5, -3.0, 0.0, -3.0] dScores [0.0, 0.0, -0.0, -1.5625, 1.5625, -0.0, -0.0, -0.0] same bits False
f02_sdpa_lq1 [[1, 1, 1, 0], [0, 0, 0, 0]]
f02_sdpa_lq4 [[1, 1, 1, 0], [1, 1, 1, 0]]
gf1_bwd_driver_version 35 0 ok True
gf1_bwd_getdevice 1 0 ok True
gf1_bwd_report_alloc 1 0 ok True
gf1_bwdgemm_free 1 0 ok True
gf1_bwdgemm_getdevice 1 0 ok True
gf1_timer_normal 0 0 ok False
gf1_timer_unwind 1 0 ok True
gf2_accept_fq_2p63m1 ok 6 None
gf2_accept_fq_m2p63 ok 6 None
gf2_accept_win_2p63m1 ok 6 None
gf2_fq_2p63 raised 0 causal_pv: first_query must fit a signed 64-bit integer (got 9223372036854775808)
gf2_fq_m2p63m1 raised 0 causal_pv: first_query must fit a signed 64-bit integer (got -9223372036854775809)
gf2_rank9_value raised 0 causal_pv: value rank 9 exceeds the engine's TC_MAX_DIMS=8
gf2_rank9_weights raised 0 causal_pv: weights rank 9 exceeds the engine's TC_MAX_DIMS=8
gf2_win_2p63 raised 0 causal_pv: window must fit a signed 64-bit integer (got 9223372036854775808)
gf2_win_m2p63m1 raised 0 causal_pv: window must fit a signed 64-bit integer (got -9223372036854775809)
gf3_hidden_-9223372036854775808 True
gf3_hidden_0 True
gf3_hidden_9223372036854775804 True
gf3_hidden_9223372036854775807 True
gf8_alignment [(0, None, None, None), (0, None, None, None)]
gf8_empty_getdefault [(None, 0, 'ok', None), (None, 0, 'ok', None)]
gf8_pool_getdefault [(None, 0, 'ok', None), (None, 0, 'ok', None)]
gf8_unwind_append_int4 [(None, 0, 'ok', 1), (None, 0, 'ok', 1)]
gf8_unwind_append_tq [(None, 0, 'ok', 1), (None, 0, 'ok', 1)]
gf8_unwind_prepare [(None, 0, 'ok', 1), (None, 0, 'ok', 1)]
gf8_unwind_prepare_and_restore_fails [(None, 0, 'ok', 0), (None, 0, 'ok', 0)]
gf8_unwind_rotate [(None, 0, 'ok', 1), (None, 0, 'ok', 1)]
IDs 51 cpu additions 37 staged lines 9
key 0 dW 0.75 -> 0.0 dScores [0.0, 0.0, -0.0, -1.5625, 1.5625, -0.0, -0.0, -0.0] [-0.0, 0.0, -0.0, -1.5625, 1.5625, -0.0, -0.0, -0.0] same dScores bits False same dQ bits True
key 5 dW -3.0 -> 0.0 dScores [0.0, 0.0, -0.0, -1.5625, 1.5625, -0.0, -0.0, -0.0] [0.0, 0.0, -0.0, -1.5625, 1.5625, -0.0, -0.0, -0.0] same dScores bits True same dQ bits True
causal dW before hiding [[[-0.75, 2.0, inf, 0.25, 0.5, -1.0, inf, 1.25], [-4.75, -0.5, inf, 0.25, 0.5, 0.5, inf, -2.0]]]
causal zero-sum keys []
```

Output of types.py, host tensors with CUDA_VISIBLE_DEVICES=99. The caught no-device exceptions were unexpected and are included in full.

```text
D np.integer True
chunk_rows UFuncTypeError ufunc 'remainder' cannot use operands with types dtype('int64') and dtype('<m8[D]')
window TypeError int() argument must be a string, a bytes-like object or a real number, not 'datetime.timedelta'
first_query TypeError int() argument must be a string, a bytes-like object or a real number, not 'datetime.timedelta'
geometry UFuncTypeError ufunc 'remainder' cannot use operands with types dtype('int64') and dtype('<m8[D]')
ns np.integer True
chunk_rows UFuncTypeError ufunc 'remainder' cannot use operands with types dtype('int64') and dtype('<m8[ns]')
window RuntimeError CUDA error at matmul: no CUDA-capable device is detected
first_query RuntimeError CUDA error at matmul: no CUDA-capable device is detected
geometry UFuncTypeError ufunc 'remainder' cannot use operands with types dtype('int64') and dtype('<m8[ns]')
```

### Prior art

The ledger and the scratch source annotations credit Project-Tensor ENG8-A and ENG8A-F1 (2026) for the reference clamp, staged fixtures and refusal contract. The review uses boundary-value analysis (Glenford Myers, The Art of Software Testing, 1979) and reverse accumulation (Seppo Linnainmaa, 1970). The extensions here are the unsigned-width and decimal-limit probes and the seeded masked derivative witness. Slot reasoning follows NVIDIA CUDA Runtime API 12.6 (2024), Error Handling, and this repository's P1T-FIX8. The causal alignment follows FlashAttention-2 v2.1 (Dao, 2023). The reviewed mutation receipts use mutation testing (DeMillo, Lipton and Sayward, 1978). External sources unverified — lead to check using those authors, titles, years and “cudaGetLastError resets”. No product algorithm proposed or implemented.

## Files read

Direct inputs include the dispatched instructions, /mnt/ForgeRealm/HOUSE_RULES.md, orders/ENG8A_F1_REV1_FIXES.md, artifacts/eng8a_rev1/findings.json, artifacts/eng8a_f1/{CLEANUP_CENSUS,GF_CPU_ROWS,GF5_CPU_COMPARE,INTENDED_CHANGES,MUTANTS,MUTANT_RESULTS,GPU_LINES}.json, scripts/eng6_probe.py and tensor_cuda/include/tc/core.h. The diff covered the seven requested files only. Source sections inspected beyond the diff were for callers, slot cleanup, arithmetic limits and gradient flow. The inventory includes search-only files below. Build F Python sources were searched for visibility overrides, and the extension was hashed and imported. No sealed reports or test-support sources were opened. The four scratch scripts and both deliverables were also read for verification.

```text
tensor_cuda/src/
apa_sp1_1.cuh
apa_sp2.cuh
apa_spo/baseline_dump.cuh
apa_spo/d1.cuh
apa_spo/eb2b.cuh
apa_spo/eb2b_values.cuh
apa_spo/eb3.cuh
apa_spo/eb3_tuning.cuh
apa_spo/eb4.cuh
apa_spo/eb4_tuning.cuh
apa_spo/launcher.cuh
apa_spo/merge.cuh
apa_spo/packed.cuh
apa_spo/packed_launcher.cuh
apa_spo/packed_prefill.cuh
apa_spo/parallel.cuh
apa_spo/spq4.cuh
apa_spo/spq6.cuh
apa_spo/tensor.cuh
autograd.cpp
bindings.cpp
bwd_selftest.cpp
conv.cu
dda.cu
gemm_apa.cu
gemm_apa_refine.cuh
kernels.cu
matmul.cu
ops.cpp
paint_bake.cu
paint_inpaint.cu
paint_raster.cu
terrain.cu
terrain_objects.cu

tensor_cuda/tensor_cuda/
__init__.py
apa_decode_session.py
apa_packed.py
apa_sp2.py
functional.py
nn.py
optim.py
quant.py
quantization/__init__.py
quantization/affine.py

tensor_cuda/tests/ (visibility search only except test_eng8a_gpu.py)
apa_sp1_1_reference.py
apa_sp1_reference.py
bench_paint_bake.py
bench_paint_inpaint.py
bench_paint_raster.py
bench_w8a16_k0b.py
bench_wo1a_sdpa.py
bwd_r1_support/__init__.py
bwd_r1_support/oracle.py
bwd_r1_support/voice_fp64.py
paint_inpaint_dragon_distribution.json.txt
test_apa_ds1_pitched.py
test_apa_ds1def_host.py
test_apa_int4_sdpa_noncausal.py
test_apa_ld1_pdwl.py
test_apa_ld2_pdwl.py
test_apa_mf1_quant.py
test_apa_mf2_1_definition.py
test_apa_mf2_1_gaps.py
test_apa_mf2_1_sentinel.py
test_apa_mf2_1_short.py
test_apa_mf2_2_n1.py
test_apa_mf2_2_n2.py
test_apa_mf2_2a_blocked.py
test_apa_mf2_2b_blocked.py
test_apa_mf2_2c_longkeys.py
test_apa_mf2_2c_nits.py
test_apa_mf2_mask.py
test_apa_mf2_rule.py
test_apa_om135_imm.py
test_apa_p1_early_counter.py
test_apa_p1_exact_tie.py
test_apa_p1_tickets.py
test_apa_p1d_policy.py
test_apa_p1f1_cpu.py
test_apa_p1f2_cpu.py
test_apa_p1f3_cpu.py
test_apa_pf2_nonfinite.py
test_apa_phase6.py
test_apa_pidv.py
test_apa_selective.py
test_apa_selective_int4.py
test_apa_selective_splitk.py
test_apa_sp1_1.py
test_apa_sp1_harness.py
test_apa_sp1_host.py
test_apa_sp1_reference.py
test_apa_sp2.py
test_apa_sp3.py
test_apa_sp3_a4.py
test_apa_sp3_a5.py
test_apa_sp3_a6.py
test_apa_sp4g.py
test_apa_sp4g_a2.py
test_apa_sp4g_a3.py
test_apa_sp4g_a4.py
test_apa_sp4g_a5.py
test_apa_sp4g_a6.py
test_apa_sp4g_a7.py
test_apa_spd1.py
test_apa_tiled.py
test_apa_value_dim.py
test_apamq_df1.py
test_apamq_sb1.py
test_argmax_last_axis.py
test_attention_phase5.py
test_bwd_r1_bf16.py
test_bwd_r1_core.py
test_bwd_r1_hook.py
test_bwd_r1_matmul.py
test_bwd_r1_native.py
test_bwd_r1_review.py
test_bwd_r4_checkpoint_revision.py
test_bwdf1_copy_ops.py
test_bwdf1_zero_extent.py
test_bwdf2_fixes.py
test_bwdf3_fixes.py
test_bwdf4_hardening.py
test_checkpoint.py
test_conv_phase3b.py
test_dda_raycast.py
test_dlpack.py
test_eng1.py
test_eng2.py
test_eng3_f3.py
test_eng3_host.py
test_eng4_matmul.py
test_eng5s_status_checks.py
test_eng6_operand_contracts.py
test_eng7_px_visibility.py
test_eng8a_gpu.py
test_engine.py
test_export_rows.py
test_ext_phase7.py
test_gated_delta_step.py
test_groupnorm_gn1.py
test_hy3d_engine_ops.py
test_int4_linear.py
test_int4_symmetric.py
test_integration.py
test_intn_linear.py
test_mxfp4_linear.py
test_nn_phase3.py
test_ops_phase2.py
test_paint_bake.py
test_paint_inpaint.py
test_paint_raster.py
test_phase9.py
test_qtile_attention.py
test_quantization_math.py
test_rnn_phase5b.py
test_rope_apply.py
test_selector_accuracy.py
test_splice_rows.py
test_terrain_render.py
test_w8a16_matmul.py
test_write_rows.py

tensor_cuda/build-eng8a/F/pkg/
tensor_cuda/__init__.py
tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so
tensor_cuda/apa_decode_session.py
tensor_cuda/apa_packed.py
tensor_cuda/apa_sp2.py
tensor_cuda/functional.py
tensor_cuda/nn.py
tensor_cuda/optim.py
tensor_cuda/quant.py
tensor_cuda/quantization/__init__.py
tensor_cuda/quantization/affine.py
```

## Reproduction sources

### host.py

```python
# ENG8A-REV2. Prior art: R-F1/R-F4/R-F5 and GF3 (Project-Tensor, 2026),
# Myers (1979), boundary values. Here: NumPy scalar widths, strict overflow,
# format limits, and one masked derivative. See REPORT.md for attribution.
import os, sys, json
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='99'
import numpy as np
import tensor_cuda as tc
F=tc.functional
assert Path(tc.__file__).resolve().parent == Path('tensor_cuda/build-eng8a/F/pkg/tensor_cuda').resolve()
print('Python',sys.version.split()[0],'NumPy',np.__version__,'digits',sys.get_int_max_str_digits())
a,b,m=-(2**63),2**63-1,2**31-1
def exact(f,i,c,s):
    return min(s,max(0,int(f)+i%int(c)+1))
n=0
for s in [1,6,128,m]:
    for c in [1,4,7,127]:
        for t in [int,np.int8,np.int16,np.int32,np.int64]:
            for f in [a,a+1,-c-2,-c,-1,0,1,s-1,s,s+2,b-c,b-c+1,b]:
                h=F._causal_hi(f,2*c,t(c),s)
                r=[exact(f,i,c,s) for i in range(2*c)]
                assert h.tolist()==r
                for w in [0,1,3,b,np.uint64(b)]:
                    assert np.maximum(0,h-int(w)).tolist()==[max(0,x-int(w)) for x in r]
                n+=1
print('signed hi arrays',n,'lo arrays',5*n,'mismatches 0')
for f in [a,b-3,b]:
    print('signed',f,F._causal_hi(f,8,4,6).tolist())
n=0
for c in [1,4,m]:
    for s in [1,6,m]:
        for i in sorted({0,c//2,c-1}):
            for f in [a,a+1,-c-2,-c-1,-c,-1,0,s-1,s,b-c,b]:
                x=min(s,max(-c-1,f))
                assert a<=x+i<=x+i+1<=b
                assert min(s,max(0,x+i+1))==exact(f,i,c,s)
                n+=1
print('C++ expression host model',n,'ok, preclip range',-m,2*m)
for t in [np.uint8,np.uint16,np.uint32,np.uint64]:
    c=t(4)
    assert isinstance(c,np.integer) and c>0 and 8%c==0
    e=np.clip(int(0)+np.arange(8)%c+1,0,6)
    with np.errstate(over='ignore'):
        print(t.__name__,'floor',int(-c-1),'E',e.astype(int).tolist(),'F',F._causal_hi(0,8,c,6).astype(int).tolist(),'F(min)',F._causal_hi(a,8,c,6).astype(int).tolist())
    with np.errstate(over='raise'):
        try: F._causal_hi(0,8,c,6)
        except Exception as err: print(t.__name__,type(err).__name__,str(err))
w=tc.tensor(np.zeros((8,6)),device='cpu')
v=tc.tensor(np.zeros((6,1)),device='cpu')
for name in ['first_query','window']:
    for val in [a-1,b+1,10**5000,np.timedelta64(1,'D')]:
        kw=dict(chunk_rows=4,first_query=0,window=0)
        kw[name]=val
        try: tc.causal_pv(w,v,**kw)
        except Exception as err: print(name, type(err).__name__,str(err))
rng=np.random.default_rng(20261214+19)
k=rng.standard_normal((1,1,8,8)).astype(np.float32)
v=(rng.integers(-8,9,(1,1,8,4))/4).astype(np.float32)
dw=v[0,0].sum(axis=-1)
dw[[2,6]]=0
p=np.array([0,0,0,.5,.5,0,0,0],np.float32)
def ds(g): return p*(g-p@g)
bad=dw.copy()
bad[0]=0
print('SDPA row 1 dW',dw.tolist(),'alternative',bad.tolist(),'dScores',ds(dw).tolist(),'same bits',np.array_equal(ds(dw).view('u4'),ds(bad).view('u4')))
root=Path('artifacts/eng8a_f1')
def read(name): return json.loads((root/(name+'.json')).read_text())
data=read('GF_CPU_ROWS')
for label,d in data['rows'].items():
    e,f=d['E'],d['F']
    if label.startswith('gf1'):
        equal=all((e[k] or '').encode()==(f[k] or '').encode() and (e[k] is None)==(f[k] is None) for k in ['message','returned_detail'])
        print(label,e['slot_after'],f['slot_after'],f['after_upload_add'],equal)
        assert equal==data['GF1_messages_equal_E'][label]
    if label.startswith('gf2'): print(label,f['outcome'],f['calls'],f['message'])
    if label.startswith('gf3'): print(label, f['capture']['hi']==f['capture']['hi_reference'])
    if label.startswith('gf8'): print(label,[(r['misaligned'],r['slot_after'],r['after_upload_add'],r['current_device_after']) for r in [e,f]])
    if label.startswith('f02'): print(label,[np.array(r['capture']['hidden']).ravel().astype(int).tolist() for r in [e,f]])
reg=read('INTENDED_CHANGES')
ids=[i for d in reg['changes'] for i in d['test_ids']]
assert set(ids)==set(reg['per_id_ruling'])
assert len(set(ids))==len(ids)==read('GF5_CPU_COMPARE')['listed_new_ids']
print('IDs',len(ids),'cpu additions',len(data['F_new_tests']),'staged lines',len(read('GPU_LINES')['lines']))
```

### gradient.py

```python
# ENG8A-REV2, follow-up to host.py. Project-Tensor (2026) R-F5 and ops.cpp
# reverse-mode operations, Linnainmaa (1970). Here: isolate a masked weight
# with a bit-identical score derivative, including the sign of zero.
import numpy as np
rng=np.random.default_rng(20261214+19)
k=rng.standard_normal((8,8)).astype('f')
v=(rng.integers(-8,9,(8,4))/4).astype('f')
dw=v.sum(axis=-1)
dw[[2,6]]=0
e=np.array([0,0,0,1,1,0,0,0],'f')
def bits(a): return a.view('u4')
def backward(g):
    s=e.sum()
    ds=(-(g*e)/(s*s)).sum()
    dx=(g/s+ds)*e
    return dx, (dx@k)*np.float32(8**-0.5)
for j in (0,5):
    bad=dw.copy()
    bad[j]=0
    x,q=backward(dw)
    y,r=backward(bad)
    print('key',j,'dW',dw[j],'->',bad[j],'dScores',x.tolist(),y.tolist(),'same dScores bits',np.array_equal(bits(x),bits(y)),'same dQ bits',np.array_equal(bits(q),bits(r)))
    if j==5:
        assert np.array_equal(bits(x),bits(y)) and np.array_equal(bits(q),bits(r))
```

### types.py

```python
# ENG8A-REV2. R-F4 (Project-Tensor 2026) host refusals applied to NumPy duration scalars.
import numpy as np, tensor_cuda as tc
w=tc.tensor(np.zeros((8,6)),device='cpu')
v=tc.tensor(np.zeros((6,1)),device='cpu')
for unit in ['D','ns']:
    c=np.timedelta64(4,unit)
    print(unit, 'np.integer',isinstance(c,np.integer))
    for name in ['chunk_rows','window','first_query']:
        kw=dict(chunk_rows=4,first_query=0,window=0)
        kw[name]=c
        try: tc.causal_pv(w,v,**kw)
        except Exception as err: print(name,type(err).__name__,str(err))
        else: print(name,'accepted')
    try: print('geometry',c<=0,8%c!=0)
    except Exception as e: print('geometry',type(e).__name__,str(e))
```

### causal.py

```python
# R-F5, Project-Tensor (2026). Here: check seeded per-key sums.
import numpy as np
rng=np.random.default_rng(20261214+17)
for r in range(4):
    rng.integers(1,8,(1,2,3))
v=(rng.integers(-8,9,(1,2,8,4))/4).astype('f')
v[..., [2,6],:]=np.inf
print('causal dW before hiding',v.sum(-1).tolist())
print('causal zero-sum keys',np.argwhere(v.sum(-1)==0).tolist())
```

