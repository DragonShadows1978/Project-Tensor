# TX3-F1 INT4 contract (read from the machine code)

Source of truth: the sm_89 SASS of the TX3-F1 fixed build, `cuobjdump -sass` on
`tensor_cuda/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so` (device-linked cubin; the only cubin the
driver loads). The baseline build of b4da646 and the installed production `.so` (`d6b1b7ad...`) have identical SASS
for these nine functions (T-G2, `artifacts/tx3_f1/sass/`). Per-kernel listings: `artifacts/tx3_f1/sass/int4_kernels/*.sass`
(instruction text, encodings stripped). Opcode counts: `artifacts/tx3_f1/sass/int4_kernel_opcounts.tsv` (TX3-F1B,
REV1 F11: its GEMV bf16 PRMT count corrected from 12 to 24, 12 of each selector, as this file's table already said).

Notation. `RN32`, `RN16`, `RNbf16`: IEEE round-to-nearest-even to binary32, binary16, bfloat16. `f32(h)`: the exact
widening of an fp16 or bf16 value to fp32. No instruction that computes or converts a TENSOR VALUE carries `.FTZ`,
`.RZ`, `.RM`, `.RP` or `.SAT` (counted: 0 in every listing), so every rounding of a tensor value is RN with subnormals
kept. TX3-F1B (REV1 F11) scoping: the listings DO contain the compiler's integer-division helpers `I2F.RP` /
`I2F.U32.RP` and `F2I.FTZ.U32.TRUNC.NTZ` (dequant 2 + 2, GEMV 3 + 3, tile 1 + 1 per listing): they form the
reciprocal estimate of the 64-bit / 32-bit integer divisions of the index arithmetic (`k / group_size`, `idx / N`),
and never touch a tensor value. The build has no fast-math flag
(`flags.make`: `-O3 -DNDEBUG -std=c++17 --generate-code=arch=compute_89,code=[compute_89,sm_89]`).

## D1. `int4_dequant_t_kernel<T>` (T = float, __half, __nv_bfloat16)

One thread per output element `idx` of the transposed `(K, N)` result: `k = idx / N`, `col = idx - k*N` (64-bit).

| Step | SASS (fp16 listing, same in the others) | Arithmetic |
|---|---|---|
| byte | `LDG.E.U8 R30` at `packed + col*(K/2) + (k >> 1)` | load |
| nibble | `LOP3.LUT R0, R30, 0xf0`; `SHF.R.U32.HI R6, RZ, 0x4, R0`; `@P1 LOP3.LUT R6, R30, 0xf` with `P1 = (k & 1) != 1` | even k: `byte & 0xF`; odd k: `byte >> 4` |
| q to fp32 | `I2FP.F32.S32 R7, R6` | exact (0..15) |
| scale | `LDG.E.U16`, `HADD2.F32 R9, -RZ, R2.H0_H0` | `s = f32(scales[col*G + k/gs])`, exact (-0 + h = h, signs kept) |
| zero | `@P0 HADD2.F32 R0, -RZ, R4.H0_H0` (zeros != null), `@!P0 FMUL R0, R9, -8` | `z = f32(zeros[..])` or `z = RN32(-8 s) = -8 s` (exact: power-of-two scaling, `|8s| <= 524032`) |
| weight | `FFMA R0, R9, R7, R0` | `w32 = RN32(s*q + z)`: ONE rounding |
| output | fp32: `STG.E R3` directly; fp16: `F2FP.F16.F32.PACK_AB R0, RZ, R0`; bf16: `F2FP.BF16.F32.PACK_AB R0, RZ, R0` | `out = w32`, `RN16(w32)` or `RNbf16(w32)`: ONE more rounding |

So `int4_dequant(...)[k, col] = RN_T(RN32(s*q + z))`. Prediction P1 (FFMA then one conversion) holds for all three T.

**Proof D1 (the float64 stand-in is exact).** Every finite fp16 value is an integer multiple of 2^-24 (its smallest
subnormal) with magnitude at most 65504 < 2^16; so `s = S*2^-24`, `z = Z*2^-24` with integers `|S|, |Z| <= 65504*2^24
< 2^40`. For `q` in 0..15, `q*s + z = (q*S + Z)*2^-24` with `|q*S + Z| <= 16*65504*2^24 < 2^44`. An integer below 2^44
times a power of two is representable in binary64 (53-bit significand), and so is the product `q*s` (below 2^44 units).
Hence NumPy's `q*s` and `q*s + z` (two binary64 operations, each RN of a representable value) return the exact
value, and the single `astype(float32)` (RNE) equals the FFMA's single rounding. With `z = -8s` the same holds
(`(q - 8)*S`). Signed zero: both the FFMA and the binary64 add follow IEEE 754 for an exact zero sum (+0 under RN
unless both operands are -0), and the product sign is exact in both, so zeros agree bit for bit. No fp32 subnormal
arises (nonzero results are >= 2^-24 in magnitude). The proof is exercised mechanically on the dtype extremes in
`test_int4_reference_cpu.py::test_d1_float64_step_exact_all_fp16_scales`: every one of the 63,488 finite fp16 scales,
every q, and 39 zeros (+-0, +-2^-24, the largest subnormal, +-2^-14, +-65504, +-32768, full 11-bit significands,
20 random), plus `z = -8s`: 40,632,320 sums, all exact, all below 2^44 units.

**Output rounding in the reference.** fp16 and bf16 are rounded with explicit round-to-nearest-even routines on the
bit pattern (`int4_reference.f32_to_f16_bits`, `f32_to_bf16_bits`), checked against hand-derived vectors (ties to even,
carries, overflow to inf, subnormals, -0, NaN) and, for fp16, against NumPy's `astype(float16)` on a structured edge
set plus 2^21 random fp32 patterns (identical). bf16 results are compared in the representation `.numpy()` returns:
fp32 holding the bf16 value (the engine widens on device, exactly).

**Worked instance (order L55).** `q = 15`, `s = 0x2E66 = 1638*2^-14`, `z = -0.75 = -12288*2^-14`:
`s*q + z = 12282*2^-14 = 0.7496337890625` (13 significant bits, exact in fp32, so the FFMA rounds nothing); fp16 out
`1535*2^-11 = 0.74951171875`, bf16 out `0.75` (`test_l55_dequant_instance`).

**What the dequant oracle cannot see.** `q*s` is exact in fp32 (at most 15 significant bits), so FFMA and FMUL-then-FADD
give identical results on every input: a codegen change between them is invisible to any value test (the T-G2 SASS
comparison sees it). Listed, not a gap in the oracle.

## L1. `int4_gemv_kernel<T>` (`int4_linear_fused` with M == 1, group_size % 8 == 0, K % 8 == 0, K*sizeof(T) <= 96 KB)

One warp per output `n`; lane `L` (0..31) handles the 8-weight chunks `b4 = L, L+32, L+64, ...` (`b4 < K/8`); x is staged
in shared memory in its own dtype and widened exactly (`HADD2.F32` for fp16, `PRMT RZ, 0x5410/0x7610` for bf16, none
for fp32).

- Weights of a chunk: `w_j = FFMA(s, q_j, z)` (with `z = FMUL(s, -8)` when zeros is empty), `j = 0..7`: D1's fp32 value.
  `s, z` are the chunk's group (`g = 8*b4 / gs`; one group per chunk because `gs % 8 == 0`).
- Chunk sum, traced register by register in the fp16, fp32 and bf16 listings (first chunk; the unrolled loop body
  repeats it): `c = FMUL(w_1, x_1)`; then `c = FFMA(w_j, x_j, c)` for `j = 0, 2, 3, 4, 5, 6, 7` in that order.
- Lane accumulation: `acc = FADD(RZ, c_first)`, then `acc = FADD(acc, c)` per further chunk in increasing `b4`.
- Warp reduction: `SHFL.DOWN` by 16, 8, 4, 2, 1, each followed by `FADD` (5 of each); lane 0 holds the result.
- Output: fp32 `STG.E`; fp16 `F2FP.F16.F32.PACK_AB`; bf16 `F2FP.BF16.F32.PACK_AB`: one RN to T.

Counts per instantiation: 45 FFMA, 6 FMUL, 8 FADD, 5 SHFL.DOWN, one or zero F2FP (table below).

## L2. `int4_gemm_fused_kernel<T>` (`int4_linear_fused` otherwise: M > 1, or gs % 8 != 0, or K % 8 != 0, or K too large)

16x16 tiles. Per k-tile: `xs[ty][tx] = f32(x[row, k0+tx])` (0 outside), `ws[ty][tx] = FFMA(s, q, z)` (D1's fp32 weight, 0
outside); then 16 `FFMA`s `acc = FFMA(xs[ty][t], ws[t][tx], acc)` for `t = 0..15`. Over the whole K this is ONE
sequential FMA chain in increasing k (padding terms are `FFMA(0, 0, acc) = acc`). Output: one RN to T. Counts: 17 FFMA
(1 dequant + 16 chain), 1 FMUL (the symmetric zero), 0 FADD.

## L3. `int4_linear` (dequant, then `matmul`) — TX3-F1B contract G3

**Contract (orders/TX3_F1B_FIX.md, decision G3).** `int4_linear` is `int4_dequant` (bitwise D1, weights rounded to the
input dtype T) followed by the engine `matmul`. For fp16/bf16 that matmul may reduce split-K partials in the output
type (below), so `int4_linear` is NOT one rounding of the exact sum. The registered checks are:
- (i) the composition identity, every dtype, every case and caller class where `int4_linear` is checked:
  `int4_linear(x) == matmul(x, int4_dequant(packed, scales, zeros, gs, x.dtype))`, bitwise, two device results of one
  process (it holds by construction: `kernels.cu` `int4_linear` calls `int4_dequant` then `matmul(x, w_kn)`, the same
  cuBLAS handle, shapes, dtypes, alpha 1, no transpose; engine allocations are `cudaMalloc`, 256-byte aligned, so the
  heuristic sees the same alignment; cuBLAS documents bitwise run-to-run reproducibility on one GPU architecture with
  a single stream, which the engine uses);
- (ii) `int4_dequant` bitwise against D1 at the same shapes and sampled rows (excludes the cheapest pass of (i): a
  wrong dequant composed with itself);
- (iii) fp32 only: `int4_linear == RN(exact)` bitwise in the exact regime (output type = compute type; TF32 off).
The fp16/bf16 distance from `RN_T(exact)` is MEASURED (per-class ulp distribution, `verdict.py` ->
`measured_int4_linear_ulp.tsv`) and never a pass rule; it feeds the separate engine question of the cuBLAS
reduced-precision reduction mode (TX3-F2). GPU run r1 showed 1-2 ulp at K 2048-10944 (23 classes) with bitwise
`int4_linear_fused` at the same classes. TX3-F1 required one rounding here; that registration was wrong for this path.
If (i) ever fails on the device, the recovery is diagnosis, never a tolerance: rerun the failing lane with cuBLAS
logging (`CUBLASLT_LOG_LEVEL=5`, `CUBLAS_LOGINFO_DBG=1`) to see whether the two calls chose different algorithms.

What follows (from TX3-F1) describes the matmul path:

1. `w_kn = int4_dequant(packed, scales, zeros, gs, x.dtype)`: D1, so the weight is ROUNDED TO T (`RN_T(w32)`) before the
   GEMM.
2. `matmul(x, w_kn)` (`matmul.cu`), cuBLAS, not in our binary (no SASS to read; its contract is NVIDIA's):
   - fp32 x: `cublasSgemmStridedBatched` on a handle created with `cublasCreate` and never given a math mode
     (`grep cublasSetMathMode`: 0 hits), i.e. `CUBLAS_DEFAULT_MATH`. `cublas_api.h:183-184` (CUDA 12.6): TF32 needs
     `CUBLAS_TF32_TENSOR_OP_MATH`. So **TF32 does not apply**. fp32 x inputs are still chosen with at most 11
     significant bits, so they would be exact even under TF32.
   - fp16 / bf16 x: `cublasGemmStridedBatchedEx(..., CUDA_R_16F | CUDA_R_16BF, ..., CUBLAS_COMPUTE_32F,
     CUBLAS_GEMM_DEFAULT)`: tensor-core HMMA allowed, fp32 compute type, summation order unspecified.
     `cublas_api.h:186-188` describes `CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION`, which this handle does NOT
     set: cuBLAS is therefore permitted to reduce split-K partials in the output type. The precision probes would
     expose that as a distance from `RN_T(exact)`; under contract G3 that distance is MEASURED for fp16/bf16
     `int4_linear`, never a failure (TX3-F1C C3; see "Precision probes" below).
   - **`TC_DETERMINISTIC=1` changes nothing here**: no code in this tree reads it (`grep -rn TC_DETERMINISTIC
     tensor_cuda/`: 0 hits); it is read by the GRAPA-lineage engine (`grapa/deterministic.py:7`).

## Proof L: the exact regime (order free)

**Claim.** Let every term `t_k = x_k * w_k` be an integer multiple of `2^e` with `-149 <= e <= 103` (TX3-F1B, REV1
F10: the finite-range hypothesis; TX3-F1 stated only `e >= -149`), and let `sum_k |t_k| <= 2^24 * 2^e`. Then any evaluation of `sum_k t_k` by fp32 operations that each return the exact value
whenever it is representable (RN does; so does truncation, and so does a tensor-core multi-term adder that aligns and
truncates) returns `sum_k t_k` exactly, in any order and any tree shape, including FMA chains.

**Proof.** Every intermediate value is a sum of a sub-multiset of the terms, hence an integer multiple of `2^e` with
magnitude at most `sum_k |t_k| <= 2^24 * 2^e`. Every integer `m` with `|m| <= 2^24`, times `2^e` with
`-149 <= e <= 103`, is representable in binary32: `m` has at most 24 significant bits, the value is on the subnormal
grid or above it (`e >= -149`), and its magnitude is at most `2^(24+e) <= 2^127`, below the largest finite binary32
(`e <= 103`; REV1's witness `x = 2^127, w = 2` has `e = 128`, budget 1, and overflows). `int4_reference.
assert_exact_regime(budget, unit_exp)` checks both bounds; `exact_expected` keeps its representability assertion. Each product `x_k * w_k` is such a value; induction over the evaluation tree: an operation
whose exact result is representable returns it. The inputs themselves are exact in fp32 (and in T, by construction).

**Instances (registered in `tensor_cuda/tests/int4_cases.py`, checked in `test_registered_linear_cases_in_exact_regime`).**
- Weights: per-group scale `s in {2^-5, 2^-4, 2^-3}`, zero `z = z_int*s` with `z_int in [-12, 0]`, or empty (`z = -8s`):
  `w = (q + z_int)*s` with `|q + z_int| <= 15`: at most 4 significant bits, exact in fp32, fp16 and bf16, and the FFMA
  of D1 is exact. Unit `2^-5`.
- x: integers in [-8, 7] times 2^-3 (4 bits; exact in fp16 and bf16). Unit of every product: `2^-8`.
- Order L55 instance `K = 64`: `|x| <= 1`, `|w| <= 2^-1` (with s = 2^-4, symmetric), so `|t| <= 2^-1` and the sum of 64
  terms is a multiple of `2^-7` of magnitude at most 2^5: at most 12 + 1 bits, far below 24.
- Largest registered case, `gemv_k32768_g128_bigstage` (64 KB of fp16 staging): the CPU test computes
  `max sum|t|` per output on the actual inputs and asserts `<= 2^24` units (every registered case passes).
- **Expected value** = the exact sum (int64 `S`), times `2^e` (exact in binary64 and binary32 since `|S| <= 2^24`),
  rounded ONCE to T (`int4_reference.exact_expected`). Under the hypotheses above (exact-regime inputs, Proof L) this
  is the result of L1 and L2 in every T (their whole accumulation is fp32 FFMA/FADD, then one F2FP), and of L3 for
  T = fp32 only (output type = compute type, TF32 off: contract G3 (iii)). TX3-F1C C3 (REV2-F03): it is NOT a property
  of fp16/bf16 L3. The weight rounding `RN_T` of D1 is the identity on these weights, but the engine matmul may reduce
  split-K partials in the output type T, so an intermediate sum can be rounded to T (contract G3, section L3 above).
  For fp16/bf16 `int4_linear`, `RN_T(exact)` is a MEASURED reference only (`verdict.py` ->
  `measured_int4_linear_ulp.tsv`); its checks are the composition identity (G3 (i)) and D1 (G3 (ii)). Real GPU run 1
  (`artifacts/tx3_f1b/gpu_runs/run1/measured_int4_linear_ulp.tsv`): 23 of the 65 fp16/bf16 caller-class rows are off
  `RN_T(exact)` on their sampled outputs, e.g. 76 ulp in `N1024_K3072_g128` bf16 (REV2's example) and 31448 ulp in
  `N248320_K4096_g128` bf16 (the largest recorded), while G3 (i) and (ii) held in every class; the 10 fp16/bf16
  registered two-stage cases measured 0. No kernel fault is inferred from these distances (G3).

**Precision probes.** `x[0] = +2^b`, `x[K-1] = -2^b` (b = 9 or 14, exact in fp16 and bf16), the rest small; weights at
k = 0 and K-1 are `+2^-4` so the big terms cancel exactly. The sequential partial sums then need 13 (b = 9) or 18
(b = 14) significant bits (asserted `11 < bits <= 24`), while every value stays in the regime (largest budget over
all registered cases: 1,672,198 units = 2^20.67, `gemv_k32768_g128_bigstage`). An fp16 or bf16 intermediate (accumulator,
staging or split-K reduction) must round them: for L1, L2 and fp32 L3 that is a hard mismatch, not drift, and a
failure. For fp16/bf16 L3 an output-type split-K reduction is permitted by contract G3 (TX3-F1C C3), so there the
probes' distance from `RN_T(exact)` is measured only, and the identity and D1 are the checks. CPU sensitivity: an fp16
or bf16 accumulator, in the sequential order and in the GEMV order, mismatches on 30 to 96 outputs of every probe case
(`artifacts/tx3_f1/cpu/sensitivity_counts.tsv`).

## Random int4_linear case: the registered bound and two caveats

Registered (order F2): `|y - y_ref64| <= gamma_K * sum_k |x_k||w_k| + 0.5 ulp_T(|y_ref64|)`, `gamma_K = K u/(1 - K u)`,
`u = 2^-24` (TF32 does not apply), `y_ref64` the correctly rounded binary64 value of the exact dot product
(`math.fsum`) of the T-valued x and the T-rounded weights. Implemented exactly so (`int4_reference.higham_bound`); every
other comparison is bitwise.

Caveat 1 (a flaw of the registered formula, reported, not worked around). The rigorous bound for a T != fp32 output is
`gamma_K sum|x||w| + 0.5 ulp_T(|y_ref64| + gamma_K sum|x||w|)`: the fp32 sum `s'` may sit in a higher binade of T than
`y_ref64`, where T's half-ulp is twice as large. On the registered random inputs this edge occurs on 4 fp16 and 3 bf16
elements (0 for fp32, where no conversion follows and the half-ulp is slack). For those elements a correct kernel is
not guaranteed to meet the registered formula (in practice its fp32 error is far smaller than the distance to the
binade boundary). The GPU capture stores the edge mask so the lead can tell such a failure from a kernel fault.

Caveat 2. `u = 2^-24` models RN accumulation. Published measurements of NVIDIA tensor cores (Fasi, Higham, Mikaitis,
Pranesh, "Numerical behavior of NVIDIA tensor cores", PeerJ CS 2021; unverified for sm_89, lead to check) report
truncation in the fp32 accumulation, for which the faithful unit is 2^-23. The fp16/bf16 cuBLAS path may use HMMA, so
the registered bound is not proven for it in the worst case. Not changed (tolerances other than the registered bound are
forbidden); reported.

Caveat 3 (TX3-F1B, contract G3). An output-type split-K reduction rounds partial sums to fp16/bf16; with cancellation
its error is not covered by `gamma_K` at `u = 2^-24`. At the registered random shape (K = 256, N = 128) the bound held on
the device in GPU run r1 (V4) and in REV1 probe P2, and the order (F03) keeps it as a pass rule, now with finite
outputs, reference and bound required. A FAIL of this rule on the device needs cuBLAS-algorithm analysis before any
conclusion about the int4 kernels (whose own contract the identity and D1 checks cover).

## SASS table (fixed build = baseline build = production, per T-G2)

| Kernel | FFMA | FMUL | FADD | HADD2.F32 (fp16 -> fp32) | I2FP / I2F.U16 (q -> fp32) | bf16 -> fp32 (PRMT) | F2FP.F16 | F2FP.BF16 | SHFL.DOWN | instr |
|---|---|---|---|---|---|---|---|---|---|---|
| dequant f32 | 1 | 1 | 0 | 2 | 1 / 0 | 0 | 0 | 0 | 0 | 136 |
| dequant f16 | 1 | 1 | 0 | 2 | 1 / 0 | 0 | 1 | 0 | 0 | 136 |
| dequant bf16 | 1 | 1 | 0 | 2 | 1 / 0 | 0 | 0 | 1 | 0 | 136 |
| gemv f32 | 45 | 6 | 8 | 6 | 0 / 24 | 0 | 0 | 0 | 5 | 344 |
| gemv f16 | 45 | 6 | 8 | 30 | 0 / 24 | 0 | 1 | 0 | 5 | 368 |
| gemv bf16 | 45 | 6 | 8 | 6 | 0 / 24 | 24 (0x5410 and 0x7610) | 0 | 1 | 5 | 368 |
| tile f32 | 17 | 1 | 0 | 2 | 1 / 0 | 0 | 0 | 0 | 0 | 168 |
| tile f16 | 17 | 1 | 0 | 3 | 1 / 0 | 0 | 1 | 0 | 0 | 168 |
| tile bf16 | 17 | 1 | 0 | 2 | 1 / 0 | 1 | 0 | 1 | 0 | 168 |

No `HFMA2`, `HMUL2`, half-precision `HADD2`, `F2F`, or rounding-mode-suffixed FFMA/FMUL in any of the nine: no
intermediate is held in fp16 or bf16 inside these kernels; the only narrowing is the final store.

## Prior art

- Group-quantized int4 weights with per-group scale and zero (min/max affine): GPTQ (Frantar et al., 2022), AWQ (Lin
  et al., 2023); this repo's `core/quantized_linear.py`. Taken: the scheme, as a generator of test inputs only.
- Exact-arithmetic test inputs (dyadic grid below 2^p, any order): TX3's X1 (`MUTATIONS.md` §2); the classical
  "RN(x) = x for representable x" induction (Higham 2002, ch. 2; Sterbenz-type exactness lemmas). Unverified, lead to
  check. Ours: the bit budgets and probe construction for these three kernels.
- Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., 2002, §3.1: `gamma_n = n u / (1 - n u)` and the
  dot-product bound. Taken as registered by the order.
- bf16 round-to-nearest-even on the bit pattern (`(u + 0x7FFF + lsb) >> 16`): TensorFlow's bfloat16 conversion and
  PyTorch `c10::detail::round_to_nearest_even`. Unverified, lead to check.
- Tensor-core accumulation behaviour: Fasi, Higham, Mikaitis, Pranesh, PeerJ Computer Science 2021. Unverified for
  sm_89, lead to check.
- Reading kernel semantics from SASS and diffing it per function: NVIDIA CUDA Binary Utilities (cuobjdump/nvdisasm).
