"""Pure-NumPy reference for the tensor_cuda int4 family (TX3-F1, F2). Independent of tensor_cuda.

The contract it implements was read from the sm_89 SASS of the TX3-F1 build (cuobjdump -sass); the full
text, the instruction traces and the exactness proofs are in artifacts/tx3_f1/INT4_CONTRACT.md.

D1 (int4_dequant_t_kernel<T>, T in float, __half, __nv_bfloat16), per output element (k, col):
    byte = packed[col, k // 2];  q = byte & 0xF if k is even else byte >> 4          (LOP3/SHF)
    s = f32(scales[col, k // gs]);  z = f32(zeros[col, k // gs])  or  z = FMUL(s, -8)   (HADD2.F32, FMUL)
    w32 = FFMA(s, q, z) = RN32(s*q + z)                                                (one FFMA, RN)
    out = w32 (T = float) | RN16(w32) (F2FP.F16.F32) | RNbf16(w32) (F2FP.BF16.F32)     (one conversion, RN)
  This module computes s*q + z in float64 (exact: INT4_CONTRACT.md, proof D1), rounds once to float32 (RNE),
  then rounds once to the output type with the explicit round-to-nearest-even routines below.

L1-L2 (GEMV, tile) accumulate fp32 products of the D1 weights. Inside the exact regime (every term and every partial
sum an integer multiple of 2^e, -149 <= e <= 103, with total magnitude <= 2^24 * 2^e) every fp32 operation is exact
in ANY order, so the expected output is the exact sum rounded once to T (proof L, INT4_CONTRACT.md). exact_linear()
computes that sum in int64.
L3 (int4_linear) is int4_dequant (D1, weights rounded to T) followed by the engine matmul (cuBLAS). TX3-F1B contract
G3: for fp16/bf16 that matmul may reduce split-K partials in the OUTPUT type (the handle does not disallow reduced
precision reduction), so int4_linear is NOT one rounding there. Its registered checks are: (i) the composition
identity int4_linear(x) == matmul(x, int4_dequant(..., x.dtype)) bitwise; (ii) int4_dequant == D1 bitwise at the same
shapes; (iii) fp32 only: == RN(exact) bitwise in the exact regime. The fp16/bf16 distance from RN_T(exact) is
MEASURED (ulp_distance), never a pass rule.

Prior art (also in INT4_CONTRACT.md "Prior art"):
  * group-quantized 4-bit weights with per-group scale/zero (min/max affine): GPTQ (Frantar et al., 2022), AWQ
    (Lin et al., 2023); this repo's core/quantized_linear.py. quantize_ref below is the existing test's copy.
  * round-to-nearest-even fp32->bf16 on the bit pattern (u + 0x7FFF + lsb) >> 16: TensorFlow's bfloat16
    conversion and PyTorch c10::detail::round_to_nearest_even (unverified, lead to check: "c10 BFloat16
    round_to_nearest_even", "tensorflow bfloat16 RNE").
  * exactness of floating-point sums on a dyadic grid below 2^p: Sterbenz-style exact-operation arguments and
    Higham, Accuracy and Stability of Numerical Algorithms (2002), ch. 2-4; TX3's X1 (MUTATIONS.md §2). Taken:
    RN(x) = x for representable x, induction over the summation tree. Ours: the bit budgets for these kernels.
  * forward error bound gamma_K = K u / (1 - K u) for a length-K dot product: Higham (2002) §3.1 (eq. 3.4-3.5).
"""
from __future__ import annotations

import math

import numpy as np

# ----------------------------------------------------------------------------- formats
# (precision p incl. hidden bit, minimum normal exponent emin) of the IEEE-style formats used here.
FORMATS = {
    "float32": (24, -126),
    "float16": (11, -14),
    "bfloat16": (8, -126),
}
OUT_DTYPES = ("float32", "float16", "bfloat16")


# ----------------------------------------------------------------------------- explicit RNE rounding
def f32_to_bf16_bits(a):
    """Round float32 to bfloat16 (round-to-nearest-even) on the bit pattern; returns uint16 bits.

    (u + 0x7FFF + ((u >> 16) & 1)) >> 16, NaN quieted. Overflow rounds to +-inf naturally (0x7F7FFFFF ->
    0x7F80). Prior art: TensorFlow / PyTorch bf16 RNE routines (unverified, lead to check)."""
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    u = a.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    q = ((u >> 16) | 0x0040).astype(np.uint16)
    return np.where(np.isnan(a), q, r)


def bf16_bits_to_f32(b):
    return (np.asarray(b, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def round_to_bf16(a):
    """float32 values rounded (RNE) to the bfloat16 grid, returned as float32 (exact upcast)."""
    return bf16_bits_to_f32(f32_to_bf16_bits(a))


def f32_to_f16_bits(a):
    """Round float32 to IEEE binary16 (round-to-nearest-even, subnormals, overflow to inf); uint16 bits.

    Explicit: the target ulp is 2^(max(E, -14) - 10) for |x| in [2^E, 2^(E+1)); x / ulp is exact in float64 and
    np.rint rounds half to even. Cross-checked against NumPy's astype(float16) in test_int4_reference_cpu.py."""
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    x = a.astype(np.float64)
    out = np.empty(a.shape, dtype=np.uint16)
    nan = np.isnan(x)
    inf = np.isinf(x)
    fin = ~(nan | inf)
    xf = np.where(fin, x, 0.0)
    _, e2 = np.frexp(xf)                      # |x| = m * 2^e2, 0.5 <= m < 1  ->  floor(log2|x|) = e2 - 1
    E = np.maximum(e2 - 1, -14)
    ulp = np.ldexp(1.0, (E - 10).astype(np.int64))
    v = np.rint(xf / ulp) * ulp               # exact: power-of-two scaling, integer rounding
    over = np.abs(v) > 65504.0
    v = np.where(over, np.copysign(np.inf, xf), v)
    out[...] = np.where(fin, v, 0.0).astype(np.float16).view(np.uint16)   # v is representable: exact cast
    out[inf] = np.where(x[inf] > 0, 0x7C00, 0xFC00).astype(np.uint16)
    out[nan] = 0x7E00
    # signed zero: rint keeps the sign of xf for ties to zero; np.where above keeps -0.0 (copied by astype)
    return out


def round_to_f16(a):
    return f32_to_f16_bits(a).view(np.float16)


def cast_out(a32, out_dtype):
    """Round float32 values once to the output dtype, in the representation tensor_cuda's .numpy() returns:
    float32 -> float32; float16 -> float16; bfloat16 -> float32 holding bf16 values (the engine upcasts
    bf16 to fp32 on device before the host copy, an exact conversion)."""
    a32 = np.ascontiguousarray(np.asarray(a32, dtype=np.float32))
    if out_dtype == "float32":
        return a32
    if out_dtype == "float16":
        return round_to_f16(a32)
    if out_dtype == "bfloat16":
        return round_to_bf16(a32)
    raise ValueError(out_dtype)


# Unsigned view per element size. TX3-F1B (GPU r1 group G1): the TX3-F1 table had no 1-byte entry, so every uint8
# comparison (kv packed codes) raised KeyError: 1 after the device result was produced. Every itemsize a GPU test or
# the verdict passes (1: uint8/bool, 2: float16, 4: float32 incl. bf16 read back as fp32, 8: int64/float64) is here.
_UINT_VIEW = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


def bits(a):
    """Full-width bit patterns of an array (L09: 'bitwise' = equal bytes at full width). Any element size other than
    1, 2, 4 or 8 bytes, or a non-numeric dtype, is refused with a named error (never a KeyError)."""
    a = np.ascontiguousarray(a)
    if a.dtype.kind not in "biuf" or a.dtype.itemsize not in _UINT_VIEW:
        raise TypeError(f"bits(): unsupported dtype {a.dtype} (itemsize {a.dtype.itemsize})")
    return a.view(_UINT_VIEW[a.dtype.itemsize])


def mismatches(got, ref):
    """Number of elements whose bit patterns differ. Shapes and dtypes must match exactly (asserted)."""
    got = np.ascontiguousarray(got)
    ref = np.ascontiguousarray(ref)
    if got.shape != ref.shape or got.dtype != ref.dtype:
        raise AssertionError(f"shape/dtype mismatch: got {got.shape} {got.dtype}, ref {ref.shape} {ref.dtype}")
    return int(np.count_nonzero(bits(got) != bits(ref)))


def all_finite(*arrays):
    """True iff every element of every array is finite (F03: NaN/inf outputs, references or bounds never pass)."""
    return all(bool(np.all(np.isfinite(np.asarray(a, dtype=np.float64)))) for a in arrays)


def _ordinal(a, fmt):
    """Order-preserving integer of each value's bit pattern in fmt (sign-magnitude -> two's-complement line)."""
    a = np.ascontiguousarray(a)
    if fmt == "float32":
        u = np.asarray(a, dtype=np.float32).view(np.uint32).astype(np.int64)
        sign, mag = u >> 31, u & 0x7FFFFFFF
    elif fmt == "float16":
        u = np.asarray(a, dtype=np.float16).view(np.uint16).astype(np.int64)
        sign, mag = u >> 15, u & 0x7FFF
    elif fmt == "bfloat16":
        f = np.asarray(a, dtype=np.float32)
        if not np.array_equal(round_to_bf16(f).view(np.uint32), f.view(np.uint32)):
            raise AssertionError("ulp_distance(bfloat16): a value is not on the bf16 grid")
        u = f32_to_bf16_bits(f).astype(np.int64)
        sign, mag = u >> 15, u & 0x7FFF
    else:
        raise ValueError(fmt)
    return np.where(sign == 1, -mag, mag)


def ulp_distance(a, b, fmt):
    """Number of representable fmt values between a and b (0 = same value; +0/-0 count as the same), per element.
    Used only to MEASURE int4_linear's fp16/bf16 deviation from RN_T(exact) (contract G3: an observation, never a
    pass rule). Finite inputs only (asserted)."""
    if not all_finite(a, b):
        raise AssertionError("ulp_distance: non-finite input")
    return np.abs(_ordinal(a, fmt) - _ordinal(b, fmt))


# ----------------------------------------------------------------------------- kv_int4 (D-grouped symmetric-8)
def kv_pack_codes_ref(x32, scales32, group):
    """kv_int4_pack_kernel's codes GIVEN the scales it returned (kernels.cu kv_int4_pack_kernel): per element
    q = clamp(lrintf(x / s') + 8, 0, 15), s' = s if s > 0 else 1, the fp32 division correctly rounded (IEEE, no
    fast-math) and lrintf ties-to-even (np.rint); packed byte = q[2b] | q[2b+1] << 4. x32: (..., D) float32 (the
    values the kernel read, i.e. x in its upload dtype widened exactly); scales32: (..., D/group) float32."""
    x32 = np.asarray(x32, dtype=np.float32)
    s_rep = np.repeat(np.asarray(scales32, dtype=np.float32), group, axis=-1)
    invs = np.where(s_rep > 0, s_rep, np.float32(1.0)).astype(np.float32)
    q = np.clip(np.rint((x32 / invs).astype(np.float32)) + 8, 0, 15).astype(np.uint8)
    return (q[..., 0::2] | (q[..., 1::2] << 4)).astype(np.uint8)


def kv_unpack_ref(packed, scales32, group, lo, n, out_dtype):
    """kv_int4_unpack's output for rows [lo, lo+n) on axis -2: RN_T(RN32((q - 8) * s)) (kv_int4_unpack_kernel:
    one fp32 multiply, one store conversion). (q - 8) * s is exact in float64 (|q - 8| <= 8, s fp32), so the float64
    product rounded once to fp32 is the fp32 multiply, then cast_out rounds once to T."""
    p = np.asarray(packed, dtype=np.uint8)
    qq = np.empty(p.shape[:-1] + (2 * p.shape[-1],), np.int64)
    qq[..., 0::2] = p & 0x0F
    qq[..., 1::2] = p >> 4
    s_rep = np.repeat(np.asarray(scales32, dtype=np.float32), group, axis=-1).astype(np.float64)
    full = cast_out(((qq - 8) * s_rep).astype(np.float32), out_dtype)
    return np.ascontiguousarray(full[..., lo:lo + n, :])


# ----------------------------------------------------------------------------- packing
def pack_nibbles(q):
    """(N, K) codes 0..15 -> (N, K/2) bytes; even k = low nibble, odd k = high nibble."""
    q = np.asarray(q, dtype=np.uint8)
    assert q.shape[1] % 2 == 0 and int(q.max(initial=0)) <= 15
    return (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)


def unpack_nibbles(packed, swap=False):
    """(N, K/2) bytes -> (N, K) codes. swap=True is the nibble-swap MUTANT (sensitivity check only)."""
    p = np.asarray(packed, dtype=np.uint8)
    lo, hi = p & 0x0F, p >> 4
    if swap:
        lo, hi = hi, lo
    q = np.empty((p.shape[0], 2 * p.shape[1]), dtype=np.uint8)
    q[:, 0::2] = lo
    q[:, 1::2] = hi
    return q


# ----------------------------------------------------------------------------- D1: dequant
def dequant_fp32(packed, scales, zeros, group_size, *, swap_nibbles=False, group_shift=0):
    """w32[n, k] = FFMA(s, q, z) = RN32(s*q + z) as an (N, K) float32 array.

    zeros=None selects the symmetric-8 convention z = -8*s (FMUL, exact). The float64 product and sum are
    exact for every fp16 s, z and q in 0..15 (proof D1): one RNE cast to float32 then equals the one FFMA
    rounding. swap_nibbles / group_shift are MUTANTS for the sensitivity checks only."""
    packed = np.asarray(packed, dtype=np.uint8)
    N, Kh = packed.shape
    K = 2 * Kh
    if group_size <= 0 or K % group_size:
        raise ValueError("reference precondition: group_size > 0 and K % group_size == 0")
    G = K // group_size
    q = unpack_nibbles(packed, swap=swap_nibbles).astype(np.float64)
    g = np.arange(K) // group_size
    if group_shift:
        g = np.clip(g + group_shift, 0, G - 1)
    s = np.asarray(scales, dtype=np.float16).astype(np.float64)[:, g]
    if zeros is None:
        z = -8.0 * s
    else:
        z = np.asarray(zeros, dtype=np.float16).astype(np.float64)[:, g]
    v = q * s + z                       # exact in float64 (proof D1)
    return v.astype(np.float32)          # the one fp32 rounding of the FFMA


def dequant_ref(packed, scales, zeros, group_size, out_dtype, **mutant):
    """int4_dequant's output: the TRANSPOSED (K, N) weight, rounded once to out_dtype (contract D1)."""
    w32 = dequant_fp32(packed, scales, zeros, group_size, **mutant)
    return cast_out(np.ascontiguousarray(w32.T), out_dtype)


def dequant_old_test_ref(packed, scales, zeros, group_size):
    """The PRE-TX3-F1 test reference (test_int4_linear.py:37-46 at b4da646): q*s and +z each rounded to fp16.
    Kept only as a sensitivity mutant: the oracle must reject it."""
    q = unpack_nibbles(packed).astype(np.float16)
    N, K = q.shape
    G = K // group_size
    wg = q.reshape(N, G, group_size)
    w = wg * np.asarray(scales, np.float16)[:, :, None] + np.asarray(zeros, np.float16)[:, :, None]
    return np.ascontiguousarray(w.reshape(N, K).T)


# ----------------------------------------------------------------------------- exact regime
def to_int(a, e):
    """Integers A with a == A * 2^e exactly (asserted), as int64."""
    a = np.asarray(a, dtype=np.float64)
    A = np.ldexp(a, -int(e))
    Ai = np.rint(A)
    if not np.array_equal(A, Ai) or np.abs(Ai).max(initial=0) >= 2.0 ** 52:
        raise AssertionError(f"values are not integer multiples of 2^{e} below 2^(52+e)")
    return Ai.astype(np.int64)


def exact_linear(x, w_nk, ex, ew):
    """Exact y = x @ w^T for x = X*2^ex and w = W*2^ew (X, W integers). Returns (S, unit_exponent, budget)
    with S the int64 sums (shape x.shape[:-1] + (N,)) and budget the per-output sum_k |X_k W_k|."""
    X = to_int(x, ex)
    W = to_int(w_nk, ew)
    lead = X.shape[:-1]
    X2 = X.reshape(-1, X.shape[-1])
    S = X2 @ W.T
    B = np.abs(X2) @ np.abs(W).T
    return S.reshape(lead + (W.shape[0],)), ex + ew, B.reshape(lead + (W.shape[0],))


def exact_expected(S, unit_exp, out_dtype):
    """RN_T(exact sum): the sums are < 2^24 units, so the float64 -> float32 step is exact and the only
    rounding is the final one to T."""
    v = np.ldexp(S.astype(np.float64), int(unit_exp))
    v32 = v.astype(np.float32)
    assert np.array_equal(v32.astype(np.float64), v), "exact sum not representable in fp32 (outside regime)"
    return cast_out(v32, out_dtype)


# Proof L's hypotheses (INT4_CONTRACT.md; TX3-F1B adds the finite range, REV1 F10): with unit 2^e, every partial
# sum is an integer multiple of 2^e of magnitude <= 2^24 * 2^e. It is representable in binary32 iff e >= -149 (the
# subnormal grid) and 2^24 * 2^e <= 2^127 (no overflow: e <= 103). REV1's witness x = 2^127, w = 2 has e = 128.
UNIT_EXP_MIN = -149
UNIT_EXP_MAX = 103


def assert_exact_regime(budget, unit_exp=None):
    """Every partial sum in ANY order is bounded by sum_k |t_k| (the budget): <= 2^24 units => exact in fp32,
    PROVIDED the unit 2^e has -149 <= e <= 103 (finite range; checked when unit_exp is given, which every caller in
    the GPU tests and the verdict does). exact_expected() keeps its own representability assertion as well."""
    mx = int(np.max(budget, initial=0))
    assert mx <= 2 ** 24, f"outside the exact regime: max sum|t| = {mx} units > 2^24"
    if unit_exp is not None:
        assert UNIT_EXP_MIN <= int(unit_exp) <= UNIT_EXP_MAX, \
            f"outside the exact regime: unit exponent {unit_exp} not in [{UNIT_EXP_MIN}, {UNIT_EXP_MAX}]"
    return mx


def significant_bits(n):
    """Number of significant bits of a (nonzero) integer: bit length after stripping trailing zeros."""
    n = abs(int(n))
    if n == 0:
        return 0
    while n % 2 == 0:
        n //= 2
    return n.bit_length()


def max_sequential_partial_bits(x_units, w_units):
    """Largest significant-bit count over the sequential (k-order) partial sums of each output; the precision
    probes require > 11 (fp16) and > 8 (bf16) while the regime keeps every value <= 2^24 units."""
    X = np.asarray(x_units, dtype=np.int64).reshape(-1, np.shape(x_units)[-1])
    W = np.asarray(w_units, dtype=np.int64)
    best = 0
    for m in range(X.shape[0]):
        P = np.cumsum(X[m][None, :] * W, axis=1)     # (N, K) partial sums in k order
        for v in np.unique(np.abs(P)):
            best = max(best, significant_bits(v))
    return best


# ----------------------------------------------------------------------------- kernel-order emulators
def _rounder(fmt):
    if fmt == "float32":
        return lambda v: np.asarray(v, np.float64).astype(np.float32).astype(np.float64)
    if fmt == "float16":
        return lambda v: round_to_f16(np.asarray(v, np.float64).astype(np.float32)).astype(np.float64)
    if fmt == "bfloat16":
        return lambda v: round_to_bf16(np.asarray(v, np.float64).astype(np.float32)).astype(np.float64)
    raise ValueError(fmt)


def emulate_sequential(x, w_nk, acc_fmt):
    """Tile-kernel order (one FFMA per k, k ascending) with the accumulator rounded to acc_fmt after every
    step. acc_fmt='float32' models the kernel; 'float16'/'bfloat16' are the low-precision-accumulator MUTANTS.
    x: (M, K) float, w_nk: (N, K) float. Returns (M, N) float64 accumulator values (before the output cast)."""
    R = _rounder(acc_fmt)
    x = np.asarray(x, np.float64)
    w = np.asarray(w_nk, np.float64)
    acc = np.zeros((x.shape[0], w.shape[0]))
    for k in range(x.shape[1]):
        acc = R(acc + x[:, k:k + 1] * w[None, :, k])
    return acc


def emulate_gemv(x, w_nk, acc_fmt):
    """GEMV-kernel order (contract L1): lane L sums the 8-weight chunks b4 = L, L+32, ...; a chunk is
    FMUL(w1, x1) then FFMA over k = 0, 2, 3, ..., 7; chunks are added with FADD; lanes are combined by the
    SHFL.DOWN 16/8/4/2/1 tree. Every operation is rounded to acc_fmt. x: (K,), w_nk: (N, K)."""
    R = _rounder(acc_fmt)
    x = np.asarray(x, np.float64).reshape(-1)
    w = np.asarray(w_nk, np.float64)
    N, K = w.shape
    nb4 = K // 8
    lanes = np.zeros((32, N))
    for lane in range(32):
        acc = np.zeros(N)
        for b4 in range(lane, nb4, 32):
            k0 = 8 * b4
            c = R(w[:, k0 + 1] * x[k0 + 1])
            for j in (0, 2, 3, 4, 5, 6, 7):
                c = R(w[:, k0 + j] * x[k0 + j] + c)
            acc = R(acc + c)
        lanes[lane] = acc
    for off in (16, 8, 4, 2, 1):
        nxt = lanes.copy()
        for lane in range(32):
            src = lane + off
            nxt[lane] = R(lanes[lane] + (lanes[src] if src < 32 else lanes[lane]))
        lanes = nxt
    return lanes[0][None, :]


# ----------------------------------------------------------------------------- derived bound (random case)
def ulp(v, fmt):
    """Spacing of the fmt grid at |v| (subnormal spacing below the normal range)."""
    p, emin = FORMATS[fmt]
    v = np.abs(np.asarray(v, dtype=np.float64))
    _, e2 = np.frexp(np.where(v > 0, v, 1.0))
    E = np.maximum(np.where(v > 0, e2 - 1, emin), emin)
    return np.ldexp(1.0, (E - (p - 1)).astype(np.int64))


def exact_dot_f64(x, w_nk):
    """y_ref64: correctly rounded float64 of the exact dot products (math.fsum per output)."""
    x = np.asarray(x, np.float64)
    w = np.asarray(w_nk, np.float64)
    lead = x.shape[:-1]
    X = x.reshape(-1, x.shape[-1])
    out = np.empty((X.shape[0], w.shape[0]))
    for m in range(X.shape[0]):
        prod = X[m][None, :] * w            # products of fp16/bf16/fp32 values: exact in float64 for T != fp32
        for n in range(w.shape[0]):
            out[m, n] = math.fsum(prod[n])
    return out.reshape(lead + (w.shape[0],))


def higham_bound(x, w_nk, out_dtype, u=2.0 ** -24):
    """The registered random-case bound (order F2):
        |y - y_ref64| <= gamma_K * sum_k |x_k| |w_k| + 0.5 * ulp_T(|y_ref64|),   gamma_K = K u / (1 - K u).
    u = 2^-24 (fp32 accumulation; TF32 does not apply, INT4_CONTRACT.md L3). Returns (bound, y_ref64, absdot).
    sum_k |x_k||w_k| is computed with math.fsum too (correctly rounded, then the bound is evaluated in float64;
    its own rounding error is below 2^-50 relative, far inside the margin it protects)."""
    x = np.asarray(x, np.float64)
    w = np.asarray(w_nk, np.float64)
    K = x.shape[-1]
    gamma = K * u / (1.0 - K * u)
    y64 = exact_dot_f64(x, w)
    absdot = exact_dot_f64(np.abs(x), np.abs(w))
    bound = gamma * absdot + 0.5 * ulp(y64, out_dtype)
    return bound, y64, absdot


def binade_edge(y64, absdot, K, out_dtype, u=2.0 ** -24):
    """Diagnostic for a known edge of the registered formula: if |y_ref64| + gamma*sum|x||w| reaches a larger
    output binade than |y_ref64|, a correct fp32 sum rounded to T can exceed it by up to one more half-ulp.
    Returns the count of such elements (the CPU test shows 0 on the registered inputs).
    For a float32 output there is no conversion after the fp32 accumulation (gamma_K already covers every
    rounding, the last one included), so the half-ulp term is pure slack and the edge cannot bite: 0."""
    return int(np.count_nonzero(binade_edge_mask(y64, absdot, K, out_dtype, u)))


def binade_edge_mask(y64, absdot, K, out_dtype, u=2.0 ** -24):
    if out_dtype == "float32":
        return np.zeros(np.shape(y64), dtype=bool)
    gamma = K * u / (1.0 - K * u)
    return ulp(np.abs(y64) + gamma * absdot, out_dtype) > ulp(y64, out_dtype)


def higham_bound_rigorous(x, w_nk, out_dtype, u=2.0 ** -24):
    """A bound that holds in every case under the same model: |RN_T(s') - y| <= |RN_T(s') - s'| + |s' - y|
    <= 0.5 ulp_T(|s'|) + gamma_K sum|x||w| with |s'| <= |y| + gamma_K sum|x||w|; for a float32 output there is
    no final conversion, so it is gamma_K sum|x||w| (the registered formula adds a half-ulp of slack). Used only
    to SHOW where the registered formula differs (the binade edge); verdicts use higham_bound()."""
    x = np.asarray(x, np.float64)
    K = x.shape[-1]
    gamma = K * u / (1.0 - K * u)
    bound, y64, absdot = higham_bound(x, w_nk, out_dtype, u)
    if out_dtype == "float32":
        return bound, y64, absdot
    return gamma * absdot + 0.5 * ulp(np.abs(y64) + gamma * absdot, out_dtype), y64, absdot


# ----------------------------------------------------------------------------- the existing quantization scheme
def quantize_ref(w_fp32, group_size):
    """Per-group min/max 4-bit affine quantization (test_int4_linear.py's copy of core/quantized_linear.py; the
    GPTQ/AWQ family's group-wise asymmetric scheme). Only a GENERATOR of test inputs; not under test (L10)."""
    out_features, in_features = w_fp32.shape
    num_groups = in_features // group_size
    w_grouped = w_fp32.reshape(out_features, num_groups, group_size)
    mins = w_grouped.min(axis=2)
    maxs = w_grouped.max(axis=2)
    scales = (maxs - mins) / 15.0
    scales = np.where(scales == 0, np.ones_like(scales), scales)
    zeros = mins
    w_norm = (w_grouped - zeros[:, :, None]) / scales[:, :, None]
    w_int4 = np.clip(np.round(w_norm), 0, 15).astype(np.uint8)
    packed = pack_nibbles(w_int4.reshape(out_features, in_features))
    return packed, scales.astype(np.float16), zeros.astype(np.float16)
