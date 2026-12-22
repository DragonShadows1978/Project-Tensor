"""TX3-F1 T-G3 (CPU, no GPU, no tensor_cuda): the int4 reference's self-checks and the oracle's sensitivity.

What each test asserts (and nothing more):
  * test_bf16_rne_known_vectors: the explicit fp32->bf16 round-to-nearest-even equals hand-derived bit vectors
    (ties to even, carries, overflow to inf, subnormals, signed zero, NaN quieting).
  * test_f16_rne_known_vectors / test_f16_rne_matches_numpy: the explicit fp32->fp16 RNE equals hand-derived
    vectors and NumPy's astype(float16) on a structured edge set plus 2^21 random fp32 patterns.
  * test_d1_float64_step_exact_all_fp16_scales: proof D1 exercised on the dtype extremes: for EVERY finite fp16
    scale s, every q in 0..15 and a set of extreme fp16 zeros z (and z = -8 s), q*s + z computed in float64
    equals the exact integer (q*S + Z) * 2^-24, and |q*S + Z| < 2^44.
  * test_registered_linear_cases_in_exact_regime: every registered linear case has sum_k |x_k w_k| <= 2^24 units
    per output, x and the weights are exact in every output dtype, and the probes' sequential partial sums need
    more than 11 (and 8) significant bits.
  * test_dispatch_paths: each registered fused case meets the host dispatch condition of the path it names.
  * test_references_nonconstant (L19): every reference output has at least two distinct values.
  * test_emulators_fp32_equal_exact: the GEMV and tile kernel-order emulators with fp32 rounding reproduce the
    exact expected values bitwise on every registered exact-regime case (the order-free claim in two orders).
  * test_sensitivity_*: the oracle (bitwise comparison with the reference on the registered inputs) rejects
    each mutant with at least one mismatch: swapped nibbles, group index off by one, an fp16 or bf16
    accumulator (sequential and GEMV orders), and the pre-TX3-F1 test reference.
  * test_random_case_bound_formula_vs_rigorous: on the registered random int4_linear inputs the registered
    bound equals a rigorous bound except exactly on the binade-edge elements, whose count it records (a flaw
    of the registered formula, reported; see int4_reference.higham_bound_rigorous).
Run: CUDA_VISIBLE_DEVICES= python3 -B -m pytest tensor_cuda/tests/test_int4_reference_cpu.py
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import int4_cases as C          # noqa: E402
import int4_reference as R      # noqa: E402

LINEAR_CASES = C.FUSED_CASES + C.TWO_STAGE_CASES


# ----------------------------------------------------------------------------- rounding vectors
# (fp32 bits, expected bf16 bits), derived by hand from the RNE definition.
BF16_VECTORS = [
    (0x3F800000, 0x3F80),   # 1.0
    (0x3F808000, 0x3F80),   # 1 + 2^-8: exact tie, 0x3F80 even -> stays
    (0x3F818000, 0x3F82),   # tie between 0x3F81 (odd) and 0x3F82 -> even
    (0x3F808001, 0x3F81),   # just above the tie -> up
    (0x3F807FFF, 0x3F80),   # just below the tie -> down
    (0x3FFFFFFF, 0x4000),   # carry into the exponent
    (0xBF808000, 0xBF80),   # negative tie -> even
    (0xBF818000, 0xBF82),
    (0x7F7F7FFF, 0x7F7F),   # below half of the last step -> max finite bf16
    (0x7F7F8000, 0x7F80),   # tie at the top, 0x7F7F odd -> up -> +inf
    (0x7F7FFFFF, 0x7F80),   # max fp32 -> +inf
    (0xFF7FFFFF, 0xFF80),   # -max fp32 -> -inf
    (0x80000000, 0x8000),   # -0
    (0x00000000, 0x0000),
    (0x00000001, 0x0000),   # smallest fp32 subnormal -> +0
    (0x00008000, 0x0000),   # subnormal tie, even -> 0
    (0x00018000, 0x0002),   # subnormal tie, 0x0001 odd -> 0x0002
    (0x00800000, 0x0080),   # smallest normal
    (0x7F800000, 0x7F80),   # +inf
    (0xFF800000, 0xFF80),   # -inf
    (0x7FC00000, 0x7FC0),   # quiet NaN
    (0x7F800001, 0x7FC0),   # signalling NaN -> quieted
]

# (fp32 value, expected fp16 bits), by hand.
F16_VECTORS = [
    (1.0, 0x3C00),
    (1.0 + 2.0 ** -11, 0x3C00),          # tie -> even
    (1.0 + 3 * 2.0 ** -11, 0x3C02),      # tie -> even (up)
    (65504.0, 0x7BFF),
    (65519.0, 0x7BFF),
    (65520.0, 0x7C00),                   # tie at the top -> +inf
    (-65520.0, 0xFC00),
    (2.0 ** -24, 0x0001),                # smallest subnormal
    (2.0 ** -25, 0x0000),                # tie -> even (0)
    (3 * 2.0 ** -26, 0x0001),            # 0.75 ulp -> 1 ulp
    (3 * 2.0 ** -25, 0x0002),            # 1.5 ulp tie -> even 2
    (2.0 ** -14, 0x0400),                # smallest normal
    (-0.0, 0x8000),
    (0.1, 0x2E66),
]


def test_bf16_rne_known_vectors():
    src = np.array([v for v, _ in BF16_VECTORS], dtype=np.uint32).view(np.float32)
    want = np.array([b for _, b in BF16_VECTORS], dtype=np.uint16)
    got = R.f32_to_bf16_bits(src)
    assert np.array_equal(got, want), [(hex(a), hex(int(g)), hex(int(w))) for (a, _), g, w in
                                       zip(BF16_VECTORS, got, want) if g != w]


def test_f16_rne_known_vectors():
    src = np.array([v for v, _ in F16_VECTORS], dtype=np.float32)
    want = np.array([b for _, b in F16_VECTORS], dtype=np.uint16)
    got = R.f32_to_f16_bits(src)
    assert np.array_equal(got, want), [(v, hex(int(g)), hex(int(w))) for (v, _), g, w in
                                       zip(F16_VECTORS, got, want) if g != w]


def test_f16_rne_matches_numpy():
    rng = np.random.default_rng(101)
    # structured: every exponent from fp16-subnormal-underflow to overflow, edge patterns of the dropped bits
    exps = np.arange(-40, 20)
    kept = np.concatenate([np.arange(0, 1024, 37), [0, 1, 511, 512, 1022, 1023]])
    dropped = np.array([0, 1, 0xFFF, 0x1000, 0x1001, 0x1FFF, 0x0800, 0x17FF], dtype=np.uint32)
    e, k, d, s = np.meshgrid(exps, kept, dropped, [0, 1], indexing="ij")
    u = ((s.astype(np.uint32) << 31) | ((e + 127).astype(np.uint32) << 23) |
         (k.astype(np.uint32) << 13) | d).ravel()
    rnd = rng.integers(0, 2 ** 32, size=2 ** 21, dtype=np.uint64).astype(np.uint32)
    for pat in (u, rnd):
        a = pat.view(np.float32)
        mine = R.f32_to_f16_bits(a)
        with np.errstate(over="ignore", invalid="ignore"):
            ref = a.astype(np.float16).view(np.uint16)
        nan = np.isnan(a)
        assert np.array_equal(mine[~nan], ref[~nan])
        assert np.all((mine[nan] & 0x7E00) == 0x7E00)


# ----------------------------------------------------------------------------- proof D1 on the extremes
def _all_finite_fp16():
    h = np.arange(2 ** 16, dtype=np.uint32).astype(np.uint16).view(np.float16)
    return h[np.isfinite(h)]


def test_d1_float64_step_exact_all_fp16_scales():
    s16 = _all_finite_fp16()                                   # 63,488 finite fp16 values (both zeros)
    assert s16.size == 63488
    S = np.ldexp(s16.astype(np.float64), 24).astype(np.int64)  # exact: fp16 values are multiples of 2^-24
    assert np.array_equal(np.ldexp(S.astype(np.float64), -24), s16.astype(np.float64))
    zpool = np.array([0.0, -0.0, 2.0 ** -24, -(2.0 ** -24), 1023 * 2.0 ** -24, 2.0 ** -14, -(2.0 ** -14),
                      2047 * 2.0 ** -10, -(2047 * 2.0 ** -10), 1.0, -1.0, 0.0999755859375, 3.140625,
                      65504.0, -65504.0, 32768.0, -32768.0, 2047.0, -2047.0], dtype=np.float16)
    rng = np.random.default_rng(102)
    zpool = np.concatenate([zpool, rng.choice(s16, size=20)])
    Z = np.ldexp(zpool.astype(np.float64), 24).astype(np.int64)
    s64 = s16.astype(np.float64)
    checked = 0
    for q in range(16):
        qs = q * s64                                            # float64 product
        exact_q = q * S                                         # exact integer, units 2^-24
        assert np.array_equal(np.ldexp(qs, 24), exact_q.astype(np.float64))
        for zi, z in zip(Z, zpool.astype(np.float64)):
            v = qs + z                                          # the float64 stand-in for FFMA's exact sum
            exact = exact_q + zi
            assert np.abs(exact).max() < 2 ** 44                # the bit-width argument (proof D1)
            assert np.array_equal(np.ldexp(v, 24), exact.astype(np.float64))
            checked += v.size
        # symmetric-8: z = FMUL(s, -8) exact, then q*s + z == (q - 8) * s exactly
        zsym = -8.0 * s64
        assert np.array_equal(np.ldexp(zsym, 24), (-8 * S).astype(np.float64))
        assert np.array_equal(np.ldexp(qs + zsym, 24), ((q - 8) * S).astype(np.float64))
        checked += s64.size
    assert checked == 16 * 63488 * (len(zpool) + 1)


# ----------------------------------------------------------------------------- registered inputs
def _linear_expected(case, out_dtype):
    packed, scales, zeros = case.weight.build()
    x = case.x.build()
    w32 = R.dequant_fp32(packed, scales, zeros, case.weight.group_size)
    S, ue, budget = R.exact_linear(x, w32, C.EX, C.EW_MIN)
    return x, w32, S, ue, budget, R.exact_expected(S, ue, out_dtype)


@pytest.mark.parametrize("case", LINEAR_CASES, ids=lambda c: c.name)
def test_registered_linear_cases_in_exact_regime(case):
    for out_dtype in C.dtypes_for(case):
        x, w32, S, ue, budget, expected = _linear_expected(case, out_dtype)
        R.assert_exact_regime(budget, ue)          # TX3-F1B F10: the unit exponent is in the finite range too
        # x and weights exact in the output dtype (x is uploaded in T; int4_linear rounds W to T)
        assert np.array_equal(R.cast_out(x, out_dtype).astype(np.float32), x)
        assert np.array_equal(R.cast_out(w32, out_dtype).astype(np.float32), w32)
        assert np.all(np.isfinite(expected.astype(np.float32)))
    if case.name.startswith("probe"):
        bits = R.max_sequential_partial_bits(R.to_int(case.x.build(), C.EX),
                                             R.to_int(R.dequant_fp32(*case.weight.build(),
                                                                     case.weight.group_size), C.EW_MIN))
        assert 11 < bits <= 24, bits


def _gemv_dispatch(M, K, gs, itemsize):
    # kernels.cu int4_linear_fused: M == 1 && group_size % 8 == 0 && K % 8 == 0 && K*sizeof(T) <= 96 KB
    return M == 1 and gs % 8 == 0 and K % 8 == 0 and K * itemsize <= 96 * 1024


@pytest.mark.parametrize("case", C.FUSED_CASES, ids=lambda c: c.name)
def test_dispatch_paths(case):
    K = case.weight.K
    M = int(np.prod(case.x.shape[:-1])) if len(case.x.shape) > 1 else 1
    for out_dtype in C.dtypes_for(case):
        itemsize = 4 if out_dtype == "float32" else 2
        assert _gemv_dispatch(M, K, case.weight.group_size, itemsize) == (case.path == "gemv")
        if "bigstage" in case.name:
            assert K * itemsize > 48 * 1024


def test_references_nonconstant():
    for case in C.DEQUANT_CASES:
        for out_dtype in R.OUT_DTYPES:
            ref = R.dequant_ref(*case.build(), case.group_size, out_dtype)
            assert np.unique(R.bits(ref)).size >= 2, case.name
    for case in LINEAR_CASES:
        for out_dtype in C.dtypes_for(case):
            exp = _linear_expected(case, out_dtype)[-1]
            assert np.unique(R.bits(exp)).size >= 2, case.name


@pytest.mark.parametrize("case", LINEAR_CASES, ids=lambda c: c.name)
def test_emulators_fp32_equal_exact(case):
    x, w32, S, ue, budget, expected32 = _linear_expected(case, "float32")
    X2 = x.reshape(-1, x.shape[-1])
    seq = R.emulate_sequential(X2, w32, "float32").astype(np.float32)
    assert R.mismatches(seq.reshape(expected32.shape), expected32) == 0
    if case.path == "gemv":
        gem = R.emulate_gemv(X2[0], w32, "float32").astype(np.float32)
        assert R.mismatches(gem.reshape(expected32.shape), expected32) == 0


# ----------------------------------------------------------------------------- sensitivity (mutant kill)
SENSITIVITY = {}


@pytest.mark.parametrize("case", C.DEQUANT_CASES, ids=lambda c: c.name)
def test_sensitivity_dequant_mutants(case):
    packed, scales, zeros = case.build()
    for out_dtype in R.OUT_DTYPES:
        ref = R.dequant_ref(packed, scales, zeros, case.group_size, out_dtype)
        swapped = R.dequant_ref(packed, scales, zeros, case.group_size, out_dtype, swap_nibbles=True)
        shifted = R.dequant_ref(packed, scales, zeros, case.group_size, out_dtype, group_shift=1)
        n_swap, n_shift = R.mismatches(swapped, ref), R.mismatches(shifted, ref)
        SENSITIVITY[(case.name, out_dtype, "swap")] = n_swap
        SENSITIVITY[(case.name, out_dtype, "group+1")] = n_shift
        assert n_swap >= 1 and n_shift >= 1, (case.name, out_dtype, n_swap, n_shift)


def test_sensitivity_old_test_reference():
    case = C.DEQUANT_CASES[0]           # qref_n64_k256_g128: the old test's own data (seed 0)
    packed, scales, zeros = case.build()
    old = R.dequant_old_test_ref(packed, scales, zeros, case.group_size)
    ref = R.dequant_ref(packed, scales, zeros, case.group_size, "float16")
    n = R.mismatches(old, ref)
    SENSITIVITY[(case.name, "float16", "old_test_ref")] = n
    assert n >= 1, n


PROBES = [c for c in LINEAR_CASES if c.name.startswith("probe")]


@pytest.mark.parametrize("case", PROBES, ids=lambda c: c.name)
@pytest.mark.parametrize("acc", ["float16", "bfloat16"])
def test_sensitivity_low_precision_accumulator(case, acc):
    for out_dtype in R.OUT_DTYPES:
        x, w32, S, ue, budget, expected = _linear_expected(case, out_dtype)
        X2 = x.reshape(-1, x.shape[-1])
        mut = R.cast_out(R.emulate_sequential(X2, w32, acc).astype(np.float32), out_dtype)
        n = R.mismatches(mut.reshape(expected.shape), expected)
        SENSITIVITY[(case.name, out_dtype, f"{acc}_acc_sequential")] = n
        assert n >= 1, (case.name, out_dtype, acc)
        if case.path == "gemv":
            mg = R.cast_out(R.emulate_gemv(X2[0], w32, acc).astype(np.float32), out_dtype)
            ng = R.mismatches(mg.reshape(expected.shape), expected)
            SENSITIVITY[(case.name, out_dtype, f"{acc}_acc_gemv_order")] = ng
            assert ng >= 1, (case.name, out_dtype, acc, "gemv order")


def test_random_case_bound_formula_vs_rigorous():
    """The registered bound equals the rigorous one except on the binade-edge elements (where the rigorous one
    is larger by the half-ulp of the next binade). Records the edge counts (reported as a flaw of the
    registered formula; the GPU verdict uses the registered formula and stores the edge mask)."""
    x, packed, scales, zeros, gs = C.random_linear_inputs()
    w32 = R.dequant_fp32(packed, scales, zeros, gs)
    for out_dtype in R.OUT_DTYPES:
        xT = R.cast_out(x, out_dtype).astype(np.float64)
        wT = R.cast_out(w32, out_dtype).astype(np.float64)
        bound, y64, absdot = R.higham_bound(xT, wT, out_dtype)
        rig, _, _ = R.higham_bound_rigorous(xT, wT, out_dtype)
        edge = R.binade_edge_mask(y64, absdot, x.shape[-1], out_dtype)
        assert np.all(bound > 0) and np.all(np.isfinite(bound))
        assert np.array_equal(rig > bound, edge), out_dtype
        assert np.array_equal(rig[~edge], bound[~edge]), out_dtype
        SENSITIVITY[("random_linear", out_dtype, "registered_bound_binade_edge_elements")] = int(edge.sum())


def test_zz_write_sensitivity_table(tmp_path_factory):
    """Writes the sensitivity counts gathered above (receipt), if a receipt dir is given."""
    out = os.environ.get("TX3F1_RECEIPT_DIR")
    if out and SENSITIVITY:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "sensitivity_counts.tsv"), "w") as f:
            f.write("case\tout_dtype\tmutant\tmismatches\n")
            for (c, d, m), n in sorted(SENSITIVITY.items()):
                f.write(f"{c}\t{d}\t{m}\t{n}\n")


def test_l55_dequant_instance():
    """The order's L55 constructed instance: q = 15, scale = fp16 0x2E66 (1638 * 2^-14), zero = -0.75.
    s*q + z = (24570 - 12288) * 2^-14 = 12282 * 2^-14 = 0.7496337890625 exactly (13 significant bits: exact in
    fp32, so the FFMA rounds nothing); fp16 output rounds once to 1535 * 2^-11, bf16 to 192 * 2^-8 = 0.75."""
    s = np.array([[0x2E66]], dtype=np.uint16).view(np.float16)
    z = np.array([[-0.75]], dtype=np.float16)
    packed = np.array([[0x0F]], dtype=np.uint8)           # k = 0 (low nibble) holds q = 15
    w32 = R.dequant_fp32(packed, s, z, 2)
    assert float(w32[0, 0]) == 12282 * 2.0 ** -14 == 0.7496337890625
    assert float(R.dequant_ref(packed, s, z, 2, "float16")[0, 0]) == 1535 * 2.0 ** -11
    assert float(R.dequant_ref(packed, s, z, 2, "bfloat16")[0, 0]) == 0.75
    assert float(R.dequant_ref(packed, s, z, 2, "float32")[0, 0]) == 0.7496337890625
