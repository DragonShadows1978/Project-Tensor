"""Validate tensor_cuda's native INT4 group-quantized linear against a pure-NumPy reference of the kernel's
contract, on weights from core/quantized_linear.py's scheme (per-group min/max 4-bit, packed even=low/odd=high
nibble, w = q*scale + zero).

The test asserts exactly three things (TX3-F1 rewrite; the previous version claimed "bit-exactly (in fp16)" but
asserted max|diff| < 1e-2):
  1. int4_dequant(packed, scales, zeros, "float16") equals the contract reference BITWISE (equal fp16 bit
     patterns): w = RN16(RN32(q*s + z)), one FFMA then one conversion (read from the kernel's SASS; see
     tensor_cuda/tests/int4_reference.py and artifacts/tx3_f1/INT4_CONTRACT.md).
  2. int4_linear(x, ...) in fp16. Contract (TX3-F1B, G3): int4_linear is int4_dequant (item 1, bitwise D1) followed
     by the engine matmul; cuBLAS may reduce split-K partials in fp16 there, so it is NOT one rounding. Asserted:
     output shape and dtype; outputs, reference and bound finite; the composition identity
     int4_linear(x) == matmul(x, int4_dequant(..., "float16")) BITWISE; two calls bitwise identical; and every output
     within the DERIVED bound of the exact product with the fp16 weights it consumes:
     |y - y_ref64| <= gamma_K * sum_k |x_k||w_k| + 0.5 ulp_fp16(|y_ref64|), gamma_K = K u / (1 - K u), u = 2^-24
     (Higham 2002, §3.1; this shape, K = 256, passed it on the GPU in TX3-F1 r1 and the REV1 probe P2).
  3. The quantization error vs the original fp32 weight is small (sanity: the scheme actually reconstructs the
     weight, not garbage). This tests the quantization scheme, not the kernel.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import int4_reference as R  # noqa: E402
import tensor_cuda as tc  # noqa: E402

GROUP = 128


def quantize_ref(w_fp32, group_size=GROUP):
    """Mirror QuantizedLinear.__init__ exactly. Returns packed uint8, scales, zeros."""
    return R.quantize_ref(w_fp32, group_size)


def dequant_ref(packed, scales, zeros, out_features, in_features, group_size=GROUP):
    """The contract reference, (N, K) layout: RN16(RN32(q*s + z))."""
    w = R.dequant_ref(packed, scales, zeros, group_size, "float16")    # (K, N)
    assert w.shape == (in_features, out_features)
    return np.ascontiguousarray(w.T)


def test_int4_dequant_matches_reference():
    rng = np.random.default_rng(0)
    N, K = 64, 256  # out_features, in_features
    w = rng.standard_normal((N, K)).astype(np.float32) * 0.1
    packed, scales, zeros = quantize_ref(w)

    w_deq_ref = dequant_ref(packed, scales, zeros, N, K)  # (N, K) fp16

    p_t = tc.tensor(packed, dtype="uint8")
    s_t = tc.tensor(scales, dtype="float16")
    z_t = tc.tensor(zeros, dtype="float16")
    # Engine returns the TRANSPOSED weight (K, N).
    w_deq_tc = np.asarray(tc.int4_dequant(p_t, s_t, z_t, GROUP, "float16").numpy())  # (K, N)

    assert w_deq_tc.shape == (K, N), w_deq_tc.shape
    assert w_deq_tc.dtype == np.float16
    n = R.mismatches(w_deq_tc, np.ascontiguousarray(w_deq_ref.T))
    assert n == 0, f"dequant differs from the contract reference in {n} of {w_deq_tc.size} fp16 elements"


def test_int4_linear_matches_dense_matmul():
    rng = np.random.default_rng(1)
    B, L, K, N = 2, 8, 256, 128
    w = rng.standard_normal((N, K)).astype(np.float32) * 0.1
    x = rng.standard_normal((B, L, K)).astype(np.float32) * 0.5
    packed, scales, zeros = quantize_ref(w)
    w_t16 = dequant_ref(packed, scales, zeros, N, K)  # (N, K) fp16: the weight int4_linear's GEMM consumes

    x16 = x.astype(np.float16)
    x_t = tc.tensor(x16, dtype="float16")
    p_t = tc.tensor(packed, dtype="uint8")
    s_t = tc.tensor(scales, dtype="float16")
    z_t = tc.tensor(zeros, dtype="float16")
    y1 = np.asarray(tc.int4_linear(x_t, p_t, s_t, z_t, GROUP).numpy())
    y2 = np.asarray(tc.int4_linear(x_t, p_t, s_t, z_t, GROUP).numpy())
    w_dev = tc.int4_dequant(p_t, s_t, z_t, GROUP, "float16")
    y_composed = np.asarray(tc.matmul(x_t, w_dev).numpy())

    assert y1.shape == (B, L, N) and y1.dtype == np.float16, (y1.shape, y1.dtype)
    assert R.mismatches(np.asarray(w_dev.numpy()), np.ascontiguousarray(w_t16.T)) == 0, "dequant != D1"
    assert R.mismatches(y1, y_composed) == 0, "int4_linear != matmul(x, int4_dequant(..., float16))"
    assert R.mismatches(y1, y2) == 0, "two calls differ"
    bound, y64, absdot = R.higham_bound(x16.astype(np.float64), w_t16.astype(np.float64), "float16")
    assert R.all_finite(y1, y64, bound), "non-finite output, reference or bound"
    err = np.abs(y1.astype(np.float64) - y64)
    assert np.all(err <= bound), f"{int((~(err <= bound)).sum())} outputs exceed the derived bound"


def test_quant_reconstruction_is_sane():
    """The quantized weight should approximate the original (not be garbage)."""
    rng = np.random.default_rng(2)
    N, K = 32, 256
    w = rng.standard_normal((N, K)).astype(np.float32) * 0.1
    packed, scales, zeros = quantize_ref(w)
    w_deq = dequant_ref(packed, scales, zeros, N, K).astype(np.float32)
    rel_err = np.abs(w_deq - w).mean() / (np.abs(w).mean() + 1e-9)
    # ~10-12% mean error is expected for 4-bit per-group min/max on Gaussian
    # data; this bound only catches a broken (garbage) reconstruction.
    assert rel_err < 0.15, f"4-bit reconstruction error too high: {rel_err}"


if __name__ == "__main__":
    test_int4_dequant_matches_reference()
    test_int4_linear_matches_dense_matmul()
    test_quant_reconstruction_is_sane()
    print("all int4 tests passed")
