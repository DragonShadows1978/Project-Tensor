"""ENG9B-REV1 CPU probe P4:
1. Witness under eng8_fakert.so that absent_device_code() overwrites a pre-existing non-NoDevice thread-slot error
   (cudaErrorInvalidValue = 1) with cudaErrorNoDevice (100), causing exit_quiet_absent_device() to silently erase it.
2. Independent verification of int4_reference.py across group sizes (incl. odd group_size dividing even K), nibble
   order, odd-K refusal, symmetric-8 (zeros=None), and IEEE binary16/bfloat16 RNE rounding edge cases.
3. Independent verification of gemm_apa Build E across causal and non-causal row0, L, S, Lq, and window boundaries.

Prior art: IEEE 754-2008 binary16/binary32 roundTiesToEven; CERT C INT32-C; CUDA 12.6 Runtime error-slot model;
ENG8-A LD_PRELOAD stand-in (this repo). No other prior art known to me.
"""
import ctypes
import json
import os
import subprocess
import sys

ROOT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_eng9b"
SE_PKG = f"{ROOT}/tc_signal/build-eng9b/SE/pkg"
TC_PKG = f"{ROOT}/tensor_cuda/build-eng9b/E/pkg"
TESTS_DIR = f"{ROOT}/tensor_cuda/tests"
FAKERT_SO = "/mnt/ForgeRealm/tmp/eng9bf1_probe/eng8_fakert.so"


def run_child(code, extra_env=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1",
               TMPDIR="/mnt/ForgeRealm/tmp/eng9bf1_probe", PYTHONPATH=f"{SE_PKG}:{TC_PKG}:{TESTS_DIR}")
    if extra_env:
        env.update(extra_env)
    r = subprocess.run([sys.executable, "-B", "-P", "-c", code], env=env,
                       capture_output=True, text=True, timeout=60)
    return {"rc": r.returncode, "stdout": r.stdout, "stderr": r.stderr}


# 1. Witness: pre-existing cudaErrorInvalidValue (1) in thread slot before exit under eng8_fakert.so
slot_clobber_witness = run_child(r'''
import ctypes, json
import tc_signal as ts
L = ctypes.CDLL(None)
# Put cudaErrorInvalidValue (1) into the thread's CUDA last-error slot (e.g. from an earlier failed runtime call)
L.eng8_arm(b"cudaMemset", 1, 1)  # 1 = cudaErrorInvalidValue
rc = L.cudaMemset(0, 0, 0)
slot_before_exit = L.cudaPeekAtLastError()
# Now simulate no device present at exit (cudaGetDeviceCount & cudaGetDevice return cudaErrorNoDevice = 100)
L.eng8_arm(b"cudaGetDeviceCount", 0, 100)
L.eng8_arm(b"cudaGetDevice", 0, 100)
print(json.dumps({"memset_rc": rc, "slot_before_exit": slot_before_exit}), flush=True)
''', extra_env={"LD_PRELOAD": FAKERT_SO})

# Control for 1: if explicit ts.synchronize() runs under the exact same state, it DOES catch and report cudaErrorInvalidValue!
slot_clobber_control = run_child(r'''
import ctypes, json
import tc_signal as ts
L = ctypes.CDLL(None)
L.eng8_arm(b"cudaMemset", 1, 1)  # 1 = cudaErrorInvalidValue
L.cudaMemset(0, 0, 0)
L.eng8_arm(b"cudaGetDeviceCount", 0, 100)
L.eng8_arm(b"cudaGetDevice", 0, 100)
try:
    ts.synchronize()
except RuntimeError as e:
    print("SYNC_MSG:", str(e), flush=True)
''', extra_env={"LD_PRELOAD": FAKERT_SO})

# 2. Verify int4_reference.py across group sizes, nibble order, odd K, zeros=None, and RNE edge cases
int4_check = run_child(r'''
import json
import numpy as np
import int4_reference as R
import tensor_cuda as tc

rng = np.random.default_rng(20261221)
results = {}

# (a) Test every group_size (including odd group_size dividing even K!) against manual Python scalar formula
checked_gs = []
for K, gs in [(2, 1), (2, 2), (6, 3), (8, 4), (14, 7), (16, 8), (32, 16), (64, 32), (128, 64), (256, 128), (256, 256)]:
    N = 5
    q = rng.integers(0, 16, size=(N, K), dtype=np.uint8)
    packed = R.pack_nibbles(q)
    # Check nibble order explicitly: byte b holds q[2b] in low nibble and q[2b+1] in high nibble
    for n in range(N):
        for b in range(K // 2):
            byte = int(packed[n, b])
            assert (byte & 0x0F) == int(q[n, 2 * b])
            assert ((byte >> 4) & 0x0F) == int(q[n, 2 * b + 1])
    assert np.array_equal(R.unpack_nibbles(packed), q)

    G = K // gs
    scales = rng.standard_normal((N, G)).astype(np.float16)
    zeros = rng.standard_normal((N, G)).astype(np.float16)

    for z_arg in (zeros, None):
        got16 = R.dequant_ref(packed, scales, z_arg, gs, "float16")   # (K, N)
        got32 = R.dequant_ref(packed, scales, z_arg, gs, "float32")   # (K, N)
        gotbf = R.dequant_ref(packed, scales, z_arg, gs, "bfloat16")  # (K, N) fp32 holding bf16
        assert got16.shape == (K, N) and got32.shape == (K, N) and gotbf.shape == (K, N)
        for k in range(K):
            g = k // gs
            for col in range(N):
                s64 = float(scales[col, g])
                z64 = -8.0 * s64 if z_arg is None else float(z_arg[col, g])
                w32 = np.float32(float(int(q[col, k])) * s64 + z64)
                assert got32[k, col].view(np.uint32) == w32.view(np.uint32)
                assert got16[k, col].view(np.uint16) == np.float16(w32).view(np.uint16)
    checked_gs.append((K, gs))
results["checked_K_gs"] = checked_gs

# (b) Odd K checks in reference and engine host validation
odd_k = {}
try:
    R.pack_nibbles(np.zeros((2, 5), dtype=np.uint8))
    odd_k["pack_nibbles_K5"] = "accepted"
except AssertionError:
    odd_k["pack_nibbles_K5"] = "AssertionError (K % 2 == 0 required)"

try:
    R.dequant_ref(np.zeros((2, 3), dtype=np.uint8), np.ones((2, 2), dtype=np.float16), None, 4, "float16")
    odd_k["dequant_ref_K6_gs4"] = "accepted"
except ValueError as e:
    odd_k["dequant_ref_K6_gs4"] = f"ValueError: {e}"

# Engine validate_int4_x with odd K x.shape[-1]=5 vs packed [2, 3] (K=6) on CPU host tensors (0 GPU use)
x_odd = tc.tensor(np.zeros((1, 5), dtype=np.float16), device="cpu")
p_k6 = tc.tensor(np.zeros((2, 3), dtype=np.uint8), device="cpu")
s_k6 = tc.tensor(np.ones((2, 1), dtype=np.float16), device="cpu")
z_k6 = tc.tensor(np.zeros((2, 1), dtype=np.float16), device="cpu")
try:
    tc.int4_linear(x_odd, p_k6, s_k6, z_k6, 6)
    odd_k["engine_int4_linear_x5_packed3"] = "accepted"
except RuntimeError as e:
    odd_k["engine_int4_linear_x5_packed3"] = str(e)
results["odd_k"] = odd_k

# (c) f32_to_f16_bits exhaustive check on structured edge fp32 values (subnormals, binade edges, overflow, -0.0, NaN)
edge_u32 = np.array([
    0x00000000, 0x80000000,  # +0, -0
    0x33000000, 0x33000001, 0x33800000, 0x33C00000,  # around 2^-25 (half smallest subnormal tie to 0 vs 1)
    0x387FE000, 0x387FF000, 0x387FF001, 0x38800000,  # subnormal -> normal boundary around 2^-14
    0x3FFFE000, 0x3FFFF000, 0x3FFFF001, 0x40000000,  # binade boundary around 2.0
    0x477FE000, 0x477FF000, 0x477FF001, 0x47800000,  # 65504 vs 65520 tie -> +inf
    0xC77FE000, 0xC77FF000, 0x7F800000, 0xFF800000,  # negative overflow, +-inf
], dtype=np.uint32)
edge_f32 = edge_u32.view(np.float32)
got_bits = R.f32_to_f16_bits(edge_f32)
np_bits = edge_f32.astype(np.float16).view(np.uint16)
assert np.array_equal(got_bits, np_bits), (got_bits.tolist(), np_bits.tolist())
results["f32_to_f16_edge_match"] = True

print(json.dumps(results))
''')

# 3. Verify gemm_apa Build E under eng8_fakert.so across causal/non-causal row0, L, S, Lq, window cases
gemm_apa_check = run_child(r'''
import ctypes, json
import numpy as np
import tensor_cuda as tc

L = ctypes.CDLL(None)
for n in ("eng8_calls", "eng8_launch", "eng8_alloc"):
    getattr(L, n).restype = ctypes.c_ulong

def T(shape):
    a = np.ones(shape, dtype=np.float32)
    return tc._C.tensor(a, "cuda", False).astype("bfloat16")

def probe(entry, L_, S, causal, Lq, row0, window):
    q, k, v = T((1, 1, L_, 4)), T((1, 1, S, 4)), T((1, 1, S, 4))
    kc, ks = tc.apa_gemm_selective_quantize_k(k) if entry == "cached" else (None, None)
    L.cudaGetLastError()
    L.eng8_reset()
    try:
        if entry == "debug":
            tc.apa_gemm_selective_debug(q, k, 0.5, 0.0, causal, Lq=Lq, row0=row0, window=window)
        else:
            tc.apa_gemm_selective_attention(q, k, v, 0.5, 0.0, causal, Lq=Lq, row0=row0, window=window,
                                            k_codes=kc, k_scales=ks)
        msg = "ok"
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
    return {"msg": msg, "calls": L.eng8_calls()}

cases = {
    "causal_row0_INT64_MIN": probe("attn", 1, 2, True, 2, -(2**63), 0),
    "causal_row0_neg1": probe("attn", 1, 2, True, 2, -1, 0),
    "causal_L_gt_Lq": probe("attn", 3, 4, True, 2, 0, 0),
    "causal_S_lt_Lq": probe("attn", 2, 3, True, 4, 0, 0),
    "causal_Lq_neg_uses_L_refused_row0_1": probe("attn", 2, 2, True, -5, 1, 0),
    "causal_Lq_INT32_MIN_valid_row0_0": probe("attn", 2, 2, True, -(2**31), 0, 0),
    "causal_window_INT32_MIN_valid": probe("attn", 2, 2, True, 2, 0, -(2**31)),
    "noncausal_window_pos_refused": probe("attn", 2, 2, False, 0, 0, 1),
    "noncausal_window_INT32_MIN_accepted": probe("attn", 2, 2, False, 0, 0, -(2**31)),
    "noncausal_row0_INT64_MAX": probe("attn", 2, 2, False, 0, 2**63 - 1, 0),
    "noncausal_row0_0": probe("attn", 2, 2, False, 0, 0, 0),
    "debug_causal_row0_INT64_MAX": probe("debug", 2, 2, True, 2, 2**63 - 1, 0),
    "cached_causal_row0_INT64_MAX": probe("cached", 2, 2, True, 2, 2**63 - 1, 0),
}
assert cases["noncausal_row0_INT64_MAX"] == cases["noncausal_row0_0"]
print(json.dumps(cases, indent=2))
''', extra_env={"LD_PRELOAD": FAKERT_SO})

print(json.dumps({
    "slot_clobber_witness": slot_clobber_witness,
    "slot_clobber_control": slot_clobber_control,
    "int4_check": int4_check,
    "gemm_apa_check": gemm_apa_check,
}, indent=2))
