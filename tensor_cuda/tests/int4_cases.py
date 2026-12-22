"""Registered TX3-F1 int4 test inputs (L28: fixed seeds, registered here before any GPU run).

Every builder is deterministic (numpy default_rng with the seed named in its row) and pure NumPy. The CPU tests
(test_int4_reference_cpu.py) and the GPU tests (test_int4_exact.py, test_int4_guards.py) import this module, so
the sensitivity checks run on exactly the inputs the GPU oracle uses.

Exact-regime design (proof L, artifacts/tx3_f1/INT4_CONTRACT.md):
  * scales are powers of two (2^-5, 2^-4, 2^-3 per group); zeros are integer multiples of the group's scale
    (z_int in [-12, 0]) or empty (z = -8 s); so every dequantized weight is (q + z_int) * s with |q + z_int| <= 15
    (4 significant bits: exact in fp32, fp16 and bf16);
  * x entries are integers in [-8, 7] times 2^-3 (and, in the probes, +-2^9 or +-2^14): exact in fp16 and bf16;
  * the unit of every product is 2^-3 * 2^-5 = 2^-8 (2^-7 in the probes); the CPU test asserts sum_k |t_k| <= 2^24
    units for every output, so every partial sum in ANY order is exact in fp32.
Precision probes (P*): the sequential partial sums need > 11 significant bits (and > 8 for bf16) but <= 24.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import int4_reference as R

# Exponents of the exact-regime grids (x = X * 2^EX, w = W * 2^EW_MIN at the finest scale).
EX = -3
EW_MIN = -5
POW2_SCALES = (2.0 ** -5, 2.0 ** -4, 2.0 ** -3)


@dataclass(frozen=True)
class WeightCase:
    name: str
    N: int
    K: int
    group_size: int
    seed: int
    kind: str              # "quantize_ref" | "nibble_map" | "extremes" | "pow2" | "probe"
    zeros: bool = True     # False: empty zeros tensor (symmetric-8)
    extra: dict = field(default_factory=dict, hash=False, compare=False)

    def build(self):
        """(packed (N, K/2) uint8, scales (N, G) fp16, zeros (N, G) fp16 or None)."""
        return _BUILDERS[self.kind](self)


def _quantize_ref_case(c):
    rng = np.random.default_rng(c.seed)
    w = rng.standard_normal((c.N, c.K)).astype(np.float32) * 0.1
    packed, scales, zeros = R.quantize_ref(w, c.group_size)
    return packed, scales, (zeros if c.zeros else None)


def _nibble_map_case(c):
    """Every byte value 0..255 at every byte position of every group (so both parities, every nibble value
    and every group position): packed[r, j] = (r + stride * j) % 256 over N = 256 rows. Scales and zeros are
    distinct per (row, group) so a wrong group index or a swapped nibble changes the value."""
    assert c.N == 256
    stride = c.extra.get("stride", 37)
    Kh = c.K // 2
    r = np.arange(256)[:, None]
    j = np.arange(Kh)[None, :]
    packed = ((r + stride * j) % 256).astype(np.uint8)
    rng = np.random.default_rng(c.seed)
    G = c.K // c.group_size
    scales = (rng.uniform(0.01, 0.2, size=(256, G)) * rng.choice([-1.0, 1.0], size=(256, G))).astype(np.float16)
    zeros = rng.uniform(-1.5, 1.5, size=(256, G)).astype(np.float16)
    return packed, scales, (zeros if c.zeros else None)


def _extremes_case(c):
    """Scales/zeros at the fp16 extremes that keep |q*s + z| <= 65504 (no fp16-output overflow): +-2^-24
    (smallest subnormal), the largest subnormal, +-2^-14 (smallest normal), values with full 11-bit
    significands, up to +-2048; zeros up to +-32768. Exercises the D1 exactness proof at its edges."""
    rng = np.random.default_rng(c.seed)
    G = c.K // c.group_size
    pool_s = np.array([2.0 ** -24, 1023 * 2.0 ** -24, 2.0 ** -14, 2047 * 2.0 ** -14, 1.0, 1.0009765625,
                       1.9990234375, 3.140625, 2047.0, 2048.0, 0.0], dtype=np.float64)
    pool_z = np.array([0.0, 2.0 ** -24, 1023 * 2.0 ** -24, 2.0 ** -14, 0.33325195, 1.0, 1.9990234375,
                       12345.0, 32752.0, 32768.0], dtype=np.float64)
    s = rng.choice(pool_s, size=(c.N, G)) * rng.choice([-1.0, 1.0], size=(c.N, G))
    z = rng.choice(pool_z, size=(c.N, G)) * rng.choice([-1.0, 1.0], size=(c.N, G))
    q = rng.integers(0, 16, size=(c.N, c.K), dtype=np.uint8)
    return R.pack_nibbles(q), s.astype(np.float16), (z.astype(np.float16) if c.zeros else None)


def _pow2_case(c):
    """Exact-regime weights: per-group scale in POW2_SCALES, zero = z_int * scale with z_int in [-12, 0]."""
    rng = np.random.default_rng(c.seed)
    G = c.K // c.group_size
    q = rng.integers(0, 16, size=(c.N, c.K), dtype=np.uint8)
    scales = rng.choice(np.array(POW2_SCALES), size=(c.N, G))
    z_int = rng.integers(-12, 1, size=(c.N, G))
    zeros = (z_int * scales).astype(np.float16)
    return R.pack_nibbles(q), scales.astype(np.float16), (zeros if c.zeros else None)


def _probe_case(c):
    """Precision-probe weights: symmetric (zeros empty) at scale 2^-4; k = 0 and k = K-1 carry q = 9
    (w = +2^-4) so the probe x's big entries x[0] = +B, x[K-1] = -B cancel exactly, while the partial sums in
    between need many more bits than fp16/bf16 hold. Other codes are random."""
    rng = np.random.default_rng(c.seed)
    q = rng.integers(0, 16, size=(c.N, c.K), dtype=np.uint8)
    q[:, 0] = 9
    q[:, -1] = 9
    G = c.K // c.group_size
    scales = np.full((c.N, G), 2.0 ** -4, dtype=np.float16)
    return R.pack_nibbles(q), scales, None


_BUILDERS = {
    "quantize_ref": _quantize_ref_case,
    "nibble_map": _nibble_map_case,
    "extremes": _extremes_case,
    "pow2": _pow2_case,
    "probe": _probe_case,
}

# ----------------------------------------------------------------------------- dequant cases (T-V2)
DEQUANT_CASES = (
    WeightCase("qref_n64_k256_g128", 64, 256, 128, seed=0, kind="quantize_ref"),
    WeightCase("qref_n48_k512_g32", 48, 512, 32, seed=3, kind="quantize_ref"),
    WeightCase("qref_n48_k512_g32_sym", 48, 512, 32, seed=3, kind="quantize_ref", zeros=False),
    WeightCase("nibmap_k32_g8", 256, 32, 8, seed=5, kind="nibble_map", extra={"stride": 17}),
    WeightCase("nibmap_k32_g8_sym", 256, 32, 8, seed=5, kind="nibble_map", zeros=False, extra={"stride": 17}),
    WeightCase("nibmap_k256_g128", 256, 256, 128, seed=6, kind="nibble_map", extra={"stride": 37}),
    WeightCase("nibmap_k256_g128_sym", 256, 256, 128, seed=6, kind="nibble_map", zeros=False,
               extra={"stride": 37}),
    WeightCase("extremes_k64_g16", 96, 64, 16, seed=7, kind="extremes"),
    WeightCase("extremes_k64_g16_sym", 96, 64, 16, seed=7, kind="extremes", zeros=False),
)


# ----------------------------------------------------------------------------- linear cases (T-V3, T-V4)
@dataclass(frozen=True)
class XCase:
    name: str
    shape: tuple          # x shape (..., K)
    seed: int
    kind: str             # "small" (x in [-8,7]*2^-3) | "probe" (x[0] = +B, x[K-1] = -B, rest small)
    big_exp: int = 9      # B = 2^big_exp for probes

    def build(self):
        rng = np.random.default_rng(self.seed)
        X = rng.integers(-8, 8, size=self.shape).astype(np.float64)
        x = X * 2.0 ** EX
        if self.kind == "probe":
            x[..., 0] = 2.0 ** self.big_exp
            x[..., -1] = -(2.0 ** self.big_exp)
        return x.astype(np.float32)


@dataclass(frozen=True)
class LinearCase:
    name: str
    weight: WeightCase
    x: XCase
    path: str             # "gemv" | "tile" | "two_stage"


def _lin(name, N, K, gs, M_shape, path, seed, zeros=True, kind="pow2", xkind="small", big_exp=9):
    w = WeightCase(f"{name}_w", N, K, gs, seed=seed, kind=kind, zeros=zeros)
    x = XCase(f"{name}_x", tuple(M_shape) + (K,), seed=seed + 1000, kind=xkind, big_exp=big_exp)
    return LinearCase(name, w, x, path)


FUSED_CASES = (
    # GEMV path: M == 1, group_size % 8 == 0, K % 8 == 0
    _lin("gemv_k64_g32", 40, 64, 32, (1,), "gemv", seed=21),
    _lin("gemv_k64_g32_sym", 40, 64, 32, (1,), "gemv", seed=22, zeros=False),
    _lin("gemv_k1024_g128_1d", 33, 1024, 128, (), "gemv", seed=23),          # rank-1 x
    # staging above 48 KB: fp16/bf16 need K*2 > 49152, fp32 K*4 > 49152 (both <= 96 KB)
    _lin("gemv_k32768_g128_bigstage", 24, 32768, 128, (1,), "gemv", seed=24),
    _lin("gemv_k16384_g128_bigstage", 24, 16384, 128, (1,), "gemv", seed=25),
    # tile path: M > 1, and a group_size not divisible by 8
    _lin("tile_m5_k96_g12", 37, 96, 12, (5,), "tile", seed=31),
    _lin("tile_m1_k96_g12", 37, 96, 12, (1,), "tile", seed=32),
    _lin("tile_m17_k64_g32_sym", 21, 64, 32, (17,), "tile", seed=33, zeros=False),
    _lin("tile_b2x3_k48_g16", 19, 48, 16, (2, 3), "tile", seed=34),
    # precision probes (sequential partial sums need > 11 bits, <= 24)
    _lin("probe_gemv_k64_b9", 32, 64, 32, (1,), "gemv", seed=41, kind="probe", xkind="probe", big_exp=9),
    _lin("probe_gemv_k256_b14", 32, 256, 128, (1,), "gemv", seed=42, kind="probe", xkind="probe", big_exp=14),
    _lin("probe_tile_m3_k64_b9", 32, 64, 32, (3,), "tile", seed=43, kind="probe", xkind="probe", big_exp=9),
    _lin("probe_tile_m2_k96_g12_b14", 32, 96, 12, (2,), "tile", seed=44, kind="probe", xkind="probe",
         big_exp=14),
)

TWO_STAGE_CASES = (
    _lin("lin_m5_k64_g32", 40, 64, 32, (5,), "two_stage", seed=51),
    _lin("lin_b2x3_k96_g12_sym", 37, 96, 12, (2, 3), "two_stage", seed=52, zeros=False),
    _lin("lin_m4_k1024_g128", 64, 1024, 128, (4,), "two_stage", seed=53),
    _lin("probe_lin_m2_k64_b9", 32, 64, 32, (2,), "two_stage", seed=54, kind="probe", xkind="probe", big_exp=9),
    _lin("probe_lin_m3_k256_b14", 32, 256, 128, (3,), "two_stage", seed=55, kind="probe", xkind="probe",
         big_exp=14),
)

# GEMV staging limit per dtype (kernels.cu: K * sizeof(T) <= 96 KB); a case above it is skipped for that dtype
# BY CONSTRUCTION of the registry, never at run time: gemv_k32768 is fp16/bf16 only, gemv_k16384 is fp32 only.
GEMV_DTYPES = {
    "gemv_k32768_g128_bigstage": ("float16", "bfloat16"),
    "gemv_k16384_g128_bigstage": ("float32",),
}


def dtypes_for(case):
    return GEMV_DTYPES.get(case.name, R.OUT_DTYPES)


# ----------------------------------------------------------------------------- random int4_linear case (T-V4)
RANDOM_LINEAR = dict(B=2, L=8, K=256, N=128, group_size=128, w_seed=12, x_seed=11, x_scale=0.5)


def random_linear_inputs():
    c = RANDOM_LINEAR
    w = np.random.default_rng(c["w_seed"]).standard_normal((c["N"], c["K"])).astype(np.float32) * 0.1
    x = np.random.default_rng(c["x_seed"]).standard_normal((c["B"], c["L"], c["K"])).astype(np.float32)
    x *= np.float32(c["x_scale"])
    packed, scales, zeros = R.quantize_ref(w, c["group_size"])
    return x, packed, scales, zeros, c["group_size"]


def weight_units(packed, scales, zeros, group_size):
    """Dequantized fp32 weights of an exact-regime case and their exponent EW for exact_linear()."""
    w32 = R.dequant_fp32(packed, scales, zeros, group_size)
    return w32, EW_MIN


def x_exponent(case):
    return EX


# ----------------------------------------------------------------------------- caller classes (T-V6)
# TX3-F1B: the builders moved here from test_int4_caller_shapes.py (unchanged arithmetic and RNG order, so the inputs
# are the TX3-F1 registered ones) so the verdict regenerates every class's inputs with pure NumPy, no tensor_cuda.
CALLER_SAMPLE_ROWS = 512


def caller_class_id(c):
    return f'N{c["N"]}_K{c["K"]}_g{c["group_size"]}{"_sym" if c["zeros_empty"] else ""}'


def kv_class_id(c):
    return f'D{c["D"]}_KV{c["KV"]}'


def caller_class_inputs(c):
    """(packed (N, K/2) uint8, scales (N, G) fp16, zeros (N, G) fp16 or None, x (2, K) fp32, sampled rows) of a
    registered weight class (int4_caller_classes.DATA), from its seed."""
    rng = np.random.default_rng(c["seed"])
    N, K, gs = c["N"], c["K"], c["group_size"]
    G = K // gs
    packed = rng.integers(0, 256, size=(N, K // 2), dtype=np.uint8)
    scales = rng.choice(np.array(POW2_SCALES), size=(N, max(G, 1))).astype(np.float16)
    zeros = None if c["zeros_empty"] else (rng.integers(-12, 1, size=scales.shape) * scales.astype(np.float64)
                                           ).astype(np.float16)
    x = (rng.integers(-8, 8, size=(2, K)) * 2.0 ** EX).astype(np.float32)
    rows = np.unique(np.concatenate([[0, 1, N - 2, N - 1],
                                     rng.choice(N, size=min(N, CALLER_SAMPLE_ROWS - 4), replace=False)]))
    rows = rows[(rows >= 0) & (rows < N)]
    return packed, scales, zeros, x, rows


def kv_class_input(c):
    """x (B, KV, S, D) fp32 of a registered kv class, from its seed."""
    rng = np.random.default_rng(c["seed"])
    shape = (c["B"], c["KV"], c["S"], c["D"])
    return (rng.integers(-64, 64, size=shape) * 2.0 ** -4).astype(np.float32)


def caller_exact_rows(x, packed_rows, scales_rows, zeros_rows, gs, dtype):
    """RN_T(exact x @ W[rows]^T): D1 dequant of the sampled weight rows (exact here), int64 products, regime asserted
    (budget <= 2^24 units and the unit exponent in range)."""
    X = R.to_int(x, EX)
    w32 = R.dequant_fp32(packed_rows, scales_rows, zeros_rows, gs)
    Wi = R.to_int(w32, EW_MIN)
    R.assert_exact_regime(np.abs(X) @ np.abs(Wi).T, EX + EW_MIN)
    return R.exact_expected(X @ Wi.T, EX + EW_MIN, dtype)
