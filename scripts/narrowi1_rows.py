"""NARROW-I1 row catalogue (G2, G3): host-operand calls through the public Python API, one call per row.

Each row: {"group", "entry", "call": fn(tc, E, T) -> result, "bytes", "expect"}. E(shape, dtype) is an uninitialised
host tensor (tensor_cuda._C.empty(..., "cpu")); T(array) copies a small NumPy array to the host. "bytes" is the sum
of the host operand bytes the row allocates (untouched pages unless the engine reads them).
expect:
  ("refuse", message)        RuntimeError with exactly this message and 0 CUDA calls
  ("accept", refused_prefix, next_prefix)
                             not refused with refused_prefix; reaches the device (>= 1 CUDA call) or raises a later
                             check whose message starts with next_prefix (None: any later check)
Shapes of the registered G2 rows come from artifacts/narrow_s0/DEFECTS.json (L22); no RNG.
Prior art: no prior art known to me for the table itself; boundary-value analysis (Myers, The Art of Software
Testing, 1979) for the INT_MAX / INT_MAX + 1 pairs.
"""
import numpy as np

INT_MAX = (1 << 31) - 1
INT_MIN = -(1 << 31)
T31, T32 = 1 << 31, 1 << 32
F16, U8 = "float16", "uint8"
NB = {"float16": 2, "bfloat16": 2, "float32": 4, "uint8": 1}


def msg(entry, what, v, lo=0):
    return f"{entry}: {what} = {v} is outside [{lo}, 2147483647], the range this entry computes in int; refused"


def pre(entry, what):
    return f"{entry}: {what} = "


def nbytes(*shapes):
    t = 0
    for shape, dt in shapes:
        n = 1
        for d in shape:
            n *= d
        t += n * NB[dt]
    return t


ROWS = {}


def row(key, group, entry, call, shapes, expect, note=""):
    ROWS[key] = {"group": group, "entry": entry, "call": call, "bytes": nbytes(*shapes), "expect": expect,
                 "shapes": [[list(s), d] for s, d in shapes], "note": note}


# ---- D1 / R-6 (b): apa_quantize_gather(rotated, boundaries, codebook)
def qg(nr, nb, nc, dt=F16, dtb=None, dtc=None):
    def f(tc, E, T):
        return tc._C.apa_quantize_gather(E([nr], dt), E([nb], dtb or dt), E([nc], dtc or dt))
    return f, [([nr], dt), ([nb], dtb or dt), ([nc], dtc or dt)]


QG = "apa_quantize_gather"
f, s = qg(1, T31, T31 + 1)
row("D1", "G2", QG, f, s, ("refuse", msg(QG, "boundaries.numel()", T31)))
f, s = qg(1, INT_MAX, INT_MAX + 1)
row("D1_pair_max", "G3", QG, f, s, ("accept", pre(QG, "boundaries.numel()"), None))
f, s = qg(4, 3, 3, "float32")
row("R6b_codebook", "G2", QG, f, s, ("refuse", "apa_quantize_gather: codebook.numel() = 3 is below boundaries.numel() "
                                               "+ 1 = 3 + 1, the entries the kernel reads; refused"))
f, s = qg(4, 3, 4, "float32")
row("R6b_codebook_ok", "G3", QG, f, s, ("accept", "apa_quantize_gather: codebook", None))
f, s = qg(4, 3, 4, "float32", dtb=F16)
row("R6b_dtype", "G2", QG, f, s, ("refuse", "apa_quantize_gather: boundaries and codebook must have rotated's dtype "
                                            "float32 (got float16 and float32); refused"))
f, s = qg(4, 3, 4, "float32", dtc=F16)
row("R6b_dtype_codebook", "G2", QG, f, s, ("refuse", "apa_quantize_gather: boundaries and codebook must have "
                                                     "rotated's dtype float32 (got float32 and float16); refused"))


def qg_dev(dev_b, dev_c):
    def f(tc, E, T):
        def z(dev):
            return tc._C.tensor(np.zeros(0, np.float32), dev, False)
        return tc._C.apa_quantize_gather(z("cuda"), z(dev_b), z(dev_c))
    return f, [([0], "float32")] * 3


f, s = qg_dev("cpu", "cuda")
row("R6b_device_boundaries", "G2", QG, f, s, ("refuse", "apa_quantize_gather: boundaries and codebook must be on "
                                                        "rotated's device cuda:0 (got cpu and cuda:0); refused"),
    "NARROW-F1 R-F8: zero-element tensors labelled cuda:0 hold no memory, so no GPU is needed")
f, s = qg_dev("cuda", "cpu")
row("R6b_device_codebook", "G2", QG, f, s, ("refuse", "apa_quantize_gather: boundaries and codebook must be on "
                                                      "rotated's device cuda:0 (got cuda:0 and cpu); refused"),
    "NARROW-F1 R-F8: as R6b_device_boundaries, with the codebook on the host")


# ---- D2 / D3 / R-6 (a): blend softmax
def blend(bshape, rshape=None, Lq=0, window=0):
    def f(tc, E, T):
        return tc.apa_blend_softmax(E(bshape, F16), E(rshape or bshape, F16), 0.5, Lq=Lq, row0=0, window=window)
    return f, [(bshape, F16), (rshape or bshape, F16)]


def sink(shape, Lq=0, window=0):
    def f(tc, E, T):
        return tc.apa_blend_softmax_sink(E(shape, F16), E(shape, F16), E([shape[1]], F16), 0.5, Lq=Lq, row0=0,
                                         window=window)
    return f, [(shape, F16), (shape, F16), ([shape[1]], F16)]


BS, BSS = "apa_blend_softmax", "apa_blend_softmax_sink"
f, s = blend([1, T31])
row("D2", "G2", BS, f, s, ("refuse", msg(BS, "S = bulk.shape[-1]", T31)))
f, s = blend([1, INT_MAX])
row("D2_pair_max", "G3", BS, f, s, ("accept", pre(BS, "S = bulk.shape[-1]"), None))
f, s = sink([1, 1, 1, T31])
row("D3", "G2", BSS, f, s, ("refuse", msg(BSS, "S = bulk.shape[3]", T31)))
f, s = sink([1, 1, 1, INT_MAX])
row("D3_pair_max", "G3", BSS, f, s, ("accept", pre(BSS, "S = bulk.shape[3]"), None))
f, s = blend([2, 4], [2, 3])
row("R6a_rank", "G2", BS, f, s, ("refuse", "apa_blend_softmax: rank shape mismatch"))
f, s = blend([2, 4], [8])
row("R6a_rank_flat", "G2", BS, f, s, ("refuse", "apa_blend_softmax: rank shape mismatch"),
    "same element count, different shape")


# ---- D4-D6: int4_linear_fused(x, packed, scales, zeros, group_size); K = 2 * packed.shape[1]
def int4(xs, N, K, gs):
    def f(tc, E, T):
        return tc.int4_linear_fused(E(xs, F16), E([N, K // 2], U8), E([N, K // gs], F16), E([0], F16), gs)
    return f, [(xs, F16), ([N, K // 2], U8), ([N, K // gs], F16)]


I4 = "int4_linear_fused"
f, s = int4([T31, 2], 1, 2, 2)
row("D6a", "G2", I4, f, s, ("refuse", msg(I4, "M (rows of x)", T31)))
f, s = int4([INT_MAX, 2], 1, 2, 2)
row("D6a_pair_max", "G3", I4, f, s, ("accept", pre(I4, "M (rows of x)"), None))
f, s = int4([1, 2], T31, 2, 2)
row("D6b", "G2", I4, f, s, ("refuse", msg(I4, "N = packed.shape[0]", T31)))
f, s = int4([1, 2], INT_MAX, 2, 2)
row("D6b_pair_max", "G3", I4, f, s, ("accept", pre(I4, "N = packed.shape[0]"), None))
f, s = int4([1, T31], 1, T31, 1 << 30)
row("D6c", "G2", I4, f, s, ("refuse", msg(I4, "K = x.shape[-1]", T31)))
f, s = int4([1, T31 - 2], 1, T31 - 2, T31 - 2)
row("D6c_pair_max", "G3", I4, f, s, ("accept", pre(I4, "K = x.shape[-1]"), None),
    "K = 2 * packed.shape[1] is even: INT_MAX itself cannot be built; INT_MAX - 1 is the largest K, and the G5 model "
    "covers INT_MAX")
f, s = int4([1, T31], 1, T31, 1)
row("D4", "G2+", I4, f, s, ("refuse", msg(I4, "G = K / group_size", T31)), "survey D4 shape (G = K = 2^31)")
f, s = int4([1, T32 - 2], 0, T32 - 2, 2)
row("D4_pair_max", "G3", I4, f, s, ("accept", pre(I4, "G = K / group_size"),
                                    msg(I4, "K = x.shape[-1]", T32 - 2)),
    "G = INT_MAX needs K = 2 * INT_MAX (group_size 2); N = 0 keeps packed and scales empty")
f, s = int4([1, 8], T31, 8, 8)
row("D5", "G2+", I4, f, s, ("refuse", msg(I4, "N = packed.shape[0]", T31)), "survey D5 GEMV shape")


# ---- D7, D8: intn_linear_fused(x, packed, scales, zeros, bits, in_features, group_size)
def intn(xs, N, K, bits, gs):
    by = (K * bits + 7) // 8

    def f(tc, E, T):
        return tc.intn_linear_fused(E(xs, F16), E([N, by], U8), E([N, K // gs], F16), E([0], F16), bits, K, gs)
    return f, [(xs, F16), ([N, by], U8), ([N, K // gs], F16)]


IN = "intn_linear_fused"
f, s = intn([1, 1], T31, 1, 2, 1)
row("D7", "G2", IN, f, s, ("refuse", msg(IN, "N = packed.shape[0]", T31)))
f, s = intn([T31, 1], 1, 1, 2, 1)
row("D8a", "G2", IN, f, s, ("refuse", msg(IN, "M (rows of x)", T31)))
f, s = intn([INT_MAX, 1], 1, 1, 2, 1)
row("D8a_pair_max", "G3", IN, f, s, ("accept", pre(IN, "M (rows of x)"), None))
f, s = intn([2, 1], T31, 1, 2, 1)
row("D8b", "G2", IN, f, s, ("refuse", msg(IN, "N = packed.shape[0]", T31)))
f, s = intn([1, 1], INT_MAX, 1, 2, 1)
row("D8b_pair_max", "G3", IN, f, s, ("accept", pre(IN, "N = packed.shape[0]"), None))
f, s = intn([1, T31], 1, T31, 2, 1 << 30)
row("D8c", "G2", IN, f, s, ("refuse", msg(IN, "K = in_features", T31)))
f, s = intn([1, INT_MAX], 1, INT_MAX, 2, INT_MAX)
row("D8c_pair_max", "G3", IN, f, s, ("accept", pre(IN, "K = in_features"), None))
f, s = intn([1, T31], 1, T31, 2, 1)
row("D8e", "G2", IN, f, s, ("refuse", msg(IN, "G = in_features / group_size", T31)))
f, s = intn([1, INT_MAX], 1, INT_MAX, 2, 1)
row("D8e_pair_max", "G3", IN, f, s, ("accept", pre(IN, "G = in_features / group_size"), None))
f, s = intn([1, 5726623061], 0, 5726623061, 3, 131071)
row("D8d", "G2+", IN, f, s, ("refuse", msg(IN, "bytes = ceil(in_features * bits / 8)", T31)),
    "bytes = (3K + 7) / 8 = 2^31 at K = 5726623061 = 43691 * 131071 (group_size 131071, G = 43691); N = 0")
f, s = intn([1, 5726623058], 0, 5726623058, 3, 220254733)
row("D8d_pair_max", "G3", IN, f, s, ("accept", pre(IN, "bytes = ceil(in_features * bits / 8)"),
                                     msg(IN, "K = in_features", 5726623058)),
    "bytes = INT_MAX at K = 5726623058 (group_size 220254733 = 7759 * 28387, G = 26); the K check is next")
f, s = intn([1, 5726623062], 0, 5726623062, 3, 954437177)
row("D8d_survey", "G2+", IN, f, s, ("refuse", msg(IN, "bytes = ceil(in_features * bits / 8)", T31 + 1)),
    "the survey's K = 5726623062 (bytes 2^31 + 1; group_size 954437177, G = 6)")


# ---- D9, D10: mxfp4_linear(x, blocks, scales) / mxfp4_linear_expert(x, blocks, scales, expert_idx)
def mx(xs, N, G):
    def f(tc, E, T):
        return tc.mxfp4_linear(E(xs, F16), E([N, G, 16], U8), E([N, G], U8))
    return f, [(xs, F16), ([N, G, 16], U8), ([N, G], U8)]


MX = "mxfp4_linear"
f, s = mx([1, T31], 1, 1 << 26)
row("D10c", "G2", MX, f, s, ("refuse", msg(MX, "K = 32 * G", T31)))
f, s = mx([1, T31 - 32], 1, (1 << 26) - 1)
row("D10c_pair_max", "G3", MX, f, s, ("accept", pre(MX, "K = 32 * G"), None),
    "K = 32 * G: INT_MAX itself cannot be built; 2^31 - 32 is the largest K, and the G5 model covers INT_MAX")
f, s = mx([T31, 0], 1, 0)
row("D10a", "G2+", MX, f, s, ("refuse", msg(MX, "M (rows of x)", T31)), "G = 0 (K = 0): x [2^31, 0] holds 0 bytes")
f, s = mx([INT_MAX, 0], 1, 0)
row("D10a_pair_max", "G3", MX, f, s, ("accept", pre(MX, "M (rows of x)"),
                                      "mxfp4_linear: blocks has 0 groups"))
f, s = mx([1, 0], T31, 0)
row("D10b", "G2+", MX, f, s, ("refuse", msg(MX, "N (blocks' output rows)", T31)), "G = 0: blocks hold 0 bytes")
f, s = mx([1, 0], INT_MAX, 0)
row("D10b_pair_max", "G3", MX, f, s, ("accept", pre(MX, "N (blocks' output rows)"),
                                      "mxfp4_linear: blocks has 0 groups"))
f, s = mx([1, 1], 0, T31)
row("D10d", "G2+", MX, f, s, ("refuse", msg(MX, "G (blocks' group count)", T31)), "N = 0: blocks hold 0 bytes")
f, s = mx([1, 1], 0, INT_MAX)
row("D10d_pair_max", "G3", MX, f, s, ("accept", pre(MX, "G (blocks' group count)"),
                                      msg(MX, "K = 32 * G", 32 * INT_MAX)))


def mxe(xs, Ex, N, G, idx):
    def f(tc, E, T):
        return tc.mxfp4_linear_expert(E(xs, F16), E([Ex, N, G, 16], U8), E([Ex, N, G], U8), idx)
    return f, [(xs, F16), ([Ex, N, G, 16], U8), ([Ex, N, G], U8)]


f, s = mxe([1, 0], 1, T31, 0, 0)
row("D9_expert", "G2+", "mxfp4_linear_expert", f, s,
    ("refuse", msg("mxfp4_linear_expert", "N (blocks' output rows)", T31)), "the shared launcher through the expert "
                                                                             "entry; G = 0")


# ---- D11: Tensor.sort
def srt(n, dt=U8):
    def f(tc, E, T):
        return E([n], dt).sort()
    return f, [([n], dt)]


f, s = srt(T32)
row("D11", "G2", "Tensor.sort", f, s, ("refuse", msg("Tensor.sort", "t.shape[-1]", T32)))
f, s = srt(T31)
row("D11_pair_over", "G3", "Tensor.sort", f, s, ("refuse", msg("Tensor.sort", "t.shape[-1]", T31)))
f, s = srt(INT_MAX, F16)
row("D11_pair_max", "G3", "Tensor.sort", f, s, ("accept", pre("Tensor.sort", "t.shape[-1]"), None),
    "float16 so the call reaches the device (topk refuses uint8 after its allocations)")


# ---- D12: Lq and window in five bindings
def gsa(Lq=0, window=0, cached=False, debug=False):
    def f(tc, E, T):
        q, k, v = E([1, 2, 4, 64], "bfloat16"), E([1, 1, 8, 64], "bfloat16"), E([1, 1, 8, 64], "bfloat16")
        if debug:
            return tc.apa_gemm_selective_debug(q, k, 0.125, 1.0, True, Lq=Lq, row0=0, window=window)
        if cached:
            return tc.apa_gemm_selective_attention(q, k, v, 0.125, 1.0, True, Lq=Lq, row0=0, window=window,
                                                   k_codes=E([1, 1, 8, 64], U8), k_scales=E([1, 1, 8], "float32"))
        return tc.apa_gemm_selective_attention(q, k, v, 0.125, 1.0, True, Lq=Lq, row0=0, window=window)
    return f, [([1, 2, 4, 64], "bfloat16"), ([1, 1, 8, 64], "bfloat16"), ([1, 1, 8, 64], "bfloat16")] + (
        [([1, 1, 8, 64], U8), ([1, 1, 8], "float32")] if cached else [])


SCALAR_NEXT = {"gsa": "apa_gemm_selective_attention requires one CUDA device",
               "gsac": "apa_gemm_selective_attention requires one CUDA device",
               "gsad": "apa_gemm_selective_debug requires one CUDA device"}
SCALAR_ENTRIES = {
    "gsa": ("apa_gemm_selective_attention", lambda **k: gsa(**k)),
    "gsac": ("apa_gemm_selective_attention_cached", lambda **k: gsa(cached=True, **k)),
    "gsad": ("apa_gemm_selective_debug", lambda **k: gsa(debug=True, **k)),
    "bs": ("apa_blend_softmax", lambda **k: blend([1, 4], **k)),
    "bss": ("apa_blend_softmax_sink", lambda **k: sink([1, 1, 1, 4], **k)),
}
for tag, (entry, mk) in SCALAR_ENTRIES.items():
    for arg in ("Lq", "window"):
        f, s = mk(**{arg: T32 + 5})
        row(f"D12_{tag}_{arg}", "G2", entry, f, s, ("refuse", msg(entry, arg, T32 + 5, INT_MIN)))
        f, s = mk(**{arg: INT_MAX + 1})
        row(f"D12_{tag}_{arg}_pair_over", "G3", entry, f, s, ("refuse", msg(entry, arg, INT_MAX + 1, INT_MIN)))
        f, s = mk(**{arg: INT_MAX})
        row(f"D12_{tag}_{arg}_pair_max", "G3", entry, f, s, ("accept", pre(entry, arg), SCALAR_NEXT.get(tag)))
        f, s = mk(**{arg: INT_MIN - 1})
        row(f"D12_{tag}_{arg}_pair_under", "G3", entry, f, s, ("refuse", msg(entry, arg, INT_MIN - 1, INT_MIN)))
        f, s = mk(**{arg: INT_MIN})
        row(f"D12_{tag}_{arg}_pair_min", "G3", entry, f, s, ("accept", pre(entry, arg), SCALAR_NEXT.get(tag)))

assert all(isinstance(np.int64(r["bytes"]), np.int64) for r in ROWS.values())
