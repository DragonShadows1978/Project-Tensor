"""NARROW-F1 F1 row catalogue: the R-F1, R-F5 and R-F6 cases through the public Python API with host operands.

Each row: {"group", "entry", "call": fn(tc, E, T), "bytes", "expect", "expect_old", "run_old"}. "expect" is Build F's
behaviour; "expect_old" is Builds E and B's, from REV1B's records (rank-0 rows are never run on E or B: run_old False,
expect_old is REV1B's reading). Kinds:
  ("refuse", message)              RuntimeError with exactly this message and 0 CUDA calls
  ("accept", refused_prefix, None) not refused with refused_prefix; reaches the device (>= 1 CUDA call)
  ("returns", shape, all_zero)     returns a host tensor of this shape with 0 CUDA calls (all elements 0 if all_zero)
  ("not run", reading)             old builds only: never run (REV1B's reading of the out-of-range read)
Operands come from REV1B's records (P1, B1, B5, M1); no RNG.
Prior art: boundary-value analysis (Myers, The Art of Software Testing, 1979) for the pairs; no prior art known to me
for the table.
"""
INT_MAX = (1 << 31) - 1
T31 = 1 << 31
F16, F32, U8 = "float16", "float32", "uint8"
NB = {"float16": 2, "bfloat16": 2, "float32": 4, "uint8": 1}


def msg(entry, what, v, lo=0):
    return f"{entry}: {what} = {v} is outside [{lo}, 2147483647], the range this entry computes in int; refused"


def nbytes(*shapes):
    t = 0
    for shape, dt in shapes:
        n = 1
        for d in shape:
            n *= d
        t += n * NB[dt]
    return t


ROWS = {}


def row(key, group, entry, call, shapes, expect, expect_old, run_old=True, note=""):
    ROWS[key] = {"group": group, "entry": entry, "call": call, "bytes": nbytes(*shapes), "expect": expect,
                 "expect_old": expect_old, "run_old": run_old, "shapes": [[list(s), d] for s, d in shapes],
                 "note": note}


SORT0 = "Tensor.sort: t must have rank >= 1 (got a rank-0 tensor); refused"
BLEND0 = "apa_blend_softmax: bulk must have rank >= 1 (got a rank-0 tensor); refused"
BS, BSS, QG, I4 = "apa_blend_softmax", "apa_blend_softmax_sink", "apa_quantize_gather", "int4_linear_fused"

row("RF1_sort_rank0", "R-F1", "Tensor.sort", lambda tc, E, T: E([], F16).sort(), [([], F16)],
    ("refuse", SORT0), ("not run", "REV1B B1: bindings.cpp:2055 evaluates t.shape().back() on an empty shape"),
    run_old=False)
row("RF1_blend_rank0", "R-F1", BS, lambda tc, E, T: tc.apa_blend_softmax(E([], F16), E([], F16), 0.5),
    [([], F16), ([], F16)], ("refuse", BLEND0),
    ("not run", "REV1B B1: kernels.cu:4474 reads bulk.shape[nd-1] with nd = 0"), run_old=False)
row("RF1_sink_rank0", "R-F1 census", BSS,
    lambda tc, E, T: tc.apa_blend_softmax_sink(E([], F16), E([], F16), E([1], F16), 0.5),
    [([], F16), ([], F16), ([1], F16)], ("refuse", "apa_blend_softmax_sink: bulk/rank must be rank-4"),
    ("refuse", "apa_blend_softmax_sink: bulk/rank must be rank-4"),
    note="census: the existing rank-4 refusal precedes every shape read")
row("RF1_gather_rank0", "R-F1 census", QG,
    lambda tc, E, T: tc._C.apa_quantize_gather(E([], F32), E([3], F32), E([4], F32)),
    [([], F32), ([3], F32), ([4], F32)], ("accept", QG + ": ", None), ("accept", QG + ": ", None),
    note="census: the entry reads no last axis; a rank-0 rotated is one element and reaches the device")
row("RF1_sort_rank1", "R-F1 pair", "Tensor.sort", lambda tc, E, T: E([4], F16).sort(), [([4], F16)],
    ("accept", "Tensor.sort: ", None), ("accept", "Tensor.sort: ", None))
row("RF1_blend_rank1", "R-F1 pair", BS, lambda tc, E, T: tc.apa_blend_softmax(E([4], F16), E([4], F16), 0.5),
    [([4], F16), ([4], F16)], ("accept", BS + ": ", None), ("accept", BS + ": ", None))

row("RF5_blend_f32_f16", "R-F5", BS, lambda tc, E, T: tc.apa_blend_softmax(E([1, 2], F32), E([1, 2], F16), 0.5),
    [([1, 2], F32), ([1, 2], F16)], ("refuse", "apa_blend_softmax: dtype mismatch"),
    ("accept", BS + ": ", None), note="REV1B B5 operands; E and B reach the launch")
row("RF5_blend_f16_f32", "R-F5", BS, lambda tc, E, T: tc.apa_blend_softmax(E([1, 2], F16), E([1, 2], F32), 0.5),
    [([1, 2], F16), ([1, 2], F32)], ("refuse", "apa_blend_softmax: dtype mismatch"),
    ("accept", BS + ": ", None))
row("RF5_blend_same", "R-F5 pair", BS, lambda tc, E, T: tc.apa_blend_softmax(E([1, 2], F32), E([1, 2], F32), 0.5),
    [([1, 2], F32), ([1, 2], F32)], ("accept", BS + ": ", None), ("accept", BS + ": ", None))


def int4k0(M, N):
    def f(tc, E, T):
        return tc.int4_linear_fused(E([M, 0], F16), E([N, 0], U8), E([N, 0], F16), E([0], F16), 1)
    return f, [([M, 0], F16), ([N, 0], U8), ([N, 0], F16), ([0], F16)]


f, s = int4k0(0, T31)
row("RF6_int4_k0_N", "R-F6", I4, f, s, ("refuse", msg(I4, "N = packed.shape[0]", T31)), ("returns", [0, T31], True),
    note="REV1B P1: E returned (0, 2147483648)")
f, s = int4k0(T31, 0)
row("RF6_int4_k0_M", "R-F6", I4, f, s, ("refuse", msg(I4, "M (rows of x)", T31)), ("returns", [T31, 0], True),
    note="REV1B P1: E returned (2147483648, 0)")
f, s = int4k0(0, INT_MAX)
row("RF6_int4_k0_N_max", "R-F6 pair", I4, f, s, ("returns", [0, INT_MAX], True), ("returns", [0, INT_MAX], True))
f, s = int4k0(INT_MAX, 0)
row("RF6_int4_k0_M_max", "R-F6 pair", I4, f, s, ("returns", [INT_MAX, 0], True), ("returns", [INT_MAX, 0], True))
f, s = int4k0(2, 3)
row("RF6_int4_k0_zeros", "R-F6 pair", I4, f, s, ("returns", [2, 3], True), ("returns", [2, 3], True),
    note="the K == 0 zero fill (ENG6's ruled behaviour) for in-range M and N")
