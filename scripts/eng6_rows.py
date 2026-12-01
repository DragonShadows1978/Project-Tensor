"""ENG6 G1 row catalogue: host-operand calls through the public Python API (tc.* or tc._C.*), one call per row.

Each row: {"group", "entry", "clause", "call": fn(tc, H) -> result, "expect": ...}. H(shape, dtype, values=None)
builds a host (device "cpu") tensor; values default to a fixed pattern (no RNG: L22).
expect:
  ("refuse", [substrings])   RuntimeError whose message starts with "<entry>: " and contains every substring, 0 calls
  ("empty", shape, sibling)  a result of that shape with Build B's call count on row `sibling`
  ("same_as_B",)             outcome, exception type, message, result and call count equal Build B's on this row
Rows the order registers: Q1 per clause and entry, E1 per clause, every Z2 fix, the admitted-metadata rows; the
`sib_*` rows are Build B's sibling zero-extent paths cited by the Z2 fixes.

Prior art: no prior art known to me for the table itself; differential testing of two builds (McKeeman, 1998,
unverified -- lead to check).
"""
import numpy as np

INT4 = ("int4_dequant", "int4_linear", "int4_linear_fused")
NPD = {"float32": np.float32, "float16": np.float16, "int64": np.int64, "int32": np.int32, "uint8": np.uint8}


def make_H(C):
    def H(shape, dtype, values=None):
        if values is not None:
            a = np.asarray(values, dtype=NPD[dtype]).reshape(shape)
        else:
            n = int(np.prod(shape)) if len(shape) else 1
            a = (np.arange(n) % 7).astype(NPD[dtype]).reshape(shape)
        return C.tensor(a.copy(order="C"), "cpu", False)
    return H


def int4_call(entry, packed, scales, zeros, gs, x):
    def f(tc, H):
        p, s, z = H(*packed), H(*scales), H(*zeros)
        if entry == "int4_dequant":
            return tc.int4_dequant(p, s, z, gs, "float16")
        return getattr(tc, entry)(H(*x), p, s, z, gs)
    return f


def poisoned(call, out_shape):
    def f(tc, H):
        p = tc._C.tensor(np.full(out_shape, 7.25, np.float32), "cpu", False)
        del p
        return call(tc, H)
    return f


def zview(shape, dtype, requires_grad=False):
    def f(tc):
        return tc._C.tensor(np.zeros((0,), NPD[dtype]), "cpu", requires_grad).reshape(list(shape))
    return f


N, K, GS = 4, 16, 8
OK = dict(packed=((N, K // 2), "uint8"), scales=((N, K // GS), "float16"), zeros=((N, K // GS), "float16"), gs=GS,
          x=((2, K), "float32"))
CLAUSES = {
    "q01_packed_rank": (dict(packed=((N, K // 2, 1), "uint8")), ["packed must be rank 2"]),
    "q02_packed_dtype": (dict(packed=((N, K // 2), "float32")), ["packed must be uint8"]),
    "q03_scales_rank": (dict(scales=((N, K // GS, 1), "float16")), ["scales must be rank 2"]),
    "q04_scales_dtype": (dict(scales=((N, K // GS), "float32")), ["scales must be float16"]),
    "q05_group_size_zero": (dict(gs=0), ["group_size must be > 0"]),
    "q05b_group_size_negative": (dict(gs=-8), ["group_size must be > 0"]),
    "q06b_K_zero_scales_not_N0": (dict(packed=((N, 0), "uint8"), scales=((N, 1), "float16"), zeros=((0,), "float16"),
                                       x=((2, 0), "float32")), ["scales must be [N, K / group_size] = [4, 0]"]),
    "q07_K_not_multiple": (dict(gs=6, scales=((N, 2), "float16"), zeros=((N, 2), "float16")),
                           ["must be divisible by group_size"]),
    "q08_scales_shape_undersized": (dict(scales=((N, 1), "float16")), ["scales must be [N, K / group_size]"]),
    "q08b_scales_shape_rows": (dict(scales=((N - 1, K // GS), "float16")), ["scales must be [N, K / group_size]"]),
    "q09_zeros_dtype": (dict(zeros=((N, K // GS), "float32")), ["zeros must be float16"]),
    "q10_zeros_shape": (dict(zeros=((N, 1), "float16")), ["zeros must be empty or [N, K / group_size]"]),
    "q11_x_rank0": (dict(x=((), "float32")), ["x must have rank >= 1"]),
    "q12_x_lastdim": (dict(x=((2, K - 1), "float32")), ["x.shape[-1] = 15 must equal K = 16"]),
}

ROWS = {}
for e in INT4:
    for c, (over, subs) in CLAUSES.items():
        if c.startswith(("q11", "q12")) and e == "int4_dequant":
            continue
        a = dict(OK, **over)
        ROWS[f"{e}-{c}"] = {"group": "Q1", "entry": e, "clause": c,
                            "call": int4_call(e, a["packed"], a["scales"], a["zeros"], a["gs"], a["x"]),
                            "expect": ("refuse", subs)}
    k0 = dict(OK, packed=((N, 0), "uint8"), scales=((N, 0), "float16"), zeros=((0,), "float16"), x=((2, 0), "float32"))
    k0call = int4_call(e, k0["packed"], k0["scales"], k0["zeros"], GS, k0["x"])
    if e == "int4_linear_fused":
        ROWS[f"{e}-q06_K_zero"] = {"group": "F01", "entry": e, "clause": "K = 0: zero-filled [M, N] (F01)",
                                   "call": poisoned(k0call, (2, N)),
                                   "expect": ("zeros", [2, N], "float32", "int4_linear-q06_K_zero")}
        ROWS[f"{e}-q06c_K_zero_x_rank3"] = {"group": "F01", "entry": e, "clause": "K = 0, x [2, 3, 0] (F01)",
                                            "call": poisoned(int4_call(e, k0["packed"], k0["scales"], k0["zeros"], GS,
                                                                       ((2, 3, 0), "float32")), (2, 3, N)),
                                            "expect": ("zeros", [2, 3, N], "float32", "int4_linear-q06c_K_zero_x_rank3")}
    else:
        ROWS[f"{e}-q06_K_zero"] = {"group": "F01", "entry": e, "clause": "K = 0: Build B's result (F01)",
                                   "call": k0call, "expect": ("same_as_B",)}
        if e == "int4_linear":
            ROWS[f"{e}-q06c_K_zero_x_rank3"] = {"group": "F01", "entry": e, "clause": "K = 0, x [2, 3, 0] (F01)",
                                                "call": int4_call(e, k0["packed"], k0["scales"], k0["zeros"], GS,
                                                                  ((2, 3, 0), "float32")),
                                                "expect": ("same_as_B",)}
    ROWS[f"{e}-admitted"] = {"group": "admitted", "entry": e, "clause": "smallest admitted (zeros [N, G])",
                             "call": int4_call(e, OK["packed"], OK["scales"], OK["zeros"], GS, OK["x"]),
                             "expect": ("same_as_B",)}
    ROWS[f"{e}-admitted_symmetric"] = {"group": "admitted", "entry": e, "clause": "smallest admitted (zeros empty)",
                                       "call": int4_call(e, OK["packed"], OK["scales"], ((0,), "float16"), GS,
                                                         OK["x"]),
                                       "expect": ("same_as_B",)}
    ROWS[f"{e}-admitted_gs_eq_K"] = {"group": "admitted", "entry": e, "clause": "group_size == K (G = 1)",
                                     "call": int4_call(e, OK["packed"], ((N, 1), "float16"), ((N, 1), "float16"), K,
                                                       OK["x"]),
                                     "expect": ("same_as_B",)}


def emb(weight, idx):
    def f(tc, H):
        return tc.embedding(H(*weight), H(*idx))
    return f


ROWS.update({
    "embedding-e01_weight_rank0": {"group": "E1", "entry": "embedding", "clause": "weight rank 0",
                                   "call": emb(((), "float32"), ((2,), "int64", [0, 0])),
                                   "expect": ("refuse", ["weight must have rank >= 1"])},
    "embedding-e02_idx_uint8": {"group": "E1", "entry": "embedding", "clause": "idx not int64 (uint8; the engine has no int32 dtype)",
                                "call": emb(((3, 4), "float32"), ((2,), "uint8", [0, 1])),
                                "expect": ("refuse", ["idx must be int64", "uint8"])},
    "embedding-e02b_idx_float32": {"group": "E1", "entry": "embedding", "clause": "idx not int64 (float32)",
                                   "call": emb(((3, 4), "float32"), ((2,), "float32", [0, 1])),
                                   "expect": ("refuse", ["idx must be int64", "float32"])},
    "embedding-e03_V0_nonempty_idx": {"group": "E1", "entry": "embedding", "clause": "V == 0, idx non-empty",
                                      "call": emb(((0, 4), "float32"), ((2,), "int64", [0, 0])),
                                      "expect": ("refuse", ["weight has 0 rows (V = 0)"])},
    "embedding-e04_V0_empty_idx": {"group": "Z2", "entry": "embedding", "clause": "V == 0, idx empty (Z2 empty result)",
                                   "call": emb(((0, 4), "float32"), ((0,), "int64")),
                                   "expect": ("empty", [0, 4], "sib_embedding_empty_idx", "float32")},
    "embedding-e04b_V0_empty_idx_2d": {"group": "Z2", "entry": "embedding", "clause": "V == 0, idx [2, 0]",
                                       "call": emb(((0, 3, 2), "float32"), ((2, 0), "int64")),
                                       "expect": ("empty", [2, 0, 3, 2], "sib_embedding_empty_idx", "float32")},
    "embedding-e07_host_index_V": {"group": "E2", "entry": "embedding", "clause": "host idx value V at position 1",
                                   "call": emb(((5, 4), "float32"), ((3,), "int64", [0, 5, 1])),
                                   "expect": ("refuse", ["index out of range at position 1", "value 5"])},
    "embedding-e07b_host_index_neg": {"group": "E2", "entry": "embedding", "clause": "host idx value -1 at position 2",
                                      "call": emb(((5, 4), "float32"), ((3,), "int64", [0, 1, -1])),
                                      "expect": ("refuse", ["index out of range at position 2", "value -1"])},
    "embedding-admitted": {"group": "admitted", "entry": "embedding", "clause": "smallest admitted",
                           "call": emb(((5, 4), "float32"), ((3,), "int64", [0, 4, 2])), "expect": ("same_as_B",)},
    "embedding-admitted_rank1_weight": {"group": "admitted", "entry": "embedding", "clause": "weight rank 1",
                                        "call": emb(((5,), "float32"), ((2,), "int64", [4, 0])),
                                        "expect": ("same_as_B",)},
    "embedding-admitted_row0": {"group": "admitted", "entry": "embedding", "clause": "weight [3, 0] (row 0)",
                                "call": emb(((3, 0), "float32"), ((2,), "int64", [0, 2])), "expect": ("same_as_B",)},
    "sib_embedding_empty_idx": {"group": "sibling", "entry": "embedding", "clause": "Build B sibling: V > 0, idx empty",
                                "call": emb(((3, 4), "float32"), ((0,), "int64")), "expect": ("same_as_B",)},
})


def conv(entry, sh, sw):
    def f(tc, H):
        if entry == "col2im":
            return tc._C.col2im(H((1, 4, 9), "float32"), 1, 1, 4, 4, 2, 2, sh, sw, 0, 0)
        return getattr(tc._C, entry)(H((1, 1, 4, 4), "float32"), 2, 2, sh, sw, 0, 0)
    return f


def mx(x, blocks, scales, expert=None):
    def f(tc, H):
        if expert is None:
            return tc.mxfp4_linear(H(*x), H(*blocks), H(*scales))
        return tc.mxfp4_linear_expert(H(*x), H(*blocks), H(*scales), expert)
    return f


def kvp(group):
    def f(tc, H):
        return tc.kv_int4_pack(H((1, 1, 2, 32), "float32"), group)
    return f


def kvu(group, D=32):
    def f(tc, H):
        return tc.kv_int4_unpack(H((1, 1, 2, D // 2), "uint8"), H((1, 1, 2, 1), "float32"), group, 0, 2, "float32")
    return f


def gds(Hk, Hv=2, vH=2):
    def f(tc, H):
        q = H((1, Hk, 32), "float32")
        k = H((1, Hk, 32), "float32")
        v = H((1, vH, 4), "float32")
        return tc.gated_delta_step(q, k, v, H((1, Hv), "float32"), H((1, Hv), "float32"), H((Hv,), "float32"),
                                   H((Hv,), "float32"), H((1, Hv, 32, 4), "float32"))
    return f


for e, (sh, sw) in {"im2col": (0, 1), "col2im": (1, 0), "avg_pool2d": (0, 1), "max_pool2d": (1, 0)}.items():
    ROWS[f"{e}-z_stride_zero"] = {"group": "Z2", "entry": e, "clause": f"stride ({sh}, {sw})", "call": conv(e, sh, sw),
                                  "expect": ("refuse", ["conv/pool stride", "must be nonzero"]),
                                  "sibling": f"sib_{e}_geometry"}
    ROWS[f"sib_{e}_geometry"] = {"group": "sibling", "entry": e, "clause": "Build B sibling: kernel 5 > input 4",
                                 "call": (lambda e_: (lambda tc, H: (tc._C.col2im(H((1, 25, 1), "float32"), 1, 1, 4, 4,
                                                                                  5, 5, 1, 1, 0, 0)
                                                                     if e_ == "col2im" else
                                                                     getattr(tc._C, e_)(H((1, 1, 4, 4), "float32"),
                                                                                        5, 5, 1, 1, 0, 0))))(e),
                                 "expect": ("same_as_B",)}
    ROWS[f"{e}-admitted"] = {"group": "admitted", "entry": e, "clause": "stride (1, 1)", "call": conv(e, 1, 1),
                             "expect": ("same_as_B",)}

ROWS.update({
    "mxfp4_linear-z_K0_nonempty": {"group": "Z2", "entry": "mxfp4_linear", "clause": "G = 0, output [2, 3]",
                                   "call": mx(((2, 0), "float32"), ((3, 0, 16), "uint8"), ((3, 0), "uint8")),
                                   "expect": ("refuse", ["blocks has 0 groups"]), "sibling": "sib_mxfp4_k_mismatch"},
    "mxfp4_linear-z_K0_empty": {"group": "Z2", "entry": "mxfp4_linear", "clause": "G = 0, output [0, 3] (empty)",
                                "call": mx(((0, 0), "float32"), ((3, 0, 16), "uint8"), ((3, 0), "uint8")),
                                "expect": ("empty", [0, 3], "sib_mxfp4_M0", "float32")},
    "mxfp4_linear_expert-z_K0_nonempty": {"group": "Z2", "entry": "mxfp4_linear_expert", "clause": "G = 0",
                                          "call": mx(((2, 0), "float32"), ((2, 3, 0, 16), "uint8"),
                                                     ((2, 3, 0), "uint8"), 1),
                                          "expect": ("refuse", ["blocks has 0 groups"]),
                                          "sibling": "sib_mxfp4_k_mismatch"},
    "sib_mxfp4_k_mismatch": {"group": "sibling", "entry": "mxfp4_linear", "clause": "Build B sibling: K mismatch",
                             "call": mx(((2, 31), "float32"), ((3, 1, 16), "uint8"), ((3, 1), "uint8")),
                             "expect": ("same_as_B",)},
    "sib_mxfp4_M0": {"group": "sibling", "entry": "mxfp4_linear", "clause": "Build B sibling: M == 0",
                     "call": mx(((0, 32), "float32"), ((3, 1, 16), "uint8"), ((3, 1), "uint8")),
                     "expect": ("same_as_B",)},
    "mxfp4_linear-admitted": {"group": "admitted", "entry": "mxfp4_linear", "clause": "G = 1",
                              "call": mx(((2, 32), "float32"), ((3, 1, 16), "uint8"), ((3, 1), "uint8")),
                              "expect": ("same_as_B",)},
    "kv_int4_pack-z_group_zero": {"group": "Z2", "entry": "kv_int4_pack", "clause": "group 0", "call": kvp(0),
                                  "expect": ("refuse", ["group must be nonzero"]), "sibling": "sib_kv_pack_D"},
    "sib_kv_pack_D": {"group": "sibling", "entry": "kv_int4_pack", "clause": "Build B sibling: D % group != 0",
                      "call": kvp(5), "expect": ("same_as_B",)},
    "kv_int4_pack-admitted": {"group": "admitted", "entry": "kv_int4_pack", "clause": "group 32", "call": kvp(32),
                              "expect": ("same_as_B",)},
    "kv_int4_unpack-z_group_zero": {"group": "Z2", "entry": "kv_int4_unpack", "clause": "group 0", "call": kvu(0),
                                    "expect": ("refuse", ["group must be nonzero"]), "sibling": "sib_kv_unpack_slice"},
    "sib_kv_unpack_slice": {"group": "sibling", "entry": "kv_int4_unpack", "clause": "Build B sibling: slice range",
                            "call": (lambda tc, H: tc.kv_int4_unpack(H((1, 1, 2, 16), "uint8"),
                                                                     H((1, 1, 2, 1), "float32"), 32, 1, 2, "float32")),
                            "expect": ("same_as_B",)},
    "kv_int4_unpack-admitted": {"group": "admitted", "entry": "kv_int4_unpack", "clause": "group 32", "call": kvu(32),
                                "expect": ("same_as_B",)},
    "gated_delta_step-z_Hk_zero": {"group": "Z2", "entry": "gated_delta_step", "clause": "q.shape[1] = 0",
                                   "call": gds(0), "expect": ("refuse", ["q.shape[1] = 0"]),
                                   "sibling": "sib_gated_head_mismatch"},
    "sib_gated_head_mismatch": {"group": "sibling", "entry": "gated_delta_step", "clause": "Build B sibling: v heads",
                                "call": gds(1, vH=3), "expect": ("same_as_B",)},
    "gated_delta_step-admitted": {"group": "admitted", "entry": "gated_delta_step", "clause": "Hk 1, H 2",
                                  "call": gds(1), "expect": ("same_as_B",)},
})


BIG = 2 ** 62
G30 = 2 ** 30


def emb_back_zview(wshape):
    def f(tc, H):
        w = tc._C.tensor(np.zeros((0,), np.float32), "cpu", True)
        y = tc.embedding(w.reshape(list(wshape)), H((wshape[0] if wshape[0] else 1,), "int64",
                                                    [0] * (wshape[0] if wshape[0] else 1)))
        y.backward()
        return w.grad
    return f


def emb_zview(wshape, nidx):
    return lambda tc, H: tc.embedding(zview(wshape, "float32")(tc), H((nidx,), "int64", [0] * nidx))


def mx_zview(xshape, expert=None):
    def f(tc, H):
        x = zview(xshape, "float32")(tc)
        if expert is None:
            return tc.mxfp4_linear(x, H((3, 1, 16), "uint8"), H((3, 1), "uint8"))
        return tc.mxfp4_linear_expert(x, H((2, 3, 1, 16), "uint8"), H((2, 3, 1), "uint8"), expert)
    return f


def fused_zview(xshape):
    return lambda tc, H: tc.int4_linear_fused(zview(xshape, "float32")(tc), H((N, K // 2), "uint8"),
                                              H((N, K // GS), "float16"), H((N, K // GS), "float16"), GS)


OVF = ("overflow_same_as_B",)
ROWS.update({
    "embedding-f09_empty_huge_view": {"group": "F09", "entry": "embedding", "clause": "weight view [1, 2^30, 2^30, 0]",
                                      "call": emb_zview((1, G30, G30, 0), 1),
                                      "expect": ("empty_same_as_B", [1, G30, G30, 0], "float32")},
    "embedding_backward-f09_empty_huge_view": {"group": "F09", "entry": "embedding",
                                               "clause": "backward through weight view [1, 2^30, 2^30, 0]",
                                               "call": emb_back_zview((1, G30, G30, 0)),
                                               "expect": ("empty_same_as_B", [0], "float32")},
    "mxfp4_linear-f09_empty_huge_view": {"group": "F09", "entry": "mxfp4_linear", "clause": "x view [2^29, 2^30, 0, 32]",
                                         "call": mx_zview((2 ** 29, G30, 0, 32)),
                                         "expect": ("empty_same_as_B", [2 ** 29, G30, 0, 3], "float32")},
    "mxfp4_linear_expert-f09_empty_huge_view": {"group": "F09", "entry": "mxfp4_linear_expert",
                                                "clause": "x view [2^29, 2^30, 0, 32]",
                                                "call": mx_zview((2 ** 29, G30, 0, 32), 1),
                                                "expect": ("empty_same_as_B", [2 ** 29, G30, 0, 3], "float32")},
    "int4_linear_fused-f09_empty_huge_view": {"group": "F09", "entry": "int4_linear_fused",
                                              "clause": "x view [2^28, 2^30, 0, 16]",
                                              "call": fused_zview((2 ** 28, G30, 0, K)),
                                              "expect": ("empty_same_as_B", [2 ** 28, G30, 0, N], "float32")},
    "embedding-f09_huge_zero_view": {"group": "F09", "entry": "embedding", "clause": "weight view [1, 2^62, 4, 0]",
                                     "call": emb_zview((1, BIG, 4, 0), 3), "expect": OVF},
    "embedding_backward-f09_huge_zero_view_refused_by_forward": {
        "group": "F09", "entry": "embedding",
        "clause": "weight view [1, 2^62, 4, 0]: the forward refuses it, so no backward node exists (ENG6-F2 F03)",
        "call": emb_back_zview((1, BIG, 4, 0)), "expect": OVF},
    "mxfp4_linear-f09_huge_zero_view": {"group": "F09", "entry": "mxfp4_linear", "clause": "x view [2^62, 4, 0, 32]",
                                        "call": mx_zview((BIG, 4, 0, 32)), "expect": OVF},
    "mxfp4_linear_expert-f09_huge_zero_view": {"group": "F09", "entry": "mxfp4_linear_expert",
                                               "clause": "x view [2^62, 4, 0, 32]",
                                               "call": mx_zview((BIG, 4, 0, 32), 1), "expect": OVF},
    "int4_linear_fused-f09_huge_zero_view": {"group": "F09", "entry": "int4_linear_fused",
                                             "clause": "x view [2^62, 4, 0, 16]",
                                             "call": fused_zview((BIG, 4, 0, K)), "expect": OVF},
    "embedding-f09_V0_huge_empty_idx": {"group": "F09", "entry": "embedding", "clause": "weight view [0, 2^62, 4], idx [0]",
                                        "call": lambda tc, H: tc.embedding(zview((0, BIG, 4), "float32")(tc),
                                                                           H((0,), "int64")),
                                        "expect": ("overflow",)},
})


def emb_list(weight, idx):
    return lambda tc, H: tc.embedding(H(*weight), idx)


ROWS.update({
    "embedding-f11_weight_rank0_list": {"group": "F11", "entry": "embedding", "clause": "weight rank 0, list idx [0, 0]",
                                        "call": emb_list(((), "float32"), [0, 0]),
                                        "expect": ("refuse", ["weight must have rank >= 1 (got a rank-0 tensor)"])},
    "embedding-f11_V0_list_nonempty": {"group": "F11", "entry": "embedding",
                                       "clause": "V == 0, list idx [[0, 0, 0], [0, 0, 0]]",
                                       "call": emb_list(((0, 4), "float32"), [[0, 0, 0], [0, 0, 0]]),
                                       "expect": ("refuse", ["weight has 0 rows (V = 0)", "each of idx's 6 indices"])},
    "embedding-f11_V0_list_empty": {"group": "F11", "entry": "embedding", "clause": "V == 0, list idx []",
                                    "call": emb_list(((0, 4), "float32"), []),
                                    "expect": ("empty_same_as_B", [0, 4], "float32")},
})


def E(tc, shape, dtype):
    return tc.empty(tuple(shape), dtype=dtype, device="cpu")


def gds_e(state, v, q):
    def f(tc, H):
        z = E(tc, (0,), "float32")
        return tc.gated_delta_step(E(tc, q, "float32"), z, E(tc, v, "float32"), z, z, z, z, E(tc, state, "float32"))
    return f


def attn_e(entry, q, k, v):
    def f(tc, H):
        qt, kt, kqt, vt = E(tc, q, "float32"), E(tc, k, "float32"), E(tc, k, "float32"), E(tc, v, "float32")
        if entry == "apa_selective_attention":
            return tc._C.apa_selective_attention(qt, kt, kqt, vt, 0.125, 1.0, False)
        if entry == "apa_selective_attention_sink":
            return tc._C.apa_selective_attention_sink(qt, kt, kqt, vt, E(tc, (0,), "float32"), 0.125, 1.0, False)
        if entry == "apa_selective_fwd_train":
            return tc._C.apa_selective_fwd_train(qt, kt, kqt, vt, 0.125, 1.0, False)
        lse = E(tc, q[:3], "float32")
        return tc._C.apa_selective_bwd(qt, kt, kqt, vt, E(tc, tuple(q[:3]) + (v[3],), "float32"), lse, lse, 0.125,
                                       False)
    return f


def heavy_rows(entry):
    def f(tc, H):
        x = tc._C.tensor(np.zeros((2 ** 31, 1), np.float16), "cpu", False)
        if entry == "rms_norm":
            return tc._C.rms_norm(x, tc._C.tensor(np.ones((1,), np.float32), "cpu", False), 1e-6)
        return tc._C.argmax_last_axis(x)
    return f


def int4_k_overflow(entry):
    def f(tc, H):
        p, s, z = E(tc, (0, BIG), "uint8"), E(tc, (0, 1), "float16"), E(tc, (0,), "float16")
        if entry == "int4_dequant":
            return tc.int4_dequant(p, s, z, 128, "float16")
        return getattr(tc, entry)(E(tc, (2, 0), "float32"), p, s, z, 128)
    return f


G58, I31, I32 = 2 ** 58, 2 ** 31, 2 ** 32
OUTSIDE = "is outside [0, 2147483647]"
K_OVF = "K (2 * packed.shape[1]) = 4611686018427387904 * 2 overflows int64"
MX_OVF = "K (32 * blocks' group count G) = 288230376151711744 * 32 overflows int64"
ROWS.update({
    "gated_delta_step-f2_H_intmin_Hk_minus1": {
        "group": "F2-F01", "entry": "gated_delta_step", "clause": "state [0, 2^31, 0, 0], v [0, 2^31, 0], q [0, 2^32-1, 0]",
        "call": gds_e((0, I31, 0, 0), (0, I31, 0), (0, I32 - 1, 0)),
        "expect": ("refuse", ["state.shape[1] = 2147483648", OUTSIDE])},
    "gated_delta_step-f2_q_heads_2pow32": {
        "group": "F2-F01", "entry": "gated_delta_step", "clause": "q.shape[1] = 2^32 (narrowed to 0)",
        "call": gds_e((0, 2, 32, 4), (0, 2, 4), (0, I32, 32)),
        "expect": ("refuse", ["q.shape[1] = 4294967296", OUTSIDE])},
    "gated_delta_step-f2_q_heads_2pow32_minus1": {
        "group": "F2-F01", "entry": "gated_delta_step", "clause": "q.shape[1] = 2^32 - 1 (narrowed to -1)",
        "call": gds_e((0, 2, 32, 4), (0, 2, 4), (0, I32 - 1, 32)),
        "expect": ("refuse", ["q.shape[1] = 4294967295", OUTSIDE])},
    "gated_delta_step-f2_state_Dv_2pow32_plus4": {
        "group": "F2-F01", "entry": "gated_delta_step", "clause": "state [1, 2, 0, 2^32 + 4] (Dv narrowed to 4)",
        "call": gds_e((1, 2, 0, I32 + 4), (0, 2, 0), (0, 1, 0)),
        "expect": ("refuse", ["state.shape[3] = 4294967300", OUTSIDE])},
    "im2col-f2_H_2pow32_plus4": {
        "group": "F2-F01", "entry": "im2col", "clause": "x [0, 1, 2^32 + 4, 4] (H narrowed to 4)",
        "call": lambda tc, H: tc._C.im2col(E(tc, (0, 1, I32 + 4, 4), "float32"), 2, 2, 1, 1, 0, 0),
        "expect": ("refuse", ["input extent 4294967300 exceeds 2147483647"])},
    "max_pool2d-f2_W_2pow32_plus4": {
        "group": "F2-F01", "entry": "max_pool2d", "clause": "x [0, 1, 4, 2^32 + 4] (W narrowed to 4)",
        "call": lambda tc, H: tc._C.max_pool2d(E(tc, (0, 1, 4, I32 + 4), "float32"), 2, 2, 1, 1, 0, 0),
        "expect": ("refuse", ["input extent 4294967300 exceeds 2147483647"])},
    "im2col-f2_OH_2pow32_plus1": {
        "group": "F2-F01", "entry": "im2col", "clause": "x [0, 1, 4, 4], padding 2^31 - 1 (OH = 2^32 + 1, narrowed to 1)",
        "call": lambda tc, H: tc._C.im2col(E(tc, (0, 1, 4, 4), "float32"), 2, 2, 1, 1, I31 - 1, 0),
        "expect": ("refuse", ["output extents (4294967297, 3) exceed 2147483647"])},
    "apa_blend_softmax_sink-f2_rows_over_int_empty": {
        "group": "F2-F01", "entry": "apa_blend_softmax_sink", "clause": "bulk [1, 1, 2^32 + 5, 0] (rows narrowed to 5)",
        "call": lambda tc, H: tc._C.apa_blend_softmax_sink(E(tc, (1, 1, I32 + 5, 0), "float32"),
                                                           E(tc, (1, 1, I32 + 5, 0), "float32"),
                                                           E(tc, (1,), "float32"), 1.0),
        "expect": ("empty_no_calls", [1, 1, I32 + 5, 0], "float32")},
    "apa_selective_attention-f2_rows_2pow32_VD0": {
        "group": "F2-F01", "entry": "apa_selective_attention", "clause": "q [2^11, 2^10, 2^11, 0], v [2^11, 1, 1, 0]",
        "call": attn_e("apa_selective_attention", (2048, 1024, 2048, 0), (2048, 1, 1, 0), (2048, 1, 1, 0)),
        "expect": ("same_as_B",)},
    "apa_selective_fwd_train-f2_rows_2pow32": {
        "group": "F2-F01", "entry": "apa_selective_fwd_train", "clause": "q [2^11, 2^10, 2^11, 0] (rows 2^32, narrowed to 0)",
        "call": attn_e("apa_selective_fwd_train", (2048, 1024, 2048, 0), (2048, 1, 1, 0), (2048, 1, 1, 0)),
        "expect": ("refuse", ["rows B * H * L = 4294967296", OUTSIDE])},
    "rms_norm-f2_rows_2pow31_heavy": {
        "group": "F2-F01", "entry": "rms_norm", "clause": "x float16 [2^31, 1] (4 GiB host; rows narrowed to INT_MIN)",
        "call": heavy_rows("rms_norm"), "expect": ("refuse", ["rows (launch grid) = 2147483648", OUTSIDE])},
    "argmax_last_axis-f2_rows_2pow31_heavy": {
        "group": "F2-F01", "entry": "argmax_last_axis", "clause": "x float16 [2^31, 1] (4 GiB host)",
        "call": heavy_rows("argmax"), "expect": ("refuse", ["rows (launch grid) = 2147483648", OUTSIDE])},
    "mxfp4_linear-f2_K_overflow": {
        "group": "F2-F02", "entry": "mxfp4_linear", "clause": "blocks [0, 2^58, 16] (32 * G overflows)",
        "call": lambda tc, H: tc.mxfp4_linear(H((2, 32), "float32"), E(tc, (0, G58, 16), "uint8"),
                                              E(tc, (0, G58), "uint8")),
        "expect": ("refuse", [MX_OVF])},
    "mxfp4_linear_expert-f2_K_overflow": {
        "group": "F2-F02", "entry": "mxfp4_linear_expert", "clause": "blocks [1, 0, 2^58, 16], expert 0",
        "call": lambda tc, H: tc.mxfp4_linear_expert(H((2, 32), "float32"), E(tc, (1, 0, G58, 16), "uint8"),
                                                     E(tc, (1, 0, G58), "uint8"), 0),
        "expect": ("refuse", [MX_OVF])},
    "kv_int4_unpack-f2_D_overflow": {
        "group": "F2-F02", "entry": "kv_int4_unpack", "clause": "packed [1, 1, 0, 2^62] (2 * packed.shape[3] overflows)",
        "call": lambda tc, H: tc.kv_int4_unpack(E(tc, (1, 1, 0, BIG), "uint8"), E(tc, (1, 1, 0, 1), "float32"), 32, 0, 0,
                                                "float32"),
        "expect": ("refuse", ["D (2 * packed.shape[3]) = 4611686018427387904 * 2 overflows int64"])},
})
for _e in ("apa_selective_attention", "apa_selective_attention_sink", "apa_selective_fwd_train", "apa_selective_bwd"):
    ROWS[f"{_e}-f2_q_heads_2pow32"] = {
        "group": "F2-F01", "entry": _e, "clause": "q [0, 2^32, 1, 0] (H narrowed to 0)",
        "call": attn_e(_e, (0, I32, 1, 0), (0, 1, 1, 0), (0, 1, 1, 4)),
        "expect": ("refuse", ["q.shape[1] = 4294967296", OUTSIDE])}
for _e in INT4:
    ROWS[f"{_e}-f2_K_overflow"] = {"group": "F2-F02", "entry": _e, "clause": "packed [0, 2^62] (2 * packed.shape[1] overflows)",
                                   "call": int4_k_overflow(_e), "expect": ("refuse", [K_OVF])}


IM, SPLIT_S = 2 ** 31 - 1, 2147481601
SPLIT_OVER = "exceeds the CUDA grid y-dimension limit 65535"
K3 = 3074457345618258688


def attn3(entry, q, k, v):
    def f(tc, H):
        qt, kt, kqt, vt = E(tc, q, "float32"), E(tc, k, "float32"), E(tc, k, "float32"), E(tc, v, "float32")
        if entry == "apa_selective_attention_sink":
            return tc._C.apa_selective_attention_sink(qt, kt, kqt, vt, E(tc, (q[1],), "float32"), 0.125, 1.0, False)
        return attn_e(entry, q, k, v)(tc, H)
    return f


def intn_e(K, bits, gs):
    def f(tc, H):
        return tc.intn_dequant(E(tc, (0, 1), "uint8"), E(tc, (0, K // gs), "float16"), E(tc, (0,), "float16"), bits, K,
                               gs, "float16")
    return f


def zview_call(shape, dtype, method, *args):
    def f(tc, H):
        return getattr(zview(shape, dtype)(tc), method)(*args)
    return f


def mxfp4_expert_offset(tc, H):
    zu = tc.empty((0,), dtype="uint8", device="cpu")
    return tc.mxfp4_linear_expert(E(tc, (0, 0), "float32"), zu.reshape([3, 1 << 62, 0, 16]), zu.reshape([3, 1 << 62, 0]),
                                  2)


def fused_sdpa_heavy(tc, H):
    kv = E(tc, (1, 1, 1, 1), "float16")
    return tc._C.fused_sdpa_noncausal(E(tc, (1, 1, IM, 1), "float16"), kv, kv, 1.0)


for _e in ("apa_selective_attention", "apa_selective_attention_sink"):
    ROWS.update({
        f"{_e}-f3_splitk_S_2147481601": {
            "group": "F3-F01", "entry": _e, "clause": "q [1, 1, 1, 0], k [1, 1, 2147481601, 0] (S + 2047 overflows int)",
            "call": attn3(_e, (1, 1, 1, 0), (1, 1, SPLIT_S, 0), (1, 1, SPLIT_S, 0)),
            "expect": ("refuse", ["split-K part count ceil(S / 2048) = 1048576", SPLIT_OVER])},
        f"{_e}-f3_splitk_parts_65537": {
            "group": "F3-F01", "entry": _e, "clause": "S = 65536 * 2048 + 1 (65537 split-K parts)",
            "call": attn3(_e, (1, 1, 1, 0), (1, 1, 65536 * 2048 + 1, 0), (1, 1, 65536 * 2048 + 1, 0)),
            "expect": ("refuse", ["split-K part count ceil(S / 2048) = 65537", SPLIT_OVER])},
        f"{_e}-f3_splitk_parts_65535_admitted": {
            "group": "F3-F01", "entry": _e, "clause": "S = 65535 * 2048 (65535 split-K parts, admitted)",
            "call": attn3(_e, (1, 1, 1, 0), (1, 1, 65535 * 2048, 0), (1, 1, 65535 * 2048, 0)),
            "expect": ("same_as_B",)},
        f"{_e}-f3_rows_L0_BH_2pow32": {
            "group": "F3-F02", "entry": _e, "clause": "q [65536, 65536, 0, 1] (B * H = 2^32, L = 0)",
            "call": attn3(_e, (65536, 65536, 0, 1), (65536, 1, 0, 1), (65536, 1, 0, 1)),
            "expect": ("empty_same_as_B", [65536, 65536, 0, 1], "float32")},
    })
for _e in ("apa_selective_fwd_train", "apa_selective_bwd"):
    ROWS[f"{_e}-f3_rows_L0_BH_2pow32"] = {
        "group": "F3-F02", "entry": _e, "clause": "q [65536, 65536, 0, 1] (B * H = 2^32, L = 0)",
        "call": attn3(_e, (65536, 65536, 0, 1), (65536, 1, 0, 1), (65536, 1, 0, 1)), "expect": ("same_as_B",)}
ROWS.update({
    "apa_int4_decode_plan-f3_fixed_S_intmax": {
        "group": "F3-F01", "entry": "apa_int4_decode_plan", "clause": "rows 1, sequence 2^31 - 1, fixed layout",
        "call": lambda tc, H: tc._C._apa_int4_decode_plan(1, IM, False, False, False),
        "expect": ("value", [1, IM, 1048576, 2048, 1, 0, 1048576, 1])},
    "apa_int4_decode_plan-f3_wave_S_intmax": {
        "group": "F3-F01", "entry": "apa_int4_decode_plan", "clause": "rows 1, sequence 2^31 - 1, wave layout",
        "call": lambda tc, H: tc._C._apa_int4_decode_plan(1, IM, True, False, False),
        "expect": ("value", [1, IM, 56, 38348032, 1, 0, 56, 1])},
    "apa_int4_decode_plan-f3_wave_rows_intmax_S_intmax": {
        "group": "F3-F01", "entry": "apa_int4_decode_plan",
        "clause": "rows 2^31 - 1, sequence 2^31 - 1, wave layout (partition width 2^31)",
        "call": lambda tc, H: tc._C._apa_int4_decode_plan(IM, IM, True, False, False),
        "expect": ("refuse", ["split-K partition width", "= 2147483648", OUTSIDE])},
    "intn_dequant-f3_K_bits_overflow": {
        "group": "F3-F03", "entry": "intn_dequant", "clause": "K = 3074457345618258688, bits 3 (K * bits overflows)",
        "call": intn_e(K3, 3, 128), "expect": ("refuse", [f"packed bits K * bits = {K3} * 3 overflows int64"])},
    "intn_dequant-f3_K_bits_plus7_overflow": {
        "group": "F3-F03", "entry": "intn_dequant", "clause": "K = 2^62 - 2, bits 2 (K * bits + 7 overflows)",
        "call": intn_e(2 ** 62 - 2, 2, 2),
        "expect": ("refuse", ["packed bits K * bits + 7 = 9223372036854775804 + 7 overflows int64"])},
    "im2col-f3_C_kh_kw_overflow": {
        "group": "F3-F03", "entry": "im2col", "clause": "x [0, 2^30, 4, 4], kernel 2^30 x 2^30, padding 2^29",
        "call": lambda tc, H: tc._C.im2col(E(tc, (0, 2 ** 30, 4, 4), "float32"), 2 ** 30, 2 ** 30, 1, 1, 2 ** 29,
                                           2 ** 29),
        "expect": ("refuse", ["output rows C * kh * kw = 1073741824 * 1073741824 * 1073741824 overflows int64"])},
    "mxfp4_linear_expert-f3_expert_offset_overflow": {
        "group": "F3-F04", "entry": "mxfp4_linear_expert", "clause": "blocks [3, 2^62, 0, 16], expert_idx 2",
        "call": mxfp4_expert_offset,
        "expect": ("refuse", ["expert offset expert_idx * N = 2 * 4611686018427387904 overflows int64"])},
    "argmax-f3_axis_split_zero_view": {
        "group": "F3-F03", "entry": "argmax", "clause": "view [2^40, 2^30, 0], axis 2 (outer extent product overflows)",
        "call": zview_call((1 << 40, 1 << 30, 0), "float32", "argmax", 2),
        "expect": ("raises", "OverflowError", ["numel_of: the element count of a shape overflows int64"])},
    "cumsum-f3_axis_split_zero_view": {
        "group": "F3-F03", "entry": "cumsum", "clause": "view [2^40, 2^30, 0], axis 2 (outer extent product overflows)",
        "call": zview_call((1 << 40, 1 << 30, 0), "float32", "cumsum", 2),
        "expect": ("raises", "OverflowError", ["numel_of: the element count of a shape overflows int64"])},
    "flatten-f3_merged_zero_view": {
        "group": "F3-F03", "entry": "flatten", "clause": "view [2^40, 2^30, 0], flatten(0, 1)",
        "call": zview_call((1 << 40, 1 << 30, 0), "float32", "flatten", 0, 1),
        "expect": ("raises", "OverflowError", ["flatten: the merged extent product overflows int64"])},
    "kv_int4_pack-f3_rows_zero_view": {
        "group": "F3-F03", "entry": "kv_int4_pack", "clause": "view [2^40, 2^30, 0, 32] (B * KV overflows)",
        "call": lambda tc, H: tc.kv_int4_pack(zview((1 << 40, 1 << 30, 0, 32), "float32")(tc), 32),
        "expect": ("same_as_B",)},
    "apa_selective_attention_int4-f3_rows64_zero_view": {
        "group": "F3-F03", "entry": "apa_selective_attention_int4", "clause": "q view [2, 2^62, 0, 2] (B * H overflows)",
        "call": lambda tc, H: tc._C.apa_selective_attention_int4(zview((2, 1 << 62, 0, 2), "float16")(tc),
                                                                 E(tc, (2, 1, 1, 2), "float16"),
                                                                 E(tc, (2, 1, 1, 2), "float16"), 0.125, 1.0, False),
        "expect": ("same_as_B",)},
    "fused_sdpa_noncausal-f3_Lq_intmax_heavy": {
        "group": "F3-F01", "entry": "fused_sdpa_noncausal", "clause": "q float16 [1, 1, 2^31 - 1, 1] (4 GiB host)",
        "call": fused_sdpa_heavy, "expect": ("same_as_B",)},
})
