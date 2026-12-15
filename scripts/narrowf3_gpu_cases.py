"""NARROW-F3 GPU line cases: each staged line's operands and calls (copy of scripts/narrowf2_gpu_cases.py)."""
# Prior art: none known to me.
T31 = 1 << 31
POISON = 7.25
ROWKEY = {"d6c": "D6c", "d8c": "D8c", "d10c": "D10c", "d8a": "D8a", "d6b": "D6b", "d7": "D7"}


def prepare(line, arm, tc, np, rows, dev="cuda", n31=T31):
    """Build one line's operands on `dev`; return its call specs (tag, fn, sample, reference, expect_msg, facts)."""
    def full(shape, v, dt):
        return tc._C._core_full([int(s) for s in shape], float(v), dt, dev)  # float dtypes only

    def up(a):
        return tc._C.tensor(np.ascontiguousarray(a), dev, False)

    def onehot_x(k):
        a = np.zeros((1, k), np.float16)
        a[0, 0] = 1.0
        return up(a)

    specs = []

    def spec(tag, fn, sample=None, reference=None, expect_msg=None, timed=False, **facts):
        specs.append({"tag": tag, "fn": fn, "sample": sample, "reference": reference, "expect_msg": expect_msg,
                      "timed": timed, "facts": facts})

    if line == "d1":
        bnd = full([n31], 0.0, "float16")
        cb = np.full(n31 + 1, 2.0, np.float16)
        cb[0] = 1.0
        cbd = up(cb)
        del cb
        rot = up(np.full(8, 1.0, np.float16))
        spec("D1", lambda: tc._C.apa_quantize_gather(rot, bnd, cbd), sample=list(range(8)), reference=[2.0] * 8,
             expect_msg=rows.ROWS["D1"]["expect"][1], operands=(rot, bnd, cbd),
             contract={"same_dtype": rot.dtype == bnd.dtype == cbd.dtype, "codebook_ge_nb_plus_1":
                       cbd.shape[0] >= bnd.shape[0] + 1, "nb": bnd.shape[0]})
    elif line in ("d6c", "d8c", "d10c"):
        x = onehot_x(n31)
        if line == "d6c":
            gs = n31 // 2
            p, s = up(np.full([1, n31 // 2], 0x99, np.uint8)), up(np.ones((1, 2), np.float16))
            z = up(np.zeros((0,), np.float16))
            fn = lambda: tc.int4_linear_fused(x, p, s, z, gs)  # noqa: E731
            c = {"K_eq_2_packed1": x.shape[1] == 2 * p.shape[1], "scales_N_K_over_gs": list(s.shape) == [1, n31 // gs],
                 "tile_path": not (gs % 8 == 0 and n31 % 8 == 0 and n31 * 2 <= 96 * 1024)}
        elif line == "d8c":
            gs = n31 // 2
            p, s = up(np.full([1, n31 // 4], 0xFF, np.uint8)), up(np.ones((1, 2), np.float16))
            z = up(np.zeros((0,), np.float16))
            fn = lambda: tc.intn_linear_fused(x, p, s, z, 2, n31, gs)  # noqa: E731
            c = {"bytes_eq_packed1": (n31 * 2 + 7) // 8 == p.shape[1], "scales_N_G": list(s.shape) == [1, n31 // gs],
                 "tile_path": n31 * 2 > 96 * 1024}
        else:
            g = n31 // 32
            p, s = up(np.full([1, g, 16], 0x22, np.uint8)), up(np.full([1, g], 127, np.uint8))
            fn = lambda: tc.mxfp4_linear(x, p, s)  # noqa: E731
            c = {"K_eq_32G": x.shape[1] == 32 * p.shape[1], "scales_match": list(s.shape) == list(p.shape)[:2],
                 "tile_path": n31 * 2 > 96 * 1024}
        spec(ROWKEY[line], fn, sample=[0], reference=[1.0], expect_msg=rows.ROWS[ROWKEY[line]]["expect"][1],
             contract=c)
    elif line in ("d8a", "d6b", "d7"):
        if line == "d8a":
            x, p, s = full([n31, 1], 1.0, "float16"), up(np.full([1, 1], 0xFF, np.uint8)), full([1, 1], 1.0, "float16")
            z = up(np.zeros((0,), np.float16))
            out_shape, fn = [n31, 1], (lambda: tc.intn_linear_fused(x, p, s, z, 2, 1, 1))
            c = {"M": x.shape[0], "tile_path": x.shape[0] != 1}
        elif line == "d6b":
            x = up(np.array([[1.0, 0.0]], np.float16))
            p, s = up(np.full([n31, 1], 0x99, np.uint8)), full([n31, 1], 1.0, "float16")
            z = up(np.zeros((0,), np.float16))
            out_shape, fn = [1, n31], (lambda: tc.int4_linear_fused(x, p, s, z, 2))
            c = {"N": p.shape[0], "tile_path": 2 % 8 != 0}
        else:
            x = up(np.array([[1.0]], np.float16))
            p, s = up(np.full([n31, 1], 0xFF, np.uint8)), full([n31, 1], 1.0, "float16")
            z = up(np.zeros((0,), np.float16))
            out_shape, fn = [1, n31], (lambda: tc.intn_linear_fused(x, p, s, z, 2, 1, 1))
            c = {"N": p.shape[0], "gemv_path": True}
        sample = [0, 1, n31 // 2, n31 - 1]
        if arm == "B":
            poison = full(out_shape, POISON, "float16")
            del poison
        spec(ROWKEY[line], fn, sample=sample, reference=[1.0] * len(sample),
             expect_msg=rows.ROWS[ROWKEY[line]]["expect"][1], contract=c)
    elif line == "d12":
        rng = np.random.default_rng(1214)
        bulk = up(rng.standard_normal((1, 1, 8, 16)).astype(np.float16))
        rank = up(rng.standard_normal((1, 1, 8, 16)).astype(np.float16))
        sinks = up(np.array([0.5], np.float16))
        q = up(rng.standard_normal((1, 2, 8, 64)).astype(np.float32)).astype("bfloat16")
        k = up(rng.standard_normal((1, 1, 16, 64)).astype(np.float32)).astype("bfloat16")
        v = up(rng.standard_normal((1, 1, 16, 64)).astype(np.float32)).astype("bfloat16")
        kc, ks = (tc.apa_gemm_selective_quantize_k(k) if dev == "cuda" else
                  (up(np.zeros((1, 1, 16, 64), np.uint8)), up(np.ones((1, 1, 16), np.float32))))
        big = (1 << 32) + 5
        ents = {
            "bs": ("apa_blend_softmax", lambda **a: tc.apa_blend_softmax(bulk, rank, 0.5, row0=0, **a)),
            "bss": ("apa_blend_softmax_sink", lambda **a: tc.apa_blend_softmax_sink(bulk, rank, sinks, 0.5, row0=0,
                                                                                    **a)),
            "gsa": ("apa_gemm_selective_attention",
                    lambda **a: tc.apa_gemm_selective_attention(q, k, v, 0.125, 1.0, True, row0=0, **a)),
            "gsac": ("apa_gemm_selective_attention_cached",
                     lambda **a: tc.apa_gemm_selective_attention(q, k, v, 0.125, 1.0, True, row0=0, k_codes=kc,
                                                                 k_scales=ks, **a)),
            "gsad": ("apa_gemm_selective_debug",
                     lambda **a: tc.apa_gemm_selective_debug(q, k, 0.125, 1.0, True, row0=0, **a)),
        }
        for tag, (entry, f) in ents.items():
            for argname in ("Lq", "window"):
                other = {"Lq": 8, "window": 0} if argname == "window" else {"window": 0}
                for suffix, val in (("big", big), ("small", 5), ("zero", 0)):
                    spec(f"{tag}_{argname}_{suffix}", (lambda f=f, a={**other, argname: val}: f(**a)),
                         expect_msg=rows.msg(entry, argname, big, -(1 << 31)) if suffix == "big" else None,
                         contract={"value": val, "narrowed": ((val + (1 << 31)) % (1 << 32)) - (1 << 31)})
    elif line == "r6b_device":
        rot = up(np.full(4, 0.5, np.float32))
        bnd = tc._C.tensor(np.array([0.0, 1.0, 2.0], np.float32), "cpu", False)
        cbd = up(np.arange(4, dtype=np.float32))
        spec("R6b_device", lambda: tc._C.apa_quantize_gather(rot, bnd, cbd),
             expect_msg="apa_quantize_gather: boundaries and codebook must be on rotated's device cuda:0 (got cpu and "
                        "cuda:0); refused", contract={"rotated_device": rot.device, "boundaries_device": bnd.device})
        bnd2 = up(np.array([0.0, 1.0, 2.0], np.float32))
        cbh = tc._C.tensor(np.arange(4, dtype=np.float32), "cpu", False)
        spec("R6b_device_codebook", lambda: tc._C.apa_quantize_gather(rot, bnd2, cbh),
             expect_msg="apa_quantize_gather: boundaries and codebook must be on rotated's device cuda:0 (got cuda:0 "
                        "and cpu); refused", contract={"rotated_device": rot.device, "codebook_device": cbh.device})
    elif line == "cost_blend":
        rng = np.random.default_rng(1215)
        S, H = (8192, 32) if dev == "cuda" else (256, 2)
        for dt in ("float16", "float32", "bfloat16"):
            def mat(dt=dt):
                a = rng.standard_normal((1, H, 1, S)).astype(np.float32)
                return up(a.astype(np.float16)) if dt == "float16" else (up(a) if dt == "float32" else
                                                                         up(a).astype("bfloat16"))
            bulk, rank = mat(), mat()
            sv = rng.standard_normal(H).astype(np.float32)
            sinks = up(sv.astype(np.float16)) if dt == "float16" else (up(sv) if dt == "float32" else
                                                                       up(sv).astype("bfloat16"))
            spec(f"{dt}_blend_bounded", lambda b=bulk, r=rank: tc.apa_blend_softmax(b, r, 0.5, Lq=S, row0=S - 1,
                                                                                      window=0),
                 timed=True, contract={"bounded": True, "S": S, "dtype": bulk.dtype == dt})
            spec(f"{dt}_blend_window", lambda b=bulk, r=rank: tc.apa_blend_softmax(b, r, 0.5, Lq=S, row0=S - 1,
                                                                                     window=S // 4),
                 timed=True, contract={"bounded": True, "S": S, "dtype": bulk.dtype == dt})
            spec(f"{dt}_blend_legacy", lambda b=bulk, r=rank: tc.apa_blend_softmax(b, r, 0.5), timed=True,
                 contract={"legacy_path_Lq_0": True, "S": S, "dtype": rank.dtype == dt})
            spec(f"{dt}_sink_bounded", lambda b=bulk, r=rank, k=sinks: tc.apa_blend_softmax_sink(
                b, r, k, 0.5, Lq=S, row0=S - 1, window=0), timed=True,
                 contract={"bounded": True, "sinks_match_H": sinks.shape[0] == H, "dtype": sinks.dtype == dt})
            spec(f"{dt}_sink_legacy", lambda b=bulk, r=rank, k=sinks: tc.apa_blend_softmax_sink(b, r, k, 0.5),
                 timed=True, contract={"legacy_path_Lq_0": True, "sinks_match_H": sinks.shape[0] == H})
    elif line == "row0":
        import narrowf2_row0_model as rm
        top, bottom = (1 << 63) - 1, -(1 << 63)
        z = {s: up(np.zeros(s, np.float32)) for s in ((1, 1), (2, 2), (1, 1, 1, 1), (1, 1, 2, 2))}
        sk = up(np.zeros(1, np.float32))
        for tag, shape, Lq, r0 in (("max", 1, 1, top), ("max_2", 2, 2, top), ("min", 1, 3, bottom),
                                   ("beyond", 1, 1, 1 << 40), ("in_range", 1, 1, 0)):
            for ent in ("blend", "sink"):
                b = z[(shape, shape)] if ent == "blend" else z[(1, 1, shape, shape)]
                ref = []
                for i in range(shape):
                    hi, lo = rm.exact(r0, shape, Lq, i, 0)
                    n = hi - lo + (1 if ent == "sink" else 0)
                    ref += [(1.0 / n if lo <= j < hi else 0.0) if n else 0.0 for j in range(shape)]
                fn = ((lambda b=b, Lq=Lq, r0=r0: tc.apa_blend_softmax(b, b, 0.0, Lq=Lq, row0=r0, window=0))
                      if ent == "blend" else
                      (lambda b=b, Lq=Lq, r0=r0: tc.apa_blend_softmax_sink(b, b, sk, 0.0, Lq=Lq, row0=r0, window=0)))
                spec(f"{ent}_{tag}", fn, sample=list(range(shape * shape)), reference=ref,
                     contract={"S": shape, "Lq": Lq, "row0": str(r0), "rows_equal_Lchunk": True,
                               "F_endpoint_arithmetic": "overflows" if tag in ("max", "max_2", "min") else "defined",
                               "dtype_float32": b.dtype == "float32", "bounded": Lq > 0})
    elif line == "n2":
        b2 = full([1, n31], 0.0, "float16")
        spec("D2_device", lambda: tc.apa_blend_softmax(b2, b2, 0.5), expect_msg=rows.ROWS["D2"]["expect"][1],
             contract={"rank_is_bulk": True, "S": b2.shape[-1], "bulk_shape": str(list(b2.shape)),
                       "device": str(b2.device), "dtype_float16": b2.dtype == "float16"})
    elif line == "cost_gemm":
        rng = np.random.default_rng(1216)
        M, K, N, gs = (64, 4096, 4096, 128) if dev == "cuda" else (4, 256, 32, 128)
        xa = (rng.standard_normal((M, K)) * 0.5).astype(np.float32)
        p4 = up(rng.integers(0, 256, (N, K // 2), dtype=np.uint8))
        s4 = up((rng.random((N, K // gs)) * 0.02 + 0.01).astype(np.float16))
        pn = up(rng.integers(0, 256, (N, (3 * K + 7) // 8), dtype=np.uint8))
        z = up(np.zeros((0,), np.float16))
        for dt in ("float16", "float32", "bfloat16"):
            x = up(xa.astype(np.float16)) if dt == "float16" else (up(xa) if dt == "float32" else
                                                                    up(xa).astype("bfloat16"))
            spec(f"{dt}_int4_tile", lambda x=x: tc.int4_linear_fused(x, p4, s4, z, gs), timed=True,
                 contract={"tile_path": M != 1, "K_eq_2_packed1": K == 2 * p4.shape[1], "dtype": x.dtype == dt})
            spec(f"{dt}_intn3_tile", lambda x=x: tc.intn_linear_fused(x, pn, s4, z, 3, K, gs), timed=True,
                 contract={"tile_path": M != 1, "bytes_eq_packed1": (3 * K + 7) // 8 == pn.shape[1],
                           "dtype": x.dtype == dt})
    return specs
