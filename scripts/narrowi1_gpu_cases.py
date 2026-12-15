"""NARROW-I1 G6 line cases: each staged line's operands and calls (imported by scripts/narrowi1_gpu_step.py inside the
lease, and by scripts/narrowi1_host_proof.py on the host with the GPU hidden). No engine import at module level.

Prior art: none known to me.
"""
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

    def spec(tag, fn, sample=None, reference=None, expect_msg=None, **facts):
        specs.append({"tag": tag, "fn": fn, "sample": sample, "reference": reference, "expect_msg": expect_msg,
                      "facts": facts})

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
    elif line == "n2":
        b2 = full([1, n31], 0.0, "float16")
        r2 = full([1, n31], 0.0, "float16")
        spec("D2_device", lambda: tc.apa_blend_softmax(b2, r2, 0.5), expect_msg=rows.ROWS["D2"]["expect"][1],
             contract={"rank_shape_eq_bulk": list(b2.shape) == list(r2.shape), "S": b2.shape[-1]})
    return specs
