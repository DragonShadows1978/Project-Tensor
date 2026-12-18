"""ENG8-A GPU rows (skipped with the GPU hidden): GA3 real OOM then an unrelated upload; GA4 composed SDPA excludes a
non-finite V key exactly where attn_mask is -inf or the key is causally masked; GA5 tc.causal_pv rows on blend-kernel
weights (future key, windowed past key, finite V, autograd); W1b multi-pair refine witness (ENG7REV2-F05).

ENG8A_ROW_RECORD_DIR, when set, receives raw outputs (<row>_<name>.npy) for the cross-build comparison of finite-V
results (L25: each build in its own process, compared afterwards). ENG8A_W1B_LIB names the W1b probe library.
Bitwise comparisons are per element on same-width unsigned views after dtype and shape checks; compared arrays are
checked nonzero and non-constant first (L19).

Prior art: FlashAttention-2 predicate masking (Dao, 2023); PyTorch SDPA float-mask semantics; ENG7 SB2 grouping and
W1 refine witness (this repo); Harris (2007) and Luitjens (2014) for the warp reduction the W1b host model follows.
"""
import ctypes
import os

import numpy as np
import pytest

import tensor_cuda as tc
from tensor_cuda import functional as F

GPU = os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "99")
pytestmark = pytest.mark.skipif(not GPU, reason="GPU rows; the GPU is hidden")
SEED = 20261214
RECORD = os.environ.get("ENG8A_ROW_RECORD_DIR")


def bits(t):
    a = np.ascontiguousarray(t.numpy() if hasattr(t, "numpy") else t).astype(np.float32)
    return a.view(np.uint32)


def informative(a):
    a = np.asarray(a, np.float32)
    fin = a[np.isfinite(a)]
    assert fin.size and np.any(fin != 0), "zero reference"
    assert np.unique(fin).size > 1, "constant reference"


def save(name, t):
    if RECORD:
        os.makedirs(RECORD, exist_ok=True)
        np.save(os.path.join(RECORD, name + ".npy"), np.ascontiguousarray(t.numpy()).astype(np.float32))


def dev(a, dtype):
    return tc.tensor(np.asarray(a, np.float32), device="cuda", dtype=dtype)


def qkv(dtype, L=4, S=4, D=8, H=1):
    rng = np.random.default_rng(SEED)
    q, k, v = (rng.standard_normal((1, H, n, D)).astype(np.float32) for n in (L, S, S))
    return q, k, v


def test_ga3_real_oom_then_upload():
    x = tc.tensor(np.ones(1, np.float32), device="cuda")
    with pytest.raises((RuntimeError, MemoryError)) as exc:
        x.expand([2 ** 38])
    assert "out of memory" in str(exc.value).lower(), str(exc.value)
    y = tc.tensor(np.ones(4, np.float32), device="cuda")
    assert np.array_equal((y + y).numpy(), np.full(4, 2, np.float32))


def band_mask(L, S, dtype, hide=None, value=-np.inf):
    m = np.zeros((L, S), np.float32)
    if hide is None:
        m[np.triu_indices(L, 1, S)] = value
    else:
        for i, j in hide:
            m[i, j] = value
    return dev(m, dtype)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_ga4_band_mask_future_inf(dtype):
    q, k, v = qkv(dtype)
    bad, ref = v.copy(), v.copy()
    bad[..., 3, :] = np.inf
    ref[..., 3, :] = 0
    m = band_mask(4, 4, dtype)
    out = F.scaled_dot_product_attention(dev(q, dtype), dev(k, dtype), dev(bad, dtype), attn_mask=m)
    want = F.scaled_dot_product_attention(dev(q, dtype), dev(k, dtype), dev(ref, dtype), attn_mask=m)
    o, w = out.numpy(), want.numpy()
    informative(w[..., :3, :])
    assert np.isfinite(o[..., :3, :]).all(), o
    assert np.array_equal(bits(o)[..., :3, :], bits(w)[..., :3, :])
    assert not np.isfinite(o[..., 3, :]).all(), o


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_ga4_causal_and_mask_inside_window(dtype):
    q, k, v = qkv(dtype)
    bad, ref = v.copy(), v.copy()
    bad[..., 1, :] = np.inf
    ref[..., 1, :] = 0
    m = band_mask(4, 4, dtype, hide=[(3, 1)])
    out = F.scaled_dot_product_attention(dev(q, dtype), dev(k, dtype), dev(bad, dtype), attn_mask=m, is_causal=True)
    want = F.scaled_dot_product_attention(dev(q, dtype), dev(k, dtype), dev(ref, dtype), attn_mask=m,
                                          is_causal=True)
    o, w = out.numpy(), want.numpy()
    informative(w)
    for row in (0, 3):
        assert np.isfinite(o[..., row, :]).all(), (row, o)
        assert np.array_equal(bits(o)[..., row, :], bits(w)[..., row, :]), row
    for row in (1, 2):
        assert not np.isfinite(o[..., row, :]).all(), (row, o)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_ga4_finite_negative_mask_stays_visible(dtype):
    q, k, v = qkv(dtype)
    bad = v.copy()
    bad[..., 3, :] = np.inf
    m = band_mask(4, 4, dtype, hide=[(0, 3)], value=-1e4)
    out = F.scaled_dot_product_attention(dev(q, dtype), dev(k, dtype), dev(bad, dtype), attn_mask=m)
    assert not np.isfinite(out.numpy()[..., 0, :]).all(), out.numpy()


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("case", ["band", "causal_mask", "negative"])
def test_ga4_finite_v_record(dtype, case):
    q, k, v = qkv(dtype)
    m = {"band": band_mask(4, 4, dtype), "causal_mask": band_mask(4, 4, dtype, hide=[(3, 1)]),
         "negative": band_mask(4, 4, dtype, hide=[(0, 3)], value=-1e4)}[case]
    out = F.scaled_dot_product_attention(dev(q, dtype), dev(k, dtype), dev(v, dtype), attn_mask=m,
                                         is_causal=case == "causal_mask")
    informative(out.numpy())
    save(f"ga4_finite_{case}_{dtype}", out)


S, LQ, ROWS, H, VD = 12, 8, 4, 2, 8


def blend_weights(window, dtype="float32"):
    rng = np.random.default_rng(SEED + window)
    bulk = dev(rng.standard_normal((1, H, ROWS, S)), dtype)
    rank = dev(rng.standard_normal((1, H, ROWS, S)), dtype)
    sinks = dev(rng.standard_normal(H), dtype)
    return tc.apa_blend_softmax_sink(bulk, rank, sinks, 0.5, LQ, 0, window)


def values(inf_keys, dtype="float32"):
    v = np.random.default_rng(SEED + 7).standard_normal((1, H, S, VD)).astype(np.float32)
    for j in inf_keys:
        v[..., j, :] = np.inf
    return v


def zeroed(v, keys):
    v = v.copy()
    for j in keys:
        v[..., j, :] = 0
    return v


FIRST = S - LQ + 0


def visible(row, window):
    hi = min(max(FIRST + row + 1, 0), S)
    return (max(0, hi - window) if window > 0 else 0), hi


@pytest.mark.parametrize("window", [0, 3])
def test_ga5_causal_pv_rows(window):
    w = blend_weights(window)
    inf_keys = [10] if window == 0 else [0, 5, 10]
    v = values(inf_keys)
    out = tc.causal_pv(w, dev(v, "float32"), chunk_rows=ROWS, first_query=FIRST, window=window).numpy()
    for row in range(ROWS):
        lo, hi = visible(row, window)
        hidden = [j for j in inf_keys if not lo <= j < hi]
        ref = tc.matmul(w, dev(zeroed(v, hidden), "float32")).numpy()
        if len(hidden) == len(inf_keys):
            informative(ref[..., row, :])
            assert np.isfinite(out[..., row, :]).all(), (row, out)
        assert np.array_equal(bits(out)[..., row, :], bits(ref)[..., row, :]), (window, row)


def test_ga5_causal_pv_finite_v_is_matmul():
    w = blend_weights(3)
    v = dev(values([]), "float32")
    out = tc.causal_pv(w, v, chunk_rows=ROWS, first_query=FIRST, window=3)
    ref = tc.matmul(w, v)
    informative(ref.numpy())
    assert np.array_equal(bits(out), bits(ref))
    save("ga5_finite", out)


def test_ga5_bottom_right_equals_private_causal_pv():
    w = blend_weights(0)
    v = dev(values([10]), "float32")
    out = tc.causal_pv(w, v, chunk_rows=ROWS, first_query=S - ROWS)
    assert np.array_equal(bits(out), bits(F._causal_pv(w, v)))


def test_ga5_autograd_matches_composed_reference():
    w0 = blend_weights(3).numpy()
    v0 = values([])
    w1 = tc.tensor(w0, device="cuda", requires_grad=True)
    v1 = tc.tensor(v0, device="cuda", requires_grad=True)
    tc.causal_pv(w1, v1, chunk_rows=ROWS, first_query=FIRST, window=3).sum().backward()
    w2 = tc.tensor(w0, device="cuda", requires_grad=True)
    v2 = tc.tensor(v0, device="cuda", requires_grad=True)
    tc.matmul(w2, v2).sum().backward()
    for got, want in ((w1.grad, w2.grad), (v1.grad, v2.grad)):
        assert got is not None
        informative(want.numpy())
        assert np.array_equal(bits(got), bits(want))


def test_w1b_multi_pair_refine():
    lib_path = os.environ.get("ENG8A_W1B_LIB")
    if not lib_path:
        pytest.skip("ENG8A_W1B_LIB (the W1b probe library) is not set")
    lib = ctypes.CDLL(lib_path)
    lib.eng8a_w1b.restype = ctypes.c_int
    lib.eng8a_w1b.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_float]
    lib.eng8a_w1b_host.restype = None
    lib.eng8a_w1b_host.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_float]
    rows, keys, d = 4, 64, 128
    counts = np.array([9, 17, 33, 64], np.int32)
    rng = np.random.default_rng(SEED)
    q = (rng.standard_normal((rows, d)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    k = (rng.standard_normal((rows * keys, d)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    indices = np.concatenate([r * keys + np.sort(rng.choice(keys, c, replace=False))
                              for r, c in enumerate(counts)]).astype(np.int32)
    ends = np.cumsum(counts).astype(np.int32)
    scale = np.float32(d ** -0.5)
    dev_scores = np.full(rows * keys, -7.0, np.float32)
    host_scores = dev_scores.copy()
    rc = lib.eng8a_w1b(q.ctypes.data, k.ctypes.data, dev_scores.ctypes.data, indices.ctypes.data, ends.ctypes.data,
                       rows, keys, d, len(indices), scale)
    assert rc == 0, rc
    lib.eng8a_w1b_host(q.ctypes.data, k.ctypes.data, host_scores.ctypes.data, indices.ctypes.data, ends.ctypes.data,
                       rows, keys, d, len(indices), scale)
    informative(host_scores[indices])
    assert np.array_equal(dev_scores.view(np.uint32), host_scores.view(np.uint32))
    untouched = np.setdiff1d(np.arange(rows * keys), indices)
    assert np.all(dev_scores[untouched] == -7.0)
    if RECORD:
        os.makedirs(RECORD, exist_ok=True)
        np.save(os.path.join(RECORD, "w1b_device.npy"), dev_scores)
        np.save(os.path.join(RECORD, "w1b_host.npy"), host_scores)


def nonfinite_rows(a):
    a = np.asarray(a, np.float32)
    return [not np.isfinite(a[..., r, :]).all() for r in range(a.shape[-2])]


GF4_S, GF4_CHUNK, GF4_ROWS = 6, 4, 8


@pytest.mark.parametrize("window", [0, 3])
@pytest.mark.parametrize("first", [2 ** 63 - 1, 2 ** 63 - 4, -2 ** 63])
def test_gf4_f01_extreme_first_query(first, window):
    rng = np.random.default_rng(SEED + 11)
    w = dev(np.abs(rng.standard_normal((1, 1, GF4_ROWS, GF4_S))) + 0.25, "float32")
    v = rng.standard_normal((1, 1, GF4_S, VD)).astype(np.float32)
    inf_keys = [0, GF4_S - 1]
    for j in inf_keys:
        v[..., j, :] = np.inf
    out = tc.causal_pv(w, dev(v, "float32"), chunk_rows=GF4_CHUNK, first_query=first, window=window).numpy()
    base = tc.matmul(w, dev(zeroed(v, inf_keys), "float32")).numpy()
    informative(base)
    want_nonfinite = []
    for row in range(GF4_ROWS):
        hi = min(max(first + row % GF4_CHUNK + 1, 0), GF4_S)
        lo = max(0, hi - window) if window > 0 else 0
        hidden = [j for j in inf_keys if not lo <= j < hi]
        ref = tc.matmul(w, dev(zeroed(v, hidden), "float32")).numpy()
        want_nonfinite.append(len(hidden) < len(inf_keys))
        if len(hidden) == len(inf_keys):
            assert np.array_equal(bits(out)[..., row, :], bits(ref)[..., row, :]), (first, window, row)
    assert nonfinite_rows(out) == want_nonfinite, (first, window, nonfinite_rows(out), want_nonfinite)
    save(f"gf4_f01_{'max' if first > 0 else 'min'}{first % 8}_w{window}_base", tc.tensor(base, device="cuda"))


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("lq", [1, 4])
def test_gf4_f02_causal_rows_from_query(dtype, lq):
    rng = np.random.default_rng(SEED + 13)
    q = rng.standard_normal((1, 1, lq, 8)).astype(np.float32)
    k = rng.standard_normal((1, 1, 4, 8)).astype(np.float32)
    v = rng.standard_normal((1, 1, 4, 8)).astype(np.float32)
    bad = v.copy()
    bad[..., 3, :] = np.inf
    m = dev(np.zeros((1, 1, 4, 4), np.float32), dtype)
    out = F.scaled_dot_product_attention(dev(q, dtype), dev(k, dtype), dev(bad, dtype), attn_mask=m, is_causal=True)
    want = F.scaled_dot_product_attention(dev(q, dtype), dev(k, dtype), dev(zeroed(v, [3]), dtype), attn_mask=m,
                                          is_causal=True)
    fin = F.scaled_dot_product_attention(dev(q, dtype), dev(k, dtype), dev(v, dtype), attn_mask=m, is_causal=True)
    o, w = out.numpy(), want.numpy()
    informative(w)
    informative(fin.numpy())
    save(f"gf4_f02_finite_lq{lq}_{dtype}", fin)
    sees = [True] * 4 if lq == 1 else [False, False, False, True]
    assert nonfinite_rows(o) == sees, (lq, nonfinite_rows(o))
    for row in range(4):
        if not sees[row]:
            assert np.array_equal(bits(o)[..., row, :], bits(w)[..., row, :]), (lq, row)


def composed_rows(weights, value, hidden_rows):
    """Per-row reference: weights row i @ value with row i's hidden keys replaced by zeros, through slice and cat."""
    lead = list(value.shape[:-2])
    keys, width = value.shape[-2], value.shape[-1]
    zero = tc.tensor(np.zeros(lead + [1, width], np.float32), device="cuda")
    rows = []
    for i, hidden in enumerate(hidden_rows):
        parts = [zero if j in hidden else value.slice(-2, j, 1) for j in range(keys)]
        rows.append(tc.matmul(weights.slice(-2, i, 1), tc.cat(parts, dim=-2)))
    return tc.cat(rows, dim=-2)


def dyadic(rng, shape, scale):
    return (rng.integers(-8, 9, shape) / scale).astype(np.float32)


def grads_equal(pairs):
    for name, got, want in pairs:
        assert got is not None and want is not None, name
        g, r = got.numpy(), want.numpy()
        assert g.dtype == r.dtype and g.shape == r.shape, name
        informative(r)
        assert np.array_equal(bits(g), bits(r)), name


def test_gf4_rf5_causal_pv_autograd():
    rng = np.random.default_rng(SEED + 17)
    keys, rows, width, first, window, inf_keys = 8, 4, 4, 4, 3, [2, 6]
    w0 = np.zeros((1, 2, rows, keys), np.float32)
    hidden_rows = []
    for r in range(rows):
        hi = min(max(first + r + 1, 0), keys)
        lo = max(0, hi - window)
        w0[..., r, lo:hi] = (rng.integers(1, 8, (1, 2, hi - lo)) / 8).astype(np.float32)
        hidden_rows.append({j for j in inf_keys if not lo <= j < hi})
    assert len({frozenset(h) for h in hidden_rows}) >= 2
    v0 = dyadic(rng, (1, 2, keys, width), 4)
    for j in inf_keys:
        v0[..., j, :] = np.inf
    w1 = tc.tensor(w0, device="cuda", requires_grad=True)
    v1 = tc.tensor(v0, device="cuda", requires_grad=True)
    out1 = tc.causal_pv(w1, v1, chunk_rows=rows, first_query=first, window=window)
    out1.sum().backward()
    w2 = tc.tensor(w0, device="cuda", requires_grad=True)
    v2 = tc.tensor(v0, device="cuda", requires_grad=True)
    out2 = composed_rows(w2, v2, hidden_rows)
    out2.sum().backward()
    assert np.array_equal(bits(out1), bits(out2))
    grads_equal([("weights", w1.grad, w2.grad), ("value", v1.grad, v2.grad)])


def test_gf4_rf5_masked_sdpa_autograd():
    rng = np.random.default_rng(SEED + 19)
    keys, rows, width, d, inf_keys = 8, 4, 4, 8, [2, 6]
    visible = [range(0, 4), range(3, 5), range(4, 8), range(6, 8)]
    mask = np.full((rows, keys), -np.inf, np.float32)
    for r, cols in enumerate(visible):
        mask[r, list(cols)] = 0
    hidden_rows = [{j for j in inf_keys if j not in visible[r]} for r in range(rows)]
    assert len({frozenset(h) for h in hidden_rows}) >= 2
    q0 = np.zeros((1, 1, rows, d), np.float32)
    k0 = rng.standard_normal((1, 1, keys, d)).astype(np.float32)
    v0 = dyadic(rng, (1, 1, keys, width), 4)
    for j in inf_keys:
        v0[..., j, :] = np.inf
    m = dev(mask, "float32")
    q1, k1, v1 = (tc.tensor(a, device="cuda", requires_grad=True) for a in (q0, k0, v0))
    out1 = F.scaled_dot_product_attention(q1, k1, v1, attn_mask=m)
    out1.sum().backward()
    q2, k2, v2 = (tc.tensor(a, device="cuda", requires_grad=True) for a in (q0, k0, v0))
    scores = tc.matmul(q2, k2, alpha=1.0 / np.sqrt(d), trans_b=True) + m
    weights = F._guarded_softmax(scores, lambda s: s.softmax(-1))
    out2 = composed_rows(weights, v2, hidden_rows)
    out2.sum().backward()
    assert np.array_equal(bits(out1), bits(out2))
    grads_equal([("query (weights' gradient)", q1.grad, q2.grad), ("value", v1.grad, v2.grad)])


@pytest.mark.parametrize("end", ["smallest", "largest"])
def test_gf4_cpp_causal_pv_first_bounds(end):
    rng = np.random.default_rng(SEED + 23)
    S, L, D = 64, 4, 64
    lq = S if end == "smallest" else L
    first = S - lq
    q = rng.standard_normal((1, 1, L, D)).astype(np.float32)
    k = rng.standard_normal((1, 1, S, D)).astype(np.float32)
    v = rng.standard_normal((1, 1, S, D)).astype(np.float32)
    inf_key = first + 2
    bad = v.copy()
    bad[..., inf_key, :] = np.inf
    run = lambda vv: tc.apa_gemm_selective_attention(dev(q, "bfloat16"), dev(k, "bfloat16"), dev(vv, "bfloat16"),
                                                    D ** -0.5, 1.0, True, Lq=lq, row0=0).numpy()
    out, ref, fin = run(bad), run(zeroed(v, [inf_key])), run(v)
    informative(ref)
    save(f"gf4_cpp_{end}_finite", tc.tensor(fin, device="cuda"))
    want = [first + r + 1 > inf_key for r in range(L)]
    assert nonfinite_rows(out) == want, (end, first, nonfinite_rows(out), want)
    for r in range(L):
        if not want[r]:
            assert np.array_equal(bits(out)[..., r, :], bits(ref)[..., r, :]), (end, r)


def test_gg4_rg2_masked_pv_weights_grad():
    rng = np.random.default_rng(SEED + 29)
    keys, rows, width, inf_keys = 8, 4, 4, [2, 6]
    visible = [range(0, 4), range(3, 5), range(4, 8), range(6, 8)]
    mask = np.full((rows, keys), -np.inf, np.float32)
    for r, cols in enumerate(visible):
        mask[r, list(cols)] = 0
    hidden_rows = [{j for j in inf_keys if j not in visible[r]} for r in range(rows)]
    assert len({frozenset(h) for h in hidden_rows}) >= 2
    w0 = (rng.integers(1, 8, (1, 1, rows, keys)) / 8).astype(np.float32)
    v0 = dyadic(rng, (1, 1, keys, width), 4)
    for j in inf_keys:
        v0[..., j, :] = np.inf
    m = dev(mask, "float32")
    w1 = tc.tensor(w0, device="cuda", requires_grad=True)
    v1 = tc.tensor(v0, device="cuda", requires_grad=True)
    out1 = F._masked_pv(w1, v1, m, False, rows)
    out1.sum().backward()
    w2 = tc.tensor(w0, device="cuda", requires_grad=True)
    v2 = tc.tensor(v0, device="cuda", requires_grad=True)
    out2 = composed_rows(w2, v2, hidden_rows)
    out2.sum().backward()
    assert np.array_equal(bits(out1), bits(out2))
    grads_equal([("weights", w1.grad, w2.grad), ("value", v1.grad, v2.grad)])


# ENG8A-F3 GK3 (R-K1). Prior art: PyTorch's nan_to_num derivative, grad * isfinite(self) (derivatives.yaml).
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_gk3_nan_to_num_grad(dtype):
    rng = np.random.default_rng(SEED + 31)
    x0 = dyadic(rng, (4, 6), 4)
    special = {(0, 1): np.nan, (1, 4): np.inf, (2, 2): -np.inf, (3, 0): np.nan, (3, 5): np.inf, (0, 3): -np.inf}
    for ij, s in special.items():
        x0[ij] = s
    up = (rng.integers(1, 16, (4, 6)) / 8).astype(np.float32) * np.where(rng.integers(0, 2, (4, 6)) == 1, 1, -1)
    up[1, 4] = np.inf
    nonfinite = ~np.isfinite(x0)
    x = tc.tensor(x0, device="cuda", dtype=dtype, requires_grad=True)
    y = x.nan_to_num(1.5, 2.0, -3.0)
    (y * dev(up, dtype)).sum().backward()
    want_y = np.where(np.isnan(x0), 1.5, np.where(np.isposinf(x0), 2.0, np.where(np.isneginf(x0), -3.0, x0)))
    save(f"gk3_nan_to_num_fwd_{dtype}", y)
    assert np.array_equal(bits(y), bits(want_y.astype(np.float32))), dtype
    g = x.grad
    assert g is not None
    got = g.numpy()
    assert got.dtype == x.numpy().dtype and got.shape == x0.shape, (got.dtype, got.shape)
    save(f"gk3_nan_to_num_grad_{dtype}", g)
    informative(up[~nonfinite])
    assert np.array_equal(bits(got)[~nonfinite], bits(up)[~nonfinite]), dtype
    assert np.all(bits(got)[nonfinite] == 0), (dtype, got[nonfinite])


# ENG8A-F4 GL3 (R-L1). Prior art: PyTorch's nan_to_num derivative, grad * isfinite(self) (derivatives.yaml).
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("write", ["to_inf", "to_finite"])
def test_gl3_nan_to_num_grad_after_inplace_write(write, dtype):
    rng = np.random.default_rng(SEED + 37)
    x0 = np.array([2.0, np.inf, np.nan, -0.75, -np.inf, 1.25, 0.5, np.nan], np.float32)
    up = (np.array([0.25, 0.5, -0.75, 1.5, 1.25, -0.5, 0.875, 2.0]) * rng.choice([1, -1], 8)).astype(np.float32)
    finite = np.isfinite(x0)
    x = tc.tensor(x0, device="cuda", dtype=dtype, requires_grad=True)
    y = x.nan_to_num()
    alias = x.detach()
    alias.fill_(np.inf if write == "to_inf" else 3.0)
    written = x.numpy()
    assert np.all(written == (np.inf if write == "to_inf" else 3.0)), written
    (y * dev(up, dtype)).sum().backward()
    g = x.grad
    assert g is not None
    got = g.numpy()
    assert got.shape == x0.shape, got.shape
    save(f"gl3_inplace_{write}_{dtype}_grad", g)
    informative(up[finite])
    assert np.array_equal(bits(got)[finite], bits(up)[finite]), (write, dtype, got)
    assert np.all(bits(got)[~finite] == 0), (write, dtype, got)


@pytest.mark.parametrize("case", ["rank9_one", "rank9", "rank10"])
def test_gl3_nan_to_num_grad_high_rank(case):
    if case == "rank9_one":
        x0 = np.full([1] * 9, 2.0, np.float32)
        x = tc.tensor(x0, device="cuda", requires_grad=True)
        y = x.nan_to_num()
        y.backward()
        assert list(x.grad.shape) == [1] * 9
        assert np.array_equal(bits(x.grad), bits(np.ones([1] * 9, np.float32)))
        return
    rng = np.random.default_rng(SEED + 41)
    shape = [2] + [1] * (7 if case == "rank9" else 8) + [3]
    x0 = dyadic(rng, shape, 4)
    flat = x0.reshape(-1)
    flat[1], flat[4] = np.nan, np.inf
    up = dyadic(rng, shape, 8)
    up.reshape(-1)[[0, 2, 3, 5]] = [0.25, -0.5, 0.75, 1.125]
    finite = np.isfinite(x0)
    x = tc.tensor(x0, device="cuda", requires_grad=True)
    y = x.nan_to_num(1.5, 2.0, -3.0)
    (y.reshape([up.size]) * dev(up.reshape(-1), "float32")).sum().backward()
    want_y = np.where(np.isnan(x0), 1.5, np.where(np.isposinf(x0), 2.0, x0)).astype(np.float32)
    assert np.array_equal(bits(y), bits(want_y)), case
    got = x.grad.numpy()
    assert list(got.shape) == shape, got.shape
    save(f"gl3_rank_{case}_grad", x.grad)
    informative(up[finite])
    assert np.array_equal(bits(got)[finite], bits(up)[finite]), (case, got)
    assert np.all(bits(got)[~finite] == 0), (case, got)
