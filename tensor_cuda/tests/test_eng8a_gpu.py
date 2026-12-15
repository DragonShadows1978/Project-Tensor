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
