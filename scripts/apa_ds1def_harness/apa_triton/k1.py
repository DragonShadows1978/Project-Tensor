"""Tiled APA-SP prefill with an optional diagnostic selection mask.

Prior art: FlashAttention (Dao et al., 2022) and FlashAttention-2 (Dao,
2023) supply query/key tiling and tile-wise online normalization; Milakov &
Gimelshein (2018) supply online softmax. BLASST (Yuan et al., 2025,
arXiv:2512.12087) is prior art for running-max selection. Parallel prefix
scan is from Hillis & Steele (1986) and Blelloch (1990); Triton and its
associative scan are from Tillet, Kung & Cox (2019). This implementation's
contribution is combining these components for APA-SP's inclusive, scaled
bulk-score predicate with a carry between key tiles. Literature metadata is
unverified here; lead to check: "BLASST running max arXiv 2512.12087",
"FlashAttention 2 split Q", "Triton associative_scan", "online softmax 2018".
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _max_combine(a, b):
    # Hillis & Steele (1986), Blelloch (1990): associative max scan.
    return tl.maximum(a, b)


@triton.jit
def _k1(Q, K, KQ, V, SINK, O, MASK,
        H: tl.constexpr, KVH: tl.constexpr, L: tl.constexpr, S: tl.constexpr,
        D: tl.constexpr, SCALE: tl.constexpr, DELTA: tl.constexpr,
        CAUSAL: tl.constexpr, HAS_SINK: tl.constexpr, DIAG: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr,
        MUTANT: tl.constexpr):
    # FA2 (Dao, 2023): one CTA per query tile, ascending key tiles and one
    # normalizer update per tile. tl.dot uses tensor cores for all three GEMMs.
    qt = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)
    g = h // (H // KVH)
    row = qt * BM + tl.arange(0, BM)
    col = tl.arange(0, BN)
    d = tl.arange(0, D)
    q = tl.load(Q + ((b * H + h) * L + row[:, None]) * D + d[None, :],
                row[:, None] < L, 0)
    acc = tl.full((BM, D), 0, tl.float32)
    normalizer = tl.full((BM,), 0, tl.float32)
    m = tl.full((BM,), float('-inf'), tl.float32)
    carry = tl.full((BM,), float('-inf'), tl.float32)
    # FA2 causal tile skip (Dao, 2023); the extra final query rows are masked.
    for tile in range(tl.cdiv(S, BN)):
      if not CAUSAL or tile * BN <= S - L + (qt + 1) * BM - 1:
        key = tile * BN + col
        visible = (row[:, None] < L) & (key[None, :] < S)
        if CAUSAL:
            if MUTANT == 5:
                visible = visible & (key[None, :] < S - L + row[:, None])
            else:
                visible = visible & (key[None, :] <= S - L + row[:, None])
        kq = tl.load(KQ + ((b * KVH + g) * S + key[:, None]) * D + d[None, :],
                     key[:, None] < S, 0)
        k = tl.load(K + ((b * KVH + g) * S + key[:, None]) * D + d[None, :],
                    key[:, None] < S, 0)
        v = tl.load(V + ((b * KVH + g) * S + key[:, None]) * D + d[None, :],
                    key[:, None] < S, 0)
        bulk = tl.dot(q, tl.trans(kq)).to(tl.float32) * SCALE
        exact = tl.dot(q, tl.trans(k)).to(tl.float32) * SCALE
        scan_input = tl.where(visible, bulk, float('-inf'))
        # BLASST (Yuan et al., 2025): running-max selection; Hillis & Steele
        # (1986), Blelloch (1990), and Triton associative scan: inclusive
        # prefix in each key tile, with a per-row carry from preceding tiles.
        prefix = tl.associative_scan(scan_input, 1, _max_combine)
        if MUTANT == 1:
            shifted = tl.gather(prefix, tl.maximum(col[None, :] - 1, 0).broadcast_to((BM, BN)), 1)
            # Exclusive prefix must retain the preceding tile's carry.
            # For nonnegative delta it is algebraically equivalent to the
            # inclusive comparator; this registered mutant tests equivalence.
            prefix = tl.where(col[None, :] == 0, carry[:, None], tl.maximum(shifted, carry[:, None]))
        elif MUTANT != 3:
            prefix = tl.maximum(prefix, carry[:, None])
        if MUTANT == 4:
            threshold = prefix + DELTA
        else:
            threshold = prefix - DELTA
        if MUTANT == 2:
            refine = visible & (bulk > threshold)
        else:
            refine = visible & (bulk >= threshold)
        carry = tl.maximum(carry, tl.max(scan_input, 1))
        if DIAG:
            tl.store(MASK + ((b * H + h) * L + row[:, None]) * S + key[None, :],
                     refine.to(tl.uint8), (row[:, None] < L) & (key[None, :] < S))
        score = tl.where(visible, tl.where(refine, exact, bulk), float('-inf'))
        # Milakov & Gimelshein (2018) online softmax, blocked as in FA2;
        # selection above occurs before any log-base conversion.
        tile_m = tl.max(score, 1)
        next_m = tl.maximum(m, tile_m)
        alpha = tl.exp(m - next_m)
        p = tl.exp(score - next_m[:, None])
        p = tl.where(visible, p, 0.)
        normalizer = normalizer * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        # FA2 tensor-core PV: probability rounding to input dtype is deliberate
        # and is measured against the fp64 reference in G3.
        acc += tl.dot(p.to(q.dtype), v)
        m = next_m
    if HAS_SINK and MUTANT != 6:
        sink = tl.load(SINK + h).to(tl.float32)
        next_m = tl.maximum(m, sink)
        alpha = tl.exp(m - next_m)
        normalizer = normalizer * alpha + tl.exp(sink - next_m)
        acc *= alpha[:, None]
    out = acc / normalizer[:, None]
    tl.store(O + ((b * H + h) * L + row[:, None]) * D + d[None, :],
             out, row[:, None] < L)


def k1_attention(q, k, kq, v, delta, *, causal=False, sinks=None,
                 diagnostics=False, block_m=64, block_n=32, num_warps=4,
                 num_stages=2, mutant=0):
    """Return output, or (output, uint8 mask) when diagnostics is enabled."""
    if q.ndim != 4 or k.ndim != 4 or kq.ndim != 4 or v.ndim != 4:
        raise ValueError("q/k/kq/v must be rank four")
    b, h, length, dim = q.shape
    if dim not in (64, 128) or k.shape != kq.shape or v.shape != k.shape:
        raise ValueError("requires D=VD in {64,128} and matching KV shapes")
    kvh, sequence = k.shape[1:3]
    if k.shape[0] != b or h % kvh or (causal and sequence < length):
        raise ValueError("invalid batch/GQA/bottom-right causal shape")
    if q.dtype not in (torch.bfloat16, torch.float16) or any(x.dtype != q.dtype for x in (k, kq, v)):
        raise TypeError("q/k/kq/v require one bf16 or fp16 dtype")
    if not all(x.device == q.device for x in (k, kq, v)) or not q.is_cuda:
        raise ValueError("contiguous CUDA inputs required")
    if not all(x.is_contiguous() for x in (q, k, kq, v)):
        raise ValueError("contiguous CUDA inputs required")
    if sinks is not None and (sinks.shape != (h,) or sinks.dtype != q.dtype or sinks.device != q.device):
        raise ValueError("sinks must be [H] with matching dtype/device")
    if not math.isfinite(delta) or delta < 0:
        raise ValueError("delta must be finite nonnegative")
    if block_m not in (16, 32, 64, 128) or block_n not in (16, 32, 64, 128):
        raise ValueError("unsupported tile")
    if mutant not in range(7):
        raise ValueError("unknown registered mutant")
    output = torch.empty_like(q)
    mask = torch.zeros((b, h, length, sequence), device=q.device, dtype=torch.uint8) if diagnostics else None
    _k1[(triton.cdiv(length, block_m), h, b)](
        q, k, kq, v, sinks if sinks is not None else q, output,
        mask if mask is not None else output, h, kvh, length, sequence, dim,
        1 / math.sqrt(dim), float(delta), causal, sinks is not None,
        diagnostics, block_m, block_n, mutant, num_warps=num_warps,
        num_stages=num_stages)
    return (output, mask) if diagnostics else output
