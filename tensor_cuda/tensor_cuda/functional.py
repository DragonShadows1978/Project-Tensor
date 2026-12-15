"""Functional ops composed from the C++ engine (attention, etc.).

Most heavy compute (matmul, softmax) runs in C++ kernels; this module is the
thin orchestration layer. HY3D-sized unmasked non-causal inference can opt into
the native streaming SDPA primitive when it is safe to do so.
"""

from __future__ import annotations

import math
import operator
import os

import numpy as np

import tensor_cuda as tc

_causal_cache = {}


def _check_causal_lengths(L, S):
    """APA-MF2.1 item 1 (review F3): bottom-right causal needs S >= L.

    Query row i of L sees keys j <= S-L+i; with S < L rows 0..L-S-1 see no key, so
    their softmax has no finite entry (NaN under the -inf mask). Rejected up front,
    before any matmul, like the engine's CUDA kernels (kernels.cu causal_softmax:
    "S < L (queries outnumber keys)"). Prior art: FlashAttention-2 v2.1 (Dao 2023)
    defines the same bottom-right alignment (it returns zeros for such rows instead).
    """
    if S < L:
        raise ValueError(
            f"causal attention requires S >= L (bottom-right causal: query row i sees keys "
            f"j <= S-L+i); got L={L} queries, S={S} keys, so rows 0..{L - S - 1} would see no key")


def _causal_mask(L, S, device, dtype):
    _check_causal_lengths(L, S)
    # ENG2-A1 (REV1 E2R-F05): refuse a non-string or unsupported dtype with F1's TypeError before the cache lookup
    # and before any tensor is built (it used to fall back silently to a float32 mask). The str check comes first
    # (tc._np_dtype), then the name must be one of the engine's six; a supported name keeps today's mask: float16 /
    # bfloat16 get the cast below, every other supported name the float32 bias. Callers pass Tensor.dtype, always
    # supported. Prior art: as F1 (__init__.py _np_dtype); no other prior art known to me for this guard.
    if tc._np_dtype(dtype, name=True) not in tc._DEVICE_CAST_DTYPE:
        tc._np_dtype(dtype)
    key = (L, S, device, dtype)
    m = _causal_cache.get(key)
    if m is None:
        # cap the cache: chunked long prefill creates one (L, S) entry
        # per chunk x context-length pair — at 24K context that is
        # ~500MB of cached masks that empty_cache() cannot reach
        if len(_causal_cache) >= 16:
            _causal_cache.clear()
        # bf16 has no numpy dtype — build fp32 then cast on device.
        # APA-MF2: masked entries are -inf (was -1e4, chosen to stay finite in
        # fp16/bf16). A finite bias lets a large enough score win: masked score s
        # leaks once s - 1e4 approaches the visible max (review N1: K7 = 80008 e0
        # gave row 0 = 0.2797, not 0). -inf is exact zero weight for every finite
        # score in every dtype; the engine softmaxes (ops.cpp softmax via reduce_max,
        # kernels.cu causal_softmax; both start their max at -inf since APA-MF2.1 --
        # were -3.4e38 / -3e38, review F1) give exp(-inf) = 0 for ANY finite visible max
        # and no NaN as long as the row has one visible key, i.e. for every S >= L
        # row. APA-MF2.1: S < L (rows with no visible key) is rejected with a
        # ValueError before any compute (_check_causal_lengths; was NaN under MF2,
        # a uniform average of masked keys before). Consumers that ADD this bias keep
        # working; SDPA and apa_quant_attention apply it as a predicate
        # (masked_fill), so masked positions are -inf even if their score is not
        # finite. Prior art: FlashAttention-2 (Dao 2023) -inf predicate masking;
        # PyTorch SDPA boolean attn_mask semantics (masked -> -inf).
        # BOTTOM-RIGHT aligned (k = 1 + S - L): when S > L the L queries are the
        # LAST L positions of S keys (KV-cache decode, grafted/injected prefix),
        # so row i attends cols 0..(S-L)+i — prefix fully visible, causal among
        # the queries. Square (S == L) reduces to the standard k=1 mask. A plain
        # triu(k=1) on a rectangle is TOP-LEFT aligned and silently blinds the
        # queries to most of the prefix AND to each other (measured: predicted
        # ' briefing' from the first visible graft tokens instead of recall).
        bias = np.triu(np.full((L, S), -np.inf, dtype=np.float32), k=1 + (S - L))
        m = tc.tensor(bias, device=device)
        if dtype in ("float16", "bfloat16"):
            m = m.astype(dtype)
        _causal_cache[key] = m
    return m


_NEG_FLT_MAX = -3.4028234663852886e38    # -FLT_MAX: only -inf compares below it (NaN never does)
_GUARD_CONST = {}


def _guard_const(value, like):
    """Cached broadcastable (1,..,1) constant in `like`'s dtype/device (APA-MF2.2 Amendment 2)."""
    key = (value, like.dtype, like.device, len(like.shape))
    c = _GUARD_CONST.get(key)
    if c is None:
        c = tc.tensor(np.full((1,) * len(like.shape), value, np.float32),
                      device=like.device.split(":")[0], dtype=like.dtype)
        _GUARD_CONST[key] = c
    return c


def _blocked_rows(scores, invisible=None):
    """APA-MF2.2 Amendment 2: (..., L, 1) 0/1 in scores' dtype, 1 iff EVERY entry of the row is -inf.

    `invisible` (a nonzero == masked (L, S) mask) marks entries the softmax never reads (the
    causal_softmax kernel path); they count as blocked. NaN entries compare false, so a row with
    a NaN score is never 'blocked' and keeps its NaN (the order: rows containing NaN may stay NaN).
    """
    ind = scores.__lt__(_NEG_FLT_MAX)
    if invisible is not None:
        ind = tc._C.where(invisible, _guard_const(1.0, ind), ind)
    return ind.min([-1], True)


def _guarded_softmax(scores, softmax, invisible=None):
    """APA-MF2.2 Amendment 2 (lead decision, option b): a row whose every score is -inf (every
    visible key blocked, or every key masked) gets weight 0 -- output 0 -- instead of
    softmax(all -inf) = 0/0 = NaN, which in a left-padded batch reaches the next layer's K/V and
    poisons the other rows' PV (0 x NaN). The blocked row's scores are first replaced by 0, so the
    softmax and its backward stay finite, then its weights are multiplied by 0 (dq = 0 there).
    Every other row sees a no-op select and x * 1: bytes and gradients unchanged. The -inf
    predicate mask stays (a finite additive mask would re-open F4).
    The selects use the engine primitive tc._C.where, not Tensor.masked_fill / tc.where: the MF1
    and MF2.1 tests observe apa_quant_attention's selection as the LAST masked_fill (stats mask)
    and the LAST tc.where (refine) of the call, and this guard runs after both.
    Prior art: FlashAttention-2 (Dao 2023) returns 0 for fully masked rows (its Check_inf / lse
    guards); so does PyTorch 2.11's scaled_dot_product_attention (measured on CPU, additive and
    boolean masks: logs/apa_mf2_2c_v3_torch_check.log), while the softmax primitive returns NaN --
    the same split as here (APA-MF2.2 Amendment 3, review V3: this line used to say PyTorch SDPA
    returns NaN). Unverified beyond that measurement -- lead to check. Mine: the composed-op form
    (select-then-zero, so the backward never sees NaN).
    """
    blocked = _blocked_rows(scores, invisible)
    weights = softmax(tc._C.where(blocked, _guard_const(0.0, scores), scores))
    return weights * (blocked * -1.0 + 1.0)


# Flag for the fused causal-softmax path in scaled_dot_product_attention
# (default off until ppl-gated; flip per-run or at merge).
USE_FUSED_SOFTMAX = False


def _fused_noncausal_sdpa_enabled():
    """Runtime opt-in for the inference-only streaming SDPA path.

    The environment is intentionally read for every call so a test or an
    operator can compare fused and composed paths in one process. Only the
    literal ``1`` enables it; absent or ``0`` retains the composed path.
    """
    # K4 receipt: composed is default (14.0 ms vs fused 77.4 ms at DiT); fused remains the 12 MiB vs 1236 MiB memory-lean opt-in.
    return os.environ.get("TC_FUSED_SDPA_NONCAUSAL", "0") == "1"


# Dao (2023), bottom-right visibility. ENG7 SB2 (2026) groups full-shape GEMMs by exceptional key.
def _causal_pv(weights, value):
    boundaries = tc._C._masked_nonfinite_keys(weights, value)
    if not boundaries:
        return tc.matmul(weights, value)
    rows, keys = weights.shape[-2:]
    if value.ndim != weights.ndim:
        value = value.reshape(value.shape[-2:])
    clean = value.nan_to_num(0., 0., 0.)
    outputs = []
    start = 0
    for cutoff in [*boundaries, keys]:
        end = cutoff - (keys - rows)
        operand = value if cutoff == keys else tc.cat([
            value.slice(-2, 0, cutoff), clean.slice(-2, cutoff, keys - cutoff)], dim=-2)
        group_weights = weights
        if tc.is_grad_enabled() and weights.requires_grad:
            parts = [weights.slice(-2, start, end - start)]
            if start:
                parts.insert(0, weights.detach().slice(-2, 0, start))
            if end < rows:
                parts.append(weights.detach().slice(-2, end, rows - end))
            group_weights = tc.cat(parts, dim=-2)
        product = tc.matmul(group_weights, operand)
        outputs.append(product.slice(-2, start, end - start))
        start = end
    return tc.cat(outputs, dim=-2)


# ENG8-A R-A4/R-A5. Prior art: FlashAttention-2 predicate masking (Dao, 2023); PyTorch SDPA float-mask semantics (an
# -inf entry is excluded, a finite one is visible); ENG7 SB2/A2 grouping (this repo). Grouping rows by their visible
# set of non-finite keys under a general mask: no prior art known to me.
def _pv_hiding(weights, value, keys, hidden):
    """weights @ value, each row's hidden non-finite keys of value zeroed."""
    lead = tuple(weights.shape[:-2])
    rows = weights.shape[-2]
    flat = np.broadcast_to(hidden, lead + (rows, len(keys))).reshape(-1, len(keys))
    patterns, inverse = np.unique(flat, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    if value.ndim != weights.ndim:
        value = value.reshape(value.shape[-2:])
    clean = value.nan_to_num(0., 0., 0.)
    total = value.shape[-2]
    grad = tc.is_grad_enabled() and weights.requires_grad
    device = weights.device.split(":")[0]
    out = None
    for idx, pattern in enumerate(patterns):
        operand, start = [], 0
        for key in (k for k, h in zip(keys, pattern) if h):
            if key > start:
                operand.append(value.slice(-2, start, key - start))
            operand.append(clean.slice(-2, key, 1))
            start = key + 1
        if start < total and operand:
            operand.append(value.slice(-2, start, total - start))
        operand = tc.cat(operand, dim=-2) if operand else value
        if len(patterns) == 1:
            return tc.matmul(weights, operand)
        select = tc.tensor((inverse == idx).astype(np.float32).reshape(lead + (rows, 1)), device=device)
        group_weights = tc.where(select, weights, weights.detach()) if grad else weights
        product = tc.matmul(group_weights, operand)
        out = product if out is None else tc.where(select, product, out)
    return out


def _masked_pv(weights, value, attn_mask, is_causal, query_rows):
    """R-A4: exclude a non-finite V[j] from row i where attn_mask is -inf at (i, j) or j is causally masked."""
    keys = tc._C._nonfinite_value_keys(weights, value)
    if not keys:
        return tc.matmul(weights, value)
    L, S = query_rows, weights.shape[-1]
    if not isinstance(attn_mask, tc.Tensor) or attn_mask.ndim == 0:
        host = attn_mask.numpy() if isinstance(attn_mask, tc.Tensor) else attn_mask
        hidden = np.full((1, len(keys)), bool(np.asarray(host, np.float64) == -np.inf))
    else:
        width = attn_mask.shape[-1]
        hidden = np.concatenate([np.asarray(attn_mask.slice(-1, k if width != 1 else 0, 1).numpy())
                                 for k in keys], axis=-1) == -np.inf
    if is_causal:
        hidden = hidden | (np.asarray(keys)[None, :] > (S - L) + np.arange(L)[:, None])
    return _pv_hiding(weights, value, keys, hidden)


# ENG8A-F1 R-F1. Prior art: saturating arithmetic before a clamp (CERT INT32-C).
def _causal_hi(first_query, rows, chunk_rows, keys):
    """Per-row exclusive key bound clamp(first_query + row % chunk_rows + 1, 0, keys)."""
    first = min(max(int(first_query), -chunk_rows - 1), keys)
    return np.clip(first + np.arange(rows) % chunk_rows + 1, 0, keys)


_TC_MAX_DIMS = 8  # include/tc/core.h TC_MAX_DIMS


# ENG8A-F2 R-G1. Prior art: CPython's integer string conversion limit (CVE-2020-10735, sys.set_int_max_str_digits).
def _int_text(value):
    """Decimal text of an int of at most 40 digits, else its sign and bit length."""
    if -10 ** 40 < value < 10 ** 40:
        return str(value)
    return f"a {'negative' if value < 0 else 'positive'} integer of {value.bit_length()} bits"


# ENG8A-F4 R-L2. Prior art: CPython's type.__name__ getset descriptor (Objects/typeobject.c); no other prior art
# known to me.
def _type_name(arg):
    """The name stored in type(arg)'s own __name__ slot, as an exact str."""
    return str.__str__(type.__dict__["__name__"].__get__(type(arg)))


# ENG8A-F2 R-G1, ENG8A-F3 R-K2. Prior art: Python's operator.index protocol (PEP 357).
def causal_pv(weights, value, *, chunk_rows, first_query, window=0):
    """weights @ value with each row's non-finite value keys outside its causal window [lo, hi) zeroed."""
    named = (("chunk_rows", chunk_rows), ("first_query", first_query), ("window", window))
    for name, arg in named:
        if isinstance(arg, (bool, np.timedelta64)) or not isinstance(arg, (int, np.integer)):
            raise TypeError(f"causal_pv: {name} must be an int (got {_type_name(arg)})")
    converted = []
    for name, arg in named:
        try:
            converted.append(operator.index(arg))
        except Exception as exc:
            raise TypeError(f"causal_pv: {name} must be an int (got {_type_name(arg)})") from exc
    chunk_rows, first_query, window = converted
    if not isinstance(weights, tc.Tensor) or not isinstance(value, tc.Tensor):
        raise TypeError("causal_pv: weights and value must be tensor_cuda Tensors")
    for name, arg in (("first_query", first_query), ("window", window)):
        if not -2 ** 63 <= arg < 2 ** 63:
            raise OverflowError(f"causal_pv: {name} must fit a signed 64-bit integer (got {_int_text(arg)})")
    for name, arg in (("weights", weights), ("value", value)):
        if arg.ndim > _TC_MAX_DIMS:
            raise ValueError(f"causal_pv: {name} rank {_int_text(arg.ndim)} exceeds the engine's "
                             f"TC_MAX_DIMS={_TC_MAX_DIMS}")
    if weights.ndim < 2:
        raise ValueError(f"causal_pv: weights must have rank >= 2 (got rank {_int_text(weights.ndim)})")
    if window < 0:
        raise ValueError(f"causal_pv: window must be >= 0 (got {_int_text(window)})")
    rows = weights.shape[-2]
    if chunk_rows <= 0 or rows % chunk_rows != 0:
        raise ValueError(f"causal_pv: causal PV row geometry: chunk_rows must be a positive divisor of weights' row "
                         f"count {_int_text(rows)} (got {_int_text(chunk_rows)})")
    keys = tc._C._nonfinite_value_keys(weights, value)
    if not keys:
        return tc.matmul(weights, value)
    S = weights.shape[-1]
    hi = _causal_hi(first_query, rows, chunk_rows, S)
    lo = np.maximum(0, hi - window) if window > 0 else np.zeros_like(hi)
    k = np.asarray(keys)[None, :]
    hidden = (k < lo[:, None]) | (k >= hi[:, None])
    return _pv_hiding(weights, value, keys, hidden)


def scaled_dot_product_attention(query, key, value, attn_mask=None,
                                 is_causal=False, scale=None):
    """query/key/value: (B, H, L, D). Returns (B, H, L, D)."""
    D = query.shape[-1]
    L, S = query.shape[-2], key.shape[-2]
    if is_causal:
        _check_causal_lengths(L, S)      # APA-MF2.1: S < L raises before any matmul
    scale = scale if scale is not None else 1.0 / math.sqrt(D)
    # HY3D DiT / VAE attention is non-causal, mask-free inference with D=64
    # or 128. Route it before the composed GEMM path so a [B,H,Lq,Lk] score
    # tensor is never allocated. Leave every training, masked, causal, bf16,
    # and larger-head case on the established composition for compatibility.
    if (not is_causal and attn_mask is None and not tc.is_grad_enabled()
            and _fused_noncausal_sdpa_enabled()
            and hasattr(tc, "fused_sdpa_noncausal")
            and query.dtype in ("float16", "float32")
            and key.dtype == query.dtype and value.dtype == query.dtype
            and 0 < D <= 128 and L >= 0 and S > 0):
        return tc.fused_sdpa_noncausal(query, key, value, scale)
    # OP_T GEMM: no materialized K^T copy; scale folded into the fp32
    # accumulator (one fewer 16-bit rounding + one fewer full pass over scores).
    scores = tc.matmul(query, key, alpha=scale, trans_b=True)
    if (USE_FUSED_SOFTMAX and is_causal and attn_mask is None and S >= L
            and not tc.is_grad_enabled()):
        # single-kernel bottom-right causal softmax: no mask tensor, masked
        # columns never read (inference-only; backward raises). APA-MF2.2 Amendment 2:
        # rows whose visible scores are all -inf -> weight 0 (invisible counts as blocked).
        weights = _guarded_softmax(scores, tc.causal_softmax,
                                   _causal_mask(L, S, query.device.split(":")[0], query.dtype))
        return _causal_pv(weights, value)
    if is_causal:
        # APA-MF2: predicate mask (nonzero bias == masked) -> -inf, never an add
        scores = scores.masked_fill(
            _causal_mask(L, S, query.device.split(":")[0], query.dtype), float("-inf"))
    if attn_mask is not None:
        scores = scores + attn_mask
    # fused row softmax at inference: masks are already FOLDED INTO the
    # scores above (-inf entries exp to exactly 0 as in the composed
    # path), so causal_softmax with L=1 rows == plain softmax(-1) in
    # one kernel. Measured 8x at sliding-window prefill shapes
    # (16,512,1535); the composed chain also paid the old pathological
    # trailing-axis reduce.
    # APA-MF2.2 Amendment 2: a row whose every score is -inf (all visible keys blocked or
    # masked) returns weight 0, not NaN (_guarded_softmax); other rows are unchanged.
    if hasattr(tc, "causal_softmax") and not tc.is_grad_enabled():
        B_, H_ = scores.shape[0], scores.shape[1]
        weights = _guarded_softmax(scores, lambda s: tc.causal_softmax(
            s.reshape([B_, H_ * L, 1, S])).reshape([B_, H_, L, S]))
    else:
        weights = _guarded_softmax(scores, lambda s: s.softmax(-1))
    if attn_mask is not None:
        return _masked_pv(weights, value, attn_mask, is_causal, L)
    return _causal_pv(weights, value) if is_causal and L > 1 else tc.matmul(weights, value)


def einsum(equation, *operands):
    """General einsum over engine ops (broadcast-multiply-sum).

    Supports single- and multi-operand contractions without repeated indices
    within a single term (no diagonals). Covers all standard attention/linear
    patterns. Differentiable end to end.
    """
    eq = equation.replace(" ", "")
    if "->" in eq:
        ins, out = eq.split("->")
    else:
        ins = eq
        from collections import Counter
        c = Counter(ins.replace(",", ""))
        out = "".join(sorted(k for k in c if c[k] == 1))
    terms = ins.split(",")
    assert len(terms) == len(operands), "einsum: term/operand count mismatch"

    all_idx = []
    for s in terms + [out]:
        for ch in s:
            if ch not in all_idx:
                all_idx.append(ch)

    # BWD-F1 Z2: einsum multiplies the aligned operands with `*`, whose broadcast follows NumPy's rule (kernels.cu
    # broadcast_shape). Check that rule per index first, so a refusal (an index with extents 0 and 3, or 2 and 3) comes
    # before the permutes below launch anything, naming both operands' shapes. Only well-formed terms are checked
    # (one extent per letter, as the code below reads them); the message keeps the multiply's prefix. Results are
    # unchanged. Prior art: NumPy's broadcasting rule and numpy.einsum's per-label extent check; ours: the placement.
    # BWD-F2 R10 (review BWDF1R1-F13): check the extents the factor construction below actually reads. It reads
    # t.shape[s.index(ch)] for each letter, which exists whenever the term has no more letters than the operand has
    # axes; a shorter term is a legacy reshapeable case the API keeps accepting (a [2, 0, 1] operand for 'ij' factors
    # to [2, 0, 1]). BWD-F1 skipped every term whose length differed from the rank, so 'ij,kj->ik' with a [2, 0, 1]
    # and b [4, 3] permuted b (a launch) before the multiply refused j (0 against 3). A term longer than the rank is
    # left to the construction's own failure, as before. Prior art: numpy.einsum's per-label extent check; ours: the
    # placement against the construction's reads.
    seen = {}
    for pos, (t, s) in enumerate(zip(operands, terms)):
        if len(s) > len(t.shape):
            continue
        for ch in s:
            e = int(t.shape[s.index(ch)])
            if ch not in seen or seen[ch][0] == 1:
                seen[ch] = (e, pos, list(t.shape))
            elif e != 1 and e != seen[ch][0]:
                e0, p0, s0 = seen[ch]
                raise RuntimeError(f"shapes not broadcastable: einsum index '{ch}' has extent {e0} in operand {p0} "
                                   f"(shape {s0}) and {e} in operand {pos} (shape {list(t.shape)})")

    factors = []
    for t, s in zip(operands, terms):
        order = [ch for ch in all_idx if ch in s]
        perm = [s.index(ch) for ch in order]
        tt = t.permute(perm) if perm != list(range(len(perm))) else t
        shape = [(t.shape[s.index(ch)] if ch in s else 1) for ch in all_idx]
        factors.append(tt.reshape(shape))

    prod = factors[0]
    for f in factors[1:]:
        prod = prod * f

    sum_axes = [i for i, ch in enumerate(all_idx) if ch not in out]
    if sum_axes:
        prod = prod.sum(sum_axes, False)
    remaining = [ch for ch in all_idx if ch in out]
    perm = [remaining.index(ch) for ch in out]
    if perm != list(range(len(perm))):
        prod = prod.permute(perm)
    return prod


_rope_cache = {}


def rope_tables(seq_len, head_dim, device, base=10000.0):
    key = (seq_len, head_dim, device)
    t = _rope_cache.get(key)
    if t is None:
        inv = 1.0 / (base ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
        pos = np.arange(seq_len, dtype=np.float32)[:, None] * inv[None, :]  # (L, D/2)
        emb = np.concatenate([pos, pos], axis=-1)                          # (L, D)
        t = (tc.tensor(np.cos(emb), device=device), tc.tensor(np.sin(emb), device=device))
        _rope_cache[key] = t
    return t


def apply_rotary(x, cos, sin):
    """RoPE on x (B, H, L, D). cos/sin are (L, D)."""
    D = x.shape[-1]
    half = D // 2
    x1 = x.slice(-1, 0, half)
    x2 = x.slice(-1, half, half)
    rot = tc.cat([-x2, x1], dim=-1)   # rotate_half
    return x * cos + rot * sin


def get_alibi_slopes(n_heads):
    import math

    def pow2(n):
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        return [start * (start ** i) for i in range(n)]

    if math.log2(n_heads).is_integer():
        return pow2(n_heads)
    closest = 2 ** math.floor(math.log2(n_heads))
    return pow2(closest) + get_alibi_slopes(2 * closest)[0::2][: n_heads - closest]


def build_alibi_bias(n_heads, seqlen, device="cuda"):
    """ALiBi additive bias (n_heads, seqlen, seqlen) = -slope * |i - j|."""
    slopes = np.array(get_alibi_slopes(n_heads), dtype=np.float32)
    ctx = np.arange(seqlen)
    dist = np.abs(ctx[None, :] - ctx[:, None]).astype(np.float32)  # (L, L)
    bias = -slopes[:, None, None] * dist[None, :, :]              # (H, L, L)
    return tc.tensor(bias, device=device)
