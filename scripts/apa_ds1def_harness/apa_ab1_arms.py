"""APA-AB1-T1 arms: one HF attention hook, arm-native single-copy caches.

HF runs with use_cache=False and explicit position_ids; the hook receives the chunk's post-RoPE q/k/v, appends k/v to
the arm's own cache (capacity allocated up front) and attends over the cached prefix with bottom-right causality.

Arms (bulk precision on every row):
- FLASH: torch SDPA pinned to FLASH_ATTENTION, bf16, GQA; chunks with a prefix call the same aten flash op with its
  bottom-right causal convention (FlashAttention-2, Dao 2023). Cache bf16 K, V.
- STD: torch SDPA pinned to MATH (materialized scores), bf16; prefix chunks get an explicit bottom-right bool mask.
- F32 (instrument, the fp32 floor): FLASH cache; q, k, v upcast; SDPA MATH fp32; output to bf16.
- 2P-TQ16: tc.apa_selective_attention(q, k, kq, v, scale, zthr, causal); kq = F-TQ4 (TurboQuant 4-bit, reconstructed
  to bf16; the SPQ6 F-TQ4 formula), stored bf16 K + kq + V.
- 2P-INT4: tc.apa_selective_attention_int4 with the persistent DF1 workspace; INT4 sym-7 + fp32 scale per key.
- SP: decode tc.apa_eb3(..., carry='row') variant 0 (EB3); prefill SPO1 K1 Triton (apa_triton/k1.py) on the F-TQ4
  reconstruction of the cache's own TQ4 codes. Cache codes + norm + bf16 K + bf16 V.
- SP-tk8: decode tc.apa_eb4 (EB4 T-fresh) with per-token int8 V (EB2b format, tc.apa_eb2b_quantize on entry);
  prefill = SP's. Cache adds int8 V + fp32 scale.
Layer 0 of every APA arm is exact (FLASH path).

Engine ABI note (finding, not a workaround): engine entries take K/V (and kq, int8 V, V scale) as contiguous
[B,KVH,S,D] tensors with S = the visible length, while packed codes use a capacity stride. A growing cache therefore
materializes a contiguous prefix copy per call (Tensor.slice); FLASH/STD read strided torch views without a copy.

Prior art: FlashAttention / FlashAttention-2 (Dao et al. 2022, Dao 2023) and its bottom-right causal convention;
Flash-Decoding (Dao, Haziza, Massa, Sizov 2023) inside the engine decode kernels; TurboQuant (Zandieh et al. 2025,
arXiv 2504.19874) TQ4; KIVI (Liu et al. 2024, arXiv 2402.02750) per-token int8 V; ThriftAttention (Sharratt 2026,
arXiv 2605.23081) block precision (tk8); BLASST (Yuan et al. 2025, arXiv 2512.12087) running-max criterion; APA
(Perry 2026, docs/APA_PAPER_DRAFT.md 2.1-2.3) bulk/refine split with the full denominator; SPQ8 DecodeBridge
(Project-Tensor 2026) kernel-in-the-loop HF hook. Taken: all algorithms and kernels unchanged. Ours: the single
harness, single-copy cache wiring and instrumentation only. No new attention algorithm.
"""
import math
import os
import numpy as np
import torch
import torch.nn.functional as F
import tensor_cuda as tc
from apa_ab1_interop import tview, alias, int4_ws
from apa_triton.k1 import k1_attention
import apa_ab1_tuning as T
from apa_ab1_common import tk8_table

FLASH_OP = torch.ops.aten._scaled_dot_product_flash_attention

BULK = {
    'FLASH': 'none (exact bf16 flash; K,V stored bf16 16 b/elem)',
    'STD': 'none (exact bf16 materialized math SDPA; K,V stored bf16 16 b/elem)',
    'F32': 'none (fp32 attention instrument over the bf16 FLASH cache)',
    '2P-TQ16': 'TQ4 reconstructed to bf16 kq (stored 16 b/elem, F-TQ4), bulk computed fp32 FMA on bf16; refine percentile 0.15 (zthr 1.03643)',
    '2P-INT4': 'INT4 sym-7 + fp32 scale per key (4.25 b/elem stored, 68 B/key/KV head), dequantized fp32 in registers, fp32 FMA; refine percentile 0.15',
    'SP': 'TQ4, 4.25 b/elem stored (codes + fp32 norm); decode computed bf16 hi/lo with fp32 accumulate (EB3); prefill on the bf16 F-TQ4 reconstruction, bf16 tensor-core fp32 accumulate (K1); delta 8.1 row carry',
    'SP-tk8': 'TQ4 as SP; V per 64-key block bf16 or int8 (per-token absmax, fp32 scale) by tk8 at f_L (EB4 T-fresh); prefill = SP',
}


def bf16_tc(shape):
    return tc.zeros([int(s) for s in shape], dtype='bfloat16')


def lower_right(L, n, device='cuda'):
    i = torch.arange(L, device=device)[:, None]
    j = torch.arange(n, device=device)[None]
    return j <= (n - L) + i


class Ctx:
    """Per-run configuration shared by all layers of one arm."""

    def __init__(self, model_name, cfg, arm, cap, *, mutant=0, sp_entry='eb3', delta=None, zthr=None,
                 force_bf16=False, refine_stats=False, timing=False, capture=None, seed_at=None):
        self.model, self.arm, self.cap, self.mutant = model_name, arm, int(cap), int(mutant)
        self.H, self.KVH, self.D, self.NL = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.num_hidden_layers
        self.G = self.H // self.KVH
        self.scale = self.D ** -0.5                   # == Qwen3Attention.scaling
        self.delta = T.DELTA if delta is None else float(delta)
        if self.mutant == 5 and arm in ('SP', 'SP-tk8'):
            self.delta = T.DELTA_INF                  # G3 mutant 5: delta = inf in a gated row
        self.zthr = T.ZTHR if zthr is None else float(zthr)
        self.sp_entry, self.force_bf16 = sp_entry, bool(force_bf16)
        self.refine_stats, self.timing, self.capture = refine_stats, timing, capture
        self.seed_at = seed_at
        self.ftab = tk8_table(model_name, self.NL)
        self._stage = {}
        self.events = []
        self.refine = {}
        self.enc = None
        self.decode_sample = False        # set by the driver on sampled decode steps (refine statistics)
        self.detail = None                # list -> per-layer decode phase events (write / materialize / kernel)

    def mark(self):
        if self.detail is None:
            return None
        e = torch.cuda.Event(enable_timing=True); e.record(); return e

    # persistent staging buffers (engine-owned) that torch fills in place
    def stage(self, kind, shape):
        key = (kind, tuple(int(s) for s in shape))
        if key not in self._stage:
            t = bf16_tc(key[1])
            self._stage[key] = (t, tview(t))
        return self._stage[key]

    def to_tc(self, kind, x):
        t, v = self.stage(kind, x.shape)
        v.copy_(x)
        return t

    def plan_stages(self, Ls):
        if self.arm == 'SESSION':
            for name in ('k', 'v'):
                self.stage(name, (1, self.KVH, 1, self.D))
        for L in sorted(set(Ls)):
            self.stage('q', (1, self.H, L, self.D))
            if self.arm in ('2P-TQ16', 'SP-tk8'):
                self.stage('k' if self.arm == '2P-TQ16' else 'v', (1, self.KVH, L, self.D))

    def encoder(self):
        """Shared TQ4 encoder for 2P-TQ16's kq rows (capacity one chunk; rows re-packed from row 0 per call)."""
        if self.enc is None:
            self.enc = tc.ApaSpq1Workspace(bf16_tc((1, self.KVH, 1, self.D)), T.CHUNK, fmt='tq4')
        return self.enc

    def recon(self, w, n):
        """F-TQ4: (codebook[idx] @ R_g) * norm -> bf16 (SPQ6 apa_spq6_g4.py formula), per KV head, fp32 GEMM (TF32 off)."""
        codes = tview(w.codes); norms = tview(w.scales); R = tview(w.rotation); cb = tview(w.codebook)
        out = torch.empty((1, self.KVH, n, self.D), dtype=torch.bfloat16, device='cuda')
        for g in range(self.KVH):
            c = codes[0, g, :n]
            idx = torch.stack((c & 15, c >> 4), -1).reshape(n, self.D).long()
            out[0, g] = (torch.matmul(cb[idx], R[g]) * norms[0, g, :n, None]).to(torch.bfloat16)
        return out

    def ftq4_rows(self, k):
        """F-TQ4 of new key rows k [1,KVH,L,D] (per-key deterministic TQ4 packing, SPQ1.1 G1)."""
        enc = self.encoder()
        kt = self.to_tc('k', k)
        enc.valid_rows = 0
        enc.append(kt)
        return self.recon(enc, k.shape[2])

    def add_refine(self, li, mode, refined, visible):
        r = self.refine.setdefault(str(li), {}).setdefault(mode, [0, 0])
        r[0] += int(refined); r[1] += int(visible)


class FlashLayer:
    """FLASH / STD / F32 over a torch bf16 K/V cache [1,KVH,cap,D]."""

    def __init__(self, c, li, mode):
        self.c, self.li, self.mode = c, li, mode
        shape = (1, c.KVH, c.cap, c.D)
        self.K = torch.zeros(shape, dtype=torch.bfloat16, device='cuda')
        self.V = torch.zeros(shape, dtype=torch.bfloat16, device='cuda')

    def nbytes(self):
        return {'K_bf16': self.K.untyped_storage().nbytes(), 'V_bf16': self.V.untyped_storage().nbytes()}

    def forward(self, q, k, v, p0):
        c = self.c; L = q.shape[2]; n = p0 + L
        ea = c.mark() if L == 1 else None
        self.K[:, :, p0:n].copy_(k); self.V[:, :, p0:n].copy_(v)
        nk = n - 1 if (c.mutant == 2 and p0 > 0) else n     # G3 mutant 2: prefix alignment off by one
        Kv, Vv = self.K[:, :, :nk], self.V[:, :, :nk]
        if ea is not None:
            eb = c.mark()
            o = self._attend(q, Kv, Vv, L, nk)
            c.detail.append((self.li, ea, eb, eb, c.mark()))
            return o
        return self._attend(q, Kv, Vv, L, nk)

    def _attend(self, q, Kv, Vv, L, nk):
        c = self.c
        if self.mode == 'FLASH':
            if L == 1:
                return F.scaled_dot_product_attention(q, Kv, Vv, attn_mask=None, dropout_p=0.0, scale=c.scale, is_causal=False, enable_gqa=True)
            if nk == L:
                return F.scaled_dot_product_attention(q, Kv, Vv, attn_mask=None, dropout_p=0.0, scale=c.scale, is_causal=True, enable_gqa=True)
            return FLASH_OP(q, Kv, Vv, 0.0, is_causal=True, return_debug_mask=False, scale=c.scale)[0]
        if self.mode == 'STD':
            if L == 1:
                return F.scaled_dot_product_attention(q, Kv, Vv, attn_mask=None, dropout_p=0.0, scale=c.scale, is_causal=False, enable_gqa=True)
            if nk == L:
                return F.scaled_dot_product_attention(q, Kv, Vv, attn_mask=None, dropout_p=0.0, scale=c.scale, is_causal=True, enable_gqa=True)
            return F.scaled_dot_product_attention(q, Kv, Vv, attn_mask=lower_right(L, nk), dropout_p=0.0, scale=c.scale, enable_gqa=True)
        # F32 floor instrument: row blocks of the same math (memory only)
        qf = q.float(); Kf = Kv.float().repeat_interleave(c.G, 1); Vf = Vv.float().repeat_interleave(c.G, 1)
        out = torch.empty((1, c.H, L, c.D), dtype=torch.float32, device='cuda')
        for r0 in range(0, L, T.F32_SUB_ROWS):
            r1 = min(L, r0 + T.F32_SUB_ROWS)
            m = None if L == 1 else lower_right(L, nk)[r0:r1]
            out[:, :, r0:r1] = F.scaled_dot_product_attention(qf[:, :, r0:r1], Kf, Vf, attn_mask=m, dropout_p=0.0, scale=c.scale)
        return out.to(torch.bfloat16)


def _twopass_refine(c, li, q, kq_prefix, n, mode):
    """Realized refine fraction of the two-pass rule (|bulk| >= mean + z std over visible keys) on the last rows.
    Amendment 002: evaluated per KV head (memory only; an informational statistic)."""
    L = q.shape[2]; R = min(T.REFINE_PREFILL_ROWS, L)
    vis = lower_right(R, n)                                           # rows are the last R of the chunk
    cnt = vis.sum(-1).float()
    refined = 0
    for g in range(c.KVH):
        qr = q[:, g * c.G:(g + 1) * c.G, L - R:].float()                 # [1,G,R,D]
        kr = kq_prefix(g) if callable(kq_prefix) else kq_prefix[0, g].float()
        bulk = torch.matmul(qr, kr.transpose(-1, -2)) * np.float32(c.scale)
        a = bulk.abs().masked_fill(~vis, 0.0)
        mean = a.sum(-1) / cnt
        var = (a * a).sum(-1) / cnt - mean * mean
        thr = mean + np.float32(c.zthr) * var.clamp_min(0).sqrt()
        refined += ((a >= thr[..., None]) & vis).sum().item()
    c.add_refine(li, mode, refined, vis.sum().item() * c.H)


class TwoPassLayer:
    def __init__(self, c, li, fmt):
        self.c, self.li, self.fmt = c, li, fmt
        shape = (1, c.KVH, c.cap, c.D)
        self.Kt, self.Vt = bf16_tc(shape), bf16_tc(shape)
        self.Kv, self.Vv = tview(self.Kt), tview(self.Vt)
        if fmt == 'TQ16':
            self.KQt = bf16_tc(shape); self.KQv = tview(self.KQt)
        else:
            self.ws = tc.apa_int4_workspace(bf16_tc((1, c.KVH, 1, c.D)), c.cap)
            self.ws.reset()

    def nbytes(self):
        d = {'K_bf16': stor(self.Kt), 'V_bf16': stor(self.Vt)}
        if self.fmt == 'TQ16':
            d['KQ_bf16'] = stor(self.KQt)
        else:
            cd, sc, _, _ = int4_ws(self.ws)
            d['int4_codes'] = stor(cd); d['int4_scales'] = stor(sc)
        return d

    def int4_kq(self, n):
        """Dequantized INT4 keys of one KV head (amendment 002: per head, memory only)."""
        cd, sc, _, _ = int4_ws(self.ws)
        codes = tview(cd); scales = tview(sc)

        def head(g):
            c = codes[0, g, :n]
            nib = torch.stack(((c & 15).int() - 7, (c >> 4).int() - 7), -1).reshape(n, self.c.D)
            return nib.float() * scales[0, g, :n, None]
        return head

    def forward(self, q, k, v, p0):
        c = self.c; L = q.shape[2]; n = p0 + L
        ea = c.mark() if L == 1 else None
        self.Kv[:, :, p0:n].copy_(k); self.Vv[:, :, p0:n].copy_(v)
        if self.fmt == 'TQ16':
            self.KQv[:, :, p0:n].copy_(k if c.mutant == 4 else c.ftq4_rows(k))   # G3 mutant 4: bf16 K as kq
        eb = c.mark() if ea is not None else None
        nk = n - 1 if (c.mutant == 2 and p0 > 0) else n
        kp, vp = self.Kt.slice(2, 0, nk), self.Vt.slice(2, 0, nk)
        kqp = self.KQt.slice(2, 0, nk) if self.fmt == 'TQ16' else None
        qt = c.to_tc('q', q)
        ec = c.mark() if ea is not None else None
        if self.fmt == 'TQ16':
            o = tc.apa_selective_attention(qt, kp, kqp, vp, c.scale, c.zthr, True)
        else:
            o = tc.apa_selective_attention_int4(qt, kp, vp, c.scale, c.zthr, True, workspace=self.ws)
        o = tview(o)
        if ea is not None:
            c.detail.append((self.li, ea, eb, ec, c.mark()))
        if c.refine_stats and (L > 1 or c.decode_sample):
            kqp = self.KQv[:, :, :nk] if self.fmt == 'TQ16' else self.int4_kq(nk)
            _twopass_refine(c, self.li, q, kqp, nk, 'prefill' if L > 1 else 'decode')
        return o


def stor(t):
    from apa_ab1_interop import storage_nbytes
    return storage_nbytes(t)


class SPLayer:
    def __init__(self, c, li, tk8):
        self.c, self.li, self.tk8 = c, li, tk8
        shape = (1, c.KVH, c.cap, c.D)
        self.Kt, self.Vt = bf16_tc(shape), bf16_tc(shape)
        self.Kv, self.Vv = tview(self.Kt), tview(self.Vt)
        self.w = tc.ApaSpq1Workspace(bf16_tc((1, c.KVH, 1, c.D)), c.cap, fmt='tq4')
        self.w.valid_rows = 0          # allocated up front; the first real append packs from row 0
        if tk8:
            # int8 V bytes (128 B/row) held in an fp32 carrier [.., 32]: the engine slice op has no uint8 dispatch, and
            # its bf16 path converts through float (__float2bfloat16 canonicalizes NaN patterns that int8 byte pairs can
            # form - found by G1.5); fp32 load/store copies bits unchanged.
            self.VIt = tc.zeros([1, c.KVH, c.cap, c.D // 4])
            self.VI8 = tview(self.VIt).view(torch.uint8)               # [1,KVH,cap,128] byte view
            self.VSt = tc.zeros([1, c.KVH, c.cap]); self.VSv = tview(self.VSt)
            self.f = c.ftab[li]

    def nbytes(self):
        d = {'K_bf16': stor(self.Kt), 'V_bf16': stor(self.Vt),
             'tq4_codes': stor(self.w.codes), 'tq4_norms': stor(self.w.scales)}
        if self.tk8:
            d['int8_V'] = stor(self.VIt); d['V_scale'] = stor(self.VSt)
        return d

    def forward(self, q, k, v, p0):
        c = self.c; L = q.shape[2]; n = p0 + L
        ea = c.mark() if L == 1 else None
        compact = os.environ['DS1PORT_ARM'] == 'B'
        use_pitched = not compact and (self.tk8 or c.sp_entry != 'variantB')
        if not use_pitched:
            self.Kv[:, :, p0:n].copy_(k)
            self.Vv[:, :, p0:n].copy_(v)
        quantize_v = self.tk8 and not (c.mutant == 7 and L == 1)
        value_rows = None
        if use_pitched or quantize_v:
            if L > 1:
                value_rows = bf16_tc(v.shape)
                tview(value_rows).copy_(v)
            else:
                value_rows = c.to_tc('v', v)
        if quantize_v:
            vi, vsc = tc.apa_eb2b_quantize(value_rows)
            self.VI8[:, :, p0:n].copy_(tview(vi)); self.VSv[:, :, p0:n].copy_(tview(vsc))
        eb = c.mark() if ea is not None else None
        nk = n - 1 if (c.mutant == 2 and p0 > 0) else n
        if L > 1:
            if use_pitched:
                # Project-Tensor DS1PORT A3.3 (2026): reuse the pitched decode append for each prefill chunk.
                key_rows = bf16_tc(k.shape)
                tview(key_rows).copy_(k)
                self.w.append_pitched(self.Kt, rows=key_rows, v=self.Vt, v_rows=value_rows,
                                      S=nk, valid_rows=nk, k_row_stride=c.cap*c.D)
            kp, vp = self.Kt.slice(2, 0, nk), self.Vt.slice(2, 0, nk)
            if not use_pitched:
                self.w.append(kp)
            kq = c.recon(self.w, nk)
            kpt, vpt = tview(kp), tview(vp)
            o = k1_attention(q.contiguous(), kpt, kq, vpt, c.delta, causal=True)
            if c.refine_stats:
                R = min(T.REFINE_PREFILL_ROWS, L)
                _, mask = k1_attention(q[:, :, L - R:].contiguous(), kpt, kq, vpt, c.delta, causal=True, diagnostics=True)
                vis = lower_right(R, nk)
                c.add_refine(self.li, 'prefill', mask.sum().item(), vis.sum().item() * c.H)
            if c.arm == 'SESSION' and n == c.seed_at:
                self.seed(kp, vp)
            return o
        # APA-DS1 prior art: BLAS leading dimensions (Dongarra 1988/1990;
        # LAPACK 1992), vLLM PagedAttention (Kwon 2023), SPQ1 capacity codes
        # (2026). Taken: visibility separate from pitch, append in place.
        # Ours: this decode ABI; no paging or numerical change. Unverified --
        # lead to check S4 search terms.
        kp, vp = self.Kt, self.Vt
        pitched = dict(S=nk, k_row_stride=c.cap*c.D, v_row_stride=c.cap*c.D)
        if not use_pitched:
            # The two-pass/variant-B predecessor remains compact-only (D6).
            kp, vp = self.Kt.slice(2, 0, nk), self.Vt.slice(2, 0, nk)
            self.w.append(kp)
        else:
            # DS1PORT C7/A3.3 (2026): the engine append owns the backing K row.
            self.w.append_pitched(kp, rows=c.to_tc('k', k), v=vp, v_rows=value_rows, S=nk, valid_rows=nk, k_row_stride=c.cap*c.D)
        if self.tk8:
            vi = alias(self.VIt.slice(2,0,nk), (1,c.KVH,nk,c.D), torch.uint8) if compact else alias(self.VIt,(1,c.KVH,c.cap,c.D),torch.uint8)
            vsp=self.VSt.slice(2,0,nk) if compact else self.VSt
        qt = c.to_tc('q', q)
        ec = c.mark() if ea is not None else None
        diag = c.refine_stats and c.decode_sample
        if not self.tk8:
            if c.sp_entry == 'variantB':
                r = tc._C.apa_selective_attention_sp_d1_packed(qt, kp, vp, self.w, c.scale, c.delta, False, None, diag,
                                                             fmt='tq4', carry='row', gqa_path='tc')
            elif compact:
                r=tc.apa_eb3(qt,kp,vp,self.w,c.scale,c.delta,carry='row',diagnostics=diag)
            else:
                r = tc.apa_eb3_pitched(qt, kp, vp, self.w, c.scale, c.delta, carry='row', diagnostics=diag, valid_rows=nk, **pitched)
            if diag:
                o, mask = r[0], (r[1] if c.sp_entry == 'variantB' else r[2])
                c.add_refine(self.li, 'decode', tview(mask).sum().item(), nk * c.H)
                return tview(o)
            o = tview(r)
            if ea is not None:
                c.detail.append((self.li, ea, eb, ec, c.mark()))
            return o
        if compact:
            r=tc.apa_eb4(qt,kp,vp,vi,vsp,self.w,c.scale,c.delta,self.f,carry='row',force_bf16=c.force_bf16,diagnostics=diag)
        else:
            r = tc.apa_eb4_pitched(qt, kp, vp, vi, vsp, self.w, c.scale, c.delta, self.f, carry='row',
                       force_bf16=c.force_bf16, diagnostics=diag,
                       vi_row_stride=c.cap*c.D, vs_row_stride=c.cap,valid_rows=nk, **pitched)
        if diag:
            o, used, mask = r[0], r[2], r[8]
            c.add_refine(self.li, 'decode', tview(mask).sum().item(), nk * c.H)
            u = tview(used)
            c.add_refine(self.li, 'tk8_bf16_blocks', u.sum().item(), u.numel())
            return tview(o)
        o = tview(r)
        if ea is not None:
            c.detail.append((self.li, ea, eb, ec, c.mark()))
        return o


class SessionLayer(SPLayer):
    def __init__(self, c, li):
        super().__init__(c, li, False)
        self.session = None
        self.seed_bytes = 0

    def seed(self, k, v):
        c = self.c
        assert self.session is None and c.D == 128 and c.delta == T.DELTA
        self.session = tc.ApaDecodeSession(c.cap, batch=1, heads=c.H, kv_heads=c.KVH, scale=c.scale)
        self.session.seed_prefill(k, v)
        self.seed_bytes = 2 * self.session.visible_rows * c.KVH * c.D * 2
        self.Kt = self.Vt = self.Kv = self.Vv = self.w = None

    def nbytes(self):
        if self.session is None:
            return super().nbytes()
        k, v = self.session._kv
        codes, scales = self.session._workspace
        return dict(K_bf16=stor(k), V_bf16=stor(v), tq4_codes=stor(codes), tq4_norms=stor(scales))

    def forward(self, q, k, v, p0):
        c = self.c
        if p0 < c.seed_at:
            return super().forward(q, k, v, p0)
        assert q.shape[2] == 1 and p0 == self.session.visible_rows
        ea = c.mark()
        self.session.append(c.to_tc('k', k), c.to_tc('v', v))
        eb = c.mark()
        qt = c.to_tc('q', q)
        ec = c.mark()
        if c.refine_stats and c.decode_sample:
            o, _, mask, _, _ = self.session._decode(qt, diagnostics=True)
            c.add_refine(self.li, 'decode', tview(mask).sum().item(), self.session.visible_rows * c.H)
        else:
            o = self.session.decode(qt)
        result = tview(o)
        if ea is not None:
            c.detail.append((self.li, ea, eb, ec, c.mark()))
        return result


def make_layer(c, li):
    a = c.arm
    if a in ('FLASH', 'STD', 'F32'):
        return FlashLayer(c, li, a)
    if li == 0 and T.LAYER0_EXACT and c.mutant != 3:                 # G3 mutant 3: layer 0 not exact
        return FlashLayer(c, li, 'FLASH')
    if a == '2P-TQ16':
        return TwoPassLayer(c, li, 'TQ16')
    if a == '2P-INT4':
        return TwoPassLayer(c, li, 'INT4')
    if a == 'SESSION':
        return SessionLayer(c, li)
    if a in ('SP', 'SP-tk8'):
        return SPLayer(c, li, a == 'SP-tk8')
    raise ValueError(a)


class Bridge:
    """The attention hook (registered as HF attention implementation 'ab1')."""

    def __init__(self, c):
        self.c = c
        self.layers = [make_layer(c, li) for li in range(c.NL)]
        self.pos = 0

    def nbytes(self):
        return [l.nbytes() for l in self.layers]

    def __call__(self, module, q, k, v, mask, dropout=0.0, scaling=None, **kw):
        c = self.c; li = module.layer_idx
        L = q.shape[2]
        if c.mutant == 1:                     # G3 mutant 1: HF cache on; HF hands the concatenated cache
            k, v = k[:, :, -L:], v[:, :, -L:]
        assert q.shape[0] == 1 and k.shape[2] == L and scaling == c.scale, (q.shape, k.shape, scaling)
        if c.timing:
            e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record()
        o = self.layers[li].forward(q, k, v, self.pos)
        out = o.transpose(1, 2).contiguous()
        if c.timing:
            e1.record(); c.events.append((e0, e1))
        if c.capture is not None:
            c.capture(li, q, k, v, o, self.pos)
        return out, None


BRIDGE = [None]


def _attention(*args, **kwargs):
    return BRIDGE[0](*args, **kwargs)


def register():
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import sdpa_mask
    AttentionInterface.register('ab1', _attention)
    AttentionMaskInterface.register('ab1', sdpa_mask)
