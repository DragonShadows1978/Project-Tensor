"""APA-AB1-T1 model runner: load once, run any arm through the same chunked prefill / decode loops and instruments.

Prior art: HF transformers AttentionInterface extension point (Hugging Face); chunked prefill with a KV prefix
(standard serving practice, e.g. vLLM chunked prefill, Agrawal et al. 2023 "SARATHI" - unverified, lead to check:
"SARATHI chunked prefill 2023"); SPQ8 DecodeBridge (Project-Tensor 2026). Taken: the loop shapes. Ours: plumbing.
"""
import contextlib, gc, os, resource, time
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
import tensor_cuda as tc
import apa_ab1_tuning as T
import apa_ab1_arms as A
from apa_ab1_common import BUILD, OwnPidPeak
from pathlib import Path

assert Path(tc._C.__file__).resolve().parent == BUILD.resolve(), tc._C.__file__
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(1)
A.register()


def is_oom(e):
    s = str(e).lower()
    return isinstance(e, torch.OutOfMemoryError) or ('out of memory' in s) or ('cudaerrormemoryallocation' in s)


def rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


class Runner:
    def __init__(self, model_name, mutant=0):
        from transformers import AutoModelForCausalLM
        self.name, self.mutant = model_name, int(mutant)
        t0 = time.time()
        tc.set_alloc_pooling(False)
        self.model = AutoModelForCausalLM.from_pretrained(T.MODELS[model_name], dtype=torch.bfloat16, attn_implementation='sdpa',
                                                          local_files_only=True, device_map='cuda').eval()
        self.cfg = self.model.config
        self.load_s = time.time() - t0
        self.V = self.cfg.vocab_size
        self.sampler = OwnPidPeak(mutant_device_total=(self.mutant == 6))

    @contextlib.contextmanager
    def session(self, arm, cap, chunk_plan=(), **kw):
        """Allocate the arm's cache (raw allocations, capacity up front), then enable the engine transient pool."""
        backend = [SDPBackend.MATH] if arm in ('STD', 'F32') else [SDPBackend.FLASH_ATTENTION]
        tc.set_alloc_pooling(False)
        c = A.Ctx(self.name, self.cfg, arm, cap, mutant=self.mutant, **kw)
        bridge = A.Bridge(c)
        c.plan_stages(list(chunk_plan) + [1])
        if arm == '2P-TQ16':
            c.encoder()
        torch.cuda.synchronize()
        tc.set_alloc_pooling(True)
        A.BRIDGE[0] = bridge
        self.cfg._attn_implementation = 'ab1'
        try:
            with sdpa_kernel(backend), torch.inference_mode(), tc.no_grad():
                yield bridge
        finally:
            A.BRIDGE[0] = None
            self.cfg._attn_implementation = 'sdpa'
            # Amendment 001: release the arm's memory even while a caller (or an exception traceback) still holds
            # the bridge object: drop every layer cache, staging buffer and encoder before emptying both allocators.
            bridge.layers = []
            c._stage.clear(); c.enc = None; c.capture = None; c.detail = None; c.events = []
            del bridge, c
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            tc.empty_cache()
            tc.set_alloc_pooling(False)

    def forward(self, bridge, ids_gpu, p0, L, pos_gpu, hf_cache=None):
        bridge.pos = p0
        if self.mutant == 1:     # G3 mutant 1: HF's own KV cache left on alongside the arm cache
            from transformers import DynamicCache
            if hf_cache[0] is None:
                hf_cache[0] = DynamicCache(config=self.cfg)
            out = self.model.model(input_ids=ids_gpu[:, p0:p0 + L], position_ids=pos_gpu[:, p0:p0 + L],
                                   past_key_values=hf_cache[0], use_cache=True)
        else:
            out = self.model.model(input_ids=ids_gpu[:, p0:p0 + L], position_ids=pos_gpu[:, p0:p0 + L], use_cache=False)
            assert out.past_key_values is None
        bridge.pos = p0 + L
        return out.last_hidden_state

    def prefill(self, bridge, ids_gpu, S, on_chunk=None, sample=True, events=None, hf_cache=None, chunk=T.CHUNK):
        pos = torch.arange(ids_gpu.shape[1], device='cuda')[None]
        p0 = 0
        while p0 < S:
            L = min(chunk, S - p0)
            if events is not None:
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True); e0.record()
            h = self.forward(bridge, ids_gpu, p0, L, pos, hf_cache)
            if on_chunk is not None:
                on_chunk(p0, L, h)
            if events is not None:
                e1.record(); events.append((e0, e1))
            p0 += L
            if sample:
                self.sampler.sample('prefill_%d' % p0)
        return pos

    def logits(self, h):
        return self.model.lm_head(h)

    def plan(self, S, chunk=T.CHUNK):
        return sorted({min(chunk, S - p) for p in range(0, S, chunk)})
