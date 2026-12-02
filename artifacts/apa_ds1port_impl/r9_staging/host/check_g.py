import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import torch

import apa_ab1_arms as staged
import apa_ab1_common as common


class Trace:
    def __init__(self):
        self.enabled = False
        self.refs = []

    def watch(self, name, tensor):
        # CPython weak references (PEP 205, Fulton 2001), as in Project-Tensor P1R-F08 (2026).
        if self.enabled:
            self.refs.append((name, weakref.ref(tensor), weakref.ref(tensor.value)))
        return tensor

    def live(self):
        return dict(Counter(name for name, wrapper, storage in self.refs
                            if wrapper() is not None or storage() is not None))


class Tensor:
    def __init__(self, value, name, trace):
        self.value = value
        self.name = name
        self.trace = trace

    def slice(self, dim, first, length):
        copy = Tensor(self.value.narrow(dim, first, length).clone(), self.name, self.trace)
        return self.trace.watch(self.name + '.slice', copy)


class Workspace:
    def __init__(self, seed, capacity, fmt):
        self.valid_rows = 1
        self.exact = weakref.ref(seed)
        self.pitched = False
        self.calls = []
        geometry = list(seed.value.shape)
        geometry[2] = capacity
        self.packed = torch.zeros(geometry, dtype=seed.value.dtype)

    def append(self, compact):
        end = compact.value.shape[2]
        assert end >= self.valid_rows and not self.pitched
        self.packed[:, :, self.valid_rows:end].copy_(compact.value[:, :, self.valid_rows:end])
        self.exact = weakref.ref(compact)
        self.calls.append(dict(kind='compact', start=self.valid_rows, end=end))
        self.valid_rows = end

    def append_pitched(self, k, *, rows, S, k_row_stride, valid_rows, v, v_rows):
        start = self.valid_rows
        assert start + rows.value.shape[2] == S == valid_rows
        assert rows.value.shape == v_rows.value.shape
        assert k_row_stride == k.value.shape[2] * k.value.shape[3]
        assert not torch._C._is_alias_of(k.value, rows.value)
        assert not torch._C._is_alias_of(v.value, v_rows.value)
        transition = start > 0 and not self.pitched
        if transition:
            source = self.exact()
            assert source is not None, 'pitched transition requires the bound compact prefill source'
            k.value[:, :, :start].copy_(source.value)
        elif start:
            assert self.exact() is k
        k.value[:, :, start:S].copy_(rows.value)
        v.value[:, :, start:S].copy_(v_rows.value)
        self.packed[:, :, start:S].copy_(rows.value)
        self.exact = weakref.ref(k)
        self.pitched = True
        self.calls.append(dict(kind='pitched', start=start, end=S, native_prefill_operand=transition))
        self.valid_rows = S


def witness(module, job, build, role, entry):
    os.environ['DS1PORT_ARM'] = build
    trace = Trace()
    geom = common.GEOM['Qwen3-1.7B']
    chunk = common.T.CHUNK
    heads, kvh, width = (geom[key] for key in ('H', 'KVH', 'D'))
    capacity = chunk * 2 + (96 if job == 'copy' else 104)
    tk8 = role == 'SP-tk8'

    def zeros(shape, dtype='float32'):
        return trace.watch('prefill row upload', Tensor(torch.zeros(shape, dtype=getattr(torch, dtype)), 'allocated', trace))

    def view(value):
        return value.value if isinstance(value, Tensor) else value

    def quantize(value):
        tensor = view(value)
        return tensor.to(torch.uint8), tensor.float().abs().amax(-1)

    def prefill(q, k, kq, v, *args, **kwargs):
        size = q.shape[2]
        return q + k[:, :1, -size:] + kq[:, :1, -size:] + v[:, :1, -size:]

    def decode(q, k, v, *args, **kwargs):
        workspace = next(arg for arg in args if isinstance(arg, Workspace))
        assert workspace.exact() is k
        size = workspace.valid_rows
        return view(q) + view(k)[:, :1, size-1:size] + view(v)[:, :1, size-1:size]

    tc = SimpleNamespace(zeros=zeros, ApaSpq1Workspace=Workspace, apa_eb2b_quantize=quantize,
                         apa_eb3=decode, apa_eb4=decode, apa_eb3_pitched=decode, apa_eb4_pitched=decode,
                         _C=SimpleNamespace(apa_selective_attention_sp_d1_packed=decode))
    c = SimpleNamespace(mutant=0, cap=capacity, KVH=kvh, D=width, H=heads, ftab={i: 0.05 for i in (1, 2)},
                        sp_entry=entry, delta=8.1, scale=width**-0.5, refine_stats=False, decode_sample=False,
                        force_bf16=False, mark=lambda: None,
                        to_tc=lambda kind, value: Tensor(value.clone(), kind, trace),
                        recon=lambda w, end: w.packed[:, :, :end].clone())
    observations, outputs = [], []
    with (patch.object(module, 'tc', tc), patch.object(module, 'tview', view),
          patch.object(module, 'alias', lambda t, shape, dtype: view(t).view(dtype).reshape(shape)),
          patch.object(module, 'k1_attention', prefill), patch.object(torch.cuda, 'empty_cache', lambda: None)):
        layers = [module.SPLayer(c, i, tk8) for i in (1, 2)]
        for layer in layers:
            layer.Kt.name, layer.Vt.name = f'K layer {layer.li}', f'V layer {layer.li}'
        for pos, n in [(0, chunk), (chunk, chunk), (2*chunk, 1)]:
            q = torch.ones((1, heads, n, width), dtype=torch.bfloat16)
            rows = torch.arange(n, dtype=torch.float32).reshape(1, 1, n, 1) % 11
            for layer in layers:
                k = rows.expand(1, kvh, n, width).to(torch.bfloat16) + (pos//chunk + layer.li)
                v = k + 3
                trace.enabled = n > 1
                outputs.append(layer.forward(q, k, v, pos))
                trace.enabled = False
                if n > 1:
                    observations.append(dict(layer=layer.li, position=pos, live_compact=trace.live(),
                                             backing_bound=layer.w.exact() is layer.Kt))
    return observations, [layer.w.calls for layer in layers], outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('r8_arms', type=Path)
    args = parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert not list(Path('/dev').glob('nvidia*'))
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('r8_arms', args.r8_arms)
    r8 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r8)
    rows = []
    for job in ('copy', 'speed'):
        for build in ('B', 'P'):
            for role in ('SP', 'SP-tk8'):
                for entry in (('eb3', 'variantB') if build == 'P' else ('eb3',)):
                    before, old_calls, old = witness(r8, job, build, role, entry)
                    after, calls, new = witness(staged, job, build, role, entry)
                    use_pitched = build == 'P' and (role == 'SP-tk8' or entry != 'variantB')
                    assert all(row['live_compact'] for row in before)
                    assert all(row['live_compact'] == {} and row['backing_bound'] == use_pitched for row in after)
                    assert all([item['kind'] for item in per_layer] == ['pitched' if use_pitched else 'compact']*3
                               for per_layer in calls)
                    assert not any(item.get('native_prefill_operand') for per_layer in calls for item in per_layer)
                    assert any(item.get('native_prefill_operand') for per_layer in old_calls for item in per_layer) == use_pitched
                    assert all(torch.equal(a, b) for a, b in zip(old, new, strict=True))
                    rows.append(dict(job=job, build=build, arm=role, entry=entry, before=before, after=after,
                                     r8_calls=old_calls, r9_calls=calls, output_equal=True))
    print(json.dumps(dict(device='torch CPU stand-in', rows=rows), indent=1))


if __name__ == '__main__':
    main()
