import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

import apa_ab1_arms as edited


def load_r7(path):
    spec = importlib.util.spec_from_file_location("r7_arms", path)
    arm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arm)
    return arm


class Cache:
    def __init__(self, tensor, name, events):
        self.tensor = tensor
        self.name = name
        self.events = events

    def slice(self, dim, start, size):
        self.events.append(self.name)
        return self.tensor.narrow(dim, start, size).clone()


def witness(arm, tk8, length):
    events = []
    shape = (1, 2, length + 2, 8)
    keys, vals = torch.zeros(shape, dtype=torch.bfloat16), torch.zeros(shape, dtype=torch.bfloat16)
    q = torch.arange(16 * length, dtype=torch.bfloat16).reshape(1, 2, length, 8)
    c = SimpleNamespace(mutant=0, sp_entry="eb3", delta=8.1, refine_stats=False, to_tc=lambda _, x: x,
                        recon=lambda workspace, _: workspace.prefix)
    layer = object.__new__(arm.SPLayer)
    layer.c, layer.li, layer.tk8 = c, 1, tk8
    layer.Kt, layer.Vt = Cache(keys, "K slice", events), Cache(vals, "V slice", events)
    layer.Kv, layer.Vv = keys, vals
    workspace = SimpleNamespace(codes=keys.to(torch.uint8), scales=torch.zeros(shape[:-1]))
    workspace.append = lambda prefix: setattr(workspace, "prefix", prefix)
    layer.w = workspace
    if tk8:
        layer.VIt = layer.VI8 = vals.to(torch.uint8)
        layer.VSt = layer.VSv = torch.zeros(shape[:-1])
    bridge = object.__new__(arm.Bridge)
    bridge.layers = [layer]
    empty_cache = torch.cuda.empty_cache

    def release():
        events.append("empty_cache")
        empty_cache()

    def quantize(values):
        events.append("quantize")
        return values.to(torch.uint8), values.abs().amax(-1)

    def nbytes(tensor):
        if isinstance(tensor, Cache):
            tensor = tensor.tensor
        return tensor.numel() * tensor.element_size()

    with (patch.object(torch.cuda, "empty_cache", release), patch.object(arm, "tview", lambda x: x),
          patch.object(arm, "stor", nbytes), patch.object(arm.tc, "apa_eb2b_quantize", quantize),
          patch.object(arm, "k1_attention", lambda q, k, kq, v, *_a, **_kw: q + k[:, :, -length:] + v[:, :, -length:])):
        before = bridge.nbytes()
        output = layer.forward(q, q, q + 1, 2)
        assert bridge.nbytes() == before
    return output, before, events


def main():
    import os

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    old = load_r7(Path(sys.argv[1]))
    rows = []
    for build in ("B", "P"):
        for tk8 in (False, True):
            for length in (2, 4):
                os.environ["DS1PORT_ARM"] = build
                prior, resident, before = witness(old, tk8, length)
                newer, resident_new, after = witness(edited, tk8, length)
                assert (torch.equal(prior, newer) and resident == resident_new
                        and after == ["empty_cache", *before] and before[-2:] == ["K slice", "V slice"])
                rows.append(dict(build=build, arm="SP-tk8" if tk8 else "SP", length=length,
                                 before=before, after=after, resident=resident_new, output_equal=True))
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
