"""Historical pytest cases from tensor_cuda/tests/test_apa_spd1.py at 7a21f68e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tensor_cuda/tests'))
from pathlib import Path
import copy
import importlib.util
import json
import os
import subprocess
import sys
import numpy as np
import pytest
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
override = os.environ.get('APA_SPD1_COMMON_OVERRIDE')
if override:
    spec = importlib.util.spec_from_file_location('apa_spd1_common', override)
    common = importlib.util.module_from_spec(spec)
    sys.modules['apa_spd1_common'] = common
    spec.loader.exec_module(common)
    common.ROOT, common.ART = ROOT, ROOT / 'artifacts/apa_spd1'
else:
    import apa_spd1_common as common
from apa_spd1_report import assemble, render, score_predictions, gate_verdict


class NumpyTensor:
    """CPU test double for grouped engine composition, not a GPU emulation."""
    def __init__(self, a): self.a = np.asarray(a)
    def reshape(self, shape): return NumpyTensor(self.a.reshape(shape))
    def flip(self, axis): return NumpyTensor(np.flip(self.a, axis))
    def numpy(self): return self.a
    def softmax(self, axis):
        ex = np.exp(self.a - self.a.max(axis=axis, keepdims=True))
        return NumpyTensor(ex / ex.sum(axis=axis, keepdims=True))


class NumpyEngine:
    @staticmethod
    def matmul(a, b, alpha=1., trans_b=False):
        return NumpyTensor(np.matmul(a.a, b.a.swapaxes(-1, -2) if trans_b else b.a) * alpha)
    @staticmethod
    def causal_softmax(a):
        L, S = a.a.shape[-2:]
        mask = np.arange(S)[None, :] <= np.arange(L)[:, None] + S - L
        return NumpyTensor(np.where(mask, a.a, -np.inf)).softmax(-1)


def tiny(L=3, S=7, H=8, KVH=2, causal=True):
    return dict(id='tiny', B=1, H=H, KVH=KVH, L=L, S=S, D=4, VD=4,
                causal=causal, family='sp1', delta_status='test fixture')


def independent_dense(q, k, v, shape):
    out = np.zeros_like(q)
    # Explicit head/query loops independently check grouped reshape and mask.
    for b in range(shape['B']):
        for h in range(shape['H']):
            kh = h // (shape['H'] // shape['KVH'])
            for i in range(shape['L']):
                end = shape['S'] - shape['L'] + i + 1 if shape['causal'] else shape['S']
                score = k[b, kh, :end] @ q[b, h, i] / np.sqrt(shape['D'])
                prob = np.exp(score - max(score)); prob /= prob.sum()
                out[b, h, i] = prob @ v[b, kh, :end]
    return out


def fixture_receipt(reg, pins):
    rows = []
    for spec in common.registry():
        row = dict(spec, status='OK', timing=common.summarize_samples([2.]*9),
                   peak_allocated_delta_bytes=1024, accuracy=common.metrics(np.ones(3),np.ones(3)),
                   fp32_parity=True)
        rows.append(row)
    return dict(shape=reg['shapes'][0], fingerprint=pins, status='COMPLETE', rows=rows)


def test_grid_and_frozen_registration():
    reg = common.registration()
    previous = json.loads((ROOT / 'artifacts/apa_sp1/registration.json').read_text())
    assert len(reg['shapes']) == 50
    assert len({s['id'] for s in reg['shapes']}) == 50
    for now, old in zip(reg['shapes'], previous['shapes']):
        assert {k: now[k] for k in old} == old
    extras = reg['shapes'][48:]
    assert {s['S'] for s in extras} == {8192, 32768}
    assert all((s['B'], s['H'], s['KVH'], s['L'], s['D'], s['causal']) == (1,16,4,512,128,True) for s in extras)
    cal = json.loads((ROOT / 'artifacts/apa_sp1/calibration.json').read_text())['geometries']
    assert all(s['delta'] == cal[s['delta_source']]['delta'] for s in reg['shapes'])
