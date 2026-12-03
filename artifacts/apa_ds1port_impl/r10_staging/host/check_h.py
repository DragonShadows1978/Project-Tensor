"""Exercise A12's observer and the sealed logit receipt checks with CUDA hidden."""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

import apa_ab1_arms as A
import apa_ab1_runner as runner
import apa_ab1_tuning as T
from append_rows import observe
import DS1_GPU_RUNNER as D


class ReadConfig(Exception):
    pass


def config(line):
    model, key = line['key'].split('/')
    model = {'q17': 'Qwen3-1.7B', 'q4': 'Qwen3-4B'}[model]
    is_cell = line['step'] == 'logit-cell'
    args = NS(model=model, S=int(key) if is_cell else None, window=0 if is_cell else int(key), reference=False)
    result = {}

    def trace(frame, event, arg):
        if frame.f_code is D.logits.__code__ and event == 'line' and {'S0', 'N'} <= frame.f_locals.keys():
            result.update(S0=frame.f_locals['S0'], N=frame.f_locals['N'])
            raise ReadConfig
        return trace

    stand_in = NS(T=T, Runner=lambda name: NS(name=name))
    with patch.object(D, 'boot', lambda *args, **kwargs: (NS(), torch, np, stand_in, stand_in, stand_in)):
        sys.settrace(trace)
        try:
            D.logits(args)
        except ReadConfig:
            pass
        finally:
            sys.settrace(None)
    assert result
    model_cfg = json.loads((Path(T.MODELS[model])/'config.json').read_bytes())
    S0, N = result['S0'], result['N']
    assert S0 == (int(key) if is_cell else T.DECODE_S0)
    if not is_cell:
        assert N == T.DECODE_STEPS
    chunks = [min(T.CHUNK, S0 - start) for start in range(0, S0, T.CHUNK)]
    assert all(n > 1 for n in chunks), (line['key'], chunks)
    return dict(model=model, S0=S0, N=N, chunks=chunks, layers=model_cfg['num_hidden_layers'],
                query_heads=model_cfg['num_attention_heads'], kv_heads=model_cfg['num_key_value_heads'],
                width=model_cfg['head_dim'])


class Workspace:
    def __init__(self, start=0):
        self.valid_rows = start

    def append_pitched(self, k, **kw):
        self.valid_rows = kw['valid_rows']


def commit(workspace, start, count, heads, width, end=None, value_count=None, dtype='bfloat16'):
    rows = NS(shape=(1, heads, count, width), dtype=dtype)
    values = NS(shape=(1, heads, count if value_count is None else value_count, width), dtype=dtype)
    workspace.append_pitched(None, rows=rows, v_rows=values, valid_rows=start + count if end is None else end)


POST_CALL = """if not baseline:
    counts=Counter(pos for pos,size in appends)
    assert counts=={p:R.cfg.num_hidden_layers-1 for p in range(S0,S0+N)}
    save(ART/(arm_name()+'-logit-appends.json'),dict(entry='append_pitched',positions=counts,
         k_bytes=sum(size for pos,size in appends),v_bytes=sum(size for pos,size in appends)))
"""
POST_CODE = compile('\n' * 253 + POST_CALL, 'A12 quoted DS1_GPU_RUNNER.py:254–258', 'exec')


def receipt(appends, cfg):
    result = {}
    exec(POST_CODE, dict(baseline=False, Counter=Counter, appends=appends,
                         R=NS(cfg=NS(num_hidden_layers=cfg['layers'])), S0=cfg['S0'], N=cfg['N'],
                         save=lambda path, value: result.update(value), ART=Path('/tmp'), arm_name=lambda: 'P'))
    return json.loads(json.dumps(result))


def route(cfg, a11):
    S0, N, heads, width = (cfg[key] for key in ('S0', 'N', 'kv_heads', 'width'))
    trace = a11.Trace()
    state = NS(mutant=0, cap=S0+N, KVH=heads, D=width, H=cfg['query_heads'], sp_entry='eb3', delta=T.DELTA,
               scale=width**-0.5, refine_stats=False, decode_sample=False, mark=lambda: None,
               to_tc=lambda kind, value: a11.Tensor(value.clone(), kind, trace),
               recon=lambda w, end: w.packed[:, :, :end])
    zeros = lambda shape, dtype: a11.Tensor(torch.zeros(shape, dtype=getattr(torch, dtype)), 'buffer', trace)
    tc = NS(zeros=zeros, ApaSpq1Workspace=a11.Workspace, apa_eb3_pitched=lambda q, *args, **kw: q)
    with (patch.object(A, 'tc', tc), patch.object(A, 'tview', lambda src: src.value),
          patch.object(A, 'k1_attention', lambda q, *args, **kw: q),
          patch.object(runner, 'torch', NS(arange=lambda n, device: torch.arange(n)))):
        layer = A.SPLayer(state, 1, False)

        def forward(bridge, ids, start, count, positions, cache):
            q = torch.zeros((1, state.H, count, width), dtype=torch.bfloat16)
            kv = torch.ones((1, heads, count, width), dtype=torch.bfloat16)
            return layer.forward(q, kv, kv, start)

        cpu_runner = NS(forward=forward)
        ids = torch.empty((1, S0+N+1), dtype=torch.int64)
        runner.Runner.prefill(cpu_runner, None, ids, S0, sample=False)
        for start in range(S0, S0+N):
            forward(None, ids, start, 1, None, None)
    assert all(row['kind'] == 'pitched' and not row['native_prefill_operand'] for row in layer.w.calls)
    seq = [(row['start'], row['end']-row['start']) for row in layer.w.calls]
    assert [count for start, count in seq if start < S0] == cfg['chunks']
    assert [(start, count) for start, count in seq if start >= S0] == [(start, 1) for start in range(S0, S0+N)]
    return seq


def replay(cfg, seq, include_prefill):
    heads, width = cfg['kv_heads'], cfg['width']
    original = Workspace.append_pitched
    with observe(NS(ApaSpq1Workspace=Workspace)) as appends:
        layers = [Workspace(0 if include_prefill else cfg['S0']) for _ in range(cfg['layers'] - 1)]
        for start, count in seq:
            if include_prefill or count == 1:
                for workspace in layers:
                    assert workspace.valid_rows == start
                    commit(workspace, start, count, heads, width)
    assert Workspace.append_pitched is original
    expected = [(start, count, count*2*heads*width) for start, count in seq if count > 1
                for _ in layers] if include_prefill else []
    assert appends.prefill == expected
    return receipt(appends, cfg), len(appends), len(appends.prefill)


def controls():
    cases = [
        ('decode_advance_two', 'decode append must advance valid_rows by one'),
        ('prefill_gap', 'prefill append starts at 3, expected 2'),
        ('prefill_after_decode', 'prefill append follows decode'),
        ('shape_mismatch', 'append rows and values must have matching shapes'),
        ('decode_outside_range', ''),
        ('prefill_bad_advance', 'prefill append must advance valid_rows by its row count'),
        ('dtype_mismatch', 'append rows and values must be bfloat16'),
    ]
    rows = []
    original = Workspace.append_pitched
    for name, message in cases:
        try:
            with observe(NS(ApaSpq1Workspace=Workspace)) as appends:
                w = Workspace()
                if name == 'decode_advance_two':
                    commit(w, 0, 1, 8, 128, end=2)
                elif name == 'prefill_gap':
                    commit(w, 0, 2, 8, 128)
                    w.valid_rows = 3
                    commit(w, 3, 2, 8, 128)
                elif name == 'prefill_after_decode':
                    commit(w, 0, 1, 8, 128)
                    commit(w, 1, 2, 8, 128)
                elif name == 'shape_mismatch':
                    commit(w, 0, 3, 8, 128, value_count=2)
                elif name == 'decode_outside_range':
                    commit(w, 0, 2, 8, 128)
                    commit(w, 2, 1, 8, 128)
                    commit(w, 3, 1, 8, 128)
                    receipt(appends, dict(layers=2, S0=2, N=1))
                elif name == 'prefill_bad_advance':
                    commit(w, 0, 2, 8, 128, end=3)
                elif name == 'dtype_mismatch':
                    commit(w, 0, 1, 8, 128, dtype='float32')
        except AssertionError as error:
            assert str(error) == message
            tb = error.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            if name == 'decode_outside_range':
                assert tb.tb_lineno == 256 and tb.tb_frame.f_code.co_filename == POST_CODE.co_filename
            rows.append(dict(control=name, error='AssertionError' + (f': {message}' if message else ''),
                             location=Path(tb.tb_frame.f_code.co_filename).name, line=tb.tb_lineno))
        else:
            raise AssertionError(f'control passed: {name}')
        assert Workspace.append_pitched is original
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('r7_gpu', type=Path)
    parser.add_argument('r9_observer', type=Path)
    args = parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['DS1PORT_ARM'] == 'P'
    assert not list(Path('/dev').glob('nvidia*'))
    torch.set_num_threads(1)
    artifacts = Path('artifacts/apa_ds1port_impl')
    sys.path.insert(0, str(artifacts/'r9_staging/host'))
    import check_g as a11

    spec = importlib.util.spec_from_file_location('r9_append_rows', args.r9_observer)
    before = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(before)
    try:
        with before.observe(NS(ApaSpq1Workspace=Workspace)):
            commit(Workspace(), 0, T.CHUNK, 8, 128)
    except AssertionError as error:
        assert error.__traceback__.tb_next.tb_next.tb_lineno == 18
    else:
        raise AssertionError('r9 accepted a prefill append')

    manifest = json.loads((artifacts/'STAGED_MANIFEST.json').read_bytes())
    routes, rows = {}, []
    for label, line in manifest['lines'].items():
        if line['step'] not in ('logit-cell', 'logit-window'):
            continue
        cfg = config(line)
        key = f"{cfg['model']}/{cfg['S0']}/{cfg['N']}"
        if key not in routes:
            routes[key] = route(cfg, a11)
        full, decode_count, prefill_count = replay(cfg, routes[key], True)
        decode, _, _ = replay(cfg, routes[key], False)
        assert full == decode
        baseline = (label.removeprefix('MD6-') if line['mutant'] else label) + '-r7'
        expected = json.loads((args.r7_gpu/baseline/'P-logit-appends.json').read_bytes())
        assert full == expected, label
        rows.append(dict(line=label, **cfg, sequence=key, prefill_calls=prefill_count, decode_calls=decode_count,
                         same_as_decode_only=True, same_as_r7=True, receipt=full))
    assert len(rows) == 50
    source = 'Unedited DS1_GPU_RUNNER.logits config, Runner.prefill and SPLayer.forward using the A11 G2 CPU stand-in'
    print(json.dumps(dict(source=source, r9_control='AssertionError at append_rows.py:18',
                          per_layer_sequences=routes, lines=rows, controls=controls()), indent=1))


if __name__ == '__main__':
    main()
