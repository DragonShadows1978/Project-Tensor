"""Print A13.1's MD6 append_pitched call census from the sealed configuration and the r10 receipts."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

import apa_ab1_arms as A
import apa_ab1_runner as runner
import apa_ab1_tuning as T
import DS1_GPU_RUNNER as D

ROOT = Path.cwd()
ART = ROOT / 'artifacts/apa_ds1port_impl'
LIVE = Path(sys.argv[1])


class ReadConfig(Exception):
    pass


def logit_config(line):
    model, key = line['key'].split('/')
    model = {'q17': 'Qwen3-1.7B', 'q4': 'Qwen3-4B'}[model]
    is_cell = line['step'] == 'logit-cell'
    args = NS(model=model, S=int(key) if is_cell else None, window=0 if is_cell else int(key), reference=False)
    found = {}

    def trace(frame, event, arg):
        if frame.f_code is D.logits.__code__ and event == 'line' and {'S0', 'N'} <= frame.f_locals.keys():
            found.update(S0=frame.f_locals['S0'], N=frame.f_locals['N'])
            raise ReadConfig
        return trace

    stand_in = NS(T=T, Runner=lambda name: NS(name=name))
    with patch.object(D, 'boot', lambda *a, **k: (NS(), torch, np, stand_in, stand_in, stand_in)):
        sys.settrace(trace)
        try:
            D.logits(args)
        except ReadConfig:
            pass
        finally:
            sys.settrace(None)
    S0, N = found['S0'], found['N']
    chunks = []
    arange = torch.arange
    fake = NS(forward=lambda bridge, ids, p0, L, pos, hf=None: chunks.append((p0, L)),
              sampler=NS(sample=lambda tag: None))
    with patch('torch.arange', lambda n, device=None: arange(n)):
        runner.Runner.prefill(fake, None, NS(shape=(1, S0 + N + 1)), S0)
    cfg = json.loads((Path(T.MODELS[model]) / 'config.json').read_bytes())
    layers = [li for li in range(cfg['num_hidden_layers']) if not (li == 0 and T.LAYER0_EXACT)]
    plan = runner.Runner.plan(None, S0)
    return model, S0, N, chunks, plan, layers


def main():
    manifest = json.loads((ART / 'STAGED_MANIFEST.json').read_text())
    rows = []
    for label, line in manifest['lines'].items():
        if line['mutant'] != 'MD6' or not line['step'].startswith('logit-'):
            continue
        model, S0, N, chunks, plan, layers = logit_config(line)
        assert [L for _, L in chunks] and sorted({L for _, L in chunks}) == plan
        assert chunks[0][0] == 0 and sum(L for _, L in chunks) == S0
        verdict = json.loads((LIVE / 'lead/r10_queue/R10_VERDICT.json').read_text())
        r10 = next(r for r in verdict['rows'] if r['line'] == label)
        prefill = [dict(phase='prefill', start=p0, rows=L, changed=p0 > 0) for p0, L in chunks]
        rows.append(dict(line=label, model=model, S0=S0, N=N, pitched_layers=len(layers),
                         layer_ids=[layers[0], layers[-1]], prefill_calls_per_layer=prefill,
                         decode_calls_per_layer=dict(starts=[S0, S0 + N - 1], rows=1, count=N, changed=S0 > 0),
                         calls=len(layers) * (len(chunks) + N),
                         changed_calls=len(layers) * (sum(p0 > 0 for p0, _ in chunks) + N),
                         unchanged_calls=len(layers) * sum(p0 == 0 for p0, _ in chunks),
                         r10_rc=r10['rc'], r10_md6_rule=r10.get('md6_rule', {}).get('how'),
                         r10_exception=r10.get('md6_rule', {}).get('exception')))
    appended = json.loads((LIVE / 'artifacts/apa_ds1port_impl/gpu/MD6-r10/MD6-append.json').read_text())
    append_rows = [dict(phase='refusal-host-rows', start=60, rows=1, changed=None,
                        refusal=appended['refusals'].get('nonempty_host_rows'))]
    append_rows += [dict(phase='suffix', start=s['start'], rows=s['n'], changed=s['start'] > 0) for s in appended['steps']]
    append_rows.append(dict(phase='refusal-external-revision', start=appended['steps'][-1]['end'], rows=0, changed=None,
                            refusal=appended['refusals'].get('external_revision')))
    exit_r10 = json.loads((LIVE / 'artifacts/apa_ds1port_impl/gpu/MD6-r10/exit.json').read_text())
    json.dump(dict(logit=rows, append_rows=dict(line='MD6', calls=append_rows, r10_exit=exit_r10['exit'],
                                                r10_k_differences=[d['field'] for d in appended['differences']])),
              sys.stdout, indent=1)
    print()


if __name__ == '__main__':
    main()
