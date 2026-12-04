import argparse
import importlib.util
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path.cwd()
ART = ROOT / 'artifacts/apa_ds1port_impl'
MANIFEST = json.loads((ART / 'STAGED_MANIFEST.json').read_text())
REG = MANIFEST['compact_timing']
G0 = ART / 'G0_SOURCES.json'
BUILDS = json.loads(G0.read_text())['builds']
PINNED = json.loads((ART / 'HARNESS_HOST_CHECK_A5.json').read_text())
ROWS = {f"{r['entry'].removeprefix('apa_')}/{r['model']}/{r['length']}": r
        for r in PINNED['steps'] if r['step'] == 'compact-timing'}
ARMS = (('B', 'A1'), ('B', 'A2'), ('P', ''))
ORDERS = list(itertools.permutations(ARMS))
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/apa_ds1port_harness')]
import apa_ds1port_score as score
import apa_ds1port_step as step
import compact_timing as timing


def write(path, value):
    path.write_text(json.dumps(value) + '\n')


def estimator(path):
    spec = importlib.util.spec_from_file_location('r12_score', path)
    r12 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r12)
    r7 = json.loads((ROOT / 'lead/a61_r7/compact-timing.json').read_text())
    assert set(r7) == set(ROWS) and len(r7) == 10
    output = {}
    for cell, row in r7.items():
        data = np.asarray(row['blocks'])
        actual = score.paired(data)
        exact = all(np.array_equal(a, b) for a, b in zip(actual, r12.paired(data)))
        _, ratios, upper = actual
        r7_exact = ratios[0] == row['ratio_P_B'] and upper[0] == row['upper95']
        assert exact and r7_exact, cell
        output[cell] = dict(ratio_P_B=float(ratios[0]), upper95=float(upper[0]),
                            r12_exact=exact, r7_exact=bool(r7_exact))
    return output


def records(path, *, a1=1.0, a2=1.0, p=1.0, put_p=True, short=False, same_pid=False,
            count=36, last_only=False, p_population_bad=False):
    gpu = path / 'gpu'
    gpu.mkdir(parents=True)
    shutil.copyfile(G0, path / 'G0_SOURCES.json')
    last = list(ROWS)[-1]
    for cell, row in ROWS.items():
        entry, model, length = cell.split('/')
        for nn in range(1, count + 1):
            label = f"compact-tri-{cell.replace('/', '-')}-{nn:02d}"
            folder = gpu / (label + '-r13')
            folder.mkdir()
            write(folder / 'exit.json', dict(line=label, exit=0, arms=ORDERS[(nn-1)%6]))
            for idx, ((build, role), ms) in enumerate(zip(ARMS, (a1, a2, p))):
                if build == 'P' and not put_p:
                    continue
                first = cell == next(iter(ROWS)) and nn == 1 and role == 'A2'
                ms = 1.0 if last_only and cell != last else ms
                repeats = REG['repeats'][cell]
                diag = dict(cpu=idx + 1, loadavg='1.21 2.32 3.43 1/123 1111')
                record = dict(entry=entry, model=model, length=int(length), block=nn,
                              geometry=row['geometry'], input_sha256='other' if build == 'P' and p_population_bad else row['input_sha256'],
                              device='NVIDIA GeForce RTX 4070 SUPER', module=BUILDS[build]['module'],
                              role=role, pid=1000 + nn * 3 + (0 if first and same_pid else idx),
                              steps=repeats, warmup=repeats, warmup_calls=repeats,
                              warmup_ms=999 if first and short else 1000, sub_ms=[ms * repeats / 8] * 8,
                              ms_per_call=ms, diagnostics=dict(start=diag, end=diag))
                name = '-'.join(filter(None, (build, role, 'compact-block.json')))
                write(folder / name, record)
    return gpu


def invoke(gpu, mode, expected, refusal=None):
    out = gpu.parent / mode
    cmd = [sys.executable, '-B', '-P', str(ROOT/'scripts/apa_ds1port_score.py'), str(gpu), str(out), '--'+mode]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert result.returncode == expected, (cmd, result)
    receipt = out / (mode + '.json')
    if refusal:
        assert not receipt.exists() and refusal in result.stderr, result
        return dict(exit=result.returncode, refusal=result.stderr.splitlines()[-1])
    assert not result.stderr, result.stderr
    cells = json.loads(receipt.read_text())
    assert cells.keys() == ROWS.keys()
    return dict(exit=result.returncode, cells=cells)


def scorer_cases(path):
    cases = {}
    for name, params, statuses in (
        ('a_identical', {}, ('pass', 'pass')),
        ('b_a2_slower', dict(a2=1.1, put_p=False), ('fail', None)),
        ('c_a2_faster', dict(a2=.9, put_p=False), ('fail', None)),
        ('d_p_slower', dict(p=1.1), ('pass', 'fail')),
        ('g_35_blocks', dict(count=35, put_p=False), ('unscored', None)),
        ('both_b_arms', dict(a1=.99, a2=1.01), ('pass', 'pass')),
        ('invalid_last_cell', dict(a2=1.1, put_p=False, last_only=True), (None, None)),
    ):
        gpu = records(path/name, **params)
        null_status, pb_status = statuses
        null = invoke(gpu, 'compact-tri-null', 0 if null_status == 'pass' else 1)
        expected = [null_status] * 10 if null_status else ['pass'] * 9 + ['fail']
        assert [row['status'] for row in null['cells'].values()] == expected, name
        for cell, row in null['cells'].items():
            if name == 'b_a2_slower':
                assert row['upper95_A2_A1'] > 1.05 and row['upper95_A1_A2'] <= 1.05
            if name == 'c_a2_faster':
                assert row['upper95_A1_A2'] > 1.05 and row['upper95_A2_A1'] <= 1.05
            if name == 'g_35_blocks':
                assert row['missing_or_failed'] == ['compact-tri-' + cell.replace('/', '-') + '-36']
        if pb_status:
            pb = invoke(gpu, 'compact-tri', 0 if pb_status == 'pass' else 1)
            assert {r['status'] for r in pb['cells'].values()} == {pb_status}, name
            for row in pb['cells'].values():
                assert len(row['blocks']) == 36 and row['block_roles'] == ['A1','A2','P']
                assert row['mean_ms']['B'] == 1.0
                assert row['ratio_P_B'] == row['upper95'] and abs(row['ratio_P_B'] - params.get('p', 1.0)) < 1e-14
                if pb_status == 'pass':
                    assert row['ratio_P_B'] == row['upper95'] == 1.0
                assert row['second_slower_blocks'] == (36 if pb_status == 'fail' else 0)
                assert row['diagnostics_ranges']['start']['cpu'] == [1, 3]
                assert row['diagnostics_ranges']['end']['loadavg_1m'] == [1.21, 1.21]
                assert row['diagnostics_ranges']['start']['gpu_sm_mhz'] is None
                assert row['diagnostics_ranges']['end']['gpu_mem_mhz'] is None
        else:
            pb = invoke(gpu, 'compact-tri', 1, 'tri P/B refused: invalid or incomplete null in ')
        cases[name] = dict(null=null, pb=pb)
    for name, params, refusal in (
        ('e_short_warmup', dict(short=True), 'warmup_ms 999 < 1000'),
        ('f_shared_pid', dict(same_pid=True), 'A1 and A2 share pid 1003'),
    ):
        gpu = records(path/name, put_p=False, **params)
        cases[name] = {mode: invoke(gpu, mode, 1, refusal) for mode in ('compact-tri-null', 'compact-tri')}
    gpu = records(path/'p_population_mismatch', p_population_bad=True)
    null = invoke(gpu, 'compact-tri-null', 0)
    pb = invoke(gpu, 'compact-tri', 1, 'AssertionError:')
    assert 'other' in pb['refusal']
    cases['p_population_mismatch'] = dict(null=null, pb=pb)
    return cases


def arm_orders(path):
    stand_in = path/'stand_in.py'
    stand_in.write_text(
        'import json, os, sys\n'
        'print(json.dumps(dict(build=os.environ["DS1PORT_ARM"], role=sys.argv[1], pid=os.getpid())))\n'
    )
    run = subprocess.run
    launches = []

    def substitute(argv, **kwargs):
        if argv == ['forge-gpu-lease-check', '--require-held']:
            return subprocess.CompletedProcess(argv, 0)
        assert argv[2:4] == ['-P', str(ROOT/'scripts/apa_ds1port_step.py')] and '--worker' in argv
        role = argv[argv.index('--role') + 1]
        launches.append((kwargs['env']['DS1PORT_ARM'], role))
        return run([sys.executable, '-B', '-P', str(stand_in), role], **kwargs)

    rows = []
    for nn, arms in enumerate(ORDERS, 1):
        label = f'compact-tri-eb3-q17-2048-{nn:02d}'
        line = MANIFEST['lines'][label]
        cmd = line['argv'][line['argv'].index('--key')-1:]
        with patch.object(sys, 'argv', [str(step.__file__), *cmd]), patch.object(step, 'check_seal', return_value=MANIFEST):
            with patch.object(step.subprocess, 'run', side_effect=substitute):
                assert step.main() == 0
        folder = ROOT / line['out']
        receipt = json.loads((folder/'exit.json').read_text())
        assert receipt['line'] == label and receipt['exit'] == 0
        actual = tuple(tuple(arm) for arm in receipt['arms'])
        assert actual == arms == tuple(launches[-3:])
        logs = [json.loads((folder/f'{build}-{role or line["step"]}.log').read_text()) for build, role in arms]
        assert [(log['build'], log['role']) for log in logs] == list(arms)
        assert len({log['pid'] for log in logs}) == 3
        rows.append(dict(block=nn, arms=arms, launches=len(logs), distinct_processes=True))
    return rows


def diagnostics(path):
    row = ROWS['eb3/q17/2048']
    events = []
    read_text = Path.read_text
    measure = timing.measure
    tc = SimpleNamespace(tensor=lambda array, **_: array, ApaSpq1Workspace=lambda *_, **__: None,
                         apa_eb3=lambda *_, **__: time.sleep(.00001))
    torch = SimpleNamespace(cuda=SimpleNamespace(get_device_name=lambda _: 'NVIDIA GeForce RTX 4070 SUPER',
                                                 synchronize=lambda: None))
    common = SimpleNamespace(GEOM={'Qwen3-1.7B': row['geometry']}, T=SimpleNamespace(DELTA=row['delta']))

    def boot():
        events.append('boot return')
        return tc, torch, np, None, common, None

    def observe_read(source, *args, **kwargs):
        events.append(str(source))
        return read_text(source, *args, **kwargs)

    def observe_measure(*args, **kwargs):
        events.append('measure start')
        result = measure(*args, **kwargs)
        events.append('measure return')
        return result

    runtime = SimpleNamespace(boot=boot, OUT=path, arm=lambda: 'B',
                              build_record=lambda: {'module_sha256': BUILDS['B']['module']}, put=write)
    empty = path/'empty-bin'
    empty.mkdir()
    with patch.dict(sys.modules, port_runtime=runtime), patch.dict(os.environ, PATH=str(empty)):
        assert shutil.which('nvidia-smi') is None
        with patch.object(Path, 'read_text', observe_read), patch.object(timing, 'measure', observe_measure):
            with patch.object(subprocess, 'run') as run:
                timing.run('eb3/q17/2048/36/tri', 'A1', REG)
                run.assert_not_called()
    assert events == ['boot return', '/proc/self/stat', '/proc/loadavg', 'measure start', 'measure return',
                      '/proc/self/stat', '/proc/loadavg']
    record = json.loads((path/'B-A1-compact-block.json').read_text())
    assert record['block'] == 36 and record['input_sha256'] == row['input_sha256']
    assert record['warmup_ms'] >= 1000 and record['steps'] == REG['repeats']['eb3/q17/2048']
    assert len(record['sub_ms']) == 8 and record['ms_per_call'] == sum(record['sub_ms'])/record['steps']
    assert set(record['diagnostics']) == {'start', 'end'}
    for item in record['diagnostics'].values():
        assert set(item) == {'cpu', 'loadavg'}
        assert isinstance(item['cpu'], int) and len(item['loadavg'].split()) == 5
    return dict(record=record, events=events, path_has_nvidia_smi=False, subprocess_calls=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('r12_scorer', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--scorer-only', action='store_true')
    args = parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and not list(Path('/dev').glob('nvidia*'))
    args.out.mkdir()
    result = dict(estimator=estimator(args.r12_scorer), scorer_cases=scorer_cases(args.out))
    if not args.scorer_only:
        result.update(arm_orders=arm_orders(args.out), diagnostics=diagnostics(args.out))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
