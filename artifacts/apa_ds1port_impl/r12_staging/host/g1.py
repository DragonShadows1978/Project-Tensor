import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def loop_check(timing, registration):
    cell = 'eb3/q17/32768'
    repeats = registration['repeats'][cell]
    calls = 0
    synchronized = []

    def entry():
        nonlocal calls
        calls += 1
        time.sleep(0.0003)

    def synchronize():
        synchronized.append(calls)

    row = timing.measure(entry, synchronize, repeats, registration['warmup_min_ms'], registration['sub_loops'])
    assert row['warmup_ms'] >= 1000
    assert row['steps'] == repeats == 1024
    assert len(row['sub_ms']) == 8
    assert row['ms_per_call'] == sum(row['sub_ms']) / repeats
    assert calls == row['warmup_calls'] + repeats
    warmup_batches = row['warmup_calls'] // (repeats // 8)
    warmup_calls = list(range(repeats // 8, row['warmup_calls'] + 1, repeats // 8))
    timed_calls = list(range(row['warmup_calls'] + repeats // 8, calls + 1, repeats // 8))
    assert synchronized == [*warmup_calls, row['warmup_calls'], *timed_calls]
    return dict(cell=cell, standin_delay_s=0.0003, warmup_batches=warmup_batches, total_calls=calls,
                synchronize_after_calls=synchronized, **row)


def estimator_check(score, old_score, r7):
    output = {}
    for cell, expected in r7.items():
        data = np.asarray(expected['blocks'])
        means, ratios, upper = score.paired(data)
        old = old_score.paired(data)
        assert all(np.array_equal(a, b) for a, b in zip((means, ratios, upper), old))
        assert float(ratios[0]) == expected['ratio_P_B']
        assert float(upper[0]) == expected['upper95']
        output[cell] = dict(blocks=len(data), ratio_P_B=float(ratios[0]), upper95=float(upper[0]), exact=True)
    assert len(output) == 10
    return output


def scorer_check(score, manifest, live_art, output):
    registration = manifest['compact_timing']
    anchor = 'eb3/q17/2048'
    target = 'compact-null-eb3-q17-2048-01'
    builds = json.loads((live_art / 'G0_SOURCES.json').read_text())
    (output / 'G0_SOURCES.json').write_text(json.dumps(builds))
    cases = (
        ('equal', 1.0, {}, 'pass'),
        ('a2_slower', 1.1, {}, 'fail'),
        ('old_steps', 1.0, {'steps': 64}, 'refused'),
        ('short_warmup', 1.0, {'warmup_ms': 999.0}, 'refused'),
        ('shared_pid', 1.0, {'pid': 101}, 'refused'),
        ('a2_faster', 0.9, {}, 'fail'),
    )
    results = {}
    for case, factor, override, expected_status in cases:
        gpu = output / case
        for label, line in manifest['lines'].items():
            if not label.startswith('compact-null-'):
                continue
            entry, model, length, block, _ = line['key'].split('/')
            cell = f'{entry}/{model}/{length}'
            folder = gpu / Path(line['out']).name
            folder.mkdir(parents=True)
            roles = registration['null_arm_orders'][(int(block)-1) % 2]
            dispatch = dict(line=label, exit=0, arms=[['B', role] for role in roles])
            (folder / 'exit.json').write_text(json.dumps(dispatch))
            steps = registration['repeats'][cell]
            for role, pid in [('A1', 101), ('A2', 102)]:
                ms = factor if cell == anchor and role == 'A2' else 1.0
                row = dict(entry=entry, model=model, length=int(length), block=int(block), geometry={},
                           input_sha256='standin', device='stand-in 4070 SUPER', steps=steps, warmup=steps,
                           warmup_calls=steps, warmup_ms=1000.0, sub_ms=[ms * steps / 8] * 8,
                           role=role, pid=pid, ms_per_call=ms, module=builds['builds']['B']['module'])
                if label == target and role == 'A2':
                    row.update(override)
                (folder / f'B-{role}-compact-block.json').write_text(json.dumps(row))
        try:
            scored = score.compact_score(gpu, null=True)
        except AssertionError as error:
            assert expected_status == 'refused'
            messages = dict(old_steps=f'{target}/A2: steps 64 != 8192',
                            short_warmup=f'{target}/A2: warmup_ms 999.0 < 1000',
                            shared_pid=f'{target}: A1 and A2 share pid 101')
            assert str(error) == messages[case], repr(error)
            results[case] = dict(status='refused', message=str(error))
        else:
            actual = scored[anchor]
            assert len(scored) == 10 and actual['status'] == expected_status
            assert all(row['status'] == 'pass' for cell, row in scored.items() if cell != anchor)
            assert len(actual['blocks']) == 12
            assert actual['median_block_ratio'] == statistics.median(b / a for a, b in actual['blocks'])
            assert actual['second_slower_blocks'] == sum(b > a for a, b in actual['blocks'])
            assert (actual['upper95_A2_A1'] > 1.05) == (factor > 1.0)
            assert (actual['upper95_A1_A2'] > 1.05) == (factor < 1.0)
            run = subprocess.run([sys.executable, '-B', '-P', str(Path(score.__file__)),
                                  str(gpu), str(output / f'{case}_cli'), '--compact-null'],
                                 capture_output=True, text=True, timeout=60)
            assert run.returncode == (0 if expected_status == 'pass' else 1), (run.stdout, run.stderr)
            assert json.loads((output / f'{case}_cli/compact-null.json').read_text()) == scored
            results[case] = dict(cli_exit=run.returncode, **actual)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('r11_scorer', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--scorer-only', action='store_true')
    args = parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    root = Path.cwd()
    art = root / 'artifacts/apa_ds1port_impl'
    sys.path.insert(0, str(root / 'scripts'))
    from apa_ds1port_step import check_seal

    manifest = check_seal()
    score = load_module('score_r12', root / 'scripts/apa_ds1port_score.py')
    old_score = load_module('score_r11', args.r11_scorer)
    timing = load_module('compact_timing', root / 'scripts/apa_ds1port_harness/compact_timing.py')
    r7 = json.loads((root / 'lead/a61_r7/compact-timing.json').read_text())
    args.output.mkdir(parents=True)
    result = dict(estimator=estimator_check(score, old_score, r7))
    if not args.scorer_only:
        result['loop'] = loop_check(timing, manifest['compact_timing'])
    result['scorer'] = scorer_check(score, manifest, art, args.output)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
