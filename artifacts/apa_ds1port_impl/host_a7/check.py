"""Run every r7 lease-side argv against real exports with CUDA hidden."""
from collections import Counter, defaultdict
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = HERE.parent
PYTEST_STEPS = {'suite', 'tickets', 'status'}
TICKET_FILES = ['tensor_cuda/tests/test_apa_p1_' + suffix + '.py'
                for suffix in ('tickets', 'early_counter', 'exact_tie')]
STATUS_FILE = 'tensor_cuda/tests/test_eng5s_status_checks.py'


def load(path):
    return json.loads(path.read_text())


def read_journal(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def expected_arms(line):
    step = line['step']
    roles = ('FLASH', 'SP', 'SP-tk8')
    if step == 'speed':
        permutation = list(itertools.permutations(roles))[(int(line['key'].split('/')[-1])-1) % 6]
        return [('B' if role == 'FLASH' else 'P', role) for role in permutation]
    if step == 'copy':
        return list(itertools.product(('B', 'P'), roles[1:]))
    if step == 'copy-memory':
        return [('B', 'SP-tk8')]
    if step == 'compact-timing' and int(line['key'].split('/')[-1]) % 2 == 0:
        return [('P', ''), ('B', '')]
    if step == 'tickets':
        return [('B_hooks', ''), ('P_hooks', '')]
    if step in ('prefix', 'recovery'):
        return [('P', '')]
    return [('B', ''), (line['mutant'] or 'P', '')]


def collection(out, event, trace, expected):
    arm = event['arm']
    receipt = out/(arm+'-suite.json')
    checkpoint = trace/(arm+'.collected')
    if not (receipt.is_file() and checkpoint.is_file()):
        return dict(passed=False, stop=event['stop'], error='missing pytest collection checkpoint')
    actual = load(receipt)
    assert not actual['phases'], 'pytest executed tests during the collection proof'
    passed = actual['ids'] == expected and not actual['collection'] and actual['exit'] == 0
    row = dict(passed=passed, stop='pytest collection checkpoint',
               expected_ids=len(expected), collected_ids=len(actual['ids']), collection_exit=actual['exit'])
    if not passed:
        row.update(missing_ids=sorted(set(expected)-set(actual['ids'])),
                   extra_ids=sorted(set(actual['ids'])-set(expected)),
                   collection=actual['collection'], ordered_ids_match=(actual['ids'] == expected))
    return row


def check_line(label, line, manifest, catalogues, scratch, gpu):
    step = line['step']
    repeated = step in {'speed', 'copy', 'logit-cell', 'logit-window', 'compact-timing'}
    representatives = (
        {f'speed-q17-2048-{block:02d}' for block in range(1, 7)}
        | {f'compact-timing-{entry}-q17-2048-{block:02d}'
           for entry in ('eb3', 'eb4') for block in (1, 2)}
        | {'copy-q17-2048', 'logit-cell-q17-2048', 'logit-window-q17-0'})
    full = bool(line['mutant']) or not repeated or label in representatives
    trace = scratch/'trace'/label
    trace.mkdir()
    out = gpu/Path(line['out']).name
    argv = line['argv'][line['argv'].index('--')+1:]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void',
               PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(HERE), DS1PORT_HOST_ONLY='1',
               DS1PORT_HOST_TRACE=str(trace), PATH=str(HERE)+os.pathsep+os.environ['PATH'],
               TMPDIR=str(scratch), HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', DS1PORT_HOST_RUN_LIST='all' if full else 'first')
    env.pop('DS1PORT_ARM', None)
    # Linux mount namespaces (Linux 2.4.19, 2002) and Bubblewrap (2016).
    command = ['bwrap', '--die-with-parent', '--bind', '/', '/', '--dev', '/dev',
               '--ro-bind', str(ROOT), str(ROOT), '--bind', str(gpu), str(ART/'gpu'),
               '--chdir', str(ROOT), '--', *argv]
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
    (trace/'outer.log').write_text(result.stdout+result.stderr)
    launched = read_journal(trace/'launches.jsonl')
    completed = read_journal(trace/'results.jsonl')
    arms = expected_arms(line)
    observed = load(out/'exit.json') if (out/'exit.json').is_file() else {}
    planned = [[arm, role] for arm,role in arms]
    workers = []
    for index, (arm, role) in enumerate(arms):
        if index >= len(completed):
            break
        event = completed[index]
        build = load(ART/f'BUILD_{arm}.json')
        cwd = ROOT/Path(build['module']).parents[2]
        tail = ['-B', '-P', str(ROOT/'scripts/apa_ds1port_step.py'), step, '--key',
                line['key'], '--role', role, '--worker', '--out', str(ROOT/line['out'])]
        checked_command = (event['arm'] == arm and event['cwd'] == str(cwd)
                           and event['argv'][-len(tail):] == tail)
        if step in PYTEST_STEPS:
            if step == 'suite':
                expected = manifest['suite'][line['key']]['ids']
            else:
                files = TICKET_FILES if step == 'tickets' else [STATUS_FILE]
                ids = catalogues[arm[0]]
                expected = [node for file in files for node in ids if node.startswith(file+'::')]
                assert expected and all(any(node.startswith(file+'::') for node in expected) for file in files)
            proof = collection(out, event, trace, expected)
        else:
            proof = dict(passed=event['no_device'], stop=event['stop'])
        workers.append(dict(**event, proof=proof, command_match=checked_command))
    receipt_match = (observed.get('line') == label and observed.get('arms') == planned
                     and observed.get('exit') == result.returncode)
    expected_outer = 2 if line['mutant'] or not full else 0
    expected_launches = len(arms) if full else 1
    passed = (len(launched) == len(completed) == len(workers) == expected_launches
              and all(row['command_match'] and row['proof']['passed'] for row in workers)
              and receipt_match and result.returncode == expected_outer and not result.stderr)
    return dict(line=label, step=step, argv=argv, out=line['out'], mutant=line['mutant'],
                passed=passed, planned_arms=planned, worker_scope='all' if full else 'first',
                launched=launched, workers=workers,
                outer_exit=result.returncode, outer_receipt=observed, outer_stderr=result.stderr,
                scratch_log=f'trace/{label}/outer.log')


def main(scratch, only):
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and scratch.is_relative_to('/tmp')
    manifest = load(ART/'STAGED_MANIFEST.json')
    digest = (ART/'STAGED_MANIFEST.sha256').read_text().split()[0]
    catalogues = {arm:load(ART/f'G8_NATIVE_{arm}.json')['ids'] for arm in ('B','P')}
    lines = [(label,line) for label,line in manifest['lines'].items() if not line.get('not_runnable')]
    lines.sort(key=lambda item: bool(item[1]['mutant']))
    if only:
        lines = [(label,line) for label,line in lines if label in only]
        assert len(lines) == len(only)
    for path in ('trace', 'base', 'mutants'):
        (scratch/path).mkdir(parents=True)
    for label in manifest['base_ok']:
        base = manifest['lines'][label]
        folder = scratch/'mutants'/Path(base['out']).name
        folder.mkdir()
        (folder/'exit.json').write_text(json.dumps(dict(line=label, exit=base['expected_live'],
                                                         host_prerequisite=True))+'\n')
    gpu = [scratch/'base', scratch/'mutants']
    rows = []
    summary = defaultdict(Counter)
    for label, line in lines:
        assert shutil.disk_usage('/tmp').free >= 20_000_000_000, '/tmp below registered floor'
        result = check_line(label, line, manifest, catalogues, scratch, gpu[bool(line['mutant'])])
        rows.append(result)
        status = 'passed' if result['passed'] else 'failed'
        summary[line['step']][status] += 1
        with (scratch/'rows.jsonl').open('a') as journal:
            journal.write(json.dumps(result)+'\n')
    receipt = dict(seal=digest, scratch=str(scratch), rows=rows, summary=summary, not_runnable={
        label:line['not_runnable'] for label,line in manifest['lines'].items() if line.get('not_runnable')},
        mutant_prerequisites=dict(source='scratch exit.json stand-ins for sealed reads', count=len(manifest['base_ok'])))
    (scratch/'HARNESS_HOST_CHECK_A7.json').write_text(json.dumps(receipt, indent=1)+'\n')
    print(f"{sum(row['passed'] for row in rows)}/{len(rows)} host rows passed", flush=True)
    for step, counts in sorted(summary.items()):
        print(step, dict(counts), flush=True)
    return 0 if all(row['passed'] for row in rows) else 1


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1]).resolve(), set(sys.argv[2:])))
