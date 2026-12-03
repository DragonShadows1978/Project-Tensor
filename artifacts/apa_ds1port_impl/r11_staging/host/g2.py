"""A13.4 host proof: the step's kill function on the r10 receipts, its controls, and arm_codes.json from the step's arm loop."""
import copy
import json
import os
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'scripts'))
import apa_ds1port_step as step

LIVE = Path(sys.argv[1])
SCRATCH = Path(sys.argv[2])
HOST = Path(__file__).resolve().parent
GPU = LIVE / 'artifacts/apa_ds1port_impl/gpu'


def today(fields):
    return [f['name'] for f in fields if f['mismatches'] and not f['P_pair']]


def classify(path):
    fields = json.loads(Path(path).read_text())['fields']
    try:
        killed, compact = step.kill(fields)
        return dict(killed=True, fields=killed, b_compact_false=compact)
    except ValueError as error:
        return dict(killed=False, message=str(error))


receipts = {}
for m in ('MD1', 'MD2', 'MD3', 'MD4', 'MD5'):
    path = GPU / f'{m}-r10/{m}-comparison.json'
    fields = json.loads(path.read_text())['fields']
    row = classify(path)
    row.update(receipt=str(path.relative_to(LIVE)), today=today(fields),
               today_assert_b_compact=all(f['B_compact'] for f in fields))
    row['equals_today'] = row.get('fields') == row['today']
    receipts[m] = row

md4 = json.loads((GPU / 'MD4-r10/MD4-comparison.json').read_text())
controls = {}
def control(name, edit):
    data = copy.deepcopy(md4)
    edit(data['fields'])
    path = SCRATCH / f'control_{name}.json'
    path.write_text(json.dumps(data))
    controls[name] = classify(path)
def one_compact_zero(fields):
    next(f for f in fields if not f['B_compact'])['mismatches'] = 0
def prefix_zero(fields):
    for f in fields:
        if f['name'].startswith('B2_H4_KV1_S257'):
            f['mismatches'] = 0
def rename(fields):
    for f in fields:
        if f['name'].startswith('B2_H4_KV1_S257') and f['mismatches']:
            f['name'] = 'renamed_' + f['name']
control('b_compact_false_field_without_mismatch', one_compact_zero)
control('every_B2_H4_KV1_S257_mismatch_zero', prefix_zero)
control('killed_fields_renamed_outside_prefix', rename)

manifest = json.loads((ROOT / 'artifacts/apa_ds1port_impl/STAGED_MANIFEST.json').read_text())
drives = []
def drive(label, codes, mismatch=False):
    line = manifest['lines'][label]
    out = ROOT / line['out']
    if out.exists():
        assert sorted(x.name for x in out.iterdir()) == ['exit.json'] and json.loads((out / 'exit.json').read_text())['host_prerequisite']
        out.rename(out.with_name(out.name + '.prerequisite'))
    os.environ['A13_STANDIN_CODES'] = json.dumps(codes)
    os.environ['A13_STANDIN_MISMATCH'] = '1' if mismatch else '0'
    sys.argv = ['apa_ds1port_step.py', *line['argv'][line['argv'].index('scripts/apa_ds1port_step.py') + 1:]]
    sys.executable = str(HOST / 'arm_standin.py')
    rc = step.main()
    arm_codes = json.loads((out / 'arm_codes.json').read_text())
    exit_json = json.loads((out / 'exit.json').read_text())
    planned = exit_json['arms']
    drives.append(dict(line=label, stand_in_codes=codes, mismatch_file=mismatch, step_return=rc, arm_codes=arm_codes,
                       exit_json=exit_json, exit_json_keys=sorted(exit_json),
                       recorded=[a['returncode'] for a in arm_codes['arms']],
                       run_order=[[a['build'], a['role']] for a in arm_codes['arms']] == planned[:len(arm_codes['arms'])]))
drive('MD1', {'B/': 0, 'MD1/': 1}, mismatch=True)
drive('MD2', {'B/': 0, 'MD2/': 1})
drive('speed-q17-2048-01', {'B/FLASH': 0, 'P/SP': 0, 'P/SP-tk8': 0})
drive('copy-q17-2048', {'B/SP': 0, 'B/SP-tk8': 3, 'P/SP': 0, 'P/SP-tk8': 0})
print(json.dumps(dict(receipts=receipts, controls=controls, drives=drives), indent=1))
