"""Check A3 refusal comparisons and the registered row call on the exported Python interfaces."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT/'artifacts/apa_ds1port_impl'
sys.path.insert(0, str(ROOT/'scripts'))
from apa_ds1port_compare import compact_outcomes


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def capture(arm):
    import tensor_cuda as tc
    record = read(ART/f'BUILD_{arm}.json')
    module = Path(tc._C.__file__).resolve()
    assert module == ROOT/record['module'] and digest(module) == record['module_sha256']
    q, k, v = (tc.zeros(shape, device='cpu', dtype='bfloat16')
               for shape in [(2,4,1,128), (2,1,257,128), (2,1,257,128)])
    workspace = tc.ApaSpq1Workspace.__new__(tc.ApaSpq1Workspace)
    rows = {}
    for tag, packed in [('workspace', workspace), ('tuple', (k,k,k,k))]:
        try:
            tc._C.apa_spq1_dump(q,k,v,packed,128**-.5,8.1,fmt='tq4',carry='row',gqa_path='tc',dump=True)
        except (TypeError, RuntimeError) as error:
            rows[tag] = dict(type=type(error).__name__, message=str(error))
    assert len(rows) == 2
    result = dict(module_sha256=digest(module), rows=rows)
    if arm == 'P':
        sig = inspect.signature(tc.ApaSpq1Workspace.append_pitched)
        try:
            sig.bind(workspace, k, S=2, k_row_stride=257*128, valid_rows=2, rows=q)
        except TypeError as error:
            result['row_binding'] = dict(signature=str(sig), type=type(error).__name__, message=str(error))
        else:
            result['row_binding'] = dict(signature=str(sig), status='bound')
        result['native_append'] = tc._spo2.packed_append_pitched.__doc__.splitlines()[0]
    print(json.dumps(result))


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    if len(sys.argv) > 1:
        capture(sys.argv[1])
        return
    records = {}
    for arm in ['B','P']:
        pkg = ROOT/'tensor_cuda/build-ds1port'/arm/'export/tensor_cuda'
        env = dict(os.environ, PYTHONPATH=str(pkg))
        records[arm] = json.loads(subprocess.check_output(
            [sys.executable,'-B','-P',__file__,arm],env=env,cwd=pkg))
    prior = {}
    for i in [1,2]:
        path = ART/f'COMPACT_B_HOST_{i}.json'
        obj = read(path)
        assert obj['module_sha256'] == records['B']['module_sha256']
        prior[path.name] = {r['case']:dict(type=r['type'],message=r['message']) for r in obj['rows']}
    raw = [*prior.values(), records['B']['rows'], records['P']['rows']]
    normalized = [compact_outcomes(rows) for rows in raw]
    assert raw[0]['workspace'] != raw[1]['workspace']
    assert all(x == normalized[0] for x in normalized)
    counts = [{k:len(re.findall(r'0x[0-9a-fA-F]+', v['message'])) for k,v in row.items()} for row in raw]
    assert all(c == {'workspace':4,'tuple':0} for c in counts)
    probe = raw[0]['workspace']
    for changed in [dict(probe,type='ValueError'), dict(probe,message=probe['message']+' ')]:
        assert compact_outcomes({'workspace':changed}) != compact_outcomes({'workspace':probe})
    route = {'governor/1/route':{'type':'route','message':'0xABcd'},'output':'0xABcd'}
    assert compact_outcomes(route) == route
    mask = dict(pattern='0x[0-9a-fA-F]+', token='<address>', fields=['workspace.message'],
                historical_inputs={name:digest(ART/name) for name in prior}, captures=records,
                address_counts=counts, historical_raw_equal=False, normalized_equal=True,
                normalized=normalized[0], controls=['changed type refused','trailing space refused','route and output literal'])
    (ART/'A3_MASK.json').write_text(json.dumps(mask,indent=2)+'\n')
    print(counts, records['P']['row_binding'])


if __name__ == '__main__':
    main()
