"""Verify the exported row route and score the CPU evidence for A4."""
from collections import Counter
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT/'artifacts/apa_ds1port_impl'
sys.path.insert(0, str(ROOT/'scripts'))
from apa_ds1port_compare import compare_suite


def read(name):
    return json.loads((ART/name).read_bytes())


def save(name, obj):
    (ART/name).write_text(json.dumps(obj, indent=1)+'\n')


def digest(name):
    return hashlib.sha256((ART/name).read_bytes()).hexdigest()


def outcome(phases):
    if any(row['outcome']=='failed' for key,row in phases.items() if key!='call'):
        return 'error'
    return phases.get('call', phases['setup'])['outcome']


def check():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    build=read('BUILD_P.json')
    module=ROOT/build['module']
    sys.path.insert(0,str(module.parents[1]))
    import tensor_cuda as tc
    assert Path(tc._C.__file__).resolve()==module
    assert hashlib.sha256(module.read_bytes()).hexdigest()==build['module_sha256']
    # PEP 362 (2006), pybind11 (Jakob, 2016): bind the model form and exercise its native dispatch.
    seed=tc.zeros([1,1,0,128],dtype='bfloat16',device='cpu')
    w=tc.ApaSpq1Workspace(seed,4,fmt='tq4')
    k,v=[tc.zeros([1,1,4,128],dtype='bfloat16',device='cpu') for _ in range(2)]
    rows,values=[tc.zeros([1,1,1,128],dtype='bfloat16',device='cpu') for _ in range(2)]
    raw=tc._spo2.packed_append_pitched
    observed=[]
    def record(*args,**kw):
        assert args[0] is k and kw['rows'] is rows and kw['v'] is v and kw['v_rows'] is values
        observed.append(dict(start=args[5],S=kw['S'],valid_rows=kw['valid_rows'],shape=kw['rows'].shape))
        return raw(*args,**kw)
    tc._spo2.packed_append_pitched=record
    kw=dict(rows=rows,v=v,v_rows=values,S=1,valid_rows=1,k_row_stride=4*128)
    try:
        inspect.signature(w.append_pitched).bind(k,**kw)
        w.append_pitched(k,**kw)
    except RuntimeError as err:
        message=str(err)
        assert message=='packed K requires rank4 CUDA fp32/bf16'
    finally:
        tc._spo2.packed_append_pitched=raw
    assert len(observed)==1 and w.valid_rows==0 and w.generation==0
    binding=read('BINDING_A1.json')
    site,=[r for r in binding['calls'] if r['entry']=='self.w.append_pitched']
    assert site['status']=='bound' and {'rows','v','v_rows'}<=set(site['keywords'])
    census='APPEND_CALLERS_R5.txt'
    r4=ART/'round4/STAGED_MANIFEST.json'
    prior=json.loads((r4 if r4.is_file() else ART/'STAGED_MANIFEST.json').read_bytes())
    model_lines=[key for key,line in prior['lines'].items()
                 if not line['mutant'] and line['step'] in ('logit-cell','logit-window','speed','copy')]
    assert len(model_lines)==90
    save('A4_ROW_ROUTE.json',dict(model_lines=model_lines,module=build['module_sha256'], model_site=site,
         native=raw.__doc__, observed=observed, expected_host_refusal=message,
         calls=census, callers_sha256=digest(census), consumer_hits=0,
         consumer_roots=['Project-Voice/engine','GRAPA-Native-LLM','GraftRepository'],
         evidence='Exported Python and pybind dispatch with real CPU operands. Hardware paths staged.'))
    hosts=[read('HOST_'+a+'.json') for a in 'BP']
    assert all(h['module']==read('BUILD_'+a+'.json')['module_sha256'] for a,h in zip('BP',hosts))
    for field in ('catalogue','strict_pairs'):
        assert hosts[0][field]==hosts[1][field]
    strict=hosts[1]['strict_pairs']
    catalogue=hosts[1]['catalogue']
    assert len(catalogue)==17 and all(r['outcome']=='raised' and r['cuda_calls']==0 for r in catalogue)
    assert len(strict)==37 and strict[-1]['cuda_calls']>0
    assert all(r['cuda_calls']==0 and r['type']!='accepted' for r in strict[:-1])
    refusals=hosts[1]['row_refusals']
    assert [r['case'] for r in refusals]==['shape','dtype','device','one-past']
    assert all(r['cuda_calls']==0 and r['bytes_and_binding_unchanged'] for r in refusals)
    b,p=[read(f'G8_NATIVE_{a}.json') for a in 'BP']
    pair=compare_suite(b,p)
    assert set(p['ids'])==set(p['phases']) and len(p['ids'])==len(p['phases'])
    assert not pair['differences'] and pair['ids']==len(b['ids'])
    save('G8_CPU_COMPARISON.json',pair)
    counts=[Counter(outcome(record) for record in arm['phases'].values()) for arm in (b,p)]
    assert counts[0]==counts[1]
    save('G8_PAIR.json',dict(ids=len(b['ids']),same_order=b['ids']==p['ids'],B=counts[0],P=counts[1],
         collection_skips=len(b['collection']),exits=[b['exit'],p['exit']],comparison='G8_CPU_COMPARISON.json',
         raw=['G8_NATIVE_B.json','G8_NATIVE_P.json']))
    g7=read('G7_STATUS_P.json')
    eng5={node:outcome(ph) for node,ph in g7['phases'].items()}
    assert g7['exit']==0 and eng5=={node:outcome(b['phases'][node]) for node in eng5}
    eng3={suite:Counter(outcome(ph) for node,ph in p['phases'].items() if '/'+suite+'.py::' in node)
          for suite in ('test_eng3_host','test_eng3_f3')}
    scalar=read('G3_SCALAR.json')
    assert scalar['status']=='PASS' and len(scalar['cases'])==18
    evidence=['HOST_B.json','HOST_P.json','G3_SCALAR.json','G7_STATUS_P.json','G8_NATIVE_B.json',
              'G8_NATIVE_P.json','BUILD_B.json','BUILD_P.json','G8_CPU_COMPARISON.json','G8_PAIR.json']
    save('A4_CPU.json',dict(receipts={n:digest(n) for n in evidence},row_refusals=refusals,
         host_pairs=len(strict)-1,catalogue=len(catalogue),counter_control=strict[-1],scalar=len(scalar['cases']),
         eng5=Counter(eng5.values()),eng3=eng3,g8=counts[1],g8_ids=len(p['ids']),differences=pair['differences']))
    print('G3/G7/G8 CPU comparison passed',counts[1],eng3)


if __name__=='__main__':
    check()
