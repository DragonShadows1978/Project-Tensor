"""Check the registered document, inventory and byte arithmetic."""
# ENG-GDNC-D1 (2026) literal table and section checks. No prior art known to me
# for this local checklist.
import json
import math
import os
from pathlib import Path
import re
from itertools import product
from gdnc_d1_tables import ART, COLUMNS, GIB, LABEL, LIMIT, MEASURED, build, render


def read(name):
    return json.loads((ART/name).read_text())


def check_tables(doc):
    memory = read('MEMORY.json')
    rows = memory['rows']
    assert rows == build()
    assert memory['limit_bytes']==LIMIT and memory['unit']==GIB and memory['C']==128
    assert len(rows)==8 and {(r['size'],r['L'],r['replay']) for r in rows} == set(
        product(['0.8B','4B'],[1000,6000],[False,True]))
    assert len(COLUMNS)==14
    for r in rows:
        cells = r['cells']
        assert list(cells)==COLUMNS
        for key,c in cells.items():
            assert c['source'] and c['label'] in (LABEL,MEASURED)
            assert math.isfinite(c['GiB']) and c['bytes']>=0 and c['bytes']/GIB==c['GiB']
            assert (c['label']==MEASURED)==(key=='Weights' and r['size']=='4B')
        passes = []
        for route,rank in product(['D','A'],['16','64']):
            key = route+rank
            terms = ['Weights','LoRA'+rank,'State','Other Δ','Dense' if route=='D' else 'APA','Rest','Work '+route]
            total = sum(cells[k]['bytes'] for k in terms)
            assert total==cells[key]['bytes']
            if total<=LIMIT:
                passes.append(key)
        verdict = 'does not fit in 12 GB' if not passes else 'fits in 12 GB'
        if 0<len(passes)<4:
            verdict += ' only with '+', '.join(passes)
        assert r['verdict']==f"{r['L']:,} tokens — {verdict} (arithmetic, to be measured)"
    start = doc.index('### 0.8B · keep all')
    stop = doc.index('### What the numbers include')
    assert doc[start:stop].strip()==render(rows).strip()
    assert len(re.findall(r'^\| [16],000 ',doc,re.M))==8
    return dict(rows=len(rows),cells=len(rows)*len(COLUMNS),table_match=True,verdicts=8)


def check_design(doc):
    headings = re.findall('^## (.*)$',doc,re.M)
    assert headings==['The math','The kernels','Memory, both sizes','The first card measurement',
        'Tolerances for the build','The serving-route number','Risks and open questions','Prior art']
    math_text = doc.split('## The kernels')[0]
    for token in ['M U =','Mᵀ Z =','dM =','dQ =','dK =','dV =','dX =','dβ =','dg = reverse_cumsum',
                  'da =','db =','dA_neg =','ddt_bias =','dstate0','dot(t,u(z))']:
        assert token in math_text
    for token in ['sm_89','fp32','gated_delta_token','pending GRM; the lead fills this in',
                  'GRM, mail 20261230-011252','Residual =','1e-5','2e-5','M1.json','M2_SAVED.json',
                  'FLOOR.json','G1.json','flash-linear-attention']:
        assert token in doc
    ops = read('M2_SAVED.json')['ops']
    assert sorted(s[0] for o in ops for s in o['sites'])==list(range(2,249))
    assert all(o['saved'] and o['bytes'] and re.search(r'(?:ops.cpp|autograd.cpp|functional.py):\d+',o['source']) for o in ops)
    return dict(headings=headings,analytic_terms=True,sites=247,scope='Document structure and presence only. Equations and sources reviewed manually.')


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']=='99'
    doc = (ART/'DESIGN.md').read_text()
    for gate,fn in [('G3',check_tables),('D',check_design)]:
        receipt = ART/(gate+'.json')
        try:
            result = fn(doc)
        except Exception as error:
            receipt.write_text(json.dumps(dict(verdict='RED',error=repr(error)))+'\n')
            raise
        receipt.write_text(json.dumps(dict(verdict='PASS',**result),indent=2)+'\n')
        print(str(receipt),result)
