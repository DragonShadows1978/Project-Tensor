"""Check the registered document, inventory and byte arithmetic."""
# ENG-GDNC-D1 (2026) literal table and section checks. No prior art known to me
# for this local checklist.
import json
import math
import os
from pathlib import Path
import re
from itertools import product
from gdnc_d1_tables import ART, BASE, COLUMNS, GIB, LABEL, LIMIT, MEASURED, build


def read(name):
    return json.loads((ART/name).read_text())


def check_tables(doc):
    memory = read('MEMORY.json')
    rows = memory['rows']
    assert rows == build()
    assert memory['limit_bytes']==LIMIT and memory['unit']==GIB and memory['C']==128
    lengths = [386,600,1000,1601,2400,6000]
    sizes = ['0.8B','4B']
    assert len(rows)==24 and {(r['size'],r['L'],r['replay']) for r in rows} == set(
        product(sizes,lengths,[False,True]))
    m1 = read('M1.json')['rows']
    assert len(m1)==24 and {(r['size'],r['L'],r['C']) for r in m1}==set(product(sizes,lengths,[64,128]))
    assert all(r['verdict']=='PASS' and abs(r['arith64']-r['state64'])<=.05*r['state64'] for r in m1)
    assert [memory[k] for k in ('rank','alpha','sensitivity_rank','answer_tokens')]==[16,32,64,90]
    assert memory['outputs']=='q k v a b'.split()
    assert memory['targets']==dict(mlp=['gate_proj','up_proj','down_proj'],
        linear_attn=['in_proj_qkv','in_proj_z','out_proj'],self_attn=['q_proj','k_proj','v_proj','o_proj'])
    assert len(COLUMNS)==16 and COLUMNS[9]=='if the head runs over the whole row'
    configs = read('F0.json')['configs']
    for r in rows:
        assert list(r['cells'])==COLUMNS
        passes = []
        d = configs[r['size']]['fields']
        X,T,L = d['hidden_size'],d['vocab_size'],r['L']
        H = d['linear_num_value_heads']
        V = H*d['linear_value_head_dim']
        K = d['linear_num_key_heads']*d['linear_key_head_dim']
        for rank,suffix,part in [(16,'16',r),(64,'64 sensitivity',r['sensitivity64'])]:
            cells,c = part['cells'],part['components']
            for key,v in cells.items():
                assert v['source'] and v['label'] in (LABEL,MEASURED)
                assert math.isfinite(v['GiB']) and v['bytes']>=0 and v['bytes']/GIB==v['GiB']
                assert (v['label']==MEASURED)==(key=='Weights' and r['size']=='4B')
                if key.endswith(' sensitivity'):
                    assert v==r['cells'][key]
            units = 3*d['num_hidden_layers']*(X+d['intermediate_size'])
            units += d['layer_types'].count('linear_attention')*(3*X+2*K+3*V)
            units += d['layer_types'].count('full_attention')*(4*X+d['head_dim']*(
                3*d['num_attention_heads']+2*d['num_key_value_heads']))
            assert c['adapter_units']==units and cells['LoRA'+suffix]['bytes']==16*rank*units
            assert c['grad5']==4*L*(2*K+V+2*H)
            for key,n in [('Head90',90),(COLUMNS[9],L)]:
                assert cells[key]['bytes']==4*X*T+12*n*T+8*X*(L+n)
            for route in ('D','A'):
                key = route+suffix
                assert cells['Work '+route]['bytes']==max(c['wdelta'],c['wattn'+route],cells['Head90']['bytes'])
                terms = ['Weights','LoRA'+suffix,'State','Other Δ','Dense' if route=='D' else 'APA','Rest','Work '+route]
                total = sum(cells[k]['bytes'] for k in terms)
                assert total==cells[key]['bytes']
                if total<=LIMIT:
                    passes.append(route+str(rank))
        verdict = 'does not fit in 12 GB' if not passes else 'fits in 12 GB'
        if 0<len(passes)<4:
            verdict += ' only with '+', '.join(passes)
        assert r['verdict']==f"{r['L']:,} tokens — {verdict} (arithmetic, to be measured)"
    start = doc.index('### 0.8B · keep all')
    stop = doc.index('### What the numbers include')
    sections = doc[start:stop].strip().split('### ')[1:]
    assert len(sections)==4
    for section,(size,replay) in zip(sections,product(sizes,[False,True]),strict=True):
        title,*lines = [x for x in section.splitlines() if x]
        assert title==size+' · '+('layer replay' if replay else 'keep all')
        assert lines[0].strip('| ').split(' | ')==['Tokens',*COLUMNS]
        group = sorted((r for r in rows if r['size']==size and r['replay']==replay),key=lambda r:r['L'])
        assert lines[8:]==[r['verdict'] for r in group]
        for line,r in zip(lines[2:8],group,strict=True):
            values = [f"{r['L']:,}"]
            for v in r['cells'].values():
                values.append(format(v['bytes']/GIB,'.3f')+(' M' if v['label']==MEASURED else ' F'))
            assert line.strip('| ').split(' | ')==values
    return dict(rows=len(rows),cells=len(rows)*len(COLUMNS),table_match=True,verdicts=24,
                m1_rows=len(m1),ranks=[16,64],head_counts_checked=True,grad5_checked=True)


def check_design(doc):
    headings = re.findall('^## (.*)$',doc,re.M)
    assert headings==['The math','The kernels','Memory, both sizes','The first card measurement',
        'Tolerances for the build','The serving-route number','Risks and open questions','Prior art']
    math_text = doc.split('## The kernels')[0]
    for token in ['M U =','Mᵀ Z =','dM =','dQ =','dK =','dV =','dX =','dβ =','dg = reverse_cumsum',
                  'da =','db =','dA_neg =','ddt_bias =','dstate0','dot(t,u(z))']:
        assert token in math_text
    for token in ['sm_89','fp32','gated_delta_token','GRM, mail 20261230-022929',
                  'GRM, mail 20261230-011252','Residual =','1e-5','2e-5','M1.json','M2_SAVED.json',
                  'FLOOR.json','G1.json','flash-linear-attention']:
        assert token in doc
    kernels = doc.split('## The kernels')[1].split('## Memory, both sizes')[0]
    assert 'gradients for q, k, v, a and b only' in kernels and 'for checking only' in kernels
    order = (ART.parents[1]/'orders/ENG_GDNC_D1_F1.md').read_text()
    quote = order.split('written as: "')[1].split('" Read those five')[0].replace('\n    ',' ')
    assert doc.split('## The serving-route number')[1].split('## Risks')[0].strip()==quote
    ops = json.loads((BASE/'M2_SAVED.json').read_text())['ops']
    assert sorted(s[0] for o in ops for s in o['sites'])==list(range(2,249))
    assert all(o['saved'] and o['bytes'] and re.search(r'(?:ops.cpp|autograd.cpp|functional.py):\d+',o['source']) for o in ops)
    return dict(headings=headings,R4_quote=True,outputs=read('MEMORY.json')['outputs'],analytic_terms=True,sites=247,scope='Document structure and presence only. Equations and census inherited from D1. Serving wording checked against the five sealed documents.')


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
