"""Historical pytest cases from tensor_cuda/tests/test_apa_sp2.py at 7a21f68e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tensor_cuda/tests'))
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from apa_sp2_common import ART, registration, sha, load_runtime
import apa_sp1_reference as ref
import apa_sp1_1_reference as split


def checked_skip_bound(bulk,exact,epsilon,e_q,mask):
    star=exact.max(-1,keepdims=True)
    relative=np.exp(exact-star)
    # Proof is about unnormalized mass over exp(s_star); normalization cancels.
    skip=~mask
    assert np.all(relative[skip]<epsilon)
    N=skip.sum(-1);Z=relative.sum(-1)
    M=(relative*skip).sum(-1)/Z
    assert np.all(M<=N*epsilon/Z+1e-14)
    mixed=np.where(mask,exact,bulk)
    u=np.exp(mixed-star)
    T=np.abs(u-relative).sum(-1)/Z
    tbound=N*epsilon*(-np.expm1(-e_q))/Z
    assert np.all(T<=tbound+1e-14)
    p=relative/Z[...,None];pt=u/u.sum(-1,keepdims=True)
    assert np.all(np.abs(p-pt).sum(-1)<=np.minimum(2,2*tbound)+2e-14)


def example_table():
    return dict(registration_sha256=sha(ART/'registration.json'),status='FROZEN',
                quantizer='turboquant_lloyd_max_rotated_fp32',measurement_classes=64,
                statistic='maximum_over_all_registered_G2_valid_scores',
                entries={f'{b}:{D}':dict(e_q=.5,count=1,mean=.5,max=.5,p99_9=.5) for b in (2,4) for D in (64,128)})


def test_all_supplied_kernel_bodies_sources_and_receipts_stay_pinned():
    reg=registration()
    bodies=0
    for path,pins in reg['kernel_body_pins'].items():
        text=(ROOT/path).read_text(); found={}
        for m in re.finditer(r'__global__\s+void\s+',text):
            op=text.index('{',m.start());end=op+1;depth=1
            while depth:
                depth+=(text[end]=='{')-(text[end]=='}');end+=1
            found[text[m.start():op].strip()]=hashlib.sha256(text[m.start():end].encode()).hexdigest()
        for pin in pins:
            assert found[pin['signature']]==pin['sha256'];bodies+=1
    assert bodies==107
    for path,digest in reg['source_before_sha256'].items():
        assert sha(ART/'before'/path.replace('/','__'))==digest
    for path,digest in reg['receipt_pins'].items():
        assert sha(ROOT/path)==digest,path


def test_runner_grid_crossings_missing_data_and_failed_exits(tmp_path,monkeypatch):
    import apa_sp2_common as common
    from apa_sp2_summary import crossing,score
    from apa_sp2_gpu import require_lease
    reg=registration();measure,sweep=common.targets(reg)
    assert len(set(measure+sweep))==512 and len(measure)==64 and len(sweep)==448
    for target in measure+sweep:assert common.decode_target(target,reg)
    for bad in ['bad','eq_b8_prefill_s2048_d64_c1_h4_kv4','../../tmp/evil']:
        with pytest.raises(ValueError):common.decode_target(bad,reg)
    monkeypatch.delenv('APA_SP2_LEASED',raising=False)
    with pytest.raises(RuntimeError,match='BLOCKED'):require_lease()
    rows=[dict(status='PASS',epsilon=.1,x=2),dict(status='PASS',epsilon=.03,x=.5)]
    assert crossing(rows,lambda r:r['x']<1)==.03
    assert crossing([None,*rows],lambda r:r['x']<1)=='BLOCKED_INCOMPLETE'
    assert crossing(rows,lambda r:r['x']<0)=='NOT_OBSERVED_ON_GRID'
    empty=[dict(bits=b,shape=s,rows=[None]*7) for b in (2,4) for s in reg['shapes']]
    verdicts=score(reg,empty,None)
    assert all(v['verdict'].startswith('BLOCKED') for v in verdicts.values())
    monkeypatch.setattr(common,'ART',tmp_path);monkeypatch.setattr(common,'ROOT',tmp_path)
    monkeypatch.setattr(common,'fingerprint',lambda:{'test':'unit'})
    (tmp_path/'gpu').mkdir()
    (tmp_path/'gpu/job.1.json').write_text(json.dumps(dict(status='PASS',fingerprint={'test':'unit'})))
    (tmp_path/'gpu/job.2.exit.json').write_text(json.dumps(dict(status='WORKER_EXIT',returncode=0,fingerprint={'test':'unit'})))
    assert common.latest('job')['status']=='PASS'
    (tmp_path/'gpu/job.3.exit.json').write_text(json.dumps(dict(status='WORKER_EXIT',returncode=124,fingerprint={'test':'unit'})))
    assert common.latest('job')['status']=='ERROR'


def test_freeze_pools_all_classes_before_use_and_refuses_replacement(tmp_path,monkeypatch):
    import apa_sp2_gpu as gpu
    reg=registration();rows={}
    # Synthetic data stays in pytest tmpdir. It never becomes a real G2 receipt.
    for i,target in enumerate(gpu.targets(reg)[0]):
        _,bits,s,_,_=gpu.decode_target(target,reg)
        values=np.array([i/100,i/100+.01],np.float64)
        path=tmp_path/f'unit_values_{i}.npy';np.save(path,values,allow_pickle=False)
        rec=tmp_path/f'unit_receipt_{i}.json';rec.write_text('{}')
        rows[target]=dict(status='PASS',bits=bits,shape=s,error_values=path.name,
                          error_values_sha256=sha(path),_receipt=rec.name)
    monkeypatch.setattr(gpu,'ART',tmp_path);monkeypatch.setattr(gpu,'ROOT',tmp_path)
    (tmp_path/'registration.json').write_bytes((ART/'registration.json').read_bytes())
    monkeypatch.setattr(gpu,'latest',lambda target:rows.get(target))
    monkeypatch.setattr(gpu,'fingerprint',lambda:{'synthetic':'unit only'})
    one=next(iter(rows));saved=rows.pop(one)
    with pytest.raises(RuntimeError,match='G2 missing'):gpu.freeze()
    assert not (tmp_path/'e_q_table.json').exists()
    rows[one]=saved;gpu.freeze()
    table=json.loads((tmp_path/'e_q_table.json').read_text())
    assert table['measurement_classes']==64 and len(table['entries'])==4
    for entry in table['entries'].values():
        assert entry['count']==32 and len(entry['receipts'])==16
        assert entry['e_q']>entry['max']>=entry['p99_9']>=entry['mean']
    original=sha(tmp_path/'e_q_table.json');gpu.freeze()
    assert sha(tmp_path/'e_q_table.json')==original
    path=tmp_path/saved['error_values'];np.save(path,np.array([9.,9.]),allow_pickle=False)
    saved['error_values_sha256']=sha(path)
    with pytest.raises(RuntimeError,match='immutable'):gpu.freeze()
    assert sha(tmp_path/'e_q_table.json')==original


def test_complete_prediction_scoring_has_fixed_denominators_and_strict_crossings():
    from apa_sp2_summary import score
    reg=registration();curves=[]
    for bits in (2,4):
        for s in reg['shapes']:
            islong=s['S']==(8192 if s['kind']=='prefill' else 32768)
            fraction=.1 if s['causal'] and islong else .3
            rows=[dict(status='PASS',epsilon=e,_receipt='synthetic unit only',
                       fractions=dict(sp=fraction,baseline=.2),timing=dict(speedup=1.),
                       sp_vs_dense_fp32=dict(relative_frobenius=.01,max_abs=.01),
                       baseline_vs_dense_fp32=dict(relative_frobenius=.02,max_abs=.02)) for e in reg['epsilon_grid']]
            curves.append(dict(shape=s,bits=bits,rows=rows))
    got=score(reg,curves,dict(entries={'2:128':dict(e_q=.05)}))
    assert all(got[k]['verdict']=='HIT' for k in ('P1','P2','P3','P4'))
    assert got['P4']['measured']==160 and got['P3_e4_relative_frobenius']['wins']==64
    # Strict improvement: ties on 17 of 64 drop the 75-percent claim below 48.
    for c in curves[:17]:c['rows'][4]['sp_vs_dense_fp32']['relative_frobenius']=.02
    got=score(reg,curves,None)
    assert got['P3']['verdict']=='MISS' and got['P3_e4_relative_frobenius']['wins']==47
