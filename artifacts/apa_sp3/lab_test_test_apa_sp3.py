"""Historical pytest cases from tensor_cuda/tests/test_apa_sp3.py at 7a21f68e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tensor_cuda/tests'))
import ctypes
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import apa_sp3_common as common
import apa_sp3_model as model
import apa_sp3_metrics as metrics
import apa_sp3_gpu as driver
import apa_sp1_reference as ref
import apa_sp1_1_reference as split


def protocol_fixture(monkeypatch,tmp_path,allow_manifest_repin=False):
    original=common.ART
    j=common.read(original/'protocol_amendment.json')
    (tmp_path/'registration.json').write_bytes((original/'registration.json').read_bytes())
    manifest=tmp_path/'protocol_amendment.json'
    manifest.write_bytes((original/'protocol_amendment.json').read_bytes())
    monkeypatch.setattr(common,'ART',tmp_path)
    def save():
        manifest.write_text(json.dumps(j))
        if allow_manifest_repin:
            # Isolate deeper semantic pins after deliberately bypassing ONLY
            # the outer digest in this test fixture; production has no bypass.
            monkeypatch.setattr(common,'PROTOCOL2_SHA',common.sha(manifest))
    return j,save


def repeat_fixture(monkeypatch):
    p,ids=common.protocol()
    target=np.concatenate([ids[w*1024+512:(w+1)*1024] for w in range(6)])
    jobs={}
    for i,n in enumerate(p['g0']['order'][:-1]):
        a=n.split('_')[1];rep=int(n[-1])
        jobs[n]=dict(process_identity=dict(pid=100+i,start_ticks=str(i)),
                     result=dict(arm=a,repeat=rep,ppl=12. if a=='A' else 13.,targets=3072,
                                 target_sha256=hashlib.sha256(target.tobytes()).hexdigest()))
    monkeypatch.setattr(driver,'require_pass',lambda n:jobs[n])
    return jobs


def test_every_preexisting_source_and_kernel_body_pinned():
    r=common.verify_sources()
    assert sum(map(len,r['kernel_body_pins'].values()))==107
    assert r['protocol']['token_sha256'] is None
    assert common.sha(common.ART/'registration.json')==common.REG_SHA


def test_protocol2_registered_complete_stream_and_bos():
    p,ids=common.protocol()
    assert p['status']==common.PROTOCOL2_STATUS
    assert p['token_count']==len(ids)==333337 and ids.dtype.str=='<i8'
    assert ids[0]==1 and p['tokenizer']['eos_token_id']==73440
    assert p['corpus']['rows']==4358 and p['corpus']['characters']==1289979
    assert p['tokens_sha256']==common.sha(common.ART/'protocol2_tokens.npy')
    assert p['token_sha256']==hashlib.sha256(ids.tobytes()).hexdigest()


@pytest.mark.parametrize('attack',['file_bytes','canonical_bytes'])
def test_protocol2_wrong_stream_sha_red(monkeypatch,tmp_path,attack):
    j,save=protocol_fixture(monkeypatch,tmp_path,allow_manifest_repin=True)
    ids=np.load(common.local_path(j['tokens_path']));ids[10]=(ids[10]+1)%73448
    wrong=tmp_path/'wrong.npy';np.save(wrong,ids,allow_pickle=False)
    j['tokens_path']=str(wrong)
    if attack=='canonical_bytes':j['tokens_sha256']=common.sha(wrong)
    save()
    with pytest.raises(common.Red,match='protocol pin failed: tokens_path|canonical token SHA mismatch'):
        common.protocol()


@pytest.mark.parametrize('attack',['short','dtype','rank','vocabulary','scoring'])
def test_protocol2_semantic_stream_and_scoring_guards_red(monkeypatch,tmp_path,attack):
    j,save=protocol_fixture(monkeypatch,tmp_path,allow_manifest_repin=True)
    ids=np.load(common.local_path(j['tokens_path']))
    if attack=='short':ids=ids[:32800];j['token_count']=len(ids)
    elif attack=='dtype':ids=ids.astype('>i8')
    elif attack=='rank':ids=ids[None]
    elif attack=='vocabulary':ids[0]=73448
    else:j['scoring']='last_511'
    wrong=tmp_path/'wrong.npy';np.save(wrong,ids,allow_pickle=False)
    j.update(tokens_path=str(wrong),tokens_sha256=common.sha(wrong),token_sha256=hashlib.sha256(ids.tobytes()).hexdigest())
    save()
    with pytest.raises(common.Red):common.protocol()


def test_g0_fresh_repeats_accept_and_b_minus_a_is_prediction_only(monkeypatch):
    repeat_fixture(monkeypatch)
    result=driver.g0_repeats()
    assert result['fresh_processes'] and result['B_minus_A']==1.
    assert result['B_minus_A_prediction_within_0_3'] is False
    assert result['B_minus_A_is_gate'] is False


@pytest.mark.parametrize('attack',['same_process','A_miss','B_miss','wrong_targets','missing_targets','nan'])
def test_g0_determinism_rail_rejects_bad_repeats(monkeypatch,attack):
    rr=repeat_fixture(monkeypatch)
    if attack=='same_process':rr['g0_A_2']['process_identity']=rr['g0_A_1']['process_identity']
    elif attack in ('A_miss','B_miss'):rr[f'g0_{attack[0]}_2']['result']['ppl']+=.0011
    elif attack=='wrong_targets':rr['g0_B_2']['result']['target_sha256']='0'*64
    elif attack=='missing_targets':rr['g0_B_2']['result']['targets']=3066
    else:rr['g0_A_2']['result']['ppl']=float('nan')
    with pytest.raises(common.Red,match='G0_DETERMINISM_MISS'):driver.g0_repeats()


@pytest.mark.parametrize('arm',list('ABCDE'))
@pytest.mark.parametrize('S',[1024,8192])
def test_protocol2_every_ppl_arm_uses_identical_feeding(monkeypatch,arm,S):
    seen=[]
    class Fake:
        def set(self,a,bits=4,delta=None,observe=False,**kw):self.observe=observe
        def forward(self,ids,score=True):
            if self.observe:
                return dict(refinement=dict(fraction=1. if arm=='D' else .1))
            seen.append(ids.copy())
            return dict(targets=512,total_nll=512*np.log(12.),wall_ms=1,peak_resident_mib=2)
    monkeypatch.setattr(model,'Model',Fake)
    control={a:dict(ppl=12.) for a in 'AB'}
    monkeypatch.setattr(driver,'g0_guard',lambda m,ids:control)
    def dep(n):
        if n=='g0':return dict(result=control)
        if n.startswith('ppl_'):return dict(result=dict(ppl=12.))
        return dict(result=dict(delta=1.,target_fraction=.1))
    monkeypatch.setattr(driver,'require_pass',dep)
    result=driver.execute(dict(kind='ppl',arm=arm,S=S,bits=4,depends=[]))
    _,ids=common.protocol()
    count=6 if S==1024 else 1
    assert len(seen)==count and result['targets']==count*512
    np.testing.assert_array_equal(np.concatenate(seen),ids[:count*S])
    assert result['feeding']==common.FEEDING


def test_reporter_preserves_completed_decode_and_never_fills_missing_ppl(monkeypatch,tmp_path):
    import apa_sp3_report as report
    monkeypatch.setattr(report,'ART',tmp_path)
    # Constructed fixture only: lives in pytest temporary directory, never a
    # production result. In particular duplicate bits/S/arm keys must render.
    fixture={'decode_b4_C_2048':dict(status='PASS',result=dict(bits=4,S=2048,arm='C',tokens_s=12.,steps=32,prefill_s=2.))}
    monkeypatch.setattr(report,'receipts',lambda:fixture)
    report.main()
    j=json.loads((tmp_path/'results.json').read_text())
    assert any(x.get('tokens_s')==12. for x in j['decode'])
    assert all(x['ppl'] is None for x in j['ppl'])
    assert 'G2/G3 rows establish nothing about model quality by themselves.' in (tmp_path/'RESULTS.md').read_text()
