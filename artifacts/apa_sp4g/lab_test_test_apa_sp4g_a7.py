"""Historical pytest cases from tensor_cuda/tests/test_apa_sp4g_a7.py at 7a21f68e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tensor_cuda/tests'))
import copy, ctypes, importlib.util, json, os, sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'scripts'))
import apa_sp4g_a7_common as common
import apa_sp4g_a7_model as model
import apa_sp4g_a7_gpu as gpu
import apa_sp4g_model as base
if os.environ.get('APA_SP4G_A7_MUTANT'):
    name,path=os.environ['APA_SP4G_A7_MUTANT'].split(':',1)
    spec=importlib.util.spec_from_file_location('a7_mutant',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    globals()[name]=module


def cell(arm='A',S=16384):
    return common.by_id()[f'ceiling_long_{arm}_{S}']


def prior(outcome,arm='A',S=16384):
    return dict(cell=cell(arm,S),result=dict(outcome=outcome))


def receipt_fixture(outcome='FIT'):
    c=cell();r=dict(outcome=outcome,fit={'FIT':True,'RAIL':None,'OOM':False}[outcome],executed=True,
        completed_tokens=c['S'] if outcome=='FIT' else 512,cache_shape_verified=outcome=='FIT',
        kv_cache_at_S=common.kv_size(c['S']),extrapolated_worker_s=c['estimate_worker_s'],
        peak_resident_mib=None,sampled_peak_resident_mib=7400.,peak_status='RED_PEAK_UNAVAILABLE',
        failure_class={'FIT':None,'RAIL':'WORKER_RAIL','OOM':'CUDA_OOM'}[outcome])
    return c,dict(cell=c,status=common.outcome_status(outcome),result=r,worker_wall_s=1500.,
        a7_registration_sha256=common.REGISTRATION_SHA,registration_sha256=common.REG_SHA,
        fingerprint={'code':'good'},dependencies={})


def fake_preflight(monkeypatch,tmp_path,previous=None):
    monkeypatch.setattr(gpu,'preserved',lambda:None)
    monkeypatch.setattr(gpu,'tokens',lambda:np.zeros(131072,dtype=np.int64))
    monkeypatch.setattr(gpu,'read',lambda p:dict(status='PASS_CPU_ONLY',fingerprint_amendment_sha256='seal',fingerprint={},execution_sha256={}))
    monkeypatch.setattr(gpu,'sha',lambda p:'seal')
    monkeypatch.setattr(gpu,'verify_fingerprint',lambda p:None)
    monkeypatch.setattr(gpu,'path_a7',lambda n:tmp_path/(n+'.json'))
    monkeypatch.setattr(gpu,'previous_receipt',lambda c:previous)


def fake_measure(monkeypatch,error=None):
    events=[]
    class Monitor:
        sample=lambda self:7000.
        close=lambda self:None
        result=lambda self:dict(peak_resident_mib=None,sampled_peak_resident_mib=7500.,peak_status='RED_PEAK_UNAVAILABLE')
    class Owner:
        def __init__(self,c,delta,capture,observe):
            events.append((c,delta,capture,observe));self.delta=delta
            self.load_s=76.;self.resident_load_mib=6584.;self.pool=NS(result=lambda:dict(pool_reserved_high_mib=7200.))
        def close(self):events.append('closed')
    def run(owner,ids,c,deadline,monitor,progress):
        progress.update(completed_tokens=512,completed_chunks=1)
        if error:raise error
        progress['completed_tokens']=c['S']
        return dict(prefill_s=400.,cache_shape_verified=True,**progress)
    monkeypatch.setattr(base,'Model',Owner);monkeypatch.setattr(model,'ResidentPeak',Monitor)
    monkeypatch.setattr(model,'run_prefill',run)
    return events


def test_a7_registration_grid_rails_anchors_and_preservation():
    before=common.preserved(); assert len(before['receipt_sha256'])==127
    assert len(before['source_sha256'])==63 and len(before['amendment_sha256'])==20
    reg=common.registered(); cs=common.cells(); assert len(cs)==21
    assert [(c['arm'],c['S']) for c in cs]==[(arm,S) for arm in 'ABC' for S in common.SIZES]
    seen=[]
    for c in cs:
        assert c['kind']=='ceiling_long' and c['worker_s']==1500 and c['outer_s']==1560
        assert c['depends']==seen[-1:]; seen.append(c['id'])
        anchor=reg['anchors'][c['arm']];j=common.read(R/anchor['path'])
        assert common.sha(R/anchor['path'])==anchor['sha256']
        assert anchor['prefill_s']==j['result']['prefill_s']
        assert c['estimate_worker_s']==anchor['load_s']+anchor['prefill_s']*(c['S']/8192)**2
    assert len(common.tokens())>=131072
    assert reg['protocol']['C_delta']==3 and len(reg['predictions']['lead'])==len(reg['predictions']['seat'])==3
    for change in ({'kind':'ceiling'},{'worker_s':285},{'outer_s':1600},{'S':8192}):
        with pytest.raises(common.Red,match='UNREGISTERED'):
            common.valid_cell(dict(cs[0],**change))


def test_a7_pool_on_before_load_and_june_flags(monkeypatch):
    events=[];original=lambda *a:None
    tc=NS(set_alloc_pooling=lambda v:events.append(('pool',v)),no_grad=nullcontext,
          synchronize=lambda:None,apa_selective_attention=original,_C=NS())
    layers=[NS(mixer=NS(is_global=i%6==5,head_dim=512,kv_heads=1)) for i in range(48)]
    def load(*a,**kw):events.append(('load',kw));return NS(layers=layers),{'loaded':'QAT q4_0 exact (symmetric-8 g32)'}
    gemma=NS(__file__='/mnt/ForgeRealm/GraftRepository/core/gemma4_tc.py',
             Gemma4AttentionTC=type('Attn',(),{'__call__':original,'KV_STORE_HOOK':None}),
             KVRing=NS(),Gemma4_TC=NS(from_pretrained=load))
    mistral=NS(QuantLinearTC=NS(),RMSNormTC=NS(),F=NS(),BlockTC=NS(COMPUTE_DTYPE='bfloat16'))
    monkeypatch.setitem(sys.modules,'core',NS(gemma4_tc=gemma,mistral7b_tc=mistral))
    monkeypatch.setattr(base,'load_runtime',lambda:tc);monkeypatch.setattr(base,'verify_weight',lambda:None)
    monkeypatch.setattr(base,'resident',lambda:6584.);monkeypatch.setattr(base,'PoolPeak',lambda:NS())
    with monkeypatch.context() as env:
        # Base Model deliberately rewrites its experiment flags.
        saved=dict(os.environ)
        try:
            owner=base.Model(cell('B'),capture=False,observe=False)
            assert events[0]==('pool',True) and events[1][0]=='load'
            assert all(x.mixer.apa_min_context==0 and x.mixer.bulk_bits==4 and x.mixer.refine_percentile==.15 for x in layers)
            assert gemma.KVRing.QUANT_V is False and gemma.KVRing.QUANT_KV4 is False
            assert tc.apa_selective_attention is original
            owner.close()
        finally:
            os.environ.clear();os.environ.update(saved)
