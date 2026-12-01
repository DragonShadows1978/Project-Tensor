"""Historical pytest cases from tensor_cuda/tests/test_apa_sp3_a6.py at 7a21f68e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tensor_cuda/tests'))
import copy
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import apa_sp3_common as common
import apa_sp3_gpu as driver
import apa_sp3_a6_registry as registry
import apa_sp3_a6_decode as clean
import apa_sp3_a6_report as report
import apa_sp3_a4_provenance as provenance


def cell(name='decode_clean_b4_A_2048'):
    return copy.deepcopy(next(c for c in registry.manifest()['cells'] if c['id']==name))


def fixture(monkeypatch,tmp_path,name='decode_clean_b4_A_2048'):
    c=cell(name);events=[];state=NS(pool=None)
    class Attention:
        def __call__(self,*a,**k):return None
    original=Attention.__call__
    class Logits:
        shape=[1,1,73448]
        def float(self):events.append(('full_float',));return self
        def numpy(self):events.append(('full_copy',));return np.ones((1,1,73448),np.float32)
    def cache(n):return [(NS(shape=[1,n,256]),NS(shape=[1,1,n,32])) for _ in range(62)]
    class Engine:
        def __init__(self):self.layers=[NS(self_attn=Attention()) for _ in range(62)]
        def extend_rope(self,n):assert n==2080
        def __call__(self,ids,**kw):
            assert state.pool is True
            assert base.QuantLinearTC.FUSED_DECODE is c['config']['fused_decode']
            assert base.RMSNormTC.USE_FUSED is c['config']['fused_rms_norm']
            assert base.F.USE_FUSED_SOFTMAX is c['config']['fused_softmax']
            if c['kind']=='decode_clean':
                assert Attention.__call__ is original
                assert base._cublas_blend_attention is blend
            if c['config']['attention_wrapper']:
                self.layers[0].self_attn()
            events.append(('forward',ids.copy(),kw))
            pos=kw.get('position_offset',0)
            return Logits(),cache(pos+ids.shape[1])
    def load(snapshot):
        events.append(('load',state.pool))
        assert state.pool is c['config']['pool_before_load']
        return Engine(),dict(weight_bits=4)
    def pooling(value):state.pool=value;events.append(('pool',value))
    def scalar(lg):
        events.append(('argmax',))
        return NS(numpy=lambda:np.array([[7]],dtype=np.int64))
    blend=lambda *a:None
    selective=lambda *a:None
    native=lambda *a:events.append(('native',a)) or 'SP'
    tc=NS(set_alloc_pooling=pooling,no_grad=nullcontext,synchronize=lambda:None,
          argmax_last_axis=scalar,apa_selective_attention=selective,
          _C=NS(apa_selective_attention_sp=native))
    mini=NS(MLAAttentionTC=Attention,MiniCPM3_TC=NS(from_pretrained=load))
    base=NS(QuantLinearTC=NS(),RMSNormTC=NS(),F=NS(),BlockTC=NS(COMPUTE_DTYPE='bfloat16'),
            LinearTC=NS(DTYPE='bfloat16'),GROUP_SIZE=128,_cublas_blend_attention=blend)
    class Peak:
        def reset(self):events.append(('peak_reset',))
        def result(self):return dict(pool_reserved_peak_mib=12.,pool_used_peak_mib=10.,peak_resident_mib=12.)
    monkeypatch.setattr(clean,'check_interposer',lambda enabled:dict(loaded=enabled))
    monkeypatch.setattr(clean,'verify_weight_stat',lambda:None)
    monkeypatch.setattr(clean,'load_runtime',lambda:tc)
    monkeypatch.setattr(clean,'load_adapter',lambda tc:(mini,base))
    monkeypatch.setattr(clean,'PoolPeak',Peak)
    monkeypatch.setattr(clean,'protocol',lambda:({},np.arange(2080,dtype='<i8')%73448))
    monkeypatch.setattr(clean,'require_pass',lambda n:dict(result=dict(delta=.25)))
    monkeypatch.setattr(clean,'ART',tmp_path)
    return c,events,tc,mini,base,original


def planning_fixture(monkeypatch,tmp_path,estimate):
    c=cell('decode_clean_b4_B_32768');source=cell('decode_clean_b4_B_8192')
    r=dict(fit=True,steps=32,bits=4,arm='B',S=8192,config=source['config'],feeding='teacher_forced',
           setup_s=10.,prefill_s=10.,warmup_s=1.,decode_work_s=(estimate-189.)/4)
    path=tmp_path/'source.json';path.write_text('fixture')
    monkeypatch.setattr(clean,'require_pass',lambda n:dict(cell=source,result=r))
    monkeypatch.setattr(clean,'job_path',lambda n:path)
    monkeypatch.setattr(clean,'ART',tmp_path)
    return c,r,path


def measured(name,speed):
    c=cell(name)
    return dict(cell=c,status='PASS',result=dict(fit=True,steps=32,config=c['config'],feeding=c['feeding'],
                bits=c['bits'],arm=c['arm'],S=c['S'],tokens_s=speed,ms_token=1000/speed))


def test_a6_bridge_all_old_kinds_future_edits_and_receipt_bytes():
    before=common.read(common.ART/'a6_before.json');m=provenance.bridge()
    for kind,paths in before['closures'].items():
        old={p:before['files'].get(p,common.sha(ROOT/p)) for p in paths}
        j=dict(cell=dict(kind=kind),registration_sha256=common.REG_SHA,fingerprint=old,
               fingerprint_schema='apa_sp3_per_kind_v1',fingerprint_amendment_sha256=before['effective_a5_sha256'])
        assert provenance.compatible(j,amendment=m),kind
        now=provenance.current_fingerprint(j['cell'])
        now['scripts/apa_sp3_gpu.py']='unreviewed'
        assert not provenance.compatible(j,current=now,amendment=m)
    assert all(common.sha(ROOT/p)==h for p,h in before['receipts'].items())
    common.verify_sources()
    assert common.sha(ROOT/'scripts/apa_sp3_model.py')==before['files']['scripts/apa_sp3_model.py']
    assert common.sha(ROOT/'scripts/apa_sp3_a5_decode.py')==before['files']['scripts/apa_sp3_a5_decode.py']
