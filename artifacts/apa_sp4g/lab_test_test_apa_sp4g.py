"""Historical pytest cases from tensor_cuda/tests/test_apa_sp4g.py at 7a21f68e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tensor_cuda/tests'))
import ast,ctypes,hashlib,importlib.util,json,os,re,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'scripts'))
import apa_sp4g_common as common
import apa_sp4g_registry as registry
import apa_sp4g_model as model
import apa_sp4g_metrics as metrics
import apa_sp4g_gpu as gpu
import apa_sp4g_a1_provenance as provenance
import apa_sp1_reference as ref
import apa_sp1_1_reference as split
if os.environ.get('APA_SP4G_MUTANT'):
    name,path=os.environ['APA_SP4G_MUTANT'].split(':',1)
    spec=importlib.util.spec_from_file_location('apa_sp4g_mutant',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    globals()[name]=module


def receipt_fixture(monkeypatch,tmp_path):
    c=dict(id='test',kind='kernel',depends=[])
    monkeypatch.setattr(registry,'by_id',lambda:{'test':c})
    monkeypatch.setattr(common,'job_path',lambda n:tmp_path/(n+'.json'))
    monkeypatch.setattr(common,'fingerprint',lambda c:{'code':'live'})
    j=dict(cell=c,status='PASS',registration_sha256=common.REG_SHA,fingerprint={'code':'live'},dependencies={},result={})
    return c,j,tmp_path/'test.json'


def test_registration_and_all_preexisting_source_bytes_pinned():
    r=common.verify_sources();assert common.sha(common.A/'registration.json')==common.REG_SHA
    assert r['parent_registrations']['artifacts/apa_sp3/registration.json']==common.sha(R/'artifacts/apa_sp3/registration.json')
    p=Path('/mnt/ForgeRealm/Project-Tensor-wt-apa-sp2/artifacts/apa_sp2/registration.json')
    assert common.sha(p)==r['parent_registrations'][str(p)]
    assert r['safety']['worker_term_s']+r['safety']['own_child_grace_s']<=290


def test_adapter_live_threshold_same_tensor_callsite_and_incremental_kq():
    s=Path('/mnt/ForgeRealm/GraftRepository/core/gemma4_tc.py').read_text();tree=ast.parse(s)
    klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Gemma4AttentionTC')
    call=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=='__call__')
    fused=[n for n in ast.walk(call) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='apa_selective_attention']
    assert len(fused)==2
    assert [[ast.unparse(a) for a in n.args[:4]] for n in sorted(fused,key=lambda n:n.lineno)]==[['q','kk','kq','vv'],['q','k','kq','v']]
    assert s.count('and S_all > self.apa_min_context)')==2
    assert 'self.apa_min_context = 2048' in s and 'self.kq_count = self.count' in s
    assert 'for s0 in range(self.kq_count, self.count, CHUNK)' in s
    assert model.ENV['GEMMA4_APA_INT4']=='0' and model.ENV['GEMMA4_APA_GEMM']=='0'


def test_live_gemma_kq_cache_only_quantizes_new_rows(monkeypatch):
    from contextlib import nullcontext
    common.load_runtime();sys.path.insert(0,'/mnt/ForgeRealm/GraftRepository')
    from core import gemma4_tc as g
    class Tensor:
        shape=(1,1,4096,512)
        def slice(self,axis,lo,n):return ('view',lo,n)
    c=g.KVRing.__new__(g.KVRing);c.count=2048;c.kq_count=0;c.kqb=None;c.kb=Tensor();c.q4=False;c.cap=4096
    monkeypatch.setattr(g,'_zeros',lambda *shape:Tensor())
    monkeypatch.setattr(g,'tc',SimpleNamespace(no_grad=nullcontext,write_rows=lambda *args:None,empty_cache=lambda:None))
    monkeypatch.setattr(g.KVRing,'_k_get',lambda self,lo,n:(lo,n))
    calls=[]
    def quant(x):calls.append(x);return x
    assert c.quantized_keys(quant)==('view',0,2048)
    assert calls==[(0,512),(512,512),(1024,512),(1536,512)]
    c.count+=1;calls.clear();c.quantized_keys(quant)
    assert calls==[(2048,1)] and c.kq_count==2049
    calls.clear();c.quantized_keys(quant);assert calls==[]
