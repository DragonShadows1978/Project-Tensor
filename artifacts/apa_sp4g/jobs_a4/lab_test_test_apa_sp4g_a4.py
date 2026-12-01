"""Historical pytest cases from tensor_cuda/tests/test_apa_sp4g_a4.py at 7a21f68e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tensor_cuda/tests'))
import importlib.util,os,sys,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
R=Path(__file__).resolve().parents[3];sys.path.insert(0,str(R/'scripts'))
import apa_sp4g_a4_model as model
import apa_sp4g_a4_common as common
import apa_sp4g_a4_gpu as gpu
import apa_sp4g_a4_registry as registry
if os.environ.get('APA_SP4G_A4_MUTANT'):
    name,path=os.environ['APA_SP4G_A4_MUTANT'].split(':',1)
    spec=importlib.util.spec_from_file_location('a4_mutant',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);globals()[name]=module


class T:
    def __init__(self,value=0.,dtype='bfloat16',shape=(1,16,2,512),broken=False):
        self.value=value;self.dtype=dtype;self.shape=shape;self.broken=broken
    def astype(self,dtype):return self if self.broken else T(self.value,dtype,self.shape)
    def float(self):return self.astype('float32')
    def reshape(self,shape):return T(self.value,self.dtype,tuple(shape))
    def numpy(self):return np.full(self.shape,self.value,np.float32)


def fixture_tc(bad_output=False):
    seen=[]
    def sp(*args):
        seen.append(args)
        return T(3.,'bfloat16' if bad_output else 'float32')
    def mm(a,b,alpha=1.,trans_b=False):
        shape=tuple(a.shape[:-1])+(b.shape[-2] if trans_b else b.shape[-1],)
        return T(7.,a.dtype,shape)
    return SimpleNamespace(_C=SimpleNamespace(apa_selective_attention_sp=sp),matmul=mm,causal_softmax=lambda x:x),seen


def tensors():return [T(1.),T(2.,shape=(1,1,3,512)),T(4.,shape=(1,1,3,512)),T(8.,shape=(1,1,3,512))]


def pin_records(S=2048):
    chunks=[(0,512),(512,511)]+[(1023+64*i,64) for i in range(16)]
    return [dict(layer=l,lo=lo,n=n,S_all=lo+n,source={k:'bfloat16' for k in ('q','k','kq','v')},
        native_inputs={k:'float32' for k in ('q','k','kq','v')},native_output={'out':'float32'},
        returned={'out':'bfloat16'},implementation='SP') for lo,n in chunks for l in model.LAYERS]


def test_a4_calibration_uses_actual_ppl_fraction_receipt(monkeypatch):
    # SP4G A2 (2026): real PPL receipt schema differs from old prefill capture.
    # Trial carry lets this exercise execution without loading a GPU model.
    b=common.require_a4('ppl_capture_B_2048_w0')
    assert 'fraction' not in b['result']
    target=b['result']['global_fraction']['fraction']
    trial=dict(result=dict(fraction=target,delta=4.,global_fraction=dict(fraction=target)))
    monkeypatch.setattr(gpu,'require_a4',lambda n:b if n=='ppl_capture_B_2048_w0' else trial)
    r=gpu.execute(registry.by_id()['trial_a4_01'])
    assert r['fraction']==target and r['delta']==4. and r['no_model_execution']
    r=gpu.execute(registry.by_id()['freeze_a4'])
    assert r['target']==target and r['match_abs']==0 and r['delta']==4.
