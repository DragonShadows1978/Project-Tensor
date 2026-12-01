"""Historical pytest cases from tensor_cuda/tests/test_apa_sp3_a5.py at 7a21f68e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tensor_cuda/tests'))
import copy
import ctypes
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts'))
import apa_sp3_common as common
import apa_sp3_gpu as driver
import apa_sp3_a4_provenance as provenance
import apa_sp3_a5_registry as registry
import apa_sp3_a5_decode as pool
import apa_sp3_a5_report as report
import apa_sp3_model as model_module


def worker_fixture(monkeypatch, tmp_path, *, short=False):
    cell = next(c for c in driver.cells() if c['id']=='decode_pool_b4_C_2048')
    events = []
    tc = SimpleNamespace(state=None, synchronize=lambda:None)
    def enable(value):
        events.append(('pool', value))
        tc.state=value
    tc.set_alloc_pooling=enable
    from contextlib import nullcontext
    tc.no_grad=nullcontext
    class Peak:
        def reset(self):
            assert tc.state is True
        def result(self):
            return dict(peak_resident_mib=4.,pool_reserved_peak_mib=4.,pool_used_peak_mib=3.,
                        peak_status='POOL ONLY',peak_source='test counter')
    class Logits:
        def float(self):return self
        def numpy(self):return np.ones((1,1,4))
    class Engine:
        def extend_rope(self,n):
            assert n==2080 and tc.state is True
        def __call__(self, ids, **kw):
            # Load-bearing pin INSIDE the worker's actual Model.decode loop:
            # pool must be True for cache prefill and EVERY measured token.
            assert tc.state is True
            events.append(('forward', ids.copy(), kw))
            return Logits(), 'cache'
    class Model(model_module.Model):
        def __init__(self):
            self.tc=tc
            tc.set_alloc_pooling(False)  # replicate existing raw-load constructor
            self.model=Engine()
            self.peak=Peak()
        def set(self, arm, bits, delta):
            assert tc.state is True
            assert (arm,bits,delta)==('C',4,2.)
        def decode(self,*args):
            result=super().decode(*args)
            if short:
                result['steps']=31
                result['seconds_per_step']=result['seconds_per_step'][:31]
            return result
    def guard(model,ids):
        assert model.tc.state is True
        events.append(('guard',True))
        return {'test':'same-worker controls saw pool ON'}
    monkeypatch.setenv('APA_SP3_LEASE','1')
    monkeypatch.setattr(model_module,'Model',Model)
    monkeypatch.setattr(pool,'PoolPeak',Peak)
    monkeypatch.setattr(pool,'ART',tmp_path)
    monkeypatch.setattr(driver,'ART',tmp_path)
    monkeypatch.setattr(common,'ART',tmp_path)
    (tmp_path/'protocol_amendment.json').write_text('{}')
    monkeypatch.setattr(common,'protocol',lambda:({},np.arange(2080,dtype=np.int64)))
    monkeypatch.setattr(pool,'require_pass',lambda id:dict(result=dict(delta=2.)))
    monkeypatch.setattr(driver,'g0_guard',guard)
    monkeypatch.setattr(driver,'verify_sources',lambda:None)
    monkeypatch.setattr(driver,'cells',lambda:[cell])
    monkeypatch.setattr(common,'job_path',lambda id:tmp_path/(id+'.json'))
    monkeypatch.setattr(common,'cell_fingerprint',lambda c:dict(test='fingerprint'))
    monkeypatch.setattr(provenance,'bridge',lambda:dict(effective_sha256='test-bridge'))
    return cell,events


def planning_fixture(monkeypatch,tmp_path,estimate):
    cell=next(c for c in driver.cells() if c['id']=='decode_pool_b4_B_32768')
    path=tmp_path/'source.json'
    path.write_text('measured source fixture')
    receipt=dict(cell=dict(kind='decode_pool'),result=dict(alloc_pooling=True,steps=32,
                 bits=4,arm='B',S=8192,fit=True,setup_s=10.,guard_s=5.,
                 prefill_s=10.,decode_work_s=(estimate-190.)/4))
    monkeypatch.setattr(pool,'require_pass',lambda id:receipt)
    monkeypatch.setattr(pool,'job_path',lambda id:path)
    monkeypatch.setattr(pool,'ART',tmp_path)
    return cell,receipt,path


def test_a5_bridge_accepts_every_a4_kind_and_rejects_future_edit():
    before=common.read(common.ART/'a5_before.json')
    amendment=provenance.bridge()
    for kind,paths in before['closures'].items():
        old={p:before['files'].get(p,common.sha(ROOT/p)) for p in paths}
        receipt=dict(cell=dict(kind=kind),registration_sha256=common.REG_SHA,
                     fingerprint=old,fingerprint_schema='apa_sp3_per_kind_v1',
                     fingerprint_amendment_sha256=before['effective_a4_sha256'])
        now=provenance.current_fingerprint(receipt['cell'])
        assert provenance.compatible(receipt,current=now,amendment=amendment),kind
        bad=dict(now)
        bad['scripts/apa_sp3_gpu.py']='unreviewed-future-source'
        assert not provenance.compatible(receipt,current=bad,amendment=amendment)
        wrong=dict(receipt,fingerprint_amendment_sha256='unknown-bridge')
        assert not provenance.compatible(wrong,current=now,amendment=amendment)
    pool_closure=provenance.closure(dict(kind='decode_pool'))
    assert 'scripts/apa_sp3_model.py' in pool_closure and 'scripts/apa_sp3_a5_decode.py' in pool_closure
    assert all(common.sha(ROOT/p)==v for p,v in before['receipts'].items())


def test_a5_new_receipt_rejects_changed_closure():
    cell=dict(kind='decode_pool')
    now=provenance.current_fingerprint(cell)
    m=provenance.bridge()
    r=dict(cell=cell,registration_sha256=common.REG_SHA,fingerprint=now,
           fingerprint_schema='apa_sp3_per_kind_v1',fingerprint_amendment_sha256=m['effective_sha256'])
    assert provenance.compatible(r,current=now,amendment=m)
    assert not provenance.compatible(r,current=dict(now,**{'scripts/apa_sp3_a5_decode.py':'changed'}),amendment=m)
