"""Historical pytest cases from tensor_cuda/tests/test_apa_sp4g.py at 7a21f68e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tensor_cuda/tests'))
import ast,ctypes,hashlib,importlib.util,json,os,re,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
R=Path(__file__).resolve().parents[3];sys.path.insert(0,str(R/'scripts'))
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


def test_kernel_bridge_exact_endpoint_and_unknown_changes_rejected():
    import apa_sp4g_a1_provenance as provenance
    j=common.read(common.A/'jobs/kernel512.json');m=provenance.bridge()
    now=common.fingerprint(j['cell'])
    assert provenance.legacy_compatible(j,current=now,amendment=m)
    assert common.require_pass('kernel512')==j
    for path in now:
        assert not provenance.legacy_compatible(j,current=dict(now,**{path:'unknown'}),amendment=m)
    assert not provenance.legacy_compatible(dict(j,status='RED'),current=now,amendment=m)
    assert not provenance.legacy_compatible(dict(j,cell=dict(j['cell'],worker_s=999)),current=now,amendment=m)
