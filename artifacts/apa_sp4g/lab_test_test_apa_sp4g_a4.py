"""Historical pytest case from tensor_cuda/tests/test_apa_sp4g_a4.py at 6010c96e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tensor_cuda/tests'))
import importlib.util,os,sys,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'scripts'))
import apa_sp4g_a4_model as model
import apa_sp4g_a4_common as common
import apa_sp4g_a4_gpu as gpu
import apa_sp4g_a4_registry as registry
if os.environ.get('APA_SP4G_A4_MUTANT'):
    name,path=os.environ['APA_SP4G_A4_MUTANT'].split(':',1)
    spec=importlib.util.spec_from_file_location('a4_mutant',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);globals()[name]=module


def test_a4_registration_preservation_and_transitive_gate():
    before=common.preserved();assert len(before['receipt_sha256'])>=75
    cs=registry.cells();seen=set();ancestors={}
    for c in cs:
        assert c['id'] not in seen and c['worker_s']==285 and c['S']<=8192
        assert all(d in seen or d not in registry.by_id() for d in c['depends'])
        ancestors[c['id']]=set(c['depends']).union(*(ancestors.get(d,set()) for d in c['depends']))
        if c['id']!=registry.GATE:assert registry.GATE in ancestors[c['id']]
        seen.add(c['id'])
    assert len([c for c in cs if c['kind']=='margin'])==16
    assert len([c for c in cs if c['kind']=='trial'])==12
    assert len([c for c in cs if c['kind']=='decode'])==2
    assert len([c for c in cs if c['kind']=='precision'])==5
    assert all(c['capture_cell'] in c['depends'] for c in cs if c['kind']=='margin')
    for name in ('ppl_capture_B_2048_w0','ppl_capture_B_8192_w0','diag_a2_fp32_A_2048_w0'):
        assert common.require_a4(name)['status']=='PASS'
