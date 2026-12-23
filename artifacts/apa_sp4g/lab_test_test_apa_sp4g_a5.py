"""Historical pytest case from tensor_cuda/tests/test_apa_sp4g_a5.py at 6010c96e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tensor_cuda/tests'))
import copy, importlib.util, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import nullcontext
import numpy as np
import pytest
R = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'scripts'))
import apa_sp4g_a5_common as common
import apa_sp4g_a5_model as model
import apa_sp4g_a5_gpu as gpu
import apa_sp4g_a5_registry as registry
from apa_sp4g_model import Model, scoring_blocks
from apa_sp4g_a3_math import dense
from test_apa_sp4g_a3 import T

if os.environ.get('APA_SP4G_A5_MUTANT'):
    name,path = os.environ['APA_SP4G_A5_MUTANT'].split(':',1)
    spec = importlib.util.spec_from_file_location('a5_mutant',path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    globals()[name] = module


def test_a5_propagation_ungated_and_registration_preserved():
    before=common.preserved()
    assert len(before['receipt_sha256'])>=76
    cs=registry.by_id()
    for arm in 'AD':
        c=cs[f'diag_a4_propagation_{arm}_2048_w0']
        assert c['depends']==['diag_a2_fp32_A_2048_w0',registry.COMPLETED]
        for n in c['depends']:
            assert common.require_a5(n)['status'] in ('PASS','RED')
        assert not set(registry.CALLS)&set(c['depends'])
    assert cs['diag_a4_propagation_2048_w0']['depends']==[
        'diag_a4_propagation_A_2048_w0','diag_a4_propagation_D_2048_w0']
    assert common.path_a5(registry.GATE)!=common.path_a4(registry.GATE)
    assert len(cs)==7 and all(c['worker_s']==285 for c in cs.values())
    assert common.sha(registry.REGISTRATION)==registry.REGISTRATION_SHA
