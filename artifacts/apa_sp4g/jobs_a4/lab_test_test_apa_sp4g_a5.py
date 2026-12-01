"""Historical pytest cases from tensor_cuda/tests/test_apa_sp4g_a5.py at 7a21f68e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'tensor_cuda/tests'))
import copy, importlib.util, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import nullcontext
import numpy as np
import pytest
R = Path(__file__).resolve().parents[3]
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


def completed_fixture():
    j=common.read(common.path_a4(registry.GATE))
    ref=common.read(common.path_a4('diag_a2_fp32_A_2048_w0'))['result']
    return j,ref


def validate(j,ref):
    original,_=completed_fixture()
    return common.validate_completed_d32(j,original['cell'],original['fingerprint'],original['dependencies'],ref)


def test_a5_completed_RED_accepted_without_waiving_gate():
    j,ref=completed_fixture()
    assert validate(j,ref)['status']=='RED'
    assert not common.a4.exactness(j['result'])
    assert common.completed_d32()['status']=='RED'
    with pytest.raises(common.Red,match='STALE_OR_RED'):
        common.require_a4(registry.GATE)
