"""Historical pytest case from tensor_cuda/tests/test_apa_sp4g_a3.py at 6010c96e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tensor_cuda/tests'))
import importlib.util,json,os,sys
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
import numpy as np
import pytest
R = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'scripts'))
import apa_sp4g_a3_math as math3
import apa_sp4g_a3_model as model
import apa_sp4g_a3_sweep as sweep
import apa_sp4g_a3_common as common
import apa_sp4g_a3_registry as registry
import apa_sp4g_a3_gpu as gpu
if os.environ.get('APA_SP4G_A3_MUTANT'):
    name,path = os.environ['APA_SP4G_A3_MUTANT'].split(':',1)
    spec = importlib.util.spec_from_file_location('a3_mutant',path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    globals()[name] = module


def test_a3_registration_preservation_and_real_prefix_geometry():
    before = common.preserved()
    assert len(before['receipt_sha256']) > 50
    assert common.sha(registry.REGISTRATION) == registry.REGISTRATION_SHA
    cs = registry.cells()
    assert [c['id'] for c in cs] == ['diag_a3_call_l05_c0','diag_a3_call_l05_c1','diag_a3_sweep_l05']
    assert [(c['L'],c['S_all'],c['position_offset']) for c in cs[:2]] == [(512,512,0),(511,1023,512)]
    assert all(c['worker_s']==285 and c['S']==2048 for c in cs)
    assert cs[2]['depends'] == [c['id'] for c in cs[:2]]
    assert all(c['kind'] in ('call','sweep') for c in cs)
    reg = common.read(registry.REGISTRATION)
    assert reg['thresholds']['ppl_abs']==.005
    assert reg['thresholds']['fp32_max_abs']==math3.MAX_ABS
    assert reg['thresholds']['fp32_relative_frobenius']==math3.REL_FROB
