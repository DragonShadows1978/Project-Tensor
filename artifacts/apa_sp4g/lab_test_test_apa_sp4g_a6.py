"""Historical pytest case from tensor_cuda/tests/test_apa_sp4g_a6.py at 6010c96e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tensor_cuda/tests'))
import copy, importlib.util, json, os, sys, time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R/'scripts'))
import apa_sp4g_a6_common as common
import apa_sp4g_a6_model as model
import apa_sp4g_a6_gpu as gpu
import apa_sp4g_a6_registry as registry
import apa_sp4g_a6_report as report
from test_apa_sp4g_a4 import T, fixture_tc, tensors, pin_records

if os.environ.get('APA_SP4G_A6_MUTANT'):
    name, path = os.environ['APA_SP4G_A6_MUTANT'].split(':', 1)
    spec = importlib.util.spec_from_file_location('a6_mutant', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    globals()[name] = module


def test_a6_registration_preserved_and_literal_bound_failures_reported():
    before = common.preserved()
    assert len(before['receipt_sha256']) >= 82
    reg = common.read(registry.REGISTRATION)
    assert common.sha(registry.REGISTRATION) == registry.REGISTRATION_SHA
    assert reg['original_registration_sha256'] == common.REG_SHA
    assert reg['exactness']['lead_verdict'] == 'PASS'
    assert reg['exactness']['literal_bounds_verdict'] == 'RED'
    rows = reg['exactness']['per_call']
    assert len(rows) == 5
    assert [r['literal_bounds_pass'] for r in rows] == [True, False, True, False, True]
    for r in rows:
        assert common.sha(R/r['path']) == r['sha256']
        raw = common.read(R/r['path'])['result']['comparisons']['SP_vs_A_fp32']
        assert (r['max_abs'], r['relative_frobenius']) == (raw['max_abs'], raw['relative_frobenius'])
    assert reg['noise_floor']['measured_absolute_ppl'] == pytest.approx(2.5593081470667265)
    assert reg['noise_floor']['historical_gate']['tolerance'] == .005
    assert not common.a5.a4.exactness(common.a5.completed_d32()['result'])
