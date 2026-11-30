"""Historical pytest cases."""

from pathlib import Path
import runpy
import sys

_origin = Path(__file__).resolve().parents[3] / 'tensor_cuda/tests/test_apa_sp4g_a4.py'
sys.path.insert(0, str(_origin.parent))
globals().update({name: value for name, value in runpy.run_path(str(_origin)).items()
                  if not name.startswith(("__", "test_"))})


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
