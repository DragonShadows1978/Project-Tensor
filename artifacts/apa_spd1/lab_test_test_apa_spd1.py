"""Historical pytest cases."""

from pathlib import Path
import runpy
import sys

_origin = Path(__file__).resolve().parents[2] / 'tensor_cuda/tests/test_apa_spd1.py'
sys.path.insert(0, str(_origin.parent))
globals().update({name: value for name, value in runpy.run_path(str(_origin)).items()
                  if not name.startswith(("__", "test_"))})


def test_grid_and_frozen_registration():
    reg = common.registration()
    previous = json.loads((ROOT / 'artifacts/apa_sp1/registration.json').read_text())
    assert len(reg['shapes']) == 50
    assert len({s['id'] for s in reg['shapes']}) == 50
    for now, old in zip(reg['shapes'], previous['shapes']):
        assert {k: now[k] for k in old} == old
    extras = reg['shapes'][48:]
    assert {s['S'] for s in extras} == {8192, 32768}
    assert all((s['B'], s['H'], s['KVH'], s['L'], s['D'], s['causal']) == (1,16,4,512,128,True) for s in extras)
    cal = json.loads((ROOT / 'artifacts/apa_sp1/calibration.json').read_text())['geometries']
    assert all(s['delta'] == cal[s['delta_source']]['delta'] for s in reg['shapes'])
