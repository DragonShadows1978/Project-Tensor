"""Historical pytest cases."""

from pathlib import Path
import runpy
import sys

_origin = Path(__file__).resolve().parents[3] / 'tensor_cuda/tests/test_apa_sp4g_a5.py'
sys.path.insert(0, str(_origin.parent))
globals().update({name: value for name, value in runpy.run_path(str(_origin)).items()
                  if not name.startswith(("__", "test_"))})


def test_a5_completed_RED_accepted_without_waiving_gate():
    j,ref=completed_fixture()
    assert validate(j,ref)['status']=='RED'
    assert not common.a4.exactness(j['result'])
    assert common.completed_d32()['status']=='RED'
    with pytest.raises(common.Red,match='STALE_OR_RED'):
        common.require_a4(registry.GATE)
