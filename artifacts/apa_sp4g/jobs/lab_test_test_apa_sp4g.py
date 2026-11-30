"""Historical pytest cases."""

from pathlib import Path
import runpy
import sys

_origin = Path(__file__).resolve().parents[3] / 'tensor_cuda/tests/test_apa_sp4g.py'
sys.path.insert(0, str(_origin.parent))
globals().update({name: value for name, value in runpy.run_path(str(_origin)).items()
                  if not name.startswith(("__", "test_"))})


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
