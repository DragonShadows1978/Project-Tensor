"""Historical pytest cases."""

from pathlib import Path
import runpy
import sys

_origin = Path(__file__).resolve().parents[2] / 'tensor_cuda/tests/test_apa_sp3_a6.py'
sys.path.insert(0, str(_origin.parent))
globals().update({name: value for name, value in runpy.run_path(str(_origin)).items()
                  if not name.startswith(("__", "test_"))})


def test_a6_bridge_all_old_kinds_future_edits_and_receipt_bytes():
    before=common.read(common.ART/'a6_before.json');m=provenance.bridge()
    for kind,paths in before['closures'].items():
        old={p:before['files'].get(p,common.sha(ROOT/p)) for p in paths}
        j=dict(cell=dict(kind=kind),registration_sha256=common.REG_SHA,fingerprint=old,
               fingerprint_schema='apa_sp3_per_kind_v1',fingerprint_amendment_sha256=before['effective_a5_sha256'])
        assert provenance.compatible(j,amendment=m),kind
        now=provenance.current_fingerprint(j['cell'])
        now['scripts/apa_sp3_gpu.py']='unreviewed'
        assert not provenance.compatible(j,current=now,amendment=m)
    assert all(common.sha(ROOT/p)==h for p,h in before['receipts'].items())
    common.verify_sources()
    assert common.sha(ROOT/'scripts/apa_sp3_model.py')==before['files']['scripts/apa_sp3_model.py']
    assert common.sha(ROOT/'scripts/apa_sp3_a5_decode.py')==before['files']['scripts/apa_sp3_a5_decode.py']
