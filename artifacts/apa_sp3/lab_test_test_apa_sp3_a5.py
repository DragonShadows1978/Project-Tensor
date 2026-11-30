"""Historical pytest cases."""

from pathlib import Path
import runpy
import sys

_origin = Path(__file__).resolve().parents[2] / 'tensor_cuda/tests/test_apa_sp3_a5.py'
sys.path.insert(0, str(_origin.parent))
globals().update({name: value for name, value in runpy.run_path(str(_origin)).items()
                  if not name.startswith(("__", "test_"))})


def test_a5_bridge_accepts_every_a4_kind_and_rejects_future_edit():
    before=common.read(common.ART/'a5_before.json')
    amendment=provenance.bridge()
    for kind,paths in before['closures'].items():
        old={p:before['files'].get(p,common.sha(ROOT/p)) for p in paths}
        receipt=dict(cell=dict(kind=kind),registration_sha256=common.REG_SHA,
                     fingerprint=old,fingerprint_schema='apa_sp3_per_kind_v1',
                     fingerprint_amendment_sha256=before['effective_a4_sha256'])
        now=provenance.current_fingerprint(receipt['cell'])
        assert provenance.compatible(receipt,current=now,amendment=amendment),kind
        bad=dict(now)
        bad['scripts/apa_sp3_gpu.py']='unreviewed-future-source'
        assert not provenance.compatible(receipt,current=bad,amendment=amendment)
        wrong=dict(receipt,fingerprint_amendment_sha256='unknown-bridge')
        assert not provenance.compatible(wrong,current=now,amendment=amendment)
    pool_closure=provenance.closure(dict(kind='decode_pool'))
    assert 'scripts/apa_sp3_model.py' in pool_closure and 'scripts/apa_sp3_a5_decode.py' in pool_closure
    assert all(common.sha(ROOT/p)==v for p,v in before['receipts'].items())


def test_a5_new_receipt_rejects_changed_closure():
    cell=dict(kind='decode_pool')
    now=provenance.current_fingerprint(cell)
    m=provenance.bridge()
    r=dict(cell=cell,registration_sha256=common.REG_SHA,fingerprint=now,
           fingerprint_schema='apa_sp3_per_kind_v1',fingerprint_amendment_sha256=m['effective_sha256'])
    assert provenance.compatible(r,current=now,amendment=m)
    assert not provenance.compatible(r,current=dict(now,**{'scripts/apa_sp3_a5_decode.py':'changed'}),amendment=m)
