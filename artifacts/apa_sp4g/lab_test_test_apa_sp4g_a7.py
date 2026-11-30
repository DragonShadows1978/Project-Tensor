"""Historical pytest cases."""

from pathlib import Path
import runpy
import sys

_origin = Path(__file__).resolve().parents[2] / 'tensor_cuda/tests/test_apa_sp4g_a7.py'
sys.path.insert(0, str(_origin.parent))
globals().update({name: value for name, value in runpy.run_path(str(_origin)).items()
                  if not name.startswith(("__", "test_"))})


def test_a7_registration_grid_rails_anchors_and_preservation():
    before=common.preserved(); assert len(before['receipt_sha256'])==127
    assert len(before['source_sha256'])==63 and len(before['amendment_sha256'])==20
    reg=common.registered(); cs=common.cells(); assert len(cs)==21
    assert [(c['arm'],c['S']) for c in cs]==[(arm,S) for arm in 'ABC' for S in common.SIZES]
    seen=[]
    for c in cs:
        assert c['kind']=='ceiling_long' and c['worker_s']==1500 and c['outer_s']==1560
        assert c['depends']==seen[-1:]; seen.append(c['id'])
        anchor=reg['anchors'][c['arm']];j=common.read(R/anchor['path'])
        assert common.sha(R/anchor['path'])==anchor['sha256']
        assert anchor['prefill_s']==j['result']['prefill_s']
        assert c['estimate_worker_s']==anchor['load_s']+anchor['prefill_s']*(c['S']/8192)**2
    assert len(common.tokens())>=131072
    assert reg['protocol']['C_delta']==3 and len(reg['predictions']['lead'])==len(reg['predictions']['seat'])==3
    for change in ({'kind':'ceiling'},{'worker_s':285},{'outer_s':1600},{'S':8192}):
        with pytest.raises(common.Red,match='UNREGISTERED'):
            common.valid_cell(dict(cs[0],**change))
