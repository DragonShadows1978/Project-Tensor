"""Historical pytest cases."""

from pathlib import Path
import runpy
import sys

_origin = Path(__file__).resolve().parents[2] / 'tensor_cuda/tests/test_apa_sp4g_a2.py'
sys.path.insert(0, str(_origin.parent))
globals().update({name: value for name, value in runpy.run_path(str(_origin)).items()
                  if not name.startswith(("__", "test_"))})


def test_a2_registration_precedes_edits_and_a1_receipts_closures_preserved():
    before=common.preserved();h=common.read(common.A/'amendment_006_a2_hypotheses.json');e=common.read(common.A/'amendment_007_a2_execution.json')
    assert h['before_sha256']==common.sha(common.A/'a2_before.json')
    assert e['hypotheses_sha256']==common.sha(common.A/'amendment_006_a2_hypotheses.json')
    for p in ('scripts/apa_sp4g_model.py','scripts/apa_sp4g_metrics.py','scripts/apa_sp4g_gpu.py','scripts/apa_sp4g_common.py','scripts/apa_sp4g_registry.py','scripts/apa_sp4g_lead_gpu.sh'):
        assert common.sha(R/p)==before['source_sha256'][p]
    assert common.require_pass('kernel512')['status']=='PASS'
    assert common.require_pass('ppl_A_2048')['result']['targets']==4096
    assert common.require_pass('ppl_D_8192')['status']=='PASS'


def test_a2_source_pins_pre_branch_norm_rope_v_and_scale():
    source=Path('/mnt/ForgeRealm/GraftRepository/core/gemma4_tc.py').read_text()
    tree=ast.parse(source);klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Gemma4AttentionTC')
    fn=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=='__call__')
    text=ast.get_source_segment(source,fn)
    assert text.index('q = _head_rmsnorm')<text.index('q = tc.rope_apply')<text.index('apa_active =')
    assert 'vsrc = kraw if self.is_global else self.v_proj(x)' in text
    assert 'v = _head_rmsnorm(vsrc, None' in text and 'rope_apply(v' not in text
    assert 'softcap' not in text
    assert model.ENV['GEMMA4_QUANT_V']==model.ENV['GEMMA4_QUANT_KV4']=='0'
