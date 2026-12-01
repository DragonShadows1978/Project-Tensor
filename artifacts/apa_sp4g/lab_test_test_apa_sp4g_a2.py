"""Historical pytest cases from tensor_cuda/tests/test_apa_sp4g_a2.py at 7a21f68e."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tensor_cuda/tests'))
import ast,importlib.util,json,os,sys
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
import numpy as np
import pytest
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'scripts'))
import apa_sp4g_a2_model as model
import apa_sp4g_a2_metrics as metrics
import apa_sp4g_a2_common as common
import apa_sp4g_a2_registry as registry
import apa_sp4g_a2_gpu as gpu
import apa_sp4g_a2_report as report
if os.environ.get('APA_SP4G_A2_MUTANT'):
    name,path=os.environ['APA_SP4G_A2_MUTANT'].split(':',1)
    spec=importlib.util.spec_from_file_location('a2_mutant',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);globals()[name]=module


class T:
    def __init__(self,x):self.x=np.asarray(x);self.shape=self.x.shape
    def reshape(self,s):return T(self.x.reshape(s))
    def float(self):return self
    def numpy(self):return self.x
    def astype(self,d):return self


def test_a2_registration_precedes_edits_and_a1_receipts_closures_preserved():
    before=common.preserved();h=common.read(common.A/'amendment_006_a2_hypotheses.json');e=common.read(common.A/'amendment_007_a2_execution.json')
    assert h['before_sha256']==common.sha(common.A/'a2_before.json')
    assert e['hypotheses_sha256']==common.sha(common.A/'amendment_006_a2_hypotheses.json')
    for p in ('scripts/apa_sp4g_model.py','scripts/apa_sp4g_metrics.py','scripts/apa_sp4g_gpu.py','scripts/apa_sp4g_common.py','scripts/apa_sp4g_registry.py','scripts/apa_sp4g_lead_gpu.sh'):
        assert common.sha(R/p)==before['source_sha256'][p]
    assert common.require_pass('kernel512')['status']=='PASS'
    assert common.require_pass('ppl_A_2048')['result']['targets']==4096
    assert common.require_pass('ppl_D_8192')['status']=='PASS'


def test_a2_rail_bookkeeping_distinguishes_observed_and_deferred():
    rows=report.rail_rows();assert len(rows)==20
    assert sum(r['receipt'] is not None for r in rows)==5
    assert all(r['outcome']=='RAIL' and r['fit'] is False and r['capacity_fit'] is None and not r['retry'] for r in rows)
    assert {r['cell'] for r in rows if r['receipt']}=={'ppl_A_16384','ppl_B_16384','ppl_D_16384','ceiling_A_16384','ceiling_A_24576'}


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
