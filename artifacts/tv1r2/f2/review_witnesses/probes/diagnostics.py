"""Exercise pytest assertion reporting and bounded gate edge cases on CPU."""
# Prior art: pytest assertion rewriting (pytest, 2011), mutation testing (1978).
import ast,json,os,subprocess,sys
from pathlib import Path
x=Path('/tmp/tv1rev2_e2768ea55')
s=Path(os.environ['TMPDIR'])/'diagnostic-control'
s.mkdir()
source=(x/'tc_signal/tests/test_fix8_findings.py').read_text()
t=ast.parse(source)
child=next(n.value.value for n in t.body if isinstance(n,ast.Assign) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str) and "shim.shim_state(o)" in n.value.value)
keys=next(ast.literal_eval(n.value) for n in ast.parse(child).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='keys')
stmt=next(n for n in ast.walk(t) if isinstance(n,ast.Assert) and n.lineno==681)
d={k:i for i,k in enumerate(keys)}
d.update(t_stop=10000000000000,t_join_ret=10004600000000,t_last_wd_op=10004599999999)
(s/'test_message.py').write_text('def test_message():\n    s='+repr(d)+'\n    waited=4.6\n    _L2_STOP_BOUND_S=.5\n    '+ast.unparse(stmt)+'\n')
def run(cmd):
    return subprocess.run([sys.executable,'-B','-P',*map(str,cmd)],env=dict(os.environ,PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'),cwd=s,capture_output=True,text=True)
proc=run([x/'scripts/tv1r2_suite.py','--out',s/'message.json','--basetemp',s/'bt',s/'test_message.py'])
entry=next(r for r in json.loads((s/'message.json').read_text())['phases'] if r['phase']=='call')
print('fix8 intentional failure exit:',proc.returncode,'all 16 shim entries in detail:',repr(d) in entry['detail'],'in reason:',repr(d) in entry['reason'])
proc=run([x/'scripts/tv1r2_f1_mutants.py',x,s/'mutants',s/'mutants.json','--only','unregistered-name','--source-root',x])
j=json.loads((s/'mutants.json').read_bytes())
print('G1 unknown mutant exit:',proc.returncode,'total:',j['total'],'killed:',j['killed'])
sys.path.insert(0,str(x/'scripts'))
import tv1r2_compare as c
print('distinct input file failures normalize equally:',c.normalize('FileNotFoundError: /tmp/run/a.npy','')==c.normalize('FileNotFoundError: /tmp/run/b.json',''))

