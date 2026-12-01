"""CPU gate controls over archived code and checked-in receipts."""
# Prior art: differential testing (McKeeman 1998), pytest phase reports (pytest 2004 onward),
# strace (1991), Bazel sandboxing (2015), Git archive (Git 2005 onward).
import copy
import json
import os
from pathlib import Path
import sys

repo = Path.cwd()
x = Path('/tmp/tv1rev2_e2768ea55')
b = Path('/tmp/tv1rev2_7a21f68e')
s = Path(os.environ['TMPDIR'])
f = x/'artifacts/tv1r2/f1'
sys.path.insert(0, str(x/'scripts'))
import tv1r2_compare as comp
import tv1r2_f1_audit as audit
import tv1r2_f1_gpu as gpu

def read(path):
    return json.loads(path.read_text())

plan = read(f/'GPU_PLAN_F1.json')
changes = read(f/'INTENDED_CHANGES_F1A2.json')
g2 = read(repo/'artifacts/tv1r2/f1/lead_l160/G2_LEAD_e2768ea55.json')
print('lead G2:',len(g2['runs']),'runs,',sum(len(r['outcomes']) for r in g2['runs']),'outcomes,',sum(not r['outcomes'] for r in g2['runs']),'empty runs')
print('baseline runner exists:',(b/'scripts/tv1r2_suite.py').exists())
print('staged commit:',plan['commit'][:9],'patch:',bool(plan['patch']),'shards:',len(plan['lines']))
registered = read(x/plan['intended'])
print('amended moves missing from plan:',len({r['id'] for r in changes if r['change']=='retire-to-lab'}-{r['id'] for r in registered if r['change']=='retire-to-lab'}))
after = read(f/'G3_CPU_AFTER_F1A2.json')
before = read(f/'G3_CPU_BEFORE_F1A2.json')
scoped = read(f/'INTENDED_SCOPED_G3_F1A2.json')
lab = read(f/'G3_CPU_LAB_COLLECT_F1A2.json')
def judge(a, i, labs, default):
    return comp.verdict([before],[a],labs,i,default)
real = next(p['id'] for p in after['phases'] if p['phase']=='call' and p['outcome']=='passed' and not any(r['id']==p['id'] for r in scoped))
valid = after['collected']
print('scoped G3 control:',judge(after,scoped,[lab],valid)['passed'])
print('baseline call passed:',any(p['id']==real and p['phase']=='call' and p['outcome']=='passed' for p in before['phases']),real)
print('ordinary ID missing from default:',judge(after,scoped,[lab],[n for n in valid if n!=real])['passed'])
print('no lab evidence:',judge(after,scoped,[],valid)['passed'])
rewrite = next(r for r in changes if r['change']=='rewrite')
v=judge(after,scoped+[rewrite],[lab],valid)
print('missing rewrite:',v['passed'],'listed missing:',rewrite['id'] in v['rewrites_not_collected'])
def receipt(r, phases, products=None):
    return dict(root='/export',collected=[r['id']],collection_outcomes=[],phases=[dict(id=r['id'],phase=p,outcome=o,reason=m) for p,o,m in phases],build_products=products or {})
def compact(r, before, after, products=None):
    return comp.verdict([receipt(r,before)],[receipt(r,after,products)],[],[r])['passed']
passed=[('setup','passed',''),('call','passed',''),('teardown','passed','')]
print('rewrite teardown failed:',compact(rewrite,passed,passed[:2]+[('teardown','failed','RuntimeError: cleanup failed')]))
returned=next(r for r in changes if r['change']=='return-to-suite')
print('returned diagnostic skipped for wrong product:',compact(returned,passed,[('setup','skipped','Skipped: TensorCUDA build product absent: non-packed module'),passed[-1]],{'non-packed module':False}))
exception=next(r for r in changes if r['change']=='reason-change')
print('unregistered failure replacing registered reason:',compact(exception,[('call','failed',exception['old_cpu'])],[('call','failed','RuntimeError: unrelated')]))
r9=next(r for r in changes if 'non_packed_module_raises' in r['id'])
print('allowed R9 absent skip:',compact(r9,passed,[('call','skipped','Skipped: TensorCUDA build product absent: non-packed module')],{'non-packed module':False}))
p = s/'ordinary-trace'
p.mkdir()
record=read(Path(str(x)+'.export.json'))
for case, raw in [('tracked file','1 openat(AT_FDCWD, "scripts/tv1r2_suite.py", O_RDONLY) = 3'),('external control','1 openat(AT_FDCWD, "/example/reference.dat", O_RDONLY) = 3'),('system non-runtime data','1 openat(AT_FDCWD, "/etc/os-release", O_RDONLY) = 3'),('split file operation','1 openat(AT_FDCWD, "/example/reference.dat", O_RDONLY <unfinished ...>\n1 <... openat resumed>) = 3')]:
    (p/'strace.log').write_text(raw+'\n')
    print(case,'flags:',len(audit.classify(x,record,p)['flags']))
# A detached copy in scratch exercises check_export on an accidental modified tracked file.
drift=s/'export-drift'
drift.mkdir()
(drift/'example.txt').write_text('changed after export\n')
Path(str(drift)+'.export.json').write_text(json.dumps(dict(commit=record['commit'],patch=None,tree=['example.txt'],products={})))
gpu.check_export(dict(commit=record['commit'],patch_sha256=None),drift,'after')
print('altered source/sidecar-only validation: accepted')

