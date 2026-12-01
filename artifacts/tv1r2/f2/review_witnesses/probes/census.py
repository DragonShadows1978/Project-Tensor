"""Census of complete changed modules and every registered operand."""
# Prior art: Python ast (2008) structural comparison and Git archive (2005 onward).
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

x = Path('/tmp/tv1rev2_e2768ea55')
base = Path('/tmp/tv1rev2_7a21f68e')
out = Path('artifacts/tv1rev2/probes')
def git(*args):
    return subprocess.check_output(['git','--no-optional-locks',*args])
def read(p):
    return json.loads(p.read_text())
def digest(data):
    return hashlib.sha256(data).hexdigest()
def enum(source):
    tree=ast.parse(source)
    items={}
    for i,node in enumerate(tree.body):
        key=getattr(node,'name',None)
        if key is None:
            key=ast.dump(node).splitlines()[0][:220]
            if key in items:
                key+=f'#{i}'
        items[key]=(ast.dump(node),node.lineno,node.end_lineno)
    return tree,items
def node(source,name):
    return next((n for n in ast.parse(source).body if getattr(n,'name',None)==name),None)
def form(n):
    return ast.dump(n) if n else None
paths=git('diff','--name-only','900b09103','e2768ea55','--','tensor_cuda','tc_signal','tests','scripts').decode().splitlines()
allfiles={}
for path in paths:
    src=(x/path).read_bytes()
    old=subprocess.run(['git','--no-optional-locks','show','900b09103:'+path],capture_output=True)
    tree,items=enum(src)
    orig=enum(old.stdout)[1] if old.returncode==0 else {}
    # Walk complete syntax trees, including helper scopes, decorators, embedded code strings and assertions.
    funcs=[n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
    allfiles[path]=dict(lines=len(src.splitlines()),sha256=digest(src),same_ast=old.returncode==0 and form(tree)==form(ast.parse(old.stdout)),functions=[
        dict(name=n.name,line=n.lineno,end=n.end_lineno,assertions=sum(isinstance(a,ast.Assert) for a in ast.walk(n))) for n in funcs],
        changed=[k[:125] for k in items if k in orig and orig[k][0]!=items[k][0]],added=[k[:125] for k in items if k not in orig],removed=[k[:125] for k in orig if k not in items])
(out/'changed_files.json').write_text(json.dumps(allfiles,indent=2)+'\n')
F=x/'artifacts/tv1r2/f1'
intended=read(F/'INTENDED_CHANGES_F1A2.json')
g2=read(Path('artifacts/tv1r2/f1/lead_l160/G2_LEAD_e2768ea55.json'))
g4=read(F/'G4_AST_COLLECTION_F1A2.json')
tested={k:v[0] for run in g2['runs'] for k,v in run['outcomes'].items()}
results=read(F/'MUTANT_RESULTS_F1.json')['results']
cases=[]
for i,row in enumerate(intended):
    file,sub=row['id'].split('::',1)
    name=sub.split('[',1)[0]
    bp=node((base/file).read_bytes(),name)
    ap=node((x/file).read_bytes(),name)
    lp=node((x/row['lab']).read_bytes(),name) if row.get('lab') and row['change']=='retire-to-lab' else None
    cases.append(dict(row=i+1,id=row['id'],change=row['change'],before_line=getattr(bp,'lineno',None),after_line=getattr(ap,'lineno',None),
        lab=row.get('lab',''),lab_line=getattr(lp,'lineno',None),lab_eq_baseline=form(lp)==form(bp) if lp else None,
        production_eq_baseline=form(ap)==form(bp) if ap and bp else None,
        lead_g2=tested.get(row['id'],'no outcome for this ID'),registered_cpu=row.get('new_cpu'),
        g1=[m['name'] for m in results if m['id']==row['id'] and m['status']=='killed']))
(out/'intended_census.json').write_text(json.dumps(cases,indent=2)+'\n')
print('changed files',len(allfiles),'complete source lines',sum(s['lines'] for s in allfiles.values()))
print('whole-file AST identical:',', '.join(Path(n).stem for n,f in allfiles.items() if f['same_ast']))
print('intended rows',len(cases),'unique IDs',len({r['id'] for r in cases}),dict(Counter(r['change'] for r in cases)))
moves=[r for r in cases if r['change']=='retire-to-lab']
print('exact baseline AST for moved IDs:',sum(r['lab_eq_baseline'] for r in moves),'/',len(moves))
for r in moves[-2:]:
    print(r['id'].split('::')[1], 'main',r['before_line'],'lab',r['lab_line'],'production',r['after_line'])
print('amended G4 root:',g4['root_collection'],'passed:',g4['passed'])
print('independent production-module imports in changed labs:',[str(f.relative_to(x))+':'+str(n.lineno) for f in {x/r['lab'] for r in moves} for n in ast.walk(ast.parse(f.read_bytes())) if isinstance(n,ast.ImportFrom) and (n.module or '').startswith('test_')])
print('lead G2 test files',len(g2['runs']),'registered GPU after files',sum(len(v['files']) for v in read(F/'GPU_PLAN_F1.json')['lines'].values() if v['arm']=='after'))

