import json,subprocess,os,sys
from pathlib import Path
WT=Path('/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def')
ART=WT/'artifacts/apa_ds1def_impl/r2'
m=json.load(open(ART/'STAGED_MANIFEST.json'))
files={}
for key,s in m['suite'].items(): files.setdefault(s['file'],[]).append(key)
res={}
for arm in ('B','P'):
    rec=json.load(open(ART/f'BUILD_{arm}.json')); tree=(WT/rec['module']).parents[2]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONPATH=os.pathsep.join(map(str,[tree/'tensor_cuda',tree/'tc_signal',tree])),PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",PYTHONDONTWRITEBYTECODE="1")
    env.pop("TC_APA_SP",None)
    for f in sorted(files):
        r=subprocess.run(["timeout","300","python3","-B","-P","-m","pytest","--collect-only","-q","-c","pyproject.toml","-p","no:cacheprovider",f],cwd=tree,env=env,capture_output=True,text=True)
        res.setdefault(f,{})[arm]=dict(rc=r.returncode,ids=sorted(l.strip() for l in r.stdout.splitlines() if '::' in l))
out=[]
for f,keys in sorted(files.items()):
    sealed=set(m['suite'][keys[0]]['full_file_ids'])
    assert all(set(m['suite'][k]['full_file_ids'])==sealed for k in keys)
    row=dict(file=f,shards=keys,sealed=len(sealed))
    for arm in ('B','P'):
        ids=set(res[f][arm]['ids']); row[arm]=dict(rc=res[f][arm]['rc'],collected=len(ids),only_sealed=sorted(sealed-ids),only_collected=sorted(ids-sealed))
    row['differs']=any(row[a]['only_sealed'] or row[a]['only_collected'] for a in ('B','P'))
    out.append(row)
json.dump(out,open(sys.argv[1],'w'),indent=1)
d=[r for r in out if r['differs']]
print('files',len(out),'differ',len(d))
for r in d: print(r['file'],r['shards'][:3],len(r['shards']),'sealed',r['sealed'],'B',r['B']['collected'],r['B']['rc'],'P',r['P']['collected'],r['P']['rc'],'onlysealedB',len(r['B']['only_sealed']),'onlycollB',len(r['B']['only_collected']))
