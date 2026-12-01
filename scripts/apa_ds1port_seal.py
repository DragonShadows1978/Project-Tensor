"""Verify exported files and exercise each sealed command with the real dry-run wrapper."""
from collections import defaultdict
import ast
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from apa_ds1port_build import ART,BUILDS,MUTATIONS,engine_sources,sha

def read(path):return json.loads(path.read_text())
def save(path,obj):path.write_text(json.dumps(obj,indent=1)+'\n')

def verify():
    records={}
    for arm in ['B','P','B_hooks','P_hooks',*MUTATIONS]:
        r=read(ART/f'BUILD_{arm}.json')
        assert r['arm']==arm and r['status']=='built'
        assert sha(ART/'PORT.patch')==r['port_patch_sha256']
        assert sha(ROOT/r['module'])==r['module_sha256']
        assert r['source_sha256']==engine_sources(BUILDS/arm/'export')
        records[arm]=r
    maps={k:v['source_sha256'] for k,v in records.items()}
    assert maps['B']==maps['B_hooks'] and maps['P']==maps['P_hooks']
    paths=sorted(p for p in maps['B'] if maps['B'][p]!=maps['P'][p])
    assert paths==sorted(subprocess.check_output(['git','--no-optional-locks','diff','--name-only','--','tensor_cuda/include','tensor_cuda/src','tensor_cuda/tensor_cuda'],text=True).splitlines())
    for path in paths:assert sha(ROOT/path)==maps['P'][path]
    for m in MUTATIONS:
        r=records[m]['mutation']
        assert set(maps[m])==set(maps['P'])
        assert [p for p in maps[m] if maps[m][p]!=maps['P'][p]]==[r['file']]
        before=(BUILDS/'P/export'/r['file']).read_text()
        assert before.count(r['old'])==1 and before.replace(r['old'],r['new'])==(BUILDS/m/'export'/r['file']).read_text()
    for file in (ROOT/'scripts').glob('apa_ds1port*'):
        for py in file.rglob('*.py') if file.is_dir() else [file]:ast.parse(py.read_text(),str(py))
    aux={}
    for arm in ('B','P'):
        for f in [*list((BUILDS/arm).glob('_apa_ab1_interop*.so')),*list((BUILDS/arm/'export/tc_signal').rglob('*.so'))]:
            aux[str(f.relative_to(ROOT))]=sha(f)
    save(ART/'G0_SOURCES.json',dict(source_count=len(maps['P']),changed_product=paths,
        builds={k:dict(module=r['module_sha256'],source_receipt=f'BUILD_{k}.json') for k,r in records.items()},
        auxiliary=aux,patch=sha(ART/'PORT.patch'),mutants={k:records[k]['mutation'] for k in MUTATIONS}))

def manifest():
    b=read(ART/'G8_NATIVE_B.json')
    historique=ROOT/'artifacts/bwdf1/f3/g4/gpu_B/outcomes.json'
    gpu=read(historique)['outcomes']
    groups=defaultdict(list)
    for node in b['ids']:groups[node.split('::')[0]].append(node)
    for r in b['collection']:
        assert r['outcome']=='skipped'
        ids=[n for n in gpu if n.startswith(r['id']+'::')]
        assert ids
        groups[r['id']]=ids
    shards={};lines={}
    def add(step,key='',mutant=''):
        label=mutant or '-'.join([step,*key.split('/')]).rstrip('-')
        minimum,limit={'compact':(410,480),'identity':(410,480),'distinct':(410,480),'prefix':(320,390),'tickets':(370,450),'status':(380,470)}.get(step,(440,500))
        if mutant:minimum,limit=260,320
        cmd=['forge-gpu-run','--min',str(minimum),'--max','540','--label','ds1port-'+label,'--','timeout',str(limit)+'s','python3','-B','-P','scripts/apa_ds1port_step.py',step]
        if key:cmd+=['--key',key]
        if mutant:cmd+=['--mutant',mutant]
        cmd+=['--out','artifacts/apa_ds1port_impl/gpu/'+label]
        lines[label]=dict(step=step,key=key,mutant=mutant,argv=cmd,expected_live=1 if mutant else 0)
    for step in ('compact','identity','distinct','prefix','tickets','status'):add(step)
    for model,ss in [('q17',(2048,8192,32768)),('q4',(2048,8192))]:
        for s in ss:
            for step in ('logit-cell','copy'):add(step,f'{model}/{s}')
            for block in range(1,13):add('speed',f'{model}/{s}/{block:02d}')
        for window in (0,4,8,12,16,20,24,28,32,35):add('logit-window',f'{model}/{window}')
    for i,(file,ids) in enumerate(sorted(groups.items())):
        for start in range(0,len(ids),40):
            key=f'{i:03d}-{start//40+1:02d}'
            shards[key]=dict(file=file,ids=ids[start:start+40],full_file_ids=ids)
            add('suite',key)
    for mutant in MUTATIONS:add('distinct',mutant=mutant)
    scripts={str(p.relative_to(ROOT)):sha(p) for path in (ROOT/'scripts').glob('apa_ds1port*')
             for p in (path.rglob('*') if path.is_dir() else [path]) if p.is_file() and p.suffix in ('.py','.cpp')}
    tok=ROOT.parent/'tensor_fork_apa_wt_apa2p/artifacts/apa_ds1/inputs/tokens_test.npy'
    return dict(lines=lines,suite=shards,total_ids=sum(map(len,groups.values())),gpu_only_reference=str(historique.relative_to(ROOT)),
        cpu_receipts=['G0_SOURCES.json','HOST_B.json','HOST_P.json','G3_SCALAR.json','G8_CPU_COMPARISON.json','BINDING_A1.json'],
        scripts=scripts,inputs={str(tok):sha(tok)},hardware='RTX 4070 SUPER 12GB',seed=20261130,bootstrap_draws=50000)

if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    verify()
    m=manifest();save(ART/'STAGED_MANIFEST.json',m)
    rows={}
    env=dict(os.environ,FORGE_GPU_DRY_RUN='1',FORGE_GPU_RUN_LOG='/tmp/ds1port_impl_scratch/forge.log')
    for label,line in m['lines'].items():
        res=subprocess.run(line['argv'],env=env,text=True,capture_output=True,timeout=15)
        rows[label]=dict(command=shlex.join(line['argv']),exit=res.returncode,stdout=res.stdout,stderr=res.stderr)
        if res.returncode!=78:
            save(ART/'DRY_RUNS.json',rows)
            raise RuntimeError((label,res))
    save(ART/'DRY_RUNS.json',rows)
    print(len(rows),'dry runs exit 78;',len(m['suite']),'suite shards;',m['total_ids'],'IDs')
