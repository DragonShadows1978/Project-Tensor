"""Verify exported files and exercise each sealed command with the real dry-run wrapper."""
from collections import defaultdict
import ast
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'scripts/apa_ds1port_harness'))
from apa_ds1port_build import ART,BUILDS,MUTATIONS,engine_sources,sha
from compact_timing import CELLS, ENTRIES

def read(path):return json.loads(path.read_text())
def save(path,obj):path.write_text(json.dumps(obj,indent=1)+'\n')
BUILT = ['B','P','B_hooks','P_hooks',*MUTATIONS,'P_nonpacked']

def verify():
    records={}
    for arm in BUILT:
        r=read(ART/f'BUILD_{arm}.json')
        assert r['arm']==arm and r['status']=='built'
        if arm.startswith('B'):
            assert not r['applied_patch']
        else:
            assert r['applied_patch'] and sha(ART/'PORT_A6.patch')==r['port_patch_sha256']
            assert sha(ART/'A6_HEAD.patch')==r['export_patch_sha256']
            assert r['commit']==subprocess.check_output(['git','--no-optional-locks','rev-parse','baad71f5c'],text=True).strip()
        assert sha(ROOT/r['module'])==r['module_sha256']
        assert r['source_sha256']==engine_sources(BUILDS/arm/'export')
        records[arm]=r
    maps={k:v['source_sha256'] for k,v in records.items()}
    assert maps['B']==maps['B_hooks'] and maps['P']==maps['P_hooks']==maps['P_nonpacked']
    # Project-Tensor I1/G0 (2026): independently match archive blobs and single-site mutant edits.
    baseline = read(ART/'PREFLIGHT.json')['baseline']
    assert records['B']['commit'] == records['B_hooks']['commit'] == baseline
    assert set(maps['B']) == set(maps['P'])
    for path, digest in maps['B'].items():
        data = subprocess.check_output(['git', '--no-optional-locks', 'show', f'{baseline}:{path}'], cwd=ROOT)
        assert hashlib.sha256(data).hexdigest() == digest, path
        assert sha(ROOT/path) == maps['P'][path], path
    paths = sorted(p for p in maps['B'] if maps['B'][p] != maps['P'][p])
    assert paths == sorted(read(ART/'PREFLIGHT.json')['identical_product_sha256'])
    with tempfile.TemporaryDirectory(prefix='ds1port_impl_patch_',dir='/tmp') as scratch:
        tree = Path(scratch)
        for path in paths:
            (tree/path).parent.mkdir(parents=True,exist_ok=True)
            (tree/path).write_bytes((BUILDS/'B/export'/path).read_bytes())
        with (ART/'PORT_A6.patch').open('rb') as patch:
            subprocess.run(['patch','--batch','--fuzz=0','-p1'],cwd=tree,stdin=patch,check=True)
        assert sorted(str(p.relative_to(tree)) for p in tree.rglob('*') if p.is_file()) == paths
        for path in paths:
            assert sha(tree/path) == maps['P'][path], path
    for m, (filename, old, new) in MUTATIONS.items():
        path = 'tensor_cuda/src/apa_spo/' + filename
        assert records[m]['mutation'] == dict(file=path, old=old, new=new)
        assert set(maps[m]) == set(maps['P'])
        assert [p for p in maps[m] if maps[m][p] != maps['P'][p]] == [path]
        before = (BUILDS/'P/export'/path).read_bytes()
        assert before.count(old.encode()) == 1
        assert before.replace(old.encode(), new.encode()) == (BUILDS/m/'export'/path).read_bytes()
    for file in (ROOT/'scripts').glob('apa_ds1port*'):
        for py in file.rglob('*.py') if file.is_dir() else [file]:
            if py.suffix=='.py':ast.parse(py.read_text(),str(py))
    aux={}
    for arm in ('B','P'):
        for f in [*list((BUILDS/arm).glob('_apa_ab1_interop*.so')),*list((BUILDS/arm/'export/tc_signal').rglob('*.so'))]:
            aux[str(f.relative_to(ROOT))]=sha(f)
    for arm in ('B','P'):
        assert len(list((BUILDS/arm).glob('_apa_ab1_interop*.so'))) == 1
        assert len(list((BUILDS/arm/'export/tc_signal/tc_signal').glob('_tc_signal*.so'))) == 1
    metadata,=(BUILDS/'P').glob('_apa_ds1port_refusal_metadata*.so')
    aux[str(metadata.relative_to(ROOT))]=sha(metadata)
    for row in read(ART/'TEST_READS_A5.json').values():
        assert all(sha(ROOT/file)==row['sha256'] for file in row['copies'].values())
    save(ART/'G0_SOURCES.json',dict(source_count=len(maps['P']),changed_product=paths,patch_replay='seven B blobs, fuzz zero, all seven P digests matched',
        builds={k:dict(module=r['module_sha256'],source_receipt=f'BUILD_{k}.json') for k,r in records.items()},
        auxiliary=aux,patch_file='PORT_A6.patch',patch=sha(ART/'PORT_A6.patch'),mutants={k:records[k]['mutation'] for k in MUTATIONS}))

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
        if mutant=='MD6' and key:
            label='-'.join((mutant,step,*key.split('/')))
        assert label not in lines, label
        minimum,limit={'compact':(410,480),'identity':(410,480),'distinct':(410,480),'prefix':(320,390),
            'tickets':(370,450),'status':(380,470),'compact-timing':(90,150)}.get(step,(440,500))
        if mutant and not key:minimum,limit=260,320
        cmd=['forge-gpu-run','--min',str(minimum),'--max','540','--label','ds1port-'+label,'--','timeout',str(limit)+'s','python3','-B','-P','scripts/apa_ds1port_step.py',step]
        if key:cmd+=['--key',key]
        if mutant:cmd+=['--mutant',mutant]
        out='artifacts/apa_ds1port_impl/gpu/'+label+'-r6'
        cmd+=['--out',out]
        lines[label]=dict(step=step,key=key,mutant=mutant,argv=cmd,out=out,expected_live=1 if mutant else 0)
    for step in ('compact','identity','distinct','prefix','tickets','status','recovery','device-restore','append-rows'):add(step)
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
    for mutant in MUTATIONS:
        add('append-rows' if mutant=='MD6' else 'distinct',mutant=mutant)
    for job in list(lines.values()):
        if job['step'] in ('logit-cell','logit-window'):
            add(job['step'],job['key'],'MD6')
    previous=read(ART/'round5/STAGED_MANIFEST.json')
    assert set(lines)==set(previous['lines'])
    add('copy-memory','q17/32768')
    for entry in ENTRIES:
        for model,lengths in CELLS.items():
            for length in lengths:
                for block in range(1,13):
                    add('compact-timing',f'{entry}/{model}/{length}/{block:02d}')
    refused = [r for r in read(ART/'BINDING_A1.json')['calls'] if r['status']=='refused']
    assert not refused, refused
    for line in lines.values():
        line['expected_dry'] = 78
        if line['step'] == 'device-restore':
            line['requires_devices'] = 2
            line['not_runnable'] = 'one device'
            del line['expected_live'],line['expected_dry']
    model_steps={'logit-cell','logit-window','speed','copy'}
    assert {k for k,r in lines.items() if not r['mutant'] and r['step'] in model_steps}==set(read(ART/'A4_ROW_ROUTE.json')['model_lines'])
    assert len([r for r in lines.values() if r['mutant']=='MD6' and r['step'].startswith('logit-')])==25
    scripts={str(p.relative_to(ROOT)):sha(p) for path in (ROOT/'scripts').glob('apa_ds1port*')
             for p in (path.rglob('*') if path.is_dir() else [path]) if p.is_file() and p.suffix in ('.py','.cpp','.c')}
    tok=ROOT.parent/'tensor_fork_apa_wt_apa2p/artifacts/apa_ds1/inputs/tokens_test.npy'
    base_ok=[label for label in previous['lines'] if not lines[label]['mutant'] and not lines[label].get('not_runnable')]
    h1=read(ART/'HARNESS_HOST_CHECK_A5.json')
    assert {r['step'] for r in h1['steps']}=={r['step'] for r in lines.values()}
    assert all(r['passed'] for r in h1['steps']+h1['slices'])
    assert len([r for r in h1['steps'] if r['step']=='compact-timing'])==10
    return dict(lines=lines,base_ok=base_ok,suite=shards,total_ids=sum(map(len,groups.values())),gpu_only_reference=str(historique.relative_to(ROOT)),
        compact_timing=dict(cells=CELLS,entries=ENTRIES,blocks=12,upper95_max=1.05,
                            arm_orders=[['B','P'],['P','B']],metric='ratio of arithmetic means of block ms per call'),
        cpu_receipts={p:sha(ART/p) for p in ['G0_SOURCES.json','HOST_B.json','HOST_P.json','G3_SCALAR.json',
            'G7_STATUS_P.json','G8_CPU_COMPARISON.json','G8_PAIR.json','G8_NATIVE_B.json','G8_NATIVE_P.json','BINDING_A1.json','A3_MASK.json','COPY_DEPS.json',
            'A4_ROW_ROUTE.json','A4_CPU.json','A6_HEAD.patch','A6_STUBS.json','INTENDED_CHANGES.json',
            'HARNESS_HOST_CHECK_A5.json','TEST_READS_A5.json','TEST_READ_PATHS_CPU_A5.json',
            'COPY_MEMORY_A5.json','G8_CLOCK_A6.json',
            'A6_WORKTREE_CALLERS_BEFORE.txt','A6_WORKTREE_CALLERS_AFTER.txt','A6_CONSUMER_CALLERS.txt',
            *[f'BUILD_{k}.json' for k in BUILT]]},
        cpu_commands={'G0':'apa_ds1port_build.py / apa_ds1port_seal.py',
            'binding':'apa_ds1port_bind.py / apa_ds1port_a4_check.py','G1 mask':'apa_ds1port_a3_check.py',
            'G3':'apa_ds1_host.py and apa_ds1port_host.py P','G7':'apa_ds1port_host.py P and test_eng5s_status_checks.py',
            'G8':'apa_ds1port_pytest.py -c pyproject.toml tensor_cuda/tests tc_signal/tests'},
        scripts=scripts,inputs={str(tok):sha(tok)},hardware='RTX 4070 SUPER 12GB',seed=20261130,bootstrap_draws=50000)

if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    if sys.argv[1:] == ['--check-seal']:
        from apa_ds1port_step import check_seal
        check_seal()
        print('Manifest, dependencies, modules and exported sources match.')
        sys.exit(0)
    if sys.argv[1:] == ['--verify-only']:
        verify()
        sys.exit(0)
    from apa_ds1port_floor import check
    check('manifest seal')
    verify()
    path = ART/'STAGED_MANIFEST.json'
    with path.open('w') as f:
        json.dump(manifest(), f, indent=1)
        f.write('\n')
    digest = sha(path)
    with (ART/'STAGED_MANIFEST.sha256').open('w') as f:
        f.write(f'{digest}  {path.name}\n')
    check('wrapper dry runs')
    from apa_ds1port_step import check_seal
    m = check_seal()
    rows = {}
    env = dict(os.environ, FORGE_GPU_DRY_RUN='1', FORGE_GPU_RUN_LOG='/tmp/ds1port_impl_scratch/forge-r6.log')
    with (ART/'DRY_RUNS.jsonl').open('w') as receipt:
        for label,line in m['lines'].items():
            if line.get('not_runnable'):
                rows[label] = dict(not_runnable=line['not_runnable'], exit=None)
                continue
            res = subprocess.run(line['argv'],cwd=ROOT,env=env,text=True,capture_output=True,timeout=15)
            rows[label] = dict(command=shlex.join(line['argv']),exit=res.returncode,stdout=res.stdout,stderr=res.stderr)
            receipt.write(json.dumps(dict(line=label, **rows[label]))+'\n')
            receipt.flush()
    save(ART/'DRY_RUNS.json',dict(manifest_sha256=digest,lines=rows))
    assert sha(path) == digest and all(rows[label]['exit']==line.get('expected_dry') for label,line in m['lines'].items())
    previous=read(ART/'round5/STAGED_MANIFEST.json')
    save(ART/'RESEAL_A6.json',dict(
        original_seal=(ART/'round5/STAGED_MANIFEST.sha256').read_text().split()[0],
        new_seal=digest, unchanged_B_engine={arm:read(ART/f'BUILD_{arm}.json')['module_sha256']
            for arm in ('B','B_hooks')},
        lines={label:dict(status='not_runnable' if m['lines'][label].get('not_runnable') else
                          're-sealed' if label in previous['lines'] else 'new',
                          reason=('one device' if m['lines'][label].get('not_runnable') else
                                  'P-family engine and shared harness changed' if label in previous['lines'] else
                                  'A5.5 diagnostic' if m['lines'][label]['step']=='copy-memory' else
                                  'A6.1 compact timing block'),
                          argv=m['lines'][label]['argv'],dry_exit=row['exit'])
               for label,row in rows.items()}))
    print(sum(row['exit']==78 for row in rows.values()),'dry runs exit 78;',len(m['suite']),'suite shards;',m['total_ids'],'IDs')
