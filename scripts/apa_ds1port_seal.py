"""Verify exported files and exercise each sealed command with the real dry-run wrapper."""
from collections import Counter, defaultdict
import ast
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import runpy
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
LSTM_TEST = 'tc_signal/tests/test_lstm.py'
LSTM_FIXTURE = f'{LSTM_TEST}::test_lstm_real_fixture['

def verify_ds1(receipts):
    records={}
    for arm in BUILT:
        r=read(ART/receipts[arm])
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
    observed = dict(source_count=len(maps['P']),changed_product=paths,patch_replay='seven B blobs, fuzz zero, all seven P digests matched',
        builds={k:dict(module=r['module_sha256'],source_receipt=receipts[k]) for k,r in records.items()},
        auxiliary=aux,patch_file='PORT_A6.patch',patch=sha(ART/'PORT_A6.patch'),mutants={k:records[k]['mutation'] for k in MUTATIONS})
    return observed


MERGED_COMMITS = {'B': '2ae7d04ff', 'P': '49f53e558'}


def merged_sources(tree, commit):
    # Git (Torvalds, 2005); DS1PORT A15 G3 (2026) compares an export with the commit's blob bytes.
    roots = ('tensor_cuda/src', 'tensor_cuda/include', 'tensor_cuda/tensor_cuda',
             'tensor_cuda/CMakeLists.txt', 'tc_signal')
    git = ['git', '--no-optional-locks']
    entries = subprocess.check_output([*git, 'ls-tree', '-rz', commit, '--', *roots], cwd=ROOT)
    expected = {}
    for entry in entries.split(b'\0')[:-1]:
        header, name = entry.split(b'\t', 1)
        _, kind, blob = header.split()
        assert kind == b'blob', entry
        data = subprocess.check_output([*git, 'cat-file', 'blob', blob.decode()], cwd=ROOT)
        expected[os.fsdecode(name)] = hashlib.sha256(data).hexdigest()

    actual = {}
    for name in roots:
        root = tree/name
        files = root.rglob('*') if root.is_dir() else (root,)
        for path in files:
            if path.is_file() and path.suffix not in ('.so', '.pyc'):
                actual[str(path.relative_to(tree))] = sha(path)
    assert actual == expected, f'engine-source map differs at {tree}'
    return actual


def verify():
    g0 = read(ART/'G0_SOURCES.json')
    merged = any(f'{arm}_r14' in g0['builds'] for arm in MERGED_COMMITS)
    receipts = {arm: f'BUILD_{arm}.json' for arm in BUILT}
    if merged:
        receipts.update(B='BUILD_B_r14.json', P='BUILD_P_r14.json')
    observed = verify_ds1(receipts)
    if merged:
        builds = observed['builds']
        for arm in MERGED_COMMITS:
            builds[f'{arm}_r14'] = builds.pop(arm)
        assert builds == {arm: value for arm, value in g0['builds'].items()
                          if arm not in MERGED_COMMITS}, 'DS1 r14 build-family map differs'
        print('Verified DS1 r14 build family (B_r14, P_r14, hooks, non-packed and six mutants).')
        for arm, revision in MERGED_COMMITS.items():
            name = f'BUILD_{arm}.json'
            record = read(ART/name)
            commit = subprocess.check_output(['git', '--no-optional-locks', 'rev-parse', revision],
                                             cwd=ROOT, text=True).strip()
            assert record['arm'] == arm and record['status'] == 'built' and record['commit'] == commit, name
            module = ROOT/record['module']
            tree = BUILDS/f'{arm}_M'/'export'
            assert module.parents[2] == tree, module
            assert sha(module) == record['module_sha256'] == record['copied_sha256'], module
            sources = merged_sources(tree, commit)
            assert record['source_sha256'] == sources, name
            builds[arm] = dict(module=record['module_sha256'], source_receipt=name)
            print(f'Verified merged {arm} at {commit}, {len(sources)} source files, module {record["copied_sha256"]}.')
    assert observed == g0, 'G0 source map differs'

def refresh_lstm_ids(ids):
    census = runpy.run_path(str(BUILDS/'B/export/tc_signal/tests/tcs_lstm_census.py'))
    directory = census['FIXTURES_DIR']
    manifest = str(Path(directory)/'manifest.json')
    # Linux mount namespaces (2002), Bubblewrap (2016), and Project-Tensor P1T-M3 (2026).
    raw = subprocess.check_output([
        'bwrap', '--die-with-parent', '--ro-bind', '/usr', '/usr',
        '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64',
        '--ro-bind', directory, directory, '--', '/usr/bin/cat', manifest,
    ], timeout=15)
    if hashlib.sha256(raw).hexdigest() != census['FIXTURES_MANIFEST_SHA256']:
        raise ValueError(f'fixture manifest digest mismatch at {manifest}')
    fixtures = [LSTM_FIXTURE + case['id'].replace('T4/', 'real-') + ']'
                for case in json.loads(raw)['cases'] if case.get('op_type') == 'LSTM']
    assert len(fixtures) == len(set(fixtures)) == census['FIXTURES_T4_CASES']
    positions = [i for i, node in enumerate(ids) if node.startswith(LSTM_FIXTURE)]
    assert positions and positions == list(range(positions[0], positions[-1]+1))
    return ids[:positions[0]] + fixtures + ids[positions[-1]+1:]


GPU_ONLY_REFERENCE = 'artifacts/bwdf1/f3/g4/gpu_B/outcomes.json'


def suite_catalogue(*, refresh_collection=True):
    b=read(ART/'G8_NATIVE_B.json')
    gpu=read(ROOT/GPU_ONLY_REFERENCE)['outcomes']
    groups=defaultdict(list)
    for node in b['ids']:groups[node.split('::')[0]].append(node)
    for r in b['collection']:
        assert r['outcome']=='skipped'
        ids=[n for n in gpu if n.startswith(r['id']+'::')]
        assert ids
        groups[r['id']]=ids
    if refresh_collection:
        groups[LSTM_TEST] = refresh_lstm_ids(groups[LSTM_TEST])
    return groups


def manifest(*, refresh_collection=True):
    groups = suite_catalogue(refresh_collection=refresh_collection)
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
        out='artifacts/apa_ds1port_impl/gpu/'+label+'-r7'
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
    assert previous['lines'].keys() <= lines.keys()
    added = sorted(lines.keys() - previous['lines'].keys())
    assert not added or (refresh_collection and all(
        lines[label]['step']=='suite' and shards[lines[label]['key']]['file']==LSTM_TEST for label in added))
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
    base_ok=[label for label in (*previous['lines'], *added) if not lines[label]['mutant'] and not lines[label].get('not_runnable')]
    h1=read(ART/'HARNESS_HOST_CHECK_A5.json')
    assert {r['step'] for r in h1['steps']}=={r['step'] for r in lines.values()}
    assert all(r['passed'] for r in h1['steps']+h1['slices'])
    assert len([r for r in h1['steps'] if r['step']=='compact-timing'])==10
    return dict(lines=lines,base_ok=base_ok,suite=shards,total_ids=sum(map(len,groups.values())),gpu_only_reference=GPU_ONLY_REFERENCE,
        compact_timing=dict(cells={key:list(lengths) for key,lengths in CELLS.items()},
                            entries=list(ENTRIES),blocks=12,upper95_max=1.05,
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

def reseal(previous_path, scratch):
    from apa_ds1port_step import check_seal
    previous_digest = sha(previous_path)
    assert previous_digest == 'cd3a13cf8303cc5a73383ce5bc2d8993ec5c7909b02c40237c45e320478fb565'
    previous = read(previous_path)
    verify()
    m = manifest(refresh_collection=False)
    assert m.keys() == previous.keys()
    for field in m.keys() - {'lines', 'scripts'}:
        assert m[field] == previous[field], f'{field} differs from r6'
    assert m['scripts'].keys() == previous['scripts'].keys()
    changed = {name: dict(r6=old, r7=m['scripts'][name])
               for name, old in previous['scripts'].items() if old != m['scripts'][name]}
    assert changed.keys() == {'scripts/apa_ds1port_step.py', 'scripts/apa_ds1port_seal.py',
                              'scripts/apa_ds1port_harness/recovery.py'}
    assert m['lines'].keys() == previous['lines'].keys()
    for label, old in previous['lines'].items():
        expected = old['out'].removesuffix('-r6')+'-r7'
        assert m['lines'][label] == dict(old, out=expected, argv=[*old['argv'][:-1], expected]), label

    path = ART/'STAGED_MANIFEST.json'
    save(path, m)
    digest = sha(path)
    with (ART/'STAGED_MANIFEST.sha256').open('w') as f:
        f.write(f'{digest}  {path.name}\n')
    assert check_seal() == m
    rows = {}
    env = dict(os.environ, FORGE_GPU_DRY_RUN='1', FORGE_GPU_RUN_LOG=str(scratch/'forge-r7.log'))
    with (ART/'DRY_RUNS_A7.jsonl').open('x') as receipt:
        for label,line in m['lines'].items():
            if line.get('not_runnable'):
                rows[label] = dict(out=line['out'], not_runnable=line['not_runnable'], dry_exit=None)
                continue
            res = subprocess.run(line['argv'],cwd=ROOT,env=env,text=True,capture_output=True,timeout=15)
            receipt.write(json.dumps(dict(line=label, argv=line['argv'], command=shlex.join(line['argv']),
                                          exit=res.returncode, stdout=res.stdout, stderr=res.stderr))+'\n')
            receipt.flush()
            prefix = 'forge-gpu-run: DRY RUN '
            observed = json.loads(res.stdout[len(prefix):]) if res.stdout.startswith(prefix) else {}
            passed = (res.returncode == line['expected_dry'] and not res.stderr
                      and observed.get('argv') == line['argv'][line['argv'].index('--')+1:]
                      and observed.get('would_start') is True)
            rows[label] = dict(out=line['out'], expected_dry=line['expected_dry'],
                               dry_exit=res.returncode, passed=passed)
    copies = read(ART/'TEST_READS_A5.json')
    g0 = read(ART/'G0_SOURCES.json')
    save(ART/'RESEAL_A7.json',dict(original_seal=previous_digest, new_seal=digest,
        unchanged_cpu_receipts=m['cpu_receipts'], unchanged_inputs=m['inputs'],
        unchanged_scripts={name: value for name, value in m['scripts'].items() if name not in changed},
        changed_scripts=changed, unchanged_builds=g0['builds'], unchanged_auxiliary=g0['auxiliary'],
        unchanged_export_sources_per_build=g0['source_count'],
        unchanged_test_input_copies=sum(len(row['copies']) for row in copies.values()),
        base_ok_paths=[m['lines'][label]['out'] for label in m['base_ok']], lines=rows))
    assert sha(path) == digest and all(row.get('passed', False) for row in rows.values() if 'dry_exit' in row and row['dry_exit'] is not None)
    print(sum(row.get('passed', False) for row in rows.values()),'dry runs exit 78;',len(m['suite']),'suite shards;',m['total_ids'],'IDs')


def reseal_r9(previous_path):
    from apa_ds1port_step import P1F1_TEST, check_seal
    assert sha(previous_path)=='307fa3122be7b524767b65bc8fc70a285c00908830ab9a50111b0d4770fb7b1c'
    m=read(previous_path)
    changed={
        'scripts/apa_ds1port_seal.py',
        'scripts/apa_ds1port_step.py',
        'scripts/apa_ds1port_harness/apa_ab1_arms.py',
        'scripts/apa_ds1port_harness/apa_ab1_jobs.py',
        'scripts/apa_ds1port_a9_content.py',
    }
    assert changed <= m['scripts'].keys()
    for name, digest in m['scripts'].items():
        observed=sha(ROOT/name)
        if name in changed:
            m['scripts'][name]=observed
        else:
            assert digest==observed, name
    m['scripts'][P1F1_TEST]=sha(ROOT/P1F1_TEST)
    assert m['scripts'][P1F1_TEST]=='0f1695c8abbad9c0509db89076df09f87c8583ce4349a9a25cc8e5daafc0469c'
    first=m['a9']['first']
    forward_steps={'copy', 'speed', 'copy-memory', 'logit-cell', 'logit-window', 'sptk8-memory'}
    forward=[label for label, line in m['lines'].items() if line['step'] in forward_steps]
    assert set(forward)==set(m['a9']['f_content_lines']) | set(first) | {
        label for label, line in m['lines'].items()
        if label in forward and (line['mutant'] or line['step']=='copy-memory')
    }
    next_lines=[label for label in forward if m['lines'][label]['step'] in {'copy', 'speed'}
                and m['lines'][label]['key'].split('/')[:2]==['q17', '32768']]
    suite=[label for label, line in m['lines'].items()
           if line['step']=='suite' and m['suite'][line['key']]['file']==P1F1_TEST]
    mutants=[label for label,line in m['lines'].items() if line['mutant']]
    remaining=[label for label in dict.fromkeys(forward+suite)
               if label not in first+next_lines+mutants]
    rerun=first+next_lines+remaining+mutants
    assert len(rerun)==len(set(rerun))
    for label in rerun:
        line=m['lines'][label]
        assert line['argv'][-1]==line['out'] and line['out'].endswith(('-r7','-r8'))
        line['out']=line['argv'][-1]=line['out'][:-1]+'9'
    m['a11']=dict(first=first,next=next_lines,remaining=remaining,mutants=mutants,
                  residual_rise_max_bytes=300_000_000,content_lines=m['a9']['f_content_lines'])
    path=ART/'STAGED_MANIFEST.json'
    save(path,m)
    (ART/'STAGED_MANIFEST.sha256').write_text(f'{sha(path)}  {path.name}\n')
    check_seal()


def reseal_r10(previous_path):
    from apa_ds1port_step import check_seal

    assert sha(previous_path) == 'ff68cfdbf3996f3c6c4c227269664034bfa18bfb16c6a1ec5c15416aa3d6609b'
    m = read(previous_path)
    changed = {
        'scripts/apa_ds1port_harness/append_rows.py',
        'scripts/apa_ds1port_a9_content.py',
        'scripts/apa_ds1port_seal.py',
        'scripts/apa_ds1port_step.py',
    }
    for name in changed:
        observed = sha(ROOT / name)
        assert observed != m['scripts'][name], name
        m['scripts'][name] = observed

    lines = m['lines']
    timed = [row['line'] for row in read(ROOT / 'lead/r9_overlap/RERUN_TIMED.json')['rerun']]
    assert len(timed) == len(set(timed)) and all(lines[label]['step'] == 'speed' for label in timed)
    journal = (ROOT / 'lead/r9_queue/RUNNER_R9.jsonl').read_text().splitlines()
    attempts = {row['line']: row for row in map(json.loads, (s for s in journal if s.startswith('{')))
                if 'line' in row and 'rc' in row}
    incomplete = {label for label, line in lines.items()
                  if line['out'].endswith('-r9') and (not attempts.get(label, {}).get('ran')
                  or attempts[label]['rc'] != line['expected_live'])}
    # DS1PORT A11.7 (2026), with A12.5's rerun dependencies and lead overlap receipt.
    logit_steps = {'logit-cell', 'logit-window'}
    append_steps = logit_steps | {'append-rows', 'copy', 'copy-memory', 'speed'}
    first = [label for label, line in lines.items() if not line['mutant'] and line['step'] in logit_steps]
    mutants = [label for label, line in lines.items() if line['mutant']]
    remaining = [label for label, line in lines.items() if label not in first and not line['mutant']
                 and (line['step'] in append_steps or label in incomplete or label in timed)]
    rerun = first + remaining + mutants
    assert len(rerun) == len(set(rerun)) and not set(rerun).intersection(m['a11']['first'])
    for label in rerun:
        line = lines[label]
        assert not line.get('not_runnable') and line['argv'][-1] == line['out']
        assert line['out'].endswith(('-r7', '-r8', '-r9'))
        line['out'] = line['argv'][-1] = line['out'][:-1] + '10'
    assert all(lines[label]['step'] in append_steps for label in first + remaining)
    m['a12'] = dict(first=first, remaining=remaining, mutants=mutants, timed=timed,
                    content_lines=first + remaining,
                    md6_logit_rule='exit 1, or exit 2 with a CUDA error traceback through append_pitched')
    path = ART / 'STAGED_MANIFEST.json'
    save(path, m)
    (ART / 'STAGED_MANIFEST.sha256').write_text(f'{sha(path)}  {path.name}\n')
    check_seal()


def reseal_r11(previous_path):
    from apa_ds1port_step import check_seal
    # DS1PORT A12.5 reseal_r10 (2026), with A13.5's mutant-only re-run set.

    assert sha(previous_path) == 'd149f2e2c4073aa4ce238776bf376a5cbedcbc0bd448d6015270a7f3cf8f6550'
    m = read(previous_path)
    changed = {
        'scripts': {'scripts/apa_ds1port_build.py', 'scripts/apa_ds1port_seal.py', 'scripts/apa_ds1port_step.py'},
        'cpu_receipts': {'BUILD_MD6.json', 'G0_SOURCES.json'},
    }
    for field, base in (('scripts', ROOT), ('cpu_receipts', ART), ('inputs', ROOT)):
        for name, digest in m[field].items():
            observed = sha(base / name)
            if name in changed.get(field, ()):
                assert observed != digest, name
                m[field][name] = observed
            else:
                assert observed == digest, name
    record = read(ART / 'BUILD_MD6.json')
    assert read(ART / 'G0_SOURCES.json')['builds']['MD6'] == dict(module=record['module_sha256'],
                                                                 source_receipt='BUILD_MD6.json')
    lines = m['lines']
    mutants = [label for label, line in lines.items() if line['mutant']]
    first = [label for label in mutants if not lines[label]['step'].startswith('logit-')]
    logit = [label for label in mutants if lines[label]['step'].startswith('logit-')]
    assert len(first) == 6 and len(logit) == 25
    for label in first + logit:
        line = lines[label]
        assert line['expected_live'] == 1 and line['argv'][-1] == line['out'] and line['out'].endswith('-r10')
        line['out'] = line['argv'][-1] = line['out'].removesuffix('-r10') + '-r11'
    m['a13'] = dict(first=first, logit=logit, mutants=first + logit,
                    mutant_rule='exit 1 with mutation-mismatch.json; any other exit fails the line')
    path = ART / 'STAGED_MANIFEST.json'
    save(path, m)
    (ART / 'STAGED_MANIFEST.sha256').write_text(f'{sha(path)}  {path.name}\n')
    check_seal()


def reseal_r12(previous_path):
    from apa_ds1port_step import check_seal
    # Project-Tensor DS1PORT A12.5 and A13.5 (2026), with A14's compact timing and null lines.

    assert sha(previous_path) == '8e107cf5fae96ca8c2632452bd01837fa5cd262cff10d2ea9b43412fcfab1fd4'
    m = read(previous_path)
    changed = {'scripts/apa_ds1port_harness/compact_timing.py', 'scripts/apa_ds1port_score.py',
               'scripts/apa_ds1port_step.py', 'scripts/apa_ds1port_seal.py'}
    assert changed <= m['scripts'].keys()
    for field, base in (('scripts', ROOT), ('cpu_receipts', ART), ('inputs', ROOT)):
        for name, digest in m[field].items():
            observed = sha(base / name)
            if field == 'scripts' and name in changed:
                assert observed != digest, name
                m[field][name] = observed
            else:
                assert observed == digest, name

    registration = m['compact_timing']
    per_geometry = {'q17': {2048: 8192, 8192: 8192, 32768: 1024}, 'q4': {2048: 2048, 8192: 2048}}
    repeats = {f'{entry}/{model}/{length}': per_geometry[model][length]
               for entry in registration['entries'] for model, lengths in registration['cells'].items()
               for length in lengths}
    registration.update(repeats=repeats, warmup_min_ms=1000, sub_loops=8,
                        null_arm_orders=[['A1', 'A2'], ['A2', 'A1']], null_upper95_max=1.05)
    lines = m['lines']
    timing = {label: line for label, line in lines.items() if line['step'] == 'compact-timing'}
    assert timing.keys() == {f"compact-timing-{cell.replace('/', '-')}-{block:02d}"
                             for cell in repeats for block in range(1, 13)}
    for label, line in timing.items():
        argv = line['argv']
        assert argv[-1] == line['out'] and line['out'].endswith(f'/{label}-r7')
        line['out'] = argv[-1] = line['out'].removesuffix('-r7') + '-r12'
        null_label = label.replace('compact-timing-', 'compact-null-', 1)
        null_key = line['key'] + '/aa'
        null_out = str(Path(line['out']).with_name(null_label + '-r12'))
        null_argv = argv.copy()
        null_argv[argv.index('--label') + 1] = 'ds1port-' + null_label
        null_argv[argv.index('--key') + 1] = null_key
        null_argv[-1] = null_out
        assert null_label not in lines
        lines[null_label] = dict(line, key=null_key, out=null_out, argv=null_argv)
    path = ART / 'STAGED_MANIFEST.json'
    save(path, m)
    (ART / 'STAGED_MANIFEST.sha256').write_text(f'{sha(path)}  {path.name}\n')
    check_seal()


def reseal_r13(previous_path):
    from apa_ds1port_step import check_seal
    # Project-Tensor DS1PORT A14.5 (2026), with A14r2.4's tri-only addition and P/B supersession.
    assert sha(previous_path) == '9b677c35bdf48733efd4f6ded015a90c39445448ffc1b6186d0e79bd8e623f6a'
    m = read(previous_path)
    changed = {'scripts/apa_ds1port_harness/compact_timing.py', 'scripts/apa_ds1port_score.py',
               'scripts/apa_ds1port_step.py', 'scripts/apa_ds1port_seal.py'}
    assert changed <= m['scripts'].keys()
    for field, base in (('scripts', ROOT), ('cpu_receipts', ART), ('inputs', ROOT)):
        for name, digest in m[field].items():
            observed = sha(base / name)
            if field == 'scripts' and name in changed:
                m[field][name] = observed
            else:
                assert observed == digest, name

    registration = m['compact_timing']
    # Project-Tensor DS1PORT whole-model speed gate (2026), with A14r2.1's three distinct arms.
    registration.update(tri_blocks=36, tri_arm_orders=list(permutations((('B', 'A1'), ('B', 'A2'), ('P', '')))))
    lines = m['lines']
    timing = {label: line for label, line in lines.items() if label.startswith('compact-timing-')}
    assert timing.keys() == {f"compact-timing-{cell.replace('/', '-')}-{block:02d}"
                             for cell in registration['repeats'] for block in range(1, 13)}
    for label, line in timing.items():
        assert line['out'].endswith(f'/{label}-r12') and label not in m['base_ok']
        line['not_runnable'] = 'superseded by A14 round 2'
    for cell in registration['repeats']:
        for block in range(1, registration['tri_blocks'] + 1):
            label = f"compact-tri-{cell.replace('/', '-')}-{block:02d}"
            key = f'{cell}/{block:02d}/tri'
            out = f'artifacts/apa_ds1port_impl/gpu/{label}-r13'
            assert label not in lines and label not in m['base_ok']
            argv = ['forge-gpu-run', '--min', '90', '--max', '540', '--label', 'ds1port-' + label,
                    '--', 'timeout', '210s', 'python3', '-B', '-P', 'scripts/apa_ds1port_step.py',
                    'compact-timing', '--key', key, '--out', out]
            lines[label] = dict(step='compact-timing', key=key, mutant='', argv=argv, out=out,
                                expected_live=0, expected_dry=78)
    path = ART / 'STAGED_MANIFEST.json'
    save(path, m)
    (ART / 'STAGED_MANIFEST.sha256').write_text(f'{sha(path)}  {path.name}\n')
    check_seal()


def reseal_r14(previous_path):
    from apa_ds1port_step import check_seal
    # Project-Tensor DS1PORT reseal_r13 (2026) supplies the seal pattern; A14r5 changes existing argv in place.
    assert sha(previous_path) == '6a169942e0aa234d1e2a20dacd3b3fdbc961c29dc8b0d736a50b2dd9866d7da3'
    m = read(previous_path)
    for name in ('scripts/apa_ds1port_step.py', 'scripts/apa_ds1port_seal.py'):
        digest = sha(ROOT / name)
        assert m['scripts'][name] != digest, name
        m['scripts'][name] = digest

    lines = {label: line for label, line in m['lines'].items() if label.startswith('compact-tri-')}
    assert len(lines) == 360
    for label, line in lines.items():
        argv = line['argv']
        ceiling = argv.index('--max') + 1
        limit = argv.index('--') + 2
        assert argv[ceiling] == '540' and argv[limit - 1:limit + 1] == ['timeout', '210s'], label
        assert argv[-2:] == ['--out', line['out']] and line['out'].endswith(f'/{label}-r13'), label
        argv[ceiling] = '900'
        argv[limit] = '600s'
        line['out'] = argv[-1] = line['out'].removesuffix('-r13') + '-r14'
    path = ART / 'STAGED_MANIFEST.json'
    save(path, m)
    (ART / 'STAGED_MANIFEST.sha256').write_text(f'{sha(path)}  {path.name}\n')
    check_seal()



def reseal_r15(previous_path):
    from apa_ds1port_step import check_seal

    # DS1PORT reseal_r14 (2026) supplies the predecessor hash and in-place argv update.
    assert sha(previous_path) == 'abc42a92c31efa3015231d931e4c890c59f3e67d4d3df6f7d0c856bb12bcd0a6'
    m = read(previous_path)
    wanted = dict.fromkeys(('status', 'identity', 'distinct', 'prefix', 'recovery',
                            'append-rows', 'compact', 'copy-memory'), 1)
    wanted.update({'logit-cell': 5, 'logit-window': 20, 'copy': 5, 'sptk8-memory': 4,
                   'speed': 60, 'compact-timing': 360})
    counts = Counter()
    suffixes = Counter()
    for label, line in m['lines'].items():
        step = line['step']
        if line['mutant'] or step not in wanted or (step == 'compact-timing' and not line['key'].endswith('/tri')):
            continue
        argv, out = line['argv'], line['out']
        prefix, suffix = out.rsplit('-', 1)
        assert argv[-2:] == ['--out', out] and Path(prefix).name == label, label
        counts[step] += 1
        suffixes[suffix] += 1
        line['out'] = argv[-1] = prefix + '-r15'
    assert counts == wanted and suffixes == {'r7': 6, 'r9': 4, 'r10': 92, 'r14': 360}
    for stem in ('step', 'seal', 'h1', 'bind'):
        name = f'scripts/apa_ds1port_{stem}.py'
        digest = sha(ROOT/name)
        assert m['scripts'][name] != digest, name
        m['scripts'][name] = digest

    payload = ART/'r15b_staging/payload/artifacts/apa_ds1port_impl'
    pins = m['cpu_receipts']
    g0_path = ART/'G0_SOURCES.json'
    assert sha(g0_path) == pins[g0_path.name]
    g0 = read(g0_path)
    builds = g0['builds']
    for arm in MERGED_COMMITS:
        name = f'BUILD_{arm}.json'
        historic = f'BUILD_{arm}_r14.json'
        assert sha(ART/name) == pins[name]
        assert builds[arm]['source_receipt'] == name and historic not in pins
        (ART/historic).write_bytes((ART/name).read_bytes())
        pins[historic] = pins[name]
        builds[f'{arm}_r14'] = dict(builds[arm], source_receipt=historic)
        record = read(payload/name)
        assert record['arm'] == arm and record['copied_sha256'] == record['module_sha256']
        (ART/name).write_bytes((payload/name).read_bytes())
        pins[name] = sha(ART/name)
        builds[arm] = dict(module=record['module_sha256'], source_receipt=name)
    name = read(ART/'BUILD_P.json')['binding']
    assert name == 'BINDING_R15.json' and name not in pins
    binding = read(payload/name)
    assert binding['build_P'] == builds['P']['module'] and not binding['totals'].get('refused')
    (ART/name).write_bytes((payload/name).read_bytes())
    pins[name] = sha(ART/name)
    save(g0_path, g0)
    pins[g0_path.name] = sha(g0_path)

    path = ART/'STAGED_MANIFEST.json'
    save(path, m)
    (ART/'STAGED_MANIFEST.sha256').write_text(f'{sha(path)}  {path.name}\n')
    check_seal()


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    if sys.argv[1:] == ['--check-seal']:
        from apa_ds1port_step import check_seal
        check_seal()
        print('Manifest, dependencies, modules and exported sources match.')
    elif sys.argv[1:] == ['--collection-catalogue']:
        print(json.dumps(suite_catalogue(), indent=1))
    elif sys.argv[1:] == ['--verify-only']:
        verify()
    elif len(sys.argv) == 4 and sys.argv[1] == '--reseal-r7':
        reseal(Path(sys.argv[2]), Path(sys.argv[3]))
    elif len(sys.argv) == 3 and sys.argv[1] == '--reseal-r9':
        reseal_r9(Path(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == '--reseal-r10':
        reseal_r10(Path(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == '--reseal-r11':
        reseal_r11(Path(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == '--reseal-r12':
        reseal_r12(Path(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == '--reseal-r13':
        reseal_r13(Path(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == '--reseal-r14':
        reseal_r14(Path(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == '--reseal-r15':
        reseal_r15(Path(sys.argv[2]))
    else:
        sys.exit('usage: apa_ds1port_seal.py --check-seal | --collection-catalogue | --verify-only | --reseal-r7 R6_MANIFEST SCRATCH | --reseal-r9 R8C_MANIFEST | --reseal-r10 R9_MANIFEST | --reseal-r11 R10_MANIFEST | --reseal-r12 R11_MANIFEST | --reseal-r13 R12_MANIFEST | --reseal-r14 R13_MANIFEST | --reseal-r15 R14_MANIFEST')
