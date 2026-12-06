"""Execute one sealed DS1PORT job, keeping each build in its own interpreter."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts/apa_ds1port_impl'
H=ROOT/'scripts/apa_ds1port_harness'
ROLES=('FLASH','SP','SP-tk8')
P1F1_TEST='tensor_cuda/tests/test_apa_p1f1_cpu.py'
P1F1_NON_PACKED='APA_P1F1_NON_PACKED_MODULE'

def read(path):
    return json.loads(path.read_text())

def write(path,value):
    with path.open('x') as out:
        json.dump(value,out,indent=2)
        out.write('\n')

def check_seal():
    def check(path, expected):
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest() != expected:
                raise ValueError(f'sealed digest mismatch at {path}')
    path = ART/'STAGED_MANIFEST.json'
    digest, name = (ART/'STAGED_MANIFEST.sha256').read_text().split()
    assert name == path.name
    check(path, digest)
    manifest = read(path)
    for base, field in [(ART,'cpu_receipts'),(ROOT,'scripts'),(ROOT,'inputs')]:
        for filename, expected in manifest[field].items():
            check(base/filename, expected)
    source_map = read(ART/'G0_SOURCES.json')
    for name, expected in source_map['auxiliary'].items():
        check(ROOT/name, expected)
    check(ART/source_map['patch_file'], source_map['patch'])
    for build in source_map['builds'].values():
        record = read(ART/build['source_receipt'])
        module = ROOT/record['module']
        check(module, build['module'])
        for filename, expected in record['source_sha256'].items():
            check(module.parents[2]/filename, expected)
    return manifest


def kill(fields):
    """Return the killed and compact-changed field names of a distinct mutant comparison."""
    # Killed = output differs from the reference (DeMillo, Lipton and Sayward 1978); prefix rule DS1PORT A6, compact admission A13.2 (2026).
    killed=[f['name'] for f in fields if f['mismatches']]
    compact=[f['name'] for f in fields if not f['B_compact']]
    if not killed:
        raise ValueError('mutant kill refused: no field differs from the B reference')
    if not any(n.startswith('B2_H4_KV1_S257') for n in killed):
        raise ValueError('mutant kill refused: no killed field starts with B2_H4_KV1_S257')
    unkilled=[n for n in compact if n not in killed]
    if unkilled:
        raise ValueError(f'mutant kill refused: compact reference differs from B without a candidate mismatch: {unkilled}')
    return killed,compact


def worker(step,key,role):
    from port_runtime import arm,boot,OUT,put
    from types import SimpleNamespace
    if step in ('suite','tickets','status'):
        import pytest
        import apa_ds1port_pytest as capture
        enum=read(ART/'STAGED_MANIFEST.json')
        selector=None
        if step=='suite':
            shard=enum['suite'][key]
            targets=[shard['file']]
            selector=capture.Shard(shard['full_file_ids'],shard['ids'])
        elif step=='tickets':
            targets=['tensor_cuda/tests/test_apa_p1_'+f+'.py' for f in ('tickets','early_counter','exact_tie')]
        else:targets=['tensor_cuda/tests/test_eng5s_status_checks.py']
        import tensor_cuda as tc
        assert Path(tc._C.__file__).resolve()==ROOT/read(ART/f'BUILD_{arm()}.json')['module']
        result=OUT/(arm()+'-suite.json')
        recorder=capture.Recorder(result)
        rc=pytest.main(['-q','--tb=short','-c','pyproject.toml','-p','no:cacheprovider','--basetemp',os.environ['TMPDIR']+'/pytest',*targets],
                       plugins=[recorder]+([selector] if selector else []))
        if step=='suite':
            assert rc in (0,1) and recorder.ids==shard['ids'] and set(recorder.phases)==set(recorder.ids)
        elif rc!=0:return 2
        if step=='tickets' and arm()=='P_hooks':
            import replay
            replay.tickets()
        return 0
    import replay
    if step=='append-rows':
        from append_rows import run
        return run()
    if step=='compact':replay.compact()
    elif step in ('prefix','device-restore'):
        return replay.prefix(require_two_devices=step=='device-restore')
    elif step=='recovery':
        import recovery
        recovery.run()
    elif step=='compact-timing':
        from compact_timing import run
        run(key,role,read(ART/'STAGED_MANIFEST.json')['compact_timing'])
    elif step in ('identity','distinct'):
        import GPU
        if step=='identity':
            from IDENTITY_COPY import identity
            identity(None)
        else:GPU.distinct()
        equal=GPU.finish()
        if arm().startswith('MD') and not equal:
            r=read(OUT/(arm()+'-comparison.json'))
            killed,compact=kill(r['fields'])
            put(OUT/'mutation-mismatch.json',dict(mutant=arm(),fields=killed,b_compact_false=compact,
                mutation=read(ART/f'BUILD_{arm()}.json')['mutation']))
            return 1
        if not equal:return 2
    else:
        model,value,*_=key.split('/')
        model={'q17':'Qwen3-1.7B','q4':'Qwen3-4B'}[model]
        if step.startswith('logit'):
            from DS1_GPU_RUNNER import logits
            same=logits(SimpleNamespace(model=model,S=int(value) if step=='logit-cell' else None,
                                   window=int(value) if step=='logit-window' else 0,reference=arm()=='B'))
            if arm()=='MD6' and same is False:
                put(OUT/'mutation-mismatch.json',dict(mutant=arm(),comparison='full-width teacher-forced logits',
                    key=key,mutation=read(ART/'BUILD_MD6.json')['mutation']))
                return 1
        elif step=='sptk8-memory':
            from apa_ab1_jobs import sptk8_memory
            sptk8_memory(model,int(value),key.split('/')[2],replay.speed_or_copy)
        else:replay.speed_or_copy(model,int(value),step,role)
    return 0

def main():
    check=subprocess.run(['forge-gpu-lease-check','--require-held'])
    if check.returncode:return check.returncode
    p=argparse.ArgumentParser()
    p.add_argument('step')
    p.add_argument('--key',default='')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--mutant',default='')
    p.add_argument('--worker',action='store_true')
    p.add_argument('--role',default='')
    a=p.parse_args()
    if a.worker:return worker(a.step,a.key,a.role)
    manifest=check_seal()
    line=a.out.name.removesuffix('-r7').removesuffix('-r8').removesuffix('-r9').removesuffix('-r10').removesuffix('-r11').removesuffix('-r12').removesuffix('-r13').removesuffix('-r14').removesuffix('-r15')
    job=manifest['lines'][line]
    if (a.step,a.key,a.mutant)!=(job['step'],job['key'],job['mutant']) or a.out.resolve()!=ROOT/job['out']:
        raise ValueError('arguments differ from sealed line')
    if job.get('not_runnable'):
        raise ValueError(job['not_runnable'])
    if job.get('live_blocker'):
        raise ValueError(job['live_blocker'])
    if a.step in ('suite','tickets','status'):
        sys.path.insert(0,str(H.parent))
    if a.mutant:
        for label in manifest['base_ok']:
            prior=manifest['lines'][label]
            assert read(ROOT/prior['out']/'exit.json')['exit']==prior['expected_live'],label
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    if a.step=='speed':
        idx=int(a.key.split('/')[-1])-1
        runs=[('B' if r=='FLASH' else 'P',r) for r in list(itertools.permutations(ROLES))[idx%6]]
    elif a.step=='copy':runs=list(itertools.product(('B','P'),ROLES[1:]))
    elif a.step=='sptk8-memory':runs=[(a.key.split('/')[-1],'SP-tk8')]
    elif a.step=='copy-memory':runs=[('B','SP-tk8')]
    elif a.step=='compact-timing':
        block=int(a.key.split('/')[3])
        registration=manifest['compact_timing']
        if a.key.endswith('/aa'):
            runs=[('B',role) for role in registration['null_arm_orders'][(block-1)%2]]
        elif a.key.endswith('/tri'):
            orders=registration['tri_arm_orders']
            runs=[tuple(arm) for arm in orders[(block-1)%len(orders)]]
        else:
            runs=[(build,'') for build in registration['arm_orders'][(block-1)%2]]
    elif a.step=='tickets':runs=[('B_hooks',''),('P_hooks','')]
    elif a.step in ('prefix','recovery','device-restore'):runs=[('P','')]
    else:runs=[('B',''),(a.mutant or 'P','')]
    code=0
    arm_codes=[]
    for build,role in runs:
        record=read(ART/f'BUILD_{build}.json')
        module=ROOT/record['module']
        tree=module.parents[2]
        import hashlib
        for file,digest in [(module,record['module_sha256']),*((tree/n,d) for n,d in record['source_sha256'].items())]:
            with file.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,file
        interop='B' if build.startswith('B') else 'P'
        helper=ROOT/record.get('helper_dir', str(Path('tensor_cuda/build-ds1port')/interop))
        scratch=tempfile.mkdtemp(prefix='ds1port_impl_'+line+'_',dir='/tmp')
        env=dict(os.environ,DS1PORT_OUT=str(out),DS1PORT_STEP=a.step,DS1PORT_ARM=build,
            PYTHONPATH=os.pathsep.join(map(str,[tree/'tensor_cuda',tree/'tensor_cuda/tensor_cuda',tree/'tc_signal',tree,helper,H,H.parent])),
            TMPDIR=scratch,TRITON_CACHE_DIR=scratch+'/triton',TORCHINDUCTOR_CACHE_DIR=scratch+'/inductor',
            HF_HUB_OFFLINE='1',PYTHONPYCACHEPREFIX=scratch+'/pycache',PYTHONDONTWRITEBYTECODE='1',
            PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
            TC_APA_SP='1',APA_AB1_OUT=str(out))
        if a.step=='tickets':env['APA_P1_GPU']='1'
        cmd=[sys.executable,'-B','-P',str(Path(__file__).resolve()),a.step,'--key',a.key,'--role',role,'--worker','--out',str(out)]
        if a.step in ('suite','tickets','status'):
            from apa_ds1port_test_inputs import commands
            targets=([manifest['suite'][a.key]['file']] if a.step=='suite' else
                     ['tensor_cuda/tests/test_apa_p1_early_counter.py'] if a.step=='tickets' else
                     ['tensor_cuda/tests/test_eng5s_status_checks.py'])
            if targets==[P1F1_TEST]:
                env.pop(P1F1_NON_PACKED,None)
                if build=='P':
                    env[P1F1_NON_PACKED]=str(ROOT/read(ART/'BUILD_P_nonpacked.json')['module'])
                cmd=['bwrap','--bind','/','/','--dev-bind','/dev','/dev',
                     '--ro-bind',str(ROOT/P1F1_TEST),str(tree/P1F1_TEST),'--',*cmd]
            else:
                cmd=commands(read(ART/'TEST_READS_A5.json'),build,targets)+cmd
        with (out/f'{build}-{role or a.step}.log').open('x') as log:
            code=subprocess.run(cmd,cwd=tree,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        arm_codes.append(dict(build=build,role=role,returncode=code))
        if code:break
    write(out/'arm_codes.json',dict(line=line,arms=arm_codes))
    if a.step=='suite' and code==0:
        from apa_ds1port_compare import compare_suite
        b,p=(read(out/f'{build}-suite.json') for build in ('B','P'))
        pair=compare_suite(b,p)
        if manifest['suite'][a.key]['file']==P1F1_TEST:
            node=P1F1_TEST+'::test_r9_non_packed_module_raises_clear_error_before_allocating'
            if node in manifest['suite'][a.key]['ids']:
                b_call,p_call=(data['phases'][node]['call'] for data in (b,p))
                expected={f'{node}/call/outcome',f'{node}/call/reason'}
                if (b_call==dict(outcome='skipped',reason='Skipped: TensorCUDA build product absent: non-packed module')
                        and p_call==dict(outcome='passed')):
                    pair['expected_differences']=sorted(expected.intersection(pair['differences']))
                    pair['differences']=[field for field in pair['differences'] if field not in expected]
                else:
                    pair['differences'].append(f'{node}/A11.5 arm outcomes')
        write(out/'pair.json',pair)
        if pair['differences']:code=2
    if a.mutant and (code!=1 or not (out/'mutation-mismatch.json').exists()):code=2
    write(out/'exit.json',dict(line=line,exit=code,arms=runs))
    return code

if __name__=='__main__':
    try:result=main()
    except Exception:
        import traceback
        traceback.print_exc()
        result=2
    sys.exit(result)
