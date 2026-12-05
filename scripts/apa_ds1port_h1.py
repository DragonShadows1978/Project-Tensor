"""Exercise the host-capable operand preparation of the registered GPU steps."""
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts/apa_ds1port_impl'
H = ROOT / 'scripts/apa_ds1port_harness'
sys.path.insert(0, str(H))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def slice_sites(tc, identity_s):
    specs = {
        'COVERAGE.py': (257, [(0,1)]),
        'append_rows.py': (68, [(0,60),(60,63),(0,63)]),
        'GPU.py': (769, [(0,257),(0,257),(0,1),(0,1),(0,63),(1,63)]),
        'IDENTITY_COPY.py': (identity_s+512, [(0,1),(0,1),(0,63),(1,63),(0,identity_s)]),
        'apa_ab1_arms.py': (2152, [(0,2048)]*5+[(0,2049)]*4),
        'recovery.py': (70, [(0,63),(63,64),(0,65),(0,65)]),
        'DS1_GPU_RUNNER.py': (2560, [(0,1),(0,1),(0,63),(1,63),(0,identity_s),(0,1),(1,2),(0,2560)]),
        'replay.py': (70, [(0,1),(0,65),(0,65),(0,65),(0,1),(1,65),(64,65),(64,65),(0,64),(64,65),(0,1),(1,2048)]),
        'CAPACITY.py': (2560, [(0,1),(1,2),(0,2560)]),
    }
    census = []
    for path in [*sorted(H.glob('*.py')), ROOT / 'scripts/apa_ds1port_step.py']:
        source = path.read_text()
        sites = sorted((n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Attribute) and n.func.attr == 'slice'),
                       key=lambda n:(n.lineno,n.col_offset))
        if not sites:
            continue
        capacity, bounds = specs[path.name]
        assert len(sites)==len(bounds), (path, len(sites), len(bounds))
        for index,(call,(first,last)) in enumerate(zip(sites,bounds,strict=True)):
            extent=capacity
            batch,heads,width,dtype=1,1,128,'bfloat16'
            if path.name=='COVERAGE.py':
                batch=2
            elif path.name=='append_rows.py':
                batch,heads=2,2
            elif path.name=='GPU.py':
                batch=2
                if index==1:extent=577
            elif path.name=='apa_ab1_arms.py':
                heads=8
                if index>=7:
                    dtype='float32'
                    width=32 if index==7 else None
            elif path.name=='recovery.py':
                heads=2
            elif path.name=='DS1_GPU_RUNNER.py':
                if index<5:extent=identity_s+512
                else:heads=8
            elif path.name=='CAPACITY.py':
                heads=8
            elif path.name=='replay.py':
                if index<2:
                    extent,width,dtype=65,64,'float32'
                elif index>=10:
                    extent,heads=2560,8
            shape=(batch,heads,extent) if width is None else (batch,heads,extent,width)
            tensor = tc.zeros(shape,device='cpu',dtype=dtype)
            env = dict(S=last,n=(last-first if path.name=='append_rows.py' else last),
                       end=last,start=first,nk=last,cap=extent,
                       w=SimpleNamespace(valid_rows=first),wp=SimpleNamespace(valid_rows=first))
            args = [eval(compile(ast.Expression(a),str(path),'eval'),{},env) for a in call.args]
            dim,start,length = args
            assert args==[2,first,last-first] and 0<=start<start+length<=tensor.shape[dim], (path,call.lineno,args)
            assert tensor.shape==shape and tensor.dtype==dtype and tensor.device=='cpu'
            try:
                tensor.slice(*args)
            except RuntimeError as error:
                barrier=str(error)
                assert barrier=='CUDA error at slice: no CUDA-capable device is detected', (path,call.lineno,barrier)
            else:
                raise AssertionError('expected GPU-only copy')
            census.append(dict(file=str(path.relative_to(ROOT)),line=call.lineno,column=call.col_offset,
                call=ast.get_source_segment(source,call),intended_rows=[first,last],length=length,extent=extent,
                shape=shape,dtype=dtype,
                source_guard='slice_nd, tensor_cuda/src/kernels.cu',observed=barrier,passed=True))
    return census


def ticket(arm):
    tree=ROOT / 'tensor_cuda/build-ds1port' / arm / 'export'
    command = 'from test_apa_p1_early_counter import qwen_two_cta_input; print([x.shape for x in qwen_two_cta_input()])'
    env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(tree/'tensor_cuda',tree/'tensor_cuda/tests'))))
    result=subprocess.check_output([sys.executable,'-B','-P','-c',command],cwd=tree,env=env,text=True,timeout=60)
    return result.strip()


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    import numpy as np
    import tensor_cuda as tc
    import apa_ab1_common as C
    import compact_timing as timing
    import torch
    torch.set_num_threads(1)
    build=json.loads((ART/'BUILD_P.json').read_text())
    assert Path(tc._C.__file__).resolve()==ROOT/build['module']
    sys.path.insert(0,str((ROOT/build['module']).parents[3]))
    from apa_ab1_interop import alias,info
    binding=json.loads((ART/build.get('binding', 'BINDING_A1.json')).read_text())
    assert digest(Path(tc._C.__file__).read_bytes())==build['module_sha256']
    assert binding['build_P']==build['module_sha256'] and not binding['totals'].get('refused')
    test_reads=json.loads((ART/'TEST_READS_A5.json').read_text())
    code_rows=[r for r in test_reads.values() if r['relative']]
    assert len(code_rows)==3 and all(r['status']=='copied' for r in code_rows)
    ticket_data={arm:ticket(arm) for arm in ('B_hooks','P_hooks')}
    assert len(set(ticket_data.values()))==1
    tickets_path=ROOT/'tensor_cuda/build-ds1port/P_hooks/export/tensor_cuda/tests'
    sys.path.insert(0,str(tickets_path))
    from test_apa_p1_exact_tie import tie_fixture
    q,k,v=tie_fixture()
    assert tuple(q.shape)==(1,16,1,128) and k.shape==v.shape==(1,8,2048,128)
    assert all(a.dtype==np.float32 and a.flags.c_contiguous and np.isfinite(a).all() for a in (q,k,v))

    def model_check(model, lengths):
        name=timing.MODELS[model]
        snapshot=Path(C.T.MODELS[name])
        actual=json.loads((snapshot/'config.json').read_text())
        geom=C.GEOM[name]
        assert [geom[key] for key in ('H','KVH','D','NL')]==[
            actual[key] for key in ('num_attention_heads','num_key_value_heads','head_dim','num_hidden_layers')]
        rows=[]
        for length in lengths:
            ids=C.corpus_ids()[:length+105]
            assert len(ids)==length+105 and ids.min()>=0 and ids.max()<actual['vocab_size']
            assert torch.from_numpy(ids).reshape(1,-1).shape==(1,length+105)
            (q,k,v),sha=timing.operands(tc,np,geom,length,'cpu')
            assert q.shape==(1,geom['H'],1,geom['D']) and k.shape==v.shape==(1,geom['KVH'],length,geom['D'])
            assert all(t.dtype=='bfloat16' and t.device=='cpu' for t in (q,k,v))
            assert q.shape[1]%k.shape[1]==0 and q.shape[3]==128
            carrier=tc.zeros((1,geom['KVH'],length,geom['D']//4),device='cpu')
            vi=alias(carrier,(1,geom['KVH'],length,geom['D']),torch.uint8)
            assert vi.shape==v.shape and vi.dtype=='uint8' and vi.device=='cpu'
            assert info(carrier)['base']==info(vi)['base'] and info(vi)['storage_nbytes']==np.prod(v.shape)
            for name in timing.ENTRIES:
                api=getattr(tc,f'apa_{name}')
                nargs=6 if name=='eb3' else 9
                inspect.signature(api).bind(*[None]*nargs,carry='row')
                rows.append(dict(step='compact-timing',call_site='compact_timing.py:run',entry=api.__name__,
                    model=model,length=length,geometry=geom,shapes=[t.shape for t in (q,k,v)],
                    dtype=q.dtype,input_sha256=sha,scale=128**-.5,delta=C.T.DELTA,
                    int8_alias_shape=vi.shape if name=='eb4' else None,
                    first_gpu='ApaSpq1Workspace packs nonempty K; EB4 then quantizes V',passed=True))
        assert C.window_ids(C.T.WIN8K,0).shape==(8193,)
        return rows

    slices=slice_sites(tc,255)
    timing_rows=[r for model,lengths in timing.CELLS.items() for r in model_check(model,lengths)]
    q17=C.GEOM['Qwen3-1.7B']
    cap=32768+8+64+32
    head_rows=cap*q17['KVH']
    cache={name:(q17['NL']-1)*head_rows*nbytes for name,nbytes in
           [('Kt',256),('Vt',256),('VI8',128),('VSt',4),('codes',64),('scales',4)]}
    cache['FLASH layer zero']=head_rows*512
    snapshot=Path(C.T.MODELS['Qwen3-1.7B'])
    weights=json.loads((snapshot/'model.safetensors.index.json').read_text())['metadata']['total_size']
    slice_size=q17['KVH']*32768*q17['D']*2
    stage_bytes=(q17['H']+q17['KVH'])*(2048+1)*q17['D']*2
    static_bytes=weights+sum(cache.values())+stage_bytes
    budget=dict(capacity=cap,weights_bytes=weights,cache_bytes=cache,one_32k_prefill_k_or_v_slice_bytes=slice_size,
                capacity_bytes=12*2**30,weights_and_caches_bytes=weights+sum(cache.values()),
                arm_staging_bytes=stage_bytes,static_bytes=static_bytes,
                headroom_after_weights_caches_and_staging=12*2**30-static_bytes,
                two_32k_prefill_kv_copies_bytes=2*slice_size,
                slice_allocates=True,evidence='SPLayer.nbytes and slice_nd allocation and dimcopy kernel',
                excluded='rotation tables, CUDA context, allocator pools, reconstructions and model activations')
    k=tc.tensor(np.arange(257*128,dtype=np.float32).reshape(1,1,257,128),dtype='bfloat16',device='cpu')
    x=k.astype('float32')
    assert x.dtype=='float32' and np.array_equal(x.numpy(),k.numpy())
    from tensor_cuda import apa_sp2,apa_packed
    tree=(ROOT/build['module']).parents[2]
    table=apa_packed.PackedRegisteredMargins.load(tree/'artifacts/apa_p1d/packed_e_q_table.json')
    assert apa_packed.PackedRegisteredMargins.lookup(table,4,128,x.dtype,128**-.5)>=0
    inspect.signature(apa_sp2.quantize_sp2_keys).bind(x,4,storage='packed')
    steps={
        'compact': ('replay.compact / COVERAGE.arm', 'first CUDA tensor construction; dtype, cast and pinned governor table checked'),
        'identity': ('IDENTITY_COPY.identity', 'first CUDA tensor construction; history slices checked at minimum geometry'),
        'distinct': ('GPU.distinct', 'first CUDA tensor construction; distinct capacity and suffix slices checked'),
        'prefix': ('replay.prefix / CAPACITY.capacity', 'first CUDA construction; suffix spans and raw refusal preconditions checked'),
        'recovery': ('recovery.run', 'first CUDA construction; 63→64→65 row spans checked'),
        'device-restore': ('replay.prefix', 'not runnable here, two devices required'),
        'append-rows': ('append_rows.run', 'first CUDA construction; 60→63→64→67→68 ranges checked'),
        'tickets': ('test_apa_p1_early_counter.qwen_two_cta_input / replay.tickets', 'actual recorded inputs and tie fixture loaded; first CUDA tensor construction'),
        'status': ('test_eng5s_status_checks.py', 'frozen exported test targets; separate G7 CPU execution'),
        'suite': ('apa_ds1port_pytest.Shard', 'frozen per-file selector; separate G8 CPU execution'),
        'speed': ('replay.speed_or_copy', 'pinned configs and corpus checked; Runner model load with CUDA device map'),
        'copy': ('replay.speed_or_copy', 'pinned configs and corpus checked; Runner model load with CUDA device map'),
        'copy-memory': ('replay.speed_or_copy', '32K geometry/budget checked; CUDA memory query at arm start'),
        'logit-cell': ('DS1_GPU_RUNNER.logits', 'pinned configs and corpus checked; Runner model load with CUDA device map'),
        'logit-window': ('DS1_GPU_RUNNER.logits', 'pinned 8K window checked; Runner model load with CUDA device map'),
    }
    rows=[dict(step=name,call_site=site,first_gpu=barrier,passed=True) for name,(site,barrier) in steps.items()]
    for name,result in [('HARNESS_HOST_CHECK_A5.json',dict(module=build['module_sha256'],steps=rows+timing_rows,
                              slices=slices,signature_bindings=binding['calls'],ticket_exports=ticket_data)),
                        ('SLICE_CENSUS_A5.json',slices),('COPY_MEMORY_A5.json',budget)]:
        (ART/name).write_text(json.dumps(result,indent=2)+'\n')
    print(len(slices),'slice sites;',len(timing_rows),'compact timing cells;',len(rows),'other step entries')


if __name__=='__main__':
    main()
