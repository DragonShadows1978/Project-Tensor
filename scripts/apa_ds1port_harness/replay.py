"""Registered compact, pitched, copy, timing, and device witnesses."""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from port_runtime import ART, OUT, ROOT, arm, boot, build_record, put, sha, space

def arrays(tag,values):
    import numpy as np
    path=OUT/f'{arm()}-{tag}.npz'
    space()
    with path.open('xb') as f:np.savez_compressed(f,**values)
    if arm()=='B':return
    with np.load(OUT/f'B-{tag}.npz') as b:
        assert set(b.files)==set(values)
        for key,val in values.items():
            assert val.dtype==b[key].dtype and val.shape==b[key].shape
            assert np.array_equal(b[key],val),(tag,key)

def compact():
    import COVERAGE
    import GPU
    tc,torch,np,A,C,J=boot()
    model=arm()
    COVERAGE.arm(model)
    coverage=OUT/'coverage'
    with np.load(coverage/f'{model}.npz') as z:
        values={key:z[key] for key in z.files}
        assert all(np.array_equal(values['noop_before/'+str(i)],values['noop_after/'+str(i)]) for i in (0,1))
        arrays('coverage',values)
    rng=np.random.default_rng(20261130)
    def make(shape,dt):
        return tc.tensor(rng.normal(size=shape).astype(np.float32),dtype=dt)
    result={};errors={}
    def save(tag,fn):
        try:r=fn()
        except (RuntimeError,ValueError,TypeError) as e:
            errors[tag]=dict(type=type(e).__name__,message=str(e))
            return
        for i,t in enumerate(r if isinstance(r,tuple) else (r,)):
            if t is not None:result[tag+'/'+str(i)]=GPU.bits(t,torch)
    for dt in ('float32','bfloat16'):
        for d in (64,128):
            k=make((1,1,65,d),dt)
            for fmt in ('int4','tq4'):
                tag=f'{dt}/{d}/{fmt}'
                tmp=k.slice(2,0,1);w=tc.ApaSpq1Workspace(tmp,70,fmt=fmt)
                w.append(k);w.append(k)
                for key,t in [('codes',w.codes),('scales',w.scales)]:
                    result[tag+'/'+key]=GPU.bits(t,torch)[:,:,:65].copy()
                save(tag+'/refuse-rebind',lambda:w.append(k.slice(2,0,65)))
    from tensor_cuda import apa_packed,apa_sp2
    k=make((1,1,257,128),'bfloat16');v=make(k.shape,'bfloat16')
    q=make((1,2,1,128),'bfloat16')
    w=tc.ApaSpq1Workspace(k,257,fmt='tq4');vi,vs=tc.apa_eb2b_quantize(v)
    for carry in ('implicit','partition','row'):
        kw={} if carry=='implicit' else dict(carry=carry)
        save('eb3/'+carry,lambda:tc.apa_eb3(q,k,v,w,.125,8.1,diagnostics=True,**kw)[:5])
        save('eb4/'+carry,lambda:tc.apa_eb4(q,k,v,vi,vs,w,.125,8.1,.05,diagnostics=True,**kw)[:12])
    save('eb2b-missing',lambda:tc.apa_eb2b(q,k,v,vi,vs,w,.125,.05))
    exact_k=k.astype('float32')
    exact_v=v.astype('float32')
    packed=apa_sp2.quantize_sp2_keys(exact_k,4,storage='packed')
    tree=(ROOT/build_record()['module']).parents[2]
    table=apa_packed.PackedRegisteredMargins.load(tree/'artifacts/apa_p1d/packed_e_q_table.json')
    for length in (1,4):
        q=make((1,2,length,128),'bfloat16').astype('float32')
        tag='governor/'+str(length)
        save(tag,lambda:apa_sp2.apa_selective_attention_sp(q,exact_k,packed,exact_v,128**-.5,.1,bulk_bits=4,margins=table,diagnostics=True))
        errors[tag+'/route']=apa_packed.last_route()
    if (OUT/(model+'-dump-refusal.json')).exists():
        errors['dump-workspace']=json.loads((OUT/(model+'-dump-refusal.json')).read_text())
    put(OUT/(model+'-outcomes.json'),errors)
    arrays('compact',result)
    if model=='P':
        b=json.loads((OUT/'B-outcomes.json').read_text())
        from apa_ds1port_compare import compact_outcomes
        expected, actual = compact_outcomes(b), compact_outcomes(errors)
        assert expected == actual, sorted(k for k in expected.keys() | actual.keys()
                                          if expected.get(k) != actual.get(k))

def speed_or_copy(model,S,mode,role):
    from DS1_GPU_RUNNER import CopyCensus
    from append_rows import observe
    tc,torch,np,A,C,J=boot()
    diagnostic = mode == 'copy-memory'
    memory = {}
    if diagnostic:
        def memory_info():
            free, total = torch.cuda.mem_get_info()
            return dict(free_bytes=free,total_bytes=total)
        def before_slice(name,shape,dim,start,length):
            memory['before_slice']=dict(cache=name,shape=shape,dim=dim,start=start,length=length,**memory_info())
        memory['arm_start']=memory_info()
    runner=J.Runner(model)
    assert '4070 SUPER' in torch.cuda.get_device_name(0)
    W,N,NA=8,64,32
    ids=C.corpus_ids()[:S+W+N+NA+1]
    tokens=J.gpu_ids(ids)
    observer=None;records=[];attention=[]
    if mode in ('copy','copy-memory'):
        hooks = dict(before_slice=before_slice,slice_error=lambda error:memory.update(slice_error=error)) if diagnostic else None
        observer=CopyCensus(tc,A,hooks).install()
    try:
        with torch.inference_mode(),runner.session(role,S+W+N+NA,chunk_plan=runner.plan(S)) as br:
            pos=runner.prefill(br,tokens,S,sample=False)
            def forward(j):
                h=runner.forward(br,tokens,S+j,1,pos)
                runner.logits(h[:,-1]).argmax(-1)
            for j in range(W):
                forward(j)
            torch.cuda.synchronize()
            if observer:
                pointers=[dict(name=n,base=ptr,shape=list(sh),bytes=size) for ptr,(n,sh,size) in observer.caches.items()]
                assert pointers
                for j in range(W,W+N):
                    observer.rows.clear();observer.active=True
                    with observer.torch_mode(),observe(tc) as appends:forward(j)
                    torch.cuda.synchronize();observer.active=False
                    layer_count=sum(isinstance(layer,A.SPLayer) for layer in br.layers)
                    assert layer_count>0
                    if arm()!='B':
                        assert len(appends)==layer_count and all(pos==S+j for pos,size in appends)
                    totals={name:sum(r['bytes'] for r in observer.rows if r['cache']==name) for name in ('Kt','Vt','VIt','VSt')}
                    records.append(dict(position=S+j,layers=layer_count,bytes=totals,new_row_writes=appends,observations=list(observer.rows)))
                put(OUT/f'{arm()}-{role}-copy.json',dict(records=records,pointers=pointers,module=build_record()['module_sha256']))
                required=['Kt','Vt']+(['VIt','VSt'] if role=='SP-tk8' else [])
                for r in records:
                    assert all((r['bytes'][n]>0 if arm()=='B' else r['bytes'][n]==0) for n in required),r
            else:
                start=time.perf_counter()
                for j in range(W,W+N):forward(j)
                torch.cuda.synchronize()
                ms=(time.perf_counter()-start)*1000/N
                br.c.timing=True
                for j in range(W+N,W+N+NA):
                    br.c.events.clear();forward(j);torch.cuda.synchronize()
                    assert br.c.events
                    attention.append(sum(a.elapsed_time(b) for a,b in br.c.events))
                clock=subprocess.run(['nvidia-smi','--query-gpu=name,uuid,clocks.current.sm,clocks.current.memory','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip()
                put(OUT/f'{role}-block.json',dict(ms_per_token=ms,steps=N,warmup=W,attention_ms=attention,
                    module=build_record()['module_sha256'],clock=clock,device=torch.cuda.get_device_name(0),
                    token_sha256=hashlib.sha256(ids.tobytes()).hexdigest()))
    except RuntimeError as error:
        if (not diagnostic or str(error) != 'cudaMallocAsync failed: out of memory'
                or memory.get('slice_error') != str(error)):
            raise
        memory['outcome']=str(error)
    finally:
        if observer:observer.restore()
    if diagnostic:
        assert 'before_slice' in memory
        memory.setdefault('outcome','completed')
        put(OUT/'memory.json',dict(module=build_record()['module_sha256'],arm=role,model=model,S=S,**memory))

def prefix(require_two_devices=False):
    import CAPACITY,GPU
    tc,torch,np,A,C,J=boot()
    if require_two_devices and torch.cuda.device_count() < 2:
        raise RuntimeError('device-restore requires two lease-visible CUDA devices')
    CAPACITY.capacity(None)
    assert GPU.finish()
    import ctypes
    from apa_ab1_interop import tview
    rt=ctypes.CDLL('libcudart.so.12')
    # PF2 (2026), IEEE 754-2008: compare the stored norm bits, including overflow.
    rows=[]
    q=A.bf16_tc((1,2,1,128));k=A.bf16_tc((1,1,70,128));v=A.bf16_tc(k.shape)
    for name,val in [('finite',.75),('nan',float('nan')),('inf',float('inf')),('overflow',1e20),('poison',.25)]:
        kt=tview(k);kt.fill_(float('nan'));kt[:,:,:65].fill_(.125);kt[:,:,64,0]=val
        tview(q).fill_(.5);tview(v).fill_(.25)
        compact_k=k.slice(2,0,65);compact_v=v.slice(2,0,65)
        wc=tc.ApaSpq1Workspace(compact_k,70,fmt='tq4')
        seed=k.slice(2,0,1);wp=tc.ApaSpq1Workspace(seed,70,fmt='tq4')
        wp.append_pitched(k,rows=k.slice(2,wp.valid_rows,65-wp.valid_rows),S=65,k_row_stride=70*128,valid_rows=65)
        for a,b in [(wc.scales,wp.scales),(wc.codes,wp.codes)]:
            x,y=(GPU.bits(t,torch)[:,:,:65] for t in (a,b))
            assert np.array_equal(x,y),name
        bits=int(GPU.bits(wp.scales,torch)[0,0,64])
        if name in ('nan','inf','overflow'):assert bits==0x7fc00000,(name,bits)
        else:assert np.isfinite(GPU.bits(wp.scales,torch).view(np.float32)[0,0,64])
        vi,vs=tc.apa_eb2b_quantize(v);vic,vsc=tc.apa_eb2b_quantize(compact_v)
        kw=dict(S=65,valid_rows=65,k_row_stride=70*128,v_row_stride=70*128)
        for label,c,p in [('eb3',tc.apa_eb3(q,compact_k,compact_v,wc,.125,8.1,carry='row'),tc.apa_eb3_pitched(q,k,v,wp,.125,8.1,carry='row',**kw)),
                          ('eb4',tc.apa_eb4(q,compact_k,compact_v,vic,vsc,wc,.125,8.1,.05,carry='row'),tc.apa_eb4_pitched(q,k,v,vi,vs,wp,.125,8.1,.05,carry='row',vi_row_stride=70*128,vs_row_stride=70,**kw))]:
            assert np.array_equal(GPU.bits(c,torch),GPU.bits(p,torch)),(name,label)
        rows.append(dict(case=name,norm_bits=bits))
    # Raw rows and strict no-op validate without publishing any prefix.
    native=tc._spo2;meta=dict(S=65,k_row_stride=70*128)
    append_rows=k.slice(2,64,1)
    calls={
      'prepare':lambda extra:native.packed_prepare_pitched(k,wp.rotation,64,**meta,**extra),
      'append':lambda extra:native.packed_append_pitched(k,wp.codes,wp.scales,wp.rotation,wp.boundaries,64,rows=append_rows,**meta,**extra),
      'eb3':lambda extra:native.eb3_run_pitched(q,k,v,wp.packed,.125,8.1,v_row_stride=70*128,**meta,**extra),
      'eb4':lambda extra:native.eb4_run_pitched(q,k,v,vi,vs,wp.packed,.125,8.1,.05,v_row_stride=70*128,vi_row_stride=70*128,vs_row_stride=70,**meta,**extra)}
    for label,call in calls.items():
        for bad in ({},{'valid_rows':64}):
            before=[GPU.bits(t,torch).copy() for t in (k,wp.codes,wp.scales)]
            try:call(bad)
            except RuntimeError as err:assert 'must equal S=65' in str(err)
            else:raise AssertionError((label,bad))
            assert wp.valid_rows==65 and all(np.array_equal(x,GPU.bits(t,torch)) for x,t in zip(before,(k,wp.codes,wp.scales)))
    device=[]
    if torch.cuda.device_count()>=2:
        def snapshot(r):
            if r is None:return [GPU.bits(t,torch) for t in (wp.codes,wp.scales)]
            return [GPU.bits(t,torch) for t in (r if isinstance(r,tuple) else (r,))]
        for label,call in calls.items():
            ref=[x.copy() for x in snapshot(call({'valid_rows':65}))]
            with torch.cuda.device(1):
                result=call({'valid_rows':65});assert torch.cuda.current_device()==1
                try:call({'valid_rows':64})
                except RuntimeError:assert torch.cuda.current_device()==1
                else:raise AssertionError(label)
            assert all(np.array_equal(x,y) for x,y in zip(ref,snapshot(result)))
            device.append(label)
        new_rows=k.slice(2,64,1)
        host_rows=tc.zeros(new_rows.shape,dtype='bfloat16',device='cpu')
        copies=[]
        for current in (0,1):
            cap_k=A.bf16_tc(k.shape)
            cap_v=A.bf16_tc(v.shape)
            prefill=k.slice(2,0,64)
            value_rows=v.slice(2,64,1)
            workspace=tc.ApaSpq1Workspace(prefill,70,fmt='tq4')
            opts=dict(S=65,valid_rows=65,k_row_stride=70*128)
            with torch.cuda.device(current):
                try:workspace.append_pitched(cap_k,rows=host_rows,**opts)
                except ValueError as error:assert str(error)=='packed device mismatch'
                else:raise AssertionError("accepted host rows for CUDA backing")
                assert torch.cuda.current_device()==current and workspace.valid_rows==64
                workspace.append_pitched(cap_k,rows=new_rows,v=cap_v,v_rows=value_rows,**opts)
                assert torch.cuda.current_device()==current and workspace.valid_rows==65
            copies.append([GPU.bits(t,torch).copy() for t in (cap_k,cap_v,workspace.codes,workspace.scales)])
        assert all(np.array_equal(x,y) for x,y in zip(*copies))
        device.append('workspace append rows with V')
    put(OUT/'prefix-witness.json',dict(pf2=rows,raw_entries=list(calls),device_entries=device,
        device_verdict='passed' if len(device)==5 else 'unscored: needs two visible CUDA devices'))
    return 0

def tickets():
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import sys
    from GPU import bits
    from apa_ab1_interop import tview
    tc,torch,np,A,C,J=boot()
    sys.path.insert(0,str(Path.cwd()/'tensor_cuda/tests'))
    from test_apa_p1_exact_tie import tie_fixture
    q,k,v=tie_fixture()
    B,H,S,D=k.shape
    cap=S+512
    qt=tc.tensor(q,dtype='bfloat16')
    kt=A.bf16_tc((B,H,cap,D));vt=A.bf16_tc(kt.shape)
    for dest,value in ((kt,k),(vt,v)):
        tview(dest).fill_(float('nan'));tview(dest)[:,:,:S].copy_(torch.as_tensor(value,device='cuda'))
    prefill=kt.slice(2,0,1)
    w=tc.ApaSpq1Workspace(prefill,cap,fmt='tq4')
    w.append_pitched(kt,rows=kt.slice(2,w.valid_rows,S-w.valid_rows),S=S,k_row_stride=cap*D,valid_rows=S)
    vi,vs=tc.apa_eb2b_quantize(vt)
    def run(mixed):
        t=tc._spo2._p1_test_run_pitched(mixed,qt,kt,vt,vi,vs,w.packed,D**-.5,8.1,1/32,False,0,
            S,cap*D,cap*D,cap*D,cap,S)[0]
        return bits(t,torch)
    refs=[run(i).copy() for i in (False,True)]
    assert all(np.any(x!=x.flat[0]) for x in refs)
    barrier=threading.Barrier(2,timeout=20)
    def repeat(mixed):
        for i in range(64):
            barrier.wait()
            assert np.array_equal(run(mixed),refs[mixed])
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=[pool.submit(repeat,mixed) for mixed in (False,True)]
        for r in results:r.result(120)
    put(OUT/'pitched-ticket.json',dict(submissions=128,capacity=cap,S=S,sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in refs]))
