"""Run real host refusal pairs under the exported ENG3 and ENG5 counters."""
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts/apa_ds1port_impl'

def record(arm):
    import tensor_cuda as tc
    from collections import Counter
    counter=ctypes.CDLL(None)
    for function in ('eng3_cudart_calls','eng5_extra_calls'):
        getattr(counter,function).restype=ctypes.c_ulong
    def count():
        return counter.eng3_cudart_calls()+counter.eng5_extra_calls()
    out=[]
    def watch(case,fn):
        before=count()
        try:
            fn()
        except Exception as exc:
            out.append(dict(case=case,type=type(exc).__name__,message=str(exc),cuda_calls=count()-before))
        else:
            out.append(dict(case=case,type='accepted',cuda_calls=count()-before))
    ts=lambda sh,dtype='bfloat16':tc.zeros(sh,dtype=dtype,device='cpu')
    q,k,v=ts([1,2,1,128]),ts([1,1,257,128]),ts([1,1,257,128])
    bad=ts([2,1,128]); fp=ts(k.shape,'float32');ci=ts([1,1,257,64],'uint8');sc=ts([1,1,257],'float32')
    rot=ts([1,128,128],'float32');cb=ts([16],'float32');bnd=ts([15],'float32')
    vi=ts(v.shape,'uint8'); packed=(ci,sc,rot,cb)
    native=tc._spo2
    for name,args in [('packed_prepare',[k,rot,256]),('packed_append',[k,ci,sc,rot,sc,bnd,0,True]),
                      ('eb3_run',[q,k,v,packed,.125,8.1]),('eb4_run',[q,k,v,vi,sc,packed,.125,8.1,.05])]:
        idx=0 if name.startswith('packed') else 1
        for label,arg in [('host',k),('rank',bad),('dtype',fp)]:
            operand=list(args);operand[idx]=arg
            for desc,meta in [('missing',{}),('stale',dict(S=256,valid_rows=3,k_row_stride=1)),
                              ('one_past',dict(S=258,valid_rows=258,k_row_stride=257*128))]:
                if arm=='P' and name=='packed_append':
                    args_rows=[arg,ci,sc,rot,bnd,0]
                    options=dict(S=257,k_row_stride=257*128,rows=k)
                    options.update(meta)
                    watch(f'{name}/{label}/{desc}',lambda:native.packed_append_pitched(*args_rows,**options))
                else:
                    watch(f'{name}/{label}/{desc}',lambda:getattr(native,name+('_pitched' if arm=='P' else ''))(*operand,**(meta if arm=='P' else {})))
    watch('positive counter control',lambda:tc.synchronize())
    return out

def row_refusals():
    # Myers (1979), boundary-value tests; DS1PORT A4 (2026), byte and revision canaries.
    import numpy as np
    import tensor_cuda as tc
    counter=ctypes.CDLL(None)
    def count():
        return counter.eng3_cudart_calls()+counter.eng5_extra_calls()
    def tensor(n, dtype='bfloat16', width=128):
        return tc.tensor(np.arange(n*width,dtype=np.float32).reshape(1,1,n,width),
                         dtype=dtype,device='cpu')
    k=tensor(3)
    seed=tensor(0)
    w=tc.ApaSpq1Workspace(seed,3,fmt='tq4')
    before_device=count()
    empty_other=tc.tensor(np.empty((1,1,0,128),np.float32),dtype='bfloat16',device='cuda')
    assert empty_other.device=='cuda:0' and count()==before_device
    def snapshot():
        return ([t.numpy().tobytes() for t in (k,w.codes,w.scales)],
                (w.valid_rows,w.generation,w._source_id,w._source_revision,k.revision))
    result=[]
    mismatch="packed append geometry/dtype/range mismatch"
    for name,rows,n,message in [('shape',tensor(1,width=64),1,mismatch),
                                ('dtype',tensor(1,'float32'),1,mismatch),
                                ('device',empty_other,0,'packed device mismatch'),
                                ('one-past',tensor(4),4,'apa_ds1: S exceeds capacity')]:
        prior=snapshot()
        calls=count()
        try:
            w.append_pitched(k,rows=rows,S=n,k_row_stride=3*128,valid_rows=n)
        except ValueError as e:
            observed=str(e)
        else:
            raise AssertionError(name+' accepted')
        calls=count()-calls
        assert snapshot()==prior and calls==0 and observed==message,(name,calls,observed)
        result.append(dict(case=name,type='ValueError',message=observed,cuda_calls=calls,
                           bytes_and_binding_unchanged=True,device=rows.device,shape=rows.shape))
    return result

def a6_refusals():
    import tensor_cuda as tc
    from _apa_ds1port_refusal_metadata import cuda_metadata
    counter=ctypes.CDLL(None)
    count=lambda:counter.eng3_cudart_calls()+counter.eng5_extra_calls()
    z=lambda shape,dtype='float32':tc.zeros(shape,device='cpu',dtype=dtype)
    host=[z([1,1,70,128],'bfloat16'),z([1,1,70,64],'uint8'),z([1,1,70]),
          z([1,128,128]),z([15]),z([1,1,1,128],'bfloat16')]
    *args,rows=map(cuda_metadata,host)
    probes=[
        ('missing',{},'packed workspace valid_rows=-1 must equal S=65'),
        ('stale',{'valid_rows':64},'packed workspace valid_rows=64 must equal S=65'),
        ('overlap',{'valid_rows':65,'prefill':cuda_metadata(host[0],64)},
         'pitched append source overlaps destination'),
    ]
    snapshot=lambda:[(t.numpy().tobytes(),t.revision) for t in host]
    results=[]
    for name,extra,expected in probes:
        before=snapshot()
        calls=count()
        try:
            tc._spo2.packed_append_pitched(*args,64,rows=rows,S=65,k_row_stride=70*128,**extra)
        except RuntimeError as error:
            message=str(error)
        else:
            raise AssertionError(name)
        calls=count()-calls
        assert message==expected and calls==0 and snapshot()==before,(name,message,calls)
        results.append(dict(case=name,message=message,cuda_calls=calls,unchanged=True))
    fp_back=tc.zeros([1,1,70,128],dtype='float32',device='cpu')
    fp_row=tc.zeros([1,1,1,128],dtype='float32',device='cpu')
    shape_message='packed TQ preparation shape'
    format_message='apa_ds1: pitched append requires TQ4 bf16 D128'
    k,codes,scales,rotation,boundaries=args
    for name,dest,value,table,format_ok,expected in [
        ('raw_append_double_invalid',cuda_metadata(fp_back),cuda_metadata(fp_row),scales,True,shape_message),
        ('raw_append_wrong_dtype',cuda_metadata(fp_back),cuda_metadata(fp_row),boundaries,True,format_message),
        ('raw_append_wrong_format',k,rows,boundaries,False,format_message),
    ]:
        prior=snapshot()
        fp_prior=[(t.revision,t.numpy().tobytes()) for t in (fp_back,fp_row)]
        calls=count()
        try:
            tc._spo2.packed_append_pitched(dest,codes,scales,rotation,table,64,rows=value,
                S=65,k_row_stride=70*128,valid_rows=65,tq=format_ok)
        except RuntimeError as error:
            message=str(error)
        else:
            raise AssertionError(name)
        calls=count()-calls
        assert message==expected and calls==0 and snapshot()==prior,(name,message,calls)
        assert [(t.revision,t.numpy().tobytes()) for t in (fp_back,fp_row)]==fp_prior
        results.append(dict(case=name,message=message,cuda_calls=calls,unchanged=True))
    return results

def main():
    arm=sys.argv[1];tree=ROOT/'tensor_cuda/build-ds1port'/arm/'export'
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    if len(sys.argv)==3:
        checks={'rows':row_refusals,'a6':a6_refusals,'child':lambda:record(arm)}
        print(json.dumps(checks[sys.argv[2]]()))
        return
    spec=importlib.util.spec_from_file_location('export_probe',tree/'scripts/eng5s_probe.py')
    probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)
    probe.SHIM_DIR=os.environ['TMPDIR']+'/counts-'+arm
    shim=probe.build_shims()
    env=dict(os.environ,TC_APA_SP='1',OPENBLAS_NUM_THREADS='1',LD_PRELOAD=':'.join(shim),
             PYTHONPATH=os.pathsep.join(map(str,(tree/'tensor_cuda',tree.parent))))
    sys.path.insert(0,str(tree/'scripts'))
    import eng5s_catalogue as cat
    keys=[k for k,row in cat.ROWS.items() if row['call'] and (k.startswith('S.') or row.get('alias_of','') and str(row['alias_of']).startswith('S.'))]
    command=[sys.executable,'-B','-P','-c',probe.CHILD,str(tree/'tensor_cuda'),str(tree/'scripts'),'host',','.join(keys)]
    child=subprocess.run(command,cwd=tree,env=env,capture_output=True,text=True,check=True,timeout=120)
    rows=[json.loads(l) for l in child.stdout.splitlines() if l.startswith('{')]
    rows=[r for r in rows if 'outcome' in r]
    assert len(rows)==len(keys)
    special=json.loads(subprocess.check_output([sys.executable,'-B','-P',__file__,arm,'child'],cwd=tree,env=env,text=True,timeout=90))
    rec=dict(arm=arm,module=json.loads((ART/f'BUILD_{arm}.json').read_text())['module_sha256'],
             catalogue=rows,strict_pairs=special)
    if arm=='P':
        rec['row_refusals']=json.loads(subprocess.check_output(
            [sys.executable,'-B','-P',__file__,arm,'rows'],cwd=tree,env=env,text=True,timeout=90))
        rec['a6_refusals']=json.loads(subprocess.check_output(
            [sys.executable,'-B','-P',__file__,arm,'a6'],cwd=tree,env=env,text=True,timeout=90))
    (ART/f'HOST_{arm}.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(arm,len(rows),len(special)-1,'control',special[-1])
if __name__=='__main__':main()
