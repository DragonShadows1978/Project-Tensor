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
                watch(f'{name}/{label}/{desc}',lambda:getattr(native,name+('_pitched' if arm=='P' else ''))(*operand,**(meta if arm=='P' else {})))
    watch('positive counter control',lambda:tc.synchronize())
    return out

def main():
    arm=sys.argv[1];tree=ROOT/'tensor_cuda/build-ds1port'/arm/'export'
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    if len(sys.argv)==3:
        print(json.dumps(record(arm)))
        return
    spec=importlib.util.spec_from_file_location('export_probe',tree/'scripts/eng5s_probe.py')
    probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)
    probe.SHIM_DIR=os.environ['TMPDIR']+'/counts-'+arm
    shim=probe.build_shims()
    env=dict(os.environ,TC_APA_SP='1',OPENBLAS_NUM_THREADS='1',LD_PRELOAD=':'.join(shim),
             PYTHONPATH=str(tree/'tensor_cuda'))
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
    (ART/f'HOST_{arm}.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(arm,len(rows),len(special)-1,'control',special[-1])
if __name__=='__main__':main()
