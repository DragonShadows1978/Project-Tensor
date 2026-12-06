"""Lead-only missing-path coverage, sequential A6/A7 same-input replay.
Prior art: DS1/A6 replay (Project-Tensor 2026), IEEE754 (1985) unsigned views,
NumPy array_equal; taken exact comparisons; ours only this path census.
External year metadata unverified -- lead to check. No attention algorithm.
"""
import argparse, hashlib, importlib.util, json, os, subprocess, sys
from pathlib import Path
from port_runtime import OUT as A, arm as build_arm, boot, put as save
def exercise(tc,p,kind,diagnostics=False,profile=False,old=False):
    """Shared by the real GPU arm and the real native CPU path trace."""
    q,k,v,vi,vs,w,wi=(p[x] for x in ('q','k','v','vi','vs','w','wi'))
    if kind=='packed_workspace':
        return tc._C.apa_selective_attention_sp_d1_packed(q,k,v,w,128**-.5,8.1,diagnostics=True,fmt='tq4',carry='row',gqa_path='tc')
    if kind=='dump_workspace':
        # A6's dump is a raw alias. The explicit raw metadata selects the
        # identical engine call that A7's workspace wrapper forwards.
        return tc._C.apa_spq1_dump(q,k,v,w.packed if old else w,128**-.5,8.1,fmt='tq4',carry='row',gqa_path='tc',dump=True)
    if kind=='eb2b':
        return tc.apa_eb2b(q,k,v,vi,vs,w,128**-.5,.5,delta=8.1,carry='row',diagnostics=diagnostics,profile=profile)
    if kind=='int4_append':
        wi.append(k)
        return wi.codes,wi.scales
    if kind=='noop_append':
        w.append(k)
        return w.codes,w.scales
    raise AssertionError(kind)
def arm(name):
    tc,torch,np,_,_,_=boot()
    from GPU import bits
    from apa_ab1_interop import tview
    rng=np.random.default_rng(20261114)
    host={key:rng.standard_normal(shape).astype('float32')*factor for key,shape,factor in [('q',(2,4,1,128),4),('k',(2,1,257,128),1),('v',(2,1,257,128),1)]}
    p={key:tc.tensor(value,device='cuda',dtype='bfloat16') for key,value in host.items()}
    p['vi'],p['vs']=tc.apa_eb2b_quantize(p['v'])
    p['w']=tc.ApaSpq1Workspace(p['k'],257,fmt='tq4')
    p['wi']=tc.ApaSpq1Workspace(p['k'].slice(2,0,1),257,fmt='int4')
    arrays={};paths=[];inputs={key:hashlib.sha256(bits(p[key],torch).tobytes()).hexdigest() for key in host}
    def collect(tag,result):
        result=result if isinstance(result,tuple) else (result,)
        for i,t in enumerate(result):
            if t is None:continue
            # EB2b tuple[10] is hardware ticks, not a numerical output.
            if tag.startswith('eb2b') and i==10:continue
            arrays[tag+'/'+str(i)]=bits(t,torch).copy()
    for kind in ('packed_workspace','dump_workspace'):
        for old in ((True,False) if kind=='dump_workspace' else (False,)):
            tag=kind+('/tuple' if old else '/workspace')
            try:
                result=exercise(tc,p,kind,old=old)
            except TypeError as error:
                if kind!='dump_workspace' or old:raise
                save(A/(name+'-dump-refusal.json'),dict(type=type(error).__name__,message=str(error)))
            else:collect(tag,result)
            paths.append(tag)
    for dg in (False,True):
        for pr in (False,True):
            tag=f'eb2b_diag{int(dg)}_profile{int(pr)}'
            collect(tag,exercise(tc,p,'eb2b',dg,pr));paths.append(tag)
    collect('int4_append',exercise(tc,p,'int4_append'));assert p['wi'].valid_rows==257;paths.append('int4_append')
    collect('noop_before',(p['w'].codes,p['w'].scales))
    collect('noop_after',exercise(tc,p,'noop_append'));assert p['w'].valid_rows==257;paths.append('noop_append')
    torch.cuda.synchronize()
    out=A/'coverage';out.mkdir(parents=True,exist_ok=True)
    with (out/(name+'.npz')).open('xb') as f:np.savez_compressed(f,**arrays)
    save(out/(name+'.json'),dict(status='CAPTURED',arm=name,module_sha256=__import__('port_runtime').build_record()['module_sha256'],paths=paths,input_sha256=inputs,thread_count=torch.get_num_threads(),excluded='EB2b tuple[10] timing ticks; no logs compared',arrays={key:dict(dtype=str(x.dtype),shape=list(x.shape),nonzero=bool(np.any(x)),nonconstant=bool(np.any(x!=x.flat[0]))) for key,x in arrays.items()}))
