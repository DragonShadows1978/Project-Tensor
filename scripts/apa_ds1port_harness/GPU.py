"""Lead-only A6 GPU checks, receipt-only outputs.
Prior art: DS1 A4 identity/logit harness (Project-Tensor 2026), IEEE754 (1985)
unsigned bit views, NumPy array_equal; DeMillo/Lipton/Sayward (1978) mutation
testing. Taken: replay, comparison, seeded defects; ours: operand capacities.
External metadata unverified -- lead to check those names. No new attention.
"""
import argparse, hashlib, importlib.util, json, os, sys
from pathlib import Path
from port_runtime import ROOT as R, OUT as ART, boot, arm, arm as arm_name, put
A=ART
QUEUE=[];FIELDS=[];PENDING=[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(path,obj):PENDING.append(dict(path=str(path),record=obj))
def load(name,path,package=False):
    sp=importlib.util.spec_from_file_location(name,path,submodule_search_locations=[str(R/'tensor_cuda/tensor_cuda')] if package else None)
    m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
def bits(t,torch):
    from apa_ab1_interop import tview
    a=t.detach().contiguous().cpu() if isinstance(t,torch.Tensor) else tview(t).detach().contiguous().cpu()
    if a.dtype in (torch.bfloat16,torch.float16):return a.view(torch.int16).numpy().view('uint16')
    a=a.numpy();return a.view('u'+str(a.dtype.itemsize))
def queue(name,x,y):
    import numpy as np
    assert x.dtype==y.dtype and x.shape==y.shape,(name,'dtype/shape')
    assert x.size and x.dtype.kind=='u',name
    # Check ALL fields first; structural singleton/constant fields are retained
    # in same-width groups alongside signals, before the bit comparator runs.
    FIELDS.append(dict(name=name,dtype=str(x.dtype),shape=list(x.shape),
        reference_nonzero=bool(np.any(x)),reference_nonconstant=bool(np.any(x!=x.flat[0])),
        candidate_nonzero=bool(np.any(y)),candidate_nonconstant=bool(np.any(y!=y.flat[0])),
        reference_sha256=hashlib.sha256(x.tobytes()).hexdigest(),candidate_sha256=hashlib.sha256(y.tobytes()).hexdigest()))
    from port_runtime import compare_reference
    FIELDS[-1].update(compare_reference(name,x,y))
    return True

def compare():
    groups=[]
    for dtype in sorted({row['dtype'] for row in FIELDS}):
        rows=[row for row in FIELDS if row['dtype']==dtype]
        assert any(row['reference_nonconstant'] for row in rows) and any(row['candidate_nonconstant'] for row in rows)
        mismatches=[row for row in rows if not (row['B_compact'] and row['P_pair'])]
        groups.append(dict(dtype=dtype,fields=len(rows),equal=not mismatches,mismatches=mismatches))
    assert groups
    return all(g['equal'] for g in groups),groups
def dump_pair(path,reference,candidate,np,nonconstant=True):
    rel=Path(path).relative_to(ART)
    queue(str(rel),reference,candidate)
    return dict(path=str(rel))

def distinct():
    tc,torch,np,Arms,C,J=boot()
    from apa_ab1_interop import tview
    for B,H,KV,S,off in [(2,4,1,257,(512,320,192,256,384)),(1,2,1,513,(512,320,192,0,384))]:
        caps=[S+x for x in off];assert len(set(caps))==5
        ck,cv,ci,cs,cc=caps;tag=f'B{B}_H{H}_KV{KV}_S{S}'
        torch.manual_seed(20261114+S)
        q=Arms.bf16_tc((B,H,1,128));k=Arms.bf16_tc((B,KV,ck,128));v=Arms.bf16_tc((B,KV,cv,128))
        tview(q).copy_(torch.randn(B,H,1,128,device='cuda')*4)
        for t in (k,v):
            tview(t).fill_(float('nan'));tview(t)[:,:,:S].copy_(torch.randn(B,KV,S,128,device='cuda'))
        kc,vc=k.slice(2,0,S),v.slice(2,0,S)
        vic,vsc=tc.apa_eb2b_quantize(vc)
        vi=tc.zeros([B,KV,ci,128],dtype='uint8');vs=tc.zeros([B,KV,cs])
        tview(vi).fill_(0xa5);tview(vs).fill_(float('nan'))
        tview(vi)[:,:,:S].copy_(tview(vic));tview(vs)[:,:,:S].copy_(tview(vsc))
        wc=tc.ApaSpq1Workspace(k.slice(2,0,1),cc,fmt='tq4');wp=tc.ApaSpq1Workspace(k.slice(2,0,1),cc,fmt='tq4')
        for w in (wc,wp):
            w.valid_rows=0;tview(w.codes).fill_(0xa5);tview(w.scales).fill_(float('nan'))
        history=sorted(set(n for n in (1,63,64,65,255,256,257,S-1,S) if 0<n<=S))
        for n in history:
            compact_k=k.slice(2,0,n);wc.append(compact_k)
            if arm_name()=='B': wp=wc
            else: wp.append_pitched(k,rows=k.slice(2,wp.valid_rows,n-wp.valid_rows),S=n,valid_rows=n,k_row_stride=ck*128)
            assert wc.valid_rows==wp.valid_rows==n
            for name in ('codes','scales'):
                queue(tag+f'/append-{n}-'+name,bits(getattr(wc,name),torch),bits(getattr(wp,name),torch))
        fields3=['out','rotated_q','mask','bulk','prefix']
        compact=tc.apa_eb3(q,kc,vc,wc.packed,128**-.5,C.T.DELTA,diagnostics=True,carry="row")
        pitched=compact if arm_name()=='B' else tc.apa_eb3_pitched(q,k,v,wp,128**-.5,C.T.DELTA,carry="row",diagnostics=True,S=S,valid_rows=S,k_row_stride=ck*128,v_row_stride=cv*128)
        for name,x,y in zip(fields3,compact,pitched):queue(tag+'/EB3/'+name,bits(x,torch),bits(y,torch))
        # Deterministic mixed bf16/int8 engagement, including int8 last block.
        # Prior art: EB4 injected-flag test entry (Project-Tensor 2026); taken.
        nb=(S+63)//64;inject=tc.zeros([B,KV,nb],dtype='uint8')
        tview(inject).copy_((torch.arange(nb,device='cuda')%2).to(torch.uint8).expand(B,KV,nb))
        kw=dict(inject=inject,diagnostics=True)
        compact=tc.apa_eb4(q,kc,vc,vic,vsc,wc.packed,128**-.5,C.T.DELTA,.05,carry="row",**kw)
        pitched=compact if arm_name()=='B' else tc.apa_eb4_pitched(q,k,v,vi,vs,wp,128**-.5,C.T.DELTA,.05,carry="row",S=S,valid_rows=S,k_row_stride=ck*128,v_row_stride=cv*128,vi_row_stride=ci*128,vs_row_stride=cs,**kw)
        names=['out','flags','used','scores','logz','cm','cz','blog','mask','bulk','prefix','rotated_q']
        for name,x,y in zip(names,compact,pitched):queue(tag+'/EB4/'+name,bits(x,torch),bits(y,torch))
        assert torch.any(tview(pitched[2])==0) and torch.any(tview(pitched[2])!=0)
        torch.cuda.synchronize()
def finish():
    equal,groups=compare()
    put(ART/(arm()+'-comparison.json'),dict(equal=equal,groups=groups,fields=FIELDS,records=PENDING))
    return equal
