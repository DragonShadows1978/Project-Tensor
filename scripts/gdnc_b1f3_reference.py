"""Prepare shared CPU recurrence targets from the archived G1 draws."""
# ENG-GDNC-D1/F1 (2026), recurrence, G1 distribution and segmented replay.
# Training Deep Nets with Sublinear Memory Cost (2016), checkpointing.
# Local shared reference pins. Unverified — lead to check by title.
import json
import hashlib
import os
import sys
import time
import resource
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gdnc_b1f3_build import ART,TMP,ROOT,sha,save,floors

TESTS=TMP/"ref_src/tensor_cuda/tests"
sys.path.insert(0,str(TESTS))
from test_gdnc_reference import draw, SHAPES as SMALL, LENGTHS
import gdnc_reference as ref
from dnpf1_reference import draws as old_draws
SHAPES=SMALL+[(1,16,16,128,128),(1,32,16,128,128)]
SHAPES.extend([(1,1,1,32,16)]*5+[SHAPES[3]])
LABELS={5:"X1",6:"X2",7:"X3",8:"X4",9:"X5",10:"R"}
GRID=[(s,m,t) for s in (20,40) for m in (64,96) for t in (-10,-12)]
LABELS.update({11+j:f"Y{j+1}" for j in range(len(GRID))})
SHAPES.extend([(1,1,1,32,16)]*len(GRID))
LONG=(386,600,1000,1601,2400,6000)
CACHE=TMP/"reference"
MANIFEST=ART/"REFERENCES.json"


def cache(c):
    root=Path("/mnt/ForgeRealm/tmp/gdnc_b1/reference") if c[0]<5 else TMP.parent/"tmp_gdnc_b1f2/reference" if c[0]<=10 else CACHE
    return root/(key(c)+".npz")


def extra():
    return [(i,n,z) for i in LABELS for n in ((129,386,2400) if i==10 else (128,257)) for z in (0,1)]


def cases(C):
    lengths=sorted(set((*LENGTHS,C-1,C,C+1,2*C+1)))
    return [(i,n,z) for i in range(5) for n in lengths+([] if i<3 else list(LONG))
            for z in range(5 if n<386 else 2)]+extra()


def key(c):
    return "_".join(map(str,c))


def draws(c):
    i,n,z=c
    if 5<=i<=9 or i>=11:
        rng=np.random.default_rng(z)
        q,k,v,w=[rng.standard_normal((1,n,1,d)) for d in (32,32,16,16)]
        a=np.full((1,n,1),-7. if i<8 else -4.6)
        if i>=11:
            strong,m,weak=GRID[i-11]
            a.fill(weak)
            a[:,:m]=strong
        elif i==5:
            a[:,:64]=20.
        elif i==6:
            a[:,:32]=10.
        else:
            a[:,32]=(100.,1e4,1e6)[i-7]
        xs=q,k,v,a,np.full_like(a,-2.),np.array([-16. if i<8 or i>=11 else -1.]),np.zeros(1)
    else:
        xs,(w,_),_=draw(z,SHAPES[i],n,False)
        if i==10:
            xs=(*xs[:3],-7.+10.*xs[3],xs[4],np.full_like(xs[5],-16.),np.zeros_like(xs[6]))
    return tuple(x.astype('f') for x in (*xs[:7],w))


def digest(xs):
    h=hashlib.sha256()
    for x in xs:
        h.update(memoryview(x).cast("B"))
    return h.hexdigest()


def recurrence(c,xs):
    i,L,_=c
    B,H,J,K,V=SHAPES[i]
    state=np.zeros((B,H,K,V))
    ds=np.zeros_like(state)
    ys=tuple(np.empty_like(x,dtype='d') for x in (xs[2],*xs[:5]))
    def segment(t):
        r=slice(t,t+16)
        return r,tuple(x[:,r].astype('d') for x in xs[:5])+tuple(x.astype('d') for x in xs[5:7])
    starts=range(0,L,16)
    entries=[]
    for t in starts:
        r,row=segment(t)
        entries.append(state)
        ys[0][:,r],state=ref.recurrent_forward(*row,state)
    for t in reversed(starts):
        r,row=segment(t)
        g=ref.recurrent_backward(*row,entries.pop(),xs[7][:,r].astype('d'),ds)
        ds=g[-1]
        for dst,src in zip(ys[1:],g[:5],strict=True):
            dst[:,r]=src
    return ys


def prepare():
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="99":
        raise ValueError("CPU only")
    floors("reference export")
    CACHE.mkdir(exist_ok=True)
    pins={p:sha(TESTS/p) for p in ('test_gdnc_reference.py','gdnc_reference.py','dnpf1_reference.py')}
    assert all(sha(ROOT/'tensor_cuda/tests'/p)==h for p,h in pins.items())
    all_cases=sorted(set(cases(128)+cases(64)))
    inherited=json.loads((ROOT/"artifacts/gdnc_b1/REFERENCES.json").read_text())
    assert pins==inherited["source"] and {key(c) for c in all_cases if c[0]<5}==set(inherited["rows"])
    f2=json.loads((ROOT/"artifacts/gdnc_b1_f2/REFERENCES.json").read_text())
    assert pins==f2["source"] and {key(c) for c in all_cases if c[0]<=10}==set(f2["rows"])
    records={}
    start=time.monotonic()
    for c in all_cases:
        path=cache(c)
        if c[0]<5:
            assert sha(path)==inherited["rows"][key(c)]["sha256"]
        elif c[0]<=10:
            assert sha(path)==f2["rows"][key(c)]["sha256"]
        else:
            xs=draws(c)
            y=recurrence(c,xs)
            with path.open("xb") as f:
                np.savez(f,*y,inputs=digest(xs))
            del xs,y
        records[key(c)]=dict(sha256=sha(path),bytes=path.stat().st_size)
        if c[1]>=386: print(c,round(time.monotonic()-start,1),flush=True)
    size=sum(records[key(c)]["bytes"] for c in extra() if c[0]>=11)
    assert size<2_000_000_000
    save(MANIFEST,dict(source=pins,labels=LABELS,shapes=SHAPES,new=[c for c in extra() if c[0]>=11],grid=GRID,counts={C:len(cases(C)) for C in (128,64)},draws="X and Y default_rng(seed) normal q,k,v,d_out in order; R uses B1 standard normal a scaled before fp32 rounding",method="G1 zero start, fp32 to fp64, recurrent forward/backward in 16-row segments, zero terminal adjoint",rows=records,new_bytes=size,seconds=time.monotonic()-start,peak=resource.getrusage(0).ru_maxrss*1024))


if __name__=="__main__":
    prepare()
