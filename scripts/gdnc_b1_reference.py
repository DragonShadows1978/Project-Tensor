"""Prepare shared CPU recurrence targets from the archived G1 draws."""
# ENG-GDNC-D1/F1 (2026), recurrence, G1 distribution and segmented replay.
# Training Deep Nets with Sublinear Memory Cost (2016), checkpointing.
# Local shared reference pins. Unverified — lead to check by title.
import hashlib
import os
import sys
import time
import resource
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gdnc_b1_build import ART,TMP,ROOT,sha,save,floors

TESTS=TMP/"suite_B0/tensor_cuda/tests"
sys.path.insert(0,str(TESTS))
from test_gdnc_reference import draw, SHAPES as SMALL, LENGTHS
import gdnc_reference as ref
from dnpf1_reference import draws as old_draws
SHAPES=SMALL+[(1,16,16,128,128),(1,32,16,128,128)]
LONG=(386,600,1000,1601,2400,6000)
CACHE=TMP/"reference"
MANIFEST=ART/"REFERENCES.json"


def cases(C):
    lengths=sorted(set((*LENGTHS,C-1,C,C+1,2*C+1)))
    return [(i,n,z) for i in range(5) for n in lengths+([] if i<3 else list(LONG))
            for z in range(5 if n<386 else 2)]


def key(c):
    return "_".join(map(str,c))


def draws(c):
    i,n,z=c
    xs,(w,_),_=draw(z,SHAPES[i],n,False)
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
    records={}
    start=time.monotonic()
    for c in all_cases:
        path=CACHE/(key(c)+".npz")
        if not path.exists():
            xs=draws(c)
            y=recurrence(c,xs)
            with path.open("xb") as f:
                np.savez(f,*y,inputs=digest(xs))
            del xs,y
        records[key(c)]=dict(sha256=sha(path),bytes=path.stat().st_size)
        if c[1]>=386: print(c,round(time.monotonic()-start,1),flush=True)
    size=sum(r["bytes"] for r in records.values())
    assert size<8_000_000_000
    save(MANIFEST,dict(source=pins,method="G1 zero start, fp32 to fp64, recurrent forward/backward in 16-row segments, zero terminal adjoint",rows=records,bytes=size,seconds=time.monotonic()-start,peak=resource.getrusage(0).ru_maxrss*1024))


if __name__=="__main__":
    prepare()
