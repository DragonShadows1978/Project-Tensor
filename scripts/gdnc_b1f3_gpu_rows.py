"""Prepare and compare the registered device rows."""
# ENG-GDNC-D1-F1 and ENG-DNPF1 (2026), G1 draws, max error and byte comparison.
# Mutation testing (1978). Local row assignments. Unverified — lead to check.
import json
from pathlib import Path
import numpy as np
from gdnc_b1f3_reference import (SHAPES,draws,old_draws,cases,key,digest,MANIFEST,cache,sha)
from gdnc_b1f3_core import memory,autograd,timing

BARS=dict(out=3e-4,dq=1e-3,dk=1e-3,dv=1e-3,da=2e-3,db=2e-3)
FAULTS={"mK1":(1,2,0,"out"),"mK2":(3,129,0,"dv"),"mK3":(4,1,0,"out"),
        "mK4":(0,7,0,"db"),"mK5":(1,7,0,"dv"),"mK6":(3,257,0,"dk"),"mK7":(5,128,0,"out"),
        "mK8":(12,257,0,"da")}
ALL=sorted(set(cases(128)+cases(64)))


def require(value,label):
    if not value:
        raise ValueError(label)


def selected(name):
    if name.startswith("G12"):
        return cases(int(name.split("_")[1]))
    if name=="G3":
        return [(i,n,0) for i in (3,4) for n in (386,2400,6000)]
    if name=="G4":
        return [(3,n,0) for n in (33,386)]
    if name=="G7":
        return [(i,n,z) for i in (3,4) for n in (1,33,512) for z in (0,1)]
    if name=="P5":
        return [(3,n,0) for n in (386,2400)]
    if name=="M":
        return [f[:3] for f in FAULTS.values()]
    raise ValueError(name)


def targets(c,xs,pins):
    path=cache(c)
    require(sha(path)==pins[key(c)]["sha256"],"cache pin")
    with np.load(path,allow_pickle=False) as data:
        require(str(data["inputs"])==digest(xs),"draw mismatch")
        return tuple(data["arr_"+str(i)] for i in range(6))


def arrays(outputs,expected):
    result=[]
    for x,y in zip(outputs,expected,strict=True):
        a=x.numpy()
        require(a.shape==y.shape and a.dtype==np.float32,"shape or dtype")
        result.append(a)
    return result


def errors(ys,expected):
    row={}
    for name,y,ref in zip(BARS,ys,expected,strict=True):
        finite=bool(np.isfinite(y).all() and np.isfinite(ref).all())
        err=float(np.max(np.abs(y-ref))/max(np.max(np.abs(ref)),1e-30)) if finite else None
        row[name]=dict(error=err,finite=finite,nonzero=bool(y.any()))
    return row


def passes(row,name,L):
    r=row[name]
    return (r["finite"] and 0<=r["error"]<=BARS[name] and
            (name=="out" or r["nonzero"]==(name!="da" or L!=1)))


def pair(folder,label,arm,ys):
    path=folder/(label+".npz")
    if arm in ("B","E_control"):
        with path.open("xb") as f:
            np.savez(f,*ys)
        return len(ys)
    with np.load(path,allow_pickle=False) as data:
        return [a.tobytes()==data["arr_"+str(i)].tobytes() for i,a in enumerate(ys)]


def legacy(tc,arm,folder,c,host):
    i,n,z=c
    raw=old_draws(i-3,n,z)
    args=[tc.tensor(x,device="cpu" if host else "cuda") for x in raw]
    step=[x.reshape([x.shape[0],*x.shape[2:]]) for x in args[:5]]+args[5:] if n==1 else []
    if host:
        return dict(shapes=[list(x.shape) for x in args],step=bool(step))
    got=arrays(tc.gated_delta_prefill(*args),(raw[2],raw[-1]))
    if step:
        got+=arrays(tc.gated_delta_step(*step),(raw[2][:,0],raw[-1]))
    return pair(folder,key(c),arm,got)


def make_tensors(tc,xs,host):
    tensors=[tc.tensor(x,device="cpu" if host else "cuda",requires_grad=i<5) for i,x in enumerate(xs)]
    require(all(tuple(t.shape)==x.shape and t.dtype=="float32" and t.requires_grad==(i<5)
                for i,(t,x) in enumerate(zip(tensors,xs,strict=True))),"tensor contract")
    return tensors


def accuracy(tc,c,make,expected):
    *xs,w=make()
    y=tc.gated_delta_chunked(*xs)
    (y*w).sum().backward()
    return arrays((y,*(x.grad for x in xs[:5])),expected)


def prepare(tc,c):
    xs=draws(c)
    ts=make_tensors(tc,xs,True)
    return [list(x.shape) for x in ts]


# ENG-GDNC-B1-F2 (2026), registered null and flag flips. B1 bytes and G2 metric.
def compare_leaves(base,got):
    metrics={}
    matches=[]
    for k,x,y in zip(list(BARS)[1:],got,base,strict=True):
        require(x.shape==y.shape and x.dtype==y.dtype==np.float32,"leaf contract")
        matches.append(x.tobytes()==y.tobytes())
        x,y=x.astype("d"),y.astype("d")
        finite=bool(np.isfinite(x).all() and np.isfinite(y).all())
        err=float(np.max(np.abs(x-y))/max(np.max(np.abs(y)),1e-30)) if finite else None
        metrics[k]=dict(error=err,finite=finite,nonzero=bool(x.any()))
    return dict(matches=matches,metrics=metrics)


def flips(tc,make):
    def sequence(slot=None):
        *xs,w=make()
        y=tc.gated_delta_chunked(*xs)
        if slot is not None:
            xs[slot].requires_grad=True
        (y*w).sum().backward()
        return [x.grad.numpy().copy() for x in xs[:5]],all(x.grad is None for x in xs[5:])
    base,clean=sequence()
    result={}
    for name,slot in (("null",None),("A_neg",5),("dt_bias",6)):
        got,none=sequence(slot)
        result[name]=dict(frozen_none=clean and none,**compare_leaves(base,got))
    return result


def compute(tc,name,arm,folder,host,fault):
    pins=json.loads(MANIFEST.read_text())["rows"]
    if name=="prepare":
        return dict(rows={key(c):prepare(tc,c) for c in ALL},terminal="all G1 CPU tensors")
    rows={}
    for c in ([FAULTS[fault][:3]] if fault else selected(name)):
        if name=="G7":
            rows[key(c)]=legacy(tc,arm,folder,c,host)
            continue
        rows[key(c)]=one(tc,name,arm,folder,host,fault,pins,c)
    return dict(rows=rows,terminal="prepared" if host else "readback")


def one(tc,name,arm,folder,host,fault,pins,c):
    xs=draws(c)
    def make():
        return make_tensors(tc,xs,host)
    numeric=name.startswith("G12") or name=="M"
    if numeric:
        expected=targets(c,xs,pins)
    if host:
        ts=make()
        data=dict(shapes=[list(t.shape) for t in ts])
        if name=="G4" and c==(3,33,0):
            data["sequences"]=[len(make()) for _ in range(4)]
        if numeric:
            data["metrics"]=errors(arrays((ts[2],*ts[:5]),expected),expected)
        return data
    if name=="G3":
        return memory(tc,make)
    if name=="G4":
        row=autograd(tc,make)
        if c==(3,33,0):
            row["flips"]=flips(tc,make)
        return row
    if name=="P5":
        return timing(tc,make)
    ys=accuracy(tc,c,make,expected)
    row=errors(ys,expected)
    if name=="M" and not fault:
        row["control"]=pair(folder,key(c),"E_control" if arm=="E3" else arm,ys)
    return row
