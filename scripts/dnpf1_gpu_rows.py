"""Compute registered rows and exact readbacks."""
# Project-Tensor CARRY-I1 (2026) isolated comparisons, GDN step tests (2026).
# Yang, Kautz and Hatamizadeh (2024) recurrence. Local DNPF1 checks and timing.
# Unverified — lead to check.
from pathlib import Path
import os
from statistics import median
import time
import numpy as np

from dnpf1_build import check
import sys
sys.path.insert(0, str(Path(check("E")["source"]) / "tensor_cuda/tests"))
from dnpf1_reference import SHAPES, cases, draws, reference, composed

FAULTS = {"mP1":(0,2,1,"out"), "mP2":(0,3,1,"state"), "mP3":(0,2,1,"input_state"),
          "mP4":(1,1,1,"out"), "mP5":(0,2,1,"out")}
NAMES = ("q","k","v","a","b","A_neg","dt_bias","state")


def selected(name):
    if name == "P2":
        return [c for c in cases() if c[1]==1] + [(i,64,z) for i in range(2) for z in range(2)]
    if name == "P4":
        return [c for c in cases() if c[1] <= 512]
    if name.startswith("P5"):
        return [(int(name[-1]), n, 1) for n in (207,512,1517)]
    return cases()


def key(c):
    return "_".join(map(str,c))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tensors(tc, xs, device):
    return [tc.tensor(x, device=device) for x in xs]


def readback(x):
    y = x.numpy()
    require(y.dtype == np.float32, "expected float32")
    return y


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def snapshot(args):
    return [readback(x).tobytes() for x in args]


def contract(args, before, result):
    changes = [name for name, a, b in zip(NAMES, before, snapshot(args)) if a != b]
    ptrs = [x.data_ptr() for x in result]
    require(len(set(ptrs))==2 and not set(ptrs).intersection(x.data_ptr() for x in args), "aliased result")
    out, state = map(readback,result)
    require(out.shape==tuple(args[2].shape) and state.shape==tuple(args[-1].shape), "result shape")
    require(np.isfinite(out).all() and np.any(out) and np.isfinite(state).all(), "invalid readout/state")
    require(state.tobytes()!=before[-1], "unchanged state")
    return out, state, changes


def prefill(tc, args):
    before = snapshot(args)
    result = tc.gated_delta_prefill(*args)
    out, state, changes = contract(args, before, result)
    return out, state, changes, result[1]


def tokens(args):
    for t in range(args[0].shape[1]):
        yield [x.slice(1,t,1).reshape([x.shape[0], *x.shape[2:]]) for x in args[:5]]


def chain(tc, args, stream=None, compare=False):
    last = args[-1]
    rows = []
    for t, token in enumerate(tokens(args)):
        inputs = [*token,*args[5:7],last]
        before = snapshot(inputs)
        result = tc.gated_delta_step(*inputs)
        out, state, changes = contract(inputs,before,result)
        require(not changes, f"step changed {changes}")
        rows.append(out)
        last = result[1]
        if stream is not None:
            if compare:
                exact_pair((out,state),(np.load(stream,allow_pickle=False) for _ in range(2)),f"P2 step {t}")
            else:
                for x in (out,state):
                    np.save(stream,x,allow_pickle=False)
    if compare:
        require(stream.read(1)==b"", "extra P2 records")
    return np.stack(rows,axis=1),state


def exact_pair(values, expected, label):
    for name,x,y in zip(("out","new_state"),values,expected,strict=True):
        require(same(x,y), f"{label}: {name} mismatch")


def identity(tc, args, n):
    out, state, changes, _ = prefill(tc,args)
    require(not changes, f"changed inputs {changes}")
    ref, last = chain(tc,args)
    exact_pair((out,state),(ref,last),"P1 step")
    chunks = []
    if n == 1517:
        running = args[-1]
        for start, end in ((0,512),(512,1024),(1024,1517)):
            chunk = [x.slice(1,start,end-start) for x in args[:5]]
            read, final, changed, running = prefill(tc,[*chunk,*args[5:7],running])
            require(not changed, "chunk mutated inputs")
            chunks.append(read)
        exact_pair((out,state),(np.concatenate(chunks,axis=1),final),"chunk")
    return dict(tokens=n, chunks=[x.shape[1] for x in chunks], contract=True, bitwise=True)


def invalid():
    for i, name in enumerate(NAMES):
        yield name+".dtype",i,"dtype"
        yield name+".host",i,"host"
        if i not in (5,6):
            yield name+".rank",i,"rank"
    for i in range(5):
        for axis in range(2):
            yield NAMES[i]+(".B",".L")[axis],i,("axis",axis)
    for name, i, shape in [
        ("empty",0,(1,0,2,32)),("zero_keys",0,(1,2,0,32)),("groups",0,(1,2,3,32)),
        ("q_width",0,(1,2,2,33)),("key_heads",1,(1,2,3,32)),("k_width",1,(1,2,2,31)),
        ("heads",2,(1,2,3,4)),("cols",2,(1,2,4,8)),("a_heads",3,(1,2,3)),("b_heads",4,(1,2,5)),
        ("rate",5,(3,)),("bias",6,(5,)),("dk32",7,(1,4,33,4)),("dk256",7,(1,4,288,4)),
        ("dv4",7,(1,4,32,5)),("zero_dk",7,(1,4,0,4)),("zero_dv",7,(1,4,32,0)),
        ("zero_batch",7,(0,4,32,4)),("zero_heads",7,(1,0,32,4)),
        ("grid_b",7,(65536,1,32,4)),("grid_h",7,(1,65536,32,4))]:
        yield name,i,shape
    for i,axes in [(7,range(4)),(0,[1,2]),(2,[2])]:
        for d in axes:
            dims = [1]*4
            dims[d],dims[(d+1)%4] = 2**31,0
            yield f"overflow.{i}.{d}",i,tuple(dims)


def refuse(tc,args):
    try:
        tc.gated_delta_prefill(*args)
    except RuntimeError as exc:
        require("gated_delta_prefill" in str(exc), str(exc))
        return str(exc)
    raise ValueError("accepted invalid arguments")


def refusals(tc, host):
    xs = draws(3,2,1)
    device = "cpu" if host else "cuda"
    valid = tensors(tc,xs,device)
    results = {}
    for label,i,spec in invalid():
        args = valid.copy()
        shape = list(xs[i].shape)
        if spec=="dtype":
            args[i] = tc.tensor(xs[i],device=device,dtype="float16")
        elif spec=="host":
            args[i] = tc.tensor(xs[i],device="cpu")
        elif spec=="rank":
            args[i] = args[i].reshape([*shape,1])
        else:
            if spec[0]=="axis":
                shape[spec[1]] += 1
            else:
                shape = spec
            args[i] = tc.zeros(shape,device=device)
        msg = refuse(tc,args)
        if host:
            require("CUDA tensor" in refuse(tc,valid), "missing storage boundary")
        else:
            require(not prefill(tc,valid)[2], "valid call failed")
        results[label] = msg
    return results


def errors(got, oracle):
    result = {}
    for name, x, y in zip(("out","state"),got,oracle):
        require(x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all(), "nonfinite P4 or shape")
        d = np.abs(x-y)
        result[name+"_abs"] = float(d.max())
        result[name+"_rel"] = float(np.max(d/np.maximum(np.abs(y),np.finfo(np.float64).tiny)))
    return result


def accuracy(tc,args,xs):
    oracle = reference(xs)
    a = errors(list(map(readback,tc.gated_delta_prefill(*args))),oracle)
    b = errors(list(map(readback,composed(tc,args))),oracle)
    return dict(op=a,composed=b)


def measure(tc, fn):
    for _ in range(5):
        y = fn()
        tc.synchronize()
    values = []
    for _ in range(31):
        start = time.perf_counter_ns()
        y = fn()
        tc.synchronize()
        values.append((time.perf_counter_ns()-start)/1e6)
    return values


def timing(tc,args,i):
    parts = list(tokens(args))
    def steps():
        state = args[-1]
        rows = []
        for token in parts:
            o,state = tc.gated_delta_step(*token,*args[5:7],state)
            rows.append(o)
        return rows,state
    def op():
        return tc.gated_delta_prefill(*args)
    end = time.monotonic()+2
    while time.monotonic()<end:
        op()
        tc.synchronize()
    samples = {k:measure(tc,fn) for k,fn in
               (("op",op),("chained",steps),("composed",lambda:composed(tc,args)),("op2",op))}
    return speeds(samples,i)


def speeds(samples,i):
    med = {k:median(v) for k,v in samples.items()}
    return dict(samples_ms=samples,median_ms=med,aa=med["op2"]/med["op"],
                projected_saving_ms=(18 if i==0 else 24)*(med["composed"]-med["op"]))


def compare_fault(fault,out,state,changes,old):
    bad = [k for k,x,y in zip(("out","state"),(out,state),old) if not same(x,y)]
    if changes == ["state"]:
        bad.append("input_state")
    if fault:
        require(FAULTS[fault][-1] in bad, "survived "+fault)
    else:
        require(not bad and not changes, "unset M differs")
    return bad


def mutate(tc, args, xs, folder, c, arm, fault):
    path = folder / (key(c)+".npz")
    if fault=="mP5":
        require(all(not same(x[:,0],x[:,1]) for x in xs[3:5]), "identical gates")
    out,state,changes,_ = prefill(tc,args)
    if arm=="E":
        require(not changes,"E changed inputs")
        np.savez(path,out,state)
        return []
    with np.load(path,allow_pickle=False) as old:
        return compare_fault(fault,out,state,changes,(old["arr_0"],old["arr_1"]))


def compute(tc, name, arm, folder, host=False, fault=None):
    rows = {}
    todo = cases() if host else ([FAULTS[fault][:3]] if fault else selected(name))
    for c in todo:
        i,n,z = c
        xs = draws(*c)
        args = tensors(tc,xs,"cpu" if host else "cuda")
        if host:
            require(all(same(readback(x),v) for x,v in zip(args,xs)), "CPU prep")
            if arm!="B":
                require("CUDA tensor" in refuse(tc,args),"unexpected boundary")
            if name=="P2":
                step = tensors(tc,[x[:,0] for x in xs[:5]],"cpu")
                try:
                    tc.gated_delta_step(*step,*args[5:])
                except RuntimeError as exc:
                    require("gated_delta_step" in str(exc) and "CUDA tensor" in str(exc),str(exc))
                else:
                    raise ValueError("host step accepted")
            if name=="P4" and n<=512:
                reference(xs)
            row = [list(x.shape) for x in args]
        elif name=="P13":
            row = identity(tc,args,n)
        elif name=="P2":
            with (folder/(key(c)+".npy")).open("xb" if arm=="B" else "rb") as f:
                chain(tc,args,f,arm=="E")
            row = dict(steps=n,compared=arm=="E")
        elif name=="P4":
            row = accuracy(tc,args,xs)
        elif name.startswith("P5"):
            row = timing(tc,args,i)
        elif name=="M":
            row = mutate(tc,args,xs,folder,c,arm,fault)
        else:
            raise ValueError(name)
        rows[key(c)] = row
    return dict(rows=rows, refusals=refusals(tc,host) if name=="P13" else {})
