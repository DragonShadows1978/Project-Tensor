"""Compute registered rows and exact readbacks."""
# Project-Tensor ENG-DNPF1 (2026) isolated rows, exact bytes, lease and verdicts.
# F4 adds exact mixed-storage checks using ENG8-H (2026) diagnostics.
from pathlib import Path
import numpy as np
import sys
from dnpf1f4_build import ROOT
sys.path.insert(0, str(ROOT / "tensor_cuda/tests"))
from dnpf1_reference import SHAPES, cases, draws

NAMES = ("q","k","v","a","b","A_neg","dt_bias","state")


def selected(name):
    if name == "G2":
        return [c for c in cases() if c[1]==1] + [(i,64,z) for i in range(2) for z in range(2)]
    if name in ("G3", "G4"):
        return []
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


def identity(tc, args, n, path, arm):
    out, state, changes, _ = prefill(tc,args)
    require(not changes, f"changed inputs {changes}")
    if arm == "E":
        with path.open("xb") as f:
            for value in (out,state):
                np.save(f,value,allow_pickle=False)
    else:
        with path.open("rb") as f:
            exact_pair((out,state),(np.load(f,allow_pickle=False) for _ in range(2)),"E vs Epp")
            require(f.read(1)==b"", "extra G1 records")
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
    return dict(tokens=n, chunks=[x.shape[1] for x in chunks], contract=True, bitwise=True, compared=arm=="Epp")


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


def refuse(op, args):
    try:
        op(*args)
    except RuntimeError as exc:
        return str(exc)
    raise ValueError("accepted invalid arguments")


def expected(label, i, host):
    prefix = "gated_delta_prefill: "
    if label.endswith(".dtype"):
        return prefix+"all inputs must be fp32"
    if label.endswith(".host"):
        return host_storage("gated_delta_prefill", "q" if host else NAMES[i])
    if label.endswith(".rank"):
        return prefix+"bad ranks"
    if label.startswith("overflow."):
        return (prefix+NAMES[i]+".shape["+label.split(".")[-1]+"] = 2147483648 "
                "is outside [0, 2147483647], the range this entry computes in int; refused")
    if label=="empty":
        return prefix+"q.shape[1] must be positive"
    if label in ("groups","zero_keys"):
        return prefix+"q.shape[2] must be positive and divide state.shape[1]"
    if label in ("dk32","dk256","dv4"):
        return prefix+"state requires Dk%32==0<=256, Dv%4==0"
    if i==7:
        return prefix+"state extents must be positive with B,H <= 65535"
    normal = [[1,2,2,32],[1,2,2,32],[1,2,4,4],[1,2,4],[1,2,4],[4],[4]]
    want = normal[i].copy()
    if label=="q.L":
        i = 1
        want[1] = 3
        got = normal[i]
    elif label.endswith((".B",".L")):
        got = want.copy()
        got[int(label.endswith(".L"))] += 1
    else:
        got = dict(q_width=[1,2,2,33],key_heads=[1,2,3,32],k_width=[1,2,2,31],heads=[1,2,3,4],
                   cols=[1,2,4,8],a_heads=[1,2,3],b_heads=[1,2,5],rate=[3],bias=[5])[label]
    return prefix+f"{NAMES[i]} shape {got}, expected {want}"+(" after flattening" if i in (5,6) else "")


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
        msg = refuse(tc.gated_delta_prefill,args)
        require(msg == expected(label,i,host),f"{label}: {msg}")
        if host:
            require("CUDA tensor" in refuse(tc.gated_delta_prefill,valid), "missing storage boundary")
        else:
            require(not prefill(tc,valid)[2], "valid call failed")
        results[label] = msg
    return results


def host_storage(op, operand):
    return f"{op}: {operand} must be a CUDA tensor (got host storage)"


def mixed_expected(arm, host):
    ops = ("gated_delta_step",) if arm == "B" else ("gated_delta_step", "gated_delta_prefill")
    return {op: {operand: host_storage(op, "q" if host else operand) for operand in NAMES}
            for op in ops}


def mixed_refusals(tc, arm, host):
    xs = draws(3, 2, 1)
    results = {}
    for op in mixed_expected(arm, host):
        source = xs
        if op == "gated_delta_step":
            source = (*(np.ascontiguousarray(x[:, 0]) for x in xs[:5]), *xs[5:])
        valid = tensors(tc, source, "cpu" if host else "cuda")
        results[op] = {}
        primitive = getattr(tc, op)
        for i, operand in enumerate(NAMES):
            args = valid.copy()
            args[i] = tc.tensor(source[i], device="cpu")
            results[op][operand] = refuse(primitive, args)
    return results


def check_mixed(b, epp, host):
    step = "gated_delta_step"
    prefill = "gated_delta_prefill"
    require(b == mixed_expected("B", host), "G4 build B host-storage messages")
    require(set(epp) == {step, prefill} and epp[step] == b[step],
            f"G4 step differs from B: B={b[step]!r}, Epp={epp.get(step)!r}")
    require(epp[prefill] == mixed_expected("Epp", host)[prefill],
            f"G4 prefill host-storage messages: {epp[prefill]!r}")


def compute(tc, name, arm, folder, host=False):
    if name == "G4":
        return dict(rows={}, refusals=mixed_refusals(tc, arm, host))
    rows = {}
    todo = selected(name)
    for c in todo:
        i,n,z = c
        xs = draws(*c)
        args = tensors(tc,xs,"cpu" if host else "cuda")
        if host:
            require(all(same(readback(x),v) for x,v in zip(args,xs)), "CPU prep")
            if arm!="B":
                require("CUDA tensor" in refuse(tc.gated_delta_prefill,args),"unexpected boundary")
            if name=="G2":
                step = tensors(tc,[x[:,0] for x in xs[:5]],"cpu")
                try:
                    tc.gated_delta_step(*step,*args[5:])
                except RuntimeError as exc:
                    require("gated_delta_step" in str(exc) and "CUDA tensor" in str(exc),str(exc))
                else:
                    raise ValueError("host step accepted")
            row = [list(x.shape) for x in args]
        elif name=="G1":
            row = identity(tc,args,n,folder/(key(c)+".npy"),arm)
        elif name=="G2":
            with (folder/(key(c)+".npy")).open("xb" if arm=="B" else "rb") as f:
                chain(tc,args,f,arm=="Epp")
            row = dict(steps=n,compared=arm=="Epp")
        else:
            raise ValueError(name)
        rows[key(c)] = row
    return dict(rows=rows, refusals=refusals(tc,host) if name=="G3" else {})
