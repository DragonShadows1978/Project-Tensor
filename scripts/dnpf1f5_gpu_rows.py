"""Compute registered rows and exact readbacks."""
# Project-Tensor ENG-DNPF1 (2026): reference draws, exact bytes and chained-step checks.
# Yang, Kautz and Hatamizadeh (ICLR 2025, arXiv 2412.06464): existing gated delta recurrence.
# NIST FIPS 180-4 (2015): SHA-256 for host-byte receipts.
import hashlib
import numpy as np
import sys
from dnpf1f5_gpu_line import ROOT

sys.path.insert(0, str(ROOT / "tensor_cuda/tests"))
import dnpf1_reference as reference

NAMES = ("q","k","v","a","b","A_neg","dt_bias","state")
SHAPES = {(i, batch): (batch, *shape[1:]) for i, shape in enumerate(reference.SHAPES[:2])
          for batch in (3, 10)}


def selected(name):
    require(name == "G5", name)
    return [(i, batch, n, z) for i, batch in SHAPES for n in (1, 33, 207, 512) for z in (0, 1)]


def draws(i, batch, n, z):
    shape = reference.SHAPES[i]
    reference.SHAPES[i] = SHAPES[i, batch]
    try:
        return reference.draws(i, n, z)
    finally:
        reference.SHAPES[i] = shape


def geometry():
    return {key(c): dict(shape=SHAPES[c[:2]], length=c[2], nonzero_state=bool(c[3]))
            for c in selected("G5")}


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
    return contract(args, before, result)


def tokens(args):
    for t in range(args[0].shape[1]):
        yield [x.slice(1,t,1).reshape([x.shape[0], *x.shape[2:]]) for x in args[:5]]


def chain(tc, args):
    last = args[-1]
    rows = []
    for token in tokens(args):
        inputs = [*token,*args[5:7],last]
        before = snapshot(inputs)
        result = tc.gated_delta_step(*inputs)
        out, state, changes = contract(inputs,before,result)
        require(not changes, f"step changed {changes}")
        rows.append(out)
        last = result[1]
    return np.stack(rows,axis=1),state


def exact_pair(values, expected, label):
    for name,x,y in zip(("out","new_state"),values,expected,strict=True):
        require(same(x,y), f"{label}: {name} mismatch")


def identity(tc, args, n, path, arm):
    out, state, changes = prefill(tc,args)
    require(not changes, f"prefill changed {changes}")
    if arm == "E":
        with path.open("xb") as f:
            for value in (out,state):
                np.save(f,value,allow_pickle=False)
    else:
        with path.open("rb") as f:
            exact_pair((out,state),(np.load(f,allow_pickle=False) for _ in range(2)),"E vs Epp")
            require(f.read(1)==b"", "extra G5 records")
        ref, last = chain(tc,args)
        exact_pair((out,state),(ref,last),"P1 step")
    return dict(tokens=n, contract=True, inputs_unchanged=True,
                compared_with_E=arm=="Epp", compared_with_chain=arm=="Epp")


def refuse(op, args):
    try:
        op(*args)
    except RuntimeError as exc:
        return str(exc)
    raise ValueError("accepted host arguments")


def prepare(tc, args, xs, arm):
    host = {}
    for name, tensor, source in zip(NAMES, args, xs, strict=True):
        value = readback(tensor)
        require(same(value, source), f"CPU prep: {name}")
        data = value.tobytes()
        host[name] = dict(shape=list(value.shape), bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    prefill_message = refuse(tc.gated_delta_prefill, args)
    require("CUDA tensor" in prefill_message, prefill_message)
    step_message = None
    count = 0
    if arm == "Epp":
        # Project-Tensor ENG-DNPF1-F4 (2026): construct host step operands from NumPy draws.
        for t in range(xs[0].shape[1]):
            draws_at_t = [source[:, t] for source in xs[:5]]
            token = tensors(tc, [np.ascontiguousarray(x) for x in draws_at_t], "cpu")
            require(all(same(readback(x), source) for x, source in zip(token, draws_at_t, strict=True)),
                    f"CPU token prep: {t}")
            if t == 0:
                step_message = refuse(tc.gated_delta_step, [*token, *args[5:]])
                require("CUDA tensor" in step_message, step_message)
            count += 1
    return dict(operands=host, prefill_boundary=prefill_message, step_boundary=step_message, step_tokens=count)


def compute(tc, name, arm, folder, host=False):
    rows = {}
    for c in selected(name):
        xs = draws(*c)
        args = tensors(tc,xs,"cpu" if host else "cuda")
        if host:
            row = prepare(tc, args, xs, arm)
        else:
            row = identity(tc,args,c[2],folder/(key(c)+".npy"),arm)
        rows[key(c)] = row
    return dict(rows=rows)
