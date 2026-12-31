"""Sample a single pooled Gated DeltaNet forward and a simulated workspace."""
# NVIDIA CUDA 11.2 (2020) cudaMallocAsync, cudaMemPoolGetAttribute.
# Gated Delta Networks (2024) via ENG-DNPF1 (2026) recurrence and draws.
# ENG-GDNC-D1-F1 (2026) entry bank, local counter phases. Unverified — lead to check.
import sys

from gdnc_m0_formulas import ARCHIVE, SIZES, core

sys.path.append(str(ARCHIVE / "tensor_cuda/tests"))
from dnpf1_reference import draws


def used(s):
    return s["device_total"] - s["device_free"]


def sample(tc, weights=0):
    tc.synchronize()
    s = tc.memory_stats()
    return dict(s, residual=used(s)-s["pool_reserved_current"]-weights)


def bank_shape(L, C, state):
    return ((L+C-1)//C, state[1]*state[2]*state[3])


def forward(tc, op, xs, bank, state, C):
    outputs = []
    L = xs[0].shape[1]
    with tc.no_grad():
        for i, start in enumerate(range(0, L, C)):
            tc.write_rows(bank, state.reshape([1,bank.shape[1]]), i)
            length = min(C, L-start)
            y, state = op(*(x.slice(1,start,length) for x in xs[:5]), *xs[5:], state)
            outputs.append(y)
    return outputs, state


def probe(tc, case, host):
    size, L, C = case
    plan = core(*case)
    *arrays, zero = draws(SIZES.index(size), L, 0)
    shape = bank_shape(L,C,zero.shape)
    slices = sum(a.nbytes for a in arrays[:5])//L
    per_row = arrays[2].nbytes//L
    live = arrays[2].nbytes+zero.nbytes
    peak = max(2*zero.nbytes + min(C,L-i)*slices + min(L,i+C)*per_row for i in range(0,L,C))
    requested = [sum(a.nbytes for a in arrays), 4*shape[0]*shape[1], peak, plan["gdnc"]]
    row = dict(plan=plan,requested=requested,bank=list(shape),a3_live=live,simulated=["a4"])
    if host:
        tensors = [tc.tensor(a,device="cpu") for a in arrays]
        if any(tuple(t.shape)!=a.shape or t.dtype!="float32" for t,a in zip(tensors,arrays)):
            raise ValueError("A input")
        return dict(row,shapes=[list(a.shape) for a in arrays],chunks=list(range(0,L,C)),
                    terminal="prepared tc.tensor")
    tc.set_alloc_pooling(True)
    tc.reset_memory_high()
    readings = [sample(tc)]
    with tc.no_grad():
        xs = [tc.tensor(a) for a in arrays]
        readings.append(sample(tc))
        bank = tc.empty(shape)
        readings.append(sample(tc))
        ys, final = forward(tc,tc.gated_delta_prefill,xs,bank,tc.tensor(zero),C)
        readings.append(sample(tc))
        workspace = tc.empty(plan["gdnc"],dtype="uint8")
        readings.append(sample(tc))
    return dict(row, readings=readings, outputs=len(ys), terminal="a4 reserved")
