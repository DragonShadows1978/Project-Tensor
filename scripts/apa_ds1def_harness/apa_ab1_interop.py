"""APA-AB1-T1 torch <-> tensor_cuda zero-copy views (harness side, read-only engine access).

`tview(t)` returns a torch tensor aliasing the device memory of tensor_cuda Tensor `t` (same shape, same dtype),
through the CUDA Array Interface v2 (no stream key: both libraries launch on the legacy default stream, so stream
order is program order). bf16 has no CAI typestr, so it is exposed as int16 and reinterpreted with Tensor.view.
The view keeps a reference to `t`.

Prior art: Numba CUDA Array Interface (2018) consumed by torch.as_tensor; pybind11 cross-module casting (Jakob et al.
2016) in the C++ accessor. DLPack (2017) is the standard route; the house's P1T-M1 DLPack interop (Project-Tensor
2026, merged to production main 10-13) is not in this lab branch, whose engine source is read-only for this order.
Taken: those mechanisms. Ours: this thin wrapper only.
"""
import torch
import _apa_ab1_interop as _I

# tc::DType enum codes (tensor_cuda/include/tc/core.h): Float32=0 Float16=1 Int64=2 Bool=3 Uint8=4 BFloat16=5
_CAI = {0: ('<f4', None), 1: ('<f2', None), 2: ('<i8', None), 3: ('|b1', None), 4: ('|u1', None),
        5: ('<i2', torch.bfloat16)}
_TORCH = {0: torch.float32, 1: torch.float16, 2: torch.int64, 3: torch.bool, 4: torch.uint8, 5: torch.bfloat16}


class _Holder:
    def __init__(self, ptr, shape, typestr, owner):
        self.__cuda_array_interface__ = dict(data=(int(ptr), False), shape=tuple(int(s) for s in shape),
                                             typestr=typestr, strides=None, version=2)
        self.owner = owner


def info(t):
    addr, shape, dt, nbytes, base, pooled, is_cuda, dev, offset = _I.info(t)
    return dict(addr=addr, shape=tuple(shape), dtype=dt, storage_nbytes=nbytes, base=base, pooled=bool(pooled),
                cuda=bool(is_cuda), device=dev, offset=offset)


def tview(t):
    """Zero-copy torch view of tensor_cuda Tensor t (the view references t)."""
    i = info(t)
    if not i['cuda'] or i['device'] != 0:
        raise RuntimeError('tview: CUDA device 0 tensors only')
    typestr, reinterp = _CAI[i['dtype']]
    h = _Holder(i['addr'], i['shape'], typestr, t)
    x = torch.as_tensor(h, device='cuda')
    if reinterp is not None:
        x = x.view(reinterp)
    assert x.data_ptr() == i['addr'], (x.data_ptr(), i['addr'])
    assert x.dtype == _TORCH[i['dtype']] and tuple(x.shape) == i['shape']
    x._ab1_owner = h
    return x


def storage_nbytes(t):
    return info(t)['storage_nbytes']


_CODE = {torch.float32: 0, torch.float16: 1, torch.int64: 2, torch.bool: 3, torch.uint8: 4, torch.bfloat16: 5}


def alias(t, shape, torch_dtype):
    """Engine Tensor sharing t's Storage with another shape/dtype of equal byte size (metadata only)."""
    return _I.alias(t, [int(s) for s in shape], _CODE[torch_dtype])


def int4_ws(ws):
    """(codes, scales, valid_rows, capacity) engine Tensors sharing an ApaInt4Workspace's Storage (read-only use)."""
    return _I.int4_ws(ws)
