"""Exact host refusals and the registered child hook."""
# Project-Tensor ENG6 and ENG-DNPF1 (2026), empty overflow witnesses and Q1 grid.
# Python 3.7 (2018) register_at_fork. Local hook capture, held-lock and byte checks.
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import inspect
import json
import os
from pathlib import Path
import struct
from unittest.mock import patch

import numpy as np
import pytest
import tensor_cuda as tc
from tensor_cuda import quant


NAMES = ("q", "k", "v", "a", "b", "A_neg", "dt_bias", "state")
SHAPES = ((1, 2, 2, 32), (1, 2, 2, 32), (1, 2, 4, 4), (1, 2, 4), (1, 2, 4),
          (4,), (4,), (1, 4, 32, 4))
STEP = tuple((s[0], *s[2:]) for s in SHAPES[:5]) + SHAPES[5:]
OUTSIDE = "is outside [0, 2147483647], the range this entry computes in int; refused"


def refusal(fn, shapes, i=None, shape=None, dtype="float32"):
    args = [tc.zeros(shape if j == i else s, device="cpu", dtype=dtype if j == i else "float32")
            for j, s in enumerate(shapes)]
    with pytest.raises(RuntimeError) as error:
        fn(*args)
    return str(error.value)


def huge(rank, axis):
    shape = [1] * rank
    shape[axis] = 2**31
    shape[(axis+1) % rank] = 0
    return shape


@pytest.mark.parametrize("i", range(7), ids=NAMES[:7])
def test_prefill_shape(i):
    actual = (1, 3) if i in (5, 6) else (2, *SHAPES[i][1:])
    suffix = " after flattening" if i in (5, 6) else ""
    expected = f"gated_delta_prefill: {NAMES[i]} shape {list(actual)}, expected {list(SHAPES[i])}{suffix}"
    assert refusal(tc.gated_delta_prefill, SHAPES, i, actual) == expected


@pytest.mark.parametrize("i,d", [(i, d) for i in (0, 1, 2, 3, 4, 7) for d in range(len(SHAPES[i]))])
def test_prefill_extent(i, d):
    shape = huge(len(SHAPES[i]), d)
    msg = f"gated_delta_prefill: {NAMES[i]}.shape[{d}] = 2147483648 {OUTSIDE}"
    assert refusal(tc.gated_delta_prefill, SHAPES, i, shape) == msg


@pytest.mark.parametrize("i,shape,msg", [
    (0, (1, 0, 2, 32), "q.shape[1] must be positive"),
    (0, (1, 2, 0, 32), "q.shape[2] must be positive and divide state.shape[1]"),
    (0, (1, 2, 3, 32), "q.shape[2] must be positive and divide state.shape[1]"),
    *((7, s, "state extents must be positive with B,H <= 65535")
      for s in [(0, 4, 32, 4), (1, 0, 32, 4), (1, 4, 0, 4), (1, 4, 32, 0),
                (65536, 1, 32, 4), (1, 65536, 32, 4)]),
    *((7, s, "state requires Dk%32==0<=256, Dv%4==0")
      for s in [(1, 4, 33, 4), (1, 4, 288, 4), (1, 4, 32, 5)]),
])
def test_prefill_limits(i, shape, msg):
    assert refusal(tc.gated_delta_prefill, SHAPES, i, shape) == "gated_delta_prefill: " + msg


def step_cases():
    for i, s in enumerate(STEP):
        yield "dtype_" + NAMES[i], i, s, "float16", "all inputs must be fp32"
    for i in (0, 2, 7):
        yield "rank_" + NAMES[i], i, (*STEP[i], 1), "float32", "bad ranks"
    for i, d in [(7, d) for d in range(4)] + [(0, 1), (2, 1)]:
        yield f"{NAMES[i]}_{d}", i, huge(len(STEP[i]), d), "float32", f"{NAMES[i]}.shape[{d}] = 2147483648 {OUTSIDE}"
    for s in [(1, 4, 33, 4), (1, 4, 288, 4), (1, 4, 32, 5)]:
        yield str(s), 7, s, "float32", "Dk%32==0<=256, Dv%4==0"
    yield "v_heads", 2, (1, 3, 4), "float32", "head mismatch"
    yield "q_heads", 0, (1, 3, 32), "float32", "head mismatch"
    yield "zero_keys", 0, (1, 0, 32), "float32", "q.shape[1] = 0 gives 0 key heads; refused"
    yield "host", None, None, "float32", "q must be a CUDA tensor (got host storage)"


def test_step_messages():
    captured = {}
    for label, i, shape, dtype, expected in step_cases():
        msg = refusal(tc.gated_delta_step, STEP, i, shape, dtype)
        assert msg == "gated_delta_step: " + expected
        captured[label] = msg
    print("STEP_MESSAGES " + json.dumps(captured))


def test_child_hook():
    spec = importlib.util.spec_from_file_location("quant_child", quant.__file__)
    module = importlib.util.module_from_spec(spec)
    with patch.object(os, "register_at_fork", create=True) as register:
        spec.loader.exec_module(module)
    register.assert_called_once()
    callback = register.call_args.kwargs["after_in_child"]
    lookup = module._norm_ppf
    def closure():
        return inspect.getclosurevars(lookup).nonlocals
    cache, old = closure()["cached"], closure()["lock"]
    grid = sorted(set(np.linspace(0, 1, 2001).tolist() + [.5+i/10000 for i in range(-5, 6)] +
                      [1e-12, 1-1e-12, .0001, .9999, 1-.9, 1-.85, 1-.8]))
    assert len(grid) == 2017
    def bits():
        return [struct.pack("<d", lookup(p)) for p in grid]
    before = bits()
    assert cache.cache_info().misses == len(grid)
    with old:
        callback()
        fresh = closure()["lock"]
        assert fresh is not old and closure()["cached"] is cache
        def probe():
            if not fresh.acquire(blocking=False):
                return False
            fresh.release()
            return True
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(probe).result()
        assert bits() == before
    assert cache.cache_info().hits == cache.cache_info().misses == cache.cache_info().currsize == len(grid)
    print("CHILD_CACHE " + json.dumps(cache.cache_info()._asdict()))
