"""Functional prefill on grouped heads."""
# Project-Tensor gated_delta_step tests (2026), local byte comparison and branching.
import os

import numpy as np
import pytest
import tensor_cuda as tc

from dnpf1_reference import draws


def test_prefill_contract():
    xs = draws(3, 3, 1)
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "99":
        with pytest.raises(RuntimeError, match="gated_delta_prefill"):
            tc.gated_delta_prefill(*(tc.tensor(x, device="cpu") for x in xs))
        return
    args = [tc.tensor(x) for x in xs]
    before = [x.numpy().tobytes() for x in args]
    out, state = tc.gated_delta_prefill(*args)
    assert [x.numpy().tobytes() for x in args] == before
    assert not {out.data_ptr(), state.data_ptr()}.intersection(x.data_ptr() for x in args)
    assert out.data_ptr() != state.data_ptr()
    last = args[-1]
    rows = []
    for t in range(3):
        row, last = tc.gated_delta_step(*(tc.tensor(x[:, t]) for x in xs[:5]), *args[5:7], last)
        rows.append(row.numpy())
    assert out.numpy().tobytes() == np.stack(rows, axis=1).tobytes()
    assert state.numpy().tobytes() == last.numpy().tobytes()
