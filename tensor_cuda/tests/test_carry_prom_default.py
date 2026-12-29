"""CARRY-PROM public routes and CPU reference bits."""
# Project-Tensor (2026) P1-D doubles, CARRY-I1 PX1, SP1 dense_scores, AB2 C.
# BLASST (2025) running max, Flash-Decoding (2023) partitions, xUnit Test Patterns
# (2007) fakes. Unverified — lead to check. New paired default and split witness.
import hashlib
import json

import numpy as np
import pytest

from apa_sp1_reference import dense_scores
from carry_i1_reference import refine_mask
from test_carry_i1_dispatch import select, setup_call


def sample(length, delta, rule, reference):
    scores = np.zeros((length, 2050), np.float32)
    scores[:, 0] = 9
    visible = np.arange(2051 - length, 2051)
    if reference:
        mask = refine_mask(scores, delta, rule)
    else:
        width = 2048 if rule == "partition" else scores.shape[1]
        maxima = np.concatenate([np.maximum.accumulate(part, axis=-1)
                                 for part in np.split(scores, [width], axis=-1)], axis=-1)
        mask = (scores >= maxima - np.float32(delta)) & (np.arange(2050) < visible[:, None])
    values = np.zeros((2050, 1), np.float32)
    values[0] = .25
    values[2048] = 1
    exact = scores.copy()
    exact[:, 2048] = 1
    out = dense_scores(np.where(mask, exact, scores), values, lengths=visible)
    assert out.size and np.isfinite(out).all() and np.all(out > 0)
    for row, n in zip(mask, visible):
        assert row[:n].any() and not row[:n].all() and not row[n:].any()
    return out, mask


def bits(pair):
    return tuple(x.tobytes() for x in pair)


def packed(monkeypatch, tmp_path, length, value):
    ns, call, _ = setup_call(monkeypatch, tmp_path, "packed", length)

    def double(*args, **kwargs):
        assert args[0].shape[2] == length and args[1].shape[2] == 2050
        assert args[6] and args[8]
        return sample(length, args[5], kwargs.get("carry", "row"), False)

    monkeypatch.setattr(ns.pkg._spo2, "packed_prefill", double)
    monkeypatch.setattr(ns.pkg._spo2, "packed_run", double)
    select(monkeypatch, value)
    result = call()
    route = ns.packed.last_route()
    print("CARRYPROM_ROW", json.dumps(dict(value=value, length=length, route=route,
                                          hashes=[hashlib.sha256(x).hexdigest() for x in bits(result)])))
    return bits(result), route


@pytest.mark.parametrize("length", [1, 3])
@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_default(monkeypatch, tmp_path, length, value):
    result, route = packed(monkeypatch, tmp_path, length, value)
    assert route["backend"] == ("spq4_packed_r2_tq4_partition" if length == 1
                                else "spq_packed_prefill_tq4_partition")
    assert (result, route) == packed(monkeypatch, tmp_path, length, "partition")
    assert result == bits(sample(length, route["delta"], "partition", True))


@pytest.mark.parametrize("length", [1, 3])
def test_split(monkeypatch, tmp_path, length):
    result, route = packed(monkeypatch, tmp_path, length, "split")
    assert route["backend"] == ("spq4_packed_r2_tq4_partition" if length == 1 else "spq_packed_prefill_tq4_row")
    assert result == bits(sample(length, route["delta"], "split", True))
    if length > 1:
        assert all(a != b for a, b in zip(result, bits(sample(length, route["delta"], "partition", True))))


@pytest.mark.parametrize("length", [1, 3])
def test_dense(monkeypatch, tmp_path, length):
    ns, call, (q, k, kq, v, scale, sinks) = setup_call(monkeypatch, tmp_path, "dense", length)
    assert call() == ("dense_out", "dense_mask")
    assert ns.rec.calls == [("dense_epsilon", (q, k, kq, v, scale, .01, .5, True, sinks, True))]
    assert ns.packed.last_route() == dict(storage="dense", backend="sp_epsilon_dense", l=length,
                                          fallback_reason=None)
