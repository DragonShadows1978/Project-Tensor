"""CARRY-I1 K2 public dispatch and staged helper imports."""
# Project-Tensor P1-D (2026), test_apa_p1d_policy.py:25-150,427-446,574-598.
# xUnit Test Patterns (2007), recording fakes. External source unverified — lead to check.
# CARRY-I1 tests selector, argument identity and route together.
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

import test_apa_p1d_policy as policy


ROOT = Path(__file__).resolve().parents[2]
ENV = "TC_APA_SP_CARRY"
VALUES = (None, "", "split", "row", "partition", "invalid")
NAMES = ("unset", "empty", "split", "row", "partition", "invalid")
CASES = [(storage, i, length) for storage, i, length in
         itertools.product(("packed", "dense"), range(len(VALUES)), (1, 3))]


def select(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)


def tensor_record(t):
    return dict(tag=t.tag, dtype=t.dtype, shape=t.shape, device=t.device, revision=t.revision)


def setup_call(monkeypatch, tmp_path, storage, length):
    monkeypatch.setenv("TC_APA_SP", "1")
    monkeypatch.delenv("TC_APA_SP_STORAGE", raising=False)
    select(monkeypatch, None)
    ns = policy.make_package(monkeypatch)

    def prefill(*args, **kwargs):
        ns.rec.calls.append(("packed_prefill", args, kwargs))
        return "prefill_out", "prefill_mask"

    monkeypatch.setattr(ns.pkg._spo2, "packed_prefill", prefill, raising=False)
    q = policy.FakeTensor((1, 4, length, 128), tag="q")
    k = policy.FakeTensor((1, 2, 2050, 128), tag="k")
    v = policy.FakeTensor((1, 2, 2050, 64), tag="v")
    sinks = policy.FakeTensor((4,), tag="sinks")
    kq = ns.sp2.quantize_sp2_keys(k, 4, storage=storage)
    margins = (policy.packed_table if storage == "packed" else policy.dense_table)(ns, tmp_path)
    scale = 1 / math.sqrt(128)
    ns.rec.calls.clear()

    def call():
        return ns.sp2.apa_selective_attention_sp(q, k, kq, v, scale, .01, bulk_bits=4,
                                                 margins=margins, is_causal=True, sinks=sinks, diagnostics=True)
    return ns, call, (q, k, kq, v, scale, sinks)


@pytest.mark.parametrize("storage,index,length", CASES,
                         ids=[f"{s}-{NAMES[i]}-{n}" for s, i, n in CASES])
def test_dispatch(monkeypatch, tmp_path, storage, index, length):
    ns, call, operands = setup_call(monkeypatch, tmp_path, storage, length)
    q, k, kq, v, scale, sinks = operands
    value = VALUES[index]
    select(monkeypatch, value)
    error = None
    try:
        result = call()
    except ValueError as exc:
        error = str(exc)
    route = ns.packed.last_route()
    quant = ns.packed.last_route("quantize")
    print("CARRYI1_K2", json.dumps(dict(storage=storage, selector=value, length=length,
                                       calls=ns.rec.calls, route=route, quantize=quant, error=error),
                                   default=tensor_record, sort_keys=True))
    assert quant == dict(storage=storage, source="argument", bulk_bits=4, fallback_reason=None,
                         backend="spq4_packed_r2_tq4_partition" if storage == "packed" else "sp_epsilon_dense")
    if value == "invalid" or (storage == "dense" and value in ("row", "partition")):
        assert ns.rec.calls == [], "selector refusal must precede native calls"
        assert route is None
        assert error and ENV in error
        if value == "invalid":
            assert all(x in error for x in ("split", "row", "partition"))
        return
    assert error is None
    if storage == "dense":
        assert ns.rec.calls == [("dense_epsilon", (q, k, kq, v, scale, .01, .5, True, sinks, True))]
        assert route == dict(storage=storage, backend="sp_epsilon_dense", l=length, fallback_reason=None)
        assert result == ("dense_out", "dense_mask")
        return
    e_q = 0.8716110587120056
    delta = policy._independent_delta(.01, e_q)
    expected = (q, k, v, kq._packed_tuple(), scale, delta, True, sinks, True)
    if length == 1:
        mode = "row" if value == "row" else "partition"
        entry = "packed_run"
        kwargs = dict(fmt="tq4", carry=mode, gqa_path="r2")
        backend = "spq4_packed_r2_tq4_" + mode
        assert result == ("packed_out", "packed_mask")
    else:
        mode = "partition" if value in (None, "", "partition") else "row"
        entry = "packed_prefill"
        kwargs = dict(fmt="tq4", carry="partition") if mode == "partition" else dict(fmt="tq4")
        backend = "spq_packed_prefill_tq4_" + mode
        assert result == ("prefill_out", "prefill_mask")
    assert ns.rec.calls == [(entry, expected, kwargs)], "native packed arguments"
    assert route == dict(storage="packed", backend=backend, l=length, fallback_reason=None, delta=delta, e_q=e_q)


def test_each_call_and_enable_precedence(monkeypatch, tmp_path):
    ns, call, _ = setup_call(monkeypatch, tmp_path, "packed", 1)
    for value, expected in (("row", "row"), ("partition", "partition"), ("row", "row"), (None, "partition")):
        select(monkeypatch, value)
        call()
        assert ns.rec.calls[-1][2]["carry"] == expected
    assert len(ns.rec.calls) == 4
    previous = ns.packed.last_route()
    select(monkeypatch, "ROW")
    monkeypatch.delenv("TC_APA_SP")
    with pytest.raises(RuntimeError, match="TC_APA_SP=1"):
        call()
    monkeypatch.setenv("TC_APA_SP", "1")
    with pytest.raises(ValueError, match=ENV):
        call()
    assert len(ns.rec.calls) == 4 and ns.packed.last_route() == previous
    for value in ("row", "partition", "invalid"):
        select(monkeypatch, value)
        for source in ("argument", "environment", "fallback"):
            monkeypatch.delenv("TC_APA_SP_STORAGE", raising=False)
            if source == "environment":
                monkeypatch.setenv("TC_APA_SP_STORAGE", "dense")
            storage = "dense" if source == "argument" else None
            error = None
            bits = 2 if source == "fallback" else 4
            k = policy.keys()
            try:
                dense = ns.sp2.quantize_sp2_keys(k, bits, storage=storage)
                ns.sp2.apa_selective_attention_sp(policy.FakeTensor((2, 4, 1, 128)), k, dense, k,
                                                 1/math.sqrt(128), .01, bulk_bits=bits,
                                                 margins=policy.dense_table(ns, tmp_path))
            except ValueError as exc:
                error = str(exc)
            print("CARRYI1_STORAGE", json.dumps(dict(selector=value, source=source, error=error,
                                                    calls=ns.rec.calls[4:], route=ns.packed.last_route()),
                                              default=tensor_record))
            assert len(ns.rec.calls) == 4, "dense storage refusal must precede quantization"
            assert error and ENV in error
            assert ns.packed.last_route() == previous



def test_line_scripts_import():
    scripts = ROOT / "scripts"
    names = sorted(p.stem for p in scripts.glob("carry_i1_*.py"))
    assert {"carry_i1_gpu_line", "carry_i1_gpu_step", "carry_i1_gpu_verdict"} <= set(names)
    assert not set(names).intersection(sys.stdlib_module_names)
    program = ("import importlib,sys;sys.path.insert(0,sys.argv[1]);"
               "assert sys.flags.safe_path and sys.dont_write_bytecode;"
               "[importlib.import_module(n) for n in sys.argv[2:]]")
    subprocess.run(["timeout", "45s", "nice", "-n", "19", sys.executable, "-B", "-P", "-c",
                    program, os.path.abspath(scripts), *names], check=True, cwd=ROOT)
