"""CPU refusal witnesses for the session and the existing experimental entries."""
import ctypes
import threading

import pytest
import tensor_cuda as tc


@pytest.fixture
def trace():
    lib = ctypes.CDLL(None)
    lib.ds1def_trace_start.argtypes = [ctypes.c_size_t]
    lib.ds1def_trace_calls.restype = ctypes.c_size_t
    return lib


def refused(trace, error, message, call):
    trace.ds1def_trace_start(0)
    try:
        with pytest.raises(error) as exc:
            call()
    finally:
        trace.ds1def_trace_stop()
    assert str(exc.value) == message
    assert trace.ds1def_trace_calls() == 0


@pytest.mark.parametrize("args,kwargs,reason", [
    pytest.param((False,), dict(batch=0, heads=1, kv_heads=0, device="cpu"),
                 "capacity and geometry must be integers", id="type"),
    pytest.param((1,), dict(batch=0, heads=3, kv_heads=2, device="cpu"),
                 "capacity and geometry must be positive", id="positive"),
    pytest.param((1 << 32,), dict(batch=1, heads=3, kv_heads=2, device="cpu"),
                 "requires 2 <= H/KVH <= 8 and divisible heads", id="gqa"),
    pytest.param((1 << 32,), dict(batch=1, heads=4, kv_heads=2, device="cpu"),
                 "capacity or geometry exceeds native range", id="range"),
    pytest.param((16,), dict(batch=1, heads=4, kv_heads=2, device="cpu"),
                 "device must be cuda or cuda:<ordinal>", id="device"),
])
def test_constructor_order(trace, args, kwargs, reason):
    refused(trace, ValueError, "ApaDecodeSession: " + reason,
            lambda: tc.ApaDecodeSession(*args, **kwargs))


def host_metadata(visible):
    obj = tc.ApaDecodeSession.__new__(tc.ApaDecodeSession)
    obj._producer = threading.current_thread()
    obj._geometry = (1, 4, 2)
    obj._device = "cuda:0"
    obj._capacity = 16
    obj._state = (visible, 0, (0, ()))
    return obj


@pytest.mark.parametrize("case", [
    "owner", "append-unseeded", "decode-unseeded", "duplicate-seed",
    "type", "rank", "query-length", "row-count", "dtype", "device",
])
def test_session_order(trace, case):
    host = tc.empty((1, 4, 1, 128), device="cpu", dtype="bfloat16")
    bad_dtype = tc.empty((1, 4, 1, 128), device="cpu")
    bad_len = tc.empty((1, 4, 2, 128), device="cpu")
    bad_rank = tc.empty((1, 4, 128), device="cpu")
    k1 = tc.empty((1, 2, 1, 128), device="cpu")
    k2 = tc.empty((1, 2, 2, 128), device="cpu")
    cold, warm = host_metadata(0), host_metadata(1)
    if case == "owner":
        cold._producer = threading.Thread()
    error, message, call = {
        "owner": (RuntimeError, "requires the creating producer thread", lambda: cold.decode(None)),
        "append-unseeded": (ValueError, "seed_prefill must succeed first", lambda: cold.append(None, None)),
        "decode-unseeded": (ValueError, "seed_prefill must succeed first", lambda: cold.decode(None)),
        "duplicate-seed": (ValueError, "already seeded", lambda: warm.seed_prefill(None, None)),
        "type": (TypeError, "operands must be TensorCUDA tensors", lambda: warm.append(bad_rank, None)),
        "rank": (ValueError, "operand geometry mismatch", lambda: warm.decode(bad_rank)),
        "query-length": (ValueError, "decode requires L=1", lambda: warm.decode(bad_len)),
        "row-count": (ValueError, "K/V row counts must match and be positive", lambda: warm.append(k1, k2)),
        "dtype": (ValueError, "operands must be bfloat16", lambda: warm.decode(bad_dtype)),
        "device": (ValueError, "operands must be on the session CUDA device", lambda: warm.decode(host)),
    }[case]
    refused(trace, error, "ApaDecodeSession: " + message, call)


FLAG_OFF = "apa_sp: experimental entry requires TC_APA_SP=1 (default OFF)"
FLAG_IDS = (
    "dense", "epsilon", "sp1-diag", "sp2-scores", "sp2-thresholds", "d1", "d1-dump",
    "r2", "spq4", "spq6", "pf2", "eb2b", "eb3", "eb3-pitched", "eb4", "eb4-pitched",
    "python-eb3", "python-eb3-pitched", "python-eb4", "python-eb4-pitched",
    "python-eb2b", "python-dense", "python-packed", "eb3-carry-before-flag",
)


@pytest.mark.parametrize("flag", ["unset", "0"])
@pytest.mark.parametrize("entry", FLAG_IDS)
def test_existing_flag_off(trace, monkeypatch, flag, entry):
    from tensor_cuda import apa_sp2, apa_packed
    if flag == "unset":
        monkeypatch.delenv("TC_APA_SP", raising=False)
    else:
        monkeypatch.setenv("TC_APA_SP", flag)
    from _ds1def_host import descriptor as with_device_label

    def descriptor(shape, dtype):
        return with_device_label(tc.empty(shape, dtype=dtype, device="cpu"))
    q = descriptor((1, 2, 1, 128), "bfloat16")
    k = descriptor((1, 1, 2, 128), "bfloat16")
    qi = descriptor((1, 2, 2, 128), "bfloat16")
    rot = descriptor((1, 128, 128), "float32")
    cb = descriptor((16,), "float32")
    scales = descriptor((1, 1, 2), "float32")
    codes = descriptor((1, 1, 2, 64), "uint8")
    i4 = codes, scales, rot, cb
    c, n, r, b = tc._C, tc._spo2, q, i4
    eb3 = q, k, k, b, 0.088, 8.1
    eb4 = q, k, k, k, k, b, 0.088, 8.1, 0.05
    options = dict(S=2, valid_rows=2, k_row_stride=256, v_row_stride=256)
    call = {
        "dense": lambda: c.apa_selective_attention_sp(q, k, k, k, 0.088, 8.1),
        "epsilon": lambda: c.apa_selective_attention_sp_epsilon(q, k, k, k, 0.088, 0.1, 0.1),
        "sp1-diag": lambda: c.apa_sp1_1_baseline_diagnostics(q, k),
        "sp2-scores": lambda: c.apa_sp2_scores(q, k, k, 0.088, 0, 1, False),
        "sp2-thresholds": lambda: c.apa_sp2_baseline_thresholds(q, k, 0.088, 8.1, False),
        "d1": lambda: n.run(q, k, k, k, 0.088, 8.1),
        "d1-dump": lambda: c.apa_spo2_dump(q, k, k, k, 0.088, 8.1, dump=True),
        "r2": lambda: n.packed_run(q, k, k, b, 0.088, 8.1, fmt="tq4"),
        "spq4": lambda: n.packed_run(q, k, k, b, 0.088, 8.1, fmt="int4", gqa_path="tc"),
        "spq6": lambda: n.packed_run(q, k, k, b, 0.088, 8.1, fmt="tq4", gqa_path="tc"),
        "pf2": lambda: n.packed_prefill(qi, k, k, b, 0.088, 8.1, fmt="tq4"),
        "eb2b": lambda: n.eb2b_run(q, k, k, r, r, b, 0.088, 0.05, delta=8.1, carry="row"),
        "eb3": lambda: n.eb3_run(*eb3),
        "eb3-pitched": lambda: n.eb3_run_pitched(*eb3, **options),
        "eb4": lambda: n.eb4_run(*eb4),
        "eb4-pitched": lambda: n.eb4_run_pitched(*eb4, **options),
        "python-eb3": lambda: tc.apa_eb3(*eb3),
        "python-eb3-pitched": lambda: tc.apa_eb3_pitched(*eb3, **options),
        "python-eb4": lambda: tc.apa_eb4(*eb4),
        "python-eb4-pitched": lambda: tc.apa_eb4_pitched(*eb4, **options),
        "python-eb2b": lambda: tc.apa_eb2b(q, k, k, r, r, b, 0.088, 0.05, delta=8.1, carry="row"),
        "python-dense": lambda: apa_sp2.apa_selective_attention_sp(q, k, k, k, 0.088, 0.1,
                                                                   bulk_bits=4, margins=None),
        "python-packed": lambda: apa_packed.packed_attention(q, k, None, k, 0.088, 0.1,
                                                               bulk_bits=4, margins=None),
        "eb3-carry-before-flag": lambda: n.eb3_run_pitched(*eb3, carry="bad", **options),
    }[entry]
    message = {
        "sp2-scores": "apa_sp2: diagnostics require TC_APA_SP=1 (default OFF)",
        "sp2-thresholds": "apa_sp2: diagnostics require TC_APA_SP=1 (default OFF)",
        "eb2b": "apa_eb2b: TC_APA_SP=1 required",
        "python-eb2b": "apa_eb2b: TC_APA_SP=1 required",
        "eb3-carry-before-flag": "carry must be partition or row",
    }.get(entry, FLAG_OFF)
    refused(trace, RuntimeError, message, call)
