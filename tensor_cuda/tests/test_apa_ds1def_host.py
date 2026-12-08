"""Host refusals, publication and legacy environment checks for APA decode."""
from contextlib import contextmanager
import ctypes as C
import importlib
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest


# ENG3 (Project-Tensor, 2026), glibc LD_PRELOAD interposition. Taken: production
# runtime counter. Ours: isolated session and legacy-entry witnesses.
@pytest.fixture(scope="module")
def counter(tmp_path_factory):
    import tensor_cuda as tc

    root = Path(tc.__file__).resolve().parents[1]
    tmp = tmp_path_factory.mktemp("ds1def_counter")
    shim = tmp / "cudart_count.so"
    cc = os.environ.get("CC", "cc")
    subprocess.run([cc, "-shared", "-fPIC", "-O2", "-mgeneral-regs-only", "-o",
                    str(shim), str(root / "tests/support/cudart_count.c"), "-ldl"],
                   check=True, timeout=60)
    query = tmp / "current_device.so"
    subprocess.run([cc, "-shared", "-fPIC", "-O2", "-x", "c", "-o", str(query), "-", "-ldl"],
                   input=DEVICE_QUERY, text=True, check=True, timeout=60)
    return shim, query


def run_case(counter, function, *args):
    import tensor_cuda as tc

    paths = [Path(__file__).resolve().parent, Path(tc.__file__).absolute().parents[1]]
    inherited = os.environ.get("PYTHONPATH")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", LD_PRELOAD=os.pathsep.join(map(str, counter)),
               PYTHONPATH=os.pathsep.join([*map(str, paths), *([inherited] if inherited else [])]))
    proc = subprocess.run([sys.executable, "-B", "-P", str(Path(__file__).resolve()),
                           function, *args], capture_output=True, text=True, env=env, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def refused(error, message, call, *, calls=0):
    before = count()
    with pytest.raises(error) as exc:
        call()
    assert str(exc.value) == message, str(exc.value)
    assert count() - before == calls, (message, count() - before)


# Project-Tensor P1-F2 (2026): native source-order checks applied to session allocation.
def test_session_allocator_oom_retry():
    source = Path(__file__).resolve().parents[1] / "src/apa_spo/packed_launcher.cuh"
    match = re.search(r"^static NDArray apa_session_empty\([^\n]*\)\s*\{(.*?)^\}",
                      source.read_text(), re.MULTILINE | re.DOTALL)
    assert match, "session allocator definition"
    allocator = match.group(1)
    branch = re.search(r"if\s*\(\s*status\s*==\s*cudaErrorMemoryAllocation\s*\)\s*\{([^{}]*)\}", allocator)
    assert branch, "allocation-failure branch"
    assert [line.strip() for line in branch[1].splitlines() if line.strip()] == [
        "cudaGetLastError();",
        'check_cuda_status(cudaStreamSynchronize(0),"ApaDecodeSession (cudaMallocAsync OOM retry)",'
        '"cudaStreamSynchronize (drain)");',
        "empty_cache();",
        "status=cudaMallocAsync(&a.storage->ptr,bytes,0);",
    ], "ordered OOM recovery steps"
    assert len(re.findall(r"\bcudaMallocAsync\s*\(", allocator)) == 2, "one allocation and one retry"
    assert 'check_cuda_status(status,"ApaDecodeSession","cudaMallocAsync");' in allocator[branch.end():]


SCALE = 128 ** -0.5
PREFIX = "ApaDecodeSession: "
MAX_INT = (1 << 31) - 1
CONSTRUCTORS = {
    "type": (False, dict(batch=0, heads=1, kv_heads=0, device="cpu"), "capacity and geometry must be integers"),
    "positive": (1, dict(batch=0, heads=3, kv_heads=2, device="cpu"), "capacity and geometry must be positive"),
    "gqa": (1 << 32, dict(heads=3, kv_heads=2, device="cpu"), "requires 2 <= H/KVH <= 8 and divisible heads"),
    "gqa-divisibility": (16, dict(heads=5, kv_heads=2), "requires 2 <= H/KVH <= 8 and divisible heads"),
    "gqa-nine": (16, dict(heads=9, kv_heads=1), "requires 2 <= H/KVH <= 8 and divisible heads"),
    "range": (1 << 32, dict(device="cpu"), "capacity or geometry exceeds native range"),
    "range-grid": (100_000, dict(batch=30_000, heads=2, kv_heads=1), "capacity or geometry exceeds native range"),
    "range-query": (1, dict(batch=MAX_INT // 8 + 1, heads=2, kv_heads=1), "capacity or geometry exceeds native range"),
    "range-visible": (MAX_INT - 2046, dict(heads=2, kv_heads=1), "capacity or geometry exceeds native range"),
    "device": (16, dict(device="cpu", scale=0), "device must be cuda or cuda:<ordinal>"),
    "device-ordinal": (16, dict(device="cuda:2147483648"), "device must be cuda or cuda:<ordinal>"),
    "scale-neighbor": (16, dict(scale=0.0883883535861969), "scale must be float32(1/sqrt(128))"),
    "scale-zero": (16, dict(scale=0), "scale must be float32(1/sqrt(128))"),
    "scale-nan": (16, dict(scale=float("nan")), "scale must be float32(1/sqrt(128))"),
    "scale-infinite": (16, dict(scale=float("inf")), "scale must be float32(1/sqrt(128))"),
    "scale-overflow": (16, dict(scale=10**400), "scale must be float32(1/sqrt(128))"),
    "scale-type": (16, dict(scale="0.08838834764831845"), "scale must be float32(1/sqrt(128))"),
}


@pytest.mark.parametrize("case", (*CONSTRUCTORS, "unpacked", "unpacked-wrong-scale", "wrong-current-device",
                                  "capacity", "scale-required"))
def test_constructor(counter, case):
    run_case(counter, "constructor", case)


def constructor(case):
    session = importlib.import_module("tensor_cuda.apa_decode_session")
    defaults = dict(batch=1, heads=4, kv_heads=2, scale=SCALE)
    if case == "unpacked":
        decode = session._spo2._session_decode
        with pytest.MonkeyPatch.context() as mp:
            mp.delattr(session._spo2, "_session_decode")
            refused(RuntimeError, PREFIX + "requires a packed EB3 build", lambda: tc.ApaDecodeSession(16, **defaults))
        assert session._spo2._session_decode is decode
    elif case == "unpacked-wrong-scale":
        with pytest.MonkeyPatch.context() as mp:
            mp.delattr(session._spo2, "_session_decode", raising=False)
            refused(ValueError, PREFIX + "scale must be float32(1/sqrt(128))",
                    lambda: tc.ApaDecodeSession(16, **(defaults | dict(scale=0))))
    elif case == "wrong-current-device":
        with current_device(0):
            refused(ValueError, PREFIX + "current CUDA device differs from session device",
                    lambda: tc.ApaDecodeSession(16, **defaults, device="cuda:1"), calls=1)
    elif case == "capacity":
        # Meszaros, xUnit Test Patterns (2007). Taken: recording stub; ours: session native allocation boundary.
        def allocate(shape, dtype, _device):
            return tc.empty(shape, dtype=dtype, device="cpu")

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(session, "_spo2", SimpleNamespace(
                _session_decode=lambda: None, _session_require_device=lambda index: None,
                _session_allocate=allocate))
            mp.setattr(session, "_device_tables", lambda *args: ())
            before = count()
            for v, p in ((3, 7), (7, 3), (7, 8)):
                obj = tc.ApaDecodeSession(5, **defaults, v_capacity=v, packed_capacity=p)
                assert obj.visible_capacity == min(5, v, p)
                assert [t.shape[2] for t in (*obj._kv, *obj._workspace)] == [5, v, p, p]
            assert count() == before
    elif case == "scale-required":
        with pytest.raises(TypeError, match="required keyword-only argument: .scale."):
            tc.ApaDecodeSession(16, batch=1, heads=4, kv_heads=2)
    else:
        cap, kwargs, message = CONSTRUCTORS[case]
        refused(ValueError, PREFIX + message, lambda: tc.ApaDecodeSession(cap, **(defaults | kwargs)))


def host_tensor(heads, rows, dtype="bfloat16"):
    return tc.empty((1, heads, rows, 128), device="cpu", dtype=dtype)


def host_session(visible):
    obj = tc.ApaDecodeSession.__new__(tc.ApaDecodeSession)
    obj._producer = threading.current_thread()
    obj._geometry = (1, 4, 2)
    obj._device = "cpu"
    obj._capacity = 3
    obj._kv = (host_tensor(2, 5), host_tensor(2, 3))
    obj._workspace = (tc.empty((1, 2, 7, 64), dtype="uint8", device="cpu"),
                      tc.empty((1, 2, 7), device="cpu"))
    obj._tables = tuple(tc.empty((4,), device="cpu") for _ in range(3))
    obj._publish(visible, 0)
    return obj


SESSION_CASES = ("owner", "append-unseeded", "decode-unseeded", "duplicate-seed", "type", "rank",
                 "query-length", "row-count", "dtype", "device", "over-capacity", "append-stale",
                 "decode-stale", "overlap", "alignment", "pickle", "publish", "decode-args")


@pytest.mark.parametrize("case", SESSION_CASES)
def test_session(counter, case):
    run_case(counter, "session_checks", case)


def session_checks(case):
    cold, warm = host_session(0), host_session(1)
    q = host_tensor(4, 1)
    k, v = host_tensor(2, 1), host_tensor(2, 1)
    if case == "owner":
        cold._producer = threading.Thread()
    if case in ("append-stale", "decode-stale"):
        warm._kv[1].mark_modified()
    if case == "device":
        warm._device = "cuda:0"
    if case == "alignment":
        with current_device(0):
            misaligned = cuda_metadata(host_tensor(4, 2), shape=q.shape, offset=2)
            warm._device = "cuda:0"
            refused(ValueError, PREFIX + "query must be 8-byte aligned", lambda: warm.decode(misaligned))
            del misaligned
        return
    if case in ("publish", "decode-args"):
        check_dispatch(warm, case, q, k, v)
        return
    error, message, call = {
        "owner": (RuntimeError, "requires the creating producer thread", lambda: cold.decode(None)),
        "append-unseeded": (ValueError, "seed_prefill must succeed first", lambda: cold.append(None, None)),
        "decode-unseeded": (ValueError, "seed_prefill must succeed first", lambda: cold.decode(None)),
        "duplicate-seed": (ValueError, "already seeded", lambda: warm.seed_prefill(None, None)),
        "type": (TypeError, "operands must be TensorCUDA tensors", lambda: warm.append(k, None)),
        "rank": (ValueError, "operand geometry mismatch",
                 lambda: warm.decode(tc.empty((1, 4, 128), device="cpu"))),
        "query-length": (ValueError, "decode requires L=1", lambda: warm.decode(host_tensor(4, 2))),
        "row-count": (ValueError, "K/V row counts must match and be positive",
                      lambda: warm.append(k, host_tensor(2, 2))),
        "dtype": (ValueError, "operands must be bfloat16", lambda: warm.decode(host_tensor(4, 1, "float32"))),
        "device": (ValueError, "operands must be on the session CUDA device", lambda: warm.decode(q)),
        "over-capacity": (ValueError, "append exceeds capacity",
                          lambda: warm.append(host_tensor(2, 3), host_tensor(2, 3))),
        "append-stale": (ValueError, "stale storage binding or revision", lambda: warm.append(k, v)),
        "decode-stale": (ValueError, "stale storage binding or revision", lambda: warm.decode(q)),
        "overlap": (ValueError, "append source overlaps cache storage",
                    lambda: cold.seed_prefill(host_tensor(2, 3), cold._kv[1])),
        "pickle": (TypeError, "sessions cannot be copied or serialized", lambda: pickle.dumps(warm)),
    }[case]
    refused(error, PREFIX + message, call)


def test_query_alignment_boundary(counter):
    run_case(counter, "query_alignment_boundary")


def query_alignment_boundary():
    warm = host_session(1)
    with current_device(0):
        q = cuda_metadata(host_tensor(4, 2), shape=(1, 4, 1, 128), offset=8)
        warm._device = "cuda:0"
        warm._kv = tuple(map(cuda_metadata, warm._kv))
        warm._workspace = tuple(map(cuda_metadata, warm._workspace))
        warm._tables = (cuda_metadata(tc.empty((2, 128, 128), device="cpu")),
                        cuda_metadata(tc.empty((16,), device="cpu")), warm._tables[2])
        warm._publish(1, 0)

    assert q.data_ptr() % 16 == 8
    lib.eng3_cudart_name.restype = C.c_char_p
    lib.eng3_cudart_count.restype = C.c_ulong
    query = next(i for i in range(lib.eng3_cudart_n()) if lib.eng3_cudart_name(i) == b"cudaGetDevice")
    with current_device(1):
        before, queries_before = count(), lib.eng3_cudart_count(query)
        refused(ValueError, PREFIX + "current CUDA device differs from session device",
                lambda: warm.decode(q), calls=1)
        queries = lib.eng3_cudart_count(query) - queries_before
        assert queries == 1
        assert count() - before - queries == 0


def check_dispatch(warm, case, q, k, v):
    native = SimpleNamespace(_session_append=lambda *args: None, _session_decode=lambda *args: args)
    session = importlib.import_module("tensor_cuda.apa_decode_session")
    before = count()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(session, "_spo2", native)
        out = warm.decode(q)
        if case == "decode-args":
            assert out[0] is q and out[1] is warm._kv[0] and out[2] is warm._kv[1]
        else:
            warm.append(k, v)
            assert warm.visible_rows == 2 and warm.decode(q)[-2] == 2
    assert count() == before


FLAG_OFF = "apa_sp: experimental entry requires TC_APA_SP=1 (default OFF)"
FLAG_IDS = (
    "dense", "epsilon", "sp1-diag", "sp2-scores", "sp2-thresholds", "d1", "d1-dump",
    "r2", "spq4", "spq6", "pf2", "eb2b", "eb3", "eb3-pitched", "eb4", "eb4-pitched",
    "python-eb3", "python-eb3-pitched", "python-eb4", "python-eb4-pitched",
    "python-eb2b", "python-dense", "python-packed", "eb3-carry-before-flag",
)


@pytest.mark.parametrize("flag", ["unset", "0"])
@pytest.mark.parametrize("entry", FLAG_IDS)
def test_existing_flag_off(counter, flag, entry):
    run_case(counter, "legacy", flag, entry)


LEGACY_EB3 = ("eb3", "eb3-pitched", "python-eb3", "python-eb3-pitched")


@pytest.mark.parametrize("flag", ("variant", "early-counter"))
@pytest.mark.parametrize("entry", LEGACY_EB3)
def test_existing_env_checks(counter, flag, entry):
    run_case(counter, "legacy", flag, entry)


def legacy(flag, entry):
    from tensor_cuda import apa_sp2, apa_packed

    for name in ("TC_APA_SP", "APA_FXTC1_VARIANT", "APA_P1_EARLY_COUNTER"):
        os.environ.pop(name, None)
    if flag != "unset":
        os.environ["TC_APA_SP"] = "0" if flag == "0" else "1"
    if flag == "variant":
        os.environ["APA_FXTC1_VARIANT"] = "1"
    if flag == "early-counter":
        os.environ["APA_P1_EARLY_COUNTER"] = "1"

    metadata = flag == "early-counter" or entry in {"r2", "spq4", "spq6", "pf2"}

    def descriptor(shape, dtype):
        host = tc.empty(shape, dtype=dtype, device="cpu")
        return cuda_metadata(host) if metadata else host

    with current_device(0 if metadata else -1):
        q = descriptor((1, 2, 1, 128), "bfloat16")
        k = descriptor((1, 1, 2, 128), "bfloat16")
        qi = descriptor((1, 2, 2, 128), "bfloat16")
        rot = descriptor((1, 128, 128), "float32")
        cb = descriptor((16,), "float32")
        scales = descriptor((1, 1, 2), "float32")
        codes = descriptor((1, 1, 2, 64), "uint8")
        legacy_refusal(tc, apa_sp2, apa_packed, flag, entry, q, k, qi, rot, cb, scales, codes)
        del q, k, qi, rot, cb, scales, codes


def legacy_refusal(tc, apa_sp2, apa_packed, flag, entry, q, k, qi, rot, cb, scales, codes):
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
    if flag == "variant":
        refused(RuntimeError, "apa_eb3: variant B only (APA_FXTC1_VARIANT must be unset or 2)", call)
        return
    if flag == "early-counter":
        refused(ValueError, "APA_P1_EARLY_COUNTER=1: this is an A/B test knob, compiled out of the default "
                "build (only a TC_APA_P1_TEST_HOOKS build honours it); unset APA_P1_EARLY_COUNTER or set it to 0", call)
        return
    message = {
        "sp2-scores": "apa_sp2: diagnostics require TC_APA_SP=1 (default OFF)",
        "sp2-thresholds": "apa_sp2: diagnostics require TC_APA_SP=1 (default OFF)",
        "eb2b": "apa_eb2b: TC_APA_SP=1 required",
        "python-eb2b": "apa_eb2b: TC_APA_SP=1 required",
        "eb3-carry-before-flag": "carry must be partition or row",
    }.get(entry, FLAG_OFF)
    refused(RuntimeError, message, call)


# DLPack (dmlc, 2017) capsule ABI. Taken: production importer.
class DLDevice(C.Structure):
    _fields_ = [("type", C.c_int), ("index", C.c_int)]


class DLType(C.Structure):
    _fields_ = [("code", C.c_uint8), ("bits", C.c_uint8), ("lanes", C.c_uint16)]


class DLTensor(C.Structure):
    _fields_ = [("data", C.c_void_p), ("device", DLDevice), ("ndim", C.c_int),
                ("dtype", DLType), ("shape", C.POINTER(C.c_int64)),
                ("strides", C.POINTER(C.c_int64)), ("byte_offset", C.c_uint64)]


class DLManagedTensor(C.Structure):
    _fields_ = [("tensor", DLTensor), ("ctx", C.c_void_p), ("deleter", C.c_void_p)]


@contextmanager
def current_device(index):
    lib.set_test_current_device(index)
    try:
        yield
    finally:
        lib.set_test_current_device(-1)


def cuda_metadata(host, *, shape=None, offset=0):
    code, bits = {"bfloat16": (4, 16), "float32": (2, 32), "uint8": (1, 8)}[host.dtype]
    dims = host.shape if shape is None else shape
    shape = (C.c_int64 * len(dims))(*dims)
    managed = DLManagedTensor(DLTensor(host.data_ptr(), DLDevice(2, 0), len(shape),
                                       DLType(code, bits, 1), shape, None, offset), None, None)
    capsule = C.pythonapi.PyCapsule_New
    capsule.argtypes = (C.c_void_p, C.c_char_p, C.c_void_p)
    capsule.restype = C.py_object
    result = tc._C._from_dlpack_capsule(capsule(C.byref(managed), b"dltensor", None))
    keepalive.append((host, managed))
    return result


DEVICE_QUERY = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
static int current = -1;
void set_test_current_device(int device) { current = device; }
static void *resolve(const char *name) {
    void *handle = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_NOLOAD);
    return dlsym(handle, name);
}
int cudaGetDevice(int *device) {
    if (current >= 0) {
        *device = current;
        return 0;
    }
    return ((int (*)(int *))resolve("cudaGetDevice"))(device);
}
int cudaStreamSynchronize(void *stream) {
    if (current >= 0) return 0;
    return ((int (*)(void *))resolve("cudaStreamSynchronize"))(stream);
}
"""


def test_counter_positive_control(counter):
    run_case(counter, "positive_control")


def positive_control():
    before = count()
    with pytest.raises(RuntimeError):
        tc.tensor([1.0], device="cuda")
    assert count() - before >= 1


if __name__ == "__main__":
    import tensor_cuda as tc

    lib = C.CDLL(None)
    count = lib.eng3_cudart_calls
    count.restype = C.c_ulong
    keepalive = []
    globals()[sys.argv[1]](*sys.argv[2:])
