"""ENG9-B R-N1: apa_gemm_selective_* refuse an out-of-range causal row0 before any CUDA call (stand-in rows, no device).

Prior art: LD_PRELOAD interposition with the ENG8-A host-memory runtime stand-in (tests/support/eng8_fakert.c, this
repo); CERT C INT32-C for the overflow-free bound. No other prior art known to me.
"""
import ctypes
import json
import os
import shutil
import subprocess
import sys

import pytest

import tensor_cuda as tc

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "support", "eng8_fakert.c")
PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(tc.__file__)))
CUDA_INCLUDE = next((d for d in ("/usr/local/cuda-12.6/include", "/usr/local/cuda/include")
                     if os.path.exists(os.path.join(d, "cuda_runtime_api.h"))), None)
MSG = " invalid bottom-right causal Lq/row0 bounds"
ENTRIES = ("apa_gemm_selective_attention", "apa_gemm_selective_attention_cached", "apa_gemm_selective_debug")
BIG = 2 ** 63 - 1


def _no_device():
    try:
        rt = ctypes.CDLL("libcudart.so.12")
    except OSError:
        return True
    n = ctypes.c_int(0)
    return rt.cudaGetDeviceCount(ctypes.byref(n)) != 0 or n.value == 0


pytestmark = pytest.mark.skipif(not _no_device(), reason="stand-in rows run only when no CUDA device is visible")

CHILD = r'''
import ctypes, json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
L = ctypes.CDLL(None)
for n in ("eng8_calls", "eng8_launch", "eng8_alloc"):
    getattr(L, n).restype = ctypes.c_ulong
entry, L_, S, Lq, row0 = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
def T(shape):
    a = np.random.default_rng(20261221).standard_normal(shape).astype(np.float32)
    return tc._C.tensor(a, "cuda", False).astype("bfloat16")
q, k, v = T((1, 1, L_, 4)), T((1, 1, S, 4)), T((1, 1, S, 4))
kc, ks = tc.apa_gemm_selective_quantize_k(k) if entry.endswith("_cached") else (None, None)
L.cudaGetLastError()
L.eng8_reset()
rec = {}
try:
    if entry == "apa_gemm_selective_debug":
        tc.apa_gemm_selective_debug(q, k, 0.5, 0.0, True, Lq=Lq, row0=row0, window=0)
    else:
        tc.apa_gemm_selective_attention(q, k, v, 0.5, 0.0, True, Lq=Lq, row0=row0, window=0, k_codes=kc, k_scales=ks)
    rec["outcome"] = "ok"
except Exception as e:
    rec["outcome"], rec["message"] = "raised", str(e)
rec["calls"] = L.eng8_calls()
print("ENG9BROW " + json.dumps(rec), flush=True)
'''


@pytest.fixture(scope="module")
def stand_in(tmp_path_factory):
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None or CUDA_INCLUDE is None:
        pytest.skip("no C compiler or no CUDA toolkit headers for the stand-in")
    so = tmp_path_factory.mktemp("eng9b_fakert") / "eng8_fakert.so"
    subprocess.run([cc, "-O1", "-fPIC", "-shared", "-I" + CUDA_INCLUDE, "-o", str(so), SRC], check=True, timeout=120)
    return str(so)


def row(stand_in, entry, L_, S, Lq, row0):
    env = dict(os.environ, LD_PRELOAD=stand_in, PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, PKG_PARENT, entry, str(L_), str(S), str(Lq),
                        str(row0)], env=env, capture_output=True, text=True, timeout=300)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("ENG9BROW ")]
    assert lines, (p.returncode, p.stderr[-2000:])
    return json.loads(lines[-1][9:])


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("L_,row0", [(1, BIG), (2, BIG), (2, BIG - 1)])
def test_row0_overflowing_bound_refused_before_cuda(stand_in, entry, L_, row0):
    rec = row(stand_in, entry, L_, L_, L_, row0)
    assert rec["outcome"] == "raised" and rec["message"] == entry.replace("_cached", "") + MSG, rec
    assert rec["calls"] == 0, rec


@pytest.mark.parametrize("entry", ENTRIES)
def test_row0_boundary(stand_in, entry):
    edge = row(stand_in, entry, 1, 2, 2, 1)
    past = row(stand_in, entry, 1, 2, 2, 2)
    assert edge.get("message", "").endswith(MSG) is False and edge["calls"] > 0, edge
    assert past["outcome"] == "raised" and past["message"] == entry.replace("_cached", "") + MSG, past
    assert past["calls"] == 0, past
