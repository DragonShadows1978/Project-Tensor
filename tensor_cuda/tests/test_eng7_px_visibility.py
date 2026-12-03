"""CPU entry and host-reference checks for ENG7-PX."""
import ctypes
import math
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("mask", [object(), None])
def test_encoder_attention_arguments(causal, mask):
    from tensor_cuda.nn import MultiheadAttention, TransformerEncoderLayer
    from inspect import signature
    signature_of_attention = signature(MultiheadAttention.forward)
    calls = []

    def attention(*args, **kwargs):
        call = signature_of_attention.bind(None, *args, **kwargs)
        call.apply_defaults()
        calls.append(call.arguments)
        return 0

    layer = SimpleNamespace(self_attn=attention, norm1=lambda x: x, norm2=lambda x: x, _ff=lambda x: 0)
    TransformerEncoderLayer.forward(layer, 3, attn_mask=mask, is_causal=causal)
    actual, = calls
    assert actual["x"] == 3 and actual["kv"] is None
    assert actual["attn_mask"] is mask and actual["is_causal"] is causal


@pytest.fixture(scope="module")
def blend(tmp_path_factory):
    # PX1 host edges (2026). ENG7 executes the exported kernel body with a one-lane host adapter.
    src = (Path(__file__).resolve().parents[1] / "src/kernels.cu").read_text()
    defs = []
    for name in ("apa_blend_softmax_kernel2", "apa_blend_softmax_sink_kernel"):
        start = src.index("template <typename T, bool BOUNDED>\n__global__ void " + name)
        defs.append(src[start:src.index("\n}", start) + 2])
    folder = tmp_path_factory.mktemp("blend")
    cpp, lib = folder / "blend.cc", folder / "blend.so"
    cpp.write_text("""
#include <cmath>
#include <cstdint>
#define __expf expf
#define __global__
#define __shared__
#define __syncthreads() ((void)0)
struct {int x;} blockIdx{0},threadIdx{0},blockDim{1};
template<class T> float ld(const T* a,int i){return a[i];}
template<class T> void st(T* a,int i,float v){a[i]=v;}
""" + "\n".join(defs) + """
extern "C" void run(bool sink, int n, float* bulk, float* rank, float* out) {
  float s=0;
  if(sink) apa_blend_softmax_sink_kernel<float,false>(bulk,rank,&s,out,1,1,n,0,0,0,0);
  else apa_blend_softmax_kernel2<float,false>(bulk,rank,out,n,0,1,0,0,0);
}
""")
    subprocess.run(["c++", "-std=c++17", "-shared", "-fPIC", "-O2", cpp, "-o", lib], check=True)
    fn = ctypes.CDLL(str(lib)).run
    fp = ctypes.POINTER(ctypes.c_float)
    fn.argtypes = [ctypes.c_bool, ctypes.c_int, fp, fp, fp]
    fn.restype = None
    return fn


@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("bulk,rank", [
    ([-10000., -5000.], [17., 23.]),
    ([0., -5000., -10000.], [0., 21., 40.]),
    ([-4999., -5000., -5001.], [-5000., 4., -7000.]),
    ([0., 2., 1.], [3., -1., 7.]),
])
def test_prebiased_host_reference(blend, sink, bulk, rank):
    # Milakov and Gimelshein (2018), stable normalization. ENG7 defines the visible domain.
    visible = [i for i, v in enumerate(bulk) if v > -5000]
    mean = sum(abs(bulk[i]) for i in visible) / max(1, len(visible))
    scores = {i: rank[i] if abs(bulk[i]) >= mean else bulk[i] for i in visible}
    maximum = max([*scores.values(), *([0.] if sink else [])], default=0.)
    den = sum(math.exp(v - maximum) for v in scores.values()) + (math.exp(-maximum) if sink else 0.)
    expected = [math.exp(max(scores[i] - maximum, -88.)) / den if i in scores else 0.
                for i in range(len(bulk))]
    array = ctypes.c_float * len(bulk)
    out = array()
    blend(sink, len(bulk), array(*bulk), array(*rank), out)
    for value, want in zip(out, expected):
        if want == 0.:
            assert value == 0.
        else:
            assert value == pytest.approx(want, rel=2e-6, abs=0.)
