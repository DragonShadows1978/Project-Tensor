"""Replay PX1 A02 fixtures at the exported Python callers with host arithmetic."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eng7_a02 as a02
import eng7_a04_cpu as host
import eng7_lines as reg

SCRATCH = reg.TMP / "r3/a02_host"


# ENG7 A04 (2026) one-lane replay. A2 executes the exported key scan and visibility boundary on host storage.
def host_scan(tree, folder):
    src = (tree / "tensor_cuda/src/matmul.cu").read_text()
    def body(start, end):
        return src[src.index(start):src.index(end, src.index(start))]
    mark = body("template<class Word> __device__ bool nonfinite_word", "template<class Word>\n__global__ void select_values")
    gather = body("template<class Word>\nstd::vector<int> nonfinite_keys", "// Dao et al.")
    dispatch = body("std::vector<int> masked_nonfinite_keys", "NDArray causal_pv(")
    adapter = """
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#define __device__
#define __global__
struct {int x;} blockIdx{0},threadIdx{0},blockDim{1},gridDim{1};
void atomicOr(unsigned* p,unsigned b){*p |= b;}
void pv_check(int){}
void cuda_check_last(const char*){}
enum class DType {Float32,Float16,BFloat16};
struct Device {bool is_cuda()const{return true;}};
struct NDArray {
  DType dtype; int64_t count; void* ptr; Device device; std::vector<unsigned> flags;
  int64_t numel()const{return count;}
  void* data_ptr()const{return ptr ? ptr : (void*)flags.data();}
};
NDArray zeros_checked(std::vector<int> shape,DType dt,Device,const char*){
  return {dt,shape[0],nullptr,{},std::vector<unsigned>(shape[0])};
}
enum class MatmulOperandIssue {None};
struct Plan {int m,k,n,batch; MatmulOperandIssue issue=MatmulOperandIssue::None;} plan;
Plan matmul_operand_plan(const NDArray&,const NDArray&,bool){return plan;}
constexpr int cudaMemcpyDeviceToHost=0;
int cudaMemcpy(void* to,const void* from,size_t bytes,int){std::memcpy(to,from,bytes);return 0;}
"""
    wrapper = """
extern "C" int scan(int dtype,int rows,int keys,int cols,int batch,int64_t count,void* v,int* out){
  plan={rows,keys,cols,batch};
  NDArray value{static_cast<DType>(dtype),count,v,{},{}};
  auto found=masked_nonfinite_keys(value,value);
  std::copy(found.begin(),found.end(),out);
  return found.size();
}
"""
    cpp = folder / "mark.cc"
    cpp.write_text(adapter + mark + gather.replace("<<<grid, 256>>>", "") + dispatch + wrapper)
    lib = folder / "mark.so"
    subprocess.run(["c++", "-std=c++17", "-shared", "-fPIC", "-O2", str(cpp), "-o", str(lib)], check=True)
    fn = ctypes.CDLL(str(lib)).scan
    fn.argtypes = [ctypes.c_int]*5 + [ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    def scan(w, v):
        raw = host.words(v.a, v.dtype)
        keys, cols = v.shape[-2:]
        found = np.empty(keys, np.int32)
        count = fn(("float32", "float16", "bfloat16").index(v.dtype), w.shape[-2], keys, cols,
                   int(np.prod(w.shape[:-2])), raw.size, raw.ctypes.data, found.ctypes.data)
        return found[:count].tolist()
    return scan


# SPD1 NumpyEngine and ENG7 A04 storage rounding (2026). A2 runs the unmodified public wrappers on the PX1 fixture.
class Tensor(np.lib.mixins.NDArrayOperatorsMixin):
    device = "cpu"
    requires_grad = False
    def __init__(self, a, dtype="float32"):
        self.dtype = dtype
        bits = host.words(a, dtype)
        if dtype == "bfloat16":
            self.a = (bits.astype(np.uint32) << 16).view(np.float32)
        else:
            self.a = bits.view(dtype).astype(np.float32)
        self.shape, self.ndim = self.a.shape, self.a.ndim

    def __array_ufunc__(self, op, method, *args, **kwargs):
        if method != "__call__":
            return NotImplemented
        args = [x.a if isinstance(x, Tensor) else x for x in args]
        return Tensor(op(*args, **kwargs), self.dtype)

    def float(self): return self.astype("float32")
    def astype(self, dt): return Tensor(self.a, dt)
    def detach(self): return self
    def reshape(self, shape): return Tensor(self.a.reshape(shape), self.dtype)
    def expand(self, shape): return Tensor(np.broadcast_to(self.a, shape), self.dtype)
    def transpose(self, a, b): return Tensor(self.a.swapaxes(a, b), self.dtype)
    def ge(self, x): return self >= x
    def pow(self, p): return np.power(self, p)
    def sqrt(self): return np.sqrt(self)
    def abs(self): return np.abs(self)
    def sum(self, axes, keep): return Tensor(self.a.sum(tuple(axes), keepdims=keep), self.dtype)
    def min(self, axes, keep): return Tensor(self.a.min(tuple(axes), keepdims=keep), self.dtype)
    def max(self, axes, keep): return Tensor(self.a.max(tuple(axes), keepdims=keep), self.dtype)

    def masked_fill(self, mask, value):
        return Tensor(np.where(mask.a != 0, value, self.a), self.dtype)

    def softmax(self, axis):
        x = np.exp(self.a - self.a.max(axis=axis, keepdims=True))
        return Tensor(x / x.sum(axis=axis, keepdims=True), self.dtype)

    def nan_to_num(self, nan, pos, neg):
        return Tensor(np.nan_to_num(self.a, nan=nan, posinf=pos, neginf=neg), self.dtype)

    def slice(self, axis, start, length):
        sel = [slice(None)] * self.ndim
        sel[axis] = slice(start, start+length)
        return Tensor(self.a[tuple(sel)], self.dtype)


def install(tree, folder, arm):
    tc = ModuleType("tensor_cuda")
    tc.__path__ = [str(tree / "tensor_cuda/tensor_cuda")]
    sys.modules[tc.__name__] = tc
    for part in ("functional", "quant"):
        sys.modules.pop("tensor_cuda." + part, None)
    tc._DEVICE_CAST_DTYPE = {"bfloat16"}
    tc._np_dtype = lambda dtype, **kwargs: dtype
    tc.is_grad_enabled = lambda: False
    tc.tensor = lambda a, dtype="float32", device="cpu": Tensor(a, dtype)
    tc.cat = lambda parts, dim: Tensor(np.concatenate([x.a for x in parts], axis=dim), parts[0].dtype)
    tc.where = lambda c, x, y: Tensor(np.where(c.a != 0, x.a, y.a), x.dtype)
    tc.matmul = lambda a, b, alpha=1., trans_b=False: Tensor(
        (a.a @ (b.a.swapaxes(-2, -1) if trans_b else b.a)) * alpha, a.dtype)
    def causal_softmax(a):
        rows, keys = a.shape[-2:]
        return a.masked_fill(Tensor(np.arange(keys) > (keys-rows+np.arange(rows))[:, None]), -np.inf).softmax(-1)
    tc.causal_softmax = causal_softmax
    tc.fused_sdpa_noncausal = lambda q, k, v, s: tc.matmul(tc.matmul(q, k, s, True).softmax(-1), v)
    tc._C = SimpleNamespace(where=tc.where, set_grad_enabled=lambda enable: None,
        apa_quantize_gather=lambda a, b, c: Tensor(c.a[np.searchsorted(b.a, a.a)], a.dtype))
    if arm == "P":
        tc._C._masked_nonfinite_keys = host_scan(tree, folder)
    from tensor_cuda import functional, quant
    for mod in (functional, quant):
        if not Path(mod.__file__).is_relative_to(tree):
            raise ValueError("caller did not load from export")
    w = reg.load("eng7_cpu_witness", tree / "scripts/px1_witness.py")
    w.tc, w.np = tc, np
    w.raw = lambda t: host.words(t.a, t.dtype)
    return w


def observe(w, route, dt, dest):
    dest.mkdir()
    run = w.workload(route, dt, 63, 31)
    for tag, size, suffix in [("base", 63, False), ("rerun", 63, False), ("suffix", 63, True),
                              *(("plus"+str(k), 63+k, False) for k in w.KS)]:
        w.save(dest, tag, run(size, suffix))
    stats = host.compare(w, dest, dt)
    if route == "positive":
        stats["verdict"] = ("CONTROL_DETECTED" if stats["verdict"] == "BLOCKER" else "CONTROL_FAILED")
    stats["array_sha256"] = {p.name: reg.sha(p) for p in sorted(dest.glob("*.npy"))}
    return stats


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("host replay requires CUDA hidden")
    results = {}
    for arm in ("B", "P", "M02"):
        rec = reg.check(arm)
        folder = SCRATCH / arm
        folder.mkdir(parents=True)
        w = install(Path(rec["export"]), folder, arm)
        lines = {}
        with np.errstate(invalid="ignore", over="ignore"):
            positive = observe(w, "positive", "float32", folder / "positive_float32")
            if positive["verdict"] != "CONTROL_DETECTED":
                raise ValueError(positive)
            for route in ("nonfinite", "quant-nonfinite"):
                for dt in reg.DTYPES:
                    key = route + "_" + dt
                    lines[key] = observe(w, route, dt, folder / key)
            controls = {}
            if arm == "P":
                for dt in reg.DTYPES:
                    dest = folder / ("visibility_" + dt)
                    dest.mkdir()
                    controls[dt] = a02.visibility(w, dt, dest)
        results[arm] = dict(lines=lines, positive=positive, controls=controls,
                            export=rec["export"], module_sha256=rec["module_sha256"])
    historical = {}
    for key in results["P"]["lines"]:
        dt = key.split("_")[-1]
        dest = host.PX / key
        actual = host.compare(w, dest, dt)
        historical[key] = dict(comparator=actual, original=json.loads((dest / "result.json").read_text())["verdict"])
    report = dict(evidence="Host replay of pinned Python callers, sealed PX1 workloads/word comparator, "
                           "exported single-lane key scan on host storage and NumPy fp32 GEMM with dtype rounding. "
                           "Native device launch, cuBLAS and CUDA conversions are unmeasured.",
                  arms=results, px1_device_baseline=historical)
    with (reg.R / "A02_HOST.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    for arm, data in results.items():
        expected = "NO_CONTENT_DIFFERENCE" if arm == "P" else "BLOCKER"
        print(arm, {k:v["verdict"] for k,v in data["lines"].items()})
        if any(v["verdict"] != expected for v in data["lines"].values()):
            return 1
    return int(any(v["verdict"] != "PASS" for v in results["P"]["controls"].values()) or
               any(v["comparator"]["verdict"] != "BLOCKER" or v["original"] != "BLOCKER" for v in historical.values()))


if __name__ == "__main__":
    sys.exit(main())
