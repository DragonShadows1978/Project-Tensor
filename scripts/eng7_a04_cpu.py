"""Replay A04 acceptance on saved PX1 words and exported one-lane blend kernels."""
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eng7_a04 as oracle
import eng7_lines as reg

ROOT = reg.TMP / reg.R.name / "a04_host"
PX = reg.ROOT.parent / "tensor_fork_apa_wt_px1/artifacts/px1/gpu"


def host_kernel(arm):
    folder = ROOT / arm
    folder.mkdir(parents=True, exist_ok=False)
    src = (Path(reg.receipt(arm)["export"]) / "tensor_cuda/src/kernels.cu").read_text()
    names = ("apa_blend_softmax_kernel2", "apa_blend_softmax_sink_kernel")
    functions = []
    for name in names:
        start = src.index("template <typename T, bool BOUNDED>\n__global__ void " + name)
        functions.append(src[start:src.index("\n}", start) + 2])
    cpp, lib = folder / "host.cc", folder / "host.so"
    cpp.write_text("""
#include <cmath>
#include <cstdint>
#define __global__
#define __shared__
#define __syncthreads() ((void)0)
#define __expf expf
struct {int x;} blockIdx{0},threadIdx{0},blockDim{1};
template<class T> float ld(const T* a,int i){return a[i];}
template<class T> void st(T* a,int i,float v){a[i]=v;}
""" + "\n".join(functions) + """
extern "C" void run(int heads,int n,bool sink,float z,float* b,float* k,float* s,float* o) {
  for(int h=0;h<heads;++h) for(int r=0;r<n;++r) {
    int offset=(h*n+r)*n;
    if(sink) apa_blend_softmax_sink_kernel<float,false>(b+offset,k+offset,s+h,o+offset,1,1,n,z,0,0,0);
    else apa_blend_softmax_kernel2<float,false>(b+offset,k+offset,o+offset,n,z,1,0,0,0);
  }
}
""")
    subprocess.run(["c++", "-std=c++17", "-shared", "-fPIC", "-O2", cpp, "-o", lib], check=True)
    fn = ctypes.CDLL(str(lib)).run
    ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_float, ptr, ptr, ptr, ptr]
    fn.restype = None
    return fn


# IEEE 754 (2008); PX1-R1 (2026) integer word layout. Host adapter rounds at the two storage boundaries.
def words(x, dtype):
    x = np.ascontiguousarray(x, dtype=np.float32)
    if dtype == "float32":
        return x.view(np.uint32)
    if dtype == "float16":
        return x.astype(np.float16).view(np.uint16)
    u = x.view(np.uint32)
    return ((u + np.uint32(0x7fff) + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def host_api(fn, dtype):
    w = reg.load("eng7_host_px1", reg.SEALED / "px1_witness.py")
    w.np = np

    def tensor(x, dt):
        assert dtype == dt
        return np.ascontiguousarray(w.floats(words(x, dt), dt), dtype=np.float32)

    def blend(b, k, s, z, Lq):
        assert Lq == 0
        output = np.empty_like(b)
        sink = np.zeros(2, np.float32) if s is None else s
        fn(b.shape[1], b.shape[2], s is not None, z, b, k, sink, output)
        return tensor(output, dtype)

    w.tensor = tensor
    w.tc = SimpleNamespace(apa_blend_softmax_sink=blend,
                           apa_blend_softmax=lambda b,k,z,Lq: blend(b,k,None,z,Lq),
                           matmul=lambda a,b: tensor(a @ b, dtype))
    w.output = lambda a: words(a[0].transpose(1, 0, 2), dtype)
    return w


def all_fixture(w, route, dtype):
    nmax = oracle.BASE + max(oracle.LENGTHS)
    rng = np.random.default_rng(81031)
    q, k, values = [rng.standard_normal((1,2,nmax,64), dtype=np.float32) for _ in range(3)]

    def run(n, changed):
        scores = w.tensor(np.full((1,2,n,n), -10000., np.float32), dtype)
        value = values[:, :, :n].copy()
        if changed:
            value[:, :, oracle.CUT + 1:] *= -1.
        if route == "legacy":
            weights = w.tc.apa_blend_softmax(scores, scores, 1., Lq=0)
        else:
            weights = w.tc.apa_blend_softmax_sink(scores, scores, w.tensor(np.full(2,-10000.), dtype), 1., Lq=0)
        return {"out":w.output(w.tc.matmul(weights, w.tensor(value, dtype)))}
    return run


def compare(w, dest, dtype):
    base = dest / "base_out.npy"
    cp = lambda other, n: w.compare(base, dest / (other + "_out.npy"), n, dtype)
    self_pair = cp("rerun", oracle.BASE)
    content = cp("suffix", oracle.CUT + 1)
    length = {k: cp("plus" + str(k), oracle.BASE) for k in oracle.LENGTHS}
    return dict(self_pair=self_pair, content=content, length=length,
                verdict="NONDETERMINISTIC" if self_pair["differing_words"] else
                        "BLOCKER" if content["differing_words"] else "NO_CONTENT_DIFFERENCE")


def controls():
    results = {}
    line = "legacy_float16"
    for name, tag, value, expected in [
            ("negative_zero", "suffix", 0x8000, "ALL_SENTINEL_ZERO"),
            ("signed_self_mismatch", "rerun", 0x8000, "BLOCKER"),
            ("least_subnormal", "plus64", 1, "BLOCKER"),
            ("infinity", "plus9", 0x7c00, "BLOCKER"),
            ("nan", "plus12", 0x7e01, "BLOCKER")]:
        dest = ROOT / "checks" / name
        shutil.copytree(ROOT / "P" / line, dest)
        a = np.load(dest / (tag + "_out.npy"), mmap_mode="r+")
        a.flat[-1] = value
        a.flush()
        got = oracle.all_sentinel_zero("P", line, dest)
        if got["verdict"] != expected:
            raise AssertionError((name, expected, got))
        results[name] = got
    for name, arm, key in [("wrong_arm","B",line), ("wrong_line","P","sdpa_float16")]:
        try:
            oracle.all_sentinel_zero(arm, key, ROOT / "P" / line)
        except ValueError as exc:
            results[name] = str(exc)
        else:
            raise AssertionError(name)
    return results


def main():
    rows = []
    for arm in ("B", "P", "M04"):
        fn = host_kernel(arm)
        build = reg.receipt(arm)
        for line in sorted(oracle.ZERO_IDS):
            route, dtype = line.rsplit("_", 1)
            w = host_api(fn, dtype)
            for mixed in (False, True):
                dest = ROOT / arm / (("mixed-" if mixed else "") + line)
                dest.mkdir()
                run = oracle.mixed_workload(w, route, dtype) if mixed else all_fixture(w, route, dtype)
                for tag, n, changed in [("base",63,False),("rerun",63,False),("suffix",63,True),
                                        *((f"plus{k}",63+k,False) for k in oracle.LENGTHS)]:
                    w.save(dest, tag, run(n, changed))
                res = (oracle.all_sentinel_zero(arm, line, dest) if not mixed and arm == "P"
                       else compare(w, dest, dtype))
                rec = dict(arm=arm, mixed=mixed, line=line, arrays=str(dest), result=res,
                           source=build["sources"]["tensor_cuda/src/kernels.cu"], patch=build["patch_sha256"])
                if arm == "B" and not mixed:
                    rec["sealed_device_arrays_replayed"] = compare(w, PX / line, dtype)
                rows.append(rec)
    result = dict(evidence="CPU one-lane execution of exported float kernel bodies with dtype storage rounding "
                  "and host float32 PV. Device registers, fast exp, subnormal flushing and cuBLAS are unmeasured.",
                  a1_1_check_sha256=reg.sha(reg.ROOT / "scripts/eng7_a04.py"), px1_comparator=reg.WITNESS,
                  rows=rows, controls=controls())
    (reg.R / "A04_HOST.json").write_text(json.dumps(result, indent=2) + "\n")
    for r in rows:
        print(r["arm"], ("mixed-" if r["mixed"] else "") + r["line"], r["result"]["verdict"])


if __name__ == "__main__":
    main()
