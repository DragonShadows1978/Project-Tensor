"""ENG8A-F1 GF0: reproduce each ENG8A-REV1 finding on a package (Build E before any edit), from its producing path.

  CUDA_VISIBLE_DEVICES=99 python3 -B -P scripts/eng8af1_gf0.py <arm> <pkg parent> <stand-in .c> <out.json>

Rows run in child interpreters with the stand-in runtime preloaded (and, for the rows that need cuBLAS handles, an
injectable cudaDriverGetVersion or a report-allocation failure, the F1 row-support interposer AUX_SRC preloaded first).
F01 and F02 are host captures of the `hidden` pattern the Python code builds (the value keys are host-emulated); the
C++ bounds() lambda is extracted from the arm's matmul.cu and compiled on the host with UBSan and with -fwrapv.
F02's device reproduction is a staged GPU row (gf4_E). F09 is read by AST and by running scripts/eng6_probe.py.

Prior art: LD_PRELOAD interposition and fault injection (ENG8 S0 / ENG8-A stand-in, this repo; LFI, Marinescu and
Candea, 2009 -- unverified, lead to check); the reviewer's probes /tmp/eng8arev1_scratch/probe_standin.py (copied
rows: ra1_unwind_*, bwd_selftest_getdevice, apamq_timer_*, pool/empty_getdefault_fail, causal_pv_overflow_*,
causal_pv_rank9); GCC UndefinedBehaviorSanitizer (-fsanitize=signed-integer-overflow). Ours: the row-support
interposer (cuBLAS stubs, driver-version injection, one-shot operator new failure after a failed cudaGetDevice).
"""
import ast
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = "/tmp/eng8af1_tmp"
INC = "/usr/local/cuda-12.6/include"

AUX_SRC = r'''// ENG8A-F1 row support, preloaded before eng8_fakert for the F1 rows only: cuBLAS handle and GEMM stubs (no device
// work), an injectable cudaDriverGetVersion, and a one-shot operator new failure after a failed cudaGetDevice.
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <cstddef>
#include <cstdlib>
#include <new>

extern "C" int eng8_arm(const char* name, int nth, int code);

namespace {
thread_local bool fail_next_new = false;
int env_int(const char* key) {
  const char* s = std::getenv(key);
  return s ? std::atoi(s) : 0;
}
template <class F> F next_symbol(const char* name) { return reinterpret_cast<F>(dlsym(RTLD_NEXT, name)); }
}  // namespace

void* operator new(std::size_t n) {
  if (fail_next_new) {
    fail_next_new = false;
    throw std::bad_alloc();
  }
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

extern "C" {
cudaError_t cudaGetDevice(int* device) {
  static auto next = next_symbol<cudaError_t (*)(int*)>("cudaGetDevice");
  const cudaError_t e = next(device);
  if (e != cudaSuccess && std::getenv("ENG8F1_AUX_NEW_FAILS_AFTER_GETDEVICE")) fail_next_new = true;
  return e;
}
cudaError_t cudaDriverGetVersion(int* version) {
  const int code = env_int("ENG8F1_AUX_DRIVER_FAILS");
  if (!code) {
    static auto next = next_symbol<cudaError_t (*)(int*)>("cudaDriverGetVersion");
    return next(version);
  }
  eng8_arm("cudaGetDevice", 1, code);
  int device = 0;
  return cudaGetDevice(&device);
}
int cublasCreate_v2(void** handle) {
  *handle = std::malloc(16);
  return 0;
}
int cublasDestroy_v2(void* handle) {
  std::free(handle);
  return 0;
}
int cublasSetStream_v2(void*, cudaStream_t) { return 0; }
int cublasSetAtomicsMode(void*, int) { return 0; }
int cublasSetMathMode(void*, int) { return 0; }
int cublasSetWorkspace_v2(void*, void*, std::size_t) {
  const char* then = std::getenv("ENG8F1_AUX_WORKSPACE_FAILS_THEN");
  if (!then) return 0;
  if (*then) eng8_arm(then, 1, 1);
  return 14;
}
int cublasSgemmStridedBatched(...) { return 0; }
}
'''

CHILD = r'''
import ctypes, json, os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
from tensor_cuda import functional as F
L = ctypes.CDLL(None)
for n in ("eng8_alloc", "eng8_launch", "eng8_setdev", "eng8_oom", "eng8_calls", "eng8_injected"):
    getattr(L, n).restype = ctypes.c_ulong
L.cudaPeekAtLastError.restype = ctypes.c_int
L.cudaGetLastError.restype = ctypes.c_int
L.eng8_arm.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
row = sys.argv[2]
rec = {"row": row, "module": os.path.realpath(tc._C.__file__)}

def counts():
    return {"alloc_dev0": L.eng8_alloc(0), "alloc_dev1": L.eng8_alloc(1), "launch_dev0": L.eng8_launch(0),
            "launch_dev1": L.eng8_launch(1), "cudaSetDevice_calls": L.eng8_setdev(), "calls": L.eng8_calls(),
            "injected": L.eng8_injected()}

def T(shape, dtype="float32", host=None):
    a = np.random.default_rng(20261215).standard_normal(shape).astype(np.float32) if host is None else host
    t = tc._C.tensor(a, "cuda", False)
    return t.astype(dtype) if dtype != "float32" else t

def arm(name, nth, code=1):
    L.eng8_arm(name.encode(), nth, code)

def step(name, fn):
    L.eng8_reset()
    try:
        r = fn()
        rec[name] = {"outcome": "ok"}
        if isinstance(r, dict):
            rec[name]["returned"] = r
    except Exception as e:
        rec[name] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)}
    L.eng8_disarm()
    rec[name]["slot_after"] = L.cudaPeekAtLastError()
    rec[name]["counts"] = counts()

def after():
    step("after_upload_add", lambda: (lambda t: t + t)(T((4,))))

def ref_hi(fq, rows, chunk, S):
    return [min(max(fq + r % chunk + 1, 0), S) for r in range(rows)]

def capture_hidden(fn):
    cap = {}
    def fake(w, v, keys, hidden):
        cap["keys"] = list(keys)
        cap["hidden"] = np.broadcast_to(np.asarray(hidden), np.asarray(hidden).shape).astype(bool).tolist()
        return None
    F._pv_hiding = fake
    L.eng8_reset()
    try:
        fn()
        cap["outcome"] = "ok"
    except Exception as e:
        cap["outcome"] = "raised"; cap["exc_type"] = type(e).__name__; cap["message"] = str(e)
    cap["calls"] = L.eng8_calls()
    return cap

if row.startswith("f01_host_"):
    fq = int(row[len("f01_host_"):])
    S, rows, chunk = 6, 8, 4
    tc._C._nonfinite_value_keys = lambda w, v: list(range(S))
    w = T((1, 1, rows, S)); v = T((1, 1, S, 4))
    cap = capture_hidden(lambda: tc.causal_pv(w, v, chunk_rows=chunk, first_query=fq))
    if "hidden" in cap:
        cap["hi"] = [int(sum(1 for h in hr if not h)) for hr in cap["hidden"]]
    cap["hi_reference"] = ref_hi(fq, rows, chunk, S)
    cap["equal"] = cap.get("hi") == cap["hi_reference"]
    rec["call"] = cap
elif row == "f02_host":
    S = 4
    tc._C._nonfinite_value_keys = lambda w, v: [3]
    w = T((1, 1, 4, S)); v = T((1, 1, S, 8)); m = T((1, 1, 4, S), host=np.zeros((1, 1, 4, S), np.float32))
    cap = capture_hidden(lambda: F._masked_pv(w, v, m, True))
    cap["sdpa_query_rows"] = 1
    cap["hidden_reference_query_rows_1"] = [[False]] * 4
    rec["call"] = cap
elif row == "f03_getdevice":
    arm("cudaGetDevice", 1)
    step("call", lambda: tc._C._bwd_native_selftest("current-device")); after()
elif row == "f03_report_alloc":
    os.environ["ENG8F1_AUX_NEW_FAILS_AFTER_GETDEVICE"] = "1"
    arm("cudaGetDevice", 1)
    step("call", lambda: tc._C._bwd_native_selftest("current-device"))
    os.environ.pop("ENG8F1_AUX_NEW_FAILS_AFTER_GETDEVICE")
    after()
elif row == "f03_driver_version":
    os.environ["ENG8F1_AUX_DRIVER_FAILS"] = "35"
    arm("cudaGetDeviceCount", 1, 35)
    step("call", lambda: tc._C._bwd_native_selftest("current-device"))
    os.environ.pop("ENG8F1_AUX_DRIVER_FAILS")
    after()
elif row in ("f04_timer_unwind", "f04_timer_normal"):
    q = T((1, 1, 1, 64), "float16"); k = T((1, 1, 2, 64), "float16"); v = T((1, 1, 2, 64), "float16")
    if row == "f04_timer_unwind":
        arm("cudaEventSynchronize", 1)
    arm("cudaEventDestroy", 1)
    step("call", lambda: tc._C._apa_int4_profile_stages(q, k, v, 0.125, 1.0, False, 0, 1)); after()
elif row.startswith("f05_"):
    kind = row[4:]
    fake = kind.endswith("_fakekeys")
    kind = kind[:-len("_fakekeys")] if fake else kind
    if kind == "rank9":
        w = T((4, 6)).reshape([1] * 7 + [4, 6]); v = T((6, 8)).reshape([1] * 7 + [6, 8]); kw = dict(chunk_rows=4, first_query=2)
    else:
        w = T((1, 1, 4, 6)); v = T((1, 1, 6, 8))
        kw = {"fq_2p63": dict(chunk_rows=4, first_query=2 ** 63), "fq_m2p63m1": dict(chunk_rows=4, first_query=-2 ** 63 - 1),
              "win_2p63": dict(chunk_rows=4, first_query=4, window=2 ** 63),
              "win_m2p63m1": dict(chunk_rows=4, first_query=4, window=-2 ** 63 - 1)}[kind]
    if fake:
        real = tc._C._nonfinite_value_keys
        tc._C._nonfinite_value_keys = lambda ww, vv: (real(ww, vv), [5])[1]
    step("call", lambda: tc.causal_pv(w, v, **kw))
elif row.startswith("f06_"):
    host = np.random.default_rng(7).standard_normal((1, 2, 12, 8)).astype(np.float32)
    if row == "f06_control_inf_key":
        host[..., 10, :] = np.inf
    tc._C._nonfinite_value_keys = lambda ww, vv: [j for j in range(host.shape[-2]) if not np.isfinite(host[..., j, :]).all()]
    calls = {"pv_hiding": 0, "matmul": 0}
    real_pv, real_mm = F._pv_hiding, tc.matmul
    def pv(*a, **k):
        calls["pv_hiding"] += 1
        return real_pv(*a, **k)
    def mm(*a, **k):
        calls["matmul"] += 1
        return real_mm(*a, **k)
    F._pv_hiding = pv; tc.matmul = mm
    w1 = tc.tensor(np.abs(np.random.default_rng(8).standard_normal((1, 2, 4, 12))).astype(np.float32), device="cuda", requires_grad=True)
    v1 = tc.tensor(host, device="cuda", requires_grad=True)
    step("call", lambda: tc.causal_pv(w1, v1, chunk_rows=4, first_query=4, window=3))
    rec["calls"] = calls
elif row in ("f07_free", "f07_getdevice"):
    a = tc._C.tensor(np.ones((2, 4), np.float32), "cuda", True)
    b = tc._C.tensor(np.ones((4, 3), np.float32), "cuda", True)
    c = tc._C.matmul(a, b, 1.0, False).sum()
    os.environ["ENG8F1_AUX_WORKSPACE_FAILS_THEN"] = "cudaFree" if row == "f07_free" else "cudaGetDevice"
    step("call", lambda: c.backward())
    os.environ.pop("ENG8F1_AUX_WORKSPACE_FAILS_THEN")
    after()
elif row == "f08_alignment":
    sizes = [1, 3, 8, 16, 17, 100, 255, 256, 257, 1000, 4096, 65537]
    ptrs = []
    for fn in ("cudaMalloc", "cudaMallocAsync"):
        for n in sizes:
            p = ctypes.c_void_p()
            e = L.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(n)) if fn == "cudaMalloc" else \
                L.cudaMallocAsync(ctypes.byref(p), ctypes.c_size_t(n), None)
            ptrs.append({"fn": fn, "bytes": n, "status": e, "mod256": (p.value or 0) % 256})
    rec["pointers"] = ptrs
    rec["misaligned"] = sum(1 for x in ptrs if x["mod256"])
elif row.startswith("ra1_unwind_"):
    mode = row[len("ra1_unwind_"):]
    k = T((1, 1, 4, 128), "bfloat16"); q = T((1, 1, 1, 128), "bfloat16"); r = T((1, 128, 128))
    codes = tc._C.tensor(np.zeros((1, 1, 4, 64), np.uint8), "cuda", False)
    sc = T((1, 1, 4)); bnd = T((15,)); rot = T((1, 1, 4, 128)); norms = T((1, 1, 4, 1))
    L.cudaSetDevice(1)
    entry = mode
    arm("cudaLaunchKernel", 1)
    if mode.endswith("_and_restore_fails"):
        arm("cudaSetDevice", 2, 101); entry = mode[:-len("_and_restore_fails")]
    fns = {"rotate": lambda: tc._spo2.packed_rotate(q, r, 1, True), "prepare": lambda: tc._spo2.packed_prepare(k, r, 0),
           "append_tq": lambda: tc._spo2.packed_append(k, codes, sc, rot, norms, bnd, 0, True),
           "append_int4": lambda: tc._spo2.packed_append(k, codes, sc, rot, norms, bnd, 0, False)}
    L.eng8_reset()
    try:
        fns[entry](); rec["call"] = {"outcome": "ok"}
    except Exception as e:
        rec["call"] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)}
    L.eng8_disarm()
    rec["call"]["slot_after"] = L.cudaPeekAtLastError()
    rec["call"]["counts"] = counts()
    cur = ctypes.c_int(-1); L.cudaGetDevice(ctypes.byref(cur)); rec["current_device_after"] = cur.value
    L.cudaSetDevice(0)
    after()
elif row in ("pool_getdefault_fail", "empty_getdefault_fail"):
    if row == "empty_getdefault_fail":
        _ = T((4,))
    arm("cudaDeviceGetDefaultMemPool", 1)
    step("call", (lambda: T((4,))) if row == "pool_getdefault_fail" else tc.empty_cache); after()
print("ENG8AF1ROW " + json.dumps(rec), flush=True)
'''

AUX_ROWS = {"f03_report_alloc", "f03_driver_version", "f07_free", "f07_getdevice", "f06_finite_v", "f06_control_inf_key",
            "f05_fq_2p63", "f05_fq_m2p63m1", "f05_win_2p63", "f05_win_m2p63m1", "f05_rank9"}
ROWS = (["f01_host_" + str(x) for x in (2 ** 63 - 1, 2 ** 63 - 4, 0, 5, -2 ** 63)] + ["f02_host"] +
        ["f03_getdevice", "f03_report_alloc", "f03_driver_version", "f04_timer_unwind", "f04_timer_normal"] +
        [f"f05_{k}{s}" for k in ("fq_2p63", "fq_m2p63m1", "win_2p63", "win_m2p63m1", "rank9") for s in ("", "_fakekeys")] +
        ["f06_finite_v", "f06_control_inf_key", "f07_free", "f07_getdevice", "f08_alignment"] +
        ["ra1_unwind_" + m for m in ("rotate", "prepare", "append_tq", "append_int4", "prepare_and_restore_fails")] +
        ["pool_getdefault_fail", "empty_getdefault_fail"])

BOUNDS_HARNESS = r'''#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <utility>
int main() {
  long long f; int window, keys, rows;
  while (std::scanf("%lld %d %d %d", &f, &window, &keys, &rows) == 4) {
    const int64_t first = f;
    LAMBDA
    for (int r = 0; r < rows; ++r) {
      auto b = bounds(r);
      std::printf("%lld %d %d %d %d %d\n", f, window, keys, r, b.first, b.second);
    }
  }
  return 0;
}
'''


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def build_so(src_text, name, cxx):
    os.makedirs(TMP, exist_ok=True)
    ext = ".cpp" if cxx else ".c"
    src = os.path.join(TMP, name + ext)
    with open(src, "w") as f:
        f.write(src_text)
    so = os.path.join(TMP, name + ".so")
    cc = ["g++", "-std=c++17"] if cxx else ["gcc"]
    subprocess.run(cc + ["-O1", "-fPIC", "-shared", "-I" + INC, "-o", so, src], check=True, timeout=120)
    return so, hashlib.sha256(src_text.encode()).hexdigest()


def extract_bounds(matmul_cu):
    text = open(matmul_cu).read()
    m = re.search(r"  auto bounds = \[&\]\(int r\) \{\n.*?\n  \};\n", text, re.S)
    if not m:
        raise SystemExit("REFUSED: bounds lambda not found in " + matmul_cu)
    return m.group(0)


def bounds_check(lam, tag, cases):
    out = {}
    for mode, flags in (("ubsan", ["-fsanitize=signed-integer-overflow", "-fno-sanitize-recover=all"]),
                        ("fwrapv", ["-fwrapv"])):
        src = os.path.join(TMP, f"bounds_{tag}_{mode}.cpp")
        exe = src[:-4]
        with open(src, "w") as f:
            f.write(BOUNDS_HARNESS.replace("LAMBDA", lam))
        subprocess.run(["g++", "-std=c++17", "-O0", *flags, "-o", exe, src], check=True, timeout=120)
        inp = "".join(f"{f} {w} {k} {r}\n" for f, w, k, r in cases)
        p = subprocess.run([exe], input=inp, capture_output=True, text=True, timeout=60)
        rows = [list(map(int, l.split())) for l in p.stdout.splitlines() if l.strip()]
        bad = []
        for f, w, k, r, lo, hi in rows:
            want_hi = min(max(f + r + 1, 0), k)
            want_lo = max(0, want_hi - w) if w > 0 else 0
            if (lo, hi) != (want_lo, want_hi):
                bad.append({"first": f, "window": w, "keys": k, "r": r, "got": [lo, hi], "want": [want_lo, want_hi]})
        out[mode] = {"exit": p.returncode, "rows": len(rows), "expected_rows": sum(c[3] for c in cases),
                     "mismatches": len(bad), "mismatch_examples": bad[:6], "stderr_tail": p.stderr[-400:]}
    return out


def main():
    arm, pkg, standin_c, out = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3], sys.argv[4]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "99":
        raise SystemExit("REFUSED: run with CUDA_VISIBLE_DEVICES=99 (L58)")
    fakert, fakert_src_sha = build_so(open(standin_c).read(), f"gf0_fakert_{arm}", False)
    aux, aux_sha = build_so(AUX_SRC, f"gf0_aux_{arm}", True)
    res = {"arm": arm, "pkg": pkg, "module_sha256": sha(os.path.join(pkg, "tensor_cuda",
                                                                     "_tensor_cuda.cpython-312-x86_64-linux-gnu.so")),
           "stand_in_source": standin_c, "stand_in_source_sha256": fakert_src_sha, "aux_source_sha256": aux_sha,
           "env": {"CUDA_VISIBLE_DEVICES": "99", "TMPDIR": TMP}, "rows": {}}
    for row in ROWS:
        pre = f"{aux}:{fakert}" if row.split("_fakekeys")[0] in AUX_ROWS else fakert
        env = dict(os.environ, LD_PRELOAD=pre, TC_APA_SP="1", PYTHONDONTWRITEBYTECODE="1", TMPDIR=TMP)
        p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, pkg, row], env=env, capture_output=True,
                           text=True, timeout=300)
        lines = [l for l in p.stdout.splitlines() if l.startswith("ENG8AF1ROW ")]
        rec = json.loads(lines[-1][11:]) if lines else {"child_error": p.returncode, "stderr_tail": p.stderr[-1500:]}
        rec["preload"] = "aux+stand-in" if pre != fakert else "stand-in"
        res["rows"][row] = rec
        print(row, json.dumps(rec.get("call", rec))[:300], flush=True)
    src_root = os.path.dirname(os.path.dirname(pkg)) if arm == "E" else None
    res["note_src_root"] = src_root
    cases = [(f, w, k, r) for k in (1, 6) for r in (1, 4) for w in (0, 3)
             for f in [-2 ** 63, -2 ** 63 + 1] + list(range(-r - 2, k + 3)) + list(range(2 ** 63 - r - 1, 2 ** 63))]
    matmul_cu = sys.argv[5] if len(sys.argv) > 5 else None
    if matmul_cu:
        lam = extract_bounds(matmul_cu)
        res["cpp_bounds"] = {"source": matmul_cu, "source_sha256": sha(matmul_cu), "lambda": lam,
                             "cases": len(cases), **bounds_check(lam, arm, cases)}
    fpy = os.path.join(pkg, "tensor_cuda", "functional.py")
    tree = ast.parse(open(fpy).read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "causal_pv")
    doc = ast.get_docstring(fn, clean=False) or ""
    res["f09_docstring"] = {"file": fpy, "lines": len(doc.splitlines()), "text": doc}
    probe = os.path.join(ROOT, "scripts", "eng6_probe.py")
    p = subprocess.run([sys.executable, "-B", "-P", probe, pkg, os.path.join(TMP, "gf0_eng6_unused.json"), "--shim-dir"],
                       capture_output=True, text=True, timeout=120, env=dict(os.environ, TMPDIR=TMP))
    res["f09_shim_dir_without_value"] = {"probe": probe, "probe_sha256": sha(probe), "exit": p.returncode,
                                         "stderr_tail": p.stderr[-600:], "stdout_tail": p.stdout[-300:]}
    test = os.path.join(ROOT, "tensor_cuda/tests/test_eng8a_stand_in.py")
    ttext = open(test).read()
    res["f08_rows_present_in_test_file"] = {"file": test, "sha256": sha(test),
                                            **{n: n in ttext for n in ("ra1_unwind", "cudaDeviceGetDefaultMemPool",
                                                                       "getdefault")}}
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
