"""ENG8A-F2 GG0: reproduce REV2-F01, F03, F04 and the bp::Scope residual on a build's package, GPU hidden.

  python3 -B -P scripts/eng8af2_gg0.py <arm F|G> <out.json>

Each case runs in its own child interpreter with the stand-in runtime (tests/support/eng8_fakert.c) preloaded, plus a
small row-support library (AUX_BP below: cudaMemGetInfo and cudaMemPoolGetAttribute stubs, which bp::sample needs and
the stand-in lacks). Signals compared (no clock fields): hi against the Python-int reference; exception type and text;
the CUDA call count; the child's exit status; the error slot (cudaPeekAtLastError) after the call.

Prior art: LD_PRELOAD interposition (ENG3/ENG5/ENG8 stand-ins, this repo); library fault injection (LFI, Marinescu and
Candea, 2009; unverified -- lead to check); scripts/eng8af1_gf0.py (ENG8A-F1). No other prior art known to me.
"""
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = "/tmp/eng8af2_tmp/gg0"
FAKERT = os.path.join(ROOT, "tensor_cuda/tests/support/eng8_fakert.c")
INC = "/usr/local/cuda-12.6/include"

AUX_BP = r'''// ENG8A-F2 row support: bp::sample's memory queries, answered on the host (no device).
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstring>
extern "C" {
cudaError_t cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
  *free_bytes = size_t(1) << 30;
  *total_bytes = size_t(2) << 30;
  return cudaSuccess;
}
cudaError_t cudaMemPoolGetAttribute(cudaMemPool_t, cudaMemPoolAttr, void* value) {
  std::uint64_t zero = 0;
  std::memcpy(value, &zero, sizeof zero);
  return cudaSuccess;
}
}
'''

CHILD = r'''
import ctypes, json, os, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
from tensor_cuda import functional as F
L = ctypes.CDLL(None)
L.eng8_calls.restype = ctypes.c_ulong
L.eng8_injected.restype = ctypes.c_ulong
L.cudaPeekAtLastError.restype = ctypes.c_int
L.eng8_arm.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
case = sys.argv[2]
rec = {"case": case, "module": os.path.realpath(tc._C.__file__)}

def T(shape):
    return tc._C.tensor(np.random.default_rng(20261215).standard_normal(shape).astype(np.float32), "cuda", False)

def step(name, fn):
    L.eng8_reset()
    try:
        fn(); rec[name] = {"outcome": "ok"}
    except BaseException as e:
        rec[name] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)[:300]}
    L.eng8_disarm()
    rec[name]["slot_after"] = L.cudaPeekAtLastError()
    rec[name]["calls"] = L.eng8_calls()
    rec[name]["injected"] = L.eng8_injected()

def ref_hi(first, rows, chunk, keys):
    return [min(max(int(first) + r % int(chunk) + 1, 0), int(keys)) for r in range(rows)]

if case == "f01_causal_hi":
    out = {}
    for t in (np.uint8, np.uint16, np.uint32, np.uint64):
        rows = {}
        for chunk in (1, 4):
            for keys in (1, 6):
                firsts = [-2 ** 63, -2 ** 63 + 1] + list(range(-chunk - 2, keys + 3)) + list(range(2 ** 63 - chunk - 1, 2 ** 63))
                bad = []
                with np.errstate(over="ignore"):
                    for f in firsts:
                        got = F._causal_hi(f, 2 * chunk, t(chunk), keys).astype(np.int64).tolist()
                        if got != ref_hi(f, 2 * chunk, chunk, keys):
                            bad.append({"first": str(f), "got": got, "ref": ref_hi(f, 2 * chunk, chunk, keys)})
                rows[f"chunk{chunk}_keys{keys}"] = {"points": len(firsts), "mismatches": len(bad), "first_mismatch": bad[:1]}
        out[t.__name__] = rows
    rec["causal_hi"] = out
    cap = {}
    def fake(w, v, keys, hidden):
        cap["hi"] = [int(sum(1 for h in hr if not h)) for hr in np.asarray(hidden).astype(bool)]
    F._pv_hiding = fake
    tc._C._nonfinite_value_keys = lambda ww, vv: list(range(6))
    w, v = T((1, 1, 8, 6)), T((1, 1, 6, 4))
    with np.errstate(over="ignore"):
        step("through_causal_pv_uint8", lambda: tc.causal_pv(w, v, chunk_rows=np.uint8(4), first_query=0))
    rec["through_causal_pv_uint8"]["hi"] = cap.get("hi")
    rec["through_causal_pv_uint8"]["hi_reference"] = ref_hi(0, 8, 4, 6)
elif case.startswith(("f03_", "f04_")):
    arg, kind = case[4:].rsplit("_", 1)
    val = {"huge": 10 ** 5000, "D": np.timedelta64(4, "D"), "ns": np.timedelta64(4, "ns")}[kind]
    w, v = T((1, 1, 8, 6)), T((1, 1, 6, 4))
    kw = dict(chunk_rows=4, first_query=0, window=0)
    kw[arg] = val
    step("call", lambda: tc.causal_pv(w, v, **kw))
elif case.startswith("bp_"):
    tc._C.bp_configure(True)
    if case == "bp_unwind":
        x = tc._C.tensor(np.ones((4,), np.float32), "cuda", True)
        seen = []
        def fn(t):
            seen.append(1)
            if len(seen) == 2:
                L.eng8_arm(b"cudaEventDestroy", 0, 1)
                raise ValueError("eng8af2 replay refusal")
            return t + t
        y = tc.checkpoint(fn, x)
        s = y.sum()
        step("call", lambda: s.backward())
    elif case == "bp_scope_normal":
        x = tc._C.tensor(np.ones((4,), np.float32), "cuda", True)
        s = (x + x).sum()
        L.eng8_arm(b"cudaEventDestroy", 1, 1)
        step("call", lambda: s.backward())
    elif case == "bp_end":
        idx = tc._C.bp_begin("eng8af2")
        L.eng8_arm(b"cudaEventSynchronize", 1, 1)
        step("call", lambda: tc._C.bp_end(idx))
    elif case == "bp_begin":
        L.eng8_arm(b"cudaEventCreate", 1, 1)
        step("call", lambda: tc._C.bp_begin("eng8af2"))
    rec["bp_rows_after"] = [r["name"] for r in tc._C.bp_rows()]
    step("configure_off", lambda: tc._C.bp_configure(False))
print("ENG8AF2GG0 " + json.dumps(rec), flush=True)
'''

CASES = (["f01_causal_hi"] + [f"f03_{a}_huge" for a in ("first_query", "window")] +
         [f"f04_{a}_{k}" for a in ("first_query", "window", "chunk_rows") for k in ("D", "ns")] +
         ["bp_unwind", "bp_scope_normal", "bp_end", "bp_begin"])


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def compile_libs():
    os.makedirs(TMP, exist_ok=True)
    fake = os.path.join(TMP, "eng8_fakert.so")
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I" + INC, "-o", fake, FAKERT], check=True, timeout=120)
    src = os.path.join(TMP, "aux_bp.cpp")
    with open(src, "w") as f:
        f.write(AUX_BP)
    aux = os.path.join(TMP, "eng8af2_aux_bp.so")
    subprocess.run(["g++", "-std=c++17", "-O1", "-fPIC", "-shared", "-I" + INC, "-o", aux, src], check=True, timeout=120)
    return fake, aux


def main():
    arm, out = sys.argv[1], sys.argv[2]
    pkg = os.path.join(ROOT, f"tensor_cuda/build-eng8a/{arm}/pkg")
    fake, aux = compile_libs()
    res = {"arm": arm, "pkg": pkg, "module_sha256": sha(os.path.join(pkg, "tensor_cuda",
                                                                    "_tensor_cuda.cpython-312-x86_64-linux-gnu.so")),
           "functional_sha256": sha(os.path.join(pkg, "tensor_cuda", "functional.py")),
           "fakert_source_sha256": sha(FAKERT), "aux_bp_source_sha256": hashlib.sha256(AUX_BP.encode()).hexdigest(),
           "child_sha256": hashlib.sha256(CHILD.encode()).hexdigest(), "cases": {}}
    for case in CASES:
        env = dict(os.environ, LD_PRELOAD=aux + ":" + fake, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1",
                   TMPDIR="/tmp/eng8af2_tmp", TC_APA_SP="1")
        if case.startswith("bp_"):
            env["TC_OP_TIMING"] = "1"
        p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, pkg, case], env=env, capture_output=True, text=True,
                           timeout=300)
        lines = [l for l in p.stdout.splitlines() if l.startswith("ENG8AF2GG0 ")]
        rec = json.loads(lines[-1][11:]) if lines else {}
        rec["child_exit"] = p.returncode
        rec["child_record_present"] = bool(lines)
        rec["stderr_tail"] = p.stderr[-600:]
        res["cases"][case] = rec
        print(case, "exit", p.returncode, json.dumps({k: v for k, v in rec.items() if k in ("call", "through_causal_pv_uint8")})[:300],
              flush=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
