"""ENG8 S0 probes for items 2 and 3 on the CPU (GPU hidden) under the host-memory runtime stand-in
(support/eng8s0_fakert.c). Each case runs in its own child. Writes artifacts/eng8_s0/probe/FAKERT_PROBES.json.

Usage (worktree root): python3 -B -P artifacts/eng8_s0/scripts/eng8s0_fakert_probe.py <package parent dir>

Item 3 cases: a control (a + a on CUDA-labelled tensors), then the same op after a caught allocation failure raised by
the engine's own Storage constructor (expand to a 2^38-element output; the stand-in fails allocations above 1 GiB), and
the same with tc.empty (whose binding consumes the slot after the constructor raises, bindings.cpp:1345-1349) as a
second control. Item 2 cases: with device 1 current, the compact packed_rotate / packed_prepare / packed_append and
the guarded packed_prepare_pitched on tensors labelled cuda:0; the stand-in counts allocations and launches per current
device and cudaSetDevice calls.

Prior art: process-per-case isolation and LD_PRELOAD interposition as in ENG3/ENG5's probes (this repo). No other
prior art known to me.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "probe", "FAKERT_PROBES.json")
SRC = os.path.join(HERE, "..", "support", "eng8s0_fakert.c")
SO = "/tmp/eng8s0_shim/eng8s0_fakert.so"

CHILD = r'''
import ctypes, json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
L = ctypes.CDLL(None)
for n in ("eng8_alloc", "eng8_launch", "eng8_setdev", "eng8_oom"):
    getattr(L, n).restype = ctypes.c_ulong
L.cudaPeekAtLastError.restype = ctypes.c_int
def counts():
    return {"alloc_dev0": L.eng8_alloc(0), "alloc_dev1": L.eng8_alloc(1), "launch_dev0": L.eng8_launch(0),
            "launch_dev1": L.eng8_launch(1), "cudaSetDevice_calls": L.eng8_setdev(), "oom": L.eng8_oom()}
def T(shape, dtype="float32"):
    a = np.random.default_rng(20261214).standard_normal(shape).astype(np.float32)
    t = tc._C.tensor(a, "cuda", False)
    return t.astype(dtype) if dtype != "float32" else t
def step(rec, name, fn):
    L.eng8_reset()
    try:
        r = fn()
        rec[name] = {"outcome": "ok", "shape": list(r.shape) if hasattr(r, "shape") else None}
    except Exception as e:
        rec[name] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)[:300]}
    rec[name]["slot_after"] = L.cudaPeekAtLastError()
    rec[name]["counts"] = counts()
case = sys.argv[2]
rec = {"case": case}
if case == "item3_control":
    a = T((4,))
    step(rec, "innocent_add", lambda: a + a)
elif case == "item3_after_storage_oom":
    a = T((1,))
    step(rec, "refused_expand_2^38", lambda: a.expand([2 ** 38]))
    step(rec, "innocent_tensor_upload", lambda: T((4,)))
    c = T((4,)) if rec["innocent_tensor_upload"]["outcome"] == "raised" else None
    step(rec, "innocent_add_after_slot_reported", lambda: c + c)
    step(rec, "refused_expand_again", lambda: a.expand([2 ** 38]))
    d = T((4,)) if False else None
    L.cudaGetLastError.restype = ctypes.c_int
    rec["harness_consumed"] = L.cudaGetLastError()
    e = T((4,))
    step(rec, "innocent_add_after_harness_consume", lambda: e + e)
elif case == "item3_after_empty_oom":
    step(rec, "refused_empty_2^38", lambda: tc._C.empty([2 ** 38], "float32", "cuda"))
    b = T((4,))
    step(rec, "innocent_add", lambda: b + b)
else:
    k = T((1, 1, 4, 128), "bfloat16")
    q = T((1, 1, 1, 128), "bfloat16")
    r = T((1, 128, 128))
    codes = tc._C.tensor(np.zeros((1, 1, 4, 64), np.uint8), "cuda", False)
    sc = T((1, 1, 4))
    bnd = T((15,))
    rows = T((1, 1, 1, 128), "bfloat16")
    rec["k_device"] = k.device
    L.cudaSetDevice(1)
    if case == "item2_packed_rotate":
        step(rec, "call", lambda: tc._spo2.packed_rotate(q, r, 1, True))
    elif case == "item2_packed_prepare":
        step(rec, "call", lambda: tc._spo2.packed_prepare(k, r, 0))
    elif case == "item2_packed_append":
        rot = T((1, 1, 4, 128)); norms = T((1, 1, 4, 1))
        step(rec, "call", lambda: tc._spo2.packed_append(k, codes, sc, rot, norms, bnd, 0, True))
    elif case == "item2_packed_prepare_pitched_control":
        step(rec, "call", lambda: tc._spo2.packed_prepare_pitched(k, r, 0, 4, 4 * 128, 4))
    cur = ctypes.c_int(-1); L.cudaGetDevice(ctypes.byref(cur)); rec["current_device_after"] = cur.value
print("FAKERT " + json.dumps(rec), flush=True)
'''

CASES = ["item3_control", "item3_after_storage_oom", "item3_after_empty_oom", "item2_packed_rotate",
         "item2_packed_prepare", "item2_packed_append", "item2_packed_prepare_pitched_control"]


def main():
    pkg = sys.argv[1]
    os.makedirs(os.path.dirname(SO), exist_ok=True)
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I/usr/local/cuda-12.6/include", "-o", SO, SRC], check=True,
                   timeout=120)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "99"):
        raise SystemExit("REFUSED: CUDA_VISIBLE_DEVICES must hide the GPU (empty or 99)")
    env = dict(os.environ, LD_PRELOAD=SO, TC_APA_SP="1", PYTHONDONTWRITEBYTECODE="1")
    rows = []
    for c in CASES:
        p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, pkg, c], env=env, capture_output=True, text=True,
                           timeout=300, cwd=os.environ.get("TMPDIR", "/tmp"))
        line = [l for l in p.stdout.splitlines() if l.startswith("FAKERT ")]
        rows.append(json.loads(line[-1][7:]) if line else {"case": c, "outcome": "child_error",
                                                          "returncode": p.returncode, "stderr": p.stderr[-1500:]})
    res = {"package_parent": pkg, "env": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")},
           "method": __doc__, "rows": rows}
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(rows, indent=1)[:6000])


if __name__ == "__main__":
    main()
