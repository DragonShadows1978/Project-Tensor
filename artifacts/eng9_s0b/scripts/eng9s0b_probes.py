"""ENG9 S0-B CPU probes on the base build (GPU hidden): items 2, 8, 9 on host tensors, the exit stderr of a host-only
process, and item 13 (gemm_apa row0) under the ENG8-A stand-in runtime. One child interpreter per row.

Usage: python3 -B -P eng9s0b_probes.py <package parent> <stand-in .so> <out.json>
"""
import json
import os
import subprocess
import sys

PKG, STANDIN, OUT = sys.argv[1], sys.argv[2], sys.argv[3]

HOST_CHILD = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
row = sys.argv[2]
rec = {"row": row, "module": tc._C.__file__}
a = np.array([0.1, -2.5, 3.25, 65504.0, 1e-5, -0.0], np.float32)
assert np.count_nonzero(a) > 0 and np.unique(a).size > 1
try:
    if row == "item8_from_host_numpy":
        t = tc.tensor(a, device="cpu")
        got = t.numpy()
        rec["device"] = str(t.device)
        rec["dtype_shape_ok"] = bool(got.dtype == a.dtype and got.shape == a.shape)
        rec["bitwise_equal"] = bool(np.array_equal(got.view(np.uint32), a.view(np.uint32)))
    elif row == "item8_astype_host_f16":
        t = tc.tensor(a, device="cpu").astype("float16")
        got = t.numpy()
        want = a.astype(np.float16)
        rec["device"] = str(t.device)
        rec["dtype_shape_ok"] = bool(got.dtype == want.dtype and got.shape == want.shape)
        rec["bitwise_equal"] = bool(np.array_equal(got.view(np.uint16), want.view(np.uint16)))
    elif row == "item9_reshape_neg1_host":
        x = np.arange(1, 25, dtype=np.float32)
        t = tc.tensor(x, device="cpu").reshape([2, -1, 3])
        got = t.numpy()
        rec["shape"] = list(got.shape)
        rec["bitwise_equal"] = bool(np.array_equal(got.reshape(-1).view(np.uint32), x.view(np.uint32)))
    elif row == "item2_host_relu":
        tc.tensor(a, device="cpu").relu()
        rec["outcome"] = "ok"
    elif row == "item2_host_add":
        t = tc.tensor(a, device="cpu")
        t + t
        rec["outcome"] = "ok"
    rec.setdefault("outcome", "ok")
except Exception as e:
    rec["outcome"] = "raised"
    rec["exc_type"] = type(e).__name__
    rec["message"] = str(e)
print("ENG9S0BROW " + json.dumps(rec))
'''

EXIT_CHILD = r'''
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
t = tc.tensor(np.ones(3, np.float32), device="cpu")
sys.stdout.write("ENG9S0B_EXIT_CHILD_DONE\n")
'''

STANDIN_CHILD = r'''
import ctypes, json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
L = ctypes.CDLL(None)
for n in ("eng8_calls", "eng8_launch", "eng8_alloc"):
    getattr(L, n).restype = ctypes.c_ulong
L.cudaPeekAtLastError.restype = ctypes.c_int
L.cudaGetLastError.restype = ctypes.c_int
row, row0 = sys.argv[2], int(sys.argv[3])
rec = {"row": row, "row0": row0, "module": tc._C.__file__}
def T(shape):
    a = np.random.default_rng(20261221).standard_normal(shape).astype(np.float32)
    return tc._C.tensor(a, "cuda", False).astype("bfloat16")
q, k, v = T((1, 1, 1, 4)), T((1, 1, 1, 4)), T((1, 1, 1, 4))
rec["operands"] = [[str(x.dtype), list(x.shape), str(x.device)] for x in (q, k, v)]
L.cudaGetLastError()
L.eng8_reset()
try:
    tc.apa_gemm_selective_attention(q, k, v, 0.5, 0.0, True, Lq=1, row0=row0, window=0)
    rec["outcome"] = "ok"
except Exception as e:
    rec["outcome"] = "raised"
    rec["exc_type"] = type(e).__name__
    rec["message"] = str(e)
rec["cuda_calls_in_call"] = L.eng8_calls()
rec["launches_in_call"] = L.eng8_launch(0) + L.eng8_launch(1)
rec["allocs_in_call"] = L.eng8_alloc(0) + L.eng8_alloc(1)
print("ENG9S0BROW " + json.dumps(rec))
'''


def run(code, args, env):
    p = subprocess.run([sys.executable, "-B", "-P", "-c", code, PKG, *args], env=env, capture_output=True, text=True,
                       timeout=300)
    lines = [l for l in p.stdout.splitlines() if l.startswith("ENG9S0BROW ")]
    rec = json.loads(lines[-1][11:]) if lines else {"child_error": p.returncode}
    rec["returncode"] = p.returncode
    rec["stderr_tail"] = p.stderr[-1500:]
    return rec


base_env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1")
base_env.pop("LD_PRELOAD", None)
assert base_env["CUDA_VISIBLE_DEVICES"] == "99"
out = {"package_parent": PKG, "stand_in": STANDIN, "CUDA_VISIBLE_DEVICES": "99", "rows": {}}
for row in ("item8_from_host_numpy", "item8_astype_host_f16", "item9_reshape_neg1_host", "item2_host_relu",
            "item2_host_add"):
    out["rows"][row] = run(HOST_CHILD, [row], base_env)

p = subprocess.run([sys.executable, "-B", "-P", "-c", EXIT_CHILD, PKG], env=base_env, capture_output=True, text=True,
                   timeout=300)
out["rows"]["exit_host_only_tensor_cuda"] = {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}

si_env = dict(base_env, LD_PRELOAD=STANDIN)
for row, row0 in (("item13_row0_int64_max", 2 ** 63 - 1), ("item13_row0_int64_max_minus_1", 2 ** 63 - 2),
                  ("item13_control_row0_1_refused", 1), ("item13_control_row0_0_accepted", 0)):
    out["rows"][row] = run(STANDIN_CHILD, [row, str(row0)], si_env)

with open(OUT, "w") as f:
    json.dump(out, f, indent=1)
for k, v in out["rows"].items():
    print(k, json.dumps({x: v.get(x) for x in v if x not in ("stderr_tail", "module")})[:600])
