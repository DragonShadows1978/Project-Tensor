"""ENG8-A CPU smoke of _pv_hiding / _masked_pv / causal_pv control flow under the runtime stand-in (GPU hidden), with
_nonfinite_value_keys and tc.matmul replaced by fakes in the child: shapes, grouping count and broadcasting only (the
stand-in executes no kernel, so mask values read back from device slices are not real). Not gate evidence.

  CUDA_VISIBLE_DEVICES=99 LD_PRELOAD=<stand-in .so> python3 -B -P scripts/eng8a_pv_smoke.py <pkg parent>

Prior art: no prior art known to me.
"""
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
from tensor_cuda import functional as F
calls = []
def fake_matmul(a, b, *x, **k):
    calls.append((list(a.shape), list(b.shape)))
    return tc._C.tensor(np.zeros(tuple(a.shape[:-1]) + (b.shape[-1],), np.float32), "cuda", False)
tc.matmul = fake_matmul
rec = {}
def run(name, keys, fn):
    tc._C._nonfinite_value_keys = lambda w, v: keys
    calls.clear()
    try:
        out = fn(); rec[name] = {"outcome": "ok", "shape": list(out.shape), "matmul_calls": list(calls)}
    except Exception as e:
        rec[name] = {"outcome": "raised", "exc": type(e).__name__, "msg": str(e)[:300], "matmul_calls": list(calls)}
dev = lambda a, rg=False: tc._C.tensor(np.asarray(a, np.float32), "cuda", rg)
w, v = dev(np.ones((1, 2, 4, 12))), dev(np.ones((1, 2, 12, 8)))
run("causal_pv_window3_keys_0_5_10", [0, 5, 10], lambda: tc.causal_pv(w, v, chunk_rows=4, first_query=4, window=3))
run("causal_pv_window0_key10", [10], lambda: tc.causal_pv(w, v, chunk_rows=4, first_query=4))
run("causal_pv_none", [], lambda: tc.causal_pv(w, v, chunk_rows=4, first_query=4))
wg, vg = dev(np.ones((1, 2, 4, 12)), True), dev(np.ones((1, 2, 12, 8)), True)
run("causal_pv_grad_two_patterns", [0, 5, 10], lambda: tc.causal_pv(wg, vg, chunk_rows=2, first_query=4, window=3))
m = np.zeros((4, 4), np.float32); m[np.triu_indices(4, 1, 4)] = -np.inf
w4, v4 = dev(np.ones((1, 1, 4, 4))), dev(np.ones((1, 1, 4, 8)))
run("masked_band_key3", [3], lambda: F._masked_pv(w4, v4, dev(m), False))
run("masked_causal_key1_mask31", [1], lambda: F._masked_pv(w4, v4, dev(np.where(np.arange(16).reshape(4, 4) == 13, -np.inf, 0)), True))
run("masked_rank4_mask", [3], lambda: F._masked_pv(dev(np.ones((2, 3, 4, 4))), dev(np.ones((2, 3, 4, 8))), dev(np.broadcast_to(m, (2, 1, 4, 4))), False))
run("masked_scalar_mask", [3], lambda: F._masked_pv(w4, v4, 0.0, False))
run("masked_value_rank2", [3], lambda: F._masked_pv(w4, dev(np.ones((4, 8))), dev(m), False))
print("SMOKE " + json.dumps(rec))
