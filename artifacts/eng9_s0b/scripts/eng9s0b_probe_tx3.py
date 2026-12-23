"""ENG9 S0-B item 10 CPU probes (GPU hidden): int4 operand refusals on host tensors and the strict dtype lookup."""
import json, os, subprocess, sys

PKG, OUT = sys.argv[1], sys.argv[2]
CHILD = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
row = sys.argv[2]
rec = {"row": row}
N, K = 4, 8
p = tc.tensor(np.arange(N * K // 2, dtype=np.uint8).reshape(N, K // 2), device="cpu", dtype="uint8")
def s(G): return tc.tensor(np.full((N, G), 0.5, np.float16), device="cpu", dtype="float16")
calls = {
    "dequant_gs0": lambda: tc.int4_dequant(p, s(1), s(1), 0, "float16"),
    "dequant_K_not_divisible": lambda: tc.int4_dequant(p, s(2), s(2), 3, "float16"),
    "dequant_scales_shape": lambda: tc.int4_dequant(p, s(3), s(3), 4, "float16"),
    "linear_fused_gs0": lambda: tc.int4_linear_fused(tc.tensor(np.ones((1, K), np.float16), device="cpu", dtype="float16"), p, s(1), s(1), 0),
    "dtype_np_float16_object": lambda: tc.tensor(np.ones(2, np.float32), device="cpu", dtype=np.float16),
    "dtype_float64_string": lambda: tc.tensor(np.ones(2, np.float32), device="cpu", dtype="float64"),
}
try:
    calls[row](); rec["outcome"] = "ok"
except Exception as e:
    rec.update(outcome="raised", exc_type=type(e).__name__, message=str(e))
print("ENG9S0BROW " + json.dumps(rec))
'''
env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", PYTHONDONTWRITEBYTECODE="1")
env.pop("LD_PRELOAD", None)
out = {}
for row in ("dequant_gs0", "dequant_K_not_divisible", "dequant_scales_shape", "linear_fused_gs0",
            "dtype_np_float16_object", "dtype_float64_string"):
    r = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, PKG, row], env=env, capture_output=True, text=True,
                       timeout=300)
    lines = [l for l in r.stdout.splitlines() if l.startswith("ENG9S0BROW ")]
    out[row] = json.loads(lines[-1][11:]) if lines else {"child_error": r.returncode, "stderr": r.stderr[-800:]}
    print(row, json.dumps(out[row])[:400])
json.dump(out, open(OUT, "w"), indent=1)
