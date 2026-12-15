"""ENG8H-F3 A1-4 (Build H2; scripts/eng8hf3_gpu_step.py with lines, arms and receipt names changed to H2). ENG8H-F3 text: GPU step (scripts/eng8hf2_gpu_step.py with lines, arms and paths changed; ENG8H-F2 text: adapted from scripts/eng8hf1_gpu_step.py): the command each staged line runs inside its
forge-gpu-run lease (artifacts/eng8h_f3/GPU_LINES_H2.json).

  python3 -B -P scripts/eng8hf3_h2_gpu_step.py <line>

First statement: the lease check (--require-held), before the engine is imported. Then it refuses if
artifacts/eng8h_f3/gpu/<line>/ exists, creates it, checks each package's module sha256 against its build receipt
(L103), and runs the line. Lines:
- gh5_H2: Build H2 only. ENG8H-F1's 21 GH5 rows (ENG8-H's 19 plus R-HF5's two mixed matmul rows), through
  scripts/eng8h_probe.py's gpu lane, one child per row, ENG3/ENG5 counters forwarding to the real runtime.
- cost_FH2: GH9's cost line (and R-HG5's snapshot cost, as F2 staged it), report only: interleaved F, H2, F, H2, F, H2 children, every
  operand CUDA; per child the decode-cell and GEMV-cell forward medians and two backward cells on GH9's shapes
  (apa_selective_train on the decode cell; int4_linear_fused with a trainable x on the GEMV cell): the median
  Tensor.backward() wall time.
- gpu_H2_<nn>: one budgeted part (200 s) of the GPU suite series gpu_H2 (scripts/eng8hf3_suite.py), compared per test ID
  with Build F's series artifacts/eng8h_f1/suite/gpu_F (T22).
RESULT.json holds the line's records.

Prior art: ENG5/ENG6/ENG8-A/ENG8-H/ENG8H-F1 GPU step scripts (this repo). No other prior art known to me.
"""
import subprocess
if subprocess.run(["forge-gpu-lease-check", "--require-held"]).returncode != 0:
    raise SystemExit("not inside a held forge-gpu-run lease")
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
GH5_ROWS = [  # ENG8H-F1's 21 GH5 rows (scripts/eng8hf1_gpu_step.py), expectations unchanged on H2
    ("C.add", "mixed:1", "ew_binary: b must be a CUDA tensor (got host storage)"),
    ("T.relu", "mixed:0", "ew_unary: a must be a CUDA tensor (got host storage)"),
    ("T.gt", "mixed:1", "compare: b must be a CUDA tensor (got host storage)"),
    ("C.where", "mixed:0", "where: c must be a CUDA tensor (got host storage)"),
    ("T.sum", "mixed:0", "reduce_lastdim: a must be a CUDA tensor (got host storage)"),
    ("T.softmax", "mixed:0", "reduce_lastdim: a must be a CUDA tensor (got host storage)"),
    ("T.gather", "mixed:1", "gather: index must be a CUDA tensor (got host storage)"),
    ("C.matmul", "host", "matmul: a must be a CUDA tensor (got host storage)"),
    ("C.adam_step", "mixed:1", "adam_step: grad must be a CUDA tensor (got host storage)"),
    ("C.axpy_", "mixed:1", "axpy_: other must be a CUDA tensor (got host storage)"),
    ("C.int4_linear_fused", "mixed:0", "int4_gemv: x must be a CUDA tensor (got host storage)"),
    ("C.mxfp4_linear", "mixed:1", "mxfp4_linear: blocks must be a CUDA tensor (got host storage)"),
    ("C.embedding", "mixed:1", "embedding_fwd: idx must be a CUDA tensor (got host storage)"),
    ("C.apa_selective_attention", "mixed:2", "apa_selective_attention: kq must be a CUDA tensor (got host storage)"),
    ("C.apa_blend_softmax_sink", "mixed:2", "apa_blend_softmax_sink: sinks must be a CUDA tensor (got host storage)"),
    ("C.im2col", "mixed:0", "im2col: x must be a CUDA tensor (got host storage)"),
    ("C.gated_delta_step", "mixed:7", "gated_delta_step: state must be a CUDA tensor (got host storage)"),
    ("C.kv_int4_pack", "mixed:0", "ew_unary: a must be a CUDA tensor (got host storage)"),
    ("C.rms_norm", "mixed:1", "rms_norm: w must be a CUDA tensor (got host storage)"),
    ("C.matmul", "mixed:0", "matmul refused: operands are on different devices (A [2, 3] on cpu, B [3, 2] on cuda:0, "
                            "trans_b=false)"),
    ("C.matmul", "mixed:1", "matmul refused: operands are on different devices (A [2, 3] on cuda:0, B [3, 2] on cpu, "
                            "trans_b=false)"),
]
RECEIPTS = {"F": "artifacts/eng8h_f1/build/BUILD_F.json", "H2": "artifacts/eng8h_f3/build/BUILD_H2.json"}
COST_CHILD = r'''
import json, sys, time
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
rng = np.random.default_rng(20261214)
def dev(a, dt, rg=False):
    t = tc._C.tensor(np.ascontiguousarray(np.asarray(a, np.float32)), "cuda", False)
    t = t if dt == "float32" else t.astype(dt)
    if rg:
        t.requires_grad = True
    return t
def timed(fn, reps=50):
    fn(); tc._C.synchronize()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); tc._C.synchronize(); out.append(time.perf_counter() - t0)
    return float(np.median(out)) * 1e3
B, H, KVH, S, D = 1, 16, 8, 4096, 128
q = dev(rng.standard_normal((B, H, 1, D)), "bfloat16")
k = dev(rng.standard_normal((B, KVH, S, D)), "bfloat16")
kq = dev(rng.standard_normal((B, KVH, S, D)), "bfloat16")
v = dev(rng.standard_normal((B, KVH, S, D)), "bfloat16")
N, K = 4096, 4096
x = dev(rng.standard_normal((1, K)), "float16")
packed = tc._C.tensor(rng.integers(0, 255, size=(N, K // 2)).astype(np.uint8), "cuda", False)
scales = dev(rng.random((N, K // 128)) * 0.01, "float16")
zeros = dev(np.full((N, K // 128), 8.0), "float16")
rec = {"unit": "ms median of 50", "decode_cell": {"entry": "apa_selective_attention", "q": [B, H, 1, D],
       "k": [B, KVH, S, D], "dtype": "bfloat16"}, "gemv_cell": {"entry": "int4_linear_fused", "M": 1, "N": N, "K": K}}
rec["decode_ms"] = timed(lambda: tc._C.apa_selective_attention(q, k, kq, v, 1.0 / np.sqrt(D), 1.0, False))
rec["gemv_ms"] = timed(lambda: tc._C.int4_linear_fused(x, packed, scales, zeros, 128))
qg, kg, kqg, vg = (dev(rng.standard_normal(s), "bfloat16", rg=True) for s in ((B, H, 1, D), (B, KVH, S, D),
                                                                            (B, KVH, S, D), (B, KVH, S, D)))
def bwd_decode():
    tc._C.apa_selective_train(qg, kg, kqg, vg, 1.0 / np.sqrt(D), 1.0, False).sum().backward()
xg = dev(rng.standard_normal((1, K)), "float16", rg=True)
def bwd_gemv():
    tc._C.int4_linear_fused(xg, packed, scales, zeros, 128).sum().backward()
rec["bwd_decode_cell"] = "apa_selective_train(q, k, kq, v) on the decode cell, .sum().backward(); leaves q, k, kq, v"
rec["bwd_gemv_cell"] = "int4_linear_fused(x trainable) on the GEMV cell, .sum().backward(); leaf x"
rec["bwd_decode_ms"] = timed(bwd_decode, reps=20)
rec["bwd_gemv_ms"] = timed(bwd_gemv, reps=50)
print("ENG8HCOST " + json.dumps(rec), flush=True)
'''


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pkg_for(arm):
    rec = json.load(open(os.path.join(ROOT, RECEIPTS[arm])))
    pkg = os.path.join(ROOT, f"tensor_cuda/build-eng8h/{arm}/pkg")
    got = sha(os.path.join(pkg, "tensor_cuda", SO))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): {pkg} module {got} differs from its receipt {rec['module_sha256']}")
    return pkg, got


def main():
    line = sys.argv[1]
    out = os.path.join(ROOT, "artifacts/eng8h_f3/gpu", line)
    os.makedirs(out)
    res = {"line": line, "start": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMPDIR="/tmp/eng8hf3_tmp/gpu", ENG8H_FLOOR_ONCE="1",
               ENG8H_SCRATCH="/tmp/eng8hf3_gpu")
    os.makedirs("/tmp/eng8hf3_tmp/gpu", exist_ok=True)
    if line.startswith("gpu_H2_"):
        try:
            rc = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf3_suite.py"), "run",
                                 "gpu_H2", "H2", "--budget", "200"], cwd=ROOT, timeout=470, env=env).returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            rc, timed_out = None, True
        res.update(kind="GHH5 suite part", series="gpu_H2", runner_exit=rc, runner_timeout_470s=timed_out)
    elif line == "gh5_H2":
        pkg, got = pkg_for("H2")
        res.update(kind="GHH5 GH5", pkg=pkg, module_sha256=got, rows=[])
        for key, mode, want in GH5_ROWS:
            rp = os.path.join(out, f"row_{key}_{mode.replace(':', '_')}.json")
            p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8h_probe.py"), pkg, rp,
                                "--lane", "gpu", "--modes", mode, "--only", key], cwd=ROOT, env=env,
                               capture_output=True, text=True, timeout=300)
            row = json.load(open(rp))["rows"][0] if p.returncode == 0 and os.path.exists(rp) else None
            res["rows"].append({"key": key, "mode": mode, "expected": want, "probe_exit": p.returncode,
                                "row": row, "stderr_tail": p.stderr[-600:]})
    elif line == "cost_FH2":
        runs = []
        for a in ("F", "H2", "F", "H2", "F", "H2"):
            pk, got = pkg_for(a)
            p = subprocess.run([sys.executable, "-B", "-P", "-c", COST_CHILD, pk], capture_output=True, text=True,
                               timeout=200, env=env)
            ls = [x for x in p.stdout.splitlines() if x.startswith("ENG8HCOST ")]
            runs.append({"arm": a, "module_sha256": got, "exit": p.returncode,
                         "record": json.loads(ls[-1][10:]) if ls else None, "stderr_tail": p.stderr[-600:]})
        res.update(kind="GH9 cost and R-HG5 snapshot cost (report only)", runs=runs)
    else:
        raise SystemExit(f"unknown line {line}")
    res["end"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with open(os.path.join(out, "RESULT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("ENG8HF3 gpu step", line, "done", flush=True)


if __name__ == "__main__":
    main()
