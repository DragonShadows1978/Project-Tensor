"""ENG8-M1 r2 GPU step (arm P2): scripts/eng8m1_gpu_step.py with the literals in artifacts/eng8m1/r2/COPIED_SCRIPTS.json changed (BASE, arm P2, receipts, scratch, labels). Round 1 text: ENG8-M1 M5 GPU step: scripts/eng8hf4_gpu_step.py with the literals in artifacts/eng8m1/r2/COPIED_SCRIPTS.json changed (arm P, lines, receipts, scratch). ENG8H-F4 text: GPU step (scripts/eng8hf3_h2_gpu_step.py with lines, arms and receipt names changed to H3, the cost line
dropped and the xent_H3 line added): the command each staged line runs inside its forge-gpu-run lease
(artifacts/eng8m1/r2/GPU_LINES.json).

  python3 -B -P scripts/eng8m1r2_gpu_step.py <line>

First statement: the lease check (--require-held), before the engine is imported. Then it refuses if
artifacts/eng8m1/r2/gpu/<line>/ exists, creates it, checks the package's module sha256 against its build receipt
(L103), and runs the line. Lines:
- gh5_P2: Build P only. ENG8H-F1's 21 GH5 rows through scripts/eng8h_probe.py's gpu lane, one child per row, ENG3/ENG5
  counters forwarding to the real runtime.
- xent_P2: Build P only. cross_entropy on the GPU, one child with the ENG3/ENG5 counters forwarding to the real
  runtime: XENT_CLASS (CUDA logits, host onehot: empty, non-empty, R4-01's absurd view, broadcast and dtype cases,
  FP32 and FP16), XENT_FIRST (the logits' own zero-CUDA validation and Build B's zero-CUDA broadcast error first), then
  XENT_CONTROL (all-CUDA calls compared with a float64 NumPy reference, after the refusals). Per row: outcome, type,
  message, per-function call counts in the window; per control: the value, the reference and each input's nonzero and
  distinct counts at full width (L19).
- gpu_P2_<nn>: one budgeted part (200 s) of the GPU suite series gpu_P2 (scripts/eng8m1r2_suite.py), read per test ID
  against artifacts/eng8m1/r2/EXPECTED_P2.json (M4's pass rule, lane gpu).
RESULT.json holds the line's records.

Prior art: ENG5/ENG6/ENG8-A/ENG8-H/ENG8H-F1 to F3 GPU step scripts (this repo). No other prior art known to me.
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
GH5_ROWS = [  # ENG8H-F1's 21 GH5 rows (scripts/eng8hf1_gpu_step.py), expectations unchanged on H3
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
REFUSAL = "ew_binary: a must be a CUDA tensor (got host storage)"
OVERFLOW = ("NDArray: byte size overflows int64 for shape [2305843009213693952, 1] and dtype float32 (nonzero extents "
            "count next to zero)")
XENT_CLASS = [  # (name, (logits shape, dtype), (onehot shape, dtype)); logits CUDA, onehot host
    ("2x0_2x0_fp32", ((2, 0), "float32"), ((2, 0), "float32")),
    ("2x0_2x0_fp16", ((2, 0), "float16"), ((2, 0), "float16")),
    ("2x1_1x0_fp32", ((2, 1), "float32"), ((1, 0), "float32")),
    ("0_0_fp32", ((0,), "float32"), ((0,), "float32")),
    ("0x3_0x3_fp32", ((0, 3), "float32"), ((0, 3), "float32")),
    ("absurd_fp32", ((1, 0), "float32"), ("absurd", "float32")),
    ("absurd_fp16", ((1, 0), "float16"), ("absurd", "float16")),
    ("2x3_2x3_fp32", ((2, 3), "float32"), ((2, 3), "float32")),
    ("2x3_2x3_fp16", ((2, 3), "float16"), ((2, 3), "float16")),
    ("2x3_2x0_fp32", ((2, 3), "float32"), ((2, 0), "float32")),
    ("2x0_2x0_dtype_mismatch", ((2, 0), "float32"), ((2, 0), "float16")),
    ("0x3_1x3_fp32", ((0, 3), "float32"), ((1, 3), "float32")),
    ("1x3_0x3_fp32", ((1, 3), "float32"), ((0, 3), "float32")),
    ("2x3_1x3_fp32", ((2, 3), "float32"), ((1, 3), "float32")),
    ("2x1_2x3_fp32", ((2, 1), "float32"), ((2, 3), "float32")),
    ("1x0_2x0_fp16", ((1, 0), "float16"), ((2, 0), "float16")),
]
XENT_FIRST = [  # (name, logits, onehot, exception type, message prefix); logits CUDA, onehot host
    ("rank0_logits", ((), "float32"), ((0,), "float32"), "IndexError",
     "reduce: axis -1 is out of bounds for array of dimension 0"),
    ("rank0_logits_nonempty_onehot", ((), "float32"), ((3,), "float32"), "IndexError",
     "reduce: axis -1 is out of bounds for array of dimension 0"),
    ("logits_overflow", ("overflow", "float32"), ((1, 1), "float32"), "OverflowError", OVERFLOW),
    ("logits_overflow_empty_onehot", ("overflow", "float32"), ((1, 0), "float32"), "OverflowError", OVERFLOW),
    ("0x3_2x4_broadcast_first", ((0, 3), "float32"), ((2, 4), "float32"), "RuntimeError",
     "shapes not broadcastable: [2, 4] and [0, 3]"),
]
XENT_CONTROL = [  # all CUDA
    ("4x7_4x7_fp32", ((4, 7), "float32"), ((4, 7), "float32"), 1e-5),
    ("4x7_4x7_fp16", ((4, 7), "float16"), ((4, 7), "float16"), 2e-2),
    ("3x5_1x5_fp32", ((3, 5), "float32"), ((1, 5), "float32"), 1e-5),
    ("2x3x5_2x3x5_fp32", ((2, 3, 5), "float32"), ((2, 3, 5), "float32"), 1e-5),
]
XENT_CHILD = r'''
import ctypes, json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
CASES = json.loads(sys.argv[2])
L = ctypes.CDLL(None)
L.eng3_cudart_count.restype = ctypes.c_ulong
L.eng3_cudart_name.restype = ctypes.c_char_p
L.eng5_count.restype = ctypes.c_ulong
L.eng5_name.restype = ctypes.c_char_p
def snap():
    d = {}
    for i in range(L.eng3_cudart_n()):
        c = L.eng3_cudart_count(i)
        if c: d[L.eng3_cudart_name(i).decode()] = c
    for i in range(33):
        c = L.eng5_count(i)
        if c: d[L.eng5_name(i).decode()] = c
    return d
rng = np.random.default_rng(20261215)
def stat(a):
    a = np.asarray(a, np.float64)
    return {"numel": int(a.size), "nonzero": int(np.count_nonzero(a)), "distinct": int(np.unique(a).size)}
def make(spec, device, positive=False):
    shape, dt = spec
    if shape == "absurd":
        t = tc._C.tensor(np.zeros((0,), np.float32), "cpu", False).reshape([2 ** 60, 0])
        a = np.zeros((0,), np.float32)
    elif shape == "overflow":
        t = tc._C._core_to(tc._C.tensor(np.zeros((0,), np.float32), "cpu", False), "cuda")
        return t.reshape([2305843009213693952, 0]), np.zeros((0,), np.float32)
    else:
        shape = tuple(shape)
        a = rng.random(shape).astype(np.float32) + 0.25 if positive else rng.standard_normal(shape).astype(np.float32)
        t = tc._C.tensor(np.array(a, np.float32, order="C"), "cpu", False)
    if dt != "float32":
        t = t.astype(dt)
        a = a.astype(np.float16).astype(np.float32)
    return (tc._C._core_to(t, "cuda") if device == "cuda" else t), a
def window(fn):
    s0 = snap()
    try:
        r = fn(); out = {"outcome": "ok"}
    except BaseException as e:
        r = None; out = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)[:600]}
    s1 = snap()
    out["cuda_calls_by_function"] = {k: s1.get(k, 0) - s0.get(k, 0) for k in s1 if s1.get(k, 0) != s0.get(k, 0)}
    return r, out
rec = {"module": tc._C.__file__, "class": [], "first": [], "control": []}
for name, lg_s, oh_s in CASES["class"]:
    lg, _ = make(lg_s, "cuda"); oh, _ = make(oh_s, "cpu")
    _, out = window(lambda: tc._C.cross_entropy(lg, oh))
    rec["class"].append(dict(out, name=name))
for name, lg_s, oh_s, et, msg in CASES["first"]:
    lg, _ = make(lg_s, "cuda"); oh, _ = make(oh_s, "cpu")
    _, out = window(lambda: tc._C.cross_entropy(lg, oh))
    rec["first"].append(dict(out, name=name, expected_type=et, expected_prefix=msg))
for name, lg_s, oh_s, tol in CASES["control"]:
    lg, x = make(lg_s, "cuda"); oh, y = make(oh_s, "cuda", positive=True)
    r, out = window(lambda: tc._C.cross_entropy(lg, oh))
    got = None if r is None else float(np.asarray(tc._C._core_to(r, "cpu").astype("float32").numpy(), np.float64))
    z = x.astype(np.float64) - x.max(axis=-1, keepdims=True)
    ls = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    want = float(-np.mean(np.sum(np.broadcast_to(y.astype(np.float64), np.broadcast_shapes(x.shape, y.shape)) * ls, axis=-1)))
    rec["control"].append(dict(out, name=name, value=got, reference=want, tolerance=tol, logits=stat(x), onehot=stat(y)))
print("ENG8HF4XENT " + json.dumps(rec), flush=True)
'''
RECEIPTS = {"P": "artifacts/eng8m1/build/BUILD_P.json"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pkg_for(arm):
    rec = json.load(open(os.path.join(ROOT, RECEIPTS[arm])))
    pkg = os.path.join(ROOT, f"tensor_cuda/build-eng8h/{arm}/pkg")
    got = sha(os.path.join(pkg, "tensor_cuda", SO))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): {pkg} module {got} differs from its receipt {rec['module_sha256']}")
    return pkg, got


def xent_cases():
    return {"class": XENT_CLASS, "first": XENT_FIRST, "control": XENT_CONTROL}


def main():
    line = sys.argv[1]
    out = os.path.join(ROOT, "artifacts/eng8m1/r2/gpu", line)
    os.makedirs(out)
    res = {"line": line, "start": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMPDIR="/tmp/eng8m1r2_tmp/gpu", ENG8H_FLOOR_ONCE="1",
               ENG8H_SCRATCH="/tmp/eng8m1r2_gpu")
    os.makedirs("/tmp/eng8m1r2_tmp/gpu", exist_ok=True)
    if line.startswith("gpu_P2_"):
        try:
            rc = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8m1r2_suite.py"), "run",
                                 "gpu_P2", "P2", "--budget", "200"], cwd=ROOT, timeout=470, env=env).returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            rc, timed_out = None, True
        res.update(kind="GHI4 suite part", series="gpu_P2", runner_exit=rc, runner_timeout_470s=timed_out)
    elif line == "gh5_P2":
        pkg, got = pkg_for("P")
        res.update(kind="GHI4 GH5", pkg=pkg, module_sha256=got, rows=[])
        for key, mode, want in GH5_ROWS:
            rp = os.path.join(out, f"row_{key}_{mode.replace(':', '_')}.json")
            p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8h_probe.py"), pkg, rp,
                                "--lane", "gpu", "--modes", mode, "--only", key], cwd=ROOT, env=env,
                               capture_output=True, text=True, timeout=300)
            row = json.load(open(rp))["rows"][0] if p.returncode == 0 and os.path.exists(rp) else None
            res["rows"].append({"key": key, "mode": mode, "expected": want, "probe_exit": p.returncode,
                                "row": row, "stderr_tail": p.stderr[-600:]})
    elif line == "xent_P2":
        pkg, got = pkg_for("P")
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        os.environ["ENG8H_SCRATCH"] = "/tmp/eng8m1r2_gpu"
        import eng8h_probe as probe
        eng3, eng5, _fake = probe.build_shims()
        p = subprocess.run([sys.executable, "-B", "-P", "-c", XENT_CHILD, pkg, json.dumps(xent_cases())],
                           capture_output=True, text=True, timeout=240, cwd="/tmp/eng8m1r2_tmp/gpu",
                           env=dict(env, TC_APA_SP="1", LD_PRELOAD=f"{eng3}:{eng5}"))
        ls = [x for x in p.stdout.splitlines() if x.startswith("ENG8HF4XENT ")]
        res.update(kind="GHI4 cross_entropy class rows", pkg=pkg, module_sha256=got, child_exit=p.returncode,
                   record=json.loads(ls[-1][12:]) if ls else None, stderr_tail=p.stderr[-1200:])
    else:
        raise SystemExit(f"unknown line {line}")
    res["end"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with open(os.path.join(out, "RESULT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("ENG8HF4 gpu step", line, "done", flush=True)


if __name__ == "__main__":
    main()
