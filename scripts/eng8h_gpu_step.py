"""ENG8-H GPU step, copied from ENG8-A's scripts/eng8a_gpu_step.py with the changes in artifacts/eng8h/COPIED_SCRIPTS.json:
the command each staged line runs inside its forge-gpu-run lease (artifacts/eng8h/GPU_LINES.json).

  python3 -B -P scripts/eng8h_gpu_step.py <line>

First statement: the lease check (--require-held), before the engine is imported. Then it refuses if
artifacts/eng8h/gpu/<line>/ exists, creates it, checks the package's module sha256 against its build receipt (L103),
and runs the line. Lines:
- gh5_E: Build E only. The GH5 rows (one mixed row per primitive family, GH5_ROWS) through scripts/eng8h_probe.py's gpu
  lane, one child per row, ENG3/ENG5 counters forwarding to the real runtime. Never Build B or a mutant.
- cost_BE: R-H9 report-only cost, interleaved B,E,B,E children, every operand CUDA (no host operand on any build).
- gpu_E_<nn> / gpu_B_<nn>: one budgeted part (200 s) of the GPU suite series gpu_E / gpu_B. A gpu_B line refuses unless
  series gpu_E is complete and no failure in it carries G's refusal text (no test fed host storage into compute on E's
  GPU run; R-H8: Build B never runs with host operands on a GPU).
RESULT.json holds the line's records.

Prior art: ENG5/ENG6/ENG8-A GPU step scripts (this repo). No other prior art known to me.
"""
import subprocess
if subprocess.run(["forge-gpu-lease-check", "--require-held"]).returncode != 0:
    raise SystemExit("not inside a held forge-gpu-run lease")
import datetime  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
REFUSAL_TEXT = "must be a CUDA tensor (got host storage)"
GH5_ROWS = [  # (catalogue key, probe mode, expected refusal) -- each family's row; expectations from GH2's CPU rows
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
]
COST_CHILD = r'''
import json, sys, time
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
rng = np.random.default_rng(20261214)
def dev(a, dt):
    t = tc._C.tensor(np.ascontiguousarray(np.asarray(a, np.float32)), "cuda", False)
    return t if dt == "float32" else t.astype(dt)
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
print("ENG8HCOST " + json.dumps(rec), flush=True)
'''


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pkg_for(arm):
    rec = json.load(open(os.path.join(ROOT, f"artifacts/eng8h/build/BUILD_{arm}.json")))
    pkg = os.path.join(ROOT, f"tensor_cuda/build-eng8h/{arm}/pkg")
    got = sha(os.path.join(pkg, "tensor_cuda", SO))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): {pkg} module {got} differs from its receipt {rec['module_sha256']}")
    return pkg, got


def e_series_clean():
    d = os.path.join(ROOT, "artifacts/eng8h/suite/gpu_E")
    try:
        merged = json.load(open(os.path.join(d, "outcomes.json")))
    except (OSError, ValueError):
        return False, ["series gpu_E has no merged outcomes.json"]
    if not merged.get("complete"):
        return False, ["series gpu_E is not complete"]
    hits = []
    for p in sorted(glob.glob(os.path.join(d, "part_*", "outcomes.json"))):
        for tid, text in json.load(open(p)).get("failures", {}).items():
            if REFUSAL_TEXT in text:
                hits.append(tid)
    return not hits, hits


def main():
    line = sys.argv[1]
    out = os.path.join(ROOT, "artifacts/eng8h/gpu", line)
    os.makedirs(out)
    res = {"line": line, "start": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMPDIR="/tmp/eng8h_tmp/gpu", ENG8H_FLOOR_ONCE="1",
               ENG8H_SCRATCH="/tmp/eng8h_gpu")
    os.makedirs("/tmp/eng8h_tmp/gpu", exist_ok=True)
    if line.startswith("gpu_"):
        arm = line.split("_")[1]
        if arm == "B":
            ok, why = e_series_clean()
            res["b_interlock"] = {"gpu_E_clean_and_complete": ok, "detail": why[:50]}
            if not ok:
                res.update(kind="GH7 suite part", refused="Build B GPU suite refused: " + "; ".join(why[:5]))
                json.dump(res, open(os.path.join(out, "RESULT.json"), "w"), indent=1)
                raise SystemExit(res["refused"])
        try:
            rc = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8h_suite.py"), "run",
                                 f"gpu_{arm}", arm, "--budget", "200"], cwd=ROOT, timeout=470, env=env).returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            rc, timed_out = None, True
        res.update(kind="GH7 suite part", series=f"gpu_{arm}", runner_exit=rc, runner_timeout_470s=timed_out)
    elif line == "gh5_E":
        pkg, got = pkg_for("E")
        res.update(kind="GH5", pkg=pkg, module_sha256=got, rows=[])
        for key, mode, want in GH5_ROWS:
            rp = os.path.join(out, f"row_{key}_{mode.replace(':', '_')}.json")
            p = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8h_probe.py"), pkg, rp,
                                "--lane", "gpu", "--modes", mode, "--only", key], cwd=ROOT, env=env,
                               capture_output=True, text=True, timeout=300)
            row = json.load(open(rp))["rows"][0] if p.returncode == 0 and os.path.exists(rp) else None
            res["rows"].append({"key": key, "mode": mode, "expected": want, "probe_exit": p.returncode,
                                "row": row, "stderr_tail": p.stderr[-600:]})
    elif line == "cost_BE":
        runs = []
        for a in ("B", "E", "B", "E"):
            pk, got = pkg_for(a)
            p = subprocess.run([sys.executable, "-B", "-P", "-c", COST_CHILD, pk], capture_output=True, text=True,
                               timeout=200, env=env)
            ls = [x for x in p.stdout.splitlines() if x.startswith("ENG8HCOST ")]
            runs.append({"arm": a, "module_sha256": got, "exit": p.returncode,
                         "record": json.loads(ls[-1][10:]) if ls else None, "stderr_tail": p.stderr[-600:]})
        res.update(kind="R-H9 cost (report only)", runs=runs)
    else:
        raise SystemExit(f"unknown line {line}")
    res["end"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with open(os.path.join(out, "RESULT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("ENG8H gpu step", line, "done", flush=True)


if __name__ == "__main__":
    main()
