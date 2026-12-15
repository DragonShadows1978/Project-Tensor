"""ENG8-H special CPU rows (GH3 named rows, GH4 accumulation and workspace rows, mH6 follow-up), one child per row, with
ENG3's and ENG5's counters stacked on the runtime stand-in tensor_cuda/tests/support/eng8h_fakert.c (GPU hidden).

Usage (worktree root): python3 -B -P scripts/eng8h_special.py <package parent> <out.json> [--rows a,b]

Rows:
- rev3f02_s0: apa_blend_softmax_sink with host bulk and rank [1,1,1,0] and a CUDA sink (ENG5-REV3 F02, zero-trip rank);
- rev3f02_s1_window: S=1, Lq=2, row0=0, window=0, CUDA bulk and sink, host rank [1,1,1,1] (REV3 F02, second part);
- rev1f02_<entry>: CUDA x / packed / scales with an empty host zeros tensor (ENG5-REV1 F02, the symmetric sentinel) for
  int4_linear_fused, int4_linear, int4_dequant, intn_linear_fused, intn_linear, intn_dequant;
- accum_host_second: a host leaf's second backward through attach_vjp nodes whose VJP returns a fixed non-constant host
  gradient (R-H5 backward accumulation; the caller-owned grad unchanged);
- workspace_q_host / workspace_cuda: apa_selective_attention_int4_workspace on a stand-in CUDA workspace with host q,
  or with every operand CUDA-labelled (workspace codes/scales bytes and valid_rows before and after);
- profile_host: _apa_int4_profile_stages with every operand on the host (the stand-in's events succeed).
Each row records outcome, message, per-function counts (window after the operands are made) and the watched operands'
bytes sha256, revisions and nonzero/distinct counts before and after.

Prior art: as scripts/eng8h_probe.py (LD_PRELOAD counters, ENG8 S0/ENG8-A stand-in). No other prior art known to me.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng8h_probe as probe  # noqa: E402

ROWS = ["rev3f02_s0", "rev3f02_s1_window", "rev1f02_int4_linear_fused", "rev1f02_int4_linear", "rev1f02_int4_dequant",
        "rev1f02_intn_linear_fused", "rev1f02_intn_linear", "rev1f02_intn_dequant", "accum_host_second",
        "workspace_q_host", "workspace_cuda", "profile_host"]

CHILD = r'''
import ctypes, hashlib, json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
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
RNG = np.random.default_rng(20261214)
def H(shape, dtype="float32"):
    t = tc._C.tensor(RNG.standard_normal(shape).astype(np.float32), "cpu", False)
    return t if dtype == "float32" else t.astype(dtype)
def C(shape, dtype="float32"):
    return tc._C._core_to(H(shape, dtype), "cuda")
def U8(shape, cuda=True):
    t = tc._C.tensor(RNG.integers(0, 255, size=shape).astype(np.uint8), "cpu", False)
    return tc._C._core_to(t, "cuda") if cuda else t
def state(t):
    h = tc._C._core_to(t, "cpu") if t.device != "cpu" else t
    a = np.ascontiguousarray(h.astype("float32").numpy() if h.dtype == "bfloat16" else h.numpy())
    return {"device": t.device, "sha256": hashlib.sha256(a.tobytes()).hexdigest(), "revision": int(t.revision),
            "nonzero": int(np.count_nonzero(a)), "distinct": int(np.unique(a).size), "numel": int(a.size)}
def summary(r):
    if isinstance(r, tc.Tensor):
        try:
            return {"shape": list(r.shape), "device": r.device, "sha256": state(r)["sha256"]}
        except BaseException as ex:
            return {"shape": list(r.shape), "device": r.device, "sha256_error": str(ex)[:100]}
    if isinstance(r, (list, tuple)):
        return [summary(x) for x in r]
    return {"type": type(r).__name__}
def call(rec, fn, watch=(), extra=None):
    rec["watch_before"] = {k: state(t) for k, t in watch}
    if extra: rec["extra_before"] = extra()
    s0 = snap()
    r = None
    try:
        r = fn(); rec["outcome"] = "ok"
    except BaseException as ex:
        rec["outcome"] = "raised"; rec["exc_type"] = type(ex).__name__; rec["message"] = str(ex)[:600]
    s1 = snap()
    if rec["outcome"] == "ok": rec["result"] = summary(r)
    rec["cuda_calls_by_function"] = {k: s1.get(k, 0) - s0.get(k, 0) for k in s1 if s1.get(k, 0) != s0.get(k, 0)}
    rec["watch_after"] = {k: state(t) for k, t in watch}
    if extra: rec["extra_after"] = extra()
row = sys.argv[2]
rec = {"row": row}
if row == "rev3f02_s0":
    bulk, rank, sinks = H((1, 1, 1, 0)), H((1, 1, 1, 0)), C((1,))
    call(rec, lambda: tc._C.apa_blend_softmax_sink(bulk, rank, sinks, 1.0, 0, 0, 0))
elif row == "rev3f02_s1_window":
    bulk, rank, sinks = C((1, 1, 1, 1)), H((1, 1, 1, 1)), C((1,))
    call(rec, lambda: tc._C.apa_blend_softmax_sink(bulk, rank, sinks, 1.0, 2, 0, 0))
elif row.startswith("rev1f02_"):
    e = row[len("rev1f02_"):]
    K, N = 128, 2
    zeros = H((0,), "float16")
    if e.startswith("int4"):
        packed, scales = U8((N, K // 2)), C((N, 1), "float16")
        if e == "int4_dequant":
            call(rec, lambda: tc._C.int4_dequant(packed, scales, zeros))
        else:
            x = C((1, K), "float16")
            call(rec, lambda: getattr(tc._C, e)(x, packed, scales, zeros, 128))
    else:
        packed, scales = U8((N, 32)), C((N, 1), "float16")
        if e == "intn_dequant":
            call(rec, lambda: tc._C.intn_dequant(packed, scales, zeros, 2, K))
        else:
            x = C((1, K), "float16")
            call(rec, lambda: getattr(tc._C, e)(x, packed, scales, zeros, 2, K))
elif row == "accum_host_second":
    x = tc._C.tensor(RNG.standard_normal((2, 3)).astype(np.float32), "cpu", True)
    G = H((2, 3))
    def node():
        v = tc._C.tensor(np.zeros((2, 3), np.float32), "cpu", False)
        return tc._C.attach_vjp(v, [x], lambda *args: (G,), name="eng8h_accum")
    try:
        node().backward()
        rec["first_backward"] = "ok"
    except BaseException as ex:
        rec["first_backward"] = type(ex).__name__ + ": " + str(ex)[:200]
    g = x.grad
    rec["grad_defined_after_first"] = g is not None
    if g is not None:
        call(rec, lambda: node().backward(), watch=(("x.grad", g),))
elif row in ("workspace_q_host", "workspace_cuda", "profile_host"):
    B, H_, KVH, L_, S, D = 1, 2, 1, 1, 8, 64
    if row == "profile_host":
        q, k, v = H((B, H_, L_, D)), H((B, KVH, S, D)), H((B, KVH, S, D))
        call(rec, lambda: tc._C._apa_int4_profile_stages(q, k, v, 0.125, 1.0, False))
    else:
        kc = C((B, KVH, S, D))
        ws = tc._C.apa_int4_workspace(kc, 16)
        q = H((B, H_, L_, D)) if row == "workspace_q_host" else C((B, H_, L_, D))
        k = C((B, KVH, S + 2, D))
        v = C((B, KVH, S + 2, D))
        rec["workspace_rows_before"] = int(ws.valid_rows)
        call(rec, lambda: tc._C.apa_selective_attention_int4_workspace(q, k, v, ws, 0.125, 1.0, False),
             watch=(("k", k), ("v", v)))
        rec["workspace_rows_after"] = int(ws.valid_rows)
print(json.dumps(rec))
'''


def main():
    pkg, out = os.path.abspath(sys.argv[1]), sys.argv[2]
    rows = sys.argv[sys.argv.index("--rows") + 1].split(",") if "--rows" in sys.argv else ROWS
    eng3, eng5, fake = probe.build_shims()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", TC_APA_SP="1", LD_PRELOAD=f"{eng3}:{eng5}:{fake}",
               PYTHONDONTWRITEBYTECODE="1", TMPDIR=os.environ.get("TMPDIR", probe.SCRATCH + "_tmp"))
    res = {"package_parent": pkg, "rows": {}}
    for r in rows:
        p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, pkg, r], env=env, capture_output=True, text=True,
                           timeout=600, cwd=probe.SCRATCH + "_tmp")
        if os.environ.get("ENG8H_STDERR_LOG"):
            with open(os.environ["ENG8H_STDERR_LOG"], "a") as f:
                f.write(p.stderr)
        try:
            res["rows"][r] = json.loads(p.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            res["rows"][r] = {"row": r, "child_exit": p.returncode, "stderr_tail": p.stderr[-1500:]}
    json.dump(res, open(out, "w"), indent=1)
    for r, v in res["rows"].items():
        print(r, v.get("outcome"), (v.get("message") or "")[:100], v.get("child_exit", ""))


if __name__ == "__main__":
    main()
