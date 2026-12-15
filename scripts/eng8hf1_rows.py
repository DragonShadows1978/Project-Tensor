"""ENG8H-F1 CPU rows: one child interpreter per row, on a given package, with ENG3's and ENG5's counters preloaded and
(lane standin) the runtime stand-in tensor_cuda/tests/support/eng8h_fakert.c stacked under them; GPU hidden (99).

Usage (worktree root): python3 -B -P scripts/eng8hf1_rows.py <package parent> <out.json> [--rows a,b] [--group g]

Groups (each row names the gate it serves):
- repro: GHF0 reproductions of H01-H07 (run on Builds B and E before any edit; on F afterwards);
- precedence: GHF2 inputs of artifacts/eng8h_f1/PRECEDENCE_CENSUS.json (compared with Build B byte for byte);
- variant: GHF1 path variants the catalogue's shapes do not reach (large GEMV, split-K, cold-thread embedding);
- profiler: GHF3; backward: GHF4; inplace: GHF5's scale_ row.
Each row records outcome, exception type, message, per-function counts over the counted window, and the row's own
fields (workspace rows, leaf gradients, operand bytes and revisions).

Prior art: LD_PRELOAD interposition counting (ENG3's counter, ENG5's cuBLAS counter, this repo) and the ENG8 S0 /
ENG8-A / ENG8-H runtime stand-in (this repo); subprocess isolation per row. No other prior art known to me.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ.setdefault("ENG8H_SCRATCH", "/tmp/eng8hf1")
import eng8h_probe as probe  # noqa: E402

PRELUDE = r'''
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
RNG = np.random.default_rng(20261215)
def A(values, dtype="float32", device="cpu", rg=False):
    t = tc._C.tensor(np.asarray(values, dtype=np.float32 if dtype in ("float32", "float16", "bfloat16") else dtype),
                     "cpu", rg and device == "cpu")
    if dtype in ("float16", "bfloat16"):
        t = t.astype(dtype)
    return tc._C._core_to(t, "cuda") if device == "cuda" else t
def H(shape, dtype="float32"):
    return A(RNG.standard_normal(shape), dtype)
def C(shape, dtype="float32"):
    return tc._C._core_to(H(shape, dtype), "cuda")
def U8(shape, cuda=True):
    t = tc._C.tensor(RNG.integers(0, 255, size=shape).astype(np.uint8), "cpu", False)
    return tc._C._core_to(t, "cuda") if cuda else t
def state(t):
    if t is None:
        return None
    h = tc._C._core_to(t, "cpu") if t.device != "cpu" else t
    a = np.ascontiguousarray(h.astype("float32").numpy() if h.dtype == "bfloat16" else h.numpy())
    return {"device": t.device, "shape": list(t.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
            "revision": int(t.revision), "nonzero": int(np.count_nonzero(a)), "distinct": int(np.unique(a).size)}
rec = {"row": sys.argv[2]}
def call(fn, key="call", watch=()):
    out = {"watch_before": {k: state(t) for k, t in watch}}
    s0 = snap()
    try:
        r = fn(); out["outcome"] = "ok"
    except BaseException as ex:
        out["outcome"] = "raised"; out["exc_type"] = type(ex).__name__; out["message"] = str(ex)[:800]
    s1 = snap()
    out["cuda_calls_by_function"] = {k: s1.get(k, 0) - s0.get(k, 0) for k in s1 if s1.get(k, 0) != s0.get(k, 0)}
    out["watch_after"] = {k: state(t) for k, t in watch}
    rec[key] = out
'''

ROWS = {}


def row(name, group, lane, code, env=None, note=""):
    ROWS[name] = dict(group=group, lane=lane, code=code, env=env or {}, note=note)


# --------------------------------------------------------------------------------------------- GHF0 reproductions
row("h01_profile", "profiler", "standin", r'''
K0 = A([[[[1, 0], [3, 0]]]], device="cuda")
ws = tc._C.apa_int4_workspace(K0, 0)
K1 = A([[[[2, 0], [3, 0]]]], device="cuda")
ws.reset()
q = A([[[[1, 0]]]])
v = A([[[[1], [0]]]], device="cuda")
rec["valid_rows_before"] = int(ws.valid_rows)
call(lambda: tc._C._apa_int4_profile_stages(q, K1, v, 1.0, 0.0, False, 0, 1, 1, ws))
rec["valid_rows_after"] = int(ws.valid_rows)
qc = A([[[[1, 0]]]], device="cuda")
rec["next_valid_rows_at_entry"] = int(ws.valid_rows)
call(lambda: tc._C.apa_selective_attention_int4_workspace(qc, K1, v, ws, 1.0, 0.0, False), key="next")
rec["next_valid_rows_after"] = int(ws.valid_rows)
ws2 = tc._C.apa_int4_workspace(K0, 0)
ws2.reset()
rec["fresh_valid_rows_at_entry"] = int(ws2.valid_rows)
call(lambda: tc._C.apa_selective_attention_int4_workspace(qc, K1, v, ws2, 1.0, 0.0, False), key="fresh")
rec["fresh_valid_rows_after"] = int(ws2.valid_rows)
''', note="H01 producing path (FP32, B=H=KVH=L=1, S=2, D=2, VD=1, append_rows=1) under the stand-in")
row("h01_profile_validation_residual", "residual", "standin", r'''
K0 = A([[[[1, 0], [3, 0]]]], device="cuda")
ws = tc._C.apa_int4_workspace(K0, 0)
ws.reset()
q, v = A([[[[1, 0, 0]]]], device="cuda"), A([[[[1], [0]]]], device="cuda")
rec["valid_rows_before"] = int(ws.valid_rows)
call(lambda: tc._C._apa_int4_profile_stages(q, K0, v, 1.0, 0.0, False, 0, 1, 1, ws))
rec["valid_rows_after"] = int(ws.valid_rows)
''', note="residual outside R-HF1: an all-CUDA profile call that impl's own shape validation refuses after the rewind")
row("h02_axpy_int64_host", "precedence", "hidden", r'''
p, o = A([1], "int64"), A([1], "int64")
call(lambda: tc._C.axpy_(p, o, 1.0))
''', note="H02: two non-empty host int64 vectors")
row("h03_accum_rank9_second", "precedence", "hidden", r'''
x = A(np.ones((1,) * 9), rg=True)
call(lambda: x.backward(), key="first")
g0 = state(x.grad)
call(lambda: x.backward())
rec["grad_before"] = g0
rec["grad_after"] = state(x.grad)
''', note="H03: a host rank-9 leaf, backward twice")
row("h04_emb_weight_host_idx_cuda", "variant", "standin", r'''
w, ix = H((2, 1)), A([0], "int64", "cuda")
call(lambda: tc._C.embedding(w, ix))
''', note="H04 (cold thread: a fresh child): host weight, CUDA idx")
row("h04_emb_weight_cuda_idx_host", "variant", "standin", r'''
w, ix = C((2, 1)), A([0], "int64")
call(lambda: tc._C.embedding(w, ix))
''', note="H04: CUDA weight, host idx (B's host index read keeps its place)")
row("h04_emb_weight_cuda_idx_host_bad", "precedence", "standin", r'''
w, ix = C((2, 1)), A([5], "int64")
call(lambda: tc._C.embedding(w, ix))
''', note="H04: host idx out of range keeps Build B's range error")
row("h05_mxfp4_gemv_large_x_host", "variant", "standin", r'''
x, bl, sc = H((1, 16384)), U8((1, 512, 16)), U8((1, 512))
call(lambda: tc._C.mxfp4_linear(x, bl, sc))
''', note="H05: K=16384, FP32 x needs 65536 bytes of shared memory (attribute path)")
row("h05_mxfp4_gemv_large_blocks_host", "variant", "standin", r'''
x, bl, sc = C((1, 16384)), U8((1, 512, 16), cuda=False), U8((1, 512))
call(lambda: tc._C.mxfp4_linear(x, bl, sc))
''', note="H05: as above with host blocks")
row("h05_int4_gemv_large_x_host", "variant", "standin", r'''
x, pk, sc, z = H((1, 16384)), U8((2, 8192)), C((2, 128), "float16"), C((2, 128), "float16")
call(lambda: tc._C.int4_linear_fused(x, pk, sc, z, 128))
''', note="H05: fused INT4 GEMV, group 128, K=16384 FP32 (attribute path)")
row("h05_intn_gemv_large_x_host", "variant", "standin", r'''
x, pk, sc, z = H((1, 16384)), U8((2, 4096)), C((2, 128), "float16"), C((2, 128), "float16")
call(lambda: tc._C.intn_linear_fused(x, pk, sc, z, 2, 16384))
''', note="H05: INTn GEMV, 2 bits, group 128, K=16384 FP32 (attribute path)")
row("h06_splitk_sinks_host", "variant", "standin", r'''
q, k, kq, v, s = C((1, 1, 1, 64)), C((1, 1, 4096, 64)), C((1, 1, 4096, 64)), C((1, 1, 4096, 64)), H((1,))
call(lambda: tc._C.apa_selective_attention_sink(q, k, kq, v, s, 0.125, 1.0))
''', env={"TC_APA_SELECTIVE_PATH": "2"}, note="H06: forced split-K with host sinks")
row("h06_splitk_v_host", "variant", "standin", r'''
q, k, kq, v, s = C((1, 1, 1, 64)), C((1, 1, 4096, 64)), C((1, 1, 4096, 64)), H((1, 1, 4096, 64)), C((1,))
call(lambda: tc._C.apa_selective_attention_sink(q, k, kq, v, s, 0.125, 1.0))
''', env={"TC_APA_SELECTIVE_PATH": "2"}, note="H06: forced split-K with host v")
row("h06_splitk_plain_k_host", "variant", "standin", r'''
q, k, kq, v = C((1, 1, 1, 64)), H((1, 1, 4096, 64)), C((1, 1, 4096, 64)), C((1, 1, 4096, 64))
call(lambda: tc._C.apa_selective_attention(q, k, kq, v, 0.125, 1.0))
''', env={"TC_APA_SELECTIVE_PATH": "2"}, note="H06: forced split-K, no sinks, host k")
row("h06_masked_fill_mask_host", "variant", "standin", r'''
a, m = C((2, 3)), A([[1, 0, 1], [0, 1, 0]])
call(lambda: a.masked_fill(m, 0.0))
''', note="H06: CUDA a, host mask")
row("h06_apa_bwd_dO_host", "variant", "standin", r'''
q, k, kq, v = C((1, 1, 1, 64), "float16"), C((1, 1, 2, 64), "float16"), C((1, 1, 2, 64), "float16"), C((1, 1, 2, 64), "float16")
dO, lse, thr = H((1, 1, 1, 64), "float16"), C((1, 1, 1)), C((1, 1, 1))
call(lambda: tc._C.apa_selective_bwd(q, k, kq, v, dO, lse, thr, 0.125))
''', note="H06: CUDA q with host dO")
row("h07_empty_leaf", "backward", "hidden", r'''
a, b = A(np.zeros((0,)), rg=True), A([1.0], rg=True)
leaves = {"a": a, "b": b}
before = {k: state(t.grad) for k, t in leaves.items()}
call(lambda: (a + b).backward())
rec["grads_before"] = before
rec["grads_after"] = {k: state(t.grad) for k, t in leaves.items()}
''', note="H07: fresh host leaves a[0], b[1]; (a+b).backward()")
row("h07_attach_vjp", "backward", "hidden", r'''
x1, x2 = A([0.25], rg=True), A([0.5], rg=True)
call(lambda: x2.backward(), key="seed_x2")
leaves = {"x1": x1, "x2": x2}
before = {k: state(t.grad) for k, t in leaves.items()}
val = A([1.5])
node = tc._C.attach_vjp(val, [x1, x2], lambda *args: (args[0], args[0]), name="eng8hf1_pair")
call(lambda: node.backward())
rec["grads_before"] = before
rec["grads_after"] = {k: state(t.grad) for k, t in leaves.items()}
''', note="H07 nonempty variant: identity-pair VJP, the second leaf already seeded")
row("h07_host_leaf_served", "backward", "hidden", r'''
y = A([0.5, -1.0, 2.0], rg=True)
call(lambda: y.backward())
rec["grad_after"] = state(y.grad)
''', note="control: a host leaf's own backward makes no CUDA call and is served (B, E)")
row("h07_attach_vjp_served", "backward", "hidden", r'''
x = A([0.25, 0.75], rg=True)
val = A([1.0, 2.0])
node = tc._C.attach_vjp(val, [x], lambda *args: (args[0],), name="eng8hf1_one")
call(lambda: node.backward())
rec["grad_after"] = state(x.grad)
''', note="control: an all-host attach_vjp backward into a fresh leaf is served (B, E)")
row("gh4_scale_param_host", "inplace", "standin", r'''
p = H((2, 3))
call(lambda: tc._C.scale_(p, 2.0), watch=(("param", p),))
''', note="R-HF9: scale_ with its only operand on the host; bytes and revision read on the host operand")

# --------------------------------------------------------------------------------------------- GHF2 precedence inputs
row("p_axpy_shape_host", "precedence", "hidden", r'''
p, o = H((2, 1)), H((2, 2))
call(lambda: tc._C.axpy_(p, o, 1.0))
''', note="axpy_'s own shape refusal before the hoist")
row("p_axpy_other_int64_cuda_param_host", "precedence", "standin", r'''
p, o = H((2,)), A([1, 2], "int64", "cuda")
call(lambda: tc._C.axpy_(p, o, 1.0))
''', note="axpy_: ew_scalar's dtype dispatch on other precedes the hoist")
row("p_emb_weight_int64_host_idx_cuda", "precedence", "standin", r'''
w, ix = A([[1], [2]], "int64"), A([0], "int64", "cuda")
call(lambda: tc._C.embedding(w, ix))
''', note="embedding: the weight dtype dispatch keeps B's message")
row("p_emb_weight_int64_cuda_idx_host", "precedence", "standin", r'''
w, ix = A([[1], [2]], "int64", "cuda"), A([0], "int64")
call(lambda: tc._C.embedding(w, ix))
''', note="embedding: host idx read, then the weight dtype dispatch")
row("p_emb_idx_int32_host", "precedence", "standin", r'''
w, ix = C((2, 1)), H((1,))
call(lambda: tc._C.embedding(w, ix))
''', note="embedding: idx dtype validation first")
row("p_maskfill_a_int64_cuda_mask_host", "precedence", "standin", r'''
a, m = A([[1, 2, 3]], "int64", "cuda"), A([[1, 0, 1]])
call(lambda: a.masked_fill(m, 0.0))
''', note="masked_fill: full's dtype dispatch on a precedes the mask check")
row("p_maskfill_bcast_mask_host", "precedence", "standin", r'''
a, m = C((2, 3)), H((4,))
call(lambda: a.masked_fill(m, 0.0))
''', note="masked_fill: the broadcast refusal first")
row("p_xent_rank0_logits_cuda_onehot_host", "precedence", "standin", r'''
lg, oh = A(1.5, device="cuda"), H((2, 3))
call(lambda: tc._C.cross_entropy(lg, oh))
''', note="cross_entropy: reduce's axis validation on rank-0 logits")
row("p_xent_int64_logits_cuda_onehot_host", "precedence", "standin", r'''
lg, oh = A([[1, 2, 3]], "int64", "cuda"), H((1, 3))
call(lambda: tc._C.cross_entropy(lg, oh))
''', note="cross_entropy: reduce's dtype dispatch on logits")
row("p_xent_rank9_logits_cuda_onehot_host", "precedence", "standin", r'''
lg, oh = A(np.ones((1,)), device="cuda").reshape([1] * 9), H((1,) * 9)
call(lambda: tc._C.cross_entropy(lg, oh))
''', note="cross_entropy: reduce's rank validation on logits")
row("p_apabwd_vshape_k_host", "precedence", "standin", r'''
q, k, kq, v = C((1, 1, 1, 64), "float16"), H((1, 1, 2, 64), "float16"), C((1, 1, 2, 64), "float16"), C((1, 1, 3, 64), "float16")
dO, lse, thr = C((1, 1, 1, 64), "float16"), C((1, 1, 1)), C((1, 1, 1))
call(lambda: tc._C.apa_selective_bwd(q, k, kq, v, dO, lse, thr, 0.125))
''', note="apa_selective_bwd: the v shape refusal first")
row("p_splitk_L2_sinks_host", "precedence", "standin", r'''
q, k, kq, v, s = C((1, 1, 2, 64)), C((1, 1, 4096, 64)), C((1, 1, 4096, 64)), C((1, 1, 4096, 64)), H((1,))
call(lambda: tc._C.apa_selective_attention_sink(q, k, kq, v, s, 0.125, 1.0))
''', env={"TC_APA_SELECTIVE_PATH": "2"}, note="split-K: the L==1 refusal first")
row("p_gemv_x_int64", "precedence", "standin", r'''
x, bl, sc = A(np.ones((1, 16384)), "int64"), U8((1, 512, 16)), U8((1, 512))
call(lambda: tc._C.mxfp4_linear(x, bl, sc))
''', note="mxfp4_linear: B's own validation of x first")
row("p_profile_q_host_ws", "precedence", "standin", r'''
K0 = A([[[[1, 0], [3, 0]]]], device="cuda")
ws = tc._C.apa_int4_workspace(K0, 0)
q, v = A([[[[1, 0]]]]), A([[[[1], [0]]]], device="cuda")
call(lambda: tc._C._apa_int4_profile_stages(q, K0, v, 1.0, 0.0, False, 0, 1, 1, ws))
''', note="R-HF1 places the profiler's check before its rewind, ahead of B's device-mismatch validation")


def run_rows(pkg, names):
    eng3, eng5, fake = probe.build_shims()
    os.makedirs(probe.SCRATCH + "_tmp", exist_ok=True)
    out = {}
    for n in names:
        r = ROWS[n]
        pre = eng3 + ":" + eng5 + (":" + fake if r["lane"] == "standin" else "")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", TC_APA_SP="1", LD_PRELOAD=pre, PYTHONDONTWRITEBYTECODE="1",
                   TMPDIR=os.environ.get("TMPDIR", probe.SCRATCH + "_tmp"), **r["env"])
        p = subprocess.run([sys.executable, "-B", "-P", "-c", PRELUDE + r["code"] + "\nprint('ROW ' + json.dumps(rec))",
                            pkg, n], env=env, capture_output=True, text=True, timeout=600, cwd=probe.SCRATCH + "_tmp")
        if os.environ.get("ENG8H_STDERR_LOG"):
            with open(os.environ["ENG8H_STDERR_LOG"], "a") as f:
                f.write(f"=== row {n}\n" + p.stderr)
        lines = [l for l in p.stdout.splitlines() if l.startswith("ROW ")]
        if lines:
            rec = json.loads(lines[-1][4:])
        else:
            rec = {"row": n, "child_exit": p.returncode, "stderr_tail": p.stderr[-1500:]}
        rec.update(group=r["group"], lane=r["lane"], env=r["env"], note=r["note"],
                   stderr_markers=sorted({l.strip() for l in p.stderr.splitlines() if "ENG8H_MUTANT_LINE" in l}))
        out[n] = rec
    return out


def main():
    pkg, dest = os.path.abspath(sys.argv[1]), sys.argv[2]
    names = list(ROWS)
    if "--rows" in sys.argv:
        names = sys.argv[sys.argv.index("--rows") + 1].split(",")
    if "--group" in sys.argv:
        g = sys.argv[sys.argv.index("--group") + 1].split(",")
        names = [n for n in names if ROWS[n]["group"] in g]
    res = {"package_parent": pkg, "rows": run_rows(pkg, names)}
    try:
        res["package"] = json.load(open(os.path.join(pkg, "ENG8H_PKG.json")))
    except OSError:
        pass
    with open(dest, "w") as f:
        json.dump(res, f, indent=1)
    for n, r in res["rows"].items():
        c = r.get("call", {})
        print(n, c.get("outcome"), (c.get("message") or "")[:110], c.get("cuda_calls_by_function"), r.get("child_exit", ""))


if __name__ == "__main__":
    main()
