"""ENG8H-F2 CPU rows (GHG0 reproductions on Builds B, E and F; GHG1 rows on Build G): one child interpreter per row,
GPU hidden (99), ENG3's and ENG5's counters preloaded over a sequence-logging copy of the runtime stand-in.

Usage (worktree root): python3 -B -P scripts/eng8hf2_rows.py <package parent> <out.json> [--rows a,b] [--group g]

The stand-in copy: tensor_cuda/tests/support/eng8h_fakert.c (read-only) copied to /tmp/eng8hf2_shim/ with one line
inserted at the top of every cuda* / cublas* function body, appending (function name, kernel host-stub address for
cudaLaunchKernel) to an in-process log; nothing else changes (the patch is written to
artifacts/eng8h_f2/copied/eng8hf2_seqfake.c.diff). Each row records, over its counted window, the outcome, exception
type, message, per-function counts, the ordered call sequence (kernel symbols resolved with dladdr) and the row's
own fields (workspace valid_rows, every leaf's .grad reference (data_ptr) and bytes, operand states).

Prior art: LD_PRELOAD interposition and call tracing (ltrace-style; ENG3/ENG5 counters and the ENG8 stand-in, this
repo); dladdr symbol lookup (glibc). Ours: the rows. No other prior art known to me.
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ.setdefault("ENG8H_SCRATCH", "/tmp/eng8hf2")
import eng8h_probe as probe  # noqa: E402

FAKE_SRC = os.path.join(ROOT, "tensor_cuda", "tests", "support", "eng8h_fakert.c")
SEQ_C = os.path.join(probe.SHIM_DIR, "eng8hf2_seqfake.c")
SEQ_SO = os.path.join(probe.SHIM_DIR, "eng8hf2_seqfake.so")
SEQ_HEADER = r'''
#include <dlfcn.h>
#define ENG8HF2_SEQN 16384
static struct { const char* name; const void* fn; } g_eng8hf2_seq[ENG8HF2_SEQN];
static unsigned long g_eng8hf2_seqn;
static void eng8hf2_seq(const char* n, const void* f) {
  if (g_eng8hf2_seqn < ENG8HF2_SEQN) { g_eng8hf2_seq[g_eng8hf2_seqn].name = n; g_eng8hf2_seq[g_eng8hf2_seqn].fn = f; }
  g_eng8hf2_seqn++;
}
unsigned long eng8hf2_seq_n(void) { return g_eng8hf2_seqn; }
const char* eng8hf2_seq_name(unsigned long i) { return i < g_eng8hf2_seqn && i < ENG8HF2_SEQN ? g_eng8hf2_seq[i].name : 0; }
#define ENG8HF2_KN 8192
static struct { const void* host; const char* name; } g_eng8hf2_kern[ENG8HF2_KN];
static unsigned long g_eng8hf2_kn;
typedef void (*eng8hf2_regfn)(void**, const char*, char*, const char*, int, uint3*, uint3*, dim3*, dim3*, int*);
void __cudaRegisterFunction(void** h, const char* hostFun, char* deviceFun, const char* deviceName, int tl, uint3* tid,
                            uint3* bid, dim3* bd, dim3* gd, int* ws) {
  if (g_eng8hf2_kn < ENG8HF2_KN) {
    g_eng8hf2_kern[g_eng8hf2_kn].host = hostFun; g_eng8hf2_kern[g_eng8hf2_kn].name = deviceName; g_eng8hf2_kn++;
  }
  eng8hf2_regfn real = (eng8hf2_regfn)dlsym(RTLD_NEXT, "__cudaRegisterFunction");
  if (!real) {
    void* lib = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_NOLOAD);
    if (lib) real = (eng8hf2_regfn)dlsym(lib, "__cudaRegisterFunction");
  }
  if (real) real(h, hostFun, deviceFun, deviceName, tl, tid, bid, bd, gd, ws);
}
const char* eng8hf2_seq_sym(unsigned long i) {
  if (!(i < g_eng8hf2_seqn && i < ENG8HF2_SEQN && g_eng8hf2_seq[i].fn)) return 0;
  for (unsigned long k = 0; k < g_eng8hf2_kn; ++k)
    if (g_eng8hf2_kern[k].host == g_eng8hf2_seq[i].fn) return g_eng8hf2_kern[k].name;
  Dl_info d;
  if (dladdr(g_eng8hf2_seq[i].fn, &d) && d.dli_sname) return d.dli_sname;
  return 0;
}
'''


def build_seq_shim():
    src = open(FAKE_SRC).read()
    out, pos, n = [], 0, 0
    for m in re.finditer(r"\n(cudaError_t|cublasStatus_t) (\w+)\(", src):
        brace = src.index("{", m.end())
        name = m.group(2)
        arg = "f" if name == "cudaLaunchKernel" else "0"
        out.append(src[pos:brace + 1] + f' eng8hf2_seq("{name}", {arg});')
        pos = brace + 1
        n += 1
    body = "".join(out) + src[pos:]
    inc = body.index("#include <stdint.h>")
    patched = body[:inc] + "#include <stdint.h>\n" + SEQ_HEADER + body[inc + len("#include <stdint.h>"):]
    os.makedirs(probe.SHIM_DIR, exist_ok=True)
    with open(SEQ_C, "w") as f:
        f.write(patched)
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I" + probe.CUDA_INC, "-o", SEQ_SO, SEQ_C], check=True,
                   timeout=120)
    os.makedirs(os.path.join(ROOT, "artifacts/eng8h_f2/copied"), exist_ok=True)
    d = subprocess.run(["diff", "-u", FAKE_SRC, SEQ_C], capture_output=True, text=True)
    with open(os.path.join(ROOT, "artifacts/eng8h_f2/copied/eng8hf2_seqfake.c.diff"), "w") as f:
        f.write(d.stdout)
    return SEQ_SO, n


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
L.eng8hf2_seq_n.restype = ctypes.c_ulong
L.eng8hf2_seq_name.restype = ctypes.c_char_p
L.eng8hf2_seq_name.argtypes = [ctypes.c_ulong]
L.eng8hf2_seq_sym.restype = ctypes.c_char_p
L.eng8hf2_seq_sym.argtypes = [ctypes.c_ulong]
def snap():
    d = {}
    for i in range(L.eng3_cudart_n()):
        c = L.eng3_cudart_count(i)
        if c: d[L.eng3_cudart_name(i).decode()] = c
    for i in range(33):
        c = L.eng5_count(i)
        if c: d[L.eng5_name(i).decode()] = c
    return d
QUIET = {"cudaGetLastError", "cudaPeekAtLastError", "cudaGetDevice", "cudaGetDeviceCount", "cudaSetDevice",
         "cudaFree", "cudaFreeAsync"}
def seq(n0, n1):
    out = []
    for i in range(n0, n1):
        nm = L.eng8hf2_seq_name(i)
        nm = nm.decode() if nm else "?"
        if nm in QUIET:
            continue
        if nm == "cudaLaunchKernel":
            s = L.eng8hf2_seq_sym(i)
            nm = "launch " + (s.decode() if s else "?")
        out.append(nm)
    return out
RNG = np.random.default_rng(20261215)
def A(values, dtype="float32", device="cpu", rg=False):
    t = tc._C.tensor(np.asarray(values, dtype=np.float32 if dtype in ("float32", "float16", "bfloat16") else dtype),
                     "cpu", rg and device == "cpu")
    if dtype in ("float16", "bfloat16"):
        t = t.astype(dtype)
    t = tc._C._core_to(t, "cuda") if device == "cuda" else t
    if rg and device == "cuda":
        t.requires_grad = True
    return t
def H(shape, dtype="float32"):
    return A(RNG.standard_normal(shape), dtype)
def C(shape, dtype="float32"):
    return tc._C._core_to(H(shape, dtype), "cuda")
def U8(shape, cuda=True):
    t = tc._C.tensor(RNG.integers(0, 255, size=shape).astype(np.uint8), "cpu", False)
    return tc._C._core_to(t, "cuda") if cuda else t
def E(shape, device="cuda"):
    return A(np.zeros((0,)), device=device).reshape(list(shape))
def state(t):
    if t is None:
        return None
    h = tc._C._core_to(t, "cpu") if t.device != "cpu" else t
    a = np.ascontiguousarray(h.astype("float32").numpy() if h.dtype == "bfloat16" else h.numpy())
    return {"device": t.device, "shape": list(t.shape), "dtype": t.dtype, "data_ptr": int(t.data_ptr()),
            "sha256": hashlib.sha256(a.tobytes()).hexdigest(), "revision": int(t.revision),
            "nonzero": int(np.count_nonzero(a)), "distinct": int(np.unique(a).size)}
def grads(leaves):
    return {k: state(t.grad) for k, t in leaves.items()}
def summary(r):
    if isinstance(r, tc.Tensor):
        return {"shape": list(r.shape), "dtype": r.dtype, "device": r.device}
    if isinstance(r, (tuple, list)):
        return [summary(x) for x in r]
    return {"type": type(r).__name__, "value": r if isinstance(r, (int, float)) else None}
rec = {"row": sys.argv[2]}
def call(fn, key="call", watch=()):
    out = {"watch_before": {k: state(t) for k, t in watch}}
    s0, n0 = snap(), L.eng8hf2_seq_n()
    try:
        r = fn(); out["outcome"] = "ok"; out["result"] = summary(r)
    except BaseException as ex:
        out["outcome"] = "raised"; out["exc_type"] = type(ex).__name__; out["message"] = str(ex)[:800]
    s1, n1 = snap(), L.eng8hf2_seq_n()
    out["cuda_calls_by_function"] = {k: s1.get(k, 0) - s0.get(k, 0) for k in s1 if s1.get(k, 0) != s0.get(k, 0)}
    out["sequence"] = seq(n0, n1)
    out["watch_after"] = {k: state(t) for k, t in watch}
    rec[key] = out
'''

ROWS = {}


def row(name, group, finding, code, env=None, note=""):
    ROWS[name] = dict(group=group, finding=finding, code=code, env=env or {}, note=note)


# ------------------------------------------------------------------------------------------------ R-HG1 profiler
row("r2_01_profile_empty_host_q", "profiler", "R2-01", r'''
K0 = A([[[[1, 0], [3, 0]]]], device="cuda")
ws = tc._C.apa_int4_workspace(K0, 0)
K1 = A([[[[2, 0], [3, 0]]]], device="cuda")
ws.reset()
q = A(np.zeros((1, 1, 0, 2)))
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
''', note="R2-01 producing path: FP32 B=H=KVH=1, D=2, VD=1, S=2; workspace on K0, K replaced by K1 and reset; profile "
          "with an empty host q[1,1,0,2], CUDA K1 and v, append_rows=1, warmup=0, repeats=1; then the ordinary call")
row("r2_01b_profile_shape_error", "profiler", "ENG8H-RES1", r'''
K0 = A([[[[1, 0], [3, 0]]]], device="cuda")
ws = tc._C.apa_int4_workspace(K0, 0)
ws.reset()
q, v = A([[[[1, 0, 0]]]], device="cuda"), A([[[[1], [0]]]], device="cuda")
rec["valid_rows_before"] = int(ws.valid_rows)
call(lambda: tc._C._apa_int4_profile_stages(q, K0, v, 1.0, 0.0, False, 0, 1, 1, ws))
rec["valid_rows_after"] = int(ws.valid_rows)
''', note="ENG8H-RES1: an all-CUDA profile call refused by impl's shape validation after the rewind")
row("r2_01c_profile_full_ws_device_mismatch", "profiler", "R2-01", r'''
K0 = A([[[[1, 0], [3, 0]]]], device="cuda")
ws = tc._C.apa_int4_workspace(K0, 0)
q = A([[[[1, 0]]]])
v = A([[[[1], [0]]]], device="cuda")
rec["valid_rows_before"] = int(ws.valid_rows)
call(lambda: tc._C._apa_int4_profile_stages(q, K0, v, 1.0, 0.0, False, 1, 2, 1, ws))
rec["valid_rows_after"] = int(ws.valid_rows)
''', note="restore with a full workspace (valid_rows 2) and warmup 1: a nonempty host q, device mismatch after the rewind")
row("r2_02_profile_all_host_zero_rows", "profiler", "R2-02", r'''
Kc = A([[[[1, 0]]]], device="cuda")
ws = tc._C.apa_int4_workspace(Kc, 2)
q, k, v = A(np.zeros((1, 1, 0, 2))), A([[[[2, 0], [3, 0]]]]), A([[[[1], [0]]]])
rec["valid_rows_before"] = int(ws.valid_rows)
call(lambda: tc._C._apa_int4_profile_stages(q, k, v, 1.0, 0.0, False, 0, 1, 1, ws))
rec["valid_rows_after"] = int(ws.valid_rows)
rec["stage_ms"] = rec["call"].get("result")
''', note="R2-02: all q, k, v on the host, L=0, a CUDA workspace at valid_rows=1 with capacity 2, append_rows=1")

# ------------------------------------------------------------------------------------------------ R-HG2 / R-HG3
row("r2_03_bwd_fills_only", "checks", "R2-03", r'''
q, dO = C((1, 1, 0, 1)), C((1, 1, 0, 1))
lse, thr = C((1, 1, 0)), C((1, 1, 0))
k, kq, v = H((1, 1, 1, 1)), C((1, 1, 1, 1)), C((1, 1, 1, 1))
call(lambda: tc._C.apa_selective_bwd(q, k, kq, v, dO, lse, thr, 1.0))
''', note="R2-03: zero query rows; CUDA q, dO, lse, thr, kq, v; host k")
row("r2_03b_bwd_rows_host_k", "checks", "R2-03 control", r'''
q, dO = C((1, 1, 1, 1)), C((1, 1, 1, 1))
lse, thr = C((1, 1, 1)), C((1, 1, 1))
k, kq, v = H((1, 1, 1, 1)), C((1, 1, 1, 1)), C((1, 1, 1, 1))
call(lambda: tc._C.apa_selective_bwd(q, k, kq, v, dO, lse, thr, 1.0))
''', note="control: one query row (the launch follows the fills), host k is refused before the fills")
row("r2_04_bwd_dk_overflow", "checks", "R2-04", r'''
q = E((33554432, 1, 0, 256))
k, kq = E((0, 1, 1073741824, 256)), E((0, 1, 1073741824, 256))
v = E((33554432, 1, 1073741824, 0))
dO = E((33554432, 1, 0, 0))
lse, thr = E((33554432, 1, 0)), E((33554432, 1, 0))
call(lambda: tc._C.apa_selective_bwd(q, k, kq, v, dO, lse, thr, 1.0))
''', note="R2-04: empty CUDA reshapes; dk's shape [33554432, 1, 1073741824, 256] overflows the byte bound")
row("r2_04b_bwd_dk_overflow_host_lse", "checks", "R2-04", r'''
q = C((1, 1, 1, 1))
k, kq = E((0, 2147483647, 2147483647, 1)), E((0, 2147483647, 2147483647, 1))
v = E((1, 2147483647, 2147483647, 0))
dO = E((1, 1, 1, 0))
lse, thr = H((1, 1, 1)), C((1, 1, 1))
call(lambda: tc._C.apa_selective_bwd(q, k, kq, v, dO, lse, thr, 1.0))
''', note="R2-04 class with one query row and a non-empty host lse: dk's shape [1, 2147483647, 2147483647, 1] "
          "overflows the byte bound before any fill")
row("r2_05_xent_reduce_overflow", "checks", "R2-05", r'''
lg = E((2305843009213693952, 0))
oh = A([[1.0]])
call(lambda: tc._C.cross_entropy(lg, oh))
''', note="R2-05: CUDA logits reshaped to [2^61, 0], host onehot [1, 1]; reduce_max's output [2^61, 1] overflows")
row("r2_05b_xent_last_zero_host_onehot", "checks", "R2-05 zero-extent", r'''
lg = E((2, 0))
oh = A([[1.0]])
call(lambda: tc._C.cross_entropy(lg, oh))
''', note="zero-extent: CUDA logits [2, 0] (no call receives onehot), host onehot [1, 1]")

# ------------------------------------------------------------------------------------------------ R-HG4 accumulation
row("r2_06_accum_empty_cuda_contribution", "accumulation", "R2-06", r'''
b = A([1.0], rg=True)
b.backward()
a = A(np.zeros((0,)), device="cuda", rg=True)
leaves = {"a": a, "b": b}
rec["grads_before"] = grads(leaves)
call(lambda: (a + b).backward())
rec["grads_after"] = grads(leaves)
''', note="R2-06: host b[1] seeded (b.grad defined on the host); trainable CUDA a[0]; (a+b).backward()")
row("r2_07_accum_host_broadcast", "accumulation", "R2-07", r'''
b = A([1.0], rg=True)
b.backward()
a = A(np.zeros((0,)), rg=True)
leaves = {"a": a, "b": b}
rec["grads_before"] = grads(leaves)
call(lambda: (a + b).backward())
rec["grads_after"] = grads(leaves)
''', note="R2-07: as R2-06 with a[0] on the host too")
row("r2_07b_accum_host_g_cuda_grad", "accumulation", "R-HG4 E message, g named", r'''
x = A([0.25, 0.5], device="cuda", rg=True)
x.backward()
g = A([1.0, 2.0])
val = A([1.0, 2.0], device="cuda")
leaves = {"x": x}
rec["grads_before"] = grads(leaves)
node = tc._C.attach_vjp(val, [x], lambda dy, m: (dy,), name="eng8hf2_one")
call(lambda: node.backward())
rec["grads_after"] = grads(leaves)
''', note="control: CUDA leaf with a CUDA gradient; its own accumulation is served")

# ------------------------------------------------------------------------------------------------ R-HG5 backward
row("r2_08a_frozen_after_construction", "backward", "R2-08", r'''
a, b = A(np.zeros((0,)), rg=True), A([1.0], rg=True)
y = a + b
a.requires_grad = False
leaves = {"a": a, "b": b}
rec["grads_before"] = grads(leaves)
call(lambda: y.backward())
rec["grads_after"] = grads(leaves)
''', note="R2-08: host a[0], b[1] trainable; y=a+b; a frozen after construction; y.backward()")
row("r2_08b_initially_frozen", "backward", "R2-08", r'''
a, b = A(np.zeros((0,)), rg=False), A([1.0], rg=True)
y = a + b
leaves = {"a": a, "b": b}
rec["grads_before"] = grads(leaves)
call(lambda: y.backward())
rec["grads_after"] = grads(leaves)
''', note="R2-08 variant: a frozen from the start (written by the add closure, never a graph parent)")
row("r2_08c_attach_frozen_after", "backward", "R2-08", r'''
x1, x2 = A([0.25], rg=True), A([0.5], rg=True)
x2.backward()
node = tc._C.attach_vjp(A([1.5]), [x1, x2], lambda dy, m: (dy, dy), name="eng8hf2_pair")
x1.requires_grad = False
leaves = {"x1": x1, "x2": x2}
rec["grads_before"] = grads(leaves)
call(lambda: node.backward())
rec["grads_after"] = grads(leaves)
''', note="R2-08 variant: seeded x2, VJP over trainable x1, x2 returning (dy, dy), x1 frozen before backward")
row("r2_09_python_vjp_refusal", "backward", "R2-09", r'''
a, b = A([0.25], rg=True), A([0.5], rg=True)
inner = tc._C.attach_vjp(A([2.0]), [b], lambda dy, m: (dy + dy,), name="eng8hf2_inner")
root = tc._C.attach_vjp(A([3.0]), [a, inner], lambda dy, m: (dy, dy), name="eng8hf2_root")
leaves = {"a": a, "b": b}
rec["grads_before"] = grads(leaves)
call(lambda: root.backward())
rec["grads_after"] = grads(leaves)
''', note="R2-09: a storage refusal raised inside a Python VJP (dy + dy on the host) crosses the binding")
row("r2_hg5_existing_grad_bytes", "backward", "R-HG5 bytes", r'''
a = A([0.25, 0.5], device="cuda", rg=True)
a.backward()
h = a.grad
hb = state(h)
b = A([0.75], device="cuda", rg=True)
def boom(dy, m):
    raise ValueError("eng8hf2 inner callback failure")
inner = tc._C.attach_vjp(A([2.0], device="cuda"), [b], boom, name="eng8hf2_boom")
root = tc._C.attach_vjp(A([3.0, 4.0], device="cuda"), [a, inner], lambda dy, m: (dy, dy[0:1]), name="eng8hf2_root2")
leaves = {"a": a, "b": b}
rec["grads_before"] = grads(leaves)
call(lambda: root.backward())
rec["grads_after"] = grads(leaves)
rec["held_handle_before"] = hb
rec["held_handle_after"] = state(h)
''', note="R-HG5 bytes: CUDA leaf a with an existing gradient (a handle held); the root VJP accumulates into a, then "
          "an inner Python VJP raises ValueError")
row("r2_hg5_success_out_of_place", "backward", "R-HG5 bytes control", r'''
a = A([0.25, 0.5], device="cuda", rg=True)
a.backward()
h = a.grad
hb = state(h)
root = tc._C.attach_vjp(A([3.0, 4.0], device="cuda"), [a], lambda dy, m: (dy,), name="eng8hf2_ok")
call(lambda: root.backward())
rec["grad_after"] = state(a.grad)
rec["held_handle_before"] = hb
rec["held_handle_after"] = state(h)
''', note="control: a successful accumulation into an existing CUDA gradient writes a new storage (data_ptr changes); "
          "the held handle's bytes and revision are unchanged")
row("r2_hg5_served_host_leaf", "backward", "R-HG5 control", r'''
y = A([0.5, -1.0, 2.0], rg=True)
call(lambda: y.backward())
rec["grad_after"] = state(y.grad)
''', note="control: a host leaf's own backward is served")

# ------------------------------------------------------------------------------------------------ R-HG6 sequences
row("r2_10_intn_gemv_k16385_g5", "census", "R2-10", r'''
x = H((1, 16385))
pk, sc, z = U8((1, 4097)), C((1, 3277), "float16"), C((0,), "float16")
x = tc._C._core_to(x, "cuda")
call(lambda: tc._C.intn_linear_fused(x, pk, sc, z, 2, 16385, 5))
''', note="R2-10: INTn FP32 x[1,16385], 2 bits, group 5, packed [1,4097], scales [1,3277], empty zeros; all CUDA")
row("r2_10_intn_gemv_k16385_g5_x_host", "census", "R2-10", r'''
x = H((1, 16385))
pk, sc, z = U8((1, 4097)), C((1, 3277), "float16"), C((0,), "float16")
call(lambda: tc._C.intn_linear_fused(x, pk, sc, z, 2, 16385, 5))
''', note="R2-10: as above with host x (refused before the attribute call)")
row("r2_10_bwd_variant_f", "census", "R2-10", r'''
q, k, kq, v = C((1, 1, 1, 64)), C((1, 1, 1, 64)), C((1, 1, 1, 64)), C((1, 1, 1, 64))
dO, out = C((1, 1, 1, 64)), C((1, 1, 1, 64))
lse, thr = C((1, 1, 1)), C((1, 1, 1))
call(lambda: tc._C.apa_selective_bwd_variant(q, k, kq, v, dO, lse, thr, out, 0.125, False, "f"))
''', note="R2-10: attention backward variant f, B=H=KVH=L=S=1, D=VD=64, all CUDA")

# ------------------------------------------------------------------------------------------------ R-HG6 path variants
_SPLITK = r"""
q, k, kq, v = C((1, 1, 1, 64)), C((1, 1, 4096, 64)), C((1, 1, 4096, 64)), C((1, 1, 4096, 64))
s = C((1,))
"""
row("v_splitk_forced_sink_cuda", "census", "R-HG6 split-K (forced, sink)", _SPLITK + r'''
call(lambda: tc._C.apa_selective_attention_sink(q, k, kq, v, s, 0.125, 1.0))
''', env={"TC_APA_SELECTIVE_PATH": "2"}, note="split-K forced (TC_APA_SELECTIVE_PATH=2, L=1), sink entry, all CUDA")
row("v_splitk_forced_plain_cuda", "census", "R-HG6 split-K (forced, plain)", _SPLITK + r'''
call(lambda: tc._C.apa_selective_attention(q, k, kq, v, 0.125, 1.0))
''', env={"TC_APA_SELECTIVE_PATH": "2"}, note="split-K forced, plain entry, all CUDA")
row("v_splitk_heuristic_plain_cuda", "census", "R-HG6 split-K (heuristic)", _SPLITK + r'''
call(lambda: tc._C.apa_selective_attention(q, k, kq, v, 0.125, 1.0))
''', note="no override: the decode heuristic's choice for rows=1, S=4096, L=1")
row("v_splitk_forced_sink_host_sinks", "census", "R-HG6 split-K refusal", _SPLITK + r'''
s = H((1,))
call(lambda: tc._C.apa_selective_attention_sink(q, k, kq, v, s, 0.125, 1.0))
''', env={"TC_APA_SELECTIVE_PATH": "2"}, note="split-K forced with host sinks (merge's operand): refused before the stats launch")
row("v_int4_attention_splitk_cuda", "census", "R-HG6 int4 split-K", r'''
q, k, v = C((1, 1, 1, 64)), C((1, 1, 4096, 64)), C((1, 1, 4096, 64))
call(lambda: tc._C.apa_selective_attention_int4(q, k, v, 0.125, 1.0, False))
''', env={"TC_APA_SELECTIVE_PATH": "2"}, note="int4 attention, split-K forced, all CUDA")
row("v_int4_gemv_k16384_cuda", "census", "R-HG6 int4 GEMV large", r'''
x, pk, sc, z = C((1, 16384)), U8((2, 8192)), C((2, 128), "float16"), C((2, 128), "float16")
call(lambda: tc._C.int4_linear_fused(x, pk, sc, z, 128))
''', note="fused INT4 GEMV, K=16384 FP32 (attribute path), all CUDA")
row("v_int4_gemv_k128_cuda", "census", "R-HG6 int4 GEMV small", r'''
x, pk, sc, z = C((1, 128)), U8((2, 64)), C((2, 1), "float16"), C((2, 1), "float16")
call(lambda: tc._C.int4_linear_fused(x, pk, sc, z, 128))
''', note="fused INT4 GEMV, K=128 (no attribute call), all CUDA")
row("v_intn_gemv_k16384_g128_cuda", "census", "R-HG6 intn GEMV large", r'''
x, pk, sc, z = C((1, 16384)), U8((2, 4096)), C((2, 128), "float16"), C((2, 128), "float16")
call(lambda: tc._C.intn_linear_fused(x, pk, sc, z, 2, 16384))
''', note="INTn GEMV, 2 bits, K=16384, group 128 FP32 (attribute path), all CUDA")
row("v_mxfp4_gemv_k16384_cuda", "census", "R-HG6 mxfp4 GEMV large", r'''
x, bl, sc = C((1, 16384)), U8((1, 512, 16)), U8((1, 512))
call(lambda: tc._C.mxfp4_linear(x, bl, sc))
''', note="MXFP4 GEMV, K=16384 FP32 (attribute path), all CUDA")
row("v_mxfp4_gemv_k16384_x_host", "census", "R-HG6 mxfp4 GEMV refusal", r'''
x, bl, sc = H((1, 16384)), U8((1, 512, 16)), U8((1, 512))
call(lambda: tc._C.mxfp4_linear(x, bl, sc))
''', note="MXFP4 GEMV large with host x: refused before the attribute call")
row("v_embedding_cuda_idx", "census", "R-HG6 embedding record path", r'''
w, ix = C((4, 3)), A([0, 2], "int64", "cuda")
call(lambda: tc._C.embedding(w, ix))
''', note="embedding with CUDA idx (cold thread: record allocation, record fill, launch, readback)")
row("v_embedding_cuda_idx_weight_host", "census", "R-HG6 embedding refusal", r'''
w, ix = H((4, 3)), A([0, 2], "int64", "cuda")
call(lambda: tc._C.embedding(w, ix))
''', note="embedding with CUDA idx and host weight: refused before the record init")
row("v_embedding_backward_cuda", "census", "R-HG6 embedding backward", r'''
w = C((4, 3))
w.requires_grad = True
ix = A([0, 2], "int64", "cuda")
y = tc._C.embedding(w, ix).sum()
call(lambda: y.backward())
''', note="T.backward through embedding (CUDA weight and idx): seed fill, sum VJP, embedding_backward")
for _v in ("a", "b", "c", "d", "f", "f_pass_a", "g1", "g2"):
    _dt = "bfloat16" if _v.startswith("g") else "float32"
    row(f"v_bwd_variant_{_v}_cuda", "census", "R-HG6 attention backward variant " + _v, r'''
q, k, kq, v = C((1, 1, 1, 64), DT), C((1, 1, 1, 64), DT), C((1, 1, 1, 64), DT), C((1, 1, 1, 64), DT)
dO, out = C((1, 1, 1, 64), DT), C((1, 1, 1, 64), DT)
lse, thr = C((1, 1, 1)), C((1, 1, 1))
call(lambda: tc._C.apa_selective_bwd_variant(q, k, kq, v, dO, lse, thr, out, 0.125, False, VARIANT))
'''.replace("VARIANT", repr(_v)).replace("DT", repr(_dt)),
        note=f"attention backward variant {_v}, B=H=KVH=L=S=1, D=VD=64, {_dt}, all CUDA")
row("v_bwd_rows_cuda", "census", "R-HG6 apa_selective_bwd rows > 0", r'''
q, k, kq, v = C((1, 1, 1, 64)), C((1, 1, 2, 64)), C((1, 1, 2, 64)), C((1, 1, 2, 64))
dO, lse, thr = C((1, 1, 1, 64)), C((1, 1, 1)), C((1, 1, 1))
call(lambda: tc._C.apa_selective_bwd(q, k, kq, v, dO, lse, thr, 0.125))
''', note="apa_selective_bwd with one query row, all CUDA: dk, dv fills then the launch")
row("v_bwd_fills_only_cuda", "census", "R-HG6 apa_selective_bwd rows == 0", r'''
q, dO, lse, thr = C((1, 1, 0, 1)), C((1, 1, 0, 1)), C((1, 1, 0)), C((1, 1, 0))
k, kq, v = C((1, 1, 1, 1)), C((1, 1, 1, 1)), C((1, 1, 1, 1))
call(lambda: tc._C.apa_selective_bwd(q, k, kq, v, dO, lse, thr, 1.0))
''', note="apa_selective_bwd with zero query rows, all CUDA: the two fills only")
row("v_accum_first_cuda", "census", "R-HG6 accumulate_grad first", r'''
a = A([0.25, 0.5], device="cuda", rg=True)
call(lambda: a.backward())
''', note="a CUDA leaf's first accumulation (grad undefined): seed fill, clone copy")
row("v_accum_equal_cuda", "census", "R-HG6 accumulate_grad equal shapes", r'''
a = A([0.25, 0.5], device="cuda", rg=True)
a.backward()
call(lambda: a.backward())
''', note="second accumulation, equal shapes, CUDA grad and contribution: seed fill, clone copy, add launch")
row("v_accum_broadcast_cuda", "census", "R-HG6 accumulate_grad broadcast", r'''
b = A([1.0], device="cuda", rg=True)
b.backward()
a = A([0.25, 0.5], device="cuda")
call(lambda: (a + b).backward())
''', note="broadcast contribution [2] into a CUDA leaf [1] with a CUDA grad: reduce launch, add launch")
row("v_accum_broadcast_host_grad", "census", "R-HG6 accumulate_grad refusal (R2-06 class, non-empty)", r'''
b = A([1.0], rg=True)
b.backward()
a = A([0.25, 0.5], device="cuda")
call(lambda: (a + b).backward())
''', note="no producing path for a non-empty CUDA contribution into a host leaf from Python: the mixed-device "
          "forward add refuses first (ew_binary: b); R2-06's empty contribution is the reachable case")
row("v_profile_ws_cuda", "census", "R-HG6 profiler with a workspace", r'''
K0 = A([[[[1, 0], [3, 0]]]], device="cuda")
ws = tc._C.apa_int4_workspace(K0, 0)
q, v = A([[[[1, 0]]]], device="cuda"), A([[[[1], [0]]]], device="cuda")
rec["valid_rows_before"] = int(ws.valid_rows)
call(lambda: tc._C._apa_int4_profile_stages(q, K0, v, 1.0, 0.0, False, 1, 2, 1, ws))
rec["valid_rows_after"] = int(ws.valid_rows)
''', note="profiler with a workspace, warmup 1, repeats 2, append_rows 1, all CUDA")


_DEM = {}


def short_kernel(mangled):
    if mangled not in _DEM:
        m = re.search(r"(_Z\w+)$", mangled)
        name = m.group(1) if m else mangled
        p = subprocess.run(["c++filt", name], capture_output=True, text=True, timeout=30)
        d = (p.stdout.strip() or name).replace("(anonymous namespace)::", "")
        d = re.sub(r"^void ", "", re.sub(r"\(.*$", "", d))
        _DEM[mangled] = re.sub(r"<.*>$", "", d)
    return _DEM[mangled]


def shorten(rec):
    for v in rec.values():
        if isinstance(v, dict) and isinstance(v.get("sequence"), list):
            v["sequence"] = [("launch " + short_kernel(s[7:])) if s.startswith("launch ") and s != "launch ?" else s
                             for s in v["sequence"]]
    return rec


def run_rows(pkg, names, seq_so):
    eng3, eng5, _fake = probe.build_shims()
    os.makedirs(probe.SCRATCH + "_tmp", exist_ok=True)
    out = {}
    for n in names:
        r = ROWS[n]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", TC_APA_SP="1", LD_PRELOAD=f"{eng3}:{eng5}:{seq_so}",
                   PYTHONDONTWRITEBYTECODE="1", TMPDIR=os.environ.get("TMPDIR", probe.SCRATCH + "_tmp"), **r["env"])
        p = subprocess.run([sys.executable, "-B", "-P", "-c", PRELUDE + r["code"] + "\nprint('ROW ' + json.dumps(rec))",
                            pkg, n], env=env, capture_output=True, text=True, timeout=600, cwd=probe.SCRATCH + "_tmp")
        if os.environ.get("ENG8H_STDERR_LOG"):
            with open(os.environ["ENG8H_STDERR_LOG"], "a") as f:
                f.write(f"=== row {n}\n" + p.stderr)
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("ROW ")]
        rec = json.loads(lines[-1][4:]) if lines else {"row": n, "child_exit": p.returncode,
                                                         "stderr_tail": p.stderr[-1500:]}
        rec = shorten(rec)
        rec.update(group=r["group"], finding=r["finding"], env=r["env"], note=r["note"],
                   stderr_markers=sorted({ln.strip() for ln in p.stderr.splitlines() if "ENG8H_MUTANT_LINE" in ln}))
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
    seq_so, patched = build_seq_shim()
    res = {"package_parent": pkg, "seq_shim": seq_so, "seq_patched_functions": patched,
           "rows": run_rows(pkg, names, seq_so)}
    try:
        res["package"] = json.load(open(os.path.join(pkg, "ENG8H_PKG.json")))
    except OSError:
        pass
    with open(dest, "w") as f:
        json.dump(res, f, indent=1)
    for n, r in res["rows"].items():
        c = r.get("call", {})
        print(n, c.get("outcome"), (c.get("message") or "")[:100], c.get("sequence", [])[:6], r.get("child_exit", ""))


if __name__ == "__main__":
    main()
