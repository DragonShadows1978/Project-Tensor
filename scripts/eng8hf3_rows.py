"""ENG8H-F3 CPU rows (GHH0 reproductions on Build G; GHH1 rows on Build H; GHH2's re-run of GHG1's rows on G and H):
one child interpreter per row, GPU hidden (99), ENG3's and ENG5's counters preloaded over a sequence-logging copy of the
runtime stand-in.

Usage (worktree root): python3 -B -P scripts/eng8hf3_rows.py <package parent> <out.json> [--set f3|f2] [--rows a,b]

The stand-in copy: tensor_cuda/tests/support/eng8h_fakert.c (read-only) copied to /tmp/eng8hf3_shim/ with, as in
scripts/eng8hf2_rows.py, one logging line at the top of every cuda* / cublas* function body, plus one line in
cudaLaunchKernel that records the (src_s, dst_s, row0, nrows) arguments of every apa_int4_pack_rows_kernel launch
(the pack range); the patch is written to artifacts/eng8h_f3/copied/eng8hf3_seqfake.c.diff. --set f2 runs
scripts/eng8hf2_rows.py's GHG1 rows unchanged (its child prelude, its row bodies) on this shim; each row's call
records gain a "pack_ranges" field.

Prior art: LD_PRELOAD interposition and call tracing (ltrace-style; ENG3/ENG5 counters and the ENG8 stand-in, this
repo); CUDA's __cudaRegisterFunction host-stub registration (unverified -- lead to check "__cudaRegisterFunction
hostFun deviceName"). Ours: the rows and the pack-range capture. No other prior art known to me.
"""
import json
import os
import re
import subprocess
import sys

os.environ["ENG8H_SCRATCH"] = "/tmp/eng8hf3"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng8h_probe as probe  # noqa: E402
import eng8hf2_rows as f2  # noqa: E402

FAKE_SRC = os.path.join(ROOT, "tensor_cuda", "tests", "support", "eng8h_fakert.c")
SEQ_C = os.path.join(probe.SHIM_DIR, "eng8hf3_seqfake.c")
SEQ_SO = os.path.join(probe.SHIM_DIR, "eng8hf3_seqfake.so")
PACK_C = r'''
#include <stdio.h>
#include <string.h>
static char g_eng8hf3_args[ENG8HF2_SEQN][96];
static void eng8hf3_pack(const void* f, void** a) {
  unsigned long i = g_eng8hf2_seqn - 1;
  if (i >= ENG8HF2_SEQN) return;
  g_eng8hf3_args[i][0] = 0;
  for (unsigned long k = 0; k < g_eng8hf2_kn; ++k)
    if (g_eng8hf2_kern[k].host == f && g_eng8hf2_kern[k].name && strstr(g_eng8hf2_kern[k].name, "apa_int4_pack_rows_kernel"))
      snprintf(g_eng8hf3_args[i], sizeof g_eng8hf3_args[i], "{\"src_s\": %d, \"dst_s\": %d, \"row0\": %d, \"nrows\": %d}",
               *(int*)a[4], *(int*)a[5], *(int*)a[6], *(int*)a[7]);
}
const char* eng8hf3_seq_args(unsigned long i) {
  return i < g_eng8hf2_seqn && i < ENG8HF2_SEQN && g_eng8hf3_args[i][0] ? g_eng8hf3_args[i] : 0;
}
'''


def build_seq_shim():
    src = open(FAKE_SRC).read()
    out, pos, n = [], 0, 0
    for m in re.finditer(r"\n(cudaError_t|cublasStatus_t) (\w+)\(", src):
        brace = src.index("{", m.end())
        name = m.group(2)
        extra = " eng8hf3_pack(f, a);" if name == "cudaLaunchKernel" else ""
        arg = "f" if name == "cudaLaunchKernel" else "0"
        out.append(src[pos:brace + 1] + f' eng8hf2_seq("{name}", {arg});' + extra)
        pos = brace + 1
        n += 1
    body = "".join(out) + src[pos:]
    inc = body.index("#include <stdint.h>")
    patched = body[:inc] + "#include <stdint.h>\n" + f2.SEQ_HEADER + PACK_C + body[inc + len("#include <stdint.h>"):]
    os.makedirs(probe.SHIM_DIR, exist_ok=True)
    with open(SEQ_C, "w") as f:
        f.write(patched)
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I" + probe.CUDA_INC, "-o", SEQ_SO, SEQ_C], check=True,
                   timeout=120)
    os.makedirs(os.path.join(ROOT, "artifacts/eng8h_f3/copied"), exist_ok=True)
    d = subprocess.run(["diff", "-u", FAKE_SRC, SEQ_C], capture_output=True, text=True)
    with open(os.path.join(ROOT, "artifacts/eng8h_f3/copied/eng8hf3_seqfake.c.diff"), "w") as f:
        f.write(d.stdout)
    return SEQ_SO, n


PRELUDE = f2.PRELUDE + r'''
L.eng8hf3_seq_args.restype = ctypes.c_char_p
L.eng8hf3_seq_args.argtypes = [ctypes.c_ulong]
def packs(n0, n1):
    out = []
    for i in range(n0, n1):
        s = L.eng8hf3_seq_args(i)
        if s:
            out.append(json.loads(s.decode()))
    return out
_eng8hf2_call = call
def call(fn, key="call", watch=()):
    n0 = L.eng8hf2_seq_n()
    _eng8hf2_call(fn, key, watch)
    rec[key]["pack_ranges"] = packs(n0, L.eng8hf2_seq_n())
def T(values, rg=False):
    return tc._C.tensor(np.asarray(values, dtype=np.float32), "cpu", rg)
def G(t):
    if t.grad is None:
        return None
    if t.grad.device != "cpu":
        return {"device": t.grad.device, "data_ptr": int(t.grad.data_ptr())}
    return {"values": t.grad.numpy().tolist(), "data_ptr": int(t.grad.data_ptr())}
def leaf(req=True, n=1):
    return tc.ones(n, device="cpu", requires_grad=req)
def run_bw(y):
    try:
        y.backward()
        return "ok"
    except Exception as e:
        return type(e).__name__ + " " + str(e)
def root(a, b, second=True):
    return tc.attach_vjp(leaf(False), [a, b], lambda dy, m: (dy, dy if second else None))
'''

ROWS = {}


def row(name, group, finding, code, env=None, note=""):
    ROWS[name] = dict(group=group, finding=finding, code=code, env=env or {}, note=note)


_PROFILE_NEXT = r'''
rec["valid_rows_after"] = int(ws.valid_rows)
qc, vc = A([[[[1, 0]]]], device="cuda"), A([[[[1], [0]]]], device="cuda")
rec["next_valid_rows_at_entry"] = int(ws.valid_rows)
call(lambda: tc._C.apa_selective_attention_int4_workspace(qc, K1, vc, ws, 1.0, 0.0, False), key="next")
rec["next_valid_rows_after"] = int(ws.valid_rows)
ws2 = tc._C.apa_int4_workspace(K0, 0)
ws2.reset()
rec["fresh_valid_rows_at_entry"] = int(ws2.valid_rows)
call(lambda: tc._C.apa_selective_attention_int4_workspace(qc, K1, vc, ws2, 1.0, 0.0, False), key="fresh")
rec["fresh_valid_rows_after"] = int(ws2.valid_rows)
'''
row("r3_01_review_reset_zero_row_profile", "profiler", "R3-01", r'''
K0 = A([[[[1, 0], [3, 0]]]], device="cuda")
ws = tc._C.apa_int4_workspace(K0, 0)
K1 = A([[[[2, 0], [3, 0]]]], device="cuda")
ws.reset()
q, kh, vh = A(np.zeros((1, 1, 0, 2))), A([[[[2, 0], [3, 0]]]]), A([[[[1], [0]]]])
rec["valid_rows_before"] = int(ws.valid_rows)
call(lambda: list(tc._C._apa_int4_profile_stages(q, kh, vh, 1.0, 0.0, False, 0, 1, 1, ws)))
''' + _PROFILE_NEXT, note="R3-01's producing path: FP32 B=H=KVH=1, S=2, D=2, VD=1; a CUDA workspace for K0=[[1,0],[3,0]];"
                          " K changed to [[2,0],[3,0]] and reset; profile host copies of that K and V=[1,0] with host "
                          "q[1,1,0,2], append_rows=1, warmup=0, repeats=1; then the ordinary call with CUDA K, V and "
                          "q=[1,0] on that workspace (scale 1, zthr 0, noncausal); fresh = a reset workspace, same call")
row("r3_01b_reset_profile_with_rows", "profiler", "R-HH1 reset with rows", r'''
K0 = A([[[[1, 0], [3, 0]]]], device="cuda")
ws = tc._C.apa_int4_workspace(K0, 0)
K1 = A([[[[2, 0], [3, 0]]]], device="cuda")
ws.reset()
qp, vp = A([[[[1, 0]]]], device="cuda"), A([[[[1], [0]]]], device="cuda")
rec["valid_rows_before"] = int(ws.valid_rows)
call(lambda: list(tc._C._apa_int4_profile_stages(qp, K1, vp, 1.0, 0.0, False, 1, 1, 1, ws)))
''' + _PROFILE_NEXT, note="a reset workspace (K changed from K0 to K1) profiled with one query row, all CUDA, warmup 1, "
                          "repeats 1, append_rows 1: every pack range of the call, valid_rows after, then the next call")
row("r3_01c_partial_profile_with_rows", "profiler", "R-HH1 partial workspace with rows", r'''
K0 = A([[[[1, 0]]]], device="cuda")
ws = tc._C.apa_int4_workspace(K0, 3)
K1 = A([[[[2, 0], [3, 0], [5, 0]]]], device="cuda")
qp, vp = A([[[[1, 0]]]], device="cuda"), A([[[[1], [0], [2]]]], device="cuda")
rec["valid_rows_before"] = int(ws.valid_rows)
call(lambda: list(tc._C._apa_int4_profile_stages(qp, K1, vp, 1.0, 0.0, False, 0, 2, 1, ws)))
rec["valid_rows_after"] = int(ws.valid_rows)
''', note="a workspace valid to row 1 (capacity 3) profiled with S=3, append_rows=1, warmup 0, repeats 2: entry "
          "valid_rows 1 is below S - append_rows = 2")
row("r3_01d_uptodate_profile", "profiler", "R-HH1 up-to-date control", r'''
K0 = A([[[[1, 0], [3, 0]]]], device="cuda")
ws = tc._C.apa_int4_workspace(K0, 0)
q, v = A([[[[1, 0]]]], device="cuda"), A([[[[1], [0]]]], device="cuda")
rec["valid_rows_before"] = int(ws.valid_rows)
call(lambda: list(tc._C._apa_int4_profile_stages(q, K0, v, 1.0, 0.0, False, 1, 2, 1, ws)))
rec["valid_rows_after"] = int(ws.valid_rows)
rec["stage_ms"] = rec["call"].get("result")
''', note="an up-to-date workspace (valid_rows = S = 2) profiled as before: warmup 1, repeats 2, append_rows 1, all CUDA")
row("r3_01e_uptodate_zero_row_profile", "profiler", "R-HH1 up-to-date zero-row control", r'''
K0 = A([[[[1, 0], [3, 0]]]], device="cuda")
ws = tc._C.apa_int4_workspace(K0, 0)
q, k, v = A(np.zeros((1, 1, 0, 2))), A([[[[1, 0], [3, 0]]]]), A([[[[1], [0]]]])
rec["valid_rows_before"] = int(ws.valid_rows)
call(lambda: list(tc._C._apa_int4_profile_stages(q, k, v, 1.0, 0.0, False, 0, 1, 1, ws)))
rec["valid_rows_after"] = int(ws.valid_rows)
rec["stage_ms"] = rec["call"].get("result")
''', note="an up-to-date workspace (valid_rows 2) and an all-host zero-row profile, append_rows 1")
row("r3_01f_r2_02_input", "profiler", "R-HH1 R2-02 control", r'''
Kc = A([[[[1, 0]]]], device="cuda")
ws = tc._C.apa_int4_workspace(Kc, 2)
q, k, v = A(np.zeros((1, 1, 0, 2))), A([[[[2, 0], [3, 0]]]]), A([[[[1], [0]]]])
rec["valid_rows_before"] = int(ws.valid_rows)
call(lambda: list(tc._C._apa_int4_profile_stages(q, k, v, 1.0, 0.0, False, 0, 1, 1, ws)))
rec["valid_rows_after"] = int(ws.valid_rows)
rec["stage_ms"] = rec["call"].get("result")
''', note="R2-02's input (valid_rows 1, capacity 2, all-host zero rows, append_rows 1): entry 1 = S - append_rows")

_LEAVES = r'''
def snapshot(**kw):
    return {k: G(t) for k, t in kw.items()}
'''
row("r3_02_thaw_frozen_parent", "backward", "R3-02", _LEAVES + r'''
x = leaf()
p = x.reshape([1])
a0 = leaf()
y = root(a0, p)
p.requires_grad = False
rec["first"] = run_bw(y)
rec["after_first"] = snapshot(x=x, a0=a0, p=p)
a = leaf()
z = root(a, p, False)
p.requires_grad = True
rec["before_second"] = snapshot(x=x, a0=a0, p=p, a=a)
rec["second"] = run_bw(z)
rec["after_second"] = snapshot(x=x, a0=a0, p=p, a=a)
''', note="R3-02 case 1: p = x.reshape([1]); a VJP over [a0, p] returning (dy, dy); p frozen; backward (p.grad [1]); a "
          "new VJP over [a, p] attached while p is frozen returning (dy, None); p re-enabled; backward")
row("r3_02_consumed_vjp_inactive_edge", "backward", "R3-02", _LEAVES + r'''
x = leaf()
p = tc.attach_vjp(leaf(False), [x], lambda d, m: (d,), name="old")
rec["consume"] = run_bw(p)
p.requires_grad = False
a = leaf()
z = root(a, p, False)
p.requires_grad = True
rec["before_second"] = snapshot(x=x, a=a, p=p)
rec["second"] = run_bw(z)
rec["after_second"] = snapshot(x=x, a=a, p=p)
''', note="R3-02 case 2: p is an attach_vjp output whose callback was consumed by p.backward(); p frozen; a VJP over "
          "[a, p] returning (dy, None) attached; p re-enabled; backward")
row("r3_02c_op_edge_frozen_at_forward", "backward", "R-HH2 op edge", _LEAVES + r'''
x = A([1.0], device="cuda", rg=True)
p = x.reshape([1])
p.requires_grad = False
b = A([2.0], device="cuda", rg=True)
y = p * b
p.requires_grad = True
rec["before"] = snapshot(x=x, b=b, p=p)
rec["second"] = run_bw(y)
rec["after"] = snapshot(x=x, b=b, p=p)
''', note="an op edge (mul, CUDA-labelled under the stand-in) built while its parent p = x.reshape([1]) is frozen, p "
          "re-enabled before backward")
row("r3_02d_active_edge_control", "backward", "R-HH2 control", _LEAVES + r'''
x = leaf()
p = x.reshape([1])
a = leaf()
z = root(a, p)
rec["second"] = run_bw(z)
rec["after"] = snapshot(x=x, a=a, p=p)
''', note="control: an edge active at attachment, parent trainable throughout: x receives the gradient")
row("r3_02e_frozen_after_attach_control", "backward", "R-HH2 control", _LEAVES + r'''
x = leaf()
p = x.reshape([1])
a = leaf()
z = root(a, p)
p.requires_grad = False
rec["second"] = run_bw(z)
rec["after"] = snapshot(x=x, a=a, p=p)
''', note="control: an edge active at attachment, parent frozen before backward (as Build G)")
row("r3_02f_op_edge_active_control", "backward", "R-HH2 control", _LEAVES + r'''
x = A([1.0], device="cuda", rg=True)
p = x.reshape([1])
b = A([2.0], device="cuda", rg=True)
y = p * b
rec["second"] = run_bw(y)
rec["after"] = snapshot(x=x, b=b, p=p)
''', note="control: an active op edge (mul, CUDA-labelled): x receives a gradient through p")

_XENT = {
    "a1_xent_2x0_host_onehot_fp32": ("(2, 0)", "float32", "(2, 0)", "float32", "A1-2 class: REV3's GHH3 row (FP32)"),
    "a1_xent_2x0_host_onehot_fp16": ("(2, 0)", "float16", "(2, 0)", "float16", "A1-2 class: REV3's GHH3 row (FP16)"),
    "a1_xent_rank1_empty": ("(0,)", "float32", "(0,)", "float32", "A1-2 class: rank-1 empty logits, empty host onehot"),
    "a1_xent_2x1_onehot_1x0": ("(2, 1)", "float32", "(1, 0)", "float32", "A1-2 class: broadcast [2,1] x [1,0] -> [2,0]"),
    "a1_xent_0x3_host_onehot": ("(0, 3)", "float32", "(0, 3)", "float32", "control: G already refuses with no work"),
    "a1_xent_2x3_onehot_2x0_broadcast_error": ("(2, 3)", "float32", "(2, 0)", "float32",
                                               "control: broadcast error, G's outcome kept"),
    "a1_xent_dtype_mismatch": ("(2, 0)", "float32", "(2, 0)", "float16", "control: dtype error, G's outcome kept"),
    "a1_xent_rank0_logits": ("()", "float32", "(0,)", "float32", "control: rank-0 logits, G's outcome kept"),
    "a1_xent_nonempty_host_onehot": ("(2, 3)", "float32", "(2, 3)", "float32",
                                     "control: F2's deferred 'ew_binary: a' refusal kept"),
    "a1_xent_all_cuda_2x0": ("(2, 0)", "float32", "(2, 0)", "float32", "control: all CUDA, served as G"),
}
for _n, (_ls, _ld, _os, _od, _note) in _XENT.items():
    _dev = "cuda" if _n == "a1_xent_all_cuda_2x0" else "cpu"
    row(_n, "xent", "A1-2" if "control" not in _note else "A1-2 control", f'''
lg = tc._C._core_to(A(np.ones({_ls}) if {_ls} != () else 1.0, "{_ld}"), "cuda")
oh = A(np.ones({_os}) if {_os} != () else 1.0, "{_od}")
oh = tc._C._core_to(oh, "cuda") if "{_dev}" == "cuda" else oh
call(lambda: tc._C.cross_entropy(lg, oh))
''', note=f"CUDA logits {_ls} {_ld}, {'CUDA' if _dev == 'cuda' else 'host'} onehot {_os} {_od}: {_note}")


def run_rows(pkg, rows, names, prelude, seq_so):
    eng3, eng5, _fake = probe.build_shims()
    os.makedirs(probe.SCRATCH + "_tmp", exist_ok=True)
    out = {}
    for n in names:
        r = rows[n]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", TC_APA_SP="1", LD_PRELOAD=f"{eng3}:{eng5}:{seq_so}",
                   PYTHONDONTWRITEBYTECODE="1", TMPDIR=os.environ.get("TMPDIR", probe.SCRATCH + "_tmp"), **r["env"])
        p = subprocess.run([sys.executable, "-B", "-P", "-c", prelude + r["code"] + "\nprint('ROW ' + json.dumps(rec))",
                            pkg, n], env=env, capture_output=True, text=True, timeout=600, cwd=probe.SCRATCH + "_tmp")
        if os.environ.get("ENG8H_STDERR_LOG"):
            with open(os.environ["ENG8H_STDERR_LOG"], "a") as f:
                f.write(f"=== row {n}\n" + p.stderr)
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("ROW ")]
        rec = json.loads(lines[-1][4:]) if lines else {"row": n, "child_exit": p.returncode,
                                                         "stderr_tail": p.stderr[-1500:]}
        rec = f2.shorten(rec)
        rec.update(group=r["group"], finding=r["finding"], env=r["env"], note=r["note"],
                   stderr_markers=sorted({ln.strip() for ln in p.stderr.splitlines() if "ENG8H_MUTANT_LINE" in ln}))
        out[n] = rec
    return out


def main():
    pkg, dest = os.path.abspath(sys.argv[1]), sys.argv[2]
    which = sys.argv[sys.argv.index("--set") + 1] if "--set" in sys.argv else "f3"
    rows = f2.ROWS if which == "f2" else ROWS
    names = list(rows)
    if "--rows" in sys.argv:
        names = sys.argv[sys.argv.index("--rows") + 1].split(",")
    seq_so, patched = build_seq_shim()
    res = {"package_parent": pkg, "row_set": which, "seq_shim": seq_so, "seq_patched_functions": patched,
           "rows": run_rows(pkg, rows, names, PRELUDE, seq_so)}
    try:
        res["package"] = json.load(open(os.path.join(pkg, "ENG8H_PKG.json")))
    except OSError:
        pass
    with open(dest, "w") as f:
        json.dump(res, f, indent=1)
    for n, r in res["rows"].items():
        c = r.get("call", {})
        print(n, c.get("outcome"), (c.get("message") or "")[:90], c.get("pack_ranges"), r.get("child_exit", ""),
              {k: r[k] for k in r if k.startswith(("valid_rows", "next_valid", "second", "after", "first"))})


if __name__ == "__main__":
    main()
