"""ENG8H-F4 CPU rows (GHI0 reproductions of R4-01 and R4-02; GHI1's cross_entropy rows): one child interpreter per
row, GPU hidden (99), ENG3's and ENG5's counters preloaded over a sequence-logging copy of the runtime stand-in, plus a
host malloc logger that counts requests of 1 GiB or more (the R4-01 allocation, observed).

Usage (worktree root): python3 -B -P scripts/eng8hf4_rows.py <package parent> <out.json> [--rows a,b] [--group g]
       [--env K=V]

The stand-in copy: tensor_cuda/tests/support/eng8h_fakert.c (read-only) copied to /tmp/eng8hf4_shim/ with
scripts/eng8hf2_rows.py's one logging line at the top of every cuda* / cublas* function body (the patch is written to
artifacts/eng8h_f4/copied/eng8hf4_seqfake.c.diff). The malloc logger (/tmp/eng8hf4_shim/eng8hf4_bigmalloc.so) forwards
every request to glibc's __libc_malloc and records the count and the largest size of requests >= 2**30 bytes.

Prior art: LD_PRELOAD interposition and call tracing (ltrace-style; ENG3/ENG5 counters and the ENG8 stand-in, this
repo); malloc interposition through __libc_malloc (glibc's documented replacement hooks; unverified -- lead to check
"glibc replacing malloc __libc_malloc"). Ours: the rows. No other prior art known to me.
"""
import json
import os
import re
import subprocess
import sys

os.environ["ENG8H_SCRATCH"] = "/tmp/eng8hf4"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eng8h_probe as probe  # noqa: E402
import eng8hf2_rows as f2  # noqa: E402

FAKE_SRC = os.path.join(ROOT, "tensor_cuda", "tests", "support", "eng8h_fakert.c")
SEQ_C = os.path.join(probe.SHIM_DIR, "eng8hf4_seqfake.c")
SEQ_SO = os.path.join(probe.SHIM_DIR, "eng8hf4_seqfake.so")
BIG_C = os.path.join(probe.SHIM_DIR, "eng8hf4_bigmalloc.c")
BIG_SO = os.path.join(probe.SHIM_DIR, "eng8hf4_bigmalloc.so")
BIG_SRC = r'''
#include <stddef.h>
extern void* __libc_malloc(size_t);
static unsigned long g_big_n;
static unsigned long g_big_max;
void* malloc(size_t n) {
  if (n >= ((size_t)1 << 30)) { g_big_n++; if (n > g_big_max) g_big_max = n; }
  return __libc_malloc(n);
}
unsigned long eng8hf4_big_malloc_n(void) { return g_big_n; }
unsigned long eng8hf4_big_malloc_max(void) { return g_big_max; }
'''
COPIED = os.path.join(ROOT, "artifacts/eng8h_f4/copied")
REFUSAL = "ew_binary: a must be a CUDA tensor (got host storage)"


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
    patched = body[:inc] + "#include <stdint.h>\n" + f2.SEQ_HEADER + body[inc + len("#include <stdint.h>"):]
    os.makedirs(probe.SHIM_DIR, exist_ok=True)
    with open(SEQ_C, "w") as f:
        f.write(patched)
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I" + probe.CUDA_INC, "-o", SEQ_SO, SEQ_C], check=True,
                   timeout=120)
    with open(BIG_C, "w") as f:
        f.write(BIG_SRC)
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-o", BIG_SO, BIG_C], check=True, timeout=120)
    os.makedirs(COPIED, exist_ok=True)
    d = subprocess.run(["diff", "-u", FAKE_SRC, SEQ_C], capture_output=True, text=True)
    with open(os.path.join(COPIED, "eng8hf4_seqfake.c.diff"), "w") as f:
        f.write(d.stdout)
    return SEQ_SO, n


PRELUDE = f2.PRELUDE + r'''
L.eng8hf4_big_malloc_n.restype = ctypes.c_ulong
L.eng8hf4_big_malloc_max.restype = ctypes.c_ulong
_f2_call = call
def call(fn, key="call", watch=()):
    b0 = L.eng8hf4_big_malloc_n()
    _f2_call(fn, key, watch)
    rec[key]["big_mallocs"] = L.eng8hf4_big_malloc_n() - b0
    rec[key]["big_malloc_max_bytes"] = L.eng8hf4_big_malloc_max()
def T(shape, dtype, device):
    if shape == "absurd":
        t = A(np.zeros((0,))).reshape([2 ** 60, 0])
    elif shape == ():
        t = A(1.0)
    elif dtype in ("float32", "float16", "bfloat16"):
        t = A(np.ones(shape))
    else:
        t = tc._C.tensor(np.ones(shape).astype(dtype), "cpu", False)
    t = t if dtype in ("float32", "int64", "int32") else t.astype(dtype)
    return tc._C._core_to(t, "cuda") if device == "cuda" else t
'''

ROWS = {}


def row(name, group, finding, code, env=None, note=""):
    ROWS[name] = dict(group=group, finding=finding, code=code, env=env or {}, note=note)


def xent(name, group, finding, lg, oh, note, env=None):
    (ls, ld, lv), (os_, od, ov) = lg, oh
    row(name, group, finding, f'''
lg = T({ls!r}, "{ld}", "{lv}")
oh = T({os_!r}, "{od}", "{ov}")
call(lambda: tc._C.cross_entropy(lg, oh))
''', env=env, note=f"logits {ls} {ld} {lv}, onehot {os_} {od} {ov}: {note}")


F32, F16 = "float32", "float16"
# R4-01 (GHI0) and the class rows (GHI1): CUDA logits, host onehot.
xent("c01_2x0_2x0_fp32", "class", "R-HI1", ((2, 0), F32, "cuda"), ((2, 0), F32, "cpu"), "empty, compatible (REV3 row)")
xent("c02_2x0_2x0_fp16", "class", "R-HI1", ((2, 0), F16, "cuda"), ((2, 0), F16, "cpu"), "empty, compatible, FP16")
xent("c03_2x1_1x0_fp32", "class", "R-HI1", ((2, 1), F32, "cuda"), ((1, 0), F32, "cpu"), "empty, broadcast to [2,0]")
xent("c04_0_0_fp32", "class", "R-HI1", ((0,), F32, "cuda"), ((0,), F32, "cpu"), "rank-1 empty")
xent("c05_0x3_0x3_fp32", "class", "R-HI1", ((0, 3), F32, "cuda"), ((0, 3), F32, "cpu"), "zero logits prefix, empty")
xent("c06_absurd_view_fp32", "class", "R-HI1 R4-01", ((1, 0), F32, "cuda"), ("absurd", F32, "cpu"),
     "R4-01's absurd view: empty host [0] reshaped to [2**60, 0]")
xent("c07_absurd_view_fp16", "class", "R-HI1 R4-01", ((1, 0), F16, "cuda"), ("absurd", F16, "cpu"),
     "R4-01's absurd view, FP16")
xent("c08_2x3_2x3_fp32", "class", "R-HI1", ((2, 3), F32, "cuda"), ((2, 3), F32, "cpu"), "non-empty (F2's refusal)")
xent("c09_2x3_2x3_fp16", "class", "R-HI1", ((2, 3), F16, "cuda"), ((2, 3), F16, "cpu"), "non-empty, FP16")
xent("c10_2x3_2x0_fp32", "class", "R-HI1", ((2, 3), F32, "cuda"), ((2, 0), F32, "cpu"),
     "empty, broadcast-incompatible (B's broadcast error came after six launches)")
xent("c11_2x0_2x0_dtype_mismatch", "class", "R-HI1", ((2, 0), F32, "cuda"), ((2, 0), F16, "cpu"),
     "empty, dtype mismatch")
xent("c12_0x3_1x3_fp32", "class", "R-HI1", ((0, 3), F32, "cuda"), ((1, 3), F32, "cpu"),
     "zero logits prefix, non-empty onehot broadcast to [0,3]")
xent("c13_1x3_0x3_fp32", "class", "R-HI1", ((1, 3), F32, "cuda"), ((0, 3), F32, "cpu"),
     "empty onehot, prefix broadcast to [0,3]")
xent("c14_2x3_1x3_fp32", "class", "R-HI1", ((2, 3), F32, "cuda"), ((1, 3), F32, "cpu"), "non-empty, broadcast prefix")
xent("c15_2x1_2x3_fp32", "class", "R-HI1", ((2, 1), F32, "cuda"), ((2, 3), F32, "cpu"), "non-empty, broadcast last")
xent("c16_1x0_2x0_fp16", "class", "R-HI1", ((1, 0), F16, "cuda"), ((2, 0), F16, "cpu"), "empty, broadcast prefix, FP16")
# Logits' own zero-CUDA validation first.
xent("v01_rank0_logits_empty_onehot", "logits_first", "R-HI1 logits first", ((), F32, "cuda"), ((0,), F32, "cpu"),
     "rank-0 logits")
xent("v02_rank0_logits_nonempty_onehot", "logits_first", "R-HI1 logits first", ((), F32, "cuda"), ((3,), F32, "cpu"),
     "rank-0 logits, non-empty onehot")
xent("v03_int64_logits", "logits_first", "R-HI1 logits first", ((2, 3), "int64", "cuda"), ((2, 3), F32, "cpu"),
     "int64 logits")
xent("v04_int64_logits_empty_onehot", "logits_first", "R-HI1 logits first", ((2, 3), "int64", "cuda"),
     ((2, 0), F32, "cpu"), "int64 logits, empty onehot")
xent("v05_0x3_2x4_broadcast_first", "logits_first", "R-HI1 B validation first", ((0, 3), F32, "cuda"),
     ((2, 4), F32, "cpu"), "zero logits prefix, incompatible onehot")
row("v06_logits_reduce_overflow", "logits_first", "R-HI1 logits first", r'''
lg = A(np.zeros((0,)), device="cuda").reshape([2305843009213693952, 0])
oh = A([[1.0]])
call(lambda: tc._C.cross_entropy(lg, oh))
''', note="F2's xent_reduce_overflow: reduce_max's output constructor raises first")
row("v07_logits_reduce_overflow_empty_onehot", "logits_first", "R-HI1 logits first", r'''
lg = A(np.zeros((0,)), device="cuda").reshape([2305843009213693952, 0])
oh = A(np.zeros((0,))).reshape([1, 0])
call(lambda: tc._C.cross_entropy(lg, oh))
''', note="as v06 with an empty host onehot")
# Non-class controls: equal H2.
xent("n01_cuda_2x3_2x3", "control", "R-HI1 control", ((2, 3), F32, "cuda"), ((2, 3), F32, "cuda"), "all CUDA")
xent("n02_cuda_2x0_2x0", "control", "R-HI1 control", ((2, 0), F32, "cuda"), ((2, 0), F32, "cuda"), "all CUDA, empty")
xent("n03_cuda_2x1_2x3", "control", "R-HI1 control", ((2, 1), F32, "cuda"), ((2, 3), F32, "cuda"), "all CUDA (R4-03)")
xent("n04_cuda_1x3_0x3", "control", "R-HI1 control", ((1, 3), F32, "cuda"), ((0, 3), F32, "cuda"), "all CUDA (R4-03)")
xent("n05_cuda_2x3_2x3_fp16", "control", "R-HI1 control", ((2, 3), F16, "cuda"), ((2, 3), F16, "cuda"), "all CUDA FP16")
xent("n06_host_host_2x3", "control", "R-HI1 control", ((2, 3), F32, "cpu"), ((2, 3), F32, "cpu"), "all host")
xent("n07_host_logits_cuda_onehot", "control", "R-HI1 control", ((2, 3), F32, "cpu"), ((2, 3), F32, "cuda"),
     "host logits")
xent("n08_host_host_2x0", "control", "R-HI1 control", ((2, 0), F32, "cpu"), ((2, 0), F32, "cpu"), "all host, empty")
xent("n09_cuda_dtype_mismatch", "control", "R-HI1 control", ((2, 3), F32, "cuda"), ((2, 3), F16, "cuda"),
     "all CUDA, dtype mismatch")
xent("n10_host_logits_cuda_onehot_2x0", "control", "R-HI1 control", ((2, 0), F32, "cpu"), ((2, 0), F32, "cuda"),
     "host logits, empty")
xent("n11_cuda_0x3_2x4", "control", "R-HI1 control", ((0, 3), F32, "cuda"), ((2, 4), F32, "cuda"),
     "all CUDA, broadcast error")
# R4-02 (GHI0): the reproduction build's injected bad_alloc in A1-2's probe.
xent("r4_02_injected_probe_bad_alloc", "repro", "R4-02", ((2, 0), F32, "cuda"), ((2, 0), F32, "cpu"),
     "REV3's [2,0] row with the probe's allocation failing (ENG8HF4_REPRO_BAD_ALLOC=1, reproduction build only)",
     env={"ENG8HF4_REPRO_BAD_ALLOC": "1"})


def run_rows(pkg, names, seq_so, extra_env):
    eng3, eng5, _fake = probe.build_shims()
    os.makedirs(probe.SCRATCH + "_tmp", exist_ok=True)
    out = {}
    for n in names:
        r = ROWS[n]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="99", TC_APA_SP="1",
                   LD_PRELOAD=f"{BIG_SO}:{eng3}:{eng5}:{seq_so}", PYTHONDONTWRITEBYTECODE="1",
                   TMPDIR=os.environ.get("TMPDIR", probe.SCRATCH + "_tmp"), **r["env"], **extra_env)
        p = subprocess.run([sys.executable, "-B", "-P", "-c", PRELUDE + r["code"] + "\nprint('ROW ' + json.dumps(rec))",
                            pkg, n], env=env, capture_output=True, text=True, timeout=600, cwd=probe.SCRATCH + "_tmp")
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("ROW ")]
        rec = json.loads(lines[-1][4:]) if lines else {"row": n, "child_exit": p.returncode,
                                                         "stderr_tail": p.stderr[-1500:]}
        rec = f2.shorten(rec)
        rec.update(group=r["group"], finding=r["finding"], env={**r["env"], **extra_env}, note=r["note"],
                   stderr_markers=sorted({ln.strip() for ln in p.stderr.splitlines() if "ENG8H_MUTANT_LINE" in ln}))
        out[n] = rec
    return out


def main():
    pkg, dest = os.path.abspath(sys.argv[1]), sys.argv[2]
    names = [n for n in ROWS if ROWS[n]["group"] != "repro"]
    if "--rows" in sys.argv:
        names = sys.argv[sys.argv.index("--rows") + 1].split(",")
    if "--group" in sys.argv:
        g = sys.argv[sys.argv.index("--group") + 1]
        names = [n for n in ROWS if ROWS[n]["group"] == g]
    extra = dict(kv.split("=", 1) for i, kv in enumerate(sys.argv) if i and sys.argv[i - 1] == "--env")
    if os.path.exists(dest):
        raise SystemExit(f"{dest} exists")
    seq_so, patched = build_seq_shim()
    res = {"package_parent": pkg, "seq_shim": seq_so, "seq_patched_functions": patched, "bigmalloc_shim": BIG_SO,
           "rows": run_rows(pkg, names, seq_so, extra)}
    try:
        res["package"] = json.load(open(os.path.join(pkg, "ENG8H_PKG.json")))
    except OSError:
        pass
    with open(dest, "w") as f:
        json.dump(res, f, indent=1)
    for n, r in res["rows"].items():
        c = r.get("call", {})
        work = [s for s in c.get("sequence", []) if not s.startswith(("cudaMalloc", "cudaDeviceGetDefaultMemPool",
                                                                       "cudaMemPoolSetAttribute"))]
        print(f"{n:40s} {c.get('outcome')} {c.get('exc_type', '')} {(c.get('message') or '')[:70]!r} work={work} "
              f"big={c.get('big_mallocs')} {r.get('child_exit', '')}")


if __name__ == "__main__":
    main()
