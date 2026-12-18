"""ENG8-H CPU probe, copied from artifacts/eng8_s0/scripts/eng5_probe.py (ENG5's scripts/eng5_probe.py) with the changes
listed in artifacts/eng8h/COPIED_SCRIPTS.json: call catalogued entries in a child interpreter with ENG3's runtime
counter and ENG5's cuBLAS/remaining-runtime counter preloaded, and record per call its outcome and per-function CUDA
call counts.

Usage (worktree root, GPU hidden):
  python3 -B -P scripts/eng8h_probe.py <package parent dir> <out.json> --lane hidden|standin
      [--modes host,empty,emptylast,operand,mixed,followup,cuda] [--only key,key]

Lanes: hidden = the counters only (CUDA_VISIBLE_DEVICES=99); gpu = the counters only with CUDA_VISIBLE_DEVICES as
inherited, used only by the staged GH5 line inside a forge-gpu-run lease on Build E (scripts/eng8h_gpu_step.py); standin = the counters stacked on the host-memory runtime
stand-in tensor_cuda/tests/support/eng8h_fakert.c (CUDA-labelled tensors are host memory; launches and cuBLAS calls are
recorded, not executed). Modes: host = every operand on the host; empty / emptylast = every operand's first / last
extent 0 (hidden: host; standin: CUDA-labelled); operand = ENG5-F1's emptyop:<i> / emptyoplast:<i> (only operand i
emptied; standin: operand i on the host, the others CUDA-labelled); mixed = mixed:<i> per operand (standin: operand i
host, the others CUDA-labelled); followup = followup:<i>, mixed:<i> then the same entry with every operand
CUDA-labelled in the same child, with the row's push/pop call-configuration balance; cuda = every operand CUDA-labelled.
The counted window starts after the last operand is made. In the standin lane every CUDA-labelled operand's device,
revision and bytes sha256 are recorded at creation and after the call (GH4).

The parent never imports the engine. ENG8H_STDERR_LOG, when set, receives every child's stderr (mutant markers). A child that dies is restarted after the entry it died in ("child_died").

Prior art: LD_PRELOAD interposition counting (ENG3's counter, this repo); subprocess isolation per run (PSF); ENG5-F1's
empty modes (this repo). No other prior art known to me.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUPPORT = os.path.join(ROOT, "tensor_cuda", "tests", "support")
SUPPORT_E5 = os.path.join(ROOT, "artifacts", "eng8_s0", "support")
SCRATCH = os.environ.get("ENG8H_SCRATCH", "/tmp/eng8h")
SHIM_DIR = SCRATCH + "_shim"
CUDA_INC = "/usr/local/cuda-12.6/include"


def build_shims():
    os.makedirs(SHIM_DIR, exist_ok=True)
    eng3 = os.path.join(SHIM_DIR, "cudart_count.so")
    eng5 = os.path.join(SHIM_DIR, "eng5_count.so")
    fake = os.path.join(SHIM_DIR, "eng8h_fakert.so")
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-mgeneral-regs-only", "-o", eng3,
                    os.path.join(SUPPORT, "cudart_count.c"), "-ldl"], check=True, timeout=120)
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-DENG5_WITH_ENG3_COUNTER", "-I" + CUDA_INC,
                    "-o", eng5, os.path.join(SUPPORT_E5, "eng5_cuda_shim.c"), "-ldl"], check=True, timeout=120)
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-I" + CUDA_INC, "-o", fake,
                    os.path.join(SUPPORT, "eng8h_fakert.c")], check=True, timeout=120)
    return eng3, eng5, fake

CHILD = r'''
import ctypes, hashlib, json, sys
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import numpy as np
import tensor_cuda as tc
import eng8h_catalogue as cat
L = ctypes.CDLL(None)
L.eng3_cudart_calls.restype = ctypes.c_ulong
L.eng3_cudart_count.restype = ctypes.c_ulong
L.eng3_cudart_name.restype = ctypes.c_char_p
L.eng5_extra_calls.restype = ctypes.c_ulong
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
def total():
    return L.eng3_cudart_calls() + L.eng5_extra_calls()
NP = {"float32": np.float32, "float16": np.float16, "int64": np.int64, "uint8": np.uint8, "bool": np.bool_}
def host_array(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    if dtype == "bfloat16":
        return tc._C.tensor(rng.standard_normal(shape).astype(np.float32), "cpu", False).astype("bfloat16")
    if dtype in ("int64", "uint8"):
        a = rng.integers(0, 2, size=shape).astype(NP[dtype])
    elif dtype == "bool":
        a = rng.integers(0, 2, size=shape).astype(np.bool_)
    else:
        a = rng.standard_normal(shape).astype(NP[dtype])
    return tc._C.tensor(np.ascontiguousarray(a), "cpu", False)
def host_bytes(t):
    h = tc._C._core_to(t, "cpu") if t.device != "cpu" else t
    a = h.astype("float32").numpy() if h.dtype == "bfloat16" else h.numpy()
    return np.ascontiguousarray(a)
def state(t):
    a = host_bytes(t)
    flat = a.reshape(-1).astype(np.float64)
    return {"device": t.device, "revision": int(t.revision), "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
            "numel": int(a.size), "nonzero": int(np.count_nonzero(flat)),
            "nonconstant": bool(a.size > 1 and np.unique(flat).size > 1)}
def summary(r, depth=0):
    if isinstance(r, tc.Tensor):
        s = {"shape": list(r.shape), "dtype": r.dtype, "device": r.device}
        try:
            s["sha256"] = hashlib.sha256(host_bytes(r).tobytes()).hexdigest()
        except BaseException as ex:
            s["sha256_error"] = type(ex).__name__ + ": " + str(ex)[:200]
        return s
    if isinstance(r, (tuple, list)) and depth < 3:
        return [summary(x, depth + 1) for x in r]
    return {"type": type(r).__name__}
lane, mode, keys = sys.argv[3], sys.argv[4], sys.argv[5].split(",")
def device_cuda(i, m):
    if lane == "hidden" or m == "host":
        return False
    if m in ("empty", "emptylast", "cuda"):
        return True
    if m.startswith(("emptyop:", "emptyoplast:", "mixed:")):
        return i != int(m.split(":")[1])
    raise SystemExit("unknown mode " + m)
def one(key, m):
    row = cat.ROWS[key]
    seed, made, pre, win = [20261214], [], {}, {}
    def f(name, shape, dtype):
        shape = list(shape)
        i = len(made)
        if m == "empty" and shape:
            shape[0] = 0
        if m == "emptylast" and shape:
            shape[-1] = 0
        if m.startswith("emptyop:") and shape and i == int(m.split(":")[1]):
            shape[0] = 0
        if m.startswith("emptyoplast:") and shape and i == int(m.split(":")[1]):
            shape[-1] = 0
        seed[0] += 1
        t = host_array(tuple(shape), dtype, seed[0])
        if device_cuda(i, m):
            t = tc._C._core_to(t, "cuda")
            if lane in ("standin", "gpu"):
                pre[name] = state(t)
        made.append((name, t))
        win["before"], win["b0"] = snap(), total()
        return t
    out = {"key": key, "mode": m, "lane": lane}
    win["before"], win["b0"] = snap(), total()
    try:
        r = row["call"](f)
        b1 = total(); after = snap()
        out["outcome"] = "ok"
        out["result"] = summary(r)
    except BaseException as ex:
        b1 = total(); after = snap()
        out["outcome"] = "raised"
        out["exc_type"] = type(ex).__name__
        out["message"] = str(ex)[:600]
    before = win["before"]
    out["cuda_calls"] = b1 - win["b0"]
    out["operand_calls"] = len(made)
    out["operand_devices"] = [t.device for _, t in made]
    out["cuda_calls_by_function"] = {k: after.get(k, 0) - before.get(k, 0) for k in after
                                     if after.get(k, 0) != before.get(k, 0)}
    if lane in ("standin", "gpu"):
        out["operands_before"] = pre
        out["operands_after"] = {name: state(t) for name, t in made if t.device != "cpu"}
    return out
for key in keys:
    print(json.dumps({"key": key, "start": True}), flush=True)
    if mode.startswith("followup:"):
        s0 = snap()
        a = one(key, "mixed:" + mode.split(":")[1])
        b = one(key, "cuda")
        s = snap()
        b["mode"] = mode
        b["first"] = {k: a.get(k) for k in ("outcome", "exc_type", "message", "cuda_calls_by_function")}
        b["push_minus_pop_row"] = ((s.get("__cudaPushCallConfiguration", 0) - s0.get("__cudaPushCallConfiguration", 0)) -
                                   (s.get("__cudaPopCallConfiguration", 0) - s0.get("__cudaPopCallConfiguration", 0)))
        print(json.dumps(b), flush=True)
    else:
        print(json.dumps(one(key, mode)), flush=True)
'''


def run(pkg_parent, keys, mode, lane, shims):
    eng3, eng5, fake = shims
    pre = eng3 + ":" + eng5 + (":" + fake if lane == "standin" else "")
    env = dict(os.environ, TC_APA_SP="1", LD_PRELOAD=pre, PYTHONDONTWRITEBYTECODE="1",
               TMPDIR=os.environ.get("TMPDIR", SCRATCH + "_tmp"))
    if lane != "gpu":
        env["CUDA_VISIBLE_DEVICES"] = "99"
    rows, todo = [], list(keys)
    while todo:
        p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, pkg_parent, os.path.join(ROOT, "scripts"), lane,
                            mode, ",".join(todo)], env=env, capture_output=True, text=True, timeout=1500,
                           cwd=SCRATCH + "_tmp")
        if os.environ.get("ENG8H_STDERR_LOG"):
            with open(os.environ["ENG8H_STDERR_LOG"], "a") as f:
                f.write(p.stderr)
        done, started = set(), None
        for line in p.stdout.splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("start"):
                started = d["key"]
            else:
                rows.append(d)
                done.add(d["key"])
                started = None
        if started is not None:
            rows.append({"key": started, "mode": mode, "lane": lane, "outcome": "child_died",
                         "returncode": p.returncode, "stderr_tail": p.stderr[-600:]})
            done.add(started)
        elif p.returncode != 0:
            raise SystemExit(f"child failed outside an entry rc={p.returncode}: {p.stderr[-2000:]}")
        todo = [k for k in todo if k not in done]
    return rows


def main():
    pkg_parent, out = os.path.abspath(sys.argv[1]), sys.argv[2]
    lane = sys.argv[sys.argv.index("--lane") + 1]
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import eng8h_catalogue as cat
    modes = sys.argv[sys.argv.index("--modes") + 1].split(",") if "--modes" in sys.argv else ["host"]
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    os.makedirs(SCRATCH + "_tmp", exist_ok=True)
    shims = build_shims()
    res = {"package_parent": pkg_parent, "lane": lane,
           "env": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>") if lane == "gpu" else "99"},
           "rows": []}
    keys = [k for k, r in cat.ROWS.items() if r["call"] is not None and (only is None or k in only)]
    for mode in modes:
        if mode in ("operand", "mixed", "followup"):
            per = {}
            for k in keys:
                ms = cat.operand_modes(k) if mode == "operand" else [f"{mode}:{i}" for i in range(len(cat.ROWS[k]["ops"]))]
                for m in ms:
                    per.setdefault(m, []).append(k)
            for m in sorted(per):
                res["rows"] += run(pkg_parent, per[m], m, lane, shims)
        else:
            res["rows"] += run(pkg_parent, keys, mode, lane, shims)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print("rows", len(res["rows"]))


if __name__ == "__main__":
    main()
