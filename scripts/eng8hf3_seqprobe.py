"""ENG8H-F3 sequence probe (R-HH5; a copy of scripts/eng8hf2_seqprobe.py on scripts/eng8hf3_rows.py's shim, literals in artifacts/eng8h_f3/copied/eng8hf3_seqprobe.py.diff). ENG8H-F2 text: sequence probe (R-HG6): every catalogued entry (scripts/eng8h_catalogue.py) called in a child interpreter on
the sequence-logging stand-in (scripts/eng8hf2_rows.py's copy of tests/support/eng8h_fakert.c), GPU hidden (99),
recording the ordered CUDA runtime and cuBLAS calls of the counted window (after the last operand is made).

Usage (worktree root): python3 -B -P scripts/eng8hf2_seqprobe.py <package parent> <out.json> --modes cuda[,mixed]
    [--only key,key]

Modes: cuda = every operand CUDA-labelled; mixed = mixed:<i> per operand (operand i on the host, the others
CUDA-labelled), as scripts/eng8h_probe.py builds them (same seeds and shapes).

Prior art: as scripts/eng8hf2_rows.py (LD_PRELOAD call tracing, ENG3/ENG5/ENG8 instruments). No other prior art
known to me.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ["ENG8H_SCRATCH"] = "/tmp/eng8hf3"
import eng8h_probe as probe  # noqa: E402
import eng8hf3_rows as rows  # noqa: E402

CHILD = r'''
import ctypes, json, sys
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, sys.argv[2])
import numpy as np
import tensor_cuda as tc
import eng8h_catalogue as cat
L = ctypes.CDLL(None)
L.eng8hf2_seq_n.restype = ctypes.c_ulong
L.eng8hf2_seq_name.restype = ctypes.c_char_p
L.eng8hf2_seq_name.argtypes = [ctypes.c_ulong]
L.eng8hf2_seq_sym.restype = ctypes.c_char_p
L.eng8hf2_seq_sym.argtypes = [ctypes.c_ulong]
QUIET = {"cudaGetLastError", "cudaPeekAtLastError", "cudaGetDeviceCount", "cudaSetDevice"}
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
mode, keys = sys.argv[3], sys.argv[4].split(",")
def one(key, m):
    row = cat.ROWS[key]
    seed, made, win = [20261214], [], {}
    def f(name, shape, dtype):
        i = len(made)
        seed[0] += 1
        t = host_array(tuple(shape), dtype, seed[0])
        if m == "cuda" or (m.startswith("mixed:") and i != int(m.split(":")[1])):
            t = tc._C._core_to(t, "cuda")
        made.append((name, t))
        win["n0"] = L.eng8hf2_seq_n()
        return t
    out = {"key": key, "mode": m}
    win["n0"] = L.eng8hf2_seq_n()
    try:
        row["call"](f)
        out["outcome"] = "ok"
    except BaseException as ex:
        out["outcome"] = "raised"; out["exc_type"] = type(ex).__name__; out["message"] = str(ex)[:400]
    out["sequence"] = seq(win["n0"], L.eng8hf2_seq_n())
    out["operands"] = [n for n, _ in made]
    return out
for key in keys:
    print(json.dumps({"key": key, "start": True}), flush=True)
    print(json.dumps(one(key, mode)), flush=True)
'''


def run(pkg, keys, mode, seq_so):
    eng3, eng5, _ = probe.build_shims()
    env = dict(os.environ, TC_APA_SP="1", LD_PRELOAD=f"{eng3}:{eng5}:{seq_so}", PYTHONDONTWRITEBYTECODE="1",
               CUDA_VISIBLE_DEVICES="99", TMPDIR=os.environ.get("TMPDIR", probe.SCRATCH + "_tmp"))
    out, todo = [], list(keys)
    while todo:
        p = subprocess.run([sys.executable, "-B", "-P", "-c", CHILD, pkg, os.path.join(ROOT, "scripts"), mode,
                            ",".join(todo)], env=env, capture_output=True, text=True, timeout=1500,
                           cwd=probe.SCRATCH + "_tmp")
        done, started = set(), None
        for line in p.stdout.splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("start"):
                started = d["key"]
            else:
                out.append(rows.f2.shorten({"r": d})["r"])
                done.add(d["key"])
                started = None
        if started is not None:
            out.append({"key": started, "mode": mode, "outcome": "child_died", "returncode": p.returncode,
                        "stderr_tail": p.stderr[-600:]})
            done.add(started)
        elif p.returncode != 0:
            raise SystemExit(f"child failed outside an entry rc={p.returncode}: {p.stderr[-2000:]}")
        todo = [k for k in todo if k not in done]
    return out


def main():
    pkg, dest = os.path.abspath(sys.argv[1]), sys.argv[2]
    import eng8h_catalogue as cat
    modes = sys.argv[sys.argv.index("--modes") + 1].split(",")
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    os.makedirs(probe.SCRATCH + "_tmp", exist_ok=True)
    seq_so, _ = rows.build_seq_shim()
    keys = [k for k, r in cat.ROWS.items() if r["call"] is not None and (only is None or k in only)]
    res = {"package_parent": pkg, "rows": []}
    for mode in modes:
        if mode == "mixed":
            per = {}
            for k in keys:
                for i in range(len(cat.ROWS[k]["ops"])):
                    per.setdefault(f"mixed:{i}", []).append(k)
            for m in sorted(per):
                res["rows"] += run(pkg, per[m], m, seq_so)
        else:
            res["rows"] += run(pkg, keys, mode, seq_so)
    with open(dest, "w") as f:
        json.dump(res, f, indent=1)
    print("rows", len(res["rows"]))


if __name__ == "__main__":
    main()
