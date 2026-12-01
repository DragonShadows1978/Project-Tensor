"""ENG6 G1 probe: run every row of scripts/eng6_rows.py on one package, each row in its own child interpreter with
ENG3's CUDA runtime counter preloaded (tensor_cuda/tests/support/cudart_count.c), CUDA hidden.

  python3 -B -P scripts/eng6_probe.py <package parent dir> <out.json> [row ...]

The parent refuses unless CUDA_VISIBLE_DEVICES is set and empty (L58); children inherit it unchanged. A child that
dies on a signal (Build B's host divisions by zero) is recorded as outcome "signal" with the signal number.

Prior art: LD_PRELOAD + dlsym(RTLD_NEXT) call counting (ENG3's counter, this repo); process-per-case isolation.
"""
import hashlib
import json
import math
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIM_DIR = "/tmp/eng6_shim"
COUNTER = os.path.join(SHIM_DIR, "cudart_count.so")
SRC = os.path.join(ROOT, "tensor_cuda", "tests", "support", "cudart_count.c")


def module_sha(pkg_parent):
    """sha256 of the engine module under <pkg_parent>/tensor_cuda/."""
    d = os.path.join(pkg_parent, "tensor_cuda")
    so = [n for n in os.listdir(d) if n.startswith("_tensor_cuda") and n.endswith(".so")]
    if len(so) != 1:
        raise SystemExit(f"REFUSED: {d} holds {len(so)} engine modules")
    with open(os.path.join(d, so[0]), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def build_counter():
    os.makedirs(SHIM_DIR, exist_ok=True)
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-mgeneral-regs-only", "-o", COUNTER, SRC, "-ldl"],
                   check=True, timeout=120)
    return COUNTER


def child(pkg_parent, key):
    import ctypes
    sys.path.insert(0, pkg_parent)
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import numpy as np
    import tensor_cuda as tc
    import eng6_rows as rows
    L = ctypes.CDLL(None)
    L.eng3_cudart_calls.restype = ctypes.c_ulong
    row = rows.ROWS[key]
    H0 = rows.make_H(tc._C)
    made = []

    def H(*a, **k):
        t = H0(*a, **k)
        made.append(t)
        return t
    rec = {"key": key, "module": os.path.realpath(tc._C.__file__)}
    base = None

    def H_counted(*a, **k):
        nonlocal base
        t = H(*a, **k)
        base = L.eng3_cudart_calls()
        return t
    start = L.eng3_cudart_calls()
    try:
        r = row["call"](tc, H_counted)
        rec["outcome"] = "returned"
        if isinstance(r, (tuple, list)) and all(isinstance(x, int) for x in r):
            rec["value"] = list(r)
        elif isinstance(r, (tuple, list)):
            rec["result"] = [{"shape": list(x.shape), "dtype": x.dtype, "device": x.device} for x in r]
        else:
            rec["result"] = {"shape": list(r.shape), "dtype": r.dtype, "device": r.device}
            if r.device == "cpu" and r.dtype in ("float32", "float16"):
                raw = np.ascontiguousarray(r.numpy()).view(np.uint8).tobytes() if math.prod(r.shape) else b""
                rec["values"] = {"nbytes": len(raw), "all_zero": not any(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    except Exception as e:  # noqa: BLE001
        rec["outcome"] = "raised"
        rec["exc_type"] = type(e).__name__
        rec["message"] = str(e)
    end = L.eng3_cudart_calls()
    rec["cuda_calls"] = int(end - (base if base is not None else start))
    rec["cuda_calls_incl_operands"] = int(end - start)
    print("ENG6ROW " + json.dumps(rec), flush=True)


def run(pkg_parent, keys):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("REFUSED: CUDA_VISIBLE_DEVICES must be set and empty (L58)")
    counter = build_counter()
    env = dict(os.environ, LD_PRELOAD=counter, TMPDIR=os.environ.get("TMPDIR", "/tmp/eng6_tmp"))
    out = []
    for key in keys:
        try:
            p = subprocess.run([sys.executable, "-B", "-P", os.path.abspath(__file__), "--child", pkg_parent, key],
                               env=env, capture_output=True, text=True, timeout=300 if key.endswith("_heavy") else 120)
        except subprocess.TimeoutExpired:
            out.append({"key": key, "outcome": "child_timeout", "mutant_markers": []})
            continue
        line = [l for l in p.stdout.splitlines() if l.startswith("ENG6ROW ")]
        if line:
            rec = json.loads(line[-1][8:])
        else:
            rec = {"key": key, "outcome": "signal" if p.returncode < 0 else "child_error", "returncode": p.returncode,
                   "signal": -p.returncode if p.returncode < 0 else None, "stderr_tail": p.stderr[-600:]}
        rec["mutant_markers"] = sorted({l.strip() for l in p.stderr.splitlines() if "ENG6_MUTANT_LINE" in l})
        out.append(rec)
    return out


def main():
    if sys.argv[1] == "--child":
        return child(sys.argv[2], sys.argv[3])
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import eng6_rows as rows
    pkg_parent, out_path = os.path.abspath(sys.argv[1]), sys.argv[2]
    keys = sys.argv[3:] or sorted(rows.ROWS)
    recs = run(pkg_parent, keys)
    with open(out_path, "w") as f:
        json.dump({"package_parent": pkg_parent, "module_sha256": module_sha(pkg_parent),
                   "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "counter": COUNTER, "rows": recs},
                  f, indent=1)
    print("rows", len(recs), {o: sum(r["outcome"] == o for r in recs) for o in {r["outcome"] for r in recs}})


if __name__ == "__main__":
    main()
