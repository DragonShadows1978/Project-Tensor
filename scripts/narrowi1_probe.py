"""NARROW-I1 G2/G3 probe: run rows of scripts/narrowi1_rows.py on one package, each row in its own child interpreter
with ENG3's CUDA runtime counter preloaded (tensor_cuda/tests/support/cudart_count.c) and CUDA hidden.

  python3 -B -P scripts/narrowi1_probe.py <package parent> <out.json> [row ...]
  python3 -B -P scripts/narrowi1_probe.py --child <package parent> <row>

The parent refuses unless CUDA_VISIBLE_DEVICES is 99 (L58); children inherit it. Before a row of more than 1 GiB it
checks MemAvailable >= the row's bytes + 4 GB and the disk floors (/mnt/ForgeRealm 25 GB, / 20 GB); a miss waits in
60 s steps up to 20 min, then writes artifacts/narrowi1/STOPPED.txt and stops (L164). Each record carries the child's
stderr lines starting "NARROWI1 " (mutant markers), its peak RSS and a verdict against the row's expectation.
Prior art: LD_PRELOAD + dlsym(RTLD_NEXT) call counting (ENG3's counter, this repo); scripts/eng6_probe.py (copied in
shape); process-per-case isolation.
"""
import ctypes
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIM_DIR = "/tmp/narrowi1_tmp/shim"
COUNTER = os.path.join(SHIM_DIR, "cudart_count.so")
SRC = os.path.join(ROOT, "tensor_cuda", "tests", "support", "cudart_count.c")
GIB = 1 << 30


def module_sha(pkg_parent):
    d = os.path.join(pkg_parent, "tensor_cuda")
    so = [n for n in os.listdir(d) if n.startswith("_tensor_cuda") and n.endswith(".so")]
    if len(so) != 1:
        raise SystemExit(f"REFUSED: {d} holds {len(so)} engine modules")
    with open(os.path.join(d, so[0]), "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def build_counter():
    os.makedirs(SHIM_DIR, exist_ok=True)
    tmp = COUNTER + f".{os.getpid()}"
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-mgeneral-regs-only", "-o", tmp, SRC, "-ldl"], check=True,
                   timeout=120)
    os.replace(tmp, COUNTER)
    return COUNTER


def mem_available():
    with open("/proc/meminfo") as f:
        return next(int(l.split()[1]) for l in f if l.startswith("MemAvailable")) * 1024


def wait_floor(key, need):
    for _ in range(21):
        nv, rt, ma = shutil.disk_usage("/mnt/ForgeRealm").free, shutil.disk_usage("/").free, mem_available()
        if nv >= 25 * 10 ** 9 and rt >= 20 * 10 ** 9 and ma >= need:
            return {"nvme_free": nv, "root_free": rt, "mem_available": ma, "needed": need}
        time.sleep(60)
    with open(os.path.join(ROOT, "artifacts/narrowi1/STOPPED.txt"), "a") as f:
        f.write(f"{time.ctime()} row {key}: floors missed for 20 min (nvme {nv}, root {rt}, MemAvailable {ma}, "
                f"needed {need})\n")
    raise SystemExit(f"STOP before row {key}: floors")


def child(pkg_parent, key):
    sys.path.insert(0, pkg_parent)
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import numpy as np
    import tensor_cuda as tc
    import narrowi1_rows as rows
    L = ctypes.CDLL(None)
    L.eng3_cudart_calls.restype = ctypes.c_ulong
    L.eng3_cudart_count.restype = ctypes.c_ulong
    L.eng3_cudart_name.restype = ctypes.c_char_p
    base = None

    def snap():
        return [L.eng3_cudart_count(i) for i in range(L.eng3_cudart_n())]

    def E(shape, dt):
        nonlocal base
        t = tc._C.empty([int(d) for d in shape], dt, "cpu")
        base = (L.eng3_cudart_calls(), snap())
        return t

    def T(a):
        nonlocal base
        t = tc._C.tensor(np.ascontiguousarray(a), "cpu", False)
        base = (L.eng3_cudart_calls(), snap())
        return t
    rec = {"key": key, "module": os.path.realpath(tc._C.__file__)}
    start = (L.eng3_cudart_calls(), snap())
    try:
        r = rows.ROWS[key]["call"](tc, E, T)
        rec["outcome"] = "returned"
        rs = r if isinstance(r, (tuple, list)) else [r]
        rec["result"] = [{"shape": list(x.shape), "dtype": x.dtype, "device": x.device} for x in rs]
    except Exception as e:  # noqa: BLE001
        rec["outcome"] = "raised"
        rec["exc_type"] = type(e).__name__
        rec["message"] = str(e)
    end = (L.eng3_cudart_calls(), snap())
    b = base or start
    rec["cuda_calls"] = end[0] - b[0]
    rec["cuda_calls_by_function"] = {L.eng3_cudart_name(i).decode(): end[1][i] - b[1][i]
                                     for i in range(len(end[1])) if end[1][i] != b[1][i]}
    rec["maxrss_kB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    sys.stdout.flush()
    print("NARROWI1_RECORD " + json.dumps(rec), flush=True)


def verdict(row, rec):
    exp = row["expect"]
    if rec.get("outcome") not in ("returned", "raised"):
        return False, "child did not report"
    if exp[0] == "refuse":
        ok = (rec["outcome"] == "raised" and rec.get("exc_type") == "RuntimeError" and rec.get("message") == exp[1]
              and rec["cuda_calls"] == 0)
        return ok, "refused with the expected message and 0 CUDA calls" if ok else "not the expected refusal"
    _, refused_prefix, next_prefix = exp
    msg = rec.get("message") or ""
    if rec["outcome"] == "raised" and msg.startswith(refused_prefix):
        return False, "refused by the operand's own check"
    if rec["cuda_calls"] >= 1:
        return True, "reached the device (>= 1 CUDA call)"
    if rec["outcome"] == "returned":
        return True, "returned"
    if next_prefix and msg.startswith(next_prefix):
        return True, "reached the next check"
    return False, "raised before the device by something other than the registered next check"


def run_row(pkg_parent, key, counter):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import narrowi1_rows as rows
    row = rows.ROWS[key]
    floor = wait_floor(key, row["bytes"] + 4 * 10 ** 9) if row["bytes"] > GIB else None
    env = dict(os.environ, LD_PRELOAD=counter, PYTHONDONTWRITEBYTECODE="1")
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, "-B", "-P", os.path.abspath(__file__), "--child", pkg_parent, key],
                       capture_output=True, text=True, env=env, timeout=900)
    rec = None
    for line in p.stdout.splitlines():
        if line.startswith("NARROWI1_RECORD "):
            rec = json.loads(line[len("NARROWI1_RECORD "):])
    if rec is None:
        rec = {"key": key, "outcome": "child_failed", "returncode": p.returncode, "stdout_tail": p.stdout[-2000:]}
    rec["stderr_tail"] = p.stderr[-2000:]
    rec["markers"] = sorted({l.strip() for l in p.stderr.splitlines() if l.startswith("NARROWI1 ")})
    rec["returncode"] = p.returncode
    rec["seconds"] = round(time.monotonic() - t0, 3)
    rec["bytes"] = row["bytes"]
    rec["floor"] = floor
    rec["group"], rec["entry"], rec["expect"] = row["group"], row["entry"], list(row["expect"])
    ok, why = verdict(row, rec)
    rec["verdict"], rec["verdict_reason"] = ("PASS" if ok else "FAIL"), why
    return rec


def main():
    if sys.argv[1] == "--child":
        child(os.path.abspath(sys.argv[2]), sys.argv[3])
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "99":
        raise SystemExit("REFUSED: CUDA_VISIBLE_DEVICES must be 99 (L58)")
    pkg_parent, out = os.path.abspath(sys.argv[1]), sys.argv[2]
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import narrowi1_rows as rows
    keys = sys.argv[3:] or list(rows.ROWS)
    counter = build_counter()
    recs = [run_row(pkg_parent, k, counter) for k in keys]
    res = {"package_parent": pkg_parent, "module_sha256": module_sha(pkg_parent),
           "counter_sha256": hashlib.sha256(open(counter, "rb").read()).hexdigest(),
           "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "TMPDIR")},
           "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rows": recs,
           "counts": {v: sum(r["verdict"] == v for r in recs) for v in ("PASS", "FAIL")}}
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["counts"]), [r["key"] for r in recs if r["verdict"] != "PASS"])


if __name__ == "__main__":
    main()
