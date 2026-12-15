"""NARROW-F2 K3 probe (copy of scripts/narrowf1_probe.py, literals changed): run rows of scripts/narrowf1_rows.py and
scripts/narrowi1_rows.py on one package, each row in its own child interpreter
with ENG3's CUDA runtime counter preloaded (tensor_cuda/tests/support/cudart_count.c) and CUDA hidden.

  python3 -B -P scripts/narrowf2_probe.py <package parent> <out.json> <arm F|E|B|mutant id> [row ...]
  python3 -B -P scripts/narrowf2_probe.py --child <package parent> <row>

The parent refuses unless CUDA_VISIBLE_DEVICES is 99 (L58); children inherit it. Before a row of more than 1 GiB it
checks MemAvailable >= the row's bytes + 4 GB and the disk floors (/mnt/ForgeRealm 25 GB, / 20 GB); a miss waits in
60 s steps up to 20 min, then writes artifacts/narrowf2/STOPPED.txt and stops (L164). Each record carries the child's
stderr lines starting "NARROWI1 ", "NARROWF1 " or "NARROWF2 " (mutant markers), its peak RSS and a verdict against the row's expectation.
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
SHIM_DIR = "/tmp/narrowf2_tmp/shim"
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
    with open(os.path.join(ROOT, "artifacts/narrowf2/STOPPED.txt"), "a") as f:
        f.write(f"{time.ctime()} row {key}: floors missed for 20 min (nvme {nv}, root {rt}, MemAvailable {ma}, "
                f"needed {need})\n")
    raise SystemExit(f"STOP before row {key}: floors")


def catalogue():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import narrowi1_rows
    import narrowf1_rows
    assert not set(narrowi1_rows.ROWS) & set(narrowf1_rows.ROWS)
    return {**narrowi1_rows.ROWS, **narrowf1_rows.ROWS}


def child(pkg_parent, key):
    sys.path.insert(0, pkg_parent)
    import numpy as np
    import tensor_cuda as tc
    rows_all = catalogue()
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
        r = rows_all[key]["call"](tc, E, T)
        rec["outcome"] = "returned"
        rs = r if isinstance(r, (tuple, list)) else [r]
        rec["result"] = [{"shape": list(x.shape), "dtype": x.dtype, "device": x.device} for x in rs]
        for d, x in zip(rec["result"], rs):
            n = 1
            for e in x.shape:
                n *= e
            if x.device == "cpu" and n <= 4096:
                a = np.ascontiguousarray(x.numpy())
                d["numel"], d["all_zero"] = n, not a.view(np.uint8).any()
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
    print("NARROWF1_RECORD " + json.dumps(rec), flush=True)


def expectation(row, arm):
    return row.get("expect_old", row["expect"]) if arm in ("E", "B") else row["expect"]


def verdict(row, rec, arm="F"):
    exp = expectation(row, arm)
    if rec.get("outcome") not in ("returned", "raised"):
        return False, "child did not report"
    if exp[0] == "returns":
        res = (rec.get("result") or [{}])[0]
        ok = (rec["outcome"] == "returned" and res.get("shape") == list(exp[1]) and rec["cuda_calls"] == 0
              and (not exp[2] or res.get("numel", 1) == 0 or res.get("all_zero") is True))
        return ok, "returned the expected shape with 0 CUDA calls" if ok else "not the expected return"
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


def run_row(pkg_parent, key, counter, arm="F"):
    row = catalogue()[key]
    if arm in ("E", "B") and not row.get("run_old", True):
        return {"key": key, "arm": arm, "outcome": "not run", "verdict": "NOT RUN",
                "verdict_reason": "rank-0 row on an old build: " + row["expect_old"][1], "group": row["group"],
                "entry": row["entry"], "expect": list(row["expect_old"]), "markers": []}
    floor = wait_floor(key, row["bytes"] + 4 * 10 ** 9) if row["bytes"] > GIB else None
    env = dict(os.environ, LD_PRELOAD=counter, PYTHONDONTWRITEBYTECODE="1")
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, "-B", "-P", os.path.abspath(__file__), "--child", pkg_parent, key],
                       capture_output=True, text=True, env=env, timeout=900)
    rec = None
    for line in p.stdout.splitlines():
        if line.startswith("NARROWF1_RECORD "):
            rec = json.loads(line[len("NARROWF1_RECORD "):])
    if rec is None:
        rec = {"key": key, "outcome": "child_failed", "returncode": p.returncode, "stdout_tail": p.stdout[-2000:]}
    rec["stderr_tail"] = p.stderr[-2000:]
    rec["markers"] = sorted({l.strip() for l in p.stderr.splitlines() if l.startswith(("NARROWI1 ", "NARROWF1 ", "NARROWF2 "))})
    rec["returncode"] = p.returncode
    rec["seconds"] = round(time.monotonic() - t0, 3)
    rec["bytes"] = row["bytes"]
    rec["floor"] = floor
    rec["arm"] = arm
    rec["group"], rec["entry"], rec["expect"] = row["group"], row["entry"], list(expectation(row, arm))
    ok, why = verdict(row, rec, arm)
    rec["verdict"], rec["verdict_reason"] = ("PASS" if ok else "FAIL"), why
    return rec


def main():
    if sys.argv[1] == "--child":
        child(os.path.abspath(sys.argv[2]), sys.argv[3])
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "99":
        raise SystemExit("REFUSED: CUDA_VISIBLE_DEVICES must be 99 (L58)")
    pkg_parent, out, arm = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]
    keys = sys.argv[4:] or list(catalogue())
    counter = build_counter()
    recs = [run_row(pkg_parent, k, counter, arm) for k in keys]
    res = {"package_parent": pkg_parent, "arm": arm, "module_sha256": module_sha(pkg_parent),
           "counter_sha256": hashlib.sha256(open(counter, "rb").read()).hexdigest(),
           "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "TMPDIR")},
           "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "rows": recs,
           "counts": {v: sum(r["verdict"] == v for r in recs) for v in ("PASS", "FAIL", "NOT RUN")}}
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["counts"]), [r["key"] for r in recs if r["verdict"] != "PASS"])


if __name__ == "__main__":
    main()
