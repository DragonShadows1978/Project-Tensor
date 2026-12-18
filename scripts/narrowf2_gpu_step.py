import subprocess
if subprocess.run(["forge-gpu-lease-check"]).returncode != 0: raise SystemExit("not inside a forge-gpu-run lease")
"""NARROW-F2 K5 GPU step (copy of scripts/narrowf1_gpu_step.py, literals changed: G in place of F, the row0 line and
the g1 arm added; runs inside a forge-gpu-run lease; staged in artifacts/narrowf2/GPU_LINES.json).

  python3 -B -P scripts/narrowf2_gpu_step.py <line>

Before any engine import: the lease check above, a refusal when CUDA is hidden (CUDA_VISIBLE_DEVICES 99 or empty,
exit 7), a refusal when artifacts/narrowf2/gpu/<line>/ exists (exit 6), and a module sha256 check of every arm the
line uses against its build receipt (exit 5). Each arm then runs in its own child with ENG3's CUDA call counter
preloaded, after R-8's check (nvidia-smi free memory >= the line's device bytes + 512 MiB, else VERDICT "not run",
exit 3). The verdict (scripts/narrowf2_gpu_verdict.py) is written to VERDICT.json; exit 0 PASS, 1 FAIL.
Suite chunk lines (g4_<arm>_<k>) run scripts/narrowf2_gpu_suite.py (narrowf2_suite.py's run in the arm's mirror, a
330 s test budget, series gpu_<arm>). Cost lines (cost_blend, cost_gemm) time each call on E, G and B: 5 warm-up calls,
then 7 repeats of 50 calls between synchronizes; the median of the repeats' mean microseconds is reported.
Prior art: scripts/eng6_gpu_step.py (this repo), copied in shape; ENG3's counter. No other prior art known to me.
"""
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
GIB, MIB = 1 << 30, 1 << 20
T31 = 1 << 31
PKG = {"B": ("tensor_cuda/build-narrowi1/B/src_root/tensor_cuda", "artifacts/narrowi1/build/BUILD_B.json"),
       "E": ("tensor_cuda/build-narrowi1/E/src_root/tensor_cuda", "artifacts/narrowi1/build/BUILD_E.json"),
       "F": ("tensor_cuda/build-narrowf1/F/src_root/tensor_cuda", "artifacts/narrowf1/build/BUILD_F.json"),
       "G": ("tensor_cuda/build-narrowf2/G/src_root/tensor_cuda", "artifacts/narrowf2/build/BUILD_G.json"),
       "n2": ("/tmp/narrowi1_mut/n2/src_root/tensor_cuda", "artifacts/narrowi1/mutants/build/BUILD_n2.json"),
       "g1": ("/tmp/narrowf2_mut/g1/src_root/tensor_cuda", "artifacts/narrowf2/mutants/build/BUILD_g1.json")}
WARMUP, REPEATS, CALLS = 5, 7, 50
LINES = {
    "d1": {"arms": ["B", "G"], "device_bytes": 2 * T31 + 2 * (T31 + 1) + 64 * MIB},
    "d6c": {"arms": ["B", "G"], "device_bytes": 2 * T31 + T31 // 2 + 64 * MIB},
    "d8c": {"arms": ["B", "G"], "device_bytes": 2 * T31 + T31 // 4 + 64 * MIB},
    "d10c": {"arms": ["B", "G"], "device_bytes": 2 * T31 + T31 // 2 + (1 << 26) + 64 * MIB},
    "d8a": {"arms": ["B", "G"], "device_bytes": 2 * T31 + 2 * T31 + 64 * MIB},
    "d6b": {"arms": ["B", "G"], "device_bytes": T31 + 2 * T31 + 2 * T31 + 64 * MIB},
    "d7": {"arms": ["B", "G"], "device_bytes": T31 + 2 * T31 + 2 * T31 + 64 * MIB},
    "d12": {"arms": ["B", "G"], "device_bytes": 64 * MIB},
    "r6b_device": {"arms": ["G"], "device_bytes": 64 * MIB},
    "n2": {"arms": ["G", "n2"], "device_bytes": 2 * (2 * T31) + 64 * MIB},
    "cost_blend": {"arms": ["E", "G", "B"], "device_bytes": 256 * MIB},
    "cost_gemm": {"arms": ["E", "G", "B"], "device_bytes": 256 * MIB},
    "row0": {"arms": ["G", "F", "g1"], "device_bytes": 64 * MIB},
}
for _arm in ("B", "G"):
    for _k in range(1, 11):
        LINES[f"g4_{_arm}_{_k:02d}"] = {"arms": [_arm], "device_bytes": 4 * GIB, "suite": True}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def pkg_parent(arm):
    p = PKG[arm][0]
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def module_check(arm):
    want = json.load(open(os.path.join(ROOT, PKG[arm][1])))["module_sha256"]
    got = sha(os.path.join(pkg_parent(arm), "tensor_cuda", SO))
    return want, got


def free_bytes():
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0 or not r.stdout.strip():
        return None, (r.stderr or r.stdout).strip()[-300:]
    return int(r.stdout.strip().splitlines()[0]) * MIB, None


def child(line, arm):
    import ctypes
    import numpy as np
    sys.path.insert(0, pkg_parent(arm))
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import tensor_cuda as tc
    import narrowi1_rows as rows
    L = ctypes.CDLL(None)
    L.eng3_cudart_calls.restype = ctypes.c_ulong
    L.eng3_cudart_count.restype = ctypes.c_ulong
    L.eng3_cudart_name.restype = ctypes.c_char_p
    names = [L.eng3_cudart_name(i).decode() for i in range(L.eng3_cudart_n())]

    def counts():
        return [L.eng3_cudart_count(i) for i in range(len(names))]

    def bits(t, idx):
        n = 1
        for d in t.shape:
            n *= d
        flat = t.reshape([n])
        return [float(flat.slice(0, int(i), 1).numpy().astype(np.float32).reshape(-1)[0]) for i in idx]

    import narrowf2_gpu_cases as cases
    rec = {"line": line, "arm": arm, "module": os.path.realpath(tc._C.__file__)}
    calls = []
    for sp in cases.prepare(line, arm, tc, np, rows):
        b0, c0 = L.eng3_cudart_calls(), counts()
        r = {"tag": sp["tag"]}
        try:
            out = sp["fn"]()
            r["outcome"] = "returned"
            if sp.get("timed"):
                tc.synchronize()
                for _ in range(WARMUP):
                    sp["fn"]()
                means = []
                for _ in range(REPEATS):
                    tc.synchronize()
                    t0 = time.perf_counter_ns()
                    for _ in range(CALLS):
                        sp["fn"]()
                    tc.synchronize()
                    means.append((time.perf_counter_ns() - t0) / CALLS / 1000.0)
                r["repeat_mean_us"] = means
                r["median_us"] = sorted(means)[REPEATS // 2]
            if sp["sample"] is not None:
                r["values"] = bits(out, sp["sample"])
                r["sample_index"] = [int(i) for i in sp["sample"]]
            elif out is not None:
                r["digests"] = []
                for x in (out if isinstance(out, (tuple, list)) else [out]):
                    raw = np.ascontiguousarray(x.numpy()).view(np.uint8).tobytes()
                    r["digests"].append({"shape": list(x.shape), "dtype": x.dtype,
                                         "sha256": hashlib.sha256(raw).hexdigest(), "nonzero": any(raw),
                                         "nonconstant": len(set(raw)) > 1})
        except Exception as e:  # noqa: BLE001
            r["outcome"], r["exc_type"], r["message"] = "raised", type(e).__name__, str(e)
        c1 = counts()
        r["cuda_calls"] = L.eng3_cudart_calls() - b0
        r["alloc_calls"] = sum(c1[i] - c0[i] for i, n in enumerate(names) if n in ("cudaMalloc", "cudaMallocAsync"))
        r["reference"], r["expect_message"] = sp["reference"], sp["expect_msg"]
        calls.append(r)
    rec["calls"] = calls
    sys.stdout.flush()
    print("NARROWF2_GPU_RECORD " + json.dumps(rec), flush=True)


# ---------------------------------------------------------------- parent
def main():
    if sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
        return 0
    line = sys.argv[1]
    if os.environ.get("CUDA_VISIBLE_DEVICES") in ("99", ""):
        raise SystemExit(7)
    spec = LINES[line]
    out = os.path.join(ROOT, "artifacts/narrowf2/gpu", line)
    if os.path.exists(out):
        print(f"REFUSED: {out} exists", file=sys.stderr)
        return 6
    os.makedirs(out)
    t0 = time.time()
    res = {"line": line, "start": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "arms": {}, "spec": spec}
    for arm in spec["arms"]:
        want, got = module_check(arm)
        res["arms"][arm] = {"module_sha256_receipt": want, "module_sha256": got}
        if want != got:
            json.dump(res, open(os.path.join(out, "STEP.json"), "w"), indent=1)
            return 5
    if spec.get("suite"):
        need = spec["device_bytes"] + 512 * MIB
        free, err = free_bytes()
        res["r8"] = {"free": free, "need": need, "error": err}
        if free is None or free < need:
            json.dump({"line": line, "status": "not run (R-8)", "r8": res["r8"]}, open(os.path.join(out, "VERDICT.json"), "w"))
            return 3
        arm = spec["arms"][0]
        r = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/narrowf2_gpu_suite.py"),
                            f"gpu_{arm}", arm], cwd=ROOT, timeout=480,
                           stdout=open(os.path.join(out, "suite.log"), "w"), stderr=subprocess.STDOUT)
        res["suite_exit"] = r.returncode
        json.dump(res, open(os.path.join(out, "STEP.json"), "w"), indent=1)
        return r.returncode
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import narrowf2_gpu_verdict as gv
    counter = "/tmp/narrowf2_tmp/shim/cudart_count.so"
    os.makedirs(os.path.dirname(counter), exist_ok=True)
    subprocess.run(["gcc", "-O1", "-fPIC", "-shared", "-mgeneral-regs-only", "-o", counter + ".gpu",
                    os.path.join(ROOT, "tensor_cuda/tests/support/cudart_count.c"), "-ldl"], check=True, timeout=120)
    recs = {}
    for arm in spec["arms"]:
        need = spec["device_bytes"] + 512 * MIB
        free, err = free_bytes()
        res["arms"][arm]["r8"] = {"free": free, "need": need, "error": err}
        if free is None or free < need:
            v = {"line": line, "status": "not run (R-8)", "arm": arm, "r8": res["arms"][arm]["r8"]}
            json.dump(v, open(os.path.join(out, "VERDICT.json"), "w"), indent=1)
            json.dump(res, open(os.path.join(out, "STEP.json"), "w"), indent=1)
            return 3
        env = dict(os.environ, LD_PRELOAD=counter + ".gpu", PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run([sys.executable, "-B", "-P", os.path.abspath(__file__), "--child", line, arm],
                           capture_output=True, text=True, env=env, timeout=400)
        open(os.path.join(out, f"{arm}.stderr"), "w").write(p.stderr)
        rec = None
        for l in p.stdout.splitlines():
            if l.startswith("NARROWF2_GPU_RECORD "):
                rec = json.loads(l[len("NARROWF2_GPU_RECORD "):])
        rec = rec or {"line": line, "arm": arm, "child_failed": True, "returncode": p.returncode,
                      "stdout_tail": p.stdout[-2000:]}
        rec["returncode"] = p.returncode
        rec["markers"] = sorted({l.strip() for l in p.stderr.splitlines() if l.startswith(("NARROWI1 ", "NARROWF1 ", "NARROWF2 "))})
        json.dump(rec, open(os.path.join(out, f"{arm}.json"), "w"), indent=1)
        recs[arm] = rec
    v = gv.line_verdict(line, recs)
    v["seconds"] = round(time.time() - t0, 1)
    json.dump(v, open(os.path.join(out, "VERDICT.json"), "w"), indent=1)
    json.dump(res, open(os.path.join(out, "STEP.json"), "w"), indent=1)
    print(json.dumps(v)[:2000])
    return 0 if v["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
