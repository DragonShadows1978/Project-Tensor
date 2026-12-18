"""ENG8-A GPU step: the command each staged line runs inside its forge-gpu-run lease (artifacts/eng8a/GPU_LINES.json).

  python3 -B -P scripts/eng8a_gpu_step.py <line>

First statement: the lease check. Then it refuses if artifacts/eng8a/gpu/<line>/ exists, creates it, checks the
package's module sha256 against its build receipt (L103), and runs the line's rows, each in its own child (pytest -s,
or a short script), capturing stdout/stderr per row. RESULT.json holds per-row exits, verdict inputs and markers.

Prior art: ENG5/ENG6 GPU step scripts (this repo). No other prior art known to me.
"""
import subprocess
if subprocess.run(["forge-gpu-lease-check"]).returncode != 0:
    raise SystemExit("not inside a forge-gpu-run lease")
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
GPU_TEST = "tensor_cuda/tests/test_eng8a_gpu.py"
GA4 = ["test_ga4_band_mask_future_inf[float32]", "test_ga4_band_mask_future_inf[bfloat16]",
       "test_ga4_causal_and_mask_inside_window[float32]", "test_ga4_causal_and_mask_inside_window[bfloat16]",
       "test_ga4_finite_negative_mask_stays_visible[float32]", "test_ga4_finite_negative_mask_stays_visible[bfloat16]"]
GA4_REC = [f"test_ga4_finite_v_record[{c}-{d}]" for d in ("float32", "bfloat16") for c in ("band", "causal_mask", "negative")]
GA5 = ["test_ga5_causal_pv_rows[0]", "test_ga5_causal_pv_rows[3]", "test_ga5_causal_pv_finite_v_is_matmul",
       "test_ga5_bottom_right_equals_private_causal_pv", "test_ga5_autograd_matches_composed_reference"]
MUT_ROWS = {"mA6": ["test_ga4_band_mask_future_inf[float32]", "test_ga4_band_mask_future_inf[bfloat16]"],
            "mA7": ["test_ga4_finite_negative_mask_stays_visible[float32]",
                    "test_ga4_finite_negative_mask_stays_visible[bfloat16]"],
            "mA8": ["test_ga5_causal_pv_rows[3]"], "mA12": ["test_ga5_autograd_matches_composed_reference"]}
GA3_CHILD = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
rec = {}
try:
    x = tc.tensor(np.ones(1, np.float32), device="cuda")
    x.expand([2 ** 38]); rec["oom"] = {"outcome": "ok"}
except Exception as e:
    rec["oom"] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)}
try:
    y = tc.tensor(np.ones(4, np.float32), device="cuda")
    z = (y + y).numpy()
    rec["next"] = {"outcome": "ok", "values": z.tolist()}
except Exception as e:
    rec["next"] = {"outcome": "raised", "exc_type": type(e).__name__, "message": str(e)}
print("ENG8AGA3 " + json.dumps(rec), flush=True)
'''


COST_CHILD = r'''
import json, sys, time
sys.path.insert(0, sys.argv[1])
import numpy as np
import tensor_cuda as tc
from tensor_cuda import functional as F
rng = np.random.default_rng(20261214)
B, H, L, S, D = 1, 8, 512, 512, 64
dev = lambda a, dt: tc.tensor(np.asarray(a, np.float32), device="cuda", dtype=dt)
q, k, v = (dev(rng.standard_normal((B, H, n, D)), "bfloat16") for n in (L, S, S))
m = np.zeros((L, S), np.float32); m[np.triu_indices(L, 1, S)] = -np.inf
mask = dev(m, "bfloat16")
def timed(fn, reps=30):
    fn(); tc.synchronize()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); tc.synchronize(); out.append(time.perf_counter() - t0)
    return float(np.median(out)) * 1e3
rec = {"shape": [B, H, L, S, D], "dtype": "bfloat16", "reps": 30, "unit": "ms median"}
rec["sdpa_masked_ms"] = timed(lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=mask))
if hasattr(tc, "causal_pv"):
    w = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    wt = dev(rng.random((B, H, L, S)), "bfloat16")
    rec["matmul_ms"] = timed(lambda: tc.matmul(wt, v))
    rec["causal_pv_ms"] = timed(lambda: tc.causal_pv(wt, v, chunk_rows=L, first_query=S - L))
print("ENG8ACOST " + json.dumps(rec), flush=True)
'''


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pkg_for(arm):
    if arm in ("B", "E"):
        rec = json.load(open(os.path.join(ROOT, f"artifacts/eng8a/build/BUILD_{arm}.json")))
        return os.path.join(ROOT, f"tensor_cuda/build-eng8a/{arm}/pkg"), rec["module_sha256"]
    res = json.load(open(os.path.join(ROOT, "artifacts/eng8a/MUTANT_RESULTS.json")))["mutants"][arm]["pkg"]
    if sha(os.path.join(res["pkg"], "tensor_cuda", os.path.basename(res["patched_file"]))) != res["patched_sha256"]:
        raise SystemExit(f"REFUSED: mutant {arm} patched file differs from its receipt")
    return res["pkg"], res["module_sha256"]


def pytest_rows(pkg, rows, out, extra_env=None):
    recs = []
    for r in rows:
        env = dict(os.environ, PYTHONPATH=pkg, TMPDIR="/tmp/eng8a_tmp/gpu", PYTHONDONTWRITEBYTECODE="1",
                   ENG8A_ROW_RECORD_DIR=os.path.join(out, "records"), **(extra_env or {}))
        os.makedirs("/tmp/eng8a_tmp/gpu", exist_ok=True)
        p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", "--no-header",
                            f"--basetemp=/tmp/eng8a_pt/gpu_{os.path.basename(out)}_{len(recs)}", "--rootdir=" + ROOT,
                            os.path.join(ROOT, GPU_TEST) + "::" + r], cwd=ROOT, env=env, capture_output=True,
                           text=True, timeout=240)
        recs.append({"row": r, "exit": p.returncode, "passed": p.returncode == 0,
                     "markers": sorted({l.strip() for l in p.stderr.splitlines() + p.stdout.splitlines()
                                        if "ENG8_MUTANT_LINE" in l}),
                     "stdout_tail": p.stdout[-1500:], "stderr_tail": p.stderr[-800:]})
    return recs


def main():
    line = sys.argv[1]
    out = os.path.join(ROOT, "artifacts/eng8a/gpu", line)
    os.makedirs(out)
    kind, arm = line.rsplit("_", 1) if not line.startswith("gpu_") else ("suite", line.split("_")[1])
    t0 = datetime.datetime.now(datetime.timezone.utc).isoformat()
    res = {"line": line, "start": t0, "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")}
    if kind == "suite":
        rc = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8a_suite.py"), "run",
                             f"gpu_{arm}", arm, "--budget", "360"], cwd=ROOT, timeout=480).returncode
        res.update(kind="GA9 suite part", series=f"gpu_{arm}", runner_exit=rc)
    else:
        pkg, want = pkg_for("E" if kind == "cost" else arm)
        got = sha(os.path.join(pkg, "tensor_cuda", SO))
        if got != want:
            raise SystemExit(f"REFUSED (L103): {pkg} module {got} differs from its receipt {want}")
        res.update(pkg=pkg, module_sha256=got)
        if kind == "cost":
            runs = []
            for a in ("B", "E", "B", "E"):
                pk, want = pkg_for(a)
                if sha(os.path.join(pk, "tensor_cuda", SO)) != want:
                    raise SystemExit(f"REFUSED (L103): cost arm {a}")
                p = subprocess.run([sys.executable, "-B", "-P", "-c", COST_CHILD, pk], capture_output=True, text=True,
                                   timeout=200, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
                lines = [l for l in p.stdout.splitlines() if l.startswith("ENG8ACOST ")]
                runs.append({"arm": a, "exit": p.returncode, "record": json.loads(lines[-1][10:]) if lines else None,
                             "stderr_tail": p.stderr[-600:]})
            res.update(kind="R-A8 cost (report only)", runs=runs)
        elif kind == "ga3":
            p = subprocess.run([sys.executable, "-B", "-P", "-c", GA3_CHILD, pkg], capture_output=True, text=True,
                               timeout=240, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
            lines = [l for l in p.stdout.splitlines() if l.startswith("ENG8AGA3 ")]
            res.update(kind="GA3", exit=p.returncode, record=json.loads(lines[-1][9:]) if lines else None,
                       stderr_tail=p.stderr[-800:])
        elif kind == "ga4":
            res.update(kind="GA4", rows=pytest_rows(pkg, GA4 + GA4_REC, out))
        elif kind == "ga5":
            res.update(kind="GA5", rows=pytest_rows(pkg, GA5, out))
        elif kind == "w1b":
            lib = os.path.join(ROOT, "artifacts/eng8a/w1b/eng8a_w1b_probe.so")
            res.update(kind="W1b", lib_sha256=sha(lib),
                       rows=pytest_rows(pkg, ["test_w1b_multi_pair_refine"], out, {"ENG8A_W1B_LIB": lib}))
        elif kind == "mut":
            res.update(kind="GPU mutant", mutant=arm, rows=pytest_rows(pkg, MUT_ROWS[arm], out))
    res["end"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with open(os.path.join(out, "RESULT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("ENG8A gpu step", line, "done", flush=True)


if __name__ == "__main__":
    main()
