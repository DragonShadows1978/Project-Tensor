"""ENG8A-F5 copy of scripts/eng8af4_gpu_step.py (paths moved; lines gm3_J and gpu_J_<n>). The command each staged line runs
inside its forge-gpu-run lease (artifacts/eng8a_f5/GPU_LINES.json).

  python3 -B -P scripts/eng8af5_gpu_step.py <line>

First statement: `forge-gpu-lease-check --require-held` (refuses on a non-zero exit) before the engine is imported. Then it
refuses if artifacts/eng8a_f5/gpu/<line>/ exists, creates it, refuses a package whose module sha256 differs from its build
receipt (L103), and runs the line's rows, each in its own pytest child (-s), capturing stdout/stderr and markers per row,
or one budgeted part of the GPU suite series gpu_J. RESULT.json holds per-row exits and the verdict inputs.

Prior art: scripts/eng8af4_gpu_step.py (ENG8A-F4; ENG5/ENG6/ENG8-A GPU steps, this repo). No other prior art known to me.
"""
import subprocess
if subprocess.run(["forge-gpu-lease-check", "--require-held"]).returncode != 0:
    raise SystemExit("not inside a held forge-gpu-run lease")
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
GPU_TEST = "tensor_cuda/tests/test_eng8a_gpu.py"
NTN = [f"test_gk3_nan_to_num_grad[{d}]" for d in ("float32", "float16", "bfloat16")]
INPLACE = [f"test_gl3_nan_to_num_grad_after_inplace_write[{w}-{d}]" for w in ("to_inf", "to_finite")
           for d in ("float32", "float16", "bfloat16")]
HIGH = [f"test_gl3_nan_to_num_grad_high_rank[{c}]" for c in ("rank9_one", "rank9", "rank10")]
LINES = {"gm3_J": ("J", NTN + INPLACE + HIGH)}
RECEIPT = {"J": "artifacts/eng8a_f5/build/BUILD_J.json"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pkg_for(arm):
    rec = json.load(open(os.path.join(ROOT, RECEIPT[arm])))
    return os.path.join(ROOT, f"tensor_cuda/build-eng8a/{arm}/pkg"), rec["module_sha256"]


def pytest_rows(pkg, rows, out, line):
    recs = []
    os.makedirs("/tmp/eng8af5_tmp/gpu", exist_ok=True)
    for r in rows:
        env = dict(os.environ, PYTHONPATH=pkg, TMPDIR="/tmp/eng8af5_tmp/gpu", PYTHONDONTWRITEBYTECODE="1",
                   ENG8A_ROW_RECORD_DIR=os.path.join(out, "records"))
        env.pop("ENG8AF5_HOOK", None)
        p = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", "--no-header",
                            f"--basetemp=/tmp/eng8af5_pt/gpu_{line}_{len(recs)}", "--rootdir=" + ROOT,
                            os.path.join(ROOT, GPU_TEST) + "::" + r], cwd=ROOT, env=env, capture_output=True,
                           text=True, timeout=240)
        tail = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        recs.append({"row": r, "exit": p.returncode, "passed": p.returncode == 0 and " passed" in tail,
                     "skipped": " skipped" in tail and " passed" not in tail, "summary": tail,
                     "markers": sorted({l.strip() for l in p.stderr.splitlines() + p.stdout.splitlines()
                                        if "ENG8_MUTANT_LINE" in l}),
                     "stdout_tail": p.stdout[-1500:], "stderr_tail": p.stderr[-800:]})
    return recs


def main():
    line = sys.argv[1]
    out = os.path.join(ROOT, "artifacts/eng8a_f5/gpu", line)
    if os.path.exists(out):
        raise SystemExit(f"REFUSED: {out} exists (write-once)")
    os.makedirs(out)
    res = {"line": line, "start": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")}
    if line.startswith("gpu_J_"):
        fb = json.load(open(os.path.join(ROOT, RECEIPT["J"])))
        mod = os.path.join(ROOT, "tensor_cuda/build-eng8a/J/module", SO)
        if sha(mod) != fb["module_sha256"]:
            raise SystemExit("REFUSED (L103): Build J module differs from its receipt")
        rc = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af5_suite.py"), "run", "gpu_J",
                             "J", "--budget", "360"], cwd=ROOT, timeout=480).returncode
        res.update(kind="GM3 suite part", series="gpu_J", module_sha256=fb["module_sha256"], runner_exit=rc)
    else:
        arm, rows = LINES[line]
        pkg, want = pkg_for(arm)
        got = sha(os.path.join(pkg, "tensor_cuda", SO))
        if got != want:
            raise SystemExit(f"REFUSED (L103): {pkg} module {got} differs from its receipt {want}")
        res.update(kind=line.split("_")[0], arm=arm, pkg=pkg, module_sha256=got, rows=pytest_rows(pkg, rows, out, line))
    res["end"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with open(os.path.join(out, "RESULT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("ENG8AF5 gpu step", line, "done", flush=True)


if __name__ == "__main__":
    main()
