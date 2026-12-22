"""ENG9-B GPU step: the command each staged line runs inside its forge-gpu-run lease (artifacts/eng9b/GPU_LINES.json).

  python3 -B -P scripts/eng9b_gpu_step.py <line>

First statement: the lease check (--require-held), before the engine is imported and before CUDA_VISIBLE_DEVICES is
read. Then it refuses if artifacts/eng9b/gpu/<line>/ exists, creates it, checks each package's module sha256 against
its build receipt (L103), and runs the line:
- gb3: scripts/eng9b_gpu_child.py gb3 on Build B and on Build E, one child each (GB3).
- gb4: pytest -s on the ported test_int4_linear.py with Build E, the base file with MT1 and with B, the ported file
  with MT1 (GB4, mutant mT1), each from its own copy dir; then eng9b_gpu_child.py int4 on E and MT1 (L19).
- gpu_<B|E>_<nn>: one budgeted part (200 s) of the GPU suite series gpu_<B|E> (scripts/eng9b_suite.py, lane gpu, group
  core: tensor_cuda/tests and tests; GB8); tcs_<B|E>_<nn>: the same for series gpu_tcs_<B|E> (group tcs: tc_signal/tests).
RESULT.json holds the line's records.

Prior art: ENG5/ENG6/ENG8-A/ENG8-H/ENG8-M1 GPU step scripts (this repo). No other prior art known to me.
"""
import subprocess
if subprocess.run(["forge-gpu-lease-check", "--require-held"]).returncode != 0:
    raise SystemExit("not inside a held forge-gpu-run lease")
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPU = os.path.join(ROOT, "artifacts/eng9b/gpu")
TC_SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
TMP = "/tmp/eng9b_tmp/gpu"
BASE = "b64eeb39d"
GB4_ROWS = [("E_ported", "E", "ported", "3 passed; no marker"),
            ("MT1_base", "MT1", "base", "3 passed (mT1 survives the base file); marker mT1 on stderr"),
            ("MT1_ported", "MT1", "ported", "at least one failed (mT1 killed); marker mT1 on stderr"),
            ("B_base", "B", "base", "3 passed (control)")]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pkg(arm):
    rec = json.load(open(os.path.join(ROOT, "artifacts/eng9b/build", f"BUILD_{arm}.json")))
    p = os.path.join(ROOT, rec["pkg"])
    got = sha(os.path.join(p, "tensor_cuda", TC_SO))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): {p} module {got} differs from its receipt {rec['module_sha256']}")
    return p, got


def env_for(parent):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMPDIR=TMP, PYTHONPATH=parent, ENG9B_FLOOR_ONCE="1")
    env.pop("LD_PRELOAD", None)
    return env


def gb3(out, res):
    res["children"] = {}
    for arm in ("B", "E"):
        p, got = pkg(arm)
        d = os.path.join(out, arm)
        r = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9b_gpu_child.py"), "gb3", p, d,
                            arm], cwd=TMP, env=env_for(p), capture_output=True, text=True, timeout=200)
        res["children"][arm] = {"module_sha256": got, "exit": r.returncode, "stdout_tail": r.stdout[-600:],
                                "stderr_tail": r.stderr[-1500:]}


def test_copy(kind, d):
    os.makedirs(d)
    if kind == "base":
        src = subprocess.run(["git", "-C", ROOT, "show", f"{BASE}:tensor_cuda/tests/test_int4_linear.py"],
                             capture_output=True, check=True).stdout
        open(os.path.join(d, "test_int4_linear.py"), "wb").write(src)
    else:
        for n in ("test_int4_linear.py", "int4_reference.py"):
            shutil.copyfile(os.path.join(ROOT, "tensor_cuda/tests", n), os.path.join(d, n))
    return {n: sha(os.path.join(d, n)) for n in sorted(os.listdir(d))}


def gb4(out, res):
    res["rows"] = {}
    for name, arm, kind, expect in GB4_ROWS:
        p, got = pkg(arm)
        d = os.path.join(TMP, "gb4", name)
        if os.path.exists(d):
            os.rename(d, d + ".old_" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
        files = test_copy(kind, d)
        r = subprocess.run([sys.executable, "-B", "-P", "-m", "pytest", "-q", "-s", "-rfE", "-p", "no:cacheprovider",
                            "--rootdir", d, f"--basetemp=/tmp/eng9b_pt/gb4_{name}", os.path.join(d, "test_int4_linear.py")],
                           cwd=d, env=env_for(p), capture_output=True, text=True, timeout=200)
        res["rows"][name] = {"arm": arm, "file": kind, "files_sha256": files, "module_sha256": got, "expect": expect,
                             "exit": r.returncode, "summary": [l for l in r.stdout.splitlines()
                                                              if " passed" in l or " failed" in l][-1:],
                             "failed_ids": [l for l in r.stdout.splitlines() if l.startswith("FAILED")],
                             "markers": sorted({l.strip() for l in r.stderr.splitlines() if "ENG9B_MUTANT_LINE" in l}),
                             "stdout_tail": r.stdout[-2500:], "stderr_tail": r.stderr[-1000:]}
    res["int4_children"] = {}
    for arm in ("E", "MT1"):
        p, got = pkg(arm)
        d = os.path.join(out, f"int4_{arm}")
        r = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9b_gpu_child.py"), "int4", p, d,
                            os.path.join(ROOT, "tensor_cuda/tests")], cwd=TMP, env=env_for(p), capture_output=True,
                           text=True, timeout=200)
        res["int4_children"][arm] = {"module_sha256": got, "exit": r.returncode, "stderr_tail": r.stderr[-1000:],
                                     "markers": sorted({l.strip() for l in r.stderr.splitlines()
                                                        if "ENG9B_MUTANT_LINE" in l})}


def main():
    line = sys.argv[1]
    out = os.path.join(GPU, line)
    os.makedirs(out)
    os.makedirs(TMP, exist_ok=True)
    res = {"line": line, "start": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")}
    if line == "gb3":
        res["kind"] = "GB3"
        gb3(out, res)
    elif line == "gb4":
        res["kind"] = "GB4 with mT1"
        gb4(out, res)
    elif line.startswith(("gpu_B_", "gpu_E_", "tcs_B_", "tcs_E_")):
        arm = line.split("_")[1]
        group = "tcs" if line.startswith("tcs_") else "core"
        series = f"gpu_tcs_{arm}" if group == "tcs" else f"gpu_{arm}"
        try:
            rc = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9b_suite.py"), "run",
                                 series, arm, "--lane", "gpu", "--group", group, "--budget", "200"], cwd=ROOT, timeout=470,
                                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMPDIR=TMP,
                                         ENG9B_FLOOR_ONCE="1")).returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            rc, timed_out = None, True
        res.update(kind="GB8 suite part", series=series, group=group, runner_exit=rc, runner_timeout_470s=timed_out)
    else:
        raise SystemExit(f"unknown line {line}")
    res["end"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with open(os.path.join(out, "RESULT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("ENG9B gpu step", line, "done", flush=True)


if __name__ == "__main__":
    main()
