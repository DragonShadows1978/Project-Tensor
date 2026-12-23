"""ENG9-M1 GPU step, tcs lines: scripts/eng9b_f1_gpu_step.py with arm P's literals (artifacts/eng9m1/COPIED_SCRIPTS.json).

scripts/eng9m1_gpu_step.py calls main() after its lease check; the lines never start this file themselves.

Prior art: scripts/eng9b_f1_gpu_step.py (copied and edited). No other prior art known to me.
"""
import datetime
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPU = os.path.join(ROOT, "artifacts/eng9m1/gpu")
TMP = "/mnt/ForgeRealm/tmp/eng9m1_tmp/gpu"
BUILDS = {"P": ("artifacts/eng9m1/build", "tensor_cuda", "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"),
          "SF": ("artifacts/eng9b_f1/build", "tc_signal", "_tc_signal.cpython-312-x86_64-linux-gnu.so")}
TREE = "/mnt/ForgeRealm/tmp/eng9m1_tree_P"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def pkg(arm):
    d, package, so = BUILDS[arm]
    rec = json.load(open(os.path.join(ROOT, d, f"BUILD_{arm}.json")))
    p = os.path.join(TREE, package)
    got = sha(os.path.join(p, package, so))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): {p} module {got} differs from its receipt {rec['module_sha256']}")
    return p, got


def main():
    line = sys.argv[1]
    if not line.startswith("tcs_P_"):
        raise SystemExit(f"unknown line {line}")
    parents = {arm: pkg(arm) for arm in BUILDS}
    out = os.path.join(GPU, line)
    os.makedirs(out)
    os.makedirs(TMP, exist_ok=True)
    res = {"line": line, "start": datetime.datetime.now(datetime.timezone.utc).isoformat(), "kind": "tc_signal suite part",
           "series": "gpu_tcs_P", "group": "tcs", "modules": {a: g for a, (_, g) in parents.items()},
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMPDIR=TMP, ENG9M1_FLOOR_ONCE="1")
    env.pop("LD_PRELOAD", None)
    r = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9b_f1_gpu_child.py"), parents["P"][0],
                        parents["SF"][0], os.path.join(out, "child")], cwd=TMP, env=env, capture_output=True, text=True,
                       timeout=60)
    res["child"] = {"exit": r.returncode, "stdout_tail": r.stdout[-300:], "stderr_tail": r.stderr[-1000:]}
    try:
        rc = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9m1_suite.py"), "run", "gpu_tcs_P",
                             "P", "--lane", "gpu", "--group", "tcs", "--budget", "200"], cwd=ROOT, timeout=420,
                            env=env).returncode
        timed_out = False
    except subprocess.TimeoutExpired:
        rc, timed_out = None, True
    res.update(runner_exit=rc, runner_timeout_420s=timed_out,
               end=datetime.datetime.now(datetime.timezone.utc).isoformat())
    with open(os.path.join(out, "RESULT.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("ENG9M1 gpu step", line, "done", flush=True)


if __name__ == "__main__":
    if subprocess.run(["forge-gpu-lease-check", "--require-held"]).returncode != 0:
        raise SystemExit("not inside a held forge-gpu-run lease")
    main()
