"""ENG9B-F1 staged GPU lines (GBF8): write GPU_LINES.json, preflight a line, dry-run it, or run it.

  python3 -B -P scripts/eng9b_f1_gpu_line.py stage              write artifacts/eng9b_f1/GPU_LINES.json
  python3 -B -P scripts/eng9b_f1_gpu_line.py preflight <line>   L103 module checks, line dir absent, suite tree present
  python3 -B -P scripts/eng9b_f1_gpu_line.py dry <line>         FORGE_GPU_DRY_RUN=1 (exit 78) -> artifacts/eng9b_f1/gpu_dry/
  python3 -B -P scripts/eng9b_f1_gpu_line.py run <line>         preflight, then the staged command -> LINE_RUN.json

Exit 124 is a timeout, never a pass; 75 (lease not taken) may be retried only for a line with no RESULT.json, after the
lead moves artifacts/eng9b_f1/gpu/<line>/ to <line>.attempt<k>/.

Prior art: scripts/eng9b_gpu_line.py (round 1, copied and edited). No other prior art known to me.
"""
import datetime
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "artifacts/eng9b_f1")
BUILD_DIRS = {"E": "artifacts/eng9b/build", "SE": "artifacts/eng9b/build", "SF": "artifacts/eng9b_f1/build"}
TC_SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
TS_SO = "_tc_signal.cpython-312-x86_64-linux-gnu.so"
TCS_PARTS = 3
GIB = 1 << 30


def lines():
    out = {}
    for i in range(1, TCS_PARTS + 1):
        name = f"tcs_F_{i:02d}"
        out[name] = {
            "min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB, "gate": "GBF8", "builds": ["E", "SE", "SF"],
            "baseline_build": "SE (round 1 series artifacts/eng9b/suite/gpu_tcs_E, lines tcs_E_01 to _03)",
            "series": "gpu_tcs_F",
            "expect": "one budgeted part (200 s) of series gpu_tcs_F (group tcs: tc_signal/tests; lane gpu); a line after "
                      "the series completes prints 'already complete'",
            "estimate_s": "see run_time_basis",
            "command": f"forge-gpu-run --min 480 --max 540 --label eng9bf1-{name} -- timeout 500s "
                       f"python3 -B -P scripts/eng9b_f1_gpu_step.py {name}",
            "write_once": [f"artifacts/eng9b_f1/gpu/{name}/", "artifacts/eng9b_f1/suite/gpu_tcs_F/part_<n>/",
                           "/mnt/ForgeRealm/tmp/eng9bf1_pt/gpu_tcs_F_<n>/ (pytest basetemp)",
                           "/mnt/ForgeRealm/tmp/eng9bf1_tree_F (suite tree, rebuilt from git and the worktree, checked "
                           "against TREE_F.json)"],
            "preflight": f"python3 -B -P scripts/eng9b_f1_gpu_line.py preflight {name}"}
    return out


def run_time_basis():
    out = {}
    for i in range(1, TCS_PARTS + 1):
        d = os.path.join(ROOT, f"artifacts/eng9b/gpu/tcs_E_{i:02d}")
        r = json.load(open(os.path.join(d, "RESULT.json")))
        t = [datetime.datetime.fromisoformat(r[k]) for k in ("start", "end")]
        out[f"tcs_E_{i:02d}"] = {"step_s": round((t[1] - t[0]).total_seconds(), 1),
                                 "forge_exit": json.load(open(os.path.join(d, "LINE_RUN.json")))["forge_exit"]}
    return out


def stage():
    data = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cwd": "worktree root",
            "how_to_run": "python3 -B -P scripts/eng9b_f1_gpu_line.py run <line> (runs preflight, then exactly 'command')",
            "after_all": ["python3 -B -P scripts/eng9b_f1_gpu_verdict.py   (GBF8 -> artifacts/eng9b_f1/GPU_VERDICT.json)"],
            "run_time_basis": run_time_basis(),
            "order": "tcs_F_01, _02, _03 in order; a part after the series completes prints 'already complete'; if the "
                     "three parts do not complete it, the lead adds the next part number with the same command shape",
            "retry": "forge exit 75 (lease not taken) and only for a line with no RESULT.json: move "
                     "artifacts/eng9b_f1/gpu/<line>/ to artifacts/eng9b_f1/gpu/<line>.attempt<k>/ (never delete), then rerun; "
                     "any other exit is recorded and not retried",
            "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                     "RLIMIT_AS or touches CUDA_VISIBLE_DEVICES",
            "mutants": "none run on a GPU",
            "lines": lines()}
    with open(os.path.join(OUT, "GPU_LINES.json"), "x") as f:
        json.dump(data, f, indent=1)
    print("staged", len(data["lines"]), "lines")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def check_build(arm):
    rec = json.load(open(os.path.join(ROOT, BUILD_DIRS[arm], f"BUILD_{arm}.json")))
    so = TS_SO if rec["package"] == "tc_signal" else TC_SO
    got = sha(os.path.join(ROOT, rec["pkg"], rec["package"], so))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): Build {arm} package module {got} != receipt {rec['module_sha256']}")
    return got


def preflight(name):
    l = json.load(open(os.path.join(OUT, "GPU_LINES.json")))["lines"][name]
    if os.path.exists(os.path.join(OUT, "gpu", name)):
        raise SystemExit(f"REFUSED: artifacts/eng9b_f1/gpu/{name} exists (write-once)")
    pre = {"modules": {a: check_build(a) for a in l["builds"]}}
    subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9b_f1_suite.py"), "tree", "F"], check=True,
                   cwd=ROOT, capture_output=True)
    pre["tree"] = "/mnt/ForgeRealm/tmp/eng9bf1_tree_F"
    return pre


def dry(name):
    l = json.load(open(os.path.join(OUT, "GPU_LINES.json")))["lines"][name]
    pre = preflight(name)
    log = f"/mnt/ForgeRealm/tmp/eng9bf1_tmp/forge_dry_{name}.log"
    env = dict(os.environ, FORGE_GPU_DRY_RUN="1", FORGE_GPU_RUN_LOG=log)
    p = subprocess.run(l["command"].split(), cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    js = None
    for t in (p.stdout + p.stderr).splitlines():
        if "DRY RUN" in t:
            js = json.loads(t.split("DRY RUN", 1)[1])
    rec = {"line": name, "command": l["command"], "exit": p.returncode, "dry_run_json": js, "preflight": pre,
           "budget_ge_min": bool(js and js["budget"] >= js["min"]), "stdout": p.stdout[-600:], "stderr": p.stderr[-600:],
           "governor_or_lease_record": os.path.exists(log),
           "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    os.makedirs(os.path.join(OUT, "gpu_dry"), exist_ok=True)
    with open(os.path.join(OUT, "gpu_dry", name + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(name, "dry exit", p.returncode, "budget>=min", rec["budget_ge_min"], "record", rec["governor_or_lease_record"])
    return p.returncode


def run(name):
    l = json.load(open(os.path.join(OUT, "GPU_LINES.json")))["lines"][name]
    pre = preflight(name)
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    log = os.path.join(ROOT, f"logs/eng9b_f1_gpu_{name}.log")
    with open(log, "ab") as f:
        p = subprocess.run(l["command"].split(), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    res_path = os.path.join(OUT, "gpu", name, "RESULT.json")
    rec = {"line": name, "command": l["command"], "forge_exit": p.returncode, "inner_timeout": p.returncode == 124,
           "step_result_present": os.path.exists(res_path), "log": os.path.relpath(log, ROOT), "log_sha256": sha(log),
           "preflight": pre, "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    with open(os.path.join(OUT, "gpu", name, "LINE_RUN.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "stage":
        stage()
    elif cmd == "preflight":
        print(preflight(sys.argv[2]))
    elif cmd == "dry":
        sys.exit(0 if dry(sys.argv[2]) == 78 else 1)
    elif cmd == "run":
        run(sys.argv[2])
