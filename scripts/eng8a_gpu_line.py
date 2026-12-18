"""ENG8-A staged GPU lines: write GPU_LINES.json, preflight a line (outside the lease), dry-run it, or run it.

  python3 -B -P scripts/eng8a_gpu_line.py stage                write artifacts/eng8a/GPU_LINES.json
  python3 -B -P scripts/eng8a_gpu_line.py preflight <line>     L103 module check, line dir absent, suite tree present
  python3 -B -P scripts/eng8a_gpu_line.py dry <line>           FORGE_GPU_DRY_RUN=1 (exit 78) -> artifacts/eng8a/gpu_dry/
  python3 -B -P scripts/eng8a_gpu_line.py run <line>           preflight, then the staged command; records forge's exit,
                                                               the step's RESULT.json and the log's sha256
Each line's command is exactly `forge-gpu-run --min <s> --max 540 --label eng8a-<line> -- timeout <s>s python3 -B -P
scripts/eng8a_gpu_step.py <line>`, run from the worktree root. Exit 124 is a timeout, never a pass; 75/76/124 may be
retried after the lead moves the attempt's receipts to artifacts/eng8a/gpu/<line>.attempt<k>/.

Prior art: ENG5/ENG6 GPU line wrappers (this repo). No other prior art known to me.
"""
import datetime
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
GIB = 1 << 30
SUITE_LINES = 16


def lines():
    small = {"min": 120, "timeout": 300, "peak_host_bytes": 3 * GIB}
    out = {
        "ga3_B": dict(small, gate="GA3", expect="step 'next' RAISES 'CUDA error at from_host: out of memory' (the stale OOM)"),
        "ga3_E": dict(small, gate="GA3", expect="'oom' raises an out-of-memory error; 'next' is ok with values [2,2,2,2]"),
        "ga4_B": dict(small, min=180, gate="GA4 (Build B reference)",
                      expect="exclusion rows FAIL on B (NaN rows: the defect); the 6 finite-V record rows pass and save outputs"),
        "ga4_E": dict(small, min=180, gate="GA4", expect="all 12 rows pass"),
        "ga5_E": dict(small, min=180, gate="GA5 (GPU rows)", expect="all 5 rows pass"),
        "w1b_E": dict(small, gate="GA7 F05 (W1b)", expect="the row passes: device scores bitwise equal to the host model"),
        "cost_BE": dict(small, min=180, gate="R-A8 cost report (not a gate)",
                        expect="interleaved B,E,B,E children: masked SDPA median ms on both builds; E's causal_pv and matmul medians"),
        "mut_mA6": dict(small, gate="GA10 mA6", expect="both rows fail with marker ENG8_MUTANT_LINE mA6 (KILLED)"),
        "mut_mA7": dict(small, gate="GA10 mA7", expect="both rows fail with marker ENG8_MUTANT_LINE mA7 (KILLED)"),
        "mut_mA8": dict(small, gate="GA10 mA8", expect="the row fails with marker ENG8_MUTANT_LINE mA8 (KILLED)"),
        "mut_mA12": dict(small, gate="GA10 mA12", expect="the row fails with marker ENG8_MUTANT_LINE mA12 (KILLED)"),
    }
    for arm in ("B", "E"):
        for i in range(1, SUITE_LINES + 1):
            out[f"gpu_{arm}_{i:02d}"] = {"min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB, "gate": "GA9",
                                         "expect": f"one budgeted part (360 s) of series gpu_{arm}; a line after the "
                                                   "series completes prints 'already complete'"}
    for name, l in out.items():
        l["command"] = (f"forge-gpu-run --min {l['min']} --max 540 --label eng8a-{name} -- timeout {l['timeout']}s "
                        f"python3 -B -P scripts/eng8a_gpu_step.py {name}")
        l["write_once"] = [f"artifacts/eng8a/gpu/{name}/"] + (
            [f"artifacts/eng8a/suite/gpu_{name.split('_')[1]}/part_<n>/"] if name.startswith("gpu_") else []) + (
            [f"/tmp/eng8a_pt/gpu_{name}_<k>/ (pytest basetemp per row)"] if not name.startswith("gpu_") else
            [f"/tmp/eng8a_pt/gpu_{name.split('_')[1]}_<n>/"])
        l["preflight"] = f"python3 -B -P scripts/eng8a_gpu_line.py preflight {name}"
        l["post_device_steps"] = post_steps(name)
    return out


def post_steps(name):
    if name.startswith("ga3"):
        return ["GA3_CHILD records 'oom' and 'next' outcomes and messages (driven on CPU: HOST_PROOF.json ga3 rows)"]
    if name.startswith(("ga4", "ga5", "mut", "w1b")):
        return ["pytest rows: numpy readback via .numpy(), uint32 bit views, informative() nonzero/non-constant checks, "
                "np.array_equal (driven on constructed arrays: HOST_PROOF.json verdict rows)"]
    return ["eng8a_suite.py per-ID plugin (driven on CPU by GA8's cpu99 series)"]


def stage():
    data = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cwd": "worktree root",
            "how_to_run": "python3 -B -P scripts/eng8a_gpu_line.py run <line> (runs preflight, then exactly 'command')",
            "after_all": ["python3 -B -P scripts/eng8a_gpu_verdict.py   (GA3, GA4 incl. B-vs-E finite-V bitwise, GA5, "
                          "W1b, GPU mutants -> artifacts/eng8a/GPU_VERDICT.json)",
                          "python3 -B -P scripts/eng8a_compare.py gpu_B gpu_E artifacts/eng8a/GA9_GPU_COMPARE.json"],
            "retry": "forge exit 75, 76 or inner 124: move artifacts/eng8a/gpu/<line>/ to artifacts/eng8a/gpu/<line>.attempt<k>/ "
                     "(never delete), then rerun; any other exit is recorded and not retried",
            "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                     "RLIMIT_AS or touches CUDA_VISIBLE_DEVICES",
            "lines": lines()}
    with open(os.path.join(ROOT, "artifacts/eng8a/GPU_LINES.json"), "w") as f:
        json.dump(data, f, indent=1)
    print("staged", len(data["lines"]), "lines")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def preflight_arm(arm):
    rec = json.load(open(os.path.join(ROOT, f"artifacts/eng8a/build/BUILD_{arm}.json")))
    got = sha(os.path.join(ROOT, f"tensor_cuda/build-eng8a/{arm}/pkg/tensor_cuda", SO))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): Build {arm} package module {got} != receipt {rec['module_sha256']}")
    return {"module_sha256": got}


def preflight(name):
    if os.path.exists(os.path.join(ROOT, "artifacts/eng8a/gpu", name)):
        raise SystemExit(f"REFUSED: artifacts/eng8a/gpu/{name} exists (write-once)")
    arm = name.split("_")[1]
    if arm == "BE":
        return {a: preflight_arm(a) for a in ("B", "E")}
    if name.startswith("gpu_"):
        subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8a_suite.py"), "tree", arm],
                       check=True, cwd=ROOT)
        return {"tree": f"/tmp/eng8a_tree_{arm}"}
    if arm in ("B", "E"):
        return preflight_arm(arm)
    res = json.load(open(os.path.join(ROOT, "artifacts/eng8a/MUTANT_RESULTS.json")))["mutants"][arm]["pkg"]
    got = sha(os.path.join(res["pkg"], "tensor_cuda", SO))
    if got != res["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): mutant {arm} module {got} != receipt")
    return {"module_sha256": got, "pkg": res["pkg"]}


def dry(name):
    l = json.load(open(os.path.join(ROOT, "artifacts/eng8a/GPU_LINES.json")))["lines"][name]
    pre = preflight(name)
    env = dict(os.environ, FORGE_GPU_DRY_RUN="1", FORGE_GPU_RUN_LOG=f"/tmp/eng8a_tmp/fgr_dry_{name}.log")
    p = subprocess.run(l["command"].split(), cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    js = None
    for t in (p.stdout + p.stderr).splitlines():
        if "DRY RUN" in t:
            js = json.loads(t.split("DRY RUN", 1)[1])
    rec = {"line": name, "command": l["command"], "exit": p.returncode, "dry_run_json": js, "preflight": pre,
           "budget_ge_min": bool(js and js["budget"] >= js["min"]), "stdout": p.stdout[-600:], "stderr": p.stderr[-600:],
           "governor_or_lease_record": os.path.exists(f"/tmp/eng8a_tmp/fgr_dry_{name}.log"),
           "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    os.makedirs(os.path.join(ROOT, "artifacts/eng8a/gpu_dry"), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng8a/gpu_dry", name + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(name, "dry exit", p.returncode, "budget>=min", rec["budget_ge_min"])
    return p.returncode


def run(name):
    l = json.load(open(os.path.join(ROOT, "artifacts/eng8a/GPU_LINES.json")))["lines"][name]
    pre = preflight(name)
    log = os.path.join(ROOT, f"logs/eng8a_gpu_{name}.log")
    with open(log, "ab") as f:
        p = subprocess.run(l["command"].split(), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    res_path = os.path.join(ROOT, "artifacts/eng8a/gpu", name, "RESULT.json")
    rec = {"line": name, "command": l["command"], "forge_exit": p.returncode, "inner_timeout": p.returncode == 124,
           "step_result_present": os.path.exists(res_path), "log": os.path.relpath(log, ROOT), "log_sha256": sha(log),
           "preflight": pre, "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng8a/gpu", name, "LINE_RUN.json"), "w") as f:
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
