"""ENG8-H staged GPU lines (copied from ENG8-H scripts/eng8h_gpu_line.py, changes in COPIED_SCRIPTS.json): write GPU_LINES.json, preflight a line (outside the lease), dry-run it, or run it.

  python3 -B -P scripts/eng8h_gpu_line.py stage                write artifacts/eng8h/GPU_LINES.json
  python3 -B -P scripts/eng8h_gpu_line.py preflight <line>     L103 module check, line dir absent, suite tree present
  python3 -B -P scripts/eng8h_gpu_line.py dry <line>           FORGE_GPU_DRY_RUN=1 (exit 78) -> artifacts/eng8h/gpu_dry/
  python3 -B -P scripts/eng8h_gpu_line.py run <line>           preflight, then the staged command; records forge's exit,
                                                               the step's RESULT.json and the log's sha256
Each line's command is exactly `forge-gpu-run --min <s> --max 540 --label eng8h-<line> -- timeout <s>s python3 -B -P
scripts/eng8h_gpu_step.py <line>`, run from the worktree root. Exit 124 is a timeout, never a pass; 75/76/124 may be
retried after the lead moves the attempt's receipts to artifacts/eng8h/gpu/<line>.attempt<k>/.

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
SUITE_LINES = 28


def lines():
    small = {"min": 180, "timeout": 300, "peak_host_bytes": 3 * GIB}
    out = {
        "gh5_E": dict(small, gate="GH5", expect="Build E only: each of the 19 GH5_ROWS (scripts/eng8h_gpu_step.py) raises its "
                      "registered refusal with 0 launch, copy, fill and cuBLAS calls; adam_step/axpy_ rows: every CUDA "
                      "operand's bytes and revision unchanged"),
        "cost_BE": dict(small, gate="GH9 (R-H9 cost report, no bar)",
                        expect="interleaved B,E,B,E children: decode-cell (apa_selective_attention L=1, S=4096, bf16) and "
                               "GEMV-cell (int4_linear_fused M=1, N=K=4096) median ms on both builds"),
    }
    for arm in ("E", "B"):
        for i in range(1, SUITE_LINES + 1):
            out[f"gpu_{arm}_{i:02d}"] = {"min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB, "gate": "GH7",
                                         "expect": f"one budgeted part (200 s) of series gpu_{arm}; a line after the "
                                                   "series completes prints 'already complete'" + (
                                             "; refuses unless series gpu_E is complete and none of its failures "
                                             "carries G's refusal text (R-H8 interlock)" if arm == "B" else "")}
    for name, l in out.items():
        l["command"] = (f"forge-gpu-run --min {l['min']} --max 540 --label eng8h-{name} -- timeout {l['timeout']}s "
                        f"python3 -B -P scripts/eng8h_gpu_step.py {name}")
        l["write_once"] = [f"artifacts/eng8h/gpu/{name}/"] + (
            [f"artifacts/eng8h/suite/gpu_{name.split('_')[1]}/part_<n>/",
             f"/tmp/eng8h_pt/gpu_{name.split('_')[1]}_<n>/ (pytest basetemp)"] if name.startswith("gpu_") else
            ["/tmp/eng8h_gpu_shim/, /tmp/eng8h_gpu_tmp/ (probe scratch, rewritten)"] if name == "gh5_E" else [])
        l["preflight"] = f"python3 -B -P scripts/eng8h_gpu_line.py preflight {name}"
        l["post_device_steps"] = post_steps(name)
    return out


def post_steps(name):
    if name == "gh5_E":
        return ["eng8h_probe.py child summary (outcome, message, per-function counts, operand states) and "
                "eng8h_gpu_verdict.py GH5 checks (driven on the stand-in rows and on constructed pass/fail results: "
                "HOST_PROOF.json)"]
    if name == "cost_BE":
        return ["COST_CHILD timing loop and median (driven under the stand-in: HOST_PROOF.json cost rows)"]
    return ["eng8h_suite.py per-ID plugin and merge (driven on CPU by GH6's series); the gpu_B interlock "
            "(driven on constructed series: HOST_PROOF.json)"]


def stage():
    data = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cwd": "worktree root",
            "how_to_run": "python3 -B -P scripts/eng8h_gpu_line.py run <line> (runs preflight, then exactly 'command')",
            "after_all": ["python3 -B -P scripts/eng8h_gpu_verdict.py   (GH5 and the GH9 cost summary -> "
                          "artifacts/eng8h/GPU_VERDICT.json)",
                          "python3 -B -P scripts/eng8h_compare.py gpu_B gpu_E artifacts/eng8h/GH7_GPU_COMPARE.json"],
            "order": "gh5_E and cost_BE first; then gpu_E_01.. until series gpu_E is complete; then gpu_B_01..; a gpu_B "
                     "line refuses while gpu_E is incomplete or any gpu_E failure carries G's refusal text",
            "retry": "forge exit 75, 76 or inner 124: move artifacts/eng8h/gpu/<line>/ to artifacts/eng8h/gpu/<line>.attempt<k>/ "
                     "(never delete), then rerun; any other exit is recorded and not retried",
            "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                     "RLIMIT_AS or touches CUDA_VISIBLE_DEVICES",
            "lines": lines()}
    with open(os.path.join(ROOT, "artifacts/eng8h/GPU_LINES.json"), "w") as f:
        json.dump(data, f, indent=1)
    print("staged", len(data["lines"]), "lines")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def preflight_arm(arm):
    rec = json.load(open(os.path.join(ROOT, f"artifacts/eng8h/build/BUILD_{arm}.json")))
    got = sha(os.path.join(ROOT, f"tensor_cuda/build-eng8h/{arm}/pkg/tensor_cuda", SO))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): Build {arm} package module {got} != receipt {rec['module_sha256']}")
    return {"module_sha256": got}


def preflight(name):
    if os.path.exists(os.path.join(ROOT, "artifacts/eng8h/gpu", name)):
        raise SystemExit(f"REFUSED: artifacts/eng8h/gpu/{name} exists (write-once)")
    arm = name.split("_")[1]
    if name.startswith("gpu_"):
        subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8h_suite.py"), "tree", arm],
                       check=True, cwd=ROOT, capture_output=True)
        return {"tree": f"/tmp/eng8h_tree_{arm}", "module": preflight_arm(arm)}
    if arm == "BE":
        return {a: preflight_arm(a) for a in ("B", "E")}
    return preflight_arm(arm)


def dry(name):
    l = json.load(open(os.path.join(ROOT, "artifacts/eng8h/GPU_LINES.json")))["lines"][name]
    pre = preflight(name)
    env = dict(os.environ, FORGE_GPU_DRY_RUN="1", FORGE_GPU_RUN_LOG=f"/tmp/eng8h_tmp/fgr_dry_{name}.log")
    p = subprocess.run(l["command"].split(), cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    js = None
    for t in (p.stdout + p.stderr).splitlines():
        if "DRY RUN" in t:
            js = json.loads(t.split("DRY RUN", 1)[1])
    rec = {"line": name, "command": l["command"], "exit": p.returncode, "dry_run_json": js, "preflight": pre,
           "budget_ge_min": bool(js and js["budget"] >= js["min"]), "stdout": p.stdout[-600:], "stderr": p.stderr[-600:],
           "governor_or_lease_record": os.path.exists(f"/tmp/eng8h_tmp/fgr_dry_{name}.log"),
           "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    os.makedirs(os.path.join(ROOT, "artifacts/eng8h/gpu_dry"), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng8h/gpu_dry", name + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(name, "dry exit", p.returncode, "budget>=min", rec["budget_ge_min"])
    return p.returncode


def run(name):
    l = json.load(open(os.path.join(ROOT, "artifacts/eng8h/GPU_LINES.json")))["lines"][name]
    pre = preflight(name)
    log = os.path.join(ROOT, f"logs/eng8h_gpu_{name}.log")
    with open(log, "ab") as f:
        p = subprocess.run(l["command"].split(), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    res_path = os.path.join(ROOT, "artifacts/eng8h/gpu", name, "RESULT.json")
    rec = {"line": name, "command": l["command"], "forge_exit": p.returncode, "inner_timeout": p.returncode == 124,
           "step_result_present": os.path.exists(res_path), "log": os.path.relpath(log, ROOT), "log_sha256": sha(log),
           "preflight": pre, "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng8h/gpu", name, "LINE_RUN.json"), "w") as f:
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
