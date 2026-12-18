"""ENG8H-F1 staged GPU lines (adapted from scripts/eng8h_gpu_line.py): write GPU_LINES.json, preflight a line (outside
the lease), dry-run it, or run it.

  python3 -B -P scripts/eng8hf1_gpu_line.py stage              write artifacts/eng8h_f1/GPU_LINES.json
  python3 -B -P scripts/eng8hf1_gpu_line.py preflight <line>   L103 module check, line dir absent, suite tree present
  python3 -B -P scripts/eng8hf1_gpu_line.py dry <line>         FORGE_GPU_DRY_RUN=1 (exit 78) -> artifacts/eng8h_f1/gpu_dry/
  python3 -B -P scripts/eng8hf1_gpu_line.py run <line>         preflight, then the staged command; records forge's exit,
                                                               the step's RESULT.json and the log's sha256
Each line's command is exactly `forge-gpu-run --min <s> --max 540 --label eng8hf1-<line> -- timeout <s>s python3 -B -P
scripts/eng8hf1_gpu_step.py <line>`, run from the worktree root. Exit 124 is a timeout, never a pass; 75/76/124 may be
retried after the lead moves the attempt's receipts to artifacts/eng8h_f1/gpu/<line>.attempt<k>/.

Prior art: ENG5/ENG6/ENG8-A/ENG8-H GPU line wrappers (this repo). No other prior art known to me.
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
SUITE_LINES = 6
RECEIPTS = {"B": "artifacts/eng8h/build/BUILD_B.json", "E": "artifacts/eng8h/build/BUILD_E.json",
            "F": "artifacts/eng8h_f1/build/BUILD_F.json"}


def lines():
    small = {"min": 180, "timeout": 300, "peak_host_bytes": 3 * GIB}
    out = {
        "gh5_F": dict(small, gate="GHF8 GH5 (with R-HF5's two mixed matmul rows)",
                      expect="Build F only: each of the 21 rows (scripts/eng8hf1_gpu_step.py GH5_ROWS) raises exactly its "
                             "registered message with 0 launch, configuration-push, fill, copy, cuBLAS and "
                             "cudaFuncSetAttribute calls; every CUDA operand's bytes and revision unchanged",
                      estimate_s="30 (ENG8-H's gh5_E: 30 s for 19 rows)"),
        "cost_BEF": dict(small, gate="GHF8 GH9 cost (report only, no bar)",
                         expect="interleaved B, E, F, B, E, F children: decode-cell (apa_selective_attention L=1, "
                                "S=4096, bf16) and GEMV-cell (int4_linear_fused M=1, N=K=4096) median ms",
                         estimate_s="6 (ENG8-H's cost_BE: 4 s for 4 children)"),
    }
    for i in range(1, SUITE_LINES + 1):
        out[f"gpu_F_{i:02d}"] = {"min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB, "gate": "GHF8 GH7",
                                 "expect": "one budgeted part (200 s) of series gpu_F; a line after the series "
                                           "completes prints 'already complete'",
                                 "estimate_s": "<= 470 (ENG8-H's gpu_E parts ran 214, 209 and 149 s inside the step's "
                                               "470 s runner timeout; 3 parts completed the series)"}
    for name, l in out.items():
        l["command"] = (f"forge-gpu-run --min {l['min']} --max 540 --label eng8hf1-{name} -- timeout {l['timeout']}s "
                        f"python3 -B -P scripts/eng8hf1_gpu_step.py {name}")
        l["write_once"] = [f"artifacts/eng8h_f1/gpu/{name}/"] + (
            ["artifacts/eng8h_f1/suite/gpu_F/part_<n>/", "/tmp/eng8hf1_pt/gpu_F_<n>/ (pytest basetemp)"]
            if name.startswith("gpu_") else
            ["/tmp/eng8hf1_gpu_shim/, /tmp/eng8hf1_gpu_tmp/ (probe scratch, rewritten)"] if name == "gh5_F" else [])
        l["preflight"] = f"python3 -B -P scripts/eng8hf1_gpu_line.py preflight {name}"
        l["post_device_steps"] = post_steps(name)
    return out


def post_steps(name):
    if name == "gh5_F":
        return ["eng8h_probe.py child summary (outcome, message, per-function counts, operand states) and "
                "eng8hf1_gpu_verdict.py GH5 checks, driven on the stand-in rows and on constructed pass/fail results "
                "(HOST_PROOF.json)"]
    if name == "cost_BEF":
        return ["COST_CHILD timing loop and median, driven under the stand-in on B, E and F (HOST_PROOF.json), and "
                "eng8hf1_gpu_verdict.gh9 on a constructed result"]
    return ["eng8hf1_suite.py per-ID plugin and merge (driven on CPU by the cpu99_F / cpuempty_F series) and "
            "eng8hf1_compare.py --gate --lane gpu, driven on a constructed gpu_F series (HOST_PROOF.json)"]


def stage():
    data = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cwd": "worktree root",
            "how_to_run": "python3 -B -P scripts/eng8hf1_gpu_line.py run <line> (runs preflight, then exactly 'command')",
            "after_all": ["python3 -B -P scripts/eng8hf1_gpu_verdict.py   (GH5 and the GH9 cost summary -> "
                          "artifacts/eng8h_f1/GPU_VERDICT.json)",
                          "python3 -B -P scripts/eng8hf1_compare.py artifacts/eng8h/suite/gpu_E "
                          "artifacts/eng8h_f1/suite/gpu_F artifacts/eng8h_f1/GHF8_GH7_GPU_COMPARE.json --gate --lane gpu"],
            "order": "gh5_F and cost_BEF first; then gpu_F_01.. until series gpu_F is complete (ENG8-H's gpu_E took 3 "
                     "parts); later lines print 'already complete'",
            "retry": "forge exit 75, 76 or inner 124: move artifacts/eng8h_f1/gpu/<line>/ to "
                     "artifacts/eng8h_f1/gpu/<line>.attempt<k>/ (never delete), then rerun; any other exit is recorded "
                     "and not retried",
            "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                     "RLIMIT_AS or touches CUDA_VISIBLE_DEVICES",
            "mutants": "none staged: no mutant build runs on a GPU",
            "lines": lines()}
    with open(os.path.join(ROOT, "artifacts/eng8h_f1/GPU_LINES.json"), "w") as f:
        json.dump(data, f, indent=1)
    print("staged", len(data["lines"]), "lines")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def preflight_arm(arm):
    rec = json.load(open(os.path.join(ROOT, RECEIPTS[arm])))
    got = sha(os.path.join(ROOT, f"tensor_cuda/build-eng8h/{arm}/pkg/tensor_cuda", SO))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): Build {arm} package module {got} != receipt {rec['module_sha256']}")
    return {"module_sha256": got}


def preflight(name):
    if os.path.exists(os.path.join(ROOT, "artifacts/eng8h_f1/gpu", name)):
        raise SystemExit(f"REFUSED: artifacts/eng8h_f1/gpu/{name} exists (write-once)")
    if name.startswith("gpu_F_"):
        subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf1_suite.py"), "tree", "F"],
                       check=True, cwd=ROOT, capture_output=True)
        return {"tree": "/tmp/eng8hf1_tree_F", "module": preflight_arm("F")}
    if name == "cost_BEF":
        return {a: preflight_arm(a) for a in ("B", "E", "F")}
    return preflight_arm("F")


def dry(name):
    l = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f1/GPU_LINES.json")))["lines"][name]
    pre = preflight(name)
    log = f"/tmp/eng8hf1_tmp/fgr_dry_{name}.log"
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
    os.makedirs(os.path.join(ROOT, "artifacts/eng8h_f1/gpu_dry"), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng8h_f1/gpu_dry", name + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(name, "dry exit", p.returncode, "budget>=min", rec["budget_ge_min"], "record", rec["governor_or_lease_record"])
    return p.returncode


def run(name):
    l = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f1/GPU_LINES.json")))["lines"][name]
    pre = preflight(name)
    log = os.path.join(ROOT, f"logs/eng8hf1_gpu_{name}.log")
    with open(log, "ab") as f:
        p = subprocess.run(l["command"].split(), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    res_path = os.path.join(ROOT, "artifacts/eng8h_f1/gpu", name, "RESULT.json")
    rec = {"line": name, "command": l["command"], "forge_exit": p.returncode, "inner_timeout": p.returncode == 124,
           "step_result_present": os.path.exists(res_path), "log": os.path.relpath(log, ROOT), "log_sha256": sha(log),
           "preflight": pre, "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng8h_f1/gpu", name, "LINE_RUN.json"), "w") as f:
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
