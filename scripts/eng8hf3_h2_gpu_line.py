"""ENG8H-F3 A1-4 (Build H2; scripts/eng8hf3_gpu_line.py with lines, arms and receipt names changed to H2). ENG8H-F3 text: staged GPU lines (scripts/eng8hf2_gpu_line.py with lines, arms and paths changed; ENG8H-F2 text: adapted from scripts/eng8hf1_gpu_line.py): write GPU_LINES_H2.json, preflight a line (outside
the lease), dry-run it, or run it.

  python3 -B -P scripts/eng8hf3_h2_gpu_line.py stage              write artifacts/eng8h_f3/GPU_LINES_H2.json
  python3 -B -P scripts/eng8hf3_h2_gpu_line.py preflight <line>   L103 module check, line dir absent, suite tree present
  python3 -B -P scripts/eng8hf3_h2_gpu_line.py dry <line>         FORGE_GPU_DRY_RUN=1 (exit 78) -> artifacts/eng8h_f3/gpu_dry_H2/
  python3 -B -P scripts/eng8hf3_h2_gpu_line.py run <line>         preflight, then the staged command; records forge's exit,
                                                               the step's RESULT.json and the log's sha256
Each line's command is exactly `forge-gpu-run --min <s> --max 540 --label eng8hf3-<line> -- timeout <s>s python3 -B -P
scripts/eng8hf3_h2_gpu_step.py <line>`, run from the worktree root. Exit 124 is a timeout, never a pass; 75/76/124 may be
retried after the lead moves the attempt's receipts to artifacts/eng8h_f3/gpu/<line>.attempt<k>/.

Prior art: ENG5/ENG6/ENG8-A/ENG8-H/ENG8H-F1 GPU line wrappers (this repo). No other prior art known to me.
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
RECEIPTS = {"F": "artifacts/eng8h_f1/build/BUILD_F.json", "H2": "artifacts/eng8h_f3/build/BUILD_H2.json"}


def lines():
    small = {"min": 180, "timeout": 300, "peak_host_bytes": 3 * GIB}
    out = {
        "gh5_H2": dict(small, gate="GHH5 GH5 on H2",
                      expect="Build H2 only: each of the 21 rows (scripts/eng8hf3_h2_gpu_step.py GH5_ROWS) raises exactly its "
                             "registered message with 0 launch, configuration-push, fill, copy, cuBLAS and "
                             "cudaFuncSetAttribute calls; every CUDA operand's bytes and revision unchanged",
                      estimate_s="30 (F's gh5_F in T22, 21 rows)"),
        "cost_FH2": dict(small, gate="GHH5 cost line, F and H2 (report only, no bar)",
                        expect="interleaved F, H2, F, H2, F, H2 children: decode-cell (apa_selective_attention L=1, S=4096, "
                               "bf16) and GEMV-cell (int4_linear_fused M=1, N=K=4096) forward medians, and the two "
                               "backward cells' median Tensor.backward() wall time",
                        estimate_s="40 (F1's cost_BEF: 6 s for 6 children of two forward cells; the backward cells add "
                                   "70 backward calls per child)"),
    }
    for i in range(1, SUITE_LINES + 1):
        out[f"gpu_H2_{i:02d}"] = {"min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB,
                                 "gate": "GHH5 suite per test ID, F (T22) against H2",
                                 "expect": "one budgeted part (200 s) of series gpu_H2; a line after the series "
                                           "completes prints 'already complete'",
                                 "estimate_s": "<= 470 (F's gpu_F parts in T22 ran 202, 202 and 84 s inside the step's "
                                               "470 s runner timeout; 3 parts completed the series)"}
    for name, l in out.items():
        l["command"] = (f"forge-gpu-run --min {l['min']} --max 540 --label eng8hf3-{name} -- timeout {l['timeout']}s "
                        f"python3 -B -P scripts/eng8hf3_h2_gpu_step.py {name}")
        l["write_once"] = [f"artifacts/eng8h_f3/gpu/{name}/"] + (
            ["artifacts/eng8h_f3/suite/gpu_H2/part_<n>/", "/tmp/eng8hf3_pt/gpu_H2_<n>/ (pytest basetemp)"]
            if name.startswith("gpu_") else
            ["/tmp/eng8hf3_gpu_shim/, /tmp/eng8hf3_gpu_tmp/ (probe scratch, rewritten)"] if name == "gh5_H2" else [])
        l["preflight"] = f"python3 -B -P scripts/eng8hf3_h2_gpu_line.py preflight {name}"
        l["post_device_steps"] = post_steps(name)
    return out


def post_steps(name):
    if name == "gh5_H2":
        return ["eng8h_probe.py child summary (outcome, message, per-function counts, operand states) and "
                "eng8hf3_h2_gpu_verdict.py GH5 checks, driven on the stand-in rows and on constructed pass/fail results "
                "(HOST_PROOF_H2.json)"]
    if name == "cost_FH2":
        return ["COST_CHILD timing loops and medians (forward and backward cells), driven under the stand-in on F and "
                "H (HOST_PROOF_H2.json), and eng8hf3_h2_gpu_verdict.gh9 on a constructed result"]
    return ["eng8hf3_suite.py per-ID plugin and merge (driven on CPU by the cpu99_H2 / cpuempty_H2 series) and "
            "eng8hf3_compare.py --gate --lane gpu, driven on a constructed gpu_H2 series (HOST_PROOF_H2.json)"]


def stage():
    data = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cwd": "worktree root",
            "how_to_run": "python3 -B -P scripts/eng8hf3_h2_gpu_line.py run <line> (runs preflight, then exactly 'command')",
            "after_all": ["python3 -B -P scripts/eng8hf3_h2_gpu_verdict.py   (GH5 and the cost summary -> "
                          "artifacts/eng8h_f3/GPU_VERDICT_H2.json)",
                          "python3 -B -P scripts/eng8hf3_compare.py artifacts/eng8h_f1/suite/gpu_F "
                          "artifacts/eng8h_f3/suite/gpu_H2 artifacts/eng8h_f3/GHH5_GPU_COMPARE_H2.json --gate --lane gpu"],
            "order": "gh5_H2 and cost_FH2 first; then gpu_H2_01.. until series gpu_H2 is complete (F's gpu_F took 3 "
                     "parts); later lines print 'already complete'",
            "retry": "forge exit 75, 76 or inner 124: move artifacts/eng8h_f3/gpu/<line>/ to "
                     "artifacts/eng8h_f3/gpu/<line>.attempt<k>/ (never delete), then rerun; any other exit is recorded "
                     "and not retried",
            "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                     "RLIMIT_AS or touches CUDA_VISIBLE_DEVICES",
            "mutants": "none staged: no mutant build runs on a GPU",
            "lines": lines()}
    with open(os.path.join(ROOT, "artifacts/eng8h_f3/GPU_LINES_H2.json"), "w") as f:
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
    if os.path.exists(os.path.join(ROOT, "artifacts/eng8h_f3/gpu", name)):
        raise SystemExit(f"REFUSED: artifacts/eng8h_f3/gpu/{name} exists (write-once)")
    if name.startswith("gpu_H2_"):
        subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8hf3_suite.py"), "tree", "H2"],
                       check=True, cwd=ROOT, capture_output=True)
        return {"tree": "/tmp/eng8hf3_tree_H2", "module": preflight_arm("H2")}
    if name == "cost_FH2":
        return {a: preflight_arm(a) for a in ("F", "H2")}
    return preflight_arm("H2")


def dry(name):
    l = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f3/GPU_LINES_H2.json")))["lines"][name]
    pre = preflight(name)
    log = f"/tmp/eng8hf3_tmp/fgr_dry_{name}.log"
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
    os.makedirs(os.path.join(ROOT, "artifacts/eng8h_f3/gpu_dry_H2"), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng8h_f3/gpu_dry_H2", name + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(name, "dry exit", p.returncode, "budget>=min", rec["budget_ge_min"], "record", rec["governor_or_lease_record"])
    return p.returncode


def run(name):
    l = json.load(open(os.path.join(ROOT, "artifacts/eng8h_f3/GPU_LINES_H2.json")))["lines"][name]
    pre = preflight(name)
    log = os.path.join(ROOT, f"logs/eng8hf3_gpu_{name}.log")
    with open(log, "ab") as f:
        p = subprocess.run(l["command"].split(), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    res_path = os.path.join(ROOT, "artifacts/eng8h_f3/gpu", name, "RESULT.json")
    rec = {"line": name, "command": l["command"], "forge_exit": p.returncode, "inner_timeout": p.returncode == 124,
           "step_result_present": os.path.exists(res_path), "log": os.path.relpath(log, ROOT), "log_sha256": sha(log),
           "preflight": pre, "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng8h_f3/gpu", name, "LINE_RUN.json"), "w") as f:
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
