"""ENG9-B staged GPU lines (adapted from scripts/eng8m1r2_gpu_line.py: lines, builds, receipts and scratch changed):
write GPU_LINES.json, preflight a line (outside the lease), dry-run it, or run it.

  python3 -B -P scripts/eng9b_gpu_line.py stage              write artifacts/eng9b/GPU_LINES.json
  python3 -B -P scripts/eng9b_gpu_line.py preflight <line>   L103 module checks, line dir absent, suite tree present
  python3 -B -P scripts/eng9b_gpu_line.py dry <line>         FORGE_GPU_DRY_RUN=1 (exit 78) -> artifacts/eng9b/gpu_dry/
  python3 -B -P scripts/eng9b_gpu_line.py run <line>         preflight, then the staged command; records forge's exit,
                                                            the step's RESULT.json and the log's sha256
Each line's command is exactly `forge-gpu-run --min <s> --max 540 --label eng9b-<line> -- timeout <s>s python3 -B -P
scripts/eng9b_gpu_step.py <line>`, run from the worktree root. Exit 124 is a timeout, never a pass; 75 (lease not
taken) may be retried, only for a line with no RESULT.json, after the lead moves artifacts/eng9b/gpu/<line>/ to
artifacts/eng9b/gpu/<line>.attempt<k>/ (never delete).

Prior art: ENG5/ENG6/ENG8-A/ENG8-H/ENG8-M1 GPU line wrappers (this repo). No other prior art known to me.
"""
import datetime
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "artifacts/eng9b")
TC_SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
TS_SO = "_tc_signal.cpython-312-x86_64-linux-gnu.so"
PARTS = 5
TCS_PARTS = 3
GIB = 1 << 30


def lines():
    small = {"min": 180, "timeout": 300, "peak_host_bytes": 3 * GIB}
    out = {
        "gb3": dict(small, gate="GB3", builds=["B", "E"],
                    expect="E: each apa_gemm_selective_* entry refuses row0 = 2^63-1 (causal, bf16 [1,1,1,4]) with the "
                           "exact existing message; on B and E, the in-range causal and the non-causal call at bf16 "
                           "[1,1,1,4] and at q [1,2,4,8] k/v [1,1,8,8] (Lq 8, row0 4) return outputs of equal dtype and "
                           "shape, bitwise equal on same-width unsigned views; inputs and each row's largest output "
                           "nonzero and non-constant (L19)",
                    estimate_s="under 60 (two children, 15 small calls each)"),
        "gb4": dict(small, gate="GB4 with mutant mT1", builds=["E", "MT1", "B"],
                    expect="ported test_int4_linear.py 3 passed on E; the base file 3 passed on MT1 (mT1 survives) and "
                           "on B; the ported file fails on MT1 (mT1 killed); the mT1 marker on stderr in both MT1 rows; "
                           "E's int4_dequant equals D1 bitwise, nonzero and non-constant (L19)",
                    estimate_s="under 90 (four pytest children of 3 tests each, two int4 children)"),
    }
    for arm in ("B", "E"):
        for i in range(1, PARTS + 1):
            out[f"gpu_{arm}_{i:02d}"] = {
                "min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB, "gate": "GB8", "builds": [arm, "S" + arm],
                "series": f"gpu_{arm}",
                "expect": f"one budgeted part (200 s) of series gpu_{arm} (group core: tensor_cuda/tests, tests; lane "
                          f"gpu); a line after the series completes prints 'already complete'",
                "estimate_s": "<= 470 (ENG8-M1 r2's gpu_P2 parts at the same budget: 3 parts for 7,094 IDs)"}
        for i in range(1, TCS_PARTS + 1):
            out[f"tcs_{arm}_{i:02d}"] = {
                "min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB, "gate": "GB8", "builds": [arm, "S" + arm],
                "series": f"gpu_tcs_{arm}",
                "expect": f"one budgeted part (200 s) of series gpu_tcs_{arm} (group tcs: tc_signal/tests; lane gpu); a "
                          f"line after the series completes prints 'already complete'",
                "estimate_s": "<= 470 (no recorded tc_signal GPU suite time at this budget; the lead adds parts if "
                              "the series is incomplete)"}
    for name, l in out.items():
        l["command"] = (f"forge-gpu-run --min {l['min']} --max 540 --label eng9b-{name} -- timeout {l['timeout']}s "
                        f"python3 -B -P scripts/eng9b_gpu_step.py {name}")
        if name.startswith(("gpu_", "tcs_")):
            arm = name.split("_")[1]
            extra = [f"artifacts/eng9b/suite/{l['series']}/part_<n>/", f"/tmp/eng9b_pt/{l['series']}_<n>/ (pytest basetemp)",
                     f"/tmp/eng9b_tree_{arm} (suite tree, rebuilt from git and checked against TREE_{arm}.json)"]
        else:
            extra = ["/tmp/eng9b_tmp/gpu/ (child scratch)"] + (["/tmp/eng9b_pt/gb4_<row>/ (pytest basetemp)"]
                                                               if name == "gb4" else [])
        l["write_once"] = [f"artifacts/eng9b/gpu/{name}/"] + extra
        l["preflight"] = f"python3 -B -P scripts/eng9b_gpu_line.py preflight {name}"
    return out


def stage():
    data = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cwd": "worktree root",
            "how_to_run": "python3 -B -P scripts/eng9b_gpu_line.py run <line> (runs preflight, then exactly 'command')",
            "after_all": ["python3 -B -P scripts/eng9b_gpu_verdict.py   (GB3, GB4 with mT1, GB8 -> "
                          "artifacts/eng9b/GPU_VERDICT.json)"],
            "order": "gb3 and gb4 first; then gpu_B_01.. and gpu_E_01.. alternately until both core series are "
                     "complete, then tcs_B_01.. and tcs_E_01.. the same way; later parts print 'already complete'; if "
                     "the staged parts do not complete a series, the lead adds the next part number with the same "
                     "command shape (recorded in LEAD_RUN_ADDED.json)",
            "retry": "forge exit 75 (lease not taken) and only for a line with no RESULT.json: move "
                     "artifacts/eng9b/gpu/<line>/ to artifacts/eng9b/gpu/<line>.attempt<k>/ (never delete), then rerun; "
                     "any other exit is recorded and not retried",
            "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                     "RLIMIT_AS or touches CUDA_VISIBLE_DEVICES",
            "mutants": "mT1 (Build MT1) runs inside gb4; no other mutant runs on a GPU",
            "lines": lines()}
    with open(os.path.join(OUT, "GPU_LINES.json"), "x") as f:
        json.dump(data, f, indent=1)
    print("staged", len(data["lines"]), "lines")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def check_build(arm):
    rec = json.load(open(os.path.join(OUT, "build", f"BUILD_{arm}.json")))
    so = TS_SO if rec["package"] == "tc_signal" else TC_SO
    got = sha(os.path.join(ROOT, rec["pkg"], rec["package"], so))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): Build {arm} package module {got} != receipt {rec['module_sha256']}")
    return got


def preflight(name):
    l = json.load(open(os.path.join(OUT, "GPU_LINES.json")))["lines"][name]
    if os.path.exists(os.path.join(OUT, "gpu", name)):
        raise SystemExit(f"REFUSED: artifacts/eng9b/gpu/{name} exists (write-once)")
    pre = {"modules": {a: check_build(a) for a in l["builds"]}}
    if name.startswith(("gpu_", "tcs_")):
        arm = name.split("_")[1]
        subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9b_suite.py"), "tree", arm],
                       check=True, cwd=ROOT, capture_output=True)
        pre["tree"] = f"/tmp/eng9b_tree_{arm}"
    return pre


def dry(name):
    l = json.load(open(os.path.join(OUT, "GPU_LINES.json")))["lines"][name]
    pre = preflight(name)
    log = "/tmp/eng9b_scratch/forge_dry.log"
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
    log = os.path.join(ROOT, f"logs/eng9b_gpu_{name}.log")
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
