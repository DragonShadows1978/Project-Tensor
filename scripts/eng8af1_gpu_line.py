"""ENG8A-F1 staged GPU lines: write GPU_LINES.json, preflight a line (outside the lease), dry-run it, or run it.

  python3 -B -P scripts/eng8af1_gpu_line.py stage              write artifacts/eng8a_f1/GPU_LINES.json
  python3 -B -P scripts/eng8af1_gpu_line.py preflight <line>   L103 module check, line dir absent, suite tree verified
  python3 -B -P scripts/eng8af1_gpu_line.py dry <line>         FORGE_GPU_DRY_RUN=1 (exit 78) -> artifacts/eng8a_f1/gpu_dry/
  python3 -B -P scripts/eng8af1_gpu_line.py run <line>         preflight, then exactly the staged command; records forge's
                                                               exit, whether RESULT.json exists and the log's sha256
Each command is `forge-gpu-run --min <s> --max 540 --label eng8af1-<line> -- timeout <s>s python3 -B -P
scripts/eng8af1_gpu_step.py <line>`, run from the worktree root. Exit 124 is a timeout, never a pass. Retry on 75/76/124
only after the lead moves artifacts/eng8a_f1/gpu/<line>/ to artifacts/eng8a_f1/gpu/<line>.attempt<k>/ (never deleted).

Prior art: scripts/eng8a_gpu_line.py (ENG8-A; ENG5/ENG6 GPU line wrappers, this repo). No other prior art known to me.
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
SUITE_LINES = 4
LINES_JSON = os.path.join(ROOT, "artifacts/eng8a_f1/GPU_LINES.json")


def lines():
    small = {"min": 180, "timeout": 300, "peak_host_bytes": 3 * GIB}
    out = {
        "gf4_F": dict(small, gate="GF4 (Build F): F01, F02, R-F5 autograd, C++ causal_pv extremes",
                      expect="all 14 rows pass"),
        "gf4_E": dict(small, gate="GF0 F02 device reproduction + GF4 contrast on Build E",
                      expect="F01 rows at 2**63-1 and 2**63-4 (4) and F02 rows with a 1-row query (2) FAIL; the other 8 pass"),
        "ga45_F": dict(small, gate="GF4: ENG8-A's GA4 and GA5 rows re-run on Build F",
                       expect="all 17 rows pass; the 7 finite-V records equal Build E's recorded ones bitwise"),
        "mut_mF2": dict(small, min=120, gate="GF7 mF2", expect="both rows fail with marker ENG8_MUTANT_LINE mF2 (KILLED)"),
        "mut_mF6": dict(small, min=120, gate="GF7 mF6", expect="both rows fail with marker ENG8_MUTANT_LINE mF6 (KILLED)"),
    }
    for i in range(1, SUITE_LINES + 1):
        out[f"gpu_F_{i:02d}"] = {"min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB, "gate": "GF6",
                                 "expect": "one budgeted part (360 s) of series gpu_F; a line after the series completes "
                                           "prints 'already complete'"}
    for name, l in out.items():
        l["command"] = (f"forge-gpu-run --min {l['min']} --max 540 --label eng8af1-{name} -- timeout {l['timeout']}s "
                        f"python3 -B -P scripts/eng8af1_gpu_step.py {name}")
        l["write_once"] = [f"artifacts/eng8a_f1/gpu/{name}/"] + (
            ["artifacts/eng8a_f1/suite/gpu_F/part_<n>/", "/tmp/eng8af1_pt/gpu_F_<n>/ (pytest basetemp)"]
            if name.startswith("gpu_") else [f"/tmp/eng8af1_pt/gpu_{name}_<k>/ (pytest basetemp per row)"])
        l["preflight"] = f"python3 -B -P scripts/eng8af1_gpu_line.py preflight {name}"
        l["post_device_steps"] = (
            ["eng8af1_suite.py per-ID plugin (driven on CPU by GF5's cpu99_F series)",
             "eng8af1_compare.py gpu_E vs gpu_F (driven on constructed outcome maps: HOST_PROOF.json verdict rows)"]
            if name.startswith("gpu_") else
            ["pytest rows: .numpy() readback, uint32 bit views, informative() nonzero/non-constant checks, nonfinite_rows(), "
             "np.array_equal (driven on constructed arrays: HOST_PROOF.json helper rows)",
             "eng8af1_gpu_verdict.py on RESULT.json + records (driven on constructed passing and failing sets: HOST_PROOF.json)"])
    return out


def stage():
    data = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cwd": "worktree root",
            "how_to_run": "python3 -B -P scripts/eng8af1_gpu_line.py run <line> (preflight, then exactly 'command')",
            "order": ["gf4_F", "gf4_E", "ga45_F", "mut_mF2", "mut_mF6", "gpu_F_01", "gpu_F_02", "gpu_F_03", "gpu_F_04"],
            "after_all": ["python3 -B -P scripts/eng8af1_gpu_verdict.py   (-> artifacts/eng8a_f1/GPU_VERDICT.json: GF4, "
                          "GF0-F02 on device, ga45 bitwise vs Build E's records, GPU mutants, GF6 per-ID compare)"],
            "retry": "forge exit 75, 76 or inner 124: move artifacts/eng8a_f1/gpu/<line>/ to "
                     "artifacts/eng8a_f1/gpu/<line>.attempt<k>/ (never delete), then rerun; any other exit is recorded "
                     "and not retried",
            "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                     "RLIMIT_AS or touches CUDA_VISIBLE_DEVICES",
            "estimate_basis": "ENG8-A T21b LINE_RUN times: ga4_E ~21 s, ga5_E ~8 s, mutant lines ~3 s, suite parts up to "
                              "~6.5 min (gpu_B_01 07:29 after cost_BE 01:03); gf4 lines add 14 rows at ~2-4 s each",
            "lines": lines()}
    with open(LINES_JSON, "w") as f:
        json.dump(data, f, indent=1)
    print("staged", len(data["lines"]), "lines")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def preflight(name):
    if os.path.exists(os.path.join(ROOT, "artifacts/eng8a_f1/gpu", name)):
        raise SystemExit(f"REFUSED: artifacts/eng8a_f1/gpu/{name} exists (write-once)")
    if name.startswith("gpu_F_"):
        subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af1_suite.py"), "tree", "F"],
                       check=True, cwd=ROOT, capture_output=True)
        return {"tree": "/tmp/eng8af1_tree_F (manifest and module verified)"}
    arm = name.split("_")[1]
    if arm in ("E", "F"):
        rec = json.load(open(os.path.join(ROOT, "artifacts/eng8a/build/BUILD_E.json" if arm == "E"
                                          else "artifacts/eng8a_f1/build/BUILD_F.json")))
        got = sha(os.path.join(ROOT, f"tensor_cuda/build-eng8a/{arm}/pkg/tensor_cuda", SO))
        if got != rec["module_sha256"]:
            raise SystemExit(f"REFUSED (L103): Build {arm} package module {got} != receipt {rec['module_sha256']}")
        return {"module_sha256": got}
    res = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f1/MUTANT_RESULTS.json")))["mutants"][arm]["pkg"]
    got = sha(os.path.join(res["pkg"], "tensor_cuda", SO))
    if got != res["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): mutant {arm} module {got} != receipt")
    return {"module_sha256": got, "pkg": res["pkg"]}


def dry(name):
    l = json.load(open(LINES_JSON))["lines"][name]
    pre = preflight(name)
    log = f"/tmp/eng8af1_tmp/fgr_dry_{name}.log"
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
    os.makedirs(os.path.join(ROOT, "artifacts/eng8a_f1/gpu_dry"), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng8a_f1/gpu_dry", name + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(name, "dry exit", p.returncode, "budget>=min", rec["budget_ge_min"], "record", rec["governor_or_lease_record"])
    return p.returncode


def run(name):
    l = json.load(open(LINES_JSON))["lines"][name]
    pre = preflight(name)
    log = os.path.join(ROOT, f"logs/eng8af1_gpu_{name}.log")
    with open(log, "ab") as f:
        p = subprocess.run(l["command"].split(), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    res_path = os.path.join(ROOT, "artifacts/eng8a_f1/gpu", name, "RESULT.json")
    rec = {"line": name, "command": l["command"], "forge_exit": p.returncode, "inner_timeout": p.returncode == 124,
           "step_result_present": os.path.exists(res_path), "log": os.path.relpath(log, ROOT), "log_sha256": sha(log),
           "preflight": pre, "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng8a_f1/gpu", name, "LINE_RUN.json"), "w") as f:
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
