"""ENG8A-F5 copy of scripts/eng8af4_gpu_line.py (paths moved; lines gm3_J and gpu_J_<n>). Staged GPU lines: write
GPU_LINES.json, preflight a line (outside the lease), dry-run it, or run it.

  python3 -B -P scripts/eng8af5_gpu_line.py stage              write artifacts/eng8a_f5/GPU_LINES.json
  python3 -B -P scripts/eng8af5_gpu_line.py preflight <line>   L103 module check, line dir absent, suite tree verified
  python3 -B -P scripts/eng8af5_gpu_line.py dry <line>         FORGE_GPU_DRY_RUN=1 (exit 78) -> artifacts/eng8a_f5/gpu_dry/
  python3 -B -P scripts/eng8af5_gpu_line.py run <line>         preflight, then exactly the staged command; records forge's
                                                               exit, whether RESULT.json exists and the log's sha256
Each command is `forge-gpu-run --min <s> --max 540 --label eng8af5-<line> -- timeout <s>s python3 -B -P
scripts/eng8af5_gpu_step.py <line>`, run from the worktree root. Exit 124 is a timeout, never a pass. Retry on 75/76/124
only after the lead moves artifacts/eng8a_f5/gpu/<line>/ to artifacts/eng8a_f5/gpu/<line>.attempt<k>/ (never deleted).

Prior art: scripts/eng8af4_gpu_line.py (ENG8A-F4; ENG5/ENG6/ENG8-A GPU line wrappers, this repo). No other prior art known
to me.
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
LINES_JSON = os.path.join(ROOT, "artifacts/eng8a_f5/GPU_LINES.json")


def lines():
    out = {
        "gm3_J": {"min": 120, "timeout": 300, "peak_host_bytes": 3 * GIB,
                  "gate": "GM3 (Build J): F3's nan_to_num gradient rows (finite, NaN, +/-inf; float32/float16/bfloat16) and "
                          "F4's rows (the in-place writes, both directions, three dtypes; rank 9 one element, rank 9, rank 10)",
                  "expect": "all 12 rows pass (L19 informative checks at the finite positions inside each row); J's gradient "
                            "and forward records equal Build I's gl3_I records bitwise (R-M4)"},
    }
    for i in range(1, SUITE_LINES + 1):
        out[f"gpu_J_{i:02d}"] = {"min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB, "gate": "GM3 suite per ID",
                                 "expect": "one budgeted part (360 s) of series gpu_J; a line after the series completes "
                                           "prints 'already complete'"}
    for name, l in out.items():
        l["command"] = (f"forge-gpu-run --min {l['min']} --max 540 --label eng8af5-{name} -- timeout {l['timeout']}s "
                        f"python3 -B -P scripts/eng8af5_gpu_step.py {name}")
        l["write_once"] = [f"artifacts/eng8a_f5/gpu/{name}/"] + (
            ["artifacts/eng8a_f5/suite/gpu_J/part_<n>/", "/tmp/eng8af5_pt/gpu_J_<n>/ (pytest basetemp)"]
            if name.startswith("gpu_") else [f"/tmp/eng8af5_pt/gpu_{name}_<k>/ (pytest basetemp per row)"])
        l["preflight"] = f"python3 -B -P scripts/eng8af5_gpu_line.py preflight {name}"
        l["post_device_steps"] = (
            ["eng8af5_suite.py per-ID plugin (driven on CPU by GM2's cpu99_J series)",
             "eng8af5_compare.py gm3_gpu gpu_F vs gpu_J (driven on constructed outcome maps: HOST_PROOF.json verdict rows)"]
            if name.startswith("gpu_") else
            ["pytest rows: .numpy() readback, uint32 bit views, informative() nonzero/non-constant checks (finite "
             "positions for the nan_to_num gradient), the in-place write readback, np.array_equal (the 12 rows driven "
             "end to end on the host engine under the forward-mask rule and under the backward-read and identity rules: "
             "HOST_PROOF.json host_rows; the helpers on constructed arrays: helper rows)",
             "eng8af5_gpu_verdict.py on RESULT.json + records (driven on constructed passing and failing sets: "
             "HOST_PROOF.json verdict rows)"])
    return out


def stage():
    data = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cwd": "worktree root",
            "how_to_run": "python3 -B -P scripts/eng8af5_gpu_line.py run <line> (preflight, then exactly 'command')",
            "order": ["gm3_J", "gpu_J_01", "gpu_J_02", "gpu_J_03", "gpu_J_04"],
            "after_all": ["python3 -B -P scripts/eng8af5_gpu_verdict.py   (-> artifacts/eng8a_f5/GPU_VERDICT.json: GM3 rows on "
                          "J, J's records vs Build I's gl3_I records bitwise, GM3 suite per-ID compare gpu_F vs gpu_J)"],
            "retry": "forge exit 75, 76 or inner 124: move artifacts/eng8a_f5/gpu/<line>/ to "
                     "artifacts/eng8a_f5/gpu/<line>.attempt<k>/ (never delete), then rerun; any other exit is recorded "
                     "and not retried",
            "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                     "RLIMIT_AS or touches CUDA_VISIBLE_DEVICES",
            "inputs": ["/tmp/eng8af5_tree_J (gpu_J_*)", "tensor_cuda/build-eng8a/J/pkg (gm3_J)",
                       "artifacts/eng8a_f4/gpu/gl3_I/records (verdict only: Build I's records, written by the lead's T23)"],
            "estimate_basis": "ENG8A-F1 T22 RESULT.json times (artifacts/eng8a_f1/gpu/*/RESULT.json start/end): gf4_F 22.0 s "
                              "(14 rows), ga45_F 19.4 s (17 rows), gpu_F_01 376.7 s, gpu_F_02 112.3 s, gpu_F_03/04 0.1 s. "
                              "About 1.4 s per row: gm3_J 12 rows (~17 s). The J suite adds 101 IDs to F's (88 skip on a "
                              "GPU: the F2-F5 stand-in rows; 13 GPU rows at ~1.4 s, ~18 s), so ~510 s in 2 budgeted parts of "
                              "<= 360 s + one test",
            "lines": lines()}
    with open(LINES_JSON, "w") as f:
        json.dump(data, f, indent=1)
    print("staged", len(data["lines"]), "lines")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def preflight(name):
    if os.path.exists(os.path.join(ROOT, "artifacts/eng8a_f5/gpu", name)):
        raise SystemExit(f"REFUSED: artifacts/eng8a_f5/gpu/{name} exists (write-once)")
    if name.startswith("gpu_J_"):
        subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af5_suite.py"), "tree", "J"],
                       check=True, cwd=ROOT, capture_output=True)
        return {"tree": "/tmp/eng8af5_tree_J (manifest and module verified)"}
    rec = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f5/build/BUILD_J.json")))
    got = sha(os.path.join(ROOT, "tensor_cuda/build-eng8a/J/pkg/tensor_cuda", SO))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): Build J package module {got} != receipt {rec['module_sha256']}")
    return {"module_sha256": got}


def dry(name):
    l = json.load(open(LINES_JSON))["lines"][name]
    pre = preflight(name)
    log = f"/tmp/eng8af5_tmp/fgr_dry_{name}.log"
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
    os.makedirs(os.path.join(ROOT, "artifacts/eng8a_f5/gpu_dry"), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng8a_f5/gpu_dry", name + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(name, "dry exit", p.returncode, "budget>=min", rec["budget_ge_min"], "record", rec["governor_or_lease_record"])
    return p.returncode


def run(name):
    l = json.load(open(LINES_JSON))["lines"][name]
    pre = preflight(name)
    log = os.path.join(ROOT, f"logs/eng8af5_gpu_{name}.log")
    with open(log, "ab") as f:
        p = subprocess.run(l["command"].split(), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    res_path = os.path.join(ROOT, "artifacts/eng8a_f5/gpu", name, "RESULT.json")
    rec = {"line": name, "command": l["command"], "forge_exit": p.returncode, "inner_timeout": p.returncode == 124,
           "step_result_present": os.path.exists(res_path), "log": os.path.relpath(log, ROOT), "log_sha256": sha(log),
           "preflight": pre, "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng8a_f5/gpu", name, "LINE_RUN.json"), "w") as f:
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
