"""ENG9-M1 staged GPU lines: scripts/eng9c_f1_gpu_line.py with this check's lines, arms, receipts and scratch (artifacts/eng9m1/COPIED_SCRIPTS.json)."""
# Prior art: ENG5/ENG6/ENG8-A/ENG8-H/ENG8-M1/ENG9-A/ENG9-C GPU line wrappers (this repo). No other prior art known to me.
import datetime
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
GIB = 1 << 30
SUITE_LINES = 5
TCS_LINES = 3
RECEIPTS = {"B": "artifacts/eng9c/build/BUILD_B.json", "P": "artifacts/eng9m1/build/BUILD_P.json",
            "BF": "artifacts/eng9b/build/BUILD_E.json"}
MODULES = {"B": "tensor_cuda/build-eng9c/B/module", "P": "tensor_cuda/build-eng9m1/P/module",
           "BF": "../tensor_fork_apa_wt_eng9b/tensor_cuda/build-eng9b/E/pkg/tensor_cuda"}
FR = "/mnt/ForgeRealm/tmp/eng9m1_"
SUITE = {a: ("scripts/eng9m1_suite.py", FR + "tree_" + a) for a in ("B", "P", "BF")}
OUT = "artifacts/eng9m1"


def lines():
    out = {}

    def suite_lines(arm, gate):
        for i in range(1, SUITE_LINES + 1):
            out[f"gpu_{arm}_{i:02d}"] = {
                "min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB, "gate": gate,
                "expect": f"one budgeted part (200 s) of series gpu_{arm}; a line after the series completes prints "
                          "'already complete'",
                "estimate_s": "<= 272 (gpu_D_01 to _05 ran 272, 213, 215, 121 and 2 s)"}

    suite_lines("BF", "core group on BF (engine E): the B side of the gpu lane's expectation table; no reading of its own")
    suite_lines("P", "M4's pass rule on lane gpu, core group (scripts/eng9m1_classify.py against EXPECTED_gpu.json)")
    for i in range(1, TCS_LINES + 1):
        out[f"tcs_P_{i:02d}"] = {
            "min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB,
            "gate": "E5 on lane gpu: series gpu_tcs_P against B0 (artifacts/eng9b_f1/suite/gpu_tcs_F)",
            "expect": "one budgeted part (200 s) of series gpu_tcs_P (group tcs); a line after the series completes "
                      "prints 'already complete'",
            "estimate_s": "<= 215 (tcs_F_01 to _03: parts of 206, 206 and 48 s)"}
    out["gf1_values_P"] = {
        "min": 180, "timeout": 300, "peak_host_bytes": 2 * GIB,
        "gate": "gf1_values: APA gradients on the device against artifacts/eng9c_f1/APA_READERS.json",
        "expect": "ENG9C-F1's gf1_values with child P in place of D: gated cells' gradients after the write equal the "
                  "no-write run's bitwise; child B (Build B, no saved-slot check) changes only declared readers and "
                  "shows the stale read",
        "estimate_s": "6 (gf1_values ran 6 s)"}
    for kind, peak, est in (("voice", 8, "35 (gf8_voice ran 35 s)"), ("grapa", 10, "90 (gf8_grapa ran 90 s)")):
        out[f"gf8_{kind}_P"] = {
            "min": 180, "timeout": 470, "peak_host_bytes": peak * GIB,
            "gate": {"voice": "Voice: wave_with_grad + loss_and_backward on HP1 LJ001-0004 / af_jessica",
                     "grapa": "GRAPA: one training step of GRAPA_MLA(MLAConfig200)"}[kind],
            "expect": "children B, P, B again: 0 mismatching elements, P against B (unsigned views after dtype and shape "
                      "checks); L19 under R-F8; frozen operands have .grad None; no refusal raised"
                      + ("; P runs with tc_signal SF, B with the pre-ENG9 tc_signal" if kind == "voice" else ""),
            "estimate_s": est}
    for name, l in out.items():
        l["command"] = (f"forge-gpu-run --min {l['min']} --max 540 --label eng9m1-{name} -- timeout {l['timeout']}s "
                        f"python3 -B -P scripts/eng9m1_gpu_step.py {name}")
        s = suite_series(name)
        l["write_once"] = [f"{OUT}/gpu/{name}/"] + (
            [f"{OUT}/suite/{s}/part_<n>/", f"{FR}pt/{s}_<n>/ (pytest basetemp)"]
            if s else [f"{FR}gpu/{name}/ (arrays and scratch, rewritten)"])
        l["preflight"] = f"python3 -B -P scripts/eng9m1_gpu_line.py preflight {name}"
        l["post_device_steps"] = post_steps(name)
    return out


def suite_series(name):
    return name.rsplit("_", 1)[0].replace("tcs_", "gpu_tcs_") if name.startswith(("gpu_", "tcs_")) else None


def post_steps(name):
    if name == "gf1_values_P":
        return ["eng9m1_gpu_child.py compare() and L19 classes, driven under the stand-in in HOST_PROOF.json; "
                "eng9m1_gpu_verdict.py gf1, driven on fixtures in VERDICT_FIXTURES.json"]
    if name.startswith("gf8_"):
        return ["eng9m1_gpu_step.py compare_arrays and eng9m1_gpu_verdict.py gf8, driven on constructed arrays in "
                "HOST_PROOF.json and on fixtures in VERDICT_FIXTURES.json"]
    return ["eng9m1_suite.py per-ID plugin and merge (driven on the CPU by M4's series) and eng9m1_classify.py on lane gpu "
            "(driven on constructed series in HOST_PROOF.json)"]


def stage():
    data = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cwd": "worktree root",
            "how_to_run": "python3 -B -P scripts/eng9m1_gpu_line.py run <line> (runs preflight, then exactly 'command')",
            "order": ["gpu_BF_01 to gpu_BF_05", "expect_gpu (lead step, CPU only, not through forge)", "gpu_P_01 to gpu_P_05",
                      "tcs_P_01 to tcs_P_03", "gf1_values_P", "gf8_voice_P", "gf8_grapa_P", "after_all"],
            "expect_gpu": "CUDA_VISIBLE_DEVICES=99 python3 -B -P scripts/eng9m1_classify.py expect gpu   (-> "
                          "artifacts/eng9m1/EXPECTED_gpu.json, write-once; the gpu_P lines' preflight refuses without it)",
            "after_all": ["CUDA_VISIBLE_DEVICES=99 python3 -B -P scripts/eng9m1_gpu_verdict.py   (-> "
                          "artifacts/eng9m1/GPU_VERDICT.json and M6_GPU_CLASSIFY.json)"],
            "retry": "forge exit 75 or 76, or 124 (timeout, never a pass): the lead moves artifacts/eng9m1/gpu/<line>/ to "
                     "artifacts/eng9m1/gpu/<line>.attempt<k>/ (never delete), then reruns; any other exit is recorded and "
                     "not retried",
            "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                     "RLIMIT_AS or touches CUDA_VISIBLE_DEVICES",
            "mutants": "none staged",
            "lines": lines()}
    with open(os.path.join(ROOT, OUT, "GPU_LINES.json"), "x") as f:
        json.dump(data, f, indent=1)
    print("staged", len(data["lines"]), "lines")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def preflight_arm(arm):
    rec = json.load(open(os.path.join(ROOT, RECEIPTS[arm])))
    got = sha(os.path.join(ROOT, MODULES[arm], SO))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): Build {arm} module {got} != receipt {rec['module_sha256']}")
    script, tree = SUITE[arm]
    subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, script), "tree", arm],
                   check=True, cwd=ROOT, capture_output=True)
    tree_so = os.path.join(tree, "tensor_cuda/tensor_cuda", SO)
    if sha(tree_so) != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): tree {arm} module differs from its receipt")
    return {"module_sha256": got, "tree": tree}


def preflight(name, dry_run=False):
    if os.path.exists(os.path.join(ROOT, OUT, "gpu", name)):
        raise SystemExit(f"REFUSED: {OUT}/gpu/{name} exists (write-once)")
    if name.startswith("gpu_P_") and not dry_run and not os.path.exists(os.path.join(ROOT, OUT, "EXPECTED_gpu.json")):
        raise SystemExit("REFUSED: EXPECTED_gpu.json is absent (run the expect_gpu step first)")
    if name.startswith(("gpu_", "tcs_")):
        arm = name.split("_")[1]
        return {arm: preflight_arm(arm)}
    return {a: preflight_arm(a) for a in ("P", "B")}


def dry(name):
    l = json.load(open(os.path.join(ROOT, OUT, "GPU_LINES.json")))["lines"][name]
    pre = preflight(name, dry_run=True)
    os.makedirs("/tmp/eng9m1s_scratch", exist_ok=True)
    log = "/tmp/eng9m1s_scratch/forge.log"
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
    os.makedirs(os.path.join(ROOT, OUT, "gpu_dry"), exist_ok=True)
    with open(os.path.join(ROOT, OUT, "gpu_dry", name + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(name, "dry exit", p.returncode, "budget>=min", rec["budget_ge_min"], "record", rec["governor_or_lease_record"])
    return p.returncode


def run(name):
    l = json.load(open(os.path.join(ROOT, OUT, "GPU_LINES.json")))["lines"][name]
    pre = preflight(name)
    os.makedirs(os.path.join(ROOT, OUT, "gpu_logs"), exist_ok=True)
    log = os.path.join(ROOT, f"{OUT}/gpu_logs/eng9m1_gpu_{name}.log")
    with open(log, "ab") as f:
        p = subprocess.run(l["command"].split(), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    res_path = os.path.join(ROOT, OUT, "gpu", name, "RESULT.json")
    rec = {"line": name, "command": l["command"], "forge_exit": p.returncode, "inner_timeout": p.returncode == 124,
           "step_result_present": os.path.exists(res_path), "log": os.path.relpath(log, ROOT), "log_sha256": sha(log),
           "preflight": pre, "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    with open(os.path.join(ROOT, OUT, "gpu", name, "LINE_RUN.json"), "w") as f:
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
