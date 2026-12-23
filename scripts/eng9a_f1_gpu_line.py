"""ENG9A-F1 staged GPU lines: scripts/eng9a_gpu_line.py with this round's lines, arms, receipts and scratch."""
# Prior art: ENG5/ENG6/ENG8-A/ENG8-H/ENG8-M1/ENG9-A GPU line wrappers (this repo). No other prior art known to me.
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
RECEIPTS = {"B": "artifacts/eng9a/build/BUILD_B.json", "F": "artifacts/eng9a_f1/build/BUILD_F.json"}
MODULES = {"B": "tensor_cuda/build-eng9a/B/module", "F": "tensor_cuda/build-eng9a-f1/F/module"}
SUITE = {"B": ("scripts/eng9a_suite.py", "/tmp/eng9a_tree_B"), "F": ("scripts/eng9a_f1_suite.py", "/tmp/eng9af1_tree_F")}
TCSIG_RECEIPT = "artifacts/eng9a/build/BUILD_TCSIG.json"


def lines():
    out = {
        "ga3_F": {"min": 180, "timeout": 300, "peak_host_bytes": 3 * GIB,
                  "gate": "GF7 ga3_F: round 1's GA3 rules on Build F, plus the A1-4 value rows",
                  "expect": "Build F: every test ID of test_checkpoint.py, test_bwd_r4_checkpoint_revision.py, "
                            "test_eng9a_autograd_state.py's GPU-lane rows and test_eng9a_f1_snapshot.py's GPU-lane "
                            "and host rows passes on the GPU lane; Build B's outcomes of the files it has recorded "
                            "beside them (B's tree has no test_eng9a_* files)",
                  "estimate_s": "40 (round 1's ga3_E ran in 19 s; two pytest children over four files, about 70 IDs)"},
        "ga6_voice_F": {"min": 180, "timeout": 470, "peak_host_bytes": 8 * GIB,
                        "gate": "GF7 Voice: wave_with_grad + loss_and_backward on HP1 LJ001-0004 / af_jessica",
                        "expect": "children B, F, B again: every gradient array of F equals B's bitwise (unsigned "
                                  "views after dtype and shape checks); L19 under R-F8 (one element: nonzero; two or "
                                  "more: nonzero and non-constant), each array's element count and class recorded; "
                                  "B against B again shows the run-to-run floor; on F every cached model weight has "
                                  ".grad None",
                        "estimate_s": "<= 300 (round 1's ga6_voice line, LINE_RUN.json)"},
        "ga6_grapa_F": {"min": 180, "timeout": 470, "peak_host_bytes": 10 * GIB,
                        "gate": "GF7 GRAPA: one training step of GRAPA_MLA(MLAConfig200)",
                        "expect": "children B, F, B again: every parameter's gradient of F equals B's bitwise; L19 "
                                  "under R-F8 with each array's element count and class recorded; B against B again "
                                  "shows the run-to-run floor; on F the loss weights, targets and RoPE tables have "
                                  ".grad None",
                        "estimate_s": "<= 300 (round 1's ga6_grapa line, LINE_RUN.json)"},
    }
    for i in range(1, SUITE_LINES + 1):
        out[f"gpu_F_{i:02d}"] = {
            "min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB,
            "gate": "GF7 suite per test ID, series gpu_F against round 1's complete gpu_B series "
                    "(scripts/eng9a_f1_compare.py, lane gpu, artifacts/eng9a_f1/EXPECTED_CHANGES.json)",
            "expect": "one budgeted part (200 s) of series gpu_F; a line after the series completes prints "
                      "'already complete'",
            "estimate_s": "<= 470 (round 1's gpu_E series completed in 4 parts of 200 s)"}
    for name, l in out.items():
        l["command"] = (f"forge-gpu-run --min {l['min']} --max 540 --label eng9af1-{name} -- timeout {l['timeout']}s "
                        f"python3 -B -P scripts/eng9a_f1_gpu_step.py {name}")
        l["write_once"] = [f"artifacts/eng9a_f1/gpu/{name}/"] + (
            ["artifacts/eng9a_f1/suite/gpu_F/part_<n>/", "/tmp/eng9af1_pt/gpu_F_<n>/ (pytest basetemp)"]
            if name.startswith("gpu_") else [f"/tmp/eng9af1_gpu/{name}/ (arrays and scratch, rewritten)"])
        l["preflight"] = f"python3 -B -P scripts/eng9a_f1_gpu_line.py preflight {name}"
        l["post_device_steps"] = post_steps(name)
    return out


def post_steps(name):
    if name == "ga3_F":
        return ["junit parse to per-ID outcomes (scripts/eng9a_f1_gpu_step.py junit_outcomes, driven on the CPU lane "
                "in LEASE_SIDE.json) and eng9a_f1_gpu_verdict.py ga3 (driven on fixtures in VERDICT_FIXTURES.json)"]
    if name.startswith("ga6_"):
        return ["eng9a_f1_gpu_step.py compare_arrays (dtype, shape, unsigned views, L19 under R-F8) and "
                "eng9a_f1_gpu_verdict.py ga6, driven on fixtures in HOST_PROOF.json and VERDICT_FIXTURES.json; the "
                "consumer child driven on the CPU build under the stand-in in HOST_PROOF.json"]
    return ["eng9a_f1_suite.py per-ID plugin and merge (driven on CPU by the cpu99_F/cpuempty_F series of GF4) and "
            "eng9a_f1_compare.py --lane gpu against EXPECTED_CHANGES.json (its rule run on the CPU series in GF4)"]


def stage():
    data = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cwd": "worktree root",
            "how_to_run": "python3 -B -P scripts/eng9a_f1_gpu_line.py run <line> (runs preflight, then exactly 'command')",
            "after_all": ["python3 -B -P scripts/eng9a_f1_gpu_verdict.py   (GF7 -> artifacts/eng9a_f1/GPU_VERDICT.json)"],
            "order": "ga3_F, ga6_voice_F, ga6_grapa_F; then gpu_F_01.. until series gpu_F is complete; later lines "
                     "print 'already complete'. The gpu_B reference is round 1's complete series "
                     "artifacts/eng9a/suite/gpu_B (no new gpu_B series is staged)",
            "retry": "forge exit 75 (lease not taken): only a line with no RESULT.json under "
                     "artifacts/eng9a_f1/gpu/<line>/; move that folder to artifacts/eng9a_f1/gpu/<line>.attempt<k>/ "
                     "(never delete), then rerun; any other exit is recorded and not retried",
            "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                     "RLIMIT_AS or touches CUDA_VISIBLE_DEVICES",
            "mutants": "none staged: no mutant build runs on a GPU",
            "lines": lines()}
    with open(os.path.join(ROOT, "artifacts/eng9a_f1/GPU_LINES.json"), "x") as f:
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


def preflight_tcsig():
    rec = json.load(open(os.path.join(ROOT, TCSIG_RECEIPT)))
    got = sha(os.path.join(ROOT, rec["module_copy_rel"]))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): tc_signal module {got} != receipt {rec['module_sha256']}")
    return {"tc_signal_sha256": got}


def preflight(name):
    if os.path.exists(os.path.join(ROOT, "artifacts/eng9a_f1/gpu", name)):
        raise SystemExit(f"REFUSED: artifacts/eng9a_f1/gpu/{name} exists (write-once)")
    if name.startswith("gpu_"):
        return {name[4]: preflight_arm(name[4])}
    out = {"B": preflight_arm("B"), "F": preflight_arm("F")}
    if name == "ga6_voice_F":
        out["tc_signal"] = preflight_tcsig()
    return out


def dry(name):
    l = json.load(open(os.path.join(ROOT, "artifacts/eng9a_f1/GPU_LINES.json")))["lines"][name]
    pre = preflight(name)
    os.makedirs("/tmp/eng9af1_scratch", exist_ok=True)
    log = "/tmp/eng9af1_scratch/forge.log"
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
    os.makedirs(os.path.join(ROOT, "artifacts/eng9a_f1/gpu_dry"), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng9a_f1/gpu_dry", name + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(name, "dry exit", p.returncode, "budget>=min", rec["budget_ge_min"], "record", rec["governor_or_lease_record"])
    return p.returncode


def run(name):
    l = json.load(open(os.path.join(ROOT, "artifacts/eng9a_f1/GPU_LINES.json")))["lines"][name]
    pre = preflight(name)
    os.makedirs(os.path.join(ROOT, "artifacts/eng9a_f1/gpu_logs"), exist_ok=True)
    log = os.path.join(ROOT, f"artifacts/eng9a_f1/gpu_logs/eng9a_f1_gpu_{name}.log")
    with open(log, "ab") as f:
        p = subprocess.run(l["command"].split(), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    res_path = os.path.join(ROOT, "artifacts/eng9a_f1/gpu", name, "RESULT.json")
    rec = {"line": name, "command": l["command"], "forge_exit": p.returncode, "inner_timeout": p.returncode == 124,
           "step_result_present": os.path.exists(res_path), "log": os.path.relpath(log, ROOT), "log_sha256": sha(log),
           "preflight": pre, "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng9a_f1/gpu", name, "LINE_RUN.json"), "w") as f:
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
