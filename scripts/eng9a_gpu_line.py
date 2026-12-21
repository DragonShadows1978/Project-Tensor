"""ENG9-A staged GPU lines: scripts/eng8m1r2_gpu_line.py with lines, arms, receipts and scratch changed (listed in
artifacts/eng9a/COPIED_SCRIPTS.json): write GPU_LINES.json, preflight a line (outside the lease), dry-run it, or run it.

  python3 -B -P scripts/eng9a_gpu_line.py stage              write artifacts/eng9a/GPU_LINES.json
  python3 -B -P scripts/eng9a_gpu_line.py preflight <line>   L103 module checks, line dir absent, suite trees present
  python3 -B -P scripts/eng9a_gpu_line.py dry <line>         FORGE_GPU_DRY_RUN=1 (exit 78) -> artifacts/eng9a/gpu_dry/
  python3 -B -P scripts/eng9a_gpu_line.py run <line>         preflight, then the staged command; records forge's exit,
                                                            the step's RESULT.json and the log's sha256
Each line's command is exactly `forge-gpu-run --min <s> --max 540 --label eng9a-<line> -- timeout <s>s python3 -B -P
scripts/eng9a_gpu_step.py <line>`, run from the worktree root. Exit 124 is a timeout, never a pass; 75/76/124 may be
retried after the lead moves the attempt's receipts to artifacts/eng9a/gpu/<line>.attempt<k>/.

Prior art: ENG5/ENG6/ENG8-A/ENG8-H/ENG8-M1 GPU line wrappers (this repo). No other prior art known to me.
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
RECEIPTS = {"B": "artifacts/eng9a/build/BUILD_B.json", "E": "artifacts/eng9a/build/BUILD_E.json"}
TCSIG_RECEIPT = "artifacts/eng9a/build/BUILD_TCSIG.json"


def lines():
    out = {
        "ga3_E": {"min": 180, "timeout": 300, "peak_host_bytes": 3 * GIB,
                  "gate": "GA3 GPU rows (and the GA1 GPU-lane rows of test_eng9a_autograd_state.py)",
                  "expect": "Build E: every test ID of test_checkpoint.py, test_bwd_r4_checkpoint_revision.py and "
                            "test_eng9a_autograd_state.py's GPU-lane rows passes on the GPU lane; Build B's outcomes "
                            "of the same files recorded beside them (the GPU-lane eng9a rows except "
                            "checkpoint_nested fail on B by design)",
                  "estimate_s": "40 (two pytest children over three files, about 50 IDs)"},
        "ga6_voice": {"min": 180, "timeout": 470, "peak_host_bytes": 8 * GIB,
                      "gate": "GA6 Voice: wave_with_grad + loss_and_backward on HP1 LJ001-0004 / af_jessica",
                      "expect": "children B, E, B again: the 274 trained views' and s_d's gradients of E equal B's "
                                "bitwise (uint32 views, after dtype and shape checks), each array nonzero and "
                                "non-constant (L19); B against B again shows the run-to-run floor; on E every cached "
                                "model weight has .grad None",
                      "estimate_s": "<= 300 (three children: model load, render, forward, loss, backward, save; "
                                    "timed on the CPU host under the stand-in in HOST_PROOF.json)"},
        "ga6_grapa": {"min": 180, "timeout": 470, "peak_host_bytes": 10 * GIB,
                      "gate": "GA6 GRAPA: one training step of GRAPA_MLA(MLAConfig200)",
                      "expect": "children B, E, B again: every parameter's gradient of E equals B's bitwise, each "
                                "nonzero and non-constant (L19); B against B again shows the run-to-run floor; on E "
                                "the loss weights, targets and RoPE tables have .grad None",
                      "estimate_s": "<= 300 (three children: 200M-parameter build, one step, save)"},
    }
    for arm in ("B", "E"):
        for i in range(1, SUITE_LINES + 1):
            out[f"gpu_{arm}_{i:02d}"] = {
                "min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB,
                "gate": f"GA5 suite per test ID, series gpu_{arm} (scripts/eng9a_compare.py, lane gpu, "
                        "artifacts/eng9a/EXPECTED_CHANGES.json)",
                "expect": f"one budgeted part (200 s) of series gpu_{arm}; a line after the series completes prints "
                          "'already complete'",
                "estimate_s": "<= 470 (ENG8-M1 r2's gpu_P2 parts: 200 s runner budget inside a 470 s runner "
                              "timeout; ENG8H-F1's gpu_F completed in 3 parts)"}
    for name, l in out.items():
        l["command"] = (f"forge-gpu-run --min {l['min']} --max 540 --label eng9a-{name} -- timeout {l['timeout']}s "
                        f"python3 -B -P scripts/eng9a_gpu_step.py {name}")
        l["write_once"] = [f"artifacts/eng9a/gpu/{name}/"] + (
            [f"artifacts/eng9a/suite/gpu_{name[4]}/part_<n>/", f"/tmp/eng9a_pt/gpu_{name[4]}_<n>/ (pytest basetemp)"]
            if name.startswith("gpu_") else [f"/tmp/eng9a_gpu/{name}/ (arrays and scratch, rewritten)"])
        l["preflight"] = f"python3 -B -P scripts/eng9a_gpu_line.py preflight {name}"
        l["post_device_steps"] = post_steps(name)
    return out


def post_steps(name):
    if name == "ga3_E":
        return ["junit parse to per-ID outcomes (scripts/eng9a_gpu_step.py junit_outcomes, driven on the CPU lane in "
                "LEASE_SIDE.json) and eng9a_gpu_verdict.py ga3 (driven on fixtures in VERDICT_FIXTURES.json)"]
    if name.startswith("ga6_"):
        return ["eng9a_gpu_step.py compare_arrays (dtype, shape, uint32 views, L19) and eng9a_gpu_verdict.py ga6, "
                "both driven on fixtures in VERDICT_FIXTURES.json; the consumer child driven on the CPU build under "
                "the stand-in in HOST_PROOF.json"]
    return ["eng9a_suite.py per-ID plugin and merge (driven on CPU by the cpu99/cpuempty series of GA4) and "
            "eng9a_compare.py --lane gpu against EXPECTED_CHANGES.json (its rule run on the CPU series in GA4)"]


def stage():
    data = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cwd": "worktree root",
            "how_to_run": "python3 -B -P scripts/eng9a_gpu_line.py run <line> (runs preflight, then exactly 'command')",
            "after_all": ["python3 -B -P scripts/eng9a_gpu_verdict.py   (GA3, GA5, GA6 -> artifacts/eng9a/GPU_VERDICT.json)"],
            "order": "ga3_E, ga6_voice, ga6_grapa; then gpu_B_01.. until series gpu_B is complete and gpu_E_01.. until "
                     "series gpu_E is complete; later lines print 'already complete'",
            "retry": "forge exit 75, 76 or inner 124: move artifacts/eng9a/gpu/<line>/ to "
                     "artifacts/eng9a/gpu/<line>.attempt<k>/ (never delete), then rerun; a line with a RESULT.json is "
                     "not retried; any other exit is recorded and not retried",
            "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                     "RLIMIT_AS or touches CUDA_VISIBLE_DEVICES",
            "mutants": "none staged: no mutant build runs on a GPU",
            "lines": lines()}
    with open(os.path.join(ROOT, "artifacts/eng9a/GPU_LINES.json"), "x") as f:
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
    got = sha(os.path.join(ROOT, f"tensor_cuda/build-eng9a/{arm}/module", SO))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): Build {arm} module {got} != receipt {rec['module_sha256']}")
    subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng9a_suite.py"), "tree", arm],
                   check=True, cwd=ROOT, capture_output=True)
    tree_so = os.path.join(f"/tmp/eng9a_tree_{arm}/tensor_cuda/tensor_cuda", SO)
    if sha(tree_so) != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): tree {arm} module differs from its receipt")
    return {"module_sha256": got, "tree": f"/tmp/eng9a_tree_{arm}"}


def preflight_tcsig():
    rec = json.load(open(os.path.join(ROOT, TCSIG_RECEIPT)))
    got = sha(os.path.join(ROOT, rec["module_copy_rel"]))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): tc_signal module {got} != receipt {rec['module_sha256']}")
    return {"tc_signal_sha256": got}


def preflight(name):
    if os.path.exists(os.path.join(ROOT, "artifacts/eng9a/gpu", name)):
        raise SystemExit(f"REFUSED: artifacts/eng9a/gpu/{name} exists (write-once)")
    if name.startswith("gpu_"):
        return {name[4]: preflight_arm(name[4])}
    out = {"B": preflight_arm("B"), "E": preflight_arm("E")}
    if name == "ga6_voice":
        out["tc_signal"] = preflight_tcsig()
    return out


def dry(name):
    l = json.load(open(os.path.join(ROOT, "artifacts/eng9a/GPU_LINES.json")))["lines"][name]
    pre = preflight(name)
    os.makedirs("/tmp/eng9a_scratch", exist_ok=True)
    log = "/tmp/eng9a_scratch/forge.log"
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
    os.makedirs(os.path.join(ROOT, "artifacts/eng9a/gpu_dry"), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng9a/gpu_dry", name + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(name, "dry exit", p.returncode, "budget>=min", rec["budget_ge_min"], "record", rec["governor_or_lease_record"])
    return p.returncode


def run(name):
    l = json.load(open(os.path.join(ROOT, "artifacts/eng9a/GPU_LINES.json")))["lines"][name]
    pre = preflight(name)
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    log = os.path.join(ROOT, f"logs/eng9a_gpu_{name}.log")
    with open(log, "ab") as f:
        p = subprocess.run(l["command"].split(), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    res_path = os.path.join(ROOT, "artifacts/eng9a/gpu", name, "RESULT.json")
    rec = {"line": name, "command": l["command"], "forge_exit": p.returncode, "inner_timeout": p.returncode == 124,
           "step_result_present": os.path.exists(res_path), "log": os.path.relpath(log, ROOT), "log_sha256": sha(log),
           "preflight": pre, "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng9a/gpu", name, "LINE_RUN.json"), "w") as f:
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
