"""ENG9-C staged GPU lines: scripts/eng9a_f1_gpu_line.py with this round's lines, arms, receipts and scratch."""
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
RECEIPTS = {"B": "artifacts/eng9c/build/BUILD_B.json", "C": "artifacts/eng9c/build/BUILD_C.json"}
MODULES = {"B": "tensor_cuda/build-eng9c/B/module", "C": "tensor_cuda/build-eng9c/C/module"}
SUITE = {"B": ("scripts/eng9c_suite.py", "/tmp/eng9c_tree_B"), "C": ("scripts/eng9c_suite.py", "/tmp/eng9c_tree_C")}
TCSIG_RECEIPT = "artifacts/eng9c/build/BUILD_TCSIG.json"
OUT = "artifacts/eng9c"


def lines():
    out = {
        "gc4_C": {"min": 180, "timeout": 300, "peak_host_bytes": 3 * GIB,
                  "gate": "GC4 GPU rows (and GC1's GPU value rows) on Build C, with Build B's outcomes beside them",
                  "expect": "Build C: every test ID of test_checkpoint.py, test_bwd_r4_checkpoint_revision.py, "
                            "test_bwd_r1_hook.py::test_gpu_actual_write_rejected, "
                            "test_eng8a_gpu.py::test_gl3_nan_to_num_grad_after_inplace_write, every "
                            "tensor_cuda/tests/test_eng9a_*.py file and test_eng9c_saved_revision.py's GPU rows passes "
                            "on the GPU lane; Build B's outcomes of the same files are recorded beside them (B's tree "
                            "has no test_eng9c_* file)",
                  "estimate_s": "60 (ENG9A-F1's ga3_F ran under 120 s with four files; two pytest children)"},
        "gc7_values": {"min": 180, "timeout": 300, "peak_host_bytes": 2 * GIB,
                       "gate": "GC7 values on the device",
                       "expect": "child B: after b.fill_(7.0) between y = a * b and the backward, a.grad equals 7 "
                                 "everywhere; child C: the same call raises the ruled mul input 1 text and a.grad, "
                                 "set by an earlier completed backward, holds its prior values bitwise; operands "
                                 "nonzero and non-constant, checked before use",
                       "estimate_s": "20 (two children of a few ops each)"},
        "gc8_voice": {"min": 180, "timeout": 470, "peak_host_bytes": 8 * GIB,
                      "gate": "GC8 Voice: wave_with_grad + loss_and_backward on HP1 LJ001-0004 / af_jessica",
                      "expect": "children B, C, B again: every gradient array of C equals B's bitwise (unsigned "
                                "views after dtype and shape checks); L19 under R-F8 (one element: nonzero; two or "
                                "more: nonzero and non-constant), each array's element count and class recorded; B "
                                "against B again shows the run-to-run floor; frozen cached weights have .grad None on "
                                "C as on B; no refusal raised (every child exits 0)",
                      "estimate_s": "<= 300 (ENG9A-F1's ga6_voice_F line in T29, under 120 s)"},
        "gc8_grapa": {"min": 180, "timeout": 470, "peak_host_bytes": 10 * GIB,
                      "gate": "GC8 GRAPA: one training step of GRAPA_MLA(MLAConfig200)",
                      "expect": "children B, C, B again: every parameter's gradient of C equals B's bitwise; L19 "
                                "under R-F8 with each array's element count and class recorded; B against B again "
                                "shows the run-to-run floor; frozen operands have .grad None on C as on B; no refusal "
                                "raised (every child exits 0)",
                      "estimate_s": "<= 300 (ENG9A-F1's ga6_grapa_F line in T29, under 120 s; round 1's ran 195 s)"},
        "gc9_cost": {"min": 360, "timeout": 470, "peak_host_bytes": 3 * GIB,
                     "gate": "GC9 cost (reported, no bar)",
                     "expect": "quiet gate (up to 120 s in 15 s steps: no external seat shim or *-seat process and "
                               "1-minute load <= 4, else run flagged quiet: false); one B and one C warm-up process; "
                               "9 alternating B/C process pairs and 9 B/B pairs, each process timing forward plus "
                               "backward of a 10,000-op elementwise chain (mul records two slots, sigmoid one); "
                               "per-pair wall times, median C/B and B/B ratios, load and seat processes at each "
                               "process start and end",
                     "estimate_s": "see GC9_STANDIN.json (the 20 processes timed on the CPU host under the stand-in)"},
    }
    for i in range(1, SUITE_LINES + 1):
        out[f"gpu_C_{i:02d}"] = {
            "min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB,
            "gate": "GC6 suite per test ID, series gpu_C against ENG9A-F1's complete gpu_F series (module "
                    "6220d493..., Build B) (scripts/eng9c_compare.py, lane gpu, artifacts/eng9c/EXPECTED_CHANGES.json)",
            "expect": "one budgeted part (200 s) of series gpu_C; a line after the series completes prints "
                      "'already complete'",
            "estimate_s": "<= 470 (ENG9A-F1's gpu_F series completed in 3 parts of 200 s)"}
    for name, l in out.items():
        l["command"] = (f"forge-gpu-run --min {l['min']} --max 540 --label eng9c-{name} -- timeout {l['timeout']}s "
                        f"python3 -B -P scripts/eng9c_gpu_step.py {name}")
        l["write_once"] = [f"{OUT}/gpu/{name}/"] + (
            [f"{OUT}/suite/gpu_C/part_<n>/", "/tmp/eng9c_pt/gpu_C_<n>/ (pytest basetemp)"]
            if name.startswith("gpu_") else [f"/tmp/eng9c_gpu/{name}/ (arrays and scratch, rewritten)"])
        l["preflight"] = f"python3 -B -P scripts/eng9c_gpu_line.py preflight {name}"
        l["post_device_steps"] = post_steps(name)
    return out


def post_steps(name):
    if name in ("gc4_C", "gc7_values", "gc9_cost"):
        return ["eng9c_gpu_verdict.py (driven on fixtures in VERDICT_FIXTURES.json); the step's children run on the CPU "
                "lane in LEASE_SIDE.json"]
    if name.startswith("gc8_"):
        return ["eng9c_gpu_step.py compare_arrays (dtype, shape, unsigned views, L19 under R-F8) and "
                "eng9c_gpu_verdict.py gc8, driven on fixtures in VERDICT_FIXTURES.json; the consumer child driven on "
                "the CPU build under the stand-in in HOST_PROOF.json"]
    return ["eng9c_suite.py per-ID plugin and merge (driven on CPU by the cpu99/cpuempty series of GC5) and "
            "eng9c_compare.py --lane gpu against EXPECTED_CHANGES.json (its rule run on the CPU series in GC5)"]


def stage():
    data = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cwd": "worktree root",
            "how_to_run": "python3 -B -P scripts/eng9c_gpu_line.py run <line> (runs preflight, then exactly 'command')",
            "after_all": ["python3 -B -P scripts/eng9c_gpu_verdict.py   (GC4 GPU rows, GC6, GC7, GC8, GC9 -> "
                          "artifacts/eng9c/GPU_VERDICT.json)"],
            "order": "gc4_C, gc7_values, gc8_voice, gc8_grapa, gc9_cost; then gpu_C_01.. until series gpu_C is "
                     "complete; later lines print 'already complete'. The gpu_B reference is ENG9A-F1's complete "
                     "series artifacts/eng9a_f1/suite/gpu_F (module 6220d493..., which is Build B; no new gpu_B series "
                     "is staged)",
            "retry": "forge exit 75 (lease not taken): only a line with no RESULT.json under "
                     "artifacts/eng9c/gpu/<line>/; move that folder to artifacts/eng9c/gpu/<line>.attempt<k>/ "
                     "(never delete), then rerun; any other exit is recorded and not retried",
            "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                     "RLIMIT_AS or touches CUDA_VISIBLE_DEVICES",
            "mutants": "none staged: no mutant build runs on a GPU",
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


def preflight_tcsig():
    rec = json.load(open(os.path.join(ROOT, TCSIG_RECEIPT)))
    got = sha(os.path.join(ROOT, rec["module_copy_rel"]))
    if got != rec["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): tc_signal module {got} != receipt {rec['module_sha256']}")
    return {"tc_signal_sha256": got}


def preflight(name):
    if os.path.exists(os.path.join(ROOT, OUT, "gpu", name)):
        raise SystemExit(f"REFUSED: {OUT}/gpu/{name} exists (write-once)")
    if name.startswith("gpu_"):
        return {name[4]: preflight_arm(name[4])}
    out = {"B": preflight_arm("B"), "C": preflight_arm("C")}
    if name == "gc8_voice":
        out["tc_signal"] = preflight_tcsig()
    return out


def dry(name):
    l = json.load(open(os.path.join(ROOT, OUT, "GPU_LINES.json")))["lines"][name]
    pre = preflight(name)
    os.makedirs("/tmp/eng9c_scratch", exist_ok=True)
    log = "/tmp/eng9c_scratch/forge.log"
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
    log = os.path.join(ROOT, f"{OUT}/gpu_logs/eng9c_gpu_{name}.log")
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
