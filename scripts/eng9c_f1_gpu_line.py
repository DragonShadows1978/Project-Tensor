"""ENG9C-F1 staged GPU lines: scripts/eng9c_gpu_line.py with this round's lines, arms, receipts and scratch."""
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
RECEIPTS = {"B": "artifacts/eng9c/build/BUILD_B.json", "D": "artifacts/eng9c_f1/build/BUILD_D.json"}
MODULES = {"B": "tensor_cuda/build-eng9c/B/module", "D": "tensor_cuda/build-eng9c-f1/D/module"}
FR = "/mnt/ForgeRealm/tmp/eng9cf1_"
SUITE = {"B": ("scripts/eng9c_f1_suite.py", FR + "tree_B"), "D": ("scripts/eng9c_f1_suite.py", FR + "tree_D")}
TCSIG_RECEIPT = "artifacts/eng9c/build/BUILD_TCSIG.json"
OUT = "artifacts/eng9c_f1"


def lines():
    out = {
        "gf1_values": {"min": 180, "timeout": 300, "peak_host_bytes": 2 * GIB,
                       "gate": "gf1_values: APA gradients on the device against APA_READERS.json",
                       "expect": "child D: (a) q, k, kq frozen, v active: v.grad after a write to v between the forward "
                                 "and the backward equals the no-write v.grad bitwise, for all seven variants; (b) "
                                 "variants a, b, f_pass_a with q, k, v active: dQ, dK, dV after a write to out equal "
                                 "the no-write run's bitwise. Gated cells: one query row per head (each key gets one "
                                 "contribution, so the atomicAdd variants have no order to vary) for every variant, "
                                 "and six query rows for the owner-computed variants f, f_pass_a, g1, g2; six query "
                                 "rows on a, b, d are recorded only (atomicAdd order). Every gated cell's two no-write "
                                 "runs are equal. Child B (no saved-slot check): a write to each of q, k, kq, v, out "
                                 "changes only gradients APA_READERS.json lists as readers; a write to v changes dQ on "
                                 "every variant and a write to out changes dQ on d, f, g1, g2 (the compare sees a "
                                 "stale read). Operands and gradients nonzero and non-constant (R-F8), checked",
                       "estimate_s": "30 (two children, about 110 small forward and backward calls in all)"},
        "gf4_D": {"min": 180, "timeout": 300, "peak_host_bytes": 3 * GIB,
                  "gate": "GC4's GPU rows and test_eng9c_saved_revision.py's GPU rows on Build D",
                  "expect": "every test ID of test_checkpoint.py, test_bwd_r4_checkpoint_revision.py, "
                            "test_bwd_r1_hook.py::test_gpu_actual_write_rejected, "
                            "test_eng8a_gpu.py::test_gl3_nan_to_num_grad_after_inplace_write, every "
                            "tensor_cuda/tests/test_eng9a_*.py file and test_eng9c_saved_revision.py's GPU rows passes "
                            "on the GPU lane; every ID Build C's recorded gc4_C line holds has the same outcome on D",
                  "estimate_s": "20 (ENG9-C's gc4_C ran 17 s with two arms in T30)"},
        "gf8_voice": {"min": 180, "timeout": 470, "peak_host_bytes": 8 * GIB,
                      "gate": "Voice: wave_with_grad + loss_and_backward on HP1 LJ001-0004 / af_jessica",
                      "expect": "children B, D, B again: every gradient array of D equals B's bitwise (unsigned views "
                                "after dtype and shape checks); L19 under R-F8 (one element: nonzero; two or more: "
                                "nonzero and non-constant); B against B again shows the run-to-run floor; frozen "
                                "cached weights have .grad None on D as on B; no refusal raised (every child exits 0)",
                      "estimate_s": "40 (ENG9-C's gc8_voice ran 31 s in T30)"},
        "gf8_grapa": {"min": 180, "timeout": 470, "peak_host_bytes": 10 * GIB,
                      "gate": "GRAPA: one training step of GRAPA_MLA(MLAConfig200)",
                      "expect": "children B, D, B again: every parameter's gradient of D equals B's bitwise; L19 under "
                                "R-F8; B against B again shows the run-to-run floor; frozen operands have .grad None "
                                "on D as on B; no refusal raised (every child exits 0)",
                      "estimate_s": "100 (ENG9-C's gc8_grapa ran 90 s in T30)"},
    }
    for i in range(1, SUITE_LINES + 1):
        out[f"gpu_D_{i:02d}"] = {
            "min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB,
            "gate": "GPU suite per test ID, series gpu_D against ENG9-C's complete gpu_C series (module a060bd4a..., "
                    "Build C) (scripts/eng9c_f1_compare.py, lane gpu, artifacts/eng9c_f1/EXPECTED_CHANGES.json)",
            "expect": "one budgeted part (200 s) of series gpu_D; a line after the series completes prints "
                      "'already complete'",
            "estimate_s": "<= 230 (ENG9-C's gpu_C series completed in 4 parts of at most 212 s)"}
    for name, l in out.items():
        l["command"] = (f"forge-gpu-run --min {l['min']} --max 540 --label eng9cf1-{name} -- timeout {l['timeout']}s "
                        f"python3 -B -P scripts/eng9c_f1_gpu_step.py {name}")
        l["write_once"] = [f"{OUT}/gpu/{name}/"] + (
            [f"{OUT}/suite/gpu_D/part_<n>/", FR + "pt/gpu_D_<n>/ (pytest basetemp)"]
            if name.startswith("gpu_") else [f"{FR}gpu/{name}/ (arrays and scratch, rewritten)"])
        l["preflight"] = f"python3 -B -P scripts/eng9c_f1_gpu_line.py preflight {name}"
        l["post_device_steps"] = post_steps(name)
    return out


def post_steps(name):
    if name == "gf1_values":
        return ["eng9c_f1_gpu_child.py compare() and L19 classes, driven under the stand-in in HOST_PROOF.json; "
                "eng9c_f1_gpu_verdict.py gf1, driven on fixtures in VERDICT_FIXTURES.json"]
    if name == "gf4_D":
        return ["eng9c_f1_gpu_verdict.py gf4 (driven on fixtures in VERDICT_FIXTURES.json); the step's child runs on "
                "the CPU lane in LEASE_SIDE.json"]
    if name.startswith("gf8_"):
        return ["eng9c_f1_gpu_step.py compare_arrays (dtype, shape, unsigned views, L19 under R-F8) and "
                "eng9c_f1_gpu_verdict.py gf8, driven on fixtures in VERDICT_FIXTURES.json; the consumer child driven on "
                "the CPU build under the stand-in in HOST_PROOF.json"]
    return ["eng9c_f1_suite.py per-ID plugin and merge (driven on CPU by the cpu99/cpuempty series of GCF5) and "
            "eng9c_f1_compare.py --lane gpu against EXPECTED_CHANGES.json (its rule run on the CPU series in GCF5)"]


def stage():
    data = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cwd": "worktree root",
            "how_to_run": "python3 -B -P scripts/eng9c_f1_gpu_line.py run <line> (runs preflight, then exactly 'command')",
            "after_all": ["python3 -B -P scripts/eng9c_f1_gpu_verdict.py   (gf1_values, gf4_D, gf8_*, gpu_D -> "
                          "artifacts/eng9c_f1/GPU_VERDICT.json)"],
            "order": "gf1_values, gf4_D, gf8_voice, gf8_grapa; then gpu_D_01.. until series gpu_D is complete; later "
                     "lines print 'already complete'. The reference is ENG9-C's complete series "
                     "artifacts/eng9c/suite/gpu_C (module a060bd4a..., Build C); no new gpu_C series is staged",
            "retry": "forge exit 75 (lease not taken): only a line with no RESULT.json under "
                     "artifacts/eng9c_f1/gpu/<line>/; move that folder to artifacts/eng9c_f1/gpu/<line>.attempt<k>/ "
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
    out = {"D": preflight_arm("D")}
    if name != "gf4_D":
        out["B"] = preflight_arm("B")
    if name == "gf8_voice":
        out["tc_signal"] = preflight_tcsig()
    return out


def dry(name):
    l = json.load(open(os.path.join(ROOT, OUT, "GPU_LINES.json")))["lines"][name]
    pre = preflight(name)
    os.makedirs(FR + "tmp", exist_ok=True)
    log = FR + "tmp/forge_dry.log"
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
    log = os.path.join(ROOT, f"{OUT}/gpu_logs/eng9c_f1_gpu_{name}.log")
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
