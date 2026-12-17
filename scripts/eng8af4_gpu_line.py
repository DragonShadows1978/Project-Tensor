"""ENG8A-F4 copy of scripts/eng8af3_gpu_line.py (paths moved; lines gl0_H, gl1v_G, gl3_I, mut_mL1, gpu_I_<n>). Staged GPU lines: write
GPU_LINES.json, preflight a line (outside the lease), dry-run it, or run it.

  python3 -B -P scripts/eng8af4_gpu_line.py stage              write artifacts/eng8a_f4/GPU_LINES.json
  python3 -B -P scripts/eng8af4_gpu_line.py preflight <line>   L103 module check, line dir absent, suite tree verified
  python3 -B -P scripts/eng8af4_gpu_line.py dry <line>         FORGE_GPU_DRY_RUN=1 (exit 78) -> artifacts/eng8a_f4/gpu_dry/
  python3 -B -P scripts/eng8af4_gpu_line.py run <line>         preflight, then exactly the staged command; records forge's
                                                               exit, whether RESULT.json exists and the log's sha256
Each command is `forge-gpu-run --min <s> --max 540 --label eng8af4-<line> -- timeout <s>s python3 -B -P
scripts/eng8af4_gpu_step.py <line>`, run from the worktree root. Exit 124 is a timeout, never a pass. Retry on 75/76/124
only after the lead moves artifacts/eng8a_f4/gpu/<line>/ to artifacts/eng8a_f4/gpu/<line>.attempt<k>/ (never deleted).

Prior art: scripts/eng8af3_gpu_line.py (ENG8A-F3; ENG5/ENG6/ENG8-A GPU line wrappers, this repo). No other prior art known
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
LINES_JSON = os.path.join(ROOT, "artifacts/eng8a_f4/GPU_LINES.json")


def lines():
    small = {"min": 120, "timeout": 300, "peak_host_bytes": 3 * GIB}
    out = {
        "gl0_H": dict(small, gate="GL0 (Build H, reproduce REV4-F01): GL3's in-place rows on H (forward, an in-place "
                                  "write of +inf or 3.0 over the input through a detached alias, backward)",
                      expect="all 6 rows FAIL: after the +inf write the gradient is 0 at the forward-time finite "
                             "positions, after the 3.0 write it is the upstream gradient at the forward-time non-finite "
                             "positions; gradient records kept for the H vs I compare"),
        "gl1v_G": dict(small, gate="GL1 values reference (Build G): the rank-9 one-element, rank-9 and rank-10 rows on G",
                       expect="rank9_one passes (gradient 1); rank9 and rank10 fail only at the non-finite positions "
                              "(G's identity) with records kept; I's records equal G's at the finite positions"),
        "gl3_I": dict(small, min=180, gate="GL3 (Build I): the in-place rows (both directions, float32/float16/bfloat16), "
                                           "the rank 9/10 rows, F3's nan_to_num gradient rows, R-G2's row, R-F5's two "
                                           "autograd rows, F1's F01/F02 rows and the C++ rows (GF4's 14), GA4/GA5's 17 rows",
                      expect="all 44 rows pass; the 12 gf4 and 7 ga45 finite-V records equal Build F's T22 records "
                             "bitwise; the in-place gradient records differ from gl0_H's exactly where H read the "
                             "written storage"),
        "mut_mL1": dict(small, gate="GL4 mL1",
                        expect="a killing row (the in-place rows) fails with marker ENG8_MUTANT_LINE mL1"),
    }
    for i in range(1, SUITE_LINES + 1):
        out[f"gpu_I_{i:02d}"] = {"min": 480, "timeout": 500, "peak_host_bytes": 6 * GIB, "gate": "GL3 suite per ID",
                                 "expect": "one budgeted part (360 s) of series gpu_I; a line after the series completes "
                                           "prints 'already complete'"}
    for name, l in out.items():
        l["command"] = (f"forge-gpu-run --min {l['min']} --max 540 --label eng8af4-{name} -- timeout {l['timeout']}s "
                        f"python3 -B -P scripts/eng8af4_gpu_step.py {name}")
        l["write_once"] = [f"artifacts/eng8a_f4/gpu/{name}/"] + (
            ["artifacts/eng8a_f4/suite/gpu_I/part_<n>/", "/tmp/eng8af4_pt/gpu_I_<n>/ (pytest basetemp)"]
            if name.startswith("gpu_") else [f"/tmp/eng8af4_pt/gpu_{name}_<k>/ (pytest basetemp per row)"])
        l["preflight"] = f"python3 -B -P scripts/eng8af4_gpu_line.py preflight {name}"
        l["post_device_steps"] = (
            ["eng8af4_suite.py per-ID plugin (driven on CPU by GL2's cpu99_I series)",
             "eng8af4_compare.py gl3_gpu gpu_F vs gpu_I (driven on constructed outcome maps: HOST_PROOF.json verdict rows)"]
            if name.startswith("gpu_") else
            ["pytest rows: .numpy() readback, uint32 bit views, informative() nonzero/non-constant checks (finite "
             "positions for the nan_to_num gradient), the in-place write readback, nonfinite_rows(), grads_equal(), "
             "np.array_equal (the GL3 rows driven end to end on the host engine under each backward rule, and the "
             "helpers on constructed arrays: HOST_PROOF.json host_rows and helper rows)",
             "eng8af4_gpu_verdict.py on RESULT.json + records (driven on constructed passing and failing sets: HOST_PROOF.json)"])
    return out


def stage():
    data = {"written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "cwd": "worktree root",
            "how_to_run": "python3 -B -P scripts/eng8af4_gpu_line.py run <line> (preflight, then exactly 'command')",
            "order": ["gl0_H", "gl1v_G", "gl3_I", "mut_mL1", "gpu_I_01", "gpu_I_02", "gpu_I_03", "gpu_I_04"],
            "after_all": ["python3 -B -P scripts/eng8af4_gpu_verdict.py   (-> artifacts/eng8a_f4/GPU_VERDICT.json: GL0 H "
                          "reproduction with the H vs I in-place gradient records, GL3 rows on I, finite-V records I vs F "
                          "bitwise, GL1 rank values G vs I, GL4 mL1, GL3 suite per-ID compare gpu_F vs gpu_I)"],
            "retry": "forge exit 75, 76 or inner 124: move artifacts/eng8a_f4/gpu/<line>/ to "
                     "artifacts/eng8a_f4/gpu/<line>.attempt<k>/ (never delete), then rerun; any other exit is recorded "
                     "and not retried",
            "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                     "RLIMIT_AS or touches CUDA_VISIBLE_DEVICES",
            "inputs": ["/tmp/eng8af4_mut/mL1/pkg (mut_mL1)", "/tmp/eng8af4_tree_I (gpu_I_*)",
                       "tensor_cuda/build-eng8a/{G,H,I}/pkg"],
            "estimate_basis": "ENG8A-F1 T22 RESULT.json times (artifacts/eng8a_f1/gpu/*/RESULT.json start/end): gf4_F 22.0 s "
                              "(14 rows), ga45_F 19.4 s (17 rows), mut_mF2 2.3 s, mut_mF6 2.5 s, gpu_F_01 376.7 s, "
                              "gpu_F_02 112.3 s, gpu_F_03/04 0.1 s. About 1.4 s per row: gl0_H 6 rows (~9 s), gl1v_G 3 rows "
                              "(~5 s), gl3_I 44 rows (~62 s), mut_mL1 6 rows (~9 s); the I suite adds 93 IDs to F's (84 "
                              "skip on a GPU, 13 GPU rows ~19 s), so ~510 s in 2 budgeted parts of <= 360 s + one test",
            "lines": lines()}
    with open(LINES_JSON, "w") as f:
        json.dump(data, f, indent=1)
    print("staged", len(data["lines"]), "lines")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def preflight(name):
    if os.path.exists(os.path.join(ROOT, "artifacts/eng8a_f4/gpu", name)):
        raise SystemExit(f"REFUSED: artifacts/eng8a_f4/gpu/{name} exists (write-once)")
    if name.startswith("gpu_I_"):
        subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/eng8af4_suite.py"), "tree", "I"],
                       check=True, cwd=ROOT, capture_output=True)
        return {"tree": "/tmp/eng8af4_tree_I (manifest and module verified)"}
    arm = name.split("_")[1]
    if arm in ("G", "H", "I"):
        rec = json.load(open(os.path.join(ROOT, {"G": "artifacts/eng8a_f2/build/BUILD_G.json",
                                                 "H": "artifacts/eng8a_f3/build/BUILD_H.json",
                                                 "I": "artifacts/eng8a_f4/build/BUILD_I.json"}[arm])))
        got = sha(os.path.join(ROOT, f"tensor_cuda/build-eng8a/{arm}/pkg/tensor_cuda", SO))
        if got != rec["module_sha256"]:
            raise SystemExit(f"REFUSED (L103): Build {arm} package module {got} != receipt {rec['module_sha256']}")
        return {"module_sha256": got}
    res = json.load(open(os.path.join(ROOT, "artifacts/eng8a_f4/MUTANT_RESULTS.json")))["mutants"][arm]["build"]
    got = sha(os.path.join(res["pkg"], "tensor_cuda", SO))
    if got != res["module_sha256"]:
        raise SystemExit(f"REFUSED (L103): mutant {arm} module {got} != receipt")
    return {"module_sha256": got, "pkg": res["pkg"]}


def dry(name):
    l = json.load(open(LINES_JSON))["lines"][name]
    pre = preflight(name)
    log = f"/tmp/eng8af4_tmp/fgr_dry_{name}.log"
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
    os.makedirs(os.path.join(ROOT, "artifacts/eng8a_f4/gpu_dry"), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng8a_f4/gpu_dry", name + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(name, "dry exit", p.returncode, "budget>=min", rec["budget_ge_min"], "record", rec["governor_or_lease_record"])
    return p.returncode


def run(name):
    l = json.load(open(LINES_JSON))["lines"][name]
    pre = preflight(name)
    log = os.path.join(ROOT, f"logs/eng8af4_gpu_{name}.log")
    with open(log, "ab") as f:
        p = subprocess.run(l["command"].split(), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    res_path = os.path.join(ROOT, "artifacts/eng8a_f4/gpu", name, "RESULT.json")
    rec = {"line": name, "command": l["command"], "forge_exit": p.returncode, "inner_timeout": p.returncode == 124,
           "step_result_present": os.path.exists(res_path), "log": os.path.relpath(log, ROOT), "log_sha256": sha(log),
           "preflight": pre, "time": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    os.makedirs(os.path.dirname(res_path), exist_ok=True)
    with open(os.path.join(ROOT, "artifacts/eng8a_f4/gpu", name, "LINE_RUN.json"), "w") as f:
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
