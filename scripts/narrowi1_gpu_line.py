"""NARROW-I1 GPU line runner (G6, G4's GPU half, mutant n2): stage, dry-run, lease-side check and lead run.

  python3 -B -P scripts/narrowi1_gpu_line.py stage                 # writes artifacts/narrowi1/GPU_LINES.json
  python3 -B -P scripts/narrowi1_gpu_line.py dry <line>            # FORGE_GPU_DRY_RUN=1, expects 78
  python3 -B -P scripts/narrowi1_gpu_line.py leaseside <line>      # sealed argv under bwrap, no NVIDIA nodes
  python3 -B -P scripts/narrowi1_gpu_line.py run <line>            # the lead, with the GPU visible

Before the lease (dry and run): every script in SCRIPTS matches GPU_LINES.json's sha256, every arm's module matches
its build receipt (L103), the line's output folder does not exist, and suite lines have their mirror
(scripts/narrowi1_suite.py mirror, rebuilt from the receipts if /tmp lost it). run records forge-gpu-run's exit, the
step's exit (EXIT.json written by this runner from the step's STEP/VERDICT files) and the log's sha256 (L45).
Prior art: scripts/eng6_gpu_line.py (this repo), copied in shape. No other prior art known to me.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "artifacts/narrowi1")
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
SCRIPTS = ["scripts/narrowi1_gpu_step.py", "scripts/narrowi1_gpu_cases.py", "scripts/narrowi1_gpu_verdict.py",
           "scripts/narrowi1_gpu_suite.py", "scripts/narrowi1_suite.py", "scripts/narrowi1_rows.py",
           "tensor_cuda/tests/support/cudart_count.c"]
PKG = {"B": ("tensor_cuda/build-narrowi1/B/src_root/tensor_cuda", "artifacts/narrowi1/build/BUILD_B.json"),
       "E": ("tensor_cuda/build-narrowi1/E/src_root/tensor_cuda", "artifacts/narrowi1/build/BUILD_E.json"),
       "n2": ("/tmp/narrowi1_mut/n2/src_root/tensor_cuda", "artifacts/narrowi1/mutants/build/BUILD_n2.json")}
GIB = 1 << 30
DESC = {
    "d1": ("G6 D1: apa_quantize_gather, boundaries fp16 [2^31], codebook [2^31 + 1]; B gives codebook[0] where the "
           "host reference gives the last entry; E refuses", 180, 420, int(4.7 * GIB)),
    "d6c": ("G6 D6c: int4_linear_fused K = 2^31 (tile); B returns 0 where the host reference is 1; E refuses",
            180, 420, int(5.6 * GIB)),
    "d8c": ("G6 D8c: intn_linear_fused K = 2^31 (tile); B returns 0 where the host reference is 1; E refuses",
            180, 420, int(5.1 * GIB)),
    "d10c": ("G6 D10c: mxfp4_linear G = 2^26 (K = 2^31, tile); B returns 0 where the host reference is 1; E refuses",
             180, 420, int(5.7 * GIB)),
    "d8a": ("G6 D8a: intn_linear_fused M = 2^31; B leaves sampled rows unwritten (poisoned allocation) against the "
            "host reference 1; E refuses", 180, 420, int(1 * GIB)),
    "d6b": ("G6 D6b: int4_linear_fused N = 2^31 (10 GiB, R-8 pre-check); B leaves outputs unwritten; E refuses",
            180, 420, int(2.6 * GIB)),
    "d7": ("G6 D7: intn_linear_fused N = 2^31 GEMV (10 GiB, R-8 pre-check); B leaves outputs unwritten; E refuses",
           180, 420, int(2.6 * GIB)),
    "d12": ("G6 D12: Lq and window = 2^32 + 5 in the five bindings, small tensors; B runs as with 5; E refuses",
            120, 420, int(1 * GIB)),
    "r6b_device": ("G2 R-6 (b) device row (needs a CUDA tensor): rotated on cuda, boundaries on cpu; E refuses with "
                   "0 CUDA calls", 120, 420, int(1 * GIB)),
    "n2": ("G7 mutant n2 (S refusal after the output allocation): device bulk/rank [1, 2^31]; E 0 allocation calls, "
           "n2 >= 1 and its marker", 180, 420, int(1 * GIB)),
}
for _arm in ("B", "E"):
    for _k in range(1, 11):
        DESC[f"g4_{_arm}_{_k:02d}"] = (f"G4 GPU half: production suite on {_arm}, chunk {_k} of at most 10 (330 s "
                                       "test budget; exits at once when the series is complete)", 480, 500,
                                       int(6 * GIB))


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def arms(line):
    if line.startswith("g4_"):
        return [line.split("_")[1]]
    return {"r6b_device": ["E"], "n2": ["E", "n2"]}.get(line, ["B", "E"])


def forge_argv(line):
    _, mn, inner, _ = DESC[line]
    return ["forge-gpu-run", "--min", str(mn), "--max", "540", "--label", f"narrowi1-{line}", "--", "timeout",
            f"{inner}s", "python3", "-B", "-P", "scripts/narrowi1_gpu_step.py", line]


def write_once(line):
    p = [f"artifacts/narrowi1/gpu/{line}/"]
    if line.startswith("g4_"):
        a, k = line.split("_")[1], int(line.split("_")[2])
        p.append(f"artifacts/narrowi1/g4/gpu_{a}/part_<n> (the next part number; part {k} when chunks run in order)")
    return p


def module_ok(arm):
    pp, rr = PKG[arm]
    pp = pp if os.path.isabs(pp) else os.path.join(ROOT, pp)
    want = json.load(open(os.path.join(ROOT, rr)))["module_sha256"]
    got = sha(os.path.join(pp, "tensor_cuda", SO))
    return want, got


def prelease(line, staged):
    errs = []
    for s in SCRIPTS:
        if sha(os.path.join(ROOT, s)) != staged["scripts_sha256"][s]:
            errs.append(f"{s} differs from GPU_LINES.json")
    for a in arms(line):
        want, got = module_ok(a)
        if want != got:
            errs.append(f"module {a}: {got} != receipt {want}")
    if os.path.exists(os.path.join(ART, "gpu", line)):
        errs.append(f"artifacts/narrowi1/gpu/{line} exists (move it to <line>.attempt<k> first)")
    if line.startswith("g4_") and not errs:
        r = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/narrowi1_suite.py"), "mirror",
                            arms(line)[0]], cwd=ROOT, capture_output=True, text=True, timeout=1500)
        if r.returncode != 0:
            errs.append("mirror: " + (r.stderr or r.stdout)[-500:])
    return errs


def stage():
    lines = []
    for line, (desc, mn, inner, host) in DESC.items():
        lines.append({"line": line, "description": desc, "lead_command": f"python3 -B -P scripts/narrowi1_gpu_line.py run {line}",
                      "forge_command": " ".join(forge_argv(line)), "min_s": mn, "max_s": 540, "inner_timeout_s": inner,
                      "modules": {a: module_ok(a)[0] for a in arms(line)}, "expected_peak_host_bytes": host,
                      "write_once_paths": write_once(line), "step_script": "scripts/narrowi1_gpu_step.py",
                      "lease_check_site": "scripts/narrowi1_gpu_step.py:2 (before any engine or CUDA import)",
                      "dry_run_receipt": f"artifacts/narrowi1/gpu_dry/{line}.json",
                      "lease_side_receipt": f"artifacts/narrowi1/LEASE_SIDE.json[{line}]"})
    rec = {"written_utc": now(), "order": "orders/NARROW_I1_REFUSE_NARROWED_EXTENTS.md (G6, G4 GPU half, G7 n2, "
                                          "R-6 (b) device row)",
           "cwd": "this worktree's root (tensor_fork_apa_wt_narrowi1)",
           "run_each_with": "python3 -B -P scripts/narrowi1_gpu_line.py run <line>",
           "scripts_sha256": {s: sha(os.path.join(ROOT, s)) for s in SCRIPTS},
           "environment": "the lead's environment with the GPU visible; the step refuses (exit 7) when "
                          "CUDA_VISIBLE_DEVICES is 99 or empty; no NARROW-I1 script removes or overrides it",
           "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line "
                    "sets RLIMIT_AS / ulimit -v / prlimit; no line runs compute-sanitizer",
           "r8": "each arm's child starts only if nvidia-smi reports free memory >= the line's device bytes + 512 MiB "
                 "(scripts/narrowi1_gpu_step.py LINES); otherwise VERDICT 'not run (R-8)', exit 3 (not a pass)",
           "exits": {"0": "PASS", "1": "FAIL (verdict)", "3": "not run (R-8)", "5": "module sha256 mismatch",
                     "6": "output folder exists", "7": "CUDA hidden", "124": "inner timeout (never a pass)"},
           "retry": "rc 75, 76 or 124: move artifacts/narrowi1/gpu/<line>/ to <line>.attempt<k>/ (never delete) and "
                    "relaunch; any other exit is recorded and not retried",
           "order_of_lines": "d12, r6b_device, n2, d1, d6c, d8c, d10c, d8a, then d6b and d7 (10 GiB); then the g4 "
                             "chunks B_01.. until complete, then E_01..; unneeded chunks exit at once",
           "after_lines_cpu": [
               "python3 -B -P scripts/narrowi1_suite.py compare gpu_B gpu_E artifacts/narrowi1/G4_GPU_COMPARE.json",
               "python3 -B -P scripts/narrowi1_models.py tensor_cuda/build-narrowi1/E/src_root/tensor_cuda "
               "artifacts/narrowi1/G5_MODELS_E_after_gpu.json   (G5 (ii): reads gpu/<line>/VERDICT.json B_effect)",
               "python3 -B -P scripts/narrowi1_mutants.py results   (after copying n2's verdict: see MUTANTS.json)"],
           "post_device_steps": ["scripts/narrowi1_gpu_verdict.py line_verdict, driven on constructed records "
                                 "(artifacts/narrowi1/GPU_VERDICT_DRIVE.json)",
                                 "R-8 not-run branch, driven under the lease-side bwrap run (LEASE_SIDE.json)"],
           "lines": lines}
    json.dump(rec, open(os.path.join(ART, "GPU_LINES.json"), "w"), indent=1)
    print("staged", len(lines))


def dry(line):
    staged = json.load(open(os.path.join(ART, "GPU_LINES.json")))
    errs = prelease(line, staged)
    d = os.path.join(ART, "gpu_dry")
    os.makedirs(d, exist_ok=True)
    log = f"/tmp/narrowi1_tmp/fgr_dry_{line}.log"
    env = dict(os.environ, FORGE_GPU_DRY_RUN="1", FORGE_GPU_RUN_LOG=log)
    r = subprocess.run(forge_argv(line), cwd=ROOT, capture_output=True, text=True, env=env, timeout=120) \
        if not errs else None
    out = (r.stdout if r else "")
    parsed = None
    for chunk in (out, r.stderr if r else ""):
        if "DRY RUN " in chunk:
            try:
                parsed = json.loads(chunk.split("DRY RUN ", 1)[1].strip().splitlines()[0])
                break
            except Exception:  # noqa: BLE001
                continue
    rec = {"line": line, "time": now(), "prelease_errors": errs, "argv": forge_argv(line),
           "exit": r.returncode if r else None, "stdout": out[-3000:], "stderr": (r.stderr if r else "")[-3000:],
           "dry_json": parsed, "forge_run_log": log, "forge_run_log_exists": os.path.exists(log),
           "forge_run_log_bytes": os.path.getsize(log) if os.path.exists(log) else 0,
           "output_folder_created": os.path.exists(os.path.join(ART, "gpu", line)),
           "budget_ge_min": bool(parsed) and parsed.get("budget", 0) >= parsed.get("min", 1e9),
           "min_le_480_le_max_minus_margin": bool(parsed) and parsed.get("min", 1e9) <= 480 <= parsed.get("max", 0)
           - parsed.get("margin", 0)}
    json.dump(rec, open(os.path.join(d, f"{line}.json"), "w"), indent=1)
    print(line, "exit", rec["exit"], "errors", errs, "log bytes", rec["forge_run_log_bytes"])
    return rec


def leaseside(line):
    sd = "/tmp/narrowi1_tmp/standin"
    os.makedirs(sd, exist_ok=True)
    stand = os.path.join(sd, "forge-gpu-lease-check")
    with open(stand, "w") as f:
        f.write("#!/bin/sh\n# NARROW-I1 host-only stand-in: refuses when a GPU is visible\n"
                "for n in /dev/nvidia0 /dev/nvidiactl; do [ -e \"$n\" ] && { echo \"stand-in: $n present\" >&2; "
                "exit 3; }; done\nnvidia-smi -L >/dev/null 2>&1 && { echo 'stand-in: nvidia-smi sees a GPU' >&2; "
                "exit 3; }\nexit 0\n")
    os.chmod(stand, 0o755)
    argv = forge_argv(line)
    sealed = argv[argv.index("--") + 1:]
    tmpfs = ["--tmpfs", os.path.join(ART, "gpu"), "--tmpfs", os.path.join(ART, "g4")]
    os.makedirs(os.path.join(ART, "gpu"), exist_ok=True)
    os.makedirs(os.path.join(ART, "g4"), exist_ok=True)
    path = sd + ":" + os.environ.get("PATH", "")
    import shlex
    show = (f"rc=$?; echo NARROWI1_LEASESIDE_EXIT $rc; ls /dev | grep -c nvidia; find artifacts/narrowi1/gpu "
            f"artifacts/narrowi1/g4 -type f | sort; cat artifacts/narrowi1/gpu/{line}/VERDICT.json 2>/dev/null; "
            f"exit $rc")
    cmd = ["bwrap", "--dev-bind", "/", "/", "--dev", "/dev", *tmpfs, "--setenv", "PATH", path, "--chdir", ROOT,
           "--", "sh", "-c", shlex.join(sealed) + "; " + show]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    rec = {"line": line, "time": now(), "bwrap_argv": cmd, "sealed_argv": sealed, "exit": r.returncode,
           "stdout_tail": r.stdout[-1500:], "stderr_tail": r.stderr[-1500:], "standin": stand,
           "standin_sha256": sha(stand), "PATH": path,
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
           "output_folder_left_on_disk": os.path.exists(os.path.join(ART, "gpu", line))}
    p = os.path.join(ART, "LEASE_SIDE.json")
    allrec = json.load(open(p)) if os.path.exists(p) else {"rows": {}}
    allrec["rows"][line] = rec
    json.dump(allrec, open(p, "w"), indent=1)
    print(line, "exit", r.returncode, r.stderr.strip()[-200:])


def run(line):
    staged = json.load(open(os.path.join(ART, "GPU_LINES.json")))
    errs = prelease(line, staged)
    if errs:
        raise SystemExit("REFUSED before the lease: " + "; ".join(errs))
    ld = os.path.join(ART, "gpu_logs")
    os.makedirs(ld, exist_ok=True)
    log = os.path.join(ld, f"{line}.log")
    if os.path.exists(log):
        os.replace(log, log + "." + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"))
    t0 = now()
    with open(log, "wb") as f:
        r = subprocess.run(forge_argv(line), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=700)
    v = os.path.join(ART, "gpu", line, "VERDICT.json")
    rec = {"line": line, "start": t0, "end": now(), "forge_exit": r.returncode,
           "inner_exit": r.returncode if os.path.exists(os.path.join(ART, "gpu", line)) else None,
           "inner_exit_note": "forge-gpu-run returns its command's exit; 124 is the inner timeout (never a pass)",
           "log": os.path.relpath(log, ROOT), "log_sha256": sha(log),
           "verdict": json.load(open(v)) if os.path.exists(v) else None}
    json.dump(rec, open(os.path.join(ld, f"{line}.run.json"), "w"), indent=1)
    print(json.dumps({k: rec[k] for k in ("line", "forge_exit", "log_sha256")}))
    return r.returncode


def main():
    cmd = sys.argv[1]
    if cmd == "stage":
        stage()
    elif cmd == "dry":
        for line in sys.argv[2:]:
            dry(line)
    elif cmd == "leaseside":
        for line in sys.argv[2:]:
            leaseside(line)
    elif cmd == "run":
        sys.exit(run(sys.argv[2]))


if __name__ == "__main__":
    main()
