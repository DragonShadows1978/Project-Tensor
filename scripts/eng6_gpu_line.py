"""ENG6 GPU lines: staging (dry runs) and the lead's runner. Nothing here touches the GPU or CUDA_VISIBLE_DEVICES.

  python3 -B -P scripts/eng6_gpu_line.py stage          artifacts/eng6/GPU_LINES.json + one FORGE_GPU_DRY_RUN=1 dry run
                                                         per line (expected exit 78)
  python3 -B -P scripts/eng6_gpu_line.py run <line>     (the lead, from the worktree root) refuses before the lease if
                                                         artifacts/eng6/gpu/<line>/ exists or a module differs from its
                                                         build receipt (L103); runs the line's forge command, retrying
                                                         unchanged after 300 s on forge exit 75/76 (nothing ran), at most
                                                         6 retries; writes RESULT.json (forge exit, inner exit, timed_out:
                                                         124 is never a pass, log sha256, the line's VERDICT.json)

Each forge command: forge-gpu-run --min <s> --max 540 --label eng6-<line> -- timeout <s>s python3 -B -P
scripts/eng6_gpu_step.py <line>; the step's line 2 is the held-lease check. Copied in layout from ENG5-F2's
scripts/eng5_f2_gpu_line.py (tensor_fork_apa_wt_eng5).

Prior art: timeout(1); the house forge-gpu-run contract; ENG4/ENG5 GPU line runners (this repo).
"""
import datetime
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
PY = ["python3", "-B", "-P"]
GPU_DIR = os.path.join(ROOT, "artifacts/eng6/gpu")
DRY_DIR = os.path.join(ROOT, "artifacts/eng6/gpu_dry")
ARM = {"B": "B", "E": "E", "m05": "m05_range_check_skipped", "m06": "m06_free_status_dropped",
       "m07": "m07_error_not_consumed"}
LINES = {}
for a in ("B", "E"):
    LINES[f"g2_{a}"] = (120, 420, [a], 3 << 30, f"G2 on Build {a}: int4 (dequant / two-stage / fused GEMV and tile, "
                                                f"x float32/float16/bfloat16, zeros and symmetric) and embedding "
                                                f"(float32/float16/bfloat16 weights, ranks 1-3, backward) results")
for a in ("E", "B", "m05", "m06", "m07"):
    LINES[f"g3_{a}"] = (120, 420, [ARM[a]], 3 << 30, f"G3 on {ARM[a]}: device-index refusals (-1, V, V + 1000 at the "
                                                     f"first, middle, last position), backward after an in-place index "
                                                     f"change, cudaFree / cudaFreeAsync injection, a sticky trap")
for a in ("B", "E"):
    for i in range(1, 11):
        LINES[f"g4_{a}_{i:02d}"] = (480, 500, [a], 6 << 30, f"G4 production suite on Build {a}, chunk {i} of at most "
                                                             f"10 (330 s test budget; exits at once when complete)")
LINES["g7"] = (240, 480, ["B", "E"], 3 << 30, "G7 embedding forward timing, Build B and Build E in alternating "
                                              "processes, 5 paired repeats, 7 consumer shapes")


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def receipt_sha(arm):
    return json.load(open(os.path.join(ROOT, f"artifacts/eng6/build/BUILD_{arm}.json")))["module_sha256"]


def module_checks(line):
    bad = {}
    for arm in LINES[line][2]:
        want = receipt_sha(arm)
        paths = [os.path.join(ROOT, "tensor_cuda/build-eng6", arm, "module", SO)]
        if line.startswith("g4_"):
            pass
        else:
            paths.append(os.path.join(ROOT, "tensor_cuda/build-eng6", arm, "pkg", "tensor_cuda", SO))
        for p in paths:
            got = sha(p) if os.path.exists(p) else None
            if got != want:
                bad[p] = {"expected": want, "found": got}
    return bad


def forge_argv(line):
    mn, inner = LINES[line][0], LINES[line][1]
    return ["forge-gpu-run", "--min", str(mn), "--max", "540", "--label", f"eng6-{line}", "--",
            "timeout", f"{inner}s"] + PY + ["scripts/eng6_gpu_step.py", line]


def write_once(line):
    paths = [f"artifacts/eng6/gpu/{line}/"]
    if line.startswith("g4_"):
        arm = line.split("_")[1]
        paths += [f"artifacts/eng6/g4/gpu_{arm}/part_<n>/ (one per chunk that runs)",
                  f"/tmp/eng6_tmp/pt/gpu_{arm}_<n> (pytest basetemp)",
                  f"artifacts/eng6/g4/gpu_{arm}/progress.json and outcomes.json (updated per chunk)",
                  "the worktree's engine files and module while a B chunk runs (Build E's restored and sha-checked: "
                  "L128)"]
    elif line.startswith("g3_"):
        paths += ["/tmp/eng6_gpu_shim/*.so (rebuilt each run)"]
    return paths


def stage():
    out_path = os.path.join(ROOT, "artifacts/eng6/GPU_LINES.json")
    if os.path.exists(out_path):
        raise SystemExit("GPU_LINES.json exists; each line is dry-run once")
    os.makedirs(DRY_DIR, exist_ok=True)
    rows = []
    for line, (mn, inner, arms, peak, desc) in LINES.items():
        argv = forge_argv(line)
        bad = module_checks(line)
        env = dict(os.environ, FORGE_GPU_DRY_RUN="1")
        t0 = now()
        p = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=120, cwd=ROOT)
        json.dump({"line": line, "time": t0, "argv": argv, "exit": p.returncode, "stdout": p.stdout[-3000:],
                   "stderr": p.stderr[-3000:], "module_checks_failed": bad},
                  open(os.path.join(DRY_DIR, f"{line}.json"), "w"), indent=1)
        rows.append({"line": line, "description": desc,
                     "lead_command": " ".join(PY + ["scripts/eng6_gpu_line.py", "run", line]),
                     "forge_command": " ".join(shlex.quote(a) for a in argv), "min_s": mn, "max_s": 540,
                     "inner_timeout_s": inner, "modules": {a: receipt_sha(a) for a in arms},
                     "expected_peak_host_bytes": peak, "write_once_paths": write_once(line),
                     "step_script": "scripts/eng6_gpu_step.py",
                     "lease_check_site": "scripts/eng6_gpu_step.py:2 (before any engine or CUDA import)",
                     "dry_run_exit": p.returncode, "dry_run_receipt": f"artifacts/eng6/gpu_dry/{line}.json",
                     "module_check_at_staging": "ok" if not bad else bad})
        print(line, "dry-run exit", p.returncode, "module check", "ok" if not bad else bad)
    json.dump({
        "written_utc": now(), "order": "orders/ENG6_OPERAND_CONTRACTS.md (G2, G3, G4 GPU half, G5 GPU mutants, G7)",
        "cwd": "this worktree's root (tensor_fork_apa_wt_eng6)",
        "run_each_with": "python3 -B -P scripts/eng6_gpu_line.py run <line>",
        "environment": "the lead's environment with the GPU visible; no ENG6 script removes or overrides "
                       "CUDA_VISIBLE_DEVICES (the step refuses with exit 7 if it is empty)",
        "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                 "RLIMIT_AS / ulimit -v / prlimit; no line runs compute-sanitizer",
        "order_of_lines": "g2_*, g3_*, g7 first (they read the per-arm packages); the g4 series last (each B chunk "
                          "installs Build B's engine files into the worktree and restores E's, sha-checked: L128)",
        "after_lines_cpu": [
            "python3 -B -P scripts/eng6_gpu_verdict.py g2compare artifacts/eng6/gpu/g2_B artifacts/eng6/gpu/g2_E "
            "artifacts/eng6/G2_COMPARE.json",
            "python3 -B -P scripts/eng6_g4_compare.py artifacts/eng6/g4/gpu_B/outcomes.json "
            "artifacts/eng6/g4/gpu_E/outcomes.json artifacts/eng6/G4_GPU_COMPARE.json"],
        "expected": {"g2": "G2_COMPARE verdict PASS (every case bitwise equal, each side non-constant)",
                     "g3_E": "VERDICT PASS", "g3_B": "RECORDED (reference: refused rows read outside weight, the "
                                                     "counter is absent, the later entry reports the injected error)",
                     "g3_m05": "VERDICT KILLED (rule idx_refused)", "g3_m06": "VERDICT KILLED (rule free_counted)",
                     "g3_m07": "VERDICT KILLED (rule later_entry_clean)",
                     "g4": "per-ID outcomes identical between gpu_B and gpu_E except INTENDED_CHANGES.json",
                     "g7": "REPORTED: added microseconds per call per shape (median of 5 paired repeats)"},
        "post_device_steps": "scripts/eng6_gpu_verdict.py (VERDICT.json written by the step); self-test on "
                             "constructed results: artifacts/eng6/gpu_dry/VERDICT_SELFTEST.json; CPU drive of the "
                             "step's children: artifacts/eng6/gpu_dry/CPU_DRIVE.json",
        "lines": rows}, open(out_path, "w"), indent=1)


def run(line):
    d = os.path.join(GPU_DIR, line)
    if os.path.exists(d):
        print("REFUSED:", d, "exists (write-once; move it aside to retry)")
        return 5
    bad = module_checks(line)
    if bad:
        print("REFUSED (L103) before the lease:", json.dumps(bad))
        return 3
    os.makedirs(d)
    argv = forge_argv(line)
    env = {k: v for k, v in os.environ.items() if k != "FORGE_GPU_DRY_RUN"}
    env.setdefault("TMPDIR", "/tmp/eng6_tmp")
    os.makedirs(env["TMPDIR"], exist_ok=True)
    log = os.path.join(d, "run.log")
    json.dump({"time": now(), "argv": argv, "cwd": ROOT, "modules": {a: receipt_sha(a) for a in LINES[line][2]}},
              open(os.path.join(d, "START.json"), "w"), indent=1)
    attempts = []
    for attempt in range(7):
        t0 = now()
        with open(log, "ab") as lf:
            lf.write(f"\n=== attempt {attempt} {t0}\n".encode())
            lf.flush()
            rc = subprocess.run(argv, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT).returncode
        attempts.append({"attempt": attempt, "start": t0, "end": now(), "forge_exit": rc})
        json.dump(attempts, open(os.path.join(d, "ATTEMPTS.json"), "w"), indent=1)
        if rc not in (75, 76):
            break
        if attempt < 6:
            time.sleep(300)
    final = attempts[-1]["forge_exit"]
    vpath = os.path.join(d, "VERDICT.json")
    verdict = json.load(open(vpath)) if os.path.exists(vpath) else None
    inner = None if final in (75, 76) else final
    res = {"line": line, "end": now(), "forge_exit": final, "inner_exit": inner, "timed_out": final == 124,
           "attempts": attempts, "log": os.path.relpath(log, ROOT), "log_sha256": sha(log), "verdict": verdict,
           "ran_clean": final == 0 and verdict is not None,
           "semantic_verdict": verdict.get("verdict") if verdict else None}
    json.dump(res, open(os.path.join(d, "RESULT.json"), "w"), indent=1)
    print(json.dumps(res, indent=1)[:4000])
    return 0 if res["ran_clean"] else 1


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "stage":
        stage()
    elif cmd == "run":
        sys.exit(run(sys.argv[2]))
