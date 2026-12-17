"""NARROW-F3 GPU line runner: stage, dry, leaseside, run <line> (copy of scripts/narrowf2_gpu_line.py)."""
# Prior art: scripts/eng6_gpu_line.py and scripts/narrowi1_gpu_line.py (this repo), copied in shape. No other prior
# art known to me.
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "artifacts/narrowf3")
SO = "_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
SCRIPTS = ["scripts/narrowf3_gpu_step.py", "scripts/narrowf3_gpu_cases.py", "scripts/narrowf3_gpu_verdict.py",
           "scripts/narrowf3_case_check.py", "scripts/narrowi1_rows.py", "tensor_cuda/tests/support/cudart_count.c",
           "scripts/narrowf3_gpu_suite.py", "scripts/narrowf3_suite.py", "scripts/narrowf2_row0_model.py",
           "scripts/narrowf1_models.py"]
CASES = "scripts/narrowf3_gpu_cases.py"
RULE_RL3 = {
    "arms": {"G": "int64 blend column counters (Build F2, 56ce6349...)", "U": "unsigned 32-bit blend loop counters"},
    "correctness_gates_for_U": ["exact model: no wrap and the exact visited set for every S <= INT_MAX and every "
                                "reachable lo/hi", "NARROW-F2's models pass", "F1's 111 refusal rows pass",
                                "CPU suite per test ID matches G", "SASS differs from G only in the blend kernels"],
    "cells": "the 15 cost_blend cells of T21a (float16, float32, bfloat16 x blend_bounded, blend_window, blend_legacy, "
             "sink_bounded, sink_legacy)",
    "cell_value": "median of >= 7 interleaved repeats (B, E, G, U in one fixed process order per repeat)",
    "adopt_U_if": "U passes every correctness gate AND median over the 15 cells of U/E <= 1.03 AND median over the 15 "
                  "cells of U/G < 0.97",
    "otherwise": "G stays",
    "then": "if adopted, U's GPU identity lines and 10 suite chunks against F2's gpu_G series must pass before U "
            "replaces G; if they do not, G stays",
    "U_over_E_max": 1.03, "U_over_G_below": 0.97, "min_repeats": 7, "cells_n": 15,
    "applied_by": "the lead, on the receipts; the seat does not decide",
    "sealed_in": "orders/NARROW_F3_N2_G5_COUNTER_AB.md (R-L3), commit a8ff126a8",
}
PKG = {"B": ("tensor_cuda/build-narrowi1/B/src_root/tensor_cuda", "artifacts/narrowi1/build/BUILD_B.json"),
       "E": ("tensor_cuda/build-narrowi1/E/src_root/tensor_cuda", "artifacts/narrowi1/build/BUILD_E.json"),
       "F": ("tensor_cuda/build-narrowf1/F/src_root/tensor_cuda", "artifacts/narrowf1/build/BUILD_F.json"),
       "G": ("tensor_cuda/build-narrowf2/G/src_root/tensor_cuda", "artifacts/narrowf2/build/BUILD_G.json"),
       "n2": ("/tmp/narrowi1_mut/n2/src_root/tensor_cuda", "artifacts/narrowi1/mutants/build/BUILD_n2.json"),
       "g1": ("/tmp/narrowf2_mut/g1/src_root/tensor_cuda", "artifacts/narrowf2/mutants/build/BUILD_g1.json"),
       "U": ("tensor_cuda/build-narrowf3/U/src_root/tensor_cuda", "artifacts/narrowf3/build/BUILD_U.json")}
GIB = 1 << 30
DESC = {
    "n2": ("NARROW-F3 R-L1 and A1-3 (NARROW-I1 mutant n2, S refusal after the output allocation), re-staged: device "
           "bulk and rank float16 [1, 2^31] (rank is the bulk tensor, 4 GiB) through apa_blend_softmax; G refuses D2 "
           "with 0 allocation calls; n2 makes >= 1 allocation call (its 4 GiB output) and prints its marker "
           "NARROWI1 n2", 180, 420, int(1 * GIB)),
    "cost_ab": ("NARROW-F3 R-L3 cost A/B (report only; the lead applies the sealed rule): T21a's 15 cost_blend cells "
                "(decode-shaped [1, 32, 1, 8192], float16, float32, bfloat16 x blend bounded, windowed, legacy, sink "
                "bounded, sink legacy); 9 repeats, each running B, E, G, U in that fixed order, one process per arm "
                "per repeat (5 warm-up calls, then one block of 50 calls between synchronizes); cell value = median "
                "over the repeats; outputs bitwise equal on B, E, G and U in every repeat", 240, 420, int(1 * GIB)),
    "u_row0": ("NARROW-F3 R-L3 conditional (run only if the cost rule adopts U): T21a's row0 cases on G and U; U equals "
               "the exact model as G does, and U's values are bitwise equal to G's", 120, 420, int(1 * GIB)),
    "u_d12": ("NARROW-F3 R-L3 conditional (run only if the cost rule adopts U): T21a's d12 cases on G and U; every "
              "big-argument call refused on both with 0 CUDA calls; every other call's outcome, message or output "
              "digests equal on U and G", 120, 420, int(1 * GIB)),
}
for _k in range(1, 11):
    DESC[f"u4_U_{_k:02d}"] = (f"NARROW-F3 R-L3 conditional (run only if the cost rule adopts U): production suite on U, "
                              f"chunk {_k} of at most 10 (330 s test budget; exits at once when the series is "
                              "complete); compared per test ID against NARROW-F2's gpu_G series", 480, 500,
                              int(6 * GIB))
CONDITIONAL = {"u_row0", "u_d12"} | {f"u4_U_{_k:02d}" for _k in range(1, 11)}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def arms(line):
    if line.startswith(("g4_", "u4_")):
        return [line.split("_")[1]]
    return {"r6b_device": ["G"], "n2": ["G", "n2"], "cost_blend": ["E", "G", "B"],
            "cost_gemm": ["E", "G", "B"], "row0": ["G", "F", "g1"], "cost_ab": ["B", "E", "G", "U"],
            "u_row0": ["G", "U"], "u_d12": ["G", "U"]}.get(line, ["B", "G"])


def case_of():
    import ast
    src = open(os.path.join(ROOT, "scripts/narrowf3_gpu_step.py")).read()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") ==
                "CASE_OF")
    return ast.literal_eval(node.value)


def case_check(lines):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import narrowf3_case_check as cc
    m = case_of()
    res = cc.check([m.get(x, x) for x in lines], os.path.join(ROOT, CASES))
    res["staged_line_to_case"] = {x: m.get(x, x) for x in lines}
    return res


def forge_argv(line):
    _, mn, inner, _ = DESC[line]
    return ["forge-gpu-run", "--min", str(mn), "--max", "540", "--label", f"narrowf3-{line}", "--", "timeout",
            f"{inner}s", "python3", "-B", "-P", "scripts/narrowf3_gpu_step.py", line]


def write_once(line):
    p = [f"artifacts/narrowf3/gpu/{line}/"]
    if line.startswith(("g4_", "u4_")):
        a, k = line.split("_")[1], int(line.split("_")[2])
        p.append(f"artifacts/narrowf3/suite/gpu_{a}/part_<n> (the next part number; part {k} when chunks run in order)")
    return p


def module_ok(arm):
    pp, rr = PKG[arm]
    pp = pp if os.path.isabs(pp) else os.path.join(ROOT, pp)
    want = json.load(open(os.path.join(ROOT, rr)))["module_sha256"]
    got = sha(os.path.join(pp, "tensor_cuda", SO))
    return want, got


def prelease(line, staged):
    errs = []
    cc = case_check([line])
    if not cc["ok"]:
        errs.append(f"no case for line {line} in {CASES} (R-L1 host check)")
    for s in SCRIPTS:
        if sha(os.path.join(ROOT, s)) != staged["scripts_sha256"][s]:
            errs.append(f"{s} differs from GPU_LINES.json")
    for a in arms(line):
        want, got = module_ok(a)
        if want != got:
            errs.append(f"module {a}: {got} != receipt {want}")
    if os.path.exists(os.path.join(ART, "gpu", line)):
        errs.append(f"artifacts/narrowf3/gpu/{line} exists (move it to <line>.attempt<k> first)")
    if line.startswith(("g4_", "u4_")) and not errs:
        r = subprocess.run([sys.executable, "-B", "-P", os.path.join(ROOT, "scripts/narrowf3_suite.py"), "mirror",
                            arms(line)[0]], cwd=ROOT, capture_output=True, text=True, timeout=1500)
        if r.returncode != 0:
            errs.append("mirror: " + (r.stderr or r.stdout)[-500:])
    return errs


def stage():
    cc = case_check(list(DESC))
    json.dump(cc, open(os.path.join(ART, "CASE_CHECK.json"), "w"), indent=1)
    if not cc["ok"]:
        raise SystemExit("REFUSED to stage: no case for " + ", ".join(cc["missing"]))
    lines = []
    for line, (desc, mn, inner, host) in DESC.items():
        lines.append({"line": line, "description": desc, "lead_command": f"python3 -B -P scripts/narrowf3_gpu_line.py run {line}",
                      "forge_command": " ".join(forge_argv(line)), "min_s": mn, "max_s": 540, "inner_timeout_s": inner,
                      "modules": {a: module_ok(a)[0] for a in arms(line)}, "expected_peak_host_bytes": host,
                      "write_once_paths": write_once(line), "step_script": "scripts/narrowf3_gpu_step.py",
                      "lease_check_site": "scripts/narrowf3_gpu_step.py:2 (before any engine or CUDA import)",
                      "dry_run_receipt": f"artifacts/narrowf3/gpu_dry/{line}.json",
                      "lease_side_receipt": f"artifacts/narrowf3/LEASE_SIDE.json[{line}]",
                      "case_check": "artifacts/narrowf3/CASE_CHECK.json",
                      "conditional": line in CONDITIONAL,
                      "run_condition": ("only if R-L3's sealed rule adopts U on cost_ab's receipts" if line in
                                        CONDITIONAL else "always")})
    rec = {"written_utc": now(), "order": "orders/NARROW_F3_N2_G5_COUNTER_AB.md (L4) with orders/NARROW_F3_A1_MODELS_N2.md "
                                          "(A1-3, A1-4): n2 re-staged, cost_ab, and U's conditional lines",
           "replaces": "artifacts/narrowf2/GPU_LINES.json line n2 only (not run in T21a: no case in "
                       "scripts/narrowf2_gpu_cases.py); the other lines are new",
           "cwd": "this worktree's root (tensor_fork_apa_wt_narrowi1)",
           "run_each_with": "python3 -B -P scripts/narrowf3_gpu_line.py run <line>",
           "scripts_sha256": {s: sha(os.path.join(ROOT, s)) for s in SCRIPTS},
           "environment": "the lead's environment with the GPU visible; the step refuses (exit 7) when "
                          "CUDA_VISIBLE_DEVICES is 99 or empty; no NARROW-F3 script removes or overrides it",
           "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line "
                    "sets RLIMIT_AS / ulimit -v / prlimit; no line runs compute-sanitizer",
           "r8": "each arm's child starts only if nvidia-smi reports free memory >= the line's device bytes + 512 MiB "
                 "(scripts/narrowf3_gpu_step.py LINES: n2 = 2 x 4 GiB + 64 MiB, the shared bulk/rank tensor and the "
                 "mutant's output, A1-3); "
                 "otherwise VERDICT 'not run (R-8)', exit 3 (not a pass)",
           "exits": {"0": "PASS", "1": "FAIL (verdict)", "3": "not run (R-8)", "5": "module sha256 mismatch",
                     "6": "output folder exists", "7": "CUDA hidden", "124": "inner timeout (never a pass)"},
           "retry": "rc 75, 76 or 124: move artifacts/narrowf3/gpu/<line>/ to artifacts/narrowf3/gpu/<line>.attempt<k>/ "
                    "(never delete) and relaunch; any other exit is recorded and not retried",
           "run_time_basis": "T21a measured line times (artifacts/narrowf2/gpu/*/VERDICT.json seconds): n2 never ran "
                             "there, refusal lines with 8-10 GiB operands took 6.1-49.6 s; cost_blend 3.8 s for 3 "
                             "arms (cost_ab runs 36 arm processes); row0 3.3 s; d12 2.7 s; F2's g4_G chunks started "
                             "5-6 min apart",
           "order_of_lines": "n2, cost_ab; then, only if R-L3's rule adopts U on cost_ab: u_row0, u_d12, then the u4 "
                             "chunks U_01.. until the series is complete (unneeded chunks exit at once)",
           "conditional_lines": sorted(CONDITIONAL),
           "case_check": "every staged line has a case in scripts/narrowf3_gpu_cases.py (artifacts/narrowf3/"
                         "CASE_CHECK.json); stage, dry and run refuse a line without one",
           "rule_R_L3": RULE_RL3,
           "after_lines_cpu": ["only if the u4 chunks ran: python3 -B -P scripts/narrowf3_suite.py compare "
                               "artifacts/narrowf2/suite/gpu_G gpu_U artifacts/narrowf3/L4_GPU_SUITE_G_U.json"],
           "post_device_steps": ["scripts/narrowf3_gpu_verdict.py line_verdict, driven on constructed records "
                                 "(artifacts/narrowf3/GPU_VERDICT_DRIVE.json)",
                                 "R-8 not-run branch, driven under the lease-side bwrap run (LEASE_SIDE.json)"],
           "lines": lines}
    json.dump(rec, open(os.path.join(ART, "GPU_LINES.json"), "w"), indent=1)
    print("staged", len(lines))


def dry(line):
    staged = json.load(open(os.path.join(ART, "GPU_LINES.json")))
    errs = prelease(line, staged)
    d = os.path.join(ART, "gpu_dry")
    os.makedirs(d, exist_ok=True)
    log = f"/tmp/narrowf3_tmp/fgr_dry_{line}.log"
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
    sd = "/tmp/narrowf3_tmp/standin"
    os.makedirs(sd, exist_ok=True)
    stand = os.path.join(sd, "forge-gpu-lease-check")
    with open(stand, "w") as f:
        f.write("#!/bin/sh\n# NARROW-F3 host-only stand-in: refuses when a GPU is visible\n"
                "for n in /dev/nvidia0 /dev/nvidiactl; do [ -e \"$n\" ] && { echo \"stand-in: $n present\" >&2; "
                "exit 3; }; done\nnvidia-smi -L >/dev/null 2>&1 && { echo 'stand-in: nvidia-smi sees a GPU' >&2; "
                "exit 3; }\nexit 0\n")
    os.chmod(stand, 0o755)
    argv = forge_argv(line)
    sealed = argv[argv.index("--") + 1:]
    tmpfs = ["--tmpfs", os.path.join(ART, "gpu"), "--tmpfs", os.path.join(ART, "suite")]
    os.makedirs(os.path.join(ART, "gpu"), exist_ok=True)
    os.makedirs(os.path.join(ART, "suite"), exist_ok=True)
    path = sd + ":" + os.environ.get("PATH", "")
    import shlex
    show = (f"rc=$?; echo NARROWF3_LEASESIDE_EXIT $rc; ls /dev | /usr/bin/grep -c nvidia; find artifacts/narrowf3/gpu "
            f"artifacts/narrowf3/suite -type f | sort; cat artifacts/narrowf3/gpu/{line}/VERDICT.json 2>/dev/null; "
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
