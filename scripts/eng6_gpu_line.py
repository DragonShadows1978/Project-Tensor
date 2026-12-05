"""ENG6 GPU lines: staging (dry runs) and the lead's runner. Nothing here touches the GPU or CUDA_VISIBLE_DEVICES.

  python3 -B -P scripts/eng6_gpu_line.py stage          artifacts/eng6/GPU_LINES.json + one FORGE_GPU_DRY_RUN=1 dry run
                                                         per line (expected exit 78)
  python3 -B -P scripts/eng6_gpu_line.py stage_a1       ENG6 A1: artifacts/eng6/GPU_LINES_A1.json + one dry run per
                                                         g3r line
  python3 -B -P scripts/eng6_gpu_line.py stage_f1       ENG6-F1: artifacts/eng6/GPU_LINES_F1.json + one dry run per
                                                         F1 line (g2f_*, g3f_*, g4f_*, g7f)
  python3 -B -P scripts/eng6_gpu_line.py stage_f2       ENG6-F2: artifacts/eng6/GPU_LINES_F2.json + one dry run per
                                                         F2 line (g2g_*, g3g_*, g4g_*, g7g)
  python3 -B -P scripts/eng6_gpu_line.py stage_f3       ENG6-F3: artifacts/eng6/GPU_LINES_F3.json + one dry run per
                                                         F3 line (g2h_*, g4h_*)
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
       "m07": "m07_error_not_consumed", "m09": "m09_backward_check_skipped"}
A1_PATH = os.path.join(ROOT, "artifacts/eng6/GPU_LINES_A1.json")
A1_SCRIPTS = ("scripts/eng6_gpu_step.py", "scripts/eng6_gpu_verdict.py", "scripts/eng6_gpu_line.py")
LINES = {}
for a in ("B", "E"):
    LINES[f"g2_{a}"] = (120, 420, [a], 3 << 30, f"G2 on Build {a}: int4 (dequant / two-stage / fused GEMV and tile, "
                                                f"x float32/float16/bfloat16, zeros and symmetric) and embedding "
                                                f"(float32/float16/bfloat16 weights, ranks 1-3, backward) results")
for a in ("E", "B", "m05", "m06", "m07"):
    LINES[f"g3_{a}"] = (120, 420, [ARM[a]], 3 << 30, f"G3 on {ARM[a]}: device-index refusals (-1, V, V + 1000 at the "
                                                     f"first, middle, last position), backward after an in-place index "
                                                     f"change, cudaFree / cudaFreeAsync injection, a sticky trap")
A1_LINES = []
for a in ("E", "B", "m05", "m06", "m07", "m09"):
    A1_LINES.append(f"g3r_{a}")
    LINES[f"g3r_{a}"] = (60, 420, [ARM[a]], 3 << 30,
                         f"G3 re-stage (ENG6 A1) on {ARM[a]}: every g3 row; the backward row edits idx under no_grad")
ARM_F1 = {"B": "B", "E": "EF1", "m06f": "m06f_free_status_dropped", "m07f": "m07f_error_not_consumed",
          "m10": "m10_fused_k0_unwritten", "m11": "m11_gather_unchecked", "m12": "m12_scatter_unchecked"}
F1_PATH = os.path.join(ROOT, "artifacts/eng6/GPU_LINES_F1.json")
F1_SCRIPTS = ("scripts/eng6_gpu_step.py", "scripts/eng6_gpu_verdict.py", "scripts/eng6_gpu_line.py",
              "scripts/eng6_suite.py", "tensor_cuda/tests/support/eng6_free_inject.c",
              "tensor_cuda/tests/support/cudart_count.c")
F1_LINES = []
for a in ("B", "E", "m10"):
    F1_LINES.append(f"g2f_{a}")
    LINES[f"g2f_{a}"] = (90, 420, [ARM_F1[a]], 3 << 30,
                         f"G2 (ENG6-F1) on {ARM_F1[a]}: ENG6's G2 cases plus int4 K = 0 for the three entries "
                         f"(float32/float16/bfloat16; one child per K = 0 case, output memory poisoned first)")
for a in ("E", "B", "m06f", "m07f", "m11", "m12"):
    F1_LINES.append(f"g3f_{a}")
    LINES[f"g3f_{a}"] = (90, 420, [ARM_F1[a]], 3 << 30,
                         f"G3 (ENG6-F1, F07 rules) on {ARM_F1[a]}: forward refusals with weight guards, backward "
                         f"refusals after a no-grad in-place edit with weight guards and gradient decoys, a backward "
                         f"control, cudaFree / cudaFreeAsync injection with the slot read back, two failures, a "
                         f"sticky trap")
for a in ("B", "E"):
    for i in range(1, 11):
        F1_LINES.append(f"g4f_{a}_{i:02d}")
        LINES[f"g4f_{a}_{i:02d}"] = (480, 500, [ARM_F1[a]], 6 << 30,
                                     f"G4 (ENG6-F1) production suite on {ARM_F1[a]}, chunk {i} of at most 10 (330 s "
                                     f"test budget; exits at once when complete)")
F1_LINES.append("g7f")
LINES["g7f"] = (240, 480, ["B", "EF1"], 3 << 30, "G7 (ENG6-F1) embedding forward timing, Build B and Build EF1 in "
                                                  "alternating processes, 5 paired repeats, 7 consumer shapes")
ARM_F2 = {"B": "B", "E": "EF3", "m17": "m17_record_not_reset"}
F2_PATH = os.path.join(ROOT, "artifacts/eng6/GPU_LINES_F2.json")
F2_LINES = []
for a in ("B", "E"):
    F2_LINES.append(f"g2g_{a}")
    LINES[f"g2g_{a}"] = (60, 420, [ARM_F2[a]], 3 << 30,
                         f"G2 (ENG6-F2) on {ARM_F2[a]}: ENG6's G2 cases plus F1's int4 K = 0 cases")
for a in ("E", "B", "m17"):
    F2_LINES.append(f"g3g_{a}")
    LINES[f"g3g_{a}"] = (90, 420, [ARM_F2[a]] + (["EF1"] if a == "E" else []), 3 << 30,
                         f"G3 (ENG6-F2) on {ARM_F2[a]}: F1's G3 rows under F04's rules with output decoys around "
                         f"the gather output; the Q6 record rows (refused then accepted, a second refusal naming its "
                         f"own position, the backward after a refusal, two host threads, per-call CUDA allocation "
                         f"counts raw and pooled" + ("; Build EF1's counts for reference)" if a == "E" else ")"))
for a in ("B", "E"):
    for i in range(1, 11):
        F2_LINES.append(f"g4g_{a}_{i:02d}")
        LINES[f"g4g_{a}_{i:02d}"] = (480, 500, [ARM_F2[a]], 6 << 30,
                                     f"G4 (ENG6-F2) production suite on {ARM_F2[a]}, chunk {i} of at most 10 (330 s "
                                     f"test budget; exits at once when complete)")
F2_LINES.append("g7g")
LINES["g7g"] = (90, 480, ["B", "EF1", "EF3"], 3 << 30, "G7 (ENG6-F2) embedding forward timing, Build B, EF1 and EF3 in "
                                                        "rotating processes, 5 repeats, 7 consumer shapes")
ARM_F3 = {"B": "B", "E": "EF4"}
F3_PATH = os.path.join(ROOT, "artifacts/eng6/GPU_LINES_F3.json")
F3_LINES = []
for a in ("B", "E"):
    F3_LINES.append(f"g2h_{a}")
    LINES[f"g2h_{a}"] = (60, 420, [ARM_F3[a]], 3 << 30,
                         f"G2 (ENG6-F3) on {ARM_F3[a]}: ENG6's G2 cases plus F1's int4 K = 0 cases")
for a in ("B", "E"):
    for i in range(1, 11):
        F3_LINES.append(f"g4h_{a}_{i:02d}")
        LINES[f"g4h_{a}_{i:02d}"] = (480, 500, [ARM_F3[a]], 6 << 30,
                                     f"G4 (ENG6-F3) production suite on {ARM_F3[a]}, chunk {i} of at most 10 (330 s "
                                     f"test budget; exits at once when complete)")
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
        if line.startswith(("g4_", "g4f_", "g4g_", "g4h_")):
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
    if line.startswith("g4f_"):
        arm = ARM_F1[line.split("_")[1]]
        paths += [f"artifacts/eng6/g4/gpuf_{arm}/part_<n>/ (one per chunk that runs)",
                  f"/tmp/eng6_tmp/pt/gpuf_{arm}_<n> (pytest basetemp)",
                  f"artifacts/eng6/g4/gpuf_{arm}/progress.json and outcomes.json (updated per chunk)",
                  "the worktree's engine files and module while a B chunk runs (Build EF1's restored and sha-checked: "
                  "L128)"]
    elif line.startswith("g4g_"):
        arm = ARM_F2[line.split("_")[1]]
        paths += [f"artifacts/eng6/g4/gpug_{arm}/part_<n>/ (one per chunk that runs)",
                  f"/tmp/eng6_tmp/pt/gpug_{arm}_<n> (pytest basetemp)",
                  f"artifacts/eng6/g4/gpug_{arm}/progress.json and outcomes.json (updated per chunk)",
                  "the worktree's engine files and module while a B chunk runs (Build EF3's restored and sha-checked: "
                  "L128)"]
    elif line.startswith("g4h_"):
        arm = ARM_F3[line.split("_")[1]]
        paths += [f"artifacts/eng6/g4/gpuh_{arm}/part_<n>/ (one per chunk that runs)",
                  f"/tmp/eng6_tmp/pt/gpuh_{arm}_<n> (pytest basetemp)",
                  f"artifacts/eng6/g4/gpuh_{arm}/progress.json and outcomes.json (updated per chunk)",
                  "the worktree's engine files and module while a B chunk runs (Build EF4's restored and sha-checked: "
                  "L128)"]
    elif line.startswith(("g3f_", "g3g_")):
        paths += ["/tmp/eng6_gpu_shim/*.so (rebuilt each run)"]
    elif line.startswith("g4_"):
        arm = line.split("_")[1]
        paths += [f"artifacts/eng6/g4/gpu_{arm}/part_<n>/ (one per chunk that runs)",
                  f"/tmp/eng6_tmp/pt/gpu_{arm}_<n> (pytest basetemp)",
                  f"artifacts/eng6/g4/gpu_{arm}/progress.json and outcomes.json (updated per chunk)",
                  "the worktree's engine files and module while a B chunk runs (Build E's restored and sha-checked: "
                  "L128)"]
    elif line.startswith(("g3_", "g3r_")):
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


def scripts_sha():
    return {p: sha(os.path.join(ROOT, p)) for p in A1_SCRIPTS}


def stage_a1():
    if os.path.exists(A1_PATH):
        raise SystemExit("GPU_LINES_A1.json exists; each line is dry-run once")
    for line in A1_LINES:
        if os.path.exists(os.path.join(DRY_DIR, f"{line}.json")):
            raise SystemExit(f"gpu_dry/{line}.json exists; each line is dry-run once")
    scripts = scripts_sha()
    rows = []
    for line in A1_LINES:
        mn, inner, arms, peak, desc = LINES[line]
        argv = forge_argv(line)
        bad = module_checks(line)
        env = dict(os.environ, FORGE_GPU_DRY_RUN="1")
        t0 = now()
        p = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=120, cwd=ROOT)
        json.dump({"line": line, "time": t0, "argv": argv, "exit": p.returncode, "stdout": p.stdout[-3000:],
                   "stderr": p.stderr[-3000:], "module_checks_failed": bad, "scripts_sha256": scripts},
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
        "written_utc": now(),
        "order": "orders/ENG6_A1_G3_BACKWARD_ROW.md A1.4 (amends orders/ENG6_OPERAND_CONTRACTS.md)",
        "cwd": "this worktree's root (tensor_fork_apa_wt_eng6)",
        "run_each_with": "python3 -B -P scripts/eng6_gpu_line.py run <line>",
        "scripts_sha256": scripts,
        "one_script_version": "run refuses a g3r line before the lease (exit 4) when any of scripts_sha256 differs",
        "environment": "the lead's environment with the GPU visible; no ENG6 script removes or overrides "
                       "CUDA_VISIBLE_DEVICES (the step refuses with exit 7 if it is empty)",
        "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                 "RLIMIT_AS / ulimit -v / prlimit; no line runs compute-sanitizer",
        "old_g3_receipts": "artifacts/eng6/gpu/g3_* stay as the record; no g3r line reads them",
        "expected": {"g3r_E": "VERDICT PASS on all six rules; backward row raises 'embedding backward: index out of "
                              "range at position 8 (flat): value 1050; ...'",
                     "g3r_B": "RECORDED", "g3r_m05": "KILLED (rule idx_refused)",
                     "g3r_m06": "KILLED (rule free_counted)", "g3r_m07": "KILLED (rule later_entry_clean)",
                     "g3r_m09": "KILLED (rule backward_refused, with 'ENG6_MUTANT_LINE m09' in the backward row's "
                                "stderr; NOT_REACHED otherwise)"},
        "post_device_steps": "scripts/eng6_gpu_verdict.py line_verdict (VERDICT.json written by the step); self-test: "
                             "artifacts/eng6/gpu_dry/VERDICT_SELFTEST_A1.json",
        "lines": rows}, open(A1_PATH, "w"), indent=1)


def f1_scripts_sha():
    return {p: sha(os.path.join(ROOT, p)) for p in F1_SCRIPTS}


def stage_f1():
    if os.path.exists(F1_PATH):
        raise SystemExit("GPU_LINES_F1.json exists; each line is dry-run once")
    for line in F1_LINES:
        if os.path.exists(os.path.join(DRY_DIR, f"{line}.json")):
            raise SystemExit(f"gpu_dry/{line}.json exists; each line is dry-run once")
    scripts = f1_scripts_sha()
    rows = []
    for line in F1_LINES:
        mn, inner, arms, peak, desc = LINES[line]
        argv = forge_argv(line)
        bad = module_checks(line)
        env = dict(os.environ, FORGE_GPU_DRY_RUN="1")
        t0 = now()
        p = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=120, cwd=ROOT)
        json.dump({"line": line, "time": t0, "argv": argv, "exit": p.returncode, "stdout": p.stdout[-3000:],
                   "stderr": p.stderr[-3000:], "module_checks_failed": bad, "scripts_sha256": scripts},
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
        "written_utc": now(),
        "order": "orders/ENG6_F1_REVIEW_FIXES.md (G2, G3, G4 GPU half, G5 GPU mutants m06f, m07f, m10, m11, m12, G7)",
        "cwd": "this worktree's root (tensor_fork_apa_wt_eng6)",
        "run_each_with": "python3 -B -P scripts/eng6_gpu_line.py run <line>",
        "scripts_sha256": scripts,
        "one_script_version": "run refuses an F1 line before the lease (exit 4) when any of scripts_sha256 differs",
        "environment": "the lead's environment with the GPU visible; no ENG6 script removes or overrides "
                       "CUDA_VISIBLE_DEVICES (the step refuses with exit 7 if it is empty)",
        "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                 "RLIMIT_AS / ulimit -v / prlimit; no line runs compute-sanitizer",
        "names": "E in a line ID means Build EF1 (this round's tree); B is production main 7a21f68e",
        "order_of_lines": "g2f_*, g3f_*, g7f first (they read the per-arm packages); the g4f series last (each B chunk "
                          "installs Build B's engine files into the worktree and restores EF1's, sha-checked: L128)",
        "after_lines_cpu": [
            "python3 -B -P scripts/eng6_gpu_verdict.py g2fcompare artifacts/eng6/gpu/g2f_B artifacts/eng6/gpu/g2f_E "
            "artifacts/eng6/G2F_COMPARE_E.json",
            "python3 -B -P scripts/eng6_gpu_verdict.py g2fcompare artifacts/eng6/gpu/g2f_B artifacts/eng6/gpu/g2f_m10 "
            "artifacts/eng6/G2F_COMPARE_m10.json m10",
            "python3 -B -P scripts/eng6_g4_compare.py artifacts/eng6/g4/gpuf_B/outcomes.json "
            "artifacts/eng6/g4/gpuf_EF1/outcomes.json artifacts/eng6/G4_GPU_COMPARE_F1.json"],
        "expected": {"g2f": "G2F_COMPARE_E verdict PASS (ENG6's cases bitwise equal to B, each side non-constant; "
                            "K = 0: dequant [0, N] as B, two-stage zeros equal to B's bytes, fused equal to the "
                            "two-stage zeros)",
                     "g2f_m10": "G2F_COMPARE_m10 mutant_verdict KILLED (rule fused_k0_equals_two_stage, with m10's "
                                "marker)",
                     "g3f_E": "VERDICT PASS on all eight rules", "g3f_B": "RECORDED (B rules hold: real injection, "
                                                                          "later entry reports it under ew_binary, "
                                                                          "sticky trap kept)",
                     "g3f_m06f": "KILLED (free_counted)", "g3f_m07f": "KILLED (later_entry_clean)",
                     "g3f_m11": "KILLED (idx_refused, with m11's marker in an idx row)",
                     "g3f_m12": "KILLED (backward_refused, with m12's marker in a backward row)",
                     "g4f": "per-ID outcomes identical between gpuf_B and gpuf_EF1 except the listed intended changes",
                     "g7f": "REPORTED: added microseconds per call per shape (median of 5 paired repeats), next to "
                            "ENG6's 35-47 us"},
        "post_device_steps": "scripts/eng6_gpu_verdict.py line_verdict (VERDICT.json written by the step) and "
                             "g2fcompare; self-test: artifacts/eng6/gpu_dry/VERDICT_SELFTEST_F1.json",
        "lines": rows}, open(F1_PATH, "w"), indent=1)


def stage_f2():
    if os.path.exists(F2_PATH):
        raise SystemExit("GPU_LINES_F2.json exists; each line is dry-run once")
    for line in F2_LINES:
        if os.path.exists(os.path.join(DRY_DIR, f"{line}.json")):
            raise SystemExit(f"gpu_dry/{line}.json exists; each line is dry-run once")
    scripts = f1_scripts_sha()
    rows = []
    for line in F2_LINES:
        mn, inner, arms, peak, desc = LINES[line]
        argv = forge_argv(line)
        bad = module_checks(line)
        env = dict(os.environ, FORGE_GPU_DRY_RUN="1")
        t0 = now()
        p = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=120, cwd=ROOT)
        json.dump({"line": line, "time": t0, "argv": argv, "exit": p.returncode, "stdout": p.stdout[-3000:],
                   "stderr": p.stderr[-3000:], "module_checks_failed": bad, "scripts_sha256": scripts},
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
        "written_utc": now(),
        "order": "orders/ENG6_F2_REVIEW2_FIXES.md (G2, G3, G4 GPU half, G5 GPU mutant m17, G7)",
        "cwd": "this worktree's root (tensor_fork_apa_wt_eng6)",
        "run_each_with": "python3 -B -P scripts/eng6_gpu_line.py run <line>",
        "scripts_sha256": scripts,
        "one_script_version": "run refuses an F2 line before the lease (exit 4) when any of scripts_sha256 differs",
        "environment": "the lead's environment with the GPU visible; no ENG6 script removes or overrides "
                       "CUDA_VISIBLE_DEVICES (the step refuses with exit 7 if it is empty)",
        "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                 "RLIMIT_AS / ulimit -v / prlimit; no line runs compute-sanitizer",
        "names": "E in a line ID means Build EF3 (this round's tree); B is production main 7a21f68e; EF1 is F1's tree "
                 "(reference only: g3g_E's record_counts_EF1_* rows and g7g)",
        "order_of_lines": "g2g_*, g3g_*, g7g first (they read the per-arm packages); the g4g series last (each B chunk "
                          "installs Build B's engine files into the worktree and restores EF3's, sha-checked: L128)",
        "not_staged": "m11 and m12 are not re-run: the record change is host code; their kernel sites and hunks are "
                      "byte-identical in EF3 (see the report)",
        "after_lines_cpu": [
            "python3 -B -P scripts/eng6_gpu_verdict.py g2fcompare artifacts/eng6/gpu/g2g_B artifacts/eng6/gpu/g2g_E "
            "artifacts/eng6/G2G_COMPARE_E.json",
            "python3 -B -P scripts/eng6_g4_compare.py artifacts/eng6/g4/gpug_B/outcomes.json "
            "artifacts/eng6/g4/gpug_EF3/outcomes.json artifacts/eng6/G4_GPU_COMPARE_F2.json"],
        "expected": {"g2g": "G2G_COMPARE_E verdict PASS (ENG6's cases bitwise equal to B, each side non-constant; "
                            "K = 0: dequant [0, N] as B, two-stage zeros equal to B's bytes, fused equal to the "
                            "two-stage zeros)",
                     "g3g_E": "VERDICT PASS on all eleven rules (the seven F1 E rules, later_entry_clean now covering "
                              "free_two_failures, plus output_guarded, record_reset, threads_isolated, "
                              "no_record_alloc)",
                     "g3g_B": "RECORDED (F1's B rules hold: real injection, later entry reports it under ew_binary, "
                              "sticky trap kept)",
                     "g3g_m17": "KILLED (record_reset, with m17's marker in a record row)",
                     "g4g": "per-ID outcomes identical between gpug_B and gpug_EF3 except the listed intended changes",
                     "g7g": "REPORTED: median added microseconds per call per shape, EF3 against B and EF1 against B "
                            "in the same session (F1's g7f: 11-18 us, 52 us on kokoro_T512_row768)"},
        "post_device_steps": "scripts/eng6_gpu_verdict.py line_verdict (VERDICT.json written by the step) and "
                             "g2fcompare; self-tests: artifacts/eng6/gpu_dry/VERDICT_SELFTEST_F2.json and "
                             "VERDICT_SELFTEST_F1_rerun_F2.json; F1 STEP re-judge: artifacts/eng6/f2/"
                             "REJUDGE_F1_G3F_F2.json",
        "lines": rows}, open(F2_PATH, "w"), indent=1)


def stage_f3():
    if os.path.exists(F3_PATH):
        raise SystemExit("GPU_LINES_F3.json exists; each line is dry-run once")
    for line in F3_LINES:
        if os.path.exists(os.path.join(DRY_DIR, f"{line}.json")):
            raise SystemExit(f"gpu_dry/{line}.json exists; each line is dry-run once")
    scripts = f1_scripts_sha()
    rows = []
    for line in F3_LINES:
        mn, inner, arms, peak, desc = LINES[line]
        argv = forge_argv(line)
        bad = module_checks(line)
        env = dict(os.environ, FORGE_GPU_DRY_RUN="1")
        t0 = now()
        p = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=120, cwd=ROOT)
        json.dump({"line": line, "time": t0, "argv": argv, "exit": p.returncode, "stdout": p.stdout[-3000:],
                   "stderr": p.stderr[-3000:], "module_checks_failed": bad, "scripts_sha256": scripts},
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
        "written_utc": now(),
        "order": "orders/ENG6_F3_REVIEW3_HARDENING.md (G2 and G4's GPU half on EF4)",
        "cwd": "this worktree's root (tensor_fork_apa_wt_eng6)",
        "run_each_with": "python3 -B -P scripts/eng6_gpu_line.py run <line>",
        "scripts_sha256": scripts,
        "one_script_version": "run refuses an F3 line before the lease (exit 4) when any of scripts_sha256 differs",
        "environment": "the lead's environment with the GPU visible; no ENG6 script removes or overrides "
                       "CUDA_VISIBLE_DEVICES (the step refuses with exit 7 if it is empty)",
        "scope": "the lead runs each line in a systemd scope with MemoryMax=12G and OOMPolicy=continue; no line sets "
                 "RLIMIT_AS / ulimit -v / prlimit; no line runs compute-sanitizer",
        "names": "E in a line ID means Build EF4 (this round's tree); B is production main 7a21f68e",
        "order_of_lines": "g2h_* first (they read the per-arm packages); the g4h series last (each B chunk installs "
                          "Build B's engine files into the worktree and restores EF4's, sha-checked: L128)",
        "not_staged": "G3 and G7 are not re-run: this round does not change the embedding path (see the report's diff "
                      "census: no hunk in embedding_forward, embedding_backward, the embed kernels, embed_note_bad or "
                      "the index record)",
        "after_lines_cpu": [
            "python3 -B -P scripts/eng6_gpu_verdict.py g2fcompare artifacts/eng6/gpu/g2h_B artifacts/eng6/gpu/g2h_E "
            "artifacts/eng6/G2H_COMPARE_E.json",
            "python3 -B -P scripts/eng6_g4_compare.py artifacts/eng6/g4/gpuh_B/outcomes.json "
            "artifacts/eng6/g4/gpuh_EF4/outcomes.json artifacts/eng6/G4_GPU_COMPARE_F3.json"],
        "expected": {"g2h": "G2H_COMPARE_E verdict PASS (ENG6's cases bitwise equal to B, each side non-constant; "
                            "K = 0: dequant [0, N] as B, two-stage zeros equal to B's bytes, fused equal to the "
                            "two-stage zeros)",
                     "g4h": "per-ID outcomes identical between gpuh_B and gpuh_EF4 except the listed intended changes"},
        "post_device_steps": "scripts/eng6_gpu_verdict.py line_verdict (VERDICT.json written by the step) and "
                             "g2fcompare, driven on F2's recorded g2g data (artifacts/eng6/f3/G2H_DRIVE_F3_on_F2_data"
                             ".json)",
        "lines": rows}, open(F3_PATH, "w"), indent=1)


def run(line):
    d = os.path.join(GPU_DIR, line)
    if os.path.exists(d):
        print("REFUSED:", d, "exists (write-once; move it aside to retry)")
        return 5
    if line in F3_LINES:
        staged = json.load(open(F3_PATH))["scripts_sha256"]
        now_sha = f1_scripts_sha()
        if now_sha != staged:
            print("REFUSED before the lease: scripts differ from GPU_LINES_F3.json", json.dumps(
                {k: [staged.get(k), now_sha.get(k)] for k in now_sha if staged.get(k) != now_sha.get(k)}))
            return 4
    if line in F2_LINES:
        staged = json.load(open(F2_PATH))["scripts_sha256"]
        now_sha = f1_scripts_sha()
        if now_sha != staged:
            print("REFUSED before the lease: scripts differ from GPU_LINES_F2.json", json.dumps(
                {k: [staged.get(k), now_sha.get(k)] for k in now_sha if staged.get(k) != now_sha.get(k)}))
            return 4
    if line in F1_LINES:
        staged = json.load(open(F1_PATH))["scripts_sha256"]
        now_sha = f1_scripts_sha()
        if now_sha != staged:
            print("REFUSED before the lease: scripts differ from GPU_LINES_F1.json", json.dumps(
                {k: [staged.get(k), now_sha.get(k)] for k in now_sha if staged.get(k) != now_sha.get(k)}))
            return 4
    if line.startswith("g3r_"):
        staged = json.load(open(A1_PATH))["scripts_sha256"]
        now_sha = scripts_sha()
        if now_sha != staged:
            print("REFUSED before the lease: scripts differ from GPU_LINES_A1.json", json.dumps(
                {k: [staged.get(k), now_sha.get(k)] for k in now_sha if staged.get(k) != now_sha.get(k)}))
            return 4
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
    elif cmd == "stage_a1":
        stage_a1()
    elif cmd == "stage_f1":
        stage_f1()
    elif cmd == "stage_f2":
        stage_f2()
    elif cmd == "stage_f3":
        stage_f3()
    elif cmd == "run":
        sys.exit(run(sys.argv[2]))
