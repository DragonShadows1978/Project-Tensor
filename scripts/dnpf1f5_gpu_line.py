"""Seal, dry-run and dispatch the DNPF1-F5 line."""
# Project-Tensor ENG-DNPF1-F4 (2026): lease staging, module pins and exact-byte rows.
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dnpf1_build import ROOT, now, save, sha

ART = ROOT / "artifacts/dnpf1_f5"
TMP = Path("/mnt/ForgeRealm/tmp/dnpf1_f5")
REG = ROOT / "orders/ENG_DNPF1_F5.md"
MANIFEST = ART / "GPU_LINES.json"
AMENDMENT = ART / "GPU_LINES_AMENDMENT.json"
STEP = ROOT / "scripts/dnpf1f5_gpu_step.py"
SCRIPT = ROOT / "scripts/dnpf1f5_gpu_line.py"
VERDICT = ROOT / "scripts/dnpf1f5_gpu_verdict.py"
GPU = TMP / "gpu"
BUILDS = {
    "E": ROOT / "artifacts/dnpf1/BUILD_E.json",
    "Epp": ROOT / "artifacts/dnpf1_f4/BUILD_Epp.json",
}
K1 = ROOT / "artifacts/dnpf1/K1.json"


def read(path):
    return json.loads(path.read_text())


def check(arm):
    rec = read(BUILDS[arm])
    expected = read(ART / "F0.json")["modules"][arm]["observed"]
    module = Path(rec["source"]) / rec["module_rel"]
    if (rec["arm"] != arm or rec["verdict"] != "PASS" or module != Path(rec["module"])
            or rec["module_sha256"] != expected or sha(module) != expected):
        raise ValueError(f"module pin mismatch at {module}")
    if arm == "E" and read(K1)["modules"][arm]["sha256"] != expected:
        raise ValueError(f"module pin mismatch in {K1}")
    return rec


def definitions():
    name = "G5"
    spec = dict(builds=list(BUILDS), min=360, max=600, margin=120, timeout=300, nice=19,
                module_sha256={arm: check(arm)["module_sha256"] for arm in BUILDS})
    spec["argv"] = ["forge-gpu-run", "--min", str(spec["min"]), "--max", str(spec["max"]),
                    "--label", "dnpf1f5-" + name, "--", "timeout", f"{spec['timeout']}s",
                    "nice", "-n", str(spec["nice"]), "python3", "-B", "-P", str(STEP), name, str(GPU/name)]
    spec["command"] = shlex.join(spec["argv"])
    spec["lead"] = shlex.join(["timeout", "1050s", "nice", "-n", str(spec["nice"]),
                               "python3", "-B", "-P", str(SCRIPT), "run", name])
    spec["verdict"] = shlex.join(["timeout", "90s", "nice", "-n", "19",
                                  "python3", "-B", "-P", str(VERDICT), "check", name])
    return {name: spec}


def pins():
    paths = [STEP, SCRIPT, VERDICT, ROOT / "scripts/dnpf1f5_gpu_rows.py",
             ROOT / "scripts/dnpf1_build.py", ROOT / "tensor_cuda/tests/dnpf1_reference.py"]
    return {str(p): sha(p) for p in [*paths, *BUILDS.values(), K1, ART / "F0.json"]}


def stage():
    lines = definitions()
    from dnpf1f5_gpu_rows import NAMES, geometry
    data = dict(order=list(lines), cwd=str(ROOT), lines=lines, created_utc=now(),
                g5=dict(operands=NAMES, rows=geometry(), arms=list(BUILDS),
                        comparisons=["Epp prefill vs Epp chained step", "Epp prefill vs E prefill",
                                     "input arrays before vs after"]),
                order_sha256=sha(REG), script_sha256=pins(),
                run="Execute lead from worktree root under MemoryMax=8G, then verdict.",
                retry="Only exit 75 without RESULT.json. Same argv with output suffixed _r2.",
                basis=read(ART / "F0.json")["p13"],
                seconds_cap=sum(s["timeout"] for s in lines.values()),
                evidence="Staged only. GPU measurements pending.")
    save(MANIFEST, data)


def preflight(name):
    registered = read(MANIFEST)
    spec = registered["lines"][name]
    sealed_pins = registered["script_sha256"]
    if AMENDMENT.exists():
        amendment = read(AMENDMENT)
        if amendment["registration_sha256"] != sha(MANIFEST):
            raise ValueError("amendment registration SHA-256 mismatch")
        sealed_pins = amendment["script_sha256"]
    if definitions()[name] != spec or registered["order_sha256"] != sha(REG) or pins() != sealed_pins:
        raise ValueError("changed line, build, source or registration")
    if shutil.disk_usage(TMP).free < 5 * 1024**3:
        raise ValueError("scratch floor")
    if not spec["timeout"] < spec["min"] <= spec["max"] - spec["margin"]:
        raise ValueError("line budget")
    return spec


def dry(name):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "99"
    spec = preflight(name)
    log = TMP / f"forge_dry_{name}.log"
    env = dict(os.environ, FORGE_GPU_DRY_RUN="1", FORGE_GPU_RUN_LOG=str(log))
    proc = subprocess.run(spec["argv"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    output = (proc.stdout + proc.stderr).replace(os.path.expanduser("~"), "$HOME")
    dry_data = next((json.loads(s.split("DRY RUN", 1)[1]) for s in output.splitlines() if "DRY RUN" in s), {})
    ok = (proc.returncode == 78 and dry_data.get("budget", 0) >= spec["min"] and dry_data.get("min") == spec["min"]
          and dry_data.get("max") == spec["max"] and dry_data.get("argv") == spec["argv"][spec["argv"].index("--")+1:]
          and dry_data.get("would_start") and not log.exists())
    return dict(line=name, time=now(), cwd=str(ROOT), argv=spec["argv"], command=spec["command"], exit=proc.returncode,
                FORGE_GPU_DRY_RUN="1", dry_run_json=dry_data, output=output, log_present=log.exists(),
                preflight=spec["module_sha256"], verdict="PASS" if ok else "RED")


def sample():
    return dict(time=now(), load=os.getloadavg()[0])


def run(name):
    spec = preflight(name)
    if os.environ.get("DNPF1_HOST") or os.environ.get("CUDA_VISIBLE_DEVICES") == "99":
        raise ValueError("lead only")
    GPU.mkdir(exist_ok=True)
    for suffix in ("", "_r2"):
        out = GPU / (name+suffix)
        report = GPU / (name+suffix+".json")
        if out.exists() or report.exists():
            raise FileExistsError(out)
        argv = [*spec["argv"][:-1], str(out)]
        proc = subprocess.run(argv, cwd=ROOT, env=dict(os.environ, TMPDIR=str(TMP),
                              FORGE_GPU_RUN_LOG=str(GPU/(out.name+".log"))))
        save(report, dict(line=name, argv=argv, forge_exit=proc.returncode, end=sample()))
        if proc.returncode != 75 or (out/"RESULT.json").exists():
            return proc.returncode or (0 if (out/"RESULT.json").exists() else 1)
    return 75


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "stage":
        stage()
    elif action == "dry":
        rows = {name: dry(name) for name in read(MANIFEST)["order"]}
        save(ART/"DRY_RUNS.json", rows)
        print([(name, row["exit"], row["verdict"]) for name, row in rows.items()], flush=True)
        raise SystemExit(int(any(row["verdict"] != "PASS" for row in rows.values())))
    elif action == "run":
        raise SystemExit(run(*args))
    else:
        raise ValueError(action)
