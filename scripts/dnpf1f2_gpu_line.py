"""Seal, dry-run and dispatch DNPF1 lines."""
# Project-Tensor CARRY-I1 (2026) argv and receipt pins. FIPS 180-4 (2015).
# Local L79 host boundary and L170 sampling. Unverified — lead to check.
import importlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dnpf1_build
from dnpf1_build import ART as BASE_ART, ROOT, TMP as BASE_TMP, now, save, sha
from dnpf1_suite import read

NAME = "P5_1F"
BASE_NAME = "P5_1"
ART = ROOT / "artifacts/dnpf1_f2"
TMP = BASE_TMP.parent / "dnpf1_f2"
BASE_MANIFEST = BASE_ART / "GPU_LINES.json"
REG = ROOT / "orders/ENG_DNPF1_F2.md"
MANIFEST = ART / "GPU_LINES.json"
STEP = "scripts/dnpf1f2_gpu_step.py"
SCRIPT = "scripts/dnpf1f2_gpu_line.py"
VERDICT = "scripts/dnpf1f2_gpu_verdict.py"
GPU = TMP / "gpu"
SOURCE = BASE_TMP / "dnpf1_E_third/source"
MODULE = SOURCE / "tensor_cuda/tensor_cuda/_tensor_cuda.cpython-312-x86_64-linux-gnu.so"
REFERENCE = "tensor_cuda/tests/dnpf1_reference.py"


def build(arm):
    base = read(BASE_MANIFEST)
    pin = base["lines"][BASE_NAME]["module_sha256"][arm]
    if arm != "E" or sha(MODULE) != pin or sha(SOURCE / REFERENCE) != base["script_sha256"][REFERENCE]:
        raise ValueError(f"build or reference pin {MODULE}")
    return dict(source=str(SOURCE), module=str(MODULE), module_sha256=pin)


# ENG-DNPF1 (2026) timing rows. F2 uses the original manifest's build pin.
def load_rows():
    prior = dnpf1_build.check
    dnpf1_build.check = build
    try:
        return importlib.import_module("dnpf1_gpu_rows")
    finally:
        dnpf1_build.check = prior


def definitions():
    spec = read(BASE_MANIFEST)["lines"][BASE_NAME]
    spec.update(min=420, timeout=330, worker_timeout=300,
                module_sha256={"E": build("E")["module_sha256"]})
    spec["argv"] = ["forge-gpu-run", "--min", str(spec["min"]), "--max", str(spec["max"]),
                    "--margin", str(spec["margin"]), "--label", "dnpf1f2-"+NAME, "--",
                    "timeout", f"{spec['timeout']}s", "nice", "-n", str(spec["nice"]),
                    "python3", "-B", "-P", STEP, NAME, str(GPU/NAME)]
    spec["command"] = shlex.join(spec["argv"])
    spec["lead"] = f"timeout 1050s nice -n {spec['nice']} python3 -B -P {SCRIPT} run {NAME}"
    spec["verdict"] = f"timeout 90s nice -n 19 python3 -B -P {VERDICT} check {NAME}"
    return {NAME: spec}


def pins():
    originals = ("scripts/dnpf1_build.py", "scripts/dnpf1_gpu_rows.py", "scripts/dnpf1_suite.py")
    base_pins = read(BASE_MANIFEST)["script_sha256"]
    paths = [BASE_MANIFEST, ROOT/"artifacts/dnpf1_f1/GPU_LINES.json",
             *(ROOT/p for p in (SCRIPT, STEP, VERDICT, *originals))]
    hashes = {str(p): sha(p) for p in paths}
    if any(hashes[str(ROOT/p)]!=base_pins[p] for p in originals):
        raise ValueError("changed P5 implementation")
    return hashes


def stage():
    lines = definitions()
    data = dict(order=list(lines),cwd=str(ROOT),lines=lines,created_utc=now(),
                expected_changes_sha256=sha(REG),script_sha256=pins(),
                run="Execute lead from worktree root under MemoryMax=8G, then verdict.",
                retry="Only exit 75 without RESULT.json. Same argv with output suffixed _r2.",
                seconds_cap=sum(s["timeout"] for s in lines.values()),
                evidence="Staged only. No GPU measurements.")
    save(MANIFEST,data)


def preflight(name):
    registered = read(MANIFEST)
    spec = registered["lines"][name]
    if definitions()[name]!=spec or registered["expected_changes_sha256"]!=sha(REG) or pins()!=registered["script_sha256"]:
        raise ValueError("changed line, build, source or registration")
    if not spec["worker_timeout"] < spec["timeout"] < spec["min"] <= spec["max"]-spec["margin"]:
        raise ValueError("line budget")
    return spec


def dry(name):
    spec = preflight(name)
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="99" or Path(os.environ["TMPDIR"])!=TMP:
        raise ValueError("dry run requires CPU scratch")
    log = TMP / f"forge_dry_{name}.log"
    env = dict(os.environ, FORGE_GPU_DRY_RUN="1", FORGE_GPU_RUN_LOG=str(log))
    proc = subprocess.run(spec["argv"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    output = (proc.stdout + proc.stderr).replace(os.path.expanduser("~"), "$HOME")
    dry_data = next((json.loads(s.split("DRY RUN", 1)[1]) for s in output.splitlines() if "DRY RUN" in s), {})
    ok = (proc.returncode==78 and dry_data.get("budget",0)>=spec["min"] and dry_data.get("min")==spec["min"]
          and dry_data.get("max")==spec["max"] and dry_data.get("margin")==spec["margin"]
          and dry_data.get("argv")==spec["argv"][spec["argv"].index("--")+1:]
          and dry_data.get("would_start") and not log.exists())
    row = dict(line=name, time=now(), cwd=str(ROOT), argv=spec["argv"], command=spec["command"], exit=proc.returncode,
               FORGE_GPU_DRY_RUN="1", dry_run_json=dry_data, output=output, log_present=log.exists(),
               preflight=spec["module_sha256"], verdict="PASS" if ok else "RED")
    print(name, proc.returncode, row["verdict"], flush=True)
    return row


def sample():
    seats = {}
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            cmd = path.read_bytes()
        except OSError:
            continue
        for label in ("codex-shim.sh","agy-shim.sh"):
            if label.encode() in cmd:
                seats[path.parent.name] = label
    load = os.getloadavg()[0]
    return dict(time=now(), load=load, seats=seats, quiet=not seats and load<=8)


def run(name):
    spec = preflight(name)
    if os.environ.get("DNPF1_HOST") or os.environ.get("CUDA_VISIBLE_DEVICES")=="99":
        raise ValueError("lead only")
    GPU.mkdir(exist_ok=True)
    for suffix in ("","_r2"):
        out = GPU / (name+suffix)
        report = GPU / (name+suffix+".json")
        if out.exists() or report.exists():
            raise FileExistsError(out)
        argv = [*spec["argv"][:-1],str(out)]
        samples = []
        for tick in range(11):
            samples.append(sample())
            if samples[-1]["quiet"] or tick==10:
                break
            time.sleep(30)
        proc = subprocess.run(argv,cwd=ROOT,env=dict(os.environ,FORGE_GPU_RUN_LOG=str(GPU/(out.name+".log"))))
        save(report,dict(line=name,argv=argv,forge_exit=proc.returncode,samples=samples,end=sample()))
        if proc.returncode!=75 or out.exists():
            return proc.returncode or (0 if (out/"RESULT.json").exists() else 1)
    return 75


if __name__ == "__main__":
    action,*args=sys.argv[1:]
    if action=="stage":
        stage()
    elif action=="dry":
        rows=[dry(n) for n in read(MANIFEST)["order"]]
        save(ART/"DRY_RUNS.json",{r["line"]:r for r in rows})
        raise SystemExit(int(any(r["verdict"]!="PASS" for r in rows)))
    elif action=="run":
        raise SystemExit(run(*args))
    else:
        raise ValueError(action)
