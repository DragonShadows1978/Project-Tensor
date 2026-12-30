"""Seal, dry-run and dispatch DNPF1-F4 lines."""
# Project-Tensor ENG-DNPF1 (2026) isolated rows, exact bytes, lease and verdicts.
# F4 adds G4 mixed storage and repins the archived extension.
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dnpf1f4_build import ART, ROOT, TMP, check, now, save, sha, PRODUCT, read, ORDER as REG
import shutil

MANIFEST = ART / "GPU_LINES.json"
STEP = "scripts/dnpf1f4_gpu_step.py"
SCRIPT = "scripts/dnpf1f4_gpu_line.py"
VERDICT = "scripts/dnpf1f4_gpu_verdict.py"
GPU = TMP / "gpu"


def definitions():
    lines = {}
    for name,builds in (("G1",["E","Epp"]),("G2",["B","Epp"]),("G3",["Epp"]),("G4",["B","Epp"])):
        spec = dict(builds=builds, min=360, max=600, margin=120, timeout=300, nice=19,
                    module_sha256={a:check(a)["module_sha256"] for a in builds})
        spec["argv"] = ["forge-gpu-run","--min","360","--max","600","--label","dnpf1f3-"+name,"--",
                        "timeout","300s","nice","-n","19","python3","-B","-P",STEP,name,str(GPU/name)]
        spec["command"] = shlex.join(spec["argv"])
        spec["lead"] = f"timeout 1050s nice -n {spec['nice']} python3 -B -P {SCRIPT} run {name}"
        spec["verdict"] = f"timeout 90s nice -n 19 python3 -B -P {VERDICT} check {name}"
        lines[name] = spec
    return lines


def pins():
    paths = [*sorted((ROOT/"scripts").glob("dnpf1f4_gpu_*.py")),ROOT/"scripts/dnpf1f4_build.py",
             ROOT/"scripts/dnpf1_build.py", ROOT/"tensor_cuda/tests/dnpf1_reference.py",
             ART/"BUILD_Epp.json", ART/"K1.json", *(ROOT/p for p in PRODUCT)]
    return {str(p):sha(p) for p in paths}


def stage():
    lines = definitions()
    from dnpf1f4_gpu_rows import NAMES
    data = dict(order=list(lines),cwd=str(ROOT),lines=lines,created_utc=now(),
                g4=dict(operands=NAMES, epp_ops=["gated_delta_step","gated_delta_prefill"],
                        host_operands_per_call=1,cuda_operands_per_call=7,
                        step_oracle="B exact string",prefill_oracle="exact named host-storage refusal"),
                order_sha256=sha(REG),script_sha256=pins(),
                run="Execute lead from worktree root under MemoryMax=8G, then verdict.",
                after_all=f"timeout 90s nice -n 19 python3 -B -P {VERDICT} all",
                retry="Only exit 75 without RESULT.json. Same argv with output suffixed _r2.",
                basis="artifacts/dnpf1/gpu_run1/P13/RESULT.json:609, 26.140183008974418 s",
                seconds_cap=sum(s["timeout"] for s in lines.values()),
                evidence="Staged only. No GPU measurements.")
    save(MANIFEST,data)


def preflight(name):
    registered = read(MANIFEST)
    spec = registered["lines"][name]
    if definitions()[name]!=spec or registered["order_sha256"]!=sha(REG) or pins()!=registered["script_sha256"]:
        raise ValueError("changed line, build, source or registration")
    if shutil.disk_usage(TMP).free < 5 * 1024**3:
        raise ValueError("scratch floor")
    if not spec["timeout"] < spec["min"] <= spec["max"]-spec["margin"]:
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
    ok = (proc.returncode==78 and dry_data.get("budget",0)>=spec["min"] and dry_data.get("min")==spec["min"]
          and dry_data.get("max")==600 and dry_data.get("argv")==spec["argv"][spec["argv"].index("--")+1:]
          and dry_data.get("would_start") and not log.exists())
    row = dict(line=name, time=now(), cwd=str(ROOT), argv=spec["argv"], command=spec["command"], exit=proc.returncode,
               FORGE_GPU_DRY_RUN="1", dry_run_json=dry_data, output=output, log_present=log.exists(),
               preflight=spec["module_sha256"], verdict="PASS" if ok else "RED")
    folder = ART / "gpu_dry"
    folder.mkdir(exist_ok=True)
    save(folder / (name+".json"), row)
    print(name, proc.returncode, row["verdict"], flush=True)
    return row


def sample():
    return dict(time=now(),load=os.getloadavg()[0])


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
        proc = subprocess.run(argv,cwd=ROOT,env=dict(os.environ,TMPDIR=str(TMP),FORGE_GPU_RUN_LOG=str(GPU/(out.name+".log"))))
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
        save(ART/"DRY_RUNS.json",{r["line"]:dict(exit=r["exit"],verdict=r["verdict"]) for r in rows})
        raise SystemExit(int(any(r["verdict"]!="PASS" for r in rows)))
    elif action=="run":
        raise SystemExit(run(*args))
    else:
        raise ValueError(action)
