"""Seal, dry-run and dispatch DNPF1 lines."""
# Project-Tensor CARRY-I1 (2026) argv and receipt pins. FIPS 180-4 (2015).
# Local L79 host boundary and L170 sampling. Unverified — lead to check.
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dnpf1_build import ART as BASE_ART, ROOT, check, now, save, sha
from dnpf1_suite import REG, checked_tree, read

ART = ROOT / "artifacts/dnpf1_f1"
TMP = Path("/mnt/ForgeRealm/tmp/dnpf1_f1")
ORIGINAL = BASE_ART / "GPU_LINES.json"
CPU = os.environ.get("CUDA_VISIBLE_DEVICES")=="99"
MANIFEST = ART / "GPU_LINES.json"
STEP = "scripts/dnpf1f1_gpu_step.py"
SCRIPT = "scripts/dnpf1f1_gpu_line.py"
VERDICT = "scripts/dnpf1f1_gpu_verdict.py"
GPU = TMP / "gpu"


# ENG-DNPF1 (2026) module pins and S2 order. Local R2 split and CPU binary checks.
def build(arm):
    rec = read(BASE_ART / f"BUILD_{arm}.json") if CPU else check(arm)
    pin = read(BASE_ART / "K1.json")["modules"][arm]["sha256"]
    if rec["arm"]!=arm or rec["verdict"]!="PASS" or rec["module_sha256"]!=pin or sha(rec["module"])!=pin:
        raise ValueError("build pin "+arm)
    return rec


def tree(arm):
    if not CPU:
        return checked_tree(arm+"g")
    info = read(BASE_ART / f"TREE_{arm}g.json")
    root = Path(info["path"])
    rec = build(arm)
    if info["base"]!=rec["base"] or sha(root/rec["module_rel"])!=rec["module_sha256"]:
        raise ValueError("suite pin "+arm)
    return root


def suite_parts():
    files = read(ORIGINAL)["lines"]["S2_3"]["files"]
    if files["B"]!=files["E"] or len(files["B"])!=10:
        raise ValueError("S2_3 census")
    return {"S2_3A":files["B"][:5], "S2_3B":files["B"][5:]}


def definitions():
    lines = {}
    suites = suite_parts()
    for name in ("P4F",*suites):
        builds = ["B","E"] if name in suites else ["E"]
        spec = dict(builds=builds, min=360, max=600, margin=120, timeout=300,
                    nice=0 if name in suites else 19,
                    module_sha256={a:build(a)["module_sha256"] for a in builds})
        if name in suites:
            spec["files"] = {"B":suites[name],"E":suites[name]}
        spec["argv"] = ["forge-gpu-run","--min","360","--max","600","--label","dnpf1f1-"+name,"--",
                        "timeout","300s","nice","-n",str(spec["nice"]),"python3","-B","-P",STEP,name,str(GPU/name)]
        spec["command"] = shlex.join(spec["argv"])
        spec["lead"] = f"timeout 1050s nice -n {spec['nice']} python3 -B -P {SCRIPT} run {name}"
        spec["verdict"] = f"timeout 90s nice -n 19 python3 -B -P {VERDICT} check {name}"
        lines[name] = spec
    return lines


def pins():
    old = read(ORIGINAL)["script_sha256"]
    for p,digest in old.items():
        if (not CPU or p.startswith(("scripts/","tensor_cuda/tests/","artifacts/"))) and sha(ROOT/p)!=digest:
            raise ValueError("run 1 pin "+p)
    paths = [ORIGINAL, BASE_ART/"K1.json", *(BASE_ART/f"BUILD_{a}.json" for a in "BE"),
             *(ROOT/"scripts").glob("dnpf1f1_gpu_*.py")]
    return {str(p):sha(p) for p in sorted(paths)}


def stage():
    lines = definitions()
    data = dict(order=list(lines),cwd=str(ROOT),lines=lines,created_utc=now(),
                expected_changes_sha256=sha(REG),script_sha256=pins(),
                run="Execute lead from worktree root under MemoryMax=8G, then verdict.",
                after_all=f"timeout 90s nice -n 19 python3 -B -P {VERDICT} all",
                retry="Only exit 75 without RESULT.json. Same argv with output suffixed _r2.",
                seconds_cap=sum(s["timeout"] for s in lines.values()),
                evidence="Staged only. No GPU measurements.")
    save(MANIFEST,data)


def preflight(name):
    registered = read(MANIFEST)
    spec = registered["lines"][name]
    if definitions()[name]!=spec or registered["expected_changes_sha256"]!=sha(REG) or pins()!=registered["script_sha256"]:
        raise ValueError("changed line, build, source or registration")
    if "files" in spec:
        for arm,paths in spec["files"].items():
            root = tree(arm)
            if not all((root/p).is_file() for p in paths):
                raise FileNotFoundError(paths)
    if not spec["timeout"] < spec["min"] <= spec["max"]-spec["margin"]:
        raise ValueError("line budget")
    return spec


def dry(name):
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
    if CPU:
        return dict(time=now(),load=os.getloadavg()[0],seats={},quiet=False)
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
        save(ART/"DRY_RUNS.json",{r["line"]:dict(exit=r["exit"],verdict=r["verdict"]) for r in rows})
        raise SystemExit(int(any(r["verdict"]!="PASS" for r in rows)))
    elif action=="run":
        raise SystemExit(run(*args))
    else:
        raise ValueError(action)
