"""Seal, dry-run and dispatch DNPF1 lines."""
# Project-Tensor CARRY-I1 (2026) argv and receipt pins. FIPS 180-4 (2015).
# Local L79 host boundary and L170 sampling. Unverified — lead to check.
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dnpf1_build import ART, ROOT, TMP, check, new_files, now, save, sha, PRODUCT
from dnpf1_suite import REG, checked_tree, read

MANIFEST = ART / "GPU_LINES.json"
STEP = "scripts/dnpf1_gpu_step.py"
SCRIPT = "scripts/dnpf1_gpu_line.py"
VERDICT = "scripts/dnpf1_gpu_verdict.py"
GPU = TMP / "gpu"


def suite_parts():
    census = read(ART / "P0_CENSUS.json")
    tests = sorted({p for k in ("ppf","route") for p in census[k]["hits"] if p.startswith("tensor_cuda/tests/test_")})
    extra = ["tensor_cuda/tests/test_gated_delta_step.py", "tensor_cuda/tests/test_eng6_operand_contracts.py"]
    return {"S2_1":extra+tests[:5], "S2_2":tests[5:9], "S2_3":tests[9:]}


def definitions():
    lines = {}
    suites = suite_parts()
    for name in ("P13","P2","P4","P5_0","P5_1","M",*suites):
        builds = ["B","E"] if name=="P2" or name in suites else ["E","M"] if name=="M" else ["E"]
        spec = dict(builds=builds, min=120, max=600, margin=120, timeout=110,
                    nice=0 if name.startswith(("P5","S2")) else 19,
                    module_sha256={a:check(a)["module_sha256"] for a in builds})
        if name in suites:
            spec["files"] = {"B":suites[name],"E":suites[name]+(read(REG)["new_files"] if name=="S2_1" else [])}
        spec["argv"] = ["forge-gpu-run","--min","120","--max","600","--label","dnpf1-"+name,"--",
                        "timeout","110s","nice","-n",str(spec["nice"]),"python3","-B","-P",STEP,name,str(GPU/name)]
        spec["command"] = shlex.join(spec["argv"])
        spec["lead"] = f"timeout 1050s nice -n {spec['nice']} python3 -B -P {SCRIPT} run {name}"
        spec["verdict"] = f"timeout 90s nice -n 19 python3 -B -P {VERDICT} check {name}"
        lines[name] = spec
    return lines


def pins():
    return {p:sha(ROOT/p) for p in [*new_files(),*PRODUCT,
            *(str((ART / f"TREE_{a}g.json").relative_to(ROOT)) for a in "BE")]}


def stage():
    lines = definitions()
    data = dict(order=list(lines),cwd=str(ROOT),lines=lines,created_utc=now(),
                expected_changes_sha256=sha(REG),script_sha256=pins(),
                run="Execute lead from worktree root under MemoryMax=8G, then verdict. P13 must pass before M.",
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
            root = checked_tree(arm+"g")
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
    if name=="M":
        from dnpf1_gpu_verdict import live
        live("P13")
    GPU.mkdir(exist_ok=True)
    for suffix in ("","_r2"):
        out = GPU / (name+suffix)
        report = GPU / (name+suffix+".json")
        if out.exists() or report.exists():
            raise FileExistsError(out)
        argv = [*spec["argv"][:-1],str(out)]
        samples = []
        if name.startswith("P5"):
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
        save(ART/"DRY_RUNS.json",{r["line"]:dict(exit=r["exit"],verdict=r["verdict"]) for r in rows})
        raise SystemExit(int(any(r["verdict"]!="PASS" for r in rows)))
    elif action=="run":
        raise SystemExit(run(*args))
    else:
        raise ValueError(action)
