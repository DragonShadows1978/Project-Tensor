"""Seal, dry-run and dispatch GDNC_M0 lines."""
# Project-Tensor ENG-DNPF1 (2026) argv and receipt pins. FIPS 180-4 (2015).
# Local L79 host boundary and inventory pins. Unverified — lead to check.
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gdnc_m0_build import ART, ROOT, TMP, check, new_files, now, save, sha, PRODUCT
from gdnc_m0_suite import REG, checked_tree, read

MANIFEST = ART / "GPU_LINES.json"
DRIVER = TMP / "driver"
STEP = str(DRIVER / "gdnc_m0_gpu_step.py")
SCRIPT = str(DRIVER / "gdnc_m0_gpu_line.py")
VERDICT = str(DRIVER / "gdnc_m0_gpu_verdict.py")
GPU = TMP / "gpu"


def definitions():
    lines = {}
    packages = ["A4-gptq-128","M3H4-gptq","4B-A4-gptq-128"]
    files = ["tensor_cuda/tests/test_"+s+".py" for s in
             ("gated_delta_step","dnpf1_prefill","dnpf1f3_refusals")] + read(REG)["new_files"]
    for i in range(5):
        name = "L"+str(i+1)
        spec = dict(builds=["E"], min=120, max=600, margin=120, timeout=110,
                    nice=0 if i==0 else 19, module_sha256={"E":check("E")["module_sha256"]})
        if i==0:
            spec["files"] = {"E":files}
        elif i==1:
            from gdnc_m0_formulas import CASES
            spec["cases"] = list(map(list,CASES))
        else:
            spec["package"] = packages[i-2]
        spec["argv"] = ["forge-gpu-run","--min","120","--max","600","--label","gdnc_m0-"+name,"--",
                        "timeout","110s","nice","-n",str(spec["nice"]),"python3","-B","-P",STEP,name,str(GPU/name)]
        spec["command"] = shlex.join(spec["argv"])
        spec["lead"] = f"timeout 1050s nice -n {spec['nice']} python3 -B -P {SCRIPT} run {name}"
        spec["verdict"] = f"timeout 90s nice -n 19 python3 -B -P {VERDICT} check {name}"
        lines[name] = spec
    return lines


def pins():
    files = [*new_files(), *PRODUCT, "artifacts/gdnc_m0/TREE_Eg.json",
             "artifacts/gdnc_m0/BUILD_E.json","artifacts/gdnc_m0/P0.json"]
    result = {p:sha(ROOT/p) for p in files}
    for p in files:
        if p.startswith("scripts/") and sha(DRIVER/Path(p).name) != result[p]:
            raise ValueError(p)
    for p in ["scripts/gdnc_d1_tables.py","tensor_cuda/tests/dnpf1_reference.py",
              *("artifacts/gdnc_d1_f1/"+k+".json" for k in ("MEMORY","M1","F0"))]:
        result[p] = sha(TMP/"suite_Eg"/p)
        if result[p] != sha(ROOT/p):
            raise ValueError(p)
    return result


def stage():
    lines = definitions()
    data = dict(order=list(lines),cwd=str(ROOT),lines=lines,created_utc=now(),
                expected_changes_sha256=sha(REG),script_sha256=pins(),
                run="Execute lead from worktree root under MemoryMax=8G, then verdict. Run L1 and check it before L2-L5.",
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
    return dict(time=now(),load=os.getloadavg())


def run(name):
    spec = preflight(name)
    if os.environ.get("GDNC_M0_HOST") or os.environ.get("CUDA_VISIBLE_DEVICES")=="99":
        raise ValueError("lead only")
    if name!="L1":
        from gdnc_m0_gpu_verdict import live
        live("L1")
    GPU.mkdir(exist_ok=True)
    for suffix in ("","_r2"):
        out = GPU / (name+suffix)
        report = GPU / (name+suffix+".json")
        if out.exists() and report.exists() and read(report)["forge_exit"]==3 and read(out/"RESULT.json")["status"]=="G0 dirty":
            keep = GPU/("dirty_"+out.name+"_"+str(time.time_ns()))
            keep.mkdir()
            for path in (out,report,GPU/(out.name+".log")):
                if path.exists():
                    path.rename(keep/path.name)
        if out.exists() or report.exists():
            raise FileExistsError(out)
        argv = [*spec["argv"][:-1],str(out)]
        proc = subprocess.run(argv,cwd=ROOT,env=dict(os.environ,FORGE_GPU_RUN_LOG=str(GPU/(out.name+".log"))))
        save(report,dict(line=name,argv=argv,forge_exit=proc.returncode,end=sample()))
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
