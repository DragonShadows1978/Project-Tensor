"""Seal, dry-run and dispatch GDNC lines."""
# Project-Tensor CARRY-I1 (2026) argv and receipt pins. FIPS 180-4 (2015).
# Local L79 host boundary and L170 sampling. Unverified — lead to check.
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gdnc_b1f3_build import ART, ROOT, TMP, check, new_files, now, save, sha, PRODUCT
from gdnc_b1f3_suite import REG, checked_tree, read

TIMING=os.environ.get("GDNC_TIMING")=="1"
if TIMING and (os.environ.get("GDNC_HOST")!="1" or os.environ.get("CUDA_VISIBLE_DEVICES")!="99"):
    raise ValueError("CPU timing only")
MANIFEST = TMP / "timing.json" if TIMING else ART / "GPU_LINES.json"
PROOF=ART/"HOST_PROOF.json"
STEP = "scripts/gdnc_b1f3_gpu_step.py"
SCRIPT = "scripts/gdnc_b1f3_gpu_line.py"
VERDICT = "scripts/gdnc_b1f3_gpu_verdict.py"
GPU = TMP / "gpu"


def budget(seconds):
    return max(120,30*math.ceil(seconds*3/30))


def definitions():
    proof = None if TIMING else read(PROOF)["lines"]
    lines = {}
    for name in ("G12_128","G12_64","G3","G4","G7","S2","P5","M"):
        builds={"G7":["B","E3"],"M":["E3","M3"],"G12_64":["E3_64"]}.get(name,["E3"])
        minimum=480 if TIMING else budget(proof[name]["seconds"])
        if not TIMING and (minimum>480 or proof[name]["verdict"]!="PASS" or minimum!=proof[name]["minimum"]):
            raise ValueError(name)
        spec=dict(builds=builds,min=minimum,max=600,margin=120,timeout=minimum-10,
                  nice=0 if name in ("P5","S2") else 19,
                  module_sha256={a:check(a)["module_sha256"] for a in builds})
        if name=="S2":
            spec["files"]={"E3":["tensor_cuda/tests/test_"+x+".py" for x in
                            ("gated_delta_step","dnpf1_prefill","dnpf1f3_refusals","gdnc_m0_memory_stats")]
                            +read(REG)["new_tests"]}
        spec["argv"]=["forge-gpu-run","--min",str(minimum),"--max","600","--margin","120","--label","gdnc_b1f3-"+name,
                      "--","timeout",str(spec["timeout"])+"s","nice","-n",str(spec["nice"]),
                      "python3","-B","-P",STEP,name,str(GPU/name)]
        spec["command"] = shlex.join(spec["argv"])
        spec["lead"] = f"TMPDIR={TMP} timeout 1050s nice -n {spec['nice']} python3 -B -P {SCRIPT} run {name}"
        spec["verdict"] = f"TMPDIR={TMP} timeout 90s nice -n 19 python3 -B -P {VERDICT} check {name}"
        if name=="P5":
            spec["B1_ms"]={"386":7.14,"2400":29.39}
        lines[name] = spec
    return lines


def pins():
    files=[*new_files(),*PRODUCT,"artifacts/gdnc_b1_f3/TREE_E3g.json","artifacts/gdnc_b1_f3/REFERENCES.json",
           "artifacts/gdnc_b1_f3/S1_B.json","artifacts/gdnc_b1_f3/S1_E3.json",
           "artifacts/gdnc_b1_f3/DOUBLES.json","artifacts/gdnc_b1_f3/MUTANTS.json",
           "tensor_cuda/tests/test_gdnc_b1_refusals.py","tensor_cuda/tests/test_gdnc_b1f2_guard.py"]
    if not TIMING:
        files.append("artifacts/gdnc_b1_f3/HOST_PROOF.json")
    for f,h in read(ART/"REFERENCES.json")["source"].items():
        if sha(TMP/"ref_src/tensor_cuda/tests"/f)!=h:
            raise ValueError(f)
    return {p:sha(ROOT/p) for p in files}


def stage():
    lines = definitions()
    data = dict(TMPDIR=str(TMP),order=list(lines),cwd=str(ROOT),lines=lines,created_utc=now(),
                expected_changes_sha256=sha(REG),script_sha256=pins(),
                run="Execute lead from worktree root under MemoryMax=8G, then verdict. Both G12 lines must pass before M.",
                after_all=f"TMPDIR={TMP} timeout 90s nice -n 19 python3 -B -P {VERDICT} all",
                retry="Only exit 75 without RESULT.json. Same argv with output suffixed _r2.",
                seconds_cap=sum(s["timeout"] for s in lines.values()),
                evidence="Staged only. No GPU measurements.")
    data["total_min"]=sum(s["min"] for s in lines.values())
    if not TIMING and data["total_min"]>=2400:
        raise ValueError("card budget")
    save(MANIFEST,data)


def preflight(name):
    from gdnc_b1f3_gpu_rows import FAULTS
    if {k:list(v) for k,v in FAULTS.items()}!=read(ART/"DOUBLES.json")["chosen"]:
        raise ValueError("D1 selection")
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
    load = os.getloadavg()[0]
    return dict(time=now(),load=load,quiet=load<18)


def run(name):
    spec = preflight(name)
    if os.environ.get("GDNC_HOST") or os.environ.get("CUDA_VISIBLE_DEVICES")=="99":
        raise ValueError("lead only")
    if name=="M":
        from gdnc_b1f3_gpu_verdict import live
        live("G12_128")
        live("G12_64")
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
        if samples and not samples[-1]["quiet"]:
            save(report,dict(line=name,argv=argv,forge_exit=None,samples=samples,end=sample(),status="not timed"))
            return 0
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
