"""Seal and dispatch one process per T0 or T1 row."""
# ENG-GDNC-M0 (2026), L79 argv rehearsal and load allowances. FIPS 180-4 (2015).
# Local P5 scaling and pre-lease quiet gate. Unverified — lead to check.
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gdnc_t1_core import ART, E3, GRM, LARGE, MANIFEST, PORT, ROOT, ROWS, TMP, check, layout, read, save, sha

GPU = TMP/"card"
SCRIPTS = ROOT/"scripts"
JOB = SCRIPTS/"gdnc_t1_job.py"
VERDICT = SCRIPTS/"gdnc_t1_verdict.py"
SCRIPT = SCRIPTS/"gdnc_t1_line.py"


def definition(name):
    plan = layout(name)
    module = read(ART/"P0.json")["module"]
    length = plan["L"]
    load = 35 if plan["package"]==LARGE else 15
    per_layer_ms = 7.46 if length==386 else 31.58*length/2400
    if length==129:
        per_layer_ms = 7.46*length/386
    count = len(plan["delta"])
    multiplier = 2 if plan["package"]==LARGE else 1
    step = 4*count*per_layer_ms*multiplier/1000
    estimate = 3*(load+4*step)
    minimum = max(120,30*math.ceil(estimate/30))
    check(minimum<=480,"line estimate")
    budget = dict(load_s=load,delta_layers=count,per_layer_ms=per_layer_ms,size_multiplier=multiplier,
                  step_s=step,steps_budgeted=4,triple_s=estimate)
    env = ["env",f"TMPDIR={TMP}","OPENBLAS_NUM_THREADS=1","OMP_NUM_THREADS=1","MKL_NUM_THREADS=1",
           "PYTHONDONTWRITEBYTECODE=1","GRM_PREFILL_OP=on","PYTHONPATH="+str(Path(module["path"]).parents[1]),
           "GRM_MEASURE_ENGINE="+module["path"]+":"+E3]
    argv = ["forge-gpu-run","--min",str(minimum),"--max","600","--margin","120","--label","gdnc_t1-"+name,
            "--","timeout",str(minimum-10)+"s","nice","-n","19",*env,"python3","-B","-P",str(JOB),name,str(GPU/name)]
    def command(seconds,script,action):
        return shlex.join(["timeout",str(seconds)+"s","nice","-n","19","env",f"TMPDIR={TMP}",
                           "python3","-B","-P",str(script),action,name])
    return dict(plan=plan,min=minimum,max=600,margin=120,timeout=minimum-10,estimate=budget,
                argv=argv,command=shlex.join(argv),lead=command(1650,SCRIPT,"run"),verdict=command(90,VERDICT,"check"))


def pins():
    p0 = read(ART/"P0.json")
    so = Path(p0["module"]["path"])
    check(sha(so)==p0["module"]["sha256"]==E3,"E3 pin")
    check(sha(GRM/"core/qwen35_tc.py")==PORT,"port pin")
    paths = [*sorted(SCRIPTS.glob("gdnc_t1_*.py")),ART/"P0.json",ROOT/"orders/ENG_GDNC_T1.md",so,
             GRM/"core/qwen35_tc.py",*[Path(v["path"])/"MANIFEST.sha256" for v in p0["packages"].values()]]
    return {str(p):sha(p) for p in paths}


def preflight(name):
    sealed = read(MANIFEST)
    spec = definition(name)
    check(Path.cwd()==ROOT and sealed["cwd"]==str(ROOT),"cwd")
    check(spec==sealed["lines"][name] and pins()==sealed["pins"],"changed pin or line")
    check(120<=spec["min"]<=spec["max"]-spec["margin"] and spec["timeout"]==spec["min"]-10,"budget")
    return spec


def quiet(name,load=lambda:os.getloadavg()[0],wait=time.sleep):
    values = []
    if name!="T0":
        for tick in range(11):
            values.append(load())
            if values[-1]<18 or tick==10:
                break
            wait(30)
    return values


def run(name):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")!="99" and not os.environ.get("GDNC_T1_HOST")
          and not os.environ.get("FORGE_GPU_DRY_RUN"),"lead only")
    GPU.mkdir(exist_ok=True)
    for suffix in ("","_r2"):
        spec = preflight(name)
        out = GPU/(name+suffix)
        report = GPU/(out.name+".json")
        check(not out.exists() and not report.exists(),"occupied output")
        argv = [*spec["argv"][:-1],str(out)]
        readings = quiet(name)
        preflight(name)
        proc = subprocess.run(argv,cwd=ROOT,env=dict(os.environ,FORGE_GPU_RUN_LOG=str(GPU/(out.name+".log")),
                                                  GDNC_T1_LOAD=",".join(map(str,readings))))
        save(report,dict(line=name,argv=argv,forge_exit=proc.returncode,quiet=readings))
        if proc.returncode!=75 or out.exists():
            return proc.returncode
    return 75


if __name__=="__main__":
    action,name = sys.argv[1:]
    check(action=="run","lead action")
    raise SystemExit(run(name))
