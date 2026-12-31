"""Seal row commands, rehearse the lease path and measure host preparation."""
# ENG-GDNC-M0 (2026), pinned L79 rehearsal. Local P5 estimate and serial row census.
# Unverified — lead to check.
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gdnc_t1_core import ART, E3, LARGE, MANIFEST, ROOT, ROWS, TMP, check, cpu_only, factor_names, read, save, sha
from gdnc_t1_line import definition, pins, preflight, quiet


def floor(name,folder):
    readings = []
    for tick in range(11):
        value = next(int(s.split()[1]) for s in Path("/proc/meminfo").read_text().splitlines()
                     if s.startswith("MemAvailable:"))
        readings.append(value)
        if value>=12*1024**2:
            return readings
        if tick!=10:
            time.sleep(60)
    save(folder/(name+"_STOP.json"),readings)
    raise SystemExit("STOP MemAvailable")


def dry(name,folder):
    spec = preflight(name)
    log = folder/(name+".dry.log")
    env = dict(os.environ, FORGE_GPU_DRY_RUN="1", FORGE_GPU_RUN_LOG=str(log))
    proc = subprocess.run(spec["argv"],cwd=ROOT,env=env,capture_output=True,text=True,timeout=60)
    output = (proc.stdout+proc.stderr).replace(os.path.expanduser("~"),"$HOME")
    data = next((json.loads(s.split("DRY RUN",1)[1]) for s in output.splitlines() if "DRY RUN" in s),{})
    ok = (proc.returncode==78 and data.get("budget",0)>=spec["min"] and data.get("min")==spec["min"]
          and data.get("max")==600 and data.get("margin")==120 and data.get("would_start")
          and data.get("argv")==spec["argv"][spec["argv"].index("--")+1:] and not log.exists())
    return dict(preflight="PASS",pins=pins(),exit=proc.returncode,FORGE_GPU_DRY_RUN="1",
                output=output,dry_run_json=data,verdict="PASS" if ok else "RED")


def stage(folder):
    lines = {name:definition(name) for name in ROWS}
    total = sum(s["min"] for s in lines.values())
    check(total<2400,"card budget")
    save(MANIFEST,dict(cwd=str(ROOT),order=list(lines),lines=lines,pins=pins(),min_total_s=total,
        inner_total_s=sum(s["timeout"] for s in lines.values()),
        basis="B1-F3 gpu_run1/RESULTS.md:21, 7.46 ms at 386 and 31.58 at 2400. Scale 129 from 386, 1000 and 1601 from 2400. Double 4B for doubled value heads. Step = 2x delta stack plus as much for other layers. Triple load (M0 15/35 s) plus four steps together, round up to 30 s, floor 120 s. T0 also budgets four.",
        lead_use="From cwd, under the lead 8G scope, execute lead then verdict per row. Output only in TMPDIR. Pre-lease load poll every 30 s up to 300 s, final veto at warm-up. Retry only forge exit 75 without output, suffix _r2.",
        evidence="CPU staging only"))
    results = {}
    for name in lines:
        results[name] = dry(name,folder)
        print(name,results[name]["exit"],results[name]["verdict"],flush=True)
    doc = read(MANIFEST)
    doc["dry_runs"] = results
    MANIFEST.write_text(json.dumps(doc,indent=1,ensure_ascii=False,allow_nan=False)+"\n")
    check(all(d["verdict"]=="PASS" for d in results.values()),"dry run")


def validate(plan,r):
    load = r["load"]
    return (r["host"] and r["terminal"]=="prepared" and r["plan"]==plan and r["module"]==E3 and
            load["lean_check"] and load["package"]==plan["package"] and load["engine"]["sha256"]==E3 and
            list(r["shapes"])==factor_names(plan) and len(r["shapes"])==plan["factors"] and
            r["optimizer_params"]==(0 if plan["name"]=="T0" else plan["factors"]) and
            r["mode"]=="standard" and r["target"]==[90,plan["vocab"]] and
            len(r["tokens"])==1 and len(r["tokens"][0])==plan["L"] and
            all(0<=v<plan["vocab"] for v in r["tokens"][0]))


def proof(folder):
    rows,lease = {},{}
    for name in ROWS:
        spec = preflight(name)
        cmd = spec["argv"][spec["argv"].index("--")+1:]
        env = dict(os.environ,GDNC_T1_HOST="1",GDNC_T1_PROOF=str(folder),
                   GDNC_T1_LOAD=",".join(map(str,quiet(name,lambda:0.0))))
        log = folder/(name+".log")
        cpu_only()
        available = floor(name,folder)
        start = time.monotonic()
        with log.open("x") as stream:
            job = subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        elapsed = time.monotonic()-start
        path = folder/name/"RESULT.json"
        check(job.returncode==0 and path.exists(),f"{name} rc {job.returncode} see {log}")
        r = read(path)
        parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        child = max(r["peak_host_bytes"],resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024)
        ok = validate(spec["plan"],r) and child+parent<6_000_000_000
        verdict = "PASS" if ok else "RED"
        rows[name] = dict(seconds=elapsed,peak_bound_bytes=parent+child,parent_peak=parent,child_high_to_date=child,
                          mem_available_KiB=available,row=r,verdict=verdict)
        lease[name] = dict(inner_argv=cmd,exit=job.returncode,nodes=[],visibility="99",result=str(path),
                           sha256=sha(path),log=str(log),status=r["terminal"],peak_bound_bytes=parent+child,
                           verified=ok,verdict=verdict)
        print(name,job.returncode,round(elapsed,3),r["peak_host_bytes"],parent+child,verdict,flush=True)
    passed = all(r["verdict"]=="PASS" for r in rows.values())
    header = dict(manifest_sha256=sha(MANIFEST),verdict="PASS" if passed else "RED")
    save(ART/"HOST_PROOF.json",dict(**header,lines=rows,
         method="Serial sealed lease rehearsals. Per-process ru_maxrss in row. Bound sums driver and cumulative child peak. Real lean host views and CPU tensors through step setup. No device arithmetic."))
    save(ART/"LEASE_SIDE.json",dict(**header,lines=lease,
         method="Exact sealed inner argv with device nodes absent, host mode, quiet fixture and redirected output. Same runs as HOST_PROOF."))
    check(passed,"host preparation")


if __name__=="__main__":
    cpu_only()
    folder = TMP/sys.argv[2]
    check(folder.parent==TMP,"folder")
    folder.mkdir()
    if sys.argv[1]=="stage":
        stage(folder)
    elif sys.argv[1]=="proof":
        proof(folder)
    else:
        raise ValueError(sys.argv[1])
