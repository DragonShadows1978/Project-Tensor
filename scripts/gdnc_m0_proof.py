"""Check the sealed inner argv on build E with absent devices."""
# ENG-DNPF1 (2026) lease-side replay, local inventory and load timing. Unverified — lead to check.
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gdnc_m0_build import ART, ROOT, TMP, FLOORS, floors, now, sha
from gdnc_m0_gpu_line import MANIFEST, PROOF, TIMING, budget, preflight, regenerate, stage
from gdnc_m0_formulas import core, blocks, inventories, MODES
from gdnc_m0_suite import read


def validate(name,spec,result):
    workers = result["workers"]
    if len(workers)!=len(spec.get("cases",[None])) or not all(
            w["module"]==spec["module_sha256"]["E"] and w["host"] and w["exit"]==0 for w in workers):
        raise ValueError("worker census")
    w = workers[0]
    if name=="L1":
        return w["bytes"]==64*2**20 and result["S2"]["args"][-4:]==spec["files"]["E"]
    if name=="L2":
        return all(w["plan"]==core(*case) and len(w["shapes"])==7 and
                   len(w["chunks"])==(case[1]+case[2]-1)//case[2]
                   for w,case in zip(workers,spec["cases"],strict=True))
    size = "4B" if name=="L5" else "0.8B"
    return (w["load"]["package"]==spec["package"] and w["load"]["lean_check"] and
            [r["plan"] for r in w["B"]]==blocks(size) and
            all(r["mode"]==MODES[r["plan"]["route"]] and r["terminal"]=="prepared block input"
                and r["input"]==[1,r["plan"]["L"],r["plan"]["X"]] for r in w["B"]) and
            [r["plan"] for r in w["C"]]==inventories(size) and
            all(len(r["requests"])==7 for r in w["C"]))


# ENG-GDNC-M0 (2026) L79 rehearsal. F1 times then replays sealed argv. Unverified — lead to check.
def proof():
    folder = TMP / "f2" / ("timing" if TIMING else "lease")
    folder.mkdir()
    env = dict(os.environ,GDNC_M0_HOST="1",GDNC_M0_PROOF=str(folder),OPENBLAS_NUM_THREADS="1")
    if env["CUDA_VISIBLE_DEVICES"]!="99" or list(Path("/dev").glob("nvidia*")):
        raise ValueError("CPU only")
    if TIMING:
        stage()
    FLOORS["/mnt/ForgeRealm"] = 40
    rows,lease = {},{}
    for name in read(MANIFEST)["order"]:
        spec = preflight(name)
        cmd = spec["argv"][spec["argv"].index("--")+1:]
        log = folder/(name+".log")
        floor = floors(name,folder)
        start = time.monotonic()
        with log.open("x") as stream:
            job = subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        elapsed = time.monotonic()-start
        path = folder/name/"RESULT.json"
        result = read(path) if path.exists() else {}
        peak = result.get("peak_bound_bytes")
        prepared = (job.returncode==0 and result.get("host") and result.get("status")=="PREPARED"
                    and validate(name,spec,result))
        workers = result.get("workers",[])
        load = sum(w.get("load",{}).get("load_seconds",0) for w in workers)
        allowance,total,minimum = budget(name,elapsed)
        ok = prepared and peak<6_000_000_000 and minimum<=480
        rows[name] = dict(seconds=elapsed,load_lean_host_seconds=load,load_allowance=allowance,
                          triple_plus_load=total,excluding_load_then_adding_allowance=(elapsed-load)*3+allowance,
                          minimum=minimum,timeout=minimum-10,peak_bound_bytes=peak,workers=workers,
                          S2=result.get("S2"),floor=floor,verdict="PASS" if ok else "RED")
        lease[name] = dict(inner_argv=cmd,exit=job.returncode,time=now(),nodes=[],visibility="99",result=str(path),
                           sha256=sha(path) if path.exists() else None,log=str(log),status=result.get("status"),
                           seconds=elapsed,peak_bound_bytes=peak,floor=floor,validated=bool(prepared),
                           verdict="PASS" if prepared else "RED")
        print(name,job.returncode,round(elapsed,3),peak,minimum,flush=True)
        if not prepared:
            print("RED", name, "see scratch receipt", path)
    if TIMING:
        regenerate(PROOF,dict(method="CPU-only timing pass before sealing, 480 s provisional minimum. Triple complete wall time including E import, CPU tensors, lean host views and S2 to dispatch, add 15 s per 0.8B or 35 s per 4B. Round up to 30 s with 120 s floor. RSS bound sums parent and largest serial child. Sealed replay in LEASE_SIDE.json. No device timing.",
                              manifest_sha256=sha(MANIFEST),timing_jobs=lease,lines=rows))
    else:
        regenerate(ART/"LEASE_SIDE.json",dict(method="Sealed inner argv, absent devices, redirected proof output.",
                                               manifest_sha256=sha(MANIFEST),lines=lease))
    return int(any(r["verdict"]!="PASS" for r in (rows if TIMING else lease).values()))


if __name__=="__main__":
    raise SystemExit(proof())
