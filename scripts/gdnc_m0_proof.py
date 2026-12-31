"""Check the sealed inner argv on build E with absent devices."""
# ENG-DNPF1 (2026) lease-side replay, local inventory and load timing. Unverified — lead to check.
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gdnc_m0_build import ART, ROOT, TMP, save, now, sha
from gdnc_m0_gpu_line import MANIFEST, preflight
from gdnc_m0_formulas import core, block, inventories, LENGTHS, TYPES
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
            [r["plan"] for r in w["B"]]==[block(size,l,k) for l in LENGTHS for k in TYPES] and
            [r["plan"] for r in w["C"]]==inventories(size) and
            all(len(r["requests"])==7 for r in w["C"]))


def proof(label):
    folder = TMP / label
    folder.mkdir()
    env = dict(os.environ,GDNC_M0_HOST="1",GDNC_M0_PROOF=str(folder),OPENBLAS_NUM_THREADS="1")
    if env["CUDA_VISIBLE_DEVICES"]!="99" or list(Path("/dev").glob("nvidia*")):
        raise ValueError("CPU only")
    rows,lease = {},{}
    for name in read(MANIFEST)["order"]:
        spec = preflight(name)
        cmd = spec["argv"][spec["argv"].index("--")+1:]
        log = folder/(name+".log")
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
        allowance = 35 if "package" in spec else 0
        total = elapsed*3+allowance
        ok = prepared and peak<6_000_000_000 and total<=spec["min"]
        rows[name] = dict(seconds=elapsed,load_lean_host_seconds=load,load_allowance=allowance,
                          triple_plus_load=total,excluding_load_then_adding_allowance=(elapsed-load)*3+allowance,
                          minimum=spec["min"],peak_bound_bytes=peak,workers=workers,S2=result.get("S2"),
                          verdict="PASS" if ok else "RED")
        lease[name] = dict(inner_argv=cmd,exit=job.returncode,time=now(),nodes=[],visibility="99",result=str(path),
                           sha256=sha(path) if path.exists() else None,log=str(log),status=result.get("status"),
                           verdict="PASS" if prepared else "RED")
        print(name,job.returncode,round(elapsed,3),peak,rows[name]["verdict"],flush=True)
        if not prepared:
            print(result.get("error","missing result"))
    save(ART/"LEASE_SIDE.json",dict(method="Sealed inner argv, absent devices, redirected proof output.",lines=lease))
    save(ART/"HOST_PROOF.json",dict(method="Wall time includes E import, CPU tensors, lean package checks with host views replacing device transfers, and S2 to dispatch. Conservative triple includes host load and adds 35 s per package. RSS bound sums parent and largest serial child. No card time measured.",lines=rows))
    return int(any(r["verdict"]!="PASS" for r in rows.values()))


if __name__=="__main__":
    raise SystemExit(proof(sys.argv[1]))
