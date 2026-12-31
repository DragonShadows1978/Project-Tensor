"""Time host preparation and replay sealed inner commands without device nodes."""
# ENG-DNPF1 and ENG-GDNC-M0-F2 (2026), L79 timing, lease replay and RSS bound.
# Local G1 coverage. Unverified — lead to check.
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gdnc_b1f2_build import ART,ROOT,TMP,floors,save,now,sha,check
from gdnc_b1f2_gpu_line import MANIFEST,preflight,stage,budget,TIMING,PROOF
from gdnc_b1f2_gpu_rows import ALL,selected,key,FAULTS
from gdnc_b1f2_suite import read


def proof(label):
    folder=TMP/label
    folder.mkdir()
    env=dict(os.environ,GDNC_HOST="1",GDNC_PROOF=str(folder),OPENBLAS_NUM_THREADS="1")
    if env["CUDA_VISIBLE_DEVICES"]!="99" or list(Path("/dev").glob("nvidia*")):
        raise ValueError("CPU only")
    if TIMING:
        stage()
    rows={}
    for name in read(MANIFEST)["order"]:
        spec=preflight(name)
        cmd=spec["argv"][spec["argv"].index("--")+1:]
        log=folder/(name+".log")
        fl=floors(name,folder)
        start=time.monotonic()
        with log.open("x") as stream:
            job=subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        elapsed=time.monotonic()-start
        path=folder/name/"RESULT.json"
        r=read(path) if path.exists() else {}
        peak=r.get("peak_bound_bytes",0)
        coverage={}
        ok=job.returncode==0 and r.get("host") and r.get("status")=="PREPARED"
        if ok:
            coverage["geometry"]=list(r["geometry"]["rows"])
            ok=(coverage["geometry"]==[key(c) for c in ALL] and r["geometry"]["module"]==check("E2")["module_sha256"])
            if name=="S2":
                paths=spec["files"]["E2"]
                ok &= r["suite"]["args"][-len(paths):]==paths
            else:
                for a in spec["builds"]+(list(FAULTS) if name=="M" else []):
                    coverage[a]=list(r[a]["rows"])
                    wanted=[FAULTS[a][:3]] if a in FAULTS else selected(name)
                    ok &= coverage[a]==[key(c) for c in wanted]
        minimum=budget(elapsed) if TIMING else spec["min"]
        ok=bool(ok and 0<peak<6_000_000_000 and minimum<=480)
        rows[name]=dict(inner_argv=cmd,exit=job.returncode,time=now(),nodes=[],visibility="99",
                        result=str(path),sha256=sha(path) if path.exists() else None,log=str(log),
                        status=r.get("status"),seconds=elapsed,triple=3*elapsed,minimum=minimum,
                        timeout=minimum-10,peak_bound_bytes=peak,floor=fl,coverage=coverage,
                        verdict="PASS" if ok else "RED")
        print(name,job.returncode,round(elapsed,3),peak,minimum,rows[name]["verdict"],flush=True)
        if not ok:
            save(folder/"failure.json",rows)
            return 1
    save(PROOF if TIMING else ART/"LEASE_SIDE.json",
         dict(method="Serial workers. E CPU tensors for union of G1 rows on every line, then actual step preparations with pinned modules. Numeric steps include reference read, CPU readback and comparator. S2 to pytest dispatch. RSS bound sums parent and largest child. Provisional timing then sealed inner argv. No device.",
              manifest_sha256=sha(MANIFEST),lines=rows))
    return 0


if __name__=="__main__":
    raise SystemExit(proof(sys.argv[1]))
