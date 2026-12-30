"""Run sealed inner argv with host storage, then verify preparation and coverage."""
# Project-Tensor ENG-DNPF1 (2026) proof dispatch and RSS bound. Local per-arm coverage.
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dnpf1f4_build import ART, ROOT, TMP, save, now, sha, read, floors
from dnpf1f4_gpu_line import MANIFEST, preflight
from dnpf1f4_gpu_rows import selected, key, invalid, expected, mixed_expected, SHAPES


def proof(label):
    folder = TMP / label
    folder.mkdir()
    env = dict(os.environ,DNPF1_HOST="1",DNPF1_PROOF=str(folder),OPENBLAS_NUM_THREADS="1")
    assert env["CUDA_VISIBLE_DEVICES"]=="99" and not list(Path("/dev").glob("nvidia*"))
    rows,lease = {},{}
    for name in read(MANIFEST)["order"]:
        floors("proof "+name)
        spec = preflight(name)
        cmd = spec["argv"][spec["argv"].index("--")+1:]
        log = folder/(name+".log")
        start = time.monotonic()
        with log.open("x") as stream:
            job = subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        elapsed = time.monotonic()-start
        path = folder/name/"RESULT.json"
        result = read(path) if path.exists() else {}
        geometry = {arm:list(result.get(arm,{}).get("rows",{})) for arm in spec["builds"]}
        messages = result.get("Epp",{}).get("refusals")
        want = {label:expected(label,i,True) for label,i,_ in invalid()} if name=="G3" else {}
        if name=="G4":
            want = mixed_expected("Epp", True)
        count = sum(map(len, want.values())) if name=="G4" else len(want) if want else len(selected(name))
        peak = result.get("peak_bound_bytes")
        prepared = (job.returncode==0 and result.get("host") and result.get("status")=="PREPARED" and
                    result["modules"]==spec["module_sha256"] and messages==want and
                    (name!="G4" or result["B"]["refusals"]==mixed_expected("B", True)) and
                    all(ids==[key(c) for c in selected(name)] for ids in geometry.values()))
        ok = prepared and peak<4_000_000_000 and elapsed*3<=spec["min"]
        rows[name] = dict(seconds=elapsed,triple=3*elapsed,minimum=spec["min"],peak_bound_bytes=peak,
                          rows=geometry,count=count,refusals=messages,
                          verdict="PASS" if ok else "RED")
        lease[name] = dict(inner_argv=cmd,exit=job.returncode,time=now(),nodes=[],visibility="99",result=str(path),
                           sha256=sha(path) if path.exists() else None,log=str(log),status=result.get("status"),
                           verdict="PASS" if prepared else "RED")
        print(name,job.returncode,round(elapsed,3),peak,rows[name]["count"],rows[name]["verdict"],flush=True)
    save(ART/"LEASE_SIDE.json",dict(method="Sealed inner argv. CPU branch redirects output to proof scratch. No lease or device.",lines=lease))
    save(ART/"HOST_PROOF.json",dict(method="Host storage only, real pinned modules. Mixed host rows use all CPU storage here. Peak bound sums parent and largest serial child RSS. No device time inferred.",shapes=SHAPES,lines=rows))
    return int(any(r["verdict"]!="PASS" for r in rows.values()))


if __name__ == "__main__":
    raise SystemExit(proof(sys.argv[1]))
