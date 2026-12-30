"""Exercise each sealed inner command with absent device nodes and CPU storage."""
# Project-Tensor CARRY-I1 (2026) lease-side argv, local host boundary and L79 accounting.
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dnpf1_build import ART, ROOT, TMP, save, now, sha
from dnpf1_gpu_line import MANIFEST, preflight
from dnpf1_gpu_rows import cases, key, FAULTS
from dnpf1_suite import read


def proof(label):
    folder = TMP / label
    folder.mkdir()
    env = dict(os.environ,DNPF1_HOST="1",DNPF1_PROOF=str(folder),OPENBLAS_NUM_THREADS="1")
    assert env["CUDA_VISIBLE_DEVICES"]=="99" and not list(Path("/dev").glob("nvidia*"))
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
        sections = ["geometry"]
        if name=="M":
            sections.extend(["M",*FAULTS])
        if name=="P2":
            sections.append("B")
        geometry = {section:list(result.get(section,{}).get("rows",{})) for section in sections}
        peak = result.get("peak_bound_bytes")
        prepared = (job.returncode==0 and result.get("host") and result.get("status")=="PREPARED" and
                    all(ids==[key(c) for c in cases()] for ids in geometry.values()))
        ok = prepared and peak<4_000_000_000 and elapsed*3<=spec["min"]
        rows[name] = dict(seconds=elapsed,triple=3*elapsed,minimum=spec["min"],peak_bound_bytes=peak,
                          rows=geometry,refusals=result.get("geometry",{}).get("refusals"),
                          verdict="PASS" if ok else "RED")
        lease[name] = dict(inner_argv=cmd,exit=job.returncode,time=now(),nodes=[],visibility="99",result=str(path),
                           sha256=sha(path) if path.exists() else None,log=str(log),status=result.get("status"),
                           verdict="PASS" if prepared else "RED")
        print(name,job.returncode,round(elapsed,3),peak,rows[name]["verdict"],flush=True)
        if not prepared:
            print(log.read_text()[-1000:])
    save(ART/"LEASE_SIDE.json",dict(method="Sealed inner argv, CPU-only branch, output redirected to proof scratch. No lease or device.",lines=lease))
    save(ART/"HOST_PROOF.json",dict(method="Wall clock includes worker startup and E CPU tensors for all P1 geometries per line. P4 includes FP64. S2 validates exports and targets up to suite dispatch. Peak bound sums parent and largest serial child RSS. No device time inferred.",lines=rows))
    return int(any(r["verdict"]!="PASS" for r in rows.values()))


if __name__ == "__main__":
    raise SystemExit(proof(sys.argv[1]))
