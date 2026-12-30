"""Run the sealed CPU boundaries and record L79 budgets."""
# CARRY-I1 and ENG-DNPF1 (2026), sealed argv and serial RSS bound.
# Local F1 memory and scratch floors. Unverified — lead to check L79.
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dnpf1_build import ROOT, save, now, sha
from dnpf1f1_gpu_line import MANIFEST, preflight, ART, TMP
from dnpf1f1_gpu_rows import cases, selected, key
from dnpf1_suite import read


def floors(name,folder):
    for tick in range(11):
        disk = subprocess.check_output(["df","-h",str(TMP.parent)],text=True)
        available = next(int(s.split()[1]) for s in Path("/proc/meminfo").read_text().splitlines()
                         if s.startswith("MemAvailable:"))
        free = shutil.disk_usage(TMP).free
        rec = dict(df=disk,mem_available_KiB=available,free_bytes=free,time=now(),tick=tick)
        save(folder/f"{name}_floor_{tick}.json",rec)
        if available>=12*1024**2 and free>=5*1024**3:
            return rec
        if tick<10:
            time.sleep(60)
    raise SystemExit(f"STOP floor miss {rec}")


def proof(label):
    folder = TMP / label
    if not folder.resolve().is_relative_to(TMP) or os.environ.get("CUDA_VISIBLE_DEVICES")!="99":
        raise ValueError("CPU scratch only")
    folder.mkdir()
    env = dict(os.environ,DNPF1_HOST="1",DNPF1_PROOF=str(folder),OPENBLAS_NUM_THREADS="1")
    rows,lease = {},{}
    for name in read(MANIFEST)["order"]:
        spec = preflight(name)
        cmd = spec["argv"][spec["argv"].index("--")+1:]
        log = folder/(name+".log")
        floor = floors(name,folder)
        if list(Path("/dev").glob("nvidia*")):
            raise RuntimeError("device nodes present")
        start = time.monotonic()
        with log.open("x") as stream:
            job = subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        elapsed = time.monotonic()-start
        path = folder/name/"RESULT.json"
        result = read(path) if path.exists() else {}
        geometry = result.get("geometry",{}).get("rows",{})
        todo = selected(name) if name=="P4F" else cases()
        peak = result.get("peak_bound_bytes")
        suites = result.get("suites",[])
        targets = {a:r["args"][-5:] for a,r in zip("BE",suites)}
        prepared = (job.returncode==0 and result.get("host") and result.get("status")=="PREPARED" and
                    list(geometry)==[key(c) for c in todo] and targets==spec.get("files",{}) and
                    result["modules"]==spec["module_sha256"] and result["nice"]==19)
        ok = prepared and peak<4_000_000_000 and elapsed*3<=spec["min"]
        rows[name] = dict(seconds=elapsed,triple=3*elapsed,minimum=spec["min"],peak_bound_bytes=peak,
                          floors=floor,rows=dict(geometry=list(geometry)),count=len(geometry),targets=targets,
                          verdict="PASS" if ok else "RED")
        lease[name] = dict(inner_argv=cmd,exit=job.returncode,time=now(),nodes=[],visibility="99",result=str(path),
                           sha256=sha(path) if path.exists() else None,log=str(log),status=result.get("status"),
                           verdict="PASS" if prepared else "RED")
        print(name,job.returncode,elapsed,peak,rows[name]["verdict"],flush=True)
    save(ART/"LEASE_SIDE.json",dict(method="Sealed inner argv, CPU branch, proof scratch. No lease or device.",lines=lease))
    save(ART/"HOST_PROOF.json",dict(method="Wall time includes native E CPU tensors and workers. P4F includes FP64 reference and paired tensors. S2 prepares both pinned archive extensions, pytest and ordered arguments up to dispatch. Package sources and live suite execution reserved for lead. Peak bound sums parent and largest serial child RSS. No device time inferred.",lines=rows))
    return int(any(r["verdict"]!="PASS" for r in rows.values()))


if __name__ == "__main__":
    raise SystemExit(proof(sys.argv[1]))
