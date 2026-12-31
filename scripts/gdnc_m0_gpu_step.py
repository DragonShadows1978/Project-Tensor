"""Run one sealed GPU job or its device-absent preparation."""
# ENG-DNPF1 (2026) isolated workers, NVIDIA CUDA 11.2 (2020) pool attributes.
# Local lease-side preparation and phased readings. Unverified — lead to check.
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gdnc_m0_build import ROOT, TMP, check, save, sha
from gdnc_m0_suite import read, run
from gdnc_m0_gpu_line import GPU, preflight, sample

HOST = os.environ.get("GDNC_M0_HOST")=="1"
MIB = 2**20


def boundary():
    if HOST:
        if os.environ.get("CUDA_VISIBLE_DEVICES")!="99" or list(Path("/dev").glob("nvidia*")):
            raise RuntimeError("CPU proof requires hidden, absent devices")
    elif os.environ.get("CUDA_VISIBLE_DEVICES")=="99" or subprocess.run(["forge-gpu-lease-check","--require-held"]).returncode:
        raise RuntimeError("held lease required")


def calibration(tc):
    from gdnc_m0_core import sample
    if HOST:
        return dict(terminal="prepared 64 MiB tc.empty",bytes=64*MIB)
    tc.set_alloc_pooling(True)
    tc.reset_memory_high()
    before = sample(tc)
    tensor = tc.empty(64*MIB,dtype="uint8")
    allocated = sample(tc)
    del tensor
    dropped = sample(tc)
    tc.reset_memory_high()
    reset = sample(tc)
    return dict(terminal="reset",before=before,allocated=allocated,dropped=dropped,reset=reset)


def worker(name,directory,label):
    rec = check("E")
    import tensor_cuda as tc
    from gdnc_m0_core import used
    from gdnc_m0_gpu_line import MANIFEST
    spec = read(MANIFEST)["lines"][name]
    module = Path(tc._C.__file__).resolve()
    if str(module)!=rec["module"] or sha(module)!=spec["module_sha256"]["E"]:
        raise ValueError(module)
    out = Path(directory)/(label+".json")
    first = None if HOST else tc.memory_stats()
    if first is not None:
        first["residual"] = used(first)-first["pool_reserved_current"]
    row = dict(module=sha(module),host=HOST,first=first)
    if first and used(first)>1_500_000_000:
        save(out,dict(row,terminal="G0 dirty"))
        return 3
    if name=="L1":
        data = calibration(tc)
    elif name=="L2":
        from gdnc_m0_core import probe
        data = probe(tc,spec["cases"][int(label)],HOST)
    else:
        from gdnc_m0_layer import probe
        data = probe(tc,spec["package"],HOST)
    save(out,dict(row,**data))
    return 0


def child(name,folder,spec,label):
    # ENG-GDNC-M0 (2026) five-second worker gap, F1 line-specific. Unverified — lead to check.
    cmd = ["timeout",str(spec["timeout"]-5)+"s","nice","-n",str(spec["nice"]),"python3","-B","-P",str(Path(__file__).resolve()),
           "worker",name,str(folder),label]
    rec = check("E")
    env = dict(os.environ,TMPDIR=str(folder),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",GRM_PREFILL_OP="on",
               PYTHONPATH=str(Path(rec["source"])/"tensor_cuda"),
               GRM_MEASURE_ENGINE=rec["module"]+":"+rec["module_sha256"])
    p = subprocess.run(cmd,env=env,cwd=ROOT,capture_output=True,text=True,errors="replace")
    log = folder/(label+".log")
    log.write_text((p.stdout+p.stderr).replace(os.path.expanduser("~"),"$HOME"))
    if p.returncode not in (0,3):
        raise RuntimeError(f"{label} exit {p.returncode} {p.stderr[-800:]}")
    data = read(folder/(label+".json"))
    if data["module"]!=spec["module_sha256"]["E"] or data["host"]!=HOST:
        raise ValueError(label)
    return dict(data,cmd=cmd,exit=p.returncode)


def suite(folder,files):
    rep = run("Eg",folder/"S2",files,True)
    if HOST:
        prepared = read(folder/"S2/dispatch.json")
        if rep["pytest_exit"] or prepared["args"][-len(files):]!=files:
            raise ValueError("S2 dispatch mismatch")
        return prepared
    rep["retries"] = {}
    remaining = []
    for idx,(key,outcome) in enumerate(rep["outcomes"].items()):
        if outcome not in ("failed","error"):
            continue
        retry = rep["retries"][key] = []
        for attempt in range(3):
            r = run("Eg",folder/f"retry_{idx}_{attempt}",[key],True)
            retry.append(r)
            if r["complete"] and r["outcomes"]=={key:"passed"}:
                break
        else:
            remaining.append(key)
    rep["unresolved"] = remaining
    return rep


def main(name,directory):
    start = time.monotonic()
    spec = preflight(name)
    if Path(directory) not in (GPU/name,GPU/(name+"_r2")):
        raise ValueError(directory)
    folder = Path(os.environ["GDNC_M0_PROOF"])/name if HOST else Path(directory)
    if not folder.resolve().is_relative_to(TMP):
        raise ValueError("output outside scratch")
    folder.mkdir(parents=True)
    result = dict(line=name,host=HOST,modules=spec["module_sha256"],start=sample(),nice=os.nice(0),
                  status="RED",workers=[])
    try:
        if not HOST and name=="L1" and os.nice(0)!=0:
            raise ValueError("nice 0 required")
        labels = ["G_R1"] if name=="L1" else ([str(i) for i in range(24)] if name=="L2" else ["BC"])
        for label in labels:
            row = child(name,folder,spec,label)
            result["workers"].append(row)
            if row["exit"]==3:
                result["status"]="G0 dirty"
                return 3
        if name=="L1":
            rep = result["S2"] = suite(folder,spec["files"]["E"])
            if not HOST and (not rep["complete"] or rep["unresolved"]):
                return 1
        result["status"] = "PREPARED" if HOST else "COMPLETE"
        return 0
    except Exception:
        result["error"] = traceback.format_exc().replace(os.path.expanduser("~"),"$HOME")
        print(result["error"],file=sys.stderr)
        return 1
    finally:
        result.update(end=sample(),seconds=time.monotonic()-start,
                      peak_bound_bytes=1024*sum(resource.getrusage(w).ru_maxrss for w in (0,-1)))
        save(folder/"RESULT.json",result)


if __name__ == "__main__":
    boundary()
    if sys.argv[1]=="worker":
        raise SystemExit(worker(*sys.argv[2:]))
    raise SystemExit(main(*sys.argv[1:]))
