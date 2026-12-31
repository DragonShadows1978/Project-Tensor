"""Execute one sealed line under lease or prepare its CPU boundary."""
# Project-Tensor CARRY-I1 (2026) isolated workers. Mutation testing (1978).
# Local lease-side CPU preparation, markers and pinned rows. Unverified — lead to check.
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gdnc_b1f3_build import ART, ROOT, TMP, check, now, save, sha, floors
from gdnc_b1f3_suite import read, checked_tree, comparisons, run
from gdnc_b1f3_gpu_line import GPU, preflight, sample

HOST = os.environ.get("GDNC_HOST")=="1"


def boundary():
    if HOST:
        if os.environ.get("CUDA_VISIBLE_DEVICES")!="99" or list(Path("/dev").glob("nvidia*")):
            raise RuntimeError("CPU proof requires hidden, absent devices")
    elif os.environ.get("CUDA_VISIBLE_DEVICES")=="99" or subprocess.run(["forge-gpu-lease-check","--require-held"]).returncode:
        raise RuntimeError("held lease required")


def engine(arm):
    rec = check(arm)
    root = Path(rec["source"])
    sys.path.insert(0, str(root / "tensor_cuda"))
    import tensor_cuda as tc
    module = Path(tc._C.__file__).resolve()
    if module != root / rec["module_rel"] or sha(module) != rec["module_sha256"]:
        raise ValueError(f"wrong loaded module {module}")
    return tc


def worker(name, directory, arm, label):
    from gdnc_b1f3_gpu_rows import compute, FAULTS
    folder = Path(directory)
    fault = label if label in FAULTS else None
    if fault:
        if arm!="M3" or name!="M":
            raise ValueError(label)
        os.environ["GDNC_MUTANT"] = fault
    tc = engine(arm)
    data = compute(tc,"prepare" if label=="prepare" else name,arm,folder,HOST,fault)
    save(folder/(label+".json"),dict(module=sha(tc._C.__file__),host=HOST,**data))


def child(name, folder, spec, arm, label):
    cmd = ["timeout",str(spec["timeout"]-2)+"s","nice","-n",str(spec["nice"]),"python3","-B","-P",str(Path(__file__).resolve()),
           "worker",name,str(folder),arm,label]
    env = dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run(cmd,env=env,cwd=ROOT,capture_output=True,text=True,errors="replace")
    log = folder/(label+".log")
    log.write_text(p.stdout+p.stderr)
    if p.returncode:
        raise RuntimeError(f"{label} exit {p.returncode} {p.stderr[-800:]}")
    data = read(folder/(label+".json"))
    if data["module"]!=check(arm)["module_sha256"] or data["host"]!=HOST:
        raise ValueError(label)
    data["markers"] = [s for s in p.stderr.splitlines() if s.startswith("GDNC_MUTANT_LINE ")]
    data["cmd"] = cmd
    return data


def dispatch(name, folder, spec, result):
    from gdnc_b1f3_gpu_rows import FAULTS
    if HOST:
        result["geometry"] = child(name,folder,spec,"E3","prepare")
    if name.startswith("S2"):
        paths=spec["files"]["E3"]
        rec=run("E3g",folder/"E3",paths,True)
        if HOST:
            prepared=read(folder/"E3"/"dispatch.json")
            if rec["pytest_exit"] or prepared["args"][-len(paths):]!=paths:
                raise ValueError("S2 dispatch mismatch")
            result["suite"]=prepared
        else:
            result["suite"]=rec
            result["retries"]={}
            for i,(k,state) in enumerate(rec["outcomes"].items()):
                if state in ("failed","error"):
                    attempts=result["retries"][k]=[]
                    for j in range(3):
                        retry=run("E3g",folder/f"retry_{i}_{j}",[k],True)
                        attempts.append(retry)
                        if retry["complete"] and retry["outcomes"]=={k:"passed"}:
                            break
        return
    for arm in spec["builds"]:
        result[arm] = child(name,folder,spec,arm,arm)
    if name=="M":
        if not HOST:
            from gdnc_b1f3_gpu_verdict import control,live
            live("G12_128")
            live("G12_64")
            control(result)
        for fault in FAULTS:
            result[fault]=child(name,folder,spec,"M3",fault)


def main(name, directory):
    start = time.monotonic()
    first = sample()
    spec = preflight(name)
    if Path(directory) not in (GPU/name,GPU/(name+"_r2")) or os.environ.get("GDNC_MUTANT"):
        raise ValueError("invalid output or mutation")
    folder = Path(os.environ["GDNC_PROOF"]) / name if HOST else Path(directory)
    if not folder.resolve().is_relative_to(TMP):
        raise ValueError("output outside scratch")
    folder.mkdir(parents=True)
    result = dict(line=name,host=HOST,modules=spec["module_sha256"],start=first,nice=os.nice(0),status="RED")
    try:
        if not HOST and name.startswith(("P5","S2")) and os.nice(0)!=0:
            raise ValueError("nice 0 required")
        if not HOST and name.startswith("P5") and first["load"]>=18:
            result["timing"]="not timed"
        else:
            dispatch(name,folder,spec,result)
        result["status"] = "PREPARED" if HOST else "COMPLETE"
    except Exception:
        result["error"] = traceback.format_exc().replace(os.path.expanduser("~"),"$HOME")
        print(result["error"],file=sys.stderr)
    finally:
        end = sample()
        result.update(end=end,quiet=first["quiet"] and end["quiet"],seconds=time.monotonic()-start,
                      peak_bound_bytes=1024*sum(resource.getrusage(w).ru_maxrss for w in (0,-1)))
        save(folder/"RESULT.json",result)
    return int(result["status"]=="RED")


if __name__ == "__main__":
    boundary()
    if sys.argv[1]=="worker":
        worker(*sys.argv[2:])
    else:
        raise SystemExit(main(*sys.argv[1:]))
