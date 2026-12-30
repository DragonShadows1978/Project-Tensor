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
from dnpf1_build import ROOT, save, sha
from dnpf1_suite import read, comparisons, run
from dnpf1f1_gpu_line import GPU, TMP, build, tree, preflight, sample

HOST = os.environ.get("DNPF1_HOST")=="1"


def boundary():
    if HOST:
        if os.environ.get("CUDA_VISIBLE_DEVICES")!="99" or list(Path("/dev").glob("nvidia*")):
            raise RuntimeError("CPU proof requires hidden, absent devices")
    elif os.environ.get("CUDA_VISIBLE_DEVICES")=="99" or subprocess.run(["forge-gpu-lease-check","--require-held"]).returncode:
        raise RuntimeError("held lease required")


# ENG-DNPF1 (2026) pinned workers. Local CPU preparation via native extension.
def engine(arm,root=None):
    rec = build(arm)
    root = root or Path(rec["source"])
    if HOST:
        sys.path.insert(0,str(root/"tensor_cuda/tensor_cuda"))
        import _tensor_cuda as tc
        module = Path(tc.__file__).resolve()
        if module != root/rec["module_rel"] or sha(module)!=rec["module_sha256"]:
            raise ValueError(f"wrong loaded module {module}")
        tc.set_grad_enabled(False)
        return tc
    sys.path.insert(0, str(root / "tensor_cuda"))
    import tensor_cuda as tc
    module = Path(tc._C.__file__).resolve()
    if module != root / rec["module_rel"] or sha(module) != rec["module_sha256"]:
        raise ValueError(f"wrong loaded module {module}")
    return tc


def worker(name, directory, arm, label):
    from dnpf1f1_gpu_rows import compute
    folder = Path(directory)
    if HOST and label in ("B","E"):
        root = tree(arm)
        tc = engine(arm,root)
        os.chdir(root)
        import pytest
        paths = preflight(name)["files"][arm]
        args = ["-q","-p","no:cacheprovider","--rootdir="+str(root),"--basetemp="+str(folder/arm/"base"),
                "--continue-on-collection-errors","--disable-warnings","--tb=line",
                "--junitxml="+str(folder/arm/"suite.xml"),*paths]
        data = dict(args=args,root=str(root),pytest=pytest.__version__)
    else:
        tc = engine(arm)
        if HOST:
            data = compute(tc,name,arm,folder,True)
        else:
            with tc.no_grad():
                data = compute(tc,name,arm,folder)
    module = tc.__file__ if HOST else tc._C.__file__
    save(folder/(label+".json"),dict(module=sha(module),host=HOST,**data))


def child(name, folder, spec, arm, label):
    cmd = ["timeout","295s","nice","-n",str(spec["nice"]),"python3","-B","-P",str(Path(__file__).resolve()),
           "worker",name,str(folder),arm,label]
    env = dict(os.environ,TMPDIR=str(folder),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run(cmd,env=env,cwd=ROOT,capture_output=True,text=True,errors="replace")
    log = folder/(label+".log")
    log.write_text(p.stdout+p.stderr)
    if p.returncode:
        raise RuntimeError(f"{label} exit {p.returncode} {p.stderr[-800:]}")
    data = read(folder/(label+".json"))
    if data["module"]!=spec["module_sha256"][arm] or data["host"]!=HOST:
        raise ValueError(label)
    data["markers"] = [s for s in p.stderr.splitlines() if s.startswith("DNPF1_MUTANT_LINE ")]
    data["cmd"] = cmd
    return data


def dispatch(name, folder, spec, result):
    if HOST:
        result["geometry"] = child(name,folder,spec,"E","prepare")
    if name.startswith("S2"):
        reports = []
        for arm in "BE":
            root = tree(arm)
            paths = spec["files"][arm]
            if HOST:
                prepared = child(name,folder,spec,arm,arm)
                if prepared["root"]!=str(root) or prepared["args"][-len(paths):]!=paths:
                    raise ValueError("S2 dispatch mismatch")
                reports.append(prepared)
            else:
                reports.append(run(arm+"g",folder/arm,paths,True))
        result["suites"] = reports
        if not HOST:
            result["comparison"] = comparisons(*reports,folder,gpu=True)
        return
    for arm in spec["builds"]:
        if HOST and arm=="E":
            continue
        result[arm] = child(name,folder,spec,arm,arm)
    if not HOST:
        from dnpf1f1_gpu_verdict import evaluate
        evaluate(result)


def main(name, directory):
    start = time.monotonic()
    first = sample()
    spec = preflight(name)
    if Path(directory) not in (GPU/name,GPU/(name+"_r2")) or os.environ.get("DNPF1_MUTANT"):
        raise ValueError("invalid output or mutation")
    folder = Path(os.environ["DNPF1_PROOF"]) / name if HOST else Path(directory)
    if not folder.resolve().is_relative_to(TMP):
        raise ValueError("output outside scratch")
    folder.mkdir(parents=True)
    result = dict(line=name,host=HOST,modules=spec["module_sha256"],start=first,nice=os.nice(0),status="RED")
    try:
        if not HOST and name.startswith(("P5","S2")) and os.nice(0)!=0:
            raise ValueError("nice 0 required")
        if not HOST and name.startswith("P5") and first["load"]>=24:
            raise ValueError("load >= 24")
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
