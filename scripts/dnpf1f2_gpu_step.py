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
from dnpf1_suite import read
from dnpf1f2_gpu_line import BASE_NAME, GPU, NAME, TMP, build, load_rows, preflight, sample

HOST = os.environ.get("DNPF1_HOST")=="1"


def boundary():
    if HOST:
        if os.environ.get("CUDA_VISIBLE_DEVICES")!="99" or list(Path("/dev").glob("nvidia*")):
            raise RuntimeError("CPU proof requires hidden, absent devices")
    elif os.environ.get("CUDA_VISIBLE_DEVICES")=="99" or subprocess.run(["forge-gpu-lease-check","--require-held"]).returncode:
        raise RuntimeError("held lease required")


# ENG-DNPF1-F1 (2026) native CPU preparation without the Python package.
def engine(arm):
    rec = build(arm)
    root = Path(rec["source"])
    if HOST:
        sys.path.insert(0, str(root / "tensor_cuda/tensor_cuda"))
        import _tensor_cuda as tc
        module = Path(tc.__file__).resolve()
        tc.set_grad_enabled(False)
    else:
        sys.path.insert(0, str(root / "tensor_cuda"))
        import tensor_cuda as tc
        module = Path(tc._C.__file__).resolve()
    if module != Path(rec["module"]) or sha(module) != rec["module_sha256"]:
        raise ValueError(f"wrong loaded module {module}")
    return tc, module


def worker(name, directory, arm, label):
    if name!=NAME or arm!="E" or label!=("prepare" if HOST else "E"):
        raise ValueError("invalid worker")
    rows = load_rows()
    folder = Path(directory)
    tc, module = engine(arm)
    if HOST:
        prepared = {}
        for c in rows.selected(BASE_NAME):
            xs = rows.draws(*c)
            args = rows.tensors(tc,xs,"cpu")
            rows.require(all(rows.same(rows.readback(x),v) for x,v in zip(args,xs)), "CPU prep")
            rows.require("CUDA tensor" in rows.refuse(tc,args), "unexpected boundary")
            prepared[rows.key(c)] = [list(x.shape) for x in args]
        data = dict(rows=prepared,refusals={})
    else:
        with tc.no_grad():
            data = rows.compute(tc,BASE_NAME,arm,folder)
    save(folder/(label+".json"),dict(module=sha(module),host=HOST,**data))


def child(name, folder, spec, arm, label):
    cmd = ["timeout",f"{spec['worker_timeout']}s","nice","-n",str(spec["nice"]),"python3","-B","-P",str(Path(__file__).resolve()),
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
    else:
        result["E"] = child(name,folder,spec,"E","E")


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
        if not HOST and os.nice(0)!=0:
            raise ValueError("nice 0 required")
        if not HOST and first["load"]>=24:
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
