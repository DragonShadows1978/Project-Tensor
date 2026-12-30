"""Execute one sealed line under lease or prepare its CPU boundary."""
# Project-Tensor ENG-DNPF1 (2026) isolated rows, exact bytes, lease and verdicts.
# F4 adds exact mixed-storage checks using ENG8-H (2026) diagnostics.
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dnpf1f4_build import ART, ROOT, TMP, check, now, save, sha, floors
from dnpf1f4_build import read
from dnpf1f4_gpu_line import GPU, preflight, sample

HOST = os.environ.get("DNPF1_HOST")=="1"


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
    from dnpf1f4_gpu_rows import compute
    folder = Path(directory)
    tc = engine(arm)
    with tc.no_grad():
        data = compute(tc,name,arm,folder,HOST)
    save(folder/(label+".json"),dict(module=sha(tc._C.__file__),host=HOST,**data))


def child(name, folder, spec, arm, label):
    cmd = ["timeout","300s","nice","-n",str(spec["nice"]),"python3","-B","-P",str(Path(__file__).resolve()),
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
    for arm in spec["builds"]:
        result[arm] = child(name,folder,spec,arm,arm)
    if name == "G4":
        from dnpf1f4_gpu_rows import check_mixed
        check_mixed(result["B"]["refusals"], result["Epp"]["refusals"], HOST)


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
        dispatch(name,folder,spec,result)
        result["status"] = "PREPARED" if HOST else "COMPLETE"
    except Exception:
        result["error"] = traceback.format_exc().replace(os.path.expanduser("~"),"$HOME")
        print(result["error"],file=sys.stderr)
    finally:
        end = sample()
        result.update(end=end,seconds=time.monotonic()-start,
                      peak_bound_bytes=1024*sum(resource.getrusage(w).ru_maxrss for w in (0,-1)))
        save(folder/"RESULT.json",result)
    return int(result["status"]=="RED")


if __name__ == "__main__":
    boundary()
    if sys.argv[1]=="worker":
        worker(*sys.argv[2:])
    else:
        raise SystemExit(main(*sys.argv[1:]))
