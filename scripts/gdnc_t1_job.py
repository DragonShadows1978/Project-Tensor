"""Run the sealed inner argv on E3 or prepare it with absent devices."""
# ENG-GDNC-M0 (2026), lease boundary and worker identity. Local per-row terminals.
# Unverified — lead to check.
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

sys.path.insert(1,str(Path(__file__).resolve().parent))
from gdnc_t1_core import ART, E3, TMP, check, cpu_only, read, sample, save, sha
from gdnc_t1_line import GPU, preflight, quiet
from gdnc_t1_step import probe


def boundary(host):
    if host:
        cpu_only()
    elif (os.environ.get("CUDA_VISIBLE_DEVICES")=="99" or
          subprocess.run(["timeout","15","nice","-n","19","forge-gpu-lease-check","--require-held"]).returncode):
        raise RuntimeError("held lease required")


def main(name,directory):
    start = time.monotonic()
    host = os.environ.get("GDNC_T1_HOST")=="1"
    boundary(host)
    spec = preflight(name)
    out = Path(directory)
    check(out in (GPU/name,GPU/(name+"_r2")),"output mismatch")
    if host:
        folder = Path(os.environ["GDNC_T1_PROOF"]).resolve()
        check(folder.is_relative_to(TMP) and folder!=GPU,"proof folder")
        out = folder/out.name
    out.mkdir()
    module = read(ART/"P0.json")["module"]
    import tensor_cuda as tc
    so = Path(tc._C.__file__).resolve()
    check(str(so)==module["path"] and sha(so)==E3 and
          os.environ["GRM_MEASURE_ENGINE"]==str(so)+":"+E3 and
          Path(tc.__file__).resolve().parent==so.parent,"module")
    row = dict(module=sha(so),host=host,plan=spec["plan"],steps=[],weights=0,
               quiet=[float(v) for v in os.environ.get("GDNC_T1_LOAD","").split(",") if v])
    if not row["quiet"] and name!="T0" and not host:
        row["quiet"] = quiet(name)
    try:
        probe(tc,spec["plan"],host,row)
    except (RuntimeError,MemoryError) as exc:
        if host or not (isinstance(exc,MemoryError) or any(s in str(exc).lower() for s in
                        ("out of memory","memory allocation","cublas_status_alloc_failed","std::bad_alloc"))):
            raise
        row.update(terminal="allocation failure",error=repr(exc))
        try:
            row["failure_reading"] = sample(tc,row["weights"])
        except RuntimeError as sync_error:
            row["sync_error"] = str(sync_error)
            row["failure_reading"] = tc.memory_stats()
    row["peak_host_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    row["elapsed_s"] = time.monotonic()-start
    save(out/"RESULT.json",row)
    print(name,row["terminal"],flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
