"""Lead runner for TV1-M1's 23 staged GPU lines (artifacts/tv1merge/GPU_LINES.json) through scripts/tv1merge_gpu.py run, inside agreed Tensor GPU blocks, each child's output to its own log file; then the comparison command. Retries only a line that never got the lease, after moving its write-once paths aside."""
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tensor_blocks

WT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_tv1merge"
FORGE_LOG = "/tmp/forge-gpu-run.log"
LOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tv1m1_gpu_logs")


def ran_rows(offset, label):
    with open(FORGE_LOG, "rb") as f:
        f.seek(offset)
        rows = [r.split("\t") for r in f.read().decode(errors="replace").splitlines()]
    return [r[7:] for r in rows if len(r) > 8 and r[2] == label]


def env():
    return {k: v for k, v in os.environ.items() if k not in ("FORGE_GPU_DRY_RUN", "FORGE_GPU_RUN_LOG", "CUDA_VISIBLE_DEVICES")}


def main():
    os.makedirs(LOGS, exist_ok=True)
    m = json.load(open(os.path.join(WT, "artifacts/tv1merge/GPU_LINES.json")))
    results = {}
    for line in m["lines"]:
        name = line["line"]
        for attempt in range(1, 8):
            tensor_blocks.wait_for_window(name)
            offset = os.path.getsize(FORGE_LOG) if os.path.exists(FORGE_LOG) else 0
            log = os.path.join(LOGS, f"{name}.a{attempt}.log")
            start = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            with open(log, "x") as out:
                rc = subprocess.run(["timeout", "2700s", "python3", "-B", "-P", "scripts/tv1merge_gpu.py", "run", name],
                                    cwd=WT, env=env(), stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
            rows = ran_rows(offset, "tv1merge-" + name)
            ran = any(r and r[0] == "ran" for r in rows)
            print(json.dumps(dict(line=name, attempt=attempt, start=start, end=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                  rc=rc, forge_rows=rows, ran=ran, log=log)), flush=True)
            results[name] = rc
            if ran or rc not in (75, 76, 124):
                break
            for rel in line["write_once_paths"]:
                p = rel if os.path.isabs(rel) else os.path.join(WT, rel)
                if os.path.exists(p):
                    shutil.move(p, f"{p}.lead_notrun{attempt}")
            time.sleep(120)
    log = os.path.join(LOGS, "compare.log")
    with open(log, "x") as out:
        rc = subprocess.run(["timeout", "30m", "python3", "-B", "-P", "scripts/tv1merge_gpu.py", "compare"], cwd=WT,
                            env=env(), stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
    print("COMPARE rc=%d log=%s" % (rc, log), flush=True)
    print("SUMMARY_TV1M1 " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
