"""Lead runner for APA-DS1DEF's sealed GPU lines (F1 seal under f1/r2): every line in manifest order inside Tensor blocks; a timed line first runs the step script's quiet gate; a line that does not run under the lease (75/76/124 with no lease row) is retried in a fresh path; the run stops at the first line whose exit differs from its sealed expected exit; then the CPU scorers for speed, quality and the GPU suite."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tensor_blocks

WT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def"
MAN = os.path.join(WT, "artifacts/apa_ds1def_impl/f1/r2/STAGED_MANIFEST.json")
SEAL = sys.argv[1]
FORGE_LOG = "/tmp/forge-gpu-run.log"
HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "lines_f1")
MAX_TRIES = 14
PAUSE = 120
FLOOR = 25 * 1000 ** 3


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def emit(**kw):
    print(json.dumps(kw), flush=True)


def cpu_env():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH="./scripts")
    env.pop("FORGE_GPU_DRY_RUN", None)
    return env


def ran_since(offset, label):
    if not os.path.exists(FORGE_LOG):
        return []
    with open(FORGE_LOG, "rb") as f:
        f.seek(offset)
        rows = [r.split("\t") for r in f.read().decode(errors="replace").splitlines()]
    return [r[7:] for r in rows if len(r) > 8 and r[2] == label]


def folder_exit(entry):
    p = os.path.join(WT, entry["out"], "exit.json")
    return json.load(open(p))["exit"] if os.path.exists(p) else None


def quiet(k):
    log = os.path.join(LOGS, f"{k}.quiet.log")
    with open(log, "a") as fh:
        rc = subprocess.run(["timeout", "1200s", sys.executable, "-B", "-P", "scripts/apa_ds1def_step.py", "quiet", k],
                            cwd=WT, env=cpu_env(), stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
    return rc


def run_line(k, entry):
    argv = entry["argv"]
    label = argv[argv.index("--label") + 1]
    for attempt in range(1, MAX_TRIES + 1):
        tensor_blocks.wait_for_window(k)
        free = shutil.disk_usage(WT).free
        if free < FLOOR:
            emit(line=k, stop="NVMe free below floor", free=free, at=now())
            sys.exit(3)
        if entry["step"] in ("speed", "cost"):
            qrc = quiet(k)
            if qrc != 0:
                emit(line=k, stop="quiet gate script failed", rc=qrc, at=now())
                sys.exit(4)
            tensor_blocks.wait_for_window(k)
        offset = os.path.getsize(FORGE_LOG) if os.path.exists(FORGE_LOG) else 0
        start = now()
        env = dict(os.environ)
        for v in ("FORGE_GPU_DRY_RUN", "FORGE_GPU_RUN_LOG"):
            env.pop(v, None)
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["PYTHONPATH"] = "./scripts"
        log = os.path.join(LOGS, f"{k}.attempt{attempt}.log")
        with open(log, "x") as fh:
            rc = subprocess.run(["timeout", "2700s", *argv], cwd=WT, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL).returncode
        rows = ran_since(offset, label)
        ran = any(r and r[0] == "ran" for r in rows)
        emit(line=k, attempt=attempt, start=start, end=now(), rc=rc, expected=entry.get("expected_live"),
             folder_exit=folder_exit(entry), forge_rows=rows, ran=ran, log=log)
        if ran or rc not in (75, 76, 124):
            return rc
        out = os.path.join(WT, entry["out"])
        if os.path.exists(out):
            shutil.move(out, f"{out}.lead_notrun{attempt}")
        time.sleep(PAUSE)
    return 76


def cpu_score(action):
    log = os.path.join(LOGS, f"score-{action}.log")
    with open(log, "x") as fh:
        rc = subprocess.run(["timeout", "1800s", sys.executable, "-B", "-P", "scripts/apa_ds1def_cpu.py", action],
                            cwd=WT, env=cpu_env(), stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
    emit(score=action, rc=rc, log=log, at=now())
    return rc


def main():
    assert hashlib.sha256(open(MAN, "rb").read()).hexdigest() == SEAL, "manifest is not the registered seal"
    os.makedirs(LOGS, exist_ok=True)
    lines = json.load(open(MAN))["lines"]
    assert len(lines) == 673
    emit(seal=SEAL, lines=len(lines), at=now())
    res = {}
    for k, entry in lines.items():
        done = folder_exit(entry)
        if done is not None:
            res[k] = done
            emit(line=k, skipped="exit.json present", exit=done)
        else:
            res[k] = run_line(k, entry)
        if res[k] != entry.get("expected_live", 0):
            emit(stop="line exit differs from its sealed expected exit", line=k, exit=res[k],
                 expected=entry.get("expected_live", 0), at=now())
            print("SUMMARY_DS1DEF " + json.dumps(dict(stopped_at=k, ran=len(res), at=now())), flush=True)
            return 1
    scores = {a: cpu_score(a) for a in ("speed", "quality", "gpu-suite")}
    print("SUMMARY_DS1DEF " + json.dumps(dict(ran=len(res), all_expected=True, scores=scores, at=now())), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
