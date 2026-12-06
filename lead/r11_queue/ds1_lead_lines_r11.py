"""Lead runner for the DS1 r11 seal (A13): a13.first (MD1 to MD5 and the MD6 append-rows line), then a13.logit (the 25 MD6 logit lines), after checking every base_ok folder holds its registered exit. Tensor GPU block gate before every line. Child output goes to one log file per line and attempt, never a pipe. Skips lines whose folder already holds exit.json."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tensor_blocks

WT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port"
MAN = os.path.join(WT, "artifacts/apa_ds1port_impl/STAGED_MANIFEST.json")
SEAL = sys.argv[1]
FORGE_LOG = "/tmp/forge-gpu-run.log"
HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "ds1_r11_lines")
MAX_TRIES = 14
PAUSE = 120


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


def run_line(k, entry):
    argv = entry["argv"]
    label = argv[argv.index("--label") + 1]
    for attempt in range(1, MAX_TRIES + 1):
        tensor_blocks.wait_for_window(k)
        offset = os.path.getsize(FORGE_LOG) if os.path.exists(FORGE_LOG) else 0
        start = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        env = dict(os.environ)
        for v in ("FORGE_GPU_DRY_RUN", "FORGE_GPU_RUN_LOG", "CUDA_VISIBLE_DEVICES"):
            env.pop(v, None)
        log = os.path.join(LOGS, f"{k}.attempt{attempt}.log")
        with open(log, "x") as fh:
            rc = subprocess.run(["timeout", "2700s", *argv], cwd=WT, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL).returncode
        rows = ran_since(offset, label)
        ran = any(r and r[0] == "ran" for r in rows)
        print(json.dumps(dict(line=k, attempt=attempt, start=start, end=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                              rc=rc, expected=entry.get("expected_live"), forge_rows=rows, ran=ran, log=log)),
              flush=True)
        if ran or rc not in (75, 76, 124):
            return rc
        out = os.path.join(WT, entry["out"])
        if os.path.exists(out):
            shutil.move(out, f"{out}.lead_notrun{attempt}")
        time.sleep(PAUSE)
    return 76


def main():
    assert hashlib.sha256(open(MAN, "rb").read()).hexdigest() == SEAL, "manifest is not the r11 seal"
    os.makedirs(LOGS, exist_ok=True)
    m = json.load(open(MAN))
    lines, groups = m["lines"], m["a13"]
    assert len(groups["first"]) == 6 and len(groups["logit"]) == 25
    bad = {k: folder_exit(lines[k]) for k in m["base_ok"] if folder_exit(lines[k]) != lines[k]["expected_live"]}
    print(json.dumps(dict(seal=SEAL, first=len(groups["first"]), logit=len(groups["logit"]),
                          base_ok_lines=len(m["base_ok"]), base_ok_failed=bad,
                          at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))), flush=True)
    if bad:
        print("STOP: a base_ok line does not hold its registered exit", flush=True)
        return
    results = {}
    for k in groups["first"] + groups["logit"]:
        done = folder_exit(lines[k])
        if done is not None:
            results[k] = done
            print(json.dumps(dict(line=k, skipped="exit.json present", exit=done)), flush=True)
            continue
        results[k] = run_line(k, lines[k])
    print("SUMMARY_R11 " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
