"""Lead runner for the DS1 r9 seal (A11). The four a11.first probes, then the sealed A11.4 rule (ds1_a114_rule); only on G_ACTS: a11.next (32K copy and speed), a11.remaining, then a11.mutants if every base_ok folder holds its registered exit. Speed lines wait until every given PID has exited (quiet CPU). Tensor GPU block gate before every line. Child output goes to one log file per line and attempt, never a pipe. Skips lines whose folder already holds exit.json."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tensor_blocks
import ds1_a114_rule

WT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1port"
MAN = os.path.join(WT, "artifacts/apa_ds1port_impl/STAGED_MANIFEST.json")
SEAL = "ff68cfdbf3996f3c6c4c227269664034bfa18bfb16c6a1ec5c15416aa3d6609b"
FORGE_LOG = "/tmp/forge-gpu-run.log"
HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "ds1_r9_lines")
TIMED = {"speed", "compact-timing"}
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


def run(k, entry, results):
    done = folder_exit(entry)
    if done is not None:
        results[k] = done
        print(json.dumps(dict(line=k, skipped="exit.json present", exit=done)), flush=True)
        return
    results[k] = run_line(k, entry)


def wait_quiet(quiet):
    while any(os.path.exists(f"/proc/{p}") for p in quiet):
        time.sleep(30)


def main():
    quiet = [int(p) for p in sys.argv[1:]]
    assert hashlib.sha256(open(MAN, "rb").read()).hexdigest() == SEAL, "manifest is not the r9 seal"
    os.makedirs(LOGS, exist_ok=True)
    m = json.load(open(MAN))
    lines, groups = m["lines"], m["a11"]
    print(json.dumps(dict(seal=SEAL, groups={g: len(groups[g]) for g in ("first", "next", "remaining", "mutants")},
                          quiet=quiet, at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))), flush=True)
    results = {}
    for k in groups["first"]:
        run(k, lines[k], results)
    verdict = ds1_a114_rule.evaluate(m)
    with open(os.path.join(HERE, "a114_verdict.json"), "x") as f:
        json.dump(verdict, f, indent=1)
    for row in verdict["rows"]:
        print(json.dumps({k: v for k, v in row.items() if k != "failure"}), flush=True)
    print("A11.4 verdict: " + verdict["verdict"], flush=True)
    if verdict["verdict"] != "G_ACTS":
        print("STOP before the 32K lines (A11.4)", flush=True)
        return
    for group in ("next", "remaining"):
        untimed = [k for k in groups[group] if lines[k]["step"] not in TIMED]
        timed = [k for k in groups[group] if lines[k]["step"] in TIMED]
        for k in untimed:
            run(k, lines[k], results)
        wait_quiet(quiet)
        for k in timed:
            run(k, lines[k], results)
    left = [k for k, v in lines.items() if not v.get("not_runnable") and not v.get("mutant") and folder_exit(v) is None]
    for k in left:
        run(k, lines[k], results)
    bad = {k: folder_exit(lines[k]) for k in m["base_ok"] if folder_exit(lines[k]) != lines[k]["expected_live"]}
    print(json.dumps(dict(base_ok_lines=len(m["base_ok"]), base_ok_failed=bad, unscheduled_run=left)), flush=True)
    if not bad:
        for k in groups["mutants"]:
            run(k, lines[k], results)
    else:
        print("SKIP mutants: a base_ok line did not give its registered exit", flush=True)
    print("SUMMARY_R9 " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
