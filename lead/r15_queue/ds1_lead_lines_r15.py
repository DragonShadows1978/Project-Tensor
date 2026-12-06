"""Lead runner for the DS1 r15 seal (A15: B = production's installed engine, P = the promotion build): the 42 correctness lines, then the 60 speed lines, then the 360 compact-tri lines, all under the L170 quiet gate with GPU clocks read around each line; rule 5 stops at the first tri line that misses exit 0; then the owner's speed bar (sealed score(), suffix -r15), --compact-tri-null, the B band, and --compact-tri only on a valid null. P tri records are never opened before a valid null."""
import glob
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
ART = os.path.join(WT, "artifacts/apa_ds1port_impl")
MAN = os.path.join(ART, "STAGED_MANIFEST.json")
SEAL = sys.argv[1]
FORGE_LOG = "/tmp/forge-gpu-run.log"
HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "ds1_r15_lines")
SCORES = os.path.join(HERE, "ds1_r15_scores")
MAX_TRIES = 14
PAUSE = 120
FLOOR = 25 * 1000 ** 3
LOAD_MAX = 4.0
QUIET_WAIT = 15 * 60
R7 = json.load(open(os.path.join(WT, "lead/a61_r7/compact-timing.json")))


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def load1():
    return float(open("/proc/loadavg").read().split()[0])


def seats():
    out = []
    for row in subprocess.run(["pgrep", "-f", "codex-shim.sh"], capture_output=True, text=True).stdout.split():
        try:
            if os.readlink(f"/proc/{row}/cwd").startswith("/mnt/ForgeRealm/Project-Tensor"):
                out.append(f"{row} codex-shim (Tensor)")
        except OSError:
            pass
    units = subprocess.run(["systemctl", "--user", "list-units", "--state=running", "--no-legend", "--plain",
                            "*-seat*", "*-l160-*", "*-lead-*"], capture_output=True, text=True).stdout.splitlines()
    return [l for l in out if "pgrep" not in l] + [u.split()[0] for u in units if u.strip()]


def clocks():
    p = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem", "--format=csv,noheader"],
                       capture_output=True, text=True, timeout=30)
    return p.stdout.strip() if p.returncode == 0 else f"rc {p.returncode}"


def quiet_gate():
    start = time.time()
    while True:
        s, l = seats(), load1()
        if not s or time.time() - start >= QUIET_WAIT:
            return dict(quiet=not s and l <= LOAD_MAX, tensor_clear=not s, load_start=l, seats=s,
                        waited_s=round(time.time() - start))
        time.sleep(60)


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
        free = shutil.disk_usage(WT).free
        if free < FLOOR:
            print(json.dumps(dict(line=k, stop="NVMe free below floor", free=free, at=now())), flush=True)
            sys.exit(3)
        gate = quiet_gate()
        tensor_blocks.wait_for_window(k)
        offset = os.path.getsize(FORGE_LOG) if os.path.exists(FORGE_LOG) else 0
        start, clk0 = now(), clocks()
        env = dict(os.environ)
        for v in ("FORGE_GPU_DRY_RUN", "FORGE_GPU_RUN_LOG", "CUDA_VISIBLE_DEVICES"):
            env.pop(v, None)
        log = os.path.join(LOGS, f"{k}.attempt{attempt}.log")
        with open(log, "x") as fh:
            rc = subprocess.run(["timeout", "2700s", *argv], cwd=WT, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL).returncode
        rows = ran_since(offset, label)
        ran = any(r and r[0] == "ran" for r in rows)
        print(json.dumps(dict(line=k, attempt=attempt, start=start, end=now(), rc=rc, expected=entry.get("expected_live"),
                              forge_rows=rows, ran=ran, log=log, clocks_before=clk0, clocks_after=clocks(),
                              load_end=load1(), **gate)), flush=True)
        if ran or rc not in (75, 76, 124):
            return rc
        out = os.path.join(WT, entry["out"])
        if os.path.exists(out):
            shutil.move(out, f"{out}.lead_notrun{attempt}")
        time.sleep(PAUSE)
    return 76


def score(mode):
    out = os.path.join(SCORES, mode.lstrip("-"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, "-B", "scripts/apa_ds1port_score.py", os.path.join(ART, "gpu"), out, mode],
                       cwd=WT, env=env, capture_output=True, text=True)
    print(json.dumps(dict(score=mode, rc=p.returncode, out=out, stderr=p.stderr[-2000:], at=now())), flush=True)
    return p.returncode


def band(lines, labels):
    """Mean of the A1 and A2 records' ms_per_call per cell vs r7's B mean (A14.4 rule 4: 0.5x to 2.0x). Reads only B records."""
    cells = {}
    for k in labels:
        entry, model, length = lines[k]["key"].split("/")[:3]
        for f in glob.glob(os.path.join(WT, lines[k]["out"], "B-A*-compact-block.json")):
            cells.setdefault(f"{entry}/{model}/{length}", []).append(json.load(open(f))["ms_per_call"])
    rows = {c: dict(mean_ms=sum(v) / len(v), n=len(v), r7_B=R7[c]["mean_ms"]["B"], ratio=sum(v) / len(v) / R7[c]["mean_ms"]["B"])
            for c, v in cells.items()}
    ok = len(rows) == 10 and all(0.5 <= r["ratio"] <= 2.0 for r in rows.values())
    print(json.dumps(dict(band="B-A1/B-A2", ok=ok, cells=rows)), flush=True)
    return ok


CORRECTNESS = ("status", "identity", "distinct", "prefix", "recovery", "append-rows", "compact", "logit-cell",
               "logit-window", "copy", "copy-memory", "sptk8-memory")


def speed_score():
    out = os.path.join(SCORES, "speed")
    os.makedirs(out)
    code = ("import json,sys; from pathlib import Path; sys.path.insert(0,'scripts'); import apa_ds1port_score as sc; "
            "r=sc.score(Path(sys.argv[1]),suffix='-r15'); open(sys.argv[2],'x').write(json.dumps(r,indent=2)+'\\n'); "
            "sys.exit(0 if all(c['status']=='pass' for c in r.values()) else 1)")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, "-B", "-c", code, os.path.join(ART, "gpu"), os.path.join(out, "speed.json")],
                       cwd=WT, env=env, capture_output=True, text=True)
    print(json.dumps(dict(score="speed-r15", rc=p.returncode, out=out, stderr=p.stderr[-2000:], at=now())), flush=True)
    return p.returncode


def main():
    assert hashlib.sha256(open(MAN, "rb").read()).hexdigest() == SEAL, "manifest is not the r15 seal"
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs(SCORES, exist_ok=True)
    m = json.load(open(MAN))
    lines = m["lines"]
    tri = sorted(k for k in lines if k.startswith("compact-tri-"))
    corr = sorted(k for k in lines if lines[k]["step"] in CORRECTNESS and not lines[k].get("mutant"))
    speed = sorted(k for k in lines if lines[k]["step"] == "speed" and not lines[k].get("mutant"))
    assert len(tri) == 360 and len(corr) == 42 and len(speed) == 60
    assert all(lines[k]["out"].endswith("-r15") for k in tri + corr + speed)
    print(json.dumps(dict(seal=SEAL, correctness=len(corr), speed=len(speed), tri=len(tri), at=now())), flush=True)
    t0 = time.time()
    while seats():
        time.sleep(60)
    print(json.dumps(dict(start_wait_s=round(time.time() - t0), at=now())), flush=True)
    res = {}
    for k in corr + speed:
        done = folder_exit(lines[k])
        if done is not None:
            res[k] = done
            print(json.dumps(dict(line=k, skipped="exit.json present", exit=done)), flush=True)
            continue
        res[k] = run_line(k, lines[k])
    missed = {k: v for k, v in res.items() if v != lines[k].get("expected_live", 0)}
    print("PRE-TRI " + json.dumps(dict(ran=len(res), missed=missed, at=now())), flush=True)
    speed_rc = speed_score()
    for k in tri:
        done = folder_exit(lines[k])
        if done is not None:
            res[k] = done
            print(json.dumps(dict(line=k, skipped="exit.json present", exit=done)), flush=True)
            continue
        res[k] = run_line(k, lines[k])
        if res[k] != 0:
            break
    if any(res[k] != 0 for k in tri if k in res):
        print("STOP: a tri line missed exit 0 " + json.dumps({k: res[k] for k in tri if k in res and res[k] != 0}), flush=True)
        return
    if score("--compact-tri-null") != 0:
        print("STOP: a tri-null cell is invalid; P records not opened, --compact-tri not scored", flush=True)
        return
    if not band(lines, tri):
        print("STOP: B mean outside the sanity band", flush=True)
        return
    rc = score("--compact-tri")
    print("SUMMARY_R15 " + json.dumps(dict(correctness_missed=missed, speed_rc=speed_rc, null_valid=True, pb_rc=rc, at=now())), flush=True)


if __name__ == "__main__":
    main()
