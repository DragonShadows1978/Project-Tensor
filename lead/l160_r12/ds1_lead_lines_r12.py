"""Lead runner for the DS1 r12 seal (A14.4): the 120 compact-null lines, then the scorer's --compact-null; only if every null cell is valid and inside the sanity band, the 120 compact-timing P/B lines and --compact. Tensor GPU block gate before every line; child output to one log per line and attempt; skips lines whose folder holds exit.json."""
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
LOGS = os.path.join(HERE, "ds1_r12_lines")
SCORES = os.path.join(HERE, "ds1_r12_scores")
MAX_TRIES = 14
PAUSE = 120
FLOOR = 25 * 1000 ** 3
R7 = json.load(open(os.path.join(WT, "lead/a61_r7/compact-timing.json")))


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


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
            print(json.dumps(dict(line=k, stop="NVMe free below floor", free=free, floor=FLOOR, at=now())), flush=True)
            sys.exit(3)
        offset = os.path.getsize(FORGE_LOG) if os.path.exists(FORGE_LOG) else 0
        start = now()
        env = dict(os.environ)
        for v in ("FORGE_GPU_DRY_RUN", "FORGE_GPU_RUN_LOG", "CUDA_VISIBLE_DEVICES"):
            env.pop(v, None)
        log = os.path.join(LOGS, f"{k}.attempt{attempt}.log")
        with open(log, "x") as fh:
            rc = subprocess.run(["timeout", "2700s", *argv], cwd=WT, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL).returncode
        rows = ran_since(offset, label)
        ran = any(r and r[0] == "ran" for r in rows)
        print(json.dumps(dict(line=k, attempt=attempt, start=start, end=now(), rc=rc,
                              expected=entry.get("expected_live"), forge_rows=rows, ran=ran, log=log)), flush=True)
        if ran or rc not in (75, 76, 124):
            return rc
        out = os.path.join(WT, entry["out"])
        if os.path.exists(out):
            shutil.move(out, f"{out}.lead_notrun{attempt}")
        time.sleep(PAUSE)
    return 76


def run_group(lines, labels):
    results = {}
    for k in labels:
        done = folder_exit(lines[k])
        if done is not None:
            results[k] = done
            print(json.dumps(dict(line=k, skipped="exit.json present", exit=done)), flush=True)
            continue
        results[k] = run_line(k, lines[k])
    return results


def score(mode):
    out = os.path.join(SCORES, mode.lstrip("-"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([sys.executable, "-B", "scripts/apa_ds1port_score.py", os.path.join(ART, "gpu"), out, mode],
                       cwd=WT, env=env, capture_output=True, text=True)
    print(json.dumps(dict(score=mode, rc=p.returncode, out=out, stderr=p.stderr[-2000:], at=now())), flush=True)
    return p.returncode


def band(lines, labels, pattern):
    """B per-call mean per cell from the block records vs r7's B mean (A14.4 rule 4: within 0.5x to 2.0x)."""
    cells = {}
    for k in labels:
        entry, model, length = lines[k]["key"].split("/")[:3]
        for f in glob.glob(os.path.join(WT, lines[k]["out"], pattern)):
            cells.setdefault(f"{entry}/{model}/{length}", []).append(json.load(open(f))["ms_per_call"])
    rows = {c: dict(mean_ms=sum(v) / len(v), n=len(v), r7_B=R7[c]["mean_ms"]["B"],
                    ratio=sum(v) / len(v) / R7[c]["mean_ms"]["B"]) for c, v in cells.items()}
    ok = len(rows) == 10 and all(0.5 <= r["ratio"] <= 2.0 for r in rows.values())
    print(json.dumps(dict(band=pattern, ok=ok, cells=rows)), flush=True)
    return ok


def main():
    assert hashlib.sha256(open(MAN, "rb").read()).hexdigest() == SEAL, "manifest is not the r12 seal"
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs(SCORES, exist_ok=True)
    m = json.load(open(MAN))
    lines = m["lines"]
    null = sorted(k for k in lines if k.startswith("compact-null-"))
    pb = sorted(k for k in lines if k.startswith("compact-timing-"))
    assert len(null) == 120 and len(pb) == 120 and all(lines[k]["out"].endswith("-r12") for k in null + pb)
    print(json.dumps(dict(seal=SEAL, null=len(null), pb=len(pb), at=now())), flush=True)
    res = run_group(lines, null)
    if any(v != 0 for v in res.values()):
        print("STOP: a null line missed exit 0 " + json.dumps({k: v for k, v in res.items() if v != 0}), flush=True)
        return
    if score("--compact-null") != 0:
        print("STOP: a null cell is invalid (A14.4 rule 3); P/B lines not run", flush=True)
        return
    if not band(lines, null, "B-A*-compact-block.json"):
        print("STOP: null B mean outside the sanity band (A14.4 rule 4)", flush=True)
        return
    res2 = run_group(lines, pb)
    if any(v != 0 for v in res2.values()):
        print("STOP: a P/B line missed exit 0 " + json.dumps({k: v for k, v in res2.items() if v != 0}), flush=True)
        return
    band_ok = band(lines, pb, "B-compact-block.json")
    rc = score("--compact")
    print("SUMMARY_R12 " + json.dumps(dict(null_valid=True, pb_rc=rc, pb_band_ok=band_ok, at=now())), flush=True)


if __name__ == "__main__":
    main()
