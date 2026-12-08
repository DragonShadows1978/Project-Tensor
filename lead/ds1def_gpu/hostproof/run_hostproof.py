"""Lead L79 lease-side host proof for the DS1DEF seal: each row runs a sealed line's argv after 'forge-gpu-run --' from the worktree root in bubblewrap with the device nodes absent, a stand-in lease check that refuses when a GPU node is visible, the lead's launch environment, and tmpfs over r2/gpu and r2/quiet; control exit.json files are seeded inside the tmpfs only."""
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time

WT = "/mnt/ForgeRealm/Project-Tensor/Fork/tensor_fork_apa/WorkTree/tensor_fork_apa_wt_ds1def"
ART = WT + "/artifacts/apa_ds1def_impl/f1/r2"
HP = os.path.dirname(os.path.abspath(__file__))
ROWS = ["pitch-distinct", "pitch-nonfinite", "pitch-md1", "pitch-md4", "pitch-md5", "contract-01", "contract-02",
        "contract-03", "pitch-q17-2048", "pitch-q17-00", "copy-q17-2048", "speed-q17-2048-01", "copy-md7",
        "quality-q17-00", "suite-B-000-01", "suite-P-000-01"]
CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 420
if len(sys.argv) > 2:
    ROWS = open(sys.argv[2]).read().split()
TAG = sys.argv[3] if len(sys.argv) > 3 else ""
STANDIN = """#!/bin/sh
for d in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm; do
  [ -e "$d" ] && { echo "stand-in lease check: GPU device node $d visible" >&2; exit 3; }
done
exit 0
"""


def main():
    raw = open(ART + "/STAGED_MANIFEST.json", "rb").read()
    seal = hashlib.sha256(raw).hexdigest()
    lines = json.loads(raw)["lines"]
    stand = HP + "/standin"
    os.makedirs(stand, exist_ok=True)
    with open(stand + "/forge-gpu-lease-check", "w") as f:
        f.write(STANDIN)
    os.chmod(stand + "/forge-gpu-lease-check", 0o755)
    for p in (ART + "/gpu", ART + "/quiet"):
        os.makedirs(p, exist_ok=True)
    rows_dir = HP + "/rows" + TAG
    os.makedirs(rows_dir, exist_ok=False)
    results = []
    for label in ROWS:
        e = lines[label]
        argv = e["argv"][e["argv"].index("--") + 1:]
        rec = f"{rows_dir}/{label}"
        os.makedirs(rec)
        out = f"{WT}/{e['out']}"
        seed = []
        for c in e["controls"]:
            d = shlex.quote(f"{WT}/{lines[c]['out']}")
            seed.append(f"mkdir -p {d} && printf '%s' '{{\"exit\": 0, \"seeded\": \"hostproof\"}}' > {d}/exit.json")
        quiet = []
        if e["step"] in ("speed", "cost"):
            quiet.append(f"python3 -B -P scripts/apa_ds1def_step.py quiet {label} > {rec}/quiet.log 2>&1; "
                         f"echo quiet_rc=$? >> {rec}/quiet.log")
        script = "; ".join(seed + quiet + [
            f"{' '.join(map(shlex.quote, argv))} > {rec}/step.log 2>&1; echo $? > {rec}/rc",
            f"ls -la {shlex.quote(out)} > {rec}/out_ls.txt 2>&1",
            f"cp {shlex.quote(out)}/*.log {shlex.quote(out)}/*.json {rec}/ 2>/dev/null; true"])
        cmd = ["timeout", f"{CAP}s", "bwrap", "--die-with-parent", "--bind", "/", "/", "--dev", "/dev",
               "--proc", "/proc", "--tmpfs", ART + "/gpu", "--tmpfs", ART + "/quiet",
               "--setenv", "PATH", stand + ":" + os.environ["PATH"], "--setenv", "CUDA_VISIBLE_DEVICES", "0",
               "--setenv", "PYTHONPATH", "./scripts", "--unsetenv", "FORGE_GPU_DRY_RUN",
               "--unsetenv", "FORGE_GPU_RUN_LOG", "--chdir", WT, "bash", "-c", script]
        t0 = time.time()
        rc = subprocess.run(cmd, stdin=subprocess.DEVNULL).returncode
        step_rc = open(f"{rec}/rc").read().strip() if os.path.exists(f"{rec}/rc") else None
        row = dict(line=label, step=e["step"], runs=e["runs"], controls_seeded=len(e["controls"]),
                   argv=argv, sandbox_rc=rc, step_rc=step_rc, seconds=round(time.time() - t0, 1),
                   logs=sorted(os.listdir(rec)))
        results.append(row)
        print(json.dumps(row), flush=True)
    with open(HP + f"/HOSTPROOF{TAG}.json", "x") as f:
        json.dump(dict(seal=seal, cap_s=CAP, path=stand + ":" + os.environ["PATH"],
                       stand_in=stand + "/forge-gpu-lease-check", rows=results), f, indent=1)


if __name__ == "__main__":
    main()
