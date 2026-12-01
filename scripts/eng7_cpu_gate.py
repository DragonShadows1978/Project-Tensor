"""Run one ENG7 CPU gate against its pinned export and record per-ID evidence."""
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "artifacts/eng7/r3"
TMP = Path("/tmp/eng7_scratch/r3")


def compare():
    # ENG6 (2026), pytest per-node outcome comparison. ENG7 also checks collection and source drift.
    arms = {a: json.loads((R / f"G4_{a}_CPU.json").read_text()) for a in ("B", "P")}
    b, p = (rec["ids"] for rec in arms.values())
    differences = {k: [b.get(k), p.get(k)] for k in sorted(b.keys() | p.keys()) if b.get(k) != p.get(k)}
    errors = {a: sorted(rec["collection_errors"]) for a, rec in arms.items()}
    drift = {a: rec["source_drift"] for a, rec in arms.items()}
    complete = all(rec["pytest_exit"] in (0, 1) and rec["ids"] for rec in arms.values())
    ok = complete and not differences and errors["B"] == errors["P"] and not any(drift.values())
    result = dict(complete=bool(complete), id_count={a: len(rec["ids"]) for a, rec in arms.items()},
                  counts={a: Counter(rec["ids"].values()) for a, rec in arms.items()},
                  differences=differences, collection_failures=errors, source_drift=drift,
                  verdict="PASS" if ok else "FAIL")
    (R / "G4_CPU_COMPARE.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return int(not ok)


def run(arm, gate):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU-only gate")
    sys.path.insert(0, str(ROOT / "scripts"))
    import eng7_build as build
    build.guard()
    rec = json.loads((R / f"BUILD_{arm}.json").read_text())
    harness = TMP / "harness"
    harness.mkdir(exist_ok=True)
    script = harness / "eng7_suite.py"
    shutil.copyfile(ROOT / "scripts/eng7_suite.py", script)
    info = harness / f"BUILD_{arm}.json"
    shutil.copyfile(R / info.name, info)
    out = TMP / f"{gate}_{arm}"
    local = Path.home() / ".local"
    cmd = ["bwrap", "--die-with-parent", "--ro-bind", "/", "/", "--dev", "/dev",
           "--tmpfs", "/mnt", "--tmpfs", "/tmp", "--bind", str(TMP.parent), str(TMP.parent),
           "--tmpfs", "/home"]
    for path in (local / "lib/python3.12/site-packages", local / "bin"):
        cmd += ["--ro-bind", str(path), str(path)]
    cmd += ["--chdir", rec["export"], "--", sys.executable, "-B", "-P", str(script), str(info), str(out), gate]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               FORGE_GPU_DRY_RUN="1", FORGE_GPU_RUN_LOG=str(TMP.parent / "forge.log"))
    log = out.with_suffix(".log")
    with log.open("xb") as f:
        code = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if not (out / "outcomes.json").is_file():
        print(log.read_text()[-2000:])
        return code or 1
    data = json.loads((out / "outcomes.json").read_text().replace(str(Path.home()), "$HOME"))
    data.update(command=[s.replace(str(Path.home()), "$HOME") for s in cmd], command_exit=code,
                harness_sha256=build.sha(script), log_sha256=build.sha(log))
    dest = R / (f"G4_{arm}_CPU.json" if gate == "G4" else f"G1_{arm}.json")
    with dest.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print(arm, gate, code, dict(Counter(data["ids"].values())))
    return code


if __name__ == "__main__":
    if sys.argv[1:2] == ["H1"]:
        sys.path.insert(0, str(ROOT / "scripts"))
        from eng7_host_a3 import host_check
        sys.exit(host_check(*sys.argv[2:]))
    sys.exit(compare() if sys.argv[1:] == ["compare"] else run(*sys.argv[1:]))
