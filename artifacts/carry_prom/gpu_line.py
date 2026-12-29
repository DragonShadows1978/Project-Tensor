"""CARRY-PROM sealed line launcher."""
# Project-Tensor ENG10/CARRY-I1 (2026) preflight and argv, FIPS 180-4 (2015)
# unverified — lead to check. Local installed-engine pin and default-only staging.
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ART = Path(__file__).resolve().parent
ROOT = ART.parents[1]
PLAN = ART / "GPU_LINES.json"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check(name, dry):
    plan = json.loads(PLAN.read_text())
    spec = plan["lines"][name]
    require(Path.cwd() == ROOT and str(ROOT) == plan["cwd"], "plan cwd")
    for path, pin in plan["helpers"].items():
        require(sha(ROOT / path) == pin, path)
    root = Path(os.environ["CARRYPROM_GPU_ROOT"]).resolve()
    require(root != ROOT and not (root / ".git").exists(), "use a separate suite export")
    for path, pin in plan["source"].items():
        require(sha(root / path) == pin, path)
    for target in spec.get("targets", []):
        require((root / target).is_file(), target)
    engine = root / plan["module"]
    require(sha(engine) == os.environ["CARRYPROM_ENGINE_SHA256"], "engine sha256 mismatch")
    if dry:
        require(sha(engine) == plan["cpu_sha256"], "CPU module pin")
    if name.startswith("signal") and not dry:
        require(sha(root / plan["signal"]) == plan["signal_sha256"], "signal sha256 mismatch")
    for key in ("TC_APA_SP_CARRY", "TC_APA_SP_STORAGE", "APA_P1D_SRC", "APA_P1_GPU", "CARRYI1_MUTANT",
                "TC_APA_SPQ1_REFERENCE", "ENG1_CENSUS_DIR"):
        require(key not in os.environ, "unexpected " + key)
    require(spec["min"] <= spec["max"] - spec["margin"], "budget")
    require(spec["argv"][spec["argv"].index("--") + 1:] == spec["inner"], "step argv")
    return plan, spec, root, engine


def launch(name):
    dry = os.getenv("FORGE_GPU_DRY_RUN") == "1"
    plan, spec, root, engine = check(name, dry)
    env = dict(os.environ, CARRYPROM_PLAN_SHA256=sha(PLAN), PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", GIT_OPTIONAL_LOCKS="0")
    if not dry:
        require(env["CARRYPROM_PLAN_SHA256"] == env["CARRYPROM_SEALED_SHA256"], "plan sha256 mismatch")
        output = Path(env["CARRYPROM_RESULTS"]).resolve()
        require(not output.is_relative_to(root) and not output.is_relative_to(ROOT), "external result directory")
        require(not (output / name / "RESULT.json").exists(), "result exists")
        require(not Path(env["TMPDIR"]).resolve().is_relative_to(root), "external TMPDIR")
    return subprocess.run(spec["argv"], cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(launch(sys.argv[1]))
