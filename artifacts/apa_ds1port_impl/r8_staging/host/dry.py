import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

stage, receipt = map(Path, sys.argv[1:])
art = Path("artifacts/apa_ds1port_impl")
assert Path.cwd().is_relative_to("/tmp") and os.environ["CUDA_VISIBLE_DEVICES"] == ""
manifest = json.loads((art / "STAGED_MANIFEST.json").read_text())
seal = (art / "STAGED_MANIFEST.sha256").read_text()
assert seal == (stage / "STAGED_MANIFEST.sha256").read_text()
plan = json.loads((stage / "L118.json").read_text())
env = dict(os.environ, FORGE_GPU_DRY_RUN="1", FORGE_GPU_RUN_LOG=str(receipt.with_suffix(".forge.log")))
passed = 0
with receipt.open("x") as output:
    for rerun in plan["rerun"]:
        line = rerun["line"]
        job = manifest["lines"][line]
        result = subprocess.run(job["argv"], env=env, capture_output=True, text=True, timeout=15)
        prefix = "forge-gpu-run: DRY RUN "
        dry = json.loads(result.stdout.removeprefix(prefix)) if result.stdout.startswith(prefix) else {}
        ok = (result.returncode == job["expected_dry"] == 78 and not result.stderr
              and dry.get("argv") == job["argv"][job["argv"].index("--") + 1:]
              and dry.get("would_start") is True)
        passed += ok
        output.write(json.dumps(dict(line=line, command=shlex.join(job["argv"]), exit=result.returncode,
                                     stdout=result.stdout, stderr=result.stderr, passed=ok)) + "\n")
        output.flush()
print(f"{passed}/{len(plan['rerun'])} registered dry exits")
sys.exit(0 if passed == len(plan["rerun"]) else 1)
