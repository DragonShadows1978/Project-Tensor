"""Stage the DS1PORT-M1 round 2 GPU pairs using the ENG7-M1 runner."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
COMMAND = Path(__file__).resolve().relative_to(ROOT)
ARTIFACTS = ROOT / "artifacts/ds1merge/r2"
PLAN = "artifacts/ds1merge/r2/GPU_PLAN.json"
SCRATCH = Path("/tmp/ds1merge_r2_scratch")
ENG7 = ROOT / "scripts/eng7merge_gpu.py"


# Prior art: ENG7-M1 and TV1-M1 (Project-Tensor, 2026) bind tool and module
# digests before import. DS1PORT-M1 reuses that runner with round 2's plan.
def setup():
    plan = json.loads((ROOT / PLAN).read_text())
    if hashlib.sha256(ENG7.read_bytes()).hexdigest() != plan["eng7_adapter_sha256"]:
        raise SystemExit("DS1PORT-M1 ENG7-M1 adapter SHA-256 mismatch")
    spec = importlib.util.spec_from_file_location("eng7merge_gpu", ENG7)
    eng7 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eng7)
    eng7.COMMAND = COMMAND
    eng7.ARTIFACTS = ARTIFACTS
    eng7.PLAN = PLAN
    eng7.SCRATCH = SCRATCH
    return eng7.setup()


def step(base, tools, line):
    check = subprocess.run(["forge-gpu-lease-check", "--require-held"], timeout=15)
    if check.returncode or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise SystemExit("DS1PORT-M1 requires a held lease with CUDA visible")
    private = base.private_dir(line)
    private.mkdir(parents=True, exist_ok=True)
    return base.execute_suite(*tools, line, private, base.output_dir(line), host=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("dry-run", "run", "step", "host", "compare"))
    parser.add_argument("line", nargs="?")
    args = parser.parse_args()
    if args.action in ("dry-run", "host") and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("a hidden CUDA device list is required for dry-run or host")
    base, tools = setup()
    tv1, _, plan, paths = tools
    if args.action == "dry-run":
        return base.stage(tv1, plan, paths)
    if args.action == "compare":
        for arm, path in paths.items():
            tv1.check_export(plan, path, arm)
        return tv1.compare_shards(argparse.Namespace(plan=PLAN), ARTIFACTS / "gpu", ARTIFACTS / "GPU_COMPARE.json")
    if args.line not in plan["lines"]:
        parser.error("a registered line is required")
    if args.action == "step":
        return step(base, tools, args.line)
    return getattr(base, args.action)(*tools, args.line)


if __name__ == "__main__":
    raise SystemExit(main())
